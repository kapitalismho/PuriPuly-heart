from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import tempfile
import time
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from puripuly_heart.app.p2p_transport_process import (
    bundled_command,
    child_environment,
    network_snapshot,
)
from puripuly_heart.app.p2p_transport_stdio import encode
from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.owned_thread import run_owned_thread_call

MAX_FRAME_BYTES = 32 * 1024
_MAX_LINE = (MAX_FRAME_BYTES + 2) // 3 * 4 + 128
_MAX_PENDING = 16
_MAX_PIPE_BYTES = 2 * _MAX_LINE
_MAX_LINKS = 8
_TICK = 0.05
_HANDOFF_TIMEOUT = 1.0
_STARTUP_TIMEOUT = 22.0
_STOP_TIMEOUT = 2.0
_FAREWELL_TIMEOUT = 0.5
_RETRY_DELAYS = (1.0, 2.0, 4.0)
_REBIND_DELAY = 1.0
_STABLE_LISTEN = 15.0
_CLOCK_GAP = 3.0
_NETWORK_SAMPLE = 2.0
_GRANT_FLAGS = os.O_RDWR | os.O_CREAT | os.O_EXCL | (os.O_TEMPORARY if os.name == "nt" else 0)


def _bundled_command() -> tuple[str, ...]:
    return *bundled_command(), "--application"


def _hex(value: object, width: int) -> bytes:
    if not isinstance(value, str) or len(value) != width * 2:
        raise ValueError("invalid helper identity")
    key = bytes.fromhex(value)
    if len(key) != width:
        raise ValueError("invalid helper identity")
    return key


@dataclass(frozen=True, slots=True, repr=False)
class _Grant:
    number: int
    handle: int


@dataclass(slots=True, repr=False)
class _Link:
    id: int
    wire: int
    key: bytes
    pending: deque[tuple[float, bool]] = field(default_factory=deque)
    closing: float | None = None
    grant: _Grant | None = None
    retained: bool = False


class P2PTransport:
    def __init__(
        self,
        *,
        on_local_key: Callable[[bytes], None],
        on_connect: Callable[[int, bytes, bytes], None],
        on_frame: Callable[[int, bytes], None],
        on_disconnect: Callable[[int], None],
        on_failed: Callable[[], None] | None = None,
    ) -> None:
        self._on_local_key = on_local_key
        self._on_connect = on_connect
        self._on_frame = on_frame
        self._on_disconnect = on_disconnect
        self._on_failed = on_failed
        self._topic: bytes | None = None
        self._seed = os.urandom(32)
        self._key: bytes | None = None
        self._scope = LifecycleScope("P2PTransport")
        self._task: asyncio.Task[None] | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._started = asyncio.Event()
        self._stop = asyncio.Event()
        self._last_tick = 0.0, 0.0
        self._links: dict[int, _Link] = {}
        self._next_grant = 1
        self._grant_dir: Path | None = None
        self._active: dict[int, _Link] = {}
        self._next_id = 1
        self._failure: str | None = None
        self._identified = False
        self._bootstrapped = False
        self._listening: float | None = None

    async def start(self) -> None:
        if self._task is None:
            if self._scope.is_closed:
                self._scope = LifecycleScope("P2PTransport")
            self._stop.clear()
            self._started.clear()
            self._task = start_lifecycle_task(self._scope, self._supervise(), name="supervisor")
        await self._started.wait()

    async def stop(self) -> None:
        task = self._task
        if task is None:
            return
        self.set_topic(None)
        deadline = time.monotonic() + _FAREWELL_TIMEOUT
        try:
            while (
                self._usable()
                and any(link.pending for link in self._links.values())
                and time.monotonic() < deadline
            ):
                await asyncio.sleep(0.01)
        finally:
            self._stop.set()
            if any(link.pending for link in self._links.values()):
                self._abort("stop")
            self._disconnect_all()
        await asyncio.shield(task)
        if self._task is task:
            await self._scope.close()
            self._task = None

    def cutoff(self, link: int | None = None) -> None:
        for peer in tuple(self._links.values()):
            if link is not None and peer.id != link:
                continue
            if not self._revoke_grant(peer):
                return
            if any(sensitive for _, sensitive in peer.pending):
                if link is None:
                    self._abort("cutoff")
                    return
                self._drop(peer)

    def _revoke_grant(self, peer: _Link) -> bool:
        if peer.grant is not None:
            assert self._grant_dir is not None
            grant, peer.grant = peer.grant, None
            try:
                os.close(grant.handle)
                (self._grant_dir / str(grant.number)).unlink(missing_ok=True)
            except OSError:
                self._abort("grant_failed")
                return False
        return True

    def set_retained(self, link: int, retained: bool) -> None:
        peer = self._active.get(link)
        if peer is not None and peer.retained != retained:
            peer.retained = retained
            self._command({"op": "retain", "link": peer.wire, "current": retained})

    def set_topic(self, topic: bytes | None) -> None:
        if topic is not None and (not isinstance(topic, bytes) or len(topic) != 32):
            raise ValueError("topic must be a 32-byte digest")
        if topic == self._topic:
            return
        self._topic = topic
        self.cutoff()
        for peer in self._active.values():
            peer.retained = False
        if self._identified and self._usable():
            self._publish_topic()

    def _publish_topic(self) -> None:
        self._command({"op": "topic", "topic": self._topic.hex() if self._topic else None})

    def _usable(self) -> bool:
        return self._proc is not None and self._failure is None and not self._stop.is_set()

    def _clock_gap(self) -> bool:
        mono, wall = self._last_tick
        return max(time.monotonic() - mono, time.time() - wall) >= _CLOCK_GAP

    def _command(self, row: dict[str, object]) -> bool:
        proc = self._proc
        if not self._usable() or proc is None or proc.stdin is None:
            return False
        writer = proc.stdin
        if writer.is_closing() or writer.transport.get_write_buffer_size() > _MAX_PIPE_BYTES:
            self._abort("ipc_failed")
            return False
        try:
            writer.write(encode(row))
        except OSError:
            self._abort("ipc_failed")
            return False
        return True

    def send(self, link: int, frame: bytes, *, sensitive: bool = True) -> bool:
        peer = self._active.get(link)
        if peer is None:
            return False
        if self._clock_gap():
            self._abort("rebind")
            return False
        if (
            (self._topic is None and sensitive)
            or not isinstance(frame, bytes)
            or not 0 < len(frame) <= MAX_FRAME_BYTES
            or len(peer.pending) >= _MAX_PENDING
        ):
            self._drop(peer)
            return False
        command: dict[str, object] = {
            "link": peer.wire,
            "body": base64.b64encode(frame).decode("ascii"),
        }
        if sensitive:
            if peer.grant is None:
                assert self._grant_dir is not None
                grant = self._next_grant
                self._next_grant += 1
                try:
                    handle = os.open(
                        self._grant_dir / str(grant),
                        _GRANT_FLAGS,
                        0o600,
                    )
                except OSError:
                    self._drop(peer)
                    return False
                peer.grant = _Grant(grant, handle)
            command.update(op="send", grant=peer.grant.number)
        else:
            command["op"] = "control"
        peer.pending.append((time.monotonic(), sensitive))
        return self._command(command)

    def _drop(self, peer: _Link) -> None:
        if not self._revoke_grant(peer):
            return
        if self._active.pop(peer.id, None) is None:
            return
        peer.closing = time.monotonic()
        self._command({"op": "drop", "link": peer.wire})
        self._on_disconnect(peer.id)

    def _disconnect_all(self) -> None:
        active = self._active
        self._active = {}
        links, self._links = self._links, {}
        for peer in links.values():
            self._revoke_grant(peer)
        for link in active:
            self._on_disconnect(link)

    def _abort(self, reason: str) -> None:
        proc = self._proc
        if proc is None or self._failure is not None:
            return
        self._failure = reason
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
        if proc.stdin is not None:
            proc.stdin.transport.abort()
        self._disconnect_all()

    def _event(self, row: dict[str, object]) -> None:
        event = row.get("event")
        if event == "error":
            self._abort("denied" if row.get("reason") == "access_denied" else "helper_failed")
            return
        if not self._identified and event == "identity":
            key = _hex(row.get("key"), 32)
            if self._key is not None and self._key != key:
                raise ValueError("helper key changed")
            self._key = key
            self._identified = True
            self._publish_topic()
            if self._usable():
                self._on_local_key(key)
                self._started.set()
            return
        if self._identified and not self._bootstrapped and event == "bootstrapped":
            self._bootstrapped = True
            return
        if self._bootstrapped and self._listening is None and event == "listening":
            self._listening = time.monotonic()
            return
        wire = row.get("link")
        if self._listening is None or type(wire) is not int or wire <= 0:
            raise ValueError("invalid helper event")
        peer = self._links.get(wire)
        if event == "connected" and peer is None and len(self._links) < _MAX_LINKS:
            key = _hex(row.get("key"), 32)
            handshake = _hex(row.get("handshake"), 64)
            if key == self._key or any(existing.key == key for existing in self._links.values()):
                raise ValueError("duplicate helper identity")
            peer = _Link(self._next_id, wire, key)
            self._next_id += 1
            self._links[wire] = self._active[peer.id] = peer
            self._on_connect(peer.id, key, handshake)
        elif peer is None:
            raise ValueError("unknown helper link")
        elif event == "sent" and peer.pending:
            peer.pending.popleft()
        elif event == "frame":
            body = row.get("body")
            if not isinstance(body, str):
                raise ValueError("invalid helper payload")
            frame = base64.b64decode(body, validate=True)
            if not 0 < len(frame) <= MAX_FRAME_BYTES:
                raise ValueError("invalid helper payload")
            if peer.closing is None and self._topic is not None:
                self._on_frame(peer.id, frame)
        elif event == "disconnected":
            if not self._revoke_grant(peer):
                return
            del self._links[wire]
            if self._active.pop(peer.id, None) is not None:
                self._on_disconnect(peer.id)
        else:
            raise ValueError("invalid helper event")

    async def _read(self, stdout: asyncio.StreamReader) -> None:
        try:
            while self._usable():
                line = await stdout.readline()
                if not self._usable():
                    return
                if self._clock_gap():
                    self._abort("rebind")
                    return
                if not line or not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                if not isinstance(row, dict):
                    break
                self._event(row)
        except OSError, ValueError, RecursionError:
            self._abort("invalid_helper_frame")
        finally:
            if self._usable():
                self._abort("helper_failed")

    async def _reap(self, proc: asyncio.subprocess.Process) -> None:
        if proc.stdin is not None and not proc.stdin.is_closing():
            with suppress(OSError):
                proc.stdin.write(encode({"op": "stop"}))
                proc.stdin.close()

        async def drain_output() -> None:
            assert proc.stdout is not None
            with suppress(OSError):
                while await proc.stdout.read(65536):
                    pass

        drained = start_lifecycle_task(self._scope, drain_output(), name="drain")
        try:
            await asyncio.wait_for(proc.wait(), _STOP_TIMEOUT)
        except TimeoutError:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.kill()
            await proc.wait()
        finally:
            await drained

    async def _run_child(self, proc: asyncio.subprocess.Process) -> None:
        self._identified = self._bootstrapped = False
        self._listening = None
        self._failure = None
        self._proc = proc
        self._last_tick = time.monotonic(), time.time()
        next_sample = 0.0
        network = None
        deadline = time.monotonic() + _STARTUP_TIMEOUT
        assert proc.stdout is not None
        reader = start_lifecycle_task(self._scope, self._read(proc.stdout), name="read")
        try:
            assert self._grant_dir is not None
            self._command({"op": "init", "seed": self._seed.hex(), "grants": str(self._grant_dir)})
            while self._usable():
                now = time.monotonic()
                changed = self._clock_gap()
                self._last_tick = now, time.time()
                if now >= next_sample:
                    next_sample = now + _NETWORK_SAMPLE
                    try:
                        current = await run_owned_thread_call(network_snapshot)
                    except OSError:
                        current = None
                    changed |= network is not None and current != network
                    network = current
                if changed:
                    self._abort("rebind")
                elif self._listening is None and now >= deadline:
                    self._abort("startup_timeout")
                else:
                    for peer in tuple(self._links.values()):
                        if peer.closing is not None:
                            if now - peer.closing >= _HANDOFF_TIMEOUT:
                                self._abort("ipc_failed")
                                break
                        elif peer.pending and now - peer.pending[0][0] >= _HANDOFF_TIMEOUT:
                            self._drop(peer)
                if self._usable():
                    await asyncio.wait((reader,), timeout=_TICK)
        finally:
            if self._failure is None:
                self.cutoff()
            self._proc = None
            self._disconnect_all()
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            await self._reap(proc)

    async def _supervise(self) -> None:
        failures = 0
        try:
            while not self._stop.is_set():
                try:
                    directory = tempfile.TemporaryDirectory(prefix="puri-writer-")
                except OSError:
                    return
                self._grant_dir = Path(directory.name)
                try:
                    try:
                        proc = await asyncio.create_subprocess_exec(
                            *_bundled_command(),
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                            env=child_environment(),
                            limit=_MAX_LINE,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                        )
                    except OSError:
                        return
                    await self._run_child(proc)
                finally:
                    self._grant_dir = None
                    try:
                        directory.cleanup()
                    except OSError:
                        self._failure = "cleanup_unconfirmed"
                self._started.set()
                if self._stop.is_set() or self._failure in {"denied", "cleanup_unconfirmed"}:
                    return
                if (
                    self._listening is not None
                    and time.monotonic() - self._listening >= _STABLE_LISTEN
                ):
                    failures = 0
                if self._failure == "cutoff":
                    continue
                if self._failure == "rebind":
                    delay = _REBIND_DELAY
                else:
                    if failures == len(_RETRY_DELAYS):
                        return
                    delay = _RETRY_DELAYS[failures]
                    failures += 1
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._stop.wait(), delay)
        finally:
            self._started.set()
            if self._on_failed is not None and not self._stop.is_set():
                self._on_failed()
