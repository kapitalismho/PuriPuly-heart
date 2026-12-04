from __future__ import annotations

import asyncio
import os
import re
import socket
import stat
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from typing import IO, cast

from puripuly_heart.app.p2p_transport_stdio import DiagnosticStdio, JsonLines, encode
from puripuly_heart.runtime_layout import current_runtime_layout

_TICK = 0.05
_STARTUP_SECONDS = 22.0
_STOP_SECONDS = 2.0
_IPC_SECONDS = 1.0
_HEARTBEAT_SECONDS = 0.5
_PEER_SILENCE_SECONDS = 1.25
_CLOCK_GAP_SECONDS = 3.0
_NETWORK_SAMPLE_SECONDS = 2.0
_REBIND_DELAY_SECONDS = 1.0
_STABLE_LISTEN_SECONDS = 15.0
_RETRY_DELAYS = (1.0, 2.0, 4.0)
_MAX_GENERATION = (1 << 53) - 1
_TOPIC = re.compile("[a-f0-9]{64}")
_PHASES = {"discovered", "connected", "disconnected"}
_HELPER_ERRORS = {
    "access_denied",
    "startup_timeout",
    "bootstrap_failed",
    "listen_failed",
    "topic_failed",
    "invalid_command",
    "stdin_failed",
    "internal_error",
}


def _bundled_command() -> tuple[str, ...]:
    layout = current_runtime_layout()
    node = layout.native("p2p", "node.exe")
    helper = layout.native("p2p", "helper.cjs")
    for path in (node, helper):
        if not stat.S_ISREG(path.stat().st_mode):
            raise FileNotFoundError(path)
    return str(node), str(helper)


def _child_environment() -> dict[str, str]:
    return {
        key: value for key, value in os.environ.items() if key.upper() in {"SYSTEMROOT", "WINDIR"}
    }


def _network_snapshot() -> frozenset[tuple[str, str]]:
    from psutil import net_if_addrs, net_if_stats

    interfaces = net_if_stats()
    return frozenset(
        (name, entry.address)
        for name, entries in net_if_addrs().items()
        if name in interfaces and interfaces[name].isup
        for entry in entries
        if entry.family in {socket.AF_INET, socket.AF_INET6}
    )


def _generation(value: object) -> int | None:
    return value if type(value) is int and 0 < value <= _MAX_GENERATION else None


class _Child(asyncio.SubprocessProtocol):
    def __init__(self, owner: _TransportCheck) -> None:
        self.owner = owner
        self.transport: asyncio.SubprocessTransport | None = None
        self.lines = JsonLines()
        self.broken_since: float | None = None
        self.exited = asyncio.Event()
        self.stdout_closed = False
        self.retired = False
        self.bootstrapped = False
        self.listening_since: float | None = None
        self.failure: str | None = None
        self.dispatched_generation = 0
        self.connections = 0
        self.peer_deadline: float | None = None
        self.pending_since: float | None = None
        self.next_heartbeat = 0.0
        self.startup_deadline = owner.loop.time() + _STARTUP_SECONDS

    @property
    def stdin(self) -> asyncio.WriteTransport | None:
        assert self.transport is not None
        return cast(asyncio.WriteTransport | None, self.transport.get_pipe_transport(0))

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = cast(asyncio.SubprocessTransport, transport)
        self.owner.emit("helper_started")

    def pipe_data_received(self, fd: int, data: bytes) -> None:
        if self.retired or self.failure is not None or self.owner.clock_gap() >= _CLOCK_GAP_SECONDS:
            return
        try:
            for row in self.lines.feed(data):
                self._frame(row)
                if self.failure is not None:
                    break
        except ValueError:
            self.failure = "invalid_helper_frame"

    def pipe_connection_lost(self, fd: int, exc: Exception | None) -> None:
        if fd == 1:
            self.stdout_closed = True
            if self.lines.partial and not self.retired and self.failure is None:
                self.failure = "invalid_helper_frame"

    def process_exited(self) -> None:
        self.exited.set()

    def _frame(self, row: dict[str, object] | None) -> None:
        event = None if row is None else row.get("event")
        if row is None or not isinstance(event, str):
            self.failure = "invalid_helper_frame"
        elif event == "error":
            reason = row.get("reason")
            self.failure = (
                reason if isinstance(reason, str) and reason in _HELPER_ERRORS else "helper_error"
            )
        elif event == "bootstrapped" and not self.bootstrapped:
            self.bootstrapped = True
            self.owner.emit(event)
        elif event == "listening" and self.bootstrapped and self.listening_since is None:
            self.listening_since = self.owner.loop.time()
            self.owner.emit(event)
        elif event in _PHASES and self.listening_since is not None:
            if event == "connected":
                self.connections += 1
                if self.dispatched_generation and self.peer_deadline is None:
                    self.peer_deadline = self.owner.loop.time() + _PEER_SILENCE_SECONDS
            elif event == "disconnected":
                self.connections = max(0, self.connections - 1)
            self.owner.emit(event)
        elif event == "heartbeat" and self.listening_since is not None:
            generation = _generation(row.get("generation"))
            if generation is None:
                self.failure = "invalid_helper_frame"
            elif generation == self.dispatched_generation == self.owner.generation:
                self.peer_deadline = self.owner.loop.time() + _PEER_SILENCE_SECONDS
                self.owner.emit(event)
            else:
                self.owner.emit("stale_heartbeat", received_generation=generation)
        else:
            self.failure = "invalid_helper_frame"

    def check(self, now: float, *, rebinding: bool) -> str | None:
        if self.failure is not None:
            return self.failure
        if self.exited.is_set() and self.stdout_closed:
            return "unexpected_exit"
        if rebinding:
            return None
        stdin = self.stdin
        if self.stdout_closed or self.exited.is_set() or stdin is None or stdin.is_closing():
            if self.broken_since is None:
                self.broken_since = now
            elif now - self.broken_since >= _IPC_SECONDS:
                return "unexpected_exit" if self.exited.is_set() else "ipc_closed"
        if self.listening_since is None and now >= self.startup_deadline:
            return "startup_timeout"
        if (
            self.pending_since is not None
            and now - self.pending_since >= _IPC_SECONDS
            and stdin is not None
            and stdin.get_write_buffer_size()
        ):
            return "ipc_stalled"
        if self.peer_deadline is not None and now >= self.peer_deadline:
            self.peer_deadline = None
            self.owner.emit("heartbeat_timeout")
        return None

    def dispatch(self, now: float) -> None:
        stdin = self.stdin
        if (
            self.listening_since is None
            or stdin is None
            or stdin.is_closing()
            or self.stdout_closed
        ):
            return
        if stdin.get_write_buffer_size():
            if self.pending_since is None:
                self.pending_since = now
            return
        self.pending_since = None
        generation = self.owner.generation
        if generation != self.dispatched_generation:
            stdin.write(encode({"op": "topic", "topic": self.owner.topic}))
            self.dispatched_generation = generation
            self.peer_deadline = now + _PEER_SILENCE_SECONDS if self.connections else None
            self.next_heartbeat = now
            self.owner.emit("topic_dispatched")
        if generation and now >= self.next_heartbeat:
            stdin.write(encode({"op": "heartbeat", "generation": generation}))
            self.next_heartbeat = now + _HEARTBEAT_SECONDS

    async def close(self) -> bool:
        self.retired = True
        if self.transport is None:
            return True
        stdin = self.stdin
        forced = False
        if not self.exited.is_set():
            if stdin is not None and not stdin.is_closing():
                stdin.write(encode({"op": "stop"}))
                stdin.close()
            try:
                await asyncio.wait_for(self.exited.wait(), timeout=_STOP_SECONDS)
            except TimeoutError:
                forced = True
                if stdin is not None:
                    stdin.abort()
                try:
                    with suppress(ProcessLookupError):
                        self.transport.kill()
                    await asyncio.wait_for(self.exited.wait(), timeout=_STOP_SECONDS)
                except OSError, TimeoutError:
                    self.owner.emit("error", reason="cleanup_unconfirmed")
                    return False
        self.transport.close()
        self.owner.emit("helper_exited", returncode=self.transport.get_returncode(), forced=forced)
        return True


class _TransportCheck:
    def __init__(
        self,
        stdio: DiagnosticStdio,
        duration: int,
        command: Callable[[], tuple[str, ...]],
        network_watch: Callable[[], frozenset[tuple[str, str]]] | None,
    ) -> None:
        self.stdio = stdio
        self.loop = asyncio.get_running_loop()
        self.started = self.loop.time()
        self.ends = self.started + duration
        self.command = command
        self.network_watch = network_watch
        self.network: frozenset[tuple[str, str]] | None = None
        self.next_network_sample = self.started
        self.last_tick = self.started, time.time()
        self.generation = 0
        self.topic = ""
        self.child: _Child | None = None
        self.child_index = 0
        self.reason = "duration"

    def emit(self, event: str, **fields: object) -> None:
        self.stdio.emit(
            {
                "event": event,
                "elapsed_ms": round(1000 * (self.loop.time() - self.started)),
                "child": self.child_index,
                "generation": self.generation,
                **fields,
            }
        )

    def clock_gap(self) -> float:
        last_tick, last_wall = self.last_tick
        return max(self.loop.time() - last_tick, time.time() - last_wall)

    def _environment_change(self, now: float) -> str | None:
        network_changed = False
        if self.network_watch is not None and now >= self.next_network_sample:
            self.next_network_sample = now + _NETWORK_SAMPLE_SECONDS
            try:
                network = self.network_watch()
            except ImportError, OSError:
                self.network_watch = None
                self.emit("network_watch_unavailable")
            else:
                network_changed = self.network is not None and self.network != network
                self.network = network
        gap = self.clock_gap()
        self.last_tick = self.loop.time(), time.time()
        if network_changed:
            self.emit("network_changed")
        if gap >= _CLOCK_GAP_SECONDS:
            self.emit("clock_gap", gap_ms=round(1000 * gap))
            return "clock_gap"
        return "network_changed" if network_changed else None

    def _control(self, row: dict[str, object]) -> None:
        topic = row.get("topic")
        generation = _generation(row.get("generation"))
        if (
            row.get("op") != "topic"
            or set(row) != {"op", "topic", "generation"}
            or not isinstance(topic, str)
            or not _TOPIC.fullmatch(topic)
            or generation is None
            or generation <= self.generation
        ):
            self.emit("error", reason="invalid_command")
            return
        self.topic, self.generation = topic, generation
        self.emit("topic")

    async def _retire(self) -> bool:
        if self.child is None:
            return True
        closed = await self.child.close()
        if closed:
            self.child = None
        return closed

    async def run(self) -> int:
        self.emit("started")
        try:
            status = await self._run()
        except asyncio.CancelledError:
            self.reason = "cancelled"
            raise
        finally:
            reaped = await self._retire()
            self.emit("stopped", reason=self.reason if reaped else "cleanup_unconfirmed")
        return status if reaped else 1

    async def _run(self) -> int:
        next_attempt = self.started
        consecutive_failures = 0
        while True:
            now = self.loop.time()
            reason = self.stdio.output_failure or self.stdio.stop_reason
            if reason is not None:
                self.reason = reason
                return 0 if reason in {"stop", "eof"} else 1
            if now >= self.ends:
                return 0
            rebind = self._environment_change(now)
            if self.child is not None:
                failure = self.child.check(now, rebinding=rebind is not None)
                reason = failure or rebind
                if reason is not None:
                    if failure is not None:
                        self.emit("error", reason=reason)
                    if not await self._retire():
                        self.reason = "cleanup_unconfirmed"
                        return 1
                    if failure is None:
                        delay = _REBIND_DELAY_SECONDS
                    else:
                        if failure == "access_denied" or consecutive_failures == len(_RETRY_DELAYS):
                            self.reason = failure
                            return 1
                        delay = _RETRY_DELAYS[consecutive_failures]
                        consecutive_failures += 1
                    self.emit("retrying", reason=reason, delay_ms=round(delay * 1000))
                    next_attempt = self.loop.time() + delay
                elif (
                    consecutive_failures
                    and self.child.listening_since is not None
                    and now - self.child.listening_since >= _STABLE_LISTEN_SECONDS
                ):
                    consecutive_failures = 0
            if (row := self.stdio.poll()) is not None:
                self._control(row)
            if self.child is None and self.loop.time() >= next_attempt:
                try:
                    command = self.command()
                    self.child_index += 1
                    child = self.child = _Child(self)
                    await self.loop.subprocess_exec(
                        lambda: child,
                        *command,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        env=_child_environment(),
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    )
                except OSError as exc:
                    if isinstance(exc, FileNotFoundError):
                        self.reason = "helper_missing"
                    elif isinstance(exc, PermissionError):
                        self.reason = "access_denied"
                    else:
                        self.reason = "spawn_failed"
                    self.emit("error", reason=self.reason)
                    return 1
            if self.child is not None:
                self.child.dispatch(self.loop.time())
            await asyncio.sleep(_TICK)


async def _run_check(stdio: DiagnosticStdio, duration: int) -> int:
    return await _TransportCheck(
        stdio, duration, _bundled_command, _network_snapshot if os.name == "nt" else None
    ).run()


def _stdio_fileno(stream: IO[str] | None) -> int | None:
    if stream is None:
        return None
    try:
        return stream.fileno()
    except OSError, ValueError:
        return None


def run_transport_check(duration: int) -> int:
    stdout = _stdio_fileno(sys.stdout)
    if stdout is None:
        return 1
    stdio = DiagnosticStdio(_stdio_fileno(sys.stdin), stdout)
    try:
        return asyncio.run(_run_check(stdio, duration))
    except KeyboardInterrupt:
        return 130
    finally:
        stdio.finish()
