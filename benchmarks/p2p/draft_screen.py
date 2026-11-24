from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
import subprocess
import tempfile
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path

from PIL import ImageGrab

from puripuly_heart.core.overlay.bridge import OverlayBridge
from puripuly_heart.core.overlay.manifest import OVERLAY_CONTRACT_VERSION, OverlayLaunchManifest
from puripuly_heart.core.overlay.process_runners import DesktopFletOverlayRunner
from puripuly_heart.core.overlay.protocol import OverlayPresentationBlock, OverlayPresentationSnapshot

@dataclass(frozen=True, slots=True)
class _Frame:
    start_ns: int
    end_ns: int
    digest: str
    ink: bool


@dataclass(frozen=True, slots=True)
class _Update:
    request_ns: int
    caption_id: str
    event_id: str | None
    text: str
    snapshot: OverlayPresentationSnapshot


class DraftScreen:
    """Match timed owned-client pixel reads to untimed replays of the same scenes.

    Call show from the receiver loop; consume observations after context exit.
    Lower/upper are perf_counter_ns sampling bounds, not scanout timestamps.
    A match covers the visible part of the submitted text, not clipped text.
    """

    def __init__(self, *, flet_view: Path | None = None) -> None:
        self.observations: list[dict[str, object]] = []
        self._flet_view = flet_view
        self._temporary: tempfile.TemporaryDirectory[str] | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._command_queue: asyncio.Queue[OverlayPresentationSnapshot | None] = asyncio.Queue()
        self._publish_task: asyncio.Task[None] | None = None
        self._sample_task: asyncio.Task[None] | None = None
        self._stop_samples = asyncio.Event()
        self._frames: list[_Frame] = []
        self._updates: list[_Update] = []
        self._idle: _Frame | None = None
        self._capture_failure: str | None = None
        self.renderer_exit_code: int | None = None
        self.renderer_shutdown_complete = False
        self._readers: list[asyncio.Task[None]] = []
        self._rows: dict[str, OverlayPresentationBlock] = {}
        self._appearance_seq = 0
        self._revision = 0
        self._ready = asyncio.Event()
        self._view_pid: int | None = None
        self._failure: str | None = None

    async def __aenter__(self) -> DraftScreen:
        if os.name != "nt":
            raise RuntimeError("the draft Desktop probe requires Windows")
        from puripuly_heart.ui.desktop_window_zorder import _CtypesWin32WindowApi

        self._windows = _CtypesWin32WindowApi()
        self._temporary = tempfile.TemporaryDirectory(prefix="puri-draft-screen-")
        root = Path(self._temporary.name)
        token = secrets.token_urlsafe(24)
        instance = secrets.token_hex(12)
        self._bridge = OverlayBridge(
            token, overlay_instance_id=instance, desktop_runtime_controls_enabled=True
        )
        try:
            await self._bridge.start()
            self._bridge.set_initial_desktop_runtime_controls(
                [{"command": "apply_window_bounds", "x": 40, "y": 40, "width": 960, "height": 240}]
            )
            manifest = OverlayLaunchManifest(
                contract_version=OVERLAY_CONTRACT_VERSION,
                app_version="draft-timing",
                overlay_instance_id=instance,
                bridge_url=self._bridge.url,
                session_token=token,
                parent_pid=os.getpid(),
                startup_deadline_ms=10_000,
                log_dir=str(root),
                log_level="WARNING",
                locale="en",
            )
            config = root / "overlay.json"
            config.write_text(json.dumps(manifest.to_dict()), encoding="utf-8")
            env = {
                key: os.environ[key]
                for key in ("PATH", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE")
                if key in os.environ
            }
            env.update(
                dict.fromkeys(("APPDATA", "LOCALAPPDATA", "USERPROFILE", "TEMP", "TMP"), str(root))
            )
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
            env["FLET_VIEW_PATH"] = str(self._resolve_flet_view().resolve())
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            runner = DesktopFletOverlayRunner()
            self._process = await asyncio.create_subprocess_exec(
                *runner.build_command(config),
                cwd=root,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
            )
            assert self._process.stdout is not None and self._process.stderr is not None
            self._readers = [
                asyncio.create_task(self._read(stream, instance))
                for stream in (self._process.stdout, self._process.stderr)
            ]
            try:
                await asyncio.wait_for(self._ready.wait(), 15)
            except TimeoutError as exc:
                raise RuntimeError("Desktop renderer readiness was not observed") from exc
            if self._failure:
                raise RuntimeError(f"Desktop renderer startup failed: {self._failure}")
            if self._view_pid is None:
                raise RuntimeError("Desktop renderer did not report an owned Flet child PID")
            handle = self._windows.top_level_windows_for_process(self._view_pid)
            if len(handle.windows) != 1:
                raise RuntimeError("Desktop renderer did not have exactly one owned visible window")
            self._hwnd = handle.windows[0]
            await self._bridge.broadcast_desktop_runtime_control(
                {"command": "set_interaction_mode", "mode": "pass_through"}
            )
            self._idle = await self._settle(ink=False, timeout=1)
            if self._idle is None:
                raise RuntimeError("isolated Desktop did not present a stable idle frame")
            self._frames.append(self._idle)
            self._sample_task = asyncio.create_task(self._sample())
            self._publish_task = asyncio.create_task(self._publish())
            return self
        except BaseException:
            await self.__aexit__(RuntimeError, None, None)
            raise

    def _resolve_flet_view(self) -> Path:
        from importlib.metadata import version

        value = self._flet_view or os.environ.get("FLET_VIEW_PATH")
        view = (
            Path(value)
            if value
            else Path.home()
            / ".flet"
            / "client"
            / f"flet-desktop-full-{version('flet-desktop')}"
            / "flet"
        )
        if not (view / "flet.exe").is_file():
            raise RuntimeError("stage a matching Flet Desktop client and set FLET_VIEW_PATH")
        return view

    async def _read(self, stream: asyncio.StreamReader, instance: str) -> None:
        while line := await stream.readline():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if (
                event.get("component") == "flet_view_process"
                and event.get("event") == "process_started"
                and event.get("kill_on_job_close") is True
            ):
                pid = event.get("pid")
                if isinstance(pid, int) and pid > 0 and self._view_pid is None:
                    self._view_pid = pid
            if kind == "overlay_ready" and event.get("overlay_instance_id") == instance:
                self._ready.set()
            elif kind in {"startup_error", "runtime_error"}:
                self._failure = str(event.get("failure_reason"))
                self._ready.set()
            elif kind == "shutdown_complete" and event.get("overlay_instance_id") == instance:
                self.renderer_shutdown_complete = True

    def show(self, caption_id: str, text: str, *, event_id: str | None = None) -> None:
        request_ns = time.perf_counter_ns()
        previous = self._rows.get(caption_id)
        if text:
            if previous is None:
                self._appearance_seq += 1
            self._rows[caption_id] = OverlayPresentationBlock(
                id=caption_id,
                occupant_key=caption_id,
                appearance_seq=previous.appearance_seq if previous else self._appearance_seq,
                channel="peer",
                block_variant="finalized",
                primary_text=text,
                secondary_text="",
                secondary_enabled=False,
                update_id=event_id,
            )
        else:
            self._rows.pop(caption_id, None)
        self._revision += 1
        snapshot = OverlayPresentationSnapshot(
            revision=self._revision, blocks=list(self._rows.values())
        )
        self._updates.append(_Update(request_ns, caption_id, event_id, text, snapshot))
        self._command_queue.put_nowait(snapshot)

    async def _publish(self) -> None:
        while (snapshot := await self._command_queue.get()) is not None:
            await self._bridge.replace_snapshot(snapshot)

    def _read_frame(self) -> _Frame:
        if (
            self._windows.process_id(self._hwnd) != self._view_pid
            or not self._windows.is_window_visible(self._hwnd)
        ):
            raise RuntimeError("owned Desktop window was lost")
        start_ns = time.perf_counter_ns()
        with ImageGrab.grab(window=self._hwnd) as frame:
            end_ns = time.perf_counter_ns()
            if self._windows.process_id(self._hwnd) != self._view_pid:
                raise RuntimeError("owned Desktop window changed during capture")
            digest = hashlib.sha256(f"{frame.size}:".encode())
            digest.update(frame.tobytes())
            return _Frame(start_ns, end_ns, digest.hexdigest(), frame.getextrema()[0][1] > 100)

    async def _sample(self) -> None:
        while not self._stop_samples.is_set():
            try:
                self._frames.append(await asyncio.to_thread(self._read_frame))
            except (OSError, RuntimeError) as exc:
                self._capture_failure = type(exc).__name__
                return
            await asyncio.sleep(0.008)

    async def _settle(self, *, ink: bool, timeout: float = 0.5) -> _Frame | None:
        deadline = asyncio.get_running_loop().time() + timeout
        previous = None
        while asyncio.get_running_loop().time() < deadline:
            frame = await asyncio.to_thread(self._read_frame)
            if previous is not None and frame.ink == ink and frame.digest == previous.digest:
                return frame
            previous = frame
            await asyncio.sleep(0.025)
        return None

    async def _reference_frames(self) -> dict[tuple[str, ...], _Frame | None]:
        idle = self._idle
        references: dict[tuple[str, ...], _Frame | None] = {(): idle}
        for update in self._updates:
            blocks = update.snapshot.blocks
            key = tuple(block.primary_text for block in blocks)
            if key in references:
                continue
            self._revision += 1
            await self._bridge.replace_snapshot(OverlayPresentationSnapshot(revision=self._revision))
            gap = await self._settle(ink=False)
            if gap is None or idle is None or gap.digest != idle.digest:
                references[key] = None
                continue
            self._revision += 1
            await self._bridge.replace_snapshot(
                OverlayPresentationSnapshot(revision=self._revision, blocks=blocks)
            )
            references[key] = await self._settle(ink=True)
        return references

    def _attribute(self, references: dict[tuple[str, ...], _Frame | None]) -> None:
        starts = [frame.start_ns for frame in self._frames]
        ends = [frame.end_ns for frame in self._frames]
        idle = self._idle
        previous_key: tuple[str, ...] = ()
        previous_request_ns = 0
        for index, update in enumerate(self._updates):
            key = tuple(block.primary_text for block in update.snapshot.blocks)
            expected = references.get(key)
            prior = references.get(previous_key)
            cutoff_ns = (
                self._updates[index + 1].request_ns if index + 1 < len(self._updates) else None
            )
            row: dict[str, object] = {
                "caption_id": update.caption_id,
                "event_id": update.event_id,
                "kind": "show" if update.text else "clear",
                "text_sha256": hashlib.sha256(update.text.encode()).hexdigest(),
                "revision": update.snapshot.revision,
                "request_ns": update.request_ns,
                "next_request_ns": cutoff_ns,
                "reference_pixel_sha256": expected.digest if expected else None,
            }
            first = bisect_left(starts, update.request_ns)
            preceding = bisect_right(ends, update.request_ns)
            last_different = self._frames[preceding - 1] if preceding else None
            status = "not_observed"
            if expected is None:
                status = "reference_unavailable"
            elif prior is not None and expected.digest == prior.digest:
                status = "visually_indistinguishable"
            elif not previous_key and (
                idle is None
                or last_different is None
                or last_different.digest != idle.digest
                or last_different.start_ns < previous_request_ns
            ):
                status = "idle_not_observed"
            else:
                stop = bisect_right(ends, cutoff_ns) if cutoff_ns is not None else len(ends)
                for idx in range(first, stop):
                    frame = self._frames[idx]
                    if frame.digest != expected.digest:
                        last_different = frame
                        continue
                    if last_different is None or last_different.digest == expected.digest:
                        status = "no_distinct_preceding_frame"
                        break
                    row.update(
                        lower_ns=max(update.request_ns, last_different.start_ns),
                        upper_ns=frame.end_ns,
                        first_read_start_ns=frame.start_ns,
                        last_negative_start_ns=last_different.start_ns,
                        last_negative_end_ns=last_different.end_ns,
                    )
                    status = "observed"
                    break
            row["status"] = status
            if self._capture_failure:
                row["capture_failure"] = self._capture_failure
            self.observations.append(row)
            previous_key = key
            previous_request_ns = update.request_ns

    async def __aexit__(self, exc_type: object, *_exc: object) -> None:
        try:
            if self._publish_task is not None:
                self._command_queue.put_nowait(None)
                await self._publish_task
            if self._sample_task is not None:
                self._stop_samples.set()
                await self._sample_task
            if exc_type is None and self._updates:
                references = {}
                if self._capture_failure is None:
                    try:
                        references = await self._reference_frames()
                    except (OSError, RuntimeError) as exc:
                        self._capture_failure = type(exc).__name__
                self._attribute(references)
        finally:
            try:
                if self._process is not None and self._process.returncode is None:
                    await self._bridge.broadcast_shutdown()
                    try:
                        await asyncio.wait_for(self._process.wait(), 4)
                    except TimeoutError:
                        self._process.kill()
                        await self._process.wait()
                if self._process is not None:
                    self.renderer_exit_code = self._process.returncode
                await asyncio.gather(*self._readers)
            finally:
                await self._bridge.stop()
                if self._temporary is not None:
                    self._temporary.cleanup()
