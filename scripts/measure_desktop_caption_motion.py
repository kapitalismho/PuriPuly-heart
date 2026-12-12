"""Exercise the real Windows Flet renderer with an isolated synthetic bridge.

Use the source checkout's locked environment and separate fresh OUTPUT directories.
Timing: uv run --locked python scripts/measure_desktop_caption_motion.py timing OUTPUT --presentmon EXE
Pixels: uv run --locked --with pillow --with windows-capture==2.0.1 python scripts/measure_desktop_caption_motion.py visual OUTPUT
Use --sequence basic-scroll for the longer replay or --sequence main-text for text revisions.
Use FLET_VIEW_PATH for a matching development client outside this checkout.
Timing does not capture pixels or install Python render probes. Stages mode wraps
Python calls and records in memory; it does not measure Flutter or presentation.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import ctypes as ct
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack, asynccontextmanager, contextmanager, suppress
from ctypes import wintypes as win
from dataclasses import asdict, replace
from functools import wraps
from importlib.metadata import version
from pathlib import Path

import psutil

from puripuly_heart.config.desktop_overlay_values import DESKTOP_FLET_SIZE_PRESETS
from puripuly_heart.core.overlay.bridge import OverlayBridge
from puripuly_heart.core.overlay.manifest import OVERLAY_CONTRACT_VERSION, OverlayLaunchManifest
from puripuly_heart.core.overlay.protocol import (
    OverlayPresentationBlock,
    OverlayPresentationSnapshot,
)
from puripuly_heart.core.readings import ReadingAnnotation, ReadingSpan

MODULE = "puripuly_heart.ui.desktop_overlay"
SCRIPT = Path(__file__).resolve()
SOURCE = SCRIPT.parent.parent / "src"
WIDTH, HEIGHT = 1344, 336
CONTROLS = [
    {"command": "apply_window_bounds", "x": 96, "y": 96, "width": WIDTH, "height": HEIGHT},
    {"command": "apply_visual_config", "text_scale": 1.0, "background_alpha": 0.78},
]
LOCK = {"command": "set_interaction_mode", "mode": "pass_through"}
PREFER_TRANSLATION = {**CONTROLS[1], "swap_caption_languages": True}


def now_ns():
    return time.perf_counter_ns()


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def block(seq, text, *, channel="self", variant="active_self", secondary="", lang="en"):
    identity = f"{channel}:measure-{seq}"
    return OverlayPresentationBlock(
        id=identity,
        occupant_key=identity,
        appearance_seq=seq,
        channel=channel,
        block_variant=variant,
        primary_text=text,
        secondary_text=secondary,
        secondary_enabled=bool(secondary),
        primary_language=lang,
        secondary_language="ko" if secondary else None,
        logical_turn_key=identity,
        update_id=f"caption-{seq}",
    )


def scene(repetitions):
    short = "SYNTHETIC SHORT 879"
    wrapped = (
        "화면 자막 확인　日本語の字幕テスト　多言語の字幕はここで折り返します。"
        "한국어와 일본어를 함께 표시해 줄바꿈을 확인합니다。끝 637"
    )
    secondary = "고정된 원문 192"
    peer = block(1, "FIXED PEER 614", channel="peer", variant="finalized", secondary="다른 참가자")
    yield 0.35, "cold_short", [block(2, short)]
    yield 0.45, "first_wrapped", [block(3, wrapped, lang="ja")]
    yield 0.45, "fixed_peer", [peer]
    for i in range(repetitions):
        seq = 10 + 2 * i
        yield 0.43, "warm_short", [peer, block(seq, short, secondary=secondary)]
        yield 0.43, "warm_wrapped", [peer, block(seq + 1, wrapped, secondary=secondary, lang="ja")]
    speaker = block(50, "INTERIM ONE")
    yield 0.42, "interim_entry", [peer, speaker]
    for i, text in enumerate(("INTERIM TWO", "INTERIM THREE", "INTERIM LATEST"), 1):
        yield 0.038, "rapid_interim", [
            peer,
            replace(speaker, primary_text=text, update_id=f"interim-{i}"),
        ]
    translated = replace(
        speaker,
        block_variant="finalized",
        primary_text="INTERIM LATEST",
        secondary_text="翻訳された字幕 374",
        secondary_enabled=True,
        secondary_language="ja",
        update_id="translated",
    )
    yield 0.40, "translation", [peer, translated]
    yield 0.42, "unchanged_main", [peer, replace(translated, update_id="unchanged")]
    yield 0.31, "before_idle", [peer, translated]
    yield 2.25, "fresh_after_idle", [peer, block(51, "FRESH AFTER IDLE 461", secondary=secondary)]
    yield 0.39, "overlap_self", [peer, block(52, "SELF ABOUT TO RETIRE")]
    yield 0.053, "overlap_peer", [
        block(1, "PEER CORRECTION", channel="peer", variant="finalized"),
        block(52, "SELF ABOUT TO RETIRE"),
    ]
    yield 0.053, "superseding_both", [
        block(53, "LATEST PEER 225", channel="peer", variant="finalized"),
        block(54, "LATEST SELF 552"),
    ]
    yield 0.115, "clear_while_moving", []
    yield 0.48, "fresh_after_clear", [block(55, "AFTER CLEAR 357", secondary=secondary)]


def turn_sequence():
    own = block(1, "One small step", variant="finalized", secondary="한 걸음")
    peer = replace(
        block(2, "Meet at the station", channel="peer", variant="finalized", secondary="学校"),
        secondary_language="ja",
        secondary_reading_eligible=True,
    )
    guided = replace(
        peer,
        secondary_readings=ReadingAnnotation(
            "学校", (ReadingSpan(0, 2, "学校", "がっこう", "ja", "furigana"),)
        ),
    )
    reply = block(3, "On my way", variant="finalized", secondary="지금 갈게")
    last = block(4, "See you there", channel="peer", variant="finalized")
    yield 0.0, "first_self", [own], {}
    yield 0.35, "peer_joins", [own, peer], {}
    yield 0.35, "late_guide", [own, guided], {own.id: 0.55}
    yield 0.55, "expire_upper", [guided], {}
    revised = replace(guided, primary_text="Meet at the school")
    yield 0.35, "revise_lower", [revised], {}
    yield 0.35, "push", [revised, reply], {}
    yield 0.065, "expire_lower_during_push", [revised], {}
    yield 0.35, "second_join", [revised, last], {}
    exit_turn = block(5, "At the exit")
    yield 0.35, "next_push", [last, exit_turn], {}
    yield 0.065, "expire_upper_during_push", [exit_turn], {}
    visitor = block(6, "I see you", channel="peer", variant="finalized")
    yield 0.35, "push_after_expiry", [exit_turn, visitor], {}
    yield 0.07, "retarget", [visitor, block(7, "Over here")], {}
    waiting = block(8, "Waiting by the gate")
    leaving = block(9, "Almost there", channel="peer", variant="finalized")
    yield 0.35, "replace_both", [waiting, leaving], {leaving.id: 0.55}
    yield 0.55, "expire_lower", [waiting], {}
    joined = block(10, "Made it", channel="peer", variant="finalized")
    yield 0.35, "join_before_clear", [waiting, joined], {}
    yield 0.35, "before_clear", [joined, block(11, "This way")], {}
    yield 0.055, "clear_active", [], {}
    restored = block(12, "Back at the station", channel="peer", variant="finalized")
    yield 0.35, "fresh_after_clear", [restored], {}
    final = block(13, "Ready to go", variant="finalized", secondary="준비됐어요")
    yield 0.35, "self_joins_peer", [restored, final], {}
    yield 0.35, "recover_lower", [final], {}


def snapshot_sequence(events, *, speaker_divider=False):
    previous = OverlayPresentationSnapshot()
    for delay, label, blocks, lifetimes in events:
        previous = OverlayPresentationSnapshot(
            blocks=blocks,
            speaker_divider=speaker_divider,
            lower_slot=previous.retains_lower_slot(blocks),
        )
        yield delay, label, previous, lifetimes


def child_env(root):
    root.mkdir()
    keep = (
        "SystemRoot",
        "SystemDrive",
        "WINDIR",
        "PATH",
        "COMSPEC",
        "PATHEXT",
        "ProgramFiles",
        "ProgramData",
    )
    env = {key: os.environ[key] for key in keep if key in os.environ}
    paths = {
        "USERPROFILE": "profile",
        "APPDATA": "profile/AppData/Roaming",
        "LOCALAPPDATA": "profile/AppData/Local",
        "TEMP": "temp",
        "TMP": "temp",
        "FLET_APP_STORAGE_DATA": "flet/data",
        "FLET_APP_STORAGE_CACHE": "flet/cache",
        "FLET_APP_STORAGE_TEMP": "flet/temp",
    }
    for key, subpath in paths.items():
        path = root / subpath
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env |= {"PYTHONPATH": str(SOURCE), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    if "FLET_VIEW_PATH" in os.environ:
        env["FLET_VIEW_PATH"] = str(Path(os.environ["FLET_VIEW_PATH"]).resolve())
    return env


@contextmanager
def record_cleanup(errors, description):
    try:
        yield
    except BaseException as error:
        error.add_note(description)
        errors.append(error)


async def force_exit(proc, name, errors):
    description = f"{name} PID {proc.pid}"
    with record_cleanup(errors, f"Kill {description}"):
        with suppress(ProcessLookupError):
            proc.kill()
    with record_cleanup(errors, f"Confirm exit of {description}"):
        try:
            await asyncio.wait_for(proc.wait(), 4)
        except TimeoutError as error:
            raise RuntimeError(f"{description} did not exit") from error


@asynccontextmanager
async def renderer(root, args, initial):
    root.mkdir()
    instance = f"motion-measure-{secrets.token_hex(8)}"
    bridge = OverlayBridge(
        session_token=secrets.token_urlsafe(32),
        initial_snapshot=initial,
        overlay_instance_id=instance,
        desktop_runtime_controls_enabled=True,
    )
    bridge.set_initial_desktop_runtime_controls(args.controls)
    manifest = root / "ephemeral-manifest.json"
    scratch = root / "isolated"
    proc = renderer_process = None
    owned = set()
    stack = ExitStack()
    trace = early_view = early_hwnd = None
    primary = None
    shutdown_requested = False
    try:
        await bridge.start()
        launch = OverlayLaunchManifest(
            OVERLAY_CONTRACT_VERSION,
            "desktop-motion-measure",
            instance,
            bridge.url,
            bridge.session_token,
            os.getpid(),
            12000,
            str(root / "logs"),
            "WARNING",
            "en",
        )
        save_json(manifest, launch.to_dict())
        cmd = [sys.executable, "-m", MODULE, "--config", str(manifest)]
        if args.run == "stages":
            cmd = [sys.executable, str(SCRIPT), "_stages", str(manifest), str(root / "stages.json")]
        with (root / "renderer.log").open("wb") as log:
            launched = now_ns()
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                env=child_env(scratch),
                cwd=root,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        renderer_process = psutil.Process(proc.pid)
        if args.presentmon or args.run == "visual":
            early_view = await wait_for_view(renderer_process)
            owned.add(early_view)
            if args.presentmon:
                trace = await start_trace(root, args.presentmon, early_view.pid)
            else:
                async with asyncio.timeout(12):
                    while (endpoint := find_window([early_view])) is None:
                        await asyncio.sleep(0.015)
                early_hwnd = endpoint[1]
                stack.enter_context(VisualCapture(root, early_hwnd))
        async with asyncio.timeout(16):
            while True:
                event = await bridge.messages.get()
                if event["type"] in {"startup_error", "runtime_error"}:
                    raise RuntimeError(event)
                if event["type"] == "overlay_ready":
                    break
        ready = now_ns()
        children = renderer_process.children(recursive=True)
        owned.update(children)
        endpoint = find_window(children)
        if endpoint is None:
            raise RuntimeError("renderer signaled ready without an owned visible Flet HWND")
        view, hwnd, bounds = endpoint
        if (early_view is not None and early_view.pid != view.pid) or (
            early_hwnd is not None and early_hwnd != hwnd
        ):
            raise RuntimeError("capture target differs from the ready window")
        locked = await lock_window(bridge)
        parent = view.parent()
        exe = Path(view.exe())
        client = Path(os.environ.get("FLET_VIEW_PATH") or SOURCE.parent / "build/flet-dev/windows")
        if not exe.samefile(client / "flet.exe"):
            raise RuntimeError("captured Flet window is not the matching development client")
        with exe.open("rb") as file:
            exe_digest = hashlib.file_digest(file, "sha256").hexdigest()
        save_json(
            root / "window.json",
            {
                "launched_ns": launched,
                "ready_ns": ready,
                "locked_ns": locked,
                "renderer_pid": parent.pid,
                "view_pid": view.pid,
                "view_exe": str(exe),
                "view_sha256": exe_digest,
                "hwnd": hwnd,
                "rect_px": bounds,
                "dpi": ct.windll.user32.GetDpiForWindow(win.HWND(hwnd)),
                "initial": initial.to_dict(),
            },
        )
        manifest.unlink()
        yield bridge, parent, view, hwnd
        shutdown_requested = True
        await bridge.broadcast_shutdown()
        if await asyncio.wait_for(proc.wait(), 6):
            raise RuntimeError(f"renderer exit {proc.returncode}; inspect renderer.log")
        _, alive = await asyncio.to_thread(psutil.wait_procs, owned, timeout=3)
        if alive:
            raise RuntimeError(f"owned view did not exit: {[p.pid for p in alive]}")
        owned.clear()
        save_json(root / "shutdown.json", {"exit_code": proc.returncode, "view_exited": True})
        if trace is not None:
            await finish_trace(root, trace, view.pid)
    except BaseException as error:
        primary = error
        raise
    finally:
        errors = []
        if proc is not None and proc.returncode is None:
            if renderer_process is not None:
                with record_cleanup(errors, "Find remaining owned descendants"):
                    with suppress(psutil.NoSuchProcess):
                        owned.update(renderer_process.children(recursive=True))
            if not shutdown_requested:
                with record_cleanup(errors, "Request renderer shutdown"):
                    await bridge.broadcast_shutdown()
                with record_cleanup(errors, "Wait for orderly renderer shutdown"):
                    with suppress(TimeoutError):
                        await asyncio.wait_for(proc.wait(), 4)
            if proc.returncode is None:
                await force_exit(proc, "Renderer", errors)
        for child in owned:
            with record_cleanup(errors, f"Kill owned descendant PID {child.pid}"):
                with suppress(psutil.NoSuchProcess):
                    child.kill()
        if owned:
            with record_cleanup(errors, "Confirm exit of owned descendants"):
                _, alive = await asyncio.to_thread(psutil.wait_procs, owned, timeout=2)
                if alive:
                    raise RuntimeError(f"owned descendants did not exit: {[p.pid for p in alive]}")
        with record_cleanup(errors, "Stop overlay bridge"):
            await bridge.stop()
        if trace is not None and trace.returncode is None:
            await force_exit(trace, "PresentMon", errors)
        with record_cleanup(errors, "Close Windows Graphics Capture"):
            stack.close()
        with record_cleanup(errors, "Delete ephemeral manifest"):
            manifest.unlink(missing_ok=True)
        with record_cleanup(errors, "Delete scratch profile"):
            if scratch.exists():
                shutil.rmtree(scratch)
        if errors:
            if primary is None:
                raise BaseExceptionGroup("Desktop probe cleanup failed", errors)
            for error in errors:
                primary.add_note(f"Cleanup failed ({error.__notes__[-1]}): {error!r}")


async def wait_for_view(renderer_process):
    async with asyncio.timeout(12):
        while True:
            for child in renderer_process.children(recursive=True):
                with suppress(psutil.NoSuchProcess):
                    if child.name().lower() == "flet.exe":
                        return child
            await asyncio.sleep(0.015)


def find_window(children, min_width=WIDTH, min_height=HEIGHT):
    user = ct.windll.user32
    by_pid = {process.pid: process for process in children}
    matches = []

    @ct.WINFUNCTYPE(win.BOOL, win.HWND, win.LPARAM)
    def match(hwnd, _):
        pid = win.DWORD()
        user.GetWindowThreadProcessId(win.HWND(hwnd), ct.byref(pid))
        if pid.value in by_pid and user.IsWindowVisible(win.HWND(hwnd)):
            rect = win.RECT()
            if user.GetWindowRect(win.HWND(hwnd), ct.byref(rect)):
                if rect.right - rect.left >= min_width and rect.bottom - rect.top >= min_height:
                    matches.append(
                        (by_pid[pid.value], hwnd, (rect.left, rect.top, rect.right, rect.bottom))
                    )
        return True

    if not user.EnumWindows(match, 0) or len(matches) > 1:
        raise RuntimeError(f"expected one owned Flet HWND, found {len(matches)}")
    return matches[0] if matches else None


async def lock_window(bridge):
    await bridge.broadcast_desktop_runtime_control(LOCK)
    async with asyncio.timeout(3):
        while True:
            message = await bridge.messages.get()
            if message["type"] == "runtime_error":
                raise RuntimeError(message)
            payload = message.get("payload", {})
            if (
                message["type"] == "overlay_event"
                and payload.get("event") == "interaction_mode_changed"
            ):
                if payload["mode"] != LOCK["mode"]:
                    raise RuntimeError(f"unexpected interaction mode: {payload['mode']}")
                return now_ns()


def resources(process):
    with process.oneshot():
        cpu = process.cpu_times()
        mem = process.memory_info()
        return {
            "cpu_s": cpu.user + cpu.system,
            "working_set_bytes": mem.rss,
            "private_bytes": mem.private,
        }


class VisualCapture:
    def __init__(self, root, hwnd):
        self.root = root
        self.hwnd = hwnd
        self.frames = []

    def __enter__(self):
        from PIL import Image
        from windows_capture import WindowsCapture

        capture = WindowsCapture(
            window_hwnd=self.hwnd, cursor_capture=False, secondary_window=False
        )

        @capture.event
        def on_frame_arrived(frame, _control):
            begin = now_ns()
            image = Image.frombytes(
                "RGBA", (frame.width, frame.height), frame.frame_buffer.tobytes(), "raw", "BGRA"
            )
            self.frames.append((begin, now_ns(), frame.timespan * 100, image))

        @capture.event
        def on_closed():
            self.closed = True

        self.closed = False
        self.control = capture.start_free_threaded()
        return self

    def __exit__(self, *_):
        if not self.closed and not self.control.is_finished():
            self.control.stop()
        self.control.wait()
        details = []
        for n, (begin, end, frame_ns, image) in enumerate(self.frames):
            name = f"frame-{n:05d}.png"
            image.save(self.root / name, compress_level=1)
            details.append({"start_ns": begin, "end_ns": end, "frame_ns": frame_ns, "file": name})
        save_json(self.root / "frames.json", details)
        if not self.frames:
            raise RuntimeError("no owned Windows Graphics Capture frames received")


async def start_trace(root, exe, pid):
    with (root / "presentmon.log").open("wb") as log:
        return await asyncio.create_subprocess_exec(
            str(exe.resolve()),
            "--process_id",
            str(pid),
            "--session_name",
            f"CaptionMotion-{os.getpid()}",
            "--no_console_stats",
            "--no_track_input",
            "--v2_metrics",
            "--qpc_time_ms",
            "--output_file",
            str(root / "presents.csv"),
            "--timed",
            "50",
            "--terminate_after_timed",
            "--terminate_on_proc_exit",
            stdout=log,
            stderr=subprocess.STDOUT,
        )


async def finish_trace(root, trace, pid):
    status = await asyncio.wait_for(trace.wait(), 27)
    if status:
        raise RuntimeError(f"PresentMon exited with status {status}; inspect presentmon.log")
    with suppress(FileNotFoundError):
        with (root / "presents.csv").open(encoding="utf-8-sig", newline="") as file:
            if any(row.get("ProcessID") == str(pid) for row in csv.DictReader(file)):
                return
    raise RuntimeError(
        f"PresentMon CSV has no rows for owned Flet PID {pid}; inspect presentmon.log"
    )


async def play(root, args, bridge, parent, view, initial):
    events, readings, controls = [], [], []
    current = initial
    samplings = []
    cutoff = 0.25

    def sample(mark, label):
        readings.append(
            {
                "t_ns": now_ns(),
                "mark": mark,
                "label": label,
                "renderer": resources(parent),
                "flet": resources(view),
            }
        )

    async def after_delay(delay, mark, label):
        await asyncio.sleep(delay)
        sample(mark, label)

    async def send(label, snapshot, delay=None, lifetimes=None):
        nonlocal current
        current = replace(snapshot, revision=current.revision + 1)
        begin = now_ns()
        expires = None
        if lifetimes:
            now = bridge.clock.now()
            expires = {key: now + seconds for key, seconds in lifetimes.items()}
        receipt = await bridge.replace_snapshot(current, block_expirations=expires)
        events.append(
            {
                "label": label,
                "scheduled_delay_s": delay,
                "lifetimes_s": lifetimes,
                "start_ns": begin,
                "admission_end_ns": now_ns(),
                "snapshot": current.to_dict(),
                "admission": asdict(receipt),
            }
        )

    if args.sequence == "basic-scroll":
        from desktop_caption_scroll_trial import fixture

        plan = [(delay, label, snapshot, None) for delay, label, snapshot in await fixture()]
    elif args.sequence == "turns":
        plan = list(snapshot_sequence(turn_sequence()))
    else:
        events_with_lifetimes = (
            (delay, label, blocks, None)
            for delay, label, blocks in scene(1 if args.run == "visual" else 7)
        )
        plan = list(snapshot_sequence(events_with_lifetimes, speaker_divider=True))
    previous = None
    for index, (delay, label, snapshot, lifetimes) in enumerate(plan):
        if label == "fresh_after_idle":
            sample("idle_start", label)
        await asyncio.sleep(delay)
        if label in {"interim_entry", "before_idle"}:
            payload = PREFER_TRANSLATION if label == "interim_entry" else CONTROLS[1]
            controls.append({"start_ns": now_ns(), "payload": payload})
            await bridge.broadcast_desktop_runtime_control(payload)
            await asyncio.sleep(0.30)
        if label == "fresh_after_idle":
            sample("idle_end", label)
        if index == len(plan) - 1 or plan[index + 1][0] > cutoff:
            if args.run == "timing":
                sample("effect_start", label)
                samplings.append(asyncio.create_task(after_delay(cutoff, "effect_end", label)))
        await send(label, snapshot, delay, lifetimes)
        previous = label
    await asyncio.sleep(0.55)
    await asyncio.gather(*samplings)
    sample("settled", previous)
    if args.run == "timing":
        await send("terminal_clear", initial)
        await asyncio.sleep(0.35)
    save_json(root / "input.json", events)
    save_json(root / "visual-controls.json", controls)
    save_json(root / "resources.json", readings)
    save_json(root / "bridge-receipts.json", [asdict(item) for item in bridge.delivery_receipts])
    return current


async def run(args):
    root = args.output.resolve()
    root.mkdir(parents=True)
    save_json(
        root / "run.json",
        {
            "mode": "smooth",
            "sequence": args.sequence,
            "run": args.run,
            "checkout_src": str(SOURCE),
            "python": sys.executable,
            "settings": [*args.controls, LOCK],
            "versions": {
                key: version(key) for key in ("flet", "flet-desktop", "websockets", "psutil")
            },
            "source_sha256": {
                str(path.relative_to(SCRIPT.parent.parent)): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in (
                    SCRIPT,
                    SCRIPT.with_name("desktop_caption_scroll_trial.py"),
                    SOURCE / "puripuly_heart/ui/desktop_overlay_surface/contract.py",
                    SOURCE / "puripuly_heart/ui/desktop_overlay.py",
                    SOURCE / "puripuly_heart/ui/desktop_overlay_surface/renderer.py",
                    SOURCE / "puripuly_heart/ui/desktop_overlay_surface/motion.py",
                )
                if path.exists()
            },
        },
    )
    ct.windll.user32.SetProcessDpiAwarenessContext(ct.c_void_p(-4))
    initial = OverlayPresentationSnapshot(revision=1, speaker_divider=args.sequence == "main-text")
    main = root / "main"
    async with renderer(main, args, initial) as (bridge, parent, view, _):
        await asyncio.sleep(0.65)
        current = await play(main, args, bridge, parent, view, initial)
    if args.run == "visual":
        child = root / "recover-current"
        async with renderer(child, args, current) as (bridge, _, _, _):
            await asyncio.sleep(0.25)
            cleared = replace(
                current,
                revision=current.revision + 1,
                blocks=[],
                lower_slot=False,
                speaker_divider=initial.speaker_divider,
            )
            clear_ns = now_ns()
            await bridge.replace_snapshot(cleared)
            await asyncio.sleep(0.35)
            save_json(child / "clear.json", {"start_ns": clear_ns, "snapshot": cleared.to_dict()})
        async with renderer(root / "recover-cleared", args, cleared):
            await asyncio.sleep(0.35)


def instrumented_child(manifest, output):
    import flet

    from puripuly_heart.ui import desktop_overlay as overlay

    rows = []
    window = overlay.FletDesktopRendererWindow
    revision = None

    def monitor(owner, name, *, render=False):
        call = getattr(owner, name)

        @wraps(call)
        def timed(*args, **kwargs):
            nonlocal revision
            old_revision = revision
            if render:
                revision = args[0]._snapshot.revision
            begin = now_ns()
            try:
                return call(*args, **kwargs)
            finally:
                end = now_ns()
                rows.append({"stage": name, "revision": revision, "start_ns": begin, "end_ns": end})
                revision = old_revision

        setattr(owner, name, timed)

    for owner, name in (
        (overlay, "_build_unfitted_desktop_caption_plan"),
        (window, "_plan_with_caption_fitting"),
        (overlay, "_apply_retained_desktop_caption_plan"),
        (flet.Page, "update"),
    ):
        monitor(owner, name)
    monitor(window, "_render_page", render=True)
    monitor(overlay.DesktopCaptionSmooth, "apply")
    try:
        return overlay.run_renderer(Path(manifest))
    finally:
        save_json(Path(output), rows)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_stages":
        raise SystemExit(instrumented_child(*sys.argv[2:]))
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", choices=("timing", "visual", "stages"))
    parser.add_argument("output", type=Path, help="new local artifacts directory")
    parser.add_argument("--presentmon", type=Path, help="PresentMon 2.6 or later (timing only)")
    parser.add_argument("--trial-preset", choices=("medium", "large"), default=None)
    parser.add_argument(
        "--sequence", choices=("main-text", "basic-scroll", "turns"), default="turns"
    )
    args = parser.parse_args()
    if os.name != "nt" or (args.presentmon and args.run != "timing"):
        parser.error("requires Windows; only timing may use PresentMon")
    if args.trial_preset and args.sequence == "main-text":
        parser.error("--trial-preset requires the turns or Basic scroll sequence")
    width, height = DESKTOP_FLET_SIZE_PRESETS[args.trial_preset or "medium"]
    args.controls = [{**CONTROLS[0], "width": width, "height": height}, CONTROLS[1]]
    asyncio.run(run(args))
