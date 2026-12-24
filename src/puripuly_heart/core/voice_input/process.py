from __future__ import annotations

import asyncio
import json
import subprocess
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.runtime_layout import RuntimeLayout, current_runtime_layout

from .authority import FrameError, InputSession

_EXECUTABLE = "PuriPulyHeartVoiceInput.exe"
_MAX_LINE = 4096
_MAX_PIPE_BYTES = 4096


def launch_paths(layout: RuntimeLayout) -> tuple[Path, Path]:
    executable = (
        layout.native("overlay", _EXECUTABLE)
        if layout.host_kind == "source"
        else layout.native(_EXECUTABLE)
    )
    return executable, layout.package_resource("data", "voice_input", "actions.json")


class MissingActionsError(FileNotFoundError):
    pass


async def spawn_worker(session: str, hand: str) -> asyncio.subprocess.Process:
    executable, actions = launch_paths(current_runtime_layout())
    if not actions.is_file():
        raise MissingActionsError
    return await asyncio.create_subprocess_exec(
        str(executable),
        "--session",
        session,
        "--hand",
        hand,
        "--actions",
        str(actions),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=_MAX_LINE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


async def _pump(child: asyncio.subprocess.Process, session: InputSession, deadline: float) -> None:
    assert child.stdout is not None
    try:
        while not session.stopped.done():
            if session.worker_running:
                line = await child.stdout.readline()
            else:
                async with asyncio.timeout_at(deadline):
                    line = await child.stdout.readline()
                if asyncio.get_running_loop().time() >= deadline:
                    session.retire("startup_timeout")
                    return
            if child.returncode is not None:
                session.retire("child_exited")
            elif not line:
                session.retire("pipe_eof")
            else:
                session.accept(line)
    except TimeoutError:
        session.retire("startup_timeout")
    except FrameError as exc:
        session.retire(str(exc))
    except ValueError:
        session.retire("invalid_frame")
    except OSError:
        session.retire("pipe_error")


async def monitor(
    child: asyncio.subprocess.Process, session: InputSession, deadline: float
) -> None:
    if session.stopped.done():
        return
    scope = LifecycleScope(f"voice-input-{session.session}")
    try:
        reader = start_lifecycle_task(scope, _pump(child, session, deadline), name="input-pipe")
        exit_code = start_lifecycle_task(scope, child.wait(), name="process-exit")
        await asyncio.wait(
            (reader, exit_code, session.stopped), return_when=asyncio.FIRST_COMPLETED
        )
        if not session.stopped.done():
            session.retire("child_exited")
    finally:
        await scope.close()


async def _discard_tail(stdout: asyncio.StreamReader) -> None:
    with suppress(BrokenPipeError, ConnectionResetError):
        while await stdout.read(8192):
            pass


def send_command(child: asyncio.subprocess.Process, command: Mapping[str, object]) -> bool:
    writer = child.stdin
    if writer is None or writer.is_closing() or child.returncode is not None:
        return False
    if writer.transport.get_write_buffer_size() > _MAX_PIPE_BYTES:
        return False
    try:
        writer.write(json.dumps(command, separators=(",", ":")).encode("utf-8") + b"\n")
    except OSError:
        return False
    return True


async def stop_worker(child: asyncio.subprocess.Process, grace: float) -> None:
    assert child.stdin is not None and child.stdout is not None
    child.stdin.close()
    scope = LifecycleScope("voice-input-stop")
    try:
        tail = start_lifecycle_task(scope, _discard_tail(child.stdout), name="discard-tail")
        try:
            async with asyncio.timeout(grace):
                await child.wait()
        except TimeoutError:
            with suppress(ProcessLookupError):
                child.kill()
            async with asyncio.timeout(grace):
                await child.wait()
        async with asyncio.timeout(grace):
            await tail
    finally:
        await scope.close()
