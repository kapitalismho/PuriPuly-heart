from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass, replace
from functools import partial

from puripuly_heart.core.audio.format import AudioCaptureDiscontinuity, AudioFrameF32
from puripuly_heart.core.audio.source import AudioSource, AudioSourceOpenFailure
from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.self_capture import SelfCaptureSessionConfig

_HANDOFF_TIMEOUT_S = 1.0


@dataclass(slots=True)
class CommandMicrophone:
    config: SelfCaptureSessionConfig
    ready: Callable[[], None]
    frame: Callable[[AudioFrameF32], None]
    failed: Callable[[], None]


class _ConversationSource:
    def __init__(self, owner: SharedMicrophone, config: SelfCaptureSessionConfig) -> None:
        self.owner = owner
        self.config = config
        self.opened = asyncio.get_running_loop().create_future()
        self.pending: asyncio.Future[AudioFrameF32] | None = None
        self.error: Exception | None = None

    @property
    def source(self) -> AudioSource | None:
        return self.owner.source

    async def frames(self) -> AsyncIterator[AudioFrameF32]:
        while self.owner.conversation is self:
            self.pending = asyncio.get_running_loop().create_future()
            self.owner.changed.set()
            yield await self.pending
        if self.error is not None:
            raise self.error

    async def close(self) -> None:
        await self.owner.release_conversation(self)


class SharedMicrophone:
    def __init__(
        self,
        open_device: Callable[[SelfCaptureSessionConfig], AudioSource],
        *,
        opening: Callable[[], AbstractAsyncContextManager[None]] = nullcontext,
    ) -> None:
        self.open_device = open_device
        self.opening = opening
        self.conversation: _ConversationSource | None = None
        self.command: CommandMicrophone | None = None
        self.source: AudioSource | None = None
        self.changed = asyncio.Event()
        self._close_lock = asyncio.Lock()
        self._scope = LifecycleScope("self-microphone")
        self._task: asyncio.Task | None = None
        self._stopping = False
        self._held = False
        self._boundary_at = 0.0
        self._reset = False
        self._generation = 0
        self._route: tuple[str, str, int] | None = None

    @staticmethod
    def _device_route(config: SelfCaptureSessionConfig) -> tuple[str, str, int]:
        return config.input_host_api, config.input_device, config.internal_channels

    @property
    def temporary_usage(self) -> bool:
        return (
            self.command is not None
            or self._stopping
            or (self.conversation is None and (self._task is not None or self.source is not None))
        )

    async def interrupt_temporary_usage(self) -> None:
        if self.command is not None:
            self.command.failed()
        await self.settle()

    @property
    def last_open_diagnostics(self):
        return getattr(self.open_device, "last_open_diagnostics", None)

    @property
    def last_open_recovered(self) -> bool:
        return getattr(self.open_device, "last_open_recovered", False)

    async def __call__(self, config: SelfCaptureSessionConfig) -> AudioSource:
        if self.conversation is not None:
            raise RuntimeError("conversation microphone is already in use")
        if self.command is not None and self._device_route(
            self.command.config
        ) != self._device_route(config):
            self.command.failed()
        handoff = self.temporary_usage
        retiring = self._task if self._stopping else None
        lease = self.conversation = _ConversationSource(self, config)
        self._reconcile()
        try:
            if handoff:
                wait_for = {lease.opened} if retiring is None else {lease.opened, retiring}
                done, _ = await asyncio.wait(
                    wait_for, timeout=_HANDOFF_TIMEOUT_S, return_when=asyncio.FIRST_COMPLETED
                )
                if not done:
                    self.conversation = None
                    self._reconcile()
                    raise TimeoutError("previous microphone operation incomplete")
            await lease.opened
        except AudioSourceOpenFailure, TimeoutError:
            raise
        except BaseException:
            await lease.close()
            raise
        return lease

    async def release_conversation(self, lease: _ConversationSource) -> None:
        if self.conversation is lease:
            self.conversation = None
            self._reconcile()
        await self.settle()

    def divert(self, lease: CommandMicrophone) -> None:
        self._held = self._reset = True
        self._boundary_at = time.monotonic()
        self.command = lease
        if self.conversation is not None and self._device_route(
            self.conversation.config
        ) != self._device_route(lease.config):
            lease.failed()
            return
        self._reconcile()
        if self.source is not None and not self._stopping and self._route is not None:
            lease.ready()

    def end_command(self, *, discard_held: bool) -> None:
        self.command = None
        self._held = discard_held
        self._reset = True
        self._boundary_at = time.monotonic()
        self._reconcile()

    def _reconcile(self) -> None:
        self.changed.set()
        desired = self.conversation or self.command
        if desired is None:
            if self._task is not None and not self._stopping:
                self._stopping = True
                if self.source is not None and self._task is not asyncio.current_task():
                    self._task.cancel()
            return
        if self._task is None:
            self._route = None
            self._generation += 1
            self._stopping = False
            self._task = start_lifecycle_task(
                self._scope, self._run(desired.config), name=f"device-{self._generation}"
            )
        elif self._route is not None and not self._stopping:
            self._opened()

    def _opened(self) -> None:
        lease = self.conversation
        if lease is not None and not lease.opened.done():
            lease.opened.set_result(None)

    def _fail(self, error: Exception) -> None:
        lease, self.conversation = self.conversation, None
        if lease is not None:
            if isinstance(error, AudioSourceOpenFailure):
                error = AudioSourceOpenFailure(lease, error.failure)
            lease.error = error
            if not lease.opened.done():
                lease.opened.set_exception(error)
            elif lease.pending is not None and not lease.pending.done():
                lease.pending.set_exception(error)
        if self.command is not None:
            self.command.failed()

    async def _close_source(self, source: AudioSource) -> None:
        async with self._close_lock:
            if self.source is source:
                await source.close()
                self.source = None

    async def _run(self, config: SelfCaptureSessionConfig) -> None:
        try:
            if self.source is not None:
                await self._close_source(self.source)
            if self._stopping:
                return
            async with self.opening():
                self.source = await run_owned_thread_call(partial(self.open_device, config))
            if self._stopping:
                return
            self._route = self._device_route(config)
            self._opened()
            if self.command is not None:
                self.command.ready()
            async for frame in self.source.frames():
                started_at = (
                    frame.capture.source_start_monotonic_s if frame.capture else time.monotonic()
                )
                while (
                    not self._held
                    and self.conversation is not None
                    and (self.conversation.pending is None or self.conversation.pending.done())
                ):
                    self.changed.clear()
                    await self.changed.wait()
                if self._stopping:
                    return
                span = frame.capture
                if started_at < self._boundary_at:
                    continue
                if self._held:
                    if self.command is not None:
                        self.command.frame(frame)
                        if self._stopping:
                            return
                elif (lease := self.conversation) is not None:
                    if self._reset:
                        loss = (
                            frame.discontinuity_before
                            or (span.discontinuity_before if span else None)
                            or AudioCaptureDiscontinuity(
                                "unknown_loss", self._boundary_at, command_pause=True
                            )
                        )
                        frame = replace(
                            frame,
                            discontinuity_before=loss,
                            capture=replace(span, discontinuity_before=loss) if span else None,
                        )
                        self._reset = False
                    lease.pending.set_result(frame)
            if not self._stopping:
                self._fail(RuntimeError("microphone input ended"))
        except asyncio.CancelledError:
            if not self._stopping:
                raise
        except AudioSourceOpenFailure as exc:
            self.source = exc.source
            self._fail(exc)
        except Exception as exc:
            self._fail(exc)
        finally:
            await self._finish_device()

    async def _finish_device(self) -> None:
        self._stopping = True
        try:
            if self.source is not None:
                await self._close_source(self.source)
        except Exception as exc:
            self._fail(AudioSourceOpenFailure(self.source, exc))
            raise
        finally:
            self._task = None
            self._route = None
            self._stopping = False
            if self.source is None:
                self._reconcile()

    async def settle(self) -> None:
        if self._task is None and self.source is not None:
            self._stopping = True
            self._task = start_lifecycle_task(
                self._scope, self._finish_device(), name="device-close"
            )
        if self._stopping and (task := self._task) is not None:
            done, _ = await asyncio.wait({task}, timeout=_HANDOFF_TIMEOUT_S)
            if not done:
                raise TimeoutError("microphone cleanup incomplete")
            task.result()
