from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from puripuly_heart.core.audio.format import AudioFrameF32
from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.local_asr.local_asr_provider_runtime import (
    LocalASRProviderRuntimePort,
    ProviderRuntimeBuildRequest,
)
from puripuly_heart.core.self_capture import SelfCaptureSessionConfig

from .authority import VoiceInputEvent, VoiceInputIdentity
from .microphone import CommandMicrophone, SharedMicrophone
from .recognition import CommandAudio, CommandRecording, recognize_command


@dataclass(frozen=True, slots=True)
class VoiceCommandOutcome:
    kind: Literal["capture_ready", "capture_ended", "cancelled", "transcript_ready", "failed"]
    identity: VoiceInputIdentity
    reason: str | None = None
    text: str | None = None
    audio: CommandAudio | None = field(default=None, compare=False)

    def metadata(self) -> dict[str, object]:
        return dict(
            kind=self.kind,
            reason=self.reason,
            session=self.identity.session,
            epoch=self.identity.epoch,
            turn=self.identity.turn,
        )


@dataclass(slots=True)
class _Turn:
    identity: VoiceInputIdentity
    request: ProviderRuntimeBuildRequest
    audio: CommandRecording
    admitted: bool = False
    ready: bool = False
    phase: str = "candidate"
    timer: asyncio.TimerHandle | None = None
    sealed_deadline: asyncio.TimerHandle | None = None


@dataclass(slots=True)
class VoiceCommandCapture:
    microphone: SharedMicrophone
    configuration: Callable[[], SelfCaptureSessionConfig]
    provider_request: Callable[[SelfCaptureSessionConfig, bool], ProviderRuntimeBuildRequest]
    runtime: Callable[[], LocalASRProviderRuntimePort | None]
    acknowledge: Callable[..., bool]
    observe: Callable[[VoiceCommandOutcome], None]
    _scope: LifecycleScope = field(
        default_factory=lambda: LifecycleScope("voice-command"), init=False
    )
    _turn: _Turn | None = field(default=None, init=False)
    _held: VoiceInputIdentity | None = field(default=None, init=False)
    _worker: asyncio.Task | None = field(default=None, init=False)
    _working: _Turn | None = field(default=None, init=False)
    last_command: dict[str, object] | None = field(default=None, init=False)

    def _emit(self, event: VoiceCommandOutcome) -> None:
        self.last_command = event.metadata()
        self.observe(event)

    def __call__(self, event: VoiceInputEvent) -> None:
        identity, kind = event.identity, event.kind
        turn = self._turn
        if kind == "lost":

            def matches(key):
                return key is not None and (key.session, key.epoch) == (
                    identity.session,
                    identity.epoch,
                )

            if turn is not None and matches(turn.identity):
                self._retire(turn, "cancelled", event.reason or "input_lost")
        elif kind == "rearmed":
            held = self._held
            if held is not None and (
                held == identity
                or (held.session == identity.session and identity.epoch > held.epoch)
            ):
                self._release()
        elif kind == "candidate":
            if turn is not None:
                self._retire(turn, "cancelled", "superseded")
            self._held = identity
            try:
                config = self.configuration()
                request = self.provider_request(config, False)
            except Exception:
                self.microphone.end_command(discard_held=True)
                self._emit(VoiceCommandOutcome("failed", identity, "configuration_unavailable"))
                return
            turn = self._turn = _Turn(
                identity, request, CommandRecording(config.target_sample_rate_hz)
            )
            self.microphone.divert(
                CommandMicrophone(
                    config,
                    lambda: self._ack(turn, True),
                    lambda frame: self._audio(turn, frame),
                    lambda: self._retire(turn, "failed", "microphone_failed"),
                )
            )
        elif kind == "released" and self._held == identity:
            if turn is not None and turn.identity == identity:
                if event.can_seal and turn.ready:
                    try:
                        turn.audio.seal()
                    except OverflowError:
                        self._retire(turn, "cancelled", "limit")
                        return
                    self._release()
                    turn.sealed_deadline = asyncio.get_running_loop().call_later(
                        90, self._retire, turn, "failed", "sealed_timeout"
                    )
                    self._emit(
                        VoiceCommandOutcome(
                            "capture_ended",
                            identity,
                            audio=turn.audio.measured(turn.request.provider_id),
                        )
                    )
                else:
                    self._retire(turn, "failed", "microphone_not_ready")
        elif turn is not None and turn.identity == identity:
            if kind == "admitted":
                turn.admitted = True
                self._deadline(turn, "startup", 60.0)
                self._start()
            elif kind == "ready":
                turn.ready = True
                self._emit(VoiceCommandOutcome("capture_ready", identity))
            elif kind == "cancelled":
                self._retire(turn, "cancelled", event.reason or "cancelled")

    def _ack(self, turn: _Turn, available: bool) -> None:
        if self._held == turn.identity:
            self.acknowledge(
                turn.identity, microphone_available=available, buffer_available=available
            )

    def _audio(self, turn: _Turn, frame: AudioFrameF32) -> None:
        if self._turn is turn:
            try:
                turn.audio.capture(frame)
            except OverflowError:
                self._retire(turn, "cancelled", "limit")
            except Exception:
                self._retire(turn, "failed", "microphone_interrupted")

    def session_ended(self, session: str) -> None:
        if self._held is not None and self._held.session == session:
            self._release()

    def _release(self) -> None:
        self._held = None
        self.microphone.end_command(discard_held=False)

    def _deadline(self, turn: _Turn, phase: str, seconds: float | None) -> None:
        turn.phase = phase
        if turn.timer is not None:
            turn.timer.cancel()
            turn.timer = None
        if seconds is not None and self._turn is turn:
            turn.timer = asyncio.get_running_loop().call_later(
                seconds, self._retire, turn, "failed", f"{phase}_timeout"
            )

    def _retire(self, turn: _Turn, kind: Literal["failed", "cancelled"], reason: str) -> None:
        if self._turn is not turn:
            return
        self._turn = None
        if turn.sealed_deadline is not None:
            turn.sealed_deadline.cancel()
        if turn.timer is not None:
            turn.timer.cancel()
        if (
            self._working is turn
            and turn.phase != "cleanup"
            and self._worker is not asyncio.current_task()
        ):
            self._worker.cancel()
        turn.audio.retire()
        if self._held == turn.identity:
            self.microphone.end_command(discard_held=True)
            self._ack(turn, False)
        self._emit(VoiceCommandOutcome(kind, turn.identity, reason))

    def _start(self) -> None:
        turn = self._turn
        if self._worker is None and turn is not None and turn.admitted:
            self._working = turn
            self._worker = start_lifecycle_task(
                self._scope,
                self._recognize(turn),
                name=f"{turn.identity.session}-{turn.identity.epoch}-{turn.identity.turn}",
            )
            self._worker.add_done_callback(self._settled)

    def _settled(self, _task) -> None:
        self._worker = self._working = None
        self._start()

    async def _recognize(self, turn: _Turn) -> None:
        try:
            runtime = self.runtime()
            if runtime is None:
                raise RuntimeError("recognition runtime unavailable")
            text = await recognize_command(
                runtime,
                turn.request,
                turn.audio,
                lambda phase, seconds: self._deadline(turn, phase, seconds),
                lambda: self._retire(turn, "cancelled", "provider_recovery"),
            )
        except asyncio.CancelledError:
            self._retire(turn, "cancelled", "recognition_interrupted")
            raise
        except Exception:
            self._retire(turn, "failed", "recognition_failed")
        else:
            if self._turn is turn and turn.audio.sealed:
                self._deadline(turn, "completed", None)
                if turn.sealed_deadline is not None:
                    turn.sealed_deadline.cancel()
                self._turn = None
                self._emit(VoiceCommandOutcome("transcript_ready", turn.identity, text=text))

    async def close(self) -> None:
        if self._turn is not None:
            self._retire(self._turn, "cancelled", "disabled")
        if self._held is not None:
            self._release()
        worker = self._worker
        if worker is not None:
            done, _ = await asyncio.wait({worker}, timeout=1.0)
            if worker not in done:
                raise TimeoutError("voice command cleanup incomplete")
        await self._scope.close()
        await self.microphone.settle()
