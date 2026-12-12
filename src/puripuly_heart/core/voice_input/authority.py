from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Literal

_NATIVE_HOLD_MS = 6_000
_TRANSPORT_GRACE_MS = 250


def _clock_ms() -> int:
    return perf_counter_ns() // 1_000_000


CaptureEventKind = Literal[
    "candidate", "admitted", "ready", "released", "cancelled", "rearmed", "lost"
]


@dataclass(frozen=True, slots=True)
class VoiceInputIdentity:
    session: str
    epoch: int
    turn: int


@dataclass(frozen=True, slots=True)
class VoiceInputEvent:
    """Ordered capture handoff on the application loop; lost revokes the entire epoch."""

    kind: CaptureEventKind
    identity: VoiceInputIdentity
    seq: int
    ms: int
    reason: str | None = None
    can_seal: bool = False

    def status(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "session": self.identity.session,
            "epoch": self.identity.epoch,
            "turn": self.identity.turn,
            "seq": self.seq,
            "ms": self.ms,
            "reason": self.reason,
            "can_seal": self.can_seal,
        }


VoiceInputSink = Callable[[VoiceInputEvent], None]


class FrameError(ValueError):
    pass


class InputSession:
    def __init__(
        self,
        session: str,
        hand: str,
        sink: VoiceInputSink | None,
        *,
        on_retired: Callable[[str], None] | None = None,
    ) -> None:
        self.session = session
        self.hand = hand
        self.sink = sink
        self._on_retired = on_retired
        self.startup = asyncio.Event()
        self._loop = asyncio.get_running_loop()
        self.stopped = self._loop.create_future()
        self._clock_origin_ms = self._candidate_ms = 0
        self._turn_timer: asyncio.TimerHandle | None = None
        self._capture_available_at: int | None = None
        self.state = "starting"
        self.reason: str | None = None
        self.seq = self.ms = self.epoch = self.turn = self.last_epoch = 0
        self.worker_running = self.available = self.ready = False
        self.last_terminal: VoiceInputEvent | None = None
        self.last_loss: VoiceInputEvent | None = None

    @property
    def capture_available(self) -> bool:
        return self._capture_available_at is not None

    def _turn_remaining_ms(self) -> int:
        return (
            self._clock_origin_ms
            + self._candidate_ms
            + _NATIVE_HOLD_MS
            + _TRANSPORT_GRACE_MS
            - _clock_ms()
        )

    def _schedule_turn_expiry(self) -> None:
        remaining = self._turn_remaining_ms()
        if remaining <= 0:
            self.retire("turn_timeout")
        else:
            self._turn_timer = self._loop.call_later(remaining / 1000, self._schedule_turn_expiry)

    def _clear_turn_timer(self) -> None:
        if self._turn_timer is not None:
            self._turn_timer.cancel()
            self._turn_timer = None

    def expire_overdue_turn(self) -> bool:
        if self._turn_timer is not None and self._turn_remaining_ms() <= 0:
            self.retire("turn_timeout")
            return True
        return False

    def retire(self, reason: str) -> None:
        if self.stopped.done():
            return
        self._clear_turn_timer()
        active_epoch = self.available
        self.stopped.set_result(None)
        self.state, self.reason = "failed", reason
        self.worker_running = self.available = self.ready = False
        self._capture_available_at = None
        if active_epoch:
            self._notify("lost", turn=0, reason=reason)
        if self._on_retired is not None:
            self._on_retired(self.session)

    def _notify(
        self,
        kind: CaptureEventKind,
        *,
        turn: int | None = None,
        reason: str | None = None,
        can_seal: bool = False,
    ) -> None:
        if self.sink is None and kind not in ("released", "cancelled", "lost"):
            return
        identity = VoiceInputIdentity(self.session, self.epoch, self.turn if turn is None else turn)
        event = VoiceInputEvent(kind, identity, self.seq, self.ms, reason, can_seal)
        if kind in ("released", "cancelled"):
            self.last_terminal = event
        elif kind == "lost":
            self.last_loss = event
        if self.sink is None:
            return
        try:
            self.sink(event)
        except Exception:
            self.retire("capture_handoff_failed")

    def acknowledge_capture(
        self, identity: VoiceInputIdentity, *, microphone_available: bool, buffer_available: bool
    ) -> bool:
        if (
            self.expire_overdue_turn()
            or self.sink is None
            or self.state not in ("candidate", "admitted")
            or identity != VoiceInputIdentity(self.session, self.epoch, self.turn)
        ):
            return False
        if microphone_available is not True or buffer_available is not True:
            self._capture_available_at = None
        elif self._capture_available_at is None:
            self._capture_available_at = _clock_ms()
        self._update_ready()
        return not self.stopped.done()

    def _update_ready(self) -> None:
        if self.expire_overdue_turn():
            return
        ready = self.state == "admitted" and self.capture_available
        if ready != self.ready:
            self.ready = ready
            if ready:
                self._notify("ready")

    def accept(self, line: bytes) -> None:
        if self.stopped.done():
            return
        if not line.endswith(b"\n"):
            raise FrameError("invalid_frame")
        try:
            data = json.loads(line.decode("utf-8"))
        except ValueError, RecursionError:
            raise FrameError("invalid_frame") from None
        if not isinstance(data, dict) or any(
            type(data.get(key)) is not int or data[key] < 0
            for key in ("v", "seq", "ms", "epoch", "turn")
        ):
            raise FrameError("invalid_frame")
        if data["v"] != 1:
            raise FrameError("protocol_version")
        if data.get("session") != self.session:
            raise FrameError("session_mismatch")
        if data["seq"] != self.seq + 1:
            raise FrameError("sequence_gap")
        if data["ms"] < self.ms:
            raise FrameError("time_regressed")

        kind, epoch, turn = data.get("kind"), data["epoch"], data["turn"]
        reason = data.get("reason")
        same_turn = self.available and epoch == self.epoch and turn == self.turn
        opening_epoch = False
        match kind:
            case "started":
                valid = self.state == "starting" and epoch == turn == 0
            case "waiting":
                valid = self.state in ("started", "waiting", "lost") and epoch == turn == 0
                valid &= reason in ("runtime", "tracking", "input", "neutral")
            case "rearmed":
                opening_epoch = (
                    self.state in ("started", "waiting", "lost")
                    and epoch == self.last_epoch + 1
                    and turn == 0
                )
                valid = opening_epoch or (same_turn and self.state in ("released", "cancelled"))
            case "candidate":
                valid = self.state == "rearmed" and epoch == self.epoch and turn == self.turn + 1
            case "admitted":
                valid = same_turn and self.state == "candidate"
            case "released":
                valid = same_turn and self.state == "admitted"
            case "cancelled":
                valid = same_turn and self.state in ("candidate", "admitted")
                valid &= reason in ("brush", "outside", "tracking", "input", "limit")
                valid &= reason != "brush" or self.state == "candidate"
            case "lost":
                valid = self.available and epoch == self.epoch and turn == 0
                valid &= reason in ("runtime", "tracking", "input")
            case _:
                valid = False
        if not valid or (kind not in ("waiting", "cancelled", "lost") and reason is not None):
            raise FrameError("invalid_transition")

        if kind == "started":
            clock_ms = data.get("clock_ms")
            if type(clock_ms) is not int or clock_ms < data["ms"]:
                raise FrameError("invalid_clock")
        elif "clock_ms" in data:
            raise FrameError("invalid_clock")
        else:
            clock_ms = self._clock_origin_ms + data["ms"]
        lag_ms = _clock_ms() - clock_ms
        if lag_ms < -1:
            raise FrameError("invalid_clock")
        if self.expire_overdue_turn():
            return
        if kind in ("admitted", "released") and data["ms"] - self._candidate_ms >= _NATIVE_HOLD_MS:
            self.retire("turn_timeout")
            return
        if kind in ("candidate", "admitted", "released") and lag_ms > _TRANSPORT_GRACE_MS:
            self.retire("stale_input")
            return
        can_seal = (
            kind == "released"
            and self.ready
            and self._capture_available_at is not None
            and self._capture_available_at <= clock_ms
        )
        self.seq, self.ms = data["seq"], data["ms"]
        self.state, self.reason, self.epoch, self.turn = kind, reason, epoch, turn
        if opening_epoch:
            self.last_epoch = epoch
            self.available = True
        if kind == "lost":
            self.available = False
        if kind != "admitted":
            self._capture_available_at = None
            self.ready = False
        if kind == "candidate":
            self._candidate_ms = self.ms
            self._schedule_turn_expiry()
            if self.stopped.done():
                return
        elif kind != "admitted":
            self._clear_turn_timer()
        if kind == "started":
            self._clock_origin_ms = clock_ms - self.ms
            self.worker_running = True
            self.startup.set()
        elif kind != "waiting":
            self._notify(kind, reason=reason, can_seal=can_seal)
            if kind == "admitted":
                self._update_ready()
