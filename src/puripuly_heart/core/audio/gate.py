from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np


class MuteState(Protocol):
    muted: bool | None


class DirectCaptureGate:
    def __init__(self, gate: VrcMicAudioGate) -> None:
        self._gate = gate
        self.permitted = True
        self.can_prepare = False
        self.eligible_since: float | None = None
        self.on_close: Callable[[], None] | None = None
        self.on_prepare: Callable[[], None] | None = None
        self._remove_observer = gate._observe_direct_gate(self.sync)
        self.sync()

    def sync(self) -> None:
        muted = self._gate._mute_state(direct=True)
        permitted = self._gate._permits_capture(muted)
        if permitted != self.permitted:
            self.permitted = permitted
            if permitted:
                self.eligible_since = self._gate.monotonic()
            elif self.on_close is not None:
                self.on_close()
        can_prepare = muted is False
        if self.can_prepare != can_prepare:
            self.can_prepare = can_prepare
            if can_prepare and self.on_prepare is not None:
                self.on_prepare()

    def close(self) -> None:
        self.on_close = None
        self.on_prepare = None
        self._remove_observer()


@dataclass(slots=True)
class VrcMicAudioGate:
    state: MuteState
    enabled: bool = True
    receiver_active: bool = False
    initial_sync_grace_s: float = 1.0
    monotonic: Callable[[], float] = time.monotonic
    _sync_deadline: float | None = field(default=None, init=False)
    _direct_gate_observer: Callable[[], None] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self.reset()

    def set_receiver_active(self, active: bool) -> None:
        self.receiver_active = active
        self.reset()

    def reset(self) -> None:
        self._reset_sync_deadline()
        observer = self._direct_gate_observer
        if observer is not None:
            observer()

    def watch_direct_capture(self) -> DirectCaptureGate:
        return DirectCaptureGate(self)

    def _observe_direct_gate(self, observer: Callable[[], None]) -> Callable[[], None]:
        self._direct_gate_observer = observer
        observe_raw_mute = getattr(self.state, "observe_raw_mute", None)
        remove = observe_raw_mute(observer) if callable(observe_raw_mute) else None

        def unsubscribe() -> None:
            self._direct_gate_observer = None
            if remove is not None:
                remove()

        return unsubscribe

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        return chunk if self.permits_capture() else np.zeros_like(chunk)

    def permits_capture(self, *, direct: bool = False) -> bool:
        return self._permits_capture(self._mute_state(direct=direct))

    def _mute_state(self, *, direct: bool) -> bool | None:
        if not self.enabled or not self.receiver_active:
            return False
        muted = self.state.muted
        return getattr(self.state, "capture_muted", muted) if direct else muted

    def _permits_capture(self, muted: bool | None) -> bool:
        if muted is True:
            return False
        if muted is False:
            self._sync_deadline = None
            return True

        if self._sync_deadline is not None and self.monotonic() < self._sync_deadline:
            return False

        self._sync_deadline = None
        return True

    def _reset_sync_deadline(self) -> None:
        muted = getattr(self.state, "muted", None)
        if (
            self.enabled
            and self.receiver_active
            and muted is None
            and self.initial_sync_grace_s > 0
        ):
            self._sync_deadline = self.monotonic() + self.initial_sync_grace_s
            return
        self._sync_deadline = None
