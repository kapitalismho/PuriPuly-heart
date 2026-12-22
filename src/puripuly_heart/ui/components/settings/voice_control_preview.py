from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from puripuly_heart.ui.components.settings.voice_control_notice import examples


class VoicePreviewTarget(Protocol):
    def preview_voice_input(self, on: bool) -> None: ...

    def show_voice_input_event(
        self, event: dict, *, receipt: dict | None = None, heard: str | None = None
    ) -> None: ...


type _Step = tuple[dict, dict | None, int | None]


def _receipt(status: str, *goals: dict) -> dict:
    return {"status": status, "goals": goals}


def _controls(**facts: tuple[str, str | None]) -> dict:
    return {
        "intent": "toggle_all",
        "status": "applied",
        "controls": {
            key: {"requested": True, "status": status, "reason": reason}
            for key, (status, reason) in facts.items()
        },
    }


_LISTEN: _Step = ({"kind": "capture_ready"}, None, None)
_DONE = {"kind": "execution", "terminal": True}
_LANGUAGE = {"intent": "set_lang_both", "argument": "ja", "status": "applied"}
_STATUS = {
    "intent": "status",
    "status": "applied",
    "observation": {
        "presets": [{"slot": 1, "active": True, "state": "matching"}],
        "languages": {"self_source": "ko", "self_target": "ja"},
        "controls": {
            key: {"effective": key != "listen"}
            for key in ("talk", "listen", "translation", "captions")
        },
    },
}


def _preset(slot: int, status: str, reason: str | None = None) -> dict:
    return {
        "intent": "apply_preset",
        "argument": {"slot": slot},
        "status": status,
        "reason": reason,
    }


_STEPS: tuple[_Step, ...] = (
    _LISTEN,
    ({"kind": "capture_ended"}, None, None),
    (_DONE, _receipt("applied", _preset(2, "applied")), 0),
    _LISTEN,
    (
        _DONE,
        _receipt(
            "partial",
            _LANGUAGE,
            _controls(listen=("rejected", "desktop_peer_consent_required")),
        ),
        2,
    ),
    (
        _DONE,
        _receipt(
            "applied",
            _preset(1, "applied"),
            _controls(
                talk=("noop", None),
                listen=("applied", None),
                translation=("applied", None),
                captions=("applied", None),
            ),
        ),
        3,
    ),
    (
        _DONE,
        _receipt(
            "partial",
            _preset(3, "rejected", "empty_preset"),
            _controls(captions=("applied", None)),
        ),
        1,
    ),
    (_DONE, _receipt("applied", _STATUS), None),
    ({"kind": "decision", "status": "rejected", "reason": "no_intent"}, None, 1),
    (
        {"kind": "decision", "status": "unavailable", "reason": "connect_voice_classifier"},
        None,
        1,
    ),
    ({"kind": "failed", "reason": "microphone_failed"}, None, None),
)


class VoiceControlPreview:
    def __init__(self, target: VoicePreviewTarget, *, on_finish: Callable[[], None]) -> None:
        self._target = target
        self._on_finish = on_finish
        self._step = 0

    def advance(self) -> None:
        if self._step == len(_STEPS):
            self._target.preview_voice_input(False)
            self._on_finish()
            return
        event, receipt, phrase = _STEPS[self._step]
        self._step += 1
        self._target.preview_voice_input(True)
        self._target.show_voice_input_event(
            {"session": "preview", "epoch": 0, "turn": self._step, **event},
            receipt=receipt,
            heard=examples()[phrase][0] if phrase is not None else None,
        )


__all__ = ["VoiceControlPreview", "VoicePreviewTarget"]
