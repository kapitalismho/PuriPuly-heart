from __future__ import annotations

from functools import partial

import pytest

from puripuly_heart.app.services.voice_feedback import (
    ResultLine,
    VoiceFeedbackOwner,
    execution_feedback,
    outcome_summary,
    voice_result,
)
from puripuly_heart.core.i18n import t_for_locale

localize = partial(t_for_locale, "en")


class Notices:
    def __init__(self, available: bool) -> None:
        self.available = available
        self.shown: list[str] = []
        self.cleared = 0

    def private_notice_available(self) -> bool:
        return self.available

    def show_private_notice(self, text: str, *, ttl_s: float) -> None:
        self.shown.append(text)

    def clear_private_notice(self) -> None:
        self.cleared += 1


def _execution(status, goals, *, turn=1, reason=None):
    return {
        "kind": "execution",
        "terminal": True,
        "session": "s",
        "epoch": 1,
        "turn": turn,
        "operation_id": None,
        "status": status,
        "reason": reason,
        "goals": goals,
    }


PRESET_FAILED_LANGUAGE_APPLIED = [
    {
        "intent": "apply_preset",
        "argument": {"slot": 2},
        "status": "rejected",
        "reason": "invalid_snapshot_resave",
    },
    {"intent": "set_self_target", "argument": "ja", "status": "applied"},
    {
        "intent": "toggle_listen",
        "argument": True,
        "status": "applied",
        "controls": {"listen": {"status": "applied", "requested": True}},
    },
]


def test_partial_preset_failure_names_effects_blocker_and_fallback() -> None:
    receipt = _execution("partial", PRESET_FAILED_LANGUAGE_APPLIED)
    summary = outcome_summary(receipt, localize)
    assert summary.startswith("Speaking Japanese · Listen on · Preset 2: ")
    assert summary.endswith(" · using current settings")
    hidden = execution_feedback(receipt, line_visible=False, localize=localize)
    assert hidden.cue == "check" and hidden.notice is None


def test_noop_items_are_not_reported_as_effects() -> None:
    preset = {"intent": "apply_preset", "argument": {"slot": 2}, "status": "noop"}
    noop = outcome_summary(_execution("noop", [preset]), localize)
    assert noop == localize("voice.feedback.noop")
    blocked = {
        "intent": "toggle_listen",
        "argument": True,
        "status": "rejected",
        "controls": {
            "listen": {
                "status": "rejected",
                "requested": True,
                "reason": "desktop_peer_consent_required",
            }
        },
    }
    partial_summary = outcome_summary(_execution("partial", [preset, blocked]), localize)
    assert "Preset 2" not in partial_summary
    assert partial_summary.startswith("Listen on")
    failed_preset = {**preset, "status": "rejected", "reason": "invalid_snapshot_resave"}
    listen_already_on = {
        "intent": "toggle_listen",
        "argument": True,
        "status": "noop",
        "controls": {"listen": {"status": "noop", "requested": True}},
    }
    fallback = outcome_summary(_execution("partial", [failed_preset, listen_already_on]), localize)
    assert fallback.startswith("Preset 2: ")
    assert fallback.endswith(" · using current settings")


def test_settings_result_names_what_failed_without_sending_the_user_to_the_desktop() -> None:
    receipt = _execution("partial", PRESET_FAILED_LANGUAGE_APPLIED)
    result = voice_result(receipt, None, localize)
    assert result.lines[0] == ResultLine("Preset 2", "failed", "save the preset again")
    assert [line.kind for line in result.lines] == ["failed", "applied", "applied"]
    assert result.note == "using current settings"

    listen = {
        "intent": "toggle_listen",
        "argument": True,
        "status": "failed",
        "controls": {
            "listen": {"status": "failed", "requested": True, "reason": "capture_not_converged"}
        },
    }
    unknown = voice_result(_execution("failed", [listen]), None, localize)
    assert unknown.lines == (ResultLine("Listen", "failed"),)

    empty = voice_result(
        _execution("rejected", [], reason="slot_revision_conflict"), None, localize
    )
    assert empty.lines == (ResultLine("Not applied", "failed"),)


def test_settings_result_stays_quiet_for_deliberate_cancels_and_explains_missing_keys() -> None:
    event = {"session": "s", "epoch": 1, "turn": 1}
    assert voice_result({**event, "kind": "cancelled", "reason": "outside"}, None, localize) is None
    assert voice_result(_execution("cancelled", [], reason="superseded"), None, localize) is None
    decision = {**event, "kind": "decision", "status": "unavailable"}
    missing = voice_result({**decision, "reason": "connect_voice_classifier"}, None, localize)
    assert missing.lines[0].reason == "needs an OpenRouter or Gemini key"
    unclear = voice_result({**decision, "reason": "no_intent"}, None, localize)
    assert unclear.lines == (ResultLine("Didn't get that", "failed"),)


def _toggle(key, requested, status="applied"):
    return {
        "intent": f"toggle_{key}",
        "argument": requested,
        "status": status,
        "controls": {key: {"status": status, "requested": requested}},
    }


@pytest.mark.parametrize(
    "status, goals, cue",
    [
        ("applied", [_toggle("talk", True)], "applied"),
        ("applied", [_toggle("talk", False)], "turned_off"),
        ("noop", [_toggle("talk", True, "noop")], "applied"),
        ("noop", [_toggle("talk", False, "noop")], "turned_off"),
        ("applied", [_toggle("talk", False), _toggle("listen", True)], "applied"),
        (
            "applied",
            [{"intent": "set_self_dst2", "argument": None, "status": "applied"}],
            "turned_off",
        ),
        (
            "applied",
            [{"intent": "set_self_dst2", "argument": "ja", "status": "applied"}],
            "applied",
        ),
        ("partial", [_toggle("talk", False), _toggle("listen", False, "failed")], "check"),
        ("failed", [_toggle("talk", False, "failed")], "check"),
    ],
)
def test_the_cue_tells_on_off_and_problems_apart_with_and_without_a_line(status, goals, cue):
    receipt = _execution(status, goals)
    for line_visible in (True, False):
        feedback = execution_feedback(receipt, line_visible=line_visible, localize=localize)
        assert feedback.cue == cue


def test_status_without_line_uses_check_cue_and_line_shows_summary() -> None:
    observation = {
        "presets": [{"slot": 1, "active": True, "state": "matching"}],
        "languages": {"self_source": "ko", "self_target": "en"},
        "controls": {"talk": {"effective": True}},
    }
    receipt = _execution("applied", [{"intent": "status", "observation": observation}])
    hidden = execution_feedback(receipt, line_visible=False, localize=localize)
    assert hidden.cue == "check" and hidden.notice is None
    shown = execution_feedback(receipt, line_visible=True, localize=localize)
    assert shown.cue is None
    assert shown.notice == "Preset 1 · Korean → English · Talk on"


def test_owner_ignores_older_turns_and_only_outside_cancel_is_spoken() -> None:
    notices = Notices(available=True)
    cues = []
    owner = VoiceFeedbackOwner(
        receipt=lambda _operation: None, notices=notices, cues=(cues.append,), localize=localize
    )
    owner.observe({"kind": "capture_ready", "session": "s", "epoch": 1, "turn": 2})
    owner.observe(_execution("applied", PRESET_FAILED_LANGUAGE_APPLIED, turn=1))
    assert cues == ["ready"] and notices.shown == ["Listening..."]

    owner.observe({"kind": "cancelled", "reason": "brush", "session": "s", "epoch": 1, "turn": 3})
    owner.observe(_execution("applied", [_toggle("talk", False)], turn=2))
    assert cues == ["ready", "turned_off"] and notices.shown[-1] == "Talk off"
    owner.observe({"kind": "cancelled", "reason": "outside", "session": "s", "epoch": 1, "turn": 3})
    assert notices.shown[-1] == "Canceled" and cues == ["ready", "turned_off"]

    notices.available = False
    owner.observe({"kind": "cancelled", "reason": "outside", "session": "s", "epoch": 1, "turn": 4})
    owner.observe(
        {"kind": "failed", "reason": "recognition_failed", "session": "s", "epoch": 1, "turn": 5}
    )
    assert notices.shown[-1] == "Canceled" and cues == ["ready", "turned_off", "check"]


def test_a_command_ended_by_lost_input_is_reported_but_a_deliberate_end_is_not() -> None:
    cues = []
    owner = VoiceFeedbackOwner(
        receipt=lambda _operation: None, notices=None, cues=(cues.append,), localize=localize
    )
    decision = {"kind": "decision", "status": "cancelled", "session": "s", "epoch": 1}
    owner.observe({**decision, "turn": 1, "reason": "input_retired"})
    owner.observe(_execution("cancelled", [], turn=2, reason="input_retired"))
    assert cues == []
    owner.observe({**decision, "turn": 3, "reason": "input_lost"})
    owner.observe(_execution("cancelled", [], turn=4, reason="input_lost"))
    assert cues == ["check", "check"]
