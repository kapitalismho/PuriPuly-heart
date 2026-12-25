from __future__ import annotations

from functools import partial

import pytest

from puripuly_heart.app.services.voice_feedback import (
    ResultLine,
    VoiceFeedbackOwner,
    execution_cue,
    failure_text,
    voice_result,
)
from puripuly_heart.core.i18n import t_for_locale

localize = partial(t_for_locale, "en")


class Rig:
    def __init__(self) -> None:
        self.shown: list[tuple[str, ...]] = []
        self.cues: list[str] = []
        self.owner = VoiceFeedbackOwner(
            receipt=lambda _operation: None,
            show=self.shown.append,
            cues=(self.cues.append,),
            localize=localize,
        )

    def capture(self, kind, turn, reason=None, **extra) -> None:
        self.owner.observe(
            {"kind": kind, "reason": reason, "session": "s", "epoch": 1, "turn": turn, **extra}
        )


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


def test_failure_text_names_the_failed_part_and_why_in_at_most_two_lines() -> None:
    preset = _execution("partial", PRESET_FAILED_LANGUAGE_APPLIED)
    assert failure_text(preset, preset, localize) == (
        "Preset 2 · save the preset again",
        "using current settings",
    )
    listen = _toggle("listen", True, "failed")
    unknown = _execution("failed", [listen])
    assert failure_text(unknown, unknown, localize) == ("Listen", "Not applied")
    listen["controls"]["listen"]["reason"] = "desktop_peer_consent_required"
    known = _execution("partial", [_toggle("talk", True), listen])
    assert failure_text(known, known, localize) == ("Listen", "needs consent on the desktop")
    empty = _execution("rejected", [], reason="slot_revision_conflict")
    assert failure_text(empty, empty, localize) == ("Not applied",)
    saved = {"intent": "set_self_target", "argument": "ja", "status": "degraded"}
    stalled = _execution("degraded", [{**saved, "reason": "translation_not_converged"}])
    assert failure_text(stalled, stalled, localize) == (
        "Speaking Japanese",
        "saved but not running",
    )
    still_on = _execution("degraded", [_toggle("talk", False, "degraded")])
    assert failure_text(still_on, still_on, localize) == ("Talk", "Not applied")
    waiting = {"intent": "set_self_target", "argument": "ja", "status": "unattempted"}
    stopped = _execution("cancelled", [_toggle("talk", False), waiting], reason="execution_timeout")
    assert failure_text(stopped, stopped, localize) == ("took too long",)
    unclear = {"kind": "decision", "status": "rejected", "reason": "no_intent"}
    assert failure_text(unclear, None, localize) == ("Didn't get that",)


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
    offline = voice_result({**decision, "reason": "temporary_provider_failure"}, None, localize)
    assert offline.lines == (ResultLine("couldn't interpret the request", "failed"),)
    unclear = voice_result({**decision, "status": "rejected"}, None, localize)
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
def test_the_cue_tells_on_off_and_problems_apart(status, goals, cue):
    assert execution_cue(_execution(status, goals)) == cue


@pytest.mark.parametrize(
    "talk, listen, second", [(True, True, "Talk · Listen on"), (False, False, "Everything off")]
)
def test_a_status_question_is_answered_in_text_until_the_next_command(talk, listen, second) -> None:
    answer = [("Korean → English", second)]
    rig = Rig()
    observation = {
        "presets": [{"slot": 1, "active": True, "state": "matching"}],
        "languages": {"self_source": "ko", "self_target": "en"},
        "controls": {
            "talk": {"effective": talk},
            "listen": {"effective": listen},
            "captions": {"effective": False},
        },
    }
    question = {"intent": "status", "observation": observation}
    rig.owner.observe(_execution("applied", [question]))
    assert rig.cues == ["applied"] and rig.shown == answer
    rig.capture("capture_ready", 2)
    rig.capture("capture_ready", 3)
    assert rig.shown[1:] == [()]
    rig.owner.observe(_execution("partial", [_toggle("listen", True, "failed"), question], turn=3))
    assert rig.cues[-1] == "check" and rig.shown[2:] == answer


def test_only_a_second_failure_in_a_row_writes_text_and_a_success_starts_over() -> None:
    rig = Rig()
    rejected = {"status": "rejected", "reason": "no_intent"}
    rig.capture("capture_ready", 1)
    rig.capture("decision", 1, **rejected)
    assert rig.shown == []
    rig.capture("capture_ready", 2)
    rig.capture("cancelled", 2, "outside")
    rig.capture("capture_ready", 3)
    rig.capture("failed", 3, "recognition_failed")
    assert rig.shown == [("speech recognition failed",)]
    rig.capture("capture_ready", 4)
    rig.owner.observe(_execution("applied", [_toggle("talk", True)], turn=4))
    rig.capture("decision", 5, **rejected)
    assert rig.shown[1:] == [()]
    rig.capture("decision", 6, **rejected)
    assert rig.shown[2:] == [("Didn't get that",)]


def test_older_turns_and_brushes_do_not_change_what_is_reported() -> None:
    rig = Rig()
    rig.capture("capture_ready", 2)
    rig.owner.observe(_execution("applied", PRESET_FAILED_LANGUAGE_APPLIED, turn=1))
    assert rig.cues == ["ready"]
    rig.capture("cancelled", 3, "brush")
    rig.owner.observe(_execution("applied", [_toggle("talk", False)], turn=2))
    rig.capture("cancelled", 3, "outside")
    assert rig.cues == ["ready", "turned_off"] and rig.shown == []


def test_a_command_ended_by_lost_input_is_reported_but_a_deliberate_end_is_not() -> None:
    rig = Rig()
    rig.capture("decision", 1, "input_retired", status="cancelled")
    rig.owner.observe(_execution("cancelled", [], turn=2, reason="input_retired"))
    assert rig.cues == []
    rig.capture("decision", 3, "input_lost", status="cancelled")
    rig.owner.observe(_execution("cancelled", [], turn=4, reason="input_lost"))
    assert rig.cues == ["check", "check"]
