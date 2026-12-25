from __future__ import annotations

from puripuly_heart.app.services.voice_command_log import VoiceCommandLog
from puripuly_heart.core.voice_input.authority import VoiceInputIdentity
from puripuly_heart.core.voice_input.capture import VoiceCommandOutcome
from puripuly_heart.core.voice_input.decision import (
    DecisionResult,
    DecisionStatus,
    RouteTrial,
    VoiceDecisionOutcome,
)
from puripuly_heart.core.voice_input.recognition import CommandAudio


class Rig:
    def __init__(self) -> None:
        self.now = 0.0
        self.lines: list[tuple[str | None, str]] = []
        self.receipt: dict | None = None
        self.log = VoiceCommandLog(
            lambda *, heard, facts: self.lines.append((heard, facts)),
            lambda _operation: self.receipt,
            clock=lambda: self.now,
        )

    def capture(self, turn: int, at: float, kind: str, **facts) -> None:
        self.now = at
        self.log.capture(VoiceCommandOutcome(kind, VoiceInputIdentity("s", 1, turn), **facts))

    def speak(self, turn: int, text: str) -> None:
        self.capture(turn, 1.0, "capture_ready")
        self.capture(turn, 2.5, "capture_ended", audio=CommandAudio("soniox", 1700, -24.1, -6.0))
        self.capture(turn, 2.8, "transcript_ready", text=text)

    def decide(self, turn: int, at: float, result: DecisionResult, *trials: RouteTrial) -> None:
        self.now = at
        self.log.decision(VoiceDecisionOutcome(VoiceInputIdentity("s", 1, turn), result, trials))


def test_a_refused_command_shows_what_was_heard_and_which_models_were_asked() -> None:
    rig = Rig()
    rig.speak(3, "번역 껴 줘")
    rig.decide(
        3,
        5.6,
        DecisionResult(DecisionStatus.REJECTED, "gemini_decision", "nothing"),
        RouteTrial("openrouter_decider", "route_timeout", 2200),
        RouteTrial("gemini_decision", "nothing", 600),
    )
    assert rig.lines == [
        (
            "번역 껴 줘",
            "turn=1.3 result=rejected reason=nothing decided_by=gemini_decision"
            " models=openrouter_decider:route_timeout:2200ms,gemini_decision:nothing:600ms"
            " speak_ms=1500 recognize_ms=300 decide_ms=2800"
            " recognizer=soniox audio_ms=1700 level_db=-24.1 peak_db=-6.0",
        )
    ]


def test_an_accepted_command_is_written_once_with_each_goal_when_it_ends() -> None:
    rig = Rig()
    rig.speak(1, "번역 켜고 듣기 켜 줘")
    rig.decide(1, 2.8, DecisionResult(DecisionStatus.ACCEPTED, "local"))
    rig.receipt = {
        "goals": [
            {"intent": "toggle_translation", "argument": True, "status": "applied"},
            {
                "intent": "toggle_listen",
                "argument": True,
                "status": "failed",
                "reason": "desktop_peer_consent_required",
            },
        ],
        "omissions": ["unsupported"],
    }
    event = {
        "kind": "execution",
        "session": "s",
        "epoch": 1,
        "turn": 1,
        "operation_id": "op",
        "status": "pending",
        "terminal": False,
    }
    rig.log.execution(event)
    assert rig.lines == []
    rig.now = 3.0
    rig.log.execution({**event, "status": "partial", "terminal": True})
    [(heard, facts)] = rig.lines
    assert heard == "번역 켜고 듣기 켜 줘"
    assert facts.startswith(
        "turn=1.1 result=partial decided_by=local"
        " goals=toggle_translation(true):applied,"
        "toggle_listen(true):failed:desktop_peer_consent_required omitted=unsupported"
    )
    assert "execute_ms=200" in facts


def test_failed_recognition_is_written_and_a_brush_is_not() -> None:
    rig = Rig()
    rig.capture(1, 0.5, "cancelled", reason="brush")
    rig.capture(2, 1.0, "capture_ready")
    rig.capture(2, 1.4, "failed", reason="recognition_failed")
    assert rig.lines == [(None, "turn=1.2 result=failed reason=recognition_failed")]
