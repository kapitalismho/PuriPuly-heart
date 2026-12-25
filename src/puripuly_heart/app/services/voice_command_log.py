from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from puripuly_heart.core.voice_input.authority import VoiceInputIdentity
from puripuly_heart.core.voice_input.capture import VoiceCommandOutcome
from puripuly_heart.core.voice_input.decision import DecisionStatus, VoiceDecisionOutcome
from puripuly_heart.core.voice_input.recognition import CommandAudio

_KEPT_TURNS = 8
_STAGES = (
    ("speak_ms", "capture_ready", "capture_ended"),
    ("recognize_ms", "capture_ended", "transcript_ready"),
    ("decide_ms", "transcript_ready", "decision"),
    ("execute_ms", "decision", "execution"),
)


@dataclass(slots=True)
class _Turn:
    marks: dict[str, float] = field(default_factory=dict)
    heard: str | None = None
    audio: CommandAudio | None = None
    decision: VoiceDecisionOutcome | None = None


class VoiceCommandLog:
    def __init__(
        self,
        record: Callable[..., None],
        receipt: Callable[[str | None], dict | None],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._record = record
        self._receipt = receipt
        self._clock = clock
        self._turns: dict[VoiceInputIdentity, _Turn] = {}

    def _mark(self, identity: VoiceInputIdentity, stage: str) -> _Turn:
        turn = self._turns.setdefault(identity, _Turn())
        turn.marks[stage] = self._clock()
        while len(self._turns) > _KEPT_TURNS:
            del self._turns[next(iter(self._turns))]
        return turn

    def capture(self, outcome: VoiceCommandOutcome) -> None:
        if outcome.reason == "brush":
            self._turns.pop(outcome.identity, None)
            return
        turn = self._mark(outcome.identity, outcome.kind)
        turn.audio = outcome.audio or turn.audio
        turn.heard = outcome.text or turn.heard
        if outcome.kind in {"failed", "cancelled"}:
            self._write(outcome.identity, outcome.kind, outcome.reason)

    def decision(self, outcome: VoiceDecisionOutcome) -> None:
        self._mark(outcome.identity, "decision").decision = outcome
        if outcome.result.status is not DecisionStatus.ACCEPTED:
            self._write(outcome.identity, outcome.result.status.value, outcome.result.reason)

    def execution(self, event: Mapping[str, object]) -> None:
        if event.get("kind") != "execution" or not event.get("terminal"):
            return
        identity = VoiceInputIdentity(event["session"], event["epoch"], event["turn"])
        self._mark(identity, "execution")
        self._write(
            identity, event["status"], event.get("reason"), self._receipt(event["operation_id"])
        )

    def _write(
        self,
        identity: VoiceInputIdentity,
        result: object,
        reason: object,
        receipt: Mapping[str, object] | None = None,
    ) -> None:
        turn = self._turns.pop(identity)
        facts = [f"turn={identity.epoch}.{identity.turn}", f"result={result}"]
        if reason:
            facts.append(f"reason={reason}")
        if turn.decision is not None:
            if turn.decision.result.route:
                facts.append(f"decided_by={turn.decision.result.route}")
            if turn.decision.trials:
                facts.append(
                    "models="
                    + ",".join(
                        f"{t.route}:{t.outcome}:{t.duration_ms}ms" for t in turn.decision.trials
                    )
                )
        if receipt is not None:
            facts.append("goals=" + ",".join(map(_goal, receipt["goals"])))
            if receipt["omissions"]:
                facts.append("omitted=" + ",".join(receipt["omissions"]))
        for name, start, end in _STAGES:
            if start in turn.marks and end in turn.marks:
                facts.append(f"{name}={round((turn.marks[end] - turn.marks[start]) * 1000)}")
        if audio := turn.audio:
            facts.append(
                f"recognizer={audio.provider} audio_ms={audio.duration_ms}"
                f" level_db={audio.level_db} peak_db={audio.peak_db}"
            )
        self._record(heard=turn.heard, facts=" ".join(facts))


def _goal(row: Mapping[str, object]) -> str:
    argument = json.dumps(row.get("argument"), ensure_ascii=False, separators=(",", ":"))
    text = f"{row['intent']}({argument}):{row['status']}"
    return f"{text}:{row['reason']}" if row.get("reason") else text
