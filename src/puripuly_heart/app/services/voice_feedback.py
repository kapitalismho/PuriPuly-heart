from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

Cue = Literal["ready", "applied", "turned_off", "check"]
Localize = Callable[..., str]

SILENT_TERMINATION_REASONS = frozenset(
    {
        "outside",
        "brush",
        "superseded",
        "disabled",
        "hand_changed",
        "input_retired",
        "host_stopping",
    }
)
_SUCCESS = frozenset({"applied", "noop"})
_EXPLAINED_DECISIONS = frozenset({"classification_refused", "connect_voice_classifier"})
_LANGUAGE_INTENTS = frozenset(
    {"set_lang_both", "set_self_target", "set_peer_source", "set_peer_auto", "set_self_dst2"}
)


def _language(code: object, localize: Localize) -> str:
    return localize(f"language.{code}", default=str(code))


def _control_phrase(key: str, on: bool, localize: Localize) -> str:
    return localize(f"voice.feedback.control.{key}.{'on' if on else 'off'}")


def _goal_effect(row: Mapping[str, object], localize: Localize) -> str | None:
    intent = row["intent"]
    argument = row.get("argument")
    if intent == "apply_preset" and isinstance(argument, Mapping):
        return localize("voice.feedback.preset", slot=argument.get("slot"))
    if intent in {"set_lang_both", "set_self_target"}:
        return localize("voice.feedback.self_target", language=_language(argument, localize))
    if intent == "set_peer_source":
        return localize("voice.feedback.peer_source", language=_language(argument, localize))
    if intent == "set_peer_auto":
        return localize("voice.feedback.peer_auto")
    if intent == "set_self_dst2":
        if not argument:
            return localize("voice.feedback.second_target_off")
        return localize("voice.feedback.second_target", language=_language(argument, localize))
    return None


def _goal_subject(row: Mapping[str, object], localize: Localize) -> str:
    intent = row["intent"]
    if intent == "apply_preset" and isinstance(row.get("argument"), Mapping):
        return localize("voice.feedback.preset", slot=row["argument"].get("slot"))
    if intent in _LANGUAGE_INTENTS:
        return localize("voice.feedback.item.languages")
    return localize("voice.feedback.item.request")


@dataclass(frozen=True, slots=True)
class GoalLine:
    text: str
    status: str
    reason: str | None
    subject: str
    saved: bool = False


def receipt_lines(receipt: Mapping[str, object], localize: Localize) -> tuple[GoalLine, ...]:
    lines: list[GoalLine] = []
    for row in receipt.get("goals", ()):
        if row["intent"] == "status":
            continue
        facts = row.get("controls")
        if isinstance(facts, Mapping):
            for key, fact in facts.items():
                status = str(fact.get("status"))
                if status == "unattempted":
                    continue
                lines.append(
                    GoalLine(
                        _control_phrase(key, bool(fact.get("requested")), localize),
                        status,
                        fact.get("reason") if status not in _SUCCESS else None,
                        localize(f"voice.feedback.item.{key}"),
                        status == "degraded" and bool(fact.get("requested")),
                    )
                )
            continue
        status = str(row.get("status"))
        if status == "unattempted":
            continue
        subject = _goal_subject(row, localize)
        effect = _goal_effect(row, localize) or subject
        if status in _SUCCESS:
            lines.append(GoalLine(effect, status, None, effect))
        else:
            lines.append(GoalLine(subject, status, row.get("reason"), effect, status == "degraded"))
    return tuple(lines)


def _used_current_settings(receipt: Mapping[str, object], lines: Sequence[GoalLine]) -> bool:
    return any(line.status in _SUCCESS for line in lines) and any(
        row["intent"] == "apply_preset" and row.get("status") not in _SUCCESS
        for row in receipt.get("goals", ())
    )


def status_parts(observation: Mapping[str, object], localize: Localize) -> tuple[str, ...]:
    parts = []
    active = next(
        (
            preset["slot"]
            for preset in observation.get("presets", ())
            if preset.get("active") and preset.get("state") == "matching"
        ),
        None,
    )
    if active is not None:
        parts.append(localize("voice.feedback.preset", slot=active))
    languages = observation.get("languages") or {}
    if languages:
        parts.append(
            localize(
                "voice.feedback.status_languages",
                source=_language(languages.get("self_source"), localize),
                target=_language(languages.get("self_target"), localize),
            )
        )
    for key, state in (observation.get("controls") or {}).items():
        parts.append(_control_phrase(key, bool(state.get("effective")), localize))
    return tuple(parts)


def _observation(receipt: Mapping[str, object]) -> Mapping[str, object] | None:
    return next(
        (
            row["observation"]
            for row in receipt.get("goals", ())
            if row["intent"] == "status" and row.get("observation")
        ),
        None,
    )


@dataclass(frozen=True, slots=True)
class ResultLine:
    text: str
    kind: Literal["applied", "noop", "failed", "fact"]
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class VoiceResult:
    lines: tuple[ResultLine, ...]
    note: str | None = None


def _known_reason(reason: object, localize: Localize) -> str | None:
    return localize(f"voice.feedback.reason.{reason}", default="") or None


def _receipt_result(receipt: Mapping[str, object], localize: Localize) -> VoiceResult | None:
    status, reason = receipt.get("status"), receipt.get("reason")
    if status == "cancelled" and reason in SILENT_TERMINATION_REASONS:
        return None
    goals = receipt_lines(receipt, localize)
    observation = _observation(receipt)
    if observation and not goals and status == "applied":
        return VoiceResult(
            tuple(ResultLine(text, "fact") for text in status_parts(observation, localize))
        )
    if not goals:
        if status in _SUCCESS:
            key = "voice.feedback.done" if status == "applied" else "voice.feedback.noop"
            return VoiceResult((ResultLine(localize(key), status),))
        return VoiceResult((_failure(reason, localize),))
    note = None
    if _used_current_settings(receipt, goals):
        note = localize("voice.feedback.using_current")
    elif reason == "interpretation_omissions":
        note = _known_reason(reason, localize)
    lines = tuple(_goal_result(goal, localize) for goal in goals)
    if status not in _SUCCESS and note is None and all(line.kind != "failed" for line in lines):
        lines += (_failure(reason, localize),)
    return VoiceResult(lines, note)


def _goal_result(goal: GoalLine, localize: Localize) -> ResultLine:
    if goal.status in _SUCCESS:
        return ResultLine(goal.text, goal.status)
    reason = _known_reason(goal.reason, localize)
    if reason is None and goal.saved:
        reason = localize("voice.feedback.reason.runtime_not_converged")
    return ResultLine(goal.subject, "failed", reason)


def _failure(reason: object, localize: Localize) -> ResultLine:
    return ResultLine(
        _known_reason(reason, localize) or localize("voice.feedback.not_applied"), "failed"
    )


def voice_result(
    event: Mapping[str, object], receipt: Mapping[str, object] | None, localize: Localize
) -> VoiceResult | None:
    kind, reason = event.get("kind"), event.get("reason")
    if kind == "execution":
        return _receipt_result(receipt or event, localize)
    if kind == "decision" and reason != "input_lost":
        if event.get("status") not in {"rejected", "unavailable"}:
            return None
        why = _known_reason(reason, localize) if reason in _EXPLAINED_DECISIONS else None
        text = (
            "voice.feedback.reason.classifier_failed"
            if event["status"] == "unavailable"
            else "voice.feedback.not_understood"
        )
        return VoiceResult((ResultLine(localize(text), "failed", why),))
    if reason in SILENT_TERMINATION_REASONS:
        return None
    return VoiceResult((_failure(reason, localize),))


def _done_cue(receipt: Mapping[str, object]) -> Cue:
    requested: list[bool] = []
    for row in receipt.get("goals", ()):
        if row["intent"] == "status":
            continue
        controls = row.get("controls")
        if isinstance(controls, Mapping):
            requested.extend(bool(fact.get("requested")) for fact in controls.values())
        else:
            requested.append(row["intent"] != "set_self_dst2" or bool(row.get("argument")))
    return "applied" if not requested or any(requested) else "turned_off"


def execution_cue(receipt: Mapping[str, object]) -> Cue | None:
    status = receipt.get("status")
    if status == "cancelled" and receipt.get("reason") in SILENT_TERMINATION_REASONS:
        return None
    return _done_cue(receipt) if status in _SUCCESS else "check"


def capture_cue(event: Mapping[str, object]) -> Cue | None:
    kind, reason = event.get("kind"), event.get("reason")
    if kind == "capture_ready":
        return "ready"
    if kind in {"cancelled", "failed"}:
        return None if reason in SILENT_TERMINATION_REASONS else "check"
    if kind == "decision" and (
        reason == "input_lost" or event.get("status") in {"rejected", "unavailable"}
    ):
        return "check"
    return None


def status_text(observation: Mapping[str, object], localize: Localize) -> tuple[str, ...]:
    languages = observation.get("languages") or {}
    active = [
        localize(f"voice.feedback.item.{key}")
        for key, state in (observation.get("controls") or {}).items()
        if state.get("effective")
    ]
    return (
        localize(
            "voice.feedback.status_languages",
            source=_language(languages.get("self_source"), localize),
            target=_language(languages.get("self_target"), localize),
        ),
        (
            localize("voice.feedback.status_on", items=" · ".join(active))
            if active
            else localize("voice.feedback.status_all_off")
        ),
    )


def failure_text(
    event: Mapping[str, object], receipt: Mapping[str, object] | None, localize: Localize
) -> tuple[str, ...]:
    result = voice_result(event, receipt, localize)
    if result is None:
        return ()
    failed = next((line for line in result.lines if line.kind == "failed"), None)
    if failed is None:
        return (result.note,) if result.note else ()
    reason = failed.reason
    if reason is None and receipt is not None:
        subjects = {goal.subject for goal in receipt_lines(receipt, localize)}
        reason = localize("voice.feedback.not_applied") if failed.text in subjects else None
    text = (failed.text, reason) if reason else (failed.text,)
    return (" · ".join(text), result.note) if result.note else text


class VoiceFeedbackOwner:

    def __init__(
        self,
        *,
        receipt: Callable[[str | None], dict | None],
        show: Callable[[tuple[str, ...]], None],
        cues: Sequence[Callable[[Cue], None]],
        localize: Localize,
    ) -> None:
        self._receipt = receipt
        self._show = show
        self._cues = tuple(cues)
        self._localize = localize
        self._current: tuple[str, int, int] | None = None
        self._failures = 0
        self._shown = False

    def observe(self, event: dict) -> None:
        try:
            self._observe(event)
        except Exception:
            logger.exception("Voice feedback failed")

    def _key(self, event: Mapping[str, object]) -> tuple[str, int, int] | None:
        session = event.get("session")
        if not isinstance(session, str):
            return None
        return session, int(event.get("epoch") or 0), int(event.get("turn") or 0)

    def _accept(self, key: tuple[str, int, int]) -> bool:
        current = self._current
        if current is not None and current[0] == key[0] and key[1:] < current[1:]:
            return False
        self._current = key
        return True

    def _observe(self, event: dict) -> None:
        key = self._key(event)
        kind = event.get("kind")
        brushed = kind == "cancelled" and event.get("reason") == "brush"
        if key is None or brushed or not self._accept(key):
            return
        receipt: Mapping[str, object] | None = None
        if kind == "execution":
            if not event.get("terminal"):
                return
            receipt = self._receipt(event.get("operation_id")) or event
            cue = execution_cue(receipt)
        else:
            cue = capture_cue(event)
        if cue is None:
            return
        for play in self._cues:
            try:
                play(cue)
            except Exception:
                logger.exception("Voice feedback cue failed")
        self._write(self._text(cue, event, receipt))

    def _text(
        self, cue: Cue, event: Mapping[str, object], receipt: Mapping[str, object] | None
    ) -> tuple[str, ...]:
        if cue == "check":
            self._failures += 1
        elif cue != "ready":
            self._failures = 0
        observation = _observation(receipt) if receipt is not None else None
        if observation:
            return status_text(observation, self._localize)
        if cue == "check" and self._failures > 1:
            return failure_text(event, receipt, self._localize)
        return ()

    def _write(self, text: tuple[str, ...]) -> None:
        if text or self._shown:
            self._show(text)
            self._shown = bool(text)
