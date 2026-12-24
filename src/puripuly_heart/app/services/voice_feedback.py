from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

logger = logging.getLogger(__name__)

Cue = Literal["ready", "applied", "turned_off", "check"]
Localize = Callable[..., str]

DELIBERATE_CANCEL_REASONS = frozenset({"outside"})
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
PENDING_NOTICE_DELAY_S = 1.0
READY_NOTICE_TTL_S = 8.0
PENDING_NOTICE_TTL_S = 20.0
CANCEL_NOTICE_TTL_S = 1.5
OUTCOME_NOTICE_TTL_S = 4.0
STATUS_NOTICE_TTL_S = 3.0
_SUCCESS = frozenset({"applied", "noop"})
_EXPLAINED_DECISIONS = frozenset({"classification_refused", "connect_voice_classifier"})
_LANGUAGE_INTENTS = frozenset(
    {"set_lang_both", "set_self_target", "set_peer_source", "set_peer_auto", "set_self_dst2"}
)


@dataclass(frozen=True, slots=True)
class Feedback:
    cue: Cue | None
    notice: str | None
    ttl_s: float = OUTCOME_NOTICE_TTL_S


class NoticeSink(Protocol):
    def private_notice_available(self) -> bool: ...

    def show_private_notice(self, text: str, *, ttl_s: float) -> None: ...

    def clear_private_notice(self) -> None: ...


def reason_text(reason: object, localize: Localize) -> str:
    return localize(
        f"voice.feedback.reason.{reason}", default=localize("voice.feedback.reason.default")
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
            lines.append(GoalLine(subject, status, row.get("reason"), effect))
    return tuple(lines)


def _used_current_settings(receipt: Mapping[str, object], lines: Sequence[GoalLine]) -> bool:
    return any(line.status in _SUCCESS for line in lines) and any(
        row["intent"] == "apply_preset" and row.get("status") not in _SUCCESS
        for row in receipt.get("goals", ())
    )


def outcome_summary(receipt: Mapping[str, object], localize: Localize) -> str:
    lines = receipt_lines(receipt, localize)
    effects = [line.text for line in lines if line.status == "applied"]
    problems = [line for line in lines if line.status not in _SUCCESS]
    parts = effects[:2]
    if problems:
        problem = problems[0]
        parts.append(
            localize(
                "voice.feedback.blocked",
                item=problem.text,
                reason=reason_text(problem.reason, localize),
            )
        )
    if _used_current_settings(receipt, lines):
        parts.append(localize("voice.feedback.using_current"))
    if not parts:
        status = receipt.get("status")
        if status in _SUCCESS:
            return localize("voice.feedback.done" if status == "applied" else "voice.feedback.noop")
        return reason_text(receipt.get("reason"), localize)
    return " · ".join(parts)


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


def _status_only(receipt: Mapping[str, object]) -> Mapping[str, object] | None:
    goals = receipt.get("goals") or ()
    if goals and all(row["intent"] == "status" for row in goals):
        observation = goals[0].get("observation")
        return observation if isinstance(observation, Mapping) else {}
    return None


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
    observation = _status_only(receipt)
    if observation and status == "applied":
        return VoiceResult(
            tuple(ResultLine(text, "fact") for text in status_parts(observation, localize))
        )
    goals = receipt_lines(receipt, localize)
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
    return VoiceResult(
        tuple(
            (
                ResultLine(goal.text, goal.status)
                if goal.status in _SUCCESS
                else ResultLine(goal.subject, "failed", _known_reason(goal.reason, localize))
            )
            for goal in goals
        ),
        note,
    )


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
        return VoiceResult((ResultLine(localize("voice.feedback.not_understood"), "failed", why),))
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


def execution_feedback(
    receipt: Mapping[str, object], *, line_visible: bool, localize: Localize
) -> Feedback:
    status = receipt.get("status")
    reason = receipt.get("reason")
    if status == "cancelled" and reason in SILENT_TERMINATION_REASONS:
        return Feedback(None, None)
    observation = _status_only(receipt)
    if observation is not None and status == "applied":
        if line_visible:
            notice = " · ".join(status_parts(observation, localize))
            return Feedback(None, notice, STATUS_NOTICE_TTL_S)
        return Feedback("check", None)
    text = outcome_summary(receipt, localize) if line_visible else None
    return Feedback(_done_cue(receipt) if status in _SUCCESS else "check", text)


def capture_feedback(
    event: Mapping[str, object], *, line_visible: bool, localize: Localize
) -> Feedback | None:
    kind = event.get("kind")
    reason = event.get("reason")
    if kind == "capture_ready":
        return Feedback(
            "ready",
            localize("voice.feedback.listening") if line_visible else None,
            READY_NOTICE_TTL_S,
        )
    if kind == "cancelled" and reason in SILENT_TERMINATION_REASONS:
        if reason in DELIBERATE_CANCEL_REASONS and line_visible:
            return Feedback(None, localize("voice.feedback.canceled"), CANCEL_NOTICE_TTL_S)
        return Feedback(None, None)
    if kind in {"cancelled", "failed"}:
        return Feedback(
            "check", reason_text(reason, localize) if line_visible else None, OUTCOME_NOTICE_TTL_S
        )
    if kind == "decision" and (
        reason == "input_lost" or event.get("status") in {"rejected", "unavailable"}
    ):
        return Feedback(
            "check", reason_text(reason, localize) if line_visible else None, OUTCOME_NOTICE_TTL_S
        )
    return None


class VoiceFeedbackOwner:

    def __init__(
        self,
        *,
        receipt: Callable[[str | None], dict | None],
        notices: NoticeSink | None,
        cues: Sequence[Callable[[Cue], None]],
        localize: Localize,
    ) -> None:
        self._receipt = receipt
        self._notices = notices
        self._cues = tuple(cues)
        self._localize = localize
        self._current: tuple[str, int, int] | None = None
        self._pending: asyncio.TimerHandle | None = None
        self._notice_shown = False

    def observe(self, event: dict) -> None:
        try:
            self._observe(event)
        except Exception:
            logger.exception("Voice feedback failed")

    def _line_visible(self) -> bool:
        return self._notices is not None and self._notices.private_notice_available()

    def _key(self, event: Mapping[str, object]) -> tuple[str, int, int] | None:
        session = event.get("session")
        if not isinstance(session, str):
            return None
        return session, int(event.get("epoch") or 0), int(event.get("turn") or 0)

    def _accept(self, key: tuple[str, int, int]) -> bool:
        current = self._current
        if current is not None and current[0] == key[0] and key[1:] < current[1:]:
            return False
        if key != current:
            self._cancel_pending()
        self._current = key
        return True

    def _observe(self, event: dict) -> None:
        key = self._key(event)
        kind = event.get("kind")
        brushed = kind == "cancelled" and event.get("reason") == "brush"
        if key is None or brushed or not self._accept(key):
            return
        if kind == "capture_ended":
            self._schedule_pending(key)
            return
        if kind == "execution":
            if not event.get("terminal"):
                return
            self._cancel_pending()
            receipt = self._receipt(event.get("operation_id")) or event
            self._deliver(
                execution_feedback(
                    receipt, line_visible=self._line_visible(), localize=self._localize
                )
            )
            return
        feedback = capture_feedback(
            event, line_visible=self._line_visible(), localize=self._localize
        )
        if feedback is None:
            return
        if kind != "capture_ready":
            self._cancel_pending()
        self._deliver(feedback)

    def _schedule_pending(self, key: tuple[str, int, int]) -> None:
        self._cancel_pending()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._pending = loop.call_later(PENDING_NOTICE_DELAY_S, self._show_pending, key)

    def _cancel_pending(self) -> None:
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None

    def _show_pending(self, key: tuple[str, int, int]) -> None:
        self._pending = None
        if self._current == key and self._line_visible():
            self._show(self._localize("voice.feedback.pending"), PENDING_NOTICE_TTL_S)

    def _deliver(self, feedback: Feedback) -> None:
        if feedback.cue is not None:
            for cue in self._cues:
                try:
                    cue(feedback.cue)
                except Exception:
                    logger.exception("Voice feedback cue failed")
        if feedback.notice:
            self._show(feedback.notice, feedback.ttl_s)
        elif self._notice_shown and self._notices is not None:
            self._notices.clear_private_notice()
            self._notice_shown = False

    def _show(self, text: str, ttl_s: float) -> None:
        if self._notices is None:
            return
        self._notices.show_private_notice(text, ttl_s=ttl_s)
        self._notice_shown = True
