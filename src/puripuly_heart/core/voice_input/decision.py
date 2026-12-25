from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol

from puripuly_heart.core.language import SUPPORTED_LANGUAGES
from puripuly_heart.core.voice_input.authority import VoiceInputIdentity

MAX_TRANSCRIPT = 512
CONTROLS = ("talk", "listen", "translation", "captions")


class Intent(StrEnum):
    APPLY_PRESET = "apply_preset"
    SET_LANG_BOTH = "set_lang_both"
    SET_SELF_TARGET = "set_self_target"
    SET_PEER_SOURCE = "set_peer_source"
    SET_PEER_AUTO = "set_peer_auto"
    SET_SELF_DST2 = "set_self_dst2"
    TOGGLE_TALK = "toggle_talk"
    TOGGLE_LISTEN = "toggle_listen"
    TOGGLE_TRANSLATION = "toggle_translation"
    TOGGLE_CAPTIONS = "toggle_captions"
    TOGGLE_ALL = "toggle_all"
    STATUS = "status"


class RejectedDecision(ValueError):
    pass


class DecisionTransient(Exception):
    pass


class DecisionUnavailable(Exception):
    pass


@dataclass(frozen=True, slots=True)
class CatalogSlot:
    slot: int
    alias: str
    revision: int


@dataclass(frozen=True, slots=True)
class PresetRef:
    slot: int
    revision: int


type Coordinate = bool | Literal["keep"]


@dataclass(frozen=True, slots=True)
class AllPatch:
    talk: Coordinate
    listen: Coordinate
    translation: Coordinate
    captions: Coordinate


@dataclass(frozen=True, slots=True)
class Operation:
    intent: Intent
    argument: PresetRef | str | bool | AllPatch | None


class Omission(StrEnum):
    UNSUPPORTED = "unsupported"
    INVALID = "invalid"
    UNCLEAR = "unclear"


@dataclass(frozen=True, slots=True)
class DesiredSettings:
    goals: tuple[Operation, ...]
    omissions: tuple[Omission, ...] = ()


@dataclass(frozen=True, slots=True)
class DecisionContext:
    slots: tuple[CatalogSlot, ...]

    def aliases(self) -> dict[str, str]:
        return {str(s.slot): s.alias for s in self.slots}


class DecisionStatus(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    UNAVAILABLE = "unavailable"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class DecisionResult:
    status: DecisionStatus
    route: str | None = None
    reason: str | None = None
    settings: DesiredSettings | None = None


@dataclass(frozen=True, slots=True)
class RouteTrial:
    route: str
    outcome: str
    duration_ms: int


@dataclass(frozen=True, slots=True)
class VoiceDecisionOutcome:
    identity: VoiceInputIdentity
    result: DecisionResult
    trials: tuple[RouteTrial, ...] = ()

    def metadata(self) -> dict[str, object]:
        return {
            "kind": "decision",
            "session": self.identity.session,
            "epoch": self.identity.epoch,
            "turn": self.identity.turn,
            "status": self.result.status.value,
            "route": self.result.route,
            "reason": self.result.reason,
        }


class DecisionPort(Protocol):
    async def interpret(self, transcript: str) -> DecisionResult: ...


def valid_transcript(text: object) -> bool:
    return type(text) is str and 0 < len(text) <= MAX_TRANSCRIPT and bool(text.strip())


def bind_operation(intent: object, argument: object, context: DecisionContext) -> Operation:
    try:
        kind = Intent(intent)
    except TypeError, ValueError:
        raise RejectedDecision("unknown_intent") from None
    if kind is Intent.APPLY_PRESET and type(argument) is int and 1 <= argument <= 3:
        for entry in context.slots:
            if entry.slot == argument:
                return Operation(kind, PresetRef(entry.slot, entry.revision))
    elif kind is Intent.TOGGLE_ALL and type(argument) is dict and argument.keys() == set(CONTROLS):
        if all(type(v) is bool or v == "keep" for v in argument.values()) and any(
            type(v) is bool for v in argument.values()
        ):
            return Operation(kind, AllPatch(**argument))
    elif (
        kind.value.startswith("toggle_")
        and kind is not Intent.TOGGLE_ALL
        and type(argument) is bool
    ):
        return Operation(kind, argument)
    elif kind in {
        Intent.SET_SELF_TARGET,
        Intent.SET_PEER_SOURCE,
        Intent.SET_LANG_BOTH,
        Intent.SET_SELF_DST2,
    }:
        if type(argument) is str and argument in SUPPORTED_LANGUAGES:
            return Operation(kind, argument)
        if kind is Intent.SET_SELF_DST2 and argument is None:
            return Operation(kind, None)
    elif kind in {Intent.STATUS, Intent.SET_PEER_AUTO} and argument is None:
        return Operation(kind, None)
    raise RejectedDecision("invalid_operand")


_TARGETS = {
    Intent.TOGGLE_ALL: CONTROLS,
    Intent.SET_LANG_BOTH: ("self", "peer"),
    Intent.SET_SELF_TARGET: ("self",),
    Intent.SET_PEER_SOURCE: ("peer",),
    Intent.SET_PEER_AUTO: ("peer",),
}


def validate_goals(goals: tuple[Operation, ...]) -> None:
    if not goals:
        raise RejectedDecision("no_supported_goal")
    seen = set()
    for op in goals:
        targets = _TARGETS.get(op.intent) or (op.intent.value.removeprefix("toggle_"),)
        if not seen.isdisjoint(targets):
            raise RejectedDecision("conflicting_targets")
        seen.update(targets)


def make_settings(
    goals: tuple[Operation, ...], omissions: tuple[Omission, ...] = ()
) -> DesiredSettings:
    validate_goals(goals)
    return DesiredSettings(goals, omissions)
