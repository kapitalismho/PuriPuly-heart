from __future__ import annotations

from collections.abc import Mapping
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
    NONE = "none"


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


@dataclass(frozen=True, slots=True)
class CommandPlan:
    blocks: tuple[tuple[Operation, ...], ...]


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
    plan: CommandPlan | None = None


@dataclass(frozen=True, slots=True)
class VoiceDecisionOutcome:
    identity: VoiceInputIdentity
    result: DecisionResult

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


def _writes(op: Operation) -> Mapping[str, object]:
    match op.intent:
        case Intent.TOGGLE_ALL:
            return {c: v for c in CONTROLS if (v := getattr(op.argument, c)) != "keep"}
        case Intent.APPLY_PRESET:
            return dict.fromkeys(("preset", "self", "peer", "dst2"), op.argument)
        case Intent.SET_LANG_BOTH:
            return {"self": op.argument, "peer": op.argument}
        case Intent.SET_SELF_TARGET:
            return {"self": op.argument}
        case Intent.SET_PEER_SOURCE | Intent.SET_PEER_AUTO:
            return {"peer": op.argument}
        case Intent.SET_SELF_DST2:
            return {"dst2": op.argument}
        case _:
            return {op.intent.value.removeprefix("toggle_"): op.argument}


def validate_plan(blocks: tuple[tuple[Operation, ...], ...]) -> CommandPlan:
    if not 1 <= sum(map(len, blocks)) <= 5 or not all(blocks):
        raise RejectedDecision("invalid_size")
    for block in blocks:
        seen = {}
        for op in block:
            if op.intent is Intent.STATUS and len(block) != 1:
                raise RejectedDecision("status_boundary")
            writes = _writes(op)
            if any(k in seen and seen[k] != v for k, v in writes.items()):
                raise RejectedDecision("conflicting_block")
            seen.update(writes)
    return CommandPlan(blocks)


def decode_plan(value: object, context: DecisionContext) -> CommandPlan:
    if type(value) is not dict or value.keys() != {"blocks"} or type(value["blocks"]) is not list:
        raise RejectedDecision("invalid_shape")
    if not value["blocks"]:
        raise RejectedDecision("no_command")
    blocks = []
    for block in value["blocks"]:
        if type(block) is not list or not 1 <= len(block) <= 5 or len(blocks) >= 5:
            raise RejectedDecision("invalid_size")
        ops = []
        for row in block:
            if type(row) is not dict or row.keys() != {"intent", "argument"}:
                raise RejectedDecision("invalid_shape")
            ops.append(bind_operation(row["intent"], row["argument"], context))
        blocks.append(tuple(ops))
    return validate_plan(tuple(blocks))
