from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from puripuly_heart.app.ports.client_messages import Message, message
from puripuly_heart.app.ports.peer_sharing import PeerSharingParticipant, PeerSharingPresentation

PersonLink = Literal["none", "direct", "linked"]

_MAX_OTHERS = 3
_ROOM_MESSAGES = {
    "fifth_participant": "direct_link.room.crowded",
    "room_ineligible": "direct_link.room.ineligible",
    "roster_unknown": "direct_link.room.unknown",
}
_REASON_MESSAGES = {
    "listen_off": "direct_link.say.listen_off",
    "listen_unavailable": "direct_link.say.listen_unavailable",
    "receiver_saturated": "direct_link.say.game_audio",
    "receiver_unavailable": "direct_link.say.game_audio",
    "network_unavailable": "direct_link.say.network",
}
PASSING_MESSAGES = frozenset({"direct_link.waiting", "direct_link.say.not_together"})


@dataclass(frozen=True, slots=True)
class DirectLinkPerson:
    number: int
    name: str | None
    link: PersonLink
    palette_index: int | None = None
    note: Message | None = None


@dataclass(frozen=True, slots=True)
class DirectLinkGroup:
    people: tuple[DirectLinkPerson, ...] = ()
    can_invite: bool = False
    can_leave: bool = False
    say: Message | None = None
    blocked: Message | None = None
    asleep: bool = False


def direct_link_group(presentation: PeerSharingPresentation) -> DirectLinkGroup:
    if not presentation.active:
        return DirectLinkGroup(asleep=True)
    manual = presentation.mode == "manual"
    reason = presentation.fallback_reason
    if reason in _ROOM_MESSAGES:
        return DirectLinkGroup(blocked=message(_ROOM_MESSAGES[reason]), can_leave=manual)
    participants = presentation.participants
    alone = all(person.state == "absent" for person in participants)
    say = None
    if reason in _REASON_MESSAGES:
        say = message(_REASON_MESSAGES[reason])
    elif manual and reason == "roster_mismatch":
        say = message("direct_link.say.uninvited")
    elif reason == "not_together":
        say = message("direct_link.say.not_together")
    elif alone and (manual or participants):
        say = message("direct_link.waiting")
    return DirectLinkGroup(
        people=tuple(
            _person(
                person,
                direct=presentation.receive_route == "direct",
                quiet=alone or say is not None,
            )
            for person in participants
        ),
        can_invite=not participants or (manual and len(participants) < _MAX_OTHERS),
        can_leave=manual,
        say=say,
    )


def _person(person: PeerSharingParticipant, *, direct: bool, quiet: bool) -> DirectLinkPerson:
    note = None
    if not quiet and person.state != "connected":
        note = message(
            "direct_link.waiting" if person.state == "absent" else "direct_link.preparing"
        )
    return DirectLinkPerson(
        person.number,
        person.name,
        "none" if person.state == "absent" else "direct" if direct else "linked",
        person.palette_index,
        note,
    )


__all__ = ["PASSING_MESSAGES", "DirectLinkGroup", "DirectLinkPerson", "direct_link_group"]
