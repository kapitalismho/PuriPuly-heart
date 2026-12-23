from __future__ import annotations

import hashlib
import os
import re

from puripuly_heart.core.vrchat_scene_events import (
    IdlessPresence,
    InstanceTransition,
    LeftRoom,
    LocalPlayerInitialized,
    LoginChecked,
    PlayerJoined,
    PlayerLeft,
    UntrustedRoom,
    VrchatSceneEvent,
)

_ENVELOPE = re.compile(
    r"^(\d{4}\.\d{2}\.\d{2} \d{2}:\d{2}:\d{2} (?:Log|Warning|Error|Debug)\s+-\s+)\[Behaviour\] ?"
)

_JOINED_VERB = "OnPlayerJoined "
_LEFT_VERB = "OnPlayerLeft "
_LEFT_ROOM_VERB = "OnLeftRoom"
_LEFT_ROOM_NOTICE_VERB = "OnPlayerLeftRoom"
_ENTERING_VERB = "Entering Room:"
_JOINING_WORLD_VERB = "Joining wrld_"
_INITIALIZED_PREFIX = 'Initialized PlayerAPI "'
_IS_LOCAL_SUFFIX = '" is local'
_USER_ID = re.compile(r"^usr_[A-Za-z0-9\-]+$")
_UUID = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
_LOCATION = re.compile(rf"wrld_{_UUID}:[0-9]+(?:~[A-Za-z0-9_-]+(?:\([A-Za-z0-9_-]+\))?)*")
_ACCESS = re.compile(rf"(friends|hidden|private)\(usr_{_UUID}\)")
_MEMBER = re.compile(rf"usr_{_UUID}")
_METADATA = re.compile(r"(region|nonce)\([a-zA-Z0-9_-]+\)")
_LOGIN = re.compile(r"(?:performing )?post login checks for ", re.IGNORECASE)
_NAME_SALT = os.urandom(32)


def _name_key(name: str) -> bytes | None:
    if not name or "\ufffd" in name:
        return None
    return hashlib.blake2b(name.encode("utf-8"), key=_NAME_SALT, digest_size=32).digest()


def _joining(instance: str) -> InstanceTransition:
    if _LOCATION.fullmatch(instance) is None:
        return InstanceTransition()
    access = None
    modifiers: set[str] = set()
    for token in instance.split("~")[1:]:
        match = _ACCESS.fullmatch(token)
        if match and access is None:
            access = match[1]
            continue
        metadata = _METADATA.fullmatch(token)
        modifier = metadata[1] if metadata else token
        if (not metadata and token != "canRequestInvite") or modifier in modifiers:
            return InstanceTransition(instance=instance)
        modifiers.add(modifier)
    eligible = access is not None and ("canRequestInvite" not in modifiers or access == "private")
    return InstanceTransition(instance=instance, eligible=eligible)


def parse_vrchat_scene_line(line: str, *, include_room: bool = False) -> VrchatSceneEvent | None:
    if not isinstance(line, str) or not line:
        return None
    envelope = _ENVELOPE.match(line)
    if envelope is None:
        return None
    payload = line[envelope.end() :]
    if payload.startswith(_ENTERING_VERB):
        return InstanceTransition(entering=include_room)
    if payload.startswith(_JOINING_WORLD_VERB):
        if include_room:
            return _joining(payload.removeprefix("Joining "))
        return InstanceTransition()
    if payload == _LEFT_ROOM_VERB:
        return LeftRoom()
    if payload == _LEFT_ROOM_NOTICE_VERB:
        return None
    if payload.startswith(_LEFT_ROOM_NOTICE_VERB):
        return IdlessPresence()
    if payload.startswith(_JOINED_VERB):
        user_id = _user_id_after(payload, len(_JOINED_VERB))
        if user_id is None:
            return IdlessPresence()
        name_key = name = None
        if include_room and _MEMBER.fullmatch(user_id):
            spoken = payload[len(_JOINED_VERB) : -(len(user_id) + 3)]
            name_key = _name_key(spoken)
            name = spoken.strip() or None if name_key is not None else None
        return PlayerJoined(user_id=user_id, name_key=name_key, name=name)
    if payload.startswith(_LEFT_VERB):
        user_id = _user_id_after(payload, len(_LEFT_VERB))
        if user_id is None:
            return IdlessPresence()
        return PlayerLeft(user_id=user_id)
    if payload.startswith(_INITIALIZED_PREFIX) and payload.endswith(_IS_LOCAL_SUFFIX):
        name_key = None
        if include_room:
            name_key = _name_key(payload[len(_INITIALIZED_PREFIX) : -len(_IS_LOCAL_SUFFIX)])
        return LocalPlayerInitialized(name_key=name_key)
    if include_room:
        if match := _LOGIN.match(payload):
            return LoginChecked(_user_id_after(payload, match.end()))
        if payload.startswith(("OnPlayerJoined", "OnPlayerLeft", "OnLeftRoom", "Joining wrld")):
            return UntrustedRoom()
    return None


def _user_id_after(payload: str, verb_end: int) -> str | None:
    if not payload.endswith(")"):
        return None
    start = payload.rfind(" (", verb_end)
    if start < 0:
        return None
    user_id = payload[start + 2 : -1]
    if _USER_ID.match(user_id) is None:
        return None
    return user_id


__all__ = ["parse_vrchat_scene_line"]
