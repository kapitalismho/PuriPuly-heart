from __future__ import annotations

import base64
import binascii
import hashlib
import re
import struct

from . import _wire
from .session import ManualGroup

_PREFIX = "PURI"
_BODY = struct.Struct(">B32s16sQ")
_CHECK_BYTES = 4
_CODE = re.compile(_PREFIX + r"[A-Z2-7]{60}")


def _check(body: bytes) -> bytes:
    return hashlib.sha256(body).digest()[:_CHECK_BYTES]


def encode_invitation(group: ManualGroup) -> str:
    body = _BODY.pack(
        group.version, group.secret, bytes.fromhex(group.session), int(group.expires_at)
    )
    return _PREFIX + base64.b32encode(body + _check(body)).decode("ascii").rstrip("=")


def decode_invitation(text: str) -> ManualGroup | None:
    code = "".join(text.split()).upper()
    if not code.startswith(_PREFIX) or not code.isascii():
        return None
    code = code.removeprefix(_PREFIX)
    try:
        raw = base64.b32decode(code + "=" * (-len(code) % 8))
    except binascii.Error:
        return None
    body, check = raw[: _BODY.size], raw[_BODY.size :]
    if len(body) != _BODY.size or check != _check(body):
        return None
    version, secret, session, expires_at = _BODY.unpack(body)
    if version != _wire.VERSION:
        return None
    return ManualGroup(secret, session.hex(), float(expires_at), version)


def contains_invitation(text: str) -> bool:
    return _CODE.search("".join(text.split())) is not None


__all__ = ["contains_invitation", "decode_invitation", "encode_invitation"]
