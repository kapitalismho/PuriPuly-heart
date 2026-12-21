from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Mapping

from .contracts import SourceUnit

VERSION = 2
MAX_FRAME_BYTES = 32 * 1024
_KEY = re.compile(r"[0-9a-f]{64}\Z")
_HANDSHAKE = re.compile(r"[0-9a-f]{128}\Z")
_RUN = re.compile(r"[0-9a-f]{32}\Z")
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def key(value: object) -> bool:
    return isinstance(value, str) and _KEY.fullmatch(value) is not None


def handshake(value: object) -> bool:
    return isinstance(value, str) and _HANDSHAKE.fullmatch(value) is not None


def run(value: object) -> bool:
    return isinstance(value, str) and _RUN.fullmatch(value) is not None


def generation(value: object) -> bool:
    return type(value) is int and 0 < value <= (1 << 53) - 1


def field(value: object, max_chars: int) -> bool:
    return isinstance(value, str) and 0 < len(value) <= max_chars


def seconds(value: object) -> bool:
    return type(value) in (float, int) and 0 <= value <= 1e308


def packed(*fields: object) -> bytes:
    return json.dumps(["puripuly-source", VERSION, *fields], separators=(",", ":")).encode("ascii")


def digest(*fields: object) -> bytes:
    return hashlib.sha256(packed(*fields)).digest()


def derive(secret: bytes, *fields: object) -> bytes:
    return hmac.digest(secret, packed(*fields), "sha256")


def proof(secret: bytes, binding: bytes, *fields: object) -> str:
    return hmac.digest(secret, binding + packed(*fields), "sha256").hex()


def matches(mac: object, expected: str) -> bool:
    return key(mac) and hmac.compare_digest(mac, expected)


def unit_fields(unit: SourceUnit) -> dict:
    return {
        "id": unit.unit_id,
        "text": unit.text,
        "gap": unit.gap_s,
        "seal": unit.seal,
        "delay": unit.end_delay_s,
        "estimated": unit.estimated,
        "stage": unit.stage,
        "attempt": unit.attempt,
    }


def parse_unit(frame: Mapping) -> SourceUnit | None:
    unit_id, text = frame.get("id"), frame.get("text")
    gap, seal, delay, estimated = (
        frame.get("gap"),
        frame.get("seal"),
        frame.get("delay"),
        frame.get("estimated"),
    )
    stage, attempt = frame.get("stage"), frame.get("attempt")
    if (
        "gap" not in frame
        or "seal" not in frame
        or "stage" not in frame
        or "attempt" not in frame
        or not field(unit_id, 256)
        or _SURROGATE.search(unit_id) is not None
        or type(attempt) is not int
        or type(estimated) is not bool
        or not seconds(delay)
        or stage not in ("preview", "cancel", "final")
        or (gap is not None and not seconds(gap))
        or seal not in (None, "silence", "decay")
    ):
        return None
    if stage == "final":
        if (
            attempt != 0
            or not field(text, MAX_FRAME_BYTES)
            or text.isspace()
            or _SURROGATE.search(text) is not None
            or (estimated and (gap is not None or seal is not None))
            or (not estimated and seal is None)
        ):
            return None
    elif stage == "preview":
        if (
            attempt not in (1, 2)
            or not field(text, MAX_FRAME_BYTES)
            or _SURROGATE.search(text) is not None
            or gap is not None
            or seal is not None
            or estimated
            or delay != 0
        ):
            return None
    elif (
        attempt not in (1, 2)
        or text != ""
        or gap is not None
        or seal is not None
        or estimated
        or delay != 0
    ):
        return None
    return SourceUnit(unit_id, text, gap, seal, delay, estimated, stage, attempt)


def fits(frame: Mapping) -> bool:
    try:
        return len(json.dumps(frame, ensure_ascii=False, separators=(",", ":")).encode()) <= (
            MAX_FRAME_BYTES
        )
    except UnicodeEncodeError:
        return False
