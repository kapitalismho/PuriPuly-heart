from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_CATALOG = Path(__file__).resolve().parents[1] / "data" / "i18n" / "en.json"


@lru_cache(maxsize=1)
def message_ids() -> frozenset[str]:
    return frozenset(json.loads(_CATALOG.read_text(encoding="utf-8")))


def known_message(identifier: str) -> bool:
    return identifier in message_ids()


__all__ = ["known_message", "message_ids"]
