from __future__ import annotations

import json
from functools import lru_cache

from puripuly_heart.runtime_layout import current_runtime_layout


@lru_cache(maxsize=1)
def message_ids() -> frozenset[str]:
    catalog = current_runtime_layout().package_resource("data", "i18n", "en.json")
    return frozenset(json.loads(catalog.read_text(encoding="utf-8")))


def known_message(identifier: str) -> bool:
    return identifier in message_ids()


__all__ = ["known_message", "message_ids"]
