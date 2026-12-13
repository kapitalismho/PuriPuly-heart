from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CANONICAL_SETTINGS_TOP_LEVEL_KEYS = {"settings_version", "intent", "state"}


def load_raw_json_file(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
