from __future__ import annotations

import argparse
import json
from pathlib import Path

from puripuly_heart.core.language import SUPPORTED_LANGUAGES
from puripuly_heart.core.photo.prompt import photo_instructions, render_photo_prompt

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parent / "src/photo-contract.json"
    )
    args = parser.parse_args()
    contract = {
        "instructions": photo_instructions(layout=False),
        "schema": render_photo_prompt("en", layout=False).schema,
        "layout": {
            "instructions": photo_instructions(layout=True, font=False),
            "schema": render_photo_prompt("en", font=False).schema,
        },
        "font": {
            "instructions": photo_instructions(layout=True),
            "schema": render_photo_prompt("en").schema,
        },
        "languages": {code: info.name for code, info in SUPPORTED_LANGUAGES.items()},
    }
    args.output.write_text(
        json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
