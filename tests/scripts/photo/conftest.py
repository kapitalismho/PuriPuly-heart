from __future__ import annotations

import pytest


def block(index: int, box: list[float], source: str, translation: str, **hints) -> dict:
    return {
        "block_id": index,
        "bbox": box,
        "source": source,
        **hints,
        "translation": translation,
    }


@pytest.fixture
def reader(monkeypatch):
    """Lets ``parse`` read the answers a test describes, as ``translate-photo`` reads them."""
    answers: dict[tuple[str, ...], dict] = {}

    class Reader:
        def __enter__(self):
            return self

        def __exit__(self, *_) -> None:
            return None

        def ask(self, name: str, **values) -> dict:
            assert name == "read", f"{name} was asked outside capture"
            return answers[tuple(values["texts"])]

    monkeypatch.setattr("benchmarks.photo.parse.Core", Reader)

    def reads(texts: list[str], completed: list[tuple[int, str, str]], blocks: list[dict]) -> None:
        kept = {block["block_id"] for block in blocks}
        answers[tuple(texts)] = {
            "event": "read",
            "valid": bool(texts),
            "events": [
                {
                    "delta": delta,
                    "kind": "block_complete",
                    "index": index,
                    "bbox": [0.0, 0.0, 1.0, 1.0],
                    "layout": layout,
                    "font": font,
                }
                for index, (delta, layout, font) in enumerate(completed)
            ],
            "usable_from": next((completed[index][0] for index in sorted(kept)), None),
            "excluded": [
                {"index": index, "reason": "photo_translation_empty"}
                for index in range(len(completed))
                if index not in kept
            ],
            "blocks": blocks,
        }

    return reads
