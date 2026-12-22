from __future__ import annotations

from scripts.protocol.generate import outputs


def test_generated_client_types_match_the_schema():
    stale = [
        path.name
        for path, source in outputs().items()
        if path.read_text(encoding="utf-8") != source
    ]

    assert stale == []
