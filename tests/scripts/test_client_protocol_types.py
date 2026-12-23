from __future__ import annotations

from scripts.protocol.generate import RENDERER_SCHEMA, SCHEMA, outputs


def test_generated_types_match_the_schemas():
    schemas = (path.read_text(encoding="utf-8") for path in (SCHEMA, RENDERER_SCHEMA))
    stale = [
        path.name
        for path, source in outputs(*schemas).items()
        if path.read_text(encoding="utf-8") != source
    ]

    assert stale == []
