from __future__ import annotations

import pytest

from puripuly_heart.core.peer_sharing import _wire
from puripuly_heart.core.peer_sharing.contracts import SourceUnit


def final_frame(**overrides):
    return {
        "id": "u1",
        "text": "hello",
        "gap": 0.2,
        "seal": "silence",
        "delay": 0.4,
        "estimated": False,
        "stage": "final",
        "attempt": 0,
        **overrides,
    }


def preview_frame(**overrides):
    return {
        "id": "u1",
        "text": " partial ",
        "gap": None,
        "seal": None,
        "delay": 0.0,
        "estimated": False,
        "stage": "preview",
        "attempt": 1,
        **overrides,
    }


def cancel_frame(**overrides):
    return {
        "id": "u1",
        "text": "",
        "gap": None,
        "seal": None,
        "delay": 0.0,
        "estimated": False,
        "stage": "cancel",
        "attempt": 1,
        **overrides,
    }


def test_wire_version_and_all_unit_stages_roundtrip():
    assert _wire.VERSION == 2
    final = SourceUnit("u1", "hello", 0.2, "silence", 0.4, False)
    assert (final.stage, final.attempt) == ("final", 0)
    for unit in (
        final,
        SourceUnit("u1", " partial ", None, None, 0.0, False, "preview", 1),
        SourceUnit("u1", "", None, None, 0.0, False, "cancel", 2),
    ):
        fields = _wire.unit_fields(unit)
        assert fields["stage"] == unit.stage and fields["attempt"] == unit.attempt
        assert _wire.parse_unit(fields) == unit


@pytest.mark.parametrize(
    "frame",
    [
        {key: value for key, value in final_frame().items() if key != "stage"},
        {key: value for key, value in final_frame().items() if key != "attempt"},
        final_frame(stage="other"),
        final_frame(stage=None),
        final_frame(attempt=1),
        final_frame(attempt=True),
        final_frame(text="   "),
        preview_frame(attempt=0),
        preview_frame(attempt=3),
        preview_frame(attempt=True),
        preview_frame(text=""),
        preview_frame(text="\ud800"),
        preview_frame(gap=0.2),
        preview_frame(seal="silence"),
        preview_frame(delay=0.1),
        preview_frame(estimated=True),
        cancel_frame(attempt=0),
        cancel_frame(attempt=3),
        cancel_frame(text="partial"),
        cancel_frame(gap=0.2),
        cancel_frame(seal="silence"),
        cancel_frame(delay=0.1),
        cancel_frame(estimated=True),
    ],
)
def test_parse_unit_rejects_incomplete_or_invalid_stage_metadata(frame):
    assert _wire.parse_unit(frame) is None


def test_parse_unit_accepts_valid_preview_cancel_and_final_metadata():
    assert _wire.parse_unit(final_frame()) == SourceUnit("u1", "hello", 0.2, "silence", 0.4, False)
    for frame in (preview_frame(), cancel_frame()):
        assert _wire.parse_unit(frame) is not None
