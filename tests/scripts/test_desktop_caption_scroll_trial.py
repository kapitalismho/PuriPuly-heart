import pytest

from puripuly_heart.ui.desktop_overlay_surface.renderer import build_desktop_caption_plan
from scripts.desktop_caption_scroll_trial import fixture
from scripts.measure_desktop_caption_motion import MOTION, child_env


async def test_corrected_replay_and_interruptions_reach_the_intended_survivor_displacements():
    previous = {}
    movements = {}
    for delay, label, snapshot in await fixture():
        plan = build_desktop_caption_plan(snapshot)
        positions = {s.occupant_key: plan.slot_top(i) for i, s in enumerate(plan.slots)}
        movements[label] = {
            k: positions[k] - previous[k] for k in previous.keys() & positions.keys()
        }
        if label == "reverse_to_bottom":
            assert delay < 0.22
        previous = positions
    assert movements["first_self"] == {}
    assert movements["self_translation"] == {"S1": 0}
    assert movements["peer_joins"] == {"S1": -86.5}
    assert movements["self_admitted"] == {"P1": -173}
    assert movements["fragment_tail"] == {"P3a": -173}
    assert movements["expire_upper_peer"] == {"P3b": 0}
    assert movements["insert_above_peer"] == {"P1": 0}
    assert movements["expire_lower_recenter_down"] == {"S1": 86.5}
    assert movements["expire_upper_recenter_up"] == {"S3": -86.5}
    assert movements["expire_lower_peer_down"] == {"P4": 173}
    assert movements["reverse_to_bottom"] == {"P4": 173}
    assert movements["retarget_same_direction"] == {"S5": -173}
    assert movements["disjoint_replacement_during_motion"] == movements["clear_active"] == {}


async def test_stitched_appearances_keep_survivors_and_never_reuse_a_retired_turn_as_fresh():
    seen = {}
    last = -1
    for _, label, snapshot in await fixture():
        for block in snapshot.blocks:
            key = (block.channel, block.occupant_key)
            if label == "fresh_after_clear":
                assert key not in seen
            if key in seen:
                assert (block.id, block.appearance_seq) == seen[key]
            else:
                assert block.appearance_seq > last
                last = block.appearance_seq
                seen[key] = (block.id, last)


async def test_fragment_replay_has_no_divider_but_distinct_overflow_speakers_scroll_with_it():
    cases = {label: snapshot for _, label, snapshot in await fixture()}
    assert {k for k, s in cases.items() if s.speaker_divider} == {
        "overflow_pair",
        "overflow_rotation",
    }
    head, tail = cases["fragment_tail"].blocks
    assert head.logical_turn_key == tail.logical_turn_key == "peer:P3"
    assert head.speaker_style == tail.speaker_style == "gold"
    a, survivor = cases["overflow_pair"].blocks
    upper, fresh = cases["overflow_rotation"].blocks
    assert a.id == cases["overflow_lone"].blocks[0].id
    assert survivor.id == upper.id
    assert len({a.id, survivor.id, fresh.id}) == 3
    assert {b.speaker_style for b in (a, survivor, upper, fresh)} == {"gray"}


@pytest.mark.parametrize("mode", ["off", "slide", "scroll"])
def test_renderer_child_selects_exact_mode_and_does_not_inherit_personal_state(
    tmp_path, monkeypatch, mode
):
    monkeypatch.setenv(MOTION, "scroll")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-unused")
    env = child_env(tmp_path / "scratch", mode)
    assert env.get(MOTION) == (None if mode == "off" else mode)
    assert "OPENAI_API_KEY" not in env
    assert all(
        str(tmp_path) in env[k] for k in ("APPDATA", "LOCALAPPDATA", "FLET_APP_STORAGE_DATA")
    )
