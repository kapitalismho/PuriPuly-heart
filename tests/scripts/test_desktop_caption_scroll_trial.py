from puripuly_heart.ui.desktop_overlay_surface.renderer import build_desktop_caption_plan
from scripts.desktop_caption_scroll_trial import fixture
from scripts.measure_desktop_caption_motion import (
    child_env,
    snapshot_sequence,
    turn_sequence,
)


async def test_corrected_replay_and_interruptions_reach_the_intended_survivor_displacements():
    previous = {}
    movements = {}
    for delay, label, snapshot in await fixture():
        plan = build_desktop_caption_plan(snapshot)
        positions = {s.occupant_key: plan.slot_top(i) for i, s in enumerate(plan.slots)}
        movements[label] = {
            k: positions[k] - previous[k] for k in previous.keys() & positions.keys()
        }
        if label == "expire_lower_during_push":
            assert delay < 0.22
        if label in {"first_self", "lone_peer", "fresh_after_clear"}:
            assert list(positions.values()) == [0]
        previous = positions
    assert movements["first_self"] == {}
    assert movements["self_translation"] == {"S1": 0}
    assert movements["peer_joins"] == {"S1": 0}
    assert movements["self_admitted"] == {"P1": -173}
    assert movements["fragment_tail"] == {"P3a": -173}
    assert movements["expire_upper_peer"] == {"P3b": 0}
    assert movements["self_joins_peer"] == movements["expire_lower"] == {"P4": 0}
    assert movements["expire_upper"] == movements["revise_lower"] == {"S4": 0}
    assert movements["push_after_expiry"] == {"S4": -173}
    assert movements["revision_and_fill"] == {"P6": 0, "S5": 0}
    assert movements["expire_lower_during_push"] == {"P6": 0}
    assert movements["retarget_same_direction"] == {"P7": -173}
    assert movements["disjoint_replacement_during_motion"] == movements["clear_active"] == {}


def test_turns_cover_expiry_gaps_mid_push_and_lower_slot_recovery():
    scenes = {
        label: (delay, snapshot, lifetimes)
        for delay, label, snapshot, lifetimes in snapshot_sequence(turn_sequence())
    }
    assert scenes["peer_joins"][1].blocks[1].secondary_readings is None
    assert scenes["late_guide"][1].blocks[1].secondary_readings is not None
    for start, end, index in (
        ("late_guide", "expire_upper", 0),
        ("replace_both", "expire_lower", 1),
    ):
        _, pair, deadlines = scenes[start]
        delay, survivor, _ = scenes[end]
        assert deadlines == {pair.blocks[index].id: delay}
        assert survivor.blocks == [pair.blocks[1 - index]]
        assert survivor.lower_slot == (index == 0)
    assert scenes["revise_lower"][1].lower_slot
    for start, end, index in (
        ("push", "expire_lower_during_push", 0),
        ("next_push", "expire_upper_during_push", 1),
    ):
        delay, survivor, _ = scenes[end]
        assert delay < 0.13
        assert survivor.blocks == [scenes[start][1].blocks[index]]
        assert survivor.lower_slot == (index == 1)
    retained = scenes["expire_upper_during_push"][1].blocks[0]
    assert scenes["push_after_expiry"][1].blocks[0] == retained
    assert scenes["clear_active"][0] < 0.13 and not scenes["clear_active"][1].blocks
    assert not scenes["fresh_after_clear"][1].lower_slot
    assert scenes["fresh_after_clear"][1].blocks[0].channel == "peer"
    assert scenes["recover_lower"][1].lower_slot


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


def test_renderer_child_does_not_inherit_personal_state(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-unused")
    env = child_env(tmp_path / "scratch")
    assert "OPENAI_API_KEY" not in env
    assert all(
        str(tmp_path) in env[k] for k in ("APPDATA", "LOCALAPPDATA", "FLET_APP_STORAGE_DATA")
    )
