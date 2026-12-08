import wave
from dataclasses import replace

from benchmarks.asr.prepare import (
    Turn,
    application_clips,
    bucket,
    eligible,
    english,
    group_turns,
    replay_window,
)


def turn(uid, start, end, *, speaker="a", audio="a.wav", **fields):
    return Turn(uid, "session", "session", "pair", speaker, start, end, "yes", uid, audio, **fields)


def test_nested_overlap_and_event_are_not_eligible_but_adjacent_brief_reply_is():
    rows = [
        turn("interferes", 0, 5, eligible=False),
        turn("nested", 1, 2),
        turn("still-overlapped", 3, 4),
        turn("reply", 5, 5.8),
        replace(turn("noise", 8, 9), ref="[LAUGHTER]"),
    ]
    assert [r.uid for r in eligible(group_turns(rows), "held-out")] == ["reply"]


def test_japanese_published_waveform_not_unpadded_vad_sets_duration_bin():
    source = turn("sparse-seg06", 4.1, 5.9, local_segment=True, waveform_seconds=2.3)
    assert bucket(source.duration) == "medium"
    assert bucket(source.end - source.start) == "short"


def test_korean_replay_retains_one_whole_source_channel_on_its_own_time():
    turns = [
        turn(f"{s}-{i}", i + offset, i + 0.8 + offset, speaker=s, audio=f"{s}.wav")
        for s, offset in (("a", 0.0), ("b", 0.7))
        for i in range(0, 200, 3)
    ]
    _, start, included = replay_window("ko", group_turns(turns), "fixture")
    assert len({t.audio for t in included}) == 1
    source = included[0].audio
    assert included == [
        t for t in turns if t.audio == source and t.start < start + 120 and t.end > start
    ]
    assert all(start <= t.start < t.end <= start + 120 for t in included)


def test_edacc_overrunning_annotation_is_not_selected_or_silently_shortened(tmp_path):
    release = tmp_path / "edacc_v1.0"
    test = release / "test"
    test.mkdir(parents=True)
    (release / "data").mkdir()
    with wave.open(str(release / "data/C.wav"), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(b"\0\0" * 32000)
    for name, content in {
        "conv.list": "C\n",
        "text": "x yes\ny falling off\n",
        "segments": "x C 0.00 0.75\ny C 1.00 2.002\n",
        "utt2spk": "x\tC-A\ny\tC-B\n",
        "stm": "C 1 C-A 0.00 0.75 <x> YES\nC 1 C-B 1.00 2.002 <x> FALLING OFF\n",
    }.items():
        (test / name).write_text(content)
    turns = english(tmp_path, {}, offline=True)
    assert [t.uid for t in eligible(group_turns(turns), "other")] == ["x"]
    assert turns[1].end == 2.002


def test_application_roles_reserve_meaning_clip_without_duplicating_ordinary_role():
    def row(uid, duration, reference, variant="clean"):
        return {"id": uid, "variant": variant, "duration_s": duration, "reference": reference}

    rows = [
        row("critical", 3, "twenty minutes"),
        row("duplicate-noise", 3, "twenty minutes", "noise5"),
        row("short", 1, "yes"),
        row("long", 9, "they told us the story"),
        row("medium", 3, "it is time to go"),
    ]
    clips = application_clips(rows, {"anchors": {"number": "twenty"}}, "seed")
    assert [clip["id"] for clip in clips] == ["long", "medium", "short", "critical"]
