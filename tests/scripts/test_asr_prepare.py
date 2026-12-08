import hashlib
import io
import json
import struct
import sys
import wave
from dataclasses import replace

import pytest

from benchmarks.asr import prepare
from benchmarks.asr.prepare import (
    Turn,
    application_clips,
    bucket,
    eligible,
    english,
    group_turns,
    japanese,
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


def test_read_task_preamble_and_repeated_slate_are_not_conversational_numbers(tmp_path):
    stm = {
        ("part1", "A", 0, 3): "HI MY PARTICIPANT NUMBER IS C THREE P ONE",
        ("part1", "B", 4, 6): "HELLO AND MY NUMBER IS C THREE P TWO",
        ("part1", "A", 7, 9): "I'LL READ THE TEST PASSAGE",
        ("part1", "A", 10, 15): "IGNORE_TIME_SEGMENT_IN_SCORING",
        ("part1", "B", 16, 18): "SO C THREE P TWO WHEN DID YOU START SCHOOL",
        ("part1", "A", 19, 21): "IN TWENTY TWENTY",
        ("part2", "A", 0, 1): "OKAY",
        ("part2", "A", 2, 5): "MY PARTICIPANT NAME IS F C TWO FIVE P ONE",
        ("part2", "B", 6, 9): "AND MINE IS F C TWO FIVE P TWO",
        ("part2", "A", 10, 12): "THIS IS THE SECOND PART OF THE RECORDING",
        ("part2", "B", 13, 15): "I TOOK FLIGHT TWENTY FIVE",
        ("part3", "A", 0, 2): "MY FLIGHT NUMBER IS TWENTY FIVE",
        ("part3", "B", 3, 5): "MY ID WAS CHECKED AT THE GATE",
    }
    release = tmp_path / "edacc_v1.0"
    test = release / "test"
    test.mkdir(parents=True)
    (release / "data").mkdir()
    recordings = sorted({r for r, _, _, _ in stm})
    for recording in recordings:
        with wave.open(str(release / f"data/{recording}.wav"), "wb") as w:
            w.setparams((1, 2, 1000, 0, "NONE", "not compressed"))
            w.writeframes(b"\0\0" * 22000)
    files = {"conv.list": recordings, "text": [], "segments": [], "utt2spk": [], "stm": []}
    for i, ((r, sp, a, b), text) in enumerate(stm.items()):
        files["text"].append(f"{i} {text}")
        files["segments"].append(f"{i} {r} {a} {b}")
        files["utt2spk"].append(f"{i}\t{r}-{sp}")
        files["stm"].append(f"{r} 1 {r}-{sp} {a} {b} <x> {text}")
    for name, lines in files.items():
        (test / name).write_text("\n".join(lines) + "\n")
    turns = english(tmp_path, {}, offline=True)
    assert [t.ref for t in eligible(group_turns(turns), "held-out")] == [
        "SO C THREE P TWO WHEN DID YOU START SCHOOL",
        "IN TWENTY TWENTY",
        "I TOOK FLIGHT TWENTY FIVE",
        "MY FLIGHT NUMBER IS TWENTY FIVE",
        "MY ID WAS CHECKED AT THE GATE",
    ]


@pytest.mark.parametrize("exact", [True, False])
def test_japanese_sparse_eof_join_requires_actual_pcm_not_riff_file_size(tmp_path, exact):
    hz = 44100
    first = round(0.35 * hz)
    pcm = b"\0\0" * first + b"\xab\xcd" * (hz - first)

    def wave_bytes(data):
        raw = io.BytesIO()
        with wave.open(raw, "wb") as w:
            w.setparams((1, 2, hz, 0, "NONE", "not compressed"))
            w.writeframes(data)
        return raw.getvalue()

    raw = wave_bytes(pcm)
    # A genuine RIFF with a pre-data chunk and non-audio bytes AFTER the data chunk.
    extra = b"JUNK" + struct.pack("<I", 384) + b"x" * 384
    body = raw[8:36] + extra + raw[36:] + extra
    full = b"RIFF" + struct.pack("<I", len(body)) + body
    segment = bytearray(pcm[first * 2 :])
    if not exact:
        segment[0] ^= 1
    files = {
        "spk03/conf_env/dialogue009.yaml": b'noise:\n  power:\n    category: "silent"',
        "spk03/seg_info/dialogue009.txt": b"0.60 1.0028",
        "spk03/speech/dialogue009.wav": full,
        "spk03/speech_segment/dialogue009-seg04.wav": wave_bytes(segment),
        "spk03/transcript_segment/dialogue009-seg04.txt": "そうですね。".encode(),
    }
    inventory = []
    for name, data in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        inventory.append(
            {"path": name, "size": len(data), "lfs": {"oid": hashlib.sha256(data).hexdigest()}}
        )
    (tmp_path / "hf-inventory.json").write_text(json.dumps(inventory))
    [row] = japanese(tmp_path, {"repo": "fixture", "revision": "pinned"}, offline=True)
    assert row.end == 1.0028  # VAD, including the overrun, is not the waveform end.
    if exact:
        assert (row.ref, row.uid, row.pcm_match) == (
            "そうですね。",
            "spk03-dialogue009-seg04",
            (first, hz, hz, hz),
        )
        assert row.duration == (hz - first) / hz
    else:
        assert not row.eligible and not row.ref


def test_check_only_missing_cache_never_opens_network_or_stages_sources(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("check-only attempted publisher network access")

    monkeypatch.setattr(prepare, "urlopen", forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        ["prepare.py", "--language", "ja", "--check-only", "--data-root", str(tmp_path)],
    )
    with pytest.raises(FileNotFoundError, match="hf-inventory"):
        prepare.main()
    assert not (tmp_path / "sources").exists()
