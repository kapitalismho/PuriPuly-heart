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


def edacc_regions(root, spans):
    td = root / "edacc_v1.0/test"
    counts = {}
    for line in (td / "segments").read_text().splitlines():
        uid, part, a, b = line.split()
        counts.setdefault(part, []).append((float(a), float(b), uid))
    parts = []
    for r, ranges in spans.items():
        rows = sorted(counts[r])
        pos = {x[2]: i for i, x in enumerate(rows)}
        regions = []
        count = 0
        for first, last in ranges:
            members = rows[pos[first] : pos[last] + 1]
            regions.append(
                dict(
                    first_id=first,
                    last_id=last,
                    start_s=members[0][0],
                    end_s=max(x[1] for x in members),
                )
            )
            count += len(members)
        parts.append(
            dict(recording=r, regions=regions, source_turn_count=len(rows), region_turn_count=count)
        )
    data = json.dumps(
        {
            "source_sha256": {
                n: hashlib.sha256((td / n).read_bytes()).hexdigest()
                for n in ("conv.list", "text", "segments", "utt2spk", "stm")
            },
            "parts": parts,
        }
    ).encode()
    (root / "regions.json").write_bytes(data)
    return {
        "conversation_regions": {"path": "regions.json", "sha256": hashlib.sha256(data).hexdigest()}
    }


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
    cfg = edacc_regions(tmp_path, {"C": [("x", "y")]})
    turns = english(tmp_path, cfg, offline=True, inputs=tmp_path)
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


def test_edacc_review_keeps_social_islands_and_substantive_numbers_not_setup_or_boundary_crosstalk(
    tmp_path,
):
    stm = {
        ("part1", "A", 0, 3): "HI MY PARTICIPANT NUMBER IS C THREE P ONE",
        ("part1", "B", 4, 6): "HELLO AND MY NUMBER IS C THREE P TWO",
        ("part1", "A", 7, 9): "I'LL READ THE TEST PASSAGE",
        ("part1", "A", 10, 15): "IGNORE_TIME_SEGMENT_IN_SCORING",
        ("part1", "B", 16, 18): "SO C THREE P TWO WHEN DID YOU START SCHOOL",
        ("part1", "A", 19, 21): "IN TWENTY TWENTY",
        ("part2", "A", 0, 1): "HI HOW ARE YOU",
        ("part2", "A", 2, 5): "WHICH MIC ARE YOU USING",
        ("part2", "B", 4, 6): "I TOOK FLIGHT TWENTY FIVE",
        ("part2", "A", 7, 9): "USE THIS TEMPLATE TO RECORD US",
        ("part2", "B", 10, 12): "WHERE WOULD YOU GO ON HOLIDAY AND WHY",
        ("part2", "A", 13, 15): "CAN YOU HEAR ME",
        ("part2", "B", 16, 18): "WE HAVE THREE MINUTES LEFT TO RECORD",
        ("part2", "A", 19, 21): "IT WAS NICE TALKING TO YOU",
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
    cfg = edacc_regions(
        tmp_path,
        {
            "part1": [("4", "5")],
            "part2": [("6", "6"), ("8", "8"), ("10", "11"), ("13", "13")],
            "part3": [("14", "15")],
        },
    )
    turns = english(tmp_path, cfg, offline=True, inputs=tmp_path)
    assert [t.ref for t in eligible(group_turns(turns), "held-out")] == [
        "SO C THREE P TWO WHEN DID YOU START SCHOOL",
        "IN TWENTY TWENTY",
        "HI HOW ARE YOU",
        "WHERE WOULD YOU GO ON HOLIDAY AND WHY",
        "CAN YOU HEAR ME",
        "IT WAS NICE TALKING TO YOU",
        "MY FLIGHT NUMBER IS TWENTY FIVE",
        "MY ID WAS CHECKED AT THE GATE",
    ]
    # An ID match alone cannot transfer the review to changed publisher text.
    (test / "text").write_text((test / "text").read_text().replace("TWENTY", "THIRTY"))
    with pytest.raises(ValueError, match="reviewed source"):
        english(tmp_path, cfg, offline=True, inputs=tmp_path)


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


@pytest.mark.parametrize(
    ("flags", "missing"),
    [
        ([], "--data-root"),
        (["--report-dir", "reports"], "--data-root"),
        (["--application-inputs", "inventory.json", "--freeze"], "--data-root"),
        (["--data-root", "data"], "--report-dir"),
        (["--data-root", "data", "--freeze"], "--report-dir"),
        (["--data-root", "data", "--check-only"], "--report-dir"),
    ],
)
def test_missing_destination_is_rejected_before_preparation(
    tmp_path, monkeypatch, capsys, flags, missing
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(prepare, "BENCHMARK", tmp_path)
    monkeypatch.setattr(sys, "argv", ["prepare.py", *flags])
    with pytest.raises(SystemExit) as error:
        prepare.main()
    assert error.value.code == 2
    assert missing in capsys.readouterr().err.splitlines()[-1]
    assert not any(tmp_path.iterdir())


def test_check_only_missing_cache_never_opens_network_or_stages_sources(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("check-only attempted publisher network access")

    monkeypatch.setattr(prepare, "urlopen", forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare.py",
            "--language",
            "ja",
            "--check-only",
            "--data-root",
            str(tmp_path),
            "--report-dir",
            str(tmp_path / "reports"),
        ],
    )
    with pytest.raises(FileNotFoundError, match="hf-inventory"):
        prepare.main()
    assert not (tmp_path / "sources").exists()
