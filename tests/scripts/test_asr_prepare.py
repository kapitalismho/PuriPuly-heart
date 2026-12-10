import hashlib
import io
import json
import struct
import sys
import wave
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.asr import prepare
from benchmarks.asr.prepare import (
    PublisherPCM,
    Turn,
    application_clips,
    bucket,
    check_cards,
    check_extension,
    eligible,
    english,
    expanded_selection,
    extend,
    group_turns,
    japanese,
    json_bytes,
    keyed,
    pcm_conflicts,
    publisher_pcm,
    replay_window,
    self_speaker,
)

INPUTS = Path(prepare.__file__).parent / "inputs"
# Issue #603 round-2 Japanese definitions at 9f82d19167b07713584a66550f725ab9f1fb2952.
JA_BASELINE = {
    "ja.jsonl": "efa159330b80f2ce47f522728b486e994437cb843687975cf87d92b247090286",
    "annotation-input-ja.jsonl": "28923d11cc3fb66974d18847ee45a3333a44569ac49fb30ee80ff0eb7b16d7bf",
}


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


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def test_japanese_fixture_keeps_legacy_120_byte_identical_within_265_inputs():
    for name, baseline in JA_BASELINE.items():
        legacy = [row for row in lines(INPUTS / name) if row.pop("cohort") != "added-80"]
        assert hashlib.sha256(json_bytes(legacy, True)).hexdigest() == baseline
    rows = lines(INPUTS / "ja.jsonl")
    assert Counter((r["variant"], r["cohort"]) for r in rows) == {
        ("clean", "legacy-120"): 120,
        ("clean", "added-80"): 80,
        ("noise15", "legacy-120"): 30,
        ("noise5", "legacy-120"): 30,
        ("control", None): 5,
    }
    clean = {r["id"]: r for r in rows if r["variant"] == "clean"}
    noisy = [r for r in rows if r["variant"] in ("noise15", "noise5")]
    assert all(clean[r["noise_pair_id"]]["cohort"] == r["cohort"] for r in noisy)
    assert len({r["noise_pair_id"] for r in noisy}) == 30
    for field in ("source_annotation_id", "source_audio_sha256", "sha256"):
        assert len({r[field] for r in clean.values()}) == 200
    policy = json.loads((INPUTS / "selection-policy-ja.json").read_bytes())
    assert sum(policy["quotas"].values()) == 200
    assert Counter(r["length_bucket"] for r in clean.values()) == policy["quotas"]
    record = json.loads((INPUTS / "selection-ja.json").read_bytes())
    entries = record["entries"]
    assert {e["id"] for e in entries} == clean.keys()
    locked_only = set()
    for i, e in enumerate(entries):
        a = e["publisher_pcm"]
        assert e["cohort"] == clean[e["id"]]["cohort"]
        assert a["exact"] or e["cohort"] == "legacy-120"
        for f in entries[:i]:
            b = f["publisher_pcm"]
            assert a["pcm_sha256"] != b["pcm_sha256"]
            if e["conversation_id"] != f["conversation_id"]:
                continue
            assert a["sample_rate"] == b["sample_rate"]
            if min(a["past_last_frame"], b["past_last_frame"]) > max(
                a["first_frame"], b["first_frame"]
            ):
                assert e["cohort"] == f["cohort"] == "legacy-120"
                locked_only.add(frozenset((e["source_annotation_id"], f["source_annotation_id"])))
    assert locked_only == {
        frozenset(e["source_annotation_ids"])
        for e in record["publisher_pcm_audit"]["legacy_only_exceptions"]
    }


def pooled(uid, seconds, dyad, speaker, conversation, ref=None):
    return Turn(
        uid,
        conversation,
        conversation,
        dyad,
        speaker,
        0.0,
        seconds,
        ref or uid,
        uid + ".txt",
        uid + ".wav",
        local_segment=True,
        waveform_seconds=seconds,
    )


LOCKED = [
    pooled("lock-short", 1.0, "d1", "s1", "c1", "はい、そうです。"),
    pooled("lock-medium", 3.0, "d1", "s1", "c1"),
]
POOL = [
    *LOCKED,
    pooled("short-busy-dyad", 1.2, "d1", "s2", "c2"),
    pooled("short-free-dyad", 1.3, "d2", "s3", "c3"),
    pooled("short-repeat", 1.4, "d3", "s4", "c4", "はい そうです！"),
    pooled("short-excluded", 1.5, "d4", "s5", "c5"),
    pooled("medium-speaker-cap", 3.1, "d5", "s1", "c6"),
    pooled("medium-used-dyad", 3.2, "d2", "s3", "c3"),
    pooled("medium-fresh", 3.3, "d3", "s4", "c4"),
    pooled("long-a", 6.0, "d4", "s5", "c7"),
    pooled("long-b", 7.0, "d4", "s5", "c7"),
]
POLICY = {
    "cohorts": {"locked": "legacy", "added": "added"},
    "files": {"selection": "selection.json"},
    "legacy": {
        "source_annotation_ids_sha256": hashlib.sha256(
            "".join(t.uid + "\n" for t in LOCKED).encode()
        ).hexdigest()
    },
    "quotas": {"short": 2, "medium": 2, "long": 1},
    "caps": {"conversation": 3, "dyad": 3, "speaker": 2},
    "bin_order": ["short", "medium", "long"],
    "tie_break": ["dyad", "conversation", "speaker"],
    "seed": "fixture",
    "exclusions": [{"source_annotation_id": "short-excluded"}],
}
GEOMETRY = {
    t.uid: PublisherPCM(t.audio, i * 100, i * 100 + 50, 44100, t.uid, True)
    for i, t in enumerate(POOL)
}
CONFLICTS = pcm_conflicts(POOL, GEOMETRY)


def test_extension_fills_explicit_totals_under_caps_repeat_limit_and_tie_breaks():
    added = extend(POOL, LOCKED, POLICY, GEOMETRY, CONFLICTS)
    tie = min(("long-a", "long-b"), key=lambda uid: keyed("fixture", "rank", uid))
    # Least-used dyad first; a speaker at cap, a repeated wording and an exclusion never qualify.
    assert [t.uid for t in added] == ["short-free-dyad", "medium-fresh", tie]
    check_extension(POOL, LOCKED, added, POLICY, GEOMETRY, CONFLICTS)
    assert extend(list(reversed(POOL)), LOCKED, POLICY, GEOMETRY, CONFLICTS) == added
    with pytest.raises(ValueError, match="cannot fill long quota"):
        extend(
            POOL,
            LOCKED,
            {**POLICY, "quotas": {"short": 2, "medium": 2, "long": 3}},
            GEOMETRY,
            CONFLICTS,
        )
    by_uid = {t.uid: t for t in POOL}
    for slot, substitute in ((0, "short-repeat"), (0, "short-excluded"), (1, "medium-speaker-cap")):
        swapped = [by_uid[substitute] if i == slot else t for i, t in enumerate(added)]
        with pytest.raises(ValueError, match="violates"):
            check_extension(POOL, LOCKED, swapped, POLICY, GEOMETRY, CONFLICTS)


def test_preparation_reproduces_frozen_selection_without_reselecting(tmp_path, monkeypatch):
    (tmp_path / "policy.json").write_text(json.dumps(POLICY))
    cfg = {"revision": "pinned", "expansion": "policy.json"}
    monkeypatch.setattr(prepare, "choose", lambda candidates, cfg, seed: (LOCKED, set(), {}))
    frozen = expanded_selection(
        SimpleNamespace(inputs=tmp_path, freeze=True),
        "ja",
        cfg,
        "seed",
        POOL,
        POOL,
        "held-out",
        GEOMETRY,
    )
    (tmp_path / "selection.json").write_bytes(json_bytes(frozen[1]))

    def reselect(*args, **kwargs):
        pytest.fail("frozen preparation reselected the fixture")

    monkeypatch.setattr(prepare, "choose", reselect)
    monkeypatch.setattr(prepare, "extend", reselect)
    args = SimpleNamespace(inputs=tmp_path, freeze=False)
    assert expanded_selection(args, "ja", cfg, "seed", POOL, POOL, "held-out", GEOMETRY) == frozen
    assert frozen[1]["achieved"]["length_bucket"]["short"] == {"legacy": 1, "added": 1, "total": 2}
    geometry = {
        **GEOMETRY,
        "long-a": replace(GEOMETRY["long-a"], pcm_sha256="lock-short"),
        "long-b": replace(GEOMETRY["long-b"], pcm_sha256="lock-short"),
    }
    with pytest.raises(ValueError, match="duplicates source PCM"):
        expanded_selection(args, "ja", cfg, "seed", POOL, POOL, "held-out", geometry)

    record = json.loads(json_bytes(frozen[1]))
    record["entries"][-2]["source_annotation_id"] = "medium-speaker-cap"
    (tmp_path / "selection.json").write_bytes(json_bytes(record))
    with pytest.raises(ValueError, match="violates"):
        expanded_selection(args, "ja", cfg, "seed", POOL, POOL, "held-out", GEOMETRY)
    with pytest.raises(ValueError, match="not reproducible"):
        expanded_selection(args, "ja", cfg, "seed", POOL[:-2], POOL[:-2], "held-out", GEOMETRY)


def test_pcm_match_uses_whole_slice_with_conservative_guard_for_mismatch():
    original = struct.pack("<100h", *range(100))
    vad_start = 0.75
    clip = original[52 * 2 : 77 * 2]
    pcm = publisher_pcm("a.wav", original, clip, vad_start, 100)
    assert (pcm.first_frame, pcm.past_last_frame, pcm.exact) == (52, 77, True)
    changed = clip[:-2] + b"\x00\x00"
    guarded = publisher_pcm("a.wav", original, changed, vad_start, 100)
    assert (guarded.first_frame, guarded.past_last_frame, guarded.exact) == (47, 78, False)


def test_extension_rejects_positive_padded_intersection_on_either_microphone():
    legacy = pooled("locked", 1, "d1", "a", "c1")
    same = pooled("same-mic", 1, "d1", "a", "c1")
    partner = pooled("partner-mic", 1, "d1", "b", "c1")
    safe = pooled("touches-guard", 1, "d1", "b", "c1")
    missing = pooled("unmatched", 1, "d2", "c", "c2")
    pool = [legacy, same, partner, safe, missing]
    pcm = {
        legacy.uid: PublisherPCM("a.wav", 0, 100, 44100, "1", False),
        same.uid: PublisherPCM("a.wav", 90, 110, 44100, "2", True),
        partner.uid: PublisherPCM("b.wav", 99, 120, 44100, "3", True),
        safe.uid: PublisherPCM("b.wav", 100, 120, 44100, "4", True),
        missing.uid: PublisherPCM("c.wav", 0, 25, 44100, "5", False),
    }
    policy = {**POLICY, "quotas": {"short": 2, "medium": 0, "long": 0}}
    conflicts = pcm_conflicts(pool, pcm)
    assert extend(pool, [legacy], policy, pcm, conflicts) == [safe]
    check_extension(pool, [legacy], [safe], policy, pcm, conflicts)
    for overlap in (same, partner):
        with pytest.raises(ValueError, match="overlaps"):
            check_extension(pool, [legacy], [overlap], policy, pcm, conflicts)
    with pytest.raises(ValueError, match="no unique exact"):
        check_extension(pool, [legacy], [missing], policy, pcm, conflicts)
    other = pooled("overlaps-accepted-addition", 1, "d1", "a", "c1")
    both = [*pool, other]
    pcm[other.uid] = PublisherPCM("a.wav", 110, 145, 44100, "6", True)
    conflicts = pcm_conflicts(both, pcm)
    check_extension(both, [legacy], [other], policy, pcm, conflicts)
    with pytest.raises(ValueError, match="overlaps"):
        check_extension(
            both,
            [legacy],
            [safe, other],
            {**policy, "quotas": {"short": 3, "medium": 0, "long": 0}},
            pcm,
            conflicts,
        )


def test_self_replay_is_one_speakers_unmixed_track_of_the_unchanged_replay_window():
    raw = (INPUTS / "replay-ja.json").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "64df741e5ed9b6334b9fab7c2d3c2ac0f26953057fc74837a832ec2f28eb531a"
    )
    replay = json.loads(raw)
    own = json.loads((INPUTS / "replay-ja-self.json").read_bytes())
    speaker = own["speaker_id"]
    window = ("source_session", "source_start_s", "source_end_s", "duration_s")
    assert own["derived_from_replay_window_id"] == replay["replay_window_id"]
    assert [own[k] for k in window] == [replay[k] for k in window]
    [(track, track_sha256)] = own["source_tracks"].items()
    assert track.split("/")[0] == speaker and replay["source_tracks"][track] == track_sha256
    assert own["turns"] == [t for t in replay["turns"] if t["speaker_id"] == speaker]
    assert own["partner_turns"] == [t for t in replay["turns"] if t["speaker_id"] != speaker]
    assert all(t["reference"] for t in own["turns"])
    assert set(own["paths"]) == set(own["sha256"]) == {"clean", "noise15"}
    assert set(own["paths"].values()).isdisjoint(replay["paths"].values())
    primary = {r["id"] for r in lines(INPUTS / "ja.jsonl")}
    assert primary.isdisjoint(t["id"] for t in replay["turns"])
    speech = Counter()
    for t in replay["turns"]:
        speech[t["speaker_id"]] += t["duration_s"]
    assert speaker == max(speech, key=speech.get)


def test_self_replay_speaker_ties_break_by_seeded_hash_not_order():
    tie = [
        turn("a1", 0, 2, speaker="a"),
        turn("b1", 2, 3, speaker="b"),
        turn("b2", 4, 5, speaker="b"),
    ]
    expected = min("ab", key=lambda s: keyed("seed", "self-replay", s))
    assert self_speaker(tie, "seed") == self_speaker(tie[::-1], "seed") == expected


def test_every_clean_japanese_input_has_one_source_only_card(tmp_path):
    rows = lines(INPUTS / "ja.jsonl")
    summary = check_cards(INPUTS / "cards-ja.jsonl", rows)
    assert summary["cards"] == 200
    cards = (INPUTS / "cards-ja.jsonl").read_bytes().splitlines()
    card = json.loads(cards[0])
    for broken in (
        cards[1:],
        [cards[0], *cards],
        [json.dumps({**card, "reference": card["reference"] + "？"}).encode(), *cards[1:]],
        [json.dumps({**card, "cohort": "added-80"}).encode(), *cards[1:]],
        [json.dumps({**card, "meaning_note": " "}).encode(), *cards[1:]],
        [
            json.dumps(
                {**card, "source_review": {**card["source_review"], "candidate_outputs_used": True}}
            ).encode(),
            *cards[1:],
        ],
    ):
        (tmp_path / "cards.jsonl").write_bytes(b"\n".join(broken) + b"\n")
        with pytest.raises(ValueError):
            check_cards(tmp_path / "cards.jsonl", rows)
