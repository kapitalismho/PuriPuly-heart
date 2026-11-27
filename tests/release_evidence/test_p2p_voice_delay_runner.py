import json
from argparse import Namespace

import pytest

from benchmarks.p2p import voice_delay as probe


def test_only_explicit_unique_profiles_are_eligible():
    def state(*profiles, puri=0):
        return {"clients": [dict(profile=p, pid=i + 1) for i, p in enumerate(profiles)], "puri": puri}

    assert probe.targets(state("0", "1"), "same_pc_proctap") == (2, [])
    assert probe.targets(state("0", "1"), "same_pc_loopback") == (None, [])
    for invalid in (state("0"), state("0", "1", "1"), state("0", "unknown"), state("0", "1", puri=1)):
        assert probe.targets(invalid, "same_pc_proctap")[1]
    assert probe.targets(state("0"), "device_mic") == (None, [])
    assert probe.targets(state("0", "1"), "device_mic")[1]


@pytest.mark.parametrize("lag, lost_at, stages", [
    (120, None, ["smoke"] + ["stage1"] * 5 + ["stage2"] * 12),
    (300, None, ["smoke"] + ["stage1"] * 5),
    (120, 2, ["smoke", "stage1"]),
])
def test_private_run_retains_attempts_and_stops_on_route_loss(tmp_path, monkeypatch, lag, lost_at, stages):
    from benchmarks.p2p import voice_delay_analysis as analysis, voice_delay_audio as audio

    args = Namespace(path="same_pc_proctap", device=None, region="test", world="test",
                     noise_suppression="unknown", output_root=tmp_path)
    state = {"puri": 0, "clients": [dict(profile="0", pid=1), dict(profile="1", pid=2)]}
    clips = {key: key for key in probe.FIXTURE_IDS}
    played = []
    waits = []
    clock = [0.0]
    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds

    def capture(path, device, pid, stimulus, *, expected_routes):
        assert pid == 2 and expected_routes == {"listener": "B"}
        played.append(stimulus)
        return None, None, {"cleanup_confirmed": True}

    def score(ref, listener, stimulus):
        return {"rejected": None if stimulus == probe.FIXTURE_IDS[2] and len(played) > 1
                else "ambiguous_correlation_peak", "flags": [], **dict.fromkeys(probe.LAGS, lag),
                "clip_match": {"lag_ms": lag, **dict.fromkeys(("reference", "listener"),
                               {"matched": True, "issue": None})}}

    def current():
        if lost_at == len(played) + 1:
            return {"puri": 0, "clients": [dict(profile="0", pid=1), dict(profile="1", pid=99)]}
        return state

    monkeypatch.setattr(probe.time, "sleep", sleep)
    monkeypatch.setattr(probe.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(probe, "cim", lambda _: {"cpu": [], "gpu": []})
    monkeypatch.setattr(probe, "processes", current)
    monkeypatch.setattr(audio, "capture_trial", capture)
    monkeypatch.setattr(analysis, "analyze", score)
    code = probe.measure(args, state, clips, {"audio": {"routes": {"listener": "B"}}})
    assert code == (1 if lost_at else 0)
    folder, = tmp_path.iterdir()
    rows = [json.loads(line) for line in (folder / "voice_delay_trials.jsonl").read_text().splitlines()]
    assert [r["stage"] for r in rows] == stages
    assert len(played) == len(stages) - bool(lost_at)
    assert rows[0]["rejected"] == "ambiguous_correlation_peak"
    assert waits.count(300) == stages.count("stage2") // 4
    assert all(gap in (10, 300) for gap in waits)
    report = (folder / "results.md").read_text(encoding="utf-8")
    if lost_at:
        assert "process identity" in rows[-1]["rejected"] and "No delay" in report
    else:
        accepted = sum(r["stage"] != "smoke" and not r["rejected"] for r in rows)
        assert f"Accepted {accepted} of {len(rows) - 1}" in report
        assert "nine-numbers" in report
