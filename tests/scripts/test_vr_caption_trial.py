import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from scripts import measure_vr_caption_motion as entry
from scripts import vr_caption_trial as trial


@pytest.mark.parametrize(
    ("size", "aspect", "owned", "expected"),
    [
        ([3072, 396], 0.5, True, "wide"),
        ([1536, 396], 1.0, True, "h2"),
        ([3072, 396], 1.0, True, None),
        ([3072, 396], 0.5, False, None),
        (None, 0.5, True, None),
    ],
)
def test_output_comparison_requires_observed_child_geometry(size, aspect, owned, expected):
    state = dict(
        render_pid_matches_child=owned, runtime_visible=True, texture_size=size, texel_aspect=aspect
    )
    assert entry.effective_output([dict(window="unchanged_idle", overlay=state)]) == expected


def test_terminal_pose_replaces_only_a_ready_unsubmitted_frame_of_the_same_scene():
    def handoff(generation, revision):
        return [
            {
                "scene_generation": revision,
                "render_generation": generation,
                "submission_attempt": generation,
                "stage": stage,
                "outcome": outcome,
                **dict.fromkeys(durations, 1),
            }
            for stage, (outcome, durations) in entry.TIMED_STAGES.items()
        ]

    first = handoff(1, 7)
    rest = handoff(2, 7)
    assert entry.ordered_handoff_revisions(first[:2] + rest)[1] is not None
    rest[0]["reason"] = "terminal_pose_recompose"
    assert entry.ordered_handoff_revisions(first[:2] + rest) == ({7}, None)
    for invalid in (first[:1], first[:3], handoff(1, 6)[:2]):
        assert entry.ordered_handoff_revisions(invalid + rest)[1] is not None
    assert entry.ordered_handoff_revisions(first[:2] + rest[:-1]) == (set(), "unfinished_handoff")


@pytest.fixture
def native(tmp_path):
    path = tmp_path / "synthetic_child.py"
    path.write_text(
        """import argparse, json, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("behavior")
p.add_argument("--case")
p.add_argument("--variant")
p.add_argument("--output", type=Path)
p.add_argument("--live", action="store_true")
a = p.parse_args()
a.output.mkdir()
def event(event, **fields):
    print(json.dumps({"event": event, **identity, **fields}), flush=True)
identity = {"case": a.case, "variant": a.variant, "mode": "live" if a.live else "offline"}
event("case_started")
if a.behavior != "no-cue":
    event("milestone", name="cue_complete")
event("milestone", name="ready")
aborted = False
if a.behavior == "wait":
    aborted = json.loads(sys.stdin.readline()) == {"command":"stop"}
if a.behavior == "hang":
    time.sleep(30)
terminal = {"status": "aborted" if aborted else "passed", "cleanup_complete": True, "physical_observed": False}
if a.behavior != "no-terminal":
    event("case_complete", **terminal)
if a.behavior == "mismatch":
    identity["case"] = "different-case"
if a.behavior == "false-observation":
    terminal["physical_observed"] = True
if a.behavior == "partial":
    del terminal["cleanup_complete"]
if a.behavior != "no-report":
    duration = 219 if a.behavior == "wrong-duration" else 220
    motion = {"motion_contract":"basic-scroll-v2", "duration_ms":duration, "presentation_contract":"compact-viewport-column-v2", "pixel_proof_contract":"viewport-and-compact-oracle-v2", "readings_contract":"fixed-panel-readings-v1"}
    if a.behavior == "old-contract":
        motion = {"push_duration_ms":220}
    if a.behavior == "stale-atlas":
        del motion["presentation_contract"]
    geometry = {"pitch_px":378,"viewport":[3072,792],"submitted_texture":[1536,396],"full_uv":[0,0,1,1]}
    payload = {**identity, **terminal, **motion, "geometry":geometry}
    if a.behavior.startswith("rest-"):
        from PIL import Image, PngImagePlugin
        geometry.update(pitch_px=2, viewport=[3072, 6], submitted_texture=[1536, 3])
        names = ["pair", "extra-rest", "second-rest", "idle"]
        payload["input_steps"] = [{"name":n} for n in names]
        payload["milestones"] = []
        for n in names:
            im = Image.new("RGBA", (3072,6), (100,20,30,0))
            if a.behavior=="rest-diff" and a.variant=="scroll" and n=="second-rest":
                im.putpixel((11,1),(101,20,30,0))
            meta = PngImagePlugin.PngInfo()
            meta.add_text("description", a.variant)
            im.save(a.output / (n+".png"), pnginfo=meta)
            payload["milestones"].append({"name":n, "phase_origin_ms":None, "shift_px":0, "published_shift_px":0, "validation":{"png":n+".png"}})
    (a.output / "report.json").write_text(json.dumps(payload), encoding="utf-8")
sys.exit(1 if aborted or a.behavior == "nonzero" else 0)
""",
        encoding="utf-8",
    )
    return path


@contextmanager
def operator(native, behavior, live=False, count=1):
    directory = native.parent / "session"
    directory.mkdir()
    plan = [
        {
            "number": i,
            "case": f"case{i}",
            "variant": "scroll",
            "estimated_seconds": 2,
            "title": "Synthetic",
            "observation": "Look",
        }
        for i in range(1, count + 1)
    ]
    with (directory / "commands.jsonl").open("w+b") as controls:
        yield trial.Operator(
            [sys.executable, str(native), behavior], directory, plan, live, controls
        )


def await_state(op, **wanted):
    end = time.monotonic() + 5
    while time.monotonic() < end:
        try:
            state = trial.load(op.directory / "current.json")
        except FileNotFoundError, PermissionError:
            pass
        else:
            if all(state.get(key) == value for key, value in wanted.items()):
                return state
        time.sleep(0.01)
    pytest.fail(f"did not observe {wanted} in {op.state}")


@pytest.mark.parametrize(
    "behavior",
    [
        "mismatch",
        "partial",
        "no-terminal",
        "no-cue",
        "no-report",
        "nonzero",
        "false-observation",
        "wrong-duration",
        "old-contract",
        "stale-atlas",
    ],
)
def test_exit_and_matched_complete_evidence_required(native, behavior):
    with operator(native, behavior) as op, pytest.raises((OSError, ValueError)):
        op.run()
    assert op.attempts[0]["status"] == "failed"
    assert op.attempts[0]["process_reaped"]
    assert op.attempts[0]["wearer"] == trial.UNOBSERVED


def test_successful_offline_child_is_not_wearer_evidence(native):
    with operator(native, "pass") as op:
        op.run()
    attempt = op.attempts[0]
    assert attempt["status"] == "completed" and attempt["native_cleanup_confirmed"]
    assert attempt["wearer"] == trial.UNOBSERVED
    with pytest.raises(ValueError, match="live case review"):
        trial.send_control(op.directory, "observe", 1, "readable")


@pytest.mark.parametrize("behavior", ["wait", "hang"])
def test_stop_reaps_only_owned_child_and_preserves_cleanup_boundary(native, behavior, monkeypatch):
    monkeypatch.setattr(trial, "GRACE_SECONDS", 0.5)
    with operator(native, behavior) as op, ThreadPoolExecutor(1) as pool:
        future = pool.submit(op.run)
        await_state(op, phase="running", milestone="ready")
        trial.send_control(op.directory, "stop", None, None)
        with pytest.raises(trial.Interrupted, match="operator stop"):
            future.result(timeout=4)
    attempt = op.attempts[0]
    assert attempt["status"] == "stopped" and attempt["stop_sent"] and attempt["process_reaped"]
    assert bool(attempt.get("kill_required")) == (behavior == "hang")
    assert attempt["native_cleanup_confirmed"] == (behavior == "wait")
    assert attempt["wearer"] == trial.UNOBSERVED


def test_keyboard_interrupt_gracefully_stops_active_case(native, monkeypatch):
    with operator(native, "wait") as op:
        original = op.command_now

        def interrupt_after_start(allowed):
            if op.state.get("milestone") == "ready":
                raise KeyboardInterrupt
            return original(allowed)

        monkeypatch.setattr(op, "command_now", interrupt_after_start)
        with pytest.raises(KeyboardInterrupt):
            op.run()
    assert op.attempts[0]["status"] == "stopped"
    assert op.attempts[0]["native_status"] == "aborted"
    assert op.attempts[0]["process_reaped"]


def test_repeat_and_skip_preserve_wearer_attribution(native):
    with operator(native, "pass", live=True, count=2) as op, ThreadPoolExecutor(1) as pool:
        future = pool.submit(op.run)
        await_state(op, phase="cue", attempt=1)
        trial.send_control(op.directory, "next", 1, None)
        await_state(op, phase="review", attempt=1)
        trial.send_control(op.directory, "pause", 1, None)
        await_state(op, phase="review", paused=True)
        trial.send_control(op.directory, "observe", 1, "B was readable")
        trial.send_control(op.directory, "repeat", 1, None)
        await_state(op, phase="cue", attempt=2, number=1)
        trial.send_control(op.directory, "next", 2, None)
        await_state(op, phase="review", attempt=2)
        trial.send_control(op.directory, "next", 2, None)
        await_state(op, phase="cue", attempt=3, number=2)
        trial.send_control(op.directory, "skip", 3, None)
        future.result(timeout=3)
    first, repeat, skipped = op.attempts
    assert first["wearer"] == {"status": "OWNER_REPORTED", "note": "B was readable"}
    assert repeat["native_report"] != first["native_report"]
    assert repeat["status"] == "completed" and repeat["wearer"] == trial.UNOBSERVED
    assert skipped["status"] == "skipped" and skipped["wearer"] == trial.UNOBSERVED
    assert "native_report" not in skipped


def test_live_guard_rejects_absent_runtime_before_openvr(tmp_path, monkeypatch):
    monkeypatch.setattr(entry, "hardware", lambda: {})
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(process_iter=lambda _: []))
    monkeypatch.setattr(entry, "OpenVR", lambda _: pytest.fail("must not initialize OpenVR"))
    with (
        pytest.raises(RuntimeError, match="vrcompositor"),
        entry.trial_runtime(tmp_path / "trial.exe"),
    ):
        pytest.fail("must not start a case")


def test_changed_candidate_rejects_live_run_before_runtime_access(native, tmp_path, monkeypatch):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    trial.save(
        prepared / "report.json",
        {
            **trial.MOTION,
            "mode": "offline",
            "status": "completed",
            "fingerprints": {"exe_sha256": "older"},
            "plan": [],
        },
    )
    monkeypatch.setattr(trial, "fingerprints", lambda _, **kwargs: {"exe_sha256": "newer"})
    monkeypatch.setattr(trial, "playlist", lambda *_: [])
    live = tmp_path / "live"

    def forbidden(_):
        pytest.fail("changed executable must not acquire live runtime resources")

    digest = trial.sha256(prepared / "report.json")
    assert trial.execute(native, live, prepared, True, forbidden, prepared_sha256=digest) != 0
    report = trial.load(live / "report.json")
    assert "matching offline rehearsal" in report["failure"]
    assert report["attempts"] == [] and report["status"] == "incomplete"


def test_descriptor_rejects_superseded_motion_at_the_same_duration():
    cases = [
        {
            "id": name,
            "variants": ["off", "scroll"],
            "estimated_seconds": 1,
            "title": name,
            "observation": "Inspect the survivor",
        }
        for name in dict(trial.PLAYLIST)
    ]
    descriptor = {"schema_version": 1, "cases": cases, "duration_ms": 220}
    with pytest.raises(ValueError, match="basic-scroll-v2"):
        trial.build_plan({**descriptor, **trial.MOTION, "motion_contract": "basic-scroll-v1"})
    with pytest.raises(ValueError, match="compact-viewport-column-v2"):
        trial.build_plan({**descriptor, "motion_contract": "basic-scroll-v2"})
    with pytest.raises(ValueError, match="viewport-and-compact-oracle-v2"):
        trial.build_plan(
            {
                **descriptor,
                "motion_contract": "basic-scroll-v2",
                "presentation_contract": "compact-viewport-column-v2",
            }
        )
    current = {**descriptor, **trial.MOTION}
    with pytest.raises(ValueError, match="fixed-panel-readings-v1"):
        trial.build_plan({k: v for k, v in current.items() if k != "readings_contract"})
    assert [
        (c["case"], c["variant"]) for c in trial.build_plan(current) if c["case"] == "placement"
    ] == [("placement", "off"), ("placement", "scroll")]
    cases[0]["variants"].append("push")
    with pytest.raises(ValueError, match="invalid case description"):
        trial.build_plan(current)


@pytest.mark.parametrize("stale", ["session", "native"])
@pytest.mark.parametrize(
    ("key", "required"),
    [("motion_contract", "basic-scroll-v2"), ("readings_contract", "fixed-panel-readings-v1")],
)
def test_same_fingerprints_cannot_admit_stale_motion_evidence(
    native, stale, key, required, monkeypatch
):
    with operator(native, "pass") as op:
        op.run()
    hashes = {"exe_sha256": "same"}
    trial.save(
        op.directory / "report.json",
        {
            "mode": "offline",
            "status": "completed",
            "fingerprints": hashes,
            "plan": op.plan,
            "attempts": op.attempts,
            **trial.MOTION,
        },
    )
    target = op.directory / (
        "report.json" if stale == "session" else op.attempts[0]["native_report"]
    )
    older = trial.load(target)
    older.pop(key)
    trial.save(target, older)
    monkeypatch.setattr(trial, "fingerprints", lambda *a, **kw: hashes)
    monkeypatch.setattr(trial, "playlist", lambda *_: op.plan)
    with pytest.raises(ValueError, match=required):
        trial.check_prepared(
            op.directory, native, op.directory, trial.sha256(op.directory / "report.json")
        )


@pytest.mark.parametrize(
    ("case", "displacements", "inks", "broken", "field", "wrong"),
    [
        (
            "placement",
            {
                "full-up": 378,
                "upper-insertion": -378,
                "peer-push": 378,
                "peer-middle": 150,
                "peer-retarget": 450,
            },
            {"clear": 0},
            "bottom-expired",
            "published_shift_px",
            -189,
        ),
        (
            "placement",
            {
                "full-up": 378,
                "upper-insertion": -378,
                "peer-push": 378,
                "peer-middle": 150,
                "peer-retarget": 450,
            },
            {"clear": 0},
            "top-expired",
            "published_shift_px",
            189,
        ),
        (
            "reuse",
            {"full-up": 378, "mid-scroll": 150, "retarget": 450},
            {},
            "retarget",
            "published_shift_px",
            378,
        ),
        (
            "interrupt",
            {
                "full-up": 378,
                "partner-expired": 70,
                "pair-again": -378,
                "fast-retarget": 655,
                "empty-viewport": 815,
                "re-entry": 180,
            },
            {"empty-viewport": 0, "clear": 0},
            "empty-viewport",
            "visible_ink",
            3,
        ),
        (
            "interrupt",
            {
                "full-up": 378,
                "partner-expired": 70,
                "pair-again": -378,
                "fast-retarget": 655,
                "empty-viewport": 815,
                "re-entry": 180,
            },
            {"empty-viewport": 0, "clear": 0},
            "fast-retarget",
            "published_shift_px",
            378,
        ),
    ],
)
def test_completed_landmarks_need_matching_signed_motion_and_pixels(
    case, displacements, inks, broken, field, wrong
):
    marks = {
        name: {
            "name": name,
            "published_shift_px": displacements.get(name, 0),
            "validation": {"output_bytes": 3072 * 792 * 4, "visible_ink": inks.get(name, 10)},
        }
        for name in trial.LANDMARKS[case]
    }
    report = {
        "case": case,
        "variant": "scroll",
        "mode": "offline",
        "milestones": list(marks.values()),
        "geometry": {
            "pitch_px": 378,
            "viewport": [3072, 792],
            "submitted_texture": [1536, 396],
            "full_uv": [0, 0, 1, 1],
        },
    }
    trial.check_landmarks(report)
    target = marks[broken]["validation"] if field == "visible_ink" else marks[broken]
    target[field] = wrong
    with pytest.raises(ValueError):
        trial.check_landmarks(report)


@pytest.mark.parametrize("variant", ["off", "scroll"])
def test_static_comparison_rejects_a_taller_submitted_texture_for_either_arm(variant):
    report = {
        "case": "static",
        "variant": variant,
        "mode": "offline",
        "geometry": {
            "pitch_px": 378,
            "viewport": [3072, 792],
            "submitted_texture": [1536, 396],
            "full_uv": [0, 0, 1, 1],
        },
    }
    trial.check_landmarks(report)
    report["geometry"]["submitted_texture"][1] = 2794
    with pytest.raises(ValueError, match="3072"):
        trial.check_landmarks(report)


@pytest.mark.parametrize(
    "fault", ["shared-missing", "shared-changed", "sibling", "traversal", "duplicate", "new-module"]
)
def test_build_source_hash_changes_block_preparation_with_unchanged_executable(tmp_path, fault):
    names = [
        "native/overlay/" + p
        for p in (
            "Cargo.toml",
            "Cargo.lock",
            "build.rs",
            "src/readings.rs",
            "src/renderer/ruby.rs",
            "examples/caption_motion_trial/reading-fixtures.json",
            "examples/caption_motion_trial/main.rs",
        )
    ]
    shared = "native/windows_version.rs"
    names.insert(0, shared)
    stage = tmp_path / "stage"
    (stage / "checks").mkdir(parents=True)
    for name in names:
        source = tmp_path / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("at-build")
    manifest = stage / "checks/source.sha256"
    lines = [f"{trial.sha256(tmp_path/name)}  {name}\n" for name in names]
    manifest.write_text("".join(lines))
    assert trial.producer_fingerprint(stage, tmp_path) == trial.sha256(manifest)
    if fault == "shared-missing":
        manifest.write_text("".join(lines[1:]))
        reason = "omits native/windows_version.rs"
    elif fault == "shared-changed":
        (tmp_path / shared).write_text("version source changed")
        reason = "changed since the candidate build"
    elif fault in ("sibling", "traversal", "duplicate"):
        alias = {
            "sibling": "native/unrelated.rs",
            "traversal": "native/overlay/../windows_version.rs",
            "duplicate": shared,
        }[fault]
        manifest.write_text("".join(lines) + lines[0].replace(shared, alias))
        reason = "invalid or duplicate"
    else:
        (tmp_path / names[-1]).with_name("new_renderer.rs").write_text("new compiled module")
        reason = "omits .*new_renderer.rs"
    with pytest.raises(ValueError, match=reason):
        trial.producer_fingerprint(stage, tmp_path)


@pytest.mark.parametrize(
    "different", [False, True], ids=["metadata-only", "rgb-diff-with-unchanged-alpha"]
)
def test_all_native_children_passing_is_not_sufficient_for_live_admission(
    native, tmp_path, monkeypatch, different
):
    pytest.importorskip("PIL")
    plan = [
        {
            "number": 1,
            "case": "paired-fixture",
            "variant": "scroll",
            "estimated_seconds": 1,
            "title": "Large calibration",
            "observation": "Compare settled pixels",
        }
    ]
    hashes = {"exe_sha256": "synthetic"}
    monkeypatch.setattr(trial, "fingerprints", lambda _, **kwargs: hashes)
    monkeypatch.setattr(trial, "playlist", lambda *_: plan)
    monkeypatch.setattr(trial, "OFFLINE_REFERENCES", {"paired-fixture"})
    monkeypatch.setattr(trial.rest, "EXPECTED", {"paired-fixture": {"pair", "second-rest", "idle"}})
    operator_type = trial.Operator

    def operator_fixture(command, *args):
        return operator_type(
            [sys.executable, str(native), "rest-diff" if different else "rest-equal"], *args
        )

    monkeypatch.setattr(trial, "Operator", operator_fixture)

    def no_runtime(*_):
        pytest.fail("offline rehearsal or invalid preparation touched runtime")

    directory = tmp_path / "prepared"
    rc = trial.execute(native, directory, None, False, no_runtime)
    r = trial.load(directory / "report.json")
    assert (
        r["attempts"][0]["native_status"]
        == r["offline_companions"]["paired-fixture"]["native_status"]
        == "passed"
    )
    comparison = r["paired_rest"]
    assert [f["milestone"] for f in comparison["frames"]] == [
        "pair",
        "extra-rest",
        "second-rest",
        "idle",
    ]

    card = directory / "session.json"

    def rejected(target, digest):
        code = trial.execute(native, target, directory, True, no_runtime, prepared_sha256=digest)
        assert code != 0
        failure = trial.load(target / "report.json")
        assert failure["attempts"] == []
        return failure["failure"]

    if different:
        assert rc != 0 and comparison["status"] == "failed" and not card.exists()
        assert comparison["frames"][2]["different_pixel_bounds"] == [11, 1, 12, 2]
        rejected(tmp_path / "live", trial.sha256(directory / "report.json"))
    else:
        assert rc == 0 and comparison["status"] == "passed"
        assert all(f["off_sha256"] != f["scroll_sha256"] for f in comparison["frames"])
        argv = trial.load(card)["session_argv"]
        digest = argv[argv.index("--prepared-sha256") + 1]
        monkeypatch.setattr(trial.rest, "decoder", no_runtime)
        accepted = trial.check_prepared(directory, native, directory, digest)
        assert accepted == (hashes, plan, comparison)
        assert "--prepared-sha256" in rejected(tmp_path / "unsealed", None)
        (directory / comparison["frames"][2]["scroll"]).unlink()
        rejected(tmp_path / "live", digest)


def test_missing_decoder_records_actionable_offline_failure(native, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    directory = tmp_path / "no-decoder"
    assert trial.execute(native, directory, None, False, None) != 0
    report = trial.load(directory / "report.json")
    assert report["paired_rest"]["status"] == "not_performed"
    assert "requires Pillow" in report["failure"] and not report["attempts"]


def test_omitting_same_settled_frame_on_both_sides_cannot_hide_it():
    names = ["pair", "idle"]
    report = {
        "input_steps": [{"name": n} for n in names],
        "milestones": [
            {
                "name": n,
                "phase_origin_ms": None,
                "shift_px": 0,
                "published_shift_px": 0,
                "validation": {"png": n + ".png"},
            }
            for n in names
        ],
    }
    with pytest.raises(ValueError, match="second-rest"):
        trial.rest.rest_names("large", report, report)
