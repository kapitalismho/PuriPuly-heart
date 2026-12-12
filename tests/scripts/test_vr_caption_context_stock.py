import copy
import hashlib
import json

import pytest

pytest.importorskip("PIL")
from PIL import Image

from scripts import vr_caption_context_stock as stock
from scripts import vr_caption_rest as rest
from scripts import vr_caption_trial as trial


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def rgba(raw):
    b, g, r, a = raw
    return tuple(min(255, (v * 255 + a // 2) // a) if a else 0 for v in (r, g, b)) + (a,)


def delta(size):
    return {
        "equal": True,
        "compared_bytes": size,
        "changed_pixels": 0,
        "changed_channels": [0] * 4,
        "first": [],
    }


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(stock, "WIDTH", 2)
    monkeypatch.setattr(stock, "HEIGHT", 1)
    monkeypatch.setattr(stock, "RAW_HEIGHT", 2)
    names = [*stock.GENERATIONS, "idle"]
    monkeypatch.setattr(rest, "EXPECTED", {"readings": set(names) - {"guide-ready"}})
    proofdir = tmp_path / "evidence"
    job = proofdir / "attempt-1"
    base = tmp_path / "attempts"
    paired = {}
    ident = {**stock.PRODUCTION, "resources_sha256": {"font": "a tested font"}}
    seal = {
        "original_manifest": stock.REFERENCE_SOURCE,
        "drivers": {},
        "sealed_native_files": {},
        "instrumentation_patch": hashlib.sha256(b"patch").hexdigest(),
    }
    proofdir.mkdir()
    (proofdir / "instrumentation.patch").write_bytes(b"patch")
    save(proofdir / "source-binding.json", seal)
    monkeypatch.setattr(stock, "SOURCE_BINDING", trial.sha256(proofdir / "source-binding.json"))
    job.mkdir()
    (job / "bin").mkdir()
    (job / "bin/ctx_stock.exe").write_bytes(b"diagnostic")
    save(
        job / "binaries.json",
        {
            "source_binding": stock.SOURCE_BINDING,
            "patch": seal["instrumentation_patch"],
            "exe": trial.sha256(job / "bin/ctx_stock.exe"),
            "assets": ident["resources_sha256"],
            "assertions_enabled": True,
        },
    )
    images = {}
    exits = {}
    decision = {
        "pairs": {},
        "stock_reproductions": {},
        "issues": [],
        "differing_pairs_or_publications": [],
        "negatives": {},
    }
    for mode in stock.MODES:
        r = {
            "case": "readings",
            "mode": "offline",
            "variant": mode,
            "geometry": {"viewport": [2, 1], "calibration": 1.0},
            "input_steps": [{"name": n} for n in names],
            "milestones": [],
            "producer": {
                "backend": "d3d11_hardware",
                "adapter": {"dxgi_luid": {"high": 0, "low": 10}},
            },
        }
        folder = base / mode
        folder.mkdir(parents=True)
        paired["readings", mode] = [(folder, r)]
        hist = f"{mode}-historical-stock"
        exits[hist] = 0
        controls = decision["stock_reproductions"][mode] = {}
        observed = []
        for g, end in stock.END.items():
            moving = (mode, g) == ("scroll", 7)
            color = bytes((1, g, 20 + (mode == "scroll"), 128))
            still = bytes((0, g, 70, 255))
            submitted = color + bytes(4)
            zero = (still + bytes(4)) if moving else submitted
            raw = zero + bytes(8)
            candidate = f"{mode}-candidate-{g}"
            exits[candidate] = 0
            c = job / candidate
            c.mkdir()
            for n, data in (
                ("pristine-before.column", raw),
                ("pristine-after.column", raw),
                ("repeat-0.bgra", zero),
                ("repeat-1.bgra", zero),
                (end + ".bgra", submitted),
            ):
                (c / n).write_bytes(data)
            for n in (f"g{g}-first.bgra", f"g{g}.bgra"):
                p = job / hist / n
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(raw)
                controls[n] = trial.sha256(p)
            for name in [n for n in names if stock.GENERATIONS.get(n) == g]:
                shift = 0.5 if moving else 0
                mark = {
                    "name": name,
                    "published_generation": g,
                    "published_frame_id": g,
                    "published_pose_sample_ms": g,
                    "due_ms": g + (name == "overflow-hold"),
                    "slots": [{"text": str(g)}],
                    "published_shift_px": shift,
                    "shift_px": shift,
                    "phase_origin_ms": 0 if moving else None,
                    "validation": {"png": name + ".png"},
                }
                r["milestones"].append(mark)
                observed.append(stock.publication(mark))
                im = Image.new("RGBA", (2, 1))
                im.putpixel((0, 0), rgba(color))
                im.save(folder / (name + ".png"))
                images[mode, name] = folder / (name + ".png")
            row = decision["pairs"][f"{mode}-{g}"] = {
                "candidate_reproduction": {p.name: trial.sha256(p) for p in c.iterdir()},
                "candidate_context": {"inputs": g, "paint_and_ownership_sha256": "recorded order"},
                "candidate_endpoint_program": {"distinct_zero_destinations": [1, 2]},
                "reference_twins_equal": True,
                "reference_twin_hashes": [],
                "twins": {},
            }
            for twin in ("a", "b"):
                ref = f"{mode}-reference-{g}-{twin}"
                exits[ref] = 0
                q = job / ref
                q.mkdir()
                save(
                    q / "reference.json",
                    {"mode": mode, "end": g, "marks": observed, **r["producer"]},
                )
                for n, data in (("canonical", raw), ("final", zero), ("submitted", submitted)):
                    (q / (n + ".bgra")).write_bytes(data)
                (q / "context.jsonl").write_text("independent history\n")
                row["reference_twin_hashes"].append(
                    [trial.sha256(q / (n + ".bgra")) for n in ("canonical", "final", "submitted")]
                )
                row["twins"][twin] = {
                    "environment_identical": True,
                    "first_different_event": None,
                    "reference_context": row["candidate_context"],
                    "terminal_physical_binding": {
                        "source": 3,
                        "destination": 1,
                        "physical_copy": [0, 0, 2, 1],
                        "target_rows": 1,
                    },
                    **{
                        k: delta(size)
                        for k, size in (
                            ("raw", 16),
                            ("physical_zero_0", 8),
                            ("physical_zero_1", 8),
                            ("last_actual_publication", 8),
                        )
                    },
                }
        r["milestones"].append(
            {
                "name": "idle",
                "shift_px": 0,
                "published_shift_px": 0,
                "phase_origin_ms": None,
                "validation": {"png": "idle.png"},
            }
        )
        Image.new("RGBA", (2, 1)).save(folder / "idle.png")
        images[mode, "idle"] = folder / "idle.png"
    monkeypatch.setattr(stock, "FIXTURE", stock.digest([r["geometry"], r["input_steps"]]))
    for key, size, chan, xy in (
        ("outermost_raw_alpha", 16, 3, [1, 1]),
        ("actual_divider_green", 8, 1, [1, 0]),
    ):
        dif = [int(i == chan) for i in range(4)]
        decision["negatives"][key] = {
            "equal": False,
            "compared_bytes": size,
            "changed_pixels": 1,
            "changed_channels": dif,
            "first": [{"xy": xy, "candidate": dif, "reference": [0] * 4}],
        }
    plan = []
    for mode in stock.MODES:
        plan.append([mode, "split", "stock", 13, "historical-stock"])
        for g in stock.END:
            plan.extend(
                (
                    [mode, "reference", "reference", g, f"reference-{g}-b"],
                    [mode, "candidate", "history" if g == 13 else "repeat", g, f"candidate-{g}"],
                    [mode, "reference", "reference", g, f"reference-{g}-a"],
                )
            )
    save(job / "plan.json", plan)
    save(job / "native-exits.json", exits)
    save(job / "decision.json", decision)
    monkeypatch.setattr(stock, "DECISION", trial.sha256(job / "decision.json"))

    def freeze():
        save(
            job / "proof.json",
            {
                p.relative_to(job).as_posix(): trial.sha256(p)
                for p in job.rglob("*")
                if p.is_file() and p.name != "proof.json"
            },
        )
        monkeypatch.setattr(stock, "ARTIFACT_MANIFEST", trial.sha256(job / "proof.json"))

    freeze()

    def bind():
        return stock.verify(tmp_path, proofdir, ident, trial.load, trial.sha256)

    def compare(*, previous=None):
        return rest.compare(
            base,
            paired,
            codec=None if previous else rest.decoder(),
            previous=previous,
            context=bind(),
            artifact_root=tmp_path,
        )

    return job, images, paired, compare, freeze, bind


def test_different_arms_match_only_their_own_stock_and_all_repeats(fixture):
    _, images, paired, compare, _, _ = fixture
    old = compare()
    assert old["status"] == "passed", old
    by_name = {f["milestone"]: f for f in old["frames"]}
    assert not by_name["guide-ready"]["rest"]
    assert all(
        not by_name[n]["cross_variant_equal"]
        and by_name[n]["different_pixel_bounds"] == [0, 0, 1, 1]
        and by_name[n]["each_variant_matches_context_stock"]
        for n in stock.GENERATIONS
    )
    assert (
        by_name["idle"]["rest"]
        and by_name["idle"]["cross_variant_equal"]
        and by_name["idle"]["each_variant_matches_context_stock"] is None
    )
    assert compare(previous=old) == old
    original, r = paired["readings", "scroll"][0]
    repeat = original.parent / "repeat"
    repeat.mkdir()
    for p in original.glob("*.png"):
        (repeat / p.name).write_bytes(p.read_bytes())
    paired["readings", "scroll"].append((repeat, copy.deepcopy(r)))
    (repeat / "overflow-hold.png").write_bytes(images["off", "overflow-hold"].read_bytes())
    assert compare()["status"] == "failed"


def test_adapter_identity_is_local_to_each_capture_run(fixture):
    _, _, paired, compare, _, _ = fixture
    for mode in stock.MODES:
        paired["readings", mode][0][1]["producer"]["adapter"]["dxgi_luid"]["low"] = 20
    receipt = compare()
    assert receipt["status"] == "passed"
    assert receipt["context_stock"]["reference_producer"]["adapter"]["dxgi_luid"]["low"] == 10
    assert receipt["capture_producer"]["adapter"]["dxgi_luid"]["low"] == 20
    assert compare(previous=receipt) == receipt
    for mode in stock.MODES:
        paired["readings", mode][0][1]["producer"]["adapter"]["dxgi_luid"]["low"] = 30
    assert compare(previous=receipt)["status"] == "failed"
    paired["readings", "off"][0][1]["producer"]["adapter"]["dxgi_luid"]["low"] = 20
    assert "mixed adapters" in compare()["failure"]


def test_unchanged_endpoint_cannot_hide_different_motion_history(fixture):
    job, _, _, compare, freeze, _ = fixture
    for twin in ("a", "b"):
        path = job / f"scroll-reference-8-{twin}/reference.json"
        witness = trial.load(path)
        witness["marks"][0]["published_ns"] += 1
        save(path, witness)
    freeze()
    assert "publication history" in compare()["failure"]


def test_admission_rejects_rewritten_cross_mode_result(tmp_path, fixture):
    _, _, _, compare, _, _ = fixture
    receipt = compare()
    assert receipt["status"] == "passed"
    frame = next(f for f in receipt["frames"] if f["milestone"] == "guide-rest")
    assert not frame["cross_variant_equal"] and frame["each_variant_matches_context_stock"]
    path = tmp_path / "report.json"
    trial.save(path, {"paired_rest": receipt})
    original = trial.sha256(path)
    frame.update(cross_variant_equal=True, different_pixel_bounds=None)
    trial.save(path, {"paired_rest": receipt})
    with pytest.raises(ValueError, match="differs from the offline session card"):
        trial.check_prepared(tmp_path, tmp_path / "unused.exe", tmp_path, original)


@pytest.mark.parametrize(
    "fault",
    [
        "wrong-mode",
        "wrong-generation",
        "wrong-calibration",
        "wrong-backend",
        "wrong-submit",
        "missing-hold",
        "one-channel",
        "same-wrong-both",
        "g7-zero",
        "uncovered-mismatch",
        "changed-after-prepare",
    ],
)
def test_wrong_publication_or_pixel_never_gets_context_credit(fixture, fault):
    job, images, paired, compare, _, _ = fixture
    old = compare()
    assert old["status"] == "passed"
    _, report = paired["readings", "scroll"][0]
    m = report["milestones"][1]
    if fault == "wrong-mode":
        report["variant"] = "off"
    elif fault == "wrong-generation":
        m["published_generation"] += 1
    elif fault == "wrong-calibration":
        report["geometry"]["calibration"] = 1.1
    elif fault == "wrong-backend":
        for side in stock.MODES:
            paired["readings", side][0][1]["producer"]["backend"] = "software"
    elif fault == "wrong-submit":
        m["published_frame_id"] += 1
    elif fault == "missing-hold":
        for side in stock.MODES:
            r = paired["readings", side][0][1]
            r["milestones"] = [x for x in r["milestones"] if x["name"] != "overflow-hold"]
            r["input_steps"] = [x for x in r["input_steps"] if x["name"] != "overflow-hold"]
    elif fault == "g7-zero":
        raw = (job / "scroll-reference-7-a/final.bgra").read_bytes()
        im = Image.new("RGBA", (2, 1))
        im.putpixel((0, 0), rgba(raw[:4]))
        im.save(images["scroll", "guide-ready"])
    else:
        n = "idle" if fault == "uncovered-mismatch" else "guide-rest"
        p = images["scroll", n]
        with Image.open(p) as im:
            v = im.getpixel((0, 0))
            im.putpixel((0, 0), (v[0] ^ 1, *v[1:]))
            im.save(p)
        if fault == "same-wrong-both":
            images["off", n].write_bytes(p.read_bytes())
    result = compare(previous=old if fault == "changed-after-prepare" else None)
    assert result["status"] == "failed", result


@pytest.mark.parametrize(
    "fault",
    [
        "wrong-twin",
        "wrong-twin-mode",
        "reused-reference-run",
        "missing-artifact",
        "raw-tail",
        "divider-channel",
        "wrong-production",
        "wrong-reference-source",
        "replaced-control",
    ],
)
def test_proof_rebound_before_describe_or_runtime(tmp_path, fixture, monkeypatch, fault):
    job, _, _, _, freeze, bind = fixture
    first = bind()
    if fault == "wrong-production":
        monkeypatch.setitem(stock.PRODUCTION, "trial_exe_sha256", "different executable")
    elif fault == "wrong-reference-source":
        monkeypatch.setattr(stock, "REFERENCE_SOURCE", "different reference")
    elif fault == "missing-artifact":
        (job / "scroll-reference-8-b/submitted.bgra").unlink()
    elif fault == "reused-reference-run":
        p = job / "plan.json"
        arms = json.loads(p.read_bytes())
        arms = [a if a[-1] != "reference-8-b" else [*a[:-1], "reference-8-a"] for a in arms]
        save(p, arms)
        freeze()
    elif fault == "wrong-twin-mode":
        p = job / "scroll-reference-8-b/reference.json"
        o = trial.load(p)
        o["mode"] = "off"
        save(p, o)
        freeze()
    elif fault == "wrong-twin":
        p = job / "scroll-reference-8-b/submitted.bgra"
        p.write_bytes((job / "off-reference-8-b/submitted.bgra").read_bytes())
        freeze()
    else:
        p = (
            job
            / {
                "raw-tail": "off-reference-7-a/canonical.bgra",
                "divider-channel": "off-reference-7-b/final.bgra",
                "replaced-control": "off-historical-stock/g8-first.bgra",
            }[fault]
        )
        data = bytearray(p.read_bytes())
        data[-1 if fault == "raw-tail" else 5] ^= 1
        p.write_bytes(data)
        freeze()
    prepared = tmp_path / "prepared"
    save(prepared / "report.json", {"fingerprints": {"context_stock": first}})
    monkeypatch.setattr(trial, "fingerprints", lambda *a, **kw: {"context_stock": bind()})
    monkeypatch.setattr(
        trial, "playlist", lambda *a: pytest.fail("unbound stock reached native describe")
    )
    with pytest.raises((OSError, ValueError)):
        trial.check_prepared(
            prepared, tmp_path / "unused.exe", tmp_path, trial.sha256(prepared / "report.json")
        )
