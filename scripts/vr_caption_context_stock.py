"""Exact, audited same-mode stock references for the frozen readings fixture."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

if __package__:
    from .vr_caption_quality import bound_files, require
else:
    from vr_caption_quality import bound_files, require

SCHEMA = "same-mode-context-stock-v1"
ARTIFACT_MANIFEST = "d094f3c50010df5e9776ba686b6ac958aae9dabd0f2a0e0e523588aad1a39960"
DECISION = "0f8af5a2b4b505c2738ba2d2dc7f401a801fac967abc2edea011b3cb491e8d14"
SOURCE_BINDING = "79e6393e52fdba0e8d1eb5e081ffc426ac99d5f263afed58c049f0e41ee801c8"
REFERENCE_SOURCE = "88134817f7074dd7c381128a4b2fb4b751f6c901194dde5dd4b76d3a3474858f"
PRODUCTION = {
    "native_source_manifest_sha256": "f8b023532d5a558d16cc92895d0a3c82466173ed2ed3bea4a9bd14883ca91286",
    "production_exe_sha256": "26765e421d2a2ca5a03e2dcf7f50a55e75377720476ab47c0cfc630c77f0ae59",
    "trial_exe_sha256": "4538426cf4e543170e26629aefa9a18f89bc9a454e948cd5b3e7dab2af190009",
}
FIXTURE = "af04756e396a2f45d9a03f6696063eb78fa1c70be2cc1834745c53db32d1a849"
GENERATIONS = {
    "guide-ready": 7,
    "guide-rest": 8,
    "overflow": 12,
    "overflow-hold": 12,
    "cue-removal": 13,
}
END = {7: "guide-ready", 8: "guide-rest", 12: "overflow-hold", 13: "cue-removal"}
MODES = ("off", "scroll")
WIDTH, HEIGHT, RAW_HEIGHT = 3072, 792, 1068


def digest(value):
    data = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def publication(mark):
    return {
        "name": mark["name"],
        "generation": mark["published_generation"],
        "serial": mark["published_frame_id"],
        "published_ns": round(mark["published_pose_sample_ms"] * 1e6),
        "due": round(mark["due_ms"] * 1e6),
        "shift_bits": int.from_bytes(struct.pack("<d", mark["published_shift_px"]), "little"),
        "turns": mark["slots"],
    }


def producer(record):
    luid = record["adapter"]["dxgi_luid"]
    high, low = luid["high"], luid["low"]
    require(
        record["backend"] == "d3d11_hardware"
        and type(high) is int
        and -(2**31) <= high < 2**31
        and type(low) is int
        and 0 <= low < 2**32,
        "missing D3D11 hardware producer identity",
    )
    return {"backend": record["backend"], "adapter": {"dxgi_luid": {"high": high, "low": low}}}


def capture_producer(artifacts):
    observed = None
    for attempts in artifacts.values():
        for _, report in attempts:
            current = producer(report["producer"])
            require(
                observed is None or observed == current, "mixed adapters within one capture run"
            )
            observed = current
    require(observed is not None, "missing capture producer")
    return observed


def source_refs(mode, generation, folder, files, row, load):
    end = END[generation]
    candidate = f"{mode}-candidate-{generation}"
    raw, zero, submitted = (
        files[f"{candidate}/{name}"]
        for name in ("pristine-before.column", "repeat-0.bgra", f"{end}.bgra")
    )
    require(
        raw == files[f"{candidate}/pristine-after.column"]
        and zero == files[f"{candidate}/repeat-1.bgra"],
        "source or zero continuation changed",
    )
    moving = mode == "scroll" and generation == 7
    require((submitted != zero) == moving, "moving publication confused with zero continuation")
    captured = row["candidate_reproduction"]
    require(
        all(files[f"{candidate}/{name}"] == value for name, value in captured.items()),
        "candidate did not reproduce its archived captures",
    )
    context = row["candidate_context"]
    require(
        context["inputs"] == generation
        and row["reference_twins_equal"] is True
        and len(set(row["candidate_endpoint_program"]["distinct_zero_destinations"])) == 2,
        "missing distinct zero outputs or twins",
    )
    names = [name for name, g in GENERATIONS.items() if g == generation]
    marks = {}
    witness = None
    require(
        row["reference_twin_hashes"] == [[raw, zero, submitted]] * 2,
        "both independent stock results are required",
    )
    runs = [folder / f"{mode}-reference-{generation}-{t}" / "context.jsonl" for t in ("a", "b")]
    require(
        not runs[0].samefile(runs[1]), "one recorded reference execution supplied as both twins"
    )
    for twin in ("a", "b"):
        ref = f"{mode}-reference-{generation}-{twin}"
        paths = [f"{ref}/{name}.bgra" for name in ("canonical", "final", "submitted")]
        hashes = [files[name] for name in paths]
        require(
            hashes == [raw, zero, submitted],
            f"{ref}: complete raw, zero or actual publication differs",
        )
        require(
            all(
                (folder / p).stat().st_size == WIDTH * h * 4
                for p, h in zip(paths, (RAW_HEIGHT, HEIGHT, HEIGHT), strict=True)
            ),
            "truncated stock raster",
        )
        t = row["twins"][twin]
        copy = t["terminal_physical_binding"]
        require(
            t["environment_identical"] is True
            and t["first_different_event"] is None
            and t["reference_context"]["paint_and_ownership_sha256"]
            == context["paint_and_ownership_sha256"]
            and copy["source"] != copy["destination"]
            and copy["physical_copy"] == [0, 0, WIDTH, HEIGHT]
            and copy["target_rows"] == HEIGHT,
            "stock command history or physical viewport not matched",
        )
        for key, height in (
            ("raw", RAW_HEIGHT),
            ("physical_zero_0", HEIGHT),
            ("physical_zero_1", HEIGHT),
            ("last_actual_publication", HEIGHT),
        ):
            require(
                t[key]
                == {
                    "equal": True,
                    "compared_bytes": WIDTH * height * 4,
                    "changed_pixels": 0,
                    "changed_channels": [0] * 4,
                    "first": [],
                },
                "incomplete whole-image stock comparison",
            )
        record = load(folder / ref / "reference.json")
        require(
            (record["mode"], record["end"]) == (mode, generation), "wrong stock mode or generation"
        )
        binding = {
            m["name"]: digest(m)
            for m in record["marks"]
            if m["name"] in names and m["generation"] == generation
        }
        current = producer(record), digest(record["marks"])
        require(
            binding.keys() == set(names) and (witness is None or witness == current),
            "missing or conflicting independent stock publication identity",
        )
        marks, witness = binding, current
    backend, history = witness
    return backend, {
        name: {
            "generation": generation,
            "publication": mark,
            "submitted_bgra_sha256": submitted,
            "history_sha256": history,
        }
        for name, mark in marks.items()
    }


def verify(root, evidence_dir, identities, load, sha256):
    evidence = evidence_dir.resolve(strict=True)
    require(
        evidence.is_relative_to(root) and all(identities[k] == v for k, v in PRODUCTION.items()),
        "context stock belongs to a different native source or executable",
    )
    path, checked = bound_files(evidence, sha256)
    try:
        seal = load(checked("source-binding.json", SOURCE_BINDING))
        require(
            seal["original_manifest"] == REFERENCE_SOURCE,
            "diagnostic source lineage differs",
        )
        checked("instrumentation.patch", seal["instrumentation_patch"])
        for name, value in seal["drivers"].items():
            checked(name, value)
        for name, value in seal["sealed_native_files"].items():
            checked("sealed-source/" + name, value)
        manifest = load(checked("attempt-1/proof.json", ARTIFACT_MANIFEST))
        files = {name.replace("\\", "/"): value for name, value in manifest.items()}
        for name, value in files.items():
            checked("attempt-1/" + name, value)
        job = path("attempt-1/decision.json").parent
        require(files["decision.json"] == DECISION, "unaudited stock decision")
        decision = load(job / "decision.json")
        binary = load(job / "binaries.json")
        require(
            binary["source_binding"] == SOURCE_BINDING
            and binary["patch"] == seal["instrumentation_patch"]
            and binary["exe"] == files["bin/ctx_stock.exe"]
            and binary["exe"] not in PRODUCTION.values()
            and binary["assets"] == identities["resources_sha256"]
            and binary["assertions_enabled"] is True,
            "diagnostic executable, assets or source seal differs",
        )
        arms = {(mode, "split", "stock", 13, "historical-stock") for mode in MODES}
        arms.update(
            (mode, "candidate", "history" if g == 13 else "repeat", g, f"candidate-{g}")
            for mode in MODES
            for g in END
        )
        arms.update(
            (mode, "reference", "reference", g, f"reference-{g}-{t}")
            for mode in MODES
            for g in END
            for t in ("a", "b")
        )
        plan = json.loads((job / "plan.json").read_bytes())
        require(
            len(plan) == len(arms) and {tuple(arm) for arm in plan} == arms,
            "duplicate, misidentified or missing context-stock execution",
        )
        expected = {f"{mode}-{suffix}" for mode, _, _, _, suffix in arms}
        require(
            load(job / "native-exits.json") == dict.fromkeys(expected, 0)
            and not decision["issues"]
            and not decision["differing_pairs_or_publications"]
            and decision["pairs"].keys() == {f"{mode}-{g}" for mode in MODES for g in END},
            "missing endpoint, control or successful execution",
        )
        refs = {}
        reference_producer = None
        for mode in MODES:
            for g in END:
                for name in (f"g{g}-first.bgra", f"g{g}.bgra"):
                    require(
                        files[f"{mode}-historical-stock/{name}"]
                        == decision["stock_reproductions"][mode][name],
                        "historical control not reproduced",
                    )
                device, marks = source_refs(
                    mode, g, job, files, decision["pairs"][f"{mode}-{g}"], load
                )
                require(
                    reference_producer is None or reference_producer == device,
                    "mixed adapters within the stock run",
                )
                reference_producer = device
                refs.setdefault(mode, {}).update(marks)
        for key, height, channel, x, y in (
            ("outermost_raw_alpha", RAW_HEIGHT, 3, WIDTH - 1, RAW_HEIGHT - 1),
            ("actual_divider_green", HEIGHT, 1, WIDTH // 2, HEIGHT // 2),
        ):
            n = decision["negatives"][key]
            (sample,) = n["first"]
            require(
                n["equal"] is False
                and n["compared_bytes"] == WIDTH * height * 4
                and n["changed_pixels"] == 1
                and n["changed_channels"] == [int(c == channel) for c in range(4)]
                and sample["xy"] == [x, y]
                and [a ^ b for a, b in zip(sample["candidate"], sample["reference"], strict=True)]
                == n["changed_channels"],
                "missing raw-tail or divider-channel negative",
            )
        return {
            "schema": SCHEMA,
            "evidence_dir": evidence.relative_to(root).as_posix(),
            **identities,
            "reference_source_manifest_sha256": seal["original_manifest"],
            "diagnostic_exe_sha256": binary["exe"],
            "diagnostic_patch_sha256": binary["patch"],
            "source_binding_sha256": SOURCE_BINDING,
            "artifact_manifest_sha256": ARTIFACT_MANIFEST,
            "decision_sha256": DECISION,
            "fixture_calibration_sha256": FIXTURE,
            "reference_producer": reference_producer,
            "references": refs,
        }
    except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"invalid context-stock proof: {exc}") from exc


def bindings(report, mode, proof):
    require(
        report["case"] == "readings"
        and report["variant"] == mode
        and report["mode"] == "offline"
        and digest([report["geometry"], report["input_steps"]])
        == proof["fixture_calibration_sha256"],
        "wrong readings fixture, mode or calibration for context stock",
    )
    refs = proof["references"][mode]
    history = []
    for m in report["milestones"]:
        mark = publication(m)
        history.append(mark)
        name = m["name"]
        if name not in GENERATIONS:
            continue
        ref = refs[name]
        generation = GENERATIONS[name]
        require(
            ref["generation"] == m["published_generation"] == generation
            and m["validation"]["png"] == name + ".png"
            and digest(mark) == ref["publication"]
            and (name != END[generation] or digest(history) == ref["history_sha256"]),
            f"{mode}/{name}: wrong fixture, source generation or publication history",
        )
        if name == END[max(END)]:
            return refs
    raise ValueError(f"{mode}: incomplete stock publication history")


def raw_path(proof, mode, name):
    return (
        Path(proof["evidence_dir"])
        / "attempt-1"
        / f"{mode}-reference-{GENERATIONS[name]}-a"
        / "submitted.bgra"
    )
