"""Bounded case operator for measure_vr_caption_motion; no SteamVR import or launcher."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

if __package__:
    from . import vr_caption_case_evidence as case_evidence
    from . import vr_caption_context_stock as stock
    from . import vr_caption_qualification as qualification
    from . import vr_caption_quality as quality
    from . import vr_caption_rest as rest
else:
    import vr_caption_case_evidence as case_evidence
    import vr_caption_context_stock as stock
    import vr_caption_qualification as qualification
    import vr_caption_quality as quality
    import vr_caption_rest as rest


PLAYLIST = (
    ("static", "off"),
    ("static", "scroll"),
    ("placement", "off"),
    ("placement", "scroll"),
    ("reuse", "off"),
    ("reuse", "scroll"),
    ("revision", "scroll"),
    ("interrupt", "scroll"),
    ("divider", "scroll"),
    ("large", "scroll"),
    ("ink-exception", "scroll"),
    ("readings", "scroll"),
)
OFFLINE_REFERENCES = {"interrupt", "divider", "large", "ink-exception", "readings"}
FONTS = (
    "NotoSansCJK-Medium.ttc",
    "NotoSans-Medium.ttf",
    "NotoSansArabic-Medium.ttf",
    "NotoSansDevanagari-Medium.ttf",
    "NotoSansThai-Medium.ttf",
)
COMMANDS = ("next", "pause", "resume", "repeat", "skip", "stop", "observe")
UNOBSERVED = "OWNER_NOT_OBSERVED"
SESSION_SECONDS = 480
PAUSE_SECONDS = 60
GRACE_SECONDS = 2
POLL_SECONDS = 0.05
MAX_JSON_BYTES = 1024 * 1024
MOTION = {
    "motion_contract": "basic-scroll-v2",
    "duration_ms": 220,
    "presentation_contract": "compact-viewport-column-v2",
    "pixel_proof_contract": "viewport-and-compact-oracle-v2",
    "readings_contract": "fixed-panel-readings-v1",
}
LANDMARKS = {
    "placement": (
        "first-self",
        "join",
        "top-expired",
        "lower-revised",
        "full-up",
        "push-rest",
        "bottom-expired",
        "clear",
        "first-peer",
        "upper-insertion",
        "insertion-rest",
        "peer-retained",
        "fill-above",
        "peer-push",
        "peer-middle",
        "peer-retarget",
        "peer-rest",
        "idle",
    ),
    "reuse": ("full-up", "mid-scroll", "retarget", "second-rest"),
    "interrupt": (
        "full-up",
        "partner-expired",
        "survivor-rest",
        "pair-again",
        "older-rest",
        "fast-retarget",
        "empty-viewport",
        "re-entry",
        "coalesced-replacement",
        "clear",
        "fresh",
        "idle",
    ),
}


def save(path, value):
    temporary = path.with_suffix(".tmp")
    data = json.dumps(value, indent=2, ensure_ascii=False).encode("utf-8")
    temporary.write_bytes(data)
    deadline = time.monotonic() + 0.25
    while True:
        try:
            temporary.replace(path)
            return data
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def load(path, *, expected_sha256=None):
    with path.open("rb") as stream:
        data = stream.read(MAX_JSON_BYTES + 1)
    if len(data) > MAX_JSON_BYTES:
        raise ValueError(f"{path.name} exceeds size limit")
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("prepared report differs from the offline session card")
    result = json.loads(data.decode("utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"{path.name} must contain an object")
    return result


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def producer_fingerprint(stage, root):
    manifest = stage / "checks" / "source.sha256"
    data = manifest.read_bytes()
    native = (root / "src/puripuly_heart/overlay").resolve()
    shared = native.parent / "windows_version.rs"  # imported by overlay/build.rs
    sources = set()
    for line in data.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (src/puripuly_heart/[a-zA-Z0-9_./-]+)", line)
        if not match:
            raise ValueError("invalid producer source manifest")
        digest, name = match.groups()
        path = (root / name).resolve()
        if (
            (path != shared and not path.is_relative_to(native))
            or name != path.relative_to(root).as_posix()
            or name in sources
        ):
            raise ValueError(f"invalid or duplicate producer source path: {name}")
        if sha256(path) != digest:
            raise ValueError(f"native source changed since the candidate build: {name}")
        sources.add(name)
    required = {
        native / name
        for name in (
            "Cargo.toml",
            "Cargo.lock",
            "build.rs",
            "src/readings.rs",
            "src/renderer/ruby.rs",
            "examples/caption_motion_trial/main.rs",
            "examples/caption_motion_trial/reading-fixtures.json",
        )
    }
    required.add(shared)
    for subtree in ("src", "examples/caption_motion_trial", "tests"):
        required.update((native / subtree).rglob("*.rs"))
    missing = sorted({p.relative_to(root).as_posix() for p in required} - sources)
    if missing:
        raise ValueError(f"producer source manifest omits {', '.join(missing)}")
    return hashlib.sha256(data).hexdigest()


def native_identity(executable, root):
    stage = executable.parent
    resources = ["openvr_api.dll", *(f"puripuly_heart/data/fonts/{name}" for name in FONTS)]
    hashes = {name: sha256(stage / name) for name in resources}
    expected = (stage / "openvr_api.dll.sha256").read_text(encoding="ascii").split()
    if not expected or expected[0].lower() != hashes["openvr_api.dll"]:
        raise ValueError("staged OpenVR DLL does not match its sidecar")
    return {
        "native_source_manifest_sha256": producer_fingerprint(stage, root),
        "production_exe_sha256": sha256(stage / "PuriPulyHeartOverlay.exe"),
        "trial_exe_sha256": sha256(executable),
        "resources_sha256": hashes,
    }


def verify_stock(root, stage, identity):
    receipt = load(stage / "checks/context-stock.json")
    if receipt != {
        "schema": stock.SCHEMA,
        "evidence_dir": receipt.get("evidence_dir"),
        **identity,
    } or not isinstance(receipt["evidence_dir"], str):
        raise ValueError("stale context-stock receipt or candidate identity")
    folder = (root / receipt["evidence_dir"]).resolve(strict=True)
    if (
        not folder.is_relative_to(root)
        or folder.relative_to(root).as_posix() != receipt["evidence_dir"]
    ):
        raise ValueError("context stock must be a canonical repository-relative evidence directory")
    return stock.verify(root, folder, identity, load, sha256)


def compare_native_checks(stage, evidence_dir):
    root = Path(__file__).resolve().parent.parent
    stage = Path(stage).resolve(strict=True)
    identity = native_identity(stage / "caption_motion_trial.exe", root)
    context = stock.verify(root, Path(evidence_dir), identity, load, sha256)
    codec = rest.decoder()
    paired = {}
    for case in (*rest.EXPECTED, *rest.SUPPLEMENTAL):
        for variant in stock.MODES:
            native = stage / "checks" / f"{case}-{variant}"
            report = load(native / "report.json")
            require_motion(report, case)
            if (
                report["case"],
                report["variant"],
                report["mode"],
                report["status"],
                report["cleanup_complete"],
            ) != (case, variant, "offline", "passed", True):
                raise ValueError(f"{case}/{variant}: incomplete or mismatched native report")
            check_landmarks(report)
            case_evidence.inspect(report, native, codec=codec)
            paired[case, variant] = [(native, report)]
    return rest.compare(stage, paired, codec=codec, context=context, supplemental=True)


def fingerprints(executable, *, decode_desktop=True):
    stage = executable.parent
    root = Path(__file__).resolve().parent.parent
    identity = native_identity(executable, root)
    trial_sha = identity["trial_exe_sha256"]
    sources_sha = identity["native_source_manifest_sha256"]
    entry = Path(__file__).with_name("measure_vr_caption_motion.py")
    native_proof = quality.verify(stage, trial_sha, sources_sha, load, sha256)
    return {
        "exe_sha256": trial_sha,
        "native_source_manifest_sha256": sources_sha,
        "native_quality_proof_sha256": native_proof,
        "context_stock": verify_stock(root, stage, identity),
        "combined_qualification_sha256": qualification.verify(
            stage,
            root,
            sources_sha,
            trial_sha,
            native_proof,
            load,
            sha256,
            decode_desktop=decode_desktop,
        ),
        "resources_sha256": identity["resources_sha256"],
        "operator_sha256": {
            p.name: sha256(p)
            for p in (
                entry,
                Path(__file__),
                Path(rest.__file__),
                Path(stock.__file__),
                Path(case_evidence.__file__),
                Path(quality.__file__),
                Path(qualification.__file__),
            )
        },
    }


def require_motion(evidence, source):
    for key, expected in MOTION.items():
        if evidence.get(key) != expected:
            raise ValueError(f"{source} must identify {key}={expected}")


def playlist(executable, directory):
    description = directory / "describe.json"
    with description.open("xb") as out, (directory / "describe.stderr").open("xb") as err:
        subprocess.run(
            [executable, "--describe"],
            cwd=executable.parent,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            check=True,
            timeout=5,
        )
    return build_plan(load(description))


def build_plan(manifest):
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("unsupported trial describe schema")
    require_motion(manifest, "trial descriptor")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not all(
        isinstance(case, dict) and isinstance(case.get("id"), str) for case in cases
    ):
        raise ValueError("invalid trial cases")
    index = {case.get("id"): case for case in cases}
    if len(index) != len(cases):
        raise ValueError("duplicate trial case IDs")
    plan = []
    for number, (case_id, variant) in enumerate(PLAYLIST, 1):
        case = index.get(case_id, {})
        variants = case.get("variants")
        seconds = case.get("estimated_seconds")
        if (
            not isinstance(variants, list)
            or variant not in variants
            or (case_id in OFFLINE_REFERENCES and "off" not in variants)
            or any(v not in ("off", "scroll") for v in variants)
            or not all(
                isinstance(case.get(k), str) and case[k].strip() for k in ("title", "observation")
            )
            or type(seconds) not in (float, int)
            or not math.isfinite(seconds)
            or not 0 < seconds <= 60
        ):
            raise ValueError(f"missing/invalid case description: {case_id}/{variant}")
        plan.append(
            {
                "number": number,
                "case": case_id,
                "variant": variant,
                **{k: case[k] for k in ("title", "observation", "estimated_seconds")},
            }
        )
    return plan


def send_control(directory, command, attempt, note):
    if command != "stop" and (attempt is None or attempt <= 0):
        raise ValueError("--attempt <current attempt number> required except for stop")
    if command == "observe" and (not note or not note.strip() or len(note) > 500):
        raise ValueError("observe requires --note with 1–500 characters of wearer feedback")
    if command != "observe" and note is not None:
        raise ValueError("--note is only for observe")
    state = load(directory / "current.json")
    if state["phase"] == "finished" or (command != "stop" and attempt != state.get("attempt")):
        raise ValueError("session is finished or attempt is no longer current")
    if command == "observe" and (state["mode"] != "live" or state["phase"] != "review"):
        raise ValueError("wearer feedback is accepted only during live case review")
    data = json.dumps({"command": command, "attempt": attempt, "note": note}) + "\n"
    with (directory / "commands.jsonl").open("ab") as stream:
        stream.write(data.encode("utf-8"))


class Interrupted(RuntimeError):
    pass


def check_landmarks(payload):
    geometry = payload.get("geometry")
    if not isinstance(geometry, dict):
        raise ValueError("missing native geometry")
    pitch, view, texture = (geometry.get(k) for k in ("pitch_px", "viewport", "submitted_texture"))
    if (
        not all(
            isinstance(size, list)
            and len(size) == 2
            and type(size[0]) is int
            and type(size[1]) is int
            and size[1] > 0
            for size in (view, texture)
        )
        or type(pitch) not in (int, float)
        or not 0 < pitch < view[1]
        or view[0] != 3072
        or view[1] % 2
        or texture != [1536, view[1] // 2]
        or geometry.get("full_uv") != [0, 0, 1, 1]
    ):
        raise ValueError(
            "native presentation must submit the complete 3072-wide viewport at half resolution"
        )
    required = LANDMARKS.get(payload["case"])
    if not required:
        return
    marks = payload.get("milestones")
    if not isinstance(marks, list) or not all(
        isinstance(m, dict) and isinstance(m.get("name"), str) for m in marks
    ):
        raise ValueError("native report lacks case landmarks")
    by_name = {m["name"]: m for m in marks}
    missing = set(required) - by_name.keys()
    if missing:
        raise ValueError(f"missing {payload['case']} landmarks: {sorted(missing)}")
    if payload["mode"] != "offline":
        return
    output_bytes = view[0] * view[1] * 4
    shifts = {}
    ink = {}
    for name in required:
        m = by_name[name]
        validation = m.get("validation") or {}
        shift = m.get("published_shift_px")
        if (
            type(shift) not in (int, float)
            or not math.isfinite(shift)
            or not isinstance(validation, dict)
            or validation.get("output_bytes") != output_bytes
            or type(validation.get("visible_ink")) is not int
        ):
            raise ValueError(
                f"{name}: missing successfully published displacement or full output readback"
            )
        shifts[name], ink[name] = shift, validation["visible_ink"]
    if payload["case"] == "placement" and (
        ink["clear"] != 0 or any(v <= 0 for k, v in ink.items() if k != "clear")
    ):
        raise ValueError("placement lost a visible caption or left pixels after clear")
    if payload["variant"] == "off":
        if any(shifts.values()):
            raise ValueError("off baseline unexpectedly moved")
    elif payload["case"] == "placement":
        starts = {"full-up": pitch, "upper-insertion": -pitch, "peer-push": pitch}
        for name, displacement in shifts.items():
            if name == "peer-middle":
                valid = 0 < displacement < pitch
            elif name == "peer-retarget":
                valid = pitch < displacement <= pitch + shifts["peer-middle"]
            else:
                valid = displacement == starts.get(name, 0)
            if not valid:
                raise ValueError(f"{name}: incorrect signed displacement {displacement}")
    elif payload["case"] == "reuse":
        if not (
            shifts["full-up"] == pitch
            and 0 < shifts["mid-scroll"] < pitch
            and pitch < shifts["retarget"] < 2 * pitch
            and shifts["second-rest"] == 0
        ):
            raise ValueError("full-pitch motion did not progress, retarget and settle")
    elif not (
        shifts["full-up"] == pitch
        and 0 < shifts["partner-expired"] < pitch
        and shifts["survivor-rest"] == 0
        and shifts["pair-again"] == -pitch
        and shifts["older-rest"] == 0
        and shifts["fast-retarget"] > pitch
        and shifts["empty-viewport"] >= view[1]
        and ink["empty-viewport"] == 0
        and 0 < shifts["re-entry"] < view[1]
        and ink["re-entry"] > 0
        and ink["clear"] == 0
        and ink["fresh"] > 0
    ):
        raise ValueError("expiry interrupted the push or rapid retarget failed to recover")


class Events:
    def __init__(self, identity):
        self.identity = identity
        self.count = 0
        self.cue_complete = False
        self.terminal = None

    def check_identity(self, obj):
        if not isinstance(obj, dict) or any(obj.get(k) != v for k, v in self.identity.items()):
            raise ValueError("native evidence does not match requested case/variant/mode")

    def drain(self, stream, milestone, *, eof=False):
        while True:
            offset = stream.tell()
            line = stream.readline(64 * 1024 + 1)
            if not line:
                return
            if len(line) > 64 * 1024 or self.count >= 512:
                raise ValueError("native event limit exceeded")
            if not line.endswith(b"\n"):
                if eof:
                    raise ValueError("partial native event at EOF")
                stream.seek(offset)
                return
            obj = json.loads(line.decode("utf-8"))
            self.check_identity(obj)
            event = obj.get("event")
            if self.terminal is not None or (self.count == 0) != (event == "case_started"):
                raise ValueError("native event out of order")
            if event == "case_complete":
                self.terminal = obj
            elif event == "milestone" and isinstance(obj.get("name"), str) and obj["name"]:
                self.cue_complete |= obj["name"] == "cue_complete"
                milestone(obj["name"])
            elif event != "case_started":
                raise ValueError("unrecognized native event")
            self.count += 1

    def finish(self, report_path, returncode, interrupted):
        payload = load(report_path)
        self.check_identity(payload)
        require_motion(payload, "native report")
        if self.terminal is None or (not self.cue_complete and payload.get("status") == "passed"):
            raise ValueError("missing native terminal event or completed case cue")
        for key, value in (("cleanup_complete", True), ("physical_observed", False)):
            if any(obj.get(key) is not value for obj in (payload, self.terminal)):
                raise ValueError(f"invalid native {key}")
        status = payload.get("status")
        if status != self.terminal.get("status"):
            raise ValueError("native terminal status disagrees with report")
        if status == "passed" and returncode == 0:
            check_landmarks(payload)
            return payload
        if interrupted and status == "aborted" and returncode != 0:
            return payload
        raise ValueError(f"native case did not pass: {status!r}, exit {returncode}")


def attempt_dir(directory, attempt):
    return directory / f"attempt-{attempt['attempt']:02d}-{attempt['case']}-{attempt['variant']}"


def resource_summary(report):
    if not any(case == report["case"] for case, _ in PLAYLIST):
        return None
    try:
        ledger = report["allocations"]
        snapshots = ledger["snapshots"]
        view = report["geometry"]["viewport"]
        compact = report["geometry"]["submitted_texture"]
        column = [view[0], report["geometry"]["ink_capacity_rows"]]
        sizes = {
            "primary": view,
            "alternate": view,
            "compact_primary": compact,
            "compact_alternate": compact,
            "submitted_front": compact,
            "column": column,
            "offline_readback": column,
        }
        readback = math.prod(column) * 4 if report["mode"] == "offline" else 0
        steady = (2 * math.prod(view) + 2 * math.prod(compact) + math.prod(column)) * 4
        title = report["cue"]["pool"]["texture_id"]
        cue_seen = case_started = False
        fixed = {}
        outputs = {}
        peak = 0
        for row in snapshots:
            stage = row["stage"]
            items = {i["name"]: i["id"] for i in row["images"]}
            names = {"primary"}
            if readback:
                names.add("offline_readback")
            if stage != "initial":
                names.update(("column", "compact_primary", "submitted_front"))
            if stage == "first_case_submit":
                if not cue_seen or case_started or items["compact_alternate"] != title:
                    raise ValueError("first case did not replace the submitted title")
                case_started = True
            if case_started:
                names.update(("alternate", "compact_alternate"))
            if items.keys() != names or len(items) != len(row["images"]):
                raise ValueError("unexpected image pool membership")
            for image in row["images"]:
                size = sizes[image["name"]]
                expected_bytes = math.prod(size) * 4
                if [image["width"], image["height"]] != size or image["bytes"] != expected_bytes:
                    raise ValueError(f"incorrect {image['name']} descriptor")
            if stage != "initial" and items.pop("submitted_front") != items["compact_primary"]:
                raise ValueError("front is not the committed compact texture")
            total = sum(math.prod(sizes[key]) * 4 for key in items)
            if len(set(items.values())) != len(items) or total != row["unique_image_bytes"]:
                raise ValueError("aliased pool or duplicate image bytes")
            peak = max(peak, total)
            for key in ("column", "offline_readback"):
                if key in items and fixed.setdefault(key, items[key]) != items[key]:
                    raise ValueError(f"replaced {key} image")
            if stage == "initial":
                fixed["initial"] = items["primary"]
                continue
            if stage == "cue_front":
                if cue_seen or items["compact_primary"] != title:
                    raise ValueError("cue does not identify the submitted title")
                cue_seen = True
            for key in ("primary", "alternate") if case_started else ("primary",):
                source = items[key]
                output = items["compact_" + key]
                if outputs.setdefault(source, output) != output or len(outputs) > 2:
                    raise ValueError("replaced or mismatched viewport output pair")
            if ("initial" in fixed and fixed["initial"] not in outputs) or len(outputs) != (
                2 if case_started else 1
            ):
                raise ValueError("viewport outputs not retained across title handoff")
        if (
            not case_started
            or snapshots[-1]["stage"] != "after_submit"
            or ledger["offline_readback_bytes"] != readback
            or ledger["steady_image_bytes"] != steady + readback
            or ledger["peak_owned_image_bytes"] != peak
        ):
            raise ValueError("steady submitted front or resident image descriptors disagree")
        return {
            "steady_producer_image_bytes": steady,
            "compact_pair_bytes": 2 * math.prod(compact) * 4,
            "sampled_peak_including_cue_and_staging_bytes": ledger["peak_owned_image_bytes"],
            "offline_readback_bytes": readback,
            "basis": "unique producer image descriptors only; physical VRAM and compositor allocations unknown",
        }
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{report['case']}: incomplete producer allocation evidence: {exc}"
        ) from exc


def checked_artifact(directory, attempt, case, index):
    if (
        not isinstance(attempt, dict)
        or attempt.get("attempt") != index
        or any(attempt.get(k) != case[k] for k in ("case", "variant", "number"))
        or attempt.get("status") != "completed"
        or attempt.get("process_reaped") is not True
        or attempt.get("native_cleanup_confirmed") is not True
        or attempt.get("wearer") != UNOBSERVED
    ):
        raise ValueError("incomplete or mismatched prepared attempt")
    path = attempt_dir(directory, attempt)
    evidence = Events({"case": case["case"], "variant": case["variant"], "mode": "offline"})
    with (path / "events.jsonl").open("rb") as stream:
        evidence.drain(stream, lambda _: None, eof=True)
    payload = evidence.finish(
        path / "native/report.json", attempt.get("exit_code"), interrupted=False
    )
    case_evidence.inspect(payload, path / "native", previous=attempt.get("case_captures_sha256"))
    if resource_summary(payload) != attempt.get("producer_allocations"):
        raise ValueError("prepared producer allocation receipt disagrees with native ledger")
    if sha256(path / "native/report.json") != attempt.get("native_report_sha256"):
        raise ValueError(f"{case['case']}: native report changed since the rehearsal")


def reference_primaries(attempts):
    return {
        a["case"]: a
        for a in attempts
        if a["case"] in OFFLINE_REFERENCES and a["variant"] == "scroll"
    }


def pair_gate(directory, report, *, codec=None):
    paired = {}
    for attempt in [*report["attempts"], *report["offline_companions"].values()]:
        native = attempt_dir(directory, attempt) / "native"
        key = attempt["case"], attempt["variant"]
        paired.setdefault(key, []).append((native, load(native / "report.json")))
    receipt = rest.compare(
        directory,
        paired,
        codec=codec,
        context=report["fingerprints"].get("context_stock"),
        previous=report.get("paired_rest") if codec is None else None,
    )
    if codec is not None:
        report["paired_rest"] = receipt
    if receipt["status"] != "passed":
        raise ValueError(receipt["failure"])
    return receipt


def check_prepared(directory, executable, description_dir, prepared_sha256):
    if not prepared_sha256:
        raise ValueError("the offline session card's --prepared-sha256 is required")
    previous = load(directory / "report.json", expected_sha256=prepared_sha256)
    current = fingerprints(executable, decode_desktop=False)
    plan = playlist(executable, description_dir)
    require_motion(previous, "prepared rehearsal")
    if (
        previous.get("mode") != "offline"
        or previous.get("status") != "completed"
        or previous.get("fingerprints") != current
        or previous.get("plan") != plan
    ):
        raise ValueError("completed matching offline rehearsal required before live session")
    seen = set()
    attempts = previous.get("attempts")
    if not isinstance(attempts, list) or not len(plan) <= len(attempts) <= len(plan) + 3:
        raise ValueError("prepared rehearsal has missing or excessive attempts")
    for index, attempt in enumerate(attempts, 1):
        number = attempt.get("number") if isinstance(attempt, dict) else None
        if type(number) is not int or not 1 <= number <= len(plan):
            raise ValueError("invalid prepared case number")
        case = plan[number - 1]
        checked_artifact(directory, attempt, case, index)
        seen.add(number)
    if len(seen) != len(plan):
        raise ValueError("prepared rehearsal did not complete every case")
    primaries = reference_primaries(attempts)
    refs = previous.get("offline_companions")
    if not isinstance(refs, dict) or refs.keys() != primaries.keys():
        raise ValueError("missing or mismatched offline rest references")
    for name, primary in primaries.items():
        checked_artifact(directory, refs[name], {**primary, "variant": "off"}, primary["attempt"])
    return current, plan, pair_gate(directory, previous)


def reap(child, attempt):
    try:
        if child.poll() is None:
            attempt["stop_sent"] = True
            try:
                child.stdin.write(b'{"command":"stop"}\n')
                child.stdin.flush()
            except BrokenPipeError, OSError:
                pass
            try:
                child.wait(timeout=GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                pass
    finally:
        try:
            child.stdin.close()
        except BrokenPipeError, OSError:
            pass
        try:
            if child.poll() is None:
                attempt["kill_required"] = True
                child.kill()
                child.wait(timeout=GRACE_SECONDS)
        finally:
            attempt["exit_code"] = child.poll()
            attempt["process_reaped"] = child.returncode is not None


class Operator:
    def __init__(self, command, directory, plan, live, commands, measure=lambda _: nullcontext()):
        self.command = command
        self.directory = directory
        self.plan = plan
        self.mode = "live" if live else "offline"
        self.commands = commands
        self.measure = measure
        self.codec = None
        self.deadline = time.monotonic() + SESSION_SECONDS
        self.attempts = []
        self.state = {"mode": self.mode, "total": len(plan)}
        self.paused = False
        self.command_count = 0

    def publish(self, **changes):
        self.state.update(changes)
        save(self.directory / "current.json", self.state)

    def command_now(self, allowed):
        if time.monotonic() >= self.deadline:
            raise Interrupted("session deadline reached")
        offset = self.commands.tell()
        raw = self.commands.readline(8193)
        if not raw:
            return None
        if len(raw) > 8192 or self.command_count >= 512:
            raise Interrupted("control limit exceeded")
        if not raw.endswith(b"\n"):
            self.commands.seek(offset)
            return None
        self.command_count += 1
        try:
            obj = json.loads(raw.decode("utf-8"))
        except UnicodeError, ValueError:
            obj = None
        cmd = obj.get("command") if isinstance(obj, dict) else None
        accepted = cmd == "stop" or (
            isinstance(cmd, str) and cmd in allowed and obj.get("attempt") == self.state["attempt"]
        )
        if accepted and cmd == "observe":
            note = obj.get("note")
            accepted = (
                self.mode == "live" and isinstance(note, str) and 0 < len(note.strip()) <= 500
            )
            if accepted:
                self.attempts[-1]["wearer"] = {"status": "OWNER_REPORTED", "note": note.strip()}
        self.publish(
            last_control={"sequence": self.command_count, "command": cmd, "accepted": accepted}
        )
        if accepted and cmd == "stop":
            raise Interrupted("operator stop")
        return cmd if accepted else None

    def gate(self, phase, seconds):
        self.publish(phase=phase, paused=self.paused)
        allowed = (
            ("next", "pause", "resume", "skip")
            if phase == "cue"
            else ("next", "pause", "resume", "repeat", "observe")
        )
        until = time.monotonic() + (PAUSE_SECONDS if self.paused else seconds)
        while True:
            cmd = self.command_now(allowed)
            if cmd in ("skip", "repeat", "next"):
                self.paused = False
                return cmd
            if cmd == "resume" or (cmd == "pause" and not self.paused):
                self.paused = cmd == "pause"
                until = time.monotonic() + (PAUSE_SECONDS if self.paused else seconds)
                self.publish(paused=self.paused)
            if time.monotonic() >= until:
                if self.paused:
                    raise Interrupted("paused gate expired")
                return None
            time.sleep(POLL_SECONDS)

    def child(self, case, attempt):
        path = attempt_dir(self.directory, attempt)
        path.mkdir()
        target = path / "native"
        attempt["native_report"] = (target / "report.json").relative_to(self.directory).as_posix()
        args = [
            *self.command,
            "--case",
            case["case"],
            "--variant",
            case["variant"],
            "--output",
            str(target),
        ]
        if self.mode == "live":
            args.append("--live")
        events = Events({"case": case["case"], "variant": case["variant"], "mode": self.mode})
        stdout = path / "events.jsonl"
        with (
            stdout.open("xb") as out,
            stdout.open("rb") as reader,
            (path / "stderr.log").open("xb") as err,
            self.measure(attempt),
        ):
            start = time.monotonic()
            child = subprocess.Popen(
                args,
                cwd=Path(self.command[0]).parent,
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=err,
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
            attempt["child_pid"] = child.pid
            interruption = None
            skip = False
            try:
                self.publish(phase="running", child_pid=child.pid, milestone=None, paused=False)
                while child.poll() is None:
                    events.drain(reader, lambda name: self.publish(milestone=name))
                    cmd = self.command_now(("skip", "pause"))
                    if cmd == "skip":
                        skip = True
                        break
                    if cmd == "pause":
                        self.paused = True
                        self.publish(pause_at_review=True)
                    if time.monotonic() - start > case["estimated_seconds"] + 10:
                        raise TimeoutError("case exceeded its bounded runtime")
                    time.sleep(POLL_SECONDS)
            except (Interrupted, KeyboardInterrupt, TimeoutError) as exc:
                interruption = exc
            finally:
                reap(child, attempt)
                attempt["child_wall_seconds"] = round(time.monotonic() - start, 4)
                self.publish(child_pid=None)
            try:
                events.drain(reader, lambda name: self.publish(milestone=name), eof=True)
                payload = events.finish(
                    target / "report.json", child.returncode, skip or interruption is not None
                )
                attempt["native_status"] = payload["status"]
                attempt["native_cleanup_confirmed"] = True
                if payload["status"] == "passed":
                    resources = resource_summary(payload)
                    if resources is not None:
                        attempt["producer_allocations"] = resources
                    captures = case_evidence.inspect(payload, target, codec=self.codec)
                    attempt["native_report_sha256"] = sha256(target / "report.json")
                    if captures is not None:
                        attempt["case_captures_sha256"] = captures
            except (OSError, ValueError) as exc:
                if interruption is None:
                    raise
                attempt["native_evidence_error"] = str(exc)
            if interruption is not None:
                raise interruption
        return skip

    def offline_companion(self, primary, references):
        case = {**self.plan[primary["number"] - 1], "variant": "off"}
        ref = references[case["case"]] = {
            **case,
            "attempt": primary["attempt"],
            "purpose": "offline_rest_reference",
            "wearer": UNOBSERVED,
            "status": "not_run",
        }
        self.publish(**case, attempt=ref["attempt"], purpose=ref["purpose"])
        try:
            ref["status"] = "skipped" if self.child(case, ref) else "completed"
        except Interrupted, KeyboardInterrupt:
            ref["status"] = "stopped"
            raise
        except Exception:
            ref["status"] = "failed"
            raise
        if ref["status"] != "completed":
            raise ValueError(
                f"offline {case['case']}/off reference skipped; rest comparison not performed"
            )

    def run(self):
        index = 0
        while index < len(self.plan):
            case = self.plan[index]
            attempt = {
                **case,
                "attempt": len(self.attempts) + 1,
                "status": "not_run",
                "wearer": UNOBSERVED,
                "native_cleanup_confirmed": False,
            }
            self.attempts.append(attempt)
            self.state = {
                "mode": self.mode,
                "total": len(self.plan),
                **case,
                "attempt": attempt["attempt"],
            }
            print(
                f"{index + 1}/{len(self.plan)} [{case['variant']}] {case['title']}: {case['observation']}",
                flush=True,
            )
            live = self.mode == "live"
            try:
                skip = self.gate("cue", 3 if live else 0) == "skip"
                if not skip:
                    skip = self.child(case, attempt)
                attempt["status"] = "skipped" if skip else "completed"
                repeat = not skip and self.gate("review", 5 if live else 0) == "repeat"
            except Interrupted, KeyboardInterrupt:
                if attempt["status"] == "not_run":
                    attempt["status"] = "stopped"
                raise
            except Exception:
                attempt["status"] = "failed"
                raise
            if repeat and len(self.attempts) - index >= 4:
                raise Interrupted("three additional attempts exhausted")
            index += int(not repeat)


def execute(executable, directory, prepared, live, live_context, *, prepared_sha256=None):
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    mode = "live" if live else "offline"
    report = {
        "schema_version": 1,
        "mode": mode,
        "wearer_default": UNOBSERVED,
        "status": "incomplete",
        "paired_rest": {"status": "not_performed"},
        "paired_rest_source": "retained offline receipt" if live else "offline decoded pixels",
        "attempts": [],
    }
    start = time.monotonic()
    try:
        codec = None if live else rest.decoder()
        executable = executable.resolve(strict=True)
        report["executable"] = str(executable)
        if live:
            report["fingerprints"], plan, report["paired_rest"] = check_prepared(
                prepared, executable, directory, prepared_sha256
            )
            report["prepared_sha256"] = prepared_sha256
        else:
            report["fingerprints"] = fingerprints(executable)
            plan = playlist(executable, directory)
        report["plan"] = plan
        report.update(MOTION)
        (directory / "commands.jsonl").touch(exist_ok=False)
        with (
            (directory / "commands.jsonl").open("rb") as commands,
            live_context(executable) if live else nullcontext((None, lambda _: nullcontext())) as (
                preflight,
                measure,
            ),
        ):
            if live:
                report["preflight"] = preflight
            operator = Operator([str(executable)], directory, plan, live, commands, measure)
            operator.codec = codec
            report["attempts"] = operator.attempts
            operator.run()
            if not live and all(a["status"] == "completed" for a in operator.attempts):
                references = report["offline_companions"] = {}
                for primary in reference_primaries(operator.attempts).values():
                    operator.offline_companion(primary, references)
                operator.publish(phase="comparing_rest", child_pid=None)
                operator.command_now(())
                pair_gate(directory, report, codec=codec)
                operator.command_now(())
        if not any(a["status"] == "skipped" for a in report["attempts"]):
            report["status"] = "completed"
    except KeyboardInterrupt:
        report["failure"] = "keyboard interrupt"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        report["failure"] = f"{type(exc).__name__}: {exc}"
    finally:
        latest = {a["number"]: a for a in report["attempts"]}
        report["checklist"] = [
            {
                "number": c["number"],
                "case": c["case"],
                "variant": c["variant"],
                "status": latest.get(c["number"], {}).get("status", "not_run"),
                "wearer": latest.get(c["number"], {}).get("wearer", UNOBSERVED),
            }
            for c in report.get("plan", [])
        ]
        report["wall_seconds"] = round(time.monotonic() - start, 4)
        data = save(directory / "report.json", report)
        if not live and report["status"] == "completed":
            argv = [
                sys.executable,
                str(Path(__file__).with_name("measure_vr_caption_motion.py").resolve()),
                "--session",
                "--trial-exe",
                str(executable),
                "--prepared",
                str(directory),
                "--prepared-sha256",
                hashlib.sha256(data).hexdigest(),
                "--output",
                str(directory.with_name(directory.name + "-live")),
            ]
            save(directory / "session.json", {"session_argv": argv})
        save(
            directory / "current.json",
            {"phase": "finished", "mode": mode, "status": report["status"]},
        )
    print(f"{mode}: {report['status']} — {directory / 'report.json'}", flush=True)
    return 0 if report["status"] == "completed" else 1
