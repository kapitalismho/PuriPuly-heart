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
    from . import vr_caption_qualification as qualification
    from . import vr_caption_quality as quality
    from . import vr_caption_rest as rest
else:
    import vr_caption_case_evidence as case_evidence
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
    "motion_contract": "basic-scroll-v1",
    "duration_ms": 220,
    "presentation_contract": "fixed-viewport-column-v1",
    "pixel_proof_contract": "viewport-source-oracle-v1",
    "readings_contract": "fixed-panel-readings-v1",
}
LANDMARKS = {
    "placement": (
        "center-self",
        "half-up",
        "full-up",
        "top-expired-recenter",
        "bottom-expired-recenter",
        "lone-peer",
        "upper-insertion",
        "peer-no-move",
    ),
    "reuse": ("full-up", "mid-scroll", "retarget", "second-rest"),
    "interrupt": (
        "reverse",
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
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    deadline = time.monotonic() + 0.25
    while True:
        try:
            temporary.replace(path)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def load(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_JSON_BYTES + 1)
    if len(data) > MAX_JSON_BYTES:
        raise ValueError(f"{path.name} exceeds size limit")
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
    native = (root / "native" / "overlay").resolve()
    shared = native.parent / "windows_version.rs"  # imported by overlay/build.rs
    sources = set()
    for line in data.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (native/[a-zA-Z0-9_./-]+)", line)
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


def fingerprints(executable, *, decode_desktop=True):
    stage = executable.parent
    resources = ["openvr_api.dll", *(f"puripuly_heart/data/fonts/{name}" for name in FONTS)]
    hashes = {name: sha256(stage / name) for name in resources}
    expected = (stage / "openvr_api.dll.sha256").read_text(encoding="ascii").split()
    if not expected or expected[0].lower() != hashes["openvr_api.dll"]:
        raise ValueError("staged OpenVR DLL does not match its sidecar")
    entry = Path(__file__).with_name("measure_vr_caption_motion.py")
    trial_sha = sha256(executable)
    root = Path(__file__).resolve().parent.parent
    sources_sha = producer_fingerprint(stage, root)
    native_proof = quality.verify(stage, trial_sha, sources_sha, load, sha256)
    return {
        "exe_sha256": trial_sha,
        "native_source_manifest_sha256": sources_sha,
        "native_quality_proof_sha256": native_proof,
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
        "resources_sha256": hashes,
        "operator_sha256": {
            p.name: sha256(p)
            for p in (
                entry,
                Path(__file__),
                Path(rest.__file__),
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
            and size[0] == 3072
            and type(size[1]) is int
            and size[1] > 0
            for size in (view, texture)
        )
        or type(pitch) not in (int, float)
        or not 0 < pitch < view[1]
        or texture != view
        or geometry.get("full_uv") != [0, 0, 1, 1]
    ):
        raise ValueError(
            "native presentation must submit the actual 3072-wide viewport, not a taller texture"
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
    if payload["variant"] == "off":
        if any(shifts.values()):
            raise ValueError("off baseline unexpectedly moved")
    elif payload["case"] == "placement":
        factors = {
            "half-up": 0.5,
            "full-up": 1,
            "top-expired-recenter": 0.5,
            "bottom-expired-recenter": -0.5,
        }
        for name, displacement in shifts.items():
            if abs(displacement - pitch * factors.get(name, 0)) > 1:
                raise ValueError(f"{name}: incorrect signed displacement {displacement}")
    elif payload["case"] == "reuse":
        if not (
            abs(shifts["full-up"] - pitch) <= 1
            and 0 < shifts["mid-scroll"] < pitch
            and shifts["second-rest"] == 0
        ):
            raise ValueError("full-pitch motion did not progress and settle")
    elif not (
        shifts["reverse"] < 0
        and shifts["fast-retarget"] > pitch
        and shifts["empty-viewport"] >= view[1]
        and ink["empty-viewport"] == 0
        and 0 < shifts["re-entry"] < view[1]
        and ink["re-entry"] > 0
        and ink["clear"] == 0
        and ink["fresh"] > 0
    ):
        raise ValueError("rapid retarget did not reverse, leave the viewport, re-enter and recover")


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
        snapshot = ledger["snapshots"][-1]
        images = {i["name"]: i for i in snapshot["images"]}
        view = report["geometry"]["viewport"]
        column = [view[0], report["geometry"]["ink_capacity_rows"]]
        stages = {row["stage"]: row for row in ledger["snapshots"]}

        def pool(stage):
            items = {i["name"]: i["id"] for i in stages[stage]["images"]}
            ids = {items["primary"], items["alternate"]}
            if len(ids) != 2 or items["submitted_front"] not in ids or "held_cue" in items:
                raise ValueError("cue or first case front not in the two-output pool")
            return ids, items["submitted_front"]

        cue_ids, title = pool("cue_front")
        case_ids, first = pool("first_case_submit")
        if (
            cue_ids != case_ids
            or case_ids != {images["primary"]["id"], images["alternate"]["id"]}
            or title == first
            or title != report["cue"]["pool"]["texture_id"]
        ):
            raise ValueError(
                "cue handoff did not retain then replace the actual front in the same output pool"
            )
        unique = {}
        for name, size in (("primary", view), ("alternate", view), ("column", column)):
            image = images[name]
            if [image["width"], image["height"]] != size or image["bytes"] != math.prod(size) * 4:
                raise ValueError(f"incorrect {name} descriptor")
            unique[image["id"]] = image["bytes"]
        steady = sum(unique.values())
        readback = ledger["offline_readback_bytes"]
        if (
            len(unique) != 3
            or images["submitted_front"]["id"]
            not in (images["primary"]["id"], images["alternate"]["id"])
            or snapshot["stage"] != "after_submit"
            or snapshot["unique_image_bytes"] != ledger["steady_image_bytes"]
            or steady + readback != ledger["steady_image_bytes"]
            or not 0 < ledger["steady_image_bytes"] <= ledger["peak_owned_image_bytes"]
            or (
                not (
                    readback == images["offline_readback"]["bytes"] == math.prod(column) * 4
                    and images["offline_readback"]["id"] not in unique
                )
                if report["mode"] == "offline"
                else readback != 0
            )
        ):
            raise ValueError("steady submitted front or resident image descriptors disagree")
        return {
            "steady_two_outputs_and_column_bytes": steady,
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
        case = attempt["case"]
        if case in rest.EXPECTED:
            native = attempt_dir(directory, attempt) / "native"
            paired.setdefault((case, attempt["variant"]), []).append(
                (native, load(native / "report.json"))
            )
    receipt = rest.compare(
        directory,
        paired,
        codec=codec,
        previous=report.get("paired_rest") if codec is None else None,
    )
    if codec is not None:
        report["paired_rest"] = receipt
    if receipt["status"] != "passed":
        raise ValueError(receipt["failure"])
    return receipt


def check_prepared(directory, fingerprints, plan):
    previous = load(directory / "report.json")
    require_motion(previous, "prepared rehearsal")
    if (
        previous.get("mode") != "offline"
        or previous.get("status") != "completed"
        or previous.get("fingerprints") != fingerprints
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
    return pair_gate(directory, previous)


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


def execute(executable, directory, prepared, live, live_context):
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
        report["fingerprints"] = fingerprints(executable, decode_desktop=not live)
        plan = report["plan"] = playlist(executable, directory)
        report.update(MOTION)
        if live:
            report["paired_rest"] = check_prepared(prepared, report["fingerprints"], plan)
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
            if not live:
                report["session_argv"] = [
                    sys.executable,
                    str(Path(__file__).with_name("measure_vr_caption_motion.py").resolve()),
                    "--session",
                    "--trial-exe",
                    str(executable),
                    "--prepared",
                    str(directory),
                    "--output",
                    str(directory.with_name(directory.name + "-live")),
                ]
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
        save(directory / "report.json", report)
        save(
            directory / "current.json",
            {"phase": "finished", "mode": mode, "status": report["status"]},
        )
    print(f"{mode}: {report['status']} — {directory / 'report.json'}", flush=True)
    return 0 if report["status"] == "completed" else 1
