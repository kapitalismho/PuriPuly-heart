"""Bind the sealed native trial to the matching source app, desktop client and observed captions."""

from __future__ import annotations

import json
import math
import re
import tomllib
from zipfile import BadZipFile, ZipFile

if __package__:
    from . import vr_caption_quality as quality
else:
    import vr_caption_quality as quality

require = quality.require
DESKTOP_CASES = {"ordinary", "primary-only", "secondary-only", "both", "overflow", "pending-ready"}


def source_inputs(root):
    extension = root / "extensions/puri_scroll"
    paths = {
        root / "pyproject.toml",
        root / "uv.lock",
        root / "scripts/ci/build-flet-dev-client.ps1",
        root / "scripts/ci/build-native-experimental.ps1",
        extension / "LICENSE",
        extension / "pyproject.toml",
        extension / "build_wheel.py",
    }
    paths.update((root / "src/puripuly_heart").rglob("*.py"))
    paths.update(wheel_inputs(extension / "src"))
    return {p.relative_to(root).as_posix() for p in paths}


def verify_sources(root, file, checked):
    wanted = source_inputs(root)
    for line in file.read_text(encoding="ascii").splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
        require(m and m[2] in wanted, "unknown, escaped or duplicate application source")
        checked(m[2], m[1])
        wanted.remove(m[2])
    require(not wanted, "combined application source manifest omits required inputs")


def wheel_inputs(src):
    control = src / "flutter/puri_scroll"
    return {
        src / "puri_scroll/__init__.py",
        control / "pubspec.yaml",
        *(control / "lib").glob("*.dart"),
    }


def wheel_sources(root, wheel):
    src = root / "extensions/puri_scroll/src"
    with ZipFile(wheel) as archive:
        for p in wheel_inputs(src):
            require(
                archive.read(p.relative_to(src).as_posix())
                == p.read_bytes().replace(b"\r\n", b"\n"),
                "maintained control wheel does not contain the matching Python/Dart source",
            )


def application(record, timeline, artifacts):
    target = record["text"]
    require(
        isinstance(target, str)
        and "같이" in target
        and record["source_language"] == "ko"
        and record["instance_id"]
        and record["operation_id"]
        and record["target"] == "desktop"
        and record["hwnd"] > 0,
        "missing real Korean submission or owned desktop target",
    )
    require(
        record["gui_exit"] == 0
        and record["desktop_exited"] is True
        and record["capture_stopped"] is True
        and record["owned_sink_closed"] is True
        and record["profile_removed"] is True,
        "application verification did not clean up its owned resources",
    )
    require(
        set(record["captures"]) >= {"annotated", "expired"}
        and set(record["captures"].values()) <= artifacts.keys()
        and record["captures"]["annotated"] != record["captures"]["expired"],
        "missing owned annotated or expired window captures",
    )
    submit = timeline["submission"]
    callback = timeline["callback"]
    require(
        submit["admission"] == "admitted"
        and submit["instance_id"] == record["instance_id"]
        and submit["operation_id"] == record["operation_id"]
        and submit["turn_id"]
        and callback["source"] == target
        and callback["pid"] == record["host_pid"]
        and record["desktop_pid"] != record["host_pid"]
        and all(
            type(record[k]) is int and record[k] > 0 for k in ("host_pid", "desktop_pid", "hwnd")
        ),
        "CLI turn, real conversion callback or separate desktop process missing",
    )
    optical = timeline["optical"]
    require(
        optical["hwnd"] == record["hwnd"]
        and optical["annotated_changed_pixels"] > 0
        and optical["guide_band_changed_pixels"] > 0
        and optical["annotated_at"] < optical["expired_at"],
        "owned HWND did not visibly show the annotation before expiry",
    )
    boundaries = {}
    for owner in ("bridge", "desktop"):
        events = timeline[owner]
        rows = []
        last = -1
        removed = None
        for event in events:
            t = event["at"]
            require(
                type(t) in (int, float) and math.isfinite(t) and t >= last,
                "invalid app observation clock",
            )
            last = t
            matches = [b for b in event["blocks"] if b["primary_text"] == target]
            if not matches:
                if rows and removed is None:
                    removed = event
                continue
            require(
                len(matches) == 1 and removed is None,
                "caption duplicated or re-admitted after expiry",
            )
            rows.append((event, matches[0]))
        require(
            rows and removed is not None,
            f"{owner}: original caption did not visibly retire at this boundary",
        )
        base, block = rows[0]
        identity = tuple(
            block.get(k) for k in ("id", "occupant_key", "appearance_seq", "logical_turn_key")
        )
        require(
            block.get("primary_reading_eligible") is True
            and not block.get("primary_readings")
            and identity[0] == "self:" + submit["turn_id"]
            and bool(identity[1])
            and type(identity[2]) is int,
            f"{owner}: no observed eligible base before conversion",
        )
        ready = None
        for event, b in rows:
            require(
                event["pid"] == record["host_pid" if owner == "bridge" else "desktop_pid"]
                and tuple(
                    b.get(k) for k in ("id", "occupant_key", "appearance_seq", "logical_turn_key")
                )
                == identity
                and b.get("primary_reading_eligible") is True,
                "guide callback changed occupant identity or eligibility",
            )
            if b.get("primary_readings"):
                spans = b["primary_readings"]
                pos = 0
                matched = False
                for unit in spans:
                    text = unit["text"]
                    require(
                        text
                        and unit["start"] == pos
                        and unit["end"] == pos + len(text)
                        and target.startswith(text, pos),
                        "app guide detached from source",
                    )
                    pos += len(text)
                    matched |= (
                        text,
                        unit.get("reading"),
                        unit.get("language"),
                        unit.get("scheme"),
                    ) == ("같이", "gachi", "ko", "rr")
                require(
                    spans == callback["units"],
                    "desktop/bridge annotation did not come from the observed reading callback",
                )
                require(matched and pos == len(target), "genuine Korean RR coverage missing")
                if ready is None:
                    ready = event
            else:
                require(ready is None, "completed guide unexpectedly disappeared before expiry")
        require(
            ready and base["revision"] < ready["revision"] < removed["revision"],
            f"{owner}: missing base-to-reading-to-removal progression",
        )
        if owner == "bridge":
            deadline = base["deadlines"][identity[0]]
            require(
                base["at"] < ready["at"] < deadline <= removed["at"]
                and all(e["deadlines"][identity[0]] == deadline for e, _ in rows),
                "guide completion renewed or moved the original caption deadline",
            )
            require(
                base["at"] <= callback["at"] <= ready["at"] and callback["parent"] == identity[0],
                "reading completion is not associated with the admitted caption deadline",
            )
        else:
            require(
                all(e["geometry"] == base["geometry"] for e, _ in rows) and bool(base["geometry"]),
                "guide callback moved the desktop slot or panel",
            )
            require(
                not base["visible_guides"]
                and "gachi" in ready["visible_guides"]
                and not removed["visible_guides"]
                and ready["at"] <= optical["annotated_at"] < removed["at"] <= optical["expired_at"],
                "desktop submitted guide or HWND capture not associated with the correct caption phase",
            )
        boundaries[owner] = (identity, base["revision"], ready["revision"], removed["revision"])
    require(
        boundaries["bridge"] == boundaries["desktop"],
        "desktop did not observe the admitted bridge revisions",
    )


def verify(stage, root, source_sha, trial_sha, native_proof_sha, load, sha256):
    path, checked = quality.bound_files(root, sha256)
    resolve, _ = quality.bound_files(stage.parent, sha256)
    manifest = resolve(stage.name + ".qualification.json")

    def ref(r):
        return checked(r["path"], r["sha256"])

    try:
        q = load(manifest)
        native = load(stage / "checks/quality-proof.json")
        require(
            q["schema"] == "combined-fixed-panel-readings-v1"
            and q["source_pin"] == native["source_pin"]
            and q["native"]
            == {
                "production_sha256": native["production_exe_sha256"],
                "trial_sha256": trial_sha,
                "source_sha256": source_sha,
                "quality_sha256": native_proof_sha,
            },
            "stale combined candidate or native stage",
        )
        src = q["app_sources"]
        verify_sources(root, ref(src), checked)
        assets = q["assets"]
        wheel, exe, payload, meta = [
            ref(assets[k]) for k in ("wheel", "client_exe", "client_app", "client_manifest")
        ]
        with path("uv.lock").open("rb") as f:
            packages = {
                p["name"]: p
                for p in tomllib.load(f)["package"]
                if p["name"] in {"flet", "puri-scroll"}
            }
        locked = packages["puri-scroll"]
        client = json.loads(meta.read_text(encoding="utf-8-sig"))
        expected = {
            "wheel_sha256": assets["wheel"]["sha256"],
            "client_exe_sha256": assets["client_exe"]["sha256"],
            "client_app_sha256": assets["client_app"]["sha256"],
        }
        require(
            wheel == path(locked["source"]["path"])
            and locked["wheels"][0]["hash"] == "sha256:" + expected["wheel_sha256"]
            and client["schema"] == 1
            and client["flet"] == packages["flet"]["version"]
            and client["puri_scroll"] == locked["version"]
            and client["wheel_sha256"] == expected["wheel_sha256"]
            and client["exe_sha256"] == expected["client_exe_sha256"]
            and client["app_sha256"] == expected["client_app_sha256"]
            and exe == meta.parent / "flet.exe"
            and payload == meta.parent / "data/app.so",
            "locked control wheel and compiled Flet client do not match",
        )
        wheel_sources(root, wheel)
        for name in ("application", "desktop"):
            receipt = load(ref(q[name]))
            require(
                receipt["status"] == "passed"
                and receipt["source_pin"] == q["source_pin"]
                and receipt["source_manifest_sha256"] == src["sha256"]
                and all(receipt[k] == v for k, v in expected.items()),
                f"{name}: real observation missing or bound to a different candidate",
            )
            artifacts = {}
            for a in receipt["artifacts"]:
                p = ref(a)
                require(
                    p.stat().st_size > 0 and a["path"] not in artifacts,
                    "empty or duplicate qualification artifact",
                )
                artifacts[a["path"]] = p
            if name == "application":
                application(receipt, load(artifacts[receipt["timeline"]]), artifacts)
            else:
                for case in DESKTOP_CASES:
                    row = receipt["cases"][case]
                    require(
                        row["status"] == "observed"
                        and row["capture_paths"]
                        and set(row["capture_paths"]) <= artifacts.keys(),
                        f"desktop: missing owned observation of {case}",
                    )
        return sha256(manifest)
    except (BadZipFile, IndexError, KeyError, OSError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid combined readings qualification: {exc}") from exc
