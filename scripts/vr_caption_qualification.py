"""Bind the sealed native trial to the matching source app, desktop client and observed captions."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from zipfile import BadZipFile, ZipFile

if __package__:
    from . import vr_caption_quality as quality
    from . import vr_caption_rest as rest
else:
    import vr_caption_quality as quality
    import vr_caption_rest as rest

require = quality.require
DESKTOP_PHASES = {
    "ordinary": {"shown": ""},
    "primary-only": {"shown": "primary"},
    "secondary-only": {"shown": "secondary"},
    "both": {"shown": "primary secondary"},
    "overflow": {"shown": "secondary"},
    "pending-ready": {"pending": "", "ready": "secondary"},
    "pressure-second": {"pending": "", "secondary-ready": "secondary", "both-ready": "secondary"},
}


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


def xyxy(rect):
    x, y, w, h = rect
    require(all(type(v) is int for v in rect) and w > 0 and h > 0, "invalid capture rectangle")
    return x, y, x + w, y + h


def inside(box, outer):
    return outer[0] <= box[0] < box[2] <= outer[2] and outer[1] <= box[1] < box[3] <= outer[3]


def window_header(path, size):
    require(
        len(size) == 2
        and all(type(n) is int and 0 < n <= 8192 for n in size)
        and math.prod(size) <= 16_777_216,
        "invalid window capture size",
    )
    with path.open("rb") as f:
        header = f.read(26)
    require(
        header[:16] == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        and header[16:24] == b"".join(n.to_bytes(4, "big") for n in size)
        and header[24:] in (b"\x08\x02", b"\x08\x06"),
        "invalid owned-window PNG header",
    )


def window_png(image, path, size):
    with image.open(path, formats=["PNG"]) as png:
        require(
            png.size == tuple(size) and png.mode in ("RGB", "RGBA") and png.n_frames == 1,
            "capture is not a single full-size owned-window PNG",
        )
        return png.convert("RGBA")


def app_pixels(record, optical, artifacts, codec):
    width, height = optical["size"]
    box = xyxy(optical["guide_band"])
    for phase in ("annotated", "expired"):
        window_header(artifacts[record["captures"][phase]], (width, height))
    require(inside(box, (0, 0, width, height)), "invalid application guide observation region")
    if codec is None:
        return
    image, chops = codec
    with (
        window_png(image, artifacts[record["captures"]["annotated"]], (width, height)) as shown,
        window_png(image, artifacts[record["captures"]["expired"]], (width, height)) as gone,
        shown.convert("RGBa") as ink,
        gone.convert("RGBa") as empty,
    ):
        changed = image.new("L", (width, height))
        for index in range(4):
            with (
                ink.getchannel(index) as a,
                empty.getchannel(index) as b,
                chops.difference(a, b) as delta,
            ):
                next_mask = chops.lighter(changed, delta)
            changed.close()
            changed = next_mask
        with changed, changed.crop(box) as guide:
            require(
                sum(changed.histogram()[1:]) == optical["annotated_changed_pixels"]
                and sum(guide.histogram()[1:]) == optical["guide_band_changed_pixels"],
                "application caption/guide difference absent from the two owned window images",
            )


def application(record, timeline, artifacts, codec):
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
    app_pixels(record, optical, artifacts, codec)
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


def foreground(image, chops):
    threshold = [0] * 128 + [1] * 128
    r, g, b, a = image.split()
    with (
        r,
        g,
        b,
        a,
        chops.lighter(r, g) as rg,
        chops.lighter(rg, b) as rgb,
        rgb.point(threshold) as light,
        a.point(threshold) as opaque,
    ):
        return chops.darker(light, opaque)


def desktop_bands(frame, expected, artifacts, codec):
    size = frame["window"]["rect"][2:]
    window_header(artifacts[frame["path"]], size)
    slot = xyxy(frame["slot_rect"])
    require(inside(slot, (0, 0, *size)), "caption region outside the owned capture")
    bands = {}
    for b in frame["bands"]:
        role, kind, row = b["role"], b["kind"], b["row"]
        box = xyxy(b["rect"])
        key = role, row, kind
        require(
            key not in bands
            and role in ("primary", "secondary")
            and kind in ("base", "guide")
            and type(row) is int
            and 0 <= row < (2 if role == "primary" else 1)
            and inside(box, slot)
            and type(b["ink_pixels"]) is int
            and b["ink_pixels"] >= 0
            and re.fullmatch("[a-f0-9]{64}", b["mask_sha256"]),
            "invalid role-specific caption band",
        )
        if kind == "base":
            require(b["ink_pixels"] > 0, "missing ordinary base in reading fixture")
        bands[key] = box, b
    bases = {k[:2] for k in bands if k[2] == "base"}
    visible = {r for (r, _, kind), (_, b) in bands.items() if kind == "guide" and b["ink_pixels"]}
    require(
        {("primary", 0), ("secondary", 0)} <= bases
        and visible == expected
        and all(k[:2] in bases for k in bands),
        "captured base or selected guide role differs",
    )
    if frame["case"] == "pressure-second":
        require(("primary", 1) in bases, "second guide pressure lost the second primary base row")
    last = slot[1]
    for k in sorted(bands, key=lambda k: (k[0] == "secondary", k[1], k[2] == "guide")):
        box, _ = bands[k]
        require(box[1] >= last, "overlapping or misassigned desktop base/guide observations")
        last = box[3]
    if codec:
        image, chops = codec
        with (
            window_png(image, artifacts[frame["path"]], size) as png,
            foreground(png, chops) as mask,
        ):
            total = 0
            for box, b in bands.values():
                with mask.crop(box) as pixels:
                    n = pixels.histogram()[1]
                    require(
                        n == b["ink_pixels"]
                        and hashlib.sha256(pixels.tobytes()).hexdigest() == b["mask_sha256"],
                        "decoded window pixels disagree with the bound role band",
                    )
                    total += n
            with mask.crop(slot) as pixels:
                require(pixels.histogram()[1] == total, "unassigned ink in fixed caption slot")
    return {k: (box, b["mask_sha256"]) for k, (box, b) in bands.items() if k[2] == "base"}


def desktop(record, artifacts, load, codec):
    observations = load(artifacts[record["capture_log"]])
    inputs = load(artifacts[record["inputs"]])["frames"]

    def ownership(w):
        return w["hwnd"], w["pid"], w["host_pid"]

    windows = {}
    for w in observations["windows"]:
        key = ownership(w)
        require(
            key not in windows
            and all(quality.positive(v) for v in key)
            and w["pid"] != w["host_pid"]
            and w["client_exe_sha256"] == record["client_exe_sha256"]
            and quality.positive(w["dpi"]),
            "unbound desktop client process or HWND",
        )
        windows[key] = w
    frames = observations["frames"]
    require(
        len(frames) == len(inputs) == sum(map(len, DESKTOP_PHASES.values())),
        "missing desktop observation phase",
    )
    by_phase = {}
    used = set()
    hashes = {a["path"]: a["sha256"] for a in record["artifacts"]}
    last_capture = {}
    for f, s in zip(frames, inputs, strict=True):
        case, phase = f["case"], f["phase"]
        key = ownership(f["window"])
        w = windows[key]
        roles = set(DESKTOP_PHASES[case][phase].split())
        requested = (
            {"primary", "secondary"}
            if case == "overflow" or (case, phase) == ("pressure-second", "both-ready")
            else roles
        )
        require(
            f["backend"] in ("PrintWindow-HWND", "WGC-HWND")
            and f["window"]["rect"] == w["rect"]
            and f["window"]["dpi"] == w["dpi"]
            and (s["hwnd"], s["client_pid"], s["host_pid"]) == key
            and set(s["requested_guides"]) == requested
            and all(
                s[k] == f[k]
                for k in ("case", "phase", "turn_id", "fixture_id", "appearance_seq", "revision")
            )
            and f["turn_id"]
            and f["fixture_id"]
            and type(f["appearance_seq"]) is int
            and quality.positive(f["revision"])
            and type(s["submitted_at_ns"]) is int
            and type(f["captured_at_ns"]) is int
            and last_capture.get(key, 0) < s["submitted_at_ns"] <= f["captured_at_ns"]
            and (case, phase) not in by_phase
            and f["path"] not in used
            and f["sha256"] == hashes[f["path"]],
            "capture is reused, out of sequence, or from the wrong submitted fixture/window",
        )
        used.add(f["path"])
        last_capture[key] = f["captured_at_ns"]
        bases = desktop_bands(f, roles, artifacts, codec)
        by_phase[case, phase] = (f, key, bases)
    for case, phases in DESKTOP_PHASES.items():
        group = [by_phase[case, p] for p in phases]
        declaration = record["cases"][case]
        require(
            declaration["status"] == "observed"
            and declaration["capture_paths"] == [f["path"] for f, _, _ in group],
            "missing owned desktop phase or phase captures out of order",
        )
        first, window, rails = group[0]
        prior = first
        for f, key, bases in group[1:]:
            require(
                window == key
                and bases == rails
                and f["slot_rect"] == first["slot_rect"]
                and all(f[k] == first[k] for k in ("turn_id", "fixture_id", "appearance_seq"))
                and f["revision"] > prior["revision"]
                and f["captured_at_ns"] > prior["captured_at_ns"],
                "late guide repaint changed turn, fixed base rails or target window",
            )
            prior = f


def verify(
    stage, root, source_sha, trial_sha, native_proof_sha, load, sha256, *, decode_desktop=True
):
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
        codec = rest.decoder() if decode_desktop else None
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
                application(receipt, load(artifacts[receipt["timeline"]]), artifacts, codec)
            else:
                desktop(receipt, artifacts, load, codec)
        return sha256(manifest)
    except (BadZipFile, IndexError, KeyError, OSError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid combined readings qualification: {exc}") from exc
