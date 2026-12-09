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


def submitted_rows(step):
    snapshot = step["snapshot"]
    blocks = [b for b in snapshot["blocks"] if b.get("logical_turn_key") == step["turn_id"]]
    require(
        snapshot["revision"] == step["revision"]
        and len(blocks) == 1
        and blocks[0]["appearance_seq"] == step["appearance_seq"],
        "submitted desktop caption does not belong to the observed turn",
    )
    rows = {}
    for role in ("primary", "secondary"):
        text = blocks[0][role + "_text"]
        pos = 0
        expected_units = []
        for i, line in enumerate(text.split("\n")):
            require(bool(line), "empty desktop base row")
            if i:
                expected_units.append(("\n", pos, pos + 1))
                pos += 1
            rows[role, i] = (line, pos, pos + len(line))
            expected_units.append(rows[role, i])
            pos += len(line)
        units = blocks[0].get(role + "_readings") or []
        if role in step["requested_guides"]:
            require(
                [(u["text"], u["start"], u["end"]) for u in units] == expected_units
                and all(u.get("reading") and u.get("scheme") for u in units if u["text"] != "\n"),
                "guide submission does not cover the complete base units",
            )
        else:
            require(not units, "unexpected guides in submitted fixture")
    return rows


def desktop_bands(frame, expected, rows, artifacts, codec):
    size = frame["window"]["rect"][2:]
    window_header(artifacts[frame["path"]], size)
    slot = xyxy(frame["slot_rect"])
    require(inside(slot, (0, 0, *size)), "caption region outside the owned capture")
    bands = {}
    for b in frame["bands"]:
        role, kind, row = b["role"], b["kind"], b["row"]
        full = xyxy(b["full_rgb_bounds"])
        box = xyxy(b["rect"])
        key = role, row, kind
        require(
            key not in bands
            and role in ("primary", "secondary")
            and kind in ("base", "guide")
            and type(row) is int
            and 0 <= row < (2 if role == "primary" else 1)
            and inside(box, full)
            and inside(full, slot)
            and type(b["ink_pixels"]) is int
            and b["ink_pixels"] >= 0
            and re.fullmatch("[a-f0-9]{64}", b["mask_sha256"]),
            "invalid role-specific caption band",
        )
        if kind == "base":
            require(
                b["ink_pixels"] > 0 and (b["source_text"], *b["source_range"]) == rows[role, row]
                # This is HWND ink registration, not a font-system baseline.
                and type(b["ink_top"]) is int and b["ink_top"] == full[1],
                "missing base unit or unregistered rail in desktop fixture",
            )
        bands[key] = box, full, b
    bases = {k[:2] for k in bands if k[2] == "base"}
    guides = {k[:2] for k, (_, _, b) in bands.items() if k[2] == "guide" and b["ink_pixels"]}
    require(
        {("primary", 0), ("secondary", 0)} <= bases
        and bases == rows.keys()
        and guides == {k for k in bases if k[0] in expected}
        and all(k[2] != "guide" or bands[k][2]["ink_pixels"] > 0 for k in bands),
        "captured base or selected guide role differs",
    )
    if frame["case"] == "pressure-second":
        require(("primary", 1) in bases, "second guide pressure lost the second primary base row")
    last = slot[1]
    for k in sorted(bands, key=lambda k: (k[0] == "secondary", k[1], k[2] == "guide")):
        _, full, _ = bands[k]
        require(full[1] >= last, "overlapping or misassigned desktop base/guide observations")
        last = full[3]
    paint = {}
    if codec:
        image, chops = codec
        with (
            window_png(image, artifacts[frame["path"]], size) as png,
            window_png(image, artifacts[frame["repeat_path"]], size) as repeat,
            chops.difference(png, repeat) as difference,
            png.convert("RGB") as rgb,
            foreground(png, chops) as mask,
        ):
            require(
                difference.getbbox(alpha_only=False) is None,
                "unchanged HWND paint did not repeat exactly",
            )
            with png.getchannel("A") as alpha, alpha.crop(slot) as region:
                require(
                    region.getextrema() == (255, 255),
                    "stock comparison requires an opaque caption slot",
                )
            cursor = slot[1]
            total_bright = 0
            for k in sorted(bands, key=lambda k: bands[k][1][1]):
                box, full, b = bands[k]
                # Compare *all* RGB, including dark antialiasing. The existing bright-ink
                # mask authenticates role labels but is not a complete-glyph witness.
                with (
                    rgb.crop((slot[0], cursor, slot[2], full[1])) as gap,
                    rgb.crop((slot[0], full[1], slot[2], full[3])) as strip,
                ):
                    require(
                        gap.getbbox() is None
                        and strip.getbbox()
                        == (full[0] - slot[0], 0, full[2] - slot[0], full[3] - full[1]),
                        "unregistered RGB ink or incomplete base/guide bounds",
                    )
                    if k[2] == "base":
                        paint[k] = hashlib.sha256(strip.tobytes()).digest()
                cursor = full[3]
                with mask.crop(box) as pixels:
                    n = pixels.histogram()[1]
                    total_bright += n
                    require(
                        n == b["ink_pixels"]
                        and hashlib.sha256(pixels.tobytes()).hexdigest() == b["mask_sha256"],
                        "decoded window pixels disagree with the bound role band",
                    )
            with rgb.crop((slot[0], cursor, slot[2], slot[3])) as tail:
                require(tail.getbbox() is None, "unassigned RGB ink below the desktop caption")
            with mask.crop(slot) as region:
                require(
                    region.histogram()[1] == total_bright,
                    "unassigned bright ink in fixed caption slot",
                )
    return {
        k[:2]: (b["source_text"], tuple(b["source_range"]), b["ink_top"], full, paint.get(k))
        for k, (_, full, b) in bands.items()
        if k[2] == "base"
    }


def stock_client(record, artifacts, load, hashes):
    build = load(artifacts[record["stock_build"]])
    require(
        build["contract"] == "desktop-phase-stock-v1"
        and build["source_pin"] == record["source_pin"]
        and build["source_manifest_sha256"] == record["source_manifest_sha256"]
        and hashes[build["candidate_wheel"]]
        == build["candidate_wheel_sha256"]
        == record["wheel_sha256"]
        and hashes[build["stock_app"]] != record["client_app_sha256"],
        "desktop phase stock is not bound to the candidate",
    )
    painter = "flutter/puri_scroll/lib/caption_slot.dart"
    anchor = b"      final row = shaped.rows[p.row];\n"
    with (
        ZipFile(artifacts[build["candidate_wheel"]]) as normal,
        ZipFile(artifacts[build["stock_wheel"]]) as stock,
    ):
        names = set(normal.namelist())
        require(
            set(stock.namelist()) == names and painter in names, "stock wheel has different inputs"
        )
        for name in names:
            if name.endswith(".dist-info/RECORD"):
                continue
            data = normal.read(name)
            if name == painter:
                require(data.count(anchor) == 1, "stock paint suppression site is not unique")
                data = data.replace(anchor, b"      if (p.guide) continue;\n" + anchor)
            require(stock.read(name) == data, "stock wheel changed more than final guide paint")
    manifest = artifacts[build["stock_manifest"]]
    client = load(manifest)
    require(
        client["schema"] == 1
        and artifacts[build["stock_exe"]] == manifest.parent / "flet.exe"
        and artifacts[build["stock_app"]] == manifest.parent / "data/app.so"
        and all(
            client[field] == hashes[build[path]]
            for field, path in (
                ("wheel_sha256", "stock_wheel"),
                ("exe_sha256", "stock_exe"),
                ("app_sha256", "stock_app"),
            )
        ),
        "private stock build does not match its loaded client or paint-only wheel",
    )
    return hashes[build["stock_exe"]], hashes[build["stock_app"]]


def desktop_stream(observations, inputs, identity, artifacts, hashes, used, codec, *, stock):

    def ownership(w):
        return w["hwnd"], w["pid"], w["host_pid"]

    windows = {}
    for w in observations["windows"]:
        key = ownership(w)
        require(
            key not in windows
            and all(quality.positive(v) for v in key)
            and w["pid"] != w["host_pid"]
            and (w["client_exe_sha256"], w["client_app_sha256"]) == identity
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
            and all(
                type(f[t]) is int
                for t in ("capture_start_ns", "repeat_capture_start_ns", "repeat_captured_at_ns")
            )
            and last_capture.get(key, 0)
            < s["submitted_at_ns"]
            <= f["capture_start_ns"]
            <= f["captured_at_ns"]
            <= f["repeat_capture_start_ns"]
            <= f["repeat_captured_at_ns"]
            and f["captured_at_ns"] < f["repeat_captured_at_ns"]
            and f["repeat_window"] == f["window"]
            and f["repeat_backend"] == f["backend"]
            and (case, phase) not in by_phase
            and f["path"] != f["repeat_path"]
            and not used.intersection((f["path"], f["repeat_path"]))
            and f["sha256"] == hashes[f["path"]]
            and f["repeat_sha256"] == hashes[f["repeat_path"]],
            "capture is reused, out of sequence, or from the wrong submitted fixture/window",
        )
        used.update((f["path"], f["repeat_path"]))
        last_capture[key] = f["repeat_captured_at_ns"]
        window_header(artifacts[f["repeat_path"]], w["rect"][2:])
        bases = desktop_bands(f, set() if stock else roles, submitted_rows(s), artifacts, codec)
        by_phase[case, phase] = (f, key, bases, s)
    return by_phase


def desktop(record, artifacts, load, codec):
    hashes = {a["path"]: a["sha256"] for a in record["artifacts"]}
    used = set()

    def stream(log, inputs, identity, stock):
        return desktop_stream(
            load(artifacts[record[log]]),
            load(artifacts[record[inputs]])["frames"],
            identity,
            artifacts,
            hashes,
            used,
            codec,
            stock=stock,
        )

    actual = stream(
        "capture_log", "inputs", (record["client_exe_sha256"], record["client_app_sha256"]), False
    )
    reference = stream(
        "stock_log", "stock_inputs", stock_client(record, artifacts, load, hashes), True
    )
    for p, (f, win, bases, s) in actual.items():
        stock, sw, stock_bases, submission = reference[p]
        require(
            win[1] != sw[1]
            and win[2] != sw[2]
            and all(
                s[k] == submission[k]
                for k in (
                    "case",
                    "phase",
                    "turn_id",
                    "fixture_id",
                    "revision",
                    "appearance_seq",
                    "snapshot",
                )
            )
            and f["backend"] == stock["backend"]
            and f["window"]["rect"][2:] == stock["window"]["rect"][2:]
            and f["window"]["dpi"] == stock["window"]["dpi"]
            and f["slot_rect"] == stock["slot_rect"]
            and bases == stock_bases,
            "complete registered base differs from its independent phase-matched stock",
        )
    for case, phases in DESKTOP_PHASES.items():
        stock_window = reference[case, next(iter(phases))][1]
        group = [actual[case, p] for p in phases]
        declaration = record["cases"][case]
        require(
            declaration["status"] == "observed"
            and declaration["capture_paths"] == [f["path"] for f, _, _, _ in group],
            "missing owned desktop phase or phase captures out of order",
        )
        first, window, _, _ = group[0]
        prior, _, previous, _ = group[0]
        for f, key, bases, _ in group[1:]:
            before = set(phases[prior["phase"]].split())
            after = set(phases[f["phase"]].split())
            require(
                window == key
                and reference[case, f["phase"]][1] == stock_window
                and bases.keys() == previous.keys()
                and all(
                    v[:3] == previous[k][:3]
                    and (v[3][1], v[3][3]) == (previous[k][3][1], previous[k][3][3])
                    and (k[0] in (before ^ after) or v == previous[k])
                    for k, v in bases.items()
                )
                and f["slot_rect"] == first["slot_rect"]
                and all(f[k] == first[k] for k in ("turn_id", "fixture_id", "appearance_seq"))
                and f["revision"] > prior["revision"]
                and f["captured_at_ns"] > prior["captured_at_ns"],
                "late guide repaint changed turn, fixed base rails or target window",
            )
            prior, previous = f, bases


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
