import copy
import hashlib
import io
from zipfile import ZipFile

import pytest

pytest.importorskip("PIL")
from PIL import Image

from scripts import vr_caption_qualification as qualification
from scripts import vr_caption_trial as trial


def capture(size, points):
    with Image.new("RGBA", size, (0, 0, 0, 255)) as image, io.BytesIO() as out:
        for point in points:
            image.putpixel(point, (220, 180, 210, 255))
        image.save(out, format="PNG")
        return out.getvalue()


def desktop_captures(artifact, identity, wheel, stock_wheel):
    stock_exe = artifact("stock/flet.exe", b"stock executable")
    stock_app = artifact("stock/data/app.so", b"stock AOT payload")
    stock_manifest = artifact(
        "stock/puripuly-flet-client.json",
        dict(
            schema=1,
            wheel_sha256=stock_wheel["sha256"],
            exe_sha256=stock_exe["sha256"],
            app_sha256=stock_app["sha256"],
        ),
    )
    build = artifact(
        "proof/stock-build.json",
        dict(
            contract="desktop-phase-stock-v1",
            source_pin=identity["source_pin"],
            source_manifest_sha256=identity["source_manifest_sha256"],
            candidate_wheel=wheel["path"],
            candidate_wheel_sha256=wheel["sha256"],
            stock_exe=stock_exe["path"],
            stock_app=stock_app["path"],
            stock_wheel=stock_wheel["path"],
            stock_manifest=stock_manifest["path"],
        ),
    )
    cases, artifacts = {}, [build, wheel, stock_wheel, stock_exe, stock_app, stock_manifest]
    record = dict(identity, cases=cases, stock_build=build["path"])
    for stock in (False, True):
        prefix = "stock-" if stock else ""
        win = dict(
            hwnd=17 + int(stock),
            pid=22 + int(stock),
            host_pid=11 + int(stock),
            rect=[15, 30, 12, 12],
            dpi=96,
        )
        windows = [
            dict(
                win,
                client_exe_sha256=stock_exe["sha256"] if stock else identity["client_exe_sha256"],
                client_app_sha256=stock_app["sha256"] if stock else identity["client_app_sha256"],
            )
        ]
        frames, steps = [], []
        for case, phases in qualification.DESKTOP_PHASES.items():
            paths = []
            for phase, visible in phases.items():
                n = len(steps) + 1
                header = dict(
                    case=case,
                    phase=phase,
                    fixture_id=case + "-fixture",
                    turn_id="self:" + case,
                    appearance_seq=1,
                    revision=n,
                )
                requested = (
                    ["primary", "secondary"]
                    if case == "overflow" or phase == "both-ready"
                    else visible.split()
                )
                block = dict(logical_turn_key=header["turn_id"], appearance_seq=1)
                bands = []
                with Image.new("RGB", (12, 12)) as image:
                    for role, lines, base_y in (
                        (
                            "primary",
                            (
                                ["学校", "東京"]
                                if case in ("overflow", "pressure-second", "primary-only")
                                else ["学校"]
                            ),
                            1,
                        ),
                        ("secondary", ["같이"], 8),
                    ):
                        block[role + "_text"] = "\n".join(lines)
                        units = []
                        pos = 0
                        for row, line in enumerate(lines):
                            if row:
                                units.append(dict(text="\n", start=pos, end=pos + 1))
                                pos += 1
                            units.append(
                                dict(
                                    text=line,
                                    start=pos,
                                    end=pos + len(line),
                                    reading="gachi" if role == "secondary" else "がっこう",
                                    scheme="rr" if role == "secondary" else "furigana",
                                )
                            )
                            y = base_y + 4 * row
                            # Ready places the guided base differently horizontally while
                            # retaining its physical rail. Dark interior stroke is below
                            # the bright mask; losing it must nevertheless fail.
                            x = 3 if role in visible.split() else 2
                            for xx, color in ((1, 15), (x, 210), (4, 18), (5, 16)):
                                image.putpixel((xx, y), (color, color, color))
                            band = dict(
                                role=role,
                                kind="base",
                                row=row,
                                rect=[x, y, 1, 1],
                                full_rgb_bounds=[1, y, 5, 1],
                                ink_pixels=1,
                                mask_sha256=hashlib.sha256(b"\1").hexdigest(),
                                source_text=line,
                                source_range=[pos, pos + len(line)],
                                ink_top=y,
                            )
                            bands.append(band)
                            if not stock and role in visible.split():
                                image.putpixel((3, y + 1), (180, 210, 230))
                                bands.append(
                                    dict(
                                        role=role,
                                        kind="guide",
                                        row=row,
                                        rect=[3, y + 1, 1, 1],
                                        full_rgb_bounds=[3, y + 1, 1, 1],
                                        ink_pixels=1,
                                        mask_sha256=band["mask_sha256"],
                                    )
                                )
                            pos += len(line)
                        if role in requested:
                            block[role + "_readings"] = units
                    with io.BytesIO() as out:
                        image.save(out, format="PNG")
                        name = "proof/" + prefix + case + "-" + phase
                        file = artifact(name + ".png", out.getvalue())
                        repeat = artifact(name + "-repeat.png", out.getvalue())
                paths.append(file["path"])
                artifacts.extend((file, repeat))
                frames.append(
                    dict(
                        header,
                        window=dict(win),
                        backend="WGC-HWND",
                        captured_at_ns=n * 10 + 1,
                        repeat_captured_at_ns=n * 10 + 2,
                        repeat_path=repeat["path"],
                        repeat_sha256=repeat["sha256"],
                        capture_start_ns=n * 10,
                        repeat_capture_start_ns=n * 10 + 2,
                        repeat_window=dict(win),
                        repeat_backend="WGC-HWND",
                        slot_rect=[0, 0, 12, 12],
                        bands=bands,
                        **file,
                    )
                )
                steps.append(
                    dict(
                        header,
                        submitted_at_ns=n * 10,
                        host_pid=win["host_pid"],
                        client_pid=win["pid"],
                        hwnd=win["hwnd"],
                        requested_guides=requested,
                        snapshot=dict(revision=n, blocks=[block]),
                    )
                )
            if not stock:
                cases[case] = dict(status="observed", capture_paths=paths)
        logs = artifact(
            "proof/" + prefix + "capture-log.json", dict(windows=windows, frames=frames)
        )
        submitted = artifact("proof/" + prefix + "submitted.json", dict(frames=steps))
        record["stock_log" if stock else "capture_log"] = logs["path"]
        record["stock_inputs" if stock else "inputs"] = submitted["path"]
        artifacts.extend((logs, submitted))
    record["artifacts"] = artifacts
    return record


def candidate(root):
    def artifact(name, content):
        p = root / name
        p.parent.mkdir(exist_ok=True, parents=True)
        if isinstance(content, dict):
            trial.save(p, content)
        else:
            p.write_bytes(content)
        return {"path": name, "sha256": trial.sha256(p)}

    stage = root / "native/new"
    stage.mkdir(parents=True)
    src = "1" * 64
    exe = "2" * 64
    pin = "3" * 40
    prod = "4" * 64
    native = {"source_pin": pin, "production_exe_sha256": prod}
    n = artifact("native/new/checks/quality-proof.json", native)
    slot_source = (
        b"    for (final p in frame.placements) {\n      final row = shaped.rows[p.row];\n"
    )

    def wheel_fixture(stock=False):
        with io.BytesIO() as buffer:
            with ZipFile(buffer, "w") as contents:
                contents.writestr("puri_scroll/__init__.py", b"source")
                contents.writestr("flutter/puri_scroll/pubspec.yaml", b"source")
                contents.writestr("flutter/puri_scroll/lib/reading_text.dart", b"source control")
                contents.writestr(
                    "flutter/puri_scroll/lib/caption_slot.dart",
                    (
                        slot_source.replace(
                            b"      final row", b"      if (p.guide) continue;\n      final row"
                        )
                        if stock
                        else slot_source
                    ),
                )
            return artifact("stock/wheel.whl" if stock else "wheel.whl", buffer.getvalue())

    wheel = wheel_fixture()
    binary = artifact("client/flet.exe", b"client")
    app = artifact("client/data/app.so", b"compiled data")
    c = {
        "schema": 1,
        "flet": "1",
        "puri_scroll": "2",
        "wheel_sha256": wheel["sha256"],
        "exe_sha256": binary["sha256"],
        "app_sha256": app["sha256"],
    }
    meta = artifact("client/puripuly-flet-client.json", c)
    for name in qualification.source_inputs(root) - {"uv.lock"}:
        artifact(name, b"source")
    artifact("src/puripuly_heart/core/service.py", b"caption source")
    artifact(
        "extensions/puri_scroll/src/flutter/puri_scroll/lib/reading_text.dart", b"source control"
    )
    artifact("extensions/puri_scroll/src/flutter/puri_scroll/lib/caption_slot.dart", slot_source)
    lock = (
        '[[package]]\nname="flet"\nversion="1"\n[[package]]\nname="puri-scroll"\nversion="2"\nsource={path="wheel.whl"}\nwheels=[{hash="sha256:'
        + wheel["sha256"]
        + '"}]\n'
    )
    artifact("uv.lock", lock.encode())
    contents = "".join(
        f"{trial.sha256(root / path)}  {path}\n"
        for path in sorted(qualification.source_inputs(root))
    )
    sources = artifact("proof/sources.sha256", contents.encode())
    identity = dict(
        status="passed",
        source_pin=pin,
        source_manifest_sha256=sources["sha256"],
        wheel_sha256=wheel["sha256"],
        client_exe_sha256=binary["sha256"],
        client_app_sha256=app["sha256"],
    )
    annotated = artifact("proof/annotated.png", capture((8, 8), [(1, 1), (2, 1), (3, 1), (2, 3)]))
    expired = artifact("proof/expired.png", capture((8, 8), []))
    desktop = desktop_captures(artifact, identity, wheel, wheel_fixture(stock=True))
    d = artifact("proof/desktop.json", desktop)
    block = dict(
        id="self:turn",
        occupant_key="self:1",
        appearance_seq=1,
        logical_turn_key="self:turn",
        primary_text="같이",
        primary_language="ko",
        primary_reading_eligible=True,
    )
    units = [dict(start=0, end=2, text="같이", reading="gachi", language="ko", scheme="rr")]
    bridge = [
        dict(at=1.0, pid=11, revision=1, blocks=[block], deadlines={"self:turn": 9.0}),
        dict(
            at=2.0,
            pid=11,
            revision=2,
            blocks=[dict(block, primary_readings=units)],
            deadlines={"self:turn": 9.0},
        ),
        dict(at=9.02, pid=11, revision=3, blocks=[], deadlines={}),
    ]
    view = [
        dict(
            e,
            geometry=[1280, 340, 0],
            pid=22,
            visible_guides=["gachi"] if e["revision"] == 2 else [],
        )
        for e in bridge
    ]
    data = {
        "bridge": bridge,
        "desktop": view,
        "submission": dict(
            admission="admitted", instance_id="app", operation_id="submit", turn_id="turn"
        ),
        "callback": dict(source="같이", parent="self:turn", at=1.9, pid=11, units=units),
        "optical": dict(
            hwnd=17,
            size=[8, 8],
            guide_band=[0, 3, 6, 1],
            annotated_changed_pixels=4,
            guide_band_changed_pixels=1,
            annotated_at=3,
            expired_at=9.1,
        ),
    }
    time_ref = artifact("proof/timeline.json", data)
    app_record = dict(
        identity,
        text="같이",
        source_language="ko",
        target="desktop",
        instance_id="app",
        operation_id="submit",
        hwnd=17,
        host_pid=11,
        desktop_pid=22,
        gui_exit=0,
        desktop_exited=True,
        capture_stopped=True,
        owned_sink_closed=True,
        profile_removed=True,
        timeline=time_ref["path"],
        captures={"annotated": annotated["path"], "expired": expired["path"]},
        artifacts=[time_ref, annotated, expired],
    )
    a = artifact("proof/application.json", app_record)
    q = dict(
        schema="combined-fixed-panel-readings-v1",
        source_pin=pin,
        app_sources=sources,
        native=dict(
            source_sha256=src, trial_sha256=exe, production_sha256=prod, quality_sha256=n["sha256"]
        ),
        assets=dict(wheel=wheel, client_exe=binary, client_app=app, client_manifest=meta),
        application=a,
        desktop=d,
    )

    def save():
        return artifact("native/new.qualification.json", q)

    def admit():
        return qualification.verify(stage, root, src, exe, n["sha256"], trial.load, trial.sha256)

    return artifact, save, admit, q, data, app_record, desktop


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "stale-native",
        "mixed-client",
        "stale-desktop",
        "missing-render",
        "new-source",
        "modified-pixels",
        "renewed-expiry",
        "wrong-turn",
        "lost-guide",
        "wrong-revision",
        "no-retirement",
        "missing-cleanup",
        "wrong-callback",
        "no-guide-render",
        "different-submit",
        "arbitrary-bytes",
        "ordinary-as-ready",
        "same-pending-ready",
        "wrong-window",
        "absent-app-guide",
    ],
)
def test_combined_admission_requires_matching_components_and_real_caption_lifecycle(
    tmp_path, fault
):
    artifact, save, admit, q, timeline, app, desktop = candidate(tmp_path)
    if fault == "stale-native":
        q["native"]["source_sha256"] = "a" * 64
    if fault == "mixed-client":
        q["assets"]["client_app"] = artifact("other/data/app.so", b"later app")
    if fault == "stale-desktop":
        desktop["source_pin"] = "5" * 40
    if fault == "missing-render":
        desktop["cases"]["pending-ready"]["capture_paths"].clear()
    if fault == "new-source":
        artifact("src/puripuly_heart/later.py", b"unmanifested implementation")
    if fault == "modified-pixels":
        (tmp_path / "proof/annotated.png").write_bytes(b"different pixels")
    if fault == "renewed-expiry":
        timeline["bridge"][1]["deadlines"] = {"self:turn": 10}
    if fault == "wrong-turn":
        timeline["desktop"][1]["blocks"] = [
            dict(timeline["desktop"][1]["blocks"][0], id="replacement")
        ]
    if fault == "lost-guide":
        timeline["desktop"][1]["blocks"] = [copy.deepcopy(timeline["desktop"][0]["blocks"][0])]
    if fault == "wrong-revision":
        timeline["desktop"][1]["revision"] = 1
    if fault == "no-retirement":
        timeline["bridge"].pop()
    if fault == "missing-cleanup":
        app["owned_sink_closed"] = False
    if fault == "wrong-callback":
        timeline["callback"]["parent"] = "self:other"
    if fault == "no-guide-render":
        timeline["desktop"][1]["visible_guides"] = []
    if fault == "different-submit":
        timeline["submission"]["turn_id"] = "another"
    if fault == "absent-app-guide":
        timeline["optical"]["guide_band"] = [0, 5, 6, 1]
    if fault in {"arbitrary-bytes", "ordinary-as-ready", "same-pending-ready", "wrong-window"}:
        log_path = desktop["capture_log"]
        log = trial.load(tmp_path / log_path)
        pending, ready = (
            next(f for f in log["frames"] if (f["case"], f["phase"]) == ("pending-ready", p))
            for p in ("pending", "ready")
        )
        if fault == "wrong-window":
            ready["window"]["hwnd"] += 1
            log["windows"].append(dict(log["windows"][0], hwnd=ready["window"]["hwnd"]))
        elif fault == "same-pending-ready":
            ready.update(path=pending["path"], sha256=pending["sha256"])
            desktop["cases"]["pending-ready"]["capture_paths"][1] = pending["path"]
        else:
            content = (
                b"annotated capture"
                if fault == "arbitrary-bytes"
                else (tmp_path / "proof/ordinary-shown.png").read_bytes()
            )
            replacement = artifact(ready["path"], content)
            ready.update(replacement)
            desktop["artifacts"] = [
                replacement if a["path"] == ready["path"] else a for a in desktop["artifacts"]
            ]
        desktop["artifacts"] = [
            artifact(log_path, log) if a["path"] == log_path else a for a in desktop["artifacts"]
        ]
    app["artifacts"][0] = artifact("proof/timeline.json", timeline)
    q["application"] = artifact("proof/application.json", app)
    q["desktop"] = artifact("proof/desktop.json", desktop)
    seal = save()
    if fault is None:
        assert admit() == seal["sha256"]
    else:
        with pytest.raises(ValueError):
            admit()


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("wrong-glyph", "phase-matched stock"),
        ("missing-dark-stroke", "phase-matched stock"),
        ("both-shift-one-pixel", "late guide repaint"),
        ("both-change-untouched-row", "late guide repaint"),
        ("unstable-candidate", "did not repeat exactly"),
        ("unstable-stock", "did not repeat exactly"),
        ("repeat-wrong-window", "wrong submitted fixture/window"),
        ("partial-source-unit", "missing base unit"),
        ("stock-changed-shaping", "more than final guide paint"),
        ("missing-primary-guide-row", "selected guide role differs"),
    ],
)
def test_phase_matched_desktop_stock_distinguishes_complete_paint(tmp_path, fault, error):
    artifact, save, admit, q, _, _, desktop = candidate(tmp_path)

    def replace(path, data):
        changed = artifact(path, data)
        desktop["artifacts"] = [changed if a["path"] == path else a for a in desktop["artifacts"]]
        return changed

    if fault == "stock-changed-shaping":
        with io.BytesIO() as out:
            with ZipFile(tmp_path / "stock/wheel.whl") as old, ZipFile(out, "w") as new:
                for name in old.namelist():
                    data = old.read(name)
                    new.writestr(
                        name,
                        (
                            data + b"// changed shaping"
                            if name.endswith("reading_text.dart")
                            else data
                        ),
                    )
            replace("stock/wheel.whl", out.getvalue())
    else:
        both = fault.startswith("both-")
        for log_key in (
            ("capture_log", "stock_log")
            if both
            else (("stock_log",) if fault == "unstable-stock" else ("capture_log",))
        ):
            path = desktop[log_key]
            log = trial.load(tmp_path / path)
            frame = next(
                f
                for f in log["frames"]
                if (f["case"], f["phase"])
                == (
                    ("primary-only", "shown")
                    if fault == "missing-primary-guide-row"
                    else ("pending-ready", "ready")
                )
            )
            base = next(
                b for b in frame["bands"] if (b["role"], b["kind"]) == ("secondary", "base")
            )
            if fault == "partial-source-unit":
                base["source_range"][1] -= 1
            elif fault == "repeat-wrong-window":
                frame["repeat_window"]["pid"] += 1
            else:
                if fault == "both-shift-one-pixel":
                    base["rect"][1] -= 1
                    base["full_rgb_bounds"][1] -= 1
                    base["ink_top"] -= 1
                if fault == "missing-primary-guide-row":
                    frame["bands"] = [
                        b
                        for b in frame["bands"]
                        if (b["role"], b["row"], b["kind"]) != ("primary", 1, "guide")
                    ]
                for prefix in (("repeat_",) if fault.startswith("unstable") else ("", "repeat_")):
                    image_path = frame[prefix + "path"]
                    with Image.open(tmp_path / image_path) as im, io.BytesIO() as out:
                        if fault == "both-shift-one-pixel":
                            im.paste(im.crop((0, 8, im.width, 9)), (0, 7))
                            im.paste((0, 0, 0), (0, 8, im.width, 9))
                        elif fault == "missing-primary-guide-row":
                            im.putpixel((3, 6), (0, 0, 0))
                        elif fault == "missing-dark-stroke":
                            im.putpixel((4, 8), (0, 0, 0))
                        elif fault == "both-change-untouched-row":
                            im.putpixel((4, 1), (18, 17, 18))
                        elif fault == "wrong-glyph":
                            # Move a low-intensity stroke, retaining the full extent and
                            # every threshold pixel but changing the registered glyph.
                            im.putpixel((2, 8), im.getpixel((4, 8)))
                            im.putpixel((4, 8), (0, 0, 0))
                        else:
                            # Substitute paint within a genuine stroke. Every bright mask,
                            # ink count, bounding box and timestamp remains plausible.
                            im.putpixel((3, 8), (210, 180, 210))
                        im.save(out, format="PNG")
                        frame[prefix + "sha256"] = replace(image_path, out.getvalue())["sha256"]
            replace(path, log)
    q["desktop"] = artifact("proof/desktop.json", desktop)
    save()
    with pytest.raises(ValueError, match=error):
        admit()
