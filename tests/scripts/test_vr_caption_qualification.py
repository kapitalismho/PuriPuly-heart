import copy
import io
from zipfile import ZipFile

import pytest

from scripts import vr_caption_qualification as qualification
from scripts import vr_caption_trial as trial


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
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as contents:
        contents.writestr("puri_scroll/__init__.py", b"source")
        contents.writestr("flutter/puri_scroll/pubspec.yaml", b"source")
        contents.writestr("flutter/puri_scroll/lib/reading_text.dart", b"source control")
    wheel = artifact("wheel.whl", buffer.getvalue())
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
    annotated = artifact("proof/annotated.png", b"annotated capture")
    expired = artifact("proof/expired.png", b"empty panel after expiry")
    desktop = dict(
        identity,
        artifacts=[annotated],
        cases={
            case: {"status": "observed", "capture_paths": [annotated["path"]]}
            for case in qualification.DESKTOP_CASES
        },
    )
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
    app["artifacts"][0] = artifact("proof/timeline.json", timeline)
    q["application"] = artifact("proof/application.json", app)
    q["desktop"] = artifact("proof/desktop.json", desktop)
    seal = save()
    if fault is None:
        assert admit() == seal["sha256"]
    else:
        with pytest.raises(ValueError):
            admit()
