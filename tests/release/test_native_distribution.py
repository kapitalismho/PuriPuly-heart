from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.release.native_distribution import NativeArtifactLayout as Layout
from scripts.release.native_distribution import _required_files, validate_target, verify_fonts
from scripts.release.native_installer_cleanup import read_manifest

ROOT = Path(__file__).resolve().parents[2]
LAYOUT = ROOT / "native/windows_host/artifact-layout.json"
VOICE_INPUT = "puripuly_heart/data/voice_input"


def _validate(root: Path) -> None:
    validate_target(root, LAYOUT, root / "vc-runtime.json", "3.0.0")


def test_release_target_reports_missing_worker_payload_and_voice_binding(tmp_path: Path) -> None:
    actions = tmp_path / "app" / VOICE_INPUT / "actions.json"
    actions.parent.mkdir(parents=True)
    manifest = json.loads((ROOT / "src" / VOICE_INPUT / "actions.json").read_text(encoding="utf-8"))
    manifest["default_bindings"][0]["binding_url"] = "bindings/touch-default.json"
    actions.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(FileNotFoundError) as missing:
        _validate(tmp_path)
    assert "PuriPulyHeartVoiceInput.exe" in str(missing.value)
    assert "touch-default.json" in str(missing.value)
    assert "PuriPulyHeartKanariaASRWorker.exe" in str(missing.value)
    assert repr(str(tmp_path / "PuriPulyHeartTinyASRWorker.exe")) in str(missing.value)
    assert repr(str(tmp_path / "kanaria_asr_worker/onnxruntime.dll")) in str(missing.value)


@pytest.mark.parametrize("name", ["app/leftover.py", "python314.dll", "lib/module.pyd"])
def test_release_target_rejects_python_files(tmp_path: Path, name: str) -> None:
    for path in [*_required_files(tmp_path, Layout.load(LAYOUT)), tmp_path / name]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    actions = tmp_path / "app" / VOICE_INPUT / "actions.json"
    actions.write_text('{"default_bindings": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="contains Python files") as rejected:
        _validate(tmp_path)
    assert name in str(rejected.value)


def test_bundled_fonts_are_the_recorded_ones() -> None:
    assert len(verify_fonts(ROOT / "src/puripuly_heart/data/fonts")) == 5


def test_manifests_of_earlier_releases_stay_readable() -> None:
    row = {"path": "site-packages/old.py", "bytes": 3, "sha256": "a" * 64}
    earlier = {
        "schema": "puripuly-heart/native-artifact-manifest/v1",
        "layout_schema": "puripuly-heart/native-artifact-layout/v3",
        "resources": {"unused": True},
        "inventory": [row],
    }
    assert [file._asdict() for file in read_manifest(earlier)] == [row]


def test_bundled_voice_input_actions_resolve_for_either_selected_hand() -> None:
    actions = ROOT / "src" / VOICE_INPUT / "actions.json"
    manifest = json.loads(actions.read_text(encoding="utf-8"))
    assert {"name": "/actions/voice", "usage": "leftright"} in manifest["action_sets"]
    action_types = {action["name"]: action["type"] for action in manifest["actions"]}
    defaults = {
        entry["controller_type"]: entry["binding_url"] for entry in manifest["default_bindings"]
    }
    binding_url = Path(defaults["oculus_touch"])
    assert not binding_url.anchor and ".." not in binding_url.parts
    binding = json.loads((actions.parent / binding_url).read_text(encoding="utf-8"))
    assert binding["controller_type"] == "oculus_touch"
    assert action_types["/actions/voice/out/haptic"] == "vibration"
    haptics = {
        entry["path"]: entry["output"] for entry in binding["bindings"]["/actions/voice"]["haptics"]
    }
    assert haptics == {
        "/user/hand/left/output/haptic": "/actions/voice/out/haptic",
        "/user/hand/right/output/haptic": "/actions/voice/out/haptic",
    }
    sources = {entry["path"]: entry for entry in binding["bindings"]["/actions/voice"]["sources"]}
    for hand in ("left", "right"):
        for button in ("trigger", "grip"):
            source_binding = sources[f"/user/hand/{hand}/input/{button}"]
            assert source_binding["mode"] == "button"
            action = source_binding["inputs"]["click"]["output"]
            assert action == f"/actions/voice/in/{button}"
            assert action_types[action] == "boolean"
