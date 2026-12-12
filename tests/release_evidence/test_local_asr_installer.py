from __future__ import annotations

import hashlib
import http.server
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import tomllib
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from puripuly_heart.config.settings_vnext.schema import VNEXT_SETTINGS_SCHEMA_VERSION
from puripuly_heart.core.local_asr.local_stt_assets import (
    GIGAAM_MODEL_ID,
    REQUIRED_CPU_LOCAL_STT_MODEL_IDS,
    LocalSTTAssetSource,
    load_local_stt_asset_manifest,
    validate_local_stt_install,
)
from puripuly_heart.core.local_asr.local_stt_catalog import inspect_required_cpu_model_installs
from puripuly_heart.core.local_asr.local_stt_runtime_installer import LocalSTTProvisioningLease
from puripuly_heart.release_evidence.local_asr_installer import render_model_data
from puripuly_heart.release_evidence.native_installer_cleanup import (
    LEGACY_SCHEMA,
    NATIVE_SCHEMA,
    generate_include,
)

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Executable Windows Setup behavior")


@pytest.fixture()
def compiler():
    configured = os.environ.get("PURIPULY_HEART_TEST_ISCC")
    candidates = (
        [Path(configured)]
        if configured
        else [
            Path(os.environ.get(name, "C:/Program Files")) / "Inno Setup 7/ISCC.exe"
            for name in ("ProgramFiles", "ProgramFiles(x86)")
        ]
    )
    executable = next((path.resolve() for path in candidates if path.is_file()), None)
    if executable is None:
        pytest.skip("Inno Setup >=7.1 compiler is required; set PURIPULY_HEART_TEST_ISCC")
    version = subprocess.run(
        [str(executable), "--version"], capture_output=True, text=True, check=True
    )
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", version.stdout)
    assert match and tuple(map(int, match.groups())) >= (7, 1, 0), version.stdout
    return executable


def _prepare_model_package(tmp_path, manifests):
    tmp_path.mkdir(parents=True, exist_ok=True)
    include = tmp_path / "models.iss"
    include.write_text(render_model_data(manifests), encoding="utf-8")
    package = tmp_path / "package"
    if manifests is None:
        destination = package / "app/puripuly_heart/data/models"
        destination.mkdir(parents=True, exist_ok=True)
        for model_id in REQUIRED_CPU_LOCAL_STT_MODEL_IDS:
            name = f"{model_id}.manifest.json"
            shutil.copyfile(ROOT / "src/puripuly_heart/data/models" / name, destination / name)
    return include, package


def _compile(tmp_path, compiler, manifests=None, language="english", defines=(), photo=False):
    include, package = _prepare_model_package(tmp_path, manifests)
    data_root = tmp_path / "profile"
    data_root.mkdir(exist_ok=True)
    report = tmp_path / "report.json"
    identity = json.loads(
        (ROOT / "tests/config/public_compatibility_surfaces_snapshot.json").read_text()
    )["installer_identity"]["defines"]
    identity_json = ",".join('"' + name + '":"{#' + name + '}"' for name in identity)
    script = tmp_path / "probe.iss"
    body = r"""
#define MyPackagedAppDir "@PACKAGE@"
#define LocalASRModelsInclude "@MODELS@"
#define InstallerSmokeAppDataRoot "@PROFILE@"
#include "@IDENTITY@"
[Setup]
AppId=Issue317IsolatedAsrProbe
AppName=Issue317 isolated ASR probe
AppVersion=1.0
DefaultDirName={tmp}\unused-probe-app
CreateAppDir=no
Uninstallable=no
CreateUninstallRegKey=no
UsePreviousAppDir=no
UsePreviousGroup=no
UsePreviousTasks=no
UsePreviousLanguage=no
PrivilegesRequired=lowest
DisableWelcomePage=yes
DisableReadyPage=yes
DisableFinishedPage=yes
OutputDir=@OUTPUT@
OutputBaseFilename=probe
[Languages]
Name: "@LANGUAGE@"; MessagesFile: "compiler:Default.isl"
[Tasks]
Name: "redownloadasr"; Description: "Replace known ASR assets"; Flags: unchecked
[CustomMessages]
LocalSttDownloadFailed=ASR provisioning failed
LocalSttDiskSpaceCheckFailed=Storage check failed: %1
LocalSttDiskSpaceFailed=Storage insufficient: %1 %2 %3
[Code]
function ResolveInstallerSmokeAppDataRoot(Param: String): String;
begin
  Result := '@PROFILE@';
end;
function ResolveLocalSttAppDataRoot(): String;
begin
  Result := '@PROFILE@';
end;
#include "@ASR@"
#include "@TELEMETRY@"
function JsonString(Value: String): String;
begin
  StringChangeEx(Value, '\', '\\', True);
  StringChangeEx(Value, '"', '\"', True);
  StringChangeEx(Value, #13, '\r', True);
  StringChangeEx(Value, #10, '\n', True);
  Result := '"' + Value + '"';
end;
function JsonBoolean(Value: Boolean): String;
begin
  if Value then Result := 'true' else Result := 'false';
end;
procedure InitializeWizard();
begin
  DownloadPage := CreateDownloadPage('ASR probe', '', @DownloadLocalSttProgress);
end;
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  OperationError, Document, Model, Files: String;
  ModelIndex, FileIndex: Integer;
  Exists, Enabled, TelemetryReadable: Boolean;
begin
  OperationError := '';
  if ExpandConstant('{param:provision|0}') = '1' then
    OperationError := RunSetupLocalSttProvisioning();
  TelemetryReadable := ProbeExistingTelemetryPreference(Exists, Enabled);
  Document := '{"success":' + JsonBoolean(OperationError = '') +
    ',"telemetry_readable":' + JsonBoolean(TelemetryReadable) +
    ',"telemetry_exists":' + JsonBoolean(Exists) +
    ',"telemetry_enabled":' + JsonBoolean(Enabled) +
    ',"schema_version":{#CanonicalSettingsVersion},"identity":{@IDENTITYJSON@},"models":[';
  for ModelIndex := 0 to AsrModelCount() - 1 do begin
    if ModelIndex > 0 then Document := Document + ',';
    Model := '{"model_id":' + JsonString(AsrModelId(ModelIndex)) +
      ',"install_dirname":' + JsonString(AsrInstallDirname(ModelIndex)) +
      ',"size_bytes":' + IntToStr(AsrModelSize(ModelIndex)) +
      ',"installed_manifest":' + JsonString(AsrInstalledManifest(ModelIndex, 'hf_mirror')) + ',"files":[';
    Files := '';
    for FileIndex := 0 to AsrFileCount(ModelIndex) - 1 do begin
      if FileIndex > 0 then Files := Files + ',';
      Files := Files + '{"path":' + JsonString(AsrFilePath(ModelIndex, FileIndex)) +
        ',"size_bytes":' + IntToStr(AsrFileSize(ModelIndex, FileIndex)) +
        ',"primary":' + JsonString(AsrPrimaryUrl(ModelIndex, FileIndex)) +
        ',"mirror":' + JsonString(AsrMirrorUrl(ModelIndex, FileIndex)) + '}';
    end;
    Document := Document + Model + Files + ']}';
  end;
  Document := Document + ']}';
  if not SaveStringToFile('@REPORT@', Document, False) then RaiseException('Cannot write probe receipt');
  Result := '';
end;
"""
    if photo:
        body = body.replace("CreateAppDir=no", "CreateAppDir=yes")
        body = body.replace(
            r"DefaultDirName={tmp}\unused-probe-app",
            f"DefaultDirName={tmp_path / 'installed'}",
        )
        body = body.replace(
            '#include "@TELEMETRY@"',
            '#include "@TELEMETRY@"\n#include "@PHOTO@"',
        )
        body = body.replace(
            "  TelemetryReadable := ProbeExistingTelemetryPreference",
            "  if OperationError = '' then OperationError := RunSetupPhotoModelProvisioning();\n"
            "  TelemetryReadable := ProbeExistingTelemetryPreference",
        )
        body = body.replace("  Result := '';\nend;", "  Result := OperationError;\nend;")
    replacements = {
        "PACKAGE": package,
        "MODELS": include,
        "PROFILE": data_root,
        "IDENTITY": ROOT / "installer/application-identity.iss",
        "OUTPUT": tmp_path / "output",
        "LANGUAGE": language,
        "ASR": ROOT / "installer/local-asr.iss",
        "TELEMETRY": ROOT / "installer/telemetry-preference.iss",
        "PHOTO": ROOT / "installer/photo-model.iss",
        "IDENTITYJSON": identity_json,
        "REPORT": report,
    }
    for key, value in replacements.items():
        body = body.replace(f"@{key}@", str(value))
    script.write_text(body, encoding="utf-8-sig")
    command = [str(compiler), "--no-ide-signtools", *defines, str(script)]
    compiled = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    return {
        "executable": tmp_path / "output/probe.exe",
        "profile": data_root,
        "report": report,
        "script": script,
        "package": package,
        "command": command,
    }


def _run(probe, *arguments, expected_failure=False):
    probe["report"].unlink(missing_ok=True)
    environment = os.environ.copy()
    temporary = probe["profile"] / "temp"
    temporary.mkdir(exist_ok=True)
    environment.update(TEMP=str(temporary), TMP=str(temporary))
    executed = subprocess.run(
        [
            str(probe["executable"]),
            "/VERYSILENT",
            "/SUPPRESSMSGBOXES",
            "/NORESTART",
            f'/LOG={probe["profile"] / "setup.log"}',
            *arguments,
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if expected_failure:
        assert executed.returncode != 0, executed.stdout + executed.stderr
    else:
        assert executed.returncode == 0, executed.stdout + executed.stderr
    return json.loads(probe["report"].read_text())


@WINDOWS
def test_compiled_identity_and_current_schema_telemetry_reader(tmp_path, compiler):
    probe = _compile(tmp_path, compiler)
    settings = probe["profile"] / "settings.json"
    for version, enabled, readable in (
        (VNEXT_SETTINGS_SCHEMA_VERSION, False, True),
        (VNEXT_SETTINGS_SCHEMA_VERSION, True, True),
        (VNEXT_SETTINGS_SCHEMA_VERSION + 1, False, False),
    ):
        settings.write_text(
            json.dumps(
                {
                    "settings_version": version,
                    "intent": {"telemetry": {"enabled": enabled}},
                    "state": {},
                }
            )
        )
        result = _run(probe)
        assert result["telemetry_readable"] is readable
        assert result["telemetry_exists"] is True
        if readable:
            assert result["telemetry_enabled"] is enabled
        assert result["schema_version"] == VNEXT_SETTINGS_SCHEMA_VERSION
    expected_identity = json.loads(
        (ROOT / "tests/config/public_compatibility_surfaces_snapshot.json").read_text()
    )["installer_identity"]["defines"]
    assert result["identity"] == expected_identity
    assert [model["model_id"] for model in result["models"]] == list(
        REQUIRED_CPU_LOCAL_STT_MODEL_IDS
    )
    for actual in result["models"]:
        manifest = load_local_stt_asset_manifest(actual["model_id"])
        assert actual["size_bytes"] == sum(asset.size_bytes for asset in manifest.files)
        assert actual["install_dirname"] == manifest.install_dirname
        installed = json.loads(actual["installed_manifest"])
        assert installed["model_id"] == manifest.model_id
        assert installed["engine"] == manifest.engine
        assert installed["selected_source"] == "hf_mirror"
        for observed, asset in zip(actual["files"], manifest.files, strict=True):
            assert observed["path"].replace("\\", "/") == asset.relative_path
            assert observed["size_bytes"] == asset.size_bytes
            assert observed["primary"].startswith("https://huggingface.co/")
            assert observed["mirror"].startswith("https://hf-mirror.com/")
    first = REQUIRED_CPU_LOCAL_STT_MODEL_IDS[0]
    packaged_manifest = probe["package"] / f"app/puripuly_heart/data/models/{first}.manifest.json"
    packaged_manifest.write_bytes(packaged_manifest.read_bytes() + b"\n")
    stale = subprocess.run(probe["command"], capture_output=True, text=True, timeout=60)
    assert stale.returncode != 0


@WINDOWS
def test_compiler_rejects_alternate_app_identity_without_isolated_data_root(tmp_path, compiler):
    identity = "/DMyAppId={{12345678-1234-1234-1234-123456789ABC}"
    with pytest.raises(AssertionError):
        _compile(tmp_path / "unisolated", compiler, defines=(identity,))
    isolated = _compile(
        tmp_path / "isolated",
        compiler,
        defines=(identity, "/DMyAppDataDirName=issue317-isolated-installer"),
    )
    observed = _run(isolated)["identity"]
    assert observed["MyAppId"] == "{{12345678-1234-1234-1234-123456789ABC}"
    assert observed["MyAppDataDirName"] == "issue317-isolated-installer"


@contextmanager
def _sources(directory):
    state = {"primary": "good", "mirror": "good", "requests": []}

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(directory), **kwargs)

        def log_message(self, *_args):
            pass

        def do_GET(self):
            source = self.path.strip("/").split("/", 1)[0]
            state["requests"].append((source, self.path))
            mode = state.get(source, "good")
            if mode == "missing":
                self.send_error(404)
            elif mode in ("corrupt", "wrongsize"):
                path = Path(self.translate_path(self.path))
                payload = path.read_bytes()
                response = b"x" * (len(payload) - (mode == "wrongsize"))
                self.send_response(200)
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)
            else:
                super().do_GET()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _synthetic_manifests(directory, url):
    manifests = []
    for index, model_id in enumerate(REQUIRED_CPU_LOCAL_STT_MODEL_IDS):
        base = load_local_stt_asset_manifest(model_id)
        files = []
        for file_index, asset in enumerate(base.files):
            payload = f"owned-model-{index}-file-{file_index}".encode() * 8
            for source, folder in (("huggingface", "primary"), ("hf_mirror", "mirror")):
                target = directory / folder / model_id / asset.remote_path_for_source(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
            files.append(
                replace(asset, size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
            )
        manifests.append(
            replace(
                base,
                files=tuple(files),
                sources={
                    "huggingface": LocalSTTAssetSource(
                        "huggingface",
                        "a" * 40,
                        download_url_template=f"{url}/primary/{model_id}/{{path}}",
                    ),
                    "hf_mirror": LocalSTTAssetSource(
                        "hf_mirror",
                        "b" * 40,
                        download_url_template=f"{url}/mirror/{model_id}/{{path}}",
                    ),
                },
            )
        )
    return tuple(manifests)


@WINDOWS
def test_real_skip_receipt_satisfies_existing_lifecycle_consumer_without_downloading(
    tmp_path, compiler
):
    consumer = tmp_path / "consume-lifecycle-receipt.ps1"
    consumer.write_text(
        r"""
param([string]$BuilderPath, [string]$LogPath)
$ErrorActionPreference = 'Stop'
$tokens = $null
$parseErrors = $null
$tree = [System.Management.Automation.Language.Parser]::ParseFile(
    $BuilderPath, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count -ne 0) { throw 'Cannot parse lifecycle consumer.' }
$function = $tree.Find({
    param($node)
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
        $node.Name -eq 'Invoke-InstallerLifecycle'
}, $true)
if ($null -eq $function) { throw 'Cannot find lifecycle consumer.' }
$guards = @($function.Body.FindAll({
    param($node)
    if ($node -isnot [System.Management.Automation.Language.IfStatementAst]) {
        return $false
    }
    return $null -ne $node.Clauses[0].Item1.Find({
        param($expression)
        $expression -is [System.Management.Automation.Language.VariableExpressionAst] -and
            $expression.VariablePath.UserPath -eq 'logText'
    }, $true)
}, $true))
if ($guards.Count -ne 1) { throw 'Cannot isolate the lifecycle receipt guard.' }
$logText = Get-Content -LiteralPath $LogPath -Raw
& ([ScriptBlock]::Create($guards[0].Extent.Text))
""",
        encoding="utf-8-sig",
    )

    def consume(log):
        return subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(consumer),
                str(ROOT / "scripts/ci/build-native-release-artifacts.ps1"),
                str(log),
            ],
            capture_output=True,
            text=True,
            encoding="oem",
            timeout=30,
        )

    with _sources(tmp_path / "sources") as (url, state):
        manifests = _synthetic_manifests(tmp_path / "sources", url)
        skipped = _compile(
            tmp_path / "skipped",
            compiler,
            manifests,
            defines=("/DSkipLocalSttProvisioning=1",),
        )
        assert _run(skipped, "/provision=1")["success"] is True
        assert state["requests"] == []
        assert not (skipped["profile"] / "models").exists()
        skipped_log = skipped["profile"] / "setup.log"
        accepted = consume(skipped_log)
        assert accepted.returncode == 0, accepted.stdout + accepted.stderr

        normal = _compile(tmp_path / "normal", compiler, manifests)
        assert _run(normal, "/provision=1")["success"] is True
        assert state["requests"]
        assert inspect_required_cpu_model_installs(
            normal["profile"] / "models",
            manifests={manifest.model_id: manifest for manifest in manifests},
        ).cpu_auto_available
        rejected = consume(normal["profile"] / "setup.log")
        assert rejected.returncode != 0

        for outcome in ("failed", "completed successfully"):
            contradicted_log = tmp_path / f"contradicted-{outcome}.log"
            contradicted_log.write_bytes(
                skipped_log.read_bytes() + f"\nLocal STT provisioning {outcome}\n".encode("utf-8")
            )
            contradicted = consume(contradicted_log)
            assert contradicted.returncode != 0


@WINDOWS
@pytest.mark.parametrize("language", ["english", "chinesesimplified"])
def test_real_setup_downloads_pinned_assets_and_preserves_valid_install_on_failure(
    tmp_path, compiler, language
):
    source = tmp_path / "sources"
    with _sources(source) as (url, state):
        manifests = _synthetic_manifests(source, url)
        probe = _compile(tmp_path / "setup", compiler, manifests, language)
        root = probe["profile"] / "models"
        if language == "chinesesimplified":
            old_id = "gigaam-v3-e2e-ctc-q8-0-transcribe-cpu"
            retired = root / old_id
            retired.mkdir(parents=True)
            (retired / "installed-manifest.json").write_text(
                json.dumps(
                    {
                        "manifest_version": 1,
                        "model_id": old_id,
                        "engine": "transcribe.cpp-cpu",
                        "install_dirname": old_id,
                        "selected_source": "huggingface",
                        "selected_revision": "59717de63d50dd9dd93b3249da6ad3f2f1c4ad6b",
                    }
                ),
                encoding="utf-8",
            )
            (retired / "gigaam-v3-e2e-ctc-Q8_0.gguf").write_bytes(b"installed v3 model")
            state["primary"] = state["mirror"] = "corrupt"
            assert _run(probe, "/provision=1")["success"] is False
            assert not (root / GIGAAM_MODEL_ID).exists()
            assert not list(root.glob("*.staging-*"))
            state["requests"].clear()
            state["mirror"] = "good"
        state["primary"] = "corrupt" if language == "english" else "missing"
        first = _run(probe, "/provision=1")
        assert first["success"] is True
        by_id = {manifest.model_id: manifest for manifest in manifests}
        ready = inspect_required_cpu_model_installs(root, manifests=by_id)
        assert ready.cpu_auto_available
        originals = {}
        for manifest in manifests:
            model = root / manifest.install_dirname
            assert (
                validate_local_stt_install(model, manifest=manifest).selected_source == "hf_mirror"
            )
            for path in model.rglob("*"):
                if path.is_file():
                    originals[path] = path.read_bytes()
        if language == "chinesesimplified":
            assert {source for source, _ in state["requests"]} == {"mirror"}
        else:
            assert {source for source, _ in state["requests"]} == {"primary", "mirror"}
        before_reuse = len(state["requests"])
        assert _run(probe, "/provision=1")["success"] is True
        assert len(state["requests"]) == before_reuse
        state["primary"] = state["mirror"] = "wrongsize"
        rejected = _run(probe, "/provision=1", "/TASKS=redownloadasr")
        assert rejected["success"] is False
        assert all(path.read_bytes() == payload for path, payload in originals.items())
        assert inspect_required_cpu_model_installs(root, manifests=by_id).cpu_auto_available
        assert not list(root.glob("*.backup"))
        assert not list(root.glob("*.staging-*"))
        state["primary"] = state["mirror"] = "corrupt"
        assert _run(probe, "/provision=1", "/TASKS=redownloadasr")["success"] is False
        assert all(path.read_bytes() == payload for path, payload in originals.items())
        before_reuse = len(state["requests"])
        assert _run(probe, "/provision=1")["success"] is True
        assert len(state["requests"]) == before_reuse
        gigaam = by_id[GIGAAM_MODEL_ID]
        asset = root / gigaam.install_dirname / gigaam.files[0].relative_path
        asset.write_bytes(b"x" * gigaam.files[0].size_bytes)
        state["primary"] = state["mirror"] = "good"
        assert _run(probe, "/provision=1", "/TASKS=redownloadasr")["success"] is True
        assert asset.read_bytes() == originals[asset]
        assert inspect_required_cpu_model_installs(root, manifests=by_id).cpu_auto_available
        assert not list(root.glob("*.backup"))
        assert not list(root.glob("*.staging-*"))


@WINDOWS
def test_real_setup_shares_python_provisioning_lease_and_recovers_after_release(tmp_path, compiler):
    with _sources(tmp_path / "sources") as (url, state):
        manifests = _synthetic_manifests(tmp_path / "sources", url)
        probe = _compile(tmp_path / "setup", compiler, manifests)
        root = probe["profile"] / "models"
        lease = LocalSTTProvisioningLease.acquire(model_root=root, wait=False)
        assert lease is not None
        try:
            blocked = _run(probe, "/provision=1")
            assert blocked["success"] is False
            assert state["requests"] == []
            assert all(
                not (root / model_id).exists() for model_id in REQUIRED_CPU_LOCAL_STT_MODEL_IDS
            )
        finally:
            lease.close()
        assert _run(probe, "/provision=1")["success"] is True
        assert inspect_required_cpu_model_installs(
            root, manifests={m.model_id: m for m in manifests}
        ).cpu_auto_available


@WINDOWS
def test_real_setup_replacement_preserves_unknown_files_inside_known_model_directory(
    tmp_path, compiler
):
    with _sources(tmp_path / "sources") as (url, state):
        manifests = _synthetic_manifests(tmp_path / "sources", url)
        probe = _compile(tmp_path / "setup", compiler, manifests)
        assert _run(probe, "/provision=1")["success"] is True
        model_dir = probe["profile"] / "models" / REQUIRED_CPU_LOCAL_STT_MODEL_IDS[0]
        sentinel = model_dir / "user-file"
        sentinel.write_bytes(b"unknown-neighbor")
        before = {path: path.read_bytes() for path in model_dir.rglob("*") if path.is_file()}
        replaced = _run(probe, "/provision=1", "/TASKS=redownloadasr")
        assert replaced["success"] is False
        assert all(path.read_bytes() == data for path, data in before.items())
        assert sentinel.read_bytes() == b"unknown-neighbor"


@WINDOWS
@pytest.mark.parametrize("bad_receipt", [None, b"{incomplete"], ids=["missing", "damaged"])
def test_real_setup_repairs_gigaam_only_with_an_identity_proof(tmp_path, compiler, bad_receipt):
    with _sources(tmp_path / "sources") as (url, _):
        manifests = _synthetic_manifests(tmp_path / "sources", url)
        manifest = next(m for m in manifests if m.model_id == GIGAAM_MODEL_ID)
        probe = _compile(tmp_path / "setup", compiler, manifests)
        assert _run(probe, "/provision=1")["success"] is True
        root = probe["profile"] / "models"
        model = root / manifest.install_dirname
        receipt = model / manifest.installed_manifest_filename
        weight = model / manifest.files[0].relative_path
        pinned = weight.read_bytes()
        if bad_receipt is None:
            receipt.unlink()
        else:
            receipt.write_bytes(bad_receipt)

        damaged = b"x" * len(pinned)
        weight.write_bytes(damaged)
        assert _run(probe, "/provision=1")["success"] is False
        assert weight.read_bytes() == damaged
        if bad_receipt is None:
            assert not receipt.exists()
        else:
            assert receipt.read_bytes() == bad_receipt
        assert not list(root.glob("*.backup"))
        assert not list(root.glob("*.staging-*"))

        weight.write_bytes(pinned)
        assert _run(probe, "/provision=1")["success"] is True
        assert weight.read_bytes() == pinned
        assert validate_local_stt_install(model, manifest=manifest).selected_source == "huggingface"
        assert not list(root.glob("*.backup"))
        assert not list(root.glob("*.staging-*"))


@WINDOWS
@pytest.mark.parametrize("intrusion", ["file", "junction", "hardlink"])
def test_real_setup_does_not_rename_a_foreign_backup(tmp_path, compiler, intrusion):
    with _sources(tmp_path / "sources") as (url, _):
        manifests = _synthetic_manifests(tmp_path / "sources", url)
        manifest = next(m for m in manifests if m.model_id == GIGAAM_MODEL_ID)
        probe = _compile(tmp_path / "setup", compiler, manifests)
        assert _run(probe, "/provision=1")["success"] is True
        root = probe["profile"] / "models"
        model = root / manifest.install_dirname
        backup = model.with_name(model.name + ".backup")
        model.rename(backup)
        backup_id = backup.stat().st_ino
        receipt = backup / manifest.installed_manifest_filename
        receipt_bytes = receipt.read_bytes()
        weight = backup / manifest.files[0].relative_path
        pinned = weight.read_bytes()

        entry = backup / "unrelated"
        sentinel = entry
        if intrusion == "junction":
            outside = tmp_path / "outside"
            outside.mkdir()
            subprocess.run(
                ["cmd.exe", "/d", "/c", "mklink", "/J", str(entry), str(outside)],
                capture_output=True,
                check=True,
            )
            sentinel = outside / "sentinel"
        elif intrusion == "hardlink":
            entry = weight
            sentinel = tmp_path / "outside.gguf"
            entry.rename(sentinel)
            os.link(sentinel, entry)
        if intrusion != "hardlink":
            sentinel.write_bytes(b"unknown-neighbor")

        assert _run(probe, "/provision=1")["success"] is False
        assert not model.exists()
        assert backup.stat().st_ino == backup_id
        assert receipt.read_bytes() == receipt_bytes
        assert weight.read_bytes() == pinned
        assert not list(root.glob("*.staging-*"))
        if intrusion == "junction":
            assert entry.is_junction()
            assert sentinel.read_bytes() == b"unknown-neighbor"
            entry.rmdir()
        else:
            if intrusion == "hardlink":
                assert entry.samefile(sentinel)
                assert sentinel.read_bytes() == pinned
            else:
                assert sentinel.read_bytes() == b"unknown-neighbor"
            entry.unlink()
            if intrusion == "hardlink":
                weight.write_bytes(pinned)

        assert _run(probe, "/provision=1")["success"] is True
        assert validate_local_stt_install(model, manifest=manifest).selected_source == "huggingface"
        assert (model / manifest.files[0].relative_path).read_bytes() == pinned
        assert not backup.exists()
        assert not list(root.glob("*.staging-*"))


@WINDOWS
def test_real_setup_preserves_a_conflicting_receipt(tmp_path, compiler):
    with _sources(tmp_path / "sources") as (url, _):
        manifests = _synthetic_manifests(tmp_path / "sources", url)
        manifest = next(m for m in manifests if m.model_id == GIGAAM_MODEL_ID)
        probe = _compile(tmp_path / "setup", compiler, manifests)
        assert _run(probe, "/provision=1")["success"] is True
        model = probe["profile"] / "models" / manifest.install_dirname
        backup = model.with_name(model.name + ".backup")
        for location in ("install", "backup"):
            target = model.rename(backup) if location == "backup" else model
            target_id = target.stat().st_ino
            receipt = target / manifest.installed_manifest_filename
            identity = json.loads(receipt.read_bytes())
            weight = target / manifest.files[0].relative_path
            pinned = weight.read_bytes()

            for key in ("model_id", "engine", "install_dirname"):
                foreign = json.dumps(identity | {key: "foreign-identity"}).encode("utf-8")
                receipt.write_bytes(foreign)
                assert _run(probe, "/provision=1")["success"] is False, (location, key)
                assert target.stat().st_ino == target_id
                assert receipt.read_bytes() == foreign
                assert weight.read_bytes() == pinned
                assert not (model if target == backup else backup).exists()

            stale = identity | {"selected_revision": "c" * 40}
            receipt.write_text(json.dumps(stale), encoding="utf-8")
            weight.write_bytes(b"x" * len(pinned))
            assert _run(probe, "/provision=1")["success"] is True, location
            installed = validate_local_stt_install(model, manifest=manifest)
            assert installed.selected_source == "huggingface"
            assert not backup.exists()
            assert not list(model.parent.glob("*.staging-*"))


@WINDOWS
def test_real_setup_preserves_receipt_when_parser_cannot_determine_ownership(tmp_path, compiler):
    with _sources(tmp_path / "sources") as (url, _):
        manifests = _synthetic_manifests(tmp_path / "sources", url)
        manifest = next(m for m in manifests if m.model_id == GIGAAM_MODEL_ID)
        probe = _compile(tmp_path / "setup", compiler, manifests)
        assert _run(probe, "/provision=1")["success"] is True
        model = probe["profile"] / "models" / manifest.install_dirname
        receipt = model / manifest.installed_manifest_filename
        deep = b'{"extra":' + b"[" * 1100 + b"0" + b"]" * 1100 + b"}"
        receipt.write_bytes(deep)
        assert _run(probe, "/provision=1")["success"] is False
        assert receipt.read_bytes() == deep

        receipt.write_bytes(b"{incomplete")
        assert _run(probe, "/provision=1")["success"] is True
        assert validate_local_stt_install(model, manifest=manifest).selected_source == "huggingface"


@WINDOWS
def test_real_setup_retries_after_interrupted_backup_cleanup(tmp_path, compiler):
    def set_acl(path, *arguments):
        subprocess.run(["icacls", str(path), *arguments], capture_output=True, check=True)

    with _sources(tmp_path / "sources") as (url, _):
        manifests = _synthetic_manifests(tmp_path / "sources", url)
        manifest = next(m for m in manifests if m.model_id == GIGAAM_MODEL_ID)
        probe = _compile(tmp_path / "setup", compiler, manifests)
        assert _run(probe, "/provision=1")["success"] is True
        root = probe["profile"] / "models"
        model = root / manifest.install_dirname
        backup = model.with_name(model.name + ".backup")
        receipt_name = manifest.installed_manifest_filename
        weight_path = manifest.files[0].relative_path
        old_id = model.stat().st_ino
        damaged = b"x" * manifest.files[0].size_bytes
        (model / weight_path).write_bytes(damaged)
        (model / weight_path).chmod(0o444)
        try:
            set_acl(model / weight_path, "/deny", "*S-1-1-0:(WA)")
            assert _run(probe, "/provision=1", "/TASKS=redownloadasr")["success"] is False
            installed = validate_local_stt_install(model, manifest=manifest)
            assert installed.selected_source == "huggingface"
            assert not backup.exists()
            (residue,) = root.glob(f"{model.name}.staging-*")
            assert re.fullmatch(r"\.staging-is-[0-9A-Z]{10}", residue.name[len(model.name) :])
            assert residue.stat().st_ino == old_id
            assert (residue / weight_path).is_file()
            assert not (residue / receipt_name).exists()

            outside = tmp_path / "outside"
            outside.mkdir()
            subprocess.run(
                ["cmd.exe", "/d", "/c", "mklink", "/J", str(backup), str(outside)],
                capture_output=True,
                check=True,
            )
            try:
                assert _run(probe, "/provision=1", "/TASKS=redownloadasr")["success"] is False
                assert backup.is_junction()
                assert not list(outside.iterdir())
            finally:
                if backup.is_junction():
                    backup.rmdir()

            backup.mkdir()
            assert _run(probe, "/provision=1", "/TASKS=redownloadasr")["success"] is True
            installed = validate_local_stt_install(model, manifest=manifest)
            assert installed.selected_source == "huggingface"
            assert not backup.exists()
            assert residue.stat().st_ino == old_id
        finally:
            for path in (model, backup, *root.glob(f"{model.name}.staging-*")):
                if not path.exists() or path.stat().st_ino != old_id:
                    continue
                weight = path / weight_path
                if weight.is_file():
                    set_acl(weight, "/remove:d", "*S-1-1-0")
                    weight.chmod(0o666)
        assert (residue / weight_path).read_bytes() == damaged


@WINDOWS
def test_full_setup_compiles_current_model_include_and_emits_canonical_product_metadata(
    tmp_path, compiler
):
    from puripuly_heart.release_evidence.release_identity import verify_pe_product_metadata

    include, package = _prepare_model_package(tmp_path / "inputs", None)
    inventory = []
    helper_binding = "p2p/node_modules/udx-native/prebuilds/win32-x64/udx-native.node"
    helper_payload = ("p2p/node.exe", "p2p/helper.cjs", helper_binding)
    for name in (
        "PuriPulyHeart.exe",
        "puripuly.exe",
        "PuriPulyHeartOverlay.exe",
        "PuriPulyHeartVoiceInput.exe",
        "PuriPulyHeartASRWorker.exe",
        "kanaria_asr_worker/PuriPulyHeartKanariaASRWorker.exe",
        "kanaria_asr_worker/onnxruntime.dll",
        *helper_payload,
    ):
        payload = f"nonexecuted packaging fixture {name}".encode()
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        inventory.append(
            {"path": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        )
    native = package / "native-artifact-manifest.json"
    native.write_text(json.dumps({"schema": NATIVE_SCHEMA, "inventory": inventory}))
    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        json.dumps(
            {
                "schema": LEGACY_SCHEMA,
                "inventory": [
                    {"path": "old.dll", "bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()}
                ],
            }
        )
    )
    cleanup = tmp_path / "native-cleanup.iss"
    generate_include(legacy, native, cleanup)
    output = tmp_path / "full-setup"
    command = [
        str(compiler),
        "--no-ide-signtools",
        f"/DMyPackagedAppDir={package}",
        f"/DNativeCleanupInclude={cleanup}",
        f"/DLocalASRModelsInclude={include}",
        f"/O{output}",
        "/Fcompiled-full-setup",
        str(ROOT / "installer.iss"),
    ]
    binding = package / helper_binding
    payload = binding.read_bytes()
    binding.unlink()
    rejected = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert rejected.returncode != 0
    assert "requires the staged Windows x64 P2P helper" in rejected.stdout + rejected.stderr
    binding.write_bytes(payload)
    compiled = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    compressed = {
        line.partition(": ")[2].removeprefix("\\\\?\\")
        for line in compiled.stdout.splitlines()
        if line.lstrip().startswith("Compressing: ")
    }
    assert {str(package / name) for name in helper_payload} <= compressed
    identity = json.loads(
        (ROOT / "tests/config/public_compatibility_surfaces_snapshot.json").read_text()
    )["installer_identity"]["defines"]
    expected = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    values = verify_pe_product_metadata(
        output / "compiled-full-setup.exe",
        expected_version=expected,
        expected_product=identity["MyAppName"],
    )
    assert values["CompanyName"].strip() == identity["MyAppPublisher"]
    assert not any(tmp_path.rglob("probe.*"))


@WINDOWS
@pytest.mark.parametrize("language", ["english", "chinesesimplified"])
def test_photo_setup_blocks_failed_download_recovers_and_reuses_without_hashing(
    tmp_path, compiler, language
):
    source = tmp_path / "sources"
    payload = b"isolated-photo-model" * 16
    for name in ("primary", "mirror"):
        target = source / name / "model.onnx"
        target.parent.mkdir(parents=True)
        target.write_bytes(payload)
    with _sources(source) as (url, state):
        probe = _compile(
            tmp_path / "setup",
            compiler,
            language=language,
            photo=True,
            defines=(
                f"/DPhotoModelPrimaryUrl={url}/primary/model.onnx",
                f"/DPhotoModelMirrorUrl={url}/mirror/model.onnx",
                f"/DPhotoModelSize={len(payload)}",
            ),
        )
        installed = probe["script"].parent / "installed/assets/photo/mbnv4_text_seg.onnx"
        state["primary"] = state["mirror"] = "wrongsize"
        assert _run(probe, expected_failure=True)["success"] is False
        assert not installed.exists()
        state["requests"].clear()
        state["primary"], state["mirror"] = "missing", "good"
        assert _run(probe)["success"] is True
        assert installed.read_bytes() == payload
        expected_sources = {"mirror"} if language == "chinesesimplified" else {"primary", "mirror"}
        assert {name for name, _ in state["requests"]} == expected_sources
        before = len(state["requests"])
        assert _run(probe)["success"] is True
        assert len(state["requests"]) == before
        installed.write_bytes(payload[:-1])
        assert _run(probe)["success"] is True
        assert installed.read_bytes() == payload
        state["primary"] = state["mirror"] = "wrongsize"
        assert _run(probe, "/TASKS=redownloadasr", expected_failure=True)["success"] is False
        assert installed.read_bytes() == payload
        state["primary"] = state["mirror"] = "corrupt"
        assert _run(probe, "/TASKS=redownloadasr")["success"] is True
        assert installed.read_bytes() == b"x" * len(payload)
        before = len(state["requests"])
        assert _run(probe)["success"] is True
        assert len(state["requests"]) == before


@WINDOWS
def test_photo_setup_reports_transport_failure_and_recovers_via_mirror(tmp_path, compiler):
    sources = tmp_path / "sources"
    model = sources / "mirror" / "model.onnx"
    model.parent.mkdir(parents=True)
    payload = b"isolated-photo-model" * 16
    model.write_bytes(payload)
    with socket.socket() as refused, _sources(sources) as (url, state):
        refused.bind(("127.0.0.1", 0))
        port = refused.getsockname()[1]
        probe = _compile(
            tmp_path / "setup",
            compiler,
            photo=True,
            defines=(
                f"/DPhotoModelPrimaryUrl=http://127.0.0.1:{port}/model.onnx",
                f"/DPhotoModelMirrorUrl={url}/mirror/model.onnx",
                f"/DPhotoModelSize={len(payload)}",
            ),
        )
        installed = probe["script"].parent / "installed/assets/photo/mbnv4_text_seg.onnx"
        state["mirror"] = "missing"
        assert _run(probe, expected_failure=True)["success"] is False
        assert not installed.exists()
        log = (probe["profile"] / "setup.log").read_text(encoding="utf-8-sig")
        marker = "Local STT asset download failed: MobileNetV4 Text Segmentation (ONNX): "
        reasons = [line.split(marker, 1)[1] for line in log.splitlines() if marker in line]
        assert len(reasons) == 2, reasons
        assert reasons[0].startswith("Error sending data: (12029) "), reasons
        assert reasons[1] == "Download failed: 404 Not Found"

        state["mirror"] = "good"
        assert _run(probe)["success"] is True
        assert installed.read_bytes() == payload
