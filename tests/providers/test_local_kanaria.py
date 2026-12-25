from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from puripuly_heart.core.local_asr.local_stt_assets import (
    LocalKanariaLoadError,
    LocalSTTModelMissingError,
)
from puripuly_heart.core.stt.backend import STTSessionProjection
from puripuly_heart.providers.stt.local_kanaria import (
    KANARIA_WORKER_EXECUTABLE,
    KanariaWorkerProcess,
    LocalKanariaInferenceError,
    LocalKanariaJapaneseSTTBackend,
    kanaria_hotword_entries,
)
from puripuly_heart.providers.stt.local_session import LocalOfflineSTTBackend


@pytest.fixture
def worker_script(tmp_path, monkeypatch):
    script = tmp_path / "kanaria-worker.py"
    script.write_text(
        """\
import json
import struct
import sys
import time


def send(payload):
    print(json.dumps(payload), flush=True)


initialize = "愛理"
stdin = sys.stdin.buffer
ready = {"event": "ready", "protocol": 1}
if "--await-hotwords" in sys.argv:
    header = json.loads(stdin.readline())
    entries = header["entries"]
    surfaces = [entry["surface"] for entry in entries]
    if header["type"] != "hotwords" or "id" in header or "致命" in surfaces:
        send({"event": "fatal", "error": f"cannot build hotwords {surfaces}"})
        sys.exit(1)
    initialize = next(
        (entry["surface"] for entry in entries if entry["readings"] == ["あいり"]), "愛理"
    )
    rejected = surfaces.count("☃")
    ready["hotwords"] = {"accepted": len(entries) - rejected, "rejected": rejected}
send(ready)
for line in stdin:
    command = json.loads(line)
    reply = {"id": command["id"], "status": "ok"}
    if command["type"] != "recognize":
        send({"event": "fatal", "error": "unsupported request"})
        sys.exit(1)
    else:
        sh = command["samples"]
        data = struct.unpack(f"<{sh}f", stdin.read(sh * 4))
        if data == (-1.0,):
            reply.update(status="error", error="rejected audio")
        elif data == (-0.5,):
            sys.exit(3)
        elif data == (-0.25,):
            time.sleep(60)
        elif data == (0.125, -0.375) or len(data) == 640:
            hinted = [entry["surface"] for entry in command.get("hotwords", ())]
            reply.update(text=" ".join(hinted) or initialize, recognize_ms=1)
        else:
            reply.update(status="error", error="bad f32 payload")
    send(reply)
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(LocalKanariaJapaneseSTTBackend, "_validate_runtime_assets", lambda _: None)
    popen = subprocess.Popen

    def launch_script(command, **options):
        executable, *arguments = command
        assert Path(executable).name == KANARIA_WORKER_EXECUTABLE
        return popen([sys.executable, str(script), *arguments], **options)

    monkeypatch.setattr(subprocess, "Popen", launch_script)


def _audio(*samples: float) -> np.ndarray:
    return np.array(samples, dtype=np.float32)


def test_kana_only_hotword_surfaces_get_hiragana_readings() -> None:
    assert kanaria_hotword_entries(
        ("アイリ", "あいり", "コーヒー", "ｶﾞｯﾂ", "桜もち", "VRChat")
    ) == [
        {"surface": "アイリ", "readings": ["あいり"]},
        {"surface": "あいり", "readings": ["あいり"]},
        {"surface": "コーヒー", "readings": ["こーひー"]},
        {"surface": "ｶﾞｯﾂ", "readings": ["がっつ"]},
        {"surface": "桜もち", "readings": []},
        {"surface": "VRChat", "readings": []},
    ]


@pytest.mark.asyncio
async def test_worker_loads_hints_before_ready_and_survives_per_request_error(
    tmp_path: Path, worker_script, caplog
) -> None:
    backend = LocalKanariaJapaneseSTTBackend(model_dir=tmp_path, hotwords=("アイリ", "☃"))
    try:
        session = await backend.open_session()
        client = backend._recognizer
        assert isinstance(client, KanariaWorkerProcess)
        assert "Kanaria rejected 1 word recognition hints" in caplog.text
        assert "☃" not in caplog.text
        assert await backend.decode_f32(_audio(0.125, -0.375)) == "アイリ"
        with pytest.raises(LocalKanariaInferenceError) as failure:
            await backend.decode_f32(_audio(-1.0))
        assert "rejected audio" not in str(failure.value)
        assert backend.decode_failure_retryable(failure.value)
        assert await backend.decode_f32(_audio(0.125, -0.375)) == "アイリ"
        assert backend.worker_pid == client.pid
        await session.close()
    finally:
        await backend.close()
    assert client.returncode == 0
    assert not backend.is_loaded


@pytest.mark.asyncio
async def test_worker_without_hints_starts_without_header(tmp_path: Path, worker_script) -> None:
    backend = LocalKanariaJapaneseSTTBackend(model_dir=tmp_path)
    try:
        assert await backend.decode_f32(_audio(0.125, -0.375)) == "愛理"
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_command_words_reach_only_the_command_on_the_shared_worker(
    tmp_path: Path, worker_script
) -> None:
    backend = LocalKanariaJapaneseSTTBackend(model_dir=tmp_path, hotwords=("アイリ",))
    try:
        command = await backend.open_isolated_session(
            projection=STTSessionProjection("scoped", "epoch", command=True)
        )
        command.use_command_terms(("プリセット", "日本語"))
        ordinary = await backend.open_isolated_session(
            projection=STTSessionProjection("scoped", "epoch")
        )
        pid = backend.worker_pid
        assert await command._decode_samples(_audio(0.125, -0.375)) == "プリセット 日本語"
        assert await ordinary._decode_samples(_audio(0.125, -0.375)) == "アイリ"
        assert backend.worker_pid == pid
        await command.close()
        await ordinary.close()
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_worker_startup_fatal_omits_hint_terms(tmp_path: Path, worker_script) -> None:
    backend = LocalKanariaJapaneseSTTBackend(model_dir=tmp_path, hotwords=("致命",))
    try:
        with pytest.raises(LocalKanariaLoadError) as failure:
            await backend.decode_f32(_audio(0.125, -0.375))
    finally:
        await backend.close()
    assert "致命" not in str(failure.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_sample", [-0.5, -0.25], ids=["exit", "timeout"])
async def test_worker_failure_or_timeout_retains_hints_on_restart(
    tmp_path: Path, worker_script, failure_sample: float
) -> None:
    backend = LocalKanariaJapaneseSTTBackend(model_dir=tmp_path, hotwords=("アイリ",))
    try:
        assert await backend.decode_f32(_audio(0.125, -0.375)) == "アイリ"
        client = backend._recognizer
        assert isinstance(client, KanariaWorkerProcess)
        if failure_sample == -0.25:
            backend.active_decode_timeout_s = 0.1
        async with asyncio.timeout(2):
            with pytest.raises(LocalKanariaInferenceError) as failure:
                await backend.decode_f32(_audio(failure_sample))
        assert backend.decode_failure_retryable(failure.value)
        assert not backend.is_loaded
        backend.active_decode_timeout_s = 5
        assert await backend.decode_f32(_audio(0.125, -0.375)) == "アイリ"
        assert backend.worker_pid != client.pid
        assert client.returncode is not None
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_missing_model_uses_existing_install_error(tmp_path: Path) -> None:
    backend = LocalKanariaJapaneseSTTBackend(model_dir=tmp_path / "missing")
    try:
        with pytest.raises(LocalSTTModelMissingError):
            await backend.open_session()
    finally:
        await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("executable_exists", [False, True])
async def test_missing_runtime_names_required_file(tmp_path, monkeypatch, executable_exists):
    monkeypatch.setattr(LocalOfflineSTTBackend, "_validate_runtime_assets", lambda _: None)
    exe = tmp_path / "PuriPulyHeartKanariaASRWorker.exe"
    if executable_exists:
        exe.touch()
    backend = LocalKanariaJapaneseSTTBackend(model_dir=tmp_path, worker_executable=exe)
    try:
        with pytest.raises(
            LocalKanariaLoadError, match="onnxruntime" if executable_exists else exe.stem
        ):
            await backend.open_session()
    finally:
        await backend.close()
