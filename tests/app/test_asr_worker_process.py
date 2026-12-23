from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

import puripuly_heart.app.adapters.asr_worker_process as asr_worker_process_module
from puripuly_heart.app.adapters.asr_worker_process import (
    DefaultASRWorkerProcessFactory,
)
from puripuly_heart.app.ports.asr_worker import (
    ASRWorkerClosedError,
    ASRWorkerRequestError,
)
from puripuly_heart.core.diagnostics import DIAGNOSTIC_RECORD_ATTRIBUTE
from puripuly_heart.core.local_asr.local_stt_assets import LOCAL_QWEN_GPU_MODEL_ID
from puripuly_heart.core.runtime.gpu_asr import (
    GpuASRDecodeDropped,
    GpuASRRuntimeState,
    SharedGpuASRRuntime,
)
from puripuly_heart.providers.stt.local_gpu import LocalGpuSTTBackend

FAKE_WORKER = Path(__file__).parents[1] / "fixtures" / "fake_asr_worker.py"


def _factory(**overrides: object) -> DefaultASRWorkerProcessFactory:
    values = {
        "executable_path": FAKE_WORKER,
        "command_prefix": (sys.executable,),
        "startup_timeout_s": 1.0,
        "request_timeout_s": 1.0,
        "heartbeat_interval_ms": 100,
        "heartbeat_timeout_s": 0.5,
        "cooperative_shutdown_s": 0.2,
        "terminate_grace_s": 0.5,
        **overrides,
    }
    return DefaultASRWorkerProcessFactory(**values)


async def test_authenticated_local_process_discovers_and_shuts_down() -> None:
    client = await asyncio.wait_for(_factory().start(mode="discovery"), timeout=2.0)
    temporary_root = client.temporary_directory_path

    event = await asyncio.wait_for(client.next_event(), timeout=1.0)
    devices = await asyncio.wait_for(client.discover(), timeout=1.0)

    assert event.name == "startup"
    assert len(devices) == 1
    assert devices[0].device_id == "vulkan:0"
    assert client.pid is not None
    assert temporary_root.is_dir()

    await asyncio.wait_for(client.close(), timeout=2.0)
    assert client.is_closed
    assert not temporary_root.exists()


async def test_cuda_search_path_is_private_to_the_selected_worker(tmp_path, monkeypatch):
    directory = tmp_path / "cuda"
    directory.mkdir()
    launches = []
    spawn = asyncio.create_subprocess_exec

    async def record(*args, **kwargs):
        launches.append(kwargs["env"])
        return await spawn(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record)
    monkeypatch.setenv("PURIPULY_ASR_CUDA_DIR", "foreign-runtime")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.setenv("GGML_BACKEND_PATH", "foreign-backend")
    monkeypatch.setenv("TRANSCRIBE_BACKENDS", "cuda")
    original_path = os.environ["PATH"]
    factory = _factory()
    for mode, cuda_dir in (("discovery", None), ("persistent", directory), ("persistent", None)):
        client = await factory.start(mode=mode, cuda_dir=cuda_dir)
        await client.close()

    discovery, cuda, fallback = launches
    for env in launches:
        assert not {"CUDA_VISIBLE_DEVICES", "GGML_BACKEND_PATH", "TRANSCRIBE_BACKENDS"} & env.keys()
    assert "PURIPULY_ASR_CUDA_DIR" not in discovery
    assert "PURIPULY_ASR_CUDA_DIR" not in fallback
    assert cuda["PURIPULY_ASR_CUDA_DIR"] == str(directory.resolve())
    assert cuda["PATH"] == str(directory.resolve()) + os.pathsep + fallback["PATH"]
    assert os.environ["PURIPULY_ASR_CUDA_DIR"] == "foreign-runtime"
    assert os.environ["PATH"] == original_path


async def test_cancel_response_preserves_decode_only_failure_fields(
    tmp_path: Path,
) -> None:
    client = await _factory().start(mode="persistent")
    await client.next_event()
    await client.activate(model_path=tmp_path / "model.gguf", device_id="vulkan:0")
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"fake")

    transcribe = asyncio.create_task(
        client.transcribe(
            request_id="decode-1",
            channel="peer",
            audio_path=audio_path,
        )
    )
    started = await client.next_event()
    assert started.name == "transcribe_started"
    assert started.fields["audio_seconds"] == 1.0
    await client.cancel("decode-1")

    with pytest.raises(ASRWorkerRequestError) as error:
        await transcribe
    assert error.value.code == "cancelled"
    assert error.value.attempt_started is True
    assert error.value.fields == {
        "audio_seconds": 1.0,
        "decode_seconds": 0.25,
        "rtf": 0.25,
    }
    await client.close()


async def test_prestart_invalid_audio_has_no_started_event_or_timing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_ASR_WORKER_PRESTART_AUDIO_INVALID", "1")
    client = await _factory().start(mode="persistent")
    await client.next_event()
    await client.activate(model_path=tmp_path / "model.gguf", device_id="vulkan:0")
    audio_path = tmp_path / "invalid.wav"
    audio_path.write_bytes(b"invalid")

    with pytest.raises(ASRWorkerRequestError) as error:
        await client.transcribe(
            request_id="invalid-audio",
            channel="self",
            audio_path=audio_path,
        )

    assert error.value.code == "audio_invalid"
    assert error.value.attempt_started is False
    assert error.value.fields == {"channel": "self", "backend": "Vulkan"}
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(client.next_event(), timeout=0.05)
    await client.close()


async def test_started_decode_failure_has_event_and_finite_exact_timing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_ASR_WORKER_STARTED_FAILURE", "1")
    client = await _factory().start(mode="persistent")
    await client.next_event()
    await client.activate(model_path=tmp_path / "model.gguf", device_id="vulkan:0")
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"fixture")

    transcribe = asyncio.create_task(
        client.transcribe(
            request_id="decode-failure",
            channel="peer",
            audio_path=audio_path,
        )
    )
    started = await client.next_event()
    with pytest.raises(ASRWorkerRequestError) as error:
        await transcribe

    assert started.name == "transcribe_started"
    assert started.request_id == "decode-failure"
    assert started.fields["audio_seconds"] == 1.0
    assert error.value.attempt_started is True
    assert error.value.fields["audio_seconds"] == 1.0
    assert error.value.fields["decode_seconds"] == 0.25
    assert error.value.fields["rtf"] == (
        error.value.fields["decode_seconds"] / error.value.fields["audio_seconds"]
    )
    await client.close()


async def test_started_decode_failure_does_not_log_worker_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("FAKE_ASR_WORKER_STARTED_FAILURE", "1")
    monkeypatch.setenv("FAKE_ASR_WORKER_STDERR_ON_FAILURE", "1")
    client = await _factory().start(mode="persistent")
    try:
        await client.next_event()
        await client.activate(model_path=tmp_path / "model.gguf", device_id="vulkan:0")
        audio_path = tmp_path / "audio.wav"
        audio_path.write_bytes(b"fixture")

        with caplog.at_level(logging.ERROR, logger=asr_worker_process_module.logger.name):
            with pytest.raises(ASRWorkerRequestError) as error:
                await client.transcribe(
                    request_id="stderr-decode-failure",
                    channel="peer",
                    audio_path=audio_path,
                )

        assert error.value.code == "decode_failure"
        assert "stderr-decode-failure" not in caplog.text
        assert "invalid token state" not in caplog.text
    finally:
        await client.close()


async def test_started_decode_success_has_event_and_finite_exact_timing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_ASR_WORKER_STARTED_SUCCESS", "1")
    client = await _factory().start(mode="persistent")
    await client.next_event()
    await client.activate(model_path=tmp_path / "model.gguf", device_id="vulkan:0")
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"fixture")

    transcribe = asyncio.create_task(
        client.transcribe(
            request_id="decode-success",
            channel="self",
            audio_path=audio_path,
        )
    )
    started = await client.next_event()
    result = await transcribe

    assert started.name == "transcribe_started"
    assert started.request_id == "decode-success"
    assert started.fields["audio_seconds"] == 1.0
    assert result.audio_seconds == 1.0
    assert result.decode_seconds == 0.2
    assert result.rtf == result.decode_seconds / result.audio_seconds
    await client.close()


async def test_transcribe_sends_optional_language_hint_in_contract_v2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_ASR_WORKER_STARTED_SUCCESS", "1")
    client = await _factory().start(mode="persistent")
    await client.next_event()
    await client.activate(model_path=tmp_path / "model.gguf", device_id="vulkan:0")
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"fixture")

    transcribe = asyncio.create_task(
        client.transcribe(
            request_id="hinted-decode",
            channel="peer",
            audio_path=audio_path,
            language_hint="ja",
        )
    )
    await client.next_event()
    result = await transcribe

    assert result.text == "ja"
    await client.close()


async def test_close_forces_process_termination_after_cooperative_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_ASR_WORKER_IGNORE_SHUTDOWN", "1")
    client = await _factory(cooperative_shutdown_s=0.05).start(mode="persistent")
    await client.next_event()

    await asyncio.wait_for(client.close(), timeout=2.0)

    assert client.returncode is not None


async def test_gpu_recognizes_again_after_a_decode_that_never_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_ASR_WORKER_IGNORE_SHUTDOWN", "1")
    runtime = SharedGpuASRRuntime(process_factory=_factory(decode_timeout_s=0.3))
    loop = asyncio.get_running_loop()
    speech = np.zeros(1600, dtype=np.float32)
    try:
        await runtime.activate_channel(
            "self",
            owner=object(),
            model_path=tmp_path / "model.gguf",
            model_id=LOCAL_QWEN_GPU_MODEL_ID,
            device_id="vulkan:0",
        )
        stuck_pid = runtime.worker_pid
        stuck = asyncio.create_task(runtime.submit("self", speech, speech_end_at=loop.time()))
        await asyncio.sleep(0.1)
        monkeypatch.setenv("FAKE_ASR_WORKER_STARTED_SUCCESS", "1")
        with pytest.raises(GpuASRDecodeDropped, match="decode_timeout"):
            await asyncio.wait_for(stuck, timeout=2)

        result = await asyncio.wait_for(
            runtime.submit("self", speech, speech_end_at=loop.time()), timeout=5
        )

        assert result.text == "fixture"
        assert runtime.worker_pid != stuck_pid
        assert runtime.state == GpuASRRuntimeState.READY
    finally:
        await asyncio.wait_for(runtime.close(), timeout=5)


async def test_closing_a_worker_stuck_in_a_decode_ends_at_the_decode_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_ASR_WORKER_IGNORE_SHUTDOWN", "1")
    client = await _factory(decode_timeout_s=0.8, cooperative_shutdown_s=0.05).start(
        mode="persistent"
    )
    await client.next_event()
    decode = asyncio.create_task(
        client.transcribe(request_id="stuck", channel="self", audio_path=tmp_path / "audio.wav")
    )
    assert (await client.next_event()).name == "transcribe_started"

    closing = asyncio.create_task(client.close())
    await asyncio.sleep(0.3)
    assert not closing.done()
    await asyncio.wait_for(closing, timeout=2)

    with pytest.raises(ASRWorkerClosedError):
        await decode
    assert client.returncode is not None
    assert client.is_closed


@pytest.mark.parametrize("during_close", [False, True])
async def test_connection_reset_is_expected_only_during_owned_worker_close(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    during_close: bool,
) -> None:
    client = await _factory().start(mode="persistent")
    await client.next_event()
    terminate = asr_worker_process_module._terminate_process

    async def reset_transport_before_termination(process, **kwargs):
        client.reader.set_exception(ConnectionResetError("injected transport reset"))
        await asyncio.sleep(0)
        await terminate(process, **kwargs)

    try:
        with caplog.at_level(logging.ERROR, logger=asr_worker_process_module.logger.name):
            if during_close:
                monkeypatch.setattr(
                    asr_worker_process_module,
                    "_terminate_process",
                    reset_transport_before_termination,
                )
                await asyncio.wait_for(client.force_close(), timeout=2)
                assert client.lifecycle_receipt()["primary_code"] is None
            else:
                client.reader.set_exception(ConnectionResetError("injected transport reset"))
                with pytest.raises(ASRWorkerClosedError) as caught:
                    await asyncio.wait_for(client.next_event(), timeout=1)
                assert caught.value.code == "frame_reader_failed"
                assert client.lifecycle_receipt()["primary_code"] == "frame_reader_failed"
            codes = {
                getattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE)[0].code
                for record in caplog.records
                if hasattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE)
            }
            assert ("frame_reader_failed" in codes) is not during_close
    finally:
        monkeypatch.setattr(asr_worker_process_module, "_terminate_process", terminate)
        await asyncio.wait_for(client.force_close(), timeout=2)
    assert client.returncode is not None
    assert client.lifecycle_receipt()["close_complete"] is True


async def test_disable_during_worker_authentication_cleans_started_process_without_readiness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_ASR_WORKER_SKIP_AUTH", "1")
    monkeypatch.setattr(asr_worker_process_module.tempfile, "tempdir", str(tmp_path))
    spawned = asyncio.Event()
    processes = []
    authenticate = DefaultASRWorkerProcessFactory._accept_authenticated_connection

    async def observe_spawn(factory, queue, *, process, **kwargs):
        processes.append(process)
        spawned.set()
        return await authenticate(factory, queue, process=process, **kwargs)

    monkeypatch.setattr(
        DefaultASRWorkerProcessFactory, "_accept_authenticated_connection", observe_spawn
    )
    runtime = SharedGpuASRRuntime(
        process_factory=_factory(startup_timeout_s=60),
    )
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="self",
        model_path=tmp_path / "qwen3-asr-1.7b.gguf",
        model_id=LOCAL_QWEN_GPU_MODEL_ID,
        device_id="vulkan:0",
    )
    preparing = asyncio.create_task(backend.prepare())
    try:
        await asyncio.wait_for(spawned.wait(), timeout=3)
        assert processes[0].returncode is None
        assert runtime.startup_cleanup_snapshot["pending_startups"] == 1

        await asyncio.wait_for(backend.close(), timeout=3)
        with pytest.raises(asyncio.CancelledError):
            await preparing
        assert processes[0].returncode is not None
        assert runtime.startup_cleanup_snapshot["pending_startups"] == 0
        assert runtime.startup_cleanup_snapshot["close_complete"] is True
        assert runtime.state == GpuASRRuntimeState.STOPPED
        assert runtime.worker_pid is None
        assert runtime.active_channels == frozenset()
        assert tuple(tmp_path.iterdir()) == ()
    finally:
        await backend.close()
        await runtime.close()
        await asyncio.gather(preparing, return_exceptions=True)


@pytest.mark.parametrize("stuck", [False, True])
async def test_disabling_gpu_during_started_load_drains_before_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stuck: bool,
) -> None:
    gate = tmp_path / "release-load"
    monkeypatch.setenv("FAKE_ASR_WORKER_BLOCK_ACTIVATION", str(gate))
    clients = []
    start = DefaultASRWorkerProcessFactory.start

    async def record_start(factory, **kwargs):
        client = await start(factory, **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(DefaultASRWorkerProcessFactory, "start", record_start)
    loading = asyncio.Event()
    diagnostics = []

    def observe(diagnostic):
        diagnostics.append(diagnostic)
        if diagnostic.kind == "worker_lifecycle" and diagnostic.fields.get("phase") == "loading":
            loading.set()

    runtime = SharedGpuASRRuntime(
        process_factory=_factory(
            cooperative_shutdown_s=0.25 if stuck else 60, request_timeout_s=60
        ),
        diagnostic_sink=observe,
        force_close_seconds=5,
    )
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="self",
        model_path=tmp_path / "qwen3-asr-1.7b.gguf",
        model_id=LOCAL_QWEN_GPU_MODEL_ID,
        device_id="vulkan:0",
    )
    preparing = asyncio.create_task(backend.prepare())
    try:
        await asyncio.wait_for(loading.wait(), timeout=3)
        assert runtime.state == GpuASRRuntimeState.STARTING
        assert runtime.worker_pid == clients[0].pid
        worker_root = clients[0].temporary_directory_path

        closing = asyncio.create_task(backend.close())
        await asyncio.sleep(0.05)
        assert not closing.done()
        assert clients[0].returncode is None
        if not stuck:
            gate.touch()
        await asyncio.wait_for(closing, timeout=3)
        with pytest.raises(asyncio.CancelledError):
            await preparing
        assert clients[0].returncode is not None
        assert clients[0].is_closed
        receipt = clients[0].lifecycle_receipt()
        assert receipt["close_complete"] is True
        assert receipt["writer_closed"] is True
        assert receipt["server_closed"] is True
        assert receipt["tasks_closed"] is True
        assert receipt["temporary_directory_closed"] is True
        assert not worker_root.exists()
        assert runtime.worker_pid is None
        assert runtime.active_channels == frozenset()
        assert runtime.state == GpuASRRuntimeState.STOPPED
        assert runtime.startup_cleanup_snapshot["close_complete"] is True
        assert not any(event.kind == "activation_ready" for event in diagnostics)

        monkeypatch.delenv("FAKE_ASR_WORKER_BLOCK_ACTIVATION")
        replacement = LocalGpuSTTBackend(
            runtime=runtime,
            channel="self",
            model_path=backend.model_path,
            model_id=LOCAL_QWEN_GPU_MODEL_ID,
            device_id="vulkan:0",
        )
        try:
            await asyncio.wait_for(replacement.prepare(), timeout=3)
            assert len(clients) == 2
            assert runtime.state == GpuASRRuntimeState.READY
            assert runtime.worker_pid == clients[1].pid
        finally:
            await replacement.close()
    finally:
        gate.touch()
        await backend.close()
        await runtime.close()
        await asyncio.gather(preparing, return_exceptions=True)


async def test_invalid_authentication_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_ASR_WORKER_BAD_AUTH", "1")

    with pytest.raises(ASRWorkerClosedError, match="authentication"):
        await _factory(startup_timeout_s=0.25).start(mode="discovery")


async def test_process_exit_before_authentication_fails_without_waiting_for_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_ASR_WORKER_EXIT_BEFORE_AUTH", "1")
    monkeypatch.setattr(asr_worker_process_module.tempfile, "tempdir", str(tmp_path))
    started_at = asyncio.get_running_loop().time()

    with pytest.raises(ASRWorkerClosedError, match="code 23"):
        await _factory(startup_timeout_s=5.0).start(mode="discovery")

    assert asyncio.get_running_loop().time() - started_at < 2.0
    assert tuple(tmp_path.iterdir()) == ()


async def test_failed_termination_keeps_incomplete_client_and_independent_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_ASR_WORKER_IGNORE_SHUTDOWN", "1")
    client = await _factory(cooperative_shutdown_s=0.01).start(mode="persistent")
    await client.next_event()
    terminate = asr_worker_process_module._terminate_process

    async def fail_terminate(*args: object, **kwargs: object) -> None:
        raise OSError(5, "forbidden-termination-path-token")

    monkeypatch.setattr(asr_worker_process_module, "_terminate_process", fail_terminate)
    try:
        with pytest.raises(ASRWorkerClosedError) as caught:
            await asyncio.wait_for(client.close(), timeout=2.0)
        receipt = client.lifecycle_receipt()
        assert caught.value.code == "worker_cleanup_failed"
        assert caught.value.cleanup_complete is False
        assert client.is_closed is False
        assert receipt["close_complete"] is False
        assert receipt["writer_closed"] is True
        assert receipt["server_closed"] is True
        assert receipt["tasks_closed"] is True
        assert caught.value.cleanup_failures[0]["errno"] == 5
        assert "forbidden-termination-path-token" not in repr(receipt)
    finally:
        monkeypatch.setattr(asr_worker_process_module, "_terminate_process", terminate)
        await asyncio.wait_for(client.force_close(), timeout=2.0)
    assert client.is_closed
    assert client.returncode is not None


async def test_startup_cause_survives_failed_cleanup_and_factory_retries_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_ASR_WORKER_SKIP_AUTH", "1")
    factory = _factory(startup_timeout_s=0.1)
    terminate = asr_worker_process_module._terminate_process

    async def fail_terminate(*args: object, **kwargs: object) -> None:
        raise PermissionError(5, "forbidden-startup-cleanup-body")

    monkeypatch.setattr(asr_worker_process_module, "_terminate_process", fail_terminate)
    try:
        with pytest.raises(ASRWorkerClosedError) as caught:
            await factory.start(mode="discovery")
        assert caught.value.code == "authentication_timeout"
        assert caught.value.cleanup_complete is False
        assert caught.value.cleanup_failures[0]["cleanup_stage"] == "process_terminate"
        assert caught.value.cleanup_failures[0]["errno"] == 5
        assert factory.startup_cleanup_snapshot()["pending_startups"] == 1
        with pytest.raises(ASRWorkerClosedError):
            await factory.close_pending_startups()
        assert factory.startup_cleanup_snapshot()["close_complete"] is False
        with pytest.raises(ASRWorkerClosedError) as rejected:
            await factory.start(mode="discovery")
        assert rejected.value.code == "startup_cleanup_failed"
        assert factory.startup_cleanup_snapshot()["pending_startups"] == 1
        assert "forbidden-startup-cleanup-body" not in repr(factory.startup_cleanup_snapshot())
    finally:
        monkeypatch.setattr(asr_worker_process_module, "_terminate_process", terminate)
        await asyncio.wait_for(factory.close_pending_startups(), timeout=2.0)
    await factory.close_pending_startups()
    assert factory.startup_cleanup_snapshot()["close_complete"] is True


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file-sharing cleanup contract")
@pytest.mark.skipif(os.getenv("INTEGRATION") != "1", reason="requires real owned child")
async def test_real_worker_activation_failure_retains_locked_audio_directory_until_close(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import ctypes
    from ctypes import wintypes
    from uuid import uuid4

    import psutil

    import puripuly_heart.core.runtime.gpu_asr as gpu_asr_module
    from puripuly_heart.core.diagnostics import DIAGNOSTIC_RECORD_ATTRIBUTE
    from puripuly_heart.core.runtime.gpu_asr import (
        GpuASRManualRetryRequired,
        GpuASRRuntimeState,
        SharedGpuASRRuntime,
    )

    for name in tuple(os.environ):
        if any(
            part in name.upper() for part in ("API_KEY", "AUTH_TOKEN", "ACCESS_TOKEN", "CREDENTIAL")
        ):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FAKE_ASR_WORKER_ACTIVATION_FAILURE", "1")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create_file.restype = wintypes.HANDLE
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL
    original_directory = gpu_asr_module.tempfile.TemporaryDirectory
    locks: list[object] = []
    owned_paths: list[Path] = []

    def create_owned_directory(*args: object, **kwargs: object) -> object:
        directory = original_directory(*args, **kwargs)
        if kwargs.get("prefix") == "puripuly-gpu-asr-audio-":
            path = Path(directory.name) / "owned-cleanup-lock"
            path.write_bytes(b"")
            handle = create_file(str(path), 0x80000000, 0x1 | 0x2, None, 3, 0x80, None)
            if handle in (None, ctypes.c_void_p(-1).value):
                raise ctypes.WinError(ctypes.get_last_error())
            locks.append(handle)
            owned_paths.append(Path(directory.name))
        return directory

    monkeypatch.setattr(gpu_asr_module.tempfile, "TemporaryDirectory", create_owned_directory)
    original_start = DefaultASRWorkerProcessFactory.start
    children: list[tuple[object, float]] = []

    async def track_start(
        factory: DefaultASRWorkerProcessFactory,
        *,
        mode: str,
        operation_id: str | None = None,
        request_id: str | None = None,
    ) -> object:
        child = await original_start(
            factory,
            mode=mode,
            operation_id=operation_id,
            request_id=request_id,
        )
        children.append((child, psutil.Process(child.pid).create_time()))
        return child

    monkeypatch.setattr(DefaultASRWorkerProcessFactory, "start", track_start)
    factory = _factory()
    runtime = SharedGpuASRRuntime(process_factory=factory)
    operation_id, request_id = uuid4().hex, uuid4().hex
    try:
        with pytest.raises(GpuASRManualRetryRequired) as caught:
            await asyncio.wait_for(
                runtime.activate_channel(
                    "self",
                    owner=object(),
                    model_path=Path("synthetic-unused-model.gguf"),
                    model_id="qwen-gpu",
                    device_id="vulkan:0",
                    operation_id=operation_id,
                    request_id=request_id,
                ),
                timeout=5,
            )
        assert caught.value.code == "out_of_memory"
        assert isinstance(caught.value.__cause__, ASRWorkerRequestError)
        primary = caught.value.failure_diagnostics
        assert primary is not None
        assert primary.operation_id == operation_id and primary.request_id == request_id
        assert len(primary.fields["provider_request_id"]) == 32
        assert primary.fields["provider_request_id"] != request_id
        assert primary.fields["native_classification"] == "out_of_memory"
        assert runtime.state == GpuASRRuntimeState.FAILED
        assert runtime.startup_cleanup_snapshot["pending_temporary_directories"] == 1
        assert owned_paths[0].exists()
        secondary = next(
            getattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE)[0]
            for record in caplog.records
            if hasattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE)
            and getattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE)[0].diagnostic_id
            == runtime.startup_cleanup_snapshot["temporary_cleanup_diagnostic_id"]
        )
        assert secondary.cause_id == primary.diagnostic_id
        assert secondary.fields["exception_class"] == "PermissionError"
        assert secondary.fields["errno"] == 13
        assert str(owned_paths[0]) not in caplog.text
        assert len(children) == 1 and children[0][0].is_closed
        child, create_time = children[0]
        try:
            assert psutil.Process(child.pid).create_time() != create_time
        except psutil.NoSuchProcess:
            pass
        for handle in locks:
            assert close_handle(handle)
        locks.clear()
        await asyncio.wait_for(runtime.close(), timeout=5)
        assert runtime.state == GpuASRRuntimeState.CLOSED
        assert runtime.startup_cleanup_snapshot["pending_temporary_directories"] == 0
        assert not owned_paths[0].exists()
    finally:
        for handle in locks:
            close_handle(handle)
        await asyncio.wait_for(runtime.close(), timeout=5)


async def test_first_real_startup_failure_is_retained_with_explicit_admission_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from uuid import uuid4

    from puripuly_heart.core.runtime.gpu_asr import GpuASRManualRetryRequired, SharedGpuASRRuntime
    from tests.core.test_diagnostic_delivery import finish, logging_service

    monkeypatch.setenv("FAKE_ASR_WORKER_EXIT_BEFORE_AUTH", "1")
    root, sinks, service, _basic = logging_service(tmp_path)
    monkeypatch.setattr(asr_worker_process_module, "logger", root)
    operation_id, request_id = uuid4().hex, uuid4().hex
    runtime = SharedGpuASRRuntime(process_factory=_factory())
    try:
        with pytest.raises(GpuASRManualRetryRequired) as caught:
            await asyncio.wait_for(
                runtime.activate_channel(
                    "self",
                    owner=object(),
                    model_path=tmp_path / "unused-model.gguf",
                    model_id="qwen-gpu",
                    device_id="vulkan:0",
                    operation_id=operation_id,
                    request_id=request_id,
                ),
                timeout=5,
            )
        primary = caught.value.failure_diagnostics
        assert primary is not None
        retained = service.diagnostic_history({"operation_id": operation_id})["records"]
        assert len(retained) == 1
        assert retained[0]["diagnostic_id"] == primary.diagnostic_id
        assert retained[0]["request_id"] == request_id
        assert retained[0]["code"] == primary.code
        assert retained[0]["fields"]["exit_code"] == 23
        assert runtime.startup_cleanup_snapshot["pending_temporary_directories"] == 0
    finally:
        await runtime.close()
        finish(root, sinks, service)


@pytest.mark.parametrize(
    "native",
    [
        {"native_reason": "output_truncated", "native_status": 18},
        {"native_reason": "output_repetition", "native_status": 15},
        {"native_reason": "PRIVATE_NATIVE_BODY", "native_status": True},
        {"native_reason": "input_too_long", "native_status": 2**40},
    ],
)
async def test_native_response_retains_validated_cause_when_logging_fails(
    tmp_path, monkeypatch, native
):
    import json

    from puripuly_heart.core.diagnostics import serialize_diagnostics
    from puripuly_heart.core.stt.diagnostics import recognition_failure_diagnostics

    monkeypatch.setenv("FAKE_ASR_WORKER_STARTED_FAILURE", "1")
    monkeypatch.setenv(
        "FAKE_ASR_WORKER_FAILURE_FIELDS",
        json.dumps({**native, "message": "PRIVATE_NATIVE_BODY", "partial": "PRIVATE_TRANSCRIPT"}),
    )
    client = await _factory().start(mode="persistent")
    request_id = uuid4().hex
    try:
        await client.next_event()

        def fail_log(*args, **kwargs):
            raise OSError(28, "PRIVATE_LOG_PATH")

        monkeypatch.setattr(asr_worker_process_module.logger, "log", fail_log)
        with pytest.raises(ASRWorkerRequestError) as caught:
            await client.transcribe(
                request_id=request_id, channel="self", audio_path=tmp_path / "synthetic.wav"
            )
        primary = caught.value.failure_diagnostics
        diagnostics = recognition_failure_diagnostics(
            caught.value,
            provider="local_fun_asr_nano",
            channel="self",
            operation="decode",
            reason="local_decode_failed",
        )
        assert diagnostics.diagnostic_id == primary.diagnostic_id
        assert diagnostics.request_id == request_id
        assert diagnostics.fields["worker_session_id"] == client.session_id
        assert diagnostics.fields["native_classification"] == "decode_failure"
        if native["native_reason"] != "PRIVATE_NATIVE_BODY":
            assert diagnostics.fields["native_reason"] == native["native_reason"]
        if type(native["native_status"]) is int and native["native_status"] < 2**31:
            assert diagnostics.fields["native_status"] == native["native_status"]
        else:
            assert "native_status" not in diagnostics.fields
        assert "PRIVATE" not in repr(serialize_diagnostics(diagnostics))
        assert "message" not in caught.value.fields and "partial" not in caught.value.fields
    finally:
        await client.close()
