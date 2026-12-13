from __future__ import annotations

import asyncio
import hashlib
import json
import os
from contextlib import AsyncExitStack
from pathlib import Path
from time import monotonic

from run import observe_engines, tr

from puripuly_heart.app.adapters.asr_worker_process import DefaultASRWorkerProcessFactory
from puripuly_heart.app.services.recognition_probe import load_recognition_probe_audio
from puripuly_heart.config.paths import user_config_dir
from puripuly_heart.core.gpu_devices import supports_cuda
from puripuly_heart.core.local_asr.local_gpu_assets import (
    load_local_gpu_asset_manifest,
    local_gpu_model_path,
)
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_GPU_MODEL_ID,
    LOCAL_QWEN_GPU_MODEL_ID,
)
from puripuly_heart.core.local_asr.local_stt_runtime_installer import LocalSTTProvisioningLease
from puripuly_heart.core.local_translation.assets import (
    GEMMA_INSTALLED_MANIFEST_FILENAME,
    GemmaModelSpec,
    InstalledGemmaManifest,
    default_gemma_install_dir,
    e4b_gemma_spec,
    gemma_26b_spec,
)
from puripuly_heart.core.local_translation.runtime import ManagedGemmaRuntimeOwner
from puripuly_heart.core.local_translation.runtime_profile import LLAMA_CPP_RUNTIME_DIRNAME
from puripuly_heart.core.network_clients import external_client
from puripuly_heart.core.runtime.gpu_asr import GPU_SAMPLE_RATE_HZ, SharedGpuASRRuntime
from puripuly_heart.providers.llm.managed_gemma import HttpxManagedGemmaTransport

_ASR_FAILURES = ("preparation_failed", "launch_failed", "activation_failed")
_LLM_FAILURES = ("cuda_start_failed", "cuda_prefill_failed", "optimized_process_failed")


def _elapsed(start: float) -> float:
    return round((monotonic() - start) * 1000, 1)


def _weight(path: Path, url: str, size: int, sha256: str, download: bool) -> None:
    if not download or path.exists():
        if path.stat().st_size != size:
            raise ValueError
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        percent = -1
        with external_client(timeout=60, follow_redirects=True) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with path.open("xb") as stream:
                    for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                        if stream.tell() + len(chunk) > size:
                            raise ValueError
                        stream.write(chunk)
                        digest.update(chunk)
                        progress = stream.tell() * 100 // size
                        if progress != percent:
                            percent = progress
                            Path("transfer.progress").touch()
                            print(tr("모델 다운로드", "正在下载模型"), f"{percent}%", flush=True)
                    if stream.tell() != size:
                        raise ValueError
    if digest.hexdigest() != sha256:
        raise ValueError


def _weights(model_id: str, spec: GemmaModelSpec, download: bool, report: dict) -> Path:
    report["stage"] = "asr_weights"
    print(tr("음성 인식 모델 준비 및 검증", "正在准备和验证语音识别模型"), flush=True)
    manifest = load_local_gpu_asset_manifest(model_id)
    path = local_gpu_model_path(manifest=manifest)
    (asset,) = manifest.files
    if asset.size_bytes is None:
        raise ValueError
    asr_source = manifest.sources[tr("huggingface", "hf_mirror")]
    url = asr_source.download_url_template.format(
        path=asset.remote_path_for_source(asr_source.name)
    )
    _weight(path, url, asset.size_bytes, asset.sha256, download)

    report["stage"] = "llm_weights"
    print(tr("번역 모델 준비 및 검증", "正在准备和验证翻译模型"), flush=True)
    root = default_gemma_install_dir(spec)
    source = spec.sources[tr("huggingface", "modelscope")]
    template = source.download_url_template or (
        f"https://huggingface.co/{source.repo_id}/resolve/{source.revision}/{{path}}"
    )
    for item in spec.assets:
        url = template.format(path=item.filename)
        _weight(root / item.filename, url, item.size_bytes, item.sha256, download)
    installed = root / GEMMA_INSTALLED_MANIFEST_FILENAME
    if download and not installed.exists():
        with installed.open("x", encoding="utf-8") as stream:
            json.dump(InstalledGemmaManifest.expected(spec).to_dict(), stream)
    return path


def _hold_cuda_leases(stack: AsyncExitStack) -> None:
    for runtime in ("transcribe.cpp-0.6.0", LLAMA_CPP_RUNTIME_DIRNAME):
        lease = LocalSTTProvisioningLease.acquire(
            model_root=user_config_dir() / runtime / "cuda", wait=False
        )
        if lease is None:
            raise RuntimeError
        stack.callback(lease.close)


async def _infer(asr, llm, options, pcm, report) -> None:
    async def recognize(key):
        start = monotonic()
        result = await asr.submit_pcm16("self", pcm, speech_end_at=start, language_hint="ko")
        if not result.text.strip():
            raise ValueError
        report[key] = _elapsed(start)

    async def translate(key, text):
        start = monotonic()
        result = await llm.translate(**options, user_message=text, max_output_tokens=64)
        if not result.text.strip():
            raise ValueError
        report[key] = _elapsed(start)

    report["stage"] = "asr"
    print(tr("음성 인식 테스트", "正在测试语音识别"), flush=True)
    await recognize("asr_ms")
    report["stage"] = "llm"
    print(tr("번역 테스트", "正在测试翻译"), flush=True)
    await translate("llm_ms", "Good morning.")
    report["stage"] = "combined"
    print(tr("음성 인식과 번역 동시 테스트", "正在同时测试语音识别和翻译"), flush=True)
    start = monotonic()
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(recognize("combined_asr_ms"))
        tasks.create_task(translate("combined_llm_ms", "Thank you for your help."))
    report["combined_ms"] = _elapsed(start)


async def run(case: str, phase: str, report: dict) -> None:
    report["stage"] = "inputs"
    model_id, make_spec = {
        "small": (LOCAL_QWEN_GPU_MODEL_ID, e4b_gemma_spec),
        "large": (COHERE_GPU_MODEL_ID, gemma_26b_spec),
    }[case]
    spec = make_spec()
    asr_device = os.environ["BETA_ASR_DEVICE"]
    llm_device = os.environ["BETA_LLM_DEVICE"]
    pcm = load_recognition_probe_audio(GPU_SAMPLE_RATE_HZ)
    options = dict(
        backend="gpu",
        gpu_device=llm_device,
        spec=spec,
        source_language="en",
        target_language="ko",
        system_prompt="Translate English into Korean. Return only the translation.",
    )
    start = monotonic()
    path = await asyncio.to_thread(_weights, model_id, spec, phase == "first", report)
    report["weights_ms"] = _elapsed(start)
    report.update(asr_fallback_reason=None, llm_fallback_reason=None)

    def asr_status(event):
        if event.kind == "cuda_fallback":
            reason = event.fields["failure"]
            if reason in (*_ASR_FAILURES, "ambiguous_device", "unsupported_device_or_driver"):
                report["asr_fallback_reason"] = reason
        elif event.kind == "cuda_preparation" and event.fields["phase"] == "downloading":
            Path("transfer.progress").touch()
            print(
                tr("음성 인식 CUDA 다운로드", "正在下载语音识别 CUDA"),
                f"{event.fields['progress_percent']}%",
                flush=True,
            )

    def llm_status(update):
        if update.state == "downloading":
            Path("transfer.progress").touch()
            print(tr("번역 CUDA 다운로드", "正在下载翻译 CUDA"), f"{update.percent}%", flush=True)

    async with AsyncExitStack() as stack:
        if phase == "recovery":
            report["stage"] = "leases"
            _hold_cuda_leases(stack)
        report["stage"] = "asr_prepare"
        print(tr("음성 인식 엔진 준비", "正在准备语音识别引擎"), flush=True)
        start = monotonic()
        asr = SharedGpuASRRuntime(
            process_factory=DefaultASRWorkerProcessFactory(),
            diagnostic_sink=asr_status,
            allow_cuda_download=phase == "first",
        )
        stack.push_async_callback(asr.close)
        active = await asr.activate_channel(
            "self", owner=object(), model_path=path, model_id=model_id, device_id=asr_device
        )
        report["asr_prepare_ms"] = _elapsed(start)
        backend = (active.backend or "").lower()
        report["asr_backend"] = next(b for b in ("cuda", "vulkan") if backend.startswith(b))
        report["asr_cuda_fallback"] = report["asr_fallback_reason"] in _ASR_FAILURES

        report["stage"] = "llm_prepare"
        print(tr("번역 엔진 준비", "正在准备翻译引擎"), flush=True)
        start = monotonic()
        llm = ManagedGemmaRuntimeOwner(transport_factory=HttpxManagedGemmaTransport)
        stack.push_async_callback(llm.close)
        ready = await llm.prepare(
            **options,
            provision_kwargs={"allow_download": phase == "first", "on_status": llm_status},
        )
        report["llm_prepare_ms"] = _elapsed(start)
        report["stage"] = "adapter"
        if ready.effective_backend not in ("cuda", "vulkan"):
            raise RuntimeError
        report["llm_backend"] = ready.effective_backend
        if ready.backend_reason in (*_LLM_FAILURES, "device_not_identified"):
            report["llm_fallback_reason"] = ready.backend_reason
        report["llm_cuda_fallback"] = ready.backend_reason in _LLM_FAILURES
        name = active.device.description.strip()
        if (
            active.device.device_id != asr_device
            or ready.device_name != name
            or (
                ready.effective_backend == "vulkan"
                and ready.device_id != os.environ["BETA_LLM_NATIVE"]
            )
        ):
            raise RuntimeError
        report["stage"] = "observe"
        with observe_engines(report):
            await _infer(asr, llm, options, pcm, report)
            report["stage"] = "observe"
            if asr.activation is not active or llm.readiness != ready:
                raise RuntimeError
        if phase == "recovery":
            report["stage"] = "recovery"
            if report["asr_backend"] != "vulkan" or report["llm_backend"] != "vulkan":
                raise RuntimeError
            if (
                supports_cuda(name, asr=True)
                and report["asr_fallback_reason"] != "preparation_failed"
            ):
                raise RuntimeError
            if supports_cuda(name, asr=False) and not (
                ready.backend_reason == "cuda_start_failed"
                and any(d.operation == "runtime_startup" for d in ready.recovery_diagnostics)
            ):
                raise RuntimeError
        report["stage"] = "close"
    report["stage"] = "done"
