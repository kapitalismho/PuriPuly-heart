from __future__ import annotations

from dataclasses import dataclass

from puripuly_heart.app.ports.ui_models import (
    ManagedGemmaDashboardNotice,
)
from puripuly_heart.ui.gpu_notice import GpuDashboardNotice, GpuNoticeAction
from puripuly_heart.ui.i18n import t

LOCAL_ASR_MODEL_LABEL_KEYS = {
    "cohere-transcribe-2.0-nano-q8-0-transcribe-cpu": (
        "local_stt.model.cohere-transcribe-2.0-nano-q8-0-transcribe-cpu"
    ),
    "gigaam-v4-e2e-rnnt-q8-0-transcribe-cpu": (
        "local_stt.model.gigaam-v4-e2e-rnnt-q8-0-transcribe-cpu"
    ),
    "fun-asr-nano-2512-q8-0-transcribe-cpu": "local_stt.model.fun-asr-nano-2512-q8-0-transcribe-cpu",
    "kanaria-v1.0-ja-q8": "local_stt.model.kanaria-v1.0-ja-q8",
}

LOCAL_ASR_TARGETED_NOTICE_KEYS = {
    "missing": "dashboard.local_stt_notice_missing_model",
    "invalid": "dashboard.local_stt_notice_invalid_model",
    "downloading": "dashboard.local_stt_notice_downloading_model",
    "download_failed": "dashboard.local_stt_notice_download_failed_model",
}
LOCAL_ASR_NOTICE_KEYS = {
    "self_loading": "dashboard.local_stt_notice_self_loading",
    "peer_loading": "dashboard.local_stt_notice_peer_loading",
    "start_failed": "dashboard.local_stt_notice_start_failed",
}
LOCAL_ASR_NOTICE_TONES = {
    "self_loading": "info",
    "peer_loading": "info",
    "start_failed": "error",
    "missing": "warning",
    "invalid": "warning",
    "downloading": "info",
    "download_failed": "error",
}
GPU_NOTICE_KEYS = {
    "discovery_failed": "dashboard.gpu_notice.discovery_failed",
    "unsupported": "dashboard.gpu_notice.unsupported",
    "unavailable_device": "dashboard.gpu_notice.unavailable_device",
    "not_installed": "dashboard.gpu_notice.not_installed",
    "invalid": "dashboard.gpu_notice.invalid",
    "installing": "dashboard.gpu_notice.installing",
    "cuda_preparation": "dashboard.gpu_notice.cuda_preparation",
    "install_failed": "dashboard.gpu_notice.install_failed",
    "activation_failed": "dashboard.gpu_notice.activation_failed",
}
GPU_NOTICE_TONES = {
    "discovery_failed": "error",
    "unsupported": "warning",
    "unavailable_device": "warning",
    "not_installed": "warning",
    "invalid": "warning",
    "install_failed": "error",
    "activation_failed": "error",
}
GPU_ACTION_KEYS = {
    "rediscover": "dashboard.gpu_action.rediscover",
    "restart": "dashboard.gpu_action.restart",
}
MANAGED_GEMMA_NOTICE_KEYS = {
    "checking": "dashboard.managed_gemma_notice.checking",
    "downloading": "dashboard.managed_gemma_notice.downloading",
    "preparing": "dashboard.managed_gemma_notice.preparing",
    "failed": "dashboard.managed_gemma_notice.failed",
    "cancelled": "dashboard.managed_gemma_notice.cancelled",
}
MANAGED_GEMMA_NOTICE_TONES = {
    "checking": "info",
    "downloading": "info",
    "preparing": "info",
    "failed": "error",
    "cancelled": "warning",
}


@dataclass(frozen=True, slots=True)
class CaptureNotice:
    text: str
    tone: str | None
    identity: tuple[str, ...]
    action: GpuNoticeAction | None = None


def local_asr_capture_notice(
    *,
    status: str | None,
    percent: int | None = None,
    model_id: str | None = None,
) -> CaptureNotice | None:
    if status is None:
        return None

    targeted_key = LOCAL_ASR_TARGETED_NOTICE_KEYS.get(status)
    if targeted_key is not None:
        model = t(LOCAL_ASR_MODEL_LABEL_KEYS.get(model_id or "", ""), default=model_id or "")
        text = (
            t("dashboard.local_stt_notice_downloading_progress_model", model=model, percent=percent)
            if status == "downloading" and percent is not None
            else t(targeted_key, model=model)
        )
        return CaptureNotice(
            text=text,
            tone=LOCAL_ASR_NOTICE_TONES.get(status),
            identity=(targeted_key, model_id or ""),
        )

    notice_key = LOCAL_ASR_NOTICE_KEYS.get(status)
    if notice_key is None:
        return None
    return CaptureNotice(
        text=t(notice_key), tone=LOCAL_ASR_NOTICE_TONES.get(status), identity=(notice_key,)
    )


def gpu_capture_notice(notice: GpuDashboardNotice | None) -> CaptureNotice | None:
    if notice is None or notice.status not in GPU_NOTICE_KEYS:
        return None
    key = GPU_NOTICE_KEYS[notice.status]
    text = (
        t(key, percent=notice.progress_percent or 0)
        if notice.status in {"installing", "cuda_preparation"}
        else t(key)
    )
    return CaptureNotice(
        text=text,
        tone=GPU_NOTICE_TONES.get(notice.status, "info"),
        identity=(key, notice.action or ""),
        action=notice.action,
    )


def gpu_capture_action_label(action: GpuNoticeAction | None) -> str | None:
    if action is None:
        return None
    key = GPU_ACTION_KEYS.get(action)
    return None if key is None else t(key)


def managed_gemma_capture_notice(
    notice: ManagedGemmaDashboardNotice | None,
) -> CaptureNotice | None:
    if notice is None or notice.status not in MANAGED_GEMMA_NOTICE_KEYS:
        return None
    key = MANAGED_GEMMA_NOTICE_KEYS[notice.status]
    if notice.status == "downloading" and notice.runtime_download:
        key = "dashboard.managed_gemma_notice.runtime_download"
        return CaptureNotice(
            text=t(
                key,
                backend="CUDA",
                percent=notice.progress_percent or 0,
            ),
            tone="info",
            identity=(key, notice.runtime_download),
        )
    if notice.status == "failed" and notice.failure_phase == "runtime_files":
        key = "dashboard.managed_gemma_notice.runtime_files_failed"
    elif notice.status == "failed" and notice.gpu_only and notice.failure_phase == "runtime":
        key = "dashboard.managed_gemma_notice.gpu_only_failed"
    text = (
        t(key, percent=notice.progress_percent or 0) if notice.status == "downloading" else t(key)
    )
    return CaptureNotice(
        text=text,
        tone=MANAGED_GEMMA_NOTICE_TONES[notice.status],
        identity=(key,),
    )


__all__ = [
    "GPU_ACTION_KEYS",
    "GPU_NOTICE_KEYS",
    "GPU_NOTICE_TONES",
    "LOCAL_ASR_MODEL_LABEL_KEYS",
    "LOCAL_ASR_NOTICE_KEYS",
    "LOCAL_ASR_NOTICE_TONES",
    "LOCAL_ASR_TARGETED_NOTICE_KEYS",
    "MANAGED_GEMMA_NOTICE_KEYS",
    "MANAGED_GEMMA_NOTICE_TONES",
    "CaptureNotice",
    "gpu_capture_action_label",
    "gpu_capture_notice",
    "local_asr_capture_notice",
    "managed_gemma_capture_notice",
]
