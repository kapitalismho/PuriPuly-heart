from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from puripuly_heart.app.message_catalog import known_message
from puripuly_heart.app.overlay_peer_contract import OverlayPeerConsumerContract
from puripuly_heart.app.ports.client_messages import Message, message
from puripuly_heart.app.ports.ui_models import (
    GpuDashboardNotice,
    GpuNoticeAction,
    ManagedGemmaDashboardNotice,
)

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


OVERLAY_FAILURE_REASON_ONLY_NOTICE_REASONS = {"steamvr_not_running"}
OVERLAY_YIELDING_NOTICE_SOURCES = {"overlay_fallback", "overlay_failure"}


@dataclass(frozen=True, slots=True)
class CaptureNotice:
    message: Message
    tone: str | None
    identity: tuple[str, ...]
    action: GpuNoticeAction | None = None
    progress_percent: int | None = None
    working: bool = False


@dataclass(frozen=True, slots=True)
class NoticeInputs:
    managed_auth_pending: bool = False
    local_asr_status: str | None = None
    local_asr_percent: int | None = None
    local_asr_model_id: str | None = None
    gpu: GpuDashboardNotice | None = None
    managed_gemma: ManagedGemmaDashboardNotice | None = None
    overlay_fallback: bool = False
    vrchat_osc: bool = False
    overlay_peer: OverlayPeerConsumerContract | None = None


def local_asr_model_label(model_id: str | None) -> str | Message:
    key = LOCAL_ASR_MODEL_LABEL_KEYS.get(model_id or "")
    return message(key) if key is not None else model_id or ""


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
        model = local_asr_model_label(model_id)
        measured = status == "downloading" and percent is not None
        return CaptureNotice(
            message=(
                message(
                    "dashboard.local_stt_notice_downloading_progress_model",
                    model=model,
                    percent=percent,
                )
                if measured
                else message(targeted_key, model=model)
            ),
            tone=LOCAL_ASR_NOTICE_TONES.get(status),
            identity=(targeted_key, model_id or ""),
            progress_percent=percent if measured else None,
            working=status == "downloading",
        )
    notice_key = LOCAL_ASR_NOTICE_KEYS.get(status)
    if notice_key is None:
        return None
    return CaptureNotice(
        message=message(notice_key),
        tone=LOCAL_ASR_NOTICE_TONES.get(status),
        identity=(notice_key,),
    )


def gpu_capture_notice(notice: GpuDashboardNotice | None) -> CaptureNotice | None:
    if notice is None or notice.status not in GPU_NOTICE_KEYS:
        return None
    key = GPU_NOTICE_KEYS[notice.status]
    percent = (
        notice.progress_percent or 0
        if notice.status in {"installing", "cuda_preparation"}
        else None
    )
    return CaptureNotice(
        message=message(key) if percent is None else message(key, percent=percent),
        tone=GPU_NOTICE_TONES.get(notice.status, "info"),
        identity=(key, notice.action or ""),
        action=notice.action,
        progress_percent=percent,
        working=notice.status == "installing",
    )


def managed_gemma_capture_notice(
    notice: ManagedGemmaDashboardNotice | None,
) -> CaptureNotice | None:
    if notice is None or notice.status not in MANAGED_GEMMA_NOTICE_KEYS:
        return None
    key = MANAGED_GEMMA_NOTICE_KEYS[notice.status]
    percent = notice.progress_percent or 0
    working = notice.status in {"checking", "downloading", "preparing"}
    if notice.status == "downloading" and notice.runtime_download:
        key = "dashboard.managed_gemma_notice.runtime_download"
        return CaptureNotice(
            message=message(key, backend="CUDA", percent=percent),
            tone="info",
            identity=(key, notice.runtime_download),
            progress_percent=percent,
            working=working,
        )
    if notice.status == "failed" and notice.failure_phase == "runtime_files":
        key = "dashboard.managed_gemma_notice.runtime_files_failed"
    elif notice.status == "failed" and notice.gpu_only and notice.failure_phase == "runtime":
        key = "dashboard.managed_gemma_notice.gpu_only_failed"
    downloading = notice.status == "downloading"
    return CaptureNotice(
        message=message(key, percent=percent) if downloading else message(key),
        tone=MANAGED_GEMMA_NOTICE_TONES[notice.status],
        identity=(key,),
        progress_percent=percent if downloading else None,
        working=working,
    )


def overlay_failure_notice(contract: OverlayPeerConsumerContract | None) -> CaptureNotice | None:
    if contract is None:
        return None
    overlay = contract.overlay
    if overlay.state != "warning" or not overlay.failure_reason:
        return None
    key = f"settings.overlay.failure.{overlay.failure_reason}"
    reason = message(key) if known_message(key) else overlay.failure_reason
    return CaptureNotice(
        message=(
            message(key)
            if overlay.failure_reason in OVERLAY_FAILURE_REASON_ONLY_NOTICE_REASONS
            else message(
                "settings.overlay.status.failed_with_reason",
                status=message("settings.overlay.status.failed"),
                reason=reason,
            )
        ),
        tone="error",
        identity=(key,),
    )


def capture_notices(inputs: NoticeInputs) -> dict[str, CaptureNotice]:
    notices = {
        "managed_auth": (
            CaptureNotice(
                message("dashboard.managed_auth_pending"),
                "info",
                ("dashboard.managed_auth_pending",),
            )
            if inputs.managed_auth_pending
            else None
        ),
        "local_stt": local_asr_capture_notice(
            status=inputs.local_asr_status,
            percent=inputs.local_asr_percent,
            model_id=inputs.local_asr_model_id,
        ),
        "gpu": gpu_capture_notice(inputs.gpu),
        "managed_gemma": managed_gemma_capture_notice(inputs.managed_gemma),
        "overlay_fallback": (
            CaptureNotice(
                message("dashboard.overlay_session_fallback_desktop"),
                "info",
                ("dashboard.overlay_session_fallback_desktop",),
            )
            if inputs.overlay_fallback
            else None
        ),
        "vrchat_osc": (
            CaptureNotice(
                message("dashboard.vrchat_osc_disabled"),
                "warning",
                ("dashboard.vrchat_osc_disabled",),
            )
            if inputs.vrchat_osc
            else None
        ),
        "overlay_failure": overlay_failure_notice(inputs.overlay_peer),
    }
    return {source: notice for source, notice in notices.items() if notice is not None}


class NoticeOrder:
    """Running work comes first; otherwise the shown notice stays until it ends."""

    def __init__(self) -> None:
        self._sequence = 0
        self._started: dict[str, int] = {}
        self._shown: str | None = None

    def arrange(self, notices: Mapping[str, CaptureNotice]) -> tuple[str, ...]:
        for source in tuple(self._started):
            if source not in notices:
                self._started.pop(source)
        for source in notices:
            if source not in self._started:
                self._sequence += 1
                self._started[source] = self._sequence
        ordered = sorted(notices, key=self._started.__getitem__)
        working = next(
            (
                source
                for source in ("managed_gemma", "gpu", "local_stt")
                if source in notices and notices[source].working
            ),
            None,
        )
        first = working or (self._shown if self._shown in notices else None)
        if first is not None:
            ordered.remove(first)
            ordered.insert(0, first)
        self._shown = ordered[0] if ordered else None
        return tuple(ordered)


__all__ = [
    "GPU_ACTION_KEYS",
    "LOCAL_ASR_MODEL_LABEL_KEYS",
    "OVERLAY_YIELDING_NOTICE_SOURCES",
    "CaptureNotice",
    "NoticeInputs",
    "NoticeOrder",
    "capture_notices",
    "gpu_capture_notice",
    "local_asr_capture_notice",
    "local_asr_model_label",
    "managed_gemma_capture_notice",
    "overlay_failure_notice",
]
