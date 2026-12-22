from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from puripuly_heart.app.ports.client_messages import Message

GpuNoticeAction = Literal["install", "repair", "reinstall", "rediscover", "restart"]
ManagedGemmaNoticeAction = Literal["cancel"]


@dataclass
class OptionItem:
    value: str
    label: str
    description: str = ""
    disabled: bool = False
    section: str = ""
    message: Message | None = None
    count: int | None = None


@dataclass(frozen=True, slots=True)
class GpuDeviceOption:
    device_id: str
    display_name: str
    backend_name: str

    @property
    def backend_label(self) -> str:
        return re.sub(
            r"(?i)^vulkan\s*(\d+)$", lambda found: f"Vulkan {found[1]}", self.backend_name.strip()
        )


def physical_gpu_id(selected: str, devices: Iterable[GpuDeviceOption]) -> str:
    devices = tuple(devices)
    if any(device.device_id == selected for device in devices):
        return selected
    physical = selected.removeprefix("vulkan:")
    for device in devices:
        if device.device_id.startswith("gpu:") and device.backend_name == physical:
            return device.device_id
    return physical


@dataclass(frozen=True, slots=True)
class GpuDashboardNotice:
    status: str
    progress_percent: int | None = None
    action: GpuNoticeAction | None = None


@dataclass(frozen=True, slots=True)
class ManagedGemmaDashboardNotice:
    status: str
    backend: str | None = None
    progress_percent: int | None = None
    action: ManagedGemmaNoticeAction | None = None
    runtime_download: str | None = None
    gpu_only: bool = False
    failure_phase: str | None = None


@dataclass(frozen=True, slots=True)
class OverlayPeerPresentationState:
    overlay_intent_enabled: bool
    overlay_state: str
    overlay_failure_reason: str | None
    peer_intent_enabled: bool
    peer_effective_enabled: bool
    peer_warning_reason: str | None
    peer_activation_starting: bool
    desktop_first_visible: bool = False
    overlay_activation_pending: bool = False


OscControlPresentationName = Literal[
    "PuriPuly_Talk",
    "PuriPuly_Listen",
    "PuriPuly_Trans",
    "PuriPuly_Captions",
    "PuriPuly_PeerAuto",
    "PuriPuly_MuteSync",
    "PuriPuly_ChatboxSource",
    "PuriPuly_SelfSrcLang",
    "PuriPuly_SelfSrcLang2",
    "PuriPuly_SelfDstLang",
    "PuriPuly_SelfDstLang2",
    "PuriPuly_PeerSrcLang",
    "PuriPuly_PeerDstLang",
    "PuriPuly_SelfASR",
    "PuriPuly_PeerASR",
    "PuriPuly_Translator",
]


@dataclass(frozen=True, slots=True)
class OscControlPresentationState:
    changed_control: OscControlPresentationName
    self_capture: bool
    peer_capture: bool
    translation: bool
    captions: bool
    peer_source_mode: str
    self_secondary_source_language: str
    self_secondary_source_language_codes: tuple[str, ...]
    mute_sync: bool
    chatbox_source: bool
    self_source_language: str
    self_target_language: str
    self_secondary_target_language: str
    peer_source_language: str
    peer_target_language: str
    self_asr: str
    peer_asr: str
    self_asr_setting: str
    peer_asr_setting: str
    custom_stt_mode: str
    custom_stt_compatibility: str
    custom_vocabulary_enabled: bool
    custom_vocabulary_terms: tuple[str, ...]
    custom_vocabulary_other_languages_have_terms: bool
    llm_provider: str
    openrouter_llm_model: str
    openrouter_selected_source: str
    openrouter_selection_alias: str | None
    translation_model: str
    translation_connection: str
    translation_connection_history: tuple[tuple[str, str], ...]
    translation_http_extension_id: str | None
    translation_previous_model: str | None


__all__ = [
    "GpuDashboardNotice",
    "GpuDeviceOption",
    "GpuNoticeAction",
    "ManagedGemmaDashboardNotice",
    "ManagedGemmaNoticeAction",
    "OptionItem",
    "OscControlPresentationName",
    "OscControlPresentationState",
    "OverlayPeerPresentationState",
]
