from __future__ import annotations

import json
import ntpath
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Final, Literal

from puripuly_heart.config.alibaba_connection import AlibabaRegionalSettings, normalize_api_host
from puripuly_heart.config.audio_host_api import WINDOWS_WASAPI_COMPATIBILITY_HOST_API
from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.config.prompts import normalize_system_prompt_override
from puripuly_heart.config.provider_values import (
    CUSTOM_STT_REALTIME_LEGACY,
    CUSTOM_STT_REALTIME_PROFILES,
    ELEVENLABS_SCRIBE_STT_MODEL,
    GEMINI_TRANSCRIBE_STT_MODEL,
    normalize_cloud_free_tier_providers,
    normalize_stt_provider,
)
from puripuly_heart.config.resolved import normalize_legacy_vad_onset_threshold
from puripuly_heart.config.service_endpoints import DEFAULT_OPENROUTER_BROKER_BASE_URL
from puripuly_heart.config.settings_vnext.preset_schema import PresetSettings
from puripuly_heart.config.translation_values import ASR_LLM_VOICE_ROUTE, VOICE_TRANSLATION_ROUTES
from puripuly_heart.config.vad_defaults import DEFAULT_LOW_LATENCY_VAD_HANGOVER_MS
from puripuly_heart.core.chatbox_format import (
    DEFAULT_CHATBOX_CUSTOM_FORMAT,
    DEFAULT_CHATBOX_SOURCE_FORMAT,
    normalize_chatbox_source_format,
)
from puripuly_heart.core.language import SUPPORTED_LANGUAGES
from puripuly_heart.core.translation_policy import (
    FIXED_TRANSLATION_POLICY,
    TranslationRuntimePolicy,
)

VNEXT_SETTINGS_SCHEMA_VERSION: Final = 62
OSC_DEFAULT_HOST: Final = "127.0.0.1"
OSC_DEFAULT_SEND_PORT: Final = 9000
OSC_DEFAULT_RECEIVE_PORT: Final = 9001
OSC_CONNECTION_MODES: Final = ("automatic", "manual", "off")
PHOTO_ROUTES: Final = ("managed", "chatgpt", "openai", "gemini", "custom")
PHOTO_GEMINI_FALLBACKS: Final = ("managed", "flash-lite")

DEFAULT_CUSTOM_VOCAB_TERMS: Final[Mapping[str, tuple[str, ...]]] = {}
MANAGED_AUTH_CLAIM_SOURCE_DISCORD: Final = "discord"
MANAGED_AUTH_CLAIM_SOURCE_QQ: Final = "qq"
MANAGED_AUTH_CLAIM_SOURCES: Final = (
    MANAGED_AUTH_CLAIM_SOURCE_DISCORD,
    MANAGED_AUTH_CLAIM_SOURCE_QQ,
)
MANAGED_KEY_DELIVERY_ACK_SOURCES: Final = ("discord", "qq")
MANAGED_OPERATION_RECOGNIZED_STATES: Final = frozenset(
    {
        "AUTHENTICATED",
        "ISSUE_READY",
        "CREATING",
        "CREATE_UNKNOWN",
        "RECONCILING",
        "CLEANUP_REQUIRED",
        "CLEAN",
        "RETRY_READY",
        "DELIVERY_PENDING",
        "ACTIVE",
        "FAILED",
    }
)

RUNTIME_ONLY_LEGACY_SETTINGS_PATHS: Final = frozenset(
    {"ui.overlay_enabled", "ui.peer_translation_enabled"}
)

_LOCAL_LLM_RESERVED_EXTRA_BODY_KEYS: Final = frozenset(
    {
        "model",
        "messages",
        "stream",
        "tools",
        "tool_choice",
        "functions",
        "function_call",
        "max_tokens",
    }
)
_LOCAL_LLM_SECRET_BEARING_EXTRA_BODY_KEYS: Final = frozenset(
    {
        "api_key",
        "authorization",
        "headers",
        "token",
        "secret",
        "password",
    }
)
_PROVIDER_VERIFICATION_STATUSES: Final = frozenset({"unknown", "verified", "failed", "skipped"})
_PROVIDER_VERIFICATION_SECRET_BEARING_KEY_FRAGMENTS: Final = (
    "api_key",
    "apikey",
    "authorization",
    "bearer",
    "body",
    "client_secret",
    "credential_value",
    "password",
    "payload",
    "private_key",
    "provider_payload",
    "raw",
    "raw_payload",
    "refresh_token",
    "request_body",
    "response_body",
    "secret",
    "token",
)


def _default_translation_connection_history() -> dict[str, str]:
    return {"gemma4_26b_31b": "managed"}


def _default_local_llm_extra_body() -> dict[str, object]:
    return {"reasoning_effort": "none", "temperature": 0.6}


def _default_custom_terms() -> dict[str, list[str]]:
    return {language: list(terms) for language, terms in DEFAULT_CUSTOM_VOCAB_TERMS.items()}


def normalize_managed_claim_sources(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        candidates: tuple[object, ...] = (value,)
    elif isinstance(value, (list, tuple, set, frozenset)):
        candidates = tuple(value)
    else:
        candidates = ()
    normalized = {
        item.strip().lower()
        for item in candidates
        if isinstance(item, str) and item.strip().lower() in MANAGED_AUTH_CLAIM_SOURCES
    }
    return tuple(source for source in MANAGED_AUTH_CLAIM_SOURCES if source in normalized)


def _normalize_extra_body_key(key: str) -> str:
    normalized = key.strip()
    normalized = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", normalized)
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", normalized)
    return re.sub(r"[^a-zA-Z0-9]+", "_", normalized).strip("_").lower()


def _is_secret_bearing_extra_body_key(key: str) -> bool:
    return key in _LOCAL_LLM_SECRET_BEARING_EXTRA_BODY_KEYS


def _copy_local_llm_extra_body_value(value: object) -> object:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Mapping):
        return _copy_local_llm_extra_body(value)
    if isinstance(value, list | tuple):
        return [_copy_local_llm_extra_body_value(item) for item in value]
    raise TypeError("local LLM extra_body values must be JSON-like scalars, mappings, or lists")


def _copy_local_llm_extra_body(values: Mapping[object, object]) -> dict[str, object]:
    copied: dict[str, object] = {}
    for raw_key, raw_value in values.items():
        if not isinstance(raw_key, str):
            continue
        key = _normalize_extra_body_key(raw_key)
        if key in _LOCAL_LLM_RESERVED_EXTRA_BODY_KEYS:
            return _default_local_llm_extra_body()
        if _is_secret_bearing_extra_body_key(key):
            return _default_local_llm_extra_body()
        copied[raw_key] = _copy_local_llm_extra_body_value(raw_value)
    try:
        json.dumps(copied, allow_nan=False)
    except TypeError, ValueError:
        return _default_local_llm_extra_body()
    return copied


def _is_secret_bearing_provider_verification_metadata_key(key: str) -> bool:
    return any(fragment in key for fragment in _PROVIDER_VERIFICATION_SECRET_BEARING_KEY_FRAGMENTS)


def is_safe_compatibility_extension_key(key: object) -> bool:
    if not isinstance(key, str):
        return False
    return not _is_secret_bearing_provider_verification_metadata_key(_normalize_extra_body_key(key))


def _copy_provider_verification_metadata_value(value: object) -> object:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise TypeError("provider verification metadata values must be JSON-like scalars")


def _copy_provider_verification_metadata(values: Mapping[object, object]) -> dict[str, object]:
    copied: dict[str, object] = {}
    for raw_key, raw_value in values.items():
        if not isinstance(raw_key, str):
            raise ValueError("provider verification metadata keys must be strings")
        key = _normalize_extra_body_key(raw_key)
        if _is_secret_bearing_provider_verification_metadata_key(key):
            raise ValueError(
                f"secret-bearing provider verification metadata key is not allowed: {raw_key}"
            )
        copied[raw_key] = _copy_provider_verification_metadata_value(raw_value)
    try:
        json.dumps(copied, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("provider verification metadata must be JSON serializable") from exc
    return copied


def _copy_compatibility_extension_value(value: object) -> object:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Mapping):
        return _copy_compatibility_extensions(value)
    if isinstance(value, list | tuple):
        return [_copy_compatibility_extension_value(item) for item in value]
    raise TypeError("compatibility extension values must be JSON-compatible")


def _copy_compatibility_extensions(values: Mapping[object, object]) -> dict[str, object]:
    copied: dict[str, object] = {}
    for raw_key, raw_value in values.items():
        if not isinstance(raw_key, str):
            raise ValueError("compatibility extension keys must be strings")
        key = _normalize_extra_body_key(raw_key)
        if _is_secret_bearing_provider_verification_metadata_key(key):
            raise ValueError(f"secret-bearing compatibility key is not allowed: {raw_key}")
        copied[raw_key] = _copy_compatibility_extension_value(raw_value)
    try:
        json.dumps(copied, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("compatibility extensions must be finite JSON values") from exc
    return copied


def _optional_string(value: object, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"provider verification {field_name} must be a string or null")
    return value


def _required_provider_verification_string(value: object, *, field_name: str) -> str:
    raw = _optional_string(value, field_name=field_name)
    if raw is None:
        raise ValueError(f"provider verification evidence requires non-empty {field_name}")
    normalized = raw.strip()
    if not normalized:
        raise ValueError(f"provider verification evidence requires non-empty {field_name}")
    return normalized


def _optional_provider_verification_string(value: object, *, field_name: str) -> str | None:
    raw = _optional_string(value, field_name=field_name)
    if raw is None:
        return None
    normalized = raw.strip()
    return normalized or None


def _normalize_telemetry_sent_date(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value.strip()).isoformat()
    except ValueError:
        return None


def _normalize_telemetry_identifier(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def _normalize_optional_state_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def new_anonymous_telemetry_identifier() -> str:
    return uuid.uuid4().hex


@dataclass(frozen=True, slots=True)
class QwenTranslationIntent:
    region: str = "beijing"
    llm_model: str = "qwen3.8-flash"
    beijing: AlibabaRegionalSettings = field(default_factory=AlibabaRegionalSettings)
    singapore: AlibabaRegionalSettings = field(default_factory=AlibabaRegionalSettings)

    def __post_init__(self) -> None:
        if self.region not in ("beijing", "singapore"):
            raise ValueError("Invalid Alibaba region")
        for region in ("beijing", "singapore"):
            connection = getattr(self, region)
            if not isinstance(connection, AlibabaRegionalSettings):
                raise ValueError("Invalid Alibaba regional connection")
            object.__setattr__(
                self,
                region,
                replace(connection, api_host=normalize_api_host(connection.api_host, region)),
            )


@dataclass(frozen=True, slots=True)
class DeepSeekTranslationIntent:
    llm_model: str = "deepseek-flash"


@dataclass(frozen=True, slots=True)
class TranslationIntent:
    model: str = "gemma4_26b_31b"
    connection: str = "managed"
    http_extension_id: str | None = None
    previous_llm_model: str | None = None
    connection_history: dict[str, str] = field(
        default_factory=_default_translation_connection_history
    )
    concurrency_limit: int = 10
    openrouter_broker_base_url: str = DEFAULT_OPENROUTER_BROKER_BASE_URL
    openrouter_routing_mode: str = "latency"
    openrouter_model: str = "google/gemma-4-26b-a4b-it"
    openrouter_selected_source: str = "managed"
    openrouter_selection_alias: str | None = "gemma4_26b_31b_managed"
    openrouter_provider_routing: str = "gemma4_26b_31b_latency"
    deepseek: DeepSeekTranslationIntent = field(default_factory=DeepSeekTranslationIntent)
    qwen: QwenTranslationIntent = field(default_factory=QwenTranslationIntent)
    gpu_device_id: str = "auto"
    self_voice_route: str = ASR_LLM_VOICE_ROUTE
    peer_voice_route: str = ASR_LLM_VOICE_ROUTE

    def __post_init__(self) -> None:
        if self.self_voice_route not in VOICE_TRANSLATION_ROUTES:
            raise ValueError("Unsupported Self voice translation route")
        if self.peer_voice_route not in VOICE_TRANSLATION_ROUTES:
            raise ValueError("Unsupported Peer voice translation route")
        if self.model == "managed_gemma_26b":
            object.__setattr__(self, "connection", "gpu")
        history = dict(self.connection_history)
        if "managed_gemma_26b" in history:
            history["managed_gemma_26b"] = "gpu"
        object.__setattr__(self, "connection_history", history)
        device_id = self.gpu_device_id.strip() if isinstance(self.gpu_device_id, str) else ""
        backend, _, adapter = device_id.partition(":")
        if adapter.startswith("Vulkan") and backend != "vulkan":
            device_id = adapter
        object.__setattr__(self, "gpu_device_id", device_id or "auto")


@dataclass(frozen=True, slots=True)
class LocalLLMIntent:
    backend: str = "ollama"
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "llama3.1:8b"
    extra_body: dict[str, object] = field(default_factory=_default_local_llm_extra_body)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extra_body", _copy_local_llm_extra_body(self.extra_body))


@dataclass(frozen=True, slots=True)
class DeepgramSTTIntent:
    model: str = "nova-3"


@dataclass(frozen=True, slots=True)
class GeminiTranscribeSTTIntent:
    model: str = GEMINI_TRANSCRIBE_STT_MODEL


@dataclass(frozen=True, slots=True)
class ElevenLabsScribeSTTIntent:
    model: str = ELEVENLABS_SCRIBE_STT_MODEL
    enable_speaker_diarization: bool = False

    def __post_init__(self) -> None:
        if self.model != ELEVENLABS_SCRIBE_STT_MODEL:
            raise ValueError("Unsupported Scribe model")


@dataclass(frozen=True, slots=True)
class SonioxSTTIntent:
    model: str = "stt-rt-v6"
    endpoint: str = "wss://stt-rt.soniox.com/transcribe-websocket"
    keepalive_interval_s: float = 10.0
    trailing_silence_ms: int = 100
    enable_speaker_diarization: bool = False

    def __post_init__(self) -> None:
        if self.model == "stt-rt-v5":
            object.__setattr__(self, "model", "stt-rt-v6")


@dataclass(frozen=True, slots=True)
class CustomSTTIntent:
    mode: str = "offline"
    compatibility: str = "openai_transcription"
    endpoint: str = ""
    model: str = ""
    extra: dict[str, object] = field(default_factory=dict)
    realtime_profile: str = CUSTOM_STT_REALTIME_LEGACY

    def __post_init__(self) -> None:
        if self.realtime_profile not in CUSTOM_STT_REALTIME_PROFILES:
            raise ValueError("Unsupported Custom Realtime profile")


@dataclass(frozen=True, slots=True)
class STTIntent:
    provider: str = "local_cpu_auto"
    drain_timeout_s: float = 2.0
    vad_speech_threshold: float = 0.3
    low_latency_mode: bool = True
    low_latency_vad_hangover_ms: int = DEFAULT_LOW_LATENCY_VAD_HANGOVER_MS
    low_latency_merge_gap_ms: int = 600
    low_latency_spec_retry_max: int = 10
    custom_vocabulary_enabled: bool = True
    custom_terms: dict[str, list[str]] = field(default_factory=_default_custom_terms)
    gpu_device_id: str = "auto"
    cloud_free_tier_providers: list[str] = field(default_factory=lambda: ["gemini_transcribe"])
    deepgram: DeepgramSTTIntent = field(default_factory=DeepgramSTTIntent)
    gemini_transcribe: GeminiTranscribeSTTIntent = field(default_factory=GeminiTranscribeSTTIntent)
    elevenlabs_scribe: ElevenLabsScribeSTTIntent = field(default_factory=ElevenLabsScribeSTTIntent)
    soniox: SonioxSTTIntent = field(default_factory=SonioxSTTIntent)
    custom: CustomSTTIntent = field(default_factory=CustomSTTIntent)

    def __post_init__(self) -> None:
        object.__setattr__(self, "provider", normalize_stt_provider(self.provider))
        device_id = self.gpu_device_id if isinstance(self.gpu_device_id, str) else "auto"
        object.__setattr__(self, "gpu_device_id", device_id.strip() or "auto")
        object.__setattr__(
            self,
            "cloud_free_tier_providers",
            [
                provider.value
                for provider in normalize_cloud_free_tier_providers(self.cloud_free_tier_providers)
            ],
        )
        object.__setattr__(
            self,
            "vad_speech_threshold",
            normalize_legacy_vad_onset_threshold(self.vad_speech_threshold),
        )


@dataclass(frozen=True, slots=True)
class PeerSTTIntent:
    provider: str = "local_cpu_auto"

    def __post_init__(self) -> None:
        object.__setattr__(self, "provider", normalize_stt_provider(self.provider))


@dataclass(frozen=True, slots=True)
class LanguageIntent:
    source_language: str = "ko"
    target_language: str = "en"
    secondary_target_language: str = ""
    secondary_source_language: str = ""
    peer_source_language: str = "en"
    peer_target_language: str = "ko"
    peer_source_mode: str = "manual"
    peer_expected_languages: list[str] = field(default_factory=list)
    recent_source_languages: list[str] = field(default_factory=lambda: ["en", "zh-CN", "ja"])
    recent_target_languages: list[str] = field(default_factory=lambda: ["en", "zh-CN", "ja"])

    def __post_init__(self) -> None:
        target_language = (
            self.target_language.strip() if isinstance(self.target_language, str) else ""
        )
        if not target_language:
            raise ValueError("target_language must be non-empty")
        secondary_target_language = (
            self.secondary_target_language.strip()
            if isinstance(self.secondary_target_language, str)
            else ""
        )
        if secondary_target_language == target_language:
            secondary_target_language = ""
        secondary_source_language = (
            self.secondary_source_language.strip()
            if isinstance(self.secondary_source_language, str)
            else ""
        )
        if (
            secondary_source_language == self.source_language
            or secondary_source_language not in SUPPORTED_LANGUAGES
        ):
            secondary_source_language = ""
        object.__setattr__(self, "target_language", target_language)
        object.__setattr__(self, "secondary_target_language", secondary_target_language)
        object.__setattr__(self, "secondary_source_language", secondary_source_language)
        mode = self.peer_source_mode if isinstance(self.peer_source_mode, str) else "manual"
        mode = mode.strip()
        object.__setattr__(
            self,
            "peer_source_mode",
            mode if mode in {"manual", "auto"} else "manual",
        )
        languages = self.peer_expected_languages
        if not isinstance(languages, list):
            languages = []
        object.__setattr__(
            self,
            "peer_expected_languages",
            list(
                dict.fromkeys(
                    language.strip()
                    for language in languages
                    if isinstance(language, str) and language.strip()
                )
            ),
        )

    @property
    def effective_peer_source(self) -> str:
        return self.peer_source_language or self.source_language

    @property
    def effective_peer_target(self) -> str:
        return self.peer_target_language or self.target_language

    @property
    def self_source_languages(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                language
                for language in (self.source_language, self.secondary_source_language)
                if language
            )
        )


@dataclass(frozen=True, slots=True)
class AudioIntent:
    ring_buffer_ms: int = 500
    input_host_api: str = WINDOWS_WASAPI_COMPATIBILITY_HOST_API
    input_device: str = ""


@dataclass(frozen=True, slots=True)
class ProcessCaptureTargetIntent:
    kind: Literal["generic_executable", "vrchat", "discord"]
    executable_identity: str | None = None
    discord_channel: str | None = None
    executable_basename: str | None = None

    def __post_init__(self) -> None:
        if self.kind == "generic_executable":
            identity = _normalize_executable_identity(self.executable_identity)
            if self.discord_channel is not None or self.executable_basename is not None:
                raise ValueError("generic executable targets cannot include Discord identity")
            if ntpath.basename(identity).casefold() in _DISCORD_BASENAME_BY_CHANNEL_CASEFOLDED:
                raise ValueError("Discord targets must use a Discord channel identity")
            object.__setattr__(self, "executable_identity", identity)
            return
        if self.kind == "vrchat":
            identity = _normalize_executable_identity(self.executable_identity)
            if ntpath.basename(identity).casefold() != "vrchat.exe":
                raise ValueError("VRChat targets must identify VRChat.exe")
            if self.discord_channel is not None or self.executable_basename is not None:
                raise ValueError("VRChat targets cannot include Discord identity")
            object.__setattr__(self, "executable_identity", identity)
            return
        if self.kind == "discord":
            channel = _normalize_discord_channel(self.discord_channel)
            basename = _DISCORD_BASENAME_BY_CHANNEL[channel]
            if self.executable_identity is not None:
                raise ValueError("Discord targets cannot persist an installation path")
            if self.executable_basename not in (None, basename):
                raise ValueError("Discord target basename does not match its channel")
            object.__setattr__(self, "discord_channel", channel)
            object.__setattr__(self, "executable_basename", basename)
            return
        raise ValueError(f"unsupported process capture target kind: {self.kind}")

    @classmethod
    def generic_executable(cls, executable_identity: str) -> ProcessCaptureTargetIntent:
        return cls(kind="generic_executable", executable_identity=executable_identity)

    @classmethod
    def vrchat(cls, executable_identity: str) -> ProcessCaptureTargetIntent:
        return cls(kind="vrchat", executable_identity=executable_identity)

    @classmethod
    def discord(cls, channel: str) -> ProcessCaptureTargetIntent:
        return cls(kind="discord", discord_channel=channel)


_DISCORD_BASENAME_BY_CHANNEL: Final[dict[str, str]] = {
    "stable": "Discord.exe",
    "ptb": "DiscordPTB.exe",
    "canary": "DiscordCanary.exe",
}
_DISCORD_BASENAME_BY_CHANNEL_CASEFOLDED: Final[frozenset[str]] = frozenset(
    basename.casefold() for basename in _DISCORD_BASENAME_BY_CHANNEL.values()
)


def _normalize_executable_identity(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("process executable identity must be non-empty")
    normalized = ntpath.normcase(ntpath.normpath(value.strip().replace("/", "\\")))
    if (
        not normalized
        or normalized in (".", "\\")
        or not _is_drive_qualified_absolute_windows_path(normalized)
        or not ntpath.basename(normalized).casefold().endswith(".exe")
    ):
        raise ValueError("process executable identity must name an executable")
    return normalized


def _is_drive_qualified_absolute_windows_path(value: str) -> bool:
    if value.startswith(("\\\\.\\", "\\\\?\\", "\\??\\", "\\Device\\")):
        return False
    drive, tail = ntpath.splitdrive(value)
    is_drive_qualified = (
        len(drive) == 2 and drive[0].isalpha() and drive[1] == ":" and tail.startswith("\\")
    )
    unc_root = drive[2:].split("\\") if drive.startswith("\\\\") else ()
    is_fully_qualified_unc = len(unc_root) == 2 and all(unc_root) and tail.startswith("\\")
    return is_drive_qualified or is_fully_qualified_unc


def _normalize_discord_channel(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Discord target channel must be a string")
    channel = value.strip().casefold()
    if channel not in _DISCORD_BASENAME_BY_CHANNEL:
        raise ValueError("unsupported Discord target channel")
    return channel


@dataclass(frozen=True, slots=True)
class CaptureTargetIntent:
    kind: Literal["default_output_device", "named_output_device", "process"] = (
        "default_output_device"
    )
    device_name: str | None = None
    process: ProcessCaptureTargetIntent | None = None

    def __post_init__(self) -> None:
        process = self.process
        if isinstance(process, Mapping):
            process = ProcessCaptureTargetIntent(**dict(process))
            object.__setattr__(self, "process", process)
        if self.kind == "default_output_device":
            if self.device_name is not None or process is not None:
                raise ValueError("default output target cannot include device or process data")
            return
        if self.kind == "named_output_device":
            if not isinstance(self.device_name, str) or not self.device_name.strip():
                raise ValueError("named output target requires a non-empty device name")
            if process is not None:
                raise ValueError("named output target cannot include process data")
            return
        if self.kind == "process":
            if self.device_name is not None or not isinstance(process, ProcessCaptureTargetIntent):
                raise ValueError("process target requires only a process identity")
            return
        raise ValueError(f"unsupported capture target kind: {self.kind}")

    @classmethod
    def default_output_device(cls) -> CaptureTargetIntent:
        return cls()

    @classmethod
    def named_output_device(cls, device_name: str) -> CaptureTargetIntent:
        return cls(kind="named_output_device", device_name=device_name)

    @classmethod
    def process_target(cls, process: ProcessCaptureTargetIntent) -> CaptureTargetIntent:
        return cls(kind="process", process=process)


@dataclass(frozen=True, slots=True)
class DesktopAudioIntent:
    output_device: str = ""
    capture_target: CaptureTargetIntent = field(default_factory=CaptureTargetIntent)
    vad_speech_threshold: float = 0.4
    vad_hangover_ms: int = 500
    vad_pre_roll_ms: int = 500

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "vad_speech_threshold",
            normalize_legacy_vad_onset_threshold(self.vad_speech_threshold),
        )


@dataclass(frozen=True, slots=True)
class DesktopFletOverlayPositionIntent:
    x: int | float | None = None
    y: int | float | None = None


@dataclass(frozen=True, slots=True)
class DesktopFletOverlayVisualIntent:
    background_alpha: float = 0.6


@dataclass(frozen=True, slots=True)
class DesktopFletOverlayIntent:
    size_preset: str = "medium"
    position: DesktopFletOverlayPositionIntent = field(
        default_factory=DesktopFletOverlayPositionIntent
    )
    swap_caption_languages: bool = False
    visual: DesktopFletOverlayVisualIntent = field(default_factory=DesktopFletOverlayVisualIntent)


@dataclass(frozen=True, slots=True)
class OverlayIntent:
    target: str = "steamvr"
    show_translation: bool = True
    show_peer_original: bool = True
    vr_compatibility_mode: bool = False
    calibration: OverlayCalibration = field(default_factory=OverlayCalibration)
    desktop_flet: DesktopFletOverlayIntent = field(default_factory=DesktopFletOverlayIntent)


@dataclass(frozen=True, slots=True)
class OscIntent:
    connection_mode: Literal["automatic", "manual", "off"] = "automatic"
    host: str = OSC_DEFAULT_HOST
    port: int = OSC_DEFAULT_SEND_PORT
    send_port: int = OSC_DEFAULT_SEND_PORT
    receive_port: int = OSC_DEFAULT_RECEIVE_PORT
    chatbox_address: str = "/chatbox/input"
    chatbox_send: bool = True
    chatbox_clear: bool = False
    chatbox_max_chars: int = 144
    vrc_mic_intercept: bool = False
    chatbox_include_source: bool = False
    chatbox_source_format: str = DEFAULT_CHATBOX_SOURCE_FORMAT
    chatbox_custom_format: str = DEFAULT_CHATBOX_CUSTOM_FORMAT
    activation_notice_enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.activation_notice_enabled, bool):
            raise ValueError("OSC activation_notice_enabled must be a boolean")
        mode = self.connection_mode if self.connection_mode in OSC_CONNECTION_MODES else "automatic"
        if self.port != OSC_DEFAULT_SEND_PORT and self.send_port == OSC_DEFAULT_SEND_PORT:
            send_port = self.port
        elif self.port == OSC_DEFAULT_SEND_PORT:
            send_port = self.send_port
        elif self.port != self.send_port:
            send_port = self.port
        else:
            send_port = self.send_port
        try:
            send_port = int(send_port)
            receive_port = int(self.receive_port)
        except (TypeError, ValueError) as exc:
            raise ValueError("OSC ports must be integers") from exc
        if not (1 <= send_port <= 65535):
            raise ValueError("OSC send_port must be in 1..65535")
        if not (1 <= receive_port <= 65535):
            raise ValueError("OSC receive_port must be in 1..65535")
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("OSC host must be non-empty")
        if not isinstance(self.chatbox_address, str) or not self.chatbox_address.startswith("/"):
            raise ValueError("OSC chatbox_address must start with '/'")
        if self.chatbox_max_chars <= 0:
            raise ValueError("OSC chatbox_max_chars must be > 0")
        object.__setattr__(self, "connection_mode", mode)
        object.__setattr__(
            self,
            "chatbox_source_format",
            normalize_chatbox_source_format(self.chatbox_source_format),
        )
        object.__setattr__(
            self,
            "chatbox_custom_format",
            normalize_chatbox_source_format(
                self.chatbox_custom_format, DEFAULT_CHATBOX_CUSTOM_FORMAT
            ),
        )
        object.__setattr__(self, "port", send_port)
        object.__setattr__(self, "send_port", send_port)
        object.__setattr__(self, "receive_port", receive_port)


@dataclass(frozen=True, slots=True)
class SecretsIntent:
    backend: str = "keyring"
    encrypted_file_path: str = "secrets.json"


@dataclass(frozen=True, slots=True)
class UiIntent:
    locale: str = "en"


@dataclass(frozen=True, slots=True)
class ClipboardIntent:
    auto_translate_enabled: bool = False


@dataclass(frozen=True, slots=True)
class PeerSharingIntent:
    enabled: bool = False


@dataclass(frozen=True, slots=True)
class IntegratedContextIntent:
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class TelemetryIntent:
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("telemetry enabled must be a boolean")


@dataclass(frozen=True, slots=True)
class PromptIntent:
    system_prompt_override: str | None = None

    def __post_init__(self) -> None:
        value = self.system_prompt_override
        if value is not None and not isinstance(value, str):
            raise ValueError("system prompt override must be a string or null")
        if isinstance(value, str):
            object.__setattr__(
                self,
                "system_prompt_override",
                normalize_system_prompt_override(value),
            )


@dataclass(frozen=True, slots=True)
class PhotoIntent:
    enabled: bool = True
    route: str = "managed"
    delete_translated: bool = False
    base_url: str = field(default="http://127.0.0.1:11434/v1", repr=False)
    model: str = field(default="", repr=False)
    extra_body: dict[str, object] = field(default_factory=dict, repr=False)
    coordinates: str = "auto"
    gemini_fallback: str = "managed"

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("photo enabled must be a boolean")
        if self.route not in PHOTO_ROUTES:
            raise ValueError("unsupported photo route")
        if self.gemini_fallback not in PHOTO_GEMINI_FALLBACKS:
            raise ValueError("unsupported photo Gemini fallback")
        if not isinstance(self.delete_translated, bool):
            raise ValueError("photo delete_translated must be a boolean")


@dataclass(frozen=True, slots=True)
class ReadingsIntent:
    japanese_furigana: bool = False
    korean_romanization: bool = False
    mandarin_pinyin: bool = False


VOICE_INPUT_HANDS = ("left", "right")
VOICE_INPUT_SOUND_VOLUMES = tuple(range(0, 101, 10))


@dataclass(frozen=True, slots=True)
class VoiceInputIntent:
    enabled: bool = False
    hand: str = "left"
    sound_volume: int = 70
    sound_muted: bool = False
    haptics: bool = False
    guide_seen: bool = False

    def __post_init__(self) -> None:
        for name in ("enabled", "sound_muted", "haptics", "guide_seen"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"voice input {name} must be a boolean")
        if self.hand not in VOICE_INPUT_HANDS:
            raise ValueError("voice input hand must be left or right")
        if type(self.sound_volume) is not int or self.sound_volume not in VOICE_INPUT_SOUND_VOLUMES:
            raise ValueError("voice input sound volume must be 0..100 in steps of 10")


@dataclass(frozen=True, slots=True)
class UserIntentSettings:
    translation: TranslationIntent = field(default_factory=TranslationIntent)
    local_llm: LocalLLMIntent = field(default_factory=LocalLLMIntent)
    stt: STTIntent = field(default_factory=STTIntent)
    peer_stt: PeerSTTIntent = field(default_factory=PeerSTTIntent)
    languages: LanguageIntent = field(default_factory=LanguageIntent)
    audio: AudioIntent = field(default_factory=AudioIntent)
    desktop_audio: DesktopAudioIntent = field(default_factory=DesktopAudioIntent)
    overlay: OverlayIntent = field(default_factory=OverlayIntent)
    readings: ReadingsIntent = field(default_factory=ReadingsIntent)
    osc: OscIntent = field(default_factory=OscIntent)
    secrets: SecretsIntent = field(default_factory=SecretsIntent)
    ui: UiIntent = field(default_factory=UiIntent)
    clipboard: ClipboardIntent = field(default_factory=ClipboardIntent)
    peer_sharing: PeerSharingIntent = field(default_factory=PeerSharingIntent)
    integrated_context: IntegratedContextIntent = field(default_factory=IntegratedContextIntent)
    telemetry: TelemetryIntent = field(default_factory=TelemetryIntent)
    prompts: PromptIntent = field(default_factory=PromptIntent)
    photo: PhotoIntent = field(default_factory=PhotoIntent)
    presets: PresetSettings = field(default_factory=PresetSettings)
    voice_input: VoiceInputIntent = field(default_factory=VoiceInputIntent)


@dataclass(frozen=True, slots=True)
class ProviderVerificationEntry:
    status: str = "unknown"
    provider: str | None = None
    secret_key: str | None = None
    secret_revision: str | None = None
    secret_fingerprint: str | None = None
    verifier_context: dict[str, object] = field(default_factory=dict)
    verifier_evidence: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        status = str(self.status)
        if status not in _PROVIDER_VERIFICATION_STATUSES:
            raise ValueError(f"unsupported provider verification status: {self.status}")
        object.__setattr__(self, "status", status)
        if status == "unknown":
            object.__setattr__(self, "provider", None)
            object.__setattr__(self, "secret_key", None)
            object.__setattr__(self, "secret_revision", None)
            object.__setattr__(self, "secret_fingerprint", None)
            object.__setattr__(self, "verifier_context", {})
            object.__setattr__(self, "verifier_evidence", {})
            return

        provider = _required_provider_verification_string(self.provider, field_name="provider")
        secret_key = _required_provider_verification_string(
            self.secret_key,
            field_name="secret_key",
        )
        secret_revision = _optional_provider_verification_string(
            self.secret_revision,
            field_name="secret_revision",
        )
        secret_fingerprint = _optional_provider_verification_string(
            self.secret_fingerprint,
            field_name="secret_fingerprint",
        )
        verifier_context = _copy_provider_verification_metadata(self.verifier_context)
        if secret_revision is None and secret_fingerprint is None:
            raise ValueError(
                "provider verification evidence requires non-empty secret_revision or "
                "secret_fingerprint"
            )
        if not verifier_context:
            raise ValueError("provider verification evidence requires non-empty verifier_context")

        object.__setattr__(self, "provider", provider)
        object.__setattr__(
            self,
            "secret_key",
            secret_key,
        )
        object.__setattr__(
            self,
            "secret_revision",
            secret_revision,
        )
        object.__setattr__(
            self,
            "secret_fingerprint",
            secret_fingerprint,
        )
        object.__setattr__(
            self,
            "verifier_context",
            verifier_context,
        )
        object.__setattr__(
            self,
            "verifier_evidence",
            _copy_provider_verification_metadata(self.verifier_evidence),
        )


@dataclass(frozen=True, slots=True)
class ProviderVerificationState:
    deepgram: ProviderVerificationEntry = field(default_factory=ProviderVerificationEntry)
    gemini: ProviderVerificationEntry = field(default_factory=ProviderVerificationEntry)
    elevenlabs_scribe: ProviderVerificationEntry = field(default_factory=ProviderVerificationEntry)
    soniox: ProviderVerificationEntry = field(default_factory=ProviderVerificationEntry)
    openrouter: ProviderVerificationEntry = field(default_factory=ProviderVerificationEntry)
    openai: ProviderVerificationEntry = field(default_factory=ProviderVerificationEntry)
    deepseek: ProviderVerificationEntry = field(default_factory=ProviderVerificationEntry)
    alibaba_beijing: ProviderVerificationEntry = field(default_factory=ProviderVerificationEntry)
    alibaba_singapore: ProviderVerificationEntry = field(default_factory=ProviderVerificationEntry)


@dataclass(frozen=True, slots=True)
class ManagedConnectionState:
    installation_id: str = ""
    release_token: str | None = None
    release_token_expires_at: str | None = None
    verified_hardware_hash: str | None = None
    verified_hardware_hash_salt_version: int | None = None
    active_managed_credential_ref: str | None = None
    active_managed_expires_at: str | None = None
    founder_letter_seen_credential_ref: str | None = None
    local_managed_claim_sources: tuple[str, ...] = ()
    pending_delivery_ack_source: str | None = None
    pending_delivery_ack_delivery_id: str | None = None
    pending_delivery_ack_managed_credential_ref: str | None = None
    pending_delivery_ack_expires_at: str | None = None
    pending_managed_operation_id: str | None = None
    pending_managed_operation_source: str | None = None
    pending_managed_operation_installation_id: str | None = None
    pending_managed_operation_state: str | None = None

    def __post_init__(self) -> None:
        source = _normalize_optional_state_text(self.pending_delivery_ack_source)
        if source not in MANAGED_KEY_DELIVERY_ACK_SOURCES:
            source = None
        delivery_id = _normalize_optional_state_text(self.pending_delivery_ack_delivery_id)
        managed_credential_ref = _normalize_optional_state_text(
            self.pending_delivery_ack_managed_credential_ref
        )
        expires_at = _normalize_optional_state_text(self.pending_delivery_ack_expires_at)
        if source is None or delivery_id is None or managed_credential_ref is None:
            source = None
            delivery_id = None
            managed_credential_ref = None
            expires_at = None
        object.__setattr__(
            self,
            "local_managed_claim_sources",
            normalize_managed_claim_sources(self.local_managed_claim_sources),
        )
        object.__setattr__(self, "pending_delivery_ack_source", source)
        object.__setattr__(self, "pending_delivery_ack_delivery_id", delivery_id)
        object.__setattr__(
            self,
            "pending_delivery_ack_managed_credential_ref",
            managed_credential_ref,
        )
        object.__setattr__(self, "pending_delivery_ack_expires_at", expires_at)
        operation_id = _normalize_optional_state_text(self.pending_managed_operation_id)
        operation_source = _normalize_optional_state_text(self.pending_managed_operation_source)
        operation_installation_id = _normalize_optional_state_text(
            self.pending_managed_operation_installation_id
        )
        operation_state = _normalize_optional_state_text(self.pending_managed_operation_state)
        if (
            operation_id is None
            or not operation_id.startswith("ph-mop-v1_")
            or operation_source not in {"discord", "qq"}
            or operation_installation_id is None
            or (
                operation_state is not None
                and operation_state not in MANAGED_OPERATION_RECOGNIZED_STATES
            )
        ):
            operation_id = None
            operation_source = None
            operation_installation_id = None
            operation_state = None
        if operation_state not in MANAGED_OPERATION_RECOGNIZED_STATES:
            operation_state = None
        object.__setattr__(self, "pending_managed_operation_id", operation_id)
        object.__setattr__(self, "pending_managed_operation_source", operation_source)
        object.__setattr__(
            self, "pending_managed_operation_installation_id", operation_installation_id
        )
        object.__setattr__(self, "pending_managed_operation_state", operation_state)


@dataclass(frozen=True, slots=True)
class GithubStarPromptState:
    clicked: bool = False
    last_shown_at: str | None = None
    show_count: int = 0
    translation_success_observed: bool = False
    eligible_launch_count: int = 0


@dataclass(frozen=True, slots=True)
class PeerTranslationState:
    eula_accepted: bool = False


@dataclass(frozen=True, slots=True)
class PeerSharingState:
    notice_version: int = 0


@dataclass(frozen=True, slots=True)
class IntegratedContextState:
    bootstrapped: bool = False


@dataclass(frozen=True, slots=True)
class MainInputHintState:
    first_launch_completed: bool = False


@dataclass(frozen=True, slots=True)
class TelemetryOperationalState:
    anonymous_id: str | None = field(default_factory=new_anonymous_telemetry_identifier)
    last_sent_date_utc: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "anonymous_id", _normalize_telemetry_identifier(self.anonymous_id))
        object.__setattr__(
            self,
            "last_sent_date_utc",
            _normalize_telemetry_sent_date(self.last_sent_date_utc),
        )


@dataclass(frozen=True, slots=True)
class PersistedOperationalState:
    provider_verification: ProviderVerificationState = field(
        default_factory=ProviderVerificationState
    )
    managed_connection: ManagedConnectionState = field(default_factory=ManagedConnectionState)
    github_star_prompt: GithubStarPromptState = field(default_factory=GithubStarPromptState)
    peer_translation: PeerTranslationState = field(default_factory=PeerTranslationState)
    peer_sharing: PeerSharingState = field(default_factory=PeerSharingState)
    integrated_context: IntegratedContextState = field(default_factory=IntegratedContextState)
    main_input_hint: MainInputHintState = field(default_factory=MainInputHintState)
    telemetry: TelemetryOperationalState = field(default_factory=TelemetryOperationalState)


@dataclass(frozen=True, slots=True)
class AppSettingsVNext:
    settings_version: int = VNEXT_SETTINGS_SCHEMA_VERSION
    intent: UserIntentSettings = field(default_factory=UserIntentSettings)
    state: PersistedOperationalState = field(default_factory=PersistedOperationalState)
    compatibility_extensions: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "compatibility_extensions",
            _copy_compatibility_extensions(self.compatibility_extensions),
        )


def with_translation_runtime_policy(
    settings: AppSettingsVNext,
    policy: TranslationRuntimePolicy = FIXED_TRANSLATION_POLICY,
) -> AppSettingsVNext:
    return replace(
        settings,
        intent=replace(
            settings.intent,
            stt=replace(
                settings.intent.stt,
                low_latency_mode=policy.fast_translation_enabled,
            ),
            integrated_context=replace(
                settings.intent.integrated_context,
                enabled=policy.context_policy == "integrated_preferred",
            ),
        ),
    )


def with_capture_target(
    settings: AppSettingsVNext,
    capture_target: CaptureTargetIntent,
) -> AppSettingsVNext:
    if not isinstance(capture_target, CaptureTargetIntent):
        raise TypeError("capture target mutation requires CaptureTargetIntent")
    desktop_audio = settings.intent.desktop_audio
    output_device = desktop_audio.output_device
    if capture_target.kind == "default_output_device":
        output_device = ""
    elif capture_target.kind == "named_output_device":
        output_device = capture_target.device_name or ""
    return replace(
        settings,
        intent=replace(
            settings.intent,
            desktop_audio=replace(
                desktop_audio,
                output_device=output_device,
                capture_target=capture_target,
            ),
        ),
    )


def with_telemetry_enabled(
    settings: AppSettingsVNext,
    enabled: bool,
    *,
    identifier_factory: object = new_anonymous_telemetry_identifier,
) -> AppSettingsVNext:
    if not isinstance(enabled, bool):
        raise TypeError("telemetry enabled must be a boolean")
    current_state = settings.state.telemetry
    if not enabled:
        next_state = TelemetryOperationalState(anonymous_id=None)
    else:
        factory = (
            identifier_factory
            if callable(identifier_factory)
            else new_anonymous_telemetry_identifier
        )
        next_state = TelemetryOperationalState(
            anonymous_id=current_state.anonymous_id or str(factory()),
            last_sent_date_utc=current_state.last_sent_date_utc,
        )
    return replace(
        settings,
        intent=replace(settings.intent, telemetry=TelemetryIntent(enabled)),
        state=replace(settings.state, telemetry=next_state),
    )


__all__ = [
    "AppSettingsVNext",
    "AudioIntent",
    "CaptureTargetIntent",
    "ClipboardIntent",
    "CustomSTTIntent",
    "DeepgramSTTIntent",
    "DeepSeekTranslationIntent",
    "DesktopAudioIntent",
    "DesktopFletOverlayIntent",
    "DesktopFletOverlayPositionIntent",
    "DesktopFletOverlayVisualIntent",
    "GithubStarPromptState",
    "IntegratedContextIntent",
    "IntegratedContextState",
    "is_safe_compatibility_extension_key",
    "LanguageIntent",
    "LocalLLMIntent",
    "MainInputHintState",
    "ManagedConnectionState",
    "MANAGED_AUTH_CLAIM_SOURCE_DISCORD",
    "MANAGED_AUTH_CLAIM_SOURCE_QQ",
    "MANAGED_AUTH_CLAIM_SOURCES",
    "MANAGED_KEY_DELIVERY_ACK_SOURCES",
    "MANAGED_OPERATION_RECOGNIZED_STATES",
    "OscIntent",
    "OverlayIntent",
    "PeerSTTIntent",
    "PeerSharingIntent",
    "PeerSharingState",
    "PeerTranslationState",
    "PersistedOperationalState",
    "ProcessCaptureTargetIntent",
    "PhotoIntent",
    "PromptIntent",
    "ProviderVerificationEntry",
    "ProviderVerificationState",
    "QwenTranslationIntent",
    "ReadingsIntent",
    "RUNTIME_ONLY_LEGACY_SETTINGS_PATHS",
    "STTIntent",
    "SecretsIntent",
    "SonioxSTTIntent",
    "TranslationIntent",
    "TelemetryIntent",
    "TelemetryOperationalState",
    "UiIntent",
    "UserIntentSettings",
    "VNEXT_SETTINGS_SCHEMA_VERSION",
    "OSC_CONNECTION_MODES",
    "PHOTO_GEMINI_FALLBACKS",
    "PHOTO_ROUTES",
    "OSC_DEFAULT_HOST",
    "OSC_DEFAULT_RECEIVE_PORT",
    "OSC_DEFAULT_SEND_PORT",
    "with_capture_target",
    "with_telemetry_enabled",
    "with_translation_runtime_policy",
]
