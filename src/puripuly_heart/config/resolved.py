from __future__ import annotations

import ntpath
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, cast

RuntimeChannel: TypeAlias = Literal["self", "peer"]
RUNTIME_CHANNEL_SELF: Final[RuntimeChannel] = "self"
RUNTIME_CHANNEL_PEER: Final[RuntimeChannel] = "peer"
RUNTIME_CHANNELS: Final[tuple[RuntimeChannel, ...]] = (
    RUNTIME_CHANNEL_SELF,
    RUNTIME_CHANNEL_PEER,
)
VAD_ONSET_MIN: Final = 0.10
VAD_ONSET_MAX: Final = 1.00
VAD_EXIT_OFFSET: Final = 0.10


def is_valid_vad_onset_threshold(value: float) -> bool:
    return VAD_ONSET_MIN <= value <= VAD_ONSET_MAX


def normalize_legacy_vad_onset_threshold(value: float) -> float:
    return VAD_ONSET_MIN if 0.0 <= value < VAD_ONSET_MIN else value


def vad_exit_threshold(onset_threshold: float) -> float:
    return max(VAD_ONSET_MIN, onset_threshold - VAD_EXIT_OFFSET)


CredentialSource: TypeAlias = Literal["none", "secret_store", "managed"]
CREDENTIAL_SOURCE_NONE: Final[CredentialSource] = "none"
CREDENTIAL_SOURCE_SECRET_STORE: Final[CredentialSource] = "secret_store"
CREDENTIAL_SOURCE_MANAGED: Final[CredentialSource] = "managed"
CREDENTIAL_SOURCES: Final[tuple[CredentialSource, ...]] = (
    CREDENTIAL_SOURCE_NONE,
    CREDENTIAL_SOURCE_SECRET_STORE,
    CREDENTIAL_SOURCE_MANAGED,
)

ResolvedFeatureState: TypeAlias = Literal["enabled", "disabled"]
RESOLVED_FEATURE_ENABLED: Final[ResolvedFeatureState] = "enabled"
RESOLVED_FEATURE_DISABLED: Final[ResolvedFeatureState] = "disabled"
RESOLVED_FEATURE_STATES: Final[tuple[ResolvedFeatureState, ...]] = (
    RESOLVED_FEATURE_ENABLED,
    RESOLVED_FEATURE_DISABLED,
)

OverlayTarget: TypeAlias = Literal["steamvr", "desktop"]
OVERLAY_TARGET_STEAMVR: Final[OverlayTarget] = "steamvr"
OVERLAY_TARGET_DESKTOP: Final[OverlayTarget] = "desktop"
OVERLAY_TARGETS: Final[tuple[OverlayTarget, ...]] = (
    OVERLAY_TARGET_STEAMVR,
    OVERLAY_TARGET_DESKTOP,
)

ResolvedScalar: TypeAlias = str | int | float | bool | None
ResolvedOptionValue: TypeAlias = (
    ResolvedScalar | tuple["ResolvedOptionValue", ...] | Mapping[str, "ResolvedOptionValue"]
)

_RAW_SECRET_BEARING_OPTION_NAMES: Final = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth_token",
        "authorization",
        "bearer_token",
        "client_secret",
        "credential_value",
        "headers",
        "id_token",
        "managed_private_key",
        "password",
        "private_key",
        "refresh_token",
        "secret",
        "secret_value",
        "session_token",
        "token",
        "token_value",
    }
)
_DISCORD_BASENAME_BY_CHANNEL: Final[dict[str, str]] = {
    "stable": "Discord.exe",
    "ptb": "DiscordPTB.exe",
    "canary": "DiscordCanary.exe",
}
_DISCORD_BASENAMES_CASEFOLDED: Final[frozenset[str]] = frozenset(
    basename.casefold() for basename in _DISCORD_BASENAME_BY_CHANNEL.values()
)


def _empty_options() -> Mapping[str, ResolvedOptionValue]:
    return MappingProxyType({})


def _no_credential() -> ResolvedCredentialRequirement:
    return ResolvedCredentialRequirement(
        source=CREDENTIAL_SOURCE_NONE,
        required=False,
        reference=None,
    )


def _ensure_known_value(value: str, allowed: tuple[str, ...], *, field_name: str) -> None:
    if value not in allowed:
        raise ValueError(f"{field_name} must be one of {', '.join(allowed)}")


def _ensure_not_secret_bearing_name(name: str) -> None:
    normalized_name = name.strip().lower().replace("-", "_")
    if normalized_name in _RAW_SECRET_BEARING_OPTION_NAMES:
        raise ValueError(f"secret-bearing option name is not allowed: {name}")


def _freeze_option_mapping(values: Mapping[str, object]) -> Mapping[str, ResolvedOptionValue]:
    frozen: dict[str, ResolvedOptionValue] = {}
    for key, value in values.items():
        if not isinstance(key, str):
            raise ValueError("resolved option keys must be strings")
        _ensure_not_secret_bearing_name(key)
        frozen[key] = _freeze_option_value(value)
    return MappingProxyType(frozen)


def _freeze_option_value(value: object) -> ResolvedOptionValue:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Mapping):
        return _freeze_option_mapping(cast(Mapping[str, object], value))
    if isinstance(value, tuple | list):
        return tuple(_freeze_option_value(item) for item in value)
    raise TypeError("resolved option values must be scalars, mappings, lists, or tuples")


def _freeze_custom_terms(values: Mapping[str, object]) -> Mapping[str, tuple[str, ...]]:
    frozen: dict[str, tuple[str, ...]] = {}
    for language, terms in values.items():
        if not isinstance(language, str):
            raise ValueError("custom_terms keys must be strings")
        if isinstance(terms, str) or not isinstance(terms, tuple | list):
            raise ValueError("custom_terms values must be lists or tuples of strings")
        if not all(isinstance(term, str) for term in terms):
            raise ValueError("custom_terms values must contain only strings")
        frozen[language] = tuple(terms)
    return MappingProxyType(frozen)


@dataclass(frozen=True, slots=True)
class ResolvedCredentialRequirement:
    source: CredentialSource
    required: bool
    reference: str | None

    def __post_init__(self) -> None:
        _ensure_known_value(self.source, CREDENTIAL_SOURCES, field_name="source")
        if self.source == CREDENTIAL_SOURCE_NONE:
            if self.required or self.reference is not None:
                raise ValueError("none credential source cannot require a credential reference")
            return
        if self.required and not self.reference:
            raise ValueError("required credential sources must provide an adapter lookup reference")


@dataclass(frozen=True, slots=True)
class ResolvedLLMTarget:
    provider: str
    model: str
    models: tuple[str, ...] = ()
    credential: ResolvedCredentialRequirement = field(default_factory=_no_credential)
    base_url: str | None = None
    service_endpoint: str | None = None
    region: str | None = None
    routing_mode: str | None = None
    provider_routing: str | None = None
    provider_options: Mapping[str, ResolvedOptionValue] = field(default_factory=_empty_options)

    def __post_init__(self) -> None:
        models = tuple(self.models) if self.models else (self.model,)
        if not models or any(not model for model in models):
            raise ValueError("models must contain non-empty model identifiers")
        if models[0] != self.model:
            raise ValueError("model must match the first models entry")
        object.__setattr__(self, "models", models)
        object.__setattr__(self, "provider_options", _freeze_option_mapping(self.provider_options))


@dataclass(frozen=True, slots=True)
class ResolvedLLMFallbackPlan:
    target: ResolvedLLMTarget
    timeout_ms: int = 1300
    loser_grace_ms: int = 50
    force_managed_wrapper: bool = False
    start_on_primary_error: bool = True

    def __post_init__(self) -> None:
        if self.timeout_ms < 0:
            raise ValueError("timeout_ms must be >= 0")
        if self.loser_grace_ms < 0:
            raise ValueError("loser_grace_ms must be >= 0")

    @property
    def start_after_ms(self) -> int:
        return self.timeout_ms


@dataclass(frozen=True, slots=True)
class ResolvedLLMAttemptPlan:
    target: ResolvedLLMTarget
    start_after_ms: int = 0
    start_on_primary_error: bool = False
    start_after_attempt_index: int | None = None
    start_after_attempt_ms: int = 0
    start_on_retryable_errors_from: tuple[int, ...] = ()
    promote_route: str | None = None
    primary_retry: bool = False

    def __post_init__(self) -> None:
        if self.start_after_ms < 0:
            raise ValueError("start_after_ms must be >= 0")
        if self.start_after_attempt_index is not None and self.start_after_attempt_index < 0:
            raise ValueError("start_after_attempt_index must be >= 0")
        if self.start_after_attempt_ms < 0:
            raise ValueError("start_after_attempt_ms must be >= 0")
        triggers = tuple(self.start_on_retryable_errors_from)
        if any(
            not isinstance(index, int) or isinstance(index, bool) or index < 0 for index in triggers
        ):
            raise ValueError("start_on_retryable_errors_from must contain non-negative indices")
        object.__setattr__(self, "start_on_retryable_errors_from", triggers)
        if self.promote_route is not None:
            if not isinstance(self.promote_route, str) or not self.promote_route.strip():
                raise ValueError("promote_route must be a non-empty route name")
            object.__setattr__(self, "promote_route", self.promote_route.strip())


@dataclass(frozen=True, slots=True)
class ResolvedLLMRouteState:
    name: str
    attempts: tuple[ResolvedLLMAttemptPlan, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("route state name must be non-empty")
        attempts = tuple(self.attempts)
        if not attempts:
            raise ValueError("route state must contain at least one attempt")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "attempts", attempts)


@dataclass(frozen=True, slots=True)
class ResolvedLLMRoutePlan:
    states: tuple[ResolvedLLMRouteState, ...] = ()
    cooldown_ms: int = 3_600_000
    probe_window_ms: int = 1_300
    verify_first: bool = False
    prefer_window_ms: int = 0
    failures_to_switch: int = 1

    def __post_init__(self) -> None:
        states = tuple(self.states)
        if not states:
            raise ValueError("route plan must contain at least one state")
        names = [state.name for state in states]
        if len(set(names)) != len(names):
            raise ValueError("route state names must be unique")
        if self.cooldown_ms < 0:
            raise ValueError("cooldown_ms must be >= 0")
        if self.probe_window_ms < 0:
            raise ValueError("probe_window_ms must be >= 0")
        known = set(names)
        for state in states:
            attempt_count = len(state.attempts)
            for index, attempt in enumerate(state.attempts):
                if attempt.start_after_attempt_index is not None:
                    anchor = attempt.start_after_attempt_index
                    if anchor >= attempt_count or anchor >= index:
                        raise ValueError("route attempt delay anchor must be an earlier attempt")
                if any(
                    trigger >= attempt_count for trigger in attempt.start_on_retryable_errors_from
                ):
                    raise ValueError("route error trigger index is out of range")
                if attempt.promote_route is not None and attempt.promote_route not in known:
                    raise ValueError("route promotion target is unknown")
        object.__setattr__(self, "states", states)


@dataclass(frozen=True, slots=True)
class ResolvedLLMConfig:
    primary: ResolvedLLMTarget
    fallback: ResolvedLLMFallbackPlan | None = None
    attempts: tuple[ResolvedLLMAttemptPlan, ...] = ()
    loser_grace_ms: int = 50
    concurrency_limit: int = 10
    route_plan: ResolvedLLMRoutePlan | None = None

    def __post_init__(self) -> None:
        if self.loser_grace_ms < 0:
            raise ValueError("loser_grace_ms must be >= 0")
        if self.concurrency_limit <= 0:
            raise ValueError("concurrency_limit must be > 0")
        attempts = tuple(self.attempts)
        if not attempts:
            if self.route_plan is not None:
                attempts = self.route_plan.states[0].attempts
            else:
                attempts = (ResolvedLLMAttemptPlan(target=self.primary),)
                if self.fallback is not None:
                    attempts += (
                        ResolvedLLMAttemptPlan(
                            target=self.fallback.target,
                            start_after_ms=self.fallback.timeout_ms,
                            start_on_primary_error=self.fallback.start_on_primary_error,
                        ),
                    )
        if attempts[0].target != self.primary:
            raise ValueError("the first LLM attempt must be the primary target")
        if self.route_plan is not None:
            if self.route_plan.states[0].attempts[0].target != self.primary:
                raise ValueError("the first route state must start with the primary target")
        object.__setattr__(self, "attempts", attempts)

    @property
    def provider(self) -> str:
        return self.primary.provider

    @property
    def model(self) -> str:
        return self.primary.model

    @property
    def credential(self) -> ResolvedCredentialRequirement:
        return self.primary.credential

    @property
    def base_url(self) -> str | None:
        return self.primary.base_url

    @property
    def service_endpoint(self) -> str | None:
        return self.primary.service_endpoint

    @property
    def region(self) -> str | None:
        return self.primary.region

    @property
    def routing_mode(self) -> str | None:
        return self.primary.routing_mode

    @property
    def provider_routing(self) -> str | None:
        return self.primary.provider_routing

    @property
    def provider_options(self) -> Mapping[str, ResolvedOptionValue]:
        return self.primary.provider_options


@dataclass(frozen=True, slots=True)
class ResolvedSTTConfig:
    channel: RuntimeChannel
    source_language: str
    provider: str
    model: str | None
    endpoint: str | None
    region: str | None
    credential: ResolvedCredentialRequirement
    input_host_api: str | None
    input_device: str | None
    output_device: str | None
    sample_rate_hz: int
    channels: int
    ring_buffer_ms: int
    drain_timeout_s: float
    vad_speech_threshold: float
    vad_hangover_ms: int
    vad_pre_roll_ms: int
    low_latency_enabled: bool
    low_latency_merge_gap_ms: int
    low_latency_spec_retry_max: int
    custom_vocabulary_enabled: bool
    custom_terms: Mapping[str, tuple[str, ...]]
    provider_options: Mapping[str, ResolvedOptionValue]
    source_mode: Literal["manual", "auto"] = "manual"

    def __post_init__(self) -> None:
        _ensure_known_value(self.channel, RUNTIME_CHANNELS, field_name="channel")
        _ensure_known_value(self.source_mode, ("manual", "auto"), field_name="source_mode")
        if not isinstance(self.source_language, str) or not self.source_language.strip():
            raise ValueError("source_language must be non-empty")
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be > 0")
        if self.channels <= 0:
            raise ValueError("channels must be > 0")
        if self.ring_buffer_ms <= 0:
            raise ValueError("ring_buffer_ms must be > 0")
        if self.drain_timeout_s <= 0:
            raise ValueError("drain_timeout_s must be > 0")
        if not is_valid_vad_onset_threshold(self.vad_speech_threshold):
            raise ValueError(
                f"vad_speech_threshold must be in {VAD_ONSET_MIN:.2f}..{VAD_ONSET_MAX:.2f}"
            )
        if self.vad_hangover_ms < 0:
            raise ValueError("vad_hangover_ms must be >= 0")
        if self.vad_pre_roll_ms < 0:
            raise ValueError("vad_pre_roll_ms must be >= 0")
        if self.low_latency_merge_gap_ms < 0:
            raise ValueError("low_latency_merge_gap_ms must be >= 0")
        if self.low_latency_spec_retry_max < 0:
            raise ValueError("low_latency_spec_retry_max must be >= 0")
        object.__setattr__(self, "custom_terms", _freeze_custom_terms(self.custom_terms))
        object.__setattr__(self, "provider_options", _freeze_option_mapping(self.provider_options))


@dataclass(frozen=True, slots=True)
class ResolvedDesktopAudioCaptureTarget:
    kind: Literal["default_output_device", "named_output_device", "process"]
    device_name: str | None = None
    process_kind: Literal["generic_executable", "vrchat", "discord"] | None = None
    executable_identity: str | None = None
    discord_channel: str | None = None
    executable_basename: str | None = None

    def __post_init__(self) -> None:
        if self.kind == "default_output_device":
            if any(
                value is not None
                for value in (
                    self.device_name,
                    self.process_kind,
                    self.executable_identity,
                    self.discord_channel,
                    self.executable_basename,
                )
            ):
                raise ValueError("default output target cannot include device or process data")
            return
        if self.kind == "named_output_device":
            if not isinstance(self.device_name, str) or not self.device_name.strip():
                raise ValueError("named output target requires a device name")
            if any(
                value is not None
                for value in (
                    self.process_kind,
                    self.executable_identity,
                    self.discord_channel,
                    self.executable_basename,
                )
            ):
                raise ValueError("named output target cannot include process data")
            return
        if self.kind != "process" or self.device_name is not None:
            raise ValueError("process target requires a process identity")
        if self.process_kind == "generic_executable":
            _require_resolved_executable_identity(self.executable_identity)
            if (
                ntpath.basename(self.executable_identity).casefold()
                in _DISCORD_BASENAMES_CASEFOLDED
            ):
                raise ValueError("generic process target cannot identify Discord")
            if self.discord_channel is not None or self.executable_basename is not None:
                raise ValueError("generic process target cannot include Discord identity")
            return
        if self.process_kind == "vrchat":
            _require_resolved_executable_identity(self.executable_identity)
            if ntpath.basename(self.executable_identity).casefold() != "vrchat.exe":
                raise ValueError("VRChat process target must identify VRChat.exe")
            if self.discord_channel is not None or self.executable_basename is not None:
                raise ValueError("VRChat process target cannot include Discord identity")
            return
        if self.process_kind == "discord":
            if self.executable_identity is not None:
                raise ValueError("Discord process target cannot include an executable identity")
            if not isinstance(self.discord_channel, str):
                raise ValueError("Discord process target requires a channel")
            channel = self.discord_channel.strip().casefold()
            if channel not in _DISCORD_BASENAME_BY_CHANNEL:
                raise ValueError("Discord process target has an unsupported channel")
            if self.discord_channel != channel:
                raise ValueError("Discord process target channel must be canonical")
            if self.executable_basename != _DISCORD_BASENAME_BY_CHANNEL[channel]:
                raise ValueError("Discord process target basename does not match its channel")
            return
        raise ValueError("process target has an unsupported process kind")


def _require_resolved_executable_identity(value: object) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError("process target requires an executable identity")
    normalized = ntpath.normcase(ntpath.normpath(value))
    if (
        value != normalized
        or not _is_drive_qualified_absolute_windows_path(value)
        or not ntpath.basename(value).casefold().endswith(".exe")
    ):
        raise ValueError(
            "process target executable identity must be a normalized absolute executable path"
        )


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


@dataclass(frozen=True, slots=True)
class ResolvedOverlayConfig:
    enabled: bool
    target: OverlayTarget
    show_translation: bool
    show_peer_original: bool
    calibration: Mapping[str, ResolvedOptionValue]
    desktop_overlay_options: Mapping[str, ResolvedOptionValue]
    vr_compatibility_mode: bool = False

    def __post_init__(self) -> None:
        _ensure_known_value(self.target, OVERLAY_TARGETS, field_name="target")
        object.__setattr__(self, "calibration", _freeze_option_mapping(self.calibration))
        object.__setattr__(
            self,
            "desktop_overlay_options",
            _freeze_option_mapping(self.desktop_overlay_options),
        )


@dataclass(frozen=True, slots=True)
class ResolvedRuntimePolicy:
    translation: ResolvedFeatureState
    peer_translation: ResolvedFeatureState
    integrated_context: ResolvedFeatureState
    clipboard_auto_translate: ResolvedFeatureState
    llm_concurrency_limit: int
    policy_options: Mapping[str, ResolvedOptionValue]

    def __post_init__(self) -> None:
        _ensure_known_value(self.translation, RESOLVED_FEATURE_STATES, field_name="translation")
        _ensure_known_value(
            self.peer_translation,
            RESOLVED_FEATURE_STATES,
            field_name="peer_translation",
        )
        _ensure_known_value(
            self.integrated_context,
            RESOLVED_FEATURE_STATES,
            field_name="integrated_context",
        )
        _ensure_known_value(
            self.clipboard_auto_translate,
            RESOLVED_FEATURE_STATES,
            field_name="clipboard_auto_translate",
        )
        if self.llm_concurrency_limit <= 0:
            raise ValueError("llm_concurrency_limit must be > 0")
        object.__setattr__(self, "policy_options", _freeze_option_mapping(self.policy_options))


__all__ = [
    "CREDENTIAL_SOURCE_MANAGED",
    "CREDENTIAL_SOURCE_NONE",
    "CREDENTIAL_SOURCE_SECRET_STORE",
    "CREDENTIAL_SOURCES",
    "CredentialSource",
    "OVERLAY_TARGET_DESKTOP",
    "OVERLAY_TARGET_STEAMVR",
    "OVERLAY_TARGETS",
    "OverlayTarget",
    "RESOLVED_FEATURE_DISABLED",
    "RESOLVED_FEATURE_ENABLED",
    "RESOLVED_FEATURE_STATES",
    "RUNTIME_CHANNEL_PEER",
    "RUNTIME_CHANNEL_SELF",
    "RUNTIME_CHANNELS",
    "ResolvedCredentialRequirement",
    "ResolvedDesktopAudioCaptureTarget",
    "ResolvedFeatureState",
    "ResolvedLLMAttemptPlan",
    "ResolvedLLMConfig",
    "ResolvedLLMFallbackPlan",
    "ResolvedLLMRoutePlan",
    "ResolvedLLMRouteState",
    "ResolvedLLMTarget",
    "ResolvedOptionValue",
    "ResolvedOverlayConfig",
    "ResolvedRuntimePolicy",
    "ResolvedSTTConfig",
    "ResolvedScalar",
    "RuntimeChannel",
    "VAD_EXIT_OFFSET",
    "VAD_ONSET_MAX",
    "VAD_ONSET_MIN",
    "is_valid_vad_onset_threshold",
    "normalize_legacy_vad_onset_threshold",
    "vad_exit_threshold",
]
