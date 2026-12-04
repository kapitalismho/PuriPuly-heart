from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import UUID

from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
from puripuly_heart.config.voice_routing import (
    DirectVoiceCredentialStatus,
    DirectVoiceLanguages,
    direct_voice_languages,
    uses_direct_voice,
)
from puripuly_heart.core.language import get_language_info
from puripuly_heart.core.orchestrator.translation_output_projection import (
    TranslationOutputProjectionOwner,
)
from puripuly_heart.core.peer_capture import PeerCaptureSessionConfig
from puripuly_heart.core.runtime.direct_voice import (
    DirectVoiceChannel,
    DirectVoiceFailureReason,
    DirectVoiceSnapshot,
)
from puripuly_heart.core.self_capture import SelfCaptureSessionConfig
from puripuly_heart.core.storage.secrets import SecretStore
from puripuly_heart.domain.models import ChannelId
from puripuly_heart.providers.stt.gemini_live_translate import GeminiLiveTranslateBackend

from .wiring_secrets_factory import _get_secret


@dataclass(frozen=True, slots=True)
class DirectVoiceTargetFailure:
    target_language: str | None
    code: str
    action: str
    diagnostic_id: str


def direct_voice_failure_action(reason: str) -> str:
    if reason == "credential_required":
        return "set_gemini_api_key"
    if reason == "credential_read_failed":
        return "retry_gemini_credential_read"
    if reason == "cleanup_failed":
        return "retry_capture_stop"
    if reason in {"startup_failed", "transport_failed"}:
        return "check_gemini_connection_and_speak_again"
    return "speak_again"


@dataclass(slots=True)
class _ActiveVoice:
    languages: DirectVoiceLanguages
    session: DirectVoiceChannel
    failures: dict[str, DirectVoiceTargetFailure] = field(default_factory=dict)


@dataclass(slots=True)
class DirectVoiceRuntime:
    settings: Callable[[], AppSettingsVNext | None]
    enabled: Callable[[ChannelId], bool]
    secrets: SecretStore = field(repr=False)
    output: TranslationOutputProjectionOwner
    on_failure: Callable[[ChannelId, str | None, str], str]
    _key: str | None = field(default=None, init=False, repr=False)
    _credential_status: DirectVoiceCredentialStatus | None = field(default=None, init=False)
    _active: dict[ChannelId, _ActiveVoice] = field(default_factory=dict, init=False, repr=False)

    def selected(self, channel: ChannelId) -> bool:
        return uses_direct_voice(self.settings(), channel)

    def credential_status(self, *, retry_unknown: bool = False) -> DirectVoiceCredentialStatus:
        status = self._credential_status
        if status is None or (retry_unknown and status == "unknown"):
            try:
                self._key = _get_secret(
                    self.secrets, key="gemini_api_key", env_var="GEMINI_API_KEY"
                )
            except Exception:
                status = "unknown"
            else:
                status = "available" if self._key else "missing"
            self._credential_status = status
        return status

    def ready(self) -> bool:
        return self.credential_status() == "available"

    def retry_credential(self, channel: ChannelId) -> DirectVoiceCredentialStatus:
        status = self.credential_status(retry_unknown=True)
        if status == "unknown":
            settings = self.settings()
            if settings is not None:
                target = direct_voice_languages(settings, channel).targets[0]
                info = get_language_info(target)
                self.on_failure(
                    channel, info.code if info is not None else None, "credential_read_failed"
                )
        return status

    def active(self, channel: ChannelId) -> bool:
        active = self._active.get(channel)
        return active is not None and active.session.active

    def target_failures(self, channel: ChannelId) -> tuple[DirectVoiceTargetFailure, ...]:
        active = self._active.get(channel)
        if (
            active is None
            or not active.failures
            or not active.session.active
            or active.languages != self._languages(channel)
        ):
            return ()
        return tuple(active.failures.values())

    def credentials_changed(self) -> None:
        self._credential_status = None
        self._key = None
        self.retire("self")
        self.retire("peer")

    def retire(self, channel: ChannelId) -> DirectVoiceChannel | None:
        active = self._active.pop(channel, None)
        if active is not None:
            active.session.retire()
            return active.session
        return None

    def _languages(self, channel: ChannelId) -> DirectVoiceLanguages | None:
        settings = self.settings()
        if (
            settings is None
            or not uses_direct_voice(settings, channel)
            or not self.enabled(channel)
        ):
            return None
        return direct_voice_languages(settings, channel)

    def retire_obsolete(self) -> None:
        for channel in ("self", "peer"):
            active = self._active.get(channel)
            if active is not None and active.languages != self._languages(channel):
                self.retire(channel)

    def acquire(
        self, channel: ChannelId, config: SelfCaptureSessionConfig | PeerCaptureSessionConfig
    ) -> DirectVoiceChannel | None:
        languages = self._languages(channel)
        if languages is None or config.provider_signature != (
            GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
            languages,
        ):
            return None
        status = self.retry_credential(channel)
        if status != "available" or self._key is None:
            if status == "missing":
                info = get_language_info(languages.targets[0])
                self.on_failure(
                    channel, info.code if info is not None else None, "credential_required"
                )
            return None
        backend = GeminiLiveTranslateBackend(api_key=self._key)

        def is_current() -> bool:
            active = self._active.get(channel)
            return (
                session.active
                and active is not None
                and active.session is session
                and self._languages(channel) == languages
            )

        async def publish(snapshot: DirectVoiceSnapshot) -> None:
            if is_current():
                await self.output.publish_direct_voice(snapshot, is_current=is_current)

        def reserve_turn(utterance_id: UUID, predecessor_id: UUID | None = None) -> None:
            if is_current():
                self.output.reserve_direct_voice(
                    channel, utterance_id, predecessor_id=predecessor_id
                )

        def on_failure(target: str, reason: DirectVoiceFailureReason) -> None:
            current = is_current()
            if not current and reason != "cleanup_failed":
                return
            info = get_language_info(target)
            target_code = info.code if info is not None else None
            diagnostic_id = self.on_failure(channel, target_code, reason)
            if not current:
                return
            binding.failures[target] = DirectVoiceTargetFailure(
                target_language=target_code,
                code=f"gemini_live_translate.{reason}",
                action=direct_voice_failure_action(reason),
                diagnostic_id=diagnostic_id,
            )

        def on_target_progress(target: str) -> None:
            if target in binding.failures and is_current():
                binding.failures.pop(target)

        session = DirectVoiceChannel(
            channel=channel,
            source_language=languages.source,
            target_languages=languages.targets,
            open_session=backend.open_session,
            publish=publish,
            on_failure=on_failure,
            reserve_turn=reserve_turn,
            reserve_continuation=reserve_turn,
            on_target_progress=on_target_progress,
        )
        self.retire(channel)
        binding = _ActiveVoice(languages, session)
        self._active[channel] = binding
        return session
