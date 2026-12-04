from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
from puripuly_heart.config.voice_routing import (
    DirectVoiceLanguages,
    direct_voice_languages,
    uses_direct_voice,
)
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


@dataclass(slots=True)
class DirectVoiceRuntime:
    settings: Callable[[], AppSettingsVNext | None]
    enabled: Callable[[ChannelId], bool]
    secrets: SecretStore = field(repr=False)
    output: TranslationOutputProjectionOwner
    on_failure: Callable[[ChannelId, str, str], None]
    _key: str | None = field(default=None, init=False, repr=False)
    _key_loaded: bool = field(default=False, init=False)
    _active: dict[ChannelId, tuple[DirectVoiceLanguages, DirectVoiceChannel]] = field(
        default_factory=dict, init=False, repr=False
    )

    def selected(self, channel: ChannelId) -> bool:
        return uses_direct_voice(self.settings(), channel)

    def ready(self) -> bool:
        if not self._key_loaded:
            self._key_loaded = True
            try:
                self._key = _get_secret(
                    self.secrets, key="gemini_api_key", env_var="GEMINI_API_KEY"
                )
            except Exception:
                self._key = None
        return bool(self._key)

    def active(self, channel: ChannelId) -> bool:
        active = self._active.get(channel)
        return active is not None and active[1].active

    def credentials_changed(self) -> None:
        self._key_loaded = False
        self._key = None
        self.retire("self")
        self.retire("peer")

    def retire(self, channel: ChannelId) -> DirectVoiceChannel | None:
        active = self._active.pop(channel, None)
        if active is not None:
            active[1].retire()
            return active[1]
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
            if active is not None and active[0] != self._languages(channel):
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
        if not self.ready() or self._key is None:
            self.on_failure(channel, languages.targets[0], "credential_required")
            return None
        backend = GeminiLiveTranslateBackend(api_key=self._key)

        def is_current() -> bool:
            active = self._active.get(channel)
            return (
                session.active
                and active is not None
                and active[1] is session
                and self._languages(channel) == languages
            )

        async def publish(snapshot: DirectVoiceSnapshot) -> None:
            if is_current():
                await self.output.publish_direct_voice(snapshot, is_current=is_current)

        def on_failure(target: str, reason: DirectVoiceFailureReason) -> None:
            if is_current():
                self.on_failure(channel, target, reason)

        session = DirectVoiceChannel(
            channel=channel,
            source_language=languages.source,
            target_languages=languages.targets,
            open_session=backend.open_session,
            publish=publish,
            on_failure=on_failure,
        )
        self.retire(channel)
        self._active[channel] = (languages, session)
        return session
