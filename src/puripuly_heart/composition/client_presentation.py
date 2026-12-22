from __future__ import annotations

from collections.abc import Callable
from uuid import UUID

from puripuly_heart.app.message_catalog import known_message
from puripuly_heart.app.ports.client_messages import message
from puripuly_heart.app.services.client_state.alerts import AlertLog, error_alert
from puripuly_heart.app.services.client_state.conversation import LiveSpeech
from puripuly_heart.app.services.client_state.store import StateStore
from puripuly_heart.composition.headless_application import (
    HeadlessApplicationPresentation,
    _HeadlessDashboard,
)
from puripuly_heart.core.conversation_history import ConversationHistory
from puripuly_heart.core.readings import ReadingService
from puripuly_heart.domain.events import SelfTurnPresentation, UIEvent
from puripuly_heart.domain.models import Transcript
from puripuly_heart.ui.event_dispatch import (
    AppErrorEventDestination,
    AppHistoryEventDestination,
    UIEventBridge,
)


class _LiveDashboard(_HeadlessDashboard):
    def __init__(self, live: LiveSpeech) -> None:
        super().__init__()
        self._live = live

    def publish_transcript(
        self,
        text: str,
        *,
        language_code: str | None = None,
        debug_prefix: str | None = None,
        utterance_id: UUID | None = None,
    ) -> bool:
        self._live.show_transcript(text, language_code, utterance_id)
        return super().publish_transcript(text)

    def publish_translation(
        self,
        text: str,
        *,
        language_code: str | None = None,
        debug_prefix: str | None = None,
        utterance_id: UUID | None = None,
    ) -> bool:
        self._live.show_translation(text, language_code, utterance_id)
        return super().publish_translation(text)

    def publish_self_turn(self, snapshot: SelfTurnPresentation) -> bool:
        self._live.show_turn(snapshot)
        return super().publish_self_turn(snapshot)


class _AlertDestination(AppErrorEventDestination):
    def __init__(self, alerts: AlertLog, **callbacks: object) -> None:
        super().__init__(**callbacks)
        self._alerts = alerts

    def publish_error(self, text: str, *, payload: object | None, event: UIEvent) -> bool:
        shown = super().publish_error(text, payload=payload, event=event)
        if shown:
            content, diagnostic_id = error_alert(payload)
            self._alerts.add(content, tone="error", diagnostic_id=diagnostic_id)
        return shown


class _ClientEventBridge(UIEventBridge):
    def __init__(self, live: LiveSpeech, **destinations: object) -> None:
        super().__init__(**destinations)
        self._live = live

    async def _handle_event(self, event: UIEvent) -> None:
        self._live.channel = "peer" if event.channel == "peer" else "self"
        await super()._handle_event(event)


class ClientPresentation(HeadlessApplicationPresentation):
    def __init__(self) -> None:
        super().__init__()
        self.store = StateStore()
        self.alerts = AlertLog(self.store)
        self.live = LiveSpeech(self.store)
        self.history = ConversationHistory()
        self.dashboard = _LiveDashboard(self.live)
        self._changed: Callable[[str], None] | None = None
        self._mic_finals: Callable[[Transcript], None] | None = None
        self._founder_letter_due = False

    def mic_final_sink(self, transcript: Transcript) -> None:
        if self._mic_finals is not None:
            self._mic_finals(transcript)

    def observe_mic_finals(self, observer: Callable[[Transcript], None]) -> None:
        self._mic_finals = observer

    def connect(self, changed: Callable[[str], None]) -> None:
        self._changed = changed
        if self._founder_letter_due:
            changed("founder_letter")

    def _remember(self, key: str, value: object) -> None:
        super()._remember(key, value)
        if self._changed is not None:
            self._changed(key)

    def show_message(
        self, message_key: str, *, is_error: bool = False, **message_kwargs: object
    ) -> None:
        super().show_message(message_key, is_error=is_error, **message_kwargs)
        content = (
            message(message_key, **message_kwargs)
            if known_message(message_key)
            else message("error.unknown")
        )
        self.alerts.add(content, tone="error" if is_error else "info")

    def bind_conversation_history(self, runtime_logging: object) -> None:
        super().bind_conversation_history(runtime_logging)
        runtime_logging.set_conversation_history_observer(self.history.observe_conversation)

    def show_founder_letter_dialog(self) -> bool:
        self._founder_letter_due = True
        if self._changed is not None:
            self._changed("founder_letter")
        return True

    def create_ui_event_bridge(
        self,
        *,
        event_queue: object,
        runtime_logging: object,
        reading_service: ReadingService | None = None,
    ) -> UIEventBridge:
        app = self.application
        if app is None:
            raise RuntimeError("headless application is not attached")
        return _ClientEventBridge(
            self.live,
            event_queue=event_queue,
            runtime_logging=runtime_logging,
            dashboard_destination=self.dashboard,
            history_destination=AppHistoryEventDestination(None, self.history),
            error_destination=_AlertDestination(
                self.alerts,
                runtime_logging=runtime_logging,
                clear_managed_auth_pending=app.clear_managed_auth_pending_state,
                get_stt_state=lambda: app.state().stt_state,
            ),
            get_language_codes=app.get_event_language_codes,
            is_translation_enabled=lambda: app.state().translation_enabled,
            get_stt_state=lambda: app.state().stt_state,
            clear_managed_auth_pending=app.clear_managed_auth_pending_state,
            on_github_star_translation_success=(
                app.schedule_github_star_prompt_translation_success_observed
            ),
            on_overlay_state_changed=lambda **values: self._remember("overlay_state", values),
            reading_service=reading_service,
        )


__all__ = ["ClientPresentation"]
