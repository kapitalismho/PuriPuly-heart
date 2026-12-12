from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Protocol
from uuid import UUID

from puripuly_heart.core.conversation_history import ConversationHistory
from puripuly_heart.core.diagnostic_validation import (
    DIAGNOSTIC_REDACTION_MARKER,
    DIAGNOSTIC_SINK_DASHBOARD,
    DIAGNOSTIC_VALIDATION_STATUS_ACCEPTED,
    redact_diagnostics_for_sink,
    redact_message_params_for_sink,
    redact_text_for_sink,
    redact_user_message_ref_for_sink,
)
from puripuly_heart.core.diagnostics import emit_failure, exception_diagnostics
from puripuly_heart.core.error_messages import sanitize_legacy_raw_user_visible_error_text
from puripuly_heart.core.messages import ErrorDiagnostics, UserErrorReport, UserMessageRef
from puripuly_heart.core.openrouter.managed_openrouter_release import (
    ManagedOpenRouterUserFacingError,
)
from puripuly_heart.core.readings import ReadingService, ReadingSignature, ReadingSubscription
from puripuly_heart.domain.events import SelfTurnPresentation, STTSessionState, UIEvent, UIEventType
from puripuly_heart.domain.models import OSCMessage, Transcript, Translation
from puripuly_heart.domain.readings import ReadingContext
from puripuly_heart.ui.event_mapping import map_ui_event
from puripuly_heart.ui.event_projection import (
    CaptionReadingUpdate,
    EventProjectionContext,
    EventProjectionService,
    HistoryProjection,
    TranslationAppliedDiagnostic,
)
from puripuly_heart.ui.i18n import localize_user_message_ref, t

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _DashboardReading:
    update: CaptionReadingUpdate
    context: ReadingContext
    is_current: Callable[[], bool] | None
    signature: ReadingSignature | None
    subscription: ReadingSubscription | None = None


_RAW_STRING_ERROR_DEPRECATION_DIAGNOSTIC = (
    "[UIEventBridge] Deprecated raw string error payload sanitized for user-visible sinks"
)


class DashboardEventDestination(Protocol):
    def publish_transcript(
        self,
        text: str,
        *,
        language_code: str | None = None,
        debug_prefix: str | None = None,
        utterance_id: UUID | None = None,
        reading_eligible: bool = False,
    ) -> bool | None: ...

    def publish_translation(
        self,
        text: str,
        *,
        language_code: str | None = None,
        debug_prefix: str | None = None,
        utterance_id: UUID | None = None,
        reading_eligible: bool = False,
    ) -> bool | None: ...

    def publish_self_turn(
        self,
        snapshot: SelfTurnPresentation,
        *,
        source_reading_eligible: bool = False,
        translation_reading_eligible: bool = False,
    ) -> bool | None: ...

    def apply_caption_reading(self, update: CaptionReadingUpdate) -> None: ...

    def publish_error(self, text: str) -> None: ...


class HistoryEventDestination(Protocol):
    def append_entry(
        self,
        source: str,
        text: str,
        *,
        translated: bool = False,
        language_code: str | None = None,
    ) -> None: ...

    def publish_self_turn(self, snapshot: SelfTurnPresentation, *, source: str) -> None: ...

    def publish_peer_caption(self, history: HistoryProjection) -> None: ...


class ErrorEventDestination(Protocol):
    def publish_error(
        self,
        text: str,
        *,
        payload: object | None,
        event: UIEvent,
    ) -> bool: ...


class RuntimeLoggingPort(Protocol):

    def emit_basic(self, message: str, *, level: int = logging.INFO) -> None: ...

    def emit_diagnostic(self, message: str, *, level: int = logging.INFO) -> bool: ...


class AppDashboardEventDestination:
    def __init__(self, dashboard: object | None) -> None:
        self._dashboard = dashboard

    def publish_transcript(
        self,
        text: str,
        *,
        language_code: str | None = None,
        debug_prefix: str | None = None,
        utterance_id: UUID | None = None,
        reading_eligible: bool = False,
    ) -> bool:
        dashboard = self._dashboard
        if dashboard is None:
            return False
        dashboard.set_display_text(
            text,
            language_code=language_code,
            debug_prefix=debug_prefix,
            utterance_id=utterance_id,
            reading_eligible=reading_eligible,
        )
        return True

    def publish_translation(
        self,
        text: str,
        *,
        language_code: str | None = None,
        debug_prefix: str | None = None,
        utterance_id: UUID | None = None,
        reading_eligible: bool = False,
    ) -> bool:
        dashboard = self._dashboard
        if dashboard is None:
            return False
        dashboard.set_display_translation_text(
            text,
            language_code=language_code,
            debug_prefix=debug_prefix,
            utterance_id=utterance_id,
            reading_eligible=reading_eligible,
        )
        return True

    def publish_self_turn(
        self,
        snapshot: SelfTurnPresentation,
        *,
        source_reading_eligible: bool = False,
        translation_reading_eligible: bool = False,
    ) -> bool:
        if self._dashboard is None:
            return False
        self._dashboard.set_self_turn(
            snapshot,
            source_reading_eligible=source_reading_eligible,
            translation_reading_eligible=translation_reading_eligible,
        )
        return True

    def apply_caption_reading(self, update: CaptionReadingUpdate) -> None:
        if self._dashboard is not None:
            self._dashboard.apply_caption_reading(update)

    def publish_error(self, text: str) -> None:
        dashboard = self._dashboard
        if dashboard is not None:
            dashboard.set_display_text(text, is_error=True)


class AppHistoryEventDestination:
    def __init__(
        self,
        append_history_entry: object | None,
        conversation_history: ConversationHistory | None = None,
    ) -> None:
        self._append_history_entry = append_history_entry
        self._conversation_history = conversation_history

    def bind_readings(self, service: ReadingService | None) -> None:
        if self._conversation_history is not None:
            self._conversation_history.bind_readings(service)

    def refresh_readings(self) -> None:
        if self._conversation_history is not None:
            self._conversation_history.refresh_readings()

    def append_entry(
        self,
        source: str,
        text: str,
        *,
        translated: bool = False,
        language_code: str | None = None,
    ) -> None:
        if callable(self._append_history_entry):
            self._append_history_entry(
                source, text, translated=translated, language_code=language_code
            )

    def publish_self_turn(self, snapshot: SelfTurnPresentation, *, source: str) -> None:
        if self._conversation_history is not None:
            self._conversation_history.update_self_turn(snapshot, source=source)

    def publish_peer_caption(self, history: HistoryProjection) -> None:
        if self._conversation_history is not None:
            self._conversation_history.append_conversation_record(
                source=history.source,
                channel="peer",
                utterance_id=str(history.utterance_id),
                source_text=None if history.translated else history.text,
                translated_text=history.text if history.translated else None,
                source_language=None if history.translated else history.language_code,
                target_language=history.language_code if history.translated else None,
                target_index=0 if history.translated else None,
                peer_caption_revision=history.peer_caption_revision,
                reading_context=history.reading_context,
            )


class AppErrorEventDestination:
    def __init__(
        self,
        *,
        runtime_logging: RuntimeLoggingPort | None,
        clear_managed_auth_pending: object | None = None,
        get_stt_state: object | None = None,
    ) -> None:
        self._runtime_logging = runtime_logging
        self._clear_managed_auth_pending = clear_managed_auth_pending
        self._get_stt_state = get_stt_state

    def publish_error(
        self,
        text: str,
        *,
        payload: object | None,
        event: UIEvent,
    ) -> bool:
        self._emit_runtime_error_log(text, runtime_log_handled=event.runtime_log_handled)
        if _is_legacy_raw_error_payload(payload):
            self._emit_legacy_raw_payload_deprecation_diagnostic()
        if _is_managed_openrouter_error_payload(payload):
            self._clear_managed_auth_pending_state()
        return self._should_display_dashboard_error(text)

    def _emit_runtime_error_log(self, text: str, *, runtime_log_handled: bool) -> None:
        try:
            if self._runtime_logging is not None:
                if not runtime_log_handled:
                    self._runtime_logging.emit_basic(text, level=logging.ERROR)
            else:
                logger.error(text)
        except Exception:
            logger.error("A user interface operation failed.")

    def _emit_legacy_raw_payload_deprecation_diagnostic(self) -> None:
        emit_diagnostic = getattr(self._runtime_logging, "emit_diagnostic", None)
        if not callable(emit_diagnostic):
            return
        with contextlib.suppress(Exception):
            emit_diagnostic(_RAW_STRING_ERROR_DEPRECATION_DIAGNOSTIC, level=logging.WARNING)

    def _clear_managed_auth_pending_state(self) -> None:
        if callable(self._clear_managed_auth_pending):
            with contextlib.suppress(Exception):
                self._clear_managed_auth_pending()

    def _should_display_dashboard_error(self, text: str) -> bool:
        stt_state = self._get_stt_state() if callable(self._get_stt_state) else None
        msg_lower = text.lower()
        return not (
            "soniox" in msg_lower
            and "400" in msg_lower
            and stt_state in (STTSessionState.DRAINING, STTSessionState.DISCONNECTED)
        )


def _localized_error_event_text(payload: object | None) -> str:
    sink = DIAGNOSTIC_SINK_DASHBOARD
    if isinstance(payload, ManagedOpenRouterUserFacingError):
        return t(
            payload.message_key,
            **redact_message_params_for_sink(_safe_i18n_params(payload.message_kwargs), sink),
        )
    if isinstance(payload, UserErrorReport):
        with contextlib.suppress(Exception):
            redact_diagnostics_for_sink(payload.diagnostics, sink)
        return localize_user_message_ref(redact_user_message_ref_for_sink(payload.message, sink))
    if isinstance(payload, UserMessageRef):
        return localize_user_message_ref(redact_user_message_ref_for_sink(payload, sink))
    if payload is None:
        return t("error.unknown")
    redaction = redact_text_for_sink(str(payload), sink)
    if redaction.status == DIAGNOSTIC_VALIDATION_STATUS_ACCEPTED and redaction.text is not None:
        legacy_text = redaction.text
    else:
        legacy_text = DIAGNOSTIC_REDACTION_MARKER
    return sanitize_legacy_raw_user_visible_error_text(legacy_text) or t("error.unknown")


def _safe_i18n_params(params: Mapping[str, object]) -> dict[str, object]:
    safe_params: dict[str, object] = {}
    for key, value in params.items():
        if not isinstance(key, str) or len(key) > 64:
            continue
        if value is None or isinstance(value, str | int | float | bool):
            safe_params[key] = value
    return safe_params


def _is_managed_openrouter_error_payload(payload: object | None) -> bool:
    if isinstance(payload, ManagedOpenRouterUserFacingError):
        return True
    if isinstance(payload, UserErrorReport):
        return _is_managed_openrouter_message(payload.message)
    if isinstance(payload, UserMessageRef):
        return _is_managed_openrouter_message(payload)
    return False


def _is_legacy_raw_error_payload(payload: object | None) -> bool:
    return payload is not None and not isinstance(
        payload,
        ManagedOpenRouterUserFacingError | UserErrorReport | UserMessageRef,
    )


def _is_managed_openrouter_message(message: UserMessageRef) -> bool:
    return message.key.startswith("managed_release.")


class UIEventBridge:
    def __init__(
        self,
        *,
        event_queue: asyncio.Queue[UIEvent],
        runtime_logging: RuntimeLoggingPort | None = None,
        dashboard_destination: DashboardEventDestination,
        history_destination: HistoryEventDestination,
        error_destination: ErrorEventDestination | None = None,
        get_language_codes: object | None = None,
        is_translation_enabled: object | None = None,
        get_stt_state: object | None = None,
        clear_managed_auth_pending: object | None = None,
        on_github_star_translation_success: object | None = None,
        on_overlay_state_changed: object | None = None,
        on_error_presented: object | None = None,
        reading_service: ReadingService | None = None,
    ):
        self.event_queue = event_queue
        self.runtime_logging = runtime_logging
        self._get_language_codes_callback = get_language_codes
        self._is_translation_enabled_callback = is_translation_enabled
        self._github_star_translation_success_callback = on_github_star_translation_success
        self._overlay_state_changed_callback = on_overlay_state_changed
        self._error_presented_callback = on_error_presented
        self.dashboard_destination = dashboard_destination
        self.history_destination = history_destination
        self.error_destination = error_destination or AppErrorEventDestination(
            runtime_logging=runtime_logging,
            clear_managed_auth_pending=clear_managed_auth_pending,
            get_stt_state=get_stt_state,
        )
        self.projection_service = EventProjectionService()
        self._running = False
        self._closed = False
        self._started = asyncio.Event()
        self.presentation_observer_failure: ErrorDiagnostics | None = None
        self._reading_service = reading_service
        self._reading_rows: dict[bool, _DashboardReading] = {}
        if reading_service is not None and isinstance(
            history_destination, AppHistoryEventDestination
        ):
            history_destination.bind_readings(reading_service)

    def _forget_reading(self, translated: bool) -> None:
        row = self._reading_rows.pop(translated, None)
        if row is not None and row.subscription is not None:
            row.subscription.cancel()

    def _request_reading(
        self,
        update: CaptionReadingUpdate,
        context: ReadingContext,
        is_current: Callable[[], bool] | None,
    ) -> None:
        service = self._reading_service
        if service is None:
            return
        translated = update.translated
        self._forget_reading(translated)
        signature = service.signature(update.text, context) if update.eligible else None
        row = self._reading_rows[translated] = _DashboardReading(
            update, context, is_current, signature
        )
        if signature is None:
            return

        def ready(result):
            current = self._reading_rows.get(translated)
            if (
                not self._closed
                and current is row
                and signature == service.signature(update.text, context)
                and (is_current is None or is_current())
            ):
                row.update = replace(update, annotation=result)
                row.subscription = None
                self.dashboard_destination.apply_caption_reading(row.update)

        row.subscription = service.subscribe(update.text, context, ready)

    def refresh_readings(self) -> None:
        if self._closed:
            return
        if isinstance(self.history_destination, AppHistoryEventDestination):
            self.history_destination.refresh_readings()
        for row in tuple(self._reading_rows.values()):
            update = row.update
            if row.is_current is not None and not row.is_current():
                self._forget_reading(update.translated)
                continue
            signature = self._reading_service.signature(update.text, row.context)
            if signature == row.signature:
                if signature is not None and row.subscription is None and update.annotation is None:
                    self._request_reading(update, row.context, row.is_current)
                continue
            update = replace(update, eligible=signature is not None, annotation=None)
            self.dashboard_destination.apply_caption_reading(update)
            self._request_reading(update, row.context, row.is_current)

    def _get_language_codes(self) -> tuple[str | None, str | None]:
        if callable(self._get_language_codes_callback):
            source_language, target_language = self._get_language_codes_callback()
            return source_language, target_language
        return None, None

    def _translation_enabled(self) -> bool:
        if callable(self._is_translation_enabled_callback):
            return bool(self._is_translation_enabled_callback())
        return False

    def _projection_context(
        self, event: UIEvent, *, include_translation_enabled: bool = False
    ) -> EventProjectionContext:
        if event.channel == "peer":
            if isinstance(event.payload, Transcript):
                return EventProjectionContext(source_language=event.transcript_language)
            if isinstance(event.payload, Translation):
                return EventProjectionContext(target_language=event.payload.target_language)
        source_lang, target_lang = self._get_language_codes()
        return EventProjectionContext(
            source_language=source_lang,
            target_language=target_lang,
            translation_enabled=include_translation_enabled and self._translation_enabled(),
        )

    def _emit_dashboard_translation_applied_diagnostic(
        self,
        *,
        diagnostic: TranslationAppliedDiagnostic,
    ) -> None:
        if self.runtime_logging is None:
            return
        message = (
            "[Diagnostic][UIEventBridge] dashboard_translation_applied "
            f"utterance_id={diagnostic.utterance_id} "
            f"channel={diagnostic.channel} "
            f"source_label={json.dumps(diagnostic.source_label, ensure_ascii=False)} "
            f"dashboard_target_language={diagnostic.dashboard_target_language} "
            f"translation_target_language={diagnostic.translation_target_language} "
            f"text_len={diagnostic.text_len}"
        )
        with contextlib.suppress(Exception):
            self.runtime_logging.emit_diagnostic(message)

    def _schedule_github_star_prompt_translation_success(self, translation: Translation) -> None:
        if not translation.text.strip():
            return
        if not callable(self._github_star_translation_success_callback):
            return
        with contextlib.suppress(Exception):
            self._github_star_translation_success_callback()

    def report_overlay_state(
        self,
        state: str,
        *,
        failure_reason: str | None = None,
    ) -> None:
        if callable(self._overlay_state_changed_callback):
            self._overlay_state_changed_callback(state=state, failure_reason=failure_reason)

    async def run(self) -> None:
        self._running = True
        self._started.set()
        logger.info("UI Event Bridge started")
        try:
            while self._running and not self._closed:
                event = await self.event_queue.get()
                try:
                    await self._handle_event(event)
                except Exception as exc:
                    self._record_output_failure(event, "dashboard", exc)
                finally:
                    self.event_queue.task_done()
        except asyncio.CancelledError:
            logger.info("UI Event Bridge cancelled")
            raise
        finally:
            self._running = False

    @staticmethod
    def _record_output_failure(event: UIEvent, destination: str, exception: Exception) -> None:
        fields = {"destination": destination}
        if event.utterance_id is not None:
            fields["publication_id"] = str(event.utterance_id)
        emit_failure(
            logger,
            ErrorDiagnostics(
                component="output_runtime",
                operation="publish",
                code="destination_publish_failed",
                category="lifecycle",
                visibility="basic",
                content_policy="metadata_only",
                status_code=None,
                retry_after_ms=None,
                fields=fields,
                channel=event.channel,
                turn_id=str(event.utterance_id) if event.utterance_id else None,
                operation_id=event.operation_id,
                request_id=event.request_id,
            ),
            disposition="degraded",
            stage="ui_event_delivery",
            exception=exception,
        )

    async def wait_started(self) -> None:
        await self._started.wait()

    def close(self) -> None:
        self._closed = True
        self._running = False
        for translated in (True, False):
            self._forget_reading(translated)
        if self._reading_service is not None and isinstance(
            self.history_destination, AppHistoryEventDestination
        ):
            self.history_destination.bind_readings(None)
        self.projection_service.close()

    async def _handle_event(self, event: UIEvent) -> None:
        if self._closed:
            return
        authority = getattr(event, "delivery_authority", None)
        if authority is not None and not authority.claim_delivery():
            return
        if event.type is UIEventType.DIRECT_VOICE_UPDATED:
            if isinstance(event.payload, SelfTurnPresentation) and (
                authority is None or authority.claim_presentation()
            ):
                try:
                    self.dashboard_destination.publish_self_turn(event.payload)
                    if self._reading_service is not None:
                        self._forget_reading(False)
                        self._forget_reading(True)
                except Exception as exc:
                    self._record_output_failure(event, "dashboard", exc)
            return
        mapped = map_ui_event(event)
        if mapped is None:
            return

        if mapped.kind == "self_turn":
            projection = self.projection_service.project(mapped, EventProjectionContext())
            snapshot = projection.self_turn
            if snapshot is None:
                return
            try:
                self.history_destination.publish_self_turn(snapshot, source=mapped.source or "Mic")
            except Exception as exc:
                self._record_output_failure(event, "conversation_feed", exc)
            if (
                authority is None or authority.claim_presentation()
            ) and self.projection_service.claim_current_turn(snapshot):
                try:
                    finalized = (
                        self._reading_service is not None
                        and snapshot.source_closed
                        and snapshot.status not in ("expired", "cancelled")
                    )
                    target = snapshot.targets[0] if snapshot.targets else None
                    translated = None
                    if (
                        finalized
                        and target is not None
                        and target.status == "ready"
                        and target.source_revision == snapshot.source_revision
                    ):
                        translated = target.translation
                    target_context = (
                        ReadingContext(target_language=target.target_language)
                        if translated is not None
                        else None
                    )
                    source_eligible = finalized and self._reading_service.eligible(
                        snapshot.source_text, snapshot.reading_context
                    )
                    translation_eligible = (
                        translated is not None
                        and self._reading_service.eligible(translated.text, target_context)
                    )
                    self.dashboard_destination.publish_self_turn(
                        snapshot,
                        source_reading_eligible=source_eligible,
                        translation_reading_eligible=translation_eligible,
                    )
                    if self._reading_service is not None:
                        self._forget_reading(False)
                        self._forget_reading(True)
                        if finalized:
                            self._request_reading(
                                CaptionReadingUpdate(
                                    snapshot.utterance_id,
                                    snapshot.source_text,
                                    False,
                                    None,
                                    snapshot.revision,
                                    None,
                                    source_eligible,
                                ),
                                snapshot.reading_context,
                                None if authority is None else authority.is_current,
                            )
                            if translated is not None:
                                self._request_reading(
                                    CaptionReadingUpdate(
                                        snapshot.utterance_id,
                                        translated.text,
                                        True,
                                        target.target_language,
                                        snapshot.revision,
                                        None,
                                        translation_eligible,
                                    ),
                                    target_context,
                                    None if authority is None else authority.is_current,
                                )
                except Exception as exc:
                    self._record_output_failure(event, "dashboard", exc)
            return

        if mapped.kind == "transcript":
            projection = self.projection_service.project(mapped, self._projection_context(event))
            if projection.transcript is None:
                return
            transcript_projection = projection.transcript
            if authority is None or authority.claim_presentation():
                try:
                    final_source = (
                        self._reading_service is not None
                        and mapped.transcript_kind == "final"
                        and transcript_projection.utterance_id is not None
                    )
                    eligible = final_source and self._reading_service.eligible(
                        transcript_projection.text, mapped.payload.reading_context
                    )
                    self.dashboard_destination.publish_transcript(
                        transcript_projection.text,
                        language_code=transcript_projection.language_code,
                        debug_prefix=transcript_projection.debug_prefix,
                        utterance_id=transcript_projection.utterance_id,
                        reading_eligible=eligible,
                    )
                    if self._reading_service is not None:
                        self._forget_reading(False)
                        previous_translation = self._reading_rows.get(True)
                        if previous_translation and (
                            previous_translation.update.utterance_id
                            != transcript_projection.utterance_id
                            or previous_translation.update.revision != mapped.peer_caption_revision
                        ):
                            self._forget_reading(True)
                        if final_source:
                            self._request_reading(
                                CaptionReadingUpdate(
                                    transcript_projection.utterance_id,
                                    transcript_projection.text,
                                    False,
                                    None,
                                    mapped.peer_caption_revision,
                                    None,
                                    eligible,
                                ),
                                mapped.payload.reading_context,
                                None if authority is None else authority.is_current,
                            )
                except Exception as exc:
                    self._record_output_failure(event, "dashboard", exc)
            for history in projection.history:
                try:
                    if history.peer_caption_revision > 0:
                        self.history_destination.publish_peer_caption(history)
                    else:
                        self.history_destination.append_entry(
                            history.source,
                            history.text,
                            translated=history.translated,
                            language_code=history.language_code,
                        )
                except Exception as exc:
                    self._record_output_failure(event, "conversation_feed", exc)
            return

        if mapped.kind == "translation":
            projection = self.projection_service.project(mapped, self._projection_context(event))
            if projection.translation is None:
                return
            translation_projection = projection.translation
            dashboard_published = False
            if authority is None or authority.claim_presentation():
                try:
                    language = mapped.payload.reading_target_language
                    context = ReadingContext(target_language=language or "")
                    eligible = (
                        self._reading_service is not None
                        and translation_projection.utterance_id is not None
                        and self._reading_service.eligible(translation_projection.text, context)
                    )
                    dashboard_published = self.dashboard_destination.publish_translation(
                        translation_projection.text,
                        language_code=translation_projection.language_code,
                        debug_prefix=translation_projection.debug_prefix,
                        utterance_id=translation_projection.utterance_id,
                        reading_eligible=eligible,
                    )
                    if (
                        self._reading_service is not None
                        and dashboard_published is not False
                        and translation_projection.utterance_id is not None
                    ):
                        self._request_reading(
                            CaptionReadingUpdate(
                                translation_projection.utterance_id,
                                translation_projection.text,
                                True,
                                language,
                                mapped.peer_caption_revision,
                                None,
                                eligible,
                            ),
                            context,
                            None if authority is None else authority.is_current,
                        )
                except Exception as exc:
                    dashboard_published = False
                    self._record_output_failure(event, "dashboard", exc)
            if dashboard_published is not False and projection.translation_diagnostic is not None:
                self._emit_dashboard_translation_applied_diagnostic(
                    diagnostic=projection.translation_diagnostic,
                )
            for history in projection.history:
                try:
                    if history.peer_caption_revision > 0:
                        self.history_destination.publish_peer_caption(history)
                    else:
                        self.history_destination.append_entry(
                            history.source,
                            history.text,
                            translated=history.translated,
                            language_code=history.language_code,
                        )
                except Exception as exc:
                    self._record_output_failure(event, "conversation_feed", exc)
            if isinstance(mapped.payload, Translation):
                self._schedule_github_star_prompt_translation_success(mapped.payload)
            return

        if mapped.kind == "osc" and isinstance(mapped.payload, OSCMessage):
            projection = self.projection_service.project(
                mapped, self._projection_context(event, include_translation_enabled=True)
            )
            self.history_destination.append_entry(
                "VRChat",
                mapped.payload.text,
                language_code=projection.osc_history_language_code,
            )
            return

        if mapped.kind == "error":
            self._handle_error_event(event)

    def _handle_error_event(self, event: UIEvent) -> None:
        payload = event.payload
        text = _localized_error_event_text(payload)
        destination_payload = payload
        destination_event = event
        if _is_legacy_raw_error_payload(payload):
            destination_payload = text
            destination_event = replace(event, payload=destination_payload)
        if self.error_destination.publish_error(
            text,
            payload=destination_payload,
            event=destination_event,
        ):
            authority = event.delivery_authority
            if authority is None or authority.claim_presentation():
                self.dashboard_destination.publish_error(text)
                self._forget_reading(False)
                self._forget_reading(True)
                self._notify_error_presented(text, payload)

    def _notify_error_presented(self, text: str, payload: object | None) -> None:
        if not isinstance(payload, UserErrorReport) or not callable(self._error_presented_callback):
            return
        try:
            self._error_presented_callback(text, payload.diagnostics.diagnostic_id)
        except Exception as exc:
            original = payload.diagnostics
            diagnostics = replace(
                exception_diagnostics(
                    exc,
                    component="ui_application",
                    operation="error_presented",
                    code="ui_boundary_failed",
                ),
                cause_id=original.diagnostic_id,
                operation_id=original.operation_id,
                request_id=original.request_id,
                turn_id=original.turn_id,
                channel=original.channel,
            )
            self.presentation_observer_failure = diagnostics
            emit_failure(
                logger,
                diagnostics,
                severity="warning",
                disposition="degraded",
                stage="error_presented",
            )
