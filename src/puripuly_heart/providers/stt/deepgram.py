"""Deepgram Realtime STT Backend using the official SDK.

WebSocket-based Speech-to-Text using Deepgram's nova-3 model.
Uses the official deepgram-sdk with manual KeepAlive messages (every 5 seconds)
to prevent the 10-second timeout (NET-0001 error).
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, Callable, Sequence

from puripuly_heart.core.audio.format import AudioCaptureSpan
from puripuly_heart.core.diagnostics import emit_failure, sanitize_diagnostic_fields
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.speech_boundary import SpeechBoundaryReason
from puripuly_heart.core.stt.backend import (
    LEGACY_STT_SESSION_PROJECTION,
    STTBackend,
    STTBackendSession,
    STTBackendTranscriptEvent,
    STTNativeProvenance,
    STTProviderTurnIdentity,
    STTProviderTurnRequest,
    STTProviderTurnTerminal,
    STTProviderTurnUpdate,
    STTSessionProjection,
)
from puripuly_heart.core.stt.diagnostics import (
    recognition_cleanup_failure,
    recognition_failure_diagnostics,
    retryable_transport_failure,
)
from puripuly_heart.core.stt.session_projection import STTSessionEventProjection
from puripuly_heart.providers.stt.sdk_network import DEEPGRAM_FAILURE_CATEGORIES

logger = logging.getLogger(__name__)
_DEEPGRAM_KEYTERM_MODEL = "nova-3"


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def _sdk_failure(error: object, *, close: bool = False) -> BaseException:
    status = _field(error, "status_code")
    if type(status) is not int or not 100 <= status <= 599:
        status = None
    if isinstance(error, BaseException):
        failure = error
    elif status is not None:
        from deepgram.core.api_error import ApiError

        failure = ApiError(status_code=status, body="Deepgram transport failed")
    else:
        failure = RuntimeError("Deepgram transport failed")
    diagnostics = recognition_failure_diagnostics(
        failure,
        provider="deepgram",
        channel=None,
        operation="receive",
        reason=(
            "deepgram_connection_closed"
            if close
            else (
                "deepgram_protocol_failed"
                if isinstance(failure, json.JSONDecodeError)
                else "deepgram_transport_error"
            )
        ),
    )
    code = _field(error, "code") or _field(error, "variant")
    native = _field(error, "err_code") or (_field(error, "reason") if close else code)
    fields, rejected = sanitize_diagnostic_fields(
        {
            key: value
            for key, value in {
                "deepgram_code": native,
                "ws_close_code" if close else "provider_code": code,
                "provider_request_id": _field(error, "request_id"),
            }.items()
            if value is not None
        }
    )
    category = diagnostics.category
    if isinstance(native, str):
        category = DEEPGRAM_FAILURE_CATEGORIES.get(native, category)
    failure.failure_diagnostics = replace(
        diagnostics,
        category=category,
        status_code=status if status is not None else diagnostics.status_code,
        fields={**diagnostics.fields, **fields},
        rejected_fields=diagnostics.rejected_fields + rejected,
    )
    return failure


@dataclass(slots=True)
class DeepgramRealtimeSTTBackend(STTBackend):
    """Deepgram Realtime STT Backend using the official SDK."""

    api_key: str | Callable[[], str] = field(repr=False)
    language: str  # Required: passed from wiring.py via get_deepgram_language()
    model: str = "nova-3"
    sample_rate_hz: int = 16000
    connect_timeout_s: float = 5.0
    keyterms: Sequence[str] = ()
    stream_label: str | None = None
    drain_timeout_s: float = 1.5

    async def resolve_api_key(self) -> str:
        key = await run_owned_thread_call(self.api_key) if callable(self.api_key) else self.api_key
        if not key:
            raise ValueError("api_key must be non-empty")
        return key

    async def validate_configuration(self) -> None:
        await self.resolve_api_key()

    async def open_session(
        self,
        *,
        projection: STTSessionProjection = LEGACY_STT_SESSION_PROJECTION,
    ) -> STTBackendSession:
        if self.sample_rate_hz not in (8000, 16000):
            raise ValueError("sample_rate_hz must be 8000 or 16000")
        if self.connect_timeout_s <= 0:
            raise ValueError("connect_timeout_s must be > 0")
        if self.drain_timeout_s <= 0:
            raise ValueError("drain_timeout_s must be > 0")

        session = _DeepgramSDKSession(
            api_key=await self.resolve_api_key(),
            model=self.model,
            language=self.language,
            sample_rate_hz=self.sample_rate_hz,
            connect_timeout_s=self.connect_timeout_s,
            keyterms=list(self.keyterms),
            stream_label=self.stream_label,
            drain_timeout_s=self.drain_timeout_s,
            projection=projection,
        )
        await session.start()
        return session

    @staticmethod
    async def verify_api_key(api_key: str) -> bool:
        if not api_key:
            return False

        from puripuly_heart.core import network_clients

        def _check():
            with network_clients.external_client(timeout=5, follow_redirects=True) as client:
                response = client.get(
                    "https://api.deepgram.com/v1/projects",
                    headers={"Authorization": f"Token {api_key}"},
                )
                response.raise_for_status()
                return response.status_code == 200

        return await asyncio.to_thread(_check)


_STOP = object()
_FINALIZE = object()
_CLOSE_STREAM = object()


@dataclass(frozen=True, slots=True)
class _AudioWrite:
    payload: bytes | object
    completion: asyncio.Future[None]


@dataclass(slots=True)
class _DeepgramSDKSession(STTBackendSession):

    api_key: str = field(repr=False)
    model: str
    language: str
    sample_rate_hz: int
    connect_timeout_s: float
    keyterms: list[str]
    stream_label: str | None = None
    drain_timeout_s: float = 1.5
    projection: STTSessionProjection = LEGACY_STT_SESSION_PROJECTION

    _event_projection: STTSessionEventProjection = field(init=False, repr=False)
    _audio_q: asyncio.Queue[bytes | object | _AudioWrite] = field(init=False, repr=False)
    _run_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _send_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _recv_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _keepalive_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _abort_transport: Callable[[], None] | None = field(init=False, default=None, repr=False)
    _send_lock: asyncio.Lock = field(init=False, default_factory=asyncio.Lock, repr=False)
    _stopped: bool = field(init=False, default=False)
    _close_deadline: float | None = field(init=False, default=None, repr=False)
    _connected: asyncio.Event = field(init=False, default_factory=asyncio.Event, repr=False)
    _startup_done: asyncio.Event = field(init=False, default_factory=asyncio.Event, repr=False)
    _startup_error: BaseException | None = field(init=False, default=None, repr=False)
    _error_reported: bool = field(init=False, default=False, repr=False)
    _scoped_fragments: list[str] = field(init=False, default_factory=list, repr=False)
    _scoped_provenance: list[STTNativeProvenance] = field(
        init=False, default_factory=list, repr=False
    )
    _scoped_close_sent: bool = field(init=False, default=False, repr=False)
    _close_summary: bool = field(init=False, default=False, repr=False)
    _close_written: bool = field(init=False, default=False, repr=False)
    _scoped_drain_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _drain_tasks: set[asyncio.Task[None]] = field(init=False, default_factory=set, repr=False)
    _failure_diagnostics: ErrorDiagnostics | None = field(init=False, default=None, repr=False)
    _cleanup_error: BaseException | None = field(init=False, default=None, repr=False)
    cleanup_diagnostics: ErrorDiagnostics | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self._event_projection = STTSessionEventProjection(self.projection)
        self._audio_q = asyncio.Queue(maxsize=258)

    def _supports_keyterms(self) -> bool:
        return self.model.strip().lower() == _DEEPGRAM_KEYTERM_MODEL

    def _build_transcript_event(self, result: Any) -> STTBackendTranscriptEvent | None:
        message_type = _field(result, "type")
        if message_type != "Results" and (message_type is not None or isinstance(result, dict)):
            return None
        speech_final = _field(result, "speech_final")
        is_final = _field(result, "is_final")
        metadata = _field(result, "metadata")
        from_finalize = bool(_field(result, "from_finalize") or _field(metadata, "from_finalize"))
        channel = _field(result, "channel")
        alternatives = _field(channel, "alternatives")
        if message_type == "Results" and (channel is None or alternatives is None):
            raise ValueError("deepgram result shape invalid")
        if alternatives:
            alternative = alternatives[0]
            raw_transcript = _field(alternative, "transcript")
            if raw_transcript is None:
                raw_transcript = ""
            if not isinstance(raw_transcript, str):
                raise TypeError("deepgram transcript shape invalid")
        elif from_finalize:
            raw_transcript = ""
        else:
            return None
        transcript = raw_transcript.strip()
        request_id = _field(metadata, "request_id")
        provenance = STTNativeProvenance(
            native_request_id=str(request_id) if request_id is not None else None,
            barrier="finalize_ack" if from_finalize else None,
            from_finalize=from_finalize,
        )
        if self._event_projection.is_scoped:
            self._handle_scoped_result(
                self._event_projection.active_identity,
                raw_transcript,
                bool(is_final),
                from_finalize,
                provenance,
            )
        if self._event_projection.is_scoped or not (is_final or speech_final or from_finalize):
            return None
        if not transcript:
            return STTBackendTranscriptEvent(text="", is_final=True)
        return STTBackendTranscriptEvent(text=transcript, is_final=True)

    def _handle_scoped_result(
        self,
        identity: STTProviderTurnIdentity | None,
        text: str,
        is_final: bool,
        from_finalize: bool,
        provenance: STTNativeProvenance,
    ) -> None:
        if identity is None:
            if is_final or from_finalize:
                self._event_projection.end_epoch(
                    orderly=False,
                    reason="deepgram_idle_result",
                )
            return
        if not self._event_projection.is_current(identity):
            return
        if is_final and text:
            self._scoped_fragments.append(text)
            self._scoped_provenance.append(provenance)
            sequence = self._event_projection.next_update_sequence(identity)
            if sequence is not None:
                self._event_projection.put_update(
                    STTProviderTurnUpdate(
                        identity=identity,
                        sequence=sequence,
                        stability="stable",
                        assembly="append",
                        text=text,
                        provenance=provenance,
                        observed_at=asyncio.get_running_loop().time(),
                    )
                )
        if self._event_projection.channel == "peer" and not from_finalize:
            sequence = self._event_projection.next_update_sequence(identity)
            if sequence is not None:
                self._event_projection.put_update(
                    STTProviderTurnUpdate(
                        identity=identity,
                        sequence=sequence,
                        stability="provisional",
                        assembly="replace",
                        text=" ".join(self._scoped_fragments + ([] if is_final else [text])),
                        provenance=provenance,
                        observed_at=asyncio.get_running_loop().time(),
                    )
                )
        if from_finalize:
            if not self._event_projection.sealed:
                self._terminalize_scoped(
                    provenance=provenance,
                    epoch_disposition="retire",
                    degraded_reason="deepgram_finalize_ack_before_seal",
                    empty_is_success=False,
                )
                return
            self._terminalize_scoped(
                provenance=provenance,
                epoch_disposition="retire" if self._scoped_close_sent else "reuse",
            )

    def _terminalize_scoped(
        self,
        *,
        provenance: STTNativeProvenance | None = None,
        epoch_disposition: str,
        failure_retryable: bool = False,
        degraded_reason: str | None = None,
        empty_is_success: bool = True,
        failure_diagnostics: ErrorDiagnostics | None = None,
    ) -> None:
        identity = self._event_projection.active_identity
        if identity is None:
            return
        if provenance is not None:
            self._scoped_provenance.append(provenance)
        task = self._scoped_drain_task
        self._scoped_drain_task = None
        if task is not None and task is not asyncio.current_task():
            task.cancel()
        text = "".join(self._scoped_fragments)
        if degraded_reason is not None and text:
            outcome = "degraded"
            authority = "degraded"
        elif degraded_reason is not None and not empty_is_success:
            outcome = "failed"
            authority = "none"
        else:
            outcome = "final" if text else "empty"
            authority = "authoritative"
        if outcome in {"failed", "degraded"} and failure_diagnostics is None:
            failure_diagnostics = recognition_failure_diagnostics(
                None,
                provider="deepgram",
                channel=self._event_projection.channel or self.stream_label or "unknown",
                operation="seal",
                reason=degraded_reason or "deepgram_transport_error",
                identity=identity,
            )
        self._event_projection.terminal(
            STTProviderTurnTerminal(
                identity=identity,
                outcome=outcome,
                text=text,
                text_authority=authority,
                failure_reason=degraded_reason,
                epoch_disposition=epoch_disposition,
                failure_retryable=failure_retryable,
                provenance=tuple(self._scoped_provenance),
                failure_diagnostics=failure_diagnostics,
            )
        )
        self._scoped_fragments.clear()
        self._scoped_provenance.clear()

    def _scoped_transport_end(
        self, orderly: bool, reason: str, exception: BaseException | None = None
    ) -> None:
        diagnostics = (
            None
            if orderly
            else recognition_failure_diagnostics(
                exception,
                provider="deepgram",
                channel=self._event_projection.channel or self.stream_label or "unknown",
                operation={
                    "deepgram_protocol_failed": "protocol",
                    "deepgram_write_failed": "send",
                    "deepgram_keepalive_failed": "send",
                }.get(reason, "receive"),
                reason=reason,
                identity=self._event_projection.active_identity,
            )
        )
        if diagnostics is not None and self._failure_diagnostics is None:
            self._failure_diagnostics = diagnostics
        identity = self._event_projection.active_identity
        provider_turn_id = identity.provider_turn_id if identity is not None else None
        if identity is not None:
            if (
                orderly
                and self._scoped_close_sent
                and self._event_projection.sealed
                and (not self.projection.command or (self._close_written and self._close_summary))
            ):
                self._terminalize_scoped(
                    epoch_disposition="retire",
                    empty_is_success=True,
                )
            else:
                self._terminalize_scoped(
                    epoch_disposition="retire",
                    degraded_reason=reason,
                    empty_is_success=False,
                    failure_diagnostics=diagnostics,
                    failure_retryable=retryable_transport_failure(exception),
                )
        self._event_projection.end_epoch(
            orderly=orderly,
            reason=reason,
            provider_turn_id=provider_turn_id,
            failure_retryable=retryable_transport_failure(exception),
            failure_diagnostics=diagnostics,
        )

    async def _emit_test_final(
        self,
        *,
        text: str,
    ) -> None:
        self._event_projection.put_legacy(
            STTBackendTranscriptEvent(
                text=text,
                is_final=True,
            )
        )

    async def start(self) -> None:
        self._run_task = asyncio.create_task(self._run(), name="deepgram-sdk")
        try:
            try:
                await asyncio.wait_for(self._startup_done.wait(), self.connect_timeout_s)
            except TimeoutError as cause:
                exc = RuntimeError("Deepgram SDK connection timeout")
                self._report_error(exc)
                raise exc from cause
            if self._startup_error is not None:
                raise self._startup_error
            if not self._connected.is_set():
                raise RuntimeError("Deepgram connection closed")
        except BaseException:
            await self.close()
            raise

    async def _run(self) -> None:
        try:
            from deepgram.core.events import EventType

            from .sdk_network import deepgram_listen_connect

            connect_kwargs: dict[str, Any] = {
                "model": self.model,
                "language": self.language,
                "encoding": "linear16",
                "sample_rate": self.sample_rate_hz,
                "channels": 1,
                "interim_results": self.stream_label == "peer",
                "punctuate": True,
                "vad_events": False,
                "endpointing": False,
            }
            if self.keyterms and self._supports_keyterms():
                connect_kwargs["keyterm"] = self.keyterms

            async with deepgram_listen_connect(
                self.api_key,
                _close_deadline=self._begin_close,
                _cleanup_callback=self._record_recovered_cleanup,
                _bind_abort=self._bind_transport_abort,
                **connect_kwargs,
            ) as connection:

                def on_message(result: Any) -> None:
                    self._handle_message(result)

                def on_error(error: Any) -> None:
                    if not self._stopped:
                        exc = _sdk_failure(error)
                        self._report_error(exc)
                        self._scoped_transport_end(
                            False,
                            (
                                "deepgram_protocol_failed"
                                if isinstance(exc, json.JSONDecodeError)
                                else "deepgram_transport_error"
                            ),
                            exc,
                        )
                        self._stopped = True

                def on_close(close_event: Any) -> None:
                    orderly = self._scoped_close_sent or self._stopped
                    exc = _sdk_failure(close_event, close=True)
                    self._scoped_transport_end(orderly, "deepgram_connection_closed", exc)
                    if not orderly:
                        self._report_error(exc)
                    self._stopped = True

                def on_open(open_event: Any) -> None:
                    _ = open_event
                    self._connected.set()
                    self._startup_done.set()

                connection.on(EventType.OPEN, on_open)
                connection.on(EventType.MESSAGE, on_message)
                connection.on(EventType.ERROR, on_error)
                connection.on(EventType.CLOSE, on_close)
                self._recv_task = asyncio.create_task(
                    self._listen_loop(connection), name="deepgram-listen"
                )
                self._send_task = asyncio.create_task(
                    self._send_loop(connection), name="deepgram-send"
                )
                self._keepalive_task = asyncio.create_task(
                    self._keepalive_loop(connection), name="deepgram-keepalive"
                )
                tasks = (self._recv_task, self._send_task, self._keepalive_task)
                try:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    self._stopped = True
                    tasks += tuple(self._drain_tasks)
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    self._scoped_drain_task = None
                    self._fail_pending_writes()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            if self._scoped_close_sent:
                self._cleanup_error = exc
            if not self._connected.is_set():
                self._startup_error = exc
            self._report_error(exc)
            self._scoped_transport_end(False, "deepgram_transport_error", exc)
        finally:
            self._abort_transport = None
            self._stopped = True
            self._startup_done.set()
            self._put_event(None)
            self._scoped_transport_end(self._scoped_close_sent, "deepgram_writer_ended")

    async def _listen_loop(self, connection: Any) -> None:
        try:
            await connection.start_listening()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._report_error(exc)
            self._scoped_transport_end(
                False,
                (
                    "deepgram_protocol_failed"
                    if isinstance(exc, ValueError | TypeError)
                    else "deepgram_transport_error"
                ),
                exc,
            )

    async def _send_loop(self, connection: Any) -> None:
        data: bytes | object | _AudioWrite = _STOP
        try:
            while True:
                if self._stopped and self._audio_q.empty():
                    return
                data = await self._audio_q.get()
                if data is _STOP:
                    return
                payload = data.payload if isinstance(data, _AudioWrite) else data
                async with self._send_lock:
                    if payload is _FINALIZE:
                        await connection.send_finalize()
                    elif payload is _CLOSE_STREAM:
                        await connection.send_close_stream()
                        self._close_written = True
                    elif isinstance(payload, bytes):
                        await connection.send_media(payload)
                self._resolve_write(getattr(data, "completion", None), None)
        except asyncio.CancelledError:
            self._resolve_write(
                getattr(data, "completion", None), RuntimeError("Deepgram writer stopped")
            )
            raise
        except Exception as exc:
            self._resolve_write(getattr(data, "completion", None), exc)
            self._report_error(exc)
            self._scoped_transport_end(False, "deepgram_write_failed", exc)
        finally:
            self._fail_pending_writes()

    async def _keepalive_loop(self, connection: Any) -> None:
        try:
            while not self._stopped:
                await asyncio.sleep(5.0)
                if self._stopped:
                    return
                async with self._send_lock:
                    await connection.send_keep_alive()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Deepgram keepalive failed cause=%s", type(exc).__name__)
            self._report_error(exc)
            self._scoped_transport_end(False, "deepgram_keepalive_failed", exc)

    def _handle_message(self, result: Any) -> None:
        if self._stopped:
            return
        try:
            if _field(result, "type") == "Metadata" and self._scoped_close_sent:
                self._close_summary = True
            if _field(result, "type") == "Error":
                exc = _sdk_failure(result)
                self._report_error(exc)
                self._scoped_transport_end(False, "deepgram_service_error", exc)
                self._stopped = True
                self.interrupt_pending_writes()
                return
            event = self._build_transcript_event(result)
            if event is not None:
                self._put_event(event)
        except Exception as exc:
            self._report_error(exc)
            self._scoped_transport_end(False, "deepgram_protocol_failed", exc)
            self._stopped = True
            self.interrupt_pending_writes()

    def _report_error(self, exc: BaseException) -> None:
        if self._error_reported:
            return
        self._error_reported = True
        self._put_event(exc)

    def _put_event(self, event: STTBackendTranscriptEvent | BaseException | None) -> None:
        if self._event_projection.is_legacy:
            self._event_projection.put_legacy(event)

    @staticmethod
    def _resolve_write(
        completion: asyncio.Future[None] | None,
        error: BaseException | None,
    ) -> None:
        if completion is None or completion.done():
            return
        if error is None:
            completion.set_result(None)
        else:
            completion.set_exception(error)

    def _fail_pending_writes(self) -> None:
        error = RuntimeError("Deepgram writer stopped")
        while not self._audio_q.empty():
            item = self._audio_q.get_nowait()
            self._resolve_write(getattr(item, "completion", None), error)

    async def _write_payload(self, payload: bytes | object) -> None:
        if self._stopped:
            raise RuntimeError("Deepgram session is closed")
        completion = asyncio.get_running_loop().create_future()
        self._audio_q.put_nowait(_AudioWrite(payload=payload, completion=completion))
        await completion

    async def begin_turn(self, request: STTProviderTurnRequest) -> None:
        if self._stopped or self._scoped_close_sent:
            raise RuntimeError("Deepgram session is closed")
        self._event_projection.begin(request)
        self._scoped_fragments.clear()
        self._scoped_provenance.clear()

    async def send_turn_audio(
        self,
        identity: STTProviderTurnIdentity,
        pcm16le: bytes,
        *,
        payload_sequence: int,
        source_ranges: tuple[AudioCaptureSpan, ...],
        context_only: bool,
    ) -> None:
        self._event_projection.validate_payload(identity, payload_sequence)
        await self._write_payload(pcm16le)
        self._event_projection.payload_written(identity, payload_sequence)

    async def seal_turn(
        self,
        identity: STTProviderTurnIdentity,
        *,
        sealed_content_ranges: tuple[AudioCaptureSpan, ...],
        seal_reason: str,
        observed_trailing_silence_ms: int | None,
    ) -> None:
        self._event_projection.seal(identity)
        _ = sealed_content_ranges, seal_reason, observed_trailing_silence_ms
        await self._write_payload(_FINALIZE)
        if self._event_projection.is_current(identity):
            task = asyncio.create_task(self._missing_finalize_ack(identity), name="deepgram-drain")
            self._scoped_drain_task = task
            self._drain_tasks.add(task)
            task.add_done_callback(self._drain_tasks.discard)

    async def _missing_finalize_ack(self, identity: STTProviderTurnIdentity) -> None:
        try:
            await asyncio.sleep(self.drain_timeout_s)
            if not self._event_projection.is_current(identity):
                return
            self._scoped_close_sent = True
            await self._write_payload(_CLOSE_STREAM)
            await asyncio.sleep(self.drain_timeout_s)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            if self._event_projection.is_current(identity):
                self._terminalize_scoped(
                    epoch_disposition="retire",
                    degraded_reason="deepgram_close_stream_failed",
                    empty_is_success=False,
                    failure_diagnostics=recognition_failure_diagnostics(
                        exc,
                        provider="deepgram",
                        channel=self.stream_label or "self",
                        operation="seal",
                        reason="deepgram_close_stream_failed",
                        identity=identity,
                    ),
                )
            return
        if self._event_projection.is_current(identity):
            self._terminalize_scoped(
                epoch_disposition="retire",
                degraded_reason="deepgram_finalize_ack_missing",
                empty_is_success=False,
            )

    async def abort_turn(self, identity: STTProviderTurnIdentity, *, reason: str) -> None:
        self._event_projection.require_open(identity)
        task = self._scoped_drain_task
        self._scoped_drain_task = None
        if task is not None:
            task.cancel()
        self._event_projection.terminal(
            STTProviderTurnTerminal(
                identity=identity,
                outcome="cancelled",
                text_authority="none",
                failure_reason=reason,
                epoch_disposition="retire",
            )
        )
        self._scoped_fragments.clear()
        self._scoped_provenance.clear()
        self._scoped_close_sent = True
        if not self._stopped:
            await self._write_payload(_CLOSE_STREAM)
        self._event_projection.end_epoch(
            orderly=False,
            reason=reason,
            provider_turn_id=identity.provider_turn_id,
        )

    async def turn_events(self):
        async for event in self._event_projection.turn_events():
            yield event

    async def send_audio(self, pcm16le: bytes) -> None:
        if self._stopped:
            return
        if self._audio_q.qsize() >= 256:
            raise RuntimeError("Deepgram audio queue overflow")
        self._audio_q.put_nowait(pcm16le)

    async def on_speech_end(
        self,
        *,
        trailing_silence_ms: int | None = None,
        reason: SpeechBoundaryReason | None = None,
    ) -> None:
        """Handle end of speech and finalize."""
        if self._stopped:
            return

        self._audio_q.put_nowait(_FINALIZE)

    def _begin_close(self) -> float:
        if self._close_deadline is None:
            self._close_deadline = asyncio.get_running_loop().time() + 5.0
        return self._close_deadline

    def _bind_transport_abort(self, abort: Callable[[], None]) -> None:
        self._abort_transport = abort

    def interrupt_pending_writes(self) -> None:
        if self._abort_transport is not None:
            self._abort_transport()

    async def stop(self) -> None:
        self._begin_close()
        if self._stopped:
            return
        self._stopped = True
        self._scoped_close_sent = True
        try:
            self._audio_q.put_nowait(_STOP)
        except asyncio.QueueFull:
            if self._send_task is None or self._send_task.done():
                self._fail_pending_writes()

    def _record_recovered_cleanup(self, exception: Exception) -> None:
        diagnostics = recognition_cleanup_failure(
            exception,
            provider="deepgram",
            channel=self._event_projection.channel or self.stream_label,
            primary=self._failure_diagnostics,
        )
        self.cleanup_diagnostics = replace(
            diagnostics, fields={**diagnostics.fields, "cleanup_confirmed": True}
        )
        emit_failure(
            logger,
            self.cleanup_diagnostics,
            severity="warning",
            disposition="recovered",
            stage="cleanup",
        )

    async def close(self) -> None:
        deadline = self._begin_close()
        timeout_failure: TimeoutError | None = None
        try:
            try:
                async with asyncio.timeout_at(deadline):
                    await self.stop()
                    self._scoped_drain_task = None
                    drain_tasks = tuple(
                        task for task in self._drain_tasks if task is not asyncio.current_task()
                    )
                    for task in drain_tasks:
                        task.cancel()
                    await asyncio.gather(*drain_tasks, return_exceptions=True)
                    task = self._run_task
                    if task is not None:
                        if not self._connected.is_set():
                            task.cancel()
                        try:
                            await asyncio.shield(task)
                        except asyncio.CancelledError:
                            if asyncio.current_task().cancelling():
                                raise
            except TimeoutError as exc:
                self._cleanup_error = exc
                timeout_failure = exc
        finally:
            task = self._run_task
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            self._run_task = None
            self._fail_pending_writes()
            self._event_projection.close()
        if self._cleanup_error is not None:
            exception = self._cleanup_error
            self._cleanup_error = None
            diagnostics = recognition_cleanup_failure(
                exception,
                provider="deepgram",
                channel=self._event_projection.channel or self.stream_label,
                primary=self._failure_diagnostics,
            )
            recovered = exception is timeout_failure
            diagnostics = replace(
                diagnostics,
                fields={**diagnostics.fields, "cleanup_confirmed": recovered},
            )
            self.cleanup_diagnostics = diagnostics
            emit_failure(
                logger,
                diagnostics,
                severity="warning",
                disposition="recovered" if recovered else "degraded",
                stage="cleanup",
            )
            if not recovered:
                raise exception

    async def events(self) -> AsyncIterator[STTBackendTranscriptEvent]:
        async for event in self._event_projection.events():
            yield event
