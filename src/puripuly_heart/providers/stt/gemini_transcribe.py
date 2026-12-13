"""Gemini Live transcription backend using the official google-genai SDK."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import math
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, Awaitable, Callable, ClassVar, Sequence
from uuid import UUID, uuid4

from puripuly_heart.config.provider_values import GEMINI_TRANSCRIBE_STT_MODEL
from puripuly_heart.core import network_clients
from puripuly_heart.core.audio.format import AudioCaptureSpan
from puripuly_heart.core.diagnostics import emit_failure
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.speech_boundary import SpeechBoundaryReason
from puripuly_heart.core.stt.backend import (
    LEGACY_STT_SESSION_PROJECTION,
    STTBackend,
    STTBackendSession,
    STTBackendTranscriptEvent,
    STTNativeProvenance,
    STTProviderAudioFence,
    STTProviderInputTerminal,
    STTProviderTurnIdentity,
    STTProviderTurnRequest,
    STTProviderTurnTerminal,
    STTRecognitionUnit,
    STTSessionProjection,
)
from puripuly_heart.core.stt.diagnostics import (
    gemini_daily_quota_error,
    recognition_cleanup_failure,
    recognition_failure_diagnostics,
)
from puripuly_heart.core.stt.recognition_units import gemini_publication_text
from puripuly_heart.core.stt.session_projection import STTSessionEventProjection
from puripuly_heart.core.stt.stream_input import STTStreamInputMap
from puripuly_heart.domain.recognition import (
    NativeTranscriptionEvidence,
    RecognitionStreamIdentity,
    RecognitionUnitIdentity,
)

logger = logging.getLogger(__name__)

GEMINI_TRANSCRIBE_SAMPLE_RATE_HZ = 16000
GEMINI_TRANSCRIBE_DRAIN_TIMEOUT_S = 2.0
GEMINI_TRANSCRIBE_MAX_SESSION_AGE_S = 9.0 * 60.0


@dataclass(frozen=True, slots=True)
class _EndStream:
    reason: str
    completion: asyncio.Future[None]
    request: STTProviderTurnRequest | None = None
    sealed_content_ranges: tuple[AudioCaptureSpan, ...] = ()
    observed_trailing_silence_ms: int | None = None


@dataclass(frozen=True, slots=True)
class _AudioWrite:
    pcm16le: bytes
    source_ranges: tuple[AudioCaptureSpan, ...]
    completion: asyncio.Future[None]
    turn_identity: STTProviderTurnIdentity | None = None
    payload_sequence: int = 0


@dataclass(slots=True)
class _GeminiClientResources:
    client: Any
    sync_transport: Any
    async_transport: Any
    config: Any


def _build_live_config_sync(language_codes: Sequence[str], custom_vocabulary: Sequence[str]) -> Any:
    from google.genai import types

    transcription_config_kwargs: dict[str, Any] = {"mode": "VERBATIM"}
    if language_codes:
        transcription_config_kwargs["language_codes"] = list(language_codes)
    if custom_vocabulary:
        transcription_config_kwargs["custom_vocabulary"] = list(custom_vocabulary)
    return types.LiveConnectConfig(
        response_modalities=["TEXT"],
        input_audio_transcription=types.AudioTranscriptionConfig(**transcription_config_kwargs),
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                prefix_padding_ms=500,
                silence_duration_ms=400,
            ),
        ),
    )


def _create_transports_sync() -> tuple[Any, Any]:
    from puripuly_heart.core.external_network import ProxyPolicy, select_tls

    tls, policy = select_tls(), ProxyPolicy()
    sync_transport = network_clients.external_client(
        tls=tls, policy=policy, timeout=None, follow_redirects=True
    )
    try:
        async_transport = network_clients.external_async_client(
            tls=tls, policy=policy, timeout=None, follow_redirects=True
        )
    except BaseException as primary:
        primary._gemini_cleanup_retry = (sync_transport.close,)
        raise
    return sync_transport, async_transport


def _build_http_options_sync(sync_transport: Any, async_transport: Any) -> Any:
    from google.genai import types

    return types.HttpOptions(
        api_version="v1beta",
        **network_clients.genai_http_options(
            sync_transport=sync_transport, async_transport=async_transport
        ),
    )


def _create_genai_client_sync(api_key: str, http_options: Any) -> Any:
    from google import genai

    from .genai_network import configure_live_network

    client = genai.Client(enterprise=False, api_key=api_key, http_options=http_options)
    configure_live_network(client, http_options)
    return client


def _prepare_gemini_resources_sync(
    api_key: str, language_codes: Sequence[str], custom_vocabulary: Sequence[str]
) -> _GeminiClientResources:
    config = _build_live_config_sync(language_codes, custom_vocabulary)
    try:
        return _prepare_live_resources_sync(api_key, config)
    except BaseException as primary:
        if closers := getattr(primary, "_gemini_cleanup_retry", ()):
            _close_failed_preparation(primary, closers)
        raise


def _prepare_live_resources_sync(api_key: str, config: Any) -> _GeminiClientResources:
    sync_transport, async_transport = _create_transports_sync()
    try:
        http_options = _build_http_options_sync(sync_transport, async_transport)
        client = _create_genai_client_sync(api_key, http_options)
    except BaseException as primary:
        primary._gemini_cleanup_retry = (
            sync_transport.close,
            lambda: asyncio.run(async_transport.aclose()),
        )
        raise
    return _GeminiClientResources(
        client=client,
        sync_transport=sync_transport,
        async_transport=async_transport,
        config=config,
    )


def _live_resource_closers(
    resources: _GeminiClientResources,
) -> tuple[Callable[[], Awaitable[None]], ...]:
    return (
        resources.client.aio.aclose,
        lambda: asyncio.to_thread(resources.client.close),
        resources.async_transport.aclose,
        lambda: asyncio.to_thread(resources.sync_transport.close),
    )


def _close_failed_preparation(
    primary: BaseException, closers: tuple[Callable[[], Any], ...]
) -> None:
    diagnostics = recognition_failure_diagnostics(
        primary,
        provider="gemini_transcribe",
        channel=None,
        operation="readiness",
        reason="provider_not_ready",
    )
    failed = []
    secondary = []
    for close in closers:
        try:
            close()
        except Exception as exc:
            failed.append(close)
            secondary.append(
                recognition_cleanup_failure(
                    exc, provider="gemini_transcribe", channel=None, primary=diagnostics
                )
            )
    primary._gemini_cleanup_retry = tuple(failed)
    primary.failure_diagnostics = replace(diagnostics, causes=(*diagnostics.causes, *secondary))


def gemini_transcribe_language_codes(source_language: str | None) -> list[str]:
    if not source_language:
        return []
    from puripuly_heart.core.language import gemini_transcribe_language_hint

    mapped = gemini_transcribe_language_hint(source_language)
    return [mapped] if mapped else []


_SAFE_EXCEPTION_CLASSES = frozenset(
    {
        "APIError",
        "ClientError",
        "ServerError",
        "GoAway",
        "GoAwayError",
        "BrokenPipeError",
        "ConnectionError",
        "ConnectionResetError",
        "ConnectionAbortedError",
        "ConnectionClosed",
        "ConnectionClosedError",
        "ConnectionClosedOK",
        "InvalidStatus",
        "InvalidStatusCode",
        "OSError",
        "RuntimeError",
        "TimeoutError",
        "TypeError",
        "ValueError",
        "ValidationError",
    }
)
_SAFE_API_STATUSES = frozenset(
    {
        "OK",
        "CANCELLED",
        "UNKNOWN",
        "INVALID_ARGUMENT",
        "DEADLINE_EXCEEDED",
        "NOT_FOUND",
        "ALREADY_EXISTS",
        "PERMISSION_DENIED",
        "RESOURCE_EXHAUSTED",
        "FAILED_PRECONDITION",
        "ABORTED",
        "OUT_OF_RANGE",
        "UNIMPLEMENTED",
        "INTERNAL",
        "UNAVAILABLE",
        "DATA_LOSS",
        "UNAUTHENTICATED",
        "GO_AWAY",
    }
)


def _transport_failure_fields(exc: BaseException | None) -> tuple[str, int | str, str, str]:
    if exc is None:
        return "none", "none", "none", "none"
    name = type(exc).__name__
    exception_class = name if name in _SAFE_EXCEPTION_CLASSES else "unclassified"
    code = getattr(exc, "code", None)
    if code is None:
        code = getattr(getattr(exc, "rcvd", None), "code", None)
    if code is None:
        code = getattr(getattr(exc, "response", None), "status_code", None)
    api_code = code if type(code) is int and 0 <= code <= 4999 else "none"
    status = getattr(exc, "status", None)
    api_status = (
        status
        if type(status) is str and status in _SAFE_API_STATUSES
        else ("none" if status is None else "unclassified")
    )
    if exception_class in {"GoAway", "GoAwayError"} or api_status == "GO_AWAY":
        message_kind = "go_away"
    elif (
        isinstance(exc, ConnectionError)
        or exception_class in {"ConnectionClosed", "ConnectionClosedError", "ConnectionClosedOK"}
        or api_status == "UNAVAILABLE"
    ):
        message_kind = "connection_closed"
    elif isinstance(exc, TimeoutError) or api_status == "DEADLINE_EXCEEDED":
        message_kind = "timeout"
    elif (
        api_code in {400, 422}
        or api_status == "INVALID_ARGUMENT"
        or exception_class == "ValidationError"
    ):
        message_kind = "validation"
    else:
        message_kind = "other"
    return exception_class, api_code, api_status, message_kind


@dataclass(slots=True)
class GeminiTranscribeSTTBackend(STTBackend):
    api_key: str
    language_codes: Sequence[str] = ()
    custom_vocabulary: Sequence[str] = ()
    model: str = GEMINI_TRANSCRIBE_STT_MODEL
    sample_rate_hz: int = GEMINI_TRANSCRIBE_SAMPLE_RATE_HZ
    connect_timeout_s: float = 10.0
    drain_timeout_s: float = GEMINI_TRANSCRIBE_DRAIN_TIMEOUT_S
    live_connect_factory: Callable[[str, Any], Any] | None = None
    _starting_sessions: list[STTBackendSession] = field(
        init=False, default_factory=list, repr=False
    )

    async def open_session(
        self,
        *,
        projection: STTSessionProjection = LEGACY_STT_SESSION_PROJECTION,
    ) -> STTBackendSession:
        if self.sample_rate_hz != GEMINI_TRANSCRIBE_SAMPLE_RATE_HZ:
            raise ValueError(
                "sample_rate_hz must be 16000 for Gemini Transcribe Live transcription"
            )
        if not self.api_key:
            raise ValueError("api_key must be non-empty")
        if self.connect_timeout_s <= 0:
            raise ValueError("connect_timeout_s must be > 0")
        if self.drain_timeout_s <= 0:
            raise ValueError("drain_timeout_s must be > 0")
        if self._starting_sessions:
            await self.close()
        session = _GeminiTranscribeLiveSession(
            api_key=self.api_key,
            language_codes=list(self.language_codes),
            custom_vocabulary=list(self.custom_vocabulary),
            model=self.model,
            sample_rate_hz=self.sample_rate_hz,
            connect_timeout_s=self.connect_timeout_s,
            drain_timeout_s=self.drain_timeout_s,
            live_connect_factory=self.live_connect_factory,
            projection=projection,
        )
        try:
            await session.start()
        except BaseException as primary:
            try:
                await session.close()
            except (Exception, asyncio.CancelledError) as cleanup:
                if not session._teardown_done:
                    self._starting_sessions.append(session)
                diagnostics = getattr(primary, "failure_diagnostics", None)
                secondary = getattr(cleanup, "failure_diagnostics", None)
                if isinstance(secondary, ErrorDiagnostics):
                    primary.failure_diagnostics = (
                        replace(diagnostics, causes=(*diagnostics.causes, secondary))
                        if isinstance(diagnostics, ErrorDiagnostics)
                        else secondary
                    )
                if isinstance(cleanup, asyncio.CancelledError) and not isinstance(
                    primary, asyncio.CancelledError
                ):
                    if isinstance(diagnostics, ErrorDiagnostics) and not isinstance(
                        secondary, ErrorDiagnostics
                    ):
                        cleanup.failure_diagnostics = diagnostics
                    raise cleanup from primary
            raise
        return session

    async def close(self) -> None:
        for session in tuple(self._starting_sessions):
            await session.close()
            self._starting_sessions.remove(session)

    @staticmethod
    async def verify_api_key(api_key: str) -> bool:
        if not api_key:
            return False

        def _check() -> bool:
            with network_clients.external_client(timeout=5, follow_redirects=True) as client:
                response = client.get(
                    "https://generativelanguage.googleapis.com/v1beta/models",
                    headers={"x-goog-api-key": api_key},
                )
                response.raise_for_status()
                return response.status_code == 200

        return await asyncio.to_thread(_check)


@dataclass(slots=True)
class _GeminiTranscribeLiveSession(STTBackendSession):
    """Internal session wrapping a google-genai Live API AsyncSession."""

    api_key: str
    language_codes: list[str]
    custom_vocabulary: list[str]
    model: str
    sample_rate_hz: int
    connect_timeout_s: float
    drain_timeout_s: float
    live_connect_factory: Callable[[str, Any], Any] | None = None
    projection: STTSessionProjection = LEGACY_STT_SESSION_PROJECTION
    max_session_age_s: ClassVar[float] = GEMINI_TRANSCRIBE_MAX_SESSION_AGE_S

    _event_projection: STTSessionEventProjection = field(init=False, repr=False)
    _send_queue: asyncio.Queue[_EndStream | _AudioWrite] = field(init=False, repr=False)
    _live_context: Any = field(init=False, default=None, repr=False)
    _live_session: Any = field(init=False, default=None, repr=False)
    _send_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _recv_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _stopped: bool = field(init=False, default=False)
    _stream: RecognitionStreamIdentity | None = field(init=False, default=None, repr=False)
    _input_map: STTStreamInputMap = field(init=False, default_factory=STTStreamInputMap)
    _receipt_sequence: int = field(init=False, default=0)
    _partial_unit_id: UUID | None = field(init=False, default=None)
    _queued_audio_bytes: int = field(init=False, default=0)
    _audio_since_fence: bool = field(init=False, default=False)
    _protocol_failed: bool = field(init=False, default=False)
    _failure_diagnostics: ErrorDiagnostics | None = field(init=False, default=None, repr=False)
    _client_resources: _GeminiClientResources | None = field(init=False, default=None, repr=False)
    _connected_at_s: float | None = field(init=False, default=None, repr=False)
    _go_away_timer: asyncio.TimerHandle | None = field(init=False, default=None, repr=False)
    _go_away_active: bool = field(init=False, default=False)
    _setup_future: Any = field(init=False, default=None, repr=False)
    _setup_executor: Any = field(init=False, default=None, repr=False)
    _handshake_task: asyncio.Task[Any] | None = field(init=False, default=None, repr=False)
    _teardown_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _teardown_done: bool = field(init=False, default=False)
    _cleanup_retry: list[Callable[[], Any]] = field(init=False, default_factory=list, repr=False)
    _cleanup_errors: list[Exception] = field(init=False, default_factory=list, repr=False)
    _scoped_request: STTProviderTurnRequest | None = field(init=False, default=None, repr=False)
    _command_text: str | None = field(init=False, default=None, repr=False)
    _command_end_writing: bool = field(init=False, default=False)
    _command_segmented: bool = field(init=False, default=False)
    _sealing: bool = field(init=False, default=False)
    allows_sealed_turn_overlap: ClassVar[bool] = True
    accepts_stream_input: ClassVar[bool] = True
    independent_recognition_units: ClassVar[bool] = True

    def __post_init__(self) -> None:
        self._event_projection = STTSessionEventProjection(self.projection)
        self._send_queue = asyncio.Queue(maxsize=258)

    async def start(self) -> None:
        if self._stopped:
            raise RuntimeError("Gemini Transcribe Live session is closed")
        self._teardown_done = False
        self._teardown_task = None
        self._setup_future = None
        self._setup_executor = None
        self._handshake_task = None
        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="gemini-stt-setup"
        )
        self._setup_executor = executor
        try:
            raw = executor.submit(
                _prepare_gemini_resources_sync,
                self.api_key,
                list(self.language_codes),
                list(self.custom_vocabulary),
            )
        except BaseException:
            self._setup_executor = None
            executor.shutdown(wait=False)
            raise
        self._setup_future = raw
        try:
            resources = await asyncio.wrap_future(raw)
        except BaseException as exc:
            self._retain_startup_cause(exc)
            try:
                await self._teardown()
            except asyncio.CancelledError, Exception:
                pass
            raise
        if self._stopped:
            try:
                await self._teardown()
            except asyncio.CancelledError, Exception:
                pass
            raise RuntimeError("Gemini Transcribe Live session closed during setup")
        self._client_resources = resources
        executor.shutdown(wait=False)
        try:
            if self.projection.command:
                from google.genai import types

                resources.config.realtime_input_config.automatic_activity_detection = (
                    types.AutomaticActivityDetection(disabled=True)
                )
            factory = self.live_connect_factory
            if factory is None:
                factory = resources.client.aio.live.connect
            live_context = factory(model=self.model, config=resources.config)
        except BaseException as exc:
            self._retain_startup_cause(exc)
            try:
                await self._teardown()
            except asyncio.CancelledError, Exception:
                pass
            raise
        self._live_context = live_context
        handshake_task = asyncio.create_task(live_context.__aenter__())
        self._handshake_task = handshake_task
        try:
            live_session = await asyncio.wait_for(handshake_task, timeout=self.connect_timeout_s)
        except BaseException as exc:
            if isinstance(exc, Exception) and self.live_connect_factory is None:
                from .genai_network import annotate_live_error

                annotate_live_error(exc, resources.client)
            self._retain_startup_cause(exc)
            try:
                await self._teardown()
            except asyncio.CancelledError, Exception:
                pass
            raise
        self._handshake_task = None
        if self._stopped:
            try:
                await self._teardown()
            except asyncio.CancelledError, Exception:
                pass
            raise RuntimeError("Gemini Transcribe Live session closed during connect")
        self._live_session = live_session
        self._connected_at_s = asyncio.get_running_loop().time()
        self._send_task = asyncio.create_task(self._send_loop())
        self._recv_task = asyncio.create_task(self._recv_loop())

    def _start_teardown(self) -> asyncio.Task[None] | None:
        if not self._teardown_done and (self._teardown_task is None or self._teardown_task.done()):
            self._teardown_task = asyncio.create_task(self._teardown_body())
        return self._teardown_task

    async def _teardown(self) -> None:
        task = self._start_teardown()
        if task is None:
            return
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
        task.result()
        if self._cleanup_errors:
            failure = ExceptionGroup(
                "Gemini resource cleanup incomplete", tuple(self._cleanup_errors)
            )
            failure.failure_diagnostics = recognition_cleanup_failure(
                failure,
                provider="gemini_transcribe",
                channel=self._event_projection.channel,
                primary=self._failure_diagnostics,
            )
            raise failure

    async def _teardown_body(self) -> None:
        self._cancel_go_away_timer()
        retry, self._cleanup_retry = self._cleanup_retry, []
        self._cleanup_errors = []
        for close in retry:
            await self._best_effort_close(close)
        raw = self._setup_future
        if raw is not None and not raw.done():
            try:
                await asyncio.wrap_future(raw)
            except asyncio.CancelledError:
                body_task = asyncio.current_task()
                if body_task is not None and body_task.cancelling():
                    raise
            except Exception:
                pass
        outcome = None
        if raw is not None and raw.done():
            try:
                outcome = raw.result()
            except BaseException as exc:
                for close in getattr(exc, "_gemini_cleanup_retry", ()):
                    await self._best_effort_close(lambda close=close: asyncio.to_thread(close))
                exc._gemini_cleanup_retry = ()
                outcome = None
        if outcome is not None and outcome is not self._client_resources:
            await self._close_resources(outcome)
        self._setup_future = None
        executor, self._setup_executor = self._setup_executor, None
        if executor is not None:
            executor.shutdown(wait=False)
        handshake_task, self._handshake_task = self._handshake_task, None
        if handshake_task is not None:
            if not handshake_task.done():
                handshake_task.cancel()
            try:
                await handshake_task
            except asyncio.CancelledError:
                body_task = asyncio.current_task()
                if body_task is not None and body_task.cancelling():
                    raise
            except Exception:
                pass
        for task in (self._send_task, self._recv_task):
            if task is not None:
                task.cancel()
        pending_tasks = [task for task in (self._send_task, self._recv_task) if task is not None]
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        self._send_task = None
        self._recv_task = None
        live_context, self._live_context = self._live_context, None
        live_session, self._live_session = self._live_session, None
        if live_context is not None:
            await self._best_effort_close(lambda: live_context.__aexit__(None, None, None))
        elif live_session is not None:
            await self._best_effort_close(live_session.close)
        await self._release_client_resources()
        self._teardown_done = not self._cleanup_retry

    async def _close_resources(self, resources: _GeminiClientResources) -> None:
        for close in _live_resource_closers(resources):
            await self._best_effort_close(close)

    def _retain_startup_cause(self, exception: BaseException) -> None:
        if isinstance(exception, asyncio.CancelledError):
            return
        diagnostics = recognition_failure_diagnostics(
            exception,
            provider="gemini_transcribe",
            channel=self._event_projection.channel,
            operation="readiness",
            reason="provider_not_ready",
        )
        self._failure_diagnostics = diagnostics
        exception.failure_diagnostics = diagnostics

    async def _best_effort_close(self, close: Callable[[], Any]) -> None:
        try:
            await close()
        except Exception as exc:
            self._cleanup_retry.append(close)
            self._cleanup_errors.append(exc)
            diagnostics = recognition_cleanup_failure(
                exc,
                provider="gemini_transcribe",
                channel=self._stream.channel if self._stream else self._event_projection.channel,
                primary=self._failure_diagnostics,
            )
            emit_failure(
                logger,
                diagnostics,
                severity="warning",
                disposition="degraded",
                stage="cleanup",
            )

    async def _release_client_resources(self) -> None:
        resources, self._client_resources = self._client_resources, None
        if resources is None:
            return
        await self._close_resources(resources)

    async def _send_loop(self) -> None:
        item: _EndStream | _AudioWrite | None = None
        try:
            while not self._stopped:
                item = await self._send_queue.get()
                if self._protocol_failed:
                    self._resolve_write(item.completion, RuntimeError("Gemini writer retired"))
                    return
                if item.completion.cancelled():
                    if isinstance(item, _AudioWrite):
                        self._queued_audio_bytes -= len(item.pcm16le)
                    continue
                if isinstance(item, _EndStream):
                    request = item.request
                    written_at_s = None
                    if self._audio_since_fence:
                        if self.projection.command:
                            self._command_end_writing = True
                            await self._send_realtime(activity_end={})
                        else:
                            await self._send_realtime(audio_stream_end=True)
                        if request is not None and request.recognition_fence_clock is not None:
                            written_at_s = request.recognition_fence_clock()
                        self._audio_since_fence = False
                    if request is not None and not item.completion.cancelled():
                        try:
                            self._finish_scoped_seal(item, request, written_at_s)
                        except Exception as exc:
                            self._resolve_write(item.completion, exc)
                            continue
                else:
                    self._queued_audio_bytes -= len(item.pcm16le)
                    identity = item.turn_identity
                    if identity is not None:
                        try:
                            self._event_projection.validate_payload(identity, item.payload_sequence)
                        except (RuntimeError, ValueError) as exc:
                            self._resolve_write(item.completion, exc)
                            continue
                    pcm, mapped = (
                        self._input_map.prepare(
                            item.pcm16le,
                            item.source_ranges,
                        )
                        if self._event_projection.is_scoped
                        else (item.pcm16le, None)
                    )
                    if pcm:
                        await self._send_realtime(
                            audio={
                                "data": pcm,
                                "mime_type": f"audio/pcm;rate={self.sample_rate_hz}",
                            }
                        )
                        self._audio_since_fence = True
                        if mapped is not None:
                            self._input_map.commit(mapped)
                    if identity is not None and not item.completion.cancelled():
                        try:
                            self._event_projection.payload_written(identity, item.payload_sequence)
                        except (RuntimeError, ValueError) as exc:
                            self._resolve_write(item.completion, exc)
                            continue
                self._resolve_write(item.completion, None)
        except asyncio.CancelledError:
            self._resolve_write(
                getattr(item, "completion", None), RuntimeError("Gemini writer cancelled")
            )
            raise
        except Exception as exc:
            self._resolve_write(getattr(item, "completion", None), exc)
            self._put_event(exc)
            self._scoped_transport_failure("gemini_write_failed", exception=exc)
        finally:
            self._fail_pending_writes()

    async def _recv_loop(self) -> None:
        try:
            while not self._stopped and not self._protocol_failed:
                live_session = self._live_session
                if live_session is None:
                    return
                async for message in live_session.receive():
                    self._handle_message(message)
                    if self._protocol_failed:
                        return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._put_event(exc)
            self._scoped_transport_failure("gemini_receive_failed", exception=exc)
        finally:
            self._put_event(None)
            if not self._stopped:
                self._scoped_transport_failure(
                    "gemini_go_away" if self._go_away_active else "gemini_connection_ended"
                )
                if self._go_away_active:
                    self._start_teardown()

    def _publish_transcription(self, transcription: Any, *, is_final: bool) -> None:
        stream = self._stream
        if stream is None:
            return
        text = getattr(transcription, "text", "") or ""
        if not isinstance(text, str):
            raise TypeError("Gemini transcription text must be a string")
        if stream.channel == "peer":
            text = gemini_publication_text(text)
        self._receipt_sequence += 1
        unit_id = self._partial_unit_id or uuid4()
        self._partial_unit_id = None if is_final else unit_id
        unit = STTRecognitionUnit(
            identity=RecognitionUnitIdentity(stream, unit_id, self._receipt_sequence),
            text=text,
            is_final=is_final,
            observed_at=asyncio.get_running_loop().time(),
            provenance=STTNativeProvenance(
                transcription=NativeTranscriptionEvidence(
                    finished=getattr(transcription, "finished", None),
                    language_code=getattr(transcription, "language_code", None),
                    speaker_label=getattr(transcription, "speaker_label", None),
                    words=tuple(
                        (
                            getattr(word, "word", None),
                            (
                                str(word.start_offset)
                                if getattr(word, "start_offset", None) is not None
                                else None
                            ),
                            (
                                str(word.end_offset)
                                if getattr(word, "end_offset", None) is not None
                                else None
                            ),
                        )
                        for word in (getattr(transcription, "words", None) or ())
                    ),
                )
            ),
        )
        if not self._event_projection.put_recognition(unit):
            self._scoped_transport_failure("gemini_recognition_buffer_overflow")

    def _handle_message(self, message: Any) -> None:
        if self._protocol_failed or self._stopped:
            return
        content = getattr(message, "server_content", None)
        final = getattr(content, "input_transcription", None)
        if final is not None:
            text = getattr(final, "text", None)
            if text is None:
                text = ""
            if not isinstance(text, str):
                error = TypeError("Gemini transcription text must be a string")
                error.diagnostic_category = "invalid_response"
                raise error
            if self._event_projection.is_legacy:
                self._put_event(
                    STTBackendTranscriptEvent(text=gemini_publication_text(text), is_final=True)
                )
            elif self.projection.command:
                request = self._scoped_request
                if request is not None and getattr(final, "finished", None) is not False:
                    if not self._command_end_writing or self._command_text is not None:
                        self._command_segmented = True
                    else:
                        self._command_text = gemini_publication_text(text).strip()
                    if self._event_projection.sealed:
                        self._finish_command(request)
            elif self._stream is not None:
                self._publish_transcription(
                    final,
                    is_final=self._stream.channel != "peer"
                    or getattr(final, "finished", None) is not False,
                )
        interim = getattr(content, "interim_input_transcription", None)
        if interim is not None and self._stream is not None and self._stream.channel == "peer":
            self._publish_transcription(interim, is_final=False)
        go_away = getattr(message, "go_away", None)
        if go_away is not None and not self._go_away_active:
            self._go_away_active = True
            time_left = getattr(go_away, "time_left", None)
            try:
                grace_s = float(time_left[:-1]) if time_left and time_left.endswith("s") else 0.0
            except ValueError, TypeError:
                grace_s = 0.0
            if not math.isfinite(grace_s) or grace_s <= 0:
                self._scoped_transport_failure("gemini_go_away")
                self._start_teardown()
                return
            if self._connected_at_s is not None:
                grace_s = min(
                    grace_s,
                    max(
                        0.0,
                        self.max_session_age_s
                        - (asyncio.get_running_loop().time() - self._connected_at_s),
                    ),
                )
            if grace_s <= 0:
                self._scoped_transport_failure("gemini_go_away")
                self._start_teardown()
                return
            self._go_away_timer = asyncio.get_running_loop().call_later(
                grace_s, self._expire_go_away
            )

    def _cancel_go_away_timer(self) -> None:
        timer, self._go_away_timer = self._go_away_timer, None
        if timer is not None:
            timer.cancel()

    def _expire_go_away(self) -> None:
        self._go_away_timer = None
        if self._stopped or self._protocol_failed:
            return
        self._scoped_transport_failure("gemini_go_away")
        self._start_teardown()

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
        error = RuntimeError("Gemini Transcribe Live writer stopped")
        self._queued_audio_bytes = 0
        while not self._send_queue.empty():
            try:
                item = self._send_queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            self._resolve_write(getattr(item, "completion", None), error)

    def _scoped_transport_failure(
        self,
        reason: str,
        *,
        orderly: bool = False,
        exception: BaseException | None = None,
    ) -> None:
        self._cancel_go_away_timer()
        if self._protocol_failed:
            return
        self._protocol_failed = True
        request, self._scoped_request = self._scoped_request, None
        diagnostics = recognition_failure_diagnostics(
            exception,
            provider="gemini_transcribe",
            channel=(
                request.channel
                if request is not None
                else (
                    self._stream.channel
                    if self._stream is not None
                    else self._event_projection.channel or "unknown"
                )
            ),
            operation="write" if reason == "gemini_write_failed" else "receive",
            reason=reason,
            identity=request.identity if request is not None else None,
        )
        _exception_class, api_code, api_status, message_kind = _transport_failure_fields(exception)
        native_fields = {
            **diagnostics.fields,
            "api_status": api_status,
            "message_kind": "go_away" if reason == "gemini_go_away" else message_kind,
            "provider_epoch_id": self._event_projection.provider_epoch_id,
        }
        if type(api_code) is int:
            native_fields["api_code"] = api_code
        status_code = (
            api_code
            if type(api_code) is int and 100 <= api_code <= 599
            else diagnostics.status_code
        )
        if exception is not None:
            category = {
                "INVALID_ARGUMENT": "invalid_response",
                "DEADLINE_EXCEEDED": "timeout",
                "UNAUTHENTICATED": "auth",
                "PERMISSION_DENIED": "auth",
                "RESOURCE_EXHAUSTED": "rate_limit",
                "UNAVAILABLE": "service_unavailable",
                "INTERNAL": "service_unavailable",
                "DATA_LOSS": "invalid_response",
            }.get(api_status, diagnostics.category)
            if category == "unknown" and status_code is not None:
                category = (
                    "auth"
                    if status_code in {401, 403}
                    else (
                        "rate_limit"
                        if status_code == 429
                        else (
                            "timeout"
                            if status_code == 408
                            else (
                                "service_unavailable"
                                if status_code >= 500
                                else "invalid_response" if status_code >= 400 else category
                            )
                        )
                    )
                )
            if gemini_daily_quota_error(exception):
                category = "quota"
            diagnostics = replace(diagnostics, category=category, status_code=status_code)
        diagnostics = replace(
            diagnostics,
            fields=native_fields,
            generation=(
                diagnostics.generation
                if request is not None
                else (self._stream.activation_generation if self._stream is not None else None)
            ),
        )
        self._failure_diagnostics = diagnostics
        emit_failure(
            logger,
            diagnostics,
            stage=diagnostics.operation,
            severity="info" if reason == "gemini_go_away" else "error",
            disposition="degraded" if reason == "gemini_go_away" else "failed",
        )
        if request is not None:
            self._event_projection.terminal(
                STTProviderInputTerminal(
                    request.identity,
                    "failed",
                    request.channel,
                    reason,
                    "retire",
                    failure_diagnostics=diagnostics,
                    independent_recognition=True,
                )
            )
        self._event_projection.end_epoch(
            orderly=orderly,
            reason=reason,
            provider_turn_id=request.identity.provider_turn_id if request else None,
            failure_diagnostics=diagnostics,
        )
        self._fail_pending_writes()

    def _require_scoped_turn(self, identity: STTProviderTurnIdentity) -> STTProviderTurnRequest:
        self._event_projection.require_open(identity)
        request = self._scoped_request
        if request is None or request.identity != identity:
            raise RuntimeError("Gemini scoped input identity mismatch")
        return request

    async def begin_stream(self, stream: RecognitionStreamIdentity) -> None:
        if self._stopped or self._protocol_failed:
            raise RuntimeError("Gemini Transcribe Live session is closed")
        if not self._event_projection.is_scoped:
            raise RuntimeError("Scoped Gemini stream requires source ownership")
        if self._stream is not None and self._stream != stream:
            raise RuntimeError("Gemini stream ownership changed without retirement")
        if stream.provider_epoch_id != self._event_projection.provider_epoch_id:
            raise RuntimeError("Gemini stream belongs to a different provider epoch")
        self._stream = stream

    async def begin_turn(self, request: STTProviderTurnRequest) -> None:
        identity = request.identity
        stream = RecognitionStreamIdentity(
            request.channel,
            identity.segment.activation_generation,
            identity.segment.capture_epoch,
            identity.provider_epoch_id,
            identity.settings_scope,
        )
        await self.begin_stream(stream)
        self._event_projection.begin(request)
        self._scoped_request = request
        if self.projection.command:
            await self._send_realtime(activity_start={})

    async def _enqueue(self, item: _AudioWrite | _EndStream) -> None:
        if self._stopped or self._protocol_failed:
            raise RuntimeError("Gemini Transcribe Live session is closed")
        if self._send_queue.full():
            raise RuntimeError("Gemini Transcribe Live audio queue overflow")
        if isinstance(item, _AudioWrite):
            if self._queued_audio_bytes + len(item.pcm16le) > 4 * 1024 * 1024:
                raise RuntimeError("Gemini Transcribe Live audio byte capacity exceeded")
            self._queued_audio_bytes += len(item.pcm16le)
        self._send_queue.put_nowait(item)
        try:
            await item.completion
        except asyncio.CancelledError:
            if (
                isinstance(item, _EndStream)
                and item.request is not None
                and item.completion.done()
                and not item.completion.cancelled()
                and item.completion.exception() is None
            ):
                raise
            self._scoped_transport_failure("gemini_write_cancelled")
            if self._send_task is not None:
                self._send_task.cancel()
            self._start_teardown()
            raise

    async def send_turn_audio(
        self,
        identity: STTProviderTurnIdentity,
        pcm16le: bytes,
        *,
        payload_sequence: int,
        source_ranges: tuple[AudioCaptureSpan, ...],
        context_only: bool,
    ) -> None:
        self._require_scoped_turn(identity)
        if self._sealing:
            raise RuntimeError("Gemini scoped input is sealing")
        await self._enqueue(
            _AudioWrite(
                pcm16le,
                source_ranges,
                asyncio.get_running_loop().create_future(),
                turn_identity=identity,
                payload_sequence=payload_sequence,
            )
        )

    async def send_stream_audio(
        self, pcm16le: bytes, *, source_ranges: tuple[AudioCaptureSpan, ...]
    ) -> None:
        if self._stream is None:
            raise RuntimeError("Gemini stream has no admitted source")
        await self._enqueue(
            _AudioWrite(pcm16le, source_ranges, asyncio.get_running_loop().create_future())
        )

    def recognition_source_covers(self, ranges: tuple[AudioCaptureSpan, ...]) -> bool:
        return self._input_map.covers(ranges)

    async def seal_turn(
        self,
        identity: STTProviderTurnIdentity,
        *,
        sealed_content_ranges: tuple[AudioCaptureSpan, ...],
        seal_reason: str,
        observed_trailing_silence_ms: int | None,
    ) -> None:
        request = self._require_scoped_turn(identity)
        if self._sealing:
            raise RuntimeError("Gemini scoped input is already sealing")
        self._sealing = True
        await self._enqueue(
            _EndStream(
                seal_reason,
                asyncio.get_running_loop().create_future(),
                request,
                sealed_content_ranges,
                observed_trailing_silence_ms,
            )
        )

    def _finish_scoped_seal(
        self, fence: _EndStream, request: STTProviderTurnRequest, written_at_s: float | None
    ) -> None:
        if fence.sealed_content_ranges and not self._input_map.covers(fence.sealed_content_ranges):
            raise RuntimeError("Gemini sealed input contains unsubmitted audio")
        identity = request.identity
        self._event_projection.seal(identity)
        if self.projection.command:
            self._finish_command(request)
            return
        self._event_projection.terminal(
            STTProviderInputTerminal(
                identity,
                "submitted",
                request.channel,
                independent_recognition=True,
                audio_fence=(
                    STTProviderAudioFence(
                        written_at_s, fence.reason, fence.observed_trailing_silence_ms
                    )
                    if written_at_s is not None
                    else None
                ),
            )
        )
        self._scoped_request = None
        self._sealing = False

    def _finish_command(self, request: STTProviderTurnRequest) -> None:
        text = self._command_text
        if text is None:
            return
        if self._command_segmented:
            self._scoped_transport_failure("gemini_ambiguous_command_transcription")
            return
        self._event_projection.terminal(
            STTProviderTurnTerminal(
                request.identity, "final" if text else "empty", text, text_authority="authoritative"
            )
        )
        self._command_text = None
        self._command_end_writing = self._sealing = False
        self._scoped_request = None

    async def end_stream(self, *, reason: str) -> None:
        await self._enqueue(_EndStream(reason, asyncio.get_running_loop().create_future()))
        if reason == "source_eof":
            await asyncio.sleep(self.drain_timeout_s)

    async def abort_turn(self, identity: STTProviderTurnIdentity, *, reason: str) -> None:
        request = self._require_scoped_turn(identity)
        self._event_projection.terminal(
            STTProviderInputTerminal(
                identity,
                "cancelled",
                request.channel,
                reason,
                "retire",
                independent_recognition=True,
            )
        )
        self._scoped_request = None
        self._scoped_transport_failure(reason)

    async def turn_events(self):
        async for event in self._event_projection.turn_events():
            yield event

    async def send_audio(self, pcm16le: bytes) -> None:
        if not self._event_projection.is_legacy:
            raise RuntimeError("Scoped Gemini audio requires source ownership")
        await self._enqueue(_AudioWrite(pcm16le, (), asyncio.get_running_loop().create_future()))

    async def on_speech_end(
        self,
        *,
        trailing_silence_ms: int | None = None,
        reason: SpeechBoundaryReason | None = None,
    ) -> None:
        await self._enqueue(
            _EndStream(str(reason or "local_end"), asyncio.get_running_loop().create_future())
        )

    async def _send_realtime(self, **kwargs: Any) -> None:
        live_session = self._live_session
        if live_session is None:
            raise RuntimeError("Gemini Transcribe Live transport is unavailable")
        await live_session.send_realtime_input(**kwargs)

    async def stop(self) -> None:
        if self._stopped:
            return
        self._cancel_go_away_timer()
        request, self._scoped_request = self._scoped_request, None
        if request is not None:
            self._event_projection.terminal(
                STTProviderInputTerminal(
                    request.identity,
                    "cancelled",
                    request.channel,
                    "stopped",
                    "retire",
                    independent_recognition=True,
                )
            )
        self._event_projection.end_epoch(orderly=True, reason="stopped")
        self._stopped = True
        self._fail_pending_writes()
        if self._send_task is not None:
            self._send_task.cancel()
        self._put_event(None)

    async def close(self) -> None:
        await self.stop()
        current_task = asyncio.current_task()
        try:
            await self._teardown()
        except Exception as cleanup:
            if current_task is not None and current_task.cancelling():
                cancelled = asyncio.CancelledError()
                cancelled.failure_diagnostics = getattr(
                    cleanup, "failure_diagnostics", None
                ) or recognition_cleanup_failure(
                    cleanup,
                    provider="gemini_transcribe",
                    channel=self._event_projection.channel,
                    primary=self._failure_diagnostics,
                )
                raise cancelled from cleanup
            raise
        finally:
            self._event_projection.close()
        if current_task is not None and current_task.cancelling():
            raise asyncio.CancelledError

    async def events(self) -> AsyncIterator[STTBackendTranscriptEvent]:
        async for event in self._event_projection.events():
            yield event

    def _put_event(self, event: STTBackendTranscriptEvent | BaseException | None) -> None:
        self._event_projection.put_legacy(event)
