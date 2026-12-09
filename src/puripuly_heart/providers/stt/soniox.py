"""Soniox Realtime STT Backend using WebSocket API.

Uses raw WebSocket streaming with manual finalize and keepalive control messages.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, ClassVar, Literal, Sequence
from urllib.parse import urlsplit
from uuid import uuid4

from websockets.exceptions import (
    ConnectionClosed,
    ConnectionClosedOK,
    InvalidHandshake,
    InvalidStatus,
    InvalidURI,
    ProtocolError,
)
from websockets.uri import parse_uri

from puripuly_heart.core import network_clients
from puripuly_heart.core.audio.format import AudioCaptureSpan
from puripuly_heart.core.diagnostics import emit_failure
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.speech_boundary import SpeechBoundaryReason
from puripuly_heart.core.stt.backend import (
    LEGACY_STT_SESSION_PROJECTION,
    PermanentSTTScopedSessionError,
    STTBackend,
    STTBackendSession,
    STTBackendTranscriptEvent,
    STTNativeProvenance,
    STTProviderTurnIdentity,
    STTProviderTurnRequest,
    STTProviderTurnTerminal,
    STTProviderTurnUpdate,
    STTScopedWriteFailure,
    STTSessionProjection,
)
from puripuly_heart.core.stt.diagnostics import (
    recognition_cause,
    recognition_cleanup_failure,
    recognition_failure_diagnostics,
)
from puripuly_heart.core.stt.session_projection import STTSessionEventProjection
from puripuly_heart.domain.models import FinalLanguageRun, FinalSpeakerRun

logger = logging.getLogger(__name__)

_STOP = object()
_SELECTIVE_PADDING_MS = 200
_SELECTIVE_PAUSE_MIN_MS = 4000
_SELECTIVE_PAUSE_MAX_MS = 7000
_MAX_TURN_FINAL_TOKENS = 16384
SONIOX_MAX_SESSION_AGE_S = 299.0 * 60.0
_PING_INTERVAL_CAP_S = 1.0
_PONG_READAHEAD_CAP_S = 0.25
_FAILED_RECOVERY_DRAIN_S = 0.25
_MAX_DEFERRED_RESPONSES = 64
_MAX_DEFERRED_RESPONSE_BYTES = 4 * 1024 * 1024
_RECOVERY_TIMEOUT_S = 2.5
_RECOVERY_ATTEMPT_TIMEOUT_S = 1.0
_RECOVERY_ATTEMPTS = 2
_RECONNECT_WINDOW_S = 20.0
_MAX_REPLAY_REQUESTS = 512
_MAX_REPLAY_BYTES = 512 * 1024
_TEMPORARY_CLOSE_CODE = 4000
_FINALIZE = '{"type": "finalize"}'
_RETRYABLE_SERVER_ERRORS = {
    408: ("request_timeout",),
    413: ("max_duration_reached",),
    429: ("limit_exceeded", "max_concurrent_connections_reached"),
    500: ("internal_error",),
    503: ("service_unavailable",),
}
_RETRYABLE_TRANSPORT_REASONS = frozenset(
    {
        "soniox_write_failed",
        "soniox_receive_failed",
        "soniox_keepalive_failed",
        "soniox_connection_ended",
        "soniox_stream_finished",
    }
)
_RETRYABLE_WS_CLOSE_CODES = frozenset({1000, 1001, 1006, 1011, 1012, 1013})

_SAFE_EXCEPTION_TYPES = frozenset(
    {
        "BrokenPipeError",
        "ConnectionClosed",
        "ConnectionClosedError",
        "ConnectionClosedOK",
        "ConnectionError",
        "ConnectionResetError",
        "JSONDecodeError",
        "OSError",
        "RuntimeError",
        "TimeoutError",
        "TypeError",
        "UnicodeDecodeError",
        "ValueError",
    }
)


def _safe_exception_type(exc: BaseException | None) -> str:
    if exc is None:
        return "none"
    name = type(exc).__name__
    return name if name in _SAFE_EXCEPTION_TYPES else "unclassified"


def _safe_code(value: object, *, maximum: int) -> int | str:
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= maximum:
        return value
    if isinstance(value, str) and 0 < len(value) <= 6 and value.isascii() and value.isdecimal():
        number = int(value)
        if number <= maximum:
            return number
    return "unclassified"


def _retryable_server_error(data: dict[str, Any], code: int | str) -> bool:
    expected_types = _RETRYABLE_SERVER_ERRORS.get(code) if isinstance(code, int) else None
    if expected_types is None:
        return False
    error_type = data.get("error_type")
    error = data.get("error")
    return ("error_type" not in data or error_type in expected_types) and (
        "error" not in data or isinstance(error, str)
    )


def _retryable_transport_failure(reason: str, exception: BaseException | None, ws: Any) -> bool:
    if reason not in _RETRYABLE_TRANSPORT_REASONS:
        return False
    if isinstance(exception, ProtocolError):
        return False
    close = getattr(exception, "rcvd", None)
    code = getattr(close, "code", None)
    if code is None:
        code = getattr(exception, "code", None)
    if code is None and ws is not None:
        code = getattr(ws, "close_code", None)
    return code is None or _safe_code(code, maximum=65535) in _RETRYABLE_WS_CLOSE_CODES


def _elapsed_ms(now: float, then: float | None) -> int | str:
    return max(0, int((now - then) * 1000)) if then is not None else "none"


class _StreamFailure(RuntimeError):
    def __init__(
        self,
        reason: str,
        *,
        retryable: bool = True,
        code: int | str = "none",
        detail: str = "none",
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable
        self.code = code
        self.detail = detail


def _message_object(message: str | bytes) -> dict[str, Any] | None:
    data = json.loads(message)
    return data if isinstance(data, dict) else None


def _same_websocket_origin(first: str, second: str) -> bool:
    try:
        start, resume = urlsplit(first), urlsplit(second)
        default_port = 443 if start.scheme == "wss" else 80
        start_port, resume_port = start.port, resume.port
        return (
            resume.scheme == start.scheme
            and start.hostname is not None
            and resume.hostname == start.hostname
            and (resume_port if resume_port is not None else default_port)
            == (start_port if start_port is not None else default_port)
            and resume.username is None
            and resume.password is None
            and not resume.fragment
        )
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class _FinalizeRequest:
    completion: asyncio.Future[None] | None = None
    padding_pcm16le: bytes = b""
    identity: STTProviderTurnIdentity | None = None
    turn: _TurnDiagnostics | None = None


@dataclass(slots=True)
class _TurnDiagnostics:
    identity: STTProviderTurnIdentity
    channel: Literal["self", "peer"]
    finalize_requested_at: float | None = None
    finalize_written_at: float | None = None
    fin_received: bool = False
    fin_accepted: bool = False
    logged: bool = False


@dataclass(frozen=True, slots=True)
class _AudioWrite:
    pcm16le: bytes
    completion: asyncio.Future[None]


@dataclass(frozen=True, slots=True)
class _FinalToken:
    text: str
    start_ms: int | None
    end_ms: int | None
    language: str = ""
    speaker_id: str | None = None
    attribution_state: str = "missing"


def validate_soniox_connection(
    *, endpoint: str, keepalive_interval_s: float, trailing_silence_ms: int
) -> None:
    if not endpoint:
        raise PermanentSTTScopedSessionError("endpoint must be non-empty")
    try:
        parse_uri(endpoint)
    except InvalidURI, ValueError:
        raise PermanentSTTScopedSessionError("configure a valid WebSocket endpoint") from None
    if keepalive_interval_s <= 0:
        raise PermanentSTTScopedSessionError("keepalive_interval_s must be > 0")
    if trailing_silence_ms < 0:
        raise PermanentSTTScopedSessionError("trailing_silence_ms must be >= 0")


@dataclass(slots=True)
class SonioxRealtimeSTTBackend(STTBackend):
    """Soniox Realtime STT Backend using WebSocket API."""

    api_key: str
    language_hints: Sequence[str]
    context_terms: Sequence[str] = ()
    model: str = "stt-rt-v6"
    endpoint: str = "wss://stt-rt.soniox.com/transcribe-websocket"
    sample_rate_hz: int = 16000
    keepalive_interval_s: float = 10.0
    trailing_silence_ms: int = 100
    enable_language_identification: bool = False
    enable_speaker_diarization: bool = True
    language_hints_strict: bool = False
    connect_timeout_s: float = 5.0
    _starting_sessions: list[STTBackendSession] = field(
        init=False, default_factory=list, repr=False
    )

    async def open_session(
        self,
        *,
        projection: STTSessionProjection = LEGACY_STT_SESSION_PROJECTION,
    ) -> STTBackendSession:
        if self.sample_rate_hz not in (8000, 16000):
            raise PermanentSTTScopedSessionError("sample_rate_hz must be 8000 or 16000")
        if not self.api_key:
            raise PermanentSTTScopedSessionError("api_key must be non-empty")
        validate_soniox_connection(
            endpoint=self.endpoint,
            keepalive_interval_s=self.keepalive_interval_s,
            trailing_silence_ms=self.trailing_silence_ms,
        )
        if self.connect_timeout_s <= 0:
            raise PermanentSTTScopedSessionError("connect_timeout_s must be > 0")
        if self.language_hints_strict and not self.language_hints:
            raise PermanentSTTScopedSessionError("language_hints_strict requires language_hints")

        if self._starting_sessions:
            await self.close()
        session = _SonioxSession(
            api_key=self.api_key,
            model=self.model,
            endpoint=self.endpoint,
            sample_rate_hz=self.sample_rate_hz,
            language_hints=list(self.language_hints),
            context_terms=list(self.context_terms),
            keepalive_interval_s=self.keepalive_interval_s,
            trailing_silence_ms=self.trailing_silence_ms,
            enable_language_identification=self.enable_language_identification,
            enable_speaker_diarization=self.enable_speaker_diarization,
            language_hints_strict=self.language_hints_strict,
            connect_timeout_s=self.connect_timeout_s,
            projection=projection,
        )
        try:
            await session.start()
        except BaseException as primary:
            diagnostics = recognition_failure_diagnostics(
                primary,
                provider="soniox",
                channel=None,
                operation="readiness",
                reason="provider_not_ready",
            )
            primary.failure_diagnostics = diagnostics
            session._failure_diagnostics = diagnostics
            try:
                await session.close()
            except BaseException as cleanup:
                self._starting_sessions.append(session)
                cleanup_diagnostics = getattr(cleanup, "failure_diagnostics", None)
                if not isinstance(cleanup_diagnostics, ErrorDiagnostics):
                    cleanup_diagnostics = recognition_cleanup_failure(
                        cleanup, provider="soniox", channel=None, primary=diagnostics
                    )
                primary.failure_diagnostics = replace(
                    diagnostics,
                    causes=(*diagnostics.causes, cleanup_diagnostics),
                )
            raise
        return session

    async def close(self) -> None:
        for session in tuple(self._starting_sessions):
            await session.close()
            self._starting_sessions.remove(session)

    @staticmethod
    async def verify_api_key(
        api_key: str, *, endpoint: str = "wss://stt-rt.soniox.com/transcribe-websocket"
    ) -> bool:
        if not api_key:
            return False

        async def _check() -> bool:
            try:
                async with network_clients.external_websocket_connect(
                    endpoint,
                    additional_headers={"Authorization": f"Bearer {api_key}"},
                    ping_interval=None,
                    open_timeout=5,
                    same_origin_only=True,
                ) as ws:
                    config = {
                        "model": "stt-rt-v6",
                        "audio_format": "pcm_s16le",
                        "sample_rate": 16000,
                        "num_channels": 1,
                        "enable_endpoint_detection": False,
                    }
                    await ws.send(json.dumps(config))
                    try:
                        message = await asyncio.wait_for(ws.recv(), timeout=3.0)
                    except asyncio.TimeoutError:
                        return True
                    if isinstance(message, bytes):
                        message = message.decode("utf-8", errors="ignore")
                    try:
                        data = json.loads(message)
                    except json.JSONDecodeError as exc:
                        exc.failure_diagnostics = recognition_failure_diagnostics(
                            exc,
                            provider="soniox",
                            channel=None,
                            operation="probe",
                            reason="soniox_protocol_ambiguity",
                        )
                        raise
                    if not isinstance(data, dict):
                        error = TypeError("Soniox verification response was not an object")
                        error.failure_diagnostics = recognition_failure_diagnostics(
                            error,
                            provider="soniox",
                            channel=None,
                            operation="probe",
                            reason="soniox_protocol_ambiguity",
                        )
                        raise error
                    if "error" in data or "error_code" in data or "error_type" in data:
                        code = _safe_code(data.get("error_code"), maximum=999999)
                        diagnostics = recognition_failure_diagnostics(
                            None,
                            provider="soniox",
                            channel=None,
                            operation="probe",
                            reason="soniox_request_failed",
                        )
                        if type(code) is int:
                            diagnostics = replace(
                                diagnostics,
                                status_code=code if 100 <= code <= 599 else None,
                                category={
                                    401: "auth",
                                    403: "auth",
                                    408: "timeout",
                                    429: "rate_limit",
                                    500: "service_unavailable",
                                    502: "service_unavailable",
                                    503: "service_unavailable",
                                    504: "service_unavailable",
                                }.get(code, "unknown"),
                                fields={**diagnostics.fields, "provider_code": code},
                            )
                        error = RuntimeError("Soniox request failed")
                        error.failure_diagnostics = diagnostics
                        raise error
                    return True
            except Exception:
                raise

        return await _check()


@dataclass(slots=True)
class _SonioxSession(STTBackendSession):
    """Internal session using Soniox WebSocket API."""

    api_key: str
    model: str
    endpoint: str
    sample_rate_hz: int
    language_hints: list[str]
    context_terms: list[str]
    keepalive_interval_s: float
    trailing_silence_ms: int
    connect_timeout_s: float
    enable_language_identification: bool = False
    enable_speaker_diarization: bool = True
    language_hints_strict: bool = False
    projection: STTSessionProjection = LEGACY_STT_SESSION_PROJECTION
    max_session_age_s: ClassVar[float] = SONIOX_MAX_SESSION_AGE_S

    speaker_session_scope: str = field(init=False, default_factory=lambda: uuid4().hex)
    _event_projection: STTSessionEventProjection = field(init=False, repr=False)
    _failure_diagnostics: ErrorDiagnostics | None = field(init=False, default=None, repr=False)
    _failure_terminal: STTProviderTurnTerminal | None = field(init=False, default=None, repr=False)
    _failure_cause: BaseException | None = field(init=False, default=None, repr=False)
    _active_write: asyncio.Future[None] | None = field(init=False, default=None, repr=False)
    _audio_q: asyncio.Queue[bytes | _AudioWrite | object] = field(init=False, repr=False)
    _ws: Any = field(init=False, default=None, repr=False)
    _send_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _recv_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _keepalive_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _recovery_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _recovery_deadline: float | None = field(init=False, default=None, repr=False)
    _recovery_attempts_left: int = field(init=False, default=0, repr=False)
    _socket_close_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _temporary_socket: bool = field(init=False, default=False)
    _reconnect_url: str | None = field(init=False, default=None, repr=False)
    _reconnect_token: str | None = field(init=False, default=None, repr=False)
    _unsequenced_stream: bool = field(init=False, default=False)
    _last_response_seq: int = field(init=False, default=0)
    _sent_request: int = field(init=False, default=0)
    _acked_request: int = field(init=False, default=0)
    _unacked: deque[str | bytes] = field(init=False, default_factory=deque, repr=False)
    _unacked_bytes: int = field(init=False, default=0)
    _pong: tuple[int, int, asyncio.Event] | None = field(init=False, default=None, repr=False)
    _recv_lock: asyncio.Lock = field(init=False, default_factory=asyncio.Lock, repr=False)
    _deferred_responses: deque[tuple[float, int, str | bytes | dict[str, Any]]] = field(
        init=False, default_factory=deque, repr=False
    )
    _deferred_response_bytes: int = field(init=False, default=0)
    _deferred_drained: asyncio.Event = field(init=False, default_factory=asyncio.Event, repr=False)
    _failed_recovery_drain_until: float | None = field(init=False, default=None)
    _terminal_queued: bool = field(init=False, default=False)
    _stream_ended: bool = field(init=False, default=False)
    _send_lock: asyncio.Lock = field(init=False, default_factory=asyncio.Lock, repr=False)
    _stopped: bool = field(init=False, default=False)
    _last_wire_response_at: float | None = field(init=False, default=None)
    _pending_tokens: list[_FinalToken] = field(init=False, default_factory=list)
    _pending_last_end_ms: int | None = field(init=False, default=None)
    _final_tokens: list[_FinalToken] = field(init=False, default_factory=list)
    _pending_finalize_requests: int = field(init=False, default=0)
    _scoped_provenance: list[STTNativeProvenance] = field(
        init=False, default_factory=list, repr=False
    )
    _scoped_tokens: list[_FinalToken] = field(init=False, default_factory=list, repr=False)
    _peer_had_provisional: bool = field(init=False, default=False)
    _scoped_channel: Literal["self", "peer"] | None = field(init=False, default=None, repr=False)
    _turn_diagnostics: _TurnDiagnostics | None = field(init=False, default=None, repr=False)
    _session_open_at: float | None = field(init=False, default=None, repr=False)
    _last_rx_at: float | None = field(init=False, default=None, repr=False)
    _session_fault_logged: bool = field(init=False, default=False, repr=False)
    _local_cleanup_started: bool = field(init=False, default=False, repr=False)

    def __post_init__(self) -> None:
        self._event_projection = STTSessionEventProjection(self.projection)
        self._audio_q = asyncio.Queue(maxsize=258)
        self._deferred_drained.set()

    async def _open_socket(self, url: str) -> Any:
        return await network_clients.external_websocket_connect(
            url,
            additional_headers={"Authorization": f"Bearer {self.api_key}"},
            ping_interval=None,
            open_timeout=self.connect_timeout_s,
            close_timeout=0.4,
            same_origin_only=True,
        )

    async def _close_socket(self) -> None:
        ws = self._ws
        if ws is None:
            return
        task = self._socket_close_task
        if task is None:
            closing = ws.close(code=_TEMPORARY_CLOSE_CODE) if self._temporary_socket else ws.close()
            task = self._socket_close_task = asyncio.create_task(closing)
        try:
            await asyncio.shield(task)
        finally:
            if task.done() and self._socket_close_task is task:
                self._socket_close_task = None
                if not task.cancelled() and task.exception() is None:
                    self._ws = None

    async def start(self) -> None:
        import websockets

        config: dict[str, Any] = {
            "model": self.model,
            "audio_format": "pcm_s16le",
            "sample_rate": self.sample_rate_hz,
            "num_channels": 1,
            "enable_endpoint_detection": False,
            "enable_language_identification": self.enable_language_identification,
            "enable_speaker_diarization": self.enable_speaker_diarization,
            "enable_reconnect": not self.projection.command,
        }
        if self.language_hints:
            config["language_hints"] = self.language_hints
            if self.language_hints_strict:
                config["language_hints_strict"] = True
        if self.context_terms:
            config["context"] = {"terms": self.context_terms}

        try:
            self._ws = await self._open_socket(self.endpoint)
        except websockets.exceptions.InvalidStatus as exc:
            status = _safe_code(exc.response.status_code, maximum=999999)
            if status in _RETRYABLE_SERVER_ERRORS:
                exc.readiness_retryable = True
                raise
            raise PermanentSTTScopedSessionError("soniox_connection_rejected") from exc
        except (
            websockets.exceptions.InvalidHandshake,
            websockets.exceptions.InvalidURI,
            ValueError,
        ) as exc:
            raise PermanentSTTScopedSessionError("soniox_connection_rejected") from exc
        self._session_open_at = time.monotonic()
        try:
            configuration = json.dumps(config)
        except (TypeError, ValueError) as exc:
            raise PermanentSTTScopedSessionError("soniox_configuration_invalid") from exc
        try:
            await self._ws.send(configuration)
        except Exception as exc:
            if isinstance(exc, websockets.exceptions.ConnectionClosed):
                while True:
                    try:
                        message = await self._ws.recv()
                    except websockets.exceptions.ConnectionClosed:
                        break
                    if isinstance(message, bytes):
                        message = message.decode("utf-8", errors="ignore")
                    try:
                        data = json.loads(message)
                    except json.JSONDecodeError, UnicodeDecodeError:
                        continue
                    if not isinstance(data, dict) or not any(
                        key in data for key in ("error", "error_code", "error_type")
                    ):
                        continue
                    await self._handle_message(message)
                    code = _safe_code(data.get("error_code"), maximum=999999)
                    error = (
                        PermanentSTTScopedSessionError("soniox_request_failed")
                        if not _retryable_server_error(data, code)
                        else RuntimeError("soniox_request_failed")
                    )
                    error.failure_diagnostics = self._failure_diagnostics
                    error.readiness_retryable = not isinstance(
                        error, PermanentSTTScopedSessionError
                    )
                    raise error from exc
            if not _retryable_transport_failure("soniox_write_failed", exc, self._ws):
                raise PermanentSTTScopedSessionError("soniox_connection_rejected") from exc
            exc.readiness_retryable = True
            raise
        self._send_task = asyncio.create_task(self._send_loop())
        self._recv_task = asyncio.create_task(self._recv_loop())
        self._keepalive_task = asyncio.create_task(self._ping_loop())

    def _acknowledge(self, request: int) -> None:
        if self.projection.command:
            self._acked_request = request
            return
        while self._acked_request < request:
            self._unacked_bytes -= len(self._unacked.popleft())
            self._acked_request += 1

    async def _await_recovery(self, *, wait_for_results: bool = True) -> None:
        task = self._recovery_task
        if task is not None:
            try:
                await asyncio.shield(task)
            except _StreamFailure:
                if not self._deferred_drained.is_set():
                    if self._failed_recovery_drain_until is None:
                        self._failed_recovery_drain_until = (
                            asyncio.get_running_loop().time() + _FAILED_RECOVERY_DRAIN_S
                        )
                    if wait_for_results:
                        try:
                            async with asyncio.timeout_at(self._failed_recovery_drain_until):
                                await self._deferred_drained.wait()
                        except TimeoutError:
                            pass
                raise
            if self._recovery_task is task:
                self._recovery_task = None

    async def _try_recover(
        self, ws: Any, reason: str, exception: BaseException | None = None
    ) -> bool:
        if (
            self._stopped
            or self.projection.command
            or self._stream_ended
            or self._terminal_queued
            or isinstance(exception, _StreamFailure)
            or self._event_projection.retired
        ):
            return False
        if self._recovery_task is None:
            if ws is not self._ws:
                return self._ws is not None
            if (
                self._reconnect_token is None
                or self._reconnect_url is None
                or not _retryable_transport_failure(reason, exception, ws)
            ):
                return False
            self._temporary_socket = True
            self._recovery_task = asyncio.create_task(self._recover(self._reconnect_url))
        await self._await_recovery()
        return True

    async def _recover(self, url: str) -> None:
        loop = asyncio.get_running_loop()
        if self._recovery_deadline is None:
            remaining = _RECOVERY_TIMEOUT_S
            if self._last_wire_response_at is not None:
                remaining = min(
                    remaining, self._last_wire_response_at + _RECONNECT_WINDOW_S - time.monotonic()
                )
            self._recovery_deadline = loop.time() + remaining
            self._recovery_attempts_left = _RECOVERY_ATTEMPTS
        deadline = self._recovery_deadline
        if loop.time() >= deadline:
            raise _StreamFailure("soniox_reconnect_timeout")
        try:
            async with asyncio.timeout_at(deadline):
                while self._recovery_attempts_left:
                    self._recovery_attempts_left -= 1
                    self._temporary_socket = True
                    try:
                        await self._close_socket()
                    except Exception:
                        raise _StreamFailure("soniox_reconnect_cleanup_failed") from None
                    try:
                        async with asyncio.timeout(_RECOVERY_ATTEMPT_TIMEOUT_S):
                            await self._resume_socket(url)
                        return
                    except InvalidStatus as exc:
                        code = _safe_code(exc.response.status_code, maximum=599)
                        if code not in _RETRYABLE_SERVER_ERRORS and code not in (502, 504):
                            raise _StreamFailure(
                                "soniox_reconnect_refused", code=code, retryable=code in (404, 410)
                            ) from None
                    except OSError, ConnectionClosed:
                        continue
        except TimeoutError:
            raise _StreamFailure("soniox_reconnect_timeout") from None
        except ValueError, InvalidHandshake, InvalidURI, ProtocolError:
            raise _StreamFailure(
                "soniox_protocol_ambiguity", retryable=False, detail="invalid_reconnect_response"
            ) from None
        raise _StreamFailure("soniox_reconnect_exhausted")

    async def _resume_socket(self, url: str) -> None:
        ws = self._ws = await self._open_socket(url)
        task = asyncio.current_task()
        if (
            self._stopped
            or self._event_projection.retired
            or (task is not None and task.cancelling())
        ):
            raise asyncio.CancelledError
        await ws.send(
            json.dumps(
                {
                    "type": "reconnect",
                    "reconnect_token": self._reconnect_token,
                    "last_seq": self._last_response_seq,
                }
            )
        )
        reply = _message_object(await ws.recv())
        if reply is not None and any(key in reply for key in ("error", "error_code", "error_type")):
            error_type = reply.get("error_type")
            code = _safe_code(reply.get("error_code"), maximum=599)
            if error_type == "connection_replaced":
                raise _StreamFailure("soniox_connection_replaced")
            if error_type == "reconnect_failed":
                raise _StreamFailure("soniox_reconnect_refused")
            raise _StreamFailure(
                "soniox_request_failed", code=code, retryable=_retryable_server_error(reply, code)
            )
        if reply is None or reply.get("type") != "reconnected":
            raise ValueError("Missing Soniox reconnect acknowledgment")
        token, request = reply.get("reconnect_token"), reply.get("last_request")
        if (
            not isinstance(token, str)
            or not token
            or type(request) is not int
            or not self._acked_request <= request <= self._sent_request
        ):
            raise ValueError("Invalid Soniox reconnect acknowledgment")
        self._reconnect_token = token
        self._temporary_socket = False
        self._last_wire_response_at = time.monotonic()
        self._pong = None
        self._acknowledge(request)
        for payload in self._unacked:
            await ws.send(payload)

    async def _write_request(self, payload: str | bytes) -> None:
        async with self._send_lock:
            await self._await_recovery()
            ws = self._ws
            if self._stream_ended or ws is None:
                raise RuntimeError("Soniox stream ended")
            if self.projection.command:
                self._sent_request += 1
            elif not self._unsequenced_stream:
                if (
                    len(self._unacked) >= _MAX_REPLAY_REQUESTS
                    or self._unacked_bytes + len(payload) > _MAX_REPLAY_BYTES
                ):
                    raise _StreamFailure("soniox_replay_buffer_overflow")
                self._sent_request += 1
                self._unacked.append(payload)
                self._unacked_bytes += len(payload)
            try:
                await ws.send(payload)
            except Exception as exc:
                if not await self._try_recover(ws, "soniox_write_failed", exc):
                    raise
            await self._await_recovery()

    async def _transport_failed(self, reason: str, exc: Exception) -> None:
        self._put_event(exc)
        if isinstance(exc, _StreamFailure):
            await self._scoped_transport_failure(
                exc.reason,
                orderly=False,
                exception=exc,
                protocol_detail=exc.detail,
                server_error_code=exc.code,
                failure_retryable=exc.retryable,
            )
        else:
            await self._scoped_transport_failure(reason, orderly=False, exception=exc)

    async def _send_loop(self) -> None:
        if self._ws is None:
            return
        try:
            while True:
                data = await self._audio_q.get()
                self._active_write = getattr(data, "completion", None)
                if data is _STOP:
                    await self._write_request("")
                    return
                if isinstance(data, _FinalizeRequest):
                    if (
                        data.turn is not None
                        and data.turn is self._turn_diagnostics
                        and data.identity == data.turn.identity
                    ):
                        if data.turn.finalize_requested_at is None:
                            data.turn.finalize_requested_at = time.monotonic()
                    if data.padding_pcm16le:
                        await self._write_request(data.padding_pcm16le)
                    await self._write_request(_FINALIZE)
                    written_at = time.monotonic()
                    if (
                        data.turn is not None
                        and data.turn is self._turn_diagnostics
                        and data.identity == data.turn.identity
                    ):
                        data.turn.finalize_written_at = written_at
                    self._resolve_write(data.completion, None)
                    continue
                if isinstance(data, _AudioWrite):
                    await self._write_request(data.pcm16le)
                    self._resolve_write(data.completion, None)
                    continue
                if isinstance(data, bytes):
                    await self._write_request(data)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._transport_failed("soniox_write_failed", exc)
        finally:
            self._fail_active_write(self._failure_cause)
            self._active_write = None
            self._fail_pending_writes()

    def _pop_deferred_response(self) -> tuple[float, str | bytes | dict[str, Any]]:
        observed_at, size, message = self._deferred_responses.popleft()
        self._deferred_response_bytes -= size
        return observed_at, message

    def _discard_deferred_responses(self) -> None:
        self._deferred_responses.clear()
        self._deferred_response_bytes = 0
        self._deferred_drained.set()

    async def _drain_after_failed_recovery(self) -> None:
        deadline = self._failed_recovery_drain_until
        if deadline is None:
            return
        loop = asyncio.get_running_loop()
        try:
            async with asyncio.timeout_at(deadline):
                while (
                    self._deferred_responses
                    and not self._stream_ended
                    and not self._event_projection.retired
                    and loop.time() < deadline
                ):
                    observed_at, message = self._pop_deferred_response()
                    await self._handle_message(message, observed_at=observed_at)
        except TimeoutError:
            pass
        finally:
            self._discard_deferred_responses()

    async def _recv_loop(self) -> None:
        try:
            while not self._stream_ended:
                try:
                    await self._await_recovery(wait_for_results=False)
                except _StreamFailure:
                    await self._drain_after_failed_recovery()
                    raise
                ws = self._ws
                if ws is None:
                    return
                try:
                    async with self._recv_lock:
                        if ws is not self._ws or self._recovery_task is not None:
                            continue
                        observed_at = None
                        if self._deferred_responses:
                            observed_at, message = self._pop_deferred_response()
                        else:
                            message = await ws.recv()
                except Exception as exc:
                    if await self._try_recover(ws, "soniox_receive_failed", exc):
                        continue
                    if not isinstance(exc, ConnectionClosedOK):
                        raise
                    message = None
                if ws is not self._ws or self._recovery_task is not None:
                    continue
                if message is None:
                    if await self._try_recover(ws, "soniox_connection_ended"):
                        continue
                    await self._scoped_transport_failure("soniox_connection_ended", orderly=True)
                    return
                if observed_at is None:
                    observed_at = self._last_wire_response_at = time.monotonic()
                    await self._handle_message(message, observed_at=observed_at)
                else:
                    try:
                        await self._handle_message(message, observed_at=observed_at)
                    finally:
                        if not self._deferred_responses:
                            self._deferred_drained.set()
                await asyncio.sleep(0)
        except Exception as exc:
            await self._transport_failed("soniox_receive_failed", exc)
        finally:
            self._stopped = True
            self._put_event(None)

    async def _ping_loop(self) -> None:
        interval = min(self.keepalive_interval_s, _PING_INTERVAL_CAP_S)
        loop = asyncio.get_running_loop()
        due = loop.time() + interval
        ping_id = 0
        try:
            while not (self._stream_ended or self._terminal_queued or self._stopped):
                await asyncio.sleep(max(0, due - loop.time()))
                await self._await_recovery()
                ws = self._ws
                if ws is None or self._stream_ended or self._terminal_queued or self._stopped:
                    return
                ping_id += 1
                due = loop.time() + interval
                received = None
                try:
                    async with asyncio.timeout_at(due):
                        async with self._send_lock:
                            if ws is not self._ws or self._recovery_task is not None:
                                continue
                            received = asyncio.Event()
                            self._pong = (ping_id, self._sent_request, received)
                            await ws.send(json.dumps({"type": "ping", "id": ping_id}))
                    try:
                        startup = self._last_wire_response_at is None
                        wait_until = loop.time() + self.connect_timeout_s if startup else due
                        async with asyncio.timeout_at(wait_until):
                            await received.wait()
                    except TimeoutError:
                        if received.is_set():
                            continue
                        if startup and self._last_wire_response_at is None:
                            raise _StreamFailure("soniox_reconnect_offer_timeout") from None
                        await self._read_ahead_for_pong(ws, received, interval)
                except Exception as exc:
                    if self._stopped or self._terminal_queued:
                        return
                    if isinstance(exc, TimeoutError) and received is not None and received.is_set():
                        continue
                    if not await self._try_recover(ws, "soniox_keepalive_failed", exc):
                        raise
        except Exception as exc:
            await self._transport_failed("soniox_keepalive_failed", exc)

    async def _read_ahead_for_pong(self, ws: Any, received: asyncio.Event, interval: float) -> None:
        async with asyncio.timeout(min(interval, _PONG_READAHEAD_CAP_S)):
            async with self._recv_lock:
                while not received.is_set() and ws is self._ws and self._recovery_task is None:
                    message = await ws.recv()
                    if (
                        ws is not self._ws
                        or self._recovery_task is not None
                        or self._stopped
                        or self._event_projection.retired
                    ):
                        return
                    if message is None:
                        raise ConnectionError("Soniox connection ended")
                    observed_at = self._last_wire_response_at = time.monotonic()
                    try:
                        data = _message_object(message)
                    except ValueError:
                        data = None
                    if data is not None and data.get("type") == "pong":
                        self._apply_stream_control(data)
                        continue
                    size = len(message)
                    if isinstance(message, str) and not message.isascii():
                        size *= 4
                    if (
                        len(self._deferred_responses) >= _MAX_DEFERRED_RESPONSES
                        or self._deferred_response_bytes + size > _MAX_DEFERRED_RESPONSE_BYTES
                    ):
                        raise _StreamFailure(
                            "soniox_token_buffer_overflow", detail="response_backlog_full"
                        )
                    self._deferred_responses.append(
                        (observed_at, size, data if data is not None else message)
                    )
                    self._deferred_response_bytes += size
                    self._deferred_drained.clear()
                    if data is not None and (
                        data.get("finished") is True
                        or any(key in data for key in ("error", "error_code", "error_type"))
                    ):
                        self._terminal_queued = True
                        return

    def _apply_stream_control(self, data: dict[str, Any]) -> bool:
        match data.get("type"):
            case "reconnect":
                token, url = data.get("reconnect_token"), data.get("reconnect_url")
                if (
                    self._unsequenced_stream
                    or self._reconnect_token is not None
                    or not isinstance(token, str)
                    or not token
                    or not isinstance(url, str)
                    or not _same_websocket_origin(self.endpoint, url)
                ):
                    raise _StreamFailure(
                        "soniox_protocol_ambiguity",
                        retryable=False,
                        detail="invalid_reconnect_offer",
                    )
                self._reconnect_token, self._reconnect_url = token, url
                return True
            case "pong":
                pong = self._pong
                if pong is not None and type(data.get("id")) is int and data["id"] == pong[0]:
                    self._acknowledge(pong[1])
                    pong[2].set()
                    self._pong = None
                    self._recovery_deadline = None
                return True
        return False

    async def _handle_message(
        self, message: str | bytes | dict[str, Any], *, observed_at: float | None = None
    ) -> None:
        if observed_at is None:
            observed_at = time.monotonic()
        self._last_rx_at = observed_at
        expected_identity = self._event_projection.active_identity
        fin_detail = (
            "fin_without_turn"
            if expected_identity is None
            else (
                "fin_before_seal"
                if not self._event_projection.sealed
                else "fin_pending_count_mismatch" if self._pending_finalize_requests != 1 else None
            )
        )
        try:
            data = message if isinstance(message, dict) else _message_object(message)
        except json.JSONDecodeError, UnicodeDecodeError:
            if self._event_projection.is_scoped:
                await self._scoped_transport_failure(
                    "soniox_protocol_ambiguity", orderly=False, protocol_detail="invalid_json"
                )
            return
        if data is None:
            if self._event_projection.is_scoped:
                await self._scoped_transport_failure(
                    "soniox_protocol_ambiguity",
                    orderly=False,
                    protocol_detail="invalid_message_shape",
                )
            return

        if self._apply_stream_control(data):
            return
        if data.get("error_type") == "connection_replaced":
            self._temporary_socket = True
            raise _StreamFailure("soniox_connection_replaced")
        if self._reconnect_token is not None and (
            "seq" in data or not any(key in data for key in ("error", "error_code", "error_type"))
        ):
            sequence = data.get("seq")
            if type(sequence) is int and 0 < sequence <= self._last_response_seq:
                return
            if type(sequence) is not int or sequence != self._last_response_seq + 1:
                raise _StreamFailure(
                    "soniox_protocol_ambiguity", retryable=False, detail="invalid_response_sequence"
                )
            self._last_response_seq = sequence
            self._recovery_deadline = None

        if "error" in data or "error_code" in data or "error_type" in data:
            self._put_event(RuntimeError("Soniox request failed"))
            server_error_code = (
                _safe_code(data.get("error_code"), maximum=999999)
                if "error_code" in data
                else "none"
            )
            await self._scoped_transport_failure(
                "soniox_request_failed",
                orderly=False,
                server_error_code=server_error_code,
                failure_retryable=_retryable_server_error(data, server_error_code),
            )
            return

        if (
            self._reconnect_token is None
            and not self._unsequenced_stream
            and "seq" not in data
            and "tokens" in data
        ):
            self._unsequenced_stream = True
            self._acknowledge(self._sent_request)

        tokens = data.get("tokens", [])
        if tokens is None:
            tokens = []
        if not isinstance(tokens, list):
            if self._event_projection.is_scoped:
                await self._scoped_transport_failure(
                    "soniox_protocol_ambiguity",
                    orderly=False,
                    protocol_detail="invalid_tokens_shape",
                )
            return

        provisional: list[str] = []
        for token in tokens:
            if self._event_projection.retired:
                return
            identity = self._event_projection.active_identity
            if identity is not None and identity != expected_identity:
                return
            if not isinstance(token, dict):
                if self._event_projection.is_scoped:
                    await self._scoped_transport_failure(
                        "soniox_protocol_ambiguity",
                        orderly=False,
                        protocol_detail="invalid_token_shape",
                    )
                    return
                continue
            text = str(token.get("text", "") or "")
            is_final = bool(token.get("is_final"))
            if not is_final:
                if text not in {"<fin>", "<end>"}:
                    provisional.append(text)
                continue
            if text == "<fin>":
                if self._event_projection.is_scoped:
                    await self._resolve_scoped_fin(data, fin_detail=fin_detail)
                    if self._event_projection.retired:
                        return
                else:
                    self._flush_final()
                continue
            if text == "<end>":
                continue
            if self._event_projection.is_scoped and self._event_projection.active_identity is None:
                await self._scoped_transport_failure(
                    "soniox_idle_authoritative_text", orderly=False
                )
                return
            if len(self._pending_tokens) >= _MAX_TURN_FINAL_TOKENS:
                if self._event_projection.is_scoped:
                    await self._scoped_transport_failure(
                        "soniox_token_buffer_overflow", orderly=False
                    )
                else:
                    self._put_event(RuntimeError("Soniox token buffer overflow"))
                    self._pending_tokens.clear()
                    self._final_tokens.clear()
                    self._pending_last_end_ms = None
                    self._pending_finalize_requests = 0
                return
            start_ms = token.get("start_ms")
            if isinstance(start_ms, (int, float)) and not isinstance(start_ms, bool):
                start_ms = int(start_ms)
            else:
                start_ms = None
            end_ms = token.get("end_ms")
            if isinstance(end_ms, (int, float)):
                end_ms = int(end_ms)
                self._pending_last_end_ms = end_ms
            else:
                end_ms = None
            language = ""
            if self.enable_language_identification:
                raw_language = token.get("language")
                if isinstance(raw_language, str):
                    language = raw_language.strip().lower()
            speaker_id = None
            if self.enable_speaker_diarization:
                raw_speaker = token.get("speaker")
                if isinstance(raw_speaker, str | int) and not isinstance(raw_speaker, bool):
                    speaker_id = str(raw_speaker).strip() or None
            attribution_state = "identified" if speaker_id is not None else "missing"
            if self.enable_speaker_diarization and "speaker" in token and speaker_id is None:
                attribution_state = "malformed"
            final_token = _FinalToken(
                text=text,
                start_ms=start_ms,
                end_ms=end_ms,
                language=language,
                speaker_id=speaker_id,
                attribution_state=attribution_state,
            )
            self._pending_tokens.append(final_token)
            if not await self._emit_scoped_token(final_token, token, data, observed_at=observed_at):
                if self._event_projection.is_scoped:
                    return
        identity = self._event_projection.active_identity
        if self._event_projection.is_scoped and (
            (identity is not None and identity != expected_identity)
            or self._event_projection.retired
        ):
            return
        if (
            identity is not None
            and self._event_projection.channel == "peer"
            and (provisional or self._peer_had_provisional)
        ):
            sequence = self._event_projection.next_update_sequence(identity)
            if sequence is not None:
                accepted = await self._event_projection.admit_update(
                    STTProviderTurnUpdate(
                        identity=identity,
                        sequence=sequence,
                        stability="provisional",
                        assembly="replace",
                        text="".join(token.text for token in self._scoped_tokens)
                        + "".join(provisional),
                        observed_at=observed_at,
                    )
                )
                if not accepted:
                    return
        self._peer_had_provisional = bool(provisional) if identity is not None else False

        if data.get("finished") is True:
            await self._scoped_transport_failure("soniox_stream_finished", orderly=True)
            self._stopped = True

    async def _emit_scoped_token(
        self,
        final_token: _FinalToken,
        token: dict[str, Any],
        message: dict[str, Any],
        *,
        observed_at: float,
    ) -> bool:
        identity = self._event_projection.active_identity
        if identity is None:
            return not self._event_projection.is_scoped
        request_id = message.get("request_id")
        provenance = STTNativeProvenance(
            native_request_id=str(request_id) if request_id is not None else None,
        )
        self._scoped_tokens.append(final_token)
        self._scoped_provenance.append(provenance)
        sequence = self._event_projection.next_update_sequence(identity)
        if sequence is None:
            return False
        runs = ()
        if self.enable_language_identification:
            runs = (FinalLanguageRun(text=final_token.text, language=final_token.language),)
        speaker_runs = ()
        if self.enable_speaker_diarization:
            speaker_runs = (
                FinalSpeakerRun(
                    text=final_token.text,
                    speaker_id=final_token.speaker_id,
                    session_scope=self.speaker_session_scope,
                    source_start_ms=final_token.start_ms,
                    source_end_ms=final_token.end_ms,
                    source="soniox",
                    attribution_state=final_token.attribution_state,
                ),
            )
        return await self._event_projection.admit_update(
            STTProviderTurnUpdate(
                identity=identity,
                sequence=sequence,
                stability="stable",
                assembly="append",
                text=final_token.text,
                final_language_runs=runs,
                final_speaker_runs=speaker_runs,
                provenance=provenance,
                observed_at=observed_at,
            )
        )

    async def _resolve_scoped_fin(self, message: dict[str, Any], *, fin_detail: str | None) -> None:
        diagnostic = self._turn_diagnostics
        if diagnostic is not None:
            diagnostic.fin_received = True
        identity = self._event_projection.active_identity
        detail = fin_detail if identity is not None else "fin_without_turn"
        if detail is not None:
            await self._scoped_transport_failure(
                "soniox_protocol_ambiguity", orderly=False, protocol_detail=detail
            )
            return
        self._pending_finalize_requests -= 1
        request_id = message.get("request_id")
        provenance = STTNativeProvenance(
            native_request_id=str(request_id) if request_id is not None else None,
            barrier="manual_finalize",
        )
        self._scoped_provenance.append(provenance)
        text = "".join(token.text for token in self._scoped_tokens)
        runs = self._language_runs_for_tokens(self._scoped_tokens)
        speaker_runs = self._speaker_runs_for_tokens(self._scoped_tokens)
        accepted = await self._event_projection.admit_terminal(
            STTProviderTurnTerminal(
                identity=identity,
                outcome="final" if text else "empty",
                text=text,
                final_language_runs=runs,
                final_speaker_runs=speaker_runs,
                text_authority="authoritative",
                epoch_disposition="reuse",
                provenance=tuple(self._scoped_provenance),
            )
        )
        if not accepted:
            return
        if diagnostic is not None:
            diagnostic.fin_accepted = True
        self._log_scoped_summary(trigger="fin")
        self._clear_scoped_turn()

    def _language_runs_for_tokens(
        self,
        tokens: list[_FinalToken],
    ) -> tuple[FinalLanguageRun, ...]:
        if not self.enable_language_identification or not tokens:
            return ()
        runs: list[FinalLanguageRun] = []
        parts: list[str] = []
        language = tokens[0].language
        for token in tokens:
            if token.language != language:
                runs.append(FinalLanguageRun("".join(parts), language))
                parts.clear()
                language = token.language
            parts.append(token.text)
        runs.append(FinalLanguageRun("".join(parts), language))
        return tuple(runs)

    def _speaker_runs_for_tokens(
        self,
        tokens: list[_FinalToken],
    ) -> tuple[FinalSpeakerRun, ...]:
        if not self.enable_speaker_diarization:
            return ()
        runs: list[FinalSpeakerRun] = []
        previous_token_end_ms: int | None = None
        has_previous_token = False
        for token in tokens:
            overlaps_previous = has_previous_token and (
                previous_token_end_ms is None
                or token.start_ms is None
                or token.start_ms < previous_token_end_ms
            )
            if (
                runs
                and runs[-1].speaker_id == token.speaker_id
                and runs[-1].attribution_state == token.attribution_state
            ):
                previous = runs[-1]
                runs[-1] = FinalSpeakerRun(
                    text=previous.text + token.text,
                    speaker_id=token.speaker_id,
                    session_scope=self.speaker_session_scope,
                    source_start_ms=previous.source_start_ms,
                    source_end_ms=token.end_ms,
                    overlaps_previous=previous.overlaps_previous or overlaps_previous,
                    source="soniox",
                    attribution_state=previous.attribution_state,
                )
            else:
                runs.append(
                    FinalSpeakerRun(
                        text=token.text,
                        speaker_id=token.speaker_id,
                        session_scope=self.speaker_session_scope,
                        source_start_ms=token.start_ms,
                        source_end_ms=token.end_ms,
                        overlaps_previous=overlaps_previous,
                        source="soniox",
                        attribution_state=token.attribution_state,
                    )
                )
            previous_token_end_ms = token.end_ms
            has_previous_token = True
        return tuple(runs)

    def _clear_scoped_turn(self) -> None:
        self._scoped_provenance.clear()
        self._scoped_tokens.clear()
        self._peer_had_provisional = False
        self._scoped_channel = None
        self._pending_tokens.clear()
        self._final_tokens.clear()
        self._pending_last_end_ms = None
        self._pending_finalize_requests = 0
        self._turn_diagnostics = None

    def _log_scoped_summary(
        self,
        *,
        trigger: str,
        reason: str = "none",
        protocol_detail: str = "none",
        server_error_code: int | str = "none",
        exception: BaseException | None = None,
        idle_fin_received: bool = False,
    ) -> None:
        if not self._event_projection.is_scoped:
            return
        turn = self._turn_diagnostics
        if turn is None:
            if trigger in ("abort", "local_stop", "local_close"):
                return
            if self._session_fault_logged or self._local_cleanup_started:
                return
            self._session_fault_logged = True
        elif turn.logged:
            return
        else:
            turn.logged = True
        now = time.monotonic()
        requested_at = turn.finalize_requested_at if turn is not None else None
        written_at = turn.finalize_written_at if turn is not None else None
        close = getattr(exception, "rcvd", None)
        code = getattr(close, "code", None)
        if code is None:
            code = getattr(exception, "code", None)
        if code is None and self._ws is not None:
            code = getattr(self._ws, "close_code", None)
        logger.info(
            "[Soniox] %s channel=%s utterance_id=%s epoch=%s turn=%s "
            "trigger=%s reason=%s session_age_ms=%s diarization=%s "
            "finalize_requested=%s finalize_written=%s finalize_queue_ms=%s "
            "since_finalize_requested_ms=%s since_finalize_written_ms=%s "
            "fin_received=%s fin_accepted=%s protocol_detail=%s "
            "last_rx_age_ms=%s server_error_code=%s ws_close_code=%s exception_type=%s",
            "turn_end" if turn is not None else "session_fault",
            turn.channel if turn is not None else "none",
            turn.identity.segment.segment_id if turn is not None else "none",
            (
                turn.identity.provider_epoch_id
                if turn is not None
                else self._event_projection.provider_epoch_id
            ),
            turn.identity.provider_turn_id if turn is not None else "none",
            trigger,
            reason,
            _elapsed_ms(now, self._session_open_at),
            str(self.enable_speaker_diarization).lower(),
            str(requested_at is not None).lower(),
            str(written_at is not None).lower(),
            _elapsed_ms(written_at, requested_at) if written_at is not None else "none",
            _elapsed_ms(now, requested_at),
            _elapsed_ms(now, written_at),
            str(turn.fin_received if turn is not None else idle_fin_received).lower(),
            str(turn.fin_accepted if turn is not None else False).lower(),
            protocol_detail,
            _elapsed_ms(now, self._last_rx_at),
            server_error_code,
            _safe_code(code, maximum=65535) if code is not None else "none",
            _safe_exception_type(exception),
        )

    async def _scoped_transport_failure(
        self,
        reason: str,
        *,
        orderly: bool,
        protocol_detail: str = "none",
        server_error_code: int | str = "none",
        exception: BaseException | None = None,
        failure_retryable: bool | None = None,
    ) -> None:
        if failure_retryable is None:
            failure_retryable = _retryable_transport_failure(reason, exception, self._ws)
        identity = self._event_projection.active_identity
        if self._event_projection.is_scoped and (
            self._event_projection.retired or self._failure_diagnostics is not None
        ):
            self._fail_active_write(exception)
            return
        self._stream_ended = True
        trigger = (
            "provider_error"
            if reason == "soniox_request_failed"
            else (
                "protocol_error"
                if reason
                in (
                    "soniox_protocol_ambiguity",
                    "soniox_idle_authoritative_text",
                    "soniox_token_buffer_overflow",
                )
                else "transport_error"
            )
        )
        self._log_scoped_summary(
            trigger=trigger,
            reason=reason,
            protocol_detail=protocol_detail,
            server_error_code=server_error_code,
            exception=exception,
            idle_fin_received=protocol_detail == "fin_without_turn",
        )
        provider_turn_id = identity.provider_turn_id if identity is not None else None
        diagnostics = recognition_failure_diagnostics(
            exception,
            provider="soniox",
            channel=self._event_projection.channel or "unknown",
            operation="protocol" if trigger == "protocol_error" else "receive",
            reason=reason,
            identity=identity,
        )
        if type(server_error_code) is int:
            diagnostics = replace(
                diagnostics,
                status_code=server_error_code if 100 <= server_error_code <= 599 else None,
                fields={**diagnostics.fields, "provider_code": server_error_code},
                category={
                    401: "auth",
                    403: "auth",
                    408: "timeout",
                    429: "rate_limit",
                    500: "service_unavailable",
                    502: "service_unavailable",
                    503: "service_unavailable",
                    504: "service_unavailable",
                }.get(server_error_code, "unknown"),
            )
        elif reason in {"soniox_reconnect_offer_timeout", "soniox_reconnect_timeout"}:
            diagnostics = replace(diagnostics, category="timeout")
        self._failure_diagnostics = diagnostics
        terminal = None
        if identity is not None:
            text = "".join(token.text for token in self._scoped_tokens)
            self._failure_cause = exception
            terminal = self._failure_terminal = STTProviderTurnTerminal(
                identity=identity,
                outcome="degraded" if text else "failed",
                text=text,
                final_language_runs=self._language_runs_for_tokens(self._scoped_tokens),
                final_speaker_runs=self._speaker_runs_for_tokens(self._scoped_tokens),
                text_authority="degraded" if text else "none",
                failure_reason=reason,
                failure_retryable=failure_retryable,
                epoch_disposition="retire",
                provenance=tuple(self._scoped_provenance),
                failure_diagnostics=diagnostics,
            )
        self._fail_active_write(exception)
        if terminal is not None:
            self._event_projection.retire_for_terminal()
            generation = self._event_projection.terminal_admission_generation
            accepted = await self._event_projection.admit_terminal(terminal)
            if not accepted and generation != self._event_projection.terminal_admission_generation:
                return
        self._clear_scoped_turn()
        self._event_projection.end_epoch(
            orderly=orderly,
            reason=reason,
            provider_turn_id=provider_turn_id,
            failure_retryable=failure_retryable,
            failure_diagnostics=diagnostics,
        )

    def _fail_active_write(self, error: BaseException | None) -> None:
        completion = self._active_write
        if completion is not None and not completion.done():
            self._resolve_failed_write(completion, error or RuntimeError("Soniox writer stopped"))

    def _resolve_failed_write(
        self, completion: asyncio.Future[None] | None, error: BaseException
    ) -> None:
        if completion is None or completion.done():
            return
        if self._failure_terminal is not None:
            error = STTScopedWriteFailure(self._failure_terminal, error)
        self._resolve_write(completion, error)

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
        error = self._failure_cause or RuntimeError("Soniox writer stopped")
        while not self._audio_q.empty():
            try:
                item = self._audio_q.get_nowait()
            except asyncio.QueueEmpty:
                return
            self._resolve_failed_write(getattr(item, "completion", None), error)

    def _flush_final(self) -> None:
        if not self._consume_pending_finalize_request():
            return
        if self._event_projection.is_scoped:
            self._pending_tokens.clear()
            self._pending_last_end_ms = None
            return
        self._final_tokens = list(self._pending_tokens)
        self._pending_tokens.clear()
        self._pending_last_end_ms = None
        if not self._emit_final_text():
            self._emit_empty_final_ack()

    def _consume_pending_finalize_request(self) -> bool:
        if self._pending_finalize_requests <= 0:
            return False
        self._pending_finalize_requests -= 1
        return True

    def _emit_final_text(self) -> bool:
        if not self._final_tokens:
            return False
        self._final_tokens = self._normalized_final_tokens()
        text = "".join(token.text for token in self._final_tokens)
        if not text:
            return False
        self._put_event(
            STTBackendTranscriptEvent(
                text=text,
                is_final=True,
                final_language_runs=self._language_runs_for_tokens(self._final_tokens),
                final_speaker_runs=self._final_speaker_runs(),
            )
        )
        return True

    def _normalized_final_tokens(self) -> list[_FinalToken]:
        source = "".join(token.text for token in self._final_tokens)
        start = len(source) - len(source.lstrip())
        end = len(source.rstrip())
        if start >= end:
            return []

        normalized: list[_FinalToken] = []
        offset = 0
        for token in self._final_tokens:
            token_end = offset + len(token.text)
            overlap_start = max(start, offset)
            overlap_end = min(end, token_end)
            if overlap_start < overlap_end:
                normalized.append(
                    _FinalToken(
                        text=token.text[overlap_start - offset : overlap_end - offset],
                        start_ms=token.start_ms,
                        end_ms=token.end_ms,
                        language=token.language,
                        speaker_id=token.speaker_id,
                        attribution_state=token.attribution_state,
                    )
                )
            offset = token_end
        return normalized

    def _final_speaker_runs(self) -> tuple[FinalSpeakerRun, ...]:
        return self._speaker_runs_for_tokens(self._final_tokens)

    def _emit_empty_final_ack(self) -> None:
        self._put_event(STTBackendTranscriptEvent(text="", is_final=True))

    def _put_event(self, event: STTBackendTranscriptEvent | BaseException | None) -> None:
        self._event_projection.put_legacy(event)

    async def begin_turn(self, request: STTProviderTurnRequest) -> None:
        await self._await_recovery()
        if self._stopped or self._ws is None:
            raise RuntimeError("Soniox session is closed")
        self._event_projection.begin(request)
        self._clear_scoped_turn()
        self._scoped_channel = request.channel
        self._turn_diagnostics = _TurnDiagnostics(request.identity, request.channel)

    async def send_turn_audio(
        self,
        identity: STTProviderTurnIdentity,
        pcm16le: bytes,
        *,
        payload_sequence: int,
        source_ranges: tuple[AudioCaptureSpan, ...],
        context_only: bool,
    ) -> None:
        if self._failure_terminal is not None:
            raise STTScopedWriteFailure(self._failure_terminal, self._failure_cause)
        self._event_projection.validate_payload(identity, payload_sequence)
        _ = source_ranges, context_only
        completion = asyncio.get_running_loop().create_future()
        await self._audio_q.put(_AudioWrite(pcm16le, completion))
        await completion
        self._event_projection.payload_written(identity, payload_sequence)

    async def seal_turn(
        self,
        identity: STTProviderTurnIdentity,
        *,
        sealed_content_ranges: tuple[AudioCaptureSpan, ...],
        seal_reason: str,
        observed_trailing_silence_ms: int | None,
    ) -> None:
        if self._failure_terminal is not None:
            raise STTScopedWriteFailure(self._failure_terminal, self._failure_cause)
        self._event_projection.seal(identity)
        _ = observed_trailing_silence_ms
        padding_pcm16le = self._selective_padding_pcm16le(
            sealed_content_ranges=sealed_content_ranges,
            seal_reason=seal_reason,
        )
        self._pending_finalize_requests += 1
        completion = asyncio.get_running_loop().create_future()
        turn = self._turn_diagnostics
        await self._audio_q.put(_FinalizeRequest(completion, padding_pcm16le, identity, turn))
        if turn is not None and turn is self._turn_diagnostics:
            if turn.finalize_requested_at is None:
                turn.finalize_requested_at = time.monotonic()
        await completion

    def _selective_padding_pcm16le(
        self,
        *,
        sealed_content_ranges: tuple[AudioCaptureSpan, ...],
        seal_reason: str,
    ) -> bytes:
        if seal_reason == "command_release":
            return bytes(self.sample_rate_hz * _SELECTIVE_PADDING_MS // 1000 * 2)
        if self._scoped_channel != "peer":
            return b""
        if seal_reason == "delivery_deadline":
            return bytes(self.sample_rate_hz * _SELECTIVE_PADDING_MS // 1000 * 2)
        if seal_reason != "delivery_pause":
            return b""
        content_samples = sum(span.normalized_sample_count for span in sealed_content_ranges)
        if not (
            self.sample_rate_hz * _SELECTIVE_PAUSE_MIN_MS
            <= content_samples * 1000
            < self.sample_rate_hz * _SELECTIVE_PAUSE_MAX_MS
        ):
            return b""
        return bytes(self.sample_rate_hz * _SELECTIVE_PADDING_MS // 1000 * 2)

    def revoke_event_admission(self) -> None:
        if self._event_projection.is_scoped:
            self._event_projection.revoke_admission()
            self._discard_deferred_responses()
            self._fail_active_write(None)
        if self._recovery_task is not None:
            self._recovery_task.cancel()

    async def abort_turn(self, identity: STTProviderTurnIdentity, *, reason: str) -> None:
        self._event_projection.require_open(identity)
        self.revoke_event_admission()
        self._log_scoped_summary(trigger="abort", reason=recognition_cause(reason))
        self._event_projection.terminal(
            STTProviderTurnTerminal(
                identity=identity,
                outcome="cancelled",
                text_authority="none",
                failure_reason=reason,
                epoch_disposition="retire",
            )
        )
        self._clear_scoped_turn()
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
            raise RuntimeError("Soniox audio queue overflow")
        self._audio_q.put_nowait(pcm16le)

    async def on_speech_end(
        self,
        *,
        trailing_silence_ms: int | None = None,
        reason: SpeechBoundaryReason | None = None,
    ) -> None:
        if self._stopped:
            return

        self._pending_finalize_requests += 1
        await self._audio_q.put(_FinalizeRequest())

    async def stop(self) -> None:
        self.revoke_event_admission()
        if self._stopped:
            return
        self._log_scoped_summary(trigger="local_stop")
        self._local_cleanup_started = True
        self._stopped = True
        if not self._audio_q.full():
            self._audio_q.put_nowait(_STOP)

    async def close(self) -> None:
        self.revoke_event_admission()
        self._log_scoped_summary(trigger="local_close")
        self._local_cleanup_started = True
        await self.stop()
        tasks = tuple(
            task
            for task in (
                self._send_task,
                self._recv_task,
                self._keepalive_task,
                self._recovery_task,
            )
            if task is not None
        )
        for task in tasks:
            task.cancel()
        try:
            await self._close_socket()
            if tasks:
                await asyncio.wait(tasks)
                for task in tasks:
                    if not task.cancelled():
                        task.exception()
            await self._close_socket()
        except Exception as exc:
            diagnostics = recognition_cleanup_failure(
                exc,
                provider="soniox",
                channel=self._event_projection.channel,
                primary=self._failure_diagnostics,
            )
            emit_failure(
                logger, diagnostics, severity="warning", disposition="degraded", stage="cleanup"
            )
            raise
        self._unacked.clear()
        self._unacked_bytes = 0
        self._discard_deferred_responses()
        self._event_projection.close()

    async def events(self) -> AsyncIterator[STTBackendTranscriptEvent]:
        async for event in self._event_projection.events():
            yield event
