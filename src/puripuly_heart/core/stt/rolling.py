"""Free-tier rolling ASR provider selection.

Priority-based failover across configured free cloud ASR providers:

    elevenlabs_scribe -> gemini_transcribe -> deepgram

The rolling backend is a normal STTBackend: it opens one provider session per
attempt, falls through to the next provider on transient failures for that
attempt only, and persists provider exclusion only for conditions that will
not disappear on the next immediate attempt (auth failure, explicit free
quota/credit exhaustion). Credential rotation rebinds that member in place
without rebuilding the rolling backend or opening sockets.

Free-only invariant: routing fails closed. A provider with explicit quota
exhaustion or auth failure is skipped instead of silently creating paid usage.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import AsyncIterator

from puripuly_heart.config.provider_values import STTProviderName
from puripuly_heart.core.audio.format import AudioCaptureSpan
from puripuly_heart.core.clock import Clock, SystemClock
from puripuly_heart.core.diagnostics import emit_failure, sanitize_diagnostics
from puripuly_heart.core.error_messages import provider_http_status, stt_failure_report
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.runtime.logging import emit_basic_log
from puripuly_heart.core.speech_boundary import SpeechBoundaryReason
from puripuly_heart.core.stt.backend import (
    LEGACY_STT_SESSION_PROJECTION,
    STTBackend,
    STTBackendSession,
    STTBackendTranscriptEvent,
    STTIndependentRecognitionSession,
    STTProviderEpochEnded,
    STTProviderInputTerminal,
    STTProviderTurnEvent,
    STTProviderTurnIdentity,
    STTProviderTurnRequest,
    STTProviderTurnTerminal,
    STTRecognitionUnit,
    STTRecognitionUnitTerminal,
    STTScopedTurnSession,
    STTSessionProjection,
    STTWriteInterruptibleSession,
)
from puripuly_heart.core.stt.diagnostics import (
    gemini_daily_quota_error,
    recognition_failure_diagnostics,
)
from puripuly_heart.domain.recognition import (
    RecognitionStreamIdentity,
    RecognitionUnitIdentity,
)

_RollingTerminal = STTProviderTurnTerminal | STTProviderInputTerminal | STTProviderEpochEnded
logger = logging.getLogger(__name__)

_ERROR_KIND_AUTH = "auth"
_ERROR_KIND_QUOTA_DAY = "quota_day"
_ERROR_KIND_QUOTA = "quota"
_ERROR_KIND_TRANSIENT = "transient"

_PERSISTENT_EXHAUSTION_STATES = frozenset(
    {
        _ERROR_KIND_QUOTA_DAY,
        _ERROR_KIND_QUOTA,
    }
)

_ROLLING_PRIORITY_ORDER: tuple[STTProviderName, ...] = (
    STTProviderName.ELEVENLABS_SCRIBE,
    STTProviderName.GEMINI_TRANSCRIBE,
    STTProviderName.DEEPGRAM,
)


class RollingAmbiguousPaymentError(RuntimeError):
    def __init__(self, diagnostics: ErrorDiagnostics) -> None:
        super().__init__("Rolling ASR readiness rejected with an unattributed payment status")
        self.failure_diagnostics = diagnostics


def _ambiguous_payment(name: STTProviderName, diagnostics: ErrorDiagnostics | None) -> bool:
    return (
        name in {STTProviderName.DEEPGRAM, STTProviderName.GEMINI_TRANSCRIBE}
        and diagnostics is not None
        and diagnostics.status_code == 402
        and diagnostics.category not in {"auth", "quota"}
    )


class RollingProviderState(str, Enum):
    NOT_CONFIGURED = "not_configured"
    AVAILABLE = "available"
    AUTH_FAILED = "auth_failed"
    FREE_QUOTA_EXHAUSTED = "free_quota_exhausted"


class RollingQuotaObservability(str, Enum):
    KNOWN = "known"
    ESTIMATED = "estimated"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class RollingProviderStatus:
    name: STTProviderName
    state: RollingProviderState
    observability: RollingQuotaObservability
    estimate_remaining: int | None = None
    estimate_total: int | None = None
    last_failure_diagnostics: ErrorDiagnostics | None = None


def _legacy_auth(text: str) -> bool:
    return bool(re.match(r"(?:http\s+)?(?:401|403)\b", text)) or text.startswith(
        ("unauthorized", "forbidden", "permission_denied", "auth_error", "scribe_auth_error")
    )


def classify_gemini_error(exc: BaseException) -> str:
    status = provider_http_status(exc)
    if status in {401, 403} or getattr(exc, "status", None) in (
        "PERMISSION_DENIED",
        "UNAUTHENTICATED",
    ):
        return _ERROR_KIND_AUTH
    if gemini_daily_quota_error(exc):
        return _ERROR_KIND_QUOTA_DAY
    if status is not None or hasattr(exc, "details"):
        message = getattr(exc, "message", None)
        if (
            status == 400
            and isinstance(message, str)
            and message.lower().startswith("api key not valid")
        ):
            return _ERROR_KIND_AUTH
        return _ERROR_KIND_TRANSIENT
    text = str(exc).strip().lower()
    if _legacy_auth(text) or text.startswith("api key not valid"):
        return _ERROR_KIND_AUTH
    if "quota" in text and ("per day" in text or "daily quota" in text or "(rpd)" in text):
        return _ERROR_KIND_QUOTA_DAY
    return _ERROR_KIND_TRANSIENT


def classify_scribe_error(exc: BaseException) -> str:
    status = provider_http_status(exc)
    if status is not None:
        return _ERROR_KIND_AUTH if status in {401, 403} else _ERROR_KIND_TRANSIENT
    text = str(exc).strip().lower()
    if _legacy_auth(text):
        return _ERROR_KIND_AUTH
    if text.startswith(("quota_exceeded", "scribe_quota_exceeded")):
        return _ERROR_KIND_QUOTA
    return _ERROR_KIND_TRANSIENT


def classify_deepgram_error(exc: BaseException) -> str:
    diagnostics = getattr(exc, "failure_diagnostics", None)
    if isinstance(diagnostics, ErrorDiagnostics) and diagnostics.category in {"auth", "quota"}:
        return diagnostics.category
    if getattr(exc, "diagnostic_category", None) in ("auth", "quota"):
        return exc.diagnostic_category
    status = provider_http_status(exc)
    if status is not None:
        return _ERROR_KIND_AUTH if status in {401, 403} else _ERROR_KIND_TRANSIENT
    text = str(exc).strip().lower()
    if _legacy_auth(text):
        return _ERROR_KIND_AUTH
    if text.startswith(
        (
            "insufficient funds",
            "insufficient credits",
            "payment required: no balance",
            "payment required: balance empty",
        )
    ):
        return _ERROR_KIND_QUOTA
    return _ERROR_KIND_TRANSIENT


_ERROR_CLASSIFIER_BY_PROVIDER = {
    STTProviderName.GEMINI_TRANSCRIBE: classify_gemini_error,
    STTProviderName.ELEVENLABS_SCRIBE: classify_scribe_error,
    STTProviderName.DEEPGRAM: classify_deepgram_error,
}


@dataclass(slots=True)
class RollingMemberCredential:
    value: str = field(default="", repr=False)
    revision: int = field(init=False, default=0)

    def update(self, value: str) -> None:
        value = value.strip()
        if value != self.value:
            self.value = value
            self.revision += 1


@dataclass(slots=True)
class RollingMemberBinding:
    name: STTProviderName
    build: Callable[[str], STTBackend]
    credential: RollingMemberCredential | Callable[[], Awaitable[RollingMemberCredential]]
    backend: STTBackend | None = field(init=False, default=None)
    _revision: int = field(init=False, default=-1)
    _retired_backends: list[STTBackend] = field(init=False, default_factory=list, repr=False)
    _backend_used: bool = field(init=False, default=False, repr=False)

    def __post_init__(self) -> None:
        self.refresh()

    def refresh(self) -> int | None:
        if not isinstance(self.credential, RollingMemberCredential):
            return None
        if self._revision == self.credential.revision:
            return self._revision
        key = self.credential.value
        backend = self.build(key) if key else None
        if self.backend is not None and self._backend_used:
            self._retired_backends.append(self.backend)
        self._revision = self.credential.revision
        self.backend = backend
        self._backend_used = False
        return self._revision

    def is_configured(self) -> bool | None:
        if not isinstance(self.credential, RollingMemberCredential):
            return None
        return self.backend is not None

    def build_backend(self) -> STTBackend:
        if self.backend is None:
            raise RuntimeError(f"rolling provider {self.name.value} was not prepared")
        self._backend_used = True
        return self.backend

    async def prepare_backend(self) -> None:
        if not isinstance(self.credential, RollingMemberCredential):
            self.credential = await self.credential()
        self.refresh()
        await self._close_retired()

    async def _close_retired(self) -> None:
        for backend in tuple(self._retired_backends):
            await _close_backend(backend)
            self._retired_backends.remove(backend)

    async def close(self) -> None:
        await self._close_retired()
        if self.backend is not None:
            await _close_backend(self.backend)
        self._backend_used = False


async def _close_backend(backend: STTBackend) -> None:
    close = getattr(backend, "close", None)
    if callable(close):
        result = close()
        if inspect.isawaitable(result):
            await result


@dataclass(slots=True, eq=False)
class RollingMemberEligibility:
    state: RollingProviderState | None = None
    failure: ErrorDiagnostics | None = None


@dataclass(slots=True)
class RollingCredentialPolicy:
    _current: dict[STTProviderName, tuple[int, RollingMemberEligibility]] = field(
        init=False, default_factory=dict, repr=False
    )

    def for_revision(self, name: STTProviderName, revision: int) -> RollingMemberEligibility:
        current = self._current.get(name)
        if current is not None and current[0] == revision:
            return current[1]
        eligibility = RollingMemberEligibility()
        self._current[name] = (revision, eligibility)
        return eligibility


@dataclass(frozen=True, slots=True)
class RollingProviderDefinition:
    name: STTProviderName
    build_backend: Callable[[], STTBackend]
    is_configured: Callable[[], bool | None]
    session_deadline_s: float | None = None
    classify_error: Callable[[BaseException], str] | None = None
    refresh: Callable[[], int | None] | None = None
    prepare_backend: Callable[[], Awaitable[None]] | None = None
    close_backend: Callable[[], Awaitable[None]] | None = None
    eligibility: RollingMemberEligibility = field(
        default_factory=RollingMemberEligibility, compare=False
    )

    def classifier(self) -> Callable[[BaseException], str]:
        if self.classify_error is not None:
            return self.classify_error
        return _ERROR_CLASSIFIER_BY_PROVIDER.get(self.name, classify_gemini_error)


@dataclass(slots=True)
class RollingSTTBackend(STTBackend):
    """STTBackend composing free-tier cloud ASR providers in fixed priority.

    Auth failures and account-level quota exclusions persist until this
    backend is rebuilt or that member is rebound after a credential change.
    """

    providers: tuple[RollingProviderDefinition, ...]
    clock: Clock = field(default_factory=SystemClock)
    channel: str | None = None

    policy: RollingCredentialPolicy | Callable[[], RollingCredentialPolicy] = field(
        default_factory=RollingCredentialPolicy, repr=False
    )
    _fallback_cause: ErrorDiagnostics | None = field(init=False, default=None, repr=False)
    _member_backends: list[STTBackend] = field(init=False, default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if not self.providers:
            raise ValueError("rolling backend requires at least one provider definition")
        seen: set[STTProviderName] = set()
        for definition in self.providers:
            if definition.name not in _ROLLING_PRIORITY_ORDER:
                raise ValueError(f"unsupported rolling provider: {definition.name}")
            if definition.name in seen:
                raise ValueError(f"duplicate rolling provider: {definition.name}")
            seen.add(definition.name)
        object.__setattr__(
            self,
            "providers",
            tuple(
                sorted(
                    self.providers,
                    key=lambda definition: _ROLLING_PRIORITY_ORDER.index(definition.name),
                )
            ),
        )

    def status(self, name: STTProviderName) -> RollingProviderStatus:
        definition = self._definition(name)
        state = self._effective_state(definition)
        return RollingProviderStatus(
            name=name,
            state=state,
            observability=RollingQuotaObservability.UNKNOWN,
            last_failure_diagnostics=definition.eligibility.failure,
        )

    def statuses(self) -> tuple[RollingProviderStatus, ...]:
        return tuple(self.status(definition.name) for definition in self.providers)

    def _definition(self, name: STTProviderName) -> RollingProviderDefinition:
        for definition in self.providers:
            if definition.name == name:
                revision = definition.refresh() if definition.refresh is not None else 0
                if revision is None:
                    return definition
                policy = (
                    self.policy
                    if isinstance(self.policy, RollingCredentialPolicy)
                    else self.policy()
                )
                eligibility = policy.for_revision(name, revision)
                if eligibility is definition.eligibility:
                    return definition
                current = replace(definition, eligibility=eligibility)
                self.providers = tuple(
                    current if member is definition else member for member in self.providers
                )
                return current
        raise KeyError(name)

    def _failures(self) -> tuple[ErrorDiagnostics, ...]:
        return tuple(
            failure
            for member in self.providers
            if (failure := member.eligibility.failure) is not None
        )

    def _effective_state(self, definition: RollingProviderDefinition) -> RollingProviderState:
        name = definition.name
        raw = definition.eligibility.state
        if not definition.is_configured():
            if raw is not None:
                logger.warning(
                    "[STT][Rolling] provider=%s configuration lost; runtime state hidden",
                    name.value,
                )
            return RollingProviderState.NOT_CONFIGURED
        return raw or RollingProviderState.AVAILABLE

    def _is_eligible(self, definition: RollingProviderDefinition) -> bool:
        return self._effective_state(definition) is RollingProviderState.AVAILABLE

    async def _prepare_member(
        self, definition: RollingProviderDefinition
    ) -> RollingProviderDefinition:
        if definition.prepare_backend is not None:
            await definition.prepare_backend()
            definition = self._definition(definition.name)
        return definition

    def _build_member_backend(self, definition: RollingProviderDefinition) -> STTBackend:
        backend = definition.build_backend()
        if definition.close_backend is None and all(
            backend is not owned for owned in self._member_backends
        ):
            self._member_backends.append(backend)
        return backend

    async def close(self) -> None:
        failures: list[Exception] = []
        for definition in self.providers:
            if definition.close_backend is not None:
                try:
                    await definition.close_backend()
                except Exception as exc:
                    failures.append(exc)
        for backend in tuple(self._member_backends):
            try:
                await _close_backend(backend)
            except Exception as exc:
                failures.append(exc)
            else:
                self._member_backends.remove(backend)
        if len(failures) == 1:
            raise failures[0]
        if failures:
            raise ExceptionGroup("Rolling member cleanup incomplete", failures)

    async def validate_configuration(self) -> None:
        if not any(self._definition(member.name).is_configured() for member in self.providers):
            raise RuntimeError(
                "No rolling ASR provider is configured; configure an ElevenLabs, Gemini, "
                "or Deepgram API key"
            )

    async def open_probe_session(
        self, *, projection: STTSessionProjection
    ) -> tuple[STTBackendSession, str]:
        for member in self.providers:
            definition = self._definition(member.name)
            if definition.is_configured() is None or self._is_eligible(definition):
                prepared = await self._prepare_member(definition)
                if not self._is_eligible(prepared):
                    continue
                backend = self._build_member_backend(prepared)
                session = await backend.open_session(projection=projection)
                return session, definition.name.value
        raise RuntimeError("recognition_probe_backend_unavailable")

    async def open_session(
        self,
        *,
        projection: STTSessionProjection = LEGACY_STT_SESSION_PROJECTION,
    ) -> STTBackendSession:
        last_error: BaseException | None = None
        superseded: tuple[STTProviderName, ...] = ()
        ambiguous: tuple[RollingProviderDefinition, ...] = ()
        for member in self.providers:
            definition = self._definition(member.name)
            if definition.is_configured() is not None and not self._is_eligible(definition):
                continue
            try:
                definition = await self._prepare_member(definition)
                if not self._is_eligible(definition):
                    continue
                backend = self._build_member_backend(definition)
                session = await backend.open_session(projection=projection)
            except Exception as exc:
                if definition is not self._definition(definition.name):
                    superseded += (definition.name,)
                    continue
                kind = definition.classifier()(exc)
                diagnostics = self._handle_open_error(
                    definition, exc, kind, projection.provider_epoch_id
                )
                if kind == _ERROR_KIND_TRANSIENT and _ambiguous_payment(
                    definition.name, diagnostics
                ):
                    ambiguous += (definition,)
                last_error = exc
                continue
            return _RollingSession(
                definition=definition,
                inner=session,
                on_session_error=self._handle_session_error,
                on_terminal_observed=self._observe_terminal,
                _channel=self.channel,
            )
        if any(
            definition is self._definition(definition.name) and self._is_eligible(definition)
            for definition in ambiguous
        ):
            raise RollingAmbiguousPaymentError(self._aggregate_failure())
        if any(self._is_eligible(self._definition(name)) for name in superseded):
            last_error = ConnectionError("Rolling member credentials changed during readiness")
        if last_error is not None:
            last_error.failure_diagnostics = self._aggregate_failure()
            raise last_error
        await self.validate_configuration()
        emit_basic_log(
            logger,
            "[Recognition] All configured speech recognition services are unavailable.",
            level=logging.WARNING,
        )
        failure = RuntimeError(
            "All rolling ASR providers are excluded (quota/auth); "
            "see statuses() for per-provider state"
        )
        failure.failure_diagnostics = self._aggregate_failure()
        raise failure

    def _aggregate_failure(self) -> ErrorDiagnostics:
        diagnostics = recognition_failure_diagnostics(
            None,
            provider="rolling_free",
            channel=self.channel,
            operation="readiness",
            reason="provider_not_ready",
        )
        return sanitize_diagnostics(replace(diagnostics, causes=self._failures()))

    def _handle_open_error(
        self,
        definition: RollingProviderDefinition,
        exc: Exception,
        kind: str,
        provider_epoch_id: str | None = None,
    ) -> ErrorDiagnostics:
        diagnostics = stt_failure_report(
            exc, provider=definition.name.value, channel=self.channel, operation="readiness"
        ).diagnostics
        diagnostics = replace(
            diagnostics,
            fields={
                **diagnostics.fields,
                "policy_disposition": "excluded" if kind != _ERROR_KIND_TRANSIENT else "transient",
                **({"provider_epoch_id": provider_epoch_id} if provider_epoch_id else {}),
            },
        )
        exc.failure_diagnostics = diagnostics
        definition.eligibility.failure = diagnostics
        self._fallback_cause = self._fallback_cause or diagnostics
        emit_failure(
            logger, diagnostics, severity="warning", disposition="degraded", stage="readiness"
        )
        if kind == _ERROR_KIND_AUTH:
            definition.eligibility.state = RollingProviderState.AUTH_FAILED
        elif kind in _PERSISTENT_EXHAUSTION_STATES:
            definition.eligibility.state = RollingProviderState.FREE_QUOTA_EXHAUSTED
        return diagnostics

    def _handle_session_error(
        self,
        definition: RollingProviderDefinition,
        exc: BaseException,
        diagnostics: ErrorDiagnostics | None = None,
    ) -> None:
        if definition is not self._definition(definition.name):
            return
        kind = definition.classifier()(exc)
        diagnostics = (
            diagnostics
            or stt_failure_report(
                exc, provider=definition.name.value, channel=None, operation="receive"
            ).diagnostics
        )
        diagnostics = replace(
            diagnostics,
            fields={
                **diagnostics.fields,
                "policy_disposition": "excluded" if kind != _ERROR_KIND_TRANSIENT else "transient",
            },
        )
        exc.failure_diagnostics = diagnostics
        definition.eligibility.failure = diagnostics
        self._fallback_cause = self._fallback_cause or diagnostics
        if kind == _ERROR_KIND_AUTH:
            definition.eligibility.state = RollingProviderState.AUTH_FAILED
            return
        if kind in _PERSISTENT_EXHAUSTION_STATES:
            definition.eligibility.state = RollingProviderState.FREE_QUOTA_EXHAUSTED

    def _observe_terminal(
        self,
        definition: RollingProviderDefinition,
        event: _RollingTerminal,
        channel: str | None,
    ) -> _RollingTerminal:
        current = definition is self._definition(definition.name)
        if isinstance(event, STTProviderEpochEnded):
            failed = not event.orderly
        else:
            failed = event.outcome in {"failed", "degraded"}
        if failed:
            diagnostics = event.failure_diagnostics
            excluded = False
            if current and diagnostics is not None:
                definition.eligibility.failure = diagnostics
                if diagnostics.category == "auth":
                    definition.eligibility.state = RollingProviderState.AUTH_FAILED
                    excluded = True
                elif diagnostics.category == "quota":
                    definition.eligibility.state = RollingProviderState.FREE_QUOTA_EXHAUSTED
                    excluded = True
            ambiguous_payment = _ambiguous_payment(definition.name, diagnostics)
            if (
                isinstance(event, STTProviderTurnTerminal | STTProviderEpochEnded)
                and (excluded or ambiguous_payment or not current)
                and any(
                    self._is_eligible(self._definition(member.name)) for member in self.providers
                )
            ):
                if current and self._fallback_cause is None:
                    self._fallback_cause = diagnostics
                if not event.failure_retryable:
                    return replace(event, failure_retryable=True)
        elif (
            current
            and self._fallback_cause is not None
            and not isinstance(event, STTProviderEpochEnded)
            and event.outcome in {"final", "empty"}
        ):
            recovered = recognition_failure_diagnostics(
                None,
                provider=definition.name.value,
                channel=channel,
                operation="recovery",
                reason="recovered",
                identity=event.identity,
            )
            emit_failure(
                logger,
                replace(
                    recovered,
                    code="stt.recovered",
                    cause_id=self._fallback_cause.diagnostic_id,
                    causes=self._failures(),
                ),
                severity="info",
                disposition="recovered",
                stage="recovery",
            )
            self._fallback_cause = None
        return event


@dataclass(slots=True)
class _RollingSession(STTBackendSession):
    """Session wrapper exposing provider identity, deadline, and error mapping."""

    definition: RollingProviderDefinition
    inner: STTBackendSession
    on_session_error: Callable[[RollingProviderDefinition, BaseException, ErrorDiagnostics], None]
    on_terminal_observed: Callable[
        [RollingProviderDefinition, _RollingTerminal, str | None], _RollingTerminal
    ]
    _channel: str | None = None
    _outer_stream: RecognitionStreamIdentity | None = field(default=None, init=False)
    _last_receipt_sequence: int = field(default=0, init=False)
    _unit_identities: OrderedDict[RecognitionUnitIdentity, RecognitionUnitIdentity] = field(
        default_factory=OrderedDict, init=False
    )

    def _record_session_error(
        self,
        exception: BaseException,
        identity: STTProviderTurnIdentity | None = None,
        stream: RecognitionStreamIdentity | None = None,
    ) -> None:
        diagnostics = recognition_failure_diagnostics(
            exception,
            provider=self.definition.name.value,
            channel=self._channel,
            operation="receive",
            reason="provider_event_stream_failed",
            identity=identity,
        )
        stream = stream or self._outer_stream
        if stream is not None:
            diagnostics = replace(
                diagnostics,
                generation=stream.activation_generation,
                fields={**diagnostics.fields, "provider_epoch_id": stream.provider_epoch_id},
            )
        self.on_session_error(self.definition, exception, diagnostics)

    @property
    def max_session_age_s(self) -> float | None:
        return getattr(self.inner, "max_session_age_s", None)

    @property
    def reset_deadline_s(self) -> float:
        if self.definition.session_deadline_s is not None:
            return self.definition.session_deadline_s
        inner_deadline = getattr(self.inner, "reset_deadline_s", None)
        if isinstance(inner_deadline, (int, float)) and inner_deadline > 0:
            return float(inner_deadline)
        raise AttributeError("reset_deadline_s")

    @property
    def provider_name(self) -> STTProviderName:
        return self.definition.name

    @property
    def recognizer_id(self) -> str:
        return self.definition.name.value

    @property
    def accepts_stream_input(self) -> bool:
        return (
            isinstance(self.inner, STTIndependentRecognitionSession)
            and self.inner.accepts_stream_input
        )

    @property
    def independent_recognition_units(self) -> bool:
        return (
            isinstance(self.inner, STTIndependentRecognitionSession)
            and self.inner.independent_recognition_units
        )

    def _scoped_inner(self) -> STTScopedTurnSession:
        if not isinstance(self.inner, STTScopedTurnSession):
            raise TypeError(f"rolling member {self.definition.name.value} is not scoped")
        return self.inner

    async def begin_stream(self, stream: RecognitionStreamIdentity) -> None:
        if not isinstance(self.inner, STTIndependentRecognitionSession):
            raise TypeError("rolling member does not accept independent stream admission")
        if self._outer_stream is not None and self._outer_stream != stream:
            raise RuntimeError("rolling member cannot bind unrelated recognition streams")
        try:
            self._channel = stream.channel
            await self.inner.begin_stream(stream)
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                self._record_session_error(exc, stream=stream)
            raise
        self._outer_stream = stream

    async def begin_turn(self, request: STTProviderTurnRequest) -> None:
        self._channel = request.channel
        if self.independent_recognition_units:
            identity = request.identity
            stream = RecognitionStreamIdentity(
                channel=request.channel,
                activation_generation=identity.segment.activation_generation,
                capture_epoch=identity.segment.capture_epoch,
                provider_epoch_id=identity.provider_epoch_id,
                settings_scope=identity.settings_scope,
                recognizer_id=identity.recognizer_id,
            )
            if self._outer_stream is None:
                self._outer_stream = stream
            elif self._outer_stream != stream:
                raise RuntimeError("rolling member cannot bind unrelated recognition streams")
        try:
            await self._scoped_inner().begin_turn(request)
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                self._record_session_error(exc, request.identity)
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
        try:
            await self._scoped_inner().send_turn_audio(
                identity,
                pcm16le,
                payload_sequence=payload_sequence,
                source_ranges=source_ranges,
                context_only=context_only,
            )
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                self._record_session_error(exc, identity)
            raise

    async def seal_turn(
        self,
        identity: STTProviderTurnIdentity,
        *,
        sealed_content_ranges: tuple[AudioCaptureSpan, ...],
        seal_reason: str,
        observed_trailing_silence_ms: int | None,
    ) -> None:
        try:
            await self._scoped_inner().seal_turn(
                identity,
                sealed_content_ranges=sealed_content_ranges,
                seal_reason=seal_reason,
                observed_trailing_silence_ms=observed_trailing_silence_ms,
            )
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                self._record_session_error(exc, identity)
            raise

    async def abort_turn(self, identity: STTProviderTurnIdentity, *, reason: str) -> None:
        try:
            await self._scoped_inner().abort_turn(identity, reason=reason)
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                self._record_session_error(exc, identity)
            raise

    async def send_stream_audio(
        self, pcm16le: bytes, *, source_ranges: tuple[AudioCaptureSpan, ...]
    ) -> None:
        if not isinstance(self.inner, STTIndependentRecognitionSession):
            raise TypeError("rolling member does not accept independent stream audio")
        try:
            await self.inner.send_stream_audio(pcm16le, source_ranges=source_ranges)
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                self._record_session_error(exc)
            raise

    async def end_stream(self, *, reason: str) -> None:
        if not isinstance(self.inner, STTIndependentRecognitionSession):
            raise TypeError("rolling member does not accept independent stream fences")
        try:
            await self.inner.end_stream(reason=reason)
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                self._record_session_error(exc)
            raise

    def recognition_source_covers(self, ranges: tuple[AudioCaptureSpan, ...]) -> bool:
        return isinstance(
            self.inner, STTIndependentRecognitionSession
        ) and self.inner.recognition_source_covers(ranges)

    async def turn_events(self) -> AsyncIterator[STTProviderTurnEvent]:
        try:
            async for event in self._scoped_inner().turn_events():
                if isinstance(event, STTProviderTurnTerminal | STTProviderInputTerminal):
                    if (
                        event.outcome in {"failed", "degraded"}
                        and event.failure_diagnostics is None
                    ):
                        event = replace(
                            event,
                            failure_diagnostics=recognition_failure_diagnostics(
                                None,
                                provider=self.definition.name.value,
                                channel=self._channel or "unknown",
                                operation="turn_terminal",
                                reason=event.failure_reason or event.outcome,
                                identity=event.identity,
                            ),
                        )
                if isinstance(
                    event,
                    STTProviderTurnTerminal | STTProviderInputTerminal | STTProviderEpochEnded,
                ):
                    event = self.on_terminal_observed(self.definition, event, self._channel)
                if isinstance(event, (STTRecognitionUnit, STTRecognitionUnitTerminal)):
                    unit = event if isinstance(event, STTRecognitionUnit) else event.unit
                    identity = self._remap_recognition_identity(unit.identity)
                    if identity is None:
                        continue
                    unit = replace(unit, identity=identity)
                    event = (
                        unit if isinstance(event, STTRecognitionUnit) else replace(event, unit=unit)
                    )
                yield event
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                self._record_session_error(exc)
            raise

    def _remap_recognition_identity(
        self, identity: RecognitionUnitIdentity
    ) -> RecognitionUnitIdentity | None:
        outer = self._outer_stream
        inner = identity.stream
        if outer is None or (
            inner.channel != outer.channel
            or inner.activation_generation != outer.activation_generation
            or inner.capture_epoch != outer.capture_epoch
            or inner.provider_epoch_id != outer.provider_epoch_id
            or inner.settings_scope != outer.settings_scope
        ):
            return None
        remapped = self._unit_identities.get(identity)
        if remapped is not None:
            return remapped
        self._last_receipt_sequence += 1
        remapped = RecognitionUnitIdentity(
            stream=outer,
            unit_id=identity.unit_id,
            receipt_sequence=self._last_receipt_sequence,
        )
        self._unit_identities[identity] = remapped
        if len(self._unit_identities) > 4096:
            self._unit_identities.popitem(last=False)
        return remapped

    async def send_audio(self, pcm16le: bytes) -> None:
        await self.inner.send_audio(pcm16le)

    async def on_speech_end(
        self,
        *,
        trailing_silence_ms: int | None = None,
        reason: SpeechBoundaryReason | None = None,
    ) -> None:
        await self.inner.on_speech_end(
            trailing_silence_ms=trailing_silence_ms,
            reason=reason,
        )

    def interrupt_pending_writes(self) -> None:
        if isinstance(self.inner, STTWriteInterruptibleSession):
            self.inner.interrupt_pending_writes()

    async def stop(self) -> None:
        await self.inner.stop()

    async def close(self) -> None:
        await self.inner.close()

    async def events(self) -> AsyncIterator[STTBackendTranscriptEvent]:
        try:
            async for event in self.inner.events():
                yield event
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                self._record_session_error(exc)
            raise
