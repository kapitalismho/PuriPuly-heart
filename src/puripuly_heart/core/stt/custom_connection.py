from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx

from puripuly_heart.config.provider_values import (
    CUSTOM_STT_REALTIME_LEGACY,
    CUSTOM_STT_REALTIME_OFFICIAL,
    CUSTOM_STT_REALTIME_PROFILES,
)
from puripuly_heart.core.audio.format import (
    float32_to_pcm16le_bytes,
    pcm16le_bytes_to_float32,
)
from puripuly_heart.core.audio.streaming_resampler import MonoFirstStreamingResampler
from puripuly_heart.core.stt.custom import (
    CUSTOM_STT_MODE_OFFLINE,
    CUSTOM_STT_VALIDATION_AUTH_FAILURE,
    CUSTOM_STT_VALIDATION_COMPATIBILITY_MISMATCH,
    CUSTOM_STT_VALIDATION_MODEL_UNAVAILABLE,
    CUSTOM_STT_VALIDATION_READY,
    CUSTOM_STT_VALIDATION_TRANSCRIPTION_UNVERIFIED,
    CUSTOM_STT_VALIDATION_UNREACHABLE,
    CustomSTTConfigurationError,
    CustomSTTConnectionValidation,
    append_custom_stt_query,
    classify_http_failure,
    language_hint_for_source,
    normalize_custom_stt_extra,
    resolve_openai_realtime_url,
    resolve_openai_transcription_url,
    sanitize_custom_stt_text,
    sanitize_endpoint_for_display,
    validate_mode_compatibility,
)

_SILENCE_WAV_DURATION_S = 0.1
_REALTIME_PROBE_DURATION_MS = 200
_VALIDATION_TIMEOUT = httpx.Timeout(connect=5.0, read=8.0, write=5.0, pool=5.0)
_STREAM_CONNECT_TIMEOUT_S = 5.0
_STREAM_VALIDATION_TIMEOUT_S = 5.0
_OFFICIAL_SAMPLE_RATE_HZ = 24000
REALTIME_FINAL_EVENT_TYPES = frozenset(
    {
        "conversation.item.input_audio_transcription.completed",
        "conversation.item.input_audio_transcription.failed",
        "input_audio_transcription.completed",
        "input_audio_transcription.failed",
    }
)


def pcm16le_to_wav(pcm16le: bytes | bytearray, *, sample_rate_hz: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate_hz)
        handle.writeframes(pcm16le)
    return buffer.getvalue()


def silent_wav_bytes(*, sample_rate_hz: int) -> bytes:
    frame_count = max(1, int(sample_rate_hz * _SILENCE_WAV_DURATION_S))
    return pcm16le_to_wav(b"\x00\x00" * frame_count, sample_rate_hz=sample_rate_hz)


def authorization_headers(api_key: str) -> dict[str, str]:
    secret = api_key.strip()
    if not secret:
        return {}
    return {"Authorization": f"Bearer {secret}"}


def safe_body_excerpt(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return sanitize_custom_stt_text(value[:240])


def extract_transcript_text(payload: object) -> str | None:
    if not isinstance(payload, dict):
        return None
    text = payload.get("text")
    if isinstance(text, str):
        return text
    transcript = payload.get("transcript")
    if isinstance(transcript, str):
        return transcript
    nested = payload.get("transcription")
    if isinstance(nested, dict):
        nested_text = nested.get("text")
        if isinstance(nested_text, str):
            return nested_text
    return None


def parse_realtime_event(raw: object) -> dict[str, Any] | None:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    if not isinstance(raw, str):
        return None
    try:
        payload = json.loads(raw)
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


@dataclass(frozen=True, slots=True)
class CustomRealtimeRequest:
    url: str = field(repr=False)
    headers: dict[str, str] = field(repr=False)
    session_update: dict[str, Any]
    sample_rate_hz: int
    official: bool

    def audio(self, source_rate_hz: int) -> RealtimePCM:
        return RealtimePCM(source_rate_hz, self.sample_rate_hz)

    def accepts_transcription_event(self, event: Mapping[str, Any]) -> bool:
        return not self.official or (
            event["type"].startswith("conversation.item.input_audio_transcription.")
            and event.get("content_index", 0) == 0
        )

    def final_text(self, event: Mapping[str, Any]) -> str:
        if self.official:
            text = event.get("transcript")
            if not isinstance(text, str):
                raise CustomRealtimeProtocolError("Custom Realtime returned an invalid transcript")
        else:
            text = extract_transcript_text(event) or ""
        return text.strip()


def custom_realtime_request(
    *,
    profile: str,
    endpoint: str,
    model: str,
    api_key: str,
    source_language: str,
    source_rate_hz: int,
    extra: Mapping[str, object],
) -> CustomRealtimeRequest:
    if profile not in CUSTOM_STT_REALTIME_PROFILES:
        raise CustomSTTConfigurationError("Unsupported Custom Realtime profile")
    if source_rate_hz <= 0:
        raise CustomSTTConfigurationError("Custom Realtime sample rate must be positive")
    official = profile == CUSTOM_STT_REALTIME_OFFICIAL
    url = resolve_openai_realtime_url(endpoint)
    headers = authorization_headers(api_key)
    transcription: dict[str, object] = {"model": model} if model else {}
    language = language_hint_for_source(source_language)
    if language:
        if official and (
            model == "gpt-live-transcribe" or model.startswith("gpt-live-transcribe-")
        ):
            transcription["languages"] = [language]
        else:
            transcription["language"] = language
    if official:
        if not model.strip():
            raise CustomSTTConfigurationError("Official Custom Realtime requires a model ID")
        sample_rate = _OFFICIAL_SAMPLE_RATE_HZ
        url = append_custom_stt_query(
            url,
            {
                "intent": "transcription",
                **{
                    key: value
                    for key, value in extra.items()
                    if key.lower() not in {"model", "intent", "turn_detection"}
                },
            },
        )
        session = {
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": sample_rate},
                    "transcription": transcription,
                    "turn_detection": None,
                }
            },
        }
    else:
        sample_rate = source_rate_hz
        url = append_custom_stt_query(url, extra)
        if model and "model" not in extra:
            url = append_custom_stt_query(url, {"model": model})
        headers["OpenAI-Beta"] = "realtime=v1"
        session = {"input_audio_transcription": transcription, "turn_detection": None}
    return CustomRealtimeRequest(
        url, headers, {"type": "session.update", "session": session}, sample_rate, official
    )


@dataclass(slots=True)
class RealtimePCM:
    source_rate_hz: int
    wire_rate_hz: int
    _resampler: MonoFirstStreamingResampler | None = field(init=False, default=None)

    def convert(self, pcm16le: bytes) -> bytes:
        if self.source_rate_hz == self.wire_rate_hz or not pcm16le:
            return pcm16le
        if self._resampler is None:
            self._resampler = MonoFirstStreamingResampler(
                input_sample_rate_hz=self.source_rate_hz,
                output_sample_rate_hz=self.wire_rate_hz,
            )
        return float32_to_pcm16le_bytes(
            self._resampler.resample_chunk(pcm16le_bytes_to_float32(pcm16le))
        )

    def finish(self) -> bytes:
        resampler, self._resampler = self._resampler, None
        return b"" if resampler is None else float32_to_pcm16le_bytes(resampler.flush())

    def discard(self) -> None:
        self._resampler = None


def realtime_audio_append(pcm16le: bytes) -> bytes:
    return b'{"type": "input_audio_buffer.append", "audio": "%s"}' % base64.b64encode(pcm16le)


async def connect_custom_realtime(
    request: CustomRealtimeRequest, *, websocket_connect: Callable[..., Any] | None
) -> Any:
    connect = websocket_connect
    if connect is None:
        import websockets

        connect = websockets.connect
    async with asyncio.timeout(_STREAM_CONNECT_TIMEOUT_S):
        try:
            return await connect(
                request.url,
                additional_headers=request.headers,
                open_timeout=_STREAM_CONNECT_TIMEOUT_S,
                proxy=None,
                ping_interval=None,
            )
        except TypeError:
            return await connect(
                request.url,
                extra_headers=request.headers,
                open_timeout=_STREAM_CONNECT_TIMEOUT_S,
                proxy=None,
                ping_interval=None,
            )


class CustomRealtimeProtocolError(RuntimeError):
    pass


def realtime_native_item_id(event: Mapping[str, object]) -> str | None:
    item = event.get("item")
    value = event.get("item_id") or (item.get("id") if isinstance(item, Mapping) else None)
    return (value.strip() or None) if isinstance(value, str) else None


def realtime_event_error(event: Mapping[str, object]) -> str | None:
    if event.get("type") != "error" and not event.get("error"):
        return None
    error = event.get("error")
    if isinstance(error, Mapping):
        text = f"{error.get('code') or ''} {error.get('message') or ''}".lower()
        if any(word in text for word in ("auth", "api key", "api_key", "forbidden")):
            return CUSTOM_STT_VALIDATION_AUTH_FAILURE
        if "model" in text:
            return CUSTOM_STT_VALIDATION_MODEL_UNAVAILABLE
    return CUSTOM_STT_VALIDATION_COMPATIBILITY_MISMATCH


@dataclass(slots=True)
class RealtimeCommit:
    item_id: str | None = None
    _early_finals: dict[str, dict[str, Any]] = field(default_factory=dict)

    def reset(self) -> None:
        self.item_id = None
        self._early_finals.clear()

    def acknowledge(self, item_id: str) -> dict[str, Any] | None:
        if self.item_id is not None and self.item_id != item_id:
            raise CustomRealtimeProtocolError("Custom Realtime returned conflicting commit IDs")
        self.item_id = item_id
        final = self._early_finals.get(item_id)
        self._early_finals.clear()
        return final

    def accept_final(self, item_id: str, event: dict[str, Any]) -> bool:
        if self.item_id is not None:
            return item_id == self.item_id
        if item_id not in self._early_finals:
            if len(self._early_finals) >= 8:
                raise CustomRealtimeProtocolError(
                    "Custom Realtime returned too many unbound finals"
                )
            self._early_finals[item_id] = event
        return False


async def receive_realtime_event(ws: Any) -> dict[str, Any]:
    event = parse_realtime_event(await ws.recv())
    if event is None:
        raise CustomRealtimeProtocolError("Custom Realtime returned an invalid event")
    return event


async def wait_for_realtime_update(ws: Any) -> dict[str, Any]:
    while True:
        event = await receive_realtime_event(ws)
        if event.get("type") == "session.updated" or realtime_event_error(event) is not None:
            return event


async def validate_custom_stt_connection(
    *,
    mode: str,
    compatibility: str,
    endpoint: str,
    model: str,
    api_key: str = "",
    source_language: str = "",
    sample_rate_hz: int = 16000,
    extra: Mapping[str, object] | None = None,
    realtime_profile: str = CUSTOM_STT_REALTIME_LEGACY,
    http_client_factory: Callable[..., httpx.AsyncClient] = httpx.AsyncClient,
    websocket_connect: Callable[..., Any] | None = None,
) -> CustomSTTConnectionValidation:
    try:
        validate_mode_compatibility(mode, compatibility)
        normalized_extra = normalize_custom_stt_extra(extra)
        if mode == CUSTOM_STT_MODE_OFFLINE:
            return await _validate_offline_connection(
                endpoint=endpoint,
                model=model,
                api_key=api_key,
                source_language=source_language,
                sample_rate_hz=sample_rate_hz,
                extra=normalized_extra,
                http_client_factory=http_client_factory,
            )
        return await _validate_realtime_connection(
            profile=realtime_profile,
            endpoint=endpoint,
            model=model,
            api_key=api_key,
            source_language=source_language,
            sample_rate_hz=sample_rate_hz,
            extra=normalized_extra,
            websocket_connect=websocket_connect,
        )
    except CustomSTTConfigurationError as exc:
        return CustomSTTConnectionValidation(
            status=CUSTOM_STT_VALIDATION_COMPATIBILITY_MISMATCH,
            message=str(exc),
            endpoint=sanitize_endpoint_for_display(endpoint),
        )


async def _validate_offline_connection(
    *,
    endpoint: str,
    model: str,
    api_key: str,
    source_language: str,
    sample_rate_hz: int,
    extra: Mapping[str, object],
    http_client_factory: Callable[..., httpx.AsyncClient],
) -> CustomSTTConnectionValidation:
    url = append_custom_stt_query(resolve_openai_transcription_url(endpoint), extra)
    display = sanitize_endpoint_for_display(url)
    data: dict[str, str] = {}
    if model and "model" not in extra:
        data["model"] = model
    language = language_hint_for_source(source_language)
    if language and "language" not in extra:
        data["language"] = language
    for key, value in extra.items():
        data[key] = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    try:
        async with http_client_factory(
            timeout=_VALIDATION_TIMEOUT,
            trust_env=False,
            follow_redirects=False,
        ) as client:
            response = await client.post(
                url,
                headers=authorization_headers(api_key),
                data=data,
                files={
                    "file": (
                        "probe.wav",
                        silent_wav_bytes(sample_rate_hz=sample_rate_hz),
                        "audio/wav",
                    )
                },
            )
    except httpx.HTTPError:
        return CustomSTTConnectionValidation(
            status=CUSTOM_STT_VALIDATION_UNREACHABLE,
            message="Custom STT server is unreachable",
            endpoint=display,
        )
    if response.status_code in {401, 403}:
        return CustomSTTConnectionValidation(
            status=CUSTOM_STT_VALIDATION_AUTH_FAILURE,
            message="Custom STT authentication failed",
            endpoint=display,
        )
    excerpt = safe_body_excerpt(response.text)
    if response.status_code >= 400:
        category = classify_http_failure(response.status_code, excerpt)
        message = {
            CUSTOM_STT_VALIDATION_MODEL_UNAVAILABLE: "Custom STT model is unavailable",
            CUSTOM_STT_VALIDATION_COMPATIBILITY_MISMATCH: "Custom STT API compatibility mismatch",
            CUSTOM_STT_VALIDATION_UNREACHABLE: "Custom STT server is unreachable",
        }.get(category, "Server is reachable but transcription could not be verified")
        return CustomSTTConnectionValidation(
            status=category,
            message=message,
            endpoint=display,
        )
    try:
        payload = response.json()
    except ValueError:
        return CustomSTTConnectionValidation(
            status=CUSTOM_STT_VALIDATION_TRANSCRIPTION_UNVERIFIED,
            message="Server is reachable but transcription could not be verified",
            endpoint=display,
        )
    if extract_transcript_text(payload) is None:
        return CustomSTTConnectionValidation(
            status=CUSTOM_STT_VALIDATION_TRANSCRIPTION_UNVERIFIED,
            message="Server is reachable but transcription could not be verified",
            endpoint=display,
        )
    return CustomSTTConnectionValidation(
        status=CUSTOM_STT_VALIDATION_READY,
        message="Custom STT is compatible and ready",
        endpoint=display,
    )


async def _validate_realtime_connection(
    *,
    profile: str,
    endpoint: str,
    model: str,
    api_key: str,
    source_language: str,
    sample_rate_hz: int,
    extra: Mapping[str, object],
    websocket_connect: Callable[..., Any] | None,
) -> CustomSTTConnectionValidation:
    request = custom_realtime_request(
        profile=profile,
        endpoint=endpoint,
        model=model,
        api_key=api_key,
        source_language=source_language,
        source_rate_hz=sample_rate_hz,
        extra=extra,
    )
    display = sanitize_endpoint_for_display(request.url)
    unverified = CustomSTTConnectionValidation(
        status=CUSTOM_STT_VALIDATION_TRANSCRIPTION_UNVERIFIED,
        message="Server is reachable but transcription could not be verified",
        endpoint=display,
    )
    try:
        ws = await connect_custom_realtime(request, websocket_connect=websocket_connect)
    except Exception as exc:
        return _validation_from_connect_failure(exc, display=display)
    try:
        async with asyncio.timeout(_STREAM_VALIDATION_TIMEOUT_S):
            await ws.send(json.dumps(request.session_update))
            event = await wait_for_realtime_update(ws)
            error = realtime_event_error(event)
            if error is not None:
                return _realtime_validation_failure(error, display=display)
            pcm = request.audio(sample_rate_hz)
            probe = bytes(2 * (sample_rate_hz * _REALTIME_PROBE_DURATION_MS // 1000))
            for chunk in (pcm.convert(probe), pcm.finish()):
                if chunk:
                    await ws.send(realtime_audio_append(chunk), text=True)
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            commit = RealtimeCommit()
            while True:
                event = await receive_realtime_event(ws)
                error = realtime_event_error(event)
                event_type = str(event.get("type") or "")
                if error is not None and event_type not in REALTIME_FINAL_EVENT_TYPES:
                    return _realtime_validation_failure(error, display=display)
                item_id = realtime_native_item_id(event)
                if item_id is None:
                    continue
                if event_type == "input_audio_buffer.committed":
                    final = commit.acknowledge(item_id)
                elif (
                    event_type in REALTIME_FINAL_EVENT_TYPES
                    and request.accepts_transcription_event(event)
                    and commit.accept_final(item_id, event)
                ):
                    final = event
                else:
                    continue
                if final is None:
                    continue
                if str(final["type"]).endswith(".failed"):
                    return _realtime_validation_failure(
                        realtime_event_error(final) or CUSTOM_STT_VALIDATION_COMPATIBILITY_MISMATCH,
                        display=display,
                    )
                if not request.final_text(final):
                    return unverified
                return CustomSTTConnectionValidation(
                    status=CUSTOM_STT_VALIDATION_READY,
                    message="Custom STT is compatible and ready",
                    endpoint=display,
                )
    except CustomRealtimeProtocolError:
        return _realtime_validation_failure(
            CUSTOM_STT_VALIDATION_COMPATIBILITY_MISMATCH, display=display
        )
    except Exception:
        return unverified
    finally:
        with contextlib.suppress(Exception):
            await ws.close()


def _realtime_validation_failure(status: str, *, display: str) -> CustomSTTConnectionValidation:
    return CustomSTTConnectionValidation(
        status=status,
        message={
            CUSTOM_STT_VALIDATION_AUTH_FAILURE: "Custom STT authentication failed",
            CUSTOM_STT_VALIDATION_MODEL_UNAVAILABLE: "Custom STT model is unavailable",
            CUSTOM_STT_VALIDATION_COMPATIBILITY_MISMATCH: "Custom STT API compatibility mismatch",
        }[status],
        endpoint=display,
    )


def _validation_from_connect_failure(
    exc: BaseException,
    *,
    display: str,
) -> CustomSTTConnectionValidation:
    text = sanitize_custom_stt_text(str(exc))
    lowered = text.lower()
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        status_code = getattr(exc, "status", None)
    if isinstance(status_code, int):
        category = classify_http_failure(status_code, text)
        message = {
            CUSTOM_STT_VALIDATION_AUTH_FAILURE: "Custom STT authentication failed",
            CUSTOM_STT_VALIDATION_MODEL_UNAVAILABLE: "Custom STT model is unavailable",
            CUSTOM_STT_VALIDATION_COMPATIBILITY_MISMATCH: "Custom STT API compatibility mismatch",
        }.get(category)
        if message is not None:
            return CustomSTTConnectionValidation(
                status=category,
                message=message,
                endpoint=display,
            )
    if any(token in lowered for token in ("401", "403", "unauthorized", "forbidden", "api key")):
        return CustomSTTConnectionValidation(
            status=CUSTOM_STT_VALIDATION_AUTH_FAILURE,
            message="Custom STT authentication failed",
            endpoint=display,
        )
    if "404" in lowered or "not found" in lowered:
        return CustomSTTConnectionValidation(
            status=CUSTOM_STT_VALIDATION_COMPATIBILITY_MISMATCH,
            message="Custom STT API compatibility mismatch",
            endpoint=display,
        )
    return CustomSTTConnectionValidation(
        status=CUSTOM_STT_VALIDATION_UNREACHABLE,
        message="Custom STT server is unreachable",
        endpoint=display,
    )
