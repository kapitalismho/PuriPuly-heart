"""Write what the Python core sends to Soniox, Deepgram and a custom server and makes of their answers.

python scripts/protocol/export_cloud_recognition.py
"""

from __future__ import annotations

import asyncio
import base64
import json
import random
from collections.abc import Callable, Coroutine
from dataclasses import replace
from email.parser import BytesParser
from email.policy import HTTP
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID

import httpx
import numpy as np
import websockets
from websockets.exceptions import ConnectionClosedOK
from websockets.frames import Close

from puripuly_heart.app.wiring.wiring_stt_factory import (
    create_stt_backend_from_resolved_config,
    peer_stt_runtime_intent_from_vnext,
    resolve_stt_runtime_config,
    self_stt_runtime_intent_from_vnext,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core import network_clients
from puripuly_heart.core.audio.format import AudioCaptureSpan, float32_to_pcm16le_bytes
from puripuly_heart.core.audio.ownership import (
    AudioSegmentIdentity,
    AudioSegmentSettingsSnapshot,
)
from puripuly_heart.core.language import (
    gemini_transcribe_language_hint,
    get_deepgram_language,
    get_soniox_language_hints,
    qwen_audio_asr_language_hint,
)
from puripuly_heart.core.storage.secrets import InMemorySecretStore
from puripuly_heart.core.stt.backend import (
    STTProviderEpochEnded,
    STTProviderTurnIdentity,
    STTProviderTurnRequest,
    STTProviderTurnTerminal,
    STTProviderTurnUpdate,
    STTSessionProjection,
)
from puripuly_heart.core.stt.custom import language_hint_for_source
from puripuly_heart.core.stt.custom_connection import RealtimePCM, pcm16le_to_wav
from puripuly_heart.core.stt.scoped_normalizer import STTScopedTurnNormalizer
from puripuly_heart.providers.stt.custom import _StreamingOpenAIRealtimeSession
from puripuly_heart.providers.stt.deepgram import _DeepgramSDKSession
from puripuly_heart.providers.stt.soniox import _SonioxSession

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values"
KEY = "test-key"
EPOCH = STTSessionProjection(mode="scoped", provider_epoch_id="epoch")
UNCOUNTED_HEADERS = {
    "accept",
    "accept-encoding",
    "connection",
    "content-length",
    "content-type",
    "host",
    "user-agent",
    "x-deepgram-session-id",
}
SECRETS = ("soniox_api_key", "deepgram_api_key", "custom_stt_api_key")
TERMS = {
    "en": [" Puri Puly ", "VRChat", "VRChat", "", "a&b=c/d"],
    "ko": ["푸리", "퓰리 하트", "VRChat"],
    "zh": ["心"],
}


def write(name: str, value: object) -> None:
    path = VALUES / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, list):
        lines = ",\n".join(json.dumps(item, ensure_ascii=False) for item in value)
        text = f"[\n{lines}\n]\n"
    else:
        text = json.dumps(value, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


class Socket:
    """The far end of a WebSocket: keeps what is sent and says what it is told to."""

    def __init__(self, answers: list[dict[str, Any]] | None = None) -> None:
        self.sent: list[str | bytes] = []
        self.said: asyncio.Queue[str | None] = asyncio.Queue()
        self.close_code: int | None = None
        self.transport = self
        for answer in answers or []:
            self.said.put_nowait(json.dumps(answer))

    async def send(self, message: str | bytes, text: bool | None = None) -> None:
        self.sent.append(message)

    async def recv(self) -> str:
        message = await self.said.get()
        if message is None:
            raise ConnectionClosedOK(Close(1000, ""), Close(1000, ""), True)
        return message

    def abort(self) -> None:
        self.said.put_nowait(None)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.said.put_nowait(None)

    def __aiter__(self) -> Socket:
        return self

    async def __anext__(self) -> str:
        try:
            return await self.recv()
        except ConnectionClosedOK:
            raise StopAsyncIteration from None


class Connecting:
    def __init__(self, socket: Socket) -> None:
        self.socket = socket

    async def _opened(self) -> Socket:
        return self.socket

    def __await__(self) -> Any:
        return self._opened().__await__()

    async def __aenter__(self) -> Socket:
        return self.socket

    async def __aexit__(self, *_: object) -> None:
        await self.socket.close()


def headers(sent: dict[str, str]) -> dict[str, str]:
    return {
        name.lower(): value for name, value in sent.items() if name.lower() not in UNCOUNTED_HEADERS
    }


def part(section: Any) -> dict[str, Any]:
    body = section.get_payload(decode=True)
    file = section.get_filename()
    return {
        "name": section.get_param("name", header="content-disposition"),
        "file": file,
        "type": section.get_content_type() if file else None,
        "body": base64.b64encode(body).decode() if file else body.decode("utf-8"),
    }


def settings_of(channel: str, provider: str, change: dict[str, Any]) -> AppSettingsVNext:
    settings = AppSettingsVNext()
    intent = settings.intent
    sections = {
        name: replace(getattr(intent.stt, name), **values)
        for name, values in change.items()
        if name in {"soniox", "deepgram", "custom"}
    }
    languages = replace(
        intent.languages,
        **{"source_language": "en", "peer_source_language": "en", **change.get("languages", {})},
    )
    stt = replace(
        intent.stt,
        custom_terms=change.get("terms", TERMS),
        custom_vocabulary_enabled=change.get("vocabulary", True),
        **sections,
        **({"provider": provider} if channel == "self" else {}),
    )
    peer = replace(intent.peer_stt, **({"provider": provider} if channel == "peer" else {}))
    return replace(settings, intent=replace(intent, languages=languages, stt=stt, peer_stt=peer))


def source_of(channel: str, settings: AppSettingsVNext, mode: str) -> dict[str, Any]:
    languages = settings.intent.languages
    if mode != "auto":
        fixed = languages.source_language if channel == "self" else languages.peer_source_language
        return {"fixed": fixed}
    expected = (
        languages.self_source_languages if channel == "self" else languages.peer_expected_languages
    )
    return {"expected": list(expected)}


async def request(
    channel: str,
    provider: str,
    change: dict[str, Any],
    projection: STTSessionProjection = EPOCH,
) -> dict[str, Any]:
    settings = settings_of(channel, provider, change)
    intent = (
        self_stt_runtime_intent_from_vnext(settings)
        if channel == "self"
        else peer_stt_runtime_intent_from_vnext(settings)
    )
    secrets = InMemorySecretStore()
    for name in SECRETS:
        secrets.set(name, KEY)
    backend = create_stt_backend_from_resolved_config(
        resolve_stt_runtime_config(intent), secrets=secrets
    )
    socket = Socket([{"type": "session.updated"}])
    seen: dict[str, Any] = {}

    def connect(url: str, **options: Any) -> Connecting:
        seen.update(url=url, headers=headers(options["additional_headers"]))
        return Connecting(socket)

    def answer(asked: httpx.Request) -> httpx.Response:
        content_type = asked.headers["content-type"].encode()
        body = BytesParser(policy=HTTP).parsebytes(
            b"Content-Type: " + content_type + b"\r\n\r\n" + asked.content
        )
        seen.update(
            url=str(asked.url),
            headers=headers(dict(asked.headers)),
            parts=[part(section) for section in body.iter_parts()],
        )
        return httpx.Response(200, json={"text": "heard"})

    if hasattr(backend, "http_client_factory"):
        backend.http_client_factory = lambda **_: httpx.AsyncClient(
            transport=httpx.MockTransport(answer)
        )
    with (
        patch.object(network_clients, "external_websocket_connect", connect),
        patch.object(websockets, "connect", connect),
    ):
        session = await backend.open_session(projection=projection)
        if hasattr(session, "_request_transcription"):
            await session._request_transcription(bytearray(SOUND))
        await session.close()
    first = next((item for item in socket.sent if isinstance(item, str) and item), None)
    if first is not None:
        seen["first"] = json.loads(first)
    section = {"custom_offline": "custom", "custom_realtime": "custom"}.get(provider, provider)
    stored = getattr(settings.intent.stt, section)
    return {
        "channel": channel,
        **({"command": True} if projection.command else {}),
        "provider": provider,
        "settings": {name: getattr(stored, name) for name in type(stored).__dataclass_fields__},
        "vocabulary": {
            "custom_vocabulary_enabled": settings.intent.stt.custom_vocabulary_enabled,
            "custom_terms": change.get("terms", TERMS),
        },
        "source": source_of(channel, settings, intent.source_mode),
        "sent": seen,
    }


SOUND = float32_to_pcm16le_bytes(np.array([0.0, 0.5, -0.5, 1.5, -1.5], dtype=np.float32))
DIFFERENT_LANGUAGES: list[tuple[str, dict[str, Any]]] = [
    ("self", {}),
    ("self", {"source_language": "ko-KR"}),
    ("self", {"source_language": "zh-TW"}),
    ("self", {"source_language": "ko", "secondary_source_language": "en"}),
    ("peer", {"peer_source_language": "ja"}),
    ("peer", {"peer_source_mode": "auto", "peer_expected_languages": ("zh-CN", "zh-TW", "ko")}),
]


async def soniox_requests() -> list[dict[str, Any]]:
    cases = [
        await request(channel, "soniox", {"languages": languages})
        for channel, languages in DIFFERENT_LANGUAGES
    ]
    many = {
        "en": [f"en{number}" for number in range(103)],
        "ko": [f"ko{number}" for number in range(3)],
    }
    both = {"source_language": "ko", "secondary_source_language": "en"}
    cases.append(await request("self", "soniox", {"terms": many, "languages": both}))
    for change in (
        {"vocabulary": False},
        {"soniox": {"enable_speaker_diarization": True}},
        {"soniox": {"model": "stt-rt-v9", "endpoint": "wss://example.test:8443/soniox"}},
    ):
        cases += [await request(channel, "soniox", change) for channel in ("self", "peer")]
    cases.append(await request("self", "soniox", {}, replace(EPOCH, command=True)))
    return cases


async def deepgram_requests() -> list[dict[str, Any]]:
    cases = [
        await request(channel, "deepgram", {"languages": languages})
        for channel, languages in DIFFERENT_LANGUAGES
        if languages.get("peer_source_mode") != "auto"
    ]
    for change in (
        {"vocabulary": False},
        {"deepgram": {"model": "nova-2"}},
        {"deepgram": {"model": " Nova-3 "}},
        {"languages": {"source_language": "xx"}},
    ):
        cases.append(await request("self", "deepgram", change))
    return cases


async def custom_requests() -> list[dict[str, Any]]:
    extra = {
        "temperature": 0.25,
        "prompt": "a b&c 안녕",
        "timestamp_granularities[]": ["word", {"deep": None}],
        "flag": True,
        "turn_detection": {"type": "server_vad"},
    }
    named = {"model": "other", "language": "fr", "intent": "x"}
    endpoints = (
        "http://127.0.0.1:9000",
        "http://localhost:9000/v1/",
        "https://example.test/prefix",
        "https://example.test/v1/audio/transcriptions",
        "https://example.test:444/v1/realtime",
    )
    cases = []
    for provider in ("custom_offline", "custom_realtime"):
        profiles = ("legacy", "official") if provider == "custom_realtime" else ("legacy",)
        for profile in profiles:
            base = {"model": "whisper-1", "realtime_profile": profile, "endpoint": endpoints[0]}
            for change in (
                *({"endpoint": endpoint} for endpoint in endpoints),
                {"extra": extra},
                {"extra": named},
                {"model": "gpt-live-transcribe-mini"},
                *(({"model": ""},) if profile == "legacy" else ()),
            ):
                section = {"custom": {**base, **change}}
                cases.append(await request("self", provider, section))
            for languages in ({"source_language": "zh-TW"}, {"source_language": "ko"}):
                section = {"custom": base, "languages": languages}
                cases.append(await request("self", provider, section))
    return cases


def turn(order: int, channel: str) -> STTProviderTurnRequest:
    return STTProviderTurnRequest(
        identity=STTProviderTurnIdentity(
            segment=AudioSegmentIdentity(
                activation_generation=1,
                segment_order=order,
                segment_id=UUID(int=order),
                capture_epoch=1,
            ),
            provider_epoch_id="epoch",
            provider_turn_id=f"turn-{order}",
        ),
        settings=AudioSegmentSettingsSnapshot(
            provider_id="any",
            provider_signature=(),
            runtime_signature=(),
            source_mode="manual",
            source_language="en",
            expected_languages=("en",),
            target_sample_rate_hz=16000,
            vad_speech_threshold=0.4,
            vad_hangover_ms=800,
            vad_pre_roll_ms=500,
        ),
        channel=channel,  # type: ignore[arg-type]
    )


def runs(event: STTProviderTurnUpdate | STTProviderTurnTerminal) -> dict[str, Any]:
    return {
        "languages": [[run.text, run.language] for run in event.final_language_runs],
        "speakers": [
            [
                run.text,
                run.speaker_id,
                run.source_start_ms,
                run.source_end_ms,
                run.overlaps_previous,
            ]
            for run in event.final_speaker_runs
        ],
    }


class Listener:
    """What recognition makes of a session's events, as the scoped engine does."""

    def __init__(self, session: Any, channel: str) -> None:
        self.session = session
        self.channel = channel
        self.order = 0
        self.normalizer: STTScopedTurnNormalizer | None = None

    async def begin(self) -> None:
        self.order += 1
        self.turn = turn(self.order, self.channel)
        await self.session.begin_turn(self.turn)
        self.normalizer = STTScopedTurnNormalizer(self.turn.identity)
        self.settled: dict[str, Any] = {"text": "", "languages": [], "speakers": []}

    async def heard(self) -> dict[str, Any]:
        for _ in range(10):
            await asyncio.sleep(0)
        seen: dict[str, Any] = {}
        buffer = self.session._event_projection._scoped_events
        while buffer.depth:
            event = await anext(self.session.turn_events())
            if isinstance(event, STTProviderEpochEnded):
                seen["ended"] = {"cause": event.reason, "again": event.failure_retryable}
            elif isinstance(event, STTProviderTurnTerminal):
                terminal = self.normalizer.apply_terminal(event)
                seen["closed"] = {
                    "outcome": terminal.outcome,
                    "text": terminal.text,
                    **runs(terminal),
                }
            elif (update := self.normalizer.apply_update(event)) is not None:
                if update.stability == "stable":
                    self.settled = {"text": update.text, **runs(update)}
                seen["guess"] = {"shown": update.text.strip(), "settled": self.settled}
        return seen


WORDS = ("Hello", " world", " ", "안녕", "하세요", " 日本", "語。", "", "é", " ok ", "😀")


def soniox_token(source: random.Random, clock: list[int]) -> dict[str, Any]:
    token: dict[str, Any] = {
        "text": source.choice(WORDS),
        "is_final": source.random() < 0.6,
    }
    if source.random() < 0.9:
        start = max(0, clock[0] - source.choice((0, 0, 0, 40)))
        clock[0] = start + source.randint(20, 200)
        token["start_ms"], token["end_ms"] = start, clock[0]
    if source.random() < 0.9:
        token["speaker"] = source.choice(("1", "2", 2, " 1 ", "", None))
    if source.random() < 0.9:
        token["language"] = source.choice(("en", "KO ", "ja", ""))
    return token


def soniox_messages(source: random.Random) -> list[Any]:
    steps: list[Any] = []
    clock = [0]
    for _ in range(source.randint(1, 3)):
        steps.append("begin")
        for _ in range(source.randint(0, 6)):
            count = source.randint(0, 5)
            steps.append({"tokens": [soniox_token(source, clock) for _ in range(count)]})
        steps.append("end")
        for _ in range(source.randint(0, 3)):
            steps.append({"tokens": [soniox_token(source, clock) for _ in range(3)]})
        last = [soniox_token(source, clock) for _ in range(source.randint(0, 3))]
        fin = {"text": "<fin>", "is_final": True}
        steps.append({"tokens": [*last, fin], "request_id": "synthetic"})
    return steps


def word(text: str, final: bool = False, **more: Any) -> dict[str, Any]:
    return {"text": text, "is_final": final, **more}


FIN = word("<fin>", True)
SONIOX_CASES: list[list[Any]] = [
    ["begin", {"tokens": [word("a"), word(" b")]}, {"tokens": []}, {"tokens": []}],
    ["begin", {"tokens": [word("a", True), word(" b")]}, {"tokens": [word("<end>", True)]}],
    ["begin", {"tokens": [word("a")]}, "end", {"tokens": [FIN]}],
    ["begin", {"tokens": [word("a", True)]}, {"tokens": [word(" b", True), FIN]}],
    [{"tokens": [FIN]}],
    [{"tokens": [word("a")]}, {"tokens": [word("late", True)]}],
    ["begin", "end", {"tokens": [word("a", True), FIN, word("b"), word("c", True)]}],
    ["begin", {"tokens": [word("a", True)]}, {"tokens": None}, {"tokens": {}}],
    ["begin", {"tokens": [word("a", True), 7]}],
    ["begin", {"tokens": [word("a", True)], "finished": True}],
    ["begin", {"tokens": [word("a", True)]}, {"finished": True}],
    ["begin", {"tokens": [word("a", True)]}, "not json"],
    *[
        ["begin", {"tokens": [word("a", True)]}, {"error_code": code, **more}]
        for code, more in (
            (401, {"error_type": "unauthenticated", "error_message": "no"}),
            (401, {}),
            (400, {"error_message": "no"}),
            (408, {"error_type": "request_timeout"}),
            (413, {"error_type": "max_duration_reached"}),
            (429, {"error_type": "limit_exceeded"}),
            (429, {"error_type": "organization_balance_exhausted"}),
            (429, {"error": "text"}),
            ("503", {"error_type": "service_unavailable"}),
            (503, {"error": {}}),
            (500, {"error_type": None}),
        )
    ],
    ["begin", {"error_type": "connection_replaced", "error_code": 409}],
]


async def soniox_text() -> list[dict[str, Any]]:
    source = random.Random(719)
    scripts = [(steps, True, True) for steps in SONIOX_CASES]
    scripts += [(soniox_messages(source), number % 3 != 0, number % 4 != 0) for number in range(16)]
    cases = []
    for number, (steps, languages, speakers) in enumerate(scripts):
        for channel in ("self", "peer"):
            session = _SonioxSession(
                api_key=KEY,
                model="stt-rt-v6",
                endpoint="wss://example.test",
                sample_rate_hz=16000,
                language_hints=[],
                context_terms=[],
                keepalive_interval_s=10,
                trailing_silence_ms=100,
                connect_timeout_s=5,
                enable_language_identification=languages,
                enable_speaker_diarization=speakers,
                projection=EPOCH,
            )
            session._ws = Socket()
            listener = Listener(session, channel)
            told = []
            for step in steps:
                if step == "begin":
                    await listener.begin()
                    continue
                if step == "end":
                    session._event_projection.seal(listener.turn.identity)
                    session._pending_finalize_requests += 1
                    continue
                message = step if isinstance(step, str) else json.dumps(step)
                try:
                    await session._handle_message(message)
                except Exception as exc:
                    await session._transport_failed("soniox_receive_failed", exc)
                told.append(await listener.heard())
            cases.append(
                {
                    "case": number,
                    "channel": channel,
                    "languages": languages,
                    "speakers": speakers,
                    "steps": steps,
                    "told": told,
                }
            )
    return cases


async def soniox_padding() -> list[dict[str, Any]]:
    cases = []
    for channel in ("self", "peer"):
        ends = ("silence", "delivery_pause", "delivery_deadline", "source_eof")
        for boundary in (*ends, *(("command_release",) if channel == "self" else ())):
            for length_ms in (1000, 3999, 4000, 6999, 7000, 10000):
                session = _SonioxSession(
                    api_key=KEY,
                    model="stt-rt-v6",
                    endpoint="wss://example.test",
                    sample_rate_hz=16000,
                    language_hints=[],
                    context_terms=[],
                    keepalive_interval_s=10,
                    trailing_silence_ms=100,
                    connect_timeout_s=5,
                    projection=EPOCH,
                )
                session._scoped_channel = channel  # type: ignore[assignment]
                span = AudioCaptureSpan(
                    capture_epoch=1,
                    callback_sequence=1,
                    source_sample_rate_hz=16000,
                    source_start_sample=0,
                    source_end_sample=length_ms * 16,
                    source_start_monotonic_s=0,
                    source_end_monotonic_s=length_ms / 1000,
                    normalized_sample_rate_hz=16000,
                    normalized_start_sample=0,
                    normalized_end_sample=length_ms * 16,
                )
                padding = session._selective_padding_pcm16le(
                    sealed_content_ranges=(span,), seal_reason=boundary
                )
                cases.append(
                    {
                        "channel": channel,
                        "boundary": boundary,
                        "length_ms": length_ms,
                        "silence_bytes": len(padding),
                    }
                )
    return cases


def result(text: Any, *, final: bool = False, ack: str | None = None) -> dict[str, Any]:
    return {
        "type": "Results",
        "channel": {"alternatives": [{"transcript": text}]},
        "is_final": final,
        "speech_final": final,
        **({"from_finalize": True} if ack == "top" else {}),
        "metadata": {
            "request_id": "synthetic",
            **({"from_finalize": True} if ack == "meta" else {}),
        },
    }


DEEPGRAM_CASES: list[list[Any]] = [
    [
        "begin",
        result("hello"),
        result("hello world", final=True),
        result("how"),
        result("how are you", final=True),
        "end",
        result("", final=True, ack="top"),
        "begin",
        result("again"),
        "end",
        result("again", final=True, ack="meta"),
    ],
    ["begin", result("a"), result(""), result("", final=True), "end", result("", ack="top")],
    ["begin", result(" a ", final=True), result(" b ", final=True), "end", result("c", ack="top")],
    ["begin", result("a", final=True), result("b", final=True, ack="top")],
    ["begin", result("", final=True, ack="top")],
    [result("a")],
    [result("", final=True)],
    [result("late", final=True, ack="top")],
    ["begin", result(None), result(5)],
    ["begin", {"type": "Results", "is_final": True}],
    ["begin", {"type": "Results", "channel": {"alternatives": []}, "is_final": True}],
    [
        "begin",
        "end",
        {"type": "Results", "channel": {"alternatives": []}, "from_finalize": True},
    ],
    ["begin", {"type": "Metadata"}, {"type": "UtteranceEnd"}, {"type": "Unknown"}, {}],
    ["begin", {"type": "Error", "description": "private", "variant": "SchemaError"}],
]


async def deepgram_text() -> list[dict[str, Any]]:
    cases = []
    for number, steps in enumerate(DEEPGRAM_CASES):
        for channel in ("self", "peer"):
            session = _DeepgramSDKSession(
                api_key=KEY,
                model="nova-3",
                language="en",
                sample_rate_hz=16000,
                connect_timeout_s=5,
                keyterms=[],
                stream_label=channel,
                projection=EPOCH,
            )
            listener = Listener(session, channel)
            told = []
            for step in steps:
                if step == "begin":
                    await listener.begin()
                elif step == "end":
                    session._event_projection.seal(listener.turn.identity)
                else:
                    session._handle_message(step)
                    told.append(await listener.heard())
            cases.append({"case": number, "channel": channel, "steps": steps, "told": told})
    return cases


OFFICIAL = "conversation.item.input_audio_transcription."


def committed(item: Any) -> dict[str, Any]:
    return {"type": "input_audio_buffer.committed", "item_id": item}


def delta(text: str, item: Any = "one", **more: Any) -> dict[str, Any]:
    return {"type": f"{OFFICIAL}delta", "item_id": item, "delta": text, **more}


def completed(text: Any, item: Any = "one", **more: Any) -> dict[str, Any]:
    named = {} if item is None else {"item_id": item}
    return {"type": f"{OFFICIAL}completed", "transcript": text, **named, **more}


CUSTOM_CASES: list[list[Any]] = [
    [
        "begin",
        "end",
        committed("one"),
        delta(" hel"),
        delta("lo "),
        delta("world"),
        completed(" hello world "),
        completed("twice"),
        "begin",
        "end",
        committed("two"),
        delta("late"),
        delta("next", "two"),
        completed("next", "two"),
    ],
    ["begin", "end", completed("early"), committed("one")],
    ["begin", "end", completed("other", "zero"), committed("one"), completed("mine")],
    ["begin", "end", committed("one"), committed("two")],
    ["begin", "end", committed("one"), completed("other", "zero"), completed("mine")],
    [
        "begin",
        "end",
        committed("one"),
        completed("first"),
        "begin",
        "end",
        completed("first"),
        committed("one"),
        committed("two"),
        completed("second", "two"),
    ],
    ["begin", "end", committed("one"), delta("a", event_id="e"), delta("b", event_id="e")],
    ["begin", "end", completed("unnamed", None)],
    ["begin", "end", committed("one"), completed("")],
    ["begin", "end", committed("one"), completed(None)],
    ["begin", "end", committed("one"), completed("part", content_index=1), completed("whole")],
    [
        "begin",
        "end",
        committed("one"),
        {
            "type": f"{OFFICIAL}failed",
            "item_id": "one",
            "error": {"code": "audio_unintelligible", "message": "private"},
        },
    ],
    ["begin", completed("too soon")],
    [completed("nobody asked", None)],
    [completed("nobody asked")],
    ["begin", "end", *[completed(str(number), f"item-{number}") for number in range(9)]],
    [{"type": "error", "error": {"message": "something passing"}}],
    ["begin", {"type": "error", "error": {"message": "something passing"}}],
    [{"type": "error", "error": {"message": "Invalid API key"}}],
    [{"type": "error", "error": {"code": "model_not_found"}}],
    [{"type": "error", "error": {"message": "insufficient balance"}}],
    [
        "begin",
        "end",
        {"type": "input_audio_buffer.committed", "item": {"id": "one"}},
        {"type": "transcript.delta", "item": {"id": "one"}, "text": "other"},
        {
            "type": "input_audio_transcription.completed",
            "item": {"id": "one"},
            "text": "other form",
        },
    ],
    ["begin", "end", committed("one"), "not json", completed("fine")],
]


async def custom_text() -> list[dict[str, Any]]:
    cases = []
    for number, steps in enumerate(CUSTOM_CASES):
        for profile in ("legacy", "official"):
            socket = Socket()
            session = _StreamingOpenAIRealtimeSession(
                endpoint="http://127.0.0.1:9000",
                model="whisper-1",
                api_key=KEY,
                source_language="en",
                sample_rate_hz=16000,
                projection=EPOCH,
                realtime_profile=profile,
            )
            session._ws = socket
            session._recv_task = asyncio.create_task(session._receive_loop())
            listener = Listener(session, "self")
            told = []
            for step in steps:
                if step == "begin":
                    await listener.begin()
                elif step == "end":
                    await session.seal_turn(
                        listener.turn.identity,
                        sealed_content_ranges=(),
                        seal_reason="silence",
                        observed_trailing_silence_ms=0,
                    )
                else:
                    socket.said.put_nowait(step if isinstance(step, str) else json.dumps(step))
                    told.append(await listener.heard())
            await session.close()
            cases.append({"case": number, "profile": profile, "steps": steps, "told": told})
    return cases


def sound() -> dict[str, Any]:
    source = random.Random(719)
    floats = [source.uniform(-1.2, 1.2) for _ in range(200)]
    floats += [0.5 / 32767, 1.5 / 32767, 2.5 / 32767, -0.5 / 32767, -1.5 / 32767, 1.0, -1.0]
    samples = np.array(floats, dtype=np.float32)
    upsampling = RealtimePCM(16000, 24000)
    pieces = []
    pcm = np.array(
        [source.randint(-32768, 32767) for _ in range(300)] + [32767, 32767, -32768, -32768, 0, -1],
        dtype="<i2",
    )
    at = 0
    while at < len(pcm):
        length = source.randint(1, 40)
        piece = pcm[at : at + length].tobytes()
        pieces.append([piece.hex(), upsampling.convert(piece).hex()])
        at += length
    return {
        "samples": [float(sample) for sample in samples],
        "pcm16": float32_to_pcm16le_bytes(samples).hex(),
        "wav": pcm16le_to_wav(SOUND, sample_rate_hz=16000).hex(),
        "wav_sound": SOUND.hex(),
        "upsampled": pieces,
    }


def languages() -> list[dict[str, Any]]:
    codes = ["en", "ko-KR", "ja", "zh", "zh-CN", "zh-TW", "zh-HK", "pt-BR", "EN", "no", "he", "tl"]
    codes += ["ar", "hr", "xx", "auto", "en_US", "123", "uk", "ca"]
    return [
        {
            "code": code,
            "deepgram": get_deepgram_language(code),
            "soniox": get_soniox_language_hints(code)[0],
            "qwen_audio": qwen_audio_asr_language_hint(code),
            "gemini": gemini_transcribe_language_hint(code),
            "custom": language_hint_for_source(code),
        }
        for code in codes
    ]


def main() -> None:
    parts: dict[str, Callable[[], Coroutine[Any, Any, Any]]] = {
        "soniox/requests.json": soniox_requests,
        "soniox/text.json": soniox_text,
        "soniox/silence.json": soniox_padding,
        "deepgram/requests.json": deepgram_requests,
        "deepgram/text.json": deepgram_text,
        "custom/requests.json": custom_requests,
        "custom/text.json": custom_text,
    }
    for name, work in parts.items():
        write(name, asyncio.run(work()))
    write("custom/sound.json", sound())
    write("custom/languages.json", languages())


if __name__ == "__main__":
    main()
