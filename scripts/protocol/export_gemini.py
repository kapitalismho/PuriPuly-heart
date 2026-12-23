"""Write what the Python core says to Gemini Live and makes of its answers.

python scripts/protocol/export_gemini.py
"""

from __future__ import annotations

import asyncio
import json
import random
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

from google.genai import errors, types
from google.genai.live import AsyncSession
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response

from puripuly_heart.config.provider_values import GEMINI_TRANSCRIBE_STT_MODEL
from puripuly_heart.core.error_messages import provider_http_status
from puripuly_heart.core.language import (
    SUPPORTED_LANGUAGES,
    gemini_transcribe_language_hints,
)
from puripuly_heart.core.stt.backend import STTSessionProjection
from puripuly_heart.domain.recognition import RecognitionStreamIdentity
from puripuly_heart.providers.stt import gemini_live_translate as translate
from puripuly_heart.providers.stt import gemini_transcribe as transcribe

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "protocol/values/gemini"
KEY = "synthetic-key"
SEED = 719
KEPT_HEADERS = {"x-goog-api-key"}


class Socket:
    def __init__(self) -> None:
        self.sent: list[Any] = []

    async def send(self, message: str) -> None:
        self.sent.append(json.loads(message))

    async def recv(self, decode: bool = False) -> bytes:
        return b'{"setupComplete":{}}'


async def wire(resources: Any, model: str) -> tuple[str, dict[str, str], Socket, AsyncSession]:
    socket = Socket()
    seen: list[tuple[str, dict[str, str]]] = []

    @asynccontextmanager
    async def connect(uri: str, *, additional_headers: dict[str, str], **_options: Any):
        kept = {
            name: value
            for name, value in additional_headers.items()
            if name.lower() in KEPT_HEADERS
        }
        seen.append((uri, kept))
        yield socket

    with patch("google.genai.live.ws_connect", connect):
        async with resources.client.aio.live.connect(model=model, config=resources.config) as live:
            session = live
    for close in transcribe._live_resource_closers(resources):
        await close()
    return *seen[0], socket, session


async def transcribe_setups() -> list[dict[str, Any]]:
    codes = [*SUPPORTED_LANGUAGES, "auto", "", "zh-CN", "pt-PT", "en-GB", "xx", "KO"]
    cases: list[tuple[list[str], list[str]]] = [([code], []) for code in codes]
    cases += [
        (["ko", "ja", "en", "bg", "ko-KR"], ["푸리푸리", 'say "hi"\\', "VRChat"]),
        (list(SUPPORTED_LANGUAGES), []),
        ([], ["alone"]),
    ]
    rows = []
    for languages, vocabulary in cases:
        hints = gemini_transcribe_language_hints(languages, limit=32)
        resources = transcribe._prepare_gemini_resources_sync(KEY, hints, vocabulary)
        address, headers, socket, _ = await wire(resources, GEMINI_TRANSCRIBE_STT_MODEL)
        rows.append(
            {
                "languages": languages,
                "vocabulary": vocabulary,
                "address": address,
                "headers": headers,
                "setup": socket.sent[0],
            }
        )
    return rows


async def translate_setups() -> list[dict[str, Any]]:
    languages = [*SUPPORTED_LANGUAGES, "xx", "PT", "auto"]
    cases = [(source, "en", True) for source in languages]
    cases += [("ko", target, False) for target in languages]
    cases += [("zh-CN", "zh-TW", True), ("en-US", "en", False)]
    rows = []
    for source, target, echo in cases:
        resources = translate._prepare_live_translate_resources_sync(KEY, source, target, echo)
        address, headers, socket, _ = await wire(resources, translate.GEMINI_LIVE_TRANSLATE_MODEL)
        rows.append(
            {
                "source": source,
                "target": target,
                "echo": echo,
                "address": address,
                "headers": headers,
                "setup": socket.sent[0],
            }
        )
    return rows


async def sounds() -> dict[str, Any]:
    resources = transcribe._prepare_gemini_resources_sync(KEY, (), ())
    *_, socket, session = await wire(resources, GEMINI_TRANSCRIBE_STT_MODEL)
    socket.sent.clear()
    await session.send_realtime_input(
        audio={"data": b"\x01\x00\xff\x7f\x01\x80", "mime_type": "audio/pcm;rate=16000"}
    )
    await session.send_realtime_input(audio_stream_end=True)
    sound, end = socket.sent
    return {"samples": [1, 32767, -32767], "sound": sound, "end": end}


def graces() -> list[dict[str, Any]]:
    values = [None, "", "0s", "10s", "1.5s", "0.25s", "75s", "-3s", "nan s", "infs", "10", "xs"]
    return [
        {"time_left": value, "ms": round(translate._go_away_grace(value) * 1_000)}
        for value in values
    ]


def content(chance: random.Random) -> dict[str, Any]:
    texts = (
        "안녕하세요.",
        " 오늘",
        "",
        " ",
        ", and then",
        "...",
        "?! Really",
        "．5 left",
        "3.5",
        ".5",
        "。はい",
        "Hello there",
    )
    message: dict[str, Any] = {}
    if chance.random() < 0.5:
        final: dict[str, Any] = {"text": chance.choice(texts)}
        if chance.random() < 0.1:
            del final["text"]
        if chance.random() < 0.4:
            final["finished"] = chance.random() < 0.5
        if chance.random() < 0.4:
            final["languageCode"] = chance.choice(("ko-KR", "en"))
        message["inputTranscription"] = final
    if chance.random() < 0.6:
        message["interimInputTranscription"] = {"text": chance.choice(texts)}
    if chance.random() < 0.2:
        message["turnComplete"] = True
    return {"serverContent": message}


def transcripts() -> list[dict[str, Any]]:
    chance = random.Random(SEED)
    rows = []
    for number in range(40):
        channel = ("self", "peer")[number % 2]
        session = transcribe._GeminiTranscribeLiveSession(
            api_key=KEY,
            language_codes=[],
            custom_vocabulary=[],
            model="model",
            sample_rate_hz=16_000,
            connect_timeout_s=1.0,
            drain_timeout_s=1.0,
            projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch"),
        )
        session._stream = RecognitionStreamIdentity(channel, 1, 1, "epoch", ("gemini_transcribe",))
        units: list[Any] = []
        order: dict[Any, int] = {}

        def keep(unit: Any) -> bool:
            unit_number = order.setdefault(unit.identity.unit_id, len(order))
            native = unit.provenance.transcription
            units.append([unit_number, unit.text, unit.is_final, native.language_code])
            return True

        messages = [content(chance) for _ in range(12)]
        with patch.object(session._event_projection, "put_recognition", keep):
            for message in messages:
                session._handle_message(types.LiveServerMessage.model_validate(message))
        rows.append({"channel": channel, "messages": messages, "units": units})
    return rows


def failures() -> list[dict[str, Any]]:
    closes = [
        (1000, ""),
        (1001, ""),
        (1006, "Abnormal closure."),
        (1007, "API key not valid. Please pass a valid API key."),
        (1007, "Request contains an invalid argument."),
        (1008, "Method doesn't allow unregistered callers."),
        (1011, "Internal error encountered."),
        (1011, "You exceeded your current quota, please check your plan and billing details."),
        (1013, ""),
    ]
    rows = []
    for code, reason in closes:
        error = errors.APIError(code, reason, None)
        rows.append({"code": code, "reason": reason, **judged(error)})
    for status in (400, 401, 402, 403, 404, 408, 429, 500, 502, 503, 504):
        error = InvalidStatus(Response(status, "", Headers(), b""))
        assert provider_http_status(error) == status
        rows.append({"status": status, **judged(error)})
    return rows


def judged(error: Exception) -> dict[str, Any]:
    session = transcribe._GeminiTranscribeLiveSession(
        api_key=KEY,
        language_codes=[],
        custom_vocabulary=[],
        model="model",
        sample_rate_hz=16_000,
        connect_timeout_s=1.0,
        drain_timeout_s=1.0,
        projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch"),
    )
    session._retain_startup_cause(error)
    opening = session._failure_diagnostics
    del error.failure_diagnostics
    session._scoped_transport_failure("gemini_receive_failed", exception=error)
    running = session._failure_diagnostics
    assert opening is not None and running is not None
    return {
        "opening": [opening.code, opening.operation, opening.category, opening.status_code],
        "running": [running.code, running.operation, running.category, running.status_code],
    }


async def gather() -> dict[str, Any]:
    return {
        "transcribe": await transcribe_setups(),
        "translate": await translate_setups(),
        "sounds": await sounds(),
        "graces": graces(),
        "transcripts": transcripts(),
        "failures": failures(),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, value in asyncio.run(gather()).items():
        rows = value if isinstance(value, list) else [value]
        text = ",\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
        (OUTPUT / f"{name}.json").write_text(f"[\n{text}\n]\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
