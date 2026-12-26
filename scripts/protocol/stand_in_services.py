"""Recognition and translation services that answer only what a recording says.

Recognition hears. replay.py lays spoken sentences and pauses out as the sound of a microphone or
of the speakers, and knows when every word begins. The services find the sound they are sent in
it, sample by sample, and answer with the words that really arrived: a lost piece loses its words
and a piece sent twice repeats them.

Three dialects: a file for each segment over HTTP, the realtime dialect of a custom server, and
Soniox, which guesses while the speaker still talks and lets a lost connection be resumed.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import http.server
import io
import json
import threading
import time
import uuid
import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from email import message_from_bytes
from pathlib import Path
from typing import Any

import numpy as np
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

RATE = 16_000
SOUND = Path(__file__).resolve().parents[2] / "protocol/recordings/sound"
TRANSLATION_SECONDS = 0.5
LIMIT_SECONDS = 40.0
LOOK_AGAIN_SECONDS = 0.02
HISS = 8
ROUNDING = 2
PIECE = 64

type Condition = Mapping[str, Any]
type Met = Callable[[Condition], bool]


@dataclass(frozen=True)
class Word:
    text: str
    middle: int
    sentence: str
    first: bool
    last: bool


class Sound:
    """Sentences and pauses in seconds, over a faint hiss that makes every moment unlike the others."""

    def __init__(self, channel: str, parts: list[str | float]) -> None:
        self.channel = channel
        self.words: list[Word] = []
        known = json.loads((SOUND / "words.json").read_text(encoding="utf-8"))
        pieces, at = [], 0
        for part in parts:
            if isinstance(part, str):
                with wave.open(str(SOUND / f"{part}.wav")) as file:
                    piece = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
                self._place(part, known[part], at, len(piece))
            else:
                piece = np.zeros(round(part * RATE), dtype=np.int16)
            pieces.append(piece)
            at += len(piece)
        hiss = np.random.default_rng(list(channel.encode())).integers(-HISS, HISS + 1, at)
        self.samples = np.clip(np.concatenate(pieces) + hiss, -32768, 32767).astype(np.int16)

    def _place(self, sentence: str, words: list[list[Any]], at: int, length: int) -> None:
        begins = [at + begin * RATE // 1000 for _, begin in words] + [at + length]
        for number, (text, _) in enumerate(words):
            middle = (begins[number] + begins[number + 1]) // 2
            last = number + 1 == len(words)
            self.words.append(Word(text, middle, sentence, number == 0, last))

    def save(self, path: Path) -> None:
        with wave.open(str(path), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(RATE)
            file.writeframes(self.samples.tobytes())

    def find(self, piece: np.ndarray) -> int | None:
        places = np.arange(len(self.samples) - len(piece) + 1)
        for offset, sample in enumerate(piece):
            places = places[np.abs(self.samples[places + offset] - int(sample)) <= ROUNDING]
            if not len(places):
                return None
        return int(places[0])

    def continues(self, at: int, piece: np.ndarray) -> bool:
        there = self.samples[at : at + len(piece)].astype(np.int32)
        return len(there) == len(piece) and bool(np.all(np.abs(there - piece) <= ROUNDING))


@dataclass
class Run:
    sound: Sound
    begin: int
    end: int

    def words(self) -> list[Word]:
        return [word for word in self.sound.words if self.begin <= word.middle < self.end]


class Hearing:
    """The sound of one segment."""

    def __init__(self, sounds: list[Sound]) -> None:
        self._sounds = sounds
        self._runs: list[Run] = []
        self._rest = np.zeros(0, dtype=np.int32)

    def take(self, pcm: bytes) -> None:
        waiting = np.concatenate([self._rest, np.frombuffer(pcm, dtype="<i2").astype(np.int32)])
        whole = len(waiting) // PIECE * PIECE
        self._rest = waiting[whole:]
        for start in range(0, whole, PIECE):
            self._piece(waiting[start : start + PIECE])

    def _piece(self, piece: np.ndarray) -> None:
        last = self._runs[-1] if self._runs else None
        if last and last.sound.continues(last.end, piece):
            last.end += len(piece)
        elif np.any(np.abs(piece) > 1):
            for sound in self._sounds:
                if (at := sound.find(piece)) is not None:
                    self._runs.append(Run(sound, at, at + len(piece)))
                    return

    @property
    def channel(self) -> str | None:
        return self._runs[0].sound.channel if self._runs else None

    def words(self) -> list[Word]:
        return [word for run in self._runs for word in run.words()]

    def sentences(self) -> list[tuple[str, list[Word]]]:
        found: list[tuple[str, list[Word]]] = []
        for word in self.words():
            if not found or found[-1][0] != word.sentence or word.first:
                found.append((word.sentence, []))
            found[-1][1].append(word)
        return found

    def summary(self) -> dict[str, str]:
        return {sentence: extent(words) for sentence, words in self.sentences()}


def extent(words: list[Word]) -> str:
    return {
        (True, True): "whole",
        (True, False): "beginning",
        (False, True): "end",
        (False, False): "middle",
    }[words[0].first, words[-1].last]


@dataclass
class Services:
    """`heard` is either a list, answered one by one whatever the sound, or says for a sentence

    "text"     what is understood instead of its words
    "guesses"  what is understood after each word, the last one until the end
    "after"    when the final text is told: seconds, or a condition as in replay.py
    "drop"     the word at which the connection breaks, once
    "resumes"  false: the service never offers to go on with a broken connection
    """

    heard: list[str] | Mapping[str, Mapping[str, Any]]
    translations: Mapping[str, Any]
    sounds: list[Sound]
    met: Met
    opens_after: float = 0.0
    asked: list[str] = field(default_factory=list)
    hearings: list[Hearing] = field(default_factory=list)
    finished: int = 0
    _answered: int = 0
    _dropped: set[str] = field(default_factory=set)
    _streams: dict[str, SonioxStream] = field(default_factory=dict)

    async def __aenter__(self) -> Services:
        self._web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._web_handler())
        self.url = f"http://127.0.0.1:{self._web.server_port}/v1"
        threading.Thread(target=self._web.serve_forever, daemon=True).start()
        self._sockets = await serve(
            self._converse, "127.0.0.1", 0, process_request=self._open, max_size=None
        )
        port = self._sockets.sockets[0].getsockname()[1]
        self.recognition = f"ws://127.0.0.1:{port}/v1"
        self.soniox = f"ws://127.0.0.1:{port}/soniox"
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self._sockets.close()
        await asyncio.to_thread(self._web.shutdown)
        self._web.server_close()

    def hear(self) -> Hearing:
        hearing = Hearing(self.sounds)
        self.hearings.append(hearing)
        return hearing

    def summary(self) -> dict[str, list[dict[str, str]]]:
        heard: dict[str, list[dict[str, str]]] = {}
        for hearing in self.hearings:
            if hearing.words():
                segments = heard.setdefault(str(hearing.channel), [])
                if not segments or segments[-1] != hearing.summary():
                    segments.append(hearing.summary())
        return dict(sorted(heard.items()))

    def _directed(self, sentence: str) -> Mapping[str, Any]:
        return self.heard.get(sentence, {}) if isinstance(self.heard, Mapping) else {}

    def text(self, hearing: Hearing) -> str:
        if isinstance(self.heard, list):
            self._answered += 1
            return self.heard[self._answered - 1] if self._answered <= len(self.heard) else ""
        parts = [
            self._directed(sentence).get("text", " ".join(word.text for word in words))
            for sentence, words in hearing.sentences()
        ]
        return " ".join(part for part in parts if part)

    def guess(self, hearing: Hearing) -> str:
        parts = []
        for sentence, words in hearing.sentences():
            guesses = self._directed(sentence).get("guesses")
            spoken = " ".join(word.text for word in words)
            parts.append(guesses[min(len(words), len(guesses)) - 1] if guesses else spoken)
        return " ".join(part for part in parts if part)

    def after(self, hearing: Hearing) -> float | Condition:
        directed = [self._directed(sentence).get("after") for sentence, _ in hearing.sentences()]
        return next((after for after in directed if after is not None), 0.0)

    def drops(self, hearing: Hearing) -> bool:
        for sentence, words in hearing.sentences():
            word = self._directed(sentence).get("drop")
            if word in [word.text for word in words] and sentence not in self._dropped:
                self._dropped.add(sentence)
                return True
        return False

    def resumes(self) -> bool:
        directions = self.heard.values() if isinstance(self.heard, Mapping) else ()
        return all(directed.get("resumes", True) for directed in directions)

    def wait(self, after: float | Condition) -> None:
        if not isinstance(after, Mapping):
            time.sleep(after)
            return
        until = time.monotonic() + LIMIT_SECONDS
        while not self.met(after) and time.monotonic() < until:
            time.sleep(LOOK_AGAIN_SECONDS)

    def _web_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        services = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                pass

            def answer(self, status: int, value: object) -> None:
                body = json.dumps(value, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                with contextlib.suppress(ConnectionError):
                    self.end_headers()
                    self.wfile.write(body)

            def do_GET(self) -> None:
                self.answer(200, {"object": "list", "data": [{"id": "stand-in"}]})

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("content-length", 0)))
                if self.path.endswith("/transcriptions"):
                    hearing = services.hear()
                    hearing.take(uploaded(self.headers["content-type"], body))
                    services.wait(services.after(hearing))
                    text = services.text(hearing)
                    services.finished += 1
                    self.answer(200, {"text": text})
                    return
                request = json.loads(body)
                services.asked.append(request["messages"][-1]["content"])
                translation = services.translate(request)
                services.wait(translation["after"])
                if "error" in translation:
                    error = {"error": {"message": "stand-in failure"}}
                    self.answer(translation["error"], error)
                    return
                self.answer(200, completion(translation["text"]))

        return Handler

    def translate(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """A line translated into several languages is answered one language after another."""
        asked = request["messages"][-1]["content"]
        known = max(self.translations, key=asked.rfind, default="")
        answer = (self.translations[known] if known and known in asked else None) or {"error": 500}
        turn = 1
        if isinstance(answer, dict) and not answer.keys() & {"text", "error"}:
            wording = json.dumps(request["messages"], ensure_ascii=False)
            answer, turn = next(
                (text, turn)
                for turn, (language, text) in enumerate(answer.items(), 1)
                if language in wording
            )
        if isinstance(answer, str):
            answer = {"text": answer}
        return {"after": TRANSLATION_SECONDS * turn, **answer}

    async def _open(self, _socket: ServerConnection, _request: object) -> None:
        await asyncio.sleep(self.opens_after)

    async def _converse(self, socket: ServerConnection) -> None:
        with contextlib.suppress(ConnectionClosed):
            if not socket.request.path.startswith("/soniox"):
                await self._realtime(socket)
                return
            opening = json.loads(await socket.recv())
            if opening.get("type") == "reconnect":
                await self._streams[opening["reconnect_token"]].resume(socket, opening["last_seq"])
                return
            stream = SonioxStream(self)
            self._streams[stream.token] = stream
            await stream.begin(socket, opening)

    async def _realtime(self, socket: ServerConnection) -> None:
        hearing = None
        async for message in socket:
            order = json.loads(message)
            if order["type"] == "session.update":
                await send(socket, {"type": "session.updated", "session": order["session"]})
            elif order["type"] == "input_audio_buffer.append":
                hearing = hearing or self.hear()
                hearing.take(base64.b64decode(order["audio"]))
                if self.drops(hearing):
                    self.finished += 1
                    socket.transport.abort()
                    return
            elif order["type"] == "input_audio_buffer.commit":
                segment, hearing = hearing or self.hear(), None
                item = uuid.uuid4().hex
                await send(socket, {"type": "input_audio_buffer.committed", "item_id": item})
                spoken = "conversation.item.input_audio_transcription"
                if guess := self.guess(segment):
                    delta = {"type": f"{spoken}.delta", "item_id": item, "delta": guess}
                    await send(socket, delta)
                await asyncio.to_thread(self.wait, self.after(segment))
                said = {"item_id": item, "transcript": self.text(segment)}
                self.finished += 1
                await send(socket, {"type": f"{spoken}.completed", **said})


class SonioxStream:
    """One recognition that outlives its connections."""

    LOST_REQUESTS = 30

    def __init__(self, services: Services) -> None:
        self.token = uuid.uuid4().hex
        self._services = services
        self._hearing: Hearing | None = None
        self._told: list[dict[str, Any]] = []
        self._received: list[bytes | str] = []
        self._accepted = 0
        self._guessed = ""
        self._numbered = False

    async def begin(self, socket: ServerConnection, opening: Mapping[str, Any]) -> None:
        if opening.get("enable_reconnect") and self._services.resumes():
            self._numbered = True
            url = self._services.soniox
            offer = {"type": "reconnect", "reconnect_token": self.token, "reconnect_url": url}
            await send(socket, offer)
        await self._listen(socket)

    async def resume(self, socket: ServerConnection, seen: int) -> None:
        answer = {"type": "reconnected", "reconnect_token": self.token}
        await send(socket, {**answer, "last_request": self._accepted})
        for told in self._told[seen:]:
            await send(socket, told)
        await self._listen(socket)

    async def _listen(self, socket: ServerConnection) -> None:
        async for message in socket:
            order = json.loads(message) if isinstance(message, str) and message else None
            ping = order is not None and order["type"] == "ping"
            if not ping:
                self._received.append(message)
            if not await self._work_off(socket, self.LOST_REQUESTS if order is None else 0):
                self._received.clear()
                socket.transport.abort()
                return
            if ping:
                await send(socket, {"type": "pong", "id": order["id"]})

    async def _work_off(self, socket: ServerConnection, waiting: int) -> bool:
        while len(self._received) > waiting:
            message = self._received.pop(0)
            self._accepted += 1
            if isinstance(message, bytes):
                self._hearing = self._hearing or self._services.hear()
                self._hearing.take(message)
                if self._services.drops(self._hearing):
                    return False
                await self._guess(socket)
            elif message:
                await self._finish(socket)
            else:
                await self._tell(socket, {"tokens": [], "finished": True})
        return True

    async def _guess(self, socket: ServerConnection) -> None:
        guess = self._services.guess(self._hearing)
        if guess != self._guessed:
            self._guessed = guess
            tokens = [{"text": guess, "is_final": False}] if guess else []
            await self._tell(socket, {"tokens": tokens})

    async def _finish(self, socket: ServerConnection) -> None:
        hearing, self._hearing, self._guessed = self._hearing or self._services.hear(), None, ""
        await asyncio.to_thread(self._services.wait, self._services.after(hearing))
        tokens = [
            {"text": f" {word}" if number else word, "is_final": True}
            for number, word in enumerate(self._services.text(hearing).split())
        ]
        self._services.finished += 1
        await self._tell(socket, {"tokens": [*tokens, {"text": "<fin>", "is_final": True}]})

    async def _tell(self, socket: ServerConnection, answer: dict[str, Any]) -> None:
        number = {"seq": len(self._told) + 1} if self._numbered else {}
        self._told.append({**answer, **number})
        await send(socket, self._told[-1])


async def send(socket: ServerConnection, message: Mapping[str, Any]) -> None:
    await socket.send(json.dumps(message, ensure_ascii=False))


def uploaded(content_type: str, body: bytes) -> bytes:
    form = message_from_bytes(f"content-type: {content_type}\r\n\r\n".encode() + body)
    file = next(part for part in form.walk() if part.get_filename())
    with wave.open(io.BytesIO(file.get_payload(decode=True))) as sound:
        return sound.readframes(sound.getnframes())


def completion(text: str) -> dict[str, Any]:
    message = {"role": "assistant", "content": text}
    return {
        "id": "stand-in",
        "object": "chat.completion",
        "model": "stand-in",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
