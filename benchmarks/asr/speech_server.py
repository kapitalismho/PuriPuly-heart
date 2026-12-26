"""Offers a benchmark recognizer to the app's core as a custom recognition server.

Offline workers answer one uploaded WAV file per segment. A streaming worker is fed through the
realtime dialect while the speaker still talks and finishes when the segment is committed.
"""

from __future__ import annotations

import base64
import http.server
import io
import json
import threading
import time
import uuid
import wave
from contextlib import suppress
from dataclasses import dataclass
from email import message_from_bytes

import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve


@dataclass(frozen=True, slots=True)
class WorkerResult:
    text: str
    decode_seconds: float
    token_count: int | None = None
    detected_language: str | None = None
    stream: dict | None = None


def samples(pcm):
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def uploaded(content_type, body):
    form = message_from_bytes(b"content-type: " + content_type.encode() + b"\r\n\r\n" + body)
    file = next(
        part
        for part in form.get_payload()
        if part.get_param("name", header="content-disposition") == "file"
    )
    with wave.open(io.BytesIO(file.get_payload(decode=True))) as stream:
        return stream.readframes(stream.getnframes())


class SpeechServer:
    """``records`` holds what the worker did for each segment, in the order they arrived."""

    def __init__(self, worker, *, streaming):
        self.worker = worker
        self.records = []
        self._generation = worker.activation_generation
        self._streams = 0
        if streaming:
            self._server = serve(self._converse, "127.0.0.1", 0, max_size=None)
            port = self._server.socket.getsockname()[1]
            self.url = f"ws://127.0.0.1:{port}/v1"
        else:
            self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
            self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()
        if hasattr(self._server, "server_close"):
            self._server.server_close()

    def _recognize(self, record, operation):
        """Run one final decode and keep its times; None when the worker failed."""
        record["started_s"] = time.perf_counter()
        try:
            record["result"] = operation()
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
            record["timeout"] = isinstance(error, TimeoutError)
            return None
        finally:
            record["finished_s"] = time.perf_counter()
            record["activation_generation"] = self.worker.activation_generation
            if self._generation != self.worker.activation_generation:
                self._generation = self.worker.activation_generation
                record["reload_validated_runtime"] = self.worker.validated_runtime
        return record["result"].text.strip()

    def _handler(self):
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("content-length", 0)))
                pcm = uploaded(self.headers["content-type"], body)
                record = {"arrived_s": time.perf_counter()}
                server.records.append(record)
                text = server._recognize(record, lambda: server.worker.recognize(samples(pcm)))
                answer = {"error": {"message": "worker failed"}} if text is None else {"text": text}
                data = json.dumps(answer, ensure_ascii=False).encode()
                with suppress(ConnectionError):
                    self.send_response(500 if text is None else 200)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

        return Handler

    def _converse(self, socket):
        stream = None
        with suppress(ConnectionClosed):
            for message in socket:
                order = json.loads(message)
                if order["type"] == "session.update":
                    updated = {"type": "session.updated", "session": order["session"]}
                    socket.send(json.dumps(updated))
                elif order["type"] == "input_audio_buffer.append":
                    stream = stream or self._begin()
                    self._push(stream, samples(base64.b64decode(order["audio"])))
                elif order["type"] == "input_audio_buffer.commit":
                    segment, stream = stream or self._begin(), None
                    self._finish(socket, segment)

    def _begin(self):
        self._streams += 1
        return {
            "key": self._streams,
            "record": {"push_steps": 0, "push_step_ms": 0.0, "pushed_samples": 0},
        }

    def _push(self, stream, sound):
        record = stream["record"]
        record["pushed_samples"] += int(sound.size)
        message = self.worker.stream_push(stream["key"], sound)
        record["push_steps"] += message["steps"]
        record["push_step_ms"] += message["step_ms"]
        record["last_push_done_s"] = time.perf_counter()

    def _finish(self, socket, stream):
        pushed = stream["record"]
        record = {"arrived_s": time.perf_counter()}
        self.records.append(record)
        pushed["sealed_s"] = record["arrived_s"]
        item = uuid.uuid4().hex
        socket.send(json.dumps({"type": "input_audio_buffer.committed", "item_id": item}))

        def finish():
            pushed["finish_started_s"] = time.perf_counter()
            message = self.worker.stream_finish(stream["key"], np.empty(0, dtype=np.float32))
            pushed.update(
                finish_steps=message["steps"],
                finish_step_ms=message["step_ms"],
                flush_ms=message["flush_ms"],
                finish_recognize_ms=message["recognize_ms"],
                text=message["text"],
            )
            return WorkerResult(
                text=message["text"],
                decode_seconds=message["recognize_ms"] / 1000,
                stream=pushed,
            )

        text = self._recognize(record, finish)
        spoken = "conversation.item.input_audio_transcription"
        answer = (
            {"type": f"{spoken}.failed", "item_id": item, "error": {"message": "worker failed"}}
            if text is None
            else {"type": f"{spoken}.completed", "item_id": item, "transcript": text}
        )
        socket.send(json.dumps(answer, ensure_ascii=False))
