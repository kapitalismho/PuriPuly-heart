from __future__ import annotations

import json
import os
from collections.abc import Iterator
from queue import Empty, Full, Queue
from threading import Thread

_MAX_LINE = 1024


class JsonLines:
    def __init__(self) -> None:
        self.partial = bytearray()

    def feed(self, data: bytes) -> Iterator[dict[str, object] | None]:
        start = 0
        while start < len(data):
            end = data.find(b"\n", start)
            size = (end if end >= 0 else len(data)) - start
            if len(self.partial) + size > _MAX_LINE:
                raise ValueError("oversized JSONL frame")
            if end < 0:
                self.partial.extend(data[start:])
                break
            if self.partial:
                self.partial.extend(data[start:end])
                message = _decode(self.partial)
                self.partial.clear()
            else:
                message = _decode(data[start:end])
            yield message
            start = end + 1


def _decode(data: bytes | bytearray) -> dict[str, object] | None:
    try:
        value = json.loads(data)
    except ValueError, RecursionError:
        return None
    return value if isinstance(value, dict) else None


def encode(message: dict[str, object]) -> bytes:
    return (json.dumps(message, separators=(",", ":")) + "\n").encode("ascii")


class DiagnosticStdio:
    def __init__(self, stdin: int | None, stdout: int) -> None:
        self.stop_reason = "eof" if stdin is None else None
        self.output_failure: str | None = None
        self._input: Queue[dict[str, object] | None] = Queue(maxsize=32)
        self._output: Queue[bytes | None] = Queue(maxsize=128)
        self._writer = Thread(target=self._write, args=(stdout,), daemon=True)
        self._writer.start()
        if stdin is not None:
            Thread(target=self._read, args=(stdin,), daemon=True).start()

    def _read(self, fd: int) -> None:
        lines = JsonLines()
        try:
            while chunk := os.read(fd, 4096):
                for row in lines.feed(chunk):
                    if row == {"op": "stop"}:
                        self.stop_reason = "stop"
                        return
                    self._input.put_nowait(row)
        except OSError:
            self.stop_reason = "input_failed"
        except Full:
            self.stop_reason = "input_overflow"
        except ValueError:
            self.stop_reason = "input_too_large"
        else:
            self.stop_reason = "eof"

    def _write(self, fd: int) -> None:
        try:
            while (frame := self._output.get()) is not None:
                remaining = memoryview(frame)
                while remaining:
                    remaining = remaining[os.write(fd, remaining) :]
        except OSError:
            self.output_failure = "output_failed"

    def poll(self) -> dict[str, object] | None:
        try:
            row = self._input.get_nowait()
        except Empty:
            return None
        return row if row is not None else {}

    def emit(self, message: dict[str, object]) -> None:
        try:
            self._output.put_nowait(encode(message))
        except Full:
            self.output_failure = "output_backpressure"

    def finish(self) -> None:
        try:
            self._output.put_nowait(None)
        except Full:
            pass
        self._writer.join(timeout=0.5)
