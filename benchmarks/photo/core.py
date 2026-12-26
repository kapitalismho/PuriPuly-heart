"""The app's own photo prompts, services, parser and owner, used through its core.

``PuriPulyHeartCore translate-photo`` answers one JSON object per line. ``Core`` keeps one such
process for as long as a stage needs it.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from collections import deque
from contextlib import suppress
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXECUTABLE = ROOT / "src/puripuly_heart/core/target/release/PuriPulyHeartCore.exe"
EXECUTABLE_ENV = "PHOTO_CORE_EXECUTABLE"
ANSWERS_WITHIN = 360.0
ENDS_WITHIN = 15.0


class CoreError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def executable() -> Path:
    return Path(os.environ.get(EXECUTABLE_ENV) or EXECUTABLE)


class Core:
    def __init__(self, *, env: dict[str, str] | None = None) -> None:
        self._process = subprocess.Popen(
            [str(executable()), "translate-photo"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, **(env or {})},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._events: queue.Queue = queue.Queue()
        self._stderr: deque = deque(maxlen=40)
        self._readers = [
            threading.Thread(target=self._read, daemon=True),
            threading.Thread(target=self._drain, daemon=True),
        ]
        for reader in self._readers:
            reader.start()

    def __enter__(self) -> Core:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def _read(self) -> None:
        for line in self._process.stdout:
            self._events.put(json.loads(line))
        self._events.put(None)

    def _drain(self) -> None:
        for line in self._process.stderr:
            self._stderr.append(line.decode("utf-8", "replace").rstrip())

    def say(self, name: str, **values) -> None:
        line = json.dumps({"do": name, **values}, ensure_ascii=False).encode("utf-8")
        with suppress(OSError):
            self._process.stdin.write(line + b"\n")
            self._process.stdin.flush()

    def hear(self, within: float = ANSWERS_WITHIN) -> dict:
        deadline = time.monotonic() + within
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                self.terminate()
                raise CoreError("core_timeout")
            with suppress(queue.Empty):
                event = self._events.get(timeout=min(left, 0.2))
                break
        if event is None:
            self._process.wait(timeout=ENDS_WITHIN)
            detail = " | ".join(self._stderr)
            raise CoreError(f"core_ended_{self._process.returncode} {detail}".rstrip())
        if event["event"] == "refused":
            raise CoreError(event["reason"])
        return event

    def ask(self, name: str, **values) -> dict:
        self.say(name, **values)
        event = self.hear()
        if event["event"] == "failed":
            raise CoreError(event["code"])
        return event

    def terminate(self) -> None:
        self._process.kill()
        self._process.wait()

    def close(self) -> None:
        with suppress(OSError):
            self._process.stdin.close()
        try:
            self._process.wait(timeout=ENDS_WITHIN)
        except subprocess.TimeoutExpired:
            self.terminate()
        for reader in self._readers:
            reader.join(timeout=2)
        self._process.stdout.close()
        self._process.stderr.close()
