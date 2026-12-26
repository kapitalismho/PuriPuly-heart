"""The app's own cutting, recognition and joining of sentences, used through its core.

``PuriPulyHeartCore recognize`` plays WAV files through the rules and services of Talk
(self) and Listen (peer) and prints one JSON object per line. ``Core`` keeps one such process,
with its recognition model loaded, and ``Run`` reads what it said about one file.
"""

from __future__ import annotations

import json
import queue
import re
import subprocess
import tempfile
import threading
import time
import unicodedata
import wave
from collections import deque
from contextlib import suppress
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
RATE = 16000
EXECUTABLE = ROOT / "src/puripuly_heart/core/target/release/PuriPulyHeartCore.exe"
SEAL_REASONS = {
    "silence": "silence",
    "pause": "delivery_pause",
    "deadline": "delivery_deadline",
    "interrupted": "source_discontinuity",
    "source_ended": "source_eof",
}
DECODED = re.compile(
    r"\[Recognition\] decoded channel=(?P<channel>\w+) utterance_id=(?P<segment>\d+) .*"
    r"result=(?P<result>\w+) .*decode_ms=(?P<decode_ms>\d+) queue_ms=(?P<queue_ms>\d+) "
    r"worker_ms=(?P<worker_ms>[\d.]+|none)"
)
SMART_TURN = "[Peer · SmartTurn] "
UNSPACED_SCRIPTS = (
    "CJK",
    "HIRAGANA",
    "KATAKANA",
    "THAI",
    "LAO",
    "KHMER",
    "MYANMAR",
)


class CoreError(RuntimeError):
    def __init__(self, failure):
        detail = failure.get("detail") or failure.get("fields", {}).get("detail")
        super().__init__(": ".join(filter(None, (failure["code"], detail))))
        self.failure = failure


class CoreTimeout(TimeoutError):
    pass


def kill_tree(process):
    """End an owned process with everything it started."""
    with suppress(psutil.NoSuchProcess):
        for child in psutil.Process(process.pid).children(recursive=True):
            with suppress(psutil.NoSuchProcess):
                child.kill()
    if process.poll() is None:
        process.kill()
    process.wait(timeout=5)


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(pcm)


class Core:
    def __init__(self, arguments, *, channels=("self",), executable=None):
        self.channels = tuple(channels)
        self.rules = {}
        self._directory = tempfile.TemporaryDirectory(prefix="puripuly-asr-benchmark-")
        command = [str(executable or EXECUTABLE), "recognize", "--log", *map(str, arguments)]
        for channel in self.channels:
            command += ["--channel", channel]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._lines = queue.Queue()
        self._stderr = deque(maxlen=40)
        self._readers = [
            threading.Thread(target=self._read, daemon=True),
            threading.Thread(target=self._drain, daemon=True),
        ]
        for reader in self._readers:
            reader.start()

    def _read(self):
        for line in self.process.stdout:
            self._lines.put({**json.loads(line), "received": time.perf_counter()})
        self._lines.put(None)

    def _drain(self):
        for line in self.process.stderr:
            self._stderr.append(line.decode("utf-8", "replace").rstrip())

    def _next(self, deadline):
        try:
            event = self._lines.get(timeout=max(0.0, deadline - time.perf_counter()))
        except queue.Empty:
            self.terminate()
            raise CoreTimeout("the core did not answer in time") from None
        if event is None:
            self.process.wait(timeout=5)
            detail = " | ".join(self._stderr)
            raise CoreError({"code": f"core_ended_{self.process.returncode}", "detail": detail})
        return event

    def ready(self, timeout):
        """What each channel recognizes with; the model is loaded when this returns."""
        deadline = time.perf_counter() + timeout
        found = {}
        while len(found) < len(self.channels):
            event = self._next(deadline)
            if event["event"] == "failed":
                raise CoreError(event["failure"])
            if event["event"] == "rules":
                keys = ("event", "channel", "at", "received")
                self.rules[event["channel"]] = {k: v for k, v in event.items() if k not in keys}
            if event["event"] == "ready":
                found[event["channel"]] = event
        return found

    def play(self, pcm, *, whole=False, real_time=False, timeout):
        """Play PCM16 mono 16 kHz audio; ``timeout`` counts beyond the audio's own length."""
        path = Path(self._directory.name) / "sound.wav"
        write_wav(path, pcm)
        asked = {"file": str(path), "whole": whole, "real_time": real_time}
        self.process.stdin.write(json.dumps(asked).encode() + b"\n")
        self.process.stdin.flush()
        deadline = time.perf_counter() + timeout + len(pcm) / 2 / RATE
        events = []
        while not events or events[-1]["event"] not in ("done", "failed"):
            events.append(self._next(deadline))
        return Run(events)

    @property
    def alive(self):
        return self.process.poll() is None

    def worker_pid(self):
        """The core's own speech worker, when it has one."""
        with suppress(psutil.Error):
            for child in psutil.Process(self.process.pid).children(recursive=True):
                if "ASRWorker" in child.name():
                    return child.pid
        return None

    def terminate(self):
        kill_tree(self.process)

    def close(self):
        with suppress(OSError):
            self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.terminate()
        for reader in self._readers:
            reader.join(timeout=2)
        self.process.stdout.close()
        self.process.stderr.close()
        self._directory.cleanup()


class Run:
    """One played file: segments, turns of the conversation and decodes, in seconds from its start."""

    def __init__(self, events):
        self.failure = events[-1].get("failure")
        start = next((event for event in events if event["event"] == "file"), events[0])
        self._origin = start["at"]
        self._lag = min(event["received"] - event["at"] for event in events)
        self.total_s = self._time(events[-1])
        self.segments = []
        self.units = []
        self.turns = {}
        self.decodes = []
        self.smart_turn = []
        self._open = {}
        for event in events:
            handler = getattr(self, f"_{event['event']}", None)
            if handler is not None:
                handler(event)

    def _time(self, event):
        return event["at"] - self._origin

    def find(self, channel, number):
        return next(
            s for s in reversed(self.segments) if (s["channel"], s["number"]) == (channel, number)
        )

    def _began(self, event):
        segment = {
            "channel": event["channel"],
            "number": event["segment"],
            "start_s": event["start"],
            "began_s": self._time(event),
            "onset": event["onset"],
            "end_s": None,
            "outcome": "open",
            "text": "",
            "decodes": [],
            "smart_turn": [],
        }
        self.segments.append(segment)
        self._open[event["channel"]] = segment

    def _ended(self, event):
        segment = self._open.pop(event["channel"])
        segment.update(
            end_s=event["end"],
            ended_s=self._time(event),
            seal_reason=SEAL_REASONS[event["reason"]],
            silence_ms=event["silence_ms"],
            unfinished=event["unfinished"],
        )

    def _resumed(self, event):
        segment = self._open.get(event["channel"])
        for decision in segment["smart_turn"][-1:] if segment else ():
            if decision["decision"] == "continue" and decision["speech_resumed_source_s"] is None:
                decision["speech_resumed_source_s"] = event["start"]

    def _closed(self, event):
        closed = {
            "outcome": event["outcome"],
            "text": event["text"],
            "language": event["language"],
            "failure": event["failure"],
            "joined": event["joined"],
            "closed_s": self._time(event),
            "received_s": event["received"] - self._lag - self._origin,
        }
        if "segment" in event:
            self.find(event["channel"], event["segment"]).update(closed)
        else:
            self.units.append({"channel": event["channel"], **closed})

    def _turn(self, event):
        self.turns[event["channel"], event["turn"]] = {
            "channel": event["channel"],
            "text": event["text"],
            "said_s": self._time(event),
        }

    def _log(self, event):
        text = event["text"]
        if found := DECODED.search(text):
            worker_ms = found["worker_ms"]
            decode = {
                "channel": found["channel"],
                "result": found["result"],
                "decode_ms": int(found["decode_ms"]),
                "queue_ms": int(found["queue_ms"]),
                "worker_ms": None if worker_ms == "none" else float(worker_ms),
            }
            self.decodes.append(decode)
            self.find(found["channel"], int(found["segment"]))["decodes"].append(decode)
        elif text.startswith(SMART_TURN) and "peer" in self._open:
            decision = smart_turn_decision(text.removeprefix(SMART_TURN))
            if decision is not None:
                segment = self._open["peer"]
                decision.update(
                    wall_s=self._time(event),
                    segment=segment["number"],
                    speech_resumed_source_s=None,
                )
                segment["smart_turn"].append(decision)
                self.smart_turn.append(decision)


def smart_turn_decision(message):
    if message == "Continue speaking.":
        return {"decision": "continue", "reason": "model"}
    if message == "Turn complete.":
        return {"decision": "complete", "reason": "model"}
    if message.startswith("Decision unavailable ("):
        return {
            "decision": "fallback",
            "reason": message.partition("(")[2].removesuffix(")."),
        }
    return None


def _unspaced(char):
    return unicodedata.name(char, "").startswith(UNSPACED_SCRIPTS)


def _needs_space(left, right):
    last, first = left[-1], right[0]
    if last in ".,!?;:":
        return first.isalnum() and not _unspaced(first)
    if last.isascii() and first.isascii():
        return last.isalnum() and first.isalnum()
    return (" " in left or " " in right) and last.isalnum() and first.isalnum()


def join_text(parts):
    """Join the texts of consecutive segments for scoring and reading."""
    joined = ""
    for part in map(str.strip, parts):
        if part:
            joined += f" {part}" if joined and _needs_space(joined, part) else part
    return joined
