"""Write what the Python voice detection and SmartTurn do with speech to protocol/values/speech.

python scripts/protocol/export_speech.py            write every file
python scripts/protocol/export_speech.py --check    compare with the files already there

*.wav            synthetic speech (Windows SAPI), spoken once and then only read
scores.json      Silero scores for each file, block by block
segments.json    scripts of sound, gaps, mute and settings, and the segments cut from them
smart-turn.json  SmartTurn features (every 97th value) and scores
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
import sys
import tempfile
import wave
import zlib
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/speech"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

RATE = 16000
BLOCK = 512
LATENCY_S = 0.001
TURN_ANSWER_S = 0.02
SPOKEN = {
    "sentence-en": (
        "Microsoft Zira Desktop",
        "When I opened the window this morning the whole street was covered with snow and nobody "
        "had walked there yet so I went outside before breakfast just to hear how quiet it was.",
    ),
    "talk-ko": (
        "Microsoft Heami Desktop",
        "안녕하세요. 오늘은 날씨가 정말 좋네요, 그래서 산책을 나가려고 해요.",
    ),
    "short-en": ("Microsoft David Desktop", "Sounds good."),
}
NOISY = ("noisy-ko", "talk-ko", 3.0, 0.02)


def speak(voice: str, text: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as folder:
        said, spoken = Path(folder, "said.txt"), Path(folder, "spoken.wav")
        said.write_text(text, encoding="utf-8")
        script = (
            "Add-Type -AssemblyName System.Speech;"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            f"$s.SelectVoice('{voice}');"
            "$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,"
            "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,"
            "[System.Speech.AudioFormat.AudioChannel]::Mono);"
            f"$s.SetOutputToWaveFile('{spoken}', $f);"
            f"$s.Speak([IO.File]::ReadAllText('{said}', [Text.Encoding]::UTF8));$s.Dispose()"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)
        return read(spoken)


def read(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as file:
        return np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")


def record(name: str, samples: np.ndarray) -> None:
    with wave.open(str(VALUES / f"{name}.wav"), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(samples.astype("<i2").tobytes())


def clips() -> dict[str, np.ndarray]:
    for name, (voice, text) in SPOKEN.items():
        if not (VALUES / f"{name}.wav").exists():
            record(name, speak(voice, text))
    noisy, clean, seconds, loudness = NOISY
    if not (VALUES / f"{noisy}.wav").exists():
        sound = read(VALUES / f"{clean}.wav")[: int(seconds * RATE)] / 32768.0
        noise = np.random.default_rng(719).normal(0.0, loudness, sound.size)
        record(noisy, np.rint(np.clip(sound * 0.4 + noise, -1.0, 1.0) * 32767.0))
    return {
        name: read(VALUES / f"{name}.wav").astype(np.float32) / 32768.0 for name in (*SPOKEN, noisy)
    }


def silero() -> Any:
    from puripuly_heart.core.vad.bundled import bundled_silero_vad_onnx_path
    from puripuly_heart.core.vad.silero import SileroVadOnnx

    return SileroVadOnnx(bundled_silero_vad_onnx_path())


def scores(sounds: dict[str, np.ndarray]) -> dict[str, list[float]]:
    engine = silero()
    result = {}
    for name, sound in sounds.items():
        engine.reset()
        result[name] = [
            round(engine.speech_probability(sound[at : at + BLOCK], sample_rate_hz=RATE), 6)
            for at in range(0, sound.size - BLOCK + 1, BLOCK)
        ]
    return result


def smart_turn_values(sounds: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    from puripuly_heart.core.audio.smart_turn import (
        SmartTurnOnnxInference,
        bundled_smart_turn_onnx_path,
        prepare_smart_turn_audio,
    )
    from puripuly_heart.core.audio.smart_turn_features import compute_whisper_log_mel_features

    model = SmartTurnOnnxInference(bundled_smart_turn_onnx_path())
    result = []
    for name, sound in sounds.items():
        for end in (0.8, 1.6, 2.4, 4.0, 9.0):
            end = min(int(end * RATE), sound.size)
            if result and (name, end) == (result[-1]["sound"], result[-1]["samples"]):
                continue
            heard = prepare_smart_turn_audio(sound[:end], sample_rate_hz=RATE)
            features = compute_whisper_log_mel_features(heard).reshape(-1)
            result.append(
                {
                    "sound": name,
                    "samples": end,
                    "features": [round(float(value), 5) for value in features[::97]],
                    "score": round(model._predict_blocking(sound[:end]), 6),
                }
            )
    return result


class JumpingSelector:
    def __init__(self, selector: Any) -> None:
        self.selector = selector
        self.now = 0.0

    def select(self, timeout: float | None = None) -> Any:
        if timeout is None or timeout <= 0:
            return self.selector.select(timeout)
        self.now += timeout
        return self.selector.select(0)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.selector, name)


class JumpingLoop(asyncio.SelectorEventLoop):
    """Time passes only while everything waits, and then at once."""

    def __init__(self) -> None:
        super().__init__()
        self._selector = JumpingSelector(self._selector)

    def time(self) -> float:
        return self._selector.now


OWN = {"onset": 0.3, "hangover_ms": 400, "pre_roll_ms": 500}
PEER = {"onset": 0.4, "hangover_ms": 500, "pre_roll_ms": 500, "cloud": False, "smart_turn": True}


def play(sound: str, start: float = 0.0, end: float | None = None) -> dict[str, Any]:
    return {
        "play": sound,
        "from": int(start * RATE),
        "to": None if end is None else int(end * RATE),
    }


def quiet(milliseconds: int) -> dict[str, Any]:
    return {"quiet": milliseconds * RATE // 1000}


def scenarios() -> list[dict[str, Any]]:
    long, talk, short, noisy = "sentence-en", "talk-ko", "short-en", "noisy-ko"
    conversation = [
        quiet(300), play(short), quiet(700), play(talk), quiet(250), play(short), quiet(1200),
        play(long), quiet(1000),
    ]  # fmt: skip
    resumed = [play(long, 0.0, 2.2), quiet(620), play(long, 2.2, 4.0), quiet(1500)]
    steady = [quiet(200), play(long), play(long), play(long), quiet(1500)]
    result: list[dict[str, Any]] = []

    def add(name: str, peer: bool, script: list[dict[str, Any]], **settings: Any) -> None:
        known = {key: settings.pop(key) for key in ("judge", "shared", "mute") if key in settings}
        result.append(
            {
                "name": name,
                "peer": peer,
                "settings": {**(PEER if peer else OWN), **settings},
                **known,
                "script": script,
            }
        )

    add("conversation", False, conversation)
    add("conversation with a long hangover", False, conversation, hangover_ms=1100)
    add("conversation with a high threshold", False, conversation, onset=0.7, pre_roll_ms=200)
    add("no hangover", False, conversation, hangover_ms=0)
    add("shared segments end at a short pause", False, [*steady, *resumed], shared=True)
    add("noise", False, [play(noisy), play(noisy), quiet(900)])
    add("ends while speaking", False, [quiet(100), play(long, 0.0, 2.013)])
    add("ends in silence", False, [play(short), quiet(777)])
    add("source fails while speaking", False, [play(long, 0.0, 2.0), {"fail": True}])
    lost = [
        play(long, 0.0, 1.71), {"lost": 4000}, play(long, 2.0, 3.0), quiet(200),
        {"handed_over": True}, quiet(600), play(short), {"lost": None}, play(talk), quiet(900),
    ]  # fmt: skip
    add("lost sound", False, lost)
    mute = [
        play(short), quiet(500), play(long, 0.0, 1.5), {"mute": "muted"}, play(long, 1.5, 3.5),
        {"mute": "open"}, play(talk), quiet(300), {"mute": "muted"}, quiet(900), play(short),
        {"lost": 1600}, play(short), {"mute": "open"}, play(short), quiet(800),
    ]  # fmt: skip
    add("muted", False, mute, mute="open")
    add("muted for a moment", False,
        [play(long, 0.0, 1.5), {"mute": "muted"}, play(long, 1.5, 1.65), {"mute": "open"},
         play(long, 1.65, 3.5), quiet(700)], mute="open")  # fmt: skip
    add("mute not known", False, [play(talk), play(talk), quiet(600)], mute="unknown")
    changes = [
        play(long, 0.0, 2.0), {"change": {"onset": 0.8, "hangover_ms": 160, "pre_roll_ms": 96}},
        play(long, 2.0, 3.5), quiet(900), play(talk),
        {"change": {"onset": 0.3, "hangover_ms": 800, "pre_roll_ms": 700}}, play(talk),
        quiet(1000),
    ]  # fmt: skip
    add("settings change", False, changes)

    for cloud in (False, True):
        kind = "cloud" if cloud else "local"
        add(f"peer conversation, {kind}", True, conversation, cloud=cloud)
        add(f"peer speaks without a pause, {kind}", True, steady, cloud=cloud)
        add(f"peer goes on after a pause, {kind}", True, resumed, cloud=cloud)
    add("peer goes on, no SmartTurn", True, resumed, smart_turn=False)
    add("peer goes on, SmartTurn missing", True, resumed, judge="missing")
    add("peer, SmartTurn too slow", True, resumed, judge="slow")
    add("peer, long hangover, no SmartTurn", True, conversation, smart_turn=False, hangover_ms=900)
    add("peer, noise", True, [play(noisy), play(noisy), quiet(900)])
    add("peer, lost sound", True, lost)
    add("peer, source fails", True, [play(long, 0.0, 2.0), {"fail": True}])
    add("peer, ends while speaking", True, [quiet(100), play(long, 0.0, 2.013)])
    stopped = [
        play(long, 0.0, 2.0), {"stall": 8985}, play(long, 2.0, 5.0), quiet(224), {"stall": 5000},
        play(short), {"stall": 700}, quiet(600), play(talk), {"stall": 3000}, play(short),
        quiet(900),
    ]  # fmt: skip
    add("peer, sound stops arriving, local", True, stopped)
    add("peer, sound stops arriving, cloud", True, stopped, cloud=True)
    add("peer, SmartTurn hears across a forced cut", True,
        [play(long, 0.0, 6.2), play(short, 0.1, 0.9), quiet(1200)])  # fmt: skip
    add("peer, settings change", True,
        [*steady[:2], {"change": {"cloud": True, "onset": 0.6}}, play(long), play(long),
         quiet(700), {"change": {"cloud": False, "smart_turn": False, "hangover_ms": 300}},
         play(talk), *resumed])  # fmt: skip
    return result


def crc(parts: list[np.ndarray]) -> int:
    joined = np.concatenate(parts) if parts else np.empty(0, np.float32)
    return zlib.crc32(np.rint(joined * 32768.0).astype("<i2").tobytes())


async def segment(
    scenario: dict[str, Any], sounds: dict[str, np.ndarray], engine: Any, judge: Any
) -> dict[str, Any]:
    from puripuly_heart.config.resolved import vad_exit_threshold
    from puripuly_heart.core.audio.format import (
        AudioCaptureDiscontinuity,
        AudioCaptureSpan,
        AudioFrameF32,
    )
    from puripuly_heart.core.audio.gate import VrcMicAudioGate
    from puripuly_heart.core.audio.ownership import (
        AudioSegmentSettingsSnapshot,
        PeerAudioSegmentLedger,
    )
    from puripuly_heart.core.audio.smart_turn import SmartTurnInferenceOwner
    from puripuly_heart.core.osc.receiver_contract import VrcMicState
    from puripuly_heart.core.runtime.audio_vad_loop import run_audio_vad_loop
    from puripuly_heart.core.vad.gating import (
        SpeechChunk,
        SpeechEnd,
        SpeechStart,
        VadGating,
        create_peer_vad_gating,
    )

    clock = asyncio.get_running_loop().time
    origin = clock()
    scored: list[float] = []

    class Scored:
        reset = engine.reset

        def speech_probability(self, samples: np.ndarray, *, sample_rate_hz: int) -> float:
            scored.append(engine.speech_probability(samples, sample_rate_hz=sample_rate_hz))
            return scored[-1]

    settings = dict(scenario["settings"])
    peer = scenario["peer"]
    engine.reset()

    def peer_settings() -> AudioSegmentSettingsSnapshot:
        return AudioSegmentSettingsSnapshot(
            provider_id="soniox" if settings["cloud"] else "local_cpu_auto",
            provider_signature=(),
            runtime_signature=(),
            source_mode="manual",
            source_language="en",
            expected_languages=("en",),
            target_sample_rate_hz=RATE,
            vad_speech_threshold=settings["onset"],
            vad_hangover_ms=settings["hangover_ms"],
            vad_pre_roll_ms=settings["pre_roll_ms"],
            delivery_profile_effective="on" if settings["smart_turn"] else "off",
            delivery_threshold=0.75 if settings["smart_turn"] else None,
        )

    ledger = owner = None
    if peer:
        vad = create_peer_vad_gating(
            Scored(),
            sample_rate_hz=RATE,
            ring_buffer_ms=settings["pre_roll_ms"],
            speech_threshold=settings["onset"],
            hangover_ms=settings["hangover_ms"],
        )
        ledger = PeerAudioSegmentLedger(activation_generation=1, settings=peer_settings())
        owner = SmartTurnInferenceOwner(clock=clock)
        owner._prepare_attempted = True
        if scenario.get("judge") != "missing":
            answer_s = 0.4 if scenario.get("judge") == "slow" else TURN_ANSWER_S

            class Judge:
                async def predict(self, audio: np.ndarray, *, sample_rate_hz: int) -> float:
                    score = judge._predict_blocking(audio)
                    await asyncio.sleep(answer_s)
                    return score

            owner._inference = Judge()
            owner._availability = "ready"
    else:
        vad = VadGating(
            Scored(),
            sample_rate_hz=RATE,
            ring_buffer_ms=settings["pre_roll_ms"],
            speech_threshold=settings["onset"],
            continuation_threshold=vad_exit_threshold(settings["onset"]),
            hangover_ms=settings["hangover_ms"],
        )
        if scenario.get("shared"):
            vad.sharing_segments = lambda: True

    muted = {"muted": True, "open": False, "unknown": None}
    gate = None
    if "mute" in scenario:
        gate = VrcMicAudioGate(
            VrcMicState(muted=muted[scenario["mute"]]), receiver_active=True, monotonic=clock
        )
        gate.reset()

    class Source:
        terminal_reason: str | None = None

        async def frames(self) -> Any:
            position = 0
            heard = 0.0
            gap: AudioCaptureDiscontinuity | None = None
            number = 0

            async def frame(samples: np.ndarray) -> AudioFrameF32:
                nonlocal position, heard, gap, number
                start, heard = heard, heard + samples.size / RATE
                await asyncio.sleep(max(0.0, origin + heard + LATENCY_S - clock()))
                span = AudioCaptureSpan(
                    capture_epoch=0,
                    callback_sequence=number,
                    source_sample_rate_hz=RATE,
                    source_start_sample=position,
                    source_end_sample=position + samples.size,
                    source_start_monotonic_s=origin + start,
                    source_end_monotonic_s=origin + heard + 1e-7,
                    discontinuity_before=gap,
                )
                gap = None
                number += 1
                position += samples.size
                return AudioFrameF32(samples, RATE, capture=span)

            waiting = np.empty(0, np.float32)
            for step in [*scenario["script"], {}]:
                if "play" in step or "quiet" in step:
                    sound = (
                        sounds[step["play"]][step["from"] : step["to"]]
                        if "play" in step
                        else np.zeros(step["quiet"], np.float32)
                    )
                    waiting = np.concatenate((waiting, sound))
                    continue
                for at in range(0, waiting.size, BLOCK):
                    yield await frame(waiting[at : at + BLOCK])
                waiting = waiting[:0]
                if "lost" in step:
                    lost = step["lost"]
                    gap = AudioCaptureDiscontinuity(
                        "unknown_loss" if lost is None else "known_loss", clock(), lost
                    )
                    position += lost or 0
                    heard += (lost or 0) / RATE
                elif "handed_over" in step:
                    gap = AudioCaptureDiscontinuity("unknown_loss", clock(), command_pause=True)
                elif "stall" in step:
                    heard += step["stall"] / 1000
                elif "fail" in step:
                    self.terminal_reason = "device_lost"
                elif "mute" in step:
                    assert gate is not None
                    gate.state.muted = muted[step["mute"]]
                    if step["mute"] == "unknown":
                        gate.reset()
                elif "change" in step:
                    settings.update(step["change"])
                    vad.reconfigure_next_segment(
                        speech_threshold=settings["onset"],
                        continuation_threshold=vad_exit_threshold(settings["onset"]),
                        hangover_ms=settings["hangover_ms"],
                        ring_buffer_ms=settings["pre_roll_ms"],
                    )
                    if ledger is not None:
                        ledger.rebind(activation_generation=1, settings=peer_settings())

    segments: list[dict[str, Any]] = []
    sound: list[np.ndarray] = []
    breaks: list[str] = []
    stream: list[np.ndarray] = []

    class Sink:
        async def handle_vad_event(self, event: Any, incomplete: bool = False) -> None:
            if isinstance(event, SpeechStart):
                sound[:] = [event.pre_roll, event.chunk]
                before = event.pre_roll_capture
                segments.append(
                    {
                        "onset": event.genuine_onset,
                        "lead_at": before[0].source_start_sample if before else None,
                        "lead": int(event.pre_roll.size),
                        "from": event.chunk_capture[0].source_start_sample,
                    }
                )
            elif isinstance(event, SpeechChunk):
                real = sum(span.normalized_sample_count for span in event.chunk_capture)
                sound.append(event.chunk[:real])
            elif isinstance(event, SpeechEnd):
                segments[-1] |= {
                    "samples": sum(part.size for part in sound),
                    "crc": crc(sound),
                    "boundary": event.reason,
                    "silence_ms": event.trailing_silence_ms,
                    "unfinished": incomplete,
                    "at_ms": round((clock() - origin) * 1000),
                }

        async def handle_owned_vad_event(self, owned: Any) -> None:
            await self.handle_vad_event(owned.event, owned.segment.smart_turn_incomplete)

        async def handle_stream_input(self, event: Any) -> None:
            if event.boundary_reason is not None:
                breaks.append(event.boundary_reason)
            else:
                stream.append(event.chunk[event.chunk != 0])

    await run_audio_vad_loop(
        source=Source(),
        vad=vad,
        sink=Sink(),
        target_sample_rate_hz=RATE,
        audio_gate=gate,
        channel_label="peer" if peer else "self",
        segment_ledger=ledger,
        monotonic_clock=clock,
        smart_turn_owner=owner,
    )
    return {
        "segments": segments,
        "breaks": breaks,
        "scores": None if "mute" in scenario else round(sum(scored), 4),
        "heard_samples": sum(part.size for part in stream),
        "heard_crc": crc(stream),
    }


def values() -> dict[str, Any]:
    from puripuly_heart.core.audio.smart_turn import (
        SmartTurnOnnxInference,
        bundled_smart_turn_onnx_path,
    )

    sounds = clips()
    engine = silero()
    judge = SmartTurnOnnxInference(bundled_smart_turn_onnx_path())
    cases = scenarios()
    for case in cases:
        loop = JumpingLoop()
        try:
            case |= loop.run_until_complete(segment(case, sounds, engine, judge))
        finally:
            with suppress(RuntimeError):
                loop.close()
    return {
        "scores.json": scores(sounds),
        "segments.json": cases,
        "smart-turn.json": smart_turn_values(sounds),
    }


def dump(name: str, value: Any) -> str:
    if name == "segments.json":
        return json.dumps(value, ensure_ascii=False, indent=1) + "\n"
    items = value.items() if isinstance(value, dict) else enumerate(value)
    rows = [
        (f"{json.dumps(key)}: " if isinstance(value, dict) else "") + json.dumps(item)
        for key, item in items
    ]
    opening, closing = "{}" if isinstance(value, dict) else "[]"
    return f"{opening}\n" + ",\n".join(rows) + f"\n{closing}\n"


def close(left: Any, right: Any) -> bool:
    if isinstance(left, float) or isinstance(right, float):
        return math.isclose(left, right, abs_tol=2e-4)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(close(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(close, left, right))
    return left == right


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    VALUES.mkdir(parents=True, exist_ok=True)
    stale = []
    for name, value in values().items():
        path = VALUES / name
        if not check:
            path.write_text(dump(name, value), encoding="utf-8", newline="\n")
        elif not path.exists() or not close(json.loads(path.read_text("utf-8")), value):
            stale.append(name)
    if stale:
        print("differs from Python:", ", ".join(stale))
    return bool(stale)


if __name__ == "__main__":
    raise SystemExit(main())
