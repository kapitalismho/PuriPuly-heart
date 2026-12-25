"""Write what the Python core decides for speech recognition on this PC to protocol/values/local/.

python scripts/protocol/export_local.py            write the file
python scripts/protocol/export_local.py --check    compare with the file already there
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch
from uuid import UUID

from puripuly_heart.app.services.local_asr.local_asr_selection import (
    resolve_local_asr_selection,
)
from puripuly_heart.app.wiring.wiring_stt_factory import build_local_asr_session_options
from puripuly_heart.core import gpu_devices
from puripuly_heart.core.audio.ownership import SegmentContinuation
from puripuly_heart.core.orchestrator.self_translation_channel import (
    SelfTranslationChannelOwner,
    _AcousticContinuation,
)
from puripuly_heart.core.runtime.gpu_asr import _cuda_target, physical_gpu_id
from puripuly_heart.core.stt.local_qwen_hallucination import is_known_local_qwen_hallucination
from puripuly_heart.core.vad.gating import SpeechChunk
from puripuly_heart.providers.stt.local_continuation import LocalContinuationAudio
from puripuly_heart.providers.stt.local_gpu import LocalGpuSTTBackend
from puripuly_heart.providers.stt.local_kanaria import _kana_reading

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "protocol" / "values" / "local" / "decisions.json"

PROVIDERS = (
    "local_cpu_auto",
    "local_fun_asr_nano",
    "local_kanaria_ja",
    "local_cohere_nano",
    "local_gigaam",
    "local_qwen_gpu",
    "local_cohere_gpu",
)
LANGUAGES = (
    "en",
    "en-US",
    "ja",
    "JA",
    "ko",
    "zh",
    "zh-CN",
    "zh_TW",
    " zh-TW ",
    "ru",
    "vi",
    "th",
    "pt-BR",
    "",
)
WORDS = (
    "カナリア",
    "ｶﾅﾘｱ",
    "ヴァーチャル",
    "ヷヸヹヺ",
    "ヽヾ",
    "ゝゞ",
    "ひらがなー",
    "がぎぐ",
    "か\u3099",
    "ゟ",
    "・",
    "漢字",
    "ABC",
    "カナa",
    "ヶヵ",
    " ア",
    "",
)
NVIDIA = "NVIDIA GeForce RTX 4070"
CARDS = (
    NVIDIA,
    "NVIDIA GeForce RTX 2060",
    "NVIDIA GeForce RTX 2050 Laptop GPU",
    "nvidia geforce rtx 3080 ti laptop gpu",
    "NVIDIA GeForce RTX 4070 Ti SUPER",
    "NVIDIA GeForce RTX 4080 SUPER",
    "NVIDIA GeForce RTX 4080 SUPER Ti",
    "NVIDIA GeForce RTX 5090",
    "NVIDIA GeForce RTX 6090",
    "NVIDIA GeForce RTX 4040",
    "NVIDIA GeForce RTX 40700",
    "NVIDIA GeForce GTX 1080",
    "NVIDIA RTX A4000",
    "AMD Radeon RX 7900 XTX",
    " NVIDIA GeForce RTX 4070",
)
DRIVERS = (
    None,
    "32.0.15.7657",
    "32.0.15.7656",
    "31.0.15.9999",
    "31.0.14.9999",
    "32.0.16.1",
    "32.0.25.7657",
    "32.0.15.76570",
    "32.0.15",
    "32.0.15.x",
    "a.0.15.7657",
)


def models() -> list[dict[str, object]]:
    rows = []
    for provider in PROVIDERS:
        for language in LANGUAGES:
            chosen = resolve_local_asr_selection(provider, language)
            row: dict[str, object] = {"provider": provider, "language": language}
            if not chosen.supported:
                rows.append({**row, "model": None})
                continue
            row["model"] = chosen.model_id
            for mode in ("manual", "auto"):
                hint = build_local_asr_session_options(
                    source_language=language, source_mode=mode, model_id=chosen.model_id
                ).language_hint
                row[mode] = hint
                if provider.endswith("_gpu"):
                    row[f"{mode}_joins"] = [
                        LocalGpuSTTBackend.joins_continuations.fget(
                            SimpleNamespace(channel=channel, source_mode=mode, language_hint=hint)
                        )
                        for channel in ("self", "peer")
                    ]
            rows.append(row)
    return rows


def cards() -> list[dict[str, object]]:
    rows = []
    for name in CARDS:
        for driver in DRIVERS if name == NVIDIA else DRIVERS[:2]:
            with patch.object(gpu_devices, "_driver_version", return_value=driver):
                runs = gpu_devices.supports_cuda(name, asr=True)
            rows.append({"name": name, "driver": driver, "runs": runs})
    return rows


def targets() -> list[dict[str, object]]:
    rows = []
    sets = (
        [],
        [("a", "AMD Radeon RX 7900 XTX", False)],
        [("a", NVIDIA, True)],
        [("a", NVIDIA, False)],
        [("a", "AMD Radeon RX 7900 XTX", False), ("b", NVIDIA, True)],
        [("a", NVIDIA, True), ("b", f" {NVIDIA.upper()} ", True)],
        [("a", NVIDIA, True), ("b", NVIDIA, True), ("c", "NVIDIA GeForce RTX 3060", True)],
        [("a", "NVIDIA GeForce GTX 1080", False), ("b", NVIDIA, True)],
        [("a", "NVIDIA GeForce GTX 1080", False), ("b", NVIDIA, False)],
    )
    for gpus in sets:
        devices = tuple(SimpleNamespace(device_id=i, description=d) for i, d, _ in gpus)
        eligible = frozenset(i for i, _, runs in gpus if runs)
        for device in ("auto", "a", "b", "z", "vulkan:auto", "vulkan:b"):
            physical = physical_gpu_id(device, devices)
            target, reason = (
                _cuda_target(devices, device, eligible) if physical == device else (None, None)
            )
            rows.append(
                {
                    "gpus": [{"id": i, "description": d, "runs": r} for i, d, r in gpus],
                    "device": device,
                    "target": target.device_id if target else None,
                    "reason": reason,
                }
            )
    return rows


@dataclass(frozen=True)
class Owned:
    segment: object
    preview_attempt: int = 0
    preview_budget_ms: int = 0


def pauses() -> list[dict[str, object]]:
    import numpy as np

    draw = random.Random(719)
    shapes = [
        (hangover, [speech, 14, 0])
        for hangover in (250, 300, 384, 400, 416, 500, 640, 1000)
        for speech in (4, 15, 16, 40, 243, 244, 245)
    ]
    for _ in range(60):
        runs = []
        for _ in range(draw.randint(1, 5)):
            runs += [draw.choice((3, 10, 15, 16, 17, 40)), draw.choice((2, 5, 6, 8, 11))]
        shapes.append((draw.choice((400, 500, 800)), [*runs, 0]))
    rows = []
    for hangover, runs in shapes:
        observation = _AcousticContinuation(UUID(int=1), None)
        channel = SimpleNamespace(
            _acoustic_continuations={1: observation},
            merge_buffer=None,
            _can_pretranslate=lambda: True,
            _discard_pretranslation=lambda _: None,
        )
        channel._observe_local_block = MethodType(
            SelfTranslationChannelOwner._observe_local_block, channel
        )
        content = block = 0
        fired = []
        for index, length in enumerate(runs):
            for _ in range(length):
                content += 512
                segment = SimpleNamespace(
                    identity=1,
                    content_sample_count=content,
                    settings=SimpleNamespace(
                        provider_id="local_cohere_nano",
                        target_sample_rate_hz=16_000,
                        vad_hangover_ms=hangover,
                    ),
                )
                chunk = SpeechChunk(
                    UUID(int=1),
                    np.zeros(512, dtype=np.float32),
                    speech_observed=index % 2 == 0,
                )
                seen = SelfTranslationChannelOwner._observe_local_pause(
                    channel, Owned(segment), chunk
                )
                if seen.preview_attempt:
                    fired.append([block, seen.preview_budget_ms])
                block += 1
        rows.append({"hangover_ms": hangover, "runs": runs, "fired": fired})
    return rows


def joins() -> list[dict[str, object]]:
    import numpy as np

    draw = random.Random(704)
    rows = []
    for _ in range(80):
        store = LocalContinuationAudio(16_000)
        turn: list[int] = []
        steps = []
        for number in range(1, 7):
            seconds = draw.choice((1, 2, 3, 5, 7))
            if draw.random() < 0.3:
                turn = []
            sealed = store.seal(
                UUID(int=number),
                np.empty(seconds * 16_000, dtype=np.float32),
                SegmentContinuation(
                    segment_ids=tuple(UUID(int=i) for i in turn), is_current=lambda: True
                ),
            )
            steps.append(
                {
                    "seconds": seconds,
                    "earlier": list(turn),
                    "joined": [i.int for i in sealed.segment_ids] if sealed else [],
                    "decoded_seconds": (sealed.audio.size if sealed else seconds * 16_000)
                    // 16_000,
                }
            )
            turn = [*turn, number]
        rows.append({"steps": steps})
    return rows


def values() -> dict[str, object]:
    return {
        "models": models(),
        "readings": [{"word": word, "readings": _kana_reading(word)} for word in WORDS],
        "invented": [
            {"text": text, "known": is_known_local_qwen_hallucination(text)}
            for text in ("leşme", "acia", " acia ", "Acia", "acia.", "leşme acia", "")
        ],
        "cards": cards(),
        "targets": targets(),
        "pauses": pauses(),
        "joins": joins(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    text = json.dumps(values(), ensure_ascii=False, indent=1) + "\n"
    if check:
        same = TARGET.is_file() and TARGET.read_text(encoding="utf-8") == text
        print("same" if same else "different")
        return 0 if same else 1
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
