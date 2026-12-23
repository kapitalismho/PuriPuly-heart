"""Write which service, languages, words, keys and ear Python gives Talk and Listen under varied settings.

python scripts/protocol/export_listening.py
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from puripuly_heart.app.services.local_asr.local_asr_selection import (
    local_asr_uses_kanaria_hotwords,
    resolve_local_asr_selection,
)
from puripuly_heart.app.wiring.wiring_stt_factory import (
    _resolved_stt_keyterms,
    _rolling_members,
    build_peer_capture_session_config_from_vnext,
    build_self_capture_session_config_from_vnext,
    resolve_peer_stt_runtime_config_from_vnext,
    resolve_self_stt_runtime_config_from_vnext,
)
from puripuly_heart.config.provider_values import (
    LOCAL_GPU_PROVIDERS,
    STTProviderName,
    is_cloud_final_stt_provider,
)
from puripuly_heart.config.settings_vnext import migration, serialization
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.voice_routing import direct_voice_languages, uses_direct_voice
from puripuly_heart.core.audio.smart_turn import smart_turn_language_profile
from puripuly_heart.core.local_asr.local_stt_catalog import LocalSTTUnsupportedLanguageError

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/listening"
CASES = 600
KEYS = {
    "deepgram:stt": "deepgram_api_key",
    "gemini:api_key": "gemini_api_key",
    "elevenlabs_scribe:stt": "elevenlabs_scribe_api_key",
    "soniox:stt": "soniox_api_key",
    "custom:stt": "custom_stt_api_key",
    "qwen:beijing": "alibaba_api_key_beijing",
    "qwen:singapore": "alibaba_api_key_singapore",
}
LANGUAGES = ["ko", "en", "ja", "zh-CN", "zh-TW", "ru", "tr", "th", "fr", "yue", "vi", "pt-BR"]
PROVIDERS = [provider.value for provider in STTProviderName]
TARGETS = [
    {"kind": "default_output_device", "device_name": None, "process": None},
    {"kind": "named_output_device", "device_name": "Speakers (USB)", "process": None},
    {
        "kind": "process",
        "device_name": None,
        "process": {
            "kind": "vrchat",
            "executable_identity": "c:\\games\\vrchat.exe",
            "discord_channel": None,
            "executable_basename": None,
        },
    },
]
WORDS = {
    "ko": ["푸리", "살리"],
    "en": ["PuriPuly", "VRChat"],
    "ja": ["ぷり", "VRChat"],
    "zh": ["心"],
}
CHOICES: dict[str, list[Any]] = {
    "intent.stt.provider": PROVIDERS,
    "intent.peer_stt.provider": PROVIDERS,
    "intent.stt.vad_speech_threshold": [0.3, 0.45, 0.6],
    "intent.stt.low_latency_vad_hangover_ms": [300, 600, 1100],
    "intent.stt.gpu_device_id": ["auto", "vulkan:Vulkan1"],
    "intent.stt.custom_vocabulary_enabled": [True, True, False],
    "intent.stt.custom_terms": [WORDS, {}],
    "intent.stt.cloud_free_tier_providers": [
        ["gemini_transcribe"],
        ["deepgram"],
        ["deepgram", "elevenlabs_scribe", "gemini_transcribe"],
        [],
    ],
    "intent.stt.elevenlabs_scribe.enable_speaker_diarization": [True, False],
    "intent.stt.custom.endpoint": ["http://127.0.0.1:22050/v1"],
    "intent.stt.custom.model": ["whisper"],
    "intent.audio.ring_buffer_ms": [500, 2000],
    "intent.languages.source_language": LANGUAGES,
    "intent.languages.secondary_source_language": [*LANGUAGES, "", "", ""],
    "intent.languages.target_language": LANGUAGES,
    "intent.languages.secondary_target_language": [*LANGUAGES, "", ""],
    "intent.languages.peer_source_language": [*LANGUAGES, ""],
    "intent.languages.peer_target_language": [*LANGUAGES, ""],
    "intent.languages.peer_source_mode": ["manual", "auto"],
    "intent.languages.peer_expected_languages": [[], ["en"], ["ja", "ko"]],
    "intent.desktop_audio.output_device": ["", "Headphones"],
    "intent.desktop_audio.capture_target": TARGETS,
    "intent.desktop_audio.vad_speech_threshold": [0.3, 0.5],
    "intent.desktop_audio.vad_hangover_ms": [400, 1100],
    "intent.desktop_audio.vad_pre_roll_ms": [300, 500],
    "intent.translation.self_voice_route": ["asr_llm", "asr_llm", "gemini-4-live-translate"],
    "intent.translation.peer_voice_route": ["asr_llm", "asr_llm", "gemini-4-live-translate"],
    "intent.translation.qwen.region": ["beijing", "singapore"],
    "intent.translation.qwen.singapore.endpoint_mode": ["legacy_shared", "workspace_dedicated"],
    "intent.translation.qwen.singapore.api_host": ["team-1.ap-southeast-1.maas.aliyuncs.com"],
}


def put(data: dict[str, Any], path: str, value: Any) -> None:
    *sections, name = path.split(".")
    for section in sections:
        data = data[section]
    data[name] = copy.deepcopy(value)


def keys(config: Any) -> list[str]:
    if config.provider == "rolling_free":
        names = {
            "deepgram": "deepgram_api_key",
            "gemini_transcribe": "gemini_api_key",
            "elevenlabs_scribe": "elevenlabs_scribe_api_key",
        }
        return [names[member.value] for member in _rolling_members(config)]
    reference = config.credential.reference
    return [KEYS[reference]] if reference else []


def language(settings: AppSettingsVNext, peer: bool) -> str:
    languages = settings.intent.languages
    return languages.effective_peer_source if peer else languages.source_language


def channel(settings: AppSettingsVNext, peer: bool) -> dict[str, Any]:
    name = "peer" if peer else "self"
    resolve, build = (
        (resolve_peer_stt_runtime_config_from_vnext, build_peer_capture_session_config_from_vnext)
        if peer
        else (
            resolve_self_stt_runtime_config_from_vnext,
            build_self_capture_session_config_from_vnext,
        )
    )
    try:
        config = build(settings)
    except LocalSTTUnsupportedLanguageError:
        return {"unsupported": True}
    chosen = resolve_local_asr_selection(config.provider_id, language(settings, peer))
    if not chosen.supported:
        return {"unsupported": True}
    ear: dict[str, Any] = {
        "threshold": config.vad_speech_threshold,
        "hangover": config.vad_hangover_ms,
        "pre_roll": config.vad_pre_roll_ms if peer else config.ring_buffer_ms,
    }
    told: dict[str, Any] = {"provider": config.provider_id, "ear": ear}
    if peer:
        target = config.capture_target
        told["target"] = [target.kind, target.device_name, target.executable_identity]
        told["output"] = config.output_device
    if uses_direct_voice(settings, name):
        languages = direct_voice_languages(settings, name)
        return told | {
            "voice": {"source": languages.source, "targets": list(languages.targets)},
            "keys": ["gemini_api_key"],
        }
    resolved = resolve(settings)
    if peer:
        facts = config.endpoint_language
        profile, _ = smart_turn_language_profile(facts.source_mode, facts.source_language)
        ear["cloud"] = is_cloud_final_stt_provider(resolved.provider)
        ear["smart_turn"] = profile == "on"
    expected = list(
        settings.intent.languages.peer_expected_languages if peer else config.expected_languages
    )
    heeds_words = not resolved.provider.startswith("local_") or local_asr_uses_kanaria_hotwords(
        resolved.provider, resolved.source_language
    )
    qwen = resolved.provider == "qwen_audio"
    told |= {
        "mode": resolved.source_mode,
        "language": resolved.source_language,
        "expected": expected,
        "words": list(_resolved_stt_keyterms(resolved)) if heeds_words else [],
        "keys": keys(resolved),
        "endpoint": urlsplit(resolved.endpoint).hostname if qwen else None,
    }
    if resolved.provider.startswith("local_"):
        told["model"] = config.model_id
    if resolved.provider in LOCAL_GPU_PROVIDERS:
        told["device"] = settings.intent.stt.gpu_device_id
    if resolved.provider == "rolling_free":
        told["members"] = [member.value for member in _rolling_members(resolved)]
    return told


def main() -> None:
    chance = random.Random(719)
    base = serialization.to_dict(AppSettingsVNext())
    lines = []
    for _ in range(CASES):
        patch = {path: chance.choice(values) for path, values in CHOICES.items()}
        data = copy.deepcopy(base)
        for path, value in patch.items():
            put(data, path, value)
        settings = migration.from_dict(data)
        case = {
            "patch": patch,
            "own": channel(settings, False),
            "peer": channel(settings, True),
        }
        lines.append(json.dumps(case, ensure_ascii=False, separators=(",", ":")))
    VALUES.mkdir(parents=True, exist_ok=True)
    (VALUES / "plans.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
