"""Export settings files of every released version with their result under today's Python.

python scripts/protocol/export_settings.py
"""

from __future__ import annotations

import argparse
import copy
import importlib
import io
import json
import logging
import os
import random
import subprocess
import sys
import tarfile
import tempfile
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "protocol/values/settings"
RELEASES = (
    *("v2.3.0", "v2.3.1", "v2.3.2", "v2.3.3", "v2.4.0", "v2.5.0", "v2.6.0", "v2.6.1", "v2.7.0"),
    *("v2.8.0", "v2.8.1", "v2.8.2", "v2.8.3", "v2.9.0", "v2.9.1"),
    *("v2.10.0", "v2.10.1", "v2.10.2", "v2.10.3", "v2.11.0", "v2.11.1", "v2.11.2", "v2.11.3"),
    *("v2.12.0", "v2.13.0", "v2.14.0"),
)
NOW = datetime(2026, 12, 23, 1, 2, 3, tzinfo=timezone.utc)
TELEMETRY_ID = uuid.UUID("00000000-0000-4000-8000-000000000718")
SEED = 718
OWN_PROMPT = 'Translate like a friend.\n${sourceName} → ${targetName}\n\t"친구" \\ 你好 😀\n'

FILLED: dict[str, Any] = {
    "intent.translation.concurrency_limit": 5,
    "intent.translation.openrouter_broker_base_url": (
        "https://puripuly-heart-broker.kapitalismho.workers.dev/"
    ),
    "intent.translation.http_extension_id": "my-server",
    "intent.translation.qwen.region": "singapore",
    "intent.translation.qwen.singapore.endpoint_mode": "workspace_dedicated",
    "intent.translation.qwen.singapore.api_host": "team-1.ap-southeast-1.maas.aliyuncs.com",
    "intent.translation.qwen.singapore.revision": 3,
    "intent.translation.gpu_device_id": "vulkan:Vulkan1",
    "intent.translation.fallback.selection_alias": "deepseek_v4_flash_managed",
    "intent.local_llm.base_url": "http://192.168.0.5:8080/v1",
    "intent.local_llm.model": "qwen3:14b",
    "intent.local_llm.extra_body": {"temperature": 0.7, "options": {"top_k": 20, "seed": None}},
    "intent.stt.provider": "deepgram",
    "intent.stt.drain_timeout_s": 1.5,
    "intent.stt.vad_speech_threshold": 0.05,
    "intent.stt.low_latency_vad_hangover_ms": 500,
    "intent.stt.custom_terms": {"ko": ["푸리푸리", "살리"], "en": ["PuriPuly", 'say "hi"\\']},
    "intent.stt.cloud_free_tier_providers": ["elevenlabs_scribe", "deepgram"],
    "intent.stt.soniox.keepalive_interval_s": 12.25,
    "intent.stt.elevenlabs_scribe.enable_speaker_diarization": True,
    "intent.stt.custom.endpoint": "http://127.0.0.1:22050/v1",
    "intent.stt.custom.model": "whisper",
    "intent.stt.custom.extra": {"temperature": 1e-05, "beam": 1e16, "flags": []},
    "intent.peer_stt.provider": "qwen_asr",
    "intent.languages.source_language": "ja",
    "intent.languages.target_language": "zh-CN",
    "intent.languages.secondary_target_language": "en",
    "intent.languages.secondary_source_language": "ko",
    "intent.languages.peer_source_language": "tr",
    "intent.languages.peer_source_mode": "auto",
    "intent.languages.peer_expected_languages": ["en", "fr"],
    "intent.audio.input_device": "마이크(USB)",
    "intent.audio.input_host_api": "MME",
    "intent.desktop_audio.output_device": "Speakers (Realtek)",
    "intent.desktop_audio.capture_target": {
        "kind": "process",
        "device_name": None,
        "process": {
            "kind": "generic_executable",
            "executable_identity": "C:/Program Files/Game/../Game/Game.EXE",
            "discord_channel": None,
            "executable_basename": None,
        },
    },
    "intent.overlay.target": "desktop",
    "intent.overlay.calibration.offset_x": -0.1,
    "intent.overlay.calibration.distance": 1.7999999999999998,
    "intent.overlay.desktop_flet.position.x": 120,
    "intent.overlay.desktop_flet.position.y": 80.5,
    "intent.overlay.desktop_flet.size_preset": "large",
    "intent.osc.port": 9100,
    "intent.osc.send_port": 9100,
    "intent.osc.connection_mode": "manual",
    "intent.osc.chatbox_include_source": True,
    "intent.osc.chatbox_source_format": "{translation}\\n{original}",
    "intent.clipboard.auto_translate_enabled": True,
    "intent.readings.japanese_furigana": True,
    "intent.photo.route": "custom",
    "intent.photo.model": "llava",
    "intent.photo.extra_body": {"temperature": 0.1, "nested": {"top_p": 1}},
    "intent.voice_input.hand": "right",
    "intent.voice_input.sound_volume": 30,
    "intent.ui.locale": "ja",
    "intent.prompts.system_prompt_override": OWN_PROMPT,
    "intent.prompts.system_prompt": OWN_PROMPT,
    "state.provider_verification.openrouter": {
        "status": "verified",
        "provider": "openrouter",
        "secret_key": "openrouter_api_key",
        "secret_revision": None,
        "secret_fingerprint": "sha256:0123",
        "verifier_context": {"model": "google/gemma-4-26b-a4b-it"},
        "verifier_evidence": {"checked_at": "2026-10-01T00:00:00+00:00", "count": 2},
    },
    "state.provider_verification.gemini": {
        "status": "verified",
        "provider": "google",
        "secret_key": "google_api_key",
        "secret_revision": "1",
        "secret_fingerprint": None,
        "verifier_context": {"model": "gemini"},
        "verifier_evidence": {},
    },
    "state.managed_connection.installation_id": "install-1",
    "state.managed_connection.active_managed_credential_ref": "credential-1",
    "state.managed_connection.local_managed_claim_sources": ["qq", "discord"],
    "state.managed_connection.pending_managed_operation_id": "ph-mop-v1_1",
    "state.managed_connection.pending_managed_operation_source": "discord",
    "state.managed_connection.pending_managed_operation_installation_id": "install-1",
    "state.managed_connection.pending_managed_operation_state": "CREATING",
    "state.github_star_prompt.show_count": 2,
    "state.peer_translation.eula_accepted": True,
    "state.telemetry.anonymous_id": "0123456789abcdef0123456789abcdef",
    "state.telemetry.last_sent_date_utc": "2026-10-02",
    "state.telemetry.sent_translation_success_dates_utc": ["2026-07-20", "2026-07-21"],
}
UNKNOWN: dict[str, Any] = {
    "future": {"list": [1, 2.5, None, {"on": True}], "text": "값"},
    "intent.future_section": {"enabled": True},
    "intent.ui.theme": "dark",
    "intent.translation.qwen.tokyo": {"api_host": ""},
    "state.telemetry.note": "kept",
}
SECRETS: dict[str, Any] = {
    "apiKey": "synthetic",
    "intent.ui.releaseToken": "synthetic",
    "intent.translation.openrouter_api_key": "synthetic",
    "intent.stt.rolling_enabled": True,
    "intent.overlay.speaker_transition_mode": "fade",
    "state.managed_connection.referral_id": "friend",
    "state.managed_connection.clientSecret": "synthetic",
    "managed_identity": {"referral_id": "friend"},
}


def _get(data: Mapping[str, Any], path: str) -> Any:
    value: Any = data
    for name in path.split("."):
        value = value[name]
    return value


def _set(data: dict[str, Any], path: str, value: Any) -> None:
    *sections, name = path.split(".")
    for section in sections:
        data = data.setdefault(section, {})
    data[name] = copy.deepcopy(value)


def _has(data: Mapping[str, Any], path: str) -> bool:
    try:
        _get(data, path)
    except KeyError, TypeError:
        return False
    return True


def _leaves(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict) and value:
        for name, item in value.items():
            yield from _leaves(item, f"{path}/{name}")
    elif isinstance(value, list) and any(isinstance(item, dict) for item in value):
        for index, item in enumerate(value):
            yield from _leaves(item, f"{path}/{index}")
    else:
        yield path, value


def _release_enums() -> tuple[Any, Any]:
    try:
        translation = importlib.import_module("puripuly_heart.config.translation_values")
        providers = importlib.import_module("puripuly_heart.config.provider_values")
    except ModuleNotFoundError:
        translation = providers = importlib.import_module("puripuly_heart.config.settings")
    return translation, providers


def write_release(target: Path) -> None:
    from puripuly_heart.config.settings_vnext import compat, migration, schema, serialization

    default = schema.AppSettingsVNext()
    text = serialization.to_dict(default)
    translation, providers = _release_enums()
    accepted = [text]

    def patch(path: str, value: Any) -> None:
        candidate = copy.deepcopy(accepted[0])
        _set(candidate, path, value)
        try:
            migration.from_dict(candidate)
        except Exception:
            return
        accepted[0] = candidate

    def write(name: str, settings: Any) -> None:
        result = compat.save_vnext_settings(target / f"{name}.json", settings)
        if not result.ok:
            raise RuntimeError(f"{name}: {result.error}")

    write("defaults", default)
    for path, value in {**FILLED, **UNKNOWN}.items():
        if path in UNKNOWN or _has(text, path):
            patch(path, value)
    models = list(translation.TranslationModel)
    connections = {
        model.value: translation.default_translation_connection(model).value for model in models
    }
    patch("intent.translation.connection_history", connections)
    if _has(text, "intent.translation.previous_llm_model"):
        patch("intent.translation.previous_llm_model", models[1].value)
    filled = migration.from_dict(accepted[0])
    if _has(text, "intent.presets"):
        projection = importlib.import_module(
            "puripuly_heart.config.settings_vnext.preset_projection"
        )
        presets = filled.intent.presets
        slots = (
            replace(presets.slots[0], alias="집", configuration=projection.snapshot_preset(filled)),
            replace(presets.slots[1], configuration=projection.snapshot_preset(default)),
            presets.slots[2],
        )
        chosen = {
            name: value
            for name, value in {"slots": slots, "active_slot": 1, "seeded": True}.items()
            if hasattr(presets, name)
        }
        filled = replace(filled, intent=replace(filled.intent, presets=replace(presets, **chosen)))
    write("filled", filled)
    choices = []
    for index, provider in enumerate(providers.STTProviderName):
        model = models[index % len(models)]
        supported = translation.supported_translation_connections(model)
        choices.append(
            {
                "intent.stt.provider": provider.value,
                "intent.peer_stt.provider": provider.value,
                "intent.translation.model": model.value,
                "intent.translation.connection": supported[index % len(supported)].value,
            }
        )
    (target / "choices").write_text(json.dumps(choices), encoding="utf-8")


def _git(*arguments: str) -> bytes:
    return subprocess.run(["git", *arguments], cwd=ROOT, check=True, capture_output=True).stdout


def _extract(release: str, target: Path) -> None:
    paths = [
        path
        for path in ("src/puripuly_heart", "prompts")
        if _git("ls-tree", "--name-only", release, path)
    ]
    with tarfile.open(fileobj=io.BytesIO(_git("archive", release, *paths))) as files:
        files.extractall(target, filter="data")


def _released_prompt(source: Path) -> str:
    path = next(
        directory / name
        for name in ("translation_prompt.md", "default.md")
        for directory in (source / "src/puripuly_heart/data/prompts", source / "prompts")
        if (directory / name).is_file()
    )
    return path.read_text(encoding="utf-8").strip()


def convert(content: bytes) -> dict[str, Any]:
    from puripuly_heart.config.settings_vnext import compat

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "settings.json"
        path.write_bytes(content)
        with (
            mock.patch("uuid.uuid4", return_value=TELEMETRY_ID),
            mock.patch("locale.getlocale", return_value=("zh_CN", "UTF-8")),
        ):
            result = compat.load_vnext_settings(path, now=NOW)
        saved = path.read_bytes()
        others = {
            item.name: item.read_bytes() for item in Path(directory).iterdir() if item != path
        }
    outcome: dict[str, Any] = {"status": result.status.value, "migrated": result.migrated}
    if outcome["status"] == "save_failed":
        return outcome
    if not result.ok:
        if saved != content or others:
            raise RuntimeError("a refused file was touched")
        return outcome
    if saved.count(b"\n") != saved.count(b"\r\n") and result.migrated:
        raise RuntimeError("Python wrote mixed line ends")
    outcome["backup"] = next((name for name, item in others.items() if item == content), None)
    prompts = {name: item.decode() for name, item in others.items() if name.endswith(".txt")}
    outcome["prompt_backup"] = next(iter(prompts.items()), None)
    outcome["text"] = saved.decode().replace("\r\n", "\n")
    return outcome


class Files:
    def __init__(self) -> None:
        self.names: dict[str, str] = {}

    def add(self, name: str, text: str) -> str:
        known = self.names.get(text)
        if known is not None:
            return known
        (OUTPUT / name).write_text(text, encoding="utf-8", newline="\n")
        self.names[text] = name
        return name


def _write_lines(name: str, values: list[Any]) -> None:
    lines = ",\n".join(json.dumps(value, ensure_ascii=False) for value in values)
    (OUTPUT / name).write_text(f"[\n{lines}\n]\n", encoding="utf-8", newline="\n")


def export_releases() -> list[tuple[int, dict[str, Any]]]:
    files = Files()
    cases = []
    choices: dict[str, tuple[int, dict[str, Any]]] = {}
    for release in RELEASES:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            written = Path(directory) / "written"
            written.mkdir()
            _extract(release, source)
            subprocess.run(
                [sys.executable, __file__, "--release", str(written)],
                check=True,
                env={**os.environ, "PYTHONPATH": str(source / "src"), "PYTHONUTF8": "1"},
                cwd=directory,
            )
            contents = {
                name: (written / f"{name}.json").read_bytes() for name in ("defaults", "filled")
            }
            edited = json.loads(contents["filled"])
            for path, value in SECRETS.items():
                _set(edited, path, value)
            _set(edited, "intent.prompts.system_prompt_override", _released_prompt(source))
            contents["edited"] = json.dumps(edited, indent=4).encode()
            version = edited["settings_version"]
            for choice in json.loads((written / "choices").read_text(encoding="utf-8")):
                choices.setdefault(f"{version}{sorted(choice.items())}", (version, choice))
        for variant, content in contents.items():
            text = content.decode().replace("\r\n", "\n")
            outcome = convert(text.encode() if variant == "edited" else content)
            stem = f"{release[1:]}.{variant}"
            outcome["converted"] = files.add(f"{stem}.converted.json", outcome.pop("text"))
            name = files.add(f"{stem}.json", text)
            cases.append(
                {
                    "release": release,
                    "variant": variant,
                    "file": name,
                    "line_end": "\r\n" if b"\r\n" in content else "\n",
                    **outcome,
                }
            )
        print(release, version, flush=True)
    _write_lines("releases.json", cases)
    return list(choices.values())


MODELS = (
    *("index_translate_35b", "gemma4_26b_31b", "deepseek_v4_flash_41", "gpt_6_luna"),
    *("qwen38_flash", "managed_gemma", "managed_gemma_26b", "local_llm", "custom_http"),
    *("gemma4", "gemma4_31b", "gemma4_31b_cerebras", "managed_gemma_12b", "qwen35_plus"),
    *("gemini3_flash", "gemini37_flash", "gemini-3.8-flash", "deepseek_v4_flash"),
    *("deepseek_v4_pro", "someone-elses-model"),
)
CONNECTIONS = (
    *("public_api", "managed", "managed_china", "chatgpt", "openrouter", "openrouter_korea"),
    *("official_byok", "ollama", "cpu", "gpu", "custom_http", "cerebras", "elsewhere"),
)
STT = (
    *("local_cpu_auto", "local_qwen", "local_orukeet", "local_parakeet_v3", "local_granite"),
    *("local_fun_asr_mlt_nano", "local_parakeet_ja", "deepgram", "qwen_asr", "qwen_audio"),
    *("soniox", "rolling_free", "custom_realtime", "gemini_transcribe", "elsewhere"),
)
POOLS: dict[str, tuple[Any, ...]] = {
    "intent.translation.model": MODELS,
    "intent.translation.connection": CONNECTIONS,
    "intent.translation.previous_llm_model": (None, *MODELS),
    "intent.translation.concurrency_limit": (5, 10, 3),
    "intent.translation.openrouter_model": (
        *("google/gemma-4-26b-a4b-it", "google/gemma-4-31b-it", " google/gemini-3-flash"),
        *("deepseek/deepseek-v4-flash", "deepseek/deepseek-v4-flash-0731 "),
        *("deepseek/deepseek-v4.1-flash", " deepseek/deepseek-v4.1-flash-1017", " other/model "),
    ),
    "intent.translation.openrouter_selected_source": ("none", "managed", "byok"),
    "intent.translation.openrouter_selection_alias": (
        *(None, "gemma4_managed", "gemma4_byok", "gemma4_31b_managed", "gemma4_31b_byok"),
        *("gemini3_flash_managed", "deepseek_v4_flash_managed", "deepseek_v4_flash_byok"),
        *("deepseek_v4_flash_41_byok", "qwen35_flash_byok"),
    ),
    "intent.translation.openrouter_provider_routing": (
        *("default", "deepseek_only", "deepseek_v4_flash_latency", "deepseek_v4_flash_china"),
        *("google_gemini_latency", "gemma4_31b_latency", "deepseek_v4_flash_41_strict"),
    ),
    "intent.translation.deepseek.llm_model": ("deepseek-v4-flash", "deepseek-v4-pro"),
    "intent.translation.qwen.llm_model": ("qwen3.5-plus", "qwen35_plus", "qwen3.5-flash"),
    "intent.translation.gpu_device_id": (" ", "cuda:Vulkan0", "vulkan:Vulkan1", " x:1 "),
    "intent.translation.fallback": ({"enabled": True}, None),
    "intent.translation.cerebras": ({"llm_model": "gemma-4-31b"},),
    "intent.translation.self_voice_route": ("asr_llm", "gemini-4-live-translate"),
}
OTHER_POOLS: dict[str, tuple[Any, ...]] = {
    "intent.stt.provider": STT,
    "intent.peer_stt.provider": STT,
    "intent.stt.cloud_free_tier_providers": (
        *([], ["deepgram", " gemini_transcribe ", "deepgram"], ["elsewhere"]),
        ["gemini_transcribe", "elevenlabs_scribe"],
    ),
    "intent.stt.low_latency_vad_hangover_ms": (500, 400, 700),
    "intent.stt.vad_speech_threshold": (0, 0.05, 0.1, -0.5, 1, 0.3),
    "intent.stt.low_latency_mode": (False,),
    "intent.stt.elevenlabs_scribe.model": ("scribe_v2_realtime", "", "scribe_v3_live"),
    "intent.stt.gemini_transcribe.model": ("gemini-3.5-transcribe-live", "gemini-x"),
    "intent.stt.soniox.model": ("stt-rt-v5", "stt-rt-v4"),
    "intent.stt.qwen_asr": ({"model": "qwen3-asr-flash-realtime"},),
    "intent.local_llm.extra_body": (
        *({}, {"maxTokens": 4}, {"a": {"apiKey": 1}, "b": [{"stream": 1}, {"c": 2}]}),
        {"Reasoning-Effort": "low", "top_p": 1.0},
    ),
    "intent.languages.source_language": ("ko", "uk", "TR-tr", "ja"),
    "intent.languages.target_language": (" en ", "ja"),
    "intent.languages.secondary_target_language": ("en", " ja ", ""),
    "intent.languages.secondary_source_language": ("ko", " en", "xx"),
    "intent.languages.peer_source_language": ("", "tr", "en"),
    "intent.languages.peer_source_mode": ("soniox_auto", " auto ", "manual", "else"),
    "intent.languages.peer_expected_languages": ([" en", "en", "", "fr"],),
    "intent.desktop_audio.output_device": ("", " ", "Speakers"),
    "intent.desktop_audio.capture_target": (
        {"kind": "named_output_device", "device_name": "Headset", "process": None},
        {
            "kind": "process",
            "process": {"kind": "discord", "discord_channel": " PTB "},
        },
        {
            "kind": "process",
            "process": {"kind": "vrchat", "executable_identity": "\\\\pc\\share\\a\\VRChat.exe"},
        },
    ),
    "intent.desktop_audio.smart_turn_enabled": (True,),
    "intent.osc.port": (9000, 9005),
    "intent.osc.send_port": (9000, 9007),
    "intent.osc.connection_mode": ("off", "manual"),
    "intent.osc.chatbox_source_format": (
        *("{original}", "{translation}", "{previous_original:5}{translation}"),
        *("{previous_original}\\n{translation}", "x" * 107 + "{translation}"),
        "x" * 108 + "{translation}",
    ),
    "intent.telemetry": ({"enabled": False}, {"consent": "allow"}, {"consent": "decline"}, {}),
    "state.telemetry": (
        *({"anonymous_id": " a ", "last_sent_date_utc": " 20261003 "}, {"anonymous_id": " "}),
        {"sent_translation_success_dates_utc": ["2026-07-01", "x", "2026-W30-1"]},
        {"last_sent_date_utc": "2026-7-1"},
    ),
    "intent.prompts.system_prompt_override": (" \n", OWN_PROMPT),
    "intent.prompts.system_prompt": ("older prompt",),
    "system_prompt": ("oldest prompt",),
    "intent.overlay.desktop_flet": ({"position": {"x": 5}, "locked": True},),
    "state.managed_connection": (
        {
            "local_managed_claim_sources": [" QQ ", "x"],
            "pending_delivery_ack_source": " qq",
            "pending_delivery_ack_delivery_id": "d",
            "pending_delivery_ack_managed_credential_ref": "c",
            "pending_managed_operation_id": "ph-mop-v1_2",
            "pending_managed_operation_source": "qq",
            "pending_managed_operation_installation_id": "i",
            "pending_managed_operation_state": "UNHEARD",
        },
        {"pending_delivery_ack_source": "qq", "pending_delivery_ack_delivery_id": " "},
    ),
    "state.provider_verification": (
        {"cerebras": {"status": "verified"}, "deepgram": {"status": "failed"}},
        {
            "soniox": {
                "status": "skipped",
                "provider": " soniox ",
                "secret_key": "soniox_api_key",
                "secret_revision": " ",
                "secret_fingerprint": "f",
                "verifier_context": {"n": 1},
                "extra": 1,
            }
        },
    ),
    "someone": ({"else": [{"wrote": 1.0}]},),
}
BROKEN: dict[str, tuple[Any, ...]] = {
    "settings_version": (0, 63, "62", None, True, 62.0),
    "intent": (None, [], "text"),
    "state": (None, []),
    "intent.audio": ([500], None),
    "intent.audio.ring_buffer_ms": (1.0, "1", True),
    "intent.languages.target_language": (" ", 5),
    "intent.telemetry": ("text", {"enabled": 1}),
    "intent.translation.self_voice_route": ("else",),
    "intent.translation.connection_history": ({"gemma4": 1}, []),
    "intent.translation.qwen.region": ("tokyo",),
    "intent.translation.qwen.beijing": (
        *({"api_host": "example.com"}, {"revision": -1}, {"endpoint_mode": "else"}),
        {"api_host": "team.ap-southeast-1.maas.aliyuncs.com"},
    ),
    "intent.stt.elevenlabs_scribe.model": ("else",),
    "intent.stt.custom.realtime_profile": ("else",),
    "intent.stt.custom_terms": ({"en": "word"}, {"en": [1]}),
    "intent.overlay.calibration": (
        *({"anchor": "else"}, {"distance": 0}, {"text_scale": -1}, {"background_alpha": 1.5}),
    ),
    "intent.osc": (
        *({"receive_port": 0}, {"port": 70000}, {"host": " "}, {"chatbox_address": "x"}),
        *({"chatbox_max_chars": 0}, {"connection_mode": "else"}, {"activation_notice_enabled": 1}),
    ),
    "intent.photo": ({"route": "else"}, {"gemini_fallback": "else"}, {"enabled": None}),
    "intent.voice_input": ({"hand": "both"}, {"sound_volume": 75}, {"sound_volume": 110}),
    "intent.presets": ({"version": 3}, {"slots": [{"slot": "1"}]}, []),
    "intent.desktop_audio.capture_target": (
        *({"kind": "else"}, {"kind": "named_output_device"}, {"kind": "process"}),
        {"kind": "default_output_device", "device_name": "x"},
        {"kind": "process", "process": {"kind": "vrchat", "executable_identity": "C:\\a.exe"}},
        {
            "kind": "process",
            "process": {"kind": "generic_executable", "executable_identity": "C:\\Discord.exe"},
        },
        {"kind": "process", "process": {"kind": "discord", "discord_channel": "ptb", "pid": 1}},
    ),
    "state.provider_verification.openai": (
        {"status": "else"},
        {
            "status": "verified",
            "provider": "openai",
            "secret_key": "openai_api_key",
            "secret_revision": "1",
            "verifier_context": {"token": "x"},
        },
    ),
    "someone": ({"nested": {"password": "x"}}, {"nested": [{"api_key": "x"}]}),
}
VERSIONS = (29, 30, 31, 32, 35, 36, 37, 38, 39, 41, 42, 43, 44, 45, 46, 55, 56, 58, 59, 60, 61, 62)


TRIGGERS: dict[str, Any] = {
    "intent.translation.openrouter_selection_alias": "gemma4_byok",
    "system_prompt": OWN_PROMPT,
    "intent.prompts.system_prompt_override": OWN_PROMPT,
    "intent.translation.connection": "openrouter",
    "intent.translation.connection_history": {"gemma4": "openrouter", "managed_gemma_12b": "cpu"},
    "intent.translation.concurrency_limit": 5,
    "intent.translation.openrouter_broker_base_url": (
        "https://puripuly-heart-broker.kapitalismho.workers.dev"
    ),
    "intent.translation.fallback_selection_alias": "none",
    "intent.stt.provider": "local_qwen",
    "intent.stt.low_latency_vad_hangover_ms": 500,
    "intent.stt.gemini_transcribe.model": "gemini-3.5-transcribe-live",
    "intent.peer_stt.provider": "deepgram",
    "intent.languages.peer_source_mode": "soniox_auto",
    "state.telemetry": {
        "anonymous_id": "a",
        "last_sent_date_utc": "2026-10-03",
        "note": "x",
    },
}
ENDPOINTS: dict[str, tuple[Any, ...]] = {
    f"intent.translation.qwen.{region}": (
        {
            "endpoint_mode": "workspace_dedicated",
            "api_host": f"team.{suffix}.maas.aliyuncs.com",
            "revision": 4,
        },
    )
    for region, suffix in (("beijing", "cn-beijing"), ("singapore", "ap-southeast-1"))
}


def _preset_configuration(choose: random.Random) -> dict[str, Any]:
    from puripuly_heart.config.settings_vnext.preset_projection import snapshot_preset
    from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext

    configuration = snapshot_preset(AppSettingsVNext())
    for path, values in {**POOLS, **OTHER_POOLS}.items():
        path = path.removeprefix("intent.")
        if _has(configuration, path) and choose.random() < 0.08:
            _set(configuration, path, choose.choice(values))
    if choose.random() < 0.2:
        del configuration["languages"]["secondary_source_language"]
    if choose.random() < 0.2:
        del configuration["translation"]["self_voice_route"]
        del configuration["stt"]["custom"]["realtime_profile"]
    if choose.random() < 0.1:
        del configuration["local_llm"]
    if choose.random() < 0.1:
        _set(configuration, "stt.custom.endpoint", "https://user:pass@localhost/v1")
    return configuration


def _presets(choose: random.Random) -> dict[str, Any]:
    slots = [
        {
            "slot": slot,
            "alias": choose.choice(("", "Home", "ｈｏｍｅ", "off now", "１２", "집 2", "a" * 33)),
            "revision": choose.choice((-1, 0, 4)),
            "configuration": choose.choice((None, _preset_configuration(choose))),
            "http_extension_fingerprint": choose.choice((None, "a" * 64, "A" * 64)),
        }
        for slot in choose.sample((0, 1, 2, 2, 3), 4)
    ]
    return {
        "version": choose.choice((1, 2)),
        "slots": slots,
        "active_slot": choose.choice((None, 1, 2, 4)),
        "note": "dropped",
    }


def _complete(document: dict[str, Any]) -> dict[str, Any]:
    from puripuly_heart.config.settings_vnext import schema, serialization

    def overlay(target: dict[str, Any], values: Mapping[str, Any]) -> None:
        for name, value in values.items():
            if isinstance(value, dict) and value and isinstance(target.get(name), dict):
                overlay(target[name], value)
            else:
                target[name] = value

    with mock.patch("uuid.uuid4", return_value=TELEMETRY_ID):
        whole = serialization.to_persisted_dict(schema.AppSettingsVNext())
    overlay(whole, copy.deepcopy(document))
    return whole


def _documents(released: list[tuple[int, dict[str, Any]]]) -> Iterator[dict[str, Any]]:
    choose = random.Random(SEED)

    def document(version: Any) -> dict[str, Any]:
        return {"settings_version": version, "intent": {}, "state": {}}

    for version, choice in released:
        item = document(version)
        for path, value in choice.items():
            _set(item, path, value)
        yield item
    for version in range(29, 63):
        for model in ("gemma4", "gemma4_31b_cerebras", "managed_gemma_12b"):
            item = document(version)
            for path, value in TRIGGERS.items():
                _set(item, path, value)
            _set(item, "intent.translation.model", model)
            if version % 2:
                _set(item, "intent.translation.connection", "elsewhere")
            if version < 56:
                _set(item, "intent.stt.elevenlabs_scribe.model", "scribe_v2_realtime")
            yield item
    for index in range(400):
        item = document(choose.choice(VERSIONS))
        for path, values in POOLS.items():
            if choose.random() < 0.45:
                _set(item, path, choose.choice(values))
        if choose.random() < 0.7:
            history = choose.sample(MODELS, choose.randrange(5))
            _set(
                item,
                "intent.translation.connection_history",
                {model: choose.choice(CONNECTIONS) for model in history},
            )
        if index % 2:
            for path, values in OTHER_POOLS.items():
                if choose.random() < 0.15:
                    _set(item, path, choose.choice(values))
        if index % 5 == 0:
            _set(item, "intent.presets", _presets(choose))
        yield item
    for path, values in BROKEN.items():
        for value in values:
            item = document(62)
            _set(item, path, value)
            yield item
    for section in ("intent", "state"):
        item = document(62)
        del item[section]
        yield item
    flat: dict[str, Any] = {"settings_version": 30, "system_prompt": OWN_PROMPT}
    yield from (flat, {}, {"settings_version": " 007 "}, {"settings_version": 99, "ui": {}})


def export_conversions(released: list[tuple[int, dict[str, Any]]]) -> None:
    empty = {"settings_version": 62, "intent": {}, "state": {}}
    base = dict(_leaves(json.loads(convert(json.dumps(empty).encode())["text"])))
    cases = []
    for index, document in enumerate(_documents(released)):
        complete = index % 4 != 0 and all(
            isinstance(document.get(section), dict) for section in ("intent", "state")
        )
        content = _complete(document) if complete else document
        outcome = convert(json.dumps(content).encode())
        text = outcome.pop("text", None)
        if text is not None:
            leaves = dict(_leaves(json.loads(text)))
            outcome["set"] = {
                path: value
                for path, value in leaves.items()
                if path not in base or json.dumps(base[path]) != json.dumps(value)
            }
            outcome["gone"] = [path for path in base if path not in leaves]
        cases.append({"document": document, "complete": complete, **outcome})
    _write_lines("conversions.json", cases)


def export_presets() -> None:
    from puripuly_heart.config.settings_vnext import preset_projection, serialization
    from puripuly_heart.config.settings_vnext.migration import from_dict

    choose = random.Random(SEED)
    plain = {"settings_version": 62, "intent": {}, "state": {}}
    base = dict(_leaves(serialization.to_persisted_dict(from_dict(plain))))
    cases = []
    while len(cases) < 80:
        live, wanted = copy.deepcopy(plain), copy.deepcopy(plain)
        for path, values in {**POOLS, **OTHER_POOLS, **ENDPOINTS}.items():
            for document in (live, wanted):
                if path.startswith("intent.") and choose.random() < 0.2:
                    _set(document, path, choose.choice(values))
        with mock.patch("uuid.uuid4", return_value=TELEMETRY_ID):
            settings, source = _attempt(from_dict, live), _attempt(from_dict, wanted)
            if settings is None or source is None:
                continue
            configuration = preset_projection.snapshot_preset(source)
            if choose.random() < 0.3:
                del configuration["languages"]["secondary_source_language"]
            result = preset_projection.materialize_preset(settings, configuration)
            leaves = dict(_leaves(serialization.to_persisted_dict(result)))
        cases.append(
            {
                "document": live,
                "configuration": configuration,
                "matches": preset_projection.preset_matches(settings, configuration),
                "matches_after": preset_projection.preset_matches(result, configuration),
                "set": {
                    path: value
                    for path, value in leaves.items()
                    if path != "/state/telemetry/anonymous_id"
                    and (path not in base or base[path] != value)
                },
            }
        )
    _write_lines("presets.json", cases)


def _attempt(call: Callable[..., Any], *values: Any) -> Any:
    try:
        return call(*values)
    except ValueError:
        return None


def export_rules() -> None:
    from puripuly_heart.app.services.canonical_settings_persistence import (
        materialize_canonical_translation_settings,
    )
    from puripuly_heart.config import alibaba_connection, photo_server, provider_values
    from puripuly_heart.config.runtime_resolution import stt_secondary_source_language_codes
    from puripuly_heart.config.settings_vnext import preset_projection, preset_schema, schema
    from puripuly_heart.config.settings_vnext.defaults import (
        new_settings_for_first_run,
        new_settings_for_reset,
    )
    from puripuly_heart.config.settings_vnext.serialization import to_dict
    from puripuly_heart.config.translation_values import (
        TranslationModel,
        default_translation_connection,
        provider_llm_for_translation,
        supported_translation_connections,
    )
    from puripuly_heart.config.voice_routing import with_self_voice_route
    from puripuly_heart.core.chatbox_format import valid_chatbox_source_format
    from puripuly_heart.core.language import get_language_info

    texts = (
        *("", "plain", "Bearer abc", "bearer", "Basic dXNlcjpwYXNz", "Basic dXNlcg", "basic ab"),
        *("sk-abcdefgh1", "xsk-abcdefgh1", "AIza" + "a" * 35, "api-key: x", "model = x", "key=1"),
        *("https://a/b?token=1", "https://a/b?x=1;sig=2", "https://a/b#api%5Fkey=1"),
        *("https://u@a/b", "https://[::1]:80/v1", "https://[::1/v1", "https://[bad]/v1"),
        *("wss://a/?q=Bearer+abc", "https://a/?next=https%3A%2F%2Fa%2F%3Fkey%3D1", "a?token=1"),
        *("https://a\u2100b/", "https://예시.kr/v1", " HTTP://A:80/ ", "x://y"),
    )
    options = (
        *({}, {"a": 1}, {"Ａuth": 1}, {"auth": 1}, {"nested": [{"sessionId": 1}]}),
        *({"name": "X-Token", "value": 1}, {"name": "x", "value": 1}, {"p": [["key", 1]]}),
        *({"p": [["key", 1, 2]]}, {"max_tokens": 5}, {"tokens": 1}, {"u": "https://a/?key=1"}),
        *({"response_format": {"schema": {"model": 1}}}, {"x": {"model": 1}}, {"xHeader": 1}),
        *({"Input": 1}, {"response_format": {"x_auth": 1}}),
    )
    hosts = (
        *("", " ", "a.cn-beijing.maas.aliyuncs.com", "A-1.ap-southeast-1.maas.aliyuncs.com"),
        *("https://a.cn-beijing.maas.aliyuncs.com/api/v1", "-a.cn-beijing.maas.aliyuncs.com"),
        *("http://a.cn-beijing.maas.aliyuncs.com", "https://a.cn-beijing.maas.aliyuncs.com/x"),
        *("https://a.cn-beijing.maas.aliyuncs.com/?a", "https://a.cn-beijing.maas.aliyuncs.com:1"),
        *("a" * 63 + ".cn-beijing.maas.aliyuncs.com", "a" * 64 + ".cn-beijing.maas.aliyuncs.com"),
    )
    urls = (
        *("http://127.0.0.1:11434/v1", "https://Host/v1/ ", "http://a:99999/v1", "http://a:x"),
        *("ftp://a", "http://", "http://u:p@a", "http://a/?q=1", "http://a/#x", "http://a/?"),
        *("http://[::1]:8080", "http://[::1]", "http://a:0/v1", "http://a:", "http://1.2.3.999"),
        *("http://1.2.3.04", "http://a/v1/chat/completions/", "http://a b/", "http://a%20b/"),
        *("HTTP://A/v1//", "http://1.2.3.4.5", "http://a:/v1"),
    )
    aliases = (
        *("", "Home", "  Ho   me ", "Ｈｏｍｅ", "one", "Two", "set up", "setup", "on-air", "-a"),
        *("a-", "a'b", "a.b", "12", "１２", "三", "三人", "½", "집", "친구 방", "off", "Off'x"),
        *("ß", "नमस्ते", "a" * 32, "a" * 33, "😀", "a\tb"),
    )
    formats = (
        *("{translation}", "{original}", "{original}\\n{translation}", "", "{translation"),
        *("{previous_original}{translation}", "{previous_original:x}{translation}"),
        *("{previous_original:}{translation}", "{previous_translation:3}\n{translation}"),
        *("가" * 107 + "{translation}", "가" * 108 + "{translation}", "{previous_x}{translation}"),
    )
    floats = (
        *(0.1, 1.0, -0.0, 1e15, 1e16, 1.5e16, 1e22, 1e100, 1e-4, 1e-5, 1.25e-7, 5e-324),
        *(0.30000000000000004, 123456789.12345678, 1.7976931348623157e308, 9007199254740993.0),
    )
    regions = ("beijing", "singapore")

    def translation_after(change: Callable[[Any], Any], model: str, connection: str) -> Any:
        settings = schema.AppSettingsVNext()
        translation = replace(settings.intent.translation, model=model, connection=connection)
        changed = change(
            replace(settings, intent=replace(settings.intent, translation=translation))
        )
        return to_dict(changed)["intent"]["translation"]

    def reroute(*routes: str) -> Callable[[Any], Any]:
        def change(settings: Any) -> Any:
            translation = settings.intent.translation
            for route in routes:
                translation = with_self_voice_route(translation, route)
            return replace(settings, intent=replace(settings.intent, translation=translation))

        return change

    pairs = [
        (model.value, connection.value)
        for model in TranslationModel
        for connection in supported_translation_connections(model)
    ]
    direct = "gemini-4-live-translate"
    with mock.patch("uuid.uuid4", return_value=TELEMETRY_ID):
        rules = {
            "private_text": [
                [text, preset_projection.contains_private_transport_value(text)] for text in texts
            ],
            "private_options": [
                [item, preset_projection.contains_private_provider_options(item)]
                for item in options
            ],
            "photo_options": [
                [item, _attempt(lambda: photo_server.validate_photo_extra_body(item) or True)]
                for item in options
            ],
            "api_host": [
                [text, region, _attempt(alibaba_connection.normalize_api_host, text, region)]
                for text in hosts
                for region in regions
            ],
            "local_url": [
                [text, _attempt(provider_values.normalize_local_llm_base_url, text)]
                for text in urls
            ],
            "photo_url": [[text, _attempt(photo_server.photo_endpoint, text)] for text in urls],
            "alias": [
                [
                    text,
                    preset_schema.normalize_preset_alias(text),
                    _attempt(preset_schema.validate_preset_alias, text),
                ]
                for text in aliases
            ],
            "chatbox_format": [[text, valid_chatbox_source_format(text)] for text in formats],
            "float": [[value, repr(value)] for value in floats],
            "language": [
                [code, info.code if (info := get_language_info(code)) else None]
                for code in ("ko", "ko-KR", "KO", "zh-CN", "zh", "zh-tw", "pt-BR", "", "xx")
            ],
            "secondary_source": [
                [provider, members, sorted(codes)]
                for provider in ("soniox", "gemini_transcribe", "qwen_audio", "deepgram")
                for members in ([],)
                for codes in (stt_secondary_source_language_codes(provider),)
            ]
            + [
                [
                    "rolling_free",
                    members,
                    sorted(
                        stt_secondary_source_language_codes("rolling_free", rolling_members=members)
                    ),
                ]
                for members in (
                    [],
                    ["gemini_transcribe"],
                    ["gemini_transcribe", "deepgram"],
                    ["elevenlabs_scribe"],
                )
            ],
            "connections": [
                [
                    model.value,
                    [item.value for item in supported_translation_connections(model)],
                    default_translation_connection(model).value,
                ]
                for model in TranslationModel
            ],
            "provider": [[*pair, provider_llm_for_translation(*pair)] for pair in pairs],
            "materialized": [
                [*pair, translation_after(materialize_canonical_translation_settings, *pair)]
                for pair in pairs
            ],
            "voice_route": [
                [*pair, list(routes), translation_after(reroute(*routes), *pair)]
                for pair in pairs
                for routes in ((direct,), (direct, "asr_llm"))
            ],
            "first_run": [
                [name, to_dict(new_settings_for_first_run(name))] for name in ("ko-KR", "xx")
            ],
            "reset": [
                [name, to_dict(new_settings_for_reset(name))]
                for name in ("zh-TW", "ja-JP", "ru-RU", "fr-FR")
            ],
        }
    lines = ",\n".join(
        f"{json.dumps(name)}: [\n"
        + ",\n".join(json.dumps(case, ensure_ascii=False) for case in cases)
        + "\n]"
        for name, cases in rules.items()
    )
    (OUTPUT / "rules.json").write_text(f"{{\n{lines}\n}}\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.release is not None:
        with mock.patch("uuid.uuid4", return_value=TELEMETRY_ID):
            write_release(arguments.release)
        return
    logging.disable()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for old in OUTPUT.glob("*.json"):
        old.unlink()
    released = export_releases()
    export_conversions(released)
    export_presets()
    export_rules()


if __name__ == "__main__":
    main()
