"""Write what the Python core answers over the CLI to protocol/values/catalog.

python scripts/protocol/export_catalog.py            write every file
python scripts/protocol/export_catalog.py --check    compare with the files already there

live.json       an isolated core, asked through the command line, with fixed devices
arguments.json  which command and query arguments are refused, and why
changes.json    what settings.apply does to the settings
privacy.json    settings.current for settings that hold private values
events.json     what each kind of subscriber receives
absent.json     what queries answer while nothing of that area is running
sound.json      what captures, the audio test, the microphone check, the recognition probe,
                the GPU search and an installation answer
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/catalog"
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).parent)]

from replay import SETTINGS, free_port, isolated_environment  # noqa: E402

SEND_PORT, RECEIVE_PORT = 19000, 19001
ANONYMOUS_ID = "00000000-0000-4000-8000-000000000001"
IDENTITIES = {
    "instance_id",
    "operation_id",
    "request_id",
    "turn_id",
    "utterance_id",
    "diagnostic_id",
    "observation_diagnostic_id",
    "host_pid",
    "occurred_at",
    "installation_id",
    "anonymous_id",
    "sequence",
    "diagnostic_sequence",
}
MICROPHONES = (("Headset (Example)", "MME"), ("Headset (Example)", "Windows WASAPI"))
LOOPBACK = "Speakers (Example) [Loopback]"


def devices(settings: object | None) -> dict[str, Any]:
    from puripuly_heart.config.audio_host_api import normalize_input_host_api

    selected = settings.intent.audio.input_host_api if settings is not None else ""
    actual = normalize_input_host_api(selected).actual_host_api
    return {
        "host_apis": ["MME", "Windows WASAPI"],
        "microphones": [
            {"name": name, "host_api": api, "selected_host_api": not actual or api == actual}
            for name, api in MICROPHONES
        ],
        "loopback_outputs": [LOOPBACK],
        "errors": {},
        "selected_input_host_api": selected,
    }


def adapters() -> tuple[object, ...]:
    from puripuly_heart.core.local_translation.devices import GemmaAdapter

    return (GemmaAdapter("gpu:0123456789abcdef01234567", "Example GPU", "Vulkan0"),)


def use_fixed_devices() -> None:
    from puripuly_heart.app.ports.client_messages import Message
    from puripuly_heart.app.ports.ui_models import OptionItem
    from puripuly_heart.app.services import application_audio_devices, application_control
    from puripuly_heart.app.services.ui_application import UiApplicationBoundary

    program = OptionItem(
        "process:generic:c:\\example\\game.exe", "Game", section="Applications", disabled=True
    )
    outputs = (
        OptionItem(
            "device:", "Auto", section="Output devices", message=Message("settings.default_option")
        ),
        OptionItem(f"device:{LOOPBACK}", LOOPBACK, section="Output devices"),
    )
    application_audio_devices.enumerate_audio_devices = devices
    application_control.gemma_device_choices = adapters
    UiApplicationBoundary.list_loopback_process_options = lambda _self: (program,)
    UiApplicationBoundary.list_loopback_capture_options = lambda _self: (program, *outputs)


def normalized_member(key: str, value: object, ports: dict[int, int]) -> object:
    if key == "query_arguments":
        return value
    if key == "child_turn_ids":
        return [f"<{key}>" for _ in value]
    if key in IDENTITIES and value not in (None, ""):
        return f"<{key}>"
    return normalized(value, ports)


def normalized(value: object, ports: dict[int, int]) -> object:
    if isinstance(value, dict):
        return {key: normalized_member(key, item, ports) for key, item in value.items()}
    if isinstance(value, list):
        return [normalized(item, ports) for item in value]
    if type(value) is int:
        return ports.get(value, value)
    return value


def steps() -> Iterator[list[str]]:
    yield ["capabilities"]
    from puripuly_heart.app.services.application_control import QUERIES

    for name in sorted(
        QUERIES - {"voice_input.interpret", "diagnostics.health", "diagnostics.history"}
    ):
        yield ["query", name]
    yield ["query", "presets.inspect", "--arguments", '{"include_configuration":true}']
    yield ["query", "unknown"]
    yield ["query", "app.status", "--arguments", '{"extra":1}']
    changes = {
        "locale": "ko",
        "overlay.background_alpha": 0.25,
        "translation.gpu_device_id": "gpu:0123456789abcdef01234567",
        "audio.input_host_api": "MME",
        "audio.input_device": "Headset (Example)",
        "audio.output_device": LOOPBACK,
        "languages": {"secondary_target": "ja"},
        "local_llm.model": "example",
    }
    yield ["command", "settings.apply", "--arguments", json.dumps({"changes": changes})]
    yield ["query", "settings.current"]
    yield ["query", "settings.choices"]
    yield ["query", "overlay.status"]
    yield ["query", "audio.devices"]
    yield ["command", "settings.apply", "--arguments", '{"changes":{"unknown":true}}']
    yield [
        *("command", "settings.apply", "--arguments", '{"changes":{"locale":"en"}}'),
        *("--expected-revision", "1"),
    ]
    yield ["presets", "rename", "2", "evening"]
    yield ["presets", "rename", "3", "evening"]
    yield ["presets", "rename", "3", "2"]
    yield ["presets", "save", "2"]
    yield ["presets", "save", "2"]
    yield ["presets", "apply", "3"]
    yield ["presets", "apply", "nowhere"]
    yield ["presets", "apply", "2", "--slot-revision", "77"]
    yield ["presets", "apply", "2"]
    yield ["secrets", "delete", "openai_api_key"]
    yield ["secrets", "delete", "unknown"]
    yield ["query", "secrets.presence"]
    yield ["asr", "set", "--channel", "peer", "--provider", "deepgram"]
    yield ["command", "capture.set", "--arguments", '{"channel":"peer","enabled":true}']
    yield ["command", "capture.set", "--arguments", '{"channel":"self","enabled":false}']
    yield ["command", "audio.retry"]
    yield ["models", "cancel"]
    yield ["gemma", "cancel"]
    yield ["overlay", "lock", "on"]
    yield ["overlay", "size", "small"]
    yield ["overlay", "reset-position"]
    yield ["overlay", "set", "off"]
    yield ["operation", "status", "unknown"]


def live() -> dict[str, Any]:
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    ports = {free_port(): SEND_PORT, free_port(): RECEIVE_PORT}
    send, receive = ports
    settings["intent"]["osc"].update(
        connection_mode="manual", port=send, send_port=send, receive_port=receive
    )
    settings["intent"]["stt"]["gpu_device_id"] = "vulkan:Vulkan3"
    settings["intent"]["translation"]["gpu_device_id"] = "vulkan:Vulkan3"
    with tempfile.TemporaryDirectory(prefix="catalog-", ignore_cleanup_errors=True) as name:
        directory = Path(name)
        config = directory / "settings.json"
        config.write_text(json.dumps(settings), encoding="utf-8")
        environment = isolated_environment(directory / "profile")
        environment["PYTHONUNBUFFERED"] = "1"
        environment["PURIPULY_STAND_IN_SCENES"] = str(directory / "scenes.jsonl")
        ready = directory / "ready.json"
        program = [sys.executable, str(Path(__file__).resolve()), "--host"]
        host = subprocess.Popen(
            [*program, "--config", str(config), "run-headless", "--ready-file", str(ready)],
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        client = [sys.executable, "-m", "puripuly_heart.main", "cli", "--config", str(config)]

        def ask(arguments: list[str], stdin: str = "") -> dict[str, Any]:
            answer = subprocess.run(
                [*client, *arguments],
                env=environment,
                input=stdin,
                capture_output=True,
                encoding="utf-8",
                timeout=60,
                check=False,
            )
            text = answer.stdout or answer.stderr
            output = json.loads(text)
            return {
                "arguments": arguments,
                "exit": answer.returncode,
                "output": normalized(output, ports),
            }

        try:
            deadline = time.monotonic() + 60
            while not ready.exists():
                if host.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("the isolated core did not start")
                time.sleep(0.05)
            recorded = [ask(arguments) for arguments in steps()]
            recorded.append(ask(["text", "submit", "--stdin"], "A typed line"))
            recorded.append(ask(["text", "submit", "--stdin"], " "))
            history = follow([*client, "events", "follow", "--after", "0"], environment)
            recorded.append(ask(["app", "stop", "--no-wait"]))
            host.wait(60)
        finally:
            if host.poll() is None:
                host.kill()
                host.wait()
    settings["intent"]["osc"].update(port=SEND_PORT, send_port=SEND_PORT, receive_port=RECEIVE_PORT)
    return {
        "settings": settings,
        "steps": recorded,
        "events": [normalized(event, ports) for event in history],
    }


def follow(client: list[str], environment: dict[str, str]) -> list[dict[str, Any]]:
    topics = ("operation", "settings", "capture", "transcript", "translation", "error")
    arguments = [part for topic in topics for part in ("--topic", topic)]
    with tempfile.TemporaryFile() as output:
        process = subprocess.Popen(
            [*client, *arguments, "--include-transcripts"],
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.DEVNULL,
        )
        try:
            process.wait(6)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        output.seek(0)
        lines = output.read().decode("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.endswith("}")]


def argument_cases() -> Iterator[tuple[str, object]]:
    for name in ("app.stop", "audio.diagnose", "audio.retry", "gemma.prepare", "gpu.discover"):
        yield name, {}
        yield name, {"extra": 1}
    yield "app.stop", []
    yield "unknown", {}
    for channel in ("self", "peer", "both", 1, None):
        yield "capture.set", {"channel": channel, "enabled": False}
        yield "translation.probe", {"channel": channel}
        yield "recognition.probe", {"channel": channel}
    yield "capture.set", {"channel": "self"}
    yield "capture.set", {"enabled": True}
    yield "capture.set", {"channel": "self", "enabled": 1}
    for enabled in (True, False):
        for channel in ("self", "peer"):
            for terms in (True, False, 1):
                yield (
                    "capture.set",
                    {"channel": channel, "enabled": enabled, "accept_terms": terms},
                )
    yield "translation.probe", {}
    yield "recognition.probe", {}
    for name in ("translation.set", "audio.test", "overlay.set", "voice_input.set"):
        for arguments in ({}, {"enabled": True}, {"enabled": 0}, {"enabled": None}):
            yield name, arguments
    for hand in ("left", "right", "both", None):
        yield "voice_input.set", {"enabled": True, "hand": hand}
    for locked in (True, "on"):
        yield "overlay.lock", {"locked": locked}
    for text in ("line", "", " \n\u3000", "\x1f", "\u200b", 5):
        yield "text.submit", {"text": text}
    for value in ("device:", "", 3):
        yield "audio.target.set", {"value": value}
    for name in ("secrets.set", "secrets.verify"):
        yield name, {"name": "openai_api_key"}
        yield name, {"name": "openai_api_key", "value": "key"}
        yield name, {"name": "openai_api_key", "value": ""}
        yield name, {"name": "", "value": "key"}
        yield name, {"name": 1, "value": "key"}
    for name in ("openai_api_key", "", 2):
        yield "secrets.delete", {"name": name}
    for preset in ("tiny", "xlarge", "huge", 1):
        yield "overlay.size", {"preset": preset}
    for name in ("models.install", "models.prepare", "models.cancel", "models.retry"):
        for arguments in ({}, {"backend": "cpu"}, {"backend": "gpu"}, {"backend": "npu"}):
            yield name, arguments
        yield name, {"backend": 1}
    for identifiers in ([], ["a", "b"], ["a", "a"], [""], [1], "a", None):
        yield "models.install", {"model_ids": identifiers}
    for verify in (True, "yes"):
        yield "models.prepare", {"verify_checksums": verify}
    for name in ("models.download", "models.delete", "models.cancel"):
        for identifier in ("model", "", 1):
            yield name, {"model_id": identifier}
    yield "models.download", {}
    for source in ("auto", "huggingface", "modelscope", "hf-mirror", "hf_mirror", None):
        yield "models.download", {"model_id": "model", "source": source}
    for directory in ("C:\\models", " ", 1):
        yield "models.import", {"model_id": "model", "directory": directory}
    yield "models.import", {"model_id": "model"}
    for provider in ("qq", "discord", "openrouter", "chatgpt", "github", 1):
        yield "auth.logout", {"provider": provider}
        yield "auth.login", {"provider": provider}
        for extra in (
            {"open_browser": True},
            {"open_browser": "yes"},
            {"key_only": True},
            {"key_only": 1},
            {"credential": "c"},
            {"qq_identity": "i", "credential": "c"},
            {"qq_identity": "i", "credential": "c", "open_browser": True},
            {"qq_identity": "", "credential": "c"},
        ):
            yield "auth.login", {"provider": provider, **extra}
    for action in ("begin", "change", "apply", "cancel", "reset", 1):
        yield "overlay.calibrate", {"action": action}
        yield "overlay.calibrate", {"action": action, "field": "distance"}
    for field, value in (
        ("anchor", "head_locked"),
        ("anchor", "floor"),
        ("offset_x", -2),
        ("offset_y", "1"),
        ("offset_x", True),
        ("distance", 0.5),
        ("distance", 0),
        ("text_scale", -1.0),
        ("background_alpha", 1),
        ("background_alpha", 1.01),
        ("depth", 1),
        (1, 1),
    ):
        yield "overlay.calibrate", {"action": "change", "field": field, "value": value}
    for slot in (1, 3, 0, 4, "1", True):
        yield "presets.save", {"slot": slot}
        yield "presets.rename", {"slot": slot, "alias": "name"}
        yield "presets.apply", {"selector": slot}
    for revision in (0, 9, -1, "1", True, None):
        yield "presets.save", {"slot": 1, "slot_revision": revision}
        yield "presets.rename", {"slot": 1, "alias": "", "slot_revision": revision}
        yield "presets.apply", {"selector": 1, "slot_revision": revision}
    yield "presets.save", {}
    yield "presets.save", {"slot": 1, "configuration": {}}
    yield "presets.save", {"slot": 1, "configuration": []}
    yield "presets.save", {"slot": 1, "alias": "name"}
    yield "presets.rename", {"slot": 1}
    yield "presets.rename", {"slot": 1, "alias": 1}
    yield "presets.apply", {}
    yield "presets.apply", {"selector": ""}
    yield "presets.apply", {"selector": "가" * 128}
    yield "presets.apply", {"selector": "가" * 129}
    yield "provider.apply", {}
    yield "provider.apply", {"channel": "self"}
    for channel in ("self", "peer", "both", "all", 1):
        yield "provider.apply", {"channel": channel, "provider": "deepgram"}
    for provider in ("local_qwen", "local_parakeet_v3", "whisper", 1):
        yield "provider.apply", {"channel": "self", "provider": provider}
        yield "provider.apply", {"self": provider}
    yield "provider.apply", {"self": "deepgram", "peer": "soniox"}
    yield "provider.apply", {"self": "deepgram", "provider": "soniox"}
    yield "settings.apply", {}
    yield "settings.apply", {"changes": {}}
    yield "settings.apply", {"changes": []}
    yield "settings.apply", {"changes": {"locale": "ko"}, "locale": "ko"}
    yield "settings.apply", {"locale": "ko"}
    yield "settings.apply", {"unknown": 1}
    for name, value in setting_cases():
        yield "settings.apply", {"changes": {name: value}}


def setting_cases() -> Iterator[tuple[str, object]]:
    from puripuly_heart.app.services import application_control as control

    for name in sorted(control.SETTINGS_FIELDS):
        for value in (True, 0, 1, 0.5, -1, "", "text", None, [], ["en"], {}):
            yield name, value
    providers = ("local_cpu_auto", "local_orukeet", "custom_offline", "whisper")
    for name in ("stt.provider", "peer_stt.provider"):
        for value in providers:
            yield name, value
    for value in (["deepgram"], ["deepgram", "gemini_transcribe"], ["deepgram"] * 2, ["soniox"]):
        yield "stt.cloud_free_tier_providers", value
    for value in ("legacy", "official"):
        yield "stt.custom.realtime_profile", value
    for name in ("translation.self_voice_route", "translation.peer_voice_route"):
        for value in ("asr_llm", "gemini-4-live-translate"):
            yield name, value
    for value in ("gemma4_26b_31b", "managed_gemma", "custom_http", "gpt_4"):
        yield "translation.model", value
        yield "translation.previous_llm_model", value
    for value in ("managed", "gpu", "azure"):
        yield "translation.connection", value
    for value in (
        {"gpt_6_luna": "chatgpt"},
        {"gpt_6_luna": "managed"},
        {"gpt_4": "managed"},
        {"gpt_6_luna": 1},
    ):
        yield "translation.connection_history", value
    for value in ("beijing", "singapore", "tokyo"):
        yield "translation.qwen.region", value
    hosts = (
        "ws1.cn-beijing.maas.aliyuncs.com",
        "https://WS1.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
        "http://ws1.cn-beijing.maas.aliyuncs.com",
        "-ws.cn-beijing.maas.aliyuncs.com",
        " ",
    )
    for region in ("beijing", "singapore"):
        for value in hosts:
            yield f"translation.qwen.{region}.api_host", value
    for value in ("steamvr", "desktop", "both"):
        yield "overlay.target", value
    for value in ("managed", "openai", "gemini", "chatgpt", "custom"):
        yield "photo.route", value
    for value in ("auto", "pixel_xyxy", "pixels"):
        yield "photo.coordinates", value
    for value in (
        "http://127.0.0.1:11434/v1",
        "https://example.test",
        "https://example.test/",
        "https://example.test/chat/completions/",
        "https://user@example.test",
        "https://example.test/?key=1",
        "https://example.test:0",
        "https://example.test:",
        "http://300.1.1.1",
        "http://[::1]:8000/v1",
        "ftp://example.test",
        "example.test",
    ):
        yield "photo.base_url", value
        yield "local_llm.base_url", value
    for value in (
        "{}",
        '{"temperature":0.2}',
        '{"model":"x"}',
        '{"api_key":"x"}',
        '{"response_format":{"model":{"input":1}}}',
        '{"nested":{"tools":[]}}',
        '{"number":NaN}',
        "[]",
        "{",
    ):
        yield "photo.extra_body_json", value
        yield "local_llm.extra_body_json", value
        yield "stt.custom.extra_json", value
    for value in ("tiny", "xlarge", "huge"):
        yield "overlay.desktop_size", value
    for name in ("self_vad.speech_threshold", "peer_vad.speech_threshold"):
        for value in (0.1, 0.09, 1.0, 1.1):
            yield name, value
    for value in (["en", "ko"], ["en", "xx"]):
        yield "peer_expected_languages", value
    for value in (
        {"source": "ja"},
        {"source": ""},
        {"secondary_source": ""},
        {"peer_source": "", "peer_target": ""},
        {"peer_source_mode": "auto"},
        {"peer_source_mode": "always"},
        {"target": "xx"},
        {"target": 1},
        {"mode": "auto"},
    ):
        yield "languages", value
    for value in (
        {"source_language": "ko", "terms": ["a"] * 100},
        {"source_language": "ko", "terms": ["a"] * 101},
        {"source_language": "xx", "terms": []},
        {"source_language": "ko", "terms": [1]},
        {"source_language": "ko"},
    ):
        yield "custom_vocabulary", value
    for value in (
        "{original} ({translation})",
        "{translation}",
        "{original}",
        "{previous_original} {translation}",
        "{previous_original:5}\\n{translation}",
        "{translation}" + "가" * 107,
        "{translation}" + "가" * 108,
    ):
        yield "chatbox.source.format", value
    for value in (
        {"mode": "off", "receive_port": 9001},
        {"mode": "manual", "send_port": 9000, "receive_port": 9001},
        {"mode": "manual", "send_port": 0, "receive_port": 9001},
        {"mode": "manual", "send_port": 9000, "receive_port": 65536},
        {"mode": "auto", "receive_port": 9001},
        {"mode": "manual", "send_port": 9000},
    ):
        yield "osc.connection", value


def query_cases() -> Iterator[tuple[str, object]]:
    yield "unknown", {}
    yield "capture.channels", {}
    yield "app.status", {"extra": 1}
    yield "settings.current", []
    yield "diagnostics.health", {"extra": 1}
    for value in (True, 1, None):
        yield "presets.inspect", {"include_configuration": value}
        yield "photo.status", {"refresh": value}
    yield "photo.status", {"extra": True}
    for transcript in ("caption on", "", " ", "가" * 512, "가" * 513, 1):
        yield "voice_input.interpret", {"transcript": transcript}
    yield "voice_input.interpret", {}


def refusal(check: Any) -> str | None:
    from puripuly_heart.app.services.application_control import InvalidArgumentsError

    try:
        check()
    except InvalidArgumentsError as error:
        return str(error)
    return None


def arguments() -> dict[str, Any]:
    from puripuly_heart.app.services import application_control as control

    locales = ("en", "ko", "zh-CN", "ja", "ru")
    commands = []
    for name, values in argument_cases():
        error = refusal(
            lambda name=name, values=values: control._validate_command_args(
                name, values, locale_choices=locales
            )
        )
        commands.append({"name": name, "arguments": values, "error": error})
    queries = []
    owner = absent_owner(base_settings())
    for name, values in query_cases():
        error = refusal(lambda name=name, values=values: asyncio.run(owner.query(name, values)))
        queries.append({"name": name, "arguments": values, "error": error})
    return {"commands": commands, "queries": queries}


def base_settings() -> Any:
    from puripuly_heart.config.settings_vnext import serialization

    raw = json.loads(SETTINGS.read_text(encoding="utf-8"))
    raw["intent"]["telemetry"]["enabled"] = True
    raw["state"]["telemetry"]["anonymous_id"] = ANONYMOUS_ID
    return serialization.from_dict(raw)


def change_cases() -> Iterator[dict[str, object]]:
    yield {"locale": "ja", "clipboard.enabled": True, "readings.japanese_furigana": True}
    yield {"readings.korean_romanization": True, "readings.mandarin_pinyin": True}
    yield {
        "photo.enabled": False,
        "photo.route": "custom",
        "photo.base_url": " https://example.test/v1 ",
        "photo.model": " vision ",
        "photo.extra_body_json": '{"temperature":1}',
        "photo.coordinates": "pixel_xyxy",
        "photo.delete_translated": True,
    }
    yield {"photo.extra_body_json": "", "photo.base_url": "https://example.test"}
    yield {"chatbox.source.enabled": True, "chatbox.source.format": "{translation} / {original}"}
    yield {"chatbox.source.format": "{original} ({translation})"}
    yield {"chatbox.activation_notice.enabled": False, "vrc_mic_intercept.enabled": True}
    yield {
        "overlay.target": "desktop",
        "overlay.translation.enabled": False,
        "overlay.peer_original.enabled": False,
        "overlay.vr_compatibility_mode": True,
        "overlay.background_alpha": 0,
        "overlay.swap_caption_languages": True,
        "overlay.desktop_size": "tiny",
    }
    yield {"self_vad.speech_threshold": 1, "peer_vad.speech_threshold": 0.25}
    yield {"peer_vad.hangover_ms": 0, "peer_vad.pre_roll_ms": 250}
    yield {"peer_expected_languages": ["en", "ja", "en"]}
    yield {"stt.gpu_device_id": "auto", "translation.gpu_device_id": "vulkan:Vulkan0"}
    yield {"stt.gpu_device_id": "Vulkan7"}
    yield {"translation.gpu_device_id": "gpu:0123456789abcdef01234567"}
    yield {"translation.qwen.region": "singapore"}
    yield {
        "translation.qwen.beijing.api_host": (
            "https://WS1.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
        )
    }
    yield {"translation.qwen.singapore.api_host": ""}
    yield {"translation.http_extension_id": ""}
    yield {"translation.http_extension_id": "example"}
    yield {"translation.http_extension_id": "missing"}
    yield {"translation.self_voice_route": "gemini-4-live-translate"}
    yield {"translation.peer_voice_route": "gemini-4-live-translate"}
    yield {
        "local_llm.base_url": "https://example.test/v1/",
        "local_llm.model": "example",
        "local_llm.extra_body_json": '{"temperature":0.1}',
    }
    yield {"local_llm.extra_body_json": '{"model":"other"}'}
    yield {
        "stt.custom.endpoint": "https://example.test/v1",
        "stt.custom.model": "whisper",
        "stt.custom.extra_json": '{"a":[1,2]}',
        "stt.custom.realtime_profile": "official",
    }
    yield {
        "stt.elevenlabs_scribe.enable_speaker_diarization": True,
        "stt.soniox.enable_speaker_diarization": True,
    }
    yield {"prompts.system_prompt_override": "Translate."}
    yield {"prompts.value": "  "}
    yield {"stt.provider": "local_qwen", "peer_stt.provider": "deepgram"}
    yield {"stt.provider": "custom_realtime"}
    yield {"stt.cloud_free_tier_providers": ["deepgram", "elevenlabs_scribe"]}
    yield {"audio.input_host_api": "MME", "audio.input_device": "Headset (Example)"}
    yield {"audio.input_host_api": "Windows WASAPI (Compatibility Mode)"}
    yield {"audio.input_host_api": "ASIO"}
    yield {"audio.input_device": "Other"}
    yield {"audio.output_device": LOOPBACK}
    yield {"audio.output_device": "Other"}
    from puripuly_heart.config.translation_values import (
        TRANSLATION_CONNECTIONS_BY_MODEL,
        TranslationConnection,
    )

    for model, connections in TRANSLATION_CONNECTIONS_BY_MODEL.items():
        yield {"translation.model": model.value}
        for connection in connections:
            yield {"translation.model": model.value, "translation.connection": connection.value}
    for connection in TranslationConnection:
        yield {"translation.connection": connection.value}
    yield {
        "translation.model": "gpt_6_luna",
        "translation.connection_history": {"gpt_6_luna": "official_byok"},
    }
    yield {"translation.previous_llm_model": "local_llm"}
    yield {"translation.previous_llm_model": None}
    yield {"osc.connection": {"mode": "off", "receive_port": 9100}}
    yield {"osc.connection": {"mode": "manual", "send_port": 9200, "receive_port": 9100}}
    yield {"custom_vocabulary": {"source_language": "ko", "terms": ["퓨리", "퓨리"]}}
    yield {"custom_vocabulary": {"source_language": "ko", "terms": []}}
    yield {"languages": {"source": "ja", "target": "ko"}}
    yield {"languages": {"secondary_source": "en", "secondary_target": "en"}}
    yield {"languages": {"secondary_source": "ko"}}
    yield {"languages": {"peer_source": "", "peer_target": "", "peer_source_mode": "auto"}}
    yield {"telemetry.enabled": False}
    yield {"telemetry.enabled": True}
    yield {
        "languages": {"source": "ja"},
        "custom_vocabulary": {"source_language": "ja", "terms": []},
    }


def difference(before: object, after: object, path: str = "") -> dict[str, object]:
    if isinstance(before, dict) and isinstance(after, dict) and before.keys() == after.keys():
        found: dict[str, object] = {}
        for key, value in before.items():
            found.update(difference(value, after[key], f"{path}/{key}"))
        return found
    same = type(before) is type(after) and before == after
    return {} if same else {path: after}


def changes() -> dict[str, Any]:
    from puripuly_heart.app.services import application_control as control
    from puripuly_heart.app.services.canonical_settings_persistence import SettingsOwner
    from puripuly_heart.config.settings_vnext import serialization

    use_fixed_devices()
    before = base_settings()
    extension = SimpleNamespace(definition=SimpleNamespace(id="example"))
    received: list[object] = []

    async def apply(updated: object, **_options: object) -> bool:
        received.append(updated)
        return True

    owner = SimpleNamespace(
        application=SimpleNamespace(
            compatibility_settings=lambda: before,
            http_extension_registry=lambda: SimpleNamespace(
                snapshot=SimpleNamespace(extensions=(extension,))
            ),
            apply_settings=apply,
            apply_providers=apply,
        ),
        settings=SimpleNamespace(
            materialize_translation=lambda value: SettingsOwner.materialize_translation(
                None, value
            ),
            with_telemetry_enabled=lambda value, enabled: SettingsOwner.with_telemetry_enabled(
                None, value, enabled
            ),
        ),
        gpu=lambda: SimpleNamespace(
            snapshot=SimpleNamespace(devices=(SimpleNamespace(device_id="Vulkan7"),))
        ),
        locale_choices=("en", "ko", "zh-CN", "ja", "ru"),
    )
    owner._validate_settings_changes = (
        control.ApplicationControlOwner._validate_settings_changes.__get__(owner)
    )
    cases = []
    source = serialization.to_dict(before)
    for requested in change_cases():
        received.clear()
        error = refusal(
            lambda requested=requested: asyncio.run(
                control.ApplicationControlOwner._apply_fields(owner, {"changes": requested})
            )
        )
        changed = difference(source, serialization.to_dict(received[0])) if received else None
        cases.append({"changes": requested, "error": error, "changed": changed})
    return {"settings": source, "cases": cases}


def privacy() -> dict[str, Any]:
    from puripuly_heart.config.settings_vnext import serialization

    raw = serialization.to_dict(base_settings())
    intent = raw["intent"]
    intent["local_llm"].update(
        base_url="https://user:pass@example.test/v1", extra_body={"max": 1, "note": "sk-abcdefgh1"}
    )
    intent["photo"].update(
        base_url="https://example.test/v1?token=1", model="vision", extra_body={"seed": 3}
    )
    intent["stt"]["custom"].update(
        endpoint="https://example.test/v1", model="m", extra={"max_tokens": 5, "prompt": "text"}
    )
    intent["stt"]["custom_terms"] = {"ko": ["word"], "en": []}
    intent["prompts"]["system_prompt_override"] = "Translate."
    owner = absent_owner(serialization.from_dict(raw))
    return {
        "settings": serialization.to_dict(owner.settings.committed_settings),
        "output": normalized(asyncio.run(owner.query("settings.current", {})), {}),
    }


def absent_owner(settings: Any) -> Any:
    from puripuly_heart.app.ports.settings_view import PhotoStatusSnapshot
    from puripuly_heart.app.services.application_control import ApplicationControlOwner
    from puripuly_heart.app.services.application_control_events import ControlEvents

    async def nothing(*_args: object, **_options: object) -> tuple[object, ...]:
        return ()

    async def photo_status(*, refresh: bool) -> object:
        return PhotoStatusSnapshot(None)

    state = SimpleNamespace(peer_translation_eula_accepted=False)
    application = SimpleNamespace(
        photo_status=photo_status,
        refresh_model_assets=nothing,
        state=lambda: state,
        dashboard_managed_auth_action=lambda: "none",
        dashboard_managed_auth_prompt_kind=lambda: "none",
        managed_auth_last_failure_kind=lambda: "none",
        _runtime_logging=SimpleNamespace(),
    )
    committed = SimpleNamespace(
        canonical=settings, committed_settings=settings, require_committed=lambda: settings
    )
    pipeline = SimpleNamespace(local_asr_runtime=None, current=None, output_runtime=None)

    async def ready(candidates: tuple[object, ...], **_options: object) -> list[tuple[()]]:
        return [() for _ in candidates]

    application.preset_runtime_converged = lambda _candidate: False
    application.http_extension_registry = lambda: None
    return ApplicationControlOwner(
        application=application,
        settings=committed,
        pipeline=pipeline,
        results=None,
        events=ControlEvents(),
        provisioning=lambda: None,
        gpu=lambda: None,
        peer=lambda: None,
        calibration=lambda: None,
        gemma=lambda: None,
        sync_ui=lambda: None,
        locale_choices=(),
        localize=lambda key: key,
        gemma_selection=lambda _settings: None,
        instance_id="instance",
        preset_readiness=SimpleNamespace(inspect=ready),
    )


def absent() -> dict[str, Any]:
    from puripuly_heart.config.translation_values import GEMINI_LIVE_TRANSLATE_VOICE_ROUTE

    ordinary = base_settings()
    translation = replace(
        ordinary.intent.translation,
        self_voice_route=GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
        peer_voice_route=GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
    )
    direct = replace(ordinary, intent=replace(ordinary.intent, translation=translation))
    photos = {
        name: replace(ordinary, intent=replace(ordinary.intent, photo=photo))
        for name, photo in (
            ("photo_off", replace(ordinary.intent.photo, enabled=False)),
            ("photo_gemini", replace(ordinary.intent.photo, route="gemini")),
        )
    }

    def answer(settings: Any, name: str, arguments: dict[str, Any] | None = None) -> object:
        output = asyncio.run(absent_owner(settings).query(name, arguments or {}))
        return normalized(output, {})

    return {
        "ordinary": {
            name: answer(ordinary, name)
            for name in (
                "capture.channels",
                "gpu.status",
                "models.status",
                "photo.status",
                "providers.status",
                "voice_input.status",
            )
        },
        "interpret": answer(ordinary, "voice_input.interpret", {"transcript": "captions on"}),
        "direct_voice": answer(direct, "capture.channels"),
        **{name: answer(settings, "photo.status") for name, settings in photos.items()},
    }


def events() -> dict[str, Any]:
    from uuid import UUID

    from puripuly_heart.app.services.application_control_events import ControlEvents
    from puripuly_heart.domain.events import (
        SelfTurnPresentation,
        SelfTurnTargetPresentation,
        UIEvent,
        UIEventType,
    )
    from puripuly_heart.domain.models import Translation

    turn = UUID(int=1)

    def presented(status: str, closed: bool, *targets: tuple[str, str | None]) -> UIEvent:
        payload = SelfTurnPresentation(
            utterance_id=turn,
            turn_generation=0,
            turn_order=0,
            revision=0,
            source_revision=1,
            source_text="typed",
            source_language="ko",
            source_closed=closed,
            status=status,
            targets=tuple(
                SelfTurnTargetPresentation(
                    "en", 1, state, Translation(turn, text) if text is not None else None
                )
                for state, text in targets
            ),
            created_at=0.0,
        )
        return UIEvent(UIEventType.SELF_TURN_UPDATED, turn, payload, channel="self")

    pending, blank = ("pending", None), ("ready", " ")
    one, two = ("ready", "one"), ("ready", "two")
    stories = {
        "complete": [
            presented("active", False, pending),
            presented("active", True, pending, pending),
            presented("active", True, pending, two),
            presented("active", True, pending, two),
            presented("complete", True, one, two),
            presented("complete", True, one, two),
        ],
        "first seen complete": [presented("complete", True, one)],
        "blank translation": [presented("active", True, blank), presented("complete", True, one)],
        "failed": [presented("failed", True, ("failed", None)), presented("complete", True, one)],
        "cancelled": [presented("cancelled", False, pending), presented("complete", True, one)],
        "expired": [
            presented("active", True, pending),
            presented("expired", True, pending),
            presented("complete", True, one),
        ],
    }
    published = {}
    for name, story in stories.items():
        owner = ControlEvents(instance_id="instance")
        lengths = []
        for event in story:
            owner.publish_ui(event)
            lengths.append(len(owner.history))
        published[name] = {"after_each": lengths, "events": copy.deepcopy(list(owner.history))}

    source = ControlEvents(instance_id="instance")
    for event in stories["complete"]:
        source.publish_ui(event)
    source.publish({"topic": "settings", "revision": 4})
    source.publish({"topic": "capture", "channel": "peer"})
    evicted = ControlEvents(instance_id="instance")
    for revision in range(300):
        evicted.publish({"topic": "settings", "revision": revision})

    async def received(owner: ControlEvents, **request: Any) -> list[dict[str, Any]]:
        options = {
            "topics": [],
            "channel": None,
            "include_transcripts": False,
            "include_translations": False,
            "after": 0,
            **request,
        }
        subscription = owner.subscribe(**options)
        found = []
        while True:
            try:
                found.append(await asyncio.wait_for(anext(subscription), 0.05))
            except TimeoutError, StopAsyncIteration:
                break
        return found

    requests: list[dict[str, Any]] = [
        {},
        {"include_transcripts": True},
        {"include_translations": True},
        {"topics": ["transcript"], "include_transcripts": True, "include_translations": True},
        {"channel": "self"},
        {"channel": "peer"},
        {"after": 3},
        {"after": 99},
        {"after": None},
        {"after": 1, "cursor_instance_id": "instance"},
        {"after": 1, "cursor_instance_id": "another"},
        {"after": None, "cursor_instance_id": "another"},
    ]
    return {
        "turns": published,
        "history": list(source.history),
        "subscribers": [
            {"request": request, "received": asyncio.run(received(source, **request))}
            for request in requests
        ],
        "evicted": [
            {"after": after, "received": asyncio.run(received(evicted, after=after))[:2]}
            for after in (0, 43, 44)
        ],
    }


TEST_STATES = ("off", "pending", "ready", "failed", "stopping")
VR_MICROPHONES = (
    ("MME", "Microphone (USB)"),
    ("MME", "Steam Streaming Microphone"),
    ("Windows WASAPI", "Virtual Desktop Audio"),
    ("Windows WASAPI", "Headset (Example)"),
    ("Windows WASAPI", "Steam Streaming Microphone"),
    ("Windows DirectSound", "Headset (Example)"),
    ("Windows WASAPI", "PICO Streaming Virtual Audio"),
)


def tested_channel(state: str, reason: str) -> Any:
    from puripuly_heart.app.services import audio_test

    source = object() if state == "ready" else None
    session = audio_test._ChannelSession(
        runtime=SimpleNamespace(source=source, has_resources=source is not None)
    )
    session.speech_threshold = None if state == "off" else 0.5
    if state == "failed":
        audio_test.AudioTestSessionOwner._fail_session(session, reason, None)
    else:
        session.state = state
    if state == "ready":
        session.meter_level, session.speech_probability = 0.25, 0.75
        session.speech_detected = True
    return session


def audio_tests() -> Iterator[dict[str, Any]]:
    from puripuly_heart.app.services.audio_test import AudioTestSessionOwner

    async def yes(**_options: object) -> bool:
        return True

    for own in TEST_STATES:
        for peer in TEST_STATES:
            tester = AudioTestSessionOwner(None, None, None, None)
            tester._sessions.update(
                self=tested_channel(own, "no_audio_frames"),
                peer=tested_channel(peer, "target_unavailable"),
            )

            async def ready(states: tuple[str, str] = (own, peer)) -> bool:
                return states == ("ready", "ready")

            owner = absent_owner(base_settings())
            application = owner.application
            application.start_audio_test = yes
            application.wait_audio_test_ready = ready
            application.audio_test_snapshot = lambda tester=tester: tester.snapshot
            application.audio_test_start_revision = lambda: 0
            owner._operations["one"] = SimpleNamespace(audio_test_revision=0)
            answer = asyncio.run(
                owner._dispatch("audio.test", {"enabled": True}, operation_id="one")
            )
            yield {"self": own, "peer": peer, "answer": normalized(answer, {})}


def candidate_cases() -> Iterator[dict[str, Any]]:
    from puripuly_heart.app.services import application_audio_devices as found
    from puripuly_heart.core.audio import source

    names = list(dict.fromkeys(api for api, _name in VR_MICROPHONES))
    devices = [
        {"name": name, "hostapi": names.index(api), "max_input_channels": 1}
        for api, name in VR_MICROPHONES
    ]
    found.import_sounddevice = lambda: SimpleNamespace(
        query_hostapis=lambda: [{"name": name} for name in names],
        query_devices=lambda: devices,
        default=SimpleNamespace(device=(0, 0)),
    )
    for host_api, device, current in (
        ("", "", 0),
        ("MME", "Steam Streaming Microphone", 1),
        ("Windows WASAPI", "Headset (Example)", 3),
        ("Windows WASAPI (Compatibility Mode)", "headset (example)", None),
        ("", "Virtual Desktop Audio", 2),
        ("Windows WASAPI", "Gone", None),
    ):
        source.observe_microphone_test_route = lambda current=current, **_options: SimpleNamespace(
            resolved_device_idx=current, should_attempt_open=current is not None
        )
        chosen = found.enumerate_microphone_diagnostic_candidates(
            input_host_api=host_api, input_device=device, max_candidates=4
        )
        yield {
            "host_api": host_api,
            "device": device,
            "current": current,
            "chosen": [candidate.device_index for candidate in chosen],
        }


def diagnosis_cases() -> Iterator[dict[str, Any]]:
    from puripuly_heart.app.ports.audio_test import AudioDiagnosticCandidate, AudioTestCaptureState
    from puripuly_heart.app.services import audio_test
    from puripuly_heart.core.audio.audio_test_vad import AudioTestVadSample

    def sample(level: float, probability: float) -> Any:
        return AudioTestVadSample(
            level=level, probability=probability, speech=probability >= 0.5, threshold=0.5
        )

    quiet, loud, spoken = sample(0.0005, 0.1), sample(0.3, 0.2), sample(0.4, 0.9)
    routes = {
        "refused": (False, 0, (), "source_open_failed"),
        "opened": (True, 0, (), None),
        "quiet": (True, 2, (quiet, quiet), None),
        "loud": (True, 2, (quiet, loud), None),
        "spoken": (True, 3, (quiet, loud, spoken), None),
    }

    class Capture:
        async def capture(self, request: Any, *, runtime: Any) -> None:
            opened, frames, samples, failure = routes[request.opener]
            if opened:
                request.opened_callback(request.generation, {}, ())
            for index in range(frames):
                request.frame_callback(request.generation, samples[index : index + 1])
            if failure is not None:
                request.failure_callback(request.generation, failure, None, None)

    class Captures:
        def __init__(self, running: tuple[str, ...], breaks: bool) -> None:
            self.running, self.breaks = set(running), breaks

        def state(self, channel: str) -> Any:
            on = channel in self.running
            return AudioTestCaptureState(enabled=on, busy=on, source_open=on)

        async def set_enabled(self, channel: str, enabled: bool) -> None:
            if enabled and self.breaks:
                raise RuntimeError("not restored")
            (self.running.add if enabled else self.running.discard)(channel)

    probe = SimpleNamespace(reconfigure=lambda _settings: None, process=lambda samples: samples)
    for tried, current, running, breaks in (
        ((), 0, (), False),
        (("spoken",), 0, (), False),
        (("refused", "quiet", "spoken", "loud"), 0, ("self",), False),
        (("refused", "refused"), 0, ("self", "peer"), False),
        (("quiet", "loud"), None, ("peer",), True),
        (("opened", "refused"), 0, (), False),
    ):
        owner = audio_test.AudioTestSessionOwner(
            Capture(),
            None,
            lambda _channel: SimpleNamespace(speech_threshold=0.5),
            Captures(running, breaks),
        )
        candidates = tuple(
            AudioDiagnosticCandidate("MME", f"Microphone {index}", index, 1, index == current)
            for index in range(len(tried))
        )
        answer = asyncio.run(
            owner.diagnose(
                candidates=candidates,
                plan_factory=lambda candidate, tried=tried: audio_test.AudioTestChannelPlan(
                    opener=tried[candidate.device_index], probe_factory=lambda _settings: probe
                ),
                input_host_api="MME",
                input_device="Microphone 0",
            )
        )
        for item in answer["diagnosis"]["candidates"]:
            item["elapsed_ms"] = 0
        yield {
            "tried": list(tried),
            "current": current,
            "running": list(running),
            "restores": not breaks,
            "answer": normalized(answer, {}),
        }


def probe_cases() -> Iterator[dict[str, Any]]:
    from contextlib import asynccontextmanager

    from puripuly_heart.app.services import recognition_probe
    from puripuly_heart.app.services.application_control import _json
    from puripuly_heart.core.stt.recognition_probe import RecognitionProbeOutcome

    class Engine:
        is_live = True
        probe_sessions: tuple[()] = ()
        probe_session_factory = object()
        scoped_settings_scope = "scope"

        def __init__(self, provider: str) -> None:
            self.probe_settings = SimpleNamespace(
                source_language="ko",
                source_mode="manual",
                provider_id=provider,
                target_sample_rate_hz=16000,
            )

        def watchdog_resolver(self, _settings: object) -> None:
            return None

    recognition_probe.ScopedRecognitionEngine = Engine
    heard = RecognitionProbeOutcome("succeeded", None, "authoritative_turn_final", "deepgram", None)
    for name, provider, result, revisions in (
        ("heard", "deepgram", heard, (3, 3)),
        ("nothing", "deepgram", replace(heard, result="empty", final_event=None), (3, 3)),
        ("broken", "deepgram", RuntimeError("broken"), (3, 3)),
        ("outdated", "deepgram", heard, (3, 4)),
        ("free", "rolling_free", heard, (3, 3)),
        ("cancelled", "deepgram", asyncio.CancelledError(), (3, 3)),
    ):

        async def recognize(*_arguments: object, result: Any = result) -> Any:
            if isinstance(result, BaseException):
                raise result
            return result

        recognition_probe.recognize_probe_audio = recognize
        engine = Engine(provider)

        @asynccontextmanager
        async def isolated(*_arguments: object, engine: Engine = engine) -> Any:
            yield engine, 1

        handle = SimpleNamespace(
            generation=1, current_provider_generation=lambda engine=engine: (engine, 1)
        )
        runtime = SimpleNamespace(
            recognition_probe_handle=lambda _channel, handle=handle: handle,
            isolated_recognition_provider=isolated,
        )
        seen = iter(revisions)
        answer = asyncio.run(
            recognition_probe.run_recognition_probe(
                lambda runtime=runtime: runtime,
                "self",
                None,
                lambda seen=seen: next(seen),
            )
        )
        yield {
            "name": name,
            "provider": provider,
            "revisions": list(revisions),
            "answer": normalized(_json(answer), {}),
        }


def capture_cases() -> Iterator[dict[str, Any]]:
    from puripuly_heart.core.local_asr.local_asr_provider_runtime import (
        ProviderRuntimeChannelSnapshot,
    )
    from puripuly_heart.core.peer_capture import PeerCaptureSessionSnapshot
    from puripuly_heart.core.self_capture import SelfCaptureSessionSnapshot

    async def nothing(*_arguments: object, **_options: object) -> None:
        return None

    settings = base_settings()
    blank = {
        "generation": 1,
        "runtime_signature": None,
        "admission_reason": None,
        "has_vad": False,
        "has_loop_task": False,
        "cleanup_debt": 0,
        "closed": False,
    }
    target = {
        "target_status": None,
        "capture_target": None,
        "resolved_target": None,
        "language": None,
    }
    for channel in ("self", "peer"):
        for state, provider_status, on, reason, unavailable in (
            ("stopped", "detached", False, None, None),
            ("running", "ready", True, None, None),
            ("faulted", "failed", True, "provider_failed", None),
            ("faulted", "detached", True, "source_open_failed", None),
            ("faulted", "detached", True, "target_unavailable", "process_missing"),
        ):
            if unavailable is not None and channel == "self":
                continue
            running = state == "running"
            stt = settings.intent.stt if channel == "self" else settings.intent.peer_stt
            provider = stt.provider
            values = {
                **blank,
                "state": state,
                "provider_status": provider_status,
                "desired_active": on,
                "effective_active": running,
                "provider_id": provider if running else None,
                "failure_reason": reason,
                "has_source": running,
            }
            if channel == "peer":
                snapshot: object = PeerCaptureSessionSnapshot(
                    **values,
                    **target,
                    target_reason=unavailable,
                    retry_available=unavailable is not None,
                )
            else:
                snapshot = SelfCaptureSessionSnapshot(**values)
            owner = absent_owner(settings)
            capture = SimpleNamespace(snapshot=snapshot)
            attached = ProviderRuntimeChannelSnapshot(
                channel, provider, None, "active", 1, False, True
            )
            owner.pipeline.local_asr_runtime = SimpleNamespace(
                snapshot=SimpleNamespace(channels=(attached,) if running else ())
            )
            if channel == "self":
                owner.pipeline.self_capture = capture
            else:
                owner.pipeline.current = SimpleNamespace(peer_capture=capture)
            owner.application.set_stt_enabled = nothing
            owner.application.set_peer_translation_enabled = nothing
            owner.application.state = lambda: SimpleNamespace(peer_translation_eula_accepted=True)
            answer = asyncio.run(
                owner._dispatch(
                    "capture.set", {"channel": channel, "enabled": on}, operation_id="one"
                )
            )
            yield {
                "channel": channel,
                "state": state,
                "reason": reason,
                "target_reason": unavailable,
                "answer": normalized(answer, {}),
            }


def gpu_cases() -> Iterator[dict[str, Any]]:
    from puripuly_heart.app.services.gpu_runtime_interaction import GpuRuntimeInteractionSnapshot
    from puripuly_heart.core.asr_worker import ASRWorkerDevice

    async def nothing() -> None:
        return None

    device = ASRWorkerDevice("Vulkan0", 0, "Vulkan0", "Example GPU", "gpu", 1024, 512)
    for name, ui_state, devices, failure in (
        ("found", "not_installed", (device,), None),
        ("none", "unsupported", (), "unsupported"),
        ("failed", "discovery_failed", (), "discovery_failed"),
    ):
        snapshot = GpuRuntimeInteractionSnapshot(
            ui_state=ui_state,
            devices=devices,
            discovery_attempted=True,
            discovery_failed=failure is not None,
            discovery_failure_state=failure,
            discovery_origin="settings",
            pending_channels=frozenset(),
        )
        owner = absent_owner(base_settings())
        owner.gpu = lambda snapshot=snapshot: SimpleNamespace(
            snapshot=snapshot, retry_activation=nothing
        )
        owner.application.ensure_gpu_device_discovery = nothing
        yield {
            "name": name,
            **{
                command: normalized(
                    asyncio.run(owner._dispatch(command, {}, operation_id="one")), {}
                )
                for command in ("gpu.discover", "models.retry")
            },
        }


def install_cases() -> Iterator[dict[str, Any]]:
    from puripuly_heart.app.services.application_control import ApplicationControlOwner, _json
    from puripuly_heart.core.local_asr.local_asr_provisioning import LocalASRInstallResult

    for installed, failed, cancelled in (
        (("local_kanaria",), (), False),
        ((), ("local_kanaria",), False),
        ((), ("local_kanaria",), True),
    ):

        async def result(
            installed: tuple[str, ...] = installed,
            failed: tuple[str, ...] = failed,
            cancelled: bool = cancelled,
        ) -> Any:
            codes = ("cancelled" if cancelled else "disk_full",) if failed else ()
            return LocalASRInstallResult(None, installed, failed, cancelled, None, codes)

        async def answer(result: Any = result) -> object:
            return await ApplicationControlOwner._install_result(asyncio.create_task(result()))

        yield {
            "installed": list(installed),
            "failed": list(failed),
            "cancelled": cancelled,
            "answer": normalized(_json(asyncio.run(answer())), {}),
        }


def sound() -> dict[str, Any]:
    return {
        "tests": list(audio_tests()),
        "candidates": list(candidate_cases()),
        "diagnoses": list(diagnosis_cases()),
        "probes": list(probe_cases()),
        "captures": list(capture_cases()),
        "gpus": list(gpu_cases()),
        "installs": list(install_cases()),
    }


def accounts() -> dict[str, Any]:
    from puripuly_heart.app.ports.chatgpt_account import (
        ChatGptAccountSnapshot,
        ChatGptConnectResult,
        ChatGptSignOutResult,
    )
    from puripuly_heart.core.messages import (
        TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
        ErrorDiagnostics,
        TransactionResult,
    )

    settings = base_settings()

    def trouble(code: str) -> ErrorDiagnostics:
        return ErrorDiagnostics(
            component="account",
            operation="sign_in",
            code=code,
            category="authentication",
            visibility="basic",
            content_policy="metadata_only",
            status_code=403,
            retry_after_ms=None,
            fields={},
        )

    def percent(availability: str, remaining: int | None) -> dict[str, Any]:
        return {
            "unit": "percent",
            "availability": availability,
            "remaining_percent": remaining,
            "freshness": "unknown",
        }

    managed = {
        "available": True,
        "selected": True,
        "credential_present": True,
        "in_progress": False,
        "provider": "discord",
        "trial": "active",
        "budget": percent("cached", 62),
    }
    own = {"available": False, "selected": False, "credential_present": None, "provider": None}
    asked = {
        "operation_id": "one",
        "provider": "discord",
        "authorization_url": "https://example.test/authorize",
    }
    statuses = []
    for signed_in, in_progress, required, failure, account, action, challenge in (
        (True, False, False, None, managed, "continue", None),
        (False, True, True, None, {**managed, "budget": percent("stale", None)}, "prompt", None),
        (None, False, True, "chatgpt_secret_read_failed", {**managed, **own}, "continue", None),
        (False, False, False, None, {**managed, "in_progress": True}, "in_progress", asked),
        (
            *(False, False, False, None),
            {**managed, "budget": percent("unknown", None), "diagnostics": trouble("refused")},
            *("continue", None),
        ),
    ):
        owner = absent_owner(settings)
        application = owner.application
        snapshot = ChatGptAccountSnapshot(
            signed_in,
            in_progress=in_progress,
            diagnostics=trouble(failure) if failure is not None else None,
        )
        application.chatgpt_account_snapshot = lambda snapshot=snapshot: snapshot
        application.chatgpt_sign_in_required = lambda snapshot, required=required: required
        application.managed_account_snapshot = lambda account=account: account
        application.dashboard_managed_auth_action = lambda action=action: action
        application.dashboard_managed_auth_prompt_kind = lambda: "discord"
        application.managed_auth_last_failure_kind = lambda: "cancelled"
        owner._auth_challenge = challenge
        statuses.append(
            {
                "chatgpt": [signed_in, in_progress, required],
                "managed": {
                    name: account[name]
                    for name in (
                        *("available", "selected", "credential_present"),
                        *("in_progress", "provider", "trial", "budget"),
                    )
                },
                "action": action,
                "challenge": challenge is not None,
                "accounts": normalized(asyncio.run(owner.query("accounts.status", {})), {}),
                "auth": normalized(asyncio.run(owner.query("auth.status", {})), {}),
            }
        )

    def told(work: Any, **behavior: Any) -> object:
        owner = absent_owner(settings)
        owner.results = SimpleNamespace(current=None)
        owner.application.compatibility_settings = lambda: settings
        for name, answer in behavior.items():

            async def give(*_given: object, answer: object = answer, **_named: object) -> object:
                if name == "start_discord_managed_auth_from_dialog" and answer is True:
                    owner.results.current = TransactionResult(
                        TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED, None, None
                    )
                return answer

            setattr(owner.application, name, give)
        return normalized(asyncio.run(work(owner)), {})

    def login(**arguments: Any) -> Any:
        return lambda owner: owner._login(arguments, "one")

    def logout(provider: str) -> Any:
        return lambda owner: owner._logout({"provider": provider})

    chatgpt, discord = login(provider="chatgpt"), login(provider="discord")
    qq = login(provider="qq", qq_identity="1", credential="2")

    def connected(*result: Any, **more: Any) -> dict[str, Any]:
        return {"connect_chatgpt": ChatGptConnectResult(*result, **more)}

    def left(*result: Any) -> dict[str, Any]:
        return {"sign_out_chatgpt": ChatGptSignOutResult(*result)}

    refused = {
        code: told(chatgpt, **connected(False, failure_code=code, diagnostics=trouble(code)))
        for code in ("access_denied", "plan_scope_missing", "timeout", "cancelled")
    }
    return {
        "statuses": statuses,
        "chatgpt": {
            "first": told(chatgpt, **connected(True, first_sign_in=True)),
            "again": told(chatgpt, **connected(True)),
            "refused": refused,
        },
        "chatgpt_out": [
            [local, remote, told(logout("chatgpt"), **left(remote, local, failure))]
            for local, remote, failure in (
                (True, True, None),
                (True, False, trouble("revoke_failed")),
                (False, False, trouble("secret_delete_failed")),
            )
        ],
        "discord": told(discord, start_discord_managed_auth_from_dialog=True),
        "qq_pending": told(
            qq, start_qq_managed_auth_from_dialog=("qq_auth.error.action_required", {})
        ),
        "qq_refused": told(qq, start_qq_managed_auth_from_dialog=("qq_auth.error.retry", {})),
    }


EXPORTS = {
    "accounts": accounts,
    "live": live,
    "arguments": arguments,
    "changes": changes,
    "privacy": privacy,
    "events": events,
    "absent": absent,
    "sound": sound,
}


def text_of(value: object) -> str:
    if isinstance(value, dict) and value:
        rows = [
            f"{json.dumps(key, ensure_ascii=False)}: {rows_of(item)}" for key, item in value.items()
        ]
        return "{\n" + ",\n".join(rows) + "\n}\n"
    return json.dumps(value, ensure_ascii=False) + "\n"


def rows_of(value: object) -> str:
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return "[\n" + ",\n".join(json.dumps(item, ensure_ascii=False) for item in value) + "\n]"
    return json.dumps(value, ensure_ascii=False)


def host(arguments: list[str]) -> int:
    from stand_in_core import stand_in

    stand_in()
    use_fixed_devices()
    from puripuly_heart.main import main

    sys.argv[1:] = arguments
    return main()


def main() -> int:
    if sys.argv[1:2] == ["--host"]:
        return host(sys.argv[2:])
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", metavar="name", help=", ".join(EXPORTS))
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="catalog-", ignore_cleanup_errors=True) as name:
        os.environ.update(isolated_environment(Path(name) / "profile"))
        VALUES.mkdir(parents=True, exist_ok=True)
        same = True
        for export in options.names or EXPORTS:
            path = VALUES / f"{export}.json"
            text = text_of(EXPORTS[export]())
            if re.search(r"[A-Za-z]:\\\\Users", text):
                raise RuntimeError(f"{export} holds a path of this computer")
            if options.check:
                unchanged = path.read_text(encoding="utf-8") == text
                same = same and unchanged
                print("same    " if unchanged else "differs ", export)
            else:
                path.write_text(text, encoding="utf-8", newline="\n")
                print("wrote   ", export)
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
