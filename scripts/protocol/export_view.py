"""Export what clients see for fixed settings, devices, keys and program states.

python scripts/protocol/export_view.py            every file
python scripts/protocol/export_view.py plans      one of plans, choices, presets, sections, avatar,
                                                  core

plans, choices, presets and sections call the functions that build the client state. avatar keeps
what a value from the VRChat avatar changes in the settings. core starts
the whole core on the recording profile with stand-in devices and keeps its complete state.
Settings are written as changes to the profile kept in base.json. A field that a case leaves out
is the same as in base.json.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from client import CoreClient, LaunchedCore  # noqa: E402
from replay import SETTINGS, isolated_environment  # noqa: E402

from puripuly_heart.app.dashboard_notices import NoticeOrder  # noqa: E402
from puripuly_heart.app.ports.peer_sharing import (  # noqa: E402
    PeerSharingParticipant,
    PeerSharingPresentation,
)
from puripuly_heart.app.ports.preset_readiness import ModelAssetReadinessSnapshot  # noqa: E402
from puripuly_heart.app.ports.settings_secrets import SettingsSecretKey  # noqa: E402
from puripuly_heart.app.ports.settings_view import PhotoStatusSnapshot  # noqa: E402
from puripuly_heart.app.ports.ui_models import (  # noqa: E402
    GpuDashboardNotice,
    GpuDeviceOption,
    ManagedGemmaDashboardNotice,
    OptionItem,
    OverlayPeerPresentationState,
)
from puripuly_heart.app.services import application_control, preset_readiness  # noqa: E402
from puripuly_heart.app.services.canonical_settings_persistence import (  # noqa: E402
    materialize_canonical_translation_settings,
)
from puripuly_heart.app.services.capture.peer_capture_target_application import (  # noqa: E402
    PeerCaptureTargetApplicationOwner,
)
from puripuly_heart.app.services.client_state import sections  # noqa: E402
from puripuly_heart.app.services.client_state.choices import (  # noqa: E402
    Availability,
    ChoiceEvidence,
    Devices,
    availability_scopes,
    build_choices,
)
from puripuly_heart.app.services.client_state.service import ClientService  # noqa: E402
from puripuly_heart.app.services.client_state.settings_fields import (  # noqa: E402
    FieldRejected,
    plan_settings,
    project_settings,
)
from puripuly_heart.app.services.model_assets_catalog import model_asset_choices  # noqa: E402
from puripuly_heart.app.services.osc.control_application import (  # noqa: E402
    SettingsBackedOscControlApplication,
)
from puripuly_heart.app.services.preset_presentation import (  # noqa: E402
    preset_presentation_from_inspection,
)
from puripuly_heart.app.wiring.wiring_preset_readiness import (  # noqa: E402
    preset_readiness_runtime,
)
from puripuly_heart.config.settings_vnext import schema  # noqa: E402
from puripuly_heart.config.settings_vnext.preset_projection import (  # noqa: E402
    snapshot_preset,
)
from puripuly_heart.config.settings_vnext.serialization import from_dict, to_dict  # noqa: E402
from puripuly_heart.core.http_extensions import (  # noqa: E402
    HttpExtensionRegistrySnapshot,
    http_extension_secret_key,
)
from puripuly_heart.core.i18n import available_locales  # noqa: E402
from puripuly_heart.core.osc.control_schema import (  # noqa: E402
    ASR_IDS,
    TRANSLATION_CONNECTION_BY_MODEL_ID,
    TRANSLATION_MODEL_IDS,
)
from puripuly_heart.core.photo.coordinates import inferred_coordinates  # noqa: E402
from puripuly_heart.protocol.schema import validate  # noqa: E402

OUTPUT = ROOT / "protocol/values/view"
HOST_APIS = ["MME", "Windows DirectSound", "Windows WASAPI"]
LOOPBACK = "process:generic:c:\\games\\talk.exe"
EXTENSION = "my-server"
PRIVATE_URL = "http://user:hidden@127.0.0.1:9/v1"
VERIFIED = {
    "deepgram": "deepgram_api_key",
    "gemini": "gemini_api_key",
    "elevenlabs_scribe": "elevenlabs_scribe_api_key",
    "soniox": "soniox_api_key",
    "openrouter": "openrouter_api_key",
    "openai": "openai_api_key",
    "deepseek": "deepseek_api_key",
    "alibaba_beijing": "alibaba_api_key_beijing",
    "alibaba_singapore": "alibaba_api_key_singapore",
}
KEYS = {key: "present" for key in VERIFIED.values()}
CHATGPT_KEYS = ("chatgpt_refresh_token", "chatgpt_client_id")
MODELS = [choice.model_id for choice in model_asset_choices()]
READY = {model: "installed" for model in MODELS}
RECOGNIZERS = [
    "deepgram",
    "local_cpu_auto",
    "local_cohere_nano",
    "local_gigaam",
    "local_fun_asr_nano",
    "local_kanaria_ja",
    "local_cohere_gpu",
    "local_qwen_gpu",
    "rolling_free",
    "elevenlabs_scribe",
    "gemini_transcribe",
    "soniox",
    "qwen_audio",
    "custom_offline",
    "custom_realtime",
    "gemini-4-live-translate",
]
TRANSLATORS = {
    "index_translate_35b": ("public_api",),
    "gemma4_26b_31b": ("managed", "openrouter", "openrouter_korea"),
    "deepseek_v4_flash_41": ("managed", "managed_china", "openrouter", "official_byok"),
    "gpt_6_luna": ("chatgpt", "openrouter", "official_byok"),
    "qwen38_flash": ("official_byok",),
    "managed_gemma": ("cpu", "gpu"),
    "managed_gemma_26b": ("gpu",),
    "local_llm": ("ollama",),
    "custom_http": ("custom_http",),
}


def patched(document: Mapping[str, Any], changes: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(document))
    for path, value in changes.items():
        *parents, name = path.split("/")
        held = result
        for parent in parents:
            held = held[parent]
        held[name] = value
    return result


def difference(before: Any, after: Any, path: str = "") -> dict[str, Any]:
    if (
        not isinstance(before, dict)
        or not isinstance(after, dict)
        or not (before.keys() <= after.keys())
    ):
        return {} if before == after else {path: after}
    found: dict[str, Any] = {}
    for name, value in after.items():
        child = f"{path}/{name}" if path else name
        if name not in before:
            found[child] = value
        else:
            found.update(difference(before[name], value, child))
    return found


def plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(name): plain(item) for name, item in value.items()}
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    return value.to_json() if hasattr(value, "to_json") else value


BASE = to_dict(schema.AppSettingsVNext())
BASE["state"]["telemetry"]["anonymous_id"] = uuid.UUID(int=718).hex


def settings_of(changes: Mapping[str, Any]) -> schema.AppSettingsVNext:
    return from_dict(patched(BASE, changes))


def checked(provider: str, status: str = "verified") -> dict[str, Any]:
    entry = {
        "status": status,
        "provider": provider,
        "secret_key": VERIFIED[provider],
        "secret_revision": "1",
        "secret_fingerprint": None,
        "verifier_context": {"model": "gpt-6-luna"},
        "verifier_evidence": {},
    }
    return {f"state/provider_verification/{provider}": entry}


ALL_CHECKED = {name: entry for provider in VERIFIED for name, entry in checked(provider).items()}


def extension(problem: str | None = None) -> dict[str, Any]:
    return {
        "id": EXTENSION,
        "name": "My server",
        "description": "Runs at home",
        "fingerprint": ("b" if problem == "changed" else "a") * 64,
        "secrets": [{"key": http_extension_secret_key(EXTENSION, "token"), "label": "Token"}],
    }


def separate(given: Mapping[str, Any]) -> dict[str, Any]:
    """The keys every case has checked are named once, in the base file."""
    checked_all = all(given.get(name) == entry for name, entry in ALL_CHECKED.items())
    kept = {name: value for name, value in given.items() if name not in ALL_CHECKED}
    return {"checked": checked_all, "settings": kept if checked_all else dict(given)}


class Shared:
    """Values that many cases repeat, written once and named by their place."""

    def __init__(self) -> None:
        self.values: list[Any] = []
        self._places: dict[str, int] = {}

    def place(self, value: Any) -> int:
        written = json.dumps(value, ensure_ascii=False)
        if written not in self._places:
            self._places[written] = len(self.values)
            self.values.append(value)
        return self._places[written]


class World:
    """Everything the state depends on besides the settings, as the values files write it."""

    def __init__(self, evidence: Mapping[str, Any]) -> None:
        self.accounts = evidence.get("accounts", [])
        signed_in = CHATGPT_KEYS if "chatgpt" in self.accounts else ()
        self.keys = {**dict.fromkeys(signed_in, "present"), **evidence.get("keys", {})}
        self.environment = evidence.get("environment", [])
        self.rejected = evidence.get("rejected", [])
        self.managed = evidence.get("managed", {})
        self.models = evidence.get("models", {})
        self.extensions = evidence.get("extensions", [])
        self.devices = evidence.get("devices", {})

    def read(self, key: str) -> str | None:
        found = self.keys.get(key)
        if found == "unreadable":
            raise OSError("the secret store does not answer")
        return "a key" if found == "present" else None

    @property
    def registry(self) -> SimpleNamespace | None:
        if self.extensions is None:
            return None
        loaded = tuple(
            SimpleNamespace(
                definition=SimpleNamespace(
                    id=item["id"],
                    name=item["name"],
                    description=item["description"],
                    secrets=tuple(
                        SimpleNamespace(id="token", label=secret["label"])
                        for secret in item["secrets"]
                    ),
                ),
                fingerprint=item["fingerprint"],
            )
            for item in self.extensions
        )
        return SimpleNamespace(snapshot=HttpExtensionRegistrySnapshot(extensions=loaded))

    def credentials(self) -> tuple[dict[str, bool], frozenset[str]]:
        names = [item.value for item in SettingsSecretKey]
        for item in self.extensions or []:
            names.extend(secret["key"] for secret in item["secrets"])
        if "unreadable" in self.keys.values():
            return {}, frozenset()
        snapshot = SimpleNamespace(get=self.read)
        present = application_control.effective_secret_presence(tuple(names), snapshot)
        return present, frozenset(name for name in names if self.read(name))

    def connected(self) -> Callable[..., bool]:
        present, _ = self.credentials()
        service = SimpleNamespace(
            _accounts=lambda: frozenset(self.accounts),
            _usable_credentials=lambda: self.usable(present),
        )
        return ClientService.connected(service)

    def usable(self, present: Mapping[str, bool]) -> dict[str, bool]:
        return {key: found and key not in self.rejected for key, found in present.items()}

    def unproven(self, settings: schema.AppSettingsVNext) -> frozenset[str]:
        return sections.unproven_credentials(settings, self.credentials()[1])

    def evidence(self, settings: schema.AppSettingsVNext) -> ChoiceEvidence:
        def gpus(name: str) -> tuple[GpuDeviceOption, ...] | None:
            found = self.devices.get(name)
            if found is None:
                return None
            return tuple(GpuDeviceOption(gpu["id"], gpu["name"], gpu["backend"]) for gpu in found)

        return ChoiceEvidence(
            settings=settings,
            locales=available_locales(),
            devices=Devices(
                host_apis=tuple(self.devices.get("host_apis", ())),
                microphones=tuple(
                    (found["name"], found["host_api"])
                    for found in self.devices.get("microphones", ())
                ),
                loopback=tuple(
                    OptionItem(
                        value=found["value"],
                        label=found.get("name", ""),
                        disabled=not found["selectable"],
                        message=(
                            application_control.Message(found["message"])
                            if "message" in found
                            else None
                        ),
                        count=found["count"],
                    )
                    for found in self.devices.get("loopback", ())
                ),
                recognition_gpus=gpus("recognition_gpus"),
                translation_gpus=gpus("translation_gpus"),
            ),
            credentials=self.usable(self.credentials()[0]),
            accounts=frozenset(self.accounts),
            extensions=tuple(
                (item["id"], item["name"], item["description"]) for item in self.extensions or []
            ),
            installed_models=frozenset(
                name for name, status in self.models.items() if status == "installed"
            ),
        )

    def runtime(self) -> object:
        adapter = preset_readiness_runtime(
            model_assets=lambda: ModelAssetReadinessSnapshot(
                in_progress_model_ids=frozenset(
                    name
                    for name, status in self.models.items()
                    if status in ("downloading", "importing", "deleting")
                )
            )
        )

        def managed(settings: object, _credential: object, *, secrets: object) -> bool:
            china = settings.intent.translation.connection == "managed_china"
            found = self.managed.get("qq" if china else "discord", "missing")
            if found == "unreadable":
                raise preset_readiness._SecretReadUnknown
            if found == "conflict":
                raise ValueError(found)
            return found == "ready"

        class Runtime(type(adapter)):
            read_secret_snapshot = staticmethod(lambda _settings, *, config_path: self.read)
            managed_credential_available = staticmethod(managed)

        return Runtime(adapter.provisioning, adapter.model_assets)

    def readiness(self, committed: schema.AppSettingsVNext) -> preset_readiness.PresetReadiness:
        application = SimpleNamespace(
            state=lambda: SimpleNamespace(config_path=Path("settings.json")),
            http_extension_registry=lambda: self.registry,
        )
        return preset_readiness.PresetReadiness(application, self.runtime(), lambda: committed)

    def patches(self) -> ExitStack:
        def installed(model: str) -> SimpleNamespace:
            known = {"installed": "ready", "missing": "missing", "invalid": "invalid"}
            return SimpleNamespace(status=known.get(self.models.get(model), "unknown"))

        names = {name: value for name, value in os.environ.items() if not name.endswith("_KEY")}
        names.update((name, "from the environment") for name in self.environment)
        names = {
            name: value
            for name, value in names.items()
            if not name.startswith(("ALIBABA_API_KEY", "DASHSCOPE")) or name in self.environment
        }
        stack = ExitStack()
        for patch in (
            mock.patch.dict(os.environ, names, clear=True),
            mock.patch.object(preset_readiness, "resolve_gemma_spec", lambda model: model),
            mock.patch.object(
                preset_readiness,
                "inspect_gemma_install",
                lambda *, spec, verify_checksums: installed(spec),
            ),
            mock.patch.object(
                preset_readiness, "load_local_stt_asset_manifest", lambda model: model
            ),
            mock.patch.object(
                preset_readiness,
                "inspect_local_stt_install_state",
                lambda *, manifest, verify_checksums: installed(manifest),
            ),
        ):
            stack.enter_context(patch)
        return stack


def plan(
    world: World, settings: schema.AppSettingsVNext, changes: Mapping[str, Any], **options: Any
) -> Any:
    return plan_settings(
        settings,
        changes,
        materialize_translation=materialize_canonical_translation_settings,
        with_telemetry=lambda current, enabled: schema.with_telemetry_enabled(
            current, enabled, identifier_factory=lambda: uuid.UUID(int=719).hex
        ),
        connected=world.connected(),
        **options,
    )


def loopback_value(settings: schema.AppSettingsVNext) -> str:
    target = settings.intent.desktop_audio.capture_target
    if target.kind == "process":
        process = target.process
        identity = process.discord_channel or process.executable_identity
        kind = {"generic_executable": "generic"}.get(process.kind, process.kind)
        return f"process:{kind}:{identity}"
    return f"device:{target.device_name or ''}"


def refusal(rejected: FieldRejected) -> dict[str, Any]:
    return {"field": rejected.field, "reason": rejected.reason.to_json()}


DEVICES = {
    "host_apis": HOST_APIS,
    "microphones": [
        {"name": "Desk microphone", "host_api": "Windows WASAPI"},
        {"name": "Desk microphone", "host_api": "MME"},
        {"name": "Headset", "host_api": "Windows WASAPI"},
        {"name": "Headset", "host_api": "Windows WASAPI"},
        {"name": "", "host_api": "Windows WASAPI"},
        {"name": "Old microphone", "host_api": "MME"},
    ],
    "loopback": [
        {
            "value": "process:discord:stable",
            "message": "settings.desktop_audio.process.discord_stable",
            "selectable": True,
            "count": 2,
        },
        {"value": LOOPBACK, "name": "Talk", "selectable": True, "count": None},
        {
            "value": "process:generic:c:\\games\\gone.exe",
            "name": "Gone",
            "selectable": False,
            "count": None,
        },
        {
            "value": "device:",
            "message": "settings.default_option",
            "selectable": True,
            "count": None,
        },
        {"value": "device:Speakers", "name": "Speakers", "selectable": True, "count": None},
    ],
    "recognition_gpus": [
        {"id": "gpu:1", "name": "Card", "backend": "Vulkan0"},
        {"id": "gpu:2", "name": "Card", "backend": "vulkan 1"},
        {"id": "gpu:3", "name": "Other card", "backend": "Vulkan2"},
    ],
    "translation_gpus": [{"id": "gpu:3", "name": "Other card", "backend": "Vulkan2"}],
}
FULL = {
    "keys": {**KEYS, "photo_api_key": "present"},
    "managed": {"discord": "ready", "qq": "ready"},
    "accounts": ["chatgpt", "managed"],
    "models": READY,
    "extensions": [extension()],
    "devices": DEVICES,
}


def plan_cases() -> Iterable[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], Any]]:
    nothing: dict[str, Any] = {}
    yield "nothing", nothing, nothing, {}, None
    single = {
        "locale": ("ko", "xx"),
        "stt.cloud_free_tier_providers": (
            ["deepgram", "elevenlabs_scribe"],
            [],
            ["soniox"],
            ["none"],
        ),
        "stt.speaker_diarization": (True,),
        "stt.gpu_device_id": (" gpu:2 ", "vulkan:Vulkan2", "gpu:9", ""),
        "stt.custom.endpoint": (" https://speech.example/v1 ", PRIVATE_URL, ""),
        "stt.custom.model": (" whisper ",),
        "stt.custom.extra_json": (
            '{"temperature": 0.00001, "언어": ["ko", 1e30], "Turn_Detection": null}',
            "{",
            "[1]",
            "NaN",
            '{" ": 1}',
            '{"Token": "x"}',
            '{"session": {}}',
            '{"turn_detection": 1, "TURN_DETECTION": 2}',
            '{"password_hint": "x"}',
            " ",
        ),
        "stt.custom.realtime_profile": ("official", "other"),
        "vocabulary.terms": (
            [" 살리 ", "살리", "", "PuriPuly"],
            [],
            [f"term {number}" for number in range(101)],
        ),
        "peer_expected_languages": (["ja", "en", "ja"], ["xx"], []),
        "translation.gpu_device_id": ("gpu:3", "cuda:Vulkan2", "gpu:8"),
        "translation.http_extension_id": (EXTENSION, "", "gone"),
        "translation.qwen.region": ("singapore", "moon"),
        "translation.qwen.api_host": (
            "team-1.ap-southeast-1.maas.aliyuncs.com",
            " https://team-1.cn-beijing.maas.aliyuncs.com/ ",
            "example.com",
            "",
        ),
        "prompt.text": ("Translate.", " ", ""),
        "local_llm.base_url": (" HTTP://Localhost:8080/v1/ ", PRIVATE_URL, "ftp://x", ""),
        "local_llm.model": (" gemma ", " "),
        "local_llm.extra_body_json": (
            "",
            "{}",
            '{"top_k": 20, "nested": {"a": [1, 2.5, "가"]}}',
            "{",
            "3",
            '{"Stream": true, "model": 1}',
            '{"token": 1, "API_KEY": 2}',
            '{"customToken": "x"}',
        ),
        "photo.enabled": (False,),
        "photo.selection": ("luna", "gemini", "custom"),
        "photo.route": ("chatgpt", "openai", "custom", "moon"),
        "photo.gemini_fallback": ("flash-lite", "none"),
        "photo.base_url": (" http://127.0.0.1:9000 ", "", PRIVATE_URL, "nothing"),
        "photo.model": (" gemma-4 ",),
        "photo.extra_body_json": ('{"seed": 1}', "", "[]", "{", '{"model": "x"}'),
        "photo.coordinates": ("pixel_xyxy", "other"),
        "photo.delete_translated": (True,),
        "chatbox.custom_format": (
            "{translation} / {original}",
            "{original}",
            "{translation}" + "x" * 108,
        ),
        "chatbox.source": ("on", "off", "custom"),
        "chatbox.activation_notice.enabled": (False,),
        "vrc_mic_intercept.enabled": (True,),
        "clipboard.enabled": (True,),
        "telemetry.enabled": (False, True),
        "osc.connection": ({"mode": "manual", "send_port": 9100, "receive_port": 9101},),
        "readings.japanese_furigana": (True,),
        "readings.korean_romanization": (True,),
        "readings.mandarin_pinyin": (True,),
        "overlay.mode": ("desktop", "steamvr_compatibility", "steamvr"),
        "overlay.translation.enabled": (False,),
        "overlay.peer_original.enabled": (False,),
        "overlay.background_alpha": (0.3,),
        "overlay.swap_caption_languages": (True,),
        "overlay.desktop_size": ("tiny", "giant"),
        "overlay.calibration": (
            {
                "anchor": "spatial_locked",
                "distance": 1.5,
                "offset_x": 0.1,
                "offset_y": 0.2,
                "text_scale": 0.95,
            },
            {
                "anchor": "floor",
                "distance": 1.5,
                "offset_x": 0.1,
                "offset_y": 0.2,
                "text_scale": 0.95,
            },
        ),
        "audio.loopback_target": (LOOPBACK, "device:Speakers", "device:gone"),
        "self_vad.speech_threshold": (0.5, 0.05),
        "peer_vad.speech_threshold": (0.1, 0.01),
        "peer_vad.hangover_ms": (700,),
        "peer_vad.pre_roll_ms": (0,),
        "audio.input_host_api": ("", "MME", "ASIO"),
        "audio.input_device": ("Headset", "Old microphone"),
        "voice_input.enabled": (True,),
        "voice_input.hand": ("right",),
        "voice_input.sound_volume": (100, 50),
        "voice_input.sound_muted": (True,),
        "voice_input.haptics": (True,),
        "voice_input.guide_seen": (True,),
        "languages.source": ("en", "zh-TW", "xx", "en-US"),
        "languages.target": ("ko", "ja", "xx"),
        "languages.secondary_source": ("en", "", "ko"),
        "languages.secondary_target": ("ja", "en", "", "xx"),
        "languages.peer_source": ("auto", "ko", "ja", "xx"),
        "languages.peer_target": ("en", "ja", "xx"),
    }
    for field, values in single.items():
        for number, value in enumerate(values):
            yield f"{field} {number}", nothing, FULL, {field: value}, None
    for recognizer in (*RECOGNIZERS, "custom", "local_qwen", "whisper"):
        for channel in ("self", "peer"):
            field = f"recognition.{channel}"
            yield f"{field} {recognizer}", nothing, FULL, {field: recognizer}, None
    direct = {
        "intent/translation/self_voice_route": "gemini-4-live-translate",
        "intent/translation/peer_voice_route": "gemini-4-live-translate",
        "intent/translation/model": "index_translate_35b",
        "intent/translation/connection": "public_api",
        "intent/translation/previous_llm_model": "gpt_6_luna",
        "intent/translation/connection_history": {"gpt_6_luna": "official_byok"},
    }
    yield "leaving direct voice", direct, FULL, {"recognition.self": "deepgram"}, None
    yield "leaving direct voice by text", direct, FULL, {"translation.selection": "local_llm"}, None
    selections = (*TRANSLATORS, "managed_gemma_cpu", "managed_gemma_gpu", "nothing")
    for selection in (*selections, "gemini-4-live-translate"):
        for name, evidence in (("connected", FULL), ("alone", nothing)):
            changes = {"translation.selection": selection}
            yield f"translation {selection} {name}", nothing, evidence, changes, None
    saved = {"intent/translation/connection_history": {"gpt_6_luna": "openrouter"}}
    luna = {"translation.selection": "gpt_6_luna"}
    yield "a saved connection", saved, FULL, luna, None
    only = {"keys": {"openai_api_key": "present"}}
    yield "a working connection", saved, only, luna, None
    yield "a rejected key", saved, {**only, "rejected": ["openai_api_key"]}, luna, None
    for model, connections in TRANSLATORS.items():
        chosen = {
            "intent/translation/model": model,
            "intent/translation/connection": connections[0],
        }
        for connection in (*connections, "nothing", "chatgpt"):
            changes = {"translation.connection": connection}
            yield f"{model} over {connection}", chosen, FULL, changes, None
    custom = {
        "intent/translation/model": "custom_http",
        "intent/translation/connection": "custom_http",
        "intent/translation/previous_llm_model": "local_llm",
    }
    yield "a custom server left", custom, FULL, {"translation.selection": "qwen38_flash"}, None
    soniox = {
        "intent/stt/provider": "soniox",
        "intent/languages/secondary_source_language": "ja",
        "intent/languages/secondary_target_language": "zh-CN",
    }
    for changes in (
        {"languages.source": "ja"},
        {"languages.target": "zh-CN"},
        {"languages.secondary_source": "en"},
        {"languages.secondary_source": "ko"},
        {"languages.source": "en", "languages.target": "ko", "languages.secondary_target": "en"},
        {"languages.peer_source": "en", "languages.source": "en", "languages.peer_target": "en"},
    ):
        yield f"two sources, {', '.join(changes)} {changes}", soniox, FULL, changes, None
    for channel in ("self", "peer"):
        yield f"swap {channel}", soniox, FULL, {}, channel
        yield f"swap {channel} after a choice", nothing, FULL, {"languages.source": "ja"}, channel
    hosted = {
        "intent/translation/qwen/beijing/endpoint_mode": "workspace_dedicated",
        "intent/translation/qwen/beijing/api_host": "team-1.cn-beijing.maas.aliyuncs.com",
        "intent/translation/qwen/beijing/revision": 4,
        **checked("alibaba_beijing"),
    }
    same = "team-1.cn-beijing.maas.aliyuncs.com"
    yield "a host removed", hosted, FULL, {"translation.qwen.api_host": ""}, None
    yield "the same host", hosted, FULL, {"translation.qwen.api_host": same}, None
    shown = {
        "intent/osc/chatbox_include_source": True,
        "intent/osc/chatbox_source_format": "{translation} ({original})",
        "intent/osc/chatbox_custom_format": "{translation} ({original})",
    }
    changes = {"chatbox.custom_format": "{translation}!"}
    yield "a format in use", shown, FULL, changes, None
    changes = {"voice_input.enabled": True, "voice_input.guide_seen": True}
    yield "voice control with its guide", nothing, FULL, changes, None
    changes = {"recognition.self": "soniox", "languages.secondary_source": "en"}
    yield "a recognizer and its second language", nothing, FULL, changes, None
    changes = {"recognition.self": "soniox", "stt.custom.model": "x"}
    yield "only providers", nothing, FULL, changes, None
    private = {
        "intent/local_llm/base_url": PRIVATE_URL,
        "intent/local_llm/extra_body": {"customToken": "hidden"},
        "intent/photo/base_url": PRIVATE_URL,
        "intent/photo/extra_body": {"customToken": "hidden"},
        "intent/stt/custom/endpoint": PRIVATE_URL,
        "intent/stt/custom/extra": {"customToken": "hidden"},
    }
    yield "private values", private, FULL, {"locale": "ja"}, None
    yield "private values replaced", private, FULL, {"photo.base_url": "http://127.0.0.1:1"}, None


def export_plans() -> dict[str, Any]:
    cases = []
    worlds = Shared()
    for name, given, evidence, changes, swap in plan_cases():
        world, settings = World(evidence), settings_of(given)
        before = project_settings(settings, loopback_target=loopback_value(settings))
        case: dict[str, Any] = {
            "name": name,
            **separate(given),
            "evidence": worlds.place(evidence),
            "changes": changes,
            "swap": swap,
        }
        with world.patches():
            try:
                planned = plan(world, settings, changes, swap=swap)
            except FieldRejected as rejected:
                cases.append({**case, "rejected": refusal(rejected)})
                continue
            after = project_settings(
                planned.candidate,
                loopback_target=planned.loopback_target or before.values["audio.loopback_target"],
            )
            service = SimpleNamespace(
                application=SimpleNamespace(
                    current_loopback_capture_option_value=lambda value=before: value.values[
                        "audio.loopback_target"
                    ]
                ),
                control=SimpleNamespace(
                    settings=SimpleNamespace(require_committed=lambda value=settings: value)
                ),
                _evidence=world.evidence,
                _availability=Availability(),
            )
            unlisted = None
            try:
                ClientService.reject_unlisted(service, planned, changes)
            except FieldRejected as rejected:
                unlisted = refusal(rejected)
        cases.append(
            {
                **case,
                "changed": planned.changed,
                "provider_changed": planned.provider_changed,
                "provider_only": planned.provider_only,
                "loopback_target": planned.loopback_target,
                "stored": difference(to_dict(settings), to_dict(planned.candidate)),
                "values": {
                    field: value
                    for field, value in after.values.items()
                    if value != BASE_VALUES[field] or type(value) is not type(BASE_VALUES[field])
                },
                "withheld": sorted(after.withheld),
                "unlisted": unlisted,
            }
        )
    return {"evidence": worlds.values, "cases": cases}


BASE_VALUES = project_settings(settings_of({}), loopback_target="device:").values


def choice_cases() -> Iterable[tuple[str, dict[str, Any], dict[str, Any]]]:
    yield "nothing known", {}, {"extensions": None}
    yield "everything ready", ALL_CHECKED, FULL
    yield "keys never checked", {}, FULL
    yield "keys refused", ALL_CHECKED, {**FULL, "rejected": list(KEYS)}
    unreadable = {name: "unreadable" for name in (*KEYS, "local_llm_api_key", "custom_stt_api_key")}
    managed = {"discord": "unreadable", "qq": "conflict"}
    store = {
        "keys": {
            **unreadable,
            CHATGPT_KEYS[0]: "unreadable",
            extension()["secrets"][0]["key"]: "unreadable",
        },
        "managed": managed,
        "extensions": [extension()],
    }
    yield "keys unreadable", ALL_CHECKED, store
    environment = [
        *("OPENROUTER_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "DEEPGRAM_API_KEY"),
        *("GEMINI_API_KEY", "ELEVENLABS_API_KEY", "SONIOX_API_KEY", "DASHSCOPE_API_KEY"),
    ]
    yield "keys from the environment", {}, {"environment": environment}
    older = {"gemini_transcribe_api_key": "present", "alibaba_api_key": "present"}
    yield "older keys", {}, {"keys": older}
    for status in ("missing", "invalid", "downloading", "importing", "deleting", "unchecked"):
        yield f"models {status}", ALL_CHECKED, {**FULL, "models": dict.fromkeys(MODELS, status)}
    for number, recognizer in enumerate(RECOGNIZERS):
        chosen: dict[str, Any] = {
            "intent/stt/provider": recognizer,
            "intent/peer_stt/provider": recognizer,
        }
        if recognizer == "gemini-4-live-translate":
            chosen = {
                "intent/translation/self_voice_route": recognizer,
                "intent/translation/peer_voice_route": recognizer,
            }
        for source, peer in (("ko", "en"), ("ja", "zh-CN"), ("ru", "ca"), ("en-US", "xx")):
            languages = {
                "intent/languages/source_language": source,
                "intent/languages/peer_source_language": peer,
            }
            evidence = FULL if number % 2 else {}
            name = f"{recognizer} hears {source} and {peer}"
            yield name, {**ALL_CHECKED, **chosen, **languages}, evidence
        automatic = {
            "intent/languages/peer_source_mode": "auto",
            "intent/languages/peer_expected_languages": ["ja", "th"],
        }
        yield f"{recognizer} hears any language", {**ALL_CHECKED, **chosen, **automatic}, FULL
    for members in (["deepgram"], ["deepgram", "gemini_transcribe"], ["elevenlabs_scribe"]):
        rolling = {
            **ALL_CHECKED,
            "intent/stt/provider": "rolling_free",
            "intent/peer_stt/provider": "rolling_free",
            "intent/stt/cloud_free_tier_providers": members,
            "intent/languages/peer_source_mode": "auto",
        }
        yield f"rolling over {' and '.join(members)}", rolling, {}
    for model, connections in TRANSLATORS.items():
        for connection in connections:
            chosen = {
                **ALL_CHECKED,
                "intent/translation/model": model,
                "intent/translation/connection": connection,
            }
            yield f"{model} over {connection}, ready", chosen, FULL
            yield f"{model} over {connection}, alone", chosen, {}
    custom = {
        **ALL_CHECKED,
        "intent/translation/model": "custom_http",
        "intent/translation/connection": "custom_http",
        "intent/translation/http_extension_id": EXTENSION,
    }
    key = extension()["secrets"][0]["key"]
    yield "an extension with its key", custom, {**FULL, "keys": {**KEYS, key: "present"}}
    yield "extensions unknown", custom, {**FULL, "extensions": None}
    speech = {
        **ALL_CHECKED,
        "intent/stt/provider": "custom",
        "intent/peer_stt/provider": "custom",
        "intent/stt/custom/mode": "realtime",
        "intent/stt/custom/endpoint": "wss://speech.example/v1",
    }
    yield "own recognizer", speech, FULL
    turns = {"intent/stt/custom/extra": {"turn_detection": {"type": "server_vad"}}}
    yield "own recognizer that ends turns", {**speech, **turns}, FULL
    options = {"intent/stt/custom/extra": {"session": 1}}
    yield "own recognizer with bad options", {**speech, **options}, FULL
    for endpoint in (
        *("ws://user@host/", "https://host/v1?x=1", "host:80", "http://[::1]:99999/"),
        *("http://[fe80::1%25eth0]:8000/v1", "http://:@host/", "http://[::1", "http://[::1]x/"),
    ):
        address = {"intent/stt/custom/endpoint": endpoint}
        yield f"own recognizer at {endpoint}", {**speech, **address}, FULL
    for field, value in (
        ("endpoint", "https://host/"),
        ("keepalive_interval_s", 0.0),
        ("trailing_silence_ms", -1),
    ):
        yield f"soniox {field}", {**ALL_CHECKED, f"intent/stt/soniox/{field}": value}, FULL
    local = {
        **ALL_CHECKED,
        "intent/translation/model": "local_llm",
        "intent/translation/connection": "ollama",
    }
    yield "a local model without a name", {**local, "intent/local_llm/model": " "}, FULL
    yield "a local model without an address", {**local, "intent/local_llm/base_url": "x"}, FULL
    looks = {
        "intent/overlay/target": "desktop",
        "intent/photo/route": "custom",
        "intent/voice_input/guide_seen": True,
        "intent/audio/input_host_api": "MME",
        "intent/audio/input_device": "Lost microphone",
        "intent/languages/recent_source_languages": ["ko", "en"],
        "intent/languages/recent_target_languages": ["en", "ja", "fr"],
        "intent/stt/gpu_device_id": "vulkan:Vulkan2",
        "intent/translation/gpu_device_id": "gpu:9",
    }
    yield "other looks", {**ALL_CHECKED, **looks}, FULL
    yield "other looks without devices", {**ALL_CHECKED, **looks}, {}
    gemini = {**ALL_CHECKED, "intent/photo/route": "gemini", "intent/audio/input_host_api": ""}
    yield "gemini photos", gemini, FULL
    yield "gemini photos without a key", gemini, {}


def reasons_of(availability: Availability) -> dict[str, Any]:
    def written(found: Mapping[Any, tuple[Any, ...]]) -> dict[str, Any]:
        return {
            name: [{"text": reason.text, **plain({"needs": reason.needs})} for reason in reasons]
            for name, reasons in found.items()
            if reasons
        }

    recognition: dict[str, dict[str, Any]] = {"self": {}, "peer": {}}
    for (channel, value), reasons in availability.recognition.items():
        recognition[channel][value] = reasons
    return {
        "self": written(recognition["self"]),
        "peer": written(recognition["peer"]),
        "translation": written(availability.translation),
        "connection": written(availability.connection),
        "extension": written(availability.extension),
    }


async def inspected(world: World, settings: schema.AppSettingsVNext) -> Availability:
    scopes, collect = availability_scopes(
        world.evidence(settings), lambda changes: plan(world, settings, changes).candidate
    )
    readiness = world.readiness(settings)
    return collect(await readiness.inspect_scopes(scopes, doubted=world.unproven(settings)))


async def export_choices() -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    worlds, rules, causes = Shared(), Shared(), Shared()
    first: dict[str, int] = {}
    for name, given, evidence in choice_cases():
        world, settings = World(evidence), settings_of(given)
        with world.patches():
            availability = await inspected(world, settings)
            unproven = world.unproven(settings)
            trusted = availability.trusting(frozenset(unproven - set(world.rejected)))
            built = build_choices(world.evidence(settings), availability)
        choices = plain(built)
        places = {field: rules.place(rule) for field, rule in choices["fields"].items()}
        cases.append(
            {
                "name": name,
                **separate(given),
                "evidence": worlds.place(evidence),
                "choices": {
                    **choices,
                    "fields": {
                        field: place for field, place in places.items() if place != first.get(field)
                    },
                },
                "reasons": causes.place(reasons_of(availability)),
                "trusted": causes.place(reasons_of(trusted)),
                "unproven": sorted(unproven),
            }
        )
        first = first or places
    return {
        "evidence": worlds.values,
        "rules": rules.values,
        "reasons": causes.values,
        "cases": cases,
    }


def preset_cases() -> Iterable[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]]:
    def slot(given: Mapping[str, Any], **changes: Any) -> dict[str, Any]:
        configuration = snapshot_preset(settings_of(given))
        return {"configuration": configuration, "revision": 2, "alias": "Work", **changes}

    ready = {**ALL_CHECKED}
    deepgram = {"intent/stt/provider": "deepgram"}
    three = {1: slot({}), 2: slot(deepgram)}
    yield "running and saved", ready, FULL, {"slots": three, "active": 1, "running": True}
    yield "not running", ready, FULL, {"slots": three, "active": 1, "running": False}
    yield "modified", ready, FULL, {"slots": three, "active": 2, "running": True}
    yield "nothing installed", ready, {}, {"slots": three, "active": 1, "running": True}
    broken = {1: {"invalid_configuration": True, "configuration": None, "revision": 1}}
    yield "damaged", ready, FULL, {"slots": broken, "active": 1, "running": True}
    custom = {
        "intent/translation/model": "custom_http",
        "intent/translation/connection": "custom_http",
        "intent/translation/http_extension_id": EXTENSION,
    }
    keyed = {**FULL, "keys": {**KEYS, extension()["secrets"][0]["key"]: "present"}}
    saved = {3: slot(custom, http_extension_fingerprint="a" * 64), 1: slot(custom)}
    shown = {"slots": saved, "active": 3, "running": True}
    yield "extension", {**ready, **custom}, keyed, shown
    yield "extension without its key", {**ready, **custom}, FULL, shown
    yield "extension gone", ready, {**FULL, "extensions": []}, shown
    yield "extension changed", ready, {**FULL, "extensions": [extension("changed")]}, shown
    direct = {
        "intent/translation/self_voice_route": "gemini-4-live-translate",
        "intent/translation/peer_voice_route": "gemini-4-live-translate",
        "intent/languages/peer_source_mode": "auto",
    }
    unknown = {
        "intent/languages/target_language": "xx",
        "intent/languages/secondary_target_language": "yy",
        "intent/languages/source_language": "zz",
    }
    moved = {
        "intent/stt/custom/endpoint": "https://speech.example/v1",
        "intent/stt/soniox/endpoint": "wss://other.example/",
        "intent/local_llm/base_url": "https://texts.example/v1",
    }
    destinations = {1: slot(direct), 2: slot(unknown), 3: slot(moved)}
    held = {**KEYS, "custom_stt_api_key": "present", "local_llm_api_key": "present"}
    shown = {"slots": destinations, "active": None, "running": False}
    yield "keys for other places", ready, {**FULL, "keys": held}, shown
    lost = {**KEYS, "custom_stt_api_key": "unreadable", "local_llm_api_key": "unreadable"}
    yield "unreadable keys for other places", ready, {**FULL, "keys": lost}, shown


async def export_presets() -> dict[str, Any]:
    cases = []
    for name, given, evidence, presets in preset_cases():
        settings = settings_of(given)
        held = settings.intent.presets
        slots = tuple(replace(slot, **presets["slots"].get(slot.slot, {})) for slot in held.slots)
        held = replace(held, slots=slots, active_slot=presets["active"], seeded=True)
        settings = from_dict(
            to_dict(replace(settings, intent=replace(settings.intent, presets=held)))
        )
        world = World(evidence)
        control = object.__new__(application_control.ApplicationControlOwner)
        control.settings = SimpleNamespace(require_committed=lambda value=settings: value)
        control.application = SimpleNamespace(
            http_extension_registry=lambda value=world: value.registry,
            preset_runtime_converged=lambda _candidate, value=presets: value["running"],
        )
        control.preset_readiness = world.readiness(settings)
        control._revision = 1
        control.instance_id = "export"
        with world.patches():
            inspection = await control._inspect_presets(include_configuration=True)
        presentation = preset_presentation_from_inspection(inspection)
        cases.append(
            {
                "name": name,
                **separate({**given, "intent/presets": to_dict(settings)["intent"]["presets"]}),
                "evidence": evidence,
                "running": presets["running"],
                "presets": sections.presets_section(presentation, settings),
                "unchecked": sections.presets_section(replace(presentation, slots=()), settings),
            }
        )
    return {"cases": cases}


OFF = {
    "wanted": False,
    "lifecycle": "off",
    "failure": None,
    "activation_pending": False,
    "running": False,
    "presented": False,
    "target": None,
    "desktop_visible": False,
    "locked": False,
    "fell_back": False,
}
IDLE = {
    "starting": [],
    "talk": {
        "wanted": False,
        "active": False,
        "tried": False,
        "failure": None,
        "phase": None,
        "device": None,
    },
    "listen": {
        "wanted": False,
        "active": False,
        "starting": False,
        "warning": None,
        "device": None,
    },
    "translation": {"on": False, "starting": False, "needs_key": False, "ready": True},
}


def dashboard_cases() -> Iterable[tuple[str, dict, dict, dict, dict, str | None]]:
    agreed = {"state/peer_translation/eula_accepted": True}

    def status(**parts: Any) -> dict[str, Any]:
        return {
            name: (
                {**held, **parts.get(name, {})} if isinstance(held, dict) else parts.get(name, held)
            )
            for name, held in IDLE.items()
        }

    yield "idle", {}, {}, IDLE, OFF, None
    talking = {**ALL_CHECKED, **agreed, "intent/stt/provider": "deepgram"}
    for name, talk in {
        "wanted": {"wanted": True},
        "active": {"wanted": True, "active": True},
        "failed before it was tried": {"failure": "device_lost"},
        "failed": {"tried": True, "failure": "device_lost"},
        "failed while wanted": {"wanted": True, "failure": "device_lost", "phase": "failed"},
        "stopping": {"phase": "stopping"},
    }.items():
        yield f"talk {name}", talking, FULL, status(talk=talk), OFF, None
        yield f"talk {name}, blocked", talking, {}, status(talk=talk), OFF, None
    everything = ["self", "peer", "translation"]
    yield "everything starting", talking, FULL, status(starting=everything), OFF, None
    lifecycles = ("off", "starting", "recovering", "connected", "stopping", "failed")
    for lifecycle in lifecycles:
        captions = {**OFF, "wanted": True, "lifecycle": lifecycle}
        shown = {**captions, "desktop_visible": True, "failure": "steamvr_not_running"}
        listen = status(listen={"wanted": True})
        yield f"listen without {lifecycle} captions", talking, FULL, listen, captions, None
        yield f"{lifecycle} captions on the desktop", {}, FULL, IDLE, shown, None
        broken = {**captions, "failure": "openvr_failed"}
        yield f"{lifecycle} captions with a reason", {}, FULL, IDLE, broken, None
        odd = {**captions, "failure": "never_heard_of", "activation_pending": True}
        yield f"{lifecycle} captions to be shown", {}, FULL, IDLE, odd, None
    connected = {**OFF, "wanted": True, "lifecycle": "connected"}
    for warning in ("process_unavailable_ambiguous", "device_missing"):
        listen = status(listen={"wanted": True, "warning": warning}, starting=["peer"])
        yield f"listen {warning}", {}, FULL, listen, connected, None
        listen = status(listen={"wanted": True, "warning": warning, "starting": True})
        yield f"listen {warning} while starting", agreed, {}, listen, connected, None
    for route in ("direct", "game_audio"):
        listen = status(listen={"wanted": True, "active": True})
        yield f"listen over {route}", agreed, FULL, listen, connected, route
    for way in ("wasapi", "converted", "mme"):
        device = {"name": "Microphone (Example)", "way": way, "fallback": way != "wasapi"}
        for active in (True, False):
            talk = status(talk={"wanted": True, "active": active, "device": device})
            yield f"talk through {way}, active {active}", talking, FULL, talk, OFF, None
    speakers = {"name": "Speakers (Example)", "way": None, "fallback": True}
    for active in (True, False):
        listen = status(listen={"wanted": True, "active": active, "device": speakers})
        yield f"listen to speakers, active {active}", agreed, FULL, listen, connected, None
    for name, translation in {
        "on": {"on": True},
        "starting": {"on": True, "starting": True},
        "without a key": {"on": True, "needs_key": True},
        "not ready": {"on": True, "ready": False},
    }.items():
        yield f"translation {name}", talking, FULL, status(translation=translation), OFF, None
        yield f"translation {name}, blocked", {}, {}, status(translation=translation), OFF, None


def presentation_of(status: Mapping[str, Any], captions: Mapping[str, Any]) -> object:
    listen = status["listen"]
    return OverlayPeerPresentationState(
        overlay_intent_enabled=captions["wanted"],
        overlay_state=captions["lifecycle"],
        overlay_failure_reason=captions["failure"],
        peer_intent_enabled=listen["wanted"],
        peer_effective_enabled=listen["active"],
        peer_warning_reason=listen["warning"],
        peer_activation_starting=listen["starting"],
        desktop_first_visible=captions["desktop_visible"],
        overlay_activation_pending=captions["activation_pending"],
    )


async def export_dashboard() -> list[dict[str, Any]]:
    cases = []
    for name, given, evidence, status, captions, route in dashboard_cases():
        world, settings = World(evidence), settings_of(given)
        with world.patches():
            availability = await inspected(world, settings)
            blocked = availability.trusting(world.unproven(settings) - set(world.rejected))
        application = SimpleNamespace(
            state=lambda value=settings, on=status: SimpleNamespace(
                translation_enabled=on["translation"]["on"],
                peer_translation_eula_accepted=value.state.peer_translation.eula_accepted,
            ),
            overlay_peer_presentation_state=lambda value=(status, captions): presentation_of(
                *value
            ),
        )
        talk = status["talk"]
        section = sections.dashboard_section(
            application,
            {
                "capture_status": talk["phase"],
                "translation_starting": status["translation"]["starting"],
                "translation_needs_key": status["translation"]["needs_key"],
            },
            channels={
                "self": {
                    "desired_active": talk["wanted"],
                    "effective_active": talk["active"],
                    "failure_reason": talk["failure"],
                }
            },
            starting=frozenset(status["starting"]),
            settings=settings,
            availability=blocked,
            translation_ready=status["translation"]["ready"],
            sharing=SimpleNamespace(receive_route=route) if route is not None else None,
            tried_talk=talk["tried"],
        )
        for tile in ("talk", "listen"):
            if status[tile]["active"] and (device := status[tile]["device"]):
                section[tile]["device"] = device
        validate("DashboardState", plain(section))
        cases.append(
            {
                "name": name,
                **separate(given),
                "evidence": evidence,
                "status": status,
                "captions": captions,
                "route": route,
                "dashboard": plain(section),
            }
        )
    return cases


def export_captions() -> list[dict[str, Any]]:
    cases = []
    placement = {
        "anchor": "head_locked",
        "distance": 1.2,
        "offset_x": 0.0,
        "offset_y": -0.4,
        "text_scale": 1.0,
    }
    for target in ("steamvr", "desktop"):
        for changes in (
            {},
            {"wanted": True, "lifecycle": "connected", "running": True, "presented": True},
            {"wanted": True, "lifecycle": "failed", "failure": "window_reveal_lost"},
            {"wanted": True, "lifecycle": "failed", "failure": "openvr_failed", "running": True},
            {"lifecycle": "stopping", "failure": "openvr_failed", "locked": True},
        ):
            captions = {**OFF, **changes, "target": target if changes else None}
            application = SimpleNamespace(
                state=lambda value=captions: SimpleNamespace(
                    desktop_overlay_captions_locked=value["locked"]
                ),
                overlay_peer_presentation_state=lambda value=captions: presentation_of(IDLE, value),
            )
            output = {
                "configured_target": target,
                "effective_target": captions["target"] if captions["presented"] else None,
                "lifecycle": captions["lifecycle"],
                "runtime_active": captions["running"],
                "presentation_ready": captions["presented"],
                "failure_reason": captions["failure"],
            }
            draft = SimpleNamespace(**placement) if captions["running"] else None
            section = sections.captions_section(application, output=output, draft=draft)
            cases.append(
                {
                    "settings": {"intent/overlay/target": target},
                    "captions": captions,
                    "placement": placement if draft is not None else None,
                    "section": section,
                }
            )
    return cases


def export_notices() -> list[dict[str, Any]]:
    gemma_failed = {"status": "failed", "failure_phase": "runtime_files"}
    steps: list[dict[str, Any]] = [
        {"vrchat_osc": True},
        {"vrchat_osc": True, "managed_auth_pending": True},
        {"vrchat_osc": True, "managed_auth_pending": True, "gpu": {"status": "unsupported"}},
        {"vrchat_osc": True, "gpu": {"status": "installing", "progress_percent": 4}},
        {
            "vrchat_osc": True,
            "gpu": {"status": "installing", "progress_percent": 9},
            "local_stt": {"status": "downloading", "percent": 3, "model_id": "kanaria-v1.0-ja-q8"},
            "managed_gemma": {"status": "checking"},
        },
        {
            "vrchat_osc": True,
            "local_stt": {"status": "downloading", "percent": None, "model_id": "other"},
            "managed_gemma": gemma_failed,
        },
        {"vrchat_osc": True, "managed_gemma": gemma_failed, "overlay_fallback": True},
        {"overlay_failure": "steamvr_not_running", "vrchat_osc": True},
        {"overlay_failure": "openvr_failed"},
        {},
    ]
    for status in ("self_loading", "peer_loading", "start_failed"):
        steps.append({"local_stt": {"status": status, "percent": None, "model_id": None}})
    for status in ("missing", "invalid", "download_failed"):
        model = "gigaam-v4-e2e-rnnt-q8-0-transcribe-cpu"
        steps.append({"local_stt": {"status": status, "percent": None, "model_id": model}})
    for status, action in (
        ("discovery_failed", "rediscover"),
        ("unavailable_device", None),
        ("not_installed", "install"),
        ("invalid", "repair"),
        ("cuda_preparation", None),
        ("install_failed", "reinstall"),
        ("activation_failed", "restart"),
    ):
        steps.append({"gpu": {"status": status, "action": action, "progress_percent": 0}})
    for gemma in (
        {"status": "downloading", "progress_percent": 12},
        {"status": "downloading", "progress_percent": 7, "runtime_download": "cuda"},
        {"status": "preparing"},
        {"status": "failed", "gpu_only": True, "failure_phase": "runtime"},
        {"status": "failed"},
        {"status": "cancelled"},
    ):
        steps.append({"managed_gemma": gemma})
    order = NoticeOrder()
    cases = []
    for step in steps:
        failure = step.get("overlay_failure")
        captions = {**OFF, "fell_back": bool(step.get("overlay_fallback"))}
        if failure is not None:
            captions.update(wanted=True, lifecycle="failed", failure=failure)
        projections = {
            **{name: value for name, value in step.items() if name != "overlay_failure"},
            "gpu": {"notice": GpuDashboardNotice(**step["gpu"]) if "gpu" in step else None},
            "managed_gemma": (
                ManagedGemmaDashboardNotice(**step["managed_gemma"])
                if "managed_gemma" in step
                else None
            ),
        }
        application = SimpleNamespace(
            overlay_peer_presentation_state=lambda value=captions: presentation_of(IDLE, value)
        )
        cases.append(
            {
                "status": step,
                "captions": captions,
                "notices": sections.notices_section(application, projections, order),
            }
        )
    return cases


def export_links() -> list[dict[str, Any]]:
    people = [
        {"number": 1, "name": "Ari", "state": "connected", "palette_index": 2},
        {"number": 2, "name": None, "state": "preparing", "palette_index": None},
        {"number": 3, "name": "Bo", "state": "absent", "palette_index": 0},
    ]
    reasons = (
        *(None, "fifth_participant", "room_ineligible", "roster_unknown", "listen_off"),
        *("listen_unavailable", "receiver_saturated", "receiver_unavailable"),
        *("network_unavailable", "roster_mismatch", "not_together", "another reason"),
    )
    cases = []
    for active, mode, route in (
        (False, "off", "off"),
        (True, "auto", "direct"),
        (True, "manual", "game_audio"),
    ):
        for reason in reasons if active else (None,):
            for present in ([], people[:2], people, people[2:]):
                status = {
                    "available": True,
                    "active": active,
                    "mode": mode,
                    "receive_route": route,
                    "outgoing_ready": active,
                    "participants": present,
                    "fallback_reason": reason,
                }
                presentation = PeerSharingPresentation(
                    **{
                        **status,
                        "participants": tuple(PeerSharingParticipant(**one) for one in present),
                    },
                    unavailable_reason=None,
                )
                section = sections.direct_link_section(presentation, notice_accepted=True)
                cases.append({"status": status, "section": section})
    return cases


def export_models() -> list[dict[str, Any]]:
    steps = (
        {},
        READY,
        {MODELS[0]: "downloading", MODELS[1]: "installed"},
        {MODELS[-1]: "importing"},
        {MODELS[2]: "deleting", MODELS[3]: "invalid"},
    )
    failures = {MODELS[1]: "task_busy", MODELS[2]: "nothing_known"}
    cases = []
    for models in steps:
        entries = tuple(
            SimpleNamespace(
                model_id=choice.model_id,
                name=choice.name,
                description_key=choice.description_key,
                purpose=choice.purpose,
                size_bytes=choice.size_bytes,
                status=models.get(choice.model_id, "missing"),
                progress_percent=31 if models.get(choice.model_id) == "downloading" else None,
                failure_code=failures.get(choice.model_id) if not models else None,
                importable=choice.importable,
                required_files=choice.required_files,
            )
            for choice in model_asset_choices()
        )
        application = SimpleNamespace(model_asset_entries=lambda value=entries: value)
        cases.append(
            {
                "models": models,
                "failures": {} if models else failures,
                "progress": 31,
                "section": sections.models_section(application, {}),
            }
        )
    return cases


def export_credentials() -> list[dict[str, Any]]:
    refused = {"state": "failed", "message": "error.api_key_invalid"}
    unreadable = {"keys": {"openai_api_key": "present", "gemini_api_key": "unreadable"}}
    secret = extension()["secrets"][0]["key"]
    cases = []
    for name, given, evidence, checks in (
        ("no keys", {}, {}, {}),
        ("checked keys", ALL_CHECKED, FULL, {}),
        ("unchecked keys", {}, {**FULL, "keys": {**KEYS, secret: "present"}}, {}),
        (
            "a key being checked and a refused one",
            ALL_CHECKED,
            FULL,
            {
                "openai_api_key": {"state": "verifying", "message": None},
                "deepseek_api_key": refused,
                "photo_api_key": refused,
                "local_llm_api_key": refused,
            },
        ),
        ("luna checked for another model", {**checked("openai")}, FULL, {}),
        ("unreadable", ALL_CHECKED, unreadable, {}),
        ("environment", {}, {"environment": ["GEMINI_API_KEY", "ALIBABA_API_KEY"]}, {}),
    ):
        world = World(evidence)
        if name == "luna checked for another model":
            entry = copy.deepcopy(given["state/provider_verification/openai"])
            entry["verifier_context"]["model"] = "gpt-5"
            given = {"state/provider_verification/openai": entry}
        with world.patches():
            present, stored = world.credentials()
        section = sections.credentials_section(
            settings_of(given),
            readable="unreadable" not in world.keys.values(),
            present=present,
            stored=stored,
            extension_labels={
                item["key"]: f"{found['name']}: {item['label']}"
                for found in world.extensions
                for item in found["secrets"]
            },
            verifications={
                key: sections.Verification(
                    check["state"],
                    application_control.Message(check["message"]) if check["message"] else None,
                )
                for key, check in checks.items()
            },
        )
        cases.append(
            {
                "name": name,
                **separate(given),
                "evidence": evidence,
                "checks": checks,
                "section": section,
            }
        )
    return cases


def export_photos() -> list[dict[str, Any]]:
    models = (
        *("google/gemma-4-26b", "Gemma 4", "gemma-4.5", "gemma4b", "mygemma4", "my-gemma4"),
        *("qwen2.5-vl-7b", "qwen-2_5_vl", "qwen2.5vlx", "qwen2-vl", "Qwen/Qwen3-VL:8b"),
        *("qwen3.5", "qwen3.55", "qwen-4", "qwen4b", "glm-4.6v", "glm4.6v-flash"),
        *("minicpm-v-4.5", "minicpm-v4_7", "minicpm-v-4.6", "llava", "xqwen4 qwen4"),
    )
    cases = []
    states: list[tuple[dict[str, Any], dict[str, Any], bool]] = [
        (
            {"intent/photo/route": "custom", "intent/photo/model": model},
            {"route": "custom", "coordinates": inferred_coordinates(model)},
            False,
        )
        for model in models
    ]
    manual = {"intent/photo/route": "custom", "intent/photo/coordinates": "pixel_xyxy"}
    states.append((manual, {"route": "custom", "coordinates": "pixel_xyxy"}, False))
    states.append(({"intent/photo/route": "custom"}, {"route": "custom"}, True))
    states.append(({"intent/photo/enabled": False}, {"route": "managed"}, False))
    for given in ({}, {"intent/photo/route": "gemini"}):
        for fallback in ("managed", "flash-lite"):
            for route in (None, "managed", "gemini", "chatgpt"):
                for remaining in (None, 0, 5):
                    for helium in (None, 0, 3) if route == "gemini" else (None,):
                        status = {
                            "route": route,
                            "remaining": remaining,
                            "allowance": 20,
                            "helium_remaining": helium,
                        }
                        chosen = {**given, "intent/photo/gemini_fallback": fallback}
                        states.append((chosen, status, False))
    for given, status, testing in states:
        settings, snapshot = settings_of(given), PhotoStatusSnapshot(**status)
        section = sections.photo_section(
            settings,
            snapshot,
            availability=application_control.photo_availability(settings.intent.photo, snapshot),
            testing=testing,
        )
        cases.append({"settings": given, "status": status, "testing": testing, "section": section})
    return cases


def export_voice() -> list[dict[str, Any]]:
    cases = []
    for enabled in (False, True):
        for available, capture, ready in (
            (False, False, False),
            (True, False, False),
            (True, True, True),
        ):
            status = {"available": available, "capture_available": capture, "ready": ready}
            section = sections.voice_control_section(
                {**status, "enabled": enabled},
                phase="listening",
                outcome=None,
                localize=lambda *_args, **_kwargs: None,
                part=lambda value: value,
            )
            given = {"intent/voice_input/enabled": enabled, "intent/voice_input/guide_seen": True}
            cases.append({"settings": given, "status": status, "section": plain(section)})
    return cases


def export_accounts() -> list[dict[str, Any]]:
    cases = []
    chosen = {
        "intent/translation/model": "deepseek_v4_flash_41",
        "intent/translation/connection": "managed_china",
    }
    for given in ({}, chosen):
        for sign_in in (None, "openrouter", "discord"):
            chatgpt = {"signed_in": True, "email": "ari@example.com", "in_progress": False}
            managed = {
                "provider": "discord",
                "available": True,
                "selected": not given,
                "credential_present": bool(sign_in),
                "in_progress": sign_in == "discord",
                "trial": "active",
            }
            remaining = {"visible": True, "remaining_percent": 42} if sign_in else {}
            signing = sign_in and {
                "provider": sign_in,
                "phase": "authorization_required",
                "authorization_url": "https://example.com/sign-in",
            }
            settings = settings_of(given)
            section = sections.accounts_section(
                SimpleNamespace(chatgpt_sign_in_required=lambda *, snapshot: True),
                {"managed_key": remaining},
                signing,
                chatgpt=SimpleNamespace(**chatgpt),
                managed=managed,
                managed_china=settings.intent.translation.connection == "managed_china",
            )
            cases.append(
                {
                    "settings": given,
                    "chatgpt": {**chatgpt, "sign_in_required": True},
                    "managed": managed,
                    "remaining": remaining,
                    "sign_in": signing,
                    "section": section,
                }
            )
    return cases


def export_loopback() -> list[dict[str, Any]]:
    programs = [
        {"value": "process:discord:stable", "name": "Discord (2)", "count": 2, "enabled": False},
        {"value": LOOPBACK, "name": "Talk", "count": None, "enabled": True},
        {"value": "process:generic:c:\\a.exe", "name": "", "count": None, "enabled": True},
        {
            "value": "process:vrchat:c:\\vrchat\\vrchat.exe",
            "name": "VRChat",
            "count": None,
            "enabled": True,
        },
    ]
    outputs = ["Speakers", "Headset"]
    decode = PeerCaptureTargetApplicationOwner.decode_option
    cases = []
    for current in (
        *("device:", "device:Speakers", "device:gone", LOOPBACK, "process:discord:canary"),
        *("process:generic:c:\\games\\gone.exe", "process:vrchat:c:\\old\\vrchat.exe"),
    ):
        settings = settings_of({})
        target = replace(settings.intent.desktop_audio, capture_target=decode(current))
        settings = replace(settings, intent=replace(settings.intent, desktop_audio=target))
        owner = PeerCaptureTargetApplicationOwner(
            settings=SimpleNamespace(canonical=settings),
            localize=lambda key: key,
            processes=SimpleNamespace(
                candidates=lambda: [
                    SimpleNamespace(
                        target=decode(found["value"]).process,
                        name=found["name"],
                        enabled=found["enabled"],
                    )
                    for found in programs
                ]
            ),
            devices=SimpleNamespace(names=lambda: outputs),
            runtime_effects=None,
            settings_presentation_sink=None,
            warning_reset=None,
            stop_audio_test=None,
        )
        cases.append(
            {
                "programs": programs,
                "outputs": outputs,
                "current": current,
                "value": owner.current_value(),
                "options": [
                    {
                        "value": option.value,
                        "name": option.message.id if option.message is not None else option.label,
                        "known": option.message is not None,
                        "selectable": not option.disabled,
                        "count": option.count,
                    }
                    for option in owner.options()
                ],
            }
        )
    return cases


async def export_sections() -> dict[str, Any]:
    return {
        "dashboard": await export_dashboard(),
        "captions": export_captions(),
        "notices": export_notices(),
        "direct_link": export_links(),
        "models": export_models(),
        "credentials": export_credentials(),
        "photo": export_photos(),
        "voice_control": export_voice(),
        "accounts": export_accounts(),
        "loopback": export_loopback(),
    }


CORE_STEPS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("settings.apply", {"recognition.self": "deepgram", "recognition.peer": "soniox"}),
    ("settings.apply", {"languages.secondary_target": "ja", "languages.peer_source": "auto"}),
    ("settings.apply", {"overlay.mode": "desktop", "overlay.desktop_size": "large"}),
    ("settings.apply", {"translation.selection": "local_llm", "local_llm.model": "gemma"}),
    ("settings.apply", {"photo.selection": "custom", "photo.model": "gemma-4"}),
    ("settings.apply", {"translation.selection": "gemini-4-live-translate"}),
    ("settings.apply", {"translation.selection": "gpt_6_luna", "chatbox.source": "custom"}),
    ("languages.swap", {"channel": "self"}),
)


def avatar_cases() -> Iterable[tuple[dict[str, Any], str, Any]]:
    languages = "intent/languages/"
    second = {
        languages + "secondary_target_language": "ja",
        languages + "secondary_source_language": "ko",
    }
    for given in ({}, second, {languages + "peer_source_mode": "manual"}):
        yield from ((given, "peer_source_auto", value) for value in (True, False))
        for name in ("own_source", "own_target", "peer_source", "peer_target"):
            yield from ((given, name, value) for value in ("en", "ja", "ko", "zh-CN"))
        for name in ("own_second_source", "own_second_target"):
            yield from ((given, name, value) for value in ("", "en", "ja", "ko"))
    for given in ({}, {"intent/osc/vrc_mic_intercept": True}):
        yield from ((given, "mute_sync", value) for value in (True, False))
    for given in ({}, {"intent/osc/chatbox_include_source": False}):
        yield from ((given, "chatbox_source", value) for value in (True, False))
    for name in ("own_recognizer", "peer_recognizer"):
        yield from (({}, name, value) for value in sorted(set(ASR_IDS.values())))
    model, connection = "intent/translation/model", "intent/translation/connection"
    history = "intent/translation/connection_history"
    chosen = (
        {},
        {model: "index_translate_35b", connection: "public_api"},
        {model: "gpt_6_luna", connection: "chatgpt", history: {"qwen38_flash": "official_byok"}},
        {model: "gemma4_26b_31b", connection: "openrouter_korea"},
        {model: "managed_gemma", connection: "gpu", history: {"gemma4_26b_31b": "openrouter"}},
        {model: "custom_http", connection: "custom_http"},
    )
    for given in chosen:
        for value, name in TRANSLATION_MODEL_IDS.items():
            yield given, "translator", [name, TRANSLATION_CONNECTION_BY_MODEL_ID.get(value)]


async def avatar_change(
    settings: schema.AppSettingsVNext, name: str, value: Any
) -> schema.AppSettingsVNext:
    held = [settings]

    async def apply(changed: schema.AppSettingsVNext) -> bool:
        held[0] = changed
        return True

    owner = SettingsBackedOscControlApplication(
        settings_provider=lambda: held[0],
        apply_settings=apply,
        translation_model_normalizer=materialize_canonical_translation_settings,
    )
    languages = settings.intent.languages
    spoken = {
        "own_source": languages.source_language,
        "own_target": languages.target_language,
        "peer_source": languages.peer_source_language,
        "peer_target": languages.peer_target_language,
    }
    if name in spoken:
        spoken[name] = value
        await owner.set_languages(
            **{field.replace("own", "self"): code for field, code in spoken.items()}
        )
    elif name == "translator":
        await owner.set_translation_model(*value)
    else:
        change = {
            "own_second_source": owner.set_secondary_source_language,
            "own_second_target": owner.set_secondary_target_language,
            "peer_source_auto": owner.set_peer_auto_detect,
            "mute_sync": owner.set_mute_sync,
            "chatbox_source": owner.set_chatbox_source,
            "own_recognizer": owner.set_self_asr,
            "peer_recognizer": owner.set_peer_asr,
        }[name]
        await change(value)
    return held[0]


async def export_avatar() -> dict[str, Any]:
    cases = []
    for given, name, value in avatar_cases():
        settings = settings_of(given)
        changed = await avatar_change(settings, name, value)
        stored = difference(to_dict(settings), to_dict(changed))
        cases.append({"settings": given, "wish": name, "value": value, "stored": stored})
    return {"cases": cases}


CORE_SECTIONS = (
    *("settings", "choices", "presets", "credentials", "models", "consent", "photo"),
    *("captions", "notices", "dashboard", "voice_control", "extensions"),
)


def serve(arguments: list[str]) -> int:
    from stand_in_core import stand_in

    from puripuly_heart.app.services.client_state import service
    from puripuly_heart.app.services.ui_application import UiApplicationBoundary
    from puripuly_heart.main import main as run_core

    async def nothing(_service: object) -> None:
        return None

    stand_in()
    world = World(FULL)
    loopback = world.evidence(settings_of({})).devices.loopback
    service.enumerate_audio_devices = lambda _settings: {
        name: DEVICES[name] for name in ("host_apis", "microphones")
    }
    UiApplicationBoundary.list_loopback_capture_options = lambda _self: list(loopback)
    service.ClientService._after_launch = nothing
    sys.argv = [sys.argv[0], *arguments]
    return run_core()


async def export_core() -> dict[str, Any]:
    cases = []
    shared = Shared()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        profile = Path(directory)
        config = profile / "settings.json"
        settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
        settings["intent"]["osc"]["connection_mode"] = "off"
        config.write_text(json.dumps(settings, ensure_ascii=False), encoding="utf-8")
        command = [sys.executable, str(Path(__file__).resolve()), "serve"]
        command += ["--config", str(config), "run-headless", "--attended"]
        async with (
            LaunchedCore(command, env=isolated_environment(profile)) as core,
            CoreClient(core.report, attend=True) as client,
        ):
            await client.wait(lambda state: state["choices"]["checked"])
            for name, arguments in ((None, {}), *CORE_STEPS):
                if name is not None:
                    values = {"changes": arguments} if name == "settings.apply" else arguments
                    result = await client.command(name, revision=client.revision, **values)
                    if result["operation"]["status"] not in ("succeeded", "degraded"):
                        raise RuntimeError(f"{name} {arguments}: {result}")
                await asyncio.sleep(3)
                state = {section: client.sections[section] for section in CORE_SECTIONS}
                rules = state["choices"]["fields"]
                fields = {field: shared.place(rule) for field, rule in rules.items()}
                state["choices"] = {**state["choices"], "fields": fields}
                state["extensions"] = {**state["extensions"], "directory": ""}
                stored = json.loads(config.read_text(encoding="utf-8"))
                cases.append(
                    {
                        "command": name,
                        "arguments": arguments,
                        "settings": difference(BASE, stored),
                        "sections": {
                            section: shared.place(value) for section, value in state.items()
                        },
                    }
                )
    devices = {name: found for name, found in DEVICES.items() if "gpu" not in name}
    return {"devices": devices, "shared": shared.values, "cases": cases}


EXPORTS: dict[str, Callable[[], Any]] = {
    "plans": export_plans,
    "choices": lambda: asyncio.run(export_choices()),
    "presets": lambda: asyncio.run(export_presets()),
    "sections": lambda: asyncio.run(export_sections()),
    "avatar": lambda: asyncio.run(export_avatar()),
    "core": lambda: asyncio.run(export_core()),
}


def write(name: str, value: Any) -> None:
    def line(item: Any) -> str:
        return json.dumps(item, ensure_ascii=False, separators=(",", ":"))

    lines = []
    for key, items in value.items():
        if isinstance(items, list):
            rows = ",\n".join(line(item) for item in items)
            lines.append(f"{line(key)}:[\n{rows}\n]")
        else:
            lines.append(f"{line(key)}:{line(items)}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    text = "{\n" + ",\n".join(lines) + "\n}\n"
    (OUTPUT / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")


def main() -> int:
    if sys.argv[1:2] == ["serve"]:
        return serve(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", metavar="NAME", help=", ".join(EXPORTS))
    names = parser.parse_args().names or list(EXPORTS)
    if unknown := set(names) - set(EXPORTS):
        parser.error(f"unknown: {', '.join(sorted(unknown))}")
    write("base", {"settings": BASE, "checks": ALL_CHECKED, "values": BASE_VALUES})
    for name in names:
        write(name, EXPORTS[name]())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
