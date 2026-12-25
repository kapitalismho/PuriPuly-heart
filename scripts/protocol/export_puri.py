"""Write what the Python chat with Puri asks, changes and shows to protocol/values/puri.

python scripts/protocol/export_puri.py            write every file
python scripts/protocol/export_puri.py --check    compare with the files already there

world.json          what the core answers to queries at first
conversations.json  scripted conversations: what the user does and what Relay and the core answer,
                    then what was sent to Relay, what was submitted, how commands ended and what
                    the chat showed
calls.json          every action of every tool with each further field Relay's schema of the tool
                    offers, and the arguments the action takes or how it is refused

Identities are numbered, times are removed, and texts are «their identifiers». The Python core
fails to name an applied change of the translation service; here it names it as its card does.
Whether it names a change at the reply before or after the change depends on its timing; here it
is always the reply that tells about the change. It calls the outcome of a command the core
refused unknown; here that command did not run.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/puri"
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(Path(__file__).parent)]

from replay import isolated_environment  # noqa: E402

IDENTITY = re.compile(r"\b[0-9a-f]{32}\b|\bPP-[0-9A-F]{16}\b")
NOTICE = "[app notice] confirmation "


def channel(provider: str, active: bool) -> dict[str, Any]:
    return {
        "selected_provider": provider,
        "runtime_provider": provider if active else None,
        "desired_active": active,
        "effective_active": active,
        "capture": {
            "state": "running" if active else "stopped",
            "generation": 3,
            "desired_active": active,
            "effective_active": active,
            "has_source": active,
            "capture_target": {"kind": "default_output_device", "name": "PRIVATE"},
        },
    }


async def choice_catalog(settings: dict[str, Any], devices: dict[str, Any]) -> dict[str, Any]:
    from types import SimpleNamespace
    from unittest.mock import patch

    from puripuly_heart.app.services.application_control import ApplicationControlOwner
    from puripuly_heart.config.settings_vnext.serialization import from_dict
    from puripuly_heart.core.i18n import available_locales

    application = SimpleNamespace(
        http_extension_registry=lambda: None,
        list_loopback_capture_options=lambda: (),
        current_loopback_capture_option_value=lambda: "",
    )
    owner = SimpleNamespace(
        application=application,
        locale_choices=available_locales(),
        gpu=lambda: None,
        provisioning=lambda: None,
    )
    with patch(
        "puripuly_heart.app.services.application_audio_devices.enumerate_audio_devices",
        return_value=devices,
    ):
        catalog = await ApplicationControlOwner._settings_choice_catalog(
            owner, {}, from_dict(settings)
        )
    return catalog


async def world() -> dict[str, Any]:
    from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
    from puripuly_heart.config.settings_vnext.serialization import to_dict
    from puripuly_heart.core.diagnostics import project_diagnostic_record

    settings = to_dict(AppSettingsVNext())
    settings["intent"]["audio"].update(
        input_host_api="Windows WASAPI (Compatibility Mode)", input_device="Headset (Example)"
    )
    settings["state"]["managed_connection"]["installation_id"] = "PRIVATE"
    settings["state"]["telemetry"]["anonymous_id"] = "PRIVATE"
    settings["state"]["provider_verification"] = {
        "deepgram": {"status": "verified"},
        "openrouter": {"status": "failed"},
    }
    devices = {
        "host_apis": ["MME", "Windows WASAPI"],
        "microphones": [
            {"name": "Headset (Example)", "host_api": "MME", "selected_host_api": False},
            {"name": "Headset (Example)", "host_api": "Windows WASAPI", "selected_host_api": True},
            {
                "name": "C:/Users/PRIVATE/mic",
                "host_api": "Windows WASAPI",
                "selected_host_api": True,
            },
        ],
        "loopback_outputs": ["Speakers (Example)"],
        "errors": {},
    }
    record = {
        "diagnostic_id": "d" * 32,
        "diagnostic_sequence": 4,
        "component": "translation",
        "operation": "translate",
        "code": "provider.auth",
        "category": "auth",
        "severity": "error",
        "disposition": "failed",
        "status_code": 401,
        "fields": {"provider": "openrouter"},
    }
    return {
        "app.status": {
            "host_pid": 999,
            "translation_enabled": True,
            "translation_runtime_ready": True,
            "overlay_target": "desktop",
            "stopping": False,
            "channels": {
                "self": channel("local_cpu_auto", True),
                "peer": channel("local_cpu_auto", False),
            },
            "audio_test": {
                "state": "idle",
                "desired_active": False,
                "channels": {"self": {"state": "off", "code": "Not A Code"}},
            },
        },
        "settings.current": {
            "revision": 41,
            "settings": settings,
            "private_presence": {
                "local_llm.base_url": True,
                "prompts.system_prompt_override": False,
            },
        },
        "settings.choices": await choice_catalog(settings, devices),
        "accounts.status": {
            "chatgpt": {"available": True, "signed_in": False, "in_progress": False},
            "managed": {
                "provider": "discord",
                "available": True,
                "selected": True,
                "credential_present": True,
                "in_progress": False,
                "trial": "active",
                "budget": {"availability": "cached", "remaining_percent": 80},
            },
        },
        "audio.devices": devices,
        "secrets.presence": {
            "presence": {
                "openrouter_api_key": True,
                "deepgram_api_key": True,
                "deepseek_api_key": False,
                "custom_name": True,
            }
        },
        "overlay.status": {
            "locked": True,
            "output": {"lifecycle": "running", "presentation_ready": True, "caption": "PRIVATE"},
        },
        "osc.status": {
            "output": {
                "configured_mode": "automatic",
                "effective_mode": "automatic",
                "local_availability": "available",
                "destination_source": "discovered",
                "query_service_started": True,
                "configured_host": "PRIVATE",
                "local_listener": {"status": "matched", "vrchat_running": True, "observed_at": 7.5},
            }
        },
        "photo.status": {"enabled": True, "route": "managed", "availability": "available"},
        "diagnostics.health": {
            "history": {"availability": "retained_current_run", "evicted_records": 2},
            "file": {"availability": "active", "writer_alive": True, "dropped_records": 0},
        },
        "diagnostics.history": {
            "availability": "retained_current_run",
            "lookup": "found",
            "latest_sequence": 4,
            "truncated": False,
            "records": [project_diagnostic_record(record)],
        },
        "gpu.status": {
            "state": "ready",
            "path": "C:/Users/PRIVATE",
            "devices": [{"id": "gpu-0", "label": "Example GPU", "available": True, "uuid": "x"}],
        },
        "models.status": {
            "gemma": {"state": "absent", "model_id": "gemma-12b", "progress_percent": 10},
            "models": [{"model_id": "sensevoice", "installed": True, "size_bytes": 1000}],
        },
        "auth.status": {"status": "idle", "chatgpt": {"available": True, "signed_in": False}},
        "consent.peer_translation": {"accepted": True, "revision": 41},
    }


def classified(route: str = "work", effort: str = "medium", *modules: str) -> dict[str, Any]:
    from puripuly_heart.app.services.agent_chat.modules import MODULES

    answers = [
        {"name": "effort", "type": "choice", "choice": effort},
        {"name": "route", "type": "choice", "choice": route},
    ]
    if modules:
        relation, *chosen = modules
        answers += [
            {
                "name": f"context_{module}",
                "type": "choice",
                "choice": "include" if module in chosen else "omit",
            }
            for module in MODULES[1:]
        ]
        answers.append({"name": "context_relation", "type": "choice", "choice": relation})
    return {"answers": answers}


def reply(text: str, *deltas: str) -> dict[str, Any]:
    return {
        "text": list(deltas) or [text],
        "response": {
            "status": "completed",
            "output": [
                {"id": "rs_1", "type": "reasoning", "summary": [], "encrypted_content": "x"},
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                },
            ],
        },
    }


def calls(*given: tuple[str, str, dict[str, Any] | str]) -> dict[str, Any]:
    return {
        "text": [],
        "response": {
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "id": f"fc_{identity}",
                    "call_id": identity,
                    "name": name,
                    "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
                    "status": "completed",
                }
                for identity, name, arguments in given
            ],
        },
    }


def refused(code: str, service: bool = True) -> dict[str, Any]:
    return {"refused": code, "service": service}


def send(text: str, *answers: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {"do": "send", "text": text, "answers": list(answers), **more}


def receipt(number: int, status: str, **more: Any) -> dict[str, Any]:
    return {
        "operation_id": f"operation-{number}",
        "status": status,
        "terminal": status not in ("accepted", "running"),
        **more,
    }


def scripts() -> dict[str, list[dict[str, Any]]]:
    changes = {
        "overlay.target": "steamvr",
        "languages": {"source": "ja", "secondary_source": "en", "target": "ko"},
        "translation.connection": "openrouter",
        "peer_stt.provider": "deepgram",
    }
    propose = {"action": "settings", "changes": changes}
    after = {
        "settings.current": {
            "revision": 42,
            "settings": {"intent": {"overlay": {"target": "steamvr"}}},
        }
    }
    return {
        "changes": [
            send(
                "Show captions in VR and speak Japanese",
                classified("work", "medium", "new", "languages", "output"),
                calls(
                    ("call_1", "read_app", {"topic": "translation"}),
                    ("call_2", "read_app", {"topic": "output"}),
                ),
                calls(("call_3", "manage_proposal", propose)),
                reply("Check the card. It is ready.", "Check the", " card. It", " is ready."),
            ),
            {
                "do": "confirm",
                "answers": [],
                "receipts": [
                    [receipt(1, "accepted"), receipt(1, "applied", revision=42, saved=True)]
                ],
                "patch": after,
            },
            {
                "do": "confirm",
                "answers": [],
                "receipts": [[receipt(2, "applied", revision=43)]],
                "patch": {"settings.current": {"revision": 43}},
            },
            {
                "do": "confirm",
                "answers": [reply("All of it is saved.")],
                "receipts": [[receipt(3, "degraded", revision=44, effect="saved_only")]],
                "patch": {"settings.current": {"revision": 44}},
            },
            send(
                "Thanks, what about sound?",
                classified("work", "low", "continue", "audio"),
                reply("Sound is on."),
            ),
        ],
        "declined": [
            send(
                "Use the other microphone",
                classified("work", "high", "new", "audio"),
                calls(
                    (
                        "call_1",
                        "manage_proposal",
                        {
                            "action": "settings",
                            "changes": {
                                "audio.input_host_api": "MME",
                                "self_vad.speech_threshold": 0.4,
                                "peer_vad.hangover_ms": 900,
                            },
                        },
                    ),
                    ("call_2", "set_app", {"target": "translation", "enabled": False}),
                ),
                reply("Press the button."),
            ),
            {"do": "dismiss", "answers": []},
            {"do": "dismiss", "card": "gone", "answers": []},
            send(
                "Forget my OpenRouter key",
                classified("work", "low", "new", "translation"),
                calls(
                    (
                        "call_3",
                        "manage_proposal",
                        {"action": "secrets.delete", "name": "openrouter_api_key"},
                    )
                ),
                reply("Confirm it."),
            ),
            {
                "do": "confirm",
                "answers": [reply("It is gone.")],
                "receipts": [[receipt(1, "applied", present=False)]],
            },
            send(
                "Sign out of Discord, no, reset the window",
                classified("work", "low"),
                calls(
                    ("call_4", "manage_proposal", {"action": "auth.logout", "provider": "discord"})
                ),
                calls(("call_5", "manage_proposal", {"action": "overlay.position.reset"})),
                calls(("call_6", "manage_proposal", {"action": "withdraw", "card_id": "wrong"})),
                reply("Confirm the reset."),
            ),
            {
                "do": "confirm",
                "answers": [reply("It did not work.")],
                "receipts": [
                    [receipt(2, "rejected", code="revision_conflict", reason="Not a code")]
                ],
            },
        ],
        "keys": [
            send(
                "Help me with a Deepgram key",
                classified("work", "low", "new", "recognition"),
                calls(("call_1", "open_app", {"view": "provider_setup", "provider": "deepgram"})),
                reply("Open the page and enter the key."),
            ),
            {"do": "open_setup", "kind": "key_console", "answers": []},
            {"do": "enter_key", "value": "  ", "answers": []},
            {"do": "enter_key", "value": "wrong", "verified": False, "answers": []},
            {
                "do": "enter_key",
                "value": "right",
                "verified": True,
                "answers": [reply("The key works.")],
            },
            send(
                "And Soniox, in settings, and my account",
                classified("work", "low", "continue", "recognition", "accounts"),
                calls(
                    ("call_2", "read_app", {"topic": "provider_setup", "provider": "deepgram"}),
                    ("call_3", "open_app", {"view": "provider_setup", "provider": "soniox"}),
                    ("call_4", "set_app", {"target": "overlay", "enabled": True}),
                ),
                calls(("call_5", "open_app", {"view": "accounts"})),
                calls(
                    (
                        "call_6",
                        "open_app",
                        {"view": "settings", "section": "api", "provider": "soniox"},
                    )
                ),
                reply("Choose one."),
            ),
            {"do": "open_setup", "kind": "account", "answers": []},
            {
                "do": "key_checked",
                "provider": "soniox",
                "verified": True,
                "answers": [reply("Fine.")],
            },
            send(
                "Gemini, then",
                classified("work", "low", "new", "recognition"),
                calls(("call_7", "open_app", {"view": "provider_setup", "provider": "gemini"})),
                reply("Enter it."),
            ),
            {"do": "dismiss", "answers": []},
            {"do": "key_checked", "provider": "gemini", "verified": True, "answers": []},
        ],
        "commands": [
            send(
                "Turn on captions and test translation",
                classified("work", "low", "new", "output"),
                calls(
                    ("call_1", "set_app", {"target": "overlay", "enabled": True}),
                    ("call_2", "probe_app", {"target": "translation.self"}),
                    ("call_3", "retry_app", {"target": "osc_discovery"}),
                    ("call_4", "read_app", {"topic": "operation", "operation_id": "operation-1"}),
                ),
                calls(("call_5", "read_app", {"topic": "operation", "operation_id": "nothing"})),
                reply("Captions are on."),
                receipts=[
                    [receipt(1, "accepted"), receipt(1, "applied", settings_changed=False)],
                    [
                        receipt(
                            2,
                            "applied",
                            translation_result="translated",
                            target_languages=["ko", "ja", "en"],
                            target_results=[{"target_language": "ko", "status": "applied"}],
                            error=None,
                        )
                    ],
                    [receipt(3, "failed", reason="discovery_timeout", retry_started=True)],
                ],
            ),
            send(
                "Check the microphone",
                classified("work", "low", "new", "audio"),
                calls(
                    ("call_6", "probe_app", {"target": "microphone"}),
                ),
                calls(("call_7", "retry_app", {"target": "gpu_activation"})),
                reply("The microphone is silent."),
                receipts=[
                    [
                        receipt(
                            4,
                            "applied",
                            diagnosis={
                                "state": "completed",
                                "current_route": {
                                    "input_host_api": "MME",
                                    "input_device": "C:/Users/PRIVATE/x",
                                },
                                "candidates": [
                                    {
                                        "id": "a",
                                        "opened": True,
                                        "peak_level": 0.5,
                                        "observed_speech_probabilities": [0.1, 0.9],
                                    }
                                ],
                                "restoration": {"self": "restored"},
                            },
                        )
                    ],
                    None,
                ],
            ),
        ],
        "topics": [
            send(
                "Look at this error",
                calls(
                    ("call_1", "read_app", {"topic": "diagnostics", "after": 2}),
                    ("call_2", "read_app", {"topic": "gpu"}),
                    ("call_3", "read_app", {"topic": "models"}),
                    ("call_4", "read_app", {"topic": "auth"}),
                ),
                calls(
                    ("call_5", "read_app", {"topic": "peer_consent"}),
                    ("call_6", "read_app", {"topic": "gpu", "provider": None}),
                    ("call_7", "read_app", "nonsense"),
                    ("call_8", "read_app", {"topic": "general"}),
                ),
                calls(
                    ("call_9", "read_app", {"topic": "recognition"}),
                    ("call_10", "read_app", {"topic": "overview"}),
                ),
                reply("It was the key."),
                diagnostic_id="d" * 32,
            ),
            send(
                "Everything, please",
                classified("unclear", "high"),
                calls(
                    (
                        "call_11",
                        "manage_proposal",
                        {
                            "action": "settings",
                            "changes": {"languages.target": "ko", "stt.provider": None},
                        },
                    )
                ),
                calls(
                    (
                        "call_12",
                        "manage_proposal",
                        {"action": "settings", "changes": {"translation.model": "gpt_6_luna"}},
                    )
                ),
                calls(
                    (
                        "call_13",
                        "manage_proposal",
                        {"action": "settings", "changes": {"audio.input_device": "Nowhere"}},
                    )
                ),
                reply("I could not."),
                patch={"photo.status": {"status": "failed"}, "osc.status": {"status": "failed"}},
            ),
        ],
        "routes": [
            send("Hello", classified("social", "low"), reply("Hello! How are you?")),
            send(
                "Tell me about cats",
                classified("out_of_scope", "low"),
                reply("I only know the app."),
            ),
            send("Something", {"answers": [{"type": "refusal"}]}, reply("I cannot do that.")),
            send("Anything", {"answers": "none"}, reply("Fine.")),
            send("Odd", refused("connection_failed", False), reply("Fine again.")),
            send("api_key = abc"),
            send("   "),
            send(" STOP "),
            {"do": "reset", "answers": []},
            send("Hello again", classified("social", "low"), reply("Hello again!"), later=60),
            send("Still here", classified("social", "low"), reply("Welcome back."), later=1800),
        ],
        "failures": [
            send("One", refused("service_busy")),
            send("Two", classified("social", "low"), refused("edge_challenge", False)),
            send("Three", classified("work", "low"), refused("service_allowance_exhausted")),
            send("Four", classified("social", "low"), refused("stream_interrupted", False)),
            send(
                "Five",
                classified("work", "low", "new"),
                calls(*((f"call_{n}", "read_app", {"topic": "gpu"}) for n in range(5))),
            ),
            send(
                "Six",
                classified("work", "low", "new"),
                {"text": ["Half"], "response": {"status": "incomplete", "output": []}},
            ),
            send(
                "Seven",
                classified("work", "low", "new"),
                {"text": [], "response": {"status": "completed", "output": "none"}},
            ),
            send(
                "Eight",
                classified("work", "low", "new"),
                *(
                    calls(
                        *(
                            (f"call_{turn}_{n}", "read_app", {"topic": "peer_consent"})
                            for n in range(3)
                        )
                    )
                    for turn in range(3)
                ),
                calls(("call_last", "read_app", {"topic": "peer_consent"})),
                reply("That was all."),
            ),
        ],
        "reports": [
            send(
                "Nothing works",
                classified("work", "high", "new"),
                calls(
                    ("call_1", "manage_proposal", {"action": "report", "summary": "It is broken"})
                ),
                reply("Send a report."),
            ),
            {"do": "send_report", "uploaded": False, "answers": []},
            {"do": "send_report", "uploaded": True, "answers": []},
            {"do": "send_report", "uploaded": True, "answers": []},
            send(
                "Still broken",
                classified("work", "high", "new"),
                calls(("call_2", "manage_proposal", {"action": "report", "summary": "Again"})),
                reply("Send another."),
            ),
            {"do": "dismiss", "answers": []},
            send("No", classified("work", "low", "new"), reply("As you like.")),
        ],
    }


def merged(target: Any, patch: Any) -> Any:
    if not isinstance(target, dict) or not isinstance(patch, dict):
        return copy.deepcopy(patch)
    return {
        **target,
        **{name: merged(target.get(name), given) for name, given in patch.items()},
    }


def unpacked(value: Any) -> Any:
    from puripuly_heart.app.services.agent_chat.modules import setting_values

    if isinstance(value, dict):
        value = {
            name: unpacked(item)
            for name, item in value.items()
            if name not in ("observed_at", "observed_monotonic", "displayed")
        }
        error = value.get("error")
        if isinstance(error, dict) and str(error.get("code")).endswith("_outcome_unknown"):
            return {"status": "not_executed", "code": "app_refused"}
        context = value.get("context")
        if isinstance(context, dict) and "private_presence" in context:
            settings = context["settings"]
            if any(name.startswith("intent.") or name == "ui.locale" for name in settings):
                context["settings"] = setting_values(settings)
        return value
    if isinstance(value, list | tuple):
        return [unpacked(item) for item in value]
    if isinstance(value, str):
        start = NOTICE if value.startswith(NOTICE) else ""
        body = value.removeprefix(start)
        if body.startswith("{"):
            try:
                return {"text": start, "json": unpacked(json.loads(body))}
            except ValueError:
                pass
        return re.sub(r" diagnostics=\{.*\}$", "", value)
    return value


def numbered(value: Any) -> Any:
    text = json.dumps(unpacked(value), ensure_ascii=False, sort_keys=True)
    known: dict[str, str] = {}
    text = IDENTITY.sub(lambda found: known.setdefault(found[0], f"<{len(known) + 1}>"), text)
    return json.loads(text)


class Core:
    instance_id = "example"

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.receipts: list[Any] = []
        self.submitted: list[Any] = []
        self.operations: dict[str, Any] = {}

    async def query(self, name: str, _arguments: dict[str, Any]) -> dict[str, Any]:
        return copy.deepcopy(self.answers[name])

    def capabilities(self) -> dict[str, Any]:
        return {}

    async def subscribe(self, **_wanted: Any) -> Any:
        await asyncio.Event().wait()
        yield {}

    async def submit(
        self,
        name: str,
        values: dict[str, Any],
        *,
        request_id: str,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        self.submitted.append([name, copy.deepcopy(values), expected_revision])
        steps = self.receipts.pop(0)
        if steps is None:
            raise RuntimeError("refused")
        steps = [{**step, "request_id": request_id} for step in steps]
        self.operations[steps[0]["operation_id"]] = steps[-1]
        return copy.deepcopy(steps[0])

    async def operation(self, identity: str) -> dict[str, Any]:
        return copy.deepcopy(self.operations[identity])

    wait = operation


class Relay:
    def __init__(self) -> None:
        self.answers: list[Any] = []
        self.asked: list[Any] = []
        self.before: list[Any] = []
        self.uploaded = True

    async def prepare(self) -> None:
        return None

    def answer(self) -> dict[str, Any]:
        from puripuly_heart.app.ports.agent_chat import AgentServiceError, AgentTransportError

        answer = self.answers.pop(0)
        if "refused" in answer:
            kind = AgentServiceError if answer["service"] else AgentTransportError
            raise kind(answer["refused"])
        return copy.deepcopy(answer)

    async def classify(self, *, input: list[Any], turn_id: str) -> dict[str, Any]:
        self.asked.append({"classify": copy.deepcopy(input)})
        return self.answer()

    async def respond(
        self, *, turn_id: str, input: list[Any], effort: str, route: str, allow_tools: bool
    ) -> Any:
        given = copy.deepcopy(input)
        kept = 0
        while kept < min(len(given), len(self.before)) and given[kept] == self.before[kept]:
            kept += 1
        self.before = given
        self.asked.append(
            {
                "kept": kept,
                "input": given[kept:],
                "effort": effort,
                "route": route,
                "allow_tools": allow_tools,
            }
        )
        answer = self.answer()
        for text in answer["text"]:
            yield {"type": "text_delta", "text": text}
        yield {"type": "completed", "response": answer["response"]}

    async def upload_support(self, *, ticket: str, **_report: Any) -> dict[str, Any]:
        from puripuly_heart.app.ports.agent_chat import AgentTransportError

        if not self.uploaded:
            raise AgentTransportError("relay_unavailable")
        return {"ticket": ticket}

    async def close(self) -> None:
        return None


async def played(steps: list[dict[str, Any]], answers: dict[str, Any]) -> list[Any]:
    from puripuly_heart.app.agent_chat_presentation import change_blocks
    from puripuly_heart.app.message_catalog import known_message
    from puripuly_heart.app.services.agent_chat.context import AgentActivity
    from puripuly_heart.app.services.agent_chat.owner import AgentChatOwner
    from puripuly_heart.app.services.client_state.chat import ChatProjection
    from puripuly_heart.app.services.client_state.commands import Call, ClientCommands
    from puripuly_heart.app.services.client_state.store import StateStore
    from puripuly_heart.core.conversation_history import ConversationHistory

    change_blocks.__kwdefaults__["join"] = tuple
    now = 100.0
    core, relay, store = Core(copy.deepcopy(answers)), Relay(), StateStore()

    def localize(key: str, **_values: Any) -> str:
        if key == "agent_chat.report.sent":
            return f"«{key}» {{ticket}}"
        return f"«{key}»" if known_message(key) else key

    owner = AgentChatOwner(
        core,
        relay,
        localize=localize,
        support_log_snapshot=lambda: b"log",
        clock=lambda: now,
    )
    owner._activity = AgentActivity(lambda: now)
    chat = ChatProjection(store, owner, ConversationHistory(), watched=lambda: True)
    record_status = chat._record_status
    chat._record_status = lambda seen: None if owner._pending_notices else record_status(seen)
    verified = True
    held: dict[str, str] = {}

    async def verify(provider: str, _key: str) -> Any:
        return SimpleNamespace(
            provider=provider,
            status="verified" if verified else "failed",
            code=None if verified else "error.api_key_invalid",
            message=None,
            diagnostics=None,
        )

    async def saved(name: str, key: str) -> bool:
        held[name] = key
        return True

    commands = object.__new__(ClientCommands)
    commands._opened = {}
    commands._application = SimpleNamespace(
        verify_api_key=verify,
        persist_api_key_verification=lambda *_given: None,
        persist_provider_secret_change=saved,
    )
    commands._service = SimpleNamespace(
        chat=chat,
        store=store,
        navigate=lambda _section, _provider: True,
        verifications={},
        saved_secret=held.get,
        is_current_secret=lambda name, key: held.get(name) == key,
        credentials_changed=lambda: None,
    )
    commands._bind_chat()
    await owner.start()

    async def settle() -> None:
        for _ in range(400):
            await asyncio.sleep(0)

    def card(kind: str | None = None) -> str:
        found = [
            item["id"]
            for item in store.section("chat")["cards"]
            if kind in (None, item["kind"], item.get("action"))
        ]
        if kind == "key_console" and not found:
            found = [
                item["console_action"]
                for item in store.section("chat")["cards"]
                if item["kind"] == "key_entry"
            ]
        return found[0]

    moments: list[Any] = []

    def look() -> None:
        section = store.section("chat")
        moment = {"status": section["status"], "reply": section["reply"]}
        if moments[-1:] != [moment]:
            moments.append(copy.deepcopy(moment))

    store.observe(look)
    result = []
    messages: dict[str, Any] = {}
    for step in steps:
        now += step.get("later", 1)
        core.answers = merged(core.answers, step.get("patch", {}))
        core.receipts, core.submitted = copy.deepcopy(step.get("receipts", [])), []
        relay.answers, relay.asked = copy.deepcopy(step["answers"]), []
        relay.uploaded = step.get("uploaded", True)
        verified = step.get("verified", True)
        moments.clear()
        look()
        name, arguments = step["do"], {}
        if name == "send":
            arguments = {"text": step["text"]}
            if "diagnostic_id" in step:
                arguments["diagnostic_id"] = step["diagnostic_id"]
        elif name in ("confirm", "dismiss", "send_report"):
            kinds = {"confirm": "change", "send_report": "report"}
            arguments = {"card": step.get("card") or card(kinds.get(name))}
        elif name == "enter_key":
            arguments = {"card": card("key_entry"), "value": step["value"]}
        elif name == "open_setup":
            arguments = {"action": card(step["kind"])}
        outcome = None
        if name == "key_checked":
            owner.key_verification_completed(step["provider"], verified)
        else:
            call = Call("example", "session", arguments, None)
            task = asyncio.create_task(getattr(commands, f"_chat_{name}")(call))
            await settle()
            ended = await task
            outcome = {
                "status": ended.status,
                "code": ended.code,
                "message": ended.message.to_json() if ended.message else None,
                "result": ended.result,
            }
        await settle()
        if relay.answers or core.receipts:
            raise RuntimeError(f"{step['do']} left something unanswered")
        shown = store.items("chat_messages")
        result.append(
            {
                "asked": relay.asked,
                "submitted": core.submitted,
                "outcome": outcome,
                "moments": copy.deepcopy(moments),
                "state": copy.deepcopy(store.section("chat")),
                "messages": [item for key, item in shown.items() if messages.get(key) != item],
            }
        )
        messages = copy.deepcopy(shown)
    await owner.close()
    return numbered(result)


def sample(name: str, schema: dict[str, Any]) -> Any:
    if name == "changes":
        return {"overlay.target": "steamvr"}
    if "enum" in schema:
        return schema["enum"][0]
    return {"boolean": True, "integer": 3, "string": "given"}[schema["type"]]


async def taken(answers: dict[str, Any]) -> list[Any]:
    from puripuly_heart.app.services.agent_chat.execution import app_actions
    from puripuly_heart.app.services.agent_chat.owner import AgentChatOwner
    from puripuly_heart.app.services.agent_chat.tools import AgentTools

    source = (ROOT / "services/agent-relay/src/app-tools.ts").read_text(encoding="utf-8")
    offered = json.loads(source.partition("=")[2].strip().removesuffix(";"))
    fields = {tool["name"]: tool["parameters"]["properties"] for tool in offered}
    owner = object.__new__(AgentChatOwner)
    rows = []
    for action in app_actions():
        own = action.schema(answers["settings.choices"])["properties"]
        given = {name: sample(name, schema) for name, schema in own.items()}
        more = {
            name: sample(name, schema)
            for name, schema in fields[action.tool].items()
            if name not in given
        }
        tries = [given, *({**given, name: extra} for name, extra in more.items())]
        for arguments in [*tries, {**given, **more}] if len(more) > 1 else tries:
            answer = owner._prepare_call({"name": action.tool}, arguments)
            if isinstance(answer, tuple) and action.settings:
                tools = AgentTools(
                    Core(answers),
                    changed=lambda: None,
                    record_action=lambda _action: None,
                    emit_event=lambda _event: True,
                )
                answer = await tools.propose_settings(action, arguments, lambda: None)
            elif isinstance(answer, tuple):
                bound = action.binding
                answer = {"takes": {k: v for k, v in answer[1].items() if k not in bound}}
            rows.append({"tool": action.tool, "arguments": arguments, "answer": answer})
    return rows


async def exported() -> dict[str, Any]:
    answers = await world()
    return {
        "world": answers,
        "calls": {"calls": await taken(answers)},
        "conversations": {
            name: [
                {"step": step, "expected": expected}
                for step, expected in zip(steps, await played(steps, answers), strict=True)
            ]
            for name, steps in scripts().items()
        },
    }


def text_of(value: dict[str, Any]) -> str:
    def line(item: Any) -> str:
        return json.dumps(item, ensure_ascii=False, separators=(",", ":"))

    parts = []
    for name, item in value.items():
        rows = [f"  {line(row)}" for row in item] if isinstance(item, list) else None
        shown = "[\n" + ",\n".join(rows) + "\n ]" if rows else line(item)
        parts.append(f" {line(name)}: {shown}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="puri-", ignore_cleanup_errors=True) as name:
        os.environ.update(isolated_environment(Path(name) / "profile"))
        files = asyncio.run(exported())
    VALUES.mkdir(parents=True, exist_ok=True)
    same = True
    for name, value in files.items():
        path = VALUES / f"{name}.json"
        text = text_of(value)
        if options.check:
            unchanged = path.is_file() and path.read_text(encoding="utf-8") == text
            same = same and unchanged
            print("same    " if unchanged else "differs ", name)
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
            print("wrote   ", name)
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
