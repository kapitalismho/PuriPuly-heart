"""Write what the Python core sends to translation services and makes of their answers.

python scripts/protocol/export_translation.py
"""

from __future__ import annotations

import asyncio
import json
import random
import ssl
import tempfile
from collections.abc import Callable, Coroutine
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import httpx
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedError, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response

from puripuly_heart.app.adapters.provider_verifier import ProviderVerifierAdapter
from puripuly_heart.app.ports.provider_verifier import ProviderVerificationRequest
from puripuly_heart.app.services.api_key_verification import (
    ProviderCredentialVerificationOutcome,
    verification_failure_message,
)
from puripuly_heart.app.services.translation_probe import run_translation_probe
from puripuly_heart.app.wiring.wiring_llm_factory import (
    LlmFactoryManagedIdentity,
    LlmFactoryResolvedExtras,
    create_llm_provider,
)
from puripuly_heart.config.alibaba_connection import normalize_api_host
from puripuly_heart.config.prompts import UNSPECIFIED_SOURCE_TEXT_REF, resolve_system_prompt
from puripuly_heart.config.runtime_resolution import (
    DirectProviderRuntimeIntent,
    RuntimeResolutionInput,
    TranslationRuntimeIntent,
    normalize_openrouter_runtime_intent,
)
from puripuly_heart.core import network_clients
from puripuly_heart.core.chatgpt.oauth import ChatGptAuthError, ChatGptReauthRequired
from puripuly_heart.core.chatgpt.session import _session_diagnostics
from puripuly_heart.core.error_messages import provider_failure_report
from puripuly_heart.core.external_network import NetworkConfigurationError
from puripuly_heart.core.http_extensions import HttpExtensionRegistry
from puripuly_heart.core.http_extensions.keys import http_extension_secret_key
from puripuly_heart.core.http_extensions.schema import parse_http_extension
from puripuly_heart.core.language import get_llm_language_name
from puripuly_heart.core.llm.fallback_racing import LLMProviderRaceError
from puripuly_heart.core.openrouter.managed_openrouter_release import (
    ManagedOpenRouterReleaseBehavior,
    ManagedOpenRouterReleaseResult,
)
from puripuly_heart.core.orchestrator.channel_runtime import (
    ContextEntry,
    _ContextRevision,
    _ContextTranslation,
)
from puripuly_heart.core.orchestrator.context import ContextResolver
from puripuly_heart.core.orchestrator.translation_request import render_translation_system_prompt
from puripuly_heart.core.storage.secrets import InMemorySecretStore
from puripuly_heart.core.translation_backend import TranslationBackend, TranslationBackendRequest
from puripuly_heart.domain.models import Translation
from puripuly_heart.providers.extensions.http_extension_backend import (
    HttpExtensionTranslationBackend,
)
from puripuly_heart.providers.llm.local_openai import (
    HttpxLocalOpenAIClient,
    normalize_local_llm_base_url,
    validate_local_llm_configuration,
)
from puripuly_heart.providers.llm.openrouter import OpenRouterResponseError

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "protocol/values/translation"
KEY = "test-key"
MANAGED_USER = "installation-user"
INSTALLATION = "installation"
UNCOUNTED_HEADERS = {"accept-encoding", "connection", "content-length", "host", "user-agent"}
SERVICES = {
    "index": ("index_translate_35b", "public_api"),
    "index_small": ("index_translate_9b", "public_api"),
    "gemma_managed": ("gemma4_26b_31b", "managed"),
    "gemma": ("gemma4_26b_31b", "openrouter"),
    "gemma_korea": ("gemma4_26b_31b", "openrouter_korea"),
    "deepseek_managed": ("deepseek_v4_flash_41", "managed"),
    "deepseek_managed_china": ("deepseek_v4_flash_41", "managed_china"),
    "deepseek_openrouter": ("deepseek_v4_flash_41", "openrouter"),
    "deepseek": ("deepseek_v4_flash_41", "official_byok"),
    "luna_openrouter": ("gpt_6_luna", "openrouter"),
    "luna": ("gpt_6_luna", "official_byok"),
    "qwen": ("qwen38_flash", "official_byok"),
    "compatible": ("local_llm", "ollama"),
    "compatible_with_key": ("local_llm", "ollama"),
}
COMPATIBLE_BODY = {
    "reasoning_effort": "none",
    "temperature": 0.6,
    "top_k": 40,
    "min_p": 1e-05,
    "options": {"num_ctx": 4096, "stop": ["\n", "끝"], "draft": None, "scale": 1e16},
}


class VirtualLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        super().__init__()
        self._virtual_seconds = 0.0
        real_select = self._selector.select

        def select(timeout: float | None = None) -> list[Any]:
            if timeout is None:
                raise RuntimeError("nothing can happen any more")
            events = real_select(0)
            if not events and timeout > 0:
                self._virtual_seconds += timeout
            return events

        self._selector.select = select  # type: ignore[method-assign]

    def time(self) -> float:
        return self._virtual_seconds

    def run_in_executor(self, executor: Any, func: Any, *args: Any) -> asyncio.Future[Any]:
        future = self.create_future()
        future.set_result(func(*args))
        return future


def run[T](work: Coroutine[Any, Any, T]) -> T:
    with asyncio.Runner(loop_factory=VirtualLoop) as runner:
        return runner.run(work)


@dataclass
class Release:
    async def ensure_key_for_llm_start(self) -> ManagedOpenRouterReleaseResult:
        return ManagedOpenRouterReleaseResult(
            behavior=ManagedOpenRouterReleaseBehavior.READY,
            api_key=KEY,
            local_key_available=True,
        )


def secrets(service: str) -> InMemorySecretStore:
    store = InMemorySecretStore()
    names = [
        "openrouter_api_key",
        "deepseek_api_key",
        "openai_api_key",
        "alibaba_api_key_beijing",
    ]
    names += {
        "compatible_with_key": ["local_llm_api_key"],
        "gemma_managed": ["openrouter_managed_api_key"],
        "deepseek_managed": ["openrouter_managed_api_key"],
        "deepseek_managed_china": ["openrouter_managed_qq_api_key"],
    }.get(service, [])
    for name in names:
        store.set(name, KEY)
    store.set("openrouter_managed_user_id", MANAGED_USER)
    store.set("openrouter_managed_user_installation_id", INSTALLATION)
    return store


def build(service: str) -> Any:
    model, connection = SERVICES[service]
    direct = DirectProviderRuntimeIntent()
    if service == "compatible_with_key":
        direct = replace(
            direct,
            local_llm_base_url="http://192.168.0.2:8000/v1/",
            local_llm_model="사용자 모델",
            local_llm_extra_body=COMPATIBLE_BODY,
        )
    return create_llm_provider(
        RuntimeResolutionInput(
            translation=TranslationRuntimeIntent(model=model, connection=connection),
            openrouter=normalize_openrouter_runtime_intent(
                model=None,
                selected_source=None,
                managed_credential_kind="qq" if connection == "managed_china" else "standard",
            ),
            direct=direct,
        ),
        secrets=secrets(service),
        extras=LlmFactoryResolvedExtras(
            managed_identity=LlmFactoryManagedIdentity(installation_id=INSTALLATION)
        ),
        managed_release_service=Release(),
    )


class Server:
    def __init__(self, answers: list[Callable[[], httpx.Response]]) -> None:
        self.answers = answers
        self.requests: list[dict[str, Any]] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(
            {
                "method": request.method,
                "url": str(request.url),
                "headers": sorted(
                    [name.lower(), value]
                    for name, value in request.headers.multi_items()
                    if name.lower() not in UNCOUNTED_HEADERS
                ),
                "body": request.content.decode("utf-8"),
            }
        )
        answer = self.answers[min(len(self.requests), len(self.answers)) - 1]
        await asyncio.sleep(0.01)
        return answer()

    def installed(self) -> Any:
        def options(kwargs: dict[str, Any], **_rest: Any) -> dict[str, Any]:
            return kwargs | {"transport": httpx.MockTransport(self), "trust_env": False}

        def local(provider: HttpxLocalOpenAIClient) -> httpx.AsyncClient:
            return httpx.AsyncClient(
                timeout=provider.timeout, transport=httpx.MockTransport(self), trust_env=False
            )

        return (
            patch.object(network_clients, "_client_options", options),
            patch.object(HttpxLocalOpenAIClient, "_build_http_client", local),
        )


def entry(item: dict[str, Any], index: int) -> ContextEntry:
    translations = item["translations"]
    revision = _ContextRevision(
        version=(index, 0),
        origin=item["origin"],
        target_versions={translation["language"]: 1 for translation in translations},
    )
    return ContextEntry(
        text=item["text"],
        source_language=item["language"],
        target_language="",
        timestamp=0.0,
        channel=item["channel"],
        origin=item["origin"],
        _translations=tuple(
            _ContextTranslation(translation["language"], translation["text"], 1)
            for translation in translations
        ),
        _authority=revision,
    )


def context_text(request: dict[str, Any]) -> str:
    entries = tuple(entry(item, index) for index, item in enumerate(request["context"]))
    context = ContextResolver.render(entries, request["target"], shared_speakers=True)
    if not request["neighbours"]:
        return context
    parts = "\n".join(
        f"{index} / language={part['language'] or 'unknown'}: "
        f"{json.dumps(part['text'], ensure_ascii=False)}"
        for index, part in enumerate(request["neighbours"])
    )
    return (
        f"{context}\n\n[Current peer turn; target segment={request['segment']}]\n{parts}"
    ).lstrip()


def system_prompt(request: dict[str, Any], model: str | None) -> str:
    unspecified = request["source"] == "auto"
    return render_translation_system_prompt(
        resolve_system_prompt(request["prompt"], model=model),
        source_language=request["source"],
        target_language=request["target"],
        source_name=UNSPECIFIED_SOURCE_TEXT_REF if unspecified else None,
        input_channel=request["channel"],
        source_specified=not unspecified,
        peer_request_kind=request["kind"],
        has_peer_turn_reference=bool(request["neighbours"]),
    )


def prompt_model(service: str) -> str | None:
    return {"luna": "gpt-6-luna", "luna_openrouter": "openai/gpt-6-luna"}.get(service)


def arguments(service: str, request: dict[str, Any]) -> dict[str, Any]:
    return {
        "utterance_id": UUID(int=1),
        "text": request["text"],
        "system_prompt": system_prompt(request, prompt_model(service)),
        "source_language": request["source"],
        "target_language": request["target"],
        "context": context_text(request),
        "scene_participant_count": request["participants"],
    }


def request(text: str, source: str, target: str, **rest: Any) -> dict[str, Any]:
    return {
        "channel": "self",
        "text": text,
        "source": source,
        "target": target,
        "context": [],
        "prompt": None,
        "participants": None,
        "kind": "final",
        "neighbours": [],
        "segment": 0,
    } | rest


def line(
    channel: str, origin: str, language: str, text: str, translations: dict[str, str] | None = None
) -> dict[str, Any]:
    return {
        "channel": channel,
        "origin": origin,
        "language": language,
        "text": text,
        "translations": [
            {"language": language, "text": text} for language, text in (translations or {}).items()
        ],
    }


OWN_PROMPT = (
    "Translate ${sourceName} into ${targetName}. ${sourceTextRef}, ${inputChannel}.\n\n\n\n"
    "${translationExamplesSection}${targetLanguageRulesSection}End."
)
KINDS_PROMPT = (
    "Translate.${completeSourceOnly} All of it.${endCompleteSourceOnly}"
    "${peerProvisionalSection}${peerContinuationSection}"
)
CODES_PROMPT = 'From {source_language} to {target_language}: {{"keep": "braces"}}'
SPECIAL = (
    ' "quoted" \\ back\\slash\ttab\nnew line </input><context> & \u2028\u2029\x7f\x85 '
    "é 🎀 👩‍👩‍👧 مرحبا \x1b "
)
CONTEXT = [
    line(
        "self",
        "self",
        "ko",
        "여우 아바타 귀엽다",
        {"en": "The fox avatar is cute", "ja": "狐かわいい"},
    ),
    line("peer", "peer 2", "en", "Thanks! I made it myself.", {"ko": "고마워! 직접 만들었어."}),
    line("peer", "peer", "en", "Nice."),
    line("peer", "peer two", "en", "Hm?"),
    line("self", "peer 3", "ko", "아니"),
]
REQUESTS = {
    "plain": request("안녕하세요, 오늘 어디 갈까요?", "ko", "en"),
    "context": request(
        "Did you paint it too?",
        "en",
        "ko",
        channel="peer",
        context=CONTEXT,
        prompt=OWN_PROMPT,
        participants=3,
    ),
    "other languages": request("これを見て！", "ja", "zh-CN", prompt=OWN_PROMPT, participants=0),
    "unknown source": request("これを見て！", "auto", "zh-TW", prompt=CODES_PROMPT),
    "special characters": request(
        SPECIAL,
        "en",
        "ja",
        context=[line("self", "self", "en", SPECIAL, {"ja": SPECIAL})],
        prompt='Say "it" \\ <plainly> & ' + SPECIAL,
    ),
    "preview": request(
        "So I was thinking", "en", "ko", channel="peer", prompt=KINDS_PROMPT, kind="preview"
    ),
    "repair": request(
        "So I was thinking we", "en", "ko", channel="peer", prompt=KINDS_PROMPT, kind="repair"
    ),
    "continuation": request(
        "we could go there.",
        "en",
        "ko",
        channel="peer",
        context=CONTEXT[:2],
        prompt=KINDS_PROMPT,
        kind="continuation",
    ),
    "part of a turn": request(
        "네.",
        "ko",
        "ja",
        channel="peer",
        context=CONTEXT[1:2],
        prompt=KINDS_PROMPT,
        neighbours=[
            {"text": 'Did you say "yes"?\n', "language": "en"},
            {"text": "네.", "language": "ko"},
            {"text": "\u2028\\ ok", "language": ""},
        ],
        segment=1,
    ),
    "part without context": request(
        "Yes.",
        "auto",
        "ja",
        channel="peer",
        prompt=KINDS_PROMPT,
        neighbours=[{"text": "Yes.", "language": ""}, {"text": "네.", "language": "ko"}],
    ),
    "long": request(
        "이 문장은 아주 길게 이어집니다. " * 40,
        "ko",
        "en",
        context=[line("peer", f"peer {index}", "ko", "그래서? " * 15) for index in range(10)],
        prompt="Translate.",
    ),
}


def answered(text: str = "ok") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
            ]
        },
    )


async def observe(service: str, arguments: dict[str, Any], server: Server) -> dict[str, Any]:
    client, local = server.installed()
    with client, local:
        provider = build(service)
        try:
            translation = await provider.translate(**arguments)
        except Exception as error:
            return failed(error)
        finally:
            await provider.close()
    return {"text": translation.text}


def failed(error: BaseException) -> dict[str, Any]:
    report = provider_failure_report(error, provider="llm", operation="translate")
    diagnostics = report.diagnostics
    return {
        "message": {"id": report.message.key, "values": dict(report.message.params)},
        "code": diagnostics.code,
        "category": diagnostics.category,
        "status": diagnostics.status_code,
        "retry_after_ms": diagnostics.retry_after_ms,
        "causes": (
            [
                {
                    "code": cause.code,
                    "category": cause.category,
                    "status": cause.status_code,
                    "retry_after_ms": cause.retry_after_ms,
                }
                for cause in diagnostics.causes
            ]
            if isinstance(error, LLMProviderRaceError)
            else []
        ),
    }


class ProbeRecorder(TranslationBackend):
    def __init__(self) -> None:
        self.request: TranslationBackendRequest | None = None

    @property
    def preview_available(self) -> bool:
        return False

    async def translate(self, request: TranslationBackendRequest) -> Translation:
        self.request = request
        raise RuntimeError

    async def close(self) -> None:
        pass


def probe(source: str, target: str) -> TranslationBackendRequest | None:
    recorder = ProbeRecorder()
    runtime = SimpleNamespace(
        generation=1,
        retain_current_provider=lambda: nullcontext((recorder, 1)),
        is_current_provider_generation=lambda **_: True,
    )
    run(run_translation_probe(lambda: runtime, source_language=source, target_languages=(target,)))
    return recorder.request


async def check() -> dict[str, Any]:
    server = Server([lambda: httpx.Response(503)])
    client, local = server.installed()
    with client, local:
        provider = build("index")
        await provider.inner.set_connection_mode("active")
        await asyncio.sleep(1)
        await provider.close()
    [request] = server.requests
    return request


def requests() -> dict[str, Any]:
    sent = []
    for service, (name, value) in product(SERVICES, REQUESTS.items()):
        server = Server([lambda: httpx.Response(503)])
        run(observe(service, arguments(service, value), server))
        sent.append(
            {
                "service": service,
                "case": name,
                "sent": sorted(server.requests, key=lambda item: item["body"]),
            }
        )
    probes = []
    for source, target in [("ko", "en"), ("ja-JP", "zh-CN"), ("en", "xx"), ("xx", "ko")]:
        probed = probe(source, target)
        probes.append(
            {
                "source": source,
                "target": target,
                "text": probed and probed.text,
                "prompt": probed and probed.system_prompt,
            }
        )
    return {"requests": REQUESTS, "sent": sent, "probes": probes, "check": run(check())}


TEMPLATES = {
    "default": None,
    "blank": " \n ",
    "own": OWN_PROMPT,
    "conditions": (
        "${targetLanguageRules}rules: ${targetLanguageRules}\n${ENDtargetLanguageRules}"
        "${unknown}kept ${targetName}${endunknown}|${translationExamples}x${endtranslationExamples}|"
        "${completeSourceOnly}complete${endCompleteSourceOnly}|${endCompleteSourceOnly}|"
        "${peerProvisionalSection}no${endpeerProvisionalSection}|${sourceLanguageSetting}|"
        "${not closed|${inputChannel}|$ {sourceName} ${}"
    ),
}


def prompts() -> list[dict[str, Any]]:
    cases = []
    pairs = [
        ("ko", "en"),
        ("en", "ja"),
        ("fr", "en"),
        ("zh-TW", "ko"),
        ("ja-JP", "zh-TW"),
        ("auto", "en"),
        ("en", "xx-YY"),
    ]
    for (template, prompt), (source, target), channel in product(
        TEMPLATES.items(), pairs, ("self", "peer")
    ):
        if template in ("default", "blank") and channel == "peer" and target != "en":
            continue
        value = request("", source, target, channel=channel, prompt=prompt)
        cases.append(value | {"luna": False, "rendered": system_prompt(value, None)})
    value = request("", "ko", "en")
    cases.append(value | {"luna": True, "rendered": system_prompt(value, "gpt-6-luna")})
    parts = [{"text": "네.", "language": "ko"}]
    for model, prompt in ((None, None), ("gpt-6-luna", None), (None, KINDS_PROMPT)):
        for kind, channel, neighbours in (
            ("preview", "peer", []),
            ("repair", "peer", []),
            ("continuation", "peer", []),
            ("continuation", "peer", parts),
            ("final", "peer", parts),
            ("preview", "self", parts),
        ):
            value = request(
                "", "ko", "en", channel=channel, prompt=prompt, kind=kind, neighbours=neighbours
            )
            cases.append(
                value | {"luna": model is not None, "rendered": system_prompt(value, model)}
            )
    keys = ("prompt", "luna", "channel", "kind", "source", "target", "rendered")
    return [
        {key: case[key] for key in keys} | {"neighbours": bool(case["neighbours"])}
        for case in cases
    ]


def chat(message: object, finish: object = "stop", **rest: Any) -> dict[str, Any]:
    return {"choices": [{"message": message, "finish_reason": finish}]} | rest


def assistant(content: object, **rest: Any) -> dict[str, Any]:
    return {"role": "assistant", "content": content} | rest


BODIES: list[object] = [
    chat(assistant("  Hello.\n")),
    chat(assistant("\x1f\u3000Hello\x1c")),
    chat(assistant("Hello"), "length"),
    chat(assistant("Hello"), None),
    chat(assistant(" ")),
    chat(assistant(None)),
    chat(assistant(5)),
    chat(assistant([{"type": "text", "text": " a "}, {"type": "text", "text": "b"}])),
    chat(assistant([{"type": "image"}, {"type": "text", "text": "b"}, "c"])),
    chat(assistant([])),
    chat(assistant("Hello", tool_calls=[{"id": 1}])),
    chat(assistant("Hello", tool_calls=[], refusal=None)),
    chat(assistant("Hello", refusal="no")),
    chat({"role": "user", "content": "Hello"}),
    chat(assistant("<think>x</think>Hello")),
    chat(assistant("<Analysis >Hello")),
    chat(assistant("<|channel|>Hello")),
    chat(assistant("I <thinker> Hello")),
    chat("Hello"),
    {"choices": []},
    {"choices": {}},
    {"choices": ["Hello"]},
    {"choices": chat(assistant("a"))["choices"] + chat(assistant("b"), "length")["choices"]},
    {},
    [],
    "Hello",
    None,
]
RAW_BODIES = ["", "not json", "\ufeff" + json.dumps(chat(assistant("Hello"))), '{"choices": [']
STATUSES = [201, 204, 302, 400, 401, 402, 403, 404, 408, 409, 413, 422, 425, 429, 500, 501, 502]
STATUSES += [503, 504, 529]
RESPONDING = [
    "index",
    "index_small",
    "gemma",
    "luna_openrouter",
    "luna",
    "deepseek",
    "qwen",
    "compatible",
]


def payment(**metadata: object) -> tuple[int, dict[str, str], str]:
    return 402, {}, json.dumps({"error": {"message": "secret", "metadata": metadata}})


def openai_error(status: int, **error: object) -> tuple[int, dict[str, str], str]:
    return status, {}, json.dumps({"error": {"message": "secret"} | error})


Canned = tuple[int, dict[str, str], str]
SEQUENCES: dict[str, list[list[Canned]]] = {
    "luna_openrouter": [
        [payment(limit_source="openrouter_credits")],
        [payment(limit_source="openrouter_key_limit")],
        [payment(limit_source="openrouter_in_flight_budget")],
        [payment(reason="in_flight_budget_exhausted")],
        [payment(limit_source="openrouter_credits", reason="in_flight_budget_exhausted")],
        [payment(limit_source="openrouter_credits", reason="weight_exceeds_budget")],
        [payment(limit_source="other")],
        [payment(limit_source=None, reason=None)],
        [payment(limit_source=5)],
        [payment(limit_source="openrouter_credits"), payment(limit_source="openrouter_key_limit")],
        [
            payment(limit_source="openrouter_in_flight_budget"),
            payment(reason="in_flight_budget_exhausted"),
        ],
        [payment(limit_source="openrouter_credits"), (503, {}, "")],
        [(429, {"retry-after": "7"}, "")],
        [(429, {"retry-after": " 86400 "}, "")],
        [(429, {"retry-after": "86401"}, "")],
        [(429, {"retry-after": "-1"}, "")],
        [(429, {"retry-after": "soon"}, "")],
        [(429, {"retry-after": "7"}, ""), (429, {"retry-after": "8"}, "")],
        [(401, {}, ""), (500, {}, ""), (200, {}, "{}")],
    ],
    "luna": [
        [openai_error(429, code="insufficient_quota", type="insufficient_quota")],
        [openai_error(429, code="rate_limit_exceeded")],
        [openai_error(400, code="billing_hard_limit_reached")],
        [openai_error(400, code="model_not_found", param="model")],
        [openai_error(400, code="secret", type=["x"], param="messages")],
        [openai_error(503, code="insufficient_quota")],
        [openai_error(418)],
    ],
}


def respond(canned: Canned) -> Callable[[], httpx.Response]:
    status, headers, body = canned
    return lambda: httpx.Response(status, headers=headers, content=body.encode())


def with_cause(error: BaseException, cause: BaseException) -> BaseException:
    error.__cause__ = cause
    return error


def transport_errors() -> dict[str, BaseException]:
    return {
        "timeout": httpx.ReadTimeout("x"),
        "network": httpx.ConnectError("x"),
        "tls": with_cause(httpx.ConnectError("x"), ssl.SSLCertVerificationError("x")),
        "proxy": httpx.ProxyError("x"),
        "invalid_proxy_configuration": NetworkConfigurationError("invalid_proxy_configuration"),
    }


def broken(name: str) -> Callable[[], httpx.Response]:
    def answer() -> httpx.Response:
        raise transport_errors()[name]

    return answer


def responses() -> dict[str, Any]:
    canned: list[tuple[str, list[Canned]]] = []
    bodies = [json.dumps(body, ensure_ascii=False) for body in BODIES] + RAW_BODIES
    for service in RESPONDING:
        canned += [(service, [(200, {}, body)]) for body in bodies]
        canned += [(service, [(status, {}, "")]) for status in STATUSES]
        canned += [(service, sequence) for sequence in SEQUENCES.get(service, [])]
    results = []
    value = arguments("compatible", REQUESTS["plain"])
    for service, sequence in canned:
        server = Server([respond(answer) for answer in sequence])
        result = run(observe(service, value, server))
        results.append(
            {
                "service": service,
                "answers": [
                    {"status": status, "headers": headers, "body": body}
                    for status, headers, body in sequence
                ],
                "requests": len(server.requests),
                "result": result,
            }
        )
    broken_connections = []
    for service, name in product(RESPONDING, transport_errors()):
        server = Server([broken(name)])
        result = run(observe(service, value, server))
        broken_connections.append(
            {
                "service": service,
                "error": name,
                "requests": len(server.requests),
                "result": result,
            }
        )
    return {"answers": results, "errors": broken_connections}


@dataclass(slots=True)
class Runner:
    race: Race
    route: int
    index: int

    model: str = "model"
    selected_source: str = "source"

    async def translate(self, *, utterance_id: UUID, **_rest: object) -> Translation:
        call = self.race.calls.get(utterance_id, self.race.check)
        if call.number >= FIRST_CHECK:
            name = "check"
        else:
            name = "trial" if self.route != call.route else f"step {self.index}"
        delay, result = call.script[name]
        self.race.note(call, "start", name)
        try:
            await asyncio.sleep(delay / 1000)
        except asyncio.CancelledError:
            self.race.note(call, "stop", name)
            raise
        self.race.note(call, "end", name)
        if result == "answer":
            return Translation(utterance_id=utterance_id, text=name)
        raise OpenRouterResponseError(503 if result == "retryable" else 401)

    async def close(self) -> None:
        pass


@dataclass
class Call:
    number: int
    begins: int
    script: dict[str, tuple[int, str]]
    cancelled: int | None
    route: int = 0


FIRST_CHECK = 100


@dataclass
class Race:
    racer: Any
    check: Call = field(default_factory=lambda: Call(FIRST_CHECK, 0, {}, None))
    calls: dict[UUID, Call] = field(default_factory=dict)
    seen: list[dict[str, Any]] = field(default_factory=list)

    def now(self) -> int:
        return round(asyncio.get_running_loop().time() * 1000)

    def note(self, call: Call, kind: str, who: str | None = None) -> None:
        self.seen.append({"at": self.now(), "call": call.number, "kind": kind, "who": who})

    def active(self) -> int:
        state = self.racer._route_state
        return state.active_index if state is not None else 0

    def starts_on(self) -> int:
        plan = self.racer.route_plan
        if plan is not None and plan.verify_first and self.active() == 0:
            verified = self.racer._primary_verified(self.racer._route_state, self.racer.clock())
            return 0 if verified else 1
        return self.active()

    async def become_active(self, check: Call) -> None:
        await asyncio.sleep(check.begins / 1000)
        self.check = check
        await self.racer.set_connection_mode("active")

    async def call(self, call: Call) -> None:
        await asyncio.sleep(call.begins / 1000)
        identifier = uuid4()
        self.calls[identifier] = call
        call.route = self.starts_on()
        work = asyncio.ensure_future(
            self.racer.translate(
                utterance_id=identifier,
                text="",
                system_prompt="",
                source_language="ko",
                target_language="en",
            )
        )
        if call.cancelled is not None:
            asyncio.get_running_loop().call_later(call.cancelled / 1000, work.cancel)
        try:
            translation = await work
        except asyncio.CancelledError:
            self.note(call, "cancelled")
        except LLMProviderRaceError:
            self.note(call, "lost")
        else:
            self.note(call, "won", translation.text)


def fake_routes(racer: Any, race: Race) -> dict[str, Any]:
    if racer.route_plan is None:
        attempts = tuple(
            replace(attempt, provider=Runner(race, 0, index))
            for index, attempt in enumerate(racer.attempts)
        )
        return {"primary": attempts[0].provider, "attempts": attempts}
    states = tuple(
        replace(
            state,
            attempts=tuple(
                replace(attempt, provider=Runner(race, route, index))
                for index, attempt in enumerate(state.attempts)
            ),
        )
        for route, state in enumerate(racer.route_plan.states)
    )
    return {"route_plan": replace(racer.route_plan, states=states)}


RUNNERS = ["trial", "step 0", "step 1", "step 2", "step 3"]


def script(dice: random.Random) -> dict[str, tuple[int, str]]:
    likely = dice.choice(
        [["answer"], ["retryable"], ["retryable", "refused"], ["answer", "retryable", "refused"]]
    )
    longest = dice.choice([900, 2_500, 7_000])
    return {name: (dice.randint(5, longest), dice.choice(likely)) for name in RUNNERS}


def scenario(dice: random.Random) -> list[Call]:
    calls = []
    begins = 0
    for number in range(dice.randint(2, 6)):
        begins += dice.choice(
            [
                dice.randint(20, 3_000),
                dice.randint(9_000, 90_000),
                dice.randint(3_500_000, 3_800_000),
            ]
        )
        cancelled = dice.randint(5, 6_000) if dice.random() < 0.2 else None
        calls.append(Call(number, begins, script(dice), cancelled))
    return calls


def index_scenario(dice: random.Random) -> tuple[list[Call], list[Call]]:
    calls: list[Call] = []
    checks: list[Call] = []
    now = 0
    for _ in range(dice.randint(3, 8)):
        now += dice.choice(
            [
                dice.randint(20, 1_500),
                dice.randint(20, 3_000),
                dice.randint(9_000, 90_000),
                dice.randint(590_000, 640_000),
            ]
        )
        if dice.random() < 0.3 and (not checks or now - checks[-1].begins > 2_100):
            result = dice.choice(["answer", "answer", "retryable"])
            answers = {"check": (dice.randint(5, 2_600), result)}
            checks.append(Call(FIRST_CHECK + len(checks), now, answers, None))
        else:
            cancelled = dice.randint(5, 3_000) if dice.random() < 0.2 else None
            calls.append(Call(len(calls), now, script(dice), cancelled))
    return calls, checks


def tied(race: Race, calls: list[Call], checks: list[Call]) -> bool:
    ends: list[int] = []
    timers: set[int] = set()
    plan = race.racer.route_plan
    delays = [0, 1_300, 4_000, 4_400]
    if plan is not None and plan.verify_first:
        delays += [plan.prefer_window_ms, plan.probe_window_ms]
    for call in calls + checks:
        timers |= {call.begins + delay for delay in delays}
        if call.cancelled is not None:
            ends.append(call.begins + call.cancelled)
    known = {call.number: call for call in calls + checks}
    for seen in race.seen:
        call = known[seen["call"]]
        if seen["kind"] == "start":
            ends.append(seen["at"] + call.script[seen["who"]][0])
            timers.add(seen["at"] + 1_300)
        if seen["kind"] == "won":
            timers.add(seen["at"] + 50)
    return len(set(ends)) != len(ends) or bool(timers & set(ends))


async def play(service: str, calls: list[Call], checks: list[Call]) -> tuple[Race, dict[str, Any]]:
    real = build(service).inner
    race = Race(None)
    race.racer = type(real)(
        **fake_routes(real, race),
        loser_grace_ms=real.loser_grace_ms,
        clock=asyncio.get_running_loop().time,
    )
    await asyncio.gather(
        *(race.call(call) for call in calls), *(race.become_active(check) for check in checks)
    )
    await asyncio.sleep(10)
    state = race.racer._route_state
    due = state.next_probe_at if state is not None else None
    return race, {"route": race.active(), "trial_due": due and round(due * 1000)}


def races() -> list[dict[str, Any]]:
    dice = random.Random(718)
    index_dice = random.Random(721)
    played = []
    amounts = {
        "index_small": 30,
        "luna": 30,
        "luna_openrouter": 50,
        "gemma": 90,
        "deepseek_managed": 120,
        "index": 200,
    }
    for service, amount in amounts.items():
        kept = 0
        while kept < amount:
            calls, checks = (
                index_scenario(index_dice) if service == "index" else (scenario(dice), [])
            )
            race, end = run(play(service, calls, checks))
            if tied(race, calls, checks):
                continue
            kept += 1
            seen = sorted(
                (item for item in race.seen if item["kind"] != "end"),
                key=lambda item: (item["at"], item["call"], item["kind"], item["who"] or ""),
            )
            played.append(
                {
                    "service": service,
                    "calls": [
                        {
                            "begins": call.begins,
                            "script": {
                                name: list(result)
                                for name, result in call.script.items()
                                if any(
                                    item["call"] == call.number and item["who"] == name
                                    for item in race.seen
                                )
                            },
                            "cancelled": call.cancelled,
                        }
                        for call in calls
                    ],
                    "checks": [[check.begins, *check.script["check"]] for check in checks],
                    "seen": [
                        [item["at"], item["call"], item["kind"], item["who"]] for item in seen
                    ],
                    "end": end,
                }
            )
    return played


EXTENSION = {
    "schema_version": 1,
    "id": "sample.one",
    "name": "Sample",
    "url": "http://127.0.0.1:9/translate?old=1#part",
    "headers": {
        "X-Key": "Bearer {{secret:api}}",
        "X-Pair": "{{source_language}}/{{target_language}}",
    },
    "request": {
        "query": {"q": "{{text}} ~*/+", "언어": "{{target_language}}"},
        "body": {
            "type": "json",
            "value": {
                "text": "{{text}}{{text}}",
                "list": ["{{source_language}}", 1, 1.5, True, None, {"{{text}}": "{{secret:api}}"}],
            },
        },
    },
    "response": {"type": "json", "pointer": "/a~1b/0/t~0"},
    "secrets": [{"id": "api", "label": "API key"}],
    "language_map": {"source": {"ko": "KOR"}, "target": {"en": "ENG-US", "x": "y"}},
}
REMOVED = object()


def changed(path: str, value: object, base: dict[str, Any] = EXTENSION) -> dict[str, Any]:
    document = json.loads(json.dumps(base))
    target = document
    *parents, last = path.split("/")
    for parent in parents:
        target = target[parent]
    if value is REMOVED:
        del target[last]
    else:
        target[last] = value
    return document


PLAIN_EXTENSION = changed("secrets", REMOVED, changed("headers", REMOVED))
PLAIN_EXTENSION["request"]["body"] = {"type": "none"}
FORM = {
    "type": "form",
    "value": {"q": "{{text}}", "a b": "ü&=", "langpair": "{{source_language}}|x"},
}
DOCUMENTS: list[object] = [
    EXTENSION,
    PLAIN_EXTENSION,
    changed("request/body", FORM, PLAIN_EXTENSION),
    changed("request/body", {"type": "form", "value": {}}, PLAIN_EXTENSION),
    changed("request/body", {"type": "json", "value": None}, PLAIN_EXTENSION),
    changed("request/body", {"type": "json", "value": "{{text}}"}, PLAIN_EXTENSION),
    changed("request/query", REMOVED, PLAIN_EXTENSION),
    changed(
        "headers",
        {"Content-Type": "text/x", "User-Agent": "me", "X-A": "1", "x-a": "2"},
        changed("request/body", FORM, PLAIN_EXTENSION),
    ),
    changed("response", {"type": "text"}, PLAIN_EXTENSION),
    changed("response", {"type": "text", "pointer": None}, PLAIN_EXTENSION),
    changed("response", {"type": "text", "pointer": "/a"}, PLAIN_EXTENSION),
    changed("response", {"type": "json"}, PLAIN_EXTENSION),
    changed("response", {"type": "xml"}, PLAIN_EXTENSION),
    changed("response/pointer", "", PLAIN_EXTENSION),
    changed("response/pointer", "a", PLAIN_EXTENSION),
    changed("response/pointer", "/a~2", PLAIN_EXTENSION),
    changed("response/pointer", "/a~", PLAIN_EXTENSION),
    changed("description", "두 번째", PLAIN_EXTENSION),
    changed("description", 5, PLAIN_EXTENSION),
    [],
    None,
    changed("more", 1),
    changed("schema_version", 2),
    changed("schema_version", "1"),
    changed("id", "Upper"),
    changed("id", "-first"),
    changed("id", "a" * 65),
    changed("id", REMOVED),
    changed("name", " "),
    changed("url", "ftp://host/"),
    changed("url", "http://"),
    changed("url", "http:host"),
    changed("url", "https://user:pass@host/"),
    changed("url", "https://host/{{text}}"),
    changed("url", "HTTPS://host/path"),
    changed("headers", []),
    changed("headers", {"X": 1}),
    changed("headers", {"": "x"}),
    changed("headers/Host", "x"),
    changed("headers/ content-LENGTH ", "x"),
    changed("request", REMOVED),
    changed("request", 1),
    changed("request/more", 1),
    changed("request/body", REMOVED),
    changed("request/body", {"type": "json"}),
    changed("request/body", {"type": "form"}),
    changed("request/body", {"type": "form", "value": {"a": 1}}),
    changed("request/body", {"type": "xml", "value": 1}),
    changed("request/body", {"type": "none", "value": 1}, PLAIN_EXTENSION),
    changed("response/more", 1),
    changed("secrets", {}),
    changed("secrets", [1]),
    changed("secrets", [{"id": "api"}]),
    changed("secrets", [{"id": "", "label": "x"}]),
    changed("secrets", [{"id": "A", "label": "x"}]),
    changed("secrets", [{"id": "api", "label": " "}]),
    changed("secrets", [{"id": "api", "label": "x"}, {"id": "api", "label": "x"}]),
    changed("secrets", [{"id": "api", "label": "x"}, {"id": "more", "label": "x"}]),
    changed("secrets", []),
    changed("language_map", None),
    changed("language_map", []),
    changed("language_map", {"more": {}}),
    changed("language_map", {"source": {"a": 1}}),
    changed("request/query/q", "{{ text }}"),
    changed("request/query/q", "{{{text}}}"),
    changed("request/query/q", "{{text"),
    changed("request/query/q", "text}}"),
    changed("request/query/q", "{{text}}}"),
    changed("request/query/q", "{text} {{}}"),
    changed("request/query/q", "{{secret:A}}"),
    changed("request/query/q", "{{secret:other}}"),
]
EXTENSION_ANSWERS: list[tuple[int, str, dict[str, str], bytes]] = [
    (0, "json", {}, '{"a/b": [{"t~": " Hello "}]}'.encode()),
    (0, "json", {}, b'{"a/b": [{"t~": 5}]}'),
    (0, "json", {}, b'{"a/b": [{"t~": " "}]}'),
    (0, "json", {}, b'{"a/b": []}'),
    (0, "json", {}, b"not json"),
    (0, "json", {}, b'\xef\xbb\xbf{"a/b": [{"t~": "Hello"}]}'),
    (
        0,
        "json",
        {"content-type": "application/json; charset=euc-kr"},
        '{"a/b": [{"t~": "안녕"}]}'.encode("euc-kr"),
    ),
    (8, "text", {}, "\n 안녕 \n".encode()),
    (8, "text", {}, b" "),
    (8, "text", {}, b"\xff ok"),
    (
        8,
        "text",
        {"content-type": 'text/plain; charset="Shift_JIS"'},
        "こんにちは".encode("shift_jis"),
    ),
    (8, "text", {"content-type": "text/plain; charset=nonsense"}, "안녕".encode()),
]


async def extension_exchange(
    document: object, answer: Callable[[], httpx.Response], keys: bool = True
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    extension = parse_http_extension(document, source_path=Path("x.json"))
    server = Server([answer])
    store = InMemorySecretStore()
    if keys:
        store.set(http_extension_secret_key(extension.id, "api"), KEY)
    backend = HttpExtensionTranslationBackend(
        extension=extension,
        secret_store=store,
        client_factory=lambda **options: httpx.AsyncClient(
            transport=httpx.MockTransport(server), **options
        ),
    )
    try:
        translation = await backend.translate(
            TranslationBackendRequest(
                utterance_id=UUID(int=1),
                text='안녕 "x" & ~*',
                system_prompt="",
                source_language="ko",
                target_language="en",
            )
        )
        result = {"text": translation.text}
    except Exception as error:
        result = failed(error)
    return server.requests, result


def extensions() -> dict[str, Any]:
    documents = []
    for document in DOCUMENTS:
        try:
            extension = parse_http_extension(document, source_path=Path("x.json"))
        except ValueError as error:
            documents.append({"document": document, "refused": str(error).removeprefix("x.json: ")})
            continue
        sent, _ = run(extension_exchange(document, lambda: httpx.Response(503)))
        documents.append(
            {"document": document, "fingerprint": extension.fingerprint, "sent": sent[0]}
        )
    answers = []
    for index, _, headers, body in EXTENSION_ANSWERS:
        answer = httpx.Response
        _, result = run(
            extension_exchange(
                DOCUMENTS[index],
                lambda body=body, headers=headers: answer(200, headers=headers, content=body),
            )
        )
        answers.append(
            {
                "document": index,
                "status": 200,
                "headers": headers,
                "body": list(body),
                "result": result,
            }
        )
    for status in (201, 302, 401, 404, 429, 500):
        body = b'{"a/b": [{"t~": "Hello"}]}'
        _, result = run(
            extension_exchange(
                EXTENSION, lambda status=status: httpx.Response(status, content=body)
            )
        )
        answers.append(
            {"document": 0, "status": status, "headers": {}, "body": list(body), "result": result}
        )
    errors = {
        name: run(extension_exchange(EXTENSION, broken(name)))[1]
        for name in ("timeout", "network", "tls")
    }
    missing = run(extension_exchange(EXTENSION, lambda: httpx.Response(200), keys=False))[1]
    return {
        "documents": documents,
        "answers": answers,
        "errors": errors,
        "missing_secret": missing,
        "folder": folder(),
    }


def folder() -> dict[str, Any]:
    named = {
        "b.json": changed("id", "zeta", PLAIN_EXTENSION),
        "A.json": changed("id", "beta", PLAIN_EXTENSION),
        "copy.json": changed("id", "same", PLAIN_EXTENSION),
        "Copy2.json": changed("id", "same", PLAIN_EXTENSION),
        "wrong.json": [],
        "notes.txt": {},
    }
    with tempfile.TemporaryDirectory() as directory:
        for name, document in named.items():
            Path(directory, name).write_text(json.dumps(document), encoding="utf-8")
        snapshot = HttpExtensionRegistry(Path(directory)).reload()
        return {
            "files": named,
            "loaded": [loaded.definition.id for loaded in snapshot.extensions],
            "refused": [
                {
                    "file": Path(error.source_path).name,
                    "reason": error.message.replace(directory, "").lstrip("\\/"),
                }
                for error in snapshot.errors
            ],
        }


CHECKS = {
    "openrouter": {},
    "openai": {},
    "deepseek": {},
    "alibaba_beijing": {},
    "alibaba_singapore": {},
}


async def verify(provider: str, server: Server) -> dict[str, Any]:
    client, local = server.installed()
    with client, local:
        result = await ProviderVerifierAdapter().verify_provider_secret(
            ProviderVerificationRequest(
                provider=provider,
                secret_key="key",
                secret_value=KEY,
                secret_revision=None,
                context={},
            )
        )
    if result.status == "verified":
        return {"verified": True}
    outcome = ProviderCredentialVerificationOutcome(
        status=result.status,
        provider=provider,
        diagnostics=result.diagnostics,
    )
    diagnostics = result.diagnostics
    return {
        "verified": False,
        "message": verification_failure_message(outcome, provider),
        "category": diagnostics and diagnostics.category,
        "code": diagnostics and diagnostics.code,
        "status": diagnostics and diagnostics.status_code,
    }


def verifications() -> list[dict[str, Any]]:
    checks = []
    for provider in CHECKS:
        answers = []
        for status in [200, *STATUSES]:
            server = Server([lambda status=status: httpx.Response(status, json={"data": {}})])
            result = run(verify(provider, server))
            answers.append({"status": status, "result": result})
        errors = [
            {"error": name, "result": run(verify(provider, Server([broken(name)])))}
            for name in transport_errors()
        ]
        checks.append(
            {
                "provider": provider,
                "sent": server.requests,
                "answers": answers,
                "errors": errors,
            }
        )
    return checks


def attempted(work: Callable[[], object]) -> object:
    try:
        return work()
    except ValueError:
        return None


def connections() -> dict[str, Any]:
    addresses = [
        "http://127.0.0.1:11434/v1",
        " HTTP://Localhost:8000/v1/// ",
        "https://example.com",
        "https://example.com/",
        "http://[::1]:8080/v1",
        "http://host/v1?x=1",
        "http://host/v1#x",
        "http://user:pass@host/v1",
        "http://@host/v1",
        "ftp://host/v1",
        "host:8000",
        "http:///v1",
        "http://host:port/v1",
        "http://한국.example/v1",
        "",
    ]
    hosts = [
        "",
        "  ",
        "my-space.cn-beijing.maas.aliyuncs.com",
        "MY.cn-beijing.maas.aliyuncs.com",
        "https://my-space.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
        "https://my-space.ap-southeast-1.maas.aliyuncs.com/api/v1",
        "https://my-space.ap-southeast-1.maas.aliyuncs.com/other",
        "https://my-space.ap-southeast-1.maas.aliyuncs.com/?x=1",
        "http://my-space.cn-beijing.maas.aliyuncs.com",
        "https://user@my-space.cn-beijing.maas.aliyuncs.com",
        "-my.cn-beijing.maas.aliyuncs.com",
        "a.b.cn-beijing.maas.aliyuncs.com",
        "dashscope.aliyuncs.com",
        "a" * 63 + ".cn-beijing.maas.aliyuncs.com",
        "a" * 64 + ".cn-beijing.maas.aliyuncs.com",
    ]
    fields = ["temperature", "model", "Messages", "api_key", "TOKEN", "max_tokens", "headers"]

    def extra_body(name: str) -> bool:
        validate_local_llm_configuration(
            base_url="http://host", model="model", extra_body={name: 1}
        )
        return True

    return {
        "base_urls": [
            [address, attempted(lambda address=address: normalize_local_llm_base_url(address))]
            for address in addresses
        ],
        "api_hosts": [
            [
                host,
                {
                    region: attempted(
                        lambda host=host, region=region: normalize_api_host(host, region)
                    )
                    for region in ("beijing", "singapore")
                },
            ]
            for host in hosts
        ],
        "extra_fields": [
            [name, attempted(lambda name=name: extra_body(name)) is not None] for name in fields
        ],
        "languages": {
            code: get_llm_language_name(code)
            for code in ("ko", "ko-KR", "zh-CN", "zh-TW", "zh-HK", "pt-BR", "EN-us", "xx", "")
        },
    }


def delta(text: object) -> str:
    return json.dumps({"type": "response.output_text.delta", "delta": text})


def completed(usage: dict[str, Any] | None = None) -> str:
    return json.dumps({"type": "response.completed", "response": {"usage": usage}})


def refusal(code: object, status: object = None) -> list[str]:
    event = {"type": "error", "error": {"code": code, "message": "private"}}
    return [json.dumps(event if status is None else event | {"status": status})]


def ended(kind: str, response: object) -> list[str]:
    return [json.dumps({"type": f"response.{kind}", "response": response})]


ANSWERED = {"frames": [delta("ok"), completed()]}
SUBSCRIPTION_CODES = [
    "subscription_sharing_usage_limit_exceeded",
    "subscription_sharing_user_not_eligible",
    "subscription_sharing_invalid_user",
    "subscription_sharing_usage_unavailable",
    "subscription_sharing_user_unavailable",
    "subscription_sharing_unsupported_capability",
    "subscription_sharing_route_not_supported",
    "chatpass_v2_scope_not_authorized",
    "something_new",
]
SESSION_FAILURES = {
    "signed_out": ChatGptReauthRequired("signed_out"),
    "refresh_rejected": ChatGptReauthRequired("invalid_grant", status_code=400),
    "server": ChatGptAuthError("server_error", status_code=503),
    "throttled": ChatGptAuthError("refresh_failed", status_code=429),
    "offline": ChatGptAuthError("refresh_network_error"),
}


class ChatGptService:
    def __init__(self, scripts: list[dict[str, Any]]) -> None:
        self.scripts = scripts
        self.opened: list[dict[str, Any]] = []
        self.sent: list[str] = []
        self.token_generation = 1

    async def access_token(self) -> str:
        if failure := self.scripts[0].get("session"):
            error = SESSION_FAILURES[failure]
            error.diagnostics = _session_diagnostics(
                error.code, "refresh_request", error, status_code=error.status_code
            )
            raise error
        return f"token {self.token_generation}"

    def invalidate_access_token(self, token: str) -> None:
        if token == f"token {self.token_generation}":
            self.token_generation += 1

    async def connect(self, url: str, headers: dict[str, str]) -> Any:
        script = self.scripts[min(len(self.opened), len(self.scripts) - 1)]
        self.opened.append({"url": url, "headers": sorted(headers.items())})
        await asyncio.sleep(0.01)
        if status := script.get("refused"):
            raise InvalidStatus(Response(status, "", Headers()))
        frames = iter(script["frames"])

        async def send(message: str) -> None:
            self.sent.append(message)

        async def recv() -> str:
            await asyncio.sleep(0.001)
            for frame in frames:
                return frame
            raise ConnectionClosedError(Close(1011, ""), None)

        async def close() -> None:
            pass

        return SimpleNamespace(send=send, recv=recv, close=close, close_code=None)


async def ask_chatgpt(service: ChatGptService, request: dict[str, Any]) -> dict[str, Any]:
    store = InMemorySecretStore()
    store.set("chatgpt_refresh_token", KEY)
    provider = create_llm_provider(
        RuntimeResolutionInput(
            translation=TranslationRuntimeIntent(model="gpt_6_luna", connection="chatgpt"),
            openrouter=normalize_openrouter_runtime_intent(
                model=None, selected_source=None, managed_credential_kind="standard"
            ),
            direct=DirectProviderRuntimeIntent(),
        ),
        secrets=store,
        extras=LlmFactoryResolvedExtras(
            managed_identity=LlmFactoryManagedIdentity(installation_id=INSTALLATION)
        ),
        managed_release_service=Release(),
        chatgpt_session=service,
    )
    provider.inner.primary.connector = service.connect
    try:
        translation = await provider.translate(**arguments("luna", request))
    except Exception as error:
        return failed(error)
    finally:
        await provider.close()
    return {"text": translation.text}


def chatgpt() -> dict[str, Any]:
    sent = []
    for name, value in REQUESTS.items():
        service = ChatGptService([ANSWERED])
        run(ask_chatgpt(service, value))
        sent.append({"case": name, "opened": service.opened, "messages": service.sent})
    limit = refusal(SUBSCRIPTION_CODES[0])
    scripts: list[list[dict[str, Any]]] = [
        [{"frames": [delta(" 안녕"), delta("하세요 🎀\n"), completed()]}],
        [{"frames": ["[1]", '{"type": "response.new"}', delta(3), delta("ok"), completed()]}],
        [{"frames": [delta("x" * 1999 + "🎀"), completed()]}],
        [{"frames": [delta("x" * 2000 + "🎀"), completed()]}],
        [{"frames": [delta(" \n"), completed()]}],
        [{"frames": ["{nonsense"]}],
        [{"frames": []}],
        [{"frames": [delta("half")]}],
        [{"frames": []}, ANSWERED],
        [{"frames": limit}, {"frames": refusal(SUBSCRIPTION_CODES[1])}],
        [{"frames": limit}, {"frames": []}],
        [{"frames": refusal(None, 401)}, ANSWERED],
        [{"frames": refusal(None, 401)}, {"refused": 401}],
        [{"frames": refusal(None, 401)}, {"frames": refusal(None, 403)}],
        [{"refused": 401}, ANSWERED],
        [{"refused": 401}, {"frames": refusal(None, 401)}],
        [{"frames": refusal("", 429)}],
        [{"frames": refusal(3, 500)}],
        [{"frames": refusal(None)}],
        [{"frames": refusal("something_new", 429)}],
        [{"frames": refusal("something_new", 401)}],
        [{"frames": refusal(SUBSCRIPTION_CODES[0], 500)}],
        [{"frames": ended("failed", {"error": {"code": SUBSCRIPTION_CODES[0]}})}],
        [{"frames": ended("failed", None)}],
        [{"frames": ended("incomplete", {"incomplete_details": {"reason": "length"}})}],
        [{"frames": ended("incomplete", {"error": {}, "incomplete_details": {"code": "x"}})}],
        *[[{"frames": refusal(code)}] for code in SUBSCRIPTION_CODES],
        *[[{"refused": status}] for status in (400, 401, 402, 403, 404, 408, 429, 500, 503)],
        *[[{"session": name}] for name in SESSION_FAILURES],
    ]
    answers = []
    for script in scripts:
        service = ChatGptService(script)
        result = run(ask_chatgpt(service, REQUESTS["plain"]))
        answers.append(
            {
                "connections": script,
                "opened": len(service.opened),
                "asked": len(service.sent),
                "tokens": [dict(item["headers"])["Authorization"] for item in service.opened],
                "result": result,
            }
        )
    return {
        "sent": sent,
        "session": [
            {"name": name, "code": error.code, "status": error.status_code}
            | {"category": _session_diagnostics(error.code, "refresh_request", error).category}
            | {"sign_in": isinstance(error, ChatGptReauthRequired)}
            for name, error in SESSION_FAILURES.items()
        ],
        "answers": answers,
    }


def write(name: str, value: object) -> None:
    def lines(value: object) -> str:
        if isinstance(value, list):
            return (
                "[\n" + ",\n".join(json.dumps(item, ensure_ascii=False) for item in value) + "\n]"
            )
        return json.dumps(value, ensure_ascii=False)

    if isinstance(value, dict):
        text = (
            "{\n"
            + ",\n".join(f"{json.dumps(key)}: {lines(item)}" for key, item in value.items())
            + "\n}"
        )
    else:
        text = lines(value)
    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    write("requests", requests())
    write("prompts", prompts())
    write("responses", responses())
    write("races", races())
    write("extensions", extensions())
    write("verifications", verifications())
    write("connections", connections())
    write("chatgpt", chatgpt())


if __name__ == "__main__":
    main()
