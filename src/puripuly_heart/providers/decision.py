from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field

import httpx

from puripuly_heart.config.llm_profiles import OPENROUTER_MODEL_GEMMA_4_31B_IT
from puripuly_heart.core.external_network import NetworkConfigurationError, select_tls
from puripuly_heart.core.network_clients import external_async_client, openrouter_app_headers
from puripuly_heart.core.network_diagnostics import classify_transport_error
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.voice_input.decision import (
    CONTROLS,
    CommandPlan,
    DecisionContext,
    DecisionTransient,
    DecisionUnavailable,
    Intent,
    RejectedDecision,
    decode_plan,
)
from puripuly_heart.providers.decision_n1 import n1_plan, source_state

DECIDER_MODEL = "perplexity/pplx-decider-v1.3:free"
DECIDER_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
GEMINI_MODEL = "gemini-3.5-flash-lite"
KT_MODEL = OPENROUTER_MODEL_GEMMA_4_31B_IT


def _unique(items: list) -> dict:
    obj = dict(items)
    if len(items) != len(obj):
        raise RejectedDecision("duplicate_field")
    return obj


def _json(text: bytes | str) -> dict:
    try:
        obj = json.loads(text, object_pairs_hook=_unique)
    except ValueError, RecursionError:
        raise RejectedDecision("invalid_json") from None
    if type(obj) is not dict:
        raise RejectedDecision("invalid_shape")
    return obj


async def open_client() -> httpx.AsyncClient:
    try:
        tls = await run_owned_thread_call(select_tls)
        return external_async_client(tls=tls, timeout=3.5, follow_redirects=False)
    except NetworkConfigurationError:
        raise DecisionUnavailable("check_network_configuration") from None


async def _post(client, url, headers, payload, checkpoint) -> dict:
    try:
        response = await client.post(url, headers=headers, json=payload, timeout=checkpoint())
    except NetworkConfigurationError:
        raise DecisionUnavailable("check_network_configuration") from None
    except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError, OSError) as exc:
        if classify_transport_error(exc) in (None, "tls", "proxy"):
            raise DecisionUnavailable("check_network_configuration") from None
        raise DecisionTransient from None
    except httpx.TransportError:
        raise DecisionUnavailable("check_network_configuration") from None
    checkpoint()
    code = response.status_code
    if code in {408, 429} or 500 <= code <= 599 and code != 501:
        raise DecisionTransient
    if code != 200:
        raise DecisionUnavailable("check_classifier_access")
    return _json(response.content)


@dataclass(frozen=True, slots=True, repr=False)
class DeciderDecisions:
    api_key: str
    user: str | None = None

    async def classify(
        self,
        transcript: str,
        context: DecisionContext,
        checkpoint: Callable[[], float],
        resources: AsyncExitStack,
    ) -> CommandPlan:
        headers = {"Authorization": "Bearer " + self.api_key, **openrouter_app_headers()}
        client = await resources.enter_async_context(await open_client())

        async def ask(state: str, questions: dict) -> dict[str, str]:
            data = await _post(
                client,
                DECIDER_ENDPOINT,
                headers,
                {
                    "model": DECIDER_MODEL,
                    "provider": {"only": ["perplexity"], "allow_fallbacks": False},
                    "state": state,
                    "questions": questions,
                    **({"user": self.user} if self.user else {}),
                },
                checkpoint,
            )
            answers = data.get("answers")
            usage = data.get("usage")
            cost = usage.get("cost") if isinstance(usage, dict) else None
            if (
                data.get("provider") != "Perplexity"
                or data.get("model")
                not in (
                    DECIDER_MODEL,
                    "perplexity/pplx-decider-v1.3-20261112:free",
                    "perplexity/pplx-decider-v1.3-20261112",
                )
                or type(cost) not in (int, float)
                or cost != 0
            ):
                raise DecisionUnavailable("classifier_route_mismatch")
            if type(answers) is not dict or answers.keys() != questions.keys():
                raise RejectedDecision("answer_keys")
            selected = {}
            for k, question in questions.items():
                value = answers[k]
                if type(value) is not dict or value.get("type") != "choice":
                    raise RejectedDecision("no_choice")
                choice = value.get("choice")
                if type(choice) is not str or choice not in question["criteria"]:
                    raise RejectedDecision("unknown_choice")
                selected[k] = choice
            return selected

        return await n1_plan(transcript, context, ask)


_STRUCTURED_INSTRUCTIONS = (
    "Return one JSON object with blocks (arrays of operations). Reject the ENTIRE unsupported or uncertain request by returning empty blocks. "
    "For each operation return exactly intent and argument. apply_preset: integer slot ID. set_lang_both sets conversation language; set_self_target sets my output only; set_peer_source sets their spoken input only. "
    "Use listed language codes. set_peer_auto: null. set_self_dst2: language or null to disable. toggle_talk/listen/translation/captions: explicit boolean. "
    'toggle_all: object with talk,listen,translation,captions each true, false, or "keep". Never split ALL or BOTH. status: null. '
    "Do not convert “do not enable” to disable. A restriction on direction (only) is not a prohibition. Multiple blocks mean required order; preserve explicit repetitions and reject a bad tail."
)
_PATCH_SCHEMA = {"anyOf": [{"type": "boolean"}, {"type": "string", "enum": ["keep"]}]}
_OPERATION_SCHEMA = {
    "type": "object",
    "required": ["intent", "argument"],
    "additionalProperties": False,
    "properties": {
        "intent": {"type": "string", "enum": [i.value for i in Intent if i is not Intent.NONE]},
        "argument": {
            "anyOf": [
                {"type": "integer"},
                {"type": "string"},
                {"type": "boolean"},
                {"type": "null"},
                {
                    "type": "object",
                    "required": list(CONTROLS),
                    "additionalProperties": False,
                    "properties": {k: _PATCH_SCHEMA for k in CONTROLS},
                },
            ]
        },
    },
}
_PLAN_SCHEMA = {
    "type": "object",
    "required": ["blocks"],
    "additionalProperties": False,
    "properties": {
        "blocks": {"type": "array", "items": {"type": "array", "items": _OPERATION_SCHEMA}},
    },
}


@dataclass(frozen=True, slots=True, repr=False)
class StructuredPlanClassifier:
    api_key: str
    active_kt: bool = False
    is_current: Callable[[], bool] = field(default=lambda: True)

    async def classify(
        self,
        transcript: str,
        context: DecisionContext,
        checkpoint: Callable[[], float],
        resources: AsyncExitStack,
    ) -> CommandPlan:
        source = source_state(transcript, context)
        client = await resources.enter_async_context(await open_client())
        if not self.is_current():
            raise DecisionUnavailable("active_backend_changed")
        if self.active_kt:
            data = await _post(
                client,
                "https://openrouter.ai/api/v1/chat/completions",
                {"Authorization": "Bearer " + self.api_key, **openrouter_app_headers()},
                {
                    "model": KT_MODEL,
                    "provider": {
                        "only": ["kt"],
                        "allow_fallbacks": False,
                        "require_parameters": True,
                    },
                    "messages": [
                        {"role": "system", "content": _STRUCTURED_INSTRUCTIONS},
                        {"role": "user", "content": source},
                    ],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "command_plan",
                            "strict": True,
                            "schema": _PLAN_SCHEMA,
                        },
                    },
                    "max_tokens": 512,
                    "temperature": 0,
                },
                checkpoint,
            )
            try:
                (choice,) = data["choices"]
                if choice["finish_reason"] != "stop" or choice["message"].get("refusal"):
                    raise RejectedDecision("incomplete_response")
                text = choice["message"]["content"]
            except ValueError, TypeError, KeyError, AttributeError:
                raise RejectedDecision("invalid_response") from None
        else:
            data = await _post(
                client,
                f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
                {"x-goog-api-key": self.api_key},
                {
                    "systemInstruction": {"parts": [{"text": _STRUCTURED_INSTRUCTIONS}]},
                    "contents": [{"role": "user", "parts": [{"text": source}]}],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "responseJsonSchema": _PLAN_SCHEMA,
                        "thinkingConfig": {"thinkingLevel": "MINIMAL"},
                        "maxOutputTokens": 512,
                    },
                },
                checkpoint,
            )
            try:
                (candidate,) = data["candidates"]
                (part,) = candidate["content"]["parts"]
                if candidate["finishReason"] != "STOP" or part.get("thought"):
                    raise RejectedDecision("incomplete_response")
                text = part["text"]
            except ValueError, TypeError, KeyError, AttributeError:
                raise RejectedDecision("invalid_response") from None
        if not self.is_current():
            raise DecisionUnavailable("active_backend_changed")
        if type(text) is not str or len(text) > 8192:
            raise RejectedDecision("invalid_response")
        return decode_plan(_json(text), context)
