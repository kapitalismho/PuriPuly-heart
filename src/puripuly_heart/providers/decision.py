from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

import httpx

from puripuly_heart.core.external_network import NetworkConfigurationError, select_tls
from puripuly_heart.core.network_clients import external_async_client, openrouter_app_headers
from puripuly_heart.core.network_diagnostics import classify_transport_error
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.voice_input.decision import (
    DecisionContext,
    DecisionTransient,
    DecisionUnavailable,
    DesiredSettings,
    RejectedDecision,
)
from puripuly_heart.providers.decision_settings import (
    DECIDER_QUESTIONS,
    GEMINI_QUESTIONS,
    build_request,
    decode_answers,
)

DECIDER_MODEL = "perplexity/pplx-decider-v1.3:free"
DECIDER_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
GEMINI_MODEL = "gemini-decision-2"
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/decisions"
GEMINI_MIN_SCOPE_CONFIDENCE = 0.6
_GEMINI_REFUSALS = {"safety", "prohibited_content", "blocklist", "content_blocked"}


def _unique(items: list) -> dict:
    obj = dict(items)
    if len(items) != len(obj):
        raise RejectedDecision("duplicate_field")
    return obj


def _invalid_constant(value: str):
    raise RejectedDecision("invalid_json")


def _parse(content: bytes) -> dict:
    try:
        data = json.loads(
            content,
            object_pairs_hook=_unique,
            parse_float=Decimal,
            parse_constant=_invalid_constant,
        )
    except RejectedDecision:
        raise
    except ValueError, RecursionError, InvalidOperation:
        raise RejectedDecision("invalid_json") from None
    if type(data) is not dict or "error" in data:
        raise RejectedDecision("invalid_shape")
    return data


def _verify_free_decider(data: dict) -> None:
    if data.get("model") not in (
        DECIDER_MODEL,
        "perplexity/pplx-decider-v1.3-20261112:free",
        "perplexity/pplx-decider-v1.3-20261112",
    ):
        raise DecisionUnavailable("classifier_model_unverified")
    if data.get("provider") != "Perplexity":
        raise DecisionUnavailable("classifier_provider_unverified")
    usage = data.get("usage")
    cost = usage.get("cost") if isinstance(usage, dict) else None
    if type(cost) not in (int, Decimal):
        raise DecisionUnavailable("classifier_cost_unverified")
    if cost != 0:
        raise DecisionUnavailable("classifier_cost_nonzero")


def _choices(data: dict, questions: dict) -> dict[str, str]:
    answers = data.get("answers")
    if type(answers) is not dict or answers.keys() != questions.keys():
        raise RejectedDecision("answer_keys")
    selected = {}
    for name, question in questions.items():
        answer = answers[name]
        if type(answer) is not dict or answer.get("type") != "choice":
            raise RejectedDecision("no_choice")
        choice = answer.get("choice")
        if type(choice) is not str or choice not in question["criteria"]:
            raise RejectedDecision("unknown_choice")
        selected[name] = choice
    return selected


async def open_client() -> httpx.AsyncClient:
    try:
        tls = await run_owned_thread_call(select_tls)
        return external_async_client(tls=tls, timeout=3.5, follow_redirects=False)
    except NetworkConfigurationError:
        raise DecisionUnavailable("check_network_configuration") from None


async def _post(client, url, headers, payload, checkpoint) -> httpx.Response:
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
    return response


@dataclass(frozen=True, slots=True, repr=False)
class DeciderDecisions:
    api_key: str
    user: str | None = None
    ensure_current: Callable[[], Awaitable[None]] | None = None

    async def classify(
        self,
        transcript: str,
        context: DecisionContext,
        checkpoint: Callable[[], float],
        resources: AsyncExitStack,
    ) -> DesiredSettings:
        state, questions = build_request(transcript, context, DECIDER_QUESTIONS)
        payload = {
            "model": DECIDER_MODEL,
            "provider": {"only": ["perplexity"], "allow_fallbacks": False},
            "state": state,
            "questions": questions,
        }
        if self.user:
            payload["user"] = self.user
        client = await resources.enter_async_context(await open_client())
        if self.ensure_current is not None:
            await self.ensure_current()
        response = await _post(
            client,
            DECIDER_ENDPOINT,
            {"Authorization": "Bearer " + self.api_key, **openrouter_app_headers()},
            payload,
            checkpoint,
        )
        if response.status_code in {402, 404, 410}:
            raise DecisionUnavailable("free_route_unavailable")
        if response.status_code != 200:
            raise DecisionUnavailable("check_classifier_access")
        data = _parse(response.content)
        _verify_free_decider(data)
        settings = decode_answers(transcript, context, _choices(data, questions))
        if self.ensure_current is not None:
            await self.ensure_current()
        return settings


def _gemini_refused(content: bytes) -> bool:
    try:
        return json.loads(content)["error"]["code"] in _GEMINI_REFUSALS
    except ValueError, KeyError, TypeError:
        return False


@dataclass(frozen=True, slots=True, repr=False)
class GeminiDecisions:
    api_key: str
    ensure_current: Callable[[], Awaitable[None]] | None = None

    async def classify(
        self,
        transcript: str,
        context: DecisionContext,
        checkpoint: Callable[[], float],
        resources: AsyncExitStack,
    ) -> DesiredSettings:
        state, questions = build_request(transcript, context, GEMINI_QUESTIONS)
        client = await resources.enter_async_context(await open_client())
        if self.ensure_current is not None:
            await self.ensure_current()
        response = await _post(
            client,
            GEMINI_ENDPOINT,
            {"x-goog-api-key": self.api_key},
            {"model": GEMINI_MODEL, "input": state, "questions": questions},
            checkpoint,
        )
        if response.status_code == 400 and _gemini_refused(response.content):
            raise RejectedDecision("provider_refusal")
        if response.status_code != 200:
            raise DecisionUnavailable("check_classifier_access")
        data = _parse(response.content)
        selected = _choices(data, questions)
        confidence = data["answers"]["scope"].get("confidence")
        if type(confidence) not in (int, Decimal):
            raise RejectedDecision("no_confidence")
        if selected["scope"] == "apply" and confidence < GEMINI_MIN_SCOPE_CONFIDENCE:
            raise RejectedDecision("uncertain_scope")
        settings = decode_answers(transcript, context, selected)
        if self.ensure_current is not None:
            await self.ensure_current()
        return settings
