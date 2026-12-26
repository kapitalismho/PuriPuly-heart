from __future__ import annotations

import hashlib
import json
import math
import re
from copy import deepcopy
from pathlib import Path, PurePosixPath

from .core import facts

FORMAT = "puri-agent-relay-context-1"
GOOGLE = "gemini-decision-2"
DECIDER = "perplexity/pplx-decider-v1.3:free"
MUSE = "meta/muse-ember-1.1:free"
MODULES = (
    "audio",
    "recognition",
    "translation",
    "accounts",
    "languages",
    "output",
    "general",
)
CONTEXT_IDS = frozenset({"classify", "work", "social", "out_of_scope"})
STATIC_FIELDS = frozenset(
    {
        "model",
        "input_prefix",
        "instructions",
        "tools",
        "questions",
        "reasoning",
        "provider",
        "prompt_cache_options",
        "store",
        "stream",
        "parallel_tool_calls",
        "max_output_tokens",
        "include",
    }
)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _require(condition: bool, description: str) -> None:
    if not condition:
        raise ValueError(f"Invalid relay context manifest: {description}")


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _prefix_item(item: object) -> bool:
    if not isinstance(item, dict) or item.get("role") not in ("developer", "system"):
        return False
    content = item.get("content")
    return _text(content) or (
        isinstance(content, list)
        and bool(content)
        and all(
            isinstance(part, dict) and part.get("type") == "input_text" and _text(part.get("text"))
            for part in content
        )
    )


def digest(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def reported_cost(usage: object) -> float | None:
    cost = usage.get("cost") if isinstance(usage, dict) else None
    return cost if type(cost) in (float, int) and math.isfinite(cost) and cost >= 0 else None


def call_receipt(call: dict) -> dict:
    return call.get("provider_receipt") or call.get("response") or {}


def candidate_exclusion(call: dict, requested: str) -> str | None:
    receipt = call_receipt(call)
    failed = call["status"] != "completed"
    if failed and not receipt:
        return None
    model = receipt.get("model")
    if (
        (not failed and not isinstance(model, str))
        or receipt.get("requested_model", requested if failed else model) != requested
        or receipt.get("reason") == "unexpected_model"
    ):
        return "unexpected_model"
    family = requested.removesuffix(":free")
    for identifier in (model, receipt.get("selected_model")):
        if identifier is None or identifier == requested:
            continue
        if (
            requested in (MUSE, DECIDER)
            and isinstance(identifier, str)
            and re.fullmatch(re.escape(family) + r"(?:-[0-9]{8})?(?::free)?", identifier)
        ):
            continue
        return "unexpected_model"
    cost = reported_cost(receipt.get("usage"))
    if requested in (MUSE, DECIDER) and (
        receipt.get("reason") == "free_cost_conflict" or (cost is not None and cost > 0)
    ):
        return "free_cost_conflict"
    return None


def _decision_questions(questions: object) -> bool:
    options = {
        "route": {"work", "social", "out_of_scope", "unclear"},
        "effort": {"medium", "high"},
        "context_relation": {"new", "continue", "unclear"},
        **{f"context_{module}": {"include", "omit", "unclear"} for module in MODULES},
    }
    return (
        isinstance(questions, dict)
        and questions.keys() == options.keys()
        and all(
            isinstance(q, dict)
            and q.keys() == {"type", "instructions", "criteria"}
            and q["type"] == "choice"
            and _text(q["instructions"])
            and isinstance(q["criteria"], dict)
            and q["criteria"].keys() == options[name]
            and all(isinstance(description, str) for description in q["criteria"].values())
            for name, q in questions.items()
        )
    )


def validate_relay_context(value: object, *, relay_build: str | None) -> dict:
    _require(isinstance(value, dict), "expected an object")
    _require(value.get("format") == FORMAT, f"format must be {FORMAT}")
    protocol = facts()["agent_protocol"]
    _require(value.get("agent_protocol") == protocol, f"agent_protocol must be {protocol}")
    _require(_text(relay_build), "the measured relay build is required")
    _require(
        value.get("relay_build") == relay_build, "relay_build does not match the measured relay"
    )
    hashes = value.get("bundle_hashes")
    _require(
        isinstance(hashes, dict) and bool(hashes), "bundle_hashes must contain emitted modules"
    )
    for name, digest in hashes.items():
        _require(
            isinstance(name, str)
            and bool(name)
            and "\\" not in name
            and ":" not in name
            and not PurePosixPath(name).is_absolute()
            and ".." not in PurePosixPath(name).parts
            and isinstance(digest, str)
            and _SHA256.fullmatch(digest) is not None,
            "bundle_hashes must map relative module paths to SHA256 digests",
        )
    _require(
        relay_build in hashes.values(), "relay_build must identify a hashed emitted entry module"
    )
    contexts = value.get("contexts")
    _require(
        isinstance(contexts, dict) and set(contexts) == CONTEXT_IDS,
        "all four exact context IDs are required",
    )
    for identity, context in contexts.items():
        _require(isinstance(context, dict), f"{identity} must be an object")
        _require(set(context) <= STATIC_FIELDS, f"{identity} contains unknown or per-call fields")
        _require(_text(context.get("model")), f"{identity}.model is required")
        prefix = context.get("input_prefix")
        _require(
            isinstance(prefix, list) and all(_prefix_item(item) for item in prefix),
            f"{identity}.input_prefix must contain trusted messages only",
        )
        if "instructions" in context:
            _require(
                _text(context["instructions"]), f"{identity}.instructions must be nonempty text"
            )
        if "tools" in context:
            _require(
                isinstance(context["tools"], list)
                and all(
                    isinstance(tool, dict) and _text(tool.get("type")) for tool in context["tools"]
                ),
                f"{identity}.tools must contain tool objects",
            )
        if context["model"] in (GOOGLE, DECIDER):
            fields = {"model", "questions", "input_prefix"}
            if context["model"] == DECIDER:
                fields.add("provider")
                _require(
                    context.get("provider") == {"data_collection": "deny"},
                    "Decider requires the emitted data collection policy",
                )
            _require(
                identity == "classify"
                and context.keys() == fields
                and prefix == []
                and _decision_questions(context["questions"]),
                "classification requires emitted named questions and an empty prefix",
            )
        elif "questions" in context:
            questions = context["questions"]
            _require(
                isinstance(questions, list)
                and bool(questions)
                and all(
                    isinstance(question, dict)
                    and question.get("type") == "choice"
                    and _text(question.get("name"))
                    and _text(question.get("instructions"))
                    and isinstance(question.get("choices"), list)
                    and bool(question["choices"])
                    and all(
                        isinstance(choice, dict)
                        and _text(choice.get("value"))
                        and ("description" not in choice or _text(choice["description"]))
                        for choice in question["choices"]
                    )
                    for question in questions
                ),
                f"{identity}.questions must contain the emitted choice questions",
            )
        if "reasoning" in context:
            _require(
                isinstance(context["reasoning"], dict)
                and context["reasoning"].get("effort") in ("low", "medium", "high"),
                f"{identity}.reasoning must declare an effort",
            )
        if "prompt_cache_options" in context:
            cache = context["prompt_cache_options"]
            _require(
                isinstance(cache, dict)
                and _text(cache.get("mode"))
                and ("ttl" not in cache or _text(cache["ttl"])),
                f"{identity}.prompt_cache_options must contain emitted cache options",
            )
        for option in ("store", "stream", "parallel_tool_calls"):
            if option in context:
                _require(isinstance(context[option], bool), f"{identity}.{option} must be boolean")
        if "max_output_tokens" in context:
            limit = context["max_output_tokens"]
            _require(
                type(limit) is int and limit > 0, f"{identity}.max_output_tokens must be positive"
            )
        if "include" in context:
            _require(
                isinstance(context["include"], list)
                and all(_text(item) for item in context["include"]),
                f"{identity}.include must be a string list",
            )
        muse = context["model"] == MUSE
        if muse:
            _require(
                identity != "classify"
                and context.keys()
                == {
                    "model",
                    "instructions",
                    "input_prefix",
                    "store",
                    "stream",
                    "provider",
                    "tools" if identity == "work" else "reasoning",
                }
                and (
                    bool(context.get("tools"))
                    if identity == "work"
                    else context.get("reasoning") == {"effort": "low"}
                )
                and prefix == []
                and context.get("store") is False
                and context.get("stream") is True
                and context.get("provider") == {"data_collection": "deny"},
                f"{identity} requires the stateless Muse Responses context",
            )
        elif context["model"] != DECIDER:
            _require("provider" not in context, f"{identity} unexpected provider options")
        if identity == "classify":
            _require("questions" in context, "classify.questions are required")
        else:
            _require(
                (muse or "reasoning" in context)
                and ("tools" in context or (muse and identity != "work")),
                f"{identity} tools and reasoning are required",
            )
            _require(
                bool(prefix) or _text(context.get("instructions")),
                f"{identity} trusted instructions are required",
            )
            if identity != "work":
                _require(not context.get("tools"), f"{identity} cannot expose work tools")
    if value.get("export_provenance", {}).get("model_policy") == "muse-benchmark":
        _require(
            contexts["classify"]["model"] == GOOGLE
            and all(contexts[key]["model"] == MUSE for key in CONTEXT_IDS - {"classify"}),
            "the Muse benchmark export must contain only direct Google and Muse",
        )
    return deepcopy(value)


def load_relay_context(path: str | Path | None, *, relay_build: str | None) -> dict:
    if not path:
        raise ValueError(
            "Live simulation requires --relay-context from the actual emitted relay bundle"
        )
    return validate_relay_context(
        json.loads(Path(path).read_text(encoding="utf-8")), relay_build=relay_build
    )


def upstream_context_id(method: str, arguments: dict) -> str:
    if method == "classify":
        return "classify"
    route = arguments.get("route")
    if method != "respond" or route not in ("work", "unclear", "social", "out_of_scope"):
        raise ValueError("A recorded model call requires its actual supported relay route")
    return "work" if route == "unclear" else route
