from __future__ import annotations

import argparse
import datetime
import email.utils
import hashlib
import http.client
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass
from pathlib import Path

PROTOCOL_VERSION = "asr-judge-3"
BLIND_FORMAT = "asr-blind-3"
AGGREGATION = "asr-axes-1"
CACHE_FORMAT = 2
MODELS_URL = "https://openrouter.ai/api/v1/models"
KEY_URL = "https://openrouter.ai/api/v1/key"
REQUIRED_PARAMETERS = ("max_tokens", "reasoning", "response_format", "structured_outputs")
JUDGE_SETTINGS_KEYS = {
    "protocol_version",
    "versions",
    "prompt",
    "rubric",
    "response_schema",
    "endpoint",
    "model",
    "canonical_slug",
    "provider",
    "reasoning",
    "max_tokens",
    "slots",
}
SLOTS = ("A", "B")
AXES = {
    "meaning": ("preserved", "changed", "unjudgeable"),
    "punctuation": ("acceptable", "readability_issue", "intent_changed", "unjudgeable"),
}
GATES = {
    "meaning": ("meaning_status", "clear", "reference_uncertain"),
    "punctuation": ("punctuation_status", "assessable", "punctuation_unassessable"),
}
CARD_STATUSES = {
    "meaning_status": ("clear", "uncertain"),
    "punctuation_status": ("assessable", "unassessable"),
}
ANNOTATIONS = ("meaning_status", "meaning_note", "punctuation_status", "punctuation_note")
ITEM_FIELDS = {"blind_id", "language", "reference", "reference_annotations", "hypothesis"}
SCHEMA_KEYWORDS = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "minLength",
}
TRANSIENT_STATUS = {408, 425, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}
RETRY_LIMIT = 5
BACKOFF_S = (10, 30, 90, 270)
MIN_INTERVAL_S = 3.5
RESET_MARGIN_S = 60
REQUEST_TIMEOUT_S = 900


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def utc(timestamp=None):
    moment = (
        datetime.datetime.now(datetime.UTC)
        if timestamp is None
        else datetime.datetime.fromtimestamp(timestamp, datetime.UTC)
    )
    return moment.isoformat()


def nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def annotations(card):
    for field, allowed in CARD_STATUSES.items():
        if card.get(field) not in allowed:
            raise ValueError(f"Invalid {field} on card {card.get('clean_id')!r}")
    if not all(nonblank(card.get(field)) for field in ("meaning_note", "punctuation_note")):
        raise ValueError(f"Card {card.get('clean_id')!r} needs nonblank meaning/punctuation notes")
    return {field: card[field] for field in ANNOTATIONS}


def gate(context, axis):
    field, judged, basis = GATES[axis]
    return None if context[field] == judged else basis


def blind_item(language, reference, card, hypothesis):
    context = annotations(card)
    identity = canonical([BLIND_FORMAT, language, reference, context, hypothesis])
    return {
        "blind_id": digest(identity),
        "language": language,
        "reference": reference,
        "reference_annotations": context,
        "hypothesis": hypothesis,
    }


def schema_problems(schema, value, path="$"):
    kind = schema.get("type")
    checks = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
    }
    if kind not in checks:
        raise ValueError(f"Unsupported response schema type at {path}: {kind!r}")
    if not checks[kind](value):
        return [f"{path}: expected {kind}"]
    problems = []
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{path}: {value!r} is not allowed")
    if kind == "string" and len(value) < schema.get("minLength", 0):
        problems.append(f"{path}: shorter than {schema['minLength']}")
    if kind == "array":
        for index, element in enumerate(value):
            problems += schema_problems(schema["items"], element, f"{path}[{index}]")
    if kind == "object":
        properties = schema.get("properties", {})
        problems += [
            f"{path}: missing {name}" for name in schema.get("required", ()) if name not in value
        ]
        if schema.get("additionalProperties") is False:
            problems += [f"{path}: unexpected {name}" for name in value if name not in properties]
        for name, element in value.items():
            if name in properties:
                problems += schema_problems(properties[name], element, f"{path}.{name}")
    return problems


def check_schema(schema, path="$"):
    unknown = set(schema) - SCHEMA_KEYWORDS
    if unknown:
        raise ValueError(f"Unsupported response schema keywords at {path}: {sorted(unknown)}")
    for name, child in schema.get("properties", {}).items():
        check_schema(child, f"{path}.{name}")
    if "items" in schema:
        check_schema(schema["items"], f"{path}[]")


@dataclass(frozen=True)
class Judge:
    settings: dict
    hashes: dict
    system: str
    schema: dict

    @property
    def canonical_slug(self):
        return self.settings["canonical_slug"]

    @property
    def model(self):
        return self.settings["model"]

    @property
    def endpoint(self):
        return self.settings["endpoint"]

    @property
    def provider(self):
        return self.settings["provider"]

    @property
    def reasoning(self):
        return self.settings["reasoning"]

    @property
    def max_tokens(self):
        return self.settings["max_tokens"]

    def request(self, item):
        data = {
            key: item[key]
            for key in ("language", "reference", "reference_annotations", "hypothesis")
        }
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False, indent=2)},
            ],
            "reasoning": self.reasoning,
            "provider": self.provider,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "asr_judgment", "strict": True, "schema": self.schema},
            },
            "max_tokens": self.max_tokens,
        }

    def key_material(self, item, slot):
        if slot not in SLOTS:
            raise ValueError(f"Unknown judge slot: {slot!r}")
        return {
            "cache_format": CACHE_FORMAT,
            "protocol_version": PROTOCOL_VERSION,
            "versions": self.settings["versions"],
            "language": item["language"],
            "reference_sha256": digest(item["reference"].encode()),
            "context_sha256": digest(canonical(item["reference_annotations"])),
            "hypothesis_sha256": digest(item["hypothesis"].encode()),
            "model": self.model,
            "canonical_slug": self.canonical_slug,
            "endpoint": self.endpoint,
            "provider": self.provider,
            "reasoning": self.reasoning,
            "max_tokens": self.max_tokens,
            "prompt_sha256": self.hashes["prompt"],
            "rubric_sha256": self.hashes["rubric"],
            "response_schema_sha256": self.hashes["response_schema"],
            "request_sha256": digest(canonical(self.request(item))),
            "slot": slot,
        }

    def key(self, item, slot):
        return digest(canonical(self.key_material(item, slot)))


def load_judge(protocol, root):
    settings = protocol.get("judge")
    if not isinstance(settings, dict):
        raise ValueError("Protocol version 3 requires a judge block")
    unknown = set(settings) - JUDGE_SETTINGS_KEYS
    missing = JUDGE_SETTINGS_KEYS - set(settings)
    if unknown or missing:
        raise ValueError(f"Judge settings keys differ: missing={sorted(missing)}, unknown={sorted(unknown)}")
    if settings["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError(f"Judge protocol_version must be {PROTOCOL_VERSION!r}")
    versions = settings.get("versions")
    if (
        not isinstance(versions, dict)
        or set(versions) != {"prompt", "rubric", "response_schema", "blind_export", "aggregation"}
        or not all(nonblank(value) for value in versions.values())
        or versions["blind_export"] != BLIND_FORMAT
        or versions["aggregation"] != AGGREGATION
    ):
        raise ValueError(
            f"Judge versions must name prompt/rubric/response_schema and use "
            f"{BLIND_FORMAT}/{AGGREGATION}"
        )
    if not nonblank(settings.get("endpoint")):
        raise ValueError("Judge endpoint must be a nonblank URL")
    if not nonblank(settings.get("model")):
        raise ValueError("Judge model must be a nonblank identifier")
    provider = settings.get("provider")
    if (
        not isinstance(provider, dict)
        or set(provider) != {"only", "allow_fallbacks", "require_parameters"}
        or not isinstance(provider["only"], list)
        or not provider["only"]
        or not all(nonblank(name) for name in provider["only"])
        or len(set(provider["only"])) != len(provider["only"])
        or provider["allow_fallbacks"] is not False
        or provider["require_parameters"] is not True
    ):
        raise ValueError(
            "Judge provider must pin only providers with allow_fallbacks false and "
            "require_parameters true"
        )
    reasoning = settings.get("reasoning")
    if not isinstance(reasoning, dict) or not nonblank(reasoning.get("effort")):
        raise ValueError("Judge reasoning must include a nonblank effort")
    max_tokens = settings.get("max_tokens")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("Judge max_tokens must be a positive integer")
    if settings.get("slots") != list(SLOTS):
        raise ValueError(f"Judge slots must be {list(SLOTS)}")
    if not nonblank(settings.get("canonical_slug")):
        raise ValueError("Judge canonical_slug must be frozen")
    files, hashes = {}, {}
    for name in ("prompt", "rubric", "response_schema"):
        spec = settings.get(name)
        path = root / spec["path"]
        data = path.read_bytes()
        if digest(data) != spec["sha256"]:
            raise ValueError(f"Frozen file hash mismatch: {path}")
        if b"\r" in data:
            raise ValueError(f"Judge assets must use LF line endings: {path}")
        files[name], hashes[name] = data.decode("utf-8"), spec["sha256"]
    schema = json.loads(files["response_schema"])
    check_schema(schema)
    for axis, labels in AXES.items():
        axis_schema = schema["properties"][axis]["properties"]
        if tuple(axis_schema["label"].get("enum", ())) != labels:
            raise ValueError(f"Response schema labels for {axis} must be {labels}")
    return Judge(
        settings=settings,
        hashes=hashes,
        system=files["prompt"] + "\n" + files["rubric"],
        schema=schema,
    )


def read_pack(review, protocol_hash):
    header = json.loads((review / "pack.json").read_bytes())
    data = (review / "blind.jsonl").read_bytes()
    if (
        header.get("protocol_sha256") != protocol_hash
        or header.get("blind_format") != BLIND_FORMAT
        or header.get("pack_sha256") != digest(data)
    ):
        raise ValueError("Blind pack does not match the frozen protocol: re-export it")
    items = [json.loads(line) for line in data.split(b"\n") if line.strip()]
    for item in items:
        if (
            set(item) != ITEM_FIELDS
            or blind_item(
                item["language"],
                item["reference"],
                item["reference_annotations"],
                item["hypothesis"],
            )
            != item
        ):
            raise ValueError(f"Invalid blind item: {item.get('blind_id')!r}")
    return header, items


def number(value):
    try:
        result = float(value)
    except TypeError, ValueError:
        return None
    return result if math.isfinite(result) else None


def wait_hint(headers, now):
    deadlines = []
    if (retry_after := headers.get("retry-after")) is not None:
        if (seconds := number(retry_after)) is not None:
            deadlines.append(now + max(0.0, seconds))
        else:
            try:
                deadlines.append(email.utils.parsedate_to_datetime(retry_after).timestamp())
            except TypeError, ValueError, OverflowError:
                pass
    if (reset := number(headers.get("x-ratelimit-reset"))) is not None:
        deadlines.append(reset / 1000 if reset > 1e11 else reset)
    return max(deadlines, default=None)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object member")
        result[key] = value
    return result


def redact(value, credential):
    if not credential:
        return value
    if isinstance(value, str):
        return value.replace(credential, "[redacted]")
    if isinstance(value, dict):
        return {redact(k, credential): redact(v, credential) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v, credential) for v in value]
    return value


@dataclass
class Outcome:
    kind: str
    failure_class: str | None = None
    http_status: int | None = None
    message: str | None = None
    resume_at: float | None = None
    response: dict | None = None
    judgment: dict | None = None
    content: str | None = None
    schema_errors: tuple = ()


def error_outcome(status, error, headers, now, quota):
    message = str(error.get("message") or "")
    metadata = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
    upstream_headers = metadata.get("headers")
    merged = (
        {k.lower(): v for k, v in upstream_headers.items()}
        if isinstance(upstream_headers, dict)
        else {}
    )
    merged.update((k.lower(), v) for k, v in headers.items())
    resume_at = wait_hint(merged, now)
    if status == 429:
        lowered = message.lower()
        limit = number(merged.get("x-ratelimit-limit"))
        daily = (
            any(token in lowered for token in ("per-day", "per day", "daily"))
            or (limit is not None and limit > 0 and limit == number(quota.get("limit")))
            or number(quota.get("remaining")) == 0
        )
        return Outcome(
            "quota" if daily else "rate_limit",
            "quota_exhausted" if daily else "rate_limited",
            status,
            message,
            resume_at,
        )
    if status in TRANSIENT_STATUS:
        return Outcome("transient", f"http_{status}", status, message, resume_at)
    return Outcome("blocked", f"http_{status}", status, message)


def classify(status, headers, body, judge, now, quota):
    try:
        payload = json.loads(body, object_pairs_hook=unique_object)
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        if status == 200:
            return Outcome("transient", "invalid_http_body", status)
        return error_outcome(status, {}, headers, now, quota)
    if status != 200 or isinstance(payload.get("error"), dict):
        error = payload.get("error") if isinstance(payload.get("error"), dict) else {}
        code = error.get("code") if status == 200 else status
        return error_outcome(code if type(code) is int else status, error, headers, now, quota)
    response = {
        "id": payload.get("id"),
        "provider": payload.get("provider"),
        "model": payload.get("model"),
        "usage": payload.get("usage"),
    }
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return Outcome("transient", "no_choices", status, response=response)
    choice = choices[0]
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    response.update(
        finish_reason=choice.get("finish_reason"),
        native_finish_reason=choice.get("native_finish_reason"),
        reasoning_summary=message.get("reasoning"),
    )
    allowed_providers = {name.lower() for name in judge.provider["only"]}
    allowed_models = {judge.model, judge.canonical_slug}
    if judge.model.endswith(":free"):
        allowed_models.add(f"{judge.canonical_slug}:free")
    served_provider = response["provider"]
    if (
        not isinstance(served_provider, str)
        or served_provider.lower() not in allowed_providers
        or response["model"] not in allowed_models
    ):
        return Outcome(
            "wrong_route",
            "wrong_route",
            status,
            f"Served by {served_provider!r} as {response['model']!r}",
            response=response,
        )
    content = message.get("content")
    failed = None
    if choice.get("error") or response["finish_reason"] == "error":
        return Outcome("transient", "provider_error", status, response=response, content=content)
    if response["finish_reason"] == "length":
        failed = "length"
    elif nonblank(message.get("refusal")):
        failed = "refusal"
    elif response["finish_reason"] != "stop":
        failed = f"finish_{response['finish_reason']}"
    elif not nonblank(content):
        failed = "empty_content"
    if failed:
        return Outcome("judge_failure", failed, status, response=response, content=content)
    try:
        judgment = json.loads(content, object_pairs_hook=unique_object)
    except ValueError:
        return Outcome("judge_failure", "invalid_json", status, response=response, content=content)
    problems = schema_problems(judge.schema, judgment)
    if not problems:
        problems = [
            f"$.{axis}.reason: expected a nonblank reason"
            for axis in AXES
            if not nonblank(judgment[axis]["reason"])
        ]
    if problems:
        return Outcome(
            "judge_failure",
            "schema_invalid",
            status,
            response=response,
            content=content,
            schema_errors=tuple(problems),
        )
    return Outcome("ok", None, status, response=response, judgment=judgment, content=content)


class Cache:
    def __init__(self, root, credential=None):
        self.credential = credential
        self.root = root
        self.entries = root / "entries"
        self.attempts = root / "attempts.jsonl"
        self.runs = root / "runs"
        self.quota = root / "quota.json"
        self.lock = threading.Lock()

    def entry(self, key):
        path = self.entries / f"{key}.json"
        if not path.is_file():
            return None
        entry = json.loads(path.read_bytes())
        if entry.get("key") != key or entry.get("cache_format") != CACHE_FORMAT:
            raise ValueError(f"Corrupt judge cache entry: {path}")
        return entry

    def save(self, path, record):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(self.serialize(record, indent=1), encoding="utf-8")
        os.replace(temporary, path)

    def serialize(self, record, *, indent=None):
        return json.dumps(redact(record, self.credential), ensure_ascii=False, indent=indent)

    def put(self, entry):
        self.save(self.entries / f"{entry['key']}.json", entry)

    def log(self, record):
        line = (self.serialize(record) + "\n").encode()
        with self.lock:
            self.root.mkdir(parents=True, exist_ok=True)
            with self.attempts.open("ab") as stream:
                if stream.tell() and self._last_byte() != b"\n":
                    stream.write(b"\n")
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())

    def _last_byte(self):
        with self.attempts.open("rb") as stream:
            stream.seek(-1, os.SEEK_END)
            return stream.read(1)

    def save_run(self, record):
        self.save(self.runs / f"{record['run_id']}.json", record)

    def resume_deadline(self):
        return json.loads(self.quota.read_bytes())["resume_at"] if self.quota.is_file() else None


def judgments(cache_root, judge, items):
    cache = Cache(cache_root)
    result = {}
    for item in items:
        slots = result[item["blind_id"]] = {}
        for slot in SLOTS:
            entry = cache.entry(judge.key(item, slot))
            if entry is not None and (
                entry["slot"] != slot
                or entry["blind_id"] != item["blind_id"]
                or entry["key_material"] != judge.key_material(item, slot)
                or entry["status"] not in ("ok", "judge_failure")
            ):
                raise ValueError(f"Judge cache entry does not match {item['blind_id']}/{slot}")
            slots[slot] = entry
        ids = [slots[s]["response_id"] for s in SLOTS if slots[s] is not None]
        if len(ids) == 2 and ids[0] == ids[1]:
            raise ValueError(f"Judge slots A and B share response id: {item['blind_id']}")
    return result


def percentiles(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"n": 0, "p50": None, "p95": None, "max": None}

    def quantile(q):
        p = (len(values) - 1) * q
        lo, hi = math.floor(p), math.ceil(p)
        return values[lo] + (values[hi] - values[lo]) * (p - lo)

    return {"n": len(values), "p50": quantile(0.5), "p95": quantile(0.95), "max": values[-1]}


def evaluation_state(pending, failures):
    settled = pending == 0
    return {
        "slots_settled": settled,
        "complete_quality_evaluation": settled and failures == 0,
        "status": "incomplete"
        if not settled
        else "settled_with_failures"
        if failures
        else "complete",
        "pending_calls": pending,
        "terminal_judge_failures": failures,
    }


def call_summary(cache_root, found, protocol_hash, pack_hash):
    entries = [entry for slots in found.values() for entry in slots.values() if entry]
    usage = [entry.get("usage") or {} for entry in entries]
    runs = []
    for path in sorted((cache_root / "runs").glob("*.json")):
        run = json.loads(path.read_bytes())
        if (
            run.get("cache_format") == CACHE_FORMAT
            and run.get("protocol_sha256") == protocol_hash
            and run.get("pack_sha256") == pack_hash
        ):
            runs.append(
                {
                    key: run.get(key)
                    for key in (
                        "run_id",
                        "utc_started",
                        "utc_finished",
                        "status",
                        "slots_settled",
                        "complete_quality_evaluation",
                        "pending_calls",
                        "terminal_judge_failures",
                        "stop",
                        "http_attempts",
                    )
                }
            )
    def money(usage):
        value = usage.get("cost")
        return float(value) if isinstance(value, (int, float)) else 0.0

    return {
        "required_calls": len(found) * len(SLOTS),
        "ok": sum(entry["status"] == "ok" for entry in entries),
        "judge_failures": dict(
            Counter(e["failure_class"] for e in entries if e["status"] == "judge_failure")
        ),
        "pending": sum(entry is None for slots in found.values() for entry in slots.values()),
        "actual_routes": dict(
            Counter(f"{e.get('actual_provider')} | {e.get('actual_model')}" for e in entries)
        ),
        "finish_reasons": dict(Counter(str(e.get("finish_reason")) for e in entries)),
        "spend_usd": round(sum(money(u) for u in usage), 6),
        "reported_cost_entries": sum(isinstance(u.get("cost"), (int, float)) for u in usage),
        "completion_tokens": percentiles([u.get("completion_tokens") for u in usage]),
        "reasoning_tokens": percentiles(
            [(u.get("completion_tokens_details") or {}).get("reasoning_tokens") for u in usage]
        ),
        "prompt_tokens": percentiles([u.get("prompt_tokens") for u in usage]),
        "latency_ms": percentiles([e.get("latency_ms") for e in entries]),
        "runs": runs,
    }


class HttpTransport:
    def __init__(self, api_key=None):
        self.api_key = api_key

    def _send(self, request):
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
                return response.status, dict(response.headers.items()), response.read()
        except urllib.error.HTTPError as error:
            return error.code, dict(error.headers.items()), error.read()

    def _headers(self, authorized):
        headers = {"Accept": "application/json"}
        if authorized:
            if not self.api_key:
                raise ValueError("OPENROUTER_API_KEY is required")
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def get(self, url, *, authorized=False):
        return self._send(urllib.request.Request(url, headers=self._headers(authorized)))

    def post(self, url, body):
        headers = {**self._headers(True), "Content-Type": "application/json"}
        return self._send(urllib.request.Request(url, data=body, headers=headers, method="POST"))


def metadata_get(transport, url, *, authorized=False):
    status, headers, body = transport.get(url, authorized=authorized)
    if status != 200:
        raise ValueError(f"Metadata request failed with HTTP {status}: {url}")
    return json.loads(body)["data"], headers


def key_metadata(transport):
    key, headers = metadata_get(transport, KEY_URL, authorized=True)
    return {
        name: key.get(name)
        for name in ("is_free_tier", "limit", "limit_remaining", "free_model_daily_requests")
    }, headers


def snapshot(transport, model_id):
    models, _ = metadata_get(transport, MODELS_URL)
    model = next((entry for entry in models if entry.get("id") == model_id), None)
    endpoints, _ = metadata_get(transport, f"{MODELS_URL}/{model_id}/endpoints")
    result = {"utc": utc(), "model": model, "endpoints": endpoints}
    if getattr(transport, "api_key", None):
        result["key"], headers = key_metadata(transport)
        result["key_rate_limit_headers"] = {
            k.lower(): v
            for k, v in headers.items()
            if k.lower()
            in ("retry-after", "x-ratelimit-reset", "x-ratelimit-limit", "x-ratelimit-remaining")
        }
    return result


def daily_quota(key):
    quota = (key or {}).get("free_model_daily_requests")
    return quota if isinstance(quota, dict) else {}


def quota_deadline(resume_at, now):
    return (max(now, resume_at) if resume_at is not None else now + 3600) + RESET_MARGIN_S


def quota_window(timestamp):
    return datetime.datetime.fromtimestamp(timestamp, datetime.UTC).date()


def snapshot_problems(metadata, judge):
    model = metadata.get("model") or {}
    problems = []
    if not model:
        return [f"model {judge.model} not found in model catalog"]
    if model.get("canonical_slug") != judge.canonical_slug:
        problems.append(
            f"canonical slug {model.get('canonical_slug')!r} != frozen {judge.canonical_slug!r}"
        )
    effort = judge.reasoning["effort"]
    if effort not in ((model.get("reasoning") or {}).get("supported_efforts") or ()):
        problems.append(f"model does not advertise reasoning effort {effort}")
    allowed = {name.lower() for name in judge.provider["only"]}
    endpoints = (metadata.get("endpoints") or {}).get("endpoints", ()) or ()

    def matches(endpoint):
        tag = str(endpoint.get("tag") or "").lower()
        provider_name = str(endpoint.get("provider_name") or "").lower()
        return tag in allowed if tag else provider_name in allowed

    matching = [endpoint for endpoint in endpoints if matches(endpoint)]
    if not matching:
        return [*problems, f"no {judge.provider['only']} endpoint for {judge.model}"]
    for endpoint in matching:
        endpoint_name = endpoint.get("provider_name") or endpoint.get("tag")
        missing = sorted(
            set(REQUIRED_PARAMETERS) - set(endpoint.get("supported_parameters") or ())
        )
        if missing:
            problems.append(f"{endpoint_name} endpoint lacks parameters {missing}")
        limit = endpoint.get("max_completion_tokens")
        if limit is not None and limit < judge.max_tokens:
            problems.append(
                f"{endpoint_name} max_completion_tokens {limit} < frozen max_tokens {judge.max_tokens}"
            )
    return problems


class Limiter:
    def __init__(self, interval, now, sleep, cache, wait_for_reset, refresh, halt, report):
        self.interval, self.now, self.sleep = interval, now, sleep
        self.cache, self.wait_for_reset, self.refresh = cache, wait_for_reset, refresh
        self.halt, self.report = halt, report
        self.lock = threading.Lock()
        self.next_start = 0.0
        self.paused_until = 0.0
        self.quota_until = cache.resume_deadline()
        self.validated_window = None

    def pause(self, until):
        with self.lock:
            self.paused_until = max(self.paused_until, until)

    def record_quota(self, until, message):
        with self.lock:
            self._record_quota(until, message)

    def _record_quota(self, until, message):
        self.quota_until = max(self.quota_until or 0.0, until)
        self.validated_window = None
        self.cache.save(self.cache.quota, {"resume_at": self.quota_until})
        resume = utc(self.quota_until)
        if self.wait_for_reset:
            self.report(f"Daily free quota exhausted; will recheck after {resume}")
        else:
            self.halt("quota_exhausted", resume_after=resume, message=message)

    def acquire(self, stop):
        while not stop.is_set():
            with self.lock:
                if stop.is_set():
                    return None
                now = self.now()
                if self.quota_until is not None and now < self.quota_until:
                    if not self.wait_for_reset:
                        self.halt("quota_exhausted", resume_after=utc(self.quota_until))
                        return None
                    delay = self.quota_until - now
                else:
                    delay = max(self.next_start, self.paused_until) - now
                    if delay <= 0:
                        window = quota_window(now)
                        if window != self.validated_window:
                            deadline = self.refresh()
                            if deadline is not None:
                                self._record_quota(
                                    deadline, "No free requests remain on the account"
                                )
                                continue
                            if stop.is_set():
                                return None
                            self.validated_window = window
                            if self.quota_until is not None:
                                self.quota_until = None
                                self.cache.quota.unlink(missing_ok=True)
                            continue
                        self.next_start = now + self.interval
                        return window
            self.sleep(delay)


def run(
    protocol_path,
    review,
    cache_root,
    *,
    transport,
    max_calls=None,
    concurrency=1,
    wait_for_reset=False,
    now=time.time,
    sleep=None,
    interval=MIN_INTERVAL_S,
    report=print,
):
    raw = protocol_path.read_bytes()
    protocol = json.loads(raw)
    if protocol.get("schema_version") != 3:
        raise ValueError("The judge runner requires a version 3 protocol")
    judge = load_judge(protocol, protocol_path.parent)
    header, items = read_pack(review, digest(raw))
    credential = getattr(transport, "api_key", None)
    cache = Cache(cache_root, credential)
    stop = threading.Event()
    sleep = sleep or stop.wait
    record = {
        "run_id": f"{datetime.datetime.now(datetime.UTC):%Y%m%dT%H%M%S%fZ}-{os.getpid()}",
        "utc_started": utc(now()),
        "status": "running",
        "cache_format": CACHE_FORMAT,
        "protocol_sha256": digest(raw),
        "pack_sha256": header["pack_sha256"],
        "judge": {**judge.settings, "hashes": judge.hashes},
        "max_calls": max_calls,
        "concurrency": concurrency,
        "wait_for_reset": wait_for_reset,
        "http_attempts": 0,
        "outcomes": {},
        "stop": None,
    }
    lock = cache_root / "runner.lock"
    cache_root.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise ValueError(
            f"Another judge run holds {lock}; delete it only if no runner is active"
        ) from None
    os.write(descriptor, f"{record['run_id']}\n".encode())
    os.close(descriptor)
    outcomes, state_lock = Counter(), threading.Lock()

    def halt(reason, **detail):
        with state_lock:
            if record["stop"] is None:
                record["stop"] = {"reason": reason, **detail}
        stop.set()

    try:
        quota = {}

        def refresh():
            nonlocal quota
            try:
                metadata = snapshot(transport, judge.model)
            except (OSError, http.client.HTTPException, ValueError, KeyError) as error:
                halt("metadata_unavailable", message=f"{type(error).__name__}: {error}")
                return None
            if "snapshot" not in record:
                record["snapshot"] = metadata
            else:
                record.setdefault("reset_snapshots", []).append(metadata)
            cache.save_run(record)
            if problems := snapshot_problems(metadata, judge):
                halt("blocked", problems=problems)
                return None
            quota = daily_quota(metadata.get("key"))
            if number(quota.get("remaining")) == 0:
                current_time = now()
                return quota_deadline(
                    wait_hint(metadata["key_rate_limit_headers"], current_time), current_time
                )
            return None

        todo = [
            (item, slot)
            for item in sorted(items, key=lambda i: i["blind_id"])
            for slot in SLOTS
            if cache.entry(judge.key(item, slot)) is None
        ]
        record["pending_before"] = len(todo)
        cache.save_run(record)
        limiter = Limiter(interval, now, sleep, cache, wait_for_reset, refresh, halt, report)
        queue, queue_lock = iter(todo), threading.Lock()

        def take_call():
            with state_lock:
                if stop.is_set():
                    return False
                budget_exhausted = max_calls is not None and record["http_attempts"] >= max_calls
                if not budget_exhausted:
                    record["http_attempts"] += 1
            if budget_exhausted:
                halt("call_budget", max_calls=max_calls)
                return False
            return True

        def judge_one(item, slot):
            key = judge.key(item, slot)
            body = canonical(judge.request(item))
            retries = 0
            while (window := limiter.acquire(stop)) is not None:
                started = now()
                if quota_window(started) != window:
                    continue
                if not take_call():
                    return
                try:
                    status, headers, payload = transport.post(judge.endpoint, body)
                except (OSError, http.client.HTTPException) as error:
                    outcome = Outcome("transient", "network_error", message=type(error).__name__)
                else:
                    current_time = now()
                    outcome = classify(status, headers, payload, judge, current_time, quota)
                    if outcome.kind == "rate_limit" and credential:
                        try:
                            key_info, key_headers = key_metadata(transport)
                        except OSError, http.client.HTTPException, ValueError:
                            pass
                        else:
                            outcome = classify(
                                status, headers, payload, judge, current_time, daily_quota(key_info)
                            )
                            if outcome.kind == "quota" and outcome.resume_at is None:
                                outcome.resume_at = wait_hint(
                                    {k.lower(): v for k, v in key_headers.items()}, current_time
                                )
                resume = None
                if outcome.kind == "quota":
                    resume = quota_deadline(outcome.resume_at, now())
                    limiter.record_quota(resume, outcome.message)
                latency_ms = (now() - started) * 1000
                response = outcome.response or {}
                cache.log(
                    {
                        "utc": utc(),
                        "run_id": record["run_id"],
                        "key": key,
                        "blind_id": item["blind_id"],
                        "slot": slot,
                        "kind": outcome.kind,
                        "failure_class": outcome.failure_class,
                        "http_status": outcome.http_status,
                        "message": outcome.message,
                        "resume_after": utc(resume) if resume is not None else None,
                        "response_id": response.get("id"),
                        "actual_provider": response.get("provider"),
                        "actual_model": response.get("model"),
                        "finish_reason": response.get("finish_reason"),
                        "usage": response.get("usage"),
                        "latency_ms": latency_ms,
                    }
                )
                with state_lock:
                    outcomes[outcome.failure_class or outcome.kind] += 1
                if outcome.kind in ("ok", "judge_failure"):
                    cache.put(
                        {
                            "cache_format": CACHE_FORMAT,
                            "key": key,
                            "key_material": judge.key_material(item, slot),
                            "blind_id": item["blind_id"],
                            "slot": slot,
                            "status": outcome.kind,
                            "failure_class": outcome.failure_class,
                            "judgment": outcome.judgment,
                            "content": outcome.content,
                            "schema_errors": list(outcome.schema_errors),
                            "reasoning_summary": response.get("reasoning_summary"),
                            "response_id": response.get("id"),
                            "actual_provider": response.get("provider"),
                            "actual_model": response.get("model"),
                            "finish_reason": response.get("finish_reason"),
                            "native_finish_reason": response.get("native_finish_reason"),
                            "usage": response.get("usage"),
                            "http_status": outcome.http_status,
                            "latency_ms": latency_ms,
                            "utc": utc(),
                            "run_id": record["run_id"],
                        }
                    )
                    report(
                        redact(
                            f"{item['blind_id'][:12]} {slot} {outcome.failure_class or 'ok'}",
                            credential,
                        )
                    )
                    return
                if outcome.kind == "quota":
                    retries = 0
                    continue
                if outcome.kind in ("blocked", "wrong_route"):
                    halt(outcome.kind, http_status=outcome.http_status, message=outcome.message)
                    return
                retries += 1
                if retries >= RETRY_LIMIT:
                    halt(
                        "retries_exhausted",
                        failure_class=outcome.failure_class,
                        message=outcome.message,
                    )
                    return
                fallback = now() + BACKOFF_S[min(retries, len(BACKOFF_S)) - 1]
                limiter.pause(max(outcome.resume_at or 0, fallback))

        def worker():
            while not stop.is_set():
                with queue_lock:
                    task = next(queue, None)
                if task is None:
                    return
                judge_one(*task)

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(worker) for _ in range(concurrency)]
            try:
                while not all(f.done() for f in futures):
                    wait_futures(futures, timeout=1)
            except KeyboardInterrupt:
                halt("interrupted")
                report("Interrupted; waiting for in-flight calls to finish")
                wait_futures(futures)
            for future in futures:
                future.result()
    except BaseException as error:
        halt("error", message=f"{type(error).__name__}: {error}")
        raise
    finally:
        try:
            slot_counts = Counter(
                entry["status"] if entry is not None else "pending"
                for slots in judgments(cache_root, judge, items).values()
                for entry in slots.values()
            )
            record.update(
                outcomes=dict(outcomes),
                pending_after=slot_counts["pending"],
                utc_finished=utc(now()),
                **evaluation_state(slot_counts["pending"], slot_counts["judge_failure"]),
            )
            cache.save_run(record)
        finally:
            lock.unlink(missing_ok=True)
    return redact(record, credential)


def freeze(template_path, output):
    if output.exists():
        raise ValueError(f"Refusing to overwrite a frozen protocol: {output}")
    protocol = json.loads(template_path.read_bytes())
    if protocol.get("schema_version") != 3:
        raise ValueError("Only version 3 protocol templates can be frozen")
    root = output.parent

    def bind(spec):
        if set(spec) - {"path", "sha256"} or not nonblank(spec.get("path")):
            raise ValueError(f"Invalid file reference in template: {spec}")
        return {"path": spec["path"], "sha256": digest((root / spec["path"]).read_bytes())}

    protocol["manifests"] = {lang: bind(spec) for lang, spec in protocol["manifests"].items()}
    protocol["execution"]["model_config"] = bind(protocol["execution"]["model_config"])
    protocol["cards"] = bind(protocol["cards"])
    for name in ("prompt", "rubric", "response_schema"):
        protocol["judge"][name] = bind(protocol["judge"][name])
    load_judge(protocol, root)
    output.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="OpenRouter ASR quality judge (protocol v3)")
    commands = parser.add_subparsers(dest="command", required=True)
    frozen = commands.add_parser("freeze", help="Bind a protocol template to round files")
    frozen.add_argument("--template", type=Path, required=True)
    frozen.add_argument("--output", type=Path, required=True)
    metadata = commands.add_parser("snapshot", help="Save model, endpoint and quota metadata")
    metadata.add_argument("--protocol", type=Path, required=True)
    metadata.add_argument("--output", type=Path, required=True)
    runner = commands.add_parser("run", help="Obtain missing A/B judgments for a blind pack")
    runner.add_argument("--protocol", type=Path, required=True)
    runner.add_argument("--review", type=Path, required=True)
    runner.add_argument("--cache", type=Path, required=True)
    runner.add_argument("--max-calls", type=int)
    runner.add_argument("--concurrency", type=int, default=1, choices=range(1, 5))
    runner.add_argument("--wait-for-reset", action="store_true")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.template, args.output)
        print(args.output.as_posix())
        return
    transport = HttpTransport(os.environ.get("OPENROUTER_API_KEY", "").strip() or None)
    if args.command == "snapshot":
        if args.output.exists():
            raise SystemExit(f"Refusing to overwrite {args.output}")
        protocol = json.loads(args.protocol.read_bytes())
        judge = load_judge(protocol, args.protocol.parent)
        result = snapshot(transport, judge.model)
        result["problems"] = snapshot_problems(result, judge)
        result = redact(result, transport.api_key)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result["problems"]))
        sys.exit(1 if result["problems"] else 0)
    if transport.api_key is None:
        raise SystemExit("OPENROUTER_API_KEY is required")
    record = run(
        args.protocol,
        args.review,
        args.cache,
        transport=transport,
        max_calls=args.max_calls,
        concurrency=args.concurrency,
        wait_for_reset=args.wait_for_reset,
    )
    print(
        json.dumps(
            {
                k: record.get(k)
                for k in (
                    "run_id",
                    "status",
                    "slots_settled",
                    "complete_quality_evaluation",
                    "terminal_judge_failures",
                    "stop",
                    "http_attempts",
                    "outcomes",
                    "pending_before",
                    "pending_after",
                )
            }
        )
    )
    sys.exit({"complete": 0, "incomplete": 3, "settled_with_failures": 4}[record["status"]])


if __name__ == "__main__":
    main()
