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
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass
from pathlib import Path

PROTOCOL_VERSION = "asr-judge-3"
BLIND_FORMAT = "asr-blind-3"
AGGREGATION = "asr-axes-1"
CACHE_FORMAT = 1
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
KEY_URL = "https://openrouter.ai/api/v1/key"
MODEL = "meta/muse-ember-1.1:free"
PROVIDER = {"only": ["meta"], "allow_fallbacks": False, "require_parameters": True}
PROVIDER_NAME = "Meta"
PROVIDER_TAG = "meta"
REASONING = {"effort": "max"}
REQUIRED_PARAMETERS = ("max_tokens", "reasoning", "response_format", "structured_outputs")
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
    def max_tokens(self):
        return self.settings["max_tokens"]

    def request(self, item):
        data = {
            key: item[key]
            for key in ("language", "reference", "reference_annotations", "hypothesis")
        }
        return {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": self.system},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False, indent=2)},
            ],
            "reasoning": REASONING,
            "provider": PROVIDER,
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
            "model": MODEL,
            "canonical_slug": self.canonical_slug,
            "endpoint": ENDPOINT,
            "provider": PROVIDER,
            "reasoning": REASONING,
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
    versions = settings.get("versions")
    fixed = {
        "protocol_version": PROTOCOL_VERSION,
        "endpoint": ENDPOINT,
        "model": MODEL,
        "provider": PROVIDER,
        "reasoning": REASONING,
        "slots": list(SLOTS),
    }
    mismatched = sorted(name for name, value in fixed.items() if settings.get(name) != value)
    if mismatched:
        raise ValueError(f"Judge settings differ from the maintained evaluator: {mismatched}")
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
    max_tokens = settings.get("max_tokens")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("Judge max_tokens must be a positive integer")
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


def header_value(headers, name):
    return {key.lower(): value for key, value in (headers or {}).items()}.get(name.lower())


def wait_hint(headers, now):
    retry_after = header_value(headers, "retry-after")
    if retry_after:
        try:
            return now + max(0.0, float(retry_after))
        except ValueError:
            parsed = email.utils.parsedate_to_datetime(retry_after)
            return parsed.timestamp() if parsed else None
    reset = header_value(headers, "x-ratelimit-reset")
    if reset:
        try:
            value = float(reset)
        except ValueError:
            return None
        return value / 1000 if value > 1e11 else value
    return None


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


def error_outcome(status, error, headers, now):
    message = str(error.get("message") or "")[:500]
    metadata = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
    merged = {**(metadata.get("headers") or {}), **(headers or {})}
    resume_at = wait_hint(merged, now)
    if status == 429:
        lowered = message.lower()
        remaining = header_value(merged, "x-ratelimit-remaining")
        daily = any(token in lowered for token in ("per-day", "per day", "daily")) or (
            remaining in ("0", 0) and resume_at is not None and resume_at - now > 300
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


def classify(status, headers, body, judge, now):
    try:
        payload = json.loads(body)
    except UnicodeDecodeError, json.JSONDecodeError:
        payload = None
    if not isinstance(payload, dict):
        if status == 200:
            return Outcome("transient", "invalid_http_body", status)
        return error_outcome(status, {}, headers, now)
    if status != 200 or isinstance(payload.get("error"), dict):
        error = payload.get("error") if isinstance(payload.get("error"), dict) else {}
        code = error.get("code") if status == 200 else status
        return error_outcome(code if type(code) is int else status, error, headers, now)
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
    if response["provider"] != PROVIDER_NAME or response["model"] not in (
        MODEL,
        judge.canonical_slug,
        f"{judge.canonical_slug}:free",
    ):
        return Outcome(
            "wrong_route",
            "wrong_route",
            status,
            f"Served by {response['provider']!r} as {response['model']!r}",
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
        judgment = json.loads(content)
    except json.JSONDecodeError:
        return Outcome("judge_failure", "invalid_json", status, response=response, content=content)
    problems = schema_problems(judge.schema, judgment)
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
    def __init__(self, root):
        self.root = root
        self.entries = root / "entries"
        self.attempts = root / "attempts.jsonl"
        self.runs = root / "runs"
        self.lock = threading.Lock()

    def entry(self, key):
        path = self.entries / f"{key}.json"
        if not path.is_file():
            return None
        entry = json.loads(path.read_bytes())
        if entry.get("key") != key or entry.get("cache_format") != CACHE_FORMAT:
            raise ValueError(f"Corrupt judge cache entry: {path}")
        return entry

    def put(self, entry):
        self.entries.mkdir(parents=True, exist_ok=True)
        path = self.entries / f"{entry['key']}.json"
        temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temporary, path)

    def log(self, record):
        line = (json.dumps(record, ensure_ascii=False) + "\n").encode()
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
        self.runs.mkdir(parents=True, exist_ok=True)
        path = self.runs / f"{record['run_id']}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temporary, path)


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


def call_summary(cache_root, found, pack_hash):
    entries = [entry for slots in found.values() for entry in slots.values() if entry]
    usage = [entry.get("usage") or {} for entry in entries]
    runs = []
    for path in sorted((cache_root / "runs").glob("*.json")):
        run = json.loads(path.read_bytes())
        if run.get("pack_sha256") == pack_hash:
            runs.append(
                {
                    key: run.get(key)
                    for key in (
                        "run_id",
                        "utc_started",
                        "utc_finished",
                        "status",
                        "stop",
                        "http_attempts",
                    )
                }
            )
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


def snapshot(transport):
    def fetch(url, authorized=False):
        status, _, body = transport.get(url, authorized=authorized)
        if status != 200:
            raise ValueError(f"Metadata request failed with HTTP {status}: {url}")
        return json.loads(body)["data"]

    models = fetch(MODELS_URL)
    model = next((entry for entry in models if entry.get("id") == MODEL), None)
    endpoints = fetch(f"{MODELS_URL}/{MODEL}/endpoints")
    result = {"utc": utc(), "model": model, "endpoints": endpoints}
    if getattr(transport, "api_key", None):
        key = fetch(KEY_URL, authorized=True)
        result["key"] = {
            name: key.get(name)
            for name in ("is_free_tier", "limit", "limit_remaining", "free_model_daily_requests")
        }
    return result


def snapshot_problems(metadata, judge):
    model = metadata.get("model") or {}
    problems = []
    if model.get("canonical_slug") != judge.canonical_slug:
        problems.append(
            f"canonical slug {model.get('canonical_slug')!r} != frozen {judge.canonical_slug!r}"
        )
    if "max" not in ((model.get("reasoning") or {}).get("supported_efforts") or ()):
        problems.append("model does not advertise reasoning effort max")
    endpoint = next(
        (
            e
            for e in (metadata.get("endpoints") or {}).get("endpoints", ())
            if e.get("provider_name") == PROVIDER_NAME and e.get("tag") == PROVIDER_TAG
        ),
        None,
    )
    if endpoint is None:
        return [*problems, f"no {PROVIDER_NAME} endpoint for {MODEL}"]
    missing = sorted(set(REQUIRED_PARAMETERS) - set(endpoint.get("supported_parameters") or ()))
    if missing:
        problems.append(f"{PROVIDER_NAME} endpoint lacks parameters {missing}")
    pricing = endpoint.get("pricing") or {}
    if any(str(pricing.get(name)) != "0" for name in ("prompt", "completion")):
        problems.append(f"{PROVIDER_NAME} endpoint is not free: {pricing}")
    limit = endpoint.get("max_completion_tokens")
    if limit is not None and limit < judge.max_tokens:
        problems.append(f"max_completion_tokens {limit} < frozen max_tokens {judge.max_tokens}")
    return problems


class Limiter:
    def __init__(self, interval, now, sleep):
        self.interval, self.now, self.sleep = interval, now, sleep
        self.lock = threading.Lock()
        self.next_start = 0.0
        self.paused_until = 0.0

    def pause(self, until):
        with self.lock:
            self.paused_until = max(self.paused_until, until)

    def acquire(self, stop):
        while not stop.is_set():
            with self.lock:
                start = max(self.next_start, self.paused_until)
                delay = start - self.now()
                if delay <= 0:
                    self.next_start = self.now() + self.interval
                    return True
            self.sleep(delay)
        return False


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
    cache = Cache(cache_root)
    stop = threading.Event()
    sleep = sleep or stop.wait
    record = {
        "run_id": f"{datetime.datetime.now(datetime.UTC):%Y%m%dT%H%M%S%fZ}-{os.getpid()}",
        "utc_started": utc(now()),
        "status": "running",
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
        metadata = snapshot(transport)
        record["snapshot"] = metadata
        problems = snapshot_problems(metadata, judge)
        todo = [
            (item, slot)
            for item in sorted(items, key=lambda i: i["blind_id"])
            for slot in SLOTS
            if cache.entry(judge.key(item, slot)) is None
        ]
        record["pending_before"] = len(todo)
        cache.save_run(record)
        if problems:
            halt("blocked", problems=problems)
            todo = []
        limiter = Limiter(interval, now, sleep)
        queue, queue_lock = iter(todo), threading.Lock()

        def take_call():
            with state_lock:
                if max_calls is not None and record["http_attempts"] >= max_calls:
                    return False
                record["http_attempts"] += 1
                return True

        def judge_one(item, slot):
            key = judge.key(item, slot)
            body = canonical(judge.request(item))
            retries = 0
            while limiter.acquire(stop):
                if not take_call():
                    halt("call_budget", max_calls=max_calls)
                    return
                started = now()
                try:
                    status, headers, payload = transport.post(ENDPOINT, body)
                except (OSError, http.client.HTTPException) as error:
                    outcome = Outcome("transient", "network_error", message=type(error).__name__)
                else:
                    outcome = classify(status, headers, payload, judge, now())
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
                    report(f"{item['blind_id'][:12]} {slot} {outcome.failure_class or 'ok'}")
                    return
                if outcome.kind == "quota":
                    resume = (outcome.resume_at or now() + 3600) + RESET_MARGIN_S
                    if not wait_for_reset:
                        halt("quota_exhausted", resume_after=utc(resume), message=outcome.message)
                        return
                    report(f"Daily free quota exhausted; waiting until {utc(resume)}")
                    limiter.pause(resume)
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
        pending = sum(cache.entry(judge.key(i, s)) is None for i in items for s in SLOTS)
        record.update(
            outcomes=dict(outcomes),
            pending_after=pending,
            utc_finished=utc(now()),
            status="complete" if pending == 0 else "incomplete",
        )
        cache.save_run(record)
        lock.unlink(missing_ok=True)
    return record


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
        result = snapshot(transport)
        result["problems"] = snapshot_problems(result, judge)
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
                    "stop",
                    "http_attempts",
                    "outcomes",
                    "pending_before",
                    "pending_after",
                )
            }
        )
    )
    sys.exit(0 if record["status"] == "complete" else 3)


if __name__ == "__main__":
    main()
