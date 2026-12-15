from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from pathlib import Path

from puripuly_heart.app.wiring.wiring_secrets_factory import create_secret_store
from puripuly_heart.config.paths import default_settings_path
from puripuly_heart.config.photo_server import (
    photo_endpoint,
    validate_photo_extra_body,
)
from puripuly_heart.config.settings_vnext.facade import load_vnext_settings
from puripuly_heart.config.settings_vnext.schema import PhotoIntent, SecretsIntent
from puripuly_heart.core.chatgpt.session import ChatGptSession
from puripuly_heart.core.photo.coordinates import inferred_coordinates
from puripuly_heart.core.photo.protocol import (
    GEMINI_PHOTO_PRIMARY_MODEL,
    PhotoProviderError,
    PhotoRequestSent,
    PhotoStreamCompleted,
    PhotoTextDelta,
)
from puripuly_heart.providers.photo import (
    GooglePhotoConnection,
    LunaPhotoConnection,
    OpenAIPhotoConnection,
)
from puripuly_heart.providers.photo_custom import CustomPhotoConnection, PhotoChatClient

from .common import (
    LEDGER_PATH,
    load_round_study,
    load_selection,
    prepare_capture_photo,
    safe_arm_name,
    safe_case_id,
    sha256_file,
    write_json,
)


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    def __init__(self, path: Path, max_requests: int) -> None:
        if type(max_requests) is not int or max_requests < 0:
            raise ValueError("max_requests must be a non-negative integer")
        self.path = Path(path)
        self.max_requests = max_requests

    def events(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def starts(self) -> list[dict]:
        return [event for event in self.events() if event.get("event") == "start"]

    def count(self) -> int:
        return len(self.starts())

    def started_keys(self) -> set[tuple[str, str]]:
        return {(str(event["arm"]), str(event["case"])) for event in self.starts()}

    def _append(self, event: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def reserve(self, arm: str, case: str) -> int:
        events = self.events()
        starts = [event for event in events if event.get("event") == "start"]
        if len(starts) >= self.max_requests:
            raise BudgetExceeded(
                f"request budget exhausted: {len(starts)} of {self.max_requests} used"
            )
        if any(event.get("arm") == arm and event.get("case") == case for event in starts):
            raise ValueError(f"request already started for arm {arm} case {case}")
        request_id = max((int(event.get("request_id", 0)) for event in events), default=0) + 1
        self._append(
            {
                "event": "start",
                "request_id": request_id,
                "arm": arm,
                "case": case,
                "time": time.time(),
            }
        )
        return request_id

    def finish(
        self,
        request_id: int,
        arm: str,
        case: str,
        *,
        status: str,
        error_code: str | None = None,
    ) -> None:
        event = {
            "event": "finish",
            "request_id": request_id,
            "arm": arm,
            "case": case,
            "status": status,
            "time": time.time(),
        }
        if error_code is not None:
            event["error_code"] = error_code
        self._append(event)


def _app_access():
    settings_path = default_settings_path()
    settings = None
    if settings_path.is_file():
        with contextlib.suppress(Exception):
            loaded = load_vnext_settings(settings_path)
            if loaded.ok and loaded.settings is not None:
                settings = loaded.settings
    secrets_intent = settings.intent.secrets if settings is not None else SecretsIntent()
    photo_intent = settings.intent.photo if settings is not None else PhotoIntent()
    store = create_secret_store(secrets_intent, config_path=settings_path)
    return store, photo_intent


def _prompt_options(arm: dict) -> tuple[bool, bool]:
    prompt = arm.get("prompt", {})
    return bool(prompt.get("layout", True)), bool(prompt.get("font", True))


def _prepare_arms(arms: dict, store, photo_intent) -> dict:
    contexts = {}
    for name, arm in arms.items():
        safe_arm_name(name)
        provider = arm.get("provider")
        layout, font = _prompt_options(arm)
        context = {"provider": provider, "layout": layout, "font": font}
        if provider == "gemini":
            key = store.get("gemini_api_key")
            if not key:
                raise ValueError("gemini_api_key is missing from the app credential store")
            context.update(key=key, model=arm.get("model") or GEMINI_PHOTO_PRIMARY_MODEL)
        elif provider == "openai":
            key = store.get("openai_api_key")
            if not key:
                raise ValueError("openai_api_key is missing from the app credential store")
            model = arm.get("model") or "gpt-6-luna"
            if model != "gpt-6-luna":
                raise ValueError("openai photo provider only supports gpt-6-luna")
            context.update(key=key, model=model)
        elif provider == "luna":
            session = ChatGptSession(secret_store=lambda: store)
            if session.status().signed_in is not True:
                raise ValueError("ChatGPT session is not signed in")
            model = arm.get("model") or "gpt-6-luna"
            if model != "gpt-6-luna":
                raise ValueError("luna photo provider only supports gpt-6-luna")
            context.update(session=session, model=model)
        elif provider == "custom":
            key = store.get("photo_api_key") or ""
            base_url = arm.get("base_url", photo_intent.base_url)
            model = arm.get("model", photo_intent.model)
            extra_body = arm.get("extra_body", photo_intent.extra_body)
            if not isinstance(model, str) or not model.strip():
                raise ValueError(f"arm {name} requires a custom model")
            coordinates = arm.get("coordinates", photo_intent.coordinates)
            if coordinates == "auto":
                coordinates = inferred_coordinates(model)
            if coordinates not in ("normalized_xyxy", "normalized_yxyx", "pixel_xyxy"):
                raise ValueError(f"arm {name} requires explicit custom coordinates")
            endpoint = photo_endpoint(base_url)
            validate_photo_extra_body(extra_body)
            context.update(
                key=key,
                model=model,
                endpoint=endpoint,
                extra_body=extra_body,
                coordinates=coordinates,
            )
        else:
            raise ValueError(f"unsupported provider: {provider!r}")
        contexts[name] = context
    return contexts


def make_connection(context: dict):
    provider = context["provider"]
    layout = context["layout"]
    font = context["font"]
    if provider == "gemini":
        return GooglePhotoConnection(
            context["key"], model=context["model"], layout=layout, font=font
        )
    if provider == "openai":
        return OpenAIPhotoConnection(context["key"], layout=layout, font=font)
    if provider == "luna":
        return LunaPhotoConnection(
            context["session"], model=context["model"], layout=layout, font=font
        )
    if provider == "custom":

        async def coordinates() -> str:
            return context["coordinates"]

        client = PhotoChatClient(
            context["endpoint"],
            context["model"],
            context["key"],
            context["extra_body"],
        )
        return CustomPhotoConnection(client, coordinates, layout=layout, font=font)
    raise ValueError(f"unsupported provider: {provider!r}")


async def _capture_one(
    ledger: Ledger,
    request_id: int,
    arm_name: str,
    context: dict,
    case: dict,
    prepared,
    raw_path: Path,
) -> dict:
    connection = None
    sent_t = None
    coordinates = None
    deltas = []
    usage = {}
    model = None
    completed_t = None
    status = "completed"
    error_code = None
    raise_error: BaseException | None = None
    try:
        connection = make_connection(context)
        await connection.preopen()
        async with contextlib.aclosing(
            connection.stream(prepared, case["target_language"])
        ) as stream:
            async for event in stream:
                now = time.monotonic()
                if isinstance(event, PhotoRequestSent):
                    if sent_t is not None:
                        raise PhotoProviderError("photo_send_contract", retryable=False)
                    sent_t = event.monotonic_time
                    coordinates = event.coordinates
                elif isinstance(event, PhotoTextDelta):
                    deltas.append({"t": now, "text": event.text})
                elif isinstance(event, PhotoStreamCompleted):
                    if completed_t is not None:
                        raise PhotoProviderError("photo_stream_contract", retryable=False)
                    usage = event.usage if isinstance(event.usage, dict) else {}
                    model = event.model
                    completed_t = now
                else:
                    raise PhotoProviderError("photo_stream_contract", retryable=False)
        if completed_t is None:
            status = "failed"
            error_code = "photo_stream_incomplete"
    except asyncio.CancelledError:
        status = "cancelled"
        error_code = "photo_request_cancelled"
        raise_error = asyncio.CancelledError()
    except KeyboardInterrupt:
        status = "cancelled"
        error_code = "photo_request_cancelled"
        raise_error = KeyboardInterrupt()
    except PhotoProviderError as exc:
        status = "failed"
        error_code = exc.code
    except Exception:
        status = "failed"
        error_code = "photo_request_failed"
    finished_t = completed_t if completed_t is not None else time.monotonic()
    raw = {
        "arm": arm_name,
        "case": case["id"],
        "provider": context["provider"],
        "requested_model": context["model"],
        "target_language": case["target_language"],
        "google": context["provider"] == "gemini",
        "coordinates": coordinates,
        "sent_t": sent_t,
        "finished_t": finished_t,
        "status": status,
        "error_code": error_code,
        "usage": usage,
        "model": model,
        "deltas": deltas,
    }
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("x", encoding="utf-8") as stream:
        json.dump(raw, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    ledger.finish(
        request_id,
        arm_name,
        case["id"],
        status=status,
        error_code=error_code,
    )
    if connection is not None:
        with contextlib.suppress(BaseException):
            await connection.close()
    if raise_error is not None:
        raise raise_error
    return raw


def capture_round(
    round_dir: Path,
    *,
    max_requests: int,
    arms: list[str] | None = None,
    case_ids: list[str] | None = None,
) -> dict:
    round_dir = Path(round_dir)
    selection = load_selection(round_dir)
    study = load_round_study(round_dir)
    configured_arms = study.get("arms") or {}
    if not configured_arms:
        raise ValueError("study has no capture arms")
    selected_arms = arms or list(configured_arms)
    for name in selected_arms:
        if name not in configured_arms:
            raise ValueError(f"unknown arm: {name}")
    cases = selection["selected"]
    if case_ids:
        wanted = {safe_case_id(case_id) for case_id in case_ids}
        missing_cases = sorted(wanted - {case["id"] for case in cases})
        if missing_cases:
            raise ValueError(f"unselected case ids: {', '.join(missing_cases)}")
        cases = [case for case in cases if case["id"] in wanted]
    for case in cases:
        if not Path(case["path"]).is_file():
            raise FileNotFoundError(f"selected photo missing: {case['id']}")
        if sha256_file(Path(case["path"])) != case["sha256"]:
            raise ValueError(f"selected photo hash mismatch: {case['id']}")
    store, photo_intent = _app_access()
    arm_configs = {name: configured_arms[name] for name in selected_arms}
    contexts = _prepare_arms(arm_configs, store, photo_intent)
    ledger_path = round_dir / LEDGER_PATH
    ledger = Ledger(ledger_path, max_requests)
    existing = ledger.events()
    starts = {
        (str(event["arm"]), str(event["case"]))
        for event in existing
        if event.get("event") == "start"
    }
    missing = []
    for arm_name in selected_arms:
        for case in cases:
            raw_path = round_dir / "capture" / "arms" / arm_name / f"{case['id']}.json"
            if raw_path.exists():
                continue
            if (arm_name, case["id"]) in starts:
                raise RuntimeError(
                    f"unfinished request in ledger for arm {arm_name} case {case['id']}; refusing automatic retry"
                )
            missing.append((arm_name, case, raw_path))
    if ledger.count() + len(missing) > max_requests:
        raise BudgetExceeded(
            f"planned requests {ledger.count() + len(missing)} exceed max {max_requests}"
        )
    prepared_cache: dict[str, object] = {}
    sent = 0
    cancelled = False
    for arm_name, case, raw_path in missing:
        prepared = prepared_cache.get(case["id"])
        if prepared is None:
            prepared = prepare_capture_photo(Path(case["path"]), case["width"], case["height"])
            prepared_cache[case["id"]] = prepared
        request_id = ledger.reserve(arm_name, case["id"])
        sent += 1
        try:
            asyncio.run(
                _capture_one(
                    ledger,
                    request_id,
                    arm_name,
                    contexts[arm_name],
                    case,
                    prepared,
                    raw_path,
                )
            )
        except KeyboardInterrupt, asyncio.CancelledError:
            cancelled = True
            break
    records = []
    for arm_name in selected_arms:
        for case in cases:
            raw_path = round_dir / "capture" / "arms" / arm_name / f"{case['id']}.json"
            if raw_path.exists():
                raw = json.loads(raw_path.read_text(encoding="utf-8"))
                records.append(
                    {
                        "arm": arm_name,
                        "case": case["id"],
                        "status": raw.get("status"),
                        "error_code": raw.get("error_code"),
                    }
                )
    summary = {
        "requests_sent": sent,
        "cancelled": cancelled,
        "completed": sum(1 for row in records if row["status"] == "completed"),
        "failed": sum(1 for row in records if row["status"] == "failed"),
        "cancelled_requests": sum(1 for row in records if row["status"] == "cancelled"),
        "ledger_requests": ledger.count(),
        "max_requests": max_requests,
    }
    summary_path = round_dir / "capture" / "summary.json"
    write_json(summary_path, summary)
    return summary
