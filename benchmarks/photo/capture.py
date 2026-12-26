from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .common import (
    LEDGER_PATH,
    SendPhoto,
    ledger_budget,
    load_round_study,
    load_selection,
    prepare_capture_photo,
    prepared_jpeg_sha256,
    read_json,
    safe_arm_name,
    safe_case_id,
    sha256_file,
    validate_google_arm_options,
    write_json,
)
from .core import Core, CoreError
from .profiles import wording
from .select import prompt_options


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


def _env_api_key(env_name: str | None, label: str) -> str | None:
    if env_name is None:
        return None
    if (
        not isinstance(env_name, str)
        or not env_name.strip()
        or "=" in env_name
        or "\x00" in env_name
    ):
        raise ValueError(f"{label} key environment variable name is invalid")
    value = os.environ.get(env_name)
    if value is None or not value.strip():
        raise ValueError(f"{label} key environment variable {env_name!r} is missing or empty")
    return value.strip()


def _existing_send_digests(round_dir: Path, case_id: str) -> set[str]:
    arms_dir = Path(round_dir) / "capture" / "arms"
    if not arms_dir.is_dir():
        return set()
    digests = set()
    for arm_dir in arms_dir.iterdir():
        if not arm_dir.is_dir():
            continue
        raw_path = arm_dir / f"{case_id}.json"
        if not raw_path.is_file():
            continue
        try:
            raw = read_json(raw_path)
        except OSError, ValueError:
            continue
        if isinstance(raw, dict):
            digest = raw.get("send_jpeg_sha256")
            if isinstance(digest, str) and digest:
                digests.add(digest)
    return digests


def _prepare_arms(
    core: Core,
    arms: dict,
    *,
    gemini_key_env: str | None = None,
    openai_key_env: str | None = None,
) -> dict:
    """The model each arm asks; the core holds the services and their keys from here on."""
    key_env = {"gemini": gemini_key_env, "openai": openai_key_env}
    contract: dict = {}
    contexts = {}
    for name, arm in arms.items():
        safe_arm_name(name)
        if not isinstance(arm, dict):
            raise ValueError(f"arm {name!r} must be an object")
        provider = arm.get("provider")
        thinking_level, media_resolution = validate_google_arm_options(name, provider, arm)
        prompt = prompt_options(name, arm)
        profile = prompt.get("profile", "current")
        if profile != "current" and not contract:
            contract = core.ask("prompt")["contract"]
        try:
            ready = core.ask(
                "prepare",
                arm=name,
                provider=provider,
                model=arm.get("model"),
                key_env=key_env.get(provider),
                base_url=arm.get("base_url"),
                extra_body=arm.get("extra_body"),
                coordinates=arm.get("coordinates"),
                layout=prompt["layout"],
                font=prompt["font"],
                thinking_level=thinking_level,
                media_resolution=media_resolution,
                **wording(profile, contract),
            )
        except CoreError as error:
            raise ValueError(f"arm {name!r} cannot be used: {error.code}") from None
        contexts[name] = {"provider": provider, "model": ready["model"]}
    return contexts


def _capture_one(
    core: Core,
    ledger: Ledger,
    request_id: int,
    arm_name: str,
    context: dict,
    case: dict,
    prepared: SendPhoto,
    send_digest: str,
    raw_path: Path,
) -> None:
    sent_t = None
    finished_t = None
    coordinates = None
    deltas = []
    usage = {}
    model = None
    status = "failed"
    error_code = None
    ended: BaseException | None = None
    try:
        core.say(
            "ask",
            arm=arm_name,
            jpeg=prepared.jpeg_base64,
            size=prepared.size,
            language=case["target_language"],
        )
        while finished_t is None:
            event = core.hear()
            match event["event"]:
                case "sent":
                    sent_t = event["at"]
                    coordinates = event["coordinates"]
                case "text":
                    deltas.append({"t": event["at"], "text": event["text"]})
                case "finished":
                    status = "completed"
                    usage = event["usage"]
                    model = event["model"]
                    finished_t = event["at"]
                case "failed":
                    error_code = event["code"]
                    finished_t = event["at"]
    except KeyboardInterrupt as interrupted:
        status = "cancelled"
        error_code = "photo_request_cancelled"
        ended = interrupted
        core.terminate()
    except CoreError as error:
        error_code = "photo_request_failed"
        ended = error
    raw = {
        "arm": arm_name,
        "case": case["id"],
        "provider": context["provider"],
        "requested_model": context["model"],
        "target_language": case["target_language"],
        "google": context["provider"] == "gemini",
        "coordinates": coordinates,
        "send_jpeg_sha256": send_digest,
        "send_size": list(prepared.send_size),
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
    if ended is not None:
        raise ended


def capture_round(
    round_dir: Path,
    *,
    max_requests: int,
    arms: list[str] | None = None,
    case_ids: list[str] | None = None,
    gemini_key_env: str | None = None,
    openai_key_env: str | None = None,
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
        arm = configured_arms[name]
        if not isinstance(arm, dict):
            raise ValueError(f"arm {name!r} must be an object")
        validate_google_arm_options(name, arm.get("provider"), arm)
    _env_api_key(gemini_key_env, "gemini")
    _env_api_key(openai_key_env, "openai")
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
    needed_cases = []
    seen_cases = set()
    for arm_name, case, raw_path in missing:
        if case["id"] not in seen_cases:
            seen_cases.add(case["id"])
            needed_cases.append(case)
    prepared_by_case: dict[str, tuple[SendPhoto, str]] = {}
    for case in needed_cases:
        prepared = prepare_capture_photo(Path(case["path"]), case["width"], case["height"])
        send_digest = prepared_jpeg_sha256(prepared)
        existing_digests = _existing_send_digests(round_dir, case["id"])
        if existing_digests and existing_digests != {send_digest}:
            raise ValueError(
                f"send JPEG digest changed for case {case['id']}; refusing to send different image bytes"
            )
        prepared_by_case[case["id"]] = (prepared, send_digest)
    sent = 0
    cancelled = False
    if missing:
        waiting = {arm_name for arm_name, _, _ in missing}
        with Core() as core:
            contexts = _prepare_arms(
                core,
                {name: configured_arms[name] for name in selected_arms if name in waiting},
                gemini_key_env=gemini_key_env,
                openai_key_env=openai_key_env,
            )
            for arm_name, case, raw_path in missing:
                prepared, send_digest = prepared_by_case[case["id"]]
                request_id = ledger.reserve(arm_name, case["id"])
                sent += 1
                try:
                    _capture_one(
                        core,
                        ledger,
                        request_id,
                        arm_name,
                        contexts[arm_name],
                        case,
                        prepared,
                        send_digest,
                        raw_path,
                    )
                except KeyboardInterrupt:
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
        "budget": ledger_budget(round_dir, study, max_requests=max_requests),
    }
    summary_path = round_dir / "capture" / "summary.json"
    write_json(summary_path, summary)
    return summary
