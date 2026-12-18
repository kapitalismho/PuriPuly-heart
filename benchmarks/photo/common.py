from __future__ import annotations

import base64
import contextlib
import datetime
import hashlib
import io
import json
import math
import shutil
import statistics
import time
from pathlib import Path

from puripuly_heart.core.photo.image import PreparedPhoto, send_size

WORKING_MAX_SIZE = (1920, 1080)
LEDGER_PATH = Path("capture") / "ledger.jsonl"
THINKING_LEVELS = ("minimal", "low", "medium")
MEDIA_RESOLUTIONS = ("MEDIA_RESOLUTION_HIGH", "MEDIA_RESOLUTION_ULTRA_HIGH")
TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "thinking_tokens",
    "cached_tokens",
    "cache_write_tokens",
    "total_tokens",
)
_PRICING_KEYS = frozenset({"date", "currency", "source", "models"})
_RATE_KEYS = frozenset(
    {
        "input_per_million",
        "cached_input_per_million",
        "cache_write_per_million",
        "output_per_million",
        "source",
    }
)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_digest(path: Path) -> dict:
    from PIL import Image

    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return {
            "width": rgb.width,
            "height": rgb.height,
            "sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        }


def pixel_identity(path: Path) -> tuple[tuple[int, int], str]:
    digest = image_digest(path)
    return (digest["width"], digest["height"]), digest["sha256"]


def orient_max_size(width: int, height: int, max_size: tuple[int, int] = WORKING_MAX_SIZE):
    max_width, max_height = max_size
    if (height > width) == (max_width > max_height):
        max_width, max_height = max_height, max_width
    return max_width, max_height


def fit_dimensions(width: int, height: int, max_width: int, max_height: int):
    scale = min(max_width / width, max_height / height)
    fitted_width = max(1, min(max_width, round(width * scale)))
    fitted_height = max(1, min(max_height, round(height * scale)))
    return scale, fitted_width, fitted_height


def working_size(width: int, height: int, max_size: tuple[int, int] = WORKING_MAX_SIZE):
    max_width, max_height = orient_max_size(width, height, max_size)
    _, fitted_width, fitted_height = fit_dimensions(width, height, max_width, max_height)
    return [fitted_width, fitted_height]


def send_geometry(width: int, height: int) -> dict:
    send_width, send_height = send_size(width, height)
    scale, fitted_width, fitted_height = fit_dimensions(width, height, send_width, send_height)
    return {
        "width": width,
        "height": height,
        "send_width": send_width,
        "send_height": send_height,
        "scale": scale,
        "fitted_width": fitted_width,
        "fitted_height": fitted_height,
        "offset_x": (send_width - fitted_width) // 2,
        "offset_y": (send_height - fitted_height) // 2,
    }


def prepared_for_geometry(source_path: Path, width: int, height: int) -> PreparedPhoto:
    geometry = send_geometry(width, height)
    return PreparedPhoto(
        jpeg_base64="",
        source_path=Path(source_path),
        source_width=width,
        source_height=height,
        scale=geometry["scale"],
        offset_x=geometry["offset_x"],
        offset_y=geometry["offset_y"],
        preparation_ms=0.0,
    )


def prepare_capture_photo(source_path: Path, width: int, height: int) -> PreparedPhoto:
    from PIL import Image

    geometry = send_geometry(width, height)
    with Image.open(source_path) as source:
        image = source.convert("RGB")
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        fitted = (
            image.resize(
                (geometry["fitted_width"], geometry["fitted_height"]),
                Image.Resampling.LANCZOS,
            )
            if image.size != (geometry["fitted_width"], geometry["fitted_height"])
            else image
        )
        if fitted.size == (geometry["send_width"], geometry["send_height"]):
            canvas = fitted
        else:
            canvas = Image.new(
                "RGB", (geometry["send_width"], geometry["send_height"]), (16, 18, 24)
            )
            canvas.paste(fitted, (geometry["offset_x"], geometry["offset_y"]))
    output = io.BytesIO()
    canvas.save(output, format="JPEG", quality=85)
    return PreparedPhoto(
        jpeg_base64=base64.b64encode(output.getvalue()).decode("ascii"),
        source_path=Path(source_path),
        source_width=width,
        source_height=height,
        scale=geometry["scale"],
        offset_x=geometry["offset_x"],
        offset_y=geometry["offset_y"],
        preparation_ms=0.0,
    )


def prepared_jpeg_sha256(prepared: PreparedPhoto) -> str:
    return hashlib.sha256(base64.b64decode(prepared.jpeg_base64, validate=True)).hexdigest()


def validate_google_arm_options(
    name: str, provider: object, arm: dict
) -> tuple[str | None, str | None]:
    thinking = arm.get("thinking_level")
    media = arm.get("media_resolution")
    if thinking is not None and (
        type(thinking) is not str or thinking not in THINKING_LEVELS
    ):
        raise ValueError(f"arm {name!r} thinking_level must be minimal, low or medium")
    if media is not None and (type(media) is not str or media not in MEDIA_RESOLUTIONS):
        raise ValueError(
            f"arm {name!r} media_resolution must be MEDIA_RESOLUTION_HIGH or "
            "MEDIA_RESOLUTION_ULTRA_HIGH"
        )
    if provider != "gemini" and (thinking is not None or media is not None):
        raise ValueError(
            f"arm {name!r} thinking_level and media_resolution require provider 'gemini'"
        )
    return thinking, media


def _price_number(value: object, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a non-negative finite number")
    return float(value)


def normalize_pricing(pricing: object) -> dict | None:
    if pricing is None:
        return None
    if not isinstance(pricing, dict):
        raise ValueError("study pricing must be an object")
    unknown = set(pricing) - _PRICING_KEYS
    if unknown:
        raise ValueError(f"study pricing has unknown fields: {', '.join(sorted(unknown))}")
    date_value = pricing.get("date")
    if not isinstance(date_value, str) or not date_value:
        raise ValueError("study pricing requires a date")
    try:
        datetime.date.fromisoformat(date_value)
    except ValueError:
        raise ValueError("study pricing date must be YYYY-MM-DD") from None
    currency = pricing.get("currency", "USD")
    if currency != "USD":
        raise ValueError("study pricing currency must be USD")
    source = pricing.get("source")
    if source is not None and not isinstance(source, str):
        raise ValueError("study pricing source must be a string")
    models = pricing.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("study pricing models must be a non-empty object")
    normalized_models = {}
    for model, rates in models.items():
        if not isinstance(model, str) or not model:
            raise ValueError("study pricing model names must be non-empty strings")
        if not isinstance(rates, dict):
            raise ValueError(f"study pricing for {model!r} must be an object")
        extra = set(rates) - _RATE_KEYS
        if extra:
            raise ValueError(
                f"study pricing for {model!r} has unknown fields: {', '.join(sorted(extra))}"
            )
        for required in ("input_per_million", "output_per_million"):
            if required not in rates:
                raise ValueError(f"study pricing for {model!r} requires {required}")
        entry = {
            "input_per_million": _price_number(
                rates["input_per_million"], f"study pricing {model!r} input_per_million"
            ),
            "output_per_million": _price_number(
                rates["output_per_million"], f"study pricing {model!r} output_per_million"
            ),
        }
        for optional in ("cached_input_per_million", "cache_write_per_million"):
            if optional in rates and rates[optional] is not None:
                entry[optional] = _price_number(
                    rates[optional], f"study pricing {model!r} {optional}"
                )
        if "source" in rates:
            if not isinstance(rates["source"], str):
                raise ValueError(f"study pricing {model!r} source must be a string")
            entry["source"] = rates["source"]
        normalized_models[model] = entry
    normalized = {"date": date_value, "currency": "USD", "models": normalized_models}
    if source is not None:
        normalized["source"] = source
    return normalized


def model_rates(pricing: object, model: str | None) -> dict | None:
    if not isinstance(pricing, dict) or not isinstance(model, str):
        return None
    models = pricing.get("models")
    if not isinstance(models, dict):
        return None
    rates = models.get(model)
    if not isinstance(rates, dict):
        return None
    result = {}
    for key in ("input_per_million", "output_per_million"):
        value = rates.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            return None
        result[key] = float(value)
    for key in ("cached_input_per_million", "cache_write_per_million"):
        value = rates.get(key)
        if value is None:
            result[key] = None
        elif type(value) in (int, float) and math.isfinite(value) and value >= 0:
            result[key] = float(value)
        else:
            return None
    return result


def pricing_date(pricing: object) -> str | None:
    if isinstance(pricing, dict) and isinstance(pricing.get("date"), str):
        return pricing["date"]
    return None


def _present(mapping: dict, *keys: str) -> tuple[bool, object]:
    for key in keys:
        if key in mapping:
            return True, mapping[key]
    return False, None


def _token_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _empty_tokens() -> dict:
    return {key: None for key in TOKEN_FIELDS}


def usage_tokens(usage, provider: str | None = None) -> dict:
    if not isinstance(usage, dict) or not usage:
        return _empty_tokens()
    input_details_raw = usage.get(
        "input_tokens_details", usage.get("prompt_tokens_details")
    )
    if input_details_raw is not None and not isinstance(input_details_raw, dict):
        return _empty_tokens()
    input_details = input_details_raw or {}
    output_details_raw = usage.get(
        "output_tokens_details", usage.get("completion_tokens_details")
    )
    if output_details_raw is not None and not isinstance(output_details_raw, dict):
        return _empty_tokens()
    output_details = output_details_raw or {}
    present, raw = _present(usage, "input_tokens", "promptTokenCount")
    if not present:
        return _empty_tokens()
    input_tokens = _token_count(raw)
    if input_tokens is None:
        return _empty_tokens()
    present, raw = _present(usage, "output_tokens", "candidatesTokenCount")
    if not present:
        return _empty_tokens()
    output_tokens = _token_count(raw)
    if output_tokens is None:
        return _empty_tokens()
    present, raw = _present(usage, "thoughtsTokenCount")
    if not present:
        present, raw = _present(output_details, "reasoning_tokens")
    if not present:
        present, raw = _present(usage, "reasoning_tokens")
    if present:
        thinking_tokens = _token_count(raw)
        if thinking_tokens is None:
            return _empty_tokens()
    else:
        thinking_tokens = 0
    present, raw = _present(usage, "cachedContentTokenCount")
    if not present:
        present, raw = _present(input_details, "cached_tokens")
    if not present:
        present, raw = _present(usage, "cached_tokens")
    if present:
        cached_tokens = _token_count(raw)
        if cached_tokens is None:
            return _empty_tokens()
    else:
        cached_tokens = 0
    present, raw = _present(input_details, "cache_write_tokens")
    if not present:
        present, raw = _present(usage, "cache_write_tokens")
    if present:
        cache_write_tokens = _token_count(raw)
        if cache_write_tokens is None:
            return _empty_tokens()
    else:
        cache_write_tokens = 0
    present, raw = _present(usage, "total_tokens", "totalTokenCount")
    if present:
        total_tokens = _token_count(raw)
        if total_tokens is None:
            return _empty_tokens()
    else:
        gemini = (
            provider == "gemini"
            or "promptTokenCount" in usage
            or "thoughtsTokenCount" in usage
        )
        total_tokens = input_tokens + output_tokens + (thinking_tokens if gemini else 0)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
        "cached_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
        "total_tokens": total_tokens,
    }


def estimate_cost(
    usage, *, provider: str | None, model: str | None, pricing: object
) -> tuple[float | None, str]:
    if not isinstance(usage, dict) or not usage:
        return None, "usage_missing"
    tokens = usage_tokens(usage, provider)
    if tokens["input_tokens"] is None or tokens["output_tokens"] is None:
        return None, "usage_invalid"
    rates = model_rates(pricing, model)
    if rates is None:
        return None, "rate_missing"
    input_tokens = tokens["input_tokens"]
    output_tokens = tokens["output_tokens"]
    thinking_tokens = tokens["thinking_tokens"]
    cached_tokens = tokens["cached_tokens"]
    cache_write_tokens = tokens["cache_write_tokens"]
    if cached_tokens + cache_write_tokens > input_tokens:
        return None, "usage_invalid"
    cached_rate = rates["cached_input_per_million"]
    cache_write_rate = rates["cache_write_per_million"]
    if cached_tokens > 0 and cached_rate is None:
        return None, "rate_missing"
    if cache_write_tokens > 0 and cache_write_rate is None:
        return None, "rate_missing"
    gemini = (
        provider == "gemini"
        or "promptTokenCount" in usage
        or "thoughtsTokenCount" in usage
    )
    billed_output = output_tokens + (thinking_tokens if gemini else 0)
    uncached = input_tokens - cached_tokens - cache_write_tokens
    input_cost = uncached * rates["input_per_million"]
    if cached_tokens:
        input_cost += cached_tokens * cached_rate
    if cache_write_tokens:
        input_cost += cache_write_tokens * cache_write_rate
    cost = (input_cost + billed_output * rates["output_per_million"]) / 1_000_000
    return cost, "ok"


def sum_tokens(rows: list[dict]) -> dict:
    result = {key: 0 for key in TOKEN_FIELDS}
    result["cases"] = 0
    for row in rows:
        if not any(
            type(row.get(key)) is int
            for key in ("input_tokens", "output_tokens", "total_tokens")
        ):
            continue
        result["cases"] += 1
        for key in TOKEN_FIELDS:
            value = row.get(key)
            if type(value) is int:
                result[key] += value
    result["missing_cases"] = len(rows) - result["cases"]
    return result


def safe_arm_name(name: str) -> str:
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or any(
            char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-"
            for char in name
        )
    ):
        raise ValueError(f"invalid arm name: {name!r}")
    return name


def safe_case_id(case_id: str) -> str:
    if (
        not isinstance(case_id, str)
        or not case_id
        or case_id in (".", "..")
        or "/" in case_id
        or "\\" in case_id
        or "\x00" in case_id
    ):
        raise ValueError(f"invalid case id: {case_id!r}")
    return case_id


def ledger_state(round_dir: Path) -> dict:
    path = Path(round_dir) / LEDGER_PATH
    if not path.exists():
        return {"exists": False, "starts": 0, "finishes": 0, "sha256": None}
    data = path.read_bytes()
    starts = finishes = 0
    for line in data.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("event") == "start":
            starts += 1
        elif event.get("event") == "finish":
            finishes += 1
    return {
        "exists": True,
        "starts": starts,
        "finishes": finishes,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


@contextlib.contextmanager
def ledger_guard(round_dir: Path):
    before = ledger_state(round_dir)
    record: dict = {}
    yield record
    after = ledger_state(round_dir)
    record.update({"before": before, "after": after, "unchanged": before == after})
    if before != after:
        raise RuntimeError("capture ledger changed during a non-capture stage")


def new_stage_dir(round_dir: Path, name: str, *, replace: bool = False) -> Path:
    round_dir = Path(round_dir)
    if not round_dir.is_dir():
        raise FileNotFoundError(f"round directory does not exist: {round_dir}")
    target = round_dir / name
    if target.exists():
        if not replace:
            raise FileExistsError(f"stage output already exists: {target}")
        if not target.is_dir():
            raise FileExistsError(f"stage output path is not a directory: {target}")
        shutil.rmtree(target)
    target.mkdir(parents=False, exist_ok=False)
    return target


def load_round_study(round_dir: Path) -> dict:
    path = Path(round_dir) / "study.json"
    if not path.is_file():
        raise FileNotFoundError(f"round study configuration missing: {path}")
    study = read_json(path)
    if not isinstance(study, dict):
        raise ValueError("round study configuration must be an object")
    return study


def load_selection(round_dir: Path) -> dict:
    path = Path(round_dir) / "selection.json"
    if not path.is_file():
        raise FileNotFoundError(f"selection missing: {path}")
    selection = read_json(path)
    if not isinstance(selection, dict) or not isinstance(selection.get("selected"), list):
        raise ValueError("selection.json is invalid")
    return selection


def median_or_none(values: list[float | int | None]):
    present = [value for value in values if isinstance(value, (int, float))]
    if not present:
        return None
    return statistics.median(present)


def percentile_or_none(values: list[float | int | None], quantile: float):
    present = sorted(
        value
        for value in values
        if type(value) in (int, float) and math.isfinite(value)
    )
    if not present:
        return None
    if len(present) == 1:
        return present[0]
    position = (len(present) - 1) * quantile
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return present[low]
    return present[low] + (present[high] - present[low]) * (position - low)


def ledger_events(round_dir: Path) -> list[dict]:
    path = Path(round_dir) / LEDGER_PATH
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def ledger_budget(
    round_dir: Path, study: dict, *, max_requests: int | None = None
) -> dict:
    round_dir = Path(round_dir)
    pricing = study.get("pricing") if isinstance(study, dict) else None
    starts = [event for event in ledger_events(round_dir) if event.get("event") == "start"]
    arms: dict[str, dict] = {}
    total_known = 0.0
    total_unknown = 0
    for event in starts:
        arm = str(event.get("arm", ""))
        case = str(event.get("case", ""))
        bucket = arms.setdefault(
            arm,
            {
                "requests": 0,
                "known_spend_usd": 0.0,
                "unknown_requests": 0,
                "estimated_spend_usd": None,
            },
        )
        bucket["requests"] += 1
        raw = None
        try:
            safe_arm_name(arm)
            safe_case_id(case)
            raw_path = round_dir / "capture" / "arms" / arm / f"{case}.json"
            if raw_path.is_file():
                raw = read_json(raw_path)
        except (OSError, ValueError):
            raw = None
        cost = None
        if isinstance(raw, dict):
            model = raw.get("requested_model") or raw.get("model")
            cost, _status = estimate_cost(
                raw.get("usage"),
                provider=raw.get("provider") if isinstance(raw.get("provider"), str) else None,
                model=model if isinstance(model, str) else None,
                pricing=pricing,
            )
        if isinstance(cost, (int, float)) and math.isfinite(cost):
            bucket["known_spend_usd"] += cost
            total_known += cost
        else:
            bucket["unknown_requests"] += 1
            total_unknown += 1
    for bucket in arms.values():
        bucket["estimated_spend_usd"] = (
            None if bucket["unknown_requests"] else bucket["known_spend_usd"]
        )
    result = {
        "currency": "USD",
        "pricing_date": pricing_date(pricing),
        "requests": len(starts),
        "known_spend_usd": total_known,
        "unknown_requests": total_unknown,
        "estimated_spend_usd": None if total_unknown else total_known,
        "by_arm": dict(sorted(arms.items())),
    }
    if max_requests is not None:
        result["max_requests"] = max_requests
        result["remaining_requests"] = max(0, max_requests - len(starts))
        result["within_budget"] = len(starts) <= max_requests
    return result


def capture_summary_max_requests(round_dir: Path) -> int | None:
    path = Path(round_dir) / "capture" / "summary.json"
    if not path.is_file():
        return None
    try:
        summary = read_json(path)
    except (OSError, ValueError):
        return None
    if isinstance(summary, dict) and type(summary.get("max_requests")) is int:
        return summary["max_requests"]
    return None


def monotonic_ms() -> float:
    return time.monotonic() * 1000.0


def resolve_study_path(base: Path, value: str) -> str:
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return str(path.resolve())
