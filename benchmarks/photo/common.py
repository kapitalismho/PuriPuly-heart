from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import shutil
import statistics
import time
from pathlib import Path

from puripuly_heart.core.photo.image import PreparedPhoto, send_size

WORKING_MAX_SIZE = (1920, 1080)
LEDGER_PATH = Path("capture") / "ledger.jsonl"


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


def usage_tokens(usage) -> dict:
    if not isinstance(usage, dict):
        return {"input_tokens": None, "output_tokens": None, "total_tokens": None}
    input_tokens = usage.get("input_tokens", usage.get("promptTokenCount"))
    output_tokens = usage.get("output_tokens", usage.get("candidatesTokenCount"))
    total_tokens = usage.get("total_tokens", usage.get("totalTokenCount"))
    if total_tokens is None and isinstance(input_tokens, int) and isinstance(output_tokens, int):
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens if isinstance(input_tokens, int) else None,
        "output_tokens": output_tokens if isinstance(output_tokens, int) else None,
        "total_tokens": total_tokens if isinstance(total_tokens, int) else None,
    }


def sum_tokens(rows: list[dict]) -> dict:
    result = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cases": 0}
    for row in rows:
        if not any(
            isinstance(row.get(key), int)
            for key in ("input_tokens", "output_tokens", "total_tokens")
        ):
            continue
        result["cases"] += 1
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            value = row.get(key)
            if isinstance(value, int):
                result[key] += value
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


def monotonic_ms() -> float:
    return time.monotonic() * 1000.0


def resolve_study_path(base: Path, value: str) -> str:
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return str(path.resolve())
