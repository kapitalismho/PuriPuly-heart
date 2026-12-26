from __future__ import annotations

import contextlib
import json
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from .common import (
    image_digest,
    ledger_guard,
    load_round_study,
    load_selection,
    new_stage_dir,
    read_json,
    sha256_file,
    write_json,
)
from .core import Core
from .profiles import Masks
from .render import variant_runtime

BLOCK_FADE_WAIT_MS = 200


HEADSET = Path(__file__).with_name("headset.py")


class RecordedServer(ThreadingHTTPServer):
    """A photo server of the user's own that repeats one recorded answer at its own pace."""

    daemon_threads = True

    def __init__(self, raw: dict, *, contour: bool = False) -> None:
        if raw.get("status") != "completed" or not isinstance(raw.get("sent_t"), (int, float)):
            raise ValueError("only a completed response can be replayed")
        super().__init__(("127.0.0.1", 0), _Answer)
        masks = Masks()
        self.asked = 0
        self.finished_after = max(0.0, raw["finished_t"] - raw["sent_t"])
        self.pieces = [
            (
                max(0.0, delta["t"] - raw["sent_t"]),
                masks.read(delta.get("text", "")) if contour else delta.get("text", ""),
            )
            for delta in raw.get("deltas", [])
        ]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/v1"

    def __enter__(self) -> RecordedServer:
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_) -> None:
        self.shutdown()
        self.server_close()


class _Answer(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["content-length"]))
        started = time.monotonic()
        self.server.asked += 1
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for after, text in self.server.pieces:
            time.sleep(max(0.0, started + after - time.monotonic()))
            self._say({"delta": {"content": text}, "finish_reason": None})
        time.sleep(max(0.0, started + self.server.finished_after - time.monotonic()))
        self._say({"delta": {}, "finish_reason": "stop"})
        self.wfile.write(b"data: [DONE]\n\n")

    def _say(self, choice: dict) -> None:
        line = json.dumps({"choices": [choice]}, ensure_ascii=False)
        self.wfile.write(f"data: {line}\n\n".encode())
        self.wfile.flush()

    def log_message(self, *_) -> None:
        pass


def coordinates_of(raw: dict) -> str:
    return raw.get("coordinates") or ("normalized_yxyx" if raw.get("google") else "pixel_xyxy")


def _wait_for_file(path: Path, timeout: float, message: str) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            with contextlib.suppress(OSError, ValueError):
                return read_json(path)
        time.sleep(0.02)
    raise TimeoutError(message)


def run_in_app(
    case: dict, runtime: dict, raw: dict, block_count: int, export_dir: Path, *, contour: bool
) -> dict:
    """Takes the photo in front of the app's owner and its offscreen renderer; returns the card."""
    export_dir.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="photo-replay-") as root:
        folder = Path(root)
        for name in ("pictures", "temporary"):
            (folder / name).mkdir()
        (folder / "fonts").touch()
        plan = folder / "headset.json"
        with RecordedServer(raw, contour=contour) as server:
            write_json(
                plan,
                {
                    "renderer": str(runtime["renderer"]),
                    "model": str(runtime["model_path"]),
                    "runtime": str(
                        runtime["runtime_path"] or runtime["renderer"].with_name("onnxruntime.dll")
                    ),
                    "env": runtime["env"],
                    "export_dir": str(export_dir),
                    "block_count": block_count,
                    "fade_wait_ms": BLOCK_FADE_WAIT_MS,
                    "answer_seconds": max(60.0, server.finished_after + 15.0),
                },
            )
            headset = json.dumps([sys.executable, str(HEADSET), str(plan)])
            with Core(env={"PURIPULY_STAND_IN_PHOTO": headset}) as core:
                core.ask(
                    "show",
                    folder=str(folder),
                    server=server.url,
                    coordinates=coordinates_of(raw),
                    language=case["target_language"],
                )
                arriving = folder / "pictures" / "photo.part"
                shutil.copyfile(case["path"], arriving)
                arriving.rename(arriving.with_suffix(".png"))
                shown = _wait_for_file(
                    export_dir / "shown.json",
                    server.finished_after + 200.0,
                    "photo replay did not finish",
                )
            ended = _wait_for_file(export_dir / "ended.json", 5.0, "the renderer was not closed")
            if shown.get("error"):
                raise RuntimeError(f"photo replay failed: {shown['error']}")
            if server.asked != 1:
                raise RuntimeError(f"the app asked {server.asked} times for one photo")
    for name in ("shown.json", "ended.json", "app-interaction.json"):
        (export_dir / name).unlink(missing_ok=True)
    for probe in export_dir.glob("probe-*"):
        probe.unlink(missing_ok=True)
    return {**shown, "shutdown": ended}


def _replay_case(
    case: dict,
    case_dir: Path,
    variant_name: str,
    runtime: dict,
    raw: dict,
    response_block_count: int,
    offline_path: Path,
    *,
    contour: bool,
) -> dict:
    shown = run_in_app(case, runtime, raw, response_block_count, case_dir, contour=contour)
    exported_png = case_dir / "app.png"
    if not exported_png.is_file():
        raise RuntimeError("photo_debug_export did not write app.png")
    return {
        "case": case["id"],
        "variant": variant_name,
        "target_language": case["target_language"],
        "response_block_count": response_block_count,
        "snapshot_block_count": shown["snapshot_block_count"],
        "exported_block_count": shown["exported_block_count"],
        "phase": shown["phase"],
        "fade_wait_ms": BLOCK_FADE_WAIT_MS,
        "pacing_ms": {"captured_sent_to_finished": (raw["finished_t"] - raw["sent_t"]) * 1000.0},
        "export": {
            "pixels": str(exported_png),
            "metadata": str(case_dir / "app.json"),
            "sha256": image_digest(exported_png),
        },
        "offline": {
            "pixels": str(offline_path),
            "sha256": image_digest(offline_path),
        },
        **_compare_images(exported_png, offline_path),
        "shutdown": shown["shutdown"],
    }


def _compare_images(app_path: Path, offline_path: Path) -> dict:
    from PIL import Image

    with Image.open(app_path) as app_image:
        app = np.asarray(app_image.convert("RGB"))
    with Image.open(offline_path) as offline_image:
        offline = np.asarray(offline_image.convert("RGB"))
    if app.shape != offline.shape:
        height = max(app.shape[0], offline.shape[0])
        width = max(app.shape[1], offline.shape[1])
        return {
            "identical": False,
            "offline_size": [int(offline.shape[1]), int(offline.shape[0])],
            "app_size": [int(app.shape[1]), int(app.shape[0])],
            "difference": {
                "pixels": int(width * height),
                "bbox": [0, 0, int(width), int(height)],
                "dimensions_match": False,
            },
        }
    diff = np.any(app != offline, axis=2)
    count = int(diff.sum())
    if count == 0:
        return {
            "identical": True,
            "offline_size": [int(offline.shape[1]), int(offline.shape[0])],
            "app_size": [int(app.shape[1]), int(app.shape[0])],
            "difference": {"pixels": 0, "bbox": None, "dimensions_match": True},
        }
    ys, xs = np.nonzero(diff)
    return {
        "identical": False,
        "offline_size": [int(offline.shape[1]), int(offline.shape[0])],
        "app_size": [int(app.shape[1]), int(app.shape[0])],
        "difference": {
            "pixels": count,
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
            "dimensions_match": True,
        },
    }


def replay_round(
    round_dir: Path,
    *,
    variant: str | None = None,
    cases: list[str] | None = None,
    count: int = 3,
) -> dict:
    round_dir = Path(round_dir)
    selection = load_selection(round_dir)
    study = load_round_study(round_dir)
    results_path = round_dir / "render" / "results.json"
    if not results_path.is_file():
        raise FileNotFoundError(f"render results missing: {results_path}")
    parse_path = round_dir / "parse" / "results.json"
    if not parse_path.is_file():
        raise FileNotFoundError(f"parse results missing: {parse_path}")
    results = read_json(results_path)
    parsed = read_json(parse_path)
    variants = study.get("variants") or {}
    variant_name = variant or (study.get("replay") or {}).get("variant") or results["baseline"]
    if variant_name not in variants:
        raise ValueError(f"unknown replay variant: {variant_name}")
    variant_config = variants[variant_name]
    runtime = variant_runtime(study, variant_config)
    arm = variant_config["blocks"]
    if arm not in (study.get("arms") or {}):
        raise ValueError(f"replay variant blocks arm is not a capture arm: {arm}")
    selected = {case["id"]: case for case in selection["selected"]}
    replay_config = study.get("replay") or {}
    case_ids = cases or replay_config.get("cases")
    if case_ids is None:
        case_ids = list(selected)[:count]
    if not isinstance(case_ids, list) or not case_ids:
        raise ValueError("no replay cases selected")
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    case_ids = [str(case_id) for case_id in case_ids]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("replay cases must be unique")
    for case_id in case_ids:
        if case_id not in selected:
            raise ValueError(f"replay case is not selected: {case_id}")
    rows_by_id = {row["id"]: row for row in results["cases"]}
    arm_parse_cases = parsed["arms"].get(arm, {}).get("cases", {})
    replay_dir = new_stage_dir(round_dir, "replay", replace=True)
    case_results = []
    with ledger_guard(round_dir) as ledger_info:
        for case_id in case_ids:
            case = selected[case_id]
            if not Path(case["path"]).is_file():
                raise FileNotFoundError(f"selected photo missing: {case_id}")
            if sha256_file(Path(case["path"])) != case["sha256"]:
                raise ValueError(f"selected photo hash mismatch: {case_id}")
            raw_path = round_dir / "capture" / "arms" / arm / f"{case_id}.json"
            if not raw_path.is_file():
                raise FileNotFoundError(f"captured response missing: {raw_path}")
            raw = read_json(raw_path)
            parse_case = arm_parse_cases.get(case_id)
            if parse_case is None:
                raise ValueError(f"parsed response missing for arm {arm} case {case_id}")
            if parse_case.get("parse_valid") is not True or parse_case.get("status") != "completed":
                raise ValueError(f"case {case_id} does not have a valid completed response")
            response_block_count = parse_case.get("response_block_count")
            if not isinstance(response_block_count, int):
                raise ValueError(f"case {case_id} does not have a valid parsed response")
            accepted_blocks = parse_case.get("blocks")
            if not isinstance(accepted_blocks, list):
                raise ValueError(f"case {case_id} parsed blocks are invalid")
            row = rows_by_id.get(case_id)
            if row is None:
                raise ValueError(f"render result missing for case {case_id}")
            candidate_result = row["results"].get(variant_name)
            if candidate_result is None:
                raise ValueError(f"variant {variant_name} missing from render results")
            slot = next(
                (index for index, members in enumerate(row["groups"]) if variant_name in members),
                None,
            )
            if slot is None:
                raise ValueError(f"render image slot missing for {variant_name}")
            offline_path = round_dir / "render" / str(row["index"]) / f"{slot}.png"
            if not offline_path.is_file():
                raise FileNotFoundError(f"offline render artifact missing: {offline_path}")
            case_dir = replay_dir / case_id
            result = _replay_case(
                case,
                case_dir,
                variant_name,
                runtime,
                raw,
                response_block_count,
                offline_path,
                contour=study["arms"][arm].get("prompt", {}).get("profile") == "contour",
            )
            result["accepted_block_count"] = len(accepted_blocks)
            result["excluded_block_count"] = len(parse_case.get("excluded", []))
            case_results.append(result)
            print(
                f"replay {case_id}: identical={result['identical']} "
                f"difference_pixels={result['difference']['pixels']}",
                flush=True,
            )
    summary = {
        "run": results["run"],
        "variant": variant_name,
        "arm": arm,
        "cases": len(case_results),
        "identical": sum(1 for row in case_results if row["identical"]),
        "different": sum(1 for row in case_results if not row["identical"]),
        "ledger": ledger_info,
        "results": case_results,
    }
    write_json(replay_dir / "results.json", summary)
    return summary
