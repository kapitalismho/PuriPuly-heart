from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from puripuly_heart.app.services.photo_application import PhotoApplicationOwner
from puripuly_heart.core.overlay.process_adapter import _AsyncioOverlayProcess
from puripuly_heart.core.photo.capture import PhotoCapture
from puripuly_heart.core.photo.lifecycle import PhotoRoute
from puripuly_heart.core.photo.process import PhotoProcessRunner
from puripuly_heart.core.photo.protocol import (
    PhotoProviderError,
    PhotoRequestSent,
    PhotoStreamCompleted,
    PhotoTextDelta,
)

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
from .render import variant_runtime

BLOCK_FADE_WAIT_MS = 200


class ReplayConnection:
    google: bool
    connect_ms = 0.0

    def __init__(self, raw: dict) -> None:
        self._raw = raw
        self.google = bool(raw.get("google"))
        self.model = raw.get("model") or raw.get("requested_model") or "benchmark-replay"
        self._coordinates = raw.get("coordinates")
        self._closed = False

    async def preopen(self) -> None:
        if self._closed:
            raise PhotoProviderError("photo_connection_closed", retryable=False)

    async def stream(self, image, target_language):
        raw = self._raw
        if raw.get("status") != "completed":
            raise PhotoProviderError(raw.get("error_code") or "photo_incomplete", retryable=False)
        sent_t = raw.get("sent_t")
        if not isinstance(sent_t, (int, float)):
            raise PhotoProviderError("photo_incomplete", retryable=False)
        started = time.monotonic()
        yield PhotoRequestSent(started, self._coordinates)
        for delta in raw.get("deltas", []):
            target = started + max(0.0, delta["t"] - sent_t)
            delay = target - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            yield PhotoTextDelta(delta.get("text", ""))
        finished_t = raw.get("finished_t")
        if isinstance(finished_t, (int, float)):
            target = started + max(0.0, finished_t - sent_t)
            delay = target - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
        yield PhotoStreamCompleted(raw.get("usage") or {}, self.model)

    async def close(self) -> None:
        self._closed = True


class ReplayWatcher:
    def __init__(self, capture: PhotoCapture) -> None:
        self._capture = capture
        self._queue: asyncio.Queue = asyncio.Queue()
        self.active = False

    async def start(self) -> None:
        self.active = True
        self._queue.put_nowait(self._capture)

    async def wait_capture(self) -> PhotoCapture:
        value = await self._queue.get()
        if isinstance(value, Exception):
            raise value
        return value

    async def close(self) -> None:
        self.active = False
        while not self._queue.empty():
            self._queue.get_nowait()


class ReplayProcessRunner(PhotoProcessRunner):
    def __init__(
        self,
        executable_path: Path,
        *,
        model_path: Path,
        runtime_path: Path | None,
        export_dir: Path,
        env: dict,
    ) -> None:
        super().__init__(executable_path)
        self.model_path = Path(model_path)
        self.runtime_path = Path(runtime_path) if runtime_path is not None else None
        self.export_dir = Path(export_dir)
        self.env = dict(env)

    def prepare(self, manifest: dict) -> Path:
        executable = Path(self.executable_path).resolve(strict=True)
        image = {
            "model_path": str(self.model_path),
            "export_dir": str(self.export_dir),
            "debug_controls": True,
        }
        if self.runtime_path is not None:
            image["runtime_path"] = str(self.runtime_path)
        manifest["image"] = image
        return executable

    async def spawn(self, executable, manifest_path, *, task_factory):
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = (
                subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
            )
        process = await asyncio.create_subprocess_exec(
            str(executable),
            "--role",
            "photo",
            "--config",
            str(manifest_path),
            env={**os.environ, **self.env},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **kwargs,
        )
        return _AsyncioOverlayProcess(process=process, task_factory=task_factory)


async def _wait_for(predicate, timeout: float, message: str) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)
    if not predicate():
        raise TimeoutError(message)


def _capture_for_case(case: dict) -> PhotoCapture:
    path = Path(case["path"]).resolve(strict=True)
    stat = path.stat()
    return PhotoCapture(
        path=path,
        file_size=stat.st_size,
        file_id=(stat.st_dev, stat.st_ino),
        shutter_unix_ns=time.time_ns(),
        observed_monotonic=time.monotonic(),
    )


async def _send_export(
    owner: PhotoApplicationOwner, export_dir: Path, photo_id: str, label: str, timeout: float = 20.0
) -> dict:
    json_path = export_dir / f"{label}.json"
    png_path = export_dir / f"{label}.png"
    if not owner.bridge.send({"type": "photo_debug_export", "photo_id": photo_id, "label": label}):
        raise RuntimeError("could not send photo_debug_export")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if json_path.is_file() and png_path.is_file():
            with contextlib.suppress(OSError, ValueError):
                metadata = read_json(json_path)
                if isinstance(metadata, dict):
                    return metadata
        await asyncio.sleep(0.01)
    raise TimeoutError(f"photo_debug_export timed out: {label}")


async def _replay_case_async(
    case: dict,
    case_dir: Path,
    variant_name: str,
    runtime: dict,
    raw: dict,
    response_block_count: int,
    offline_path: Path,
) -> dict:
    export_dir = case_dir
    export_dir.mkdir(parents=True)
    diagnostics: list[tuple[str, dict]] = []

    def diagnostic(stage: str, fields: dict) -> None:
        diagnostics.append((stage, fields))

    capture = _capture_for_case(case)
    watcher = ReplayWatcher(capture)

    async def resolve_route():
        return route

    route = PhotoRoute("benchmark-replay", lambda model: ReplayConnection(raw))
    runner = ReplayProcessRunner(
        runtime["renderer"],
        model_path=runtime["model_path"],
        runtime_path=runtime["runtime_path"],
        export_dir=export_dir,
        env=runtime["env"],
    )
    with tempfile.TemporaryDirectory(prefix="photo-replay-") as temporary_root:
        owner = PhotoApplicationOwner(
            resolve_route=resolve_route,
            target_language=lambda: case["target_language"],
            diagnostic=diagnostic,
            watcher=watcher,
            runner=runner,
            backend="offscreen",
            temporary_root=Path(temporary_root),
            enabled=lambda: True,
        )
        try:
            await owner.start()
            await _wait_for(
                lambda: owner.lifecycle.snapshot["photo"] is not None
                and owner.bridge.ready.is_set(),
                20.0,
                "photo offer did not become ready",
            )
            photo_id = owner.lifecycle.snapshot["photo"]["photo_id"]
            if not owner.lifecycle.pull(photo_id, "benchmark-replay"):
                raise RuntimeError("photo pull was rejected")
            captured_span = (
                raw["finished_t"] - raw["sent_t"]
                if isinstance(raw.get("sent_t"), (int, float))
                and isinstance(raw.get("finished_t"), (int, float))
                else 0.0
            )
            await _wait_for(
                lambda: owner.lifecycle.snapshot["photo"]["phase"]
                in (
                    "completed",
                    "completed_corrected",
                    "partial",
                    "no_text",
                    "failed",
                    "expired",
                ),
                max(60.0, float(captured_span) + 15.0),
                "photo replay did not reach a terminal phase",
            )
            snapshot = owner.lifecycle.snapshot
            photo = snapshot["photo"]
            if photo["phase"] not in (
                "completed",
                "completed_corrected",
                "partial",
                "no_text",
            ):
                raise RuntimeError(
                    f"photo replay failed: {photo.get('failure_code') or photo['phase']}"
                )
            snapshot_blocks = photo["blocks"]
            if len(snapshot_blocks) != response_block_count:
                raise RuntimeError(
                    f"app accepted {len(snapshot_blocks)} blocks but response has {response_block_count}"
                )
            revision = snapshot["revision"]
            await _wait_for(
                lambda: any(
                    receipt.get("photo_id") == photo_id
                    and receipt.get("revision", -1) >= revision
                    and receipt.get("block_count") == response_block_count
                    for receipt in list(owner.bridge.receipts)
                ),
                20.0,
                "native child did not accept the final snapshot",
            )
            deadline = time.monotonic() + 60.0
            probe_index = 0
            metadata = None
            while time.monotonic() < deadline:
                metadata = await _send_export(owner, export_dir, photo_id, f"probe-{probe_index}")
                probe_index += 1
                if len(metadata.get("blocks", [])) == response_block_count:
                    break
                await asyncio.sleep(0.02)
            if metadata is None or len(metadata.get("blocks", [])) != response_block_count:
                raise TimeoutError("native child did not compose every response block")
            await asyncio.sleep(BLOCK_FADE_WAIT_MS / 1000.0)
            final_metadata = await _send_export(owner, export_dir, photo_id, "app")
            exported_blocks = final_metadata.get("blocks", [])
            if len(exported_blocks) != response_block_count:
                raise RuntimeError(
                    f"exported {len(exported_blocks)} blocks but response has {response_block_count}"
                )
            exported_png = export_dir / "app.png"
            if not exported_png.is_file():
                raise RuntimeError("photo_debug_export did not write app.png")
        finally:
            await owner.close()
            shutdown_state = {
                "last_exit_code": owner.supervisor.last_exit_code,
                "shutdown_acknowledged": owner.supervisor.last_shutdown_acknowledged,
            }
    for probe in list(export_dir.glob("probe-*")):
        probe.unlink(missing_ok=True)
    (export_dir / "app-interaction.json").unlink(missing_ok=True)
    comparison = _compare_images(exported_png, offline_path)
    return {
        "case": case["id"],
        "variant": variant_name,
        "target_language": case["target_language"],
        "response_block_count": response_block_count,
        "snapshot_block_count": len(snapshot_blocks),
        "exported_block_count": len(exported_blocks),
        "phase": photo["phase"],
        "fade_wait_ms": BLOCK_FADE_WAIT_MS,
        "pacing_ms": {
            "captured_sent_to_finished": (
                (raw["finished_t"] - raw["sent_t"]) * 1000.0
                if isinstance(raw.get("sent_t"), (int, float))
                and isinstance(raw.get("finished_t"), (int, float))
                else None
            )
        },
        "export": {
            "pixels": str(export_dir / "app.png"),
            "metadata": str(export_dir / "app.json"),
            "sha256": image_digest(exported_png),
        },
        "offline": {
            "pixels": str(offline_path),
            "sha256": image_digest(offline_path),
        },
        **comparison,
        "shutdown": shutdown_state,
        "diagnostic_events": len(diagnostics),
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
            result = asyncio.run(
                _replay_case_async(
                    case,
                    case_dir,
                    variant_name,
                    runtime,
                    raw,
                    response_block_count,
                    offline_path,
                )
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
