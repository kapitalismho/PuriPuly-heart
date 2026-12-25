import base64
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
MASK_MODEL = ROOT / "src/puripuly_heart/overlay/assets/photo/mbnv4_text_seg.onnx"
MASK_RUNTIME = ROOT / "build/onnxruntime/onnxruntime.dll"
PHOTO_ID = "issue-499-synthetic"
PATIENCE_SECONDS = 30


def generate(path: Path) -> None:
    size = (3840, 2160)
    noise_size = (160, 90)
    random_bytes = random.Random(499).randbytes(noise_size[0] * noise_size[1] * 3)
    texture = Image.frombytes("RGB", noise_size, random_bytes).resize(
        size, Image.Resampling.BICUBIC
    )
    image = Image.blend(Image.new("RGB", size, (47, 68, 94)), texture, 0.25)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=92)
    for index in range(12):
        left = 160 + index % 3 * 1230
        top = 175 + index // 3 * 485
        draw.rounded_rectangle((left, top, left + 1020, top + 170), 26, fill=(242, 238, 225))
        draw.text(
            (left + 42, top + 27), f"Synthetic label {index + 1:02}", fill=(23, 24, 27), font=font
        )
    image.save(path)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tell(child: subprocess.Popen, message: dict) -> None:
    child.stdin.write(json.dumps(message).encode() + b"\n")
    child.stdin.flush()


def hear(child: subprocess.Popen, kind: str) -> dict:
    for line in child.stdout:
        message = json.loads(line)
        if message["type"] == kind:
            return message
        if message["type"] == "photo_prepare_failed":
            raise RuntimeError(message["code"])
    raise RuntimeError(f"the photo process ended or took too long before {kind}")


def take_photo(child: subprocess.Popen, source: Path, directory: Path) -> dict:
    stat = source.stat()
    identity = [str(stat.st_dev), str(stat.st_ino)]
    photo = {
        "photo_id": PHOTO_ID,
        "path": str(source),
        "expected_file_id": identity,
        "file_size": stat.st_size,
        "shutter_unix_ms": time.time_ns() // 1_000_000,
        "attempt_id": 0,
        "phase": "offer",
        "offer_open": True,
        "visible": False,
        "image": None,
        "preparations": [],
        "blocks": [],
        "excluded_blocks": [],
        "failure_code": None,
        "first_block_drawn": False,
    }
    tell(
        child,
        {
            "type": "start",
            "contract": 1,
            "backend": "probe",
            "model": str(MASK_MODEL),
            "runtime": str(MASK_RUNTIME),
            "wrist_calibration": None,
        },
    )
    tell(child, {"type": "photo_snapshot", "revision": 1, "photo": photo})
    hear(child, "photo_ready")
    tell(child, {"type": "photo_probe_pull", "photo_id": PHOTO_ID, "event_id": "synthetic-pull"})
    hear(child, "photo_pull")
    preparing = {"attempt_id": 1, "phase": "preparing", "offer_open": False, "visible": True}
    tell(child, {"type": "photo_snapshot", "revision": 2, "photo": {**photo, **preparing}})
    tell(
        child,
        {
            "type": "photo_prepare",
            "photo_id": PHOTO_ID,
            "attempt_id": 1,
            "source_path": str(source),
            "output_dir": str(directory),
            "expected_file_id": identity,
        },
    )
    prepared = hear(child, "photo_prepared")
    child.stdin.close()
    hear(child, "photo_shutdown_complete")
    return prepared


def prepare(executable: Path, output: Path, root: Path) -> dict:
    source = root / "capture.png"
    generate(source)
    prepared_dir = root / "private"
    prepared_dir.mkdir()
    env = {name: os.environ[name] for name in ("SystemRoot", "WINDIR", "PATH")}
    env |= dict.fromkeys(("TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA", "APPDATA"), str(root))
    child = subprocess.Popen(
        [str(executable), "--role", "photo"],
        env=env,
        cwd=root,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    too_long = threading.Timer(PATIENCE_SECONDS, child.kill)
    too_long.start()
    try:
        prepared = take_photo(child, source, prepared_dir)
        assert child.wait() == 0
    finally:
        too_long.cancel()
        child.kill()
        child.wait()
    jpeg_path = Path(prepared["jpeg_path"])
    jpeg = jpeg_path.read_bytes()
    with Image.open(jpeg_path) as picture:
        size = list(picture.size)
    assert size == [1280, 720]
    shutil.copyfile(jpeg_path, output / "app-prepared.jpg")
    request = {
        "photo_protocol": 2,
        "request_id": uuid4().hex,
        "image_base64": base64.b64encode(jpeg).decode("ascii"),
        "image_size": size,
        "target_language": "ko",
    }
    (output / "app-request.json").write_text(
        json.dumps(request, separators=(",", ":")), encoding="utf-8"
    )
    return {
        "source_size": [prepared["width"], prepared["height"]],
        "source_bytes": source.stat().st_size,
        "source_sha256": sha256(source.read_bytes()),
        "jpeg_size": size,
        "jpeg_bytes": len(jpeg),
        "jpeg_sha256": sha256(jpeg),
        "native_sha256": sha256(executable.read_bytes()),
        "native_probe_shutdown_acknowledged": True,
        "native_preparation_ms": prepared["preparation_ms"],
    }


def main() -> None:
    executable, output = map(lambda arg: Path(arg).resolve(strict=True), sys.argv[1:])
    if (output / "app-request.json").exists():
        raise SystemExit("Use a fresh output directory")
    with tempfile.TemporaryDirectory(prefix="prepare-", dir=output) as directory:
        result = prepare(executable, output, Path(directory))
    (output / "app-fixture.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
