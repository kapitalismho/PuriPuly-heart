from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Callable, Mapping
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont

from scripts.steamvr_null import LOADER, ROOT, _running, _stage

FONT = ROOT / "src/puripuly_heart/data/fonts/NotoSansCJK-Medium.ttc"
MASK_MODEL = ROOT / "src/puripuly_heart/overlay/assets/photo/mbnv4_text_seg.onnx"
MASK_RUNTIME = ROOT / "build/onnxruntime/onnxruntime.dll"
WRIST = Path("puripuly-heart/photo-wrist-calibration.json")
PRESSED = 0.5
OFFER_SECONDS = 10
MISSED_OFFERS = 3
CAPTION_LOW = -0.3
CAPTION_HIGH = 0.3
PHASES = {1: "left", 2: "right", 3: "photo", 4: "daily", 5: "posture"}
POSTURES = [
    ("의자나 바닥에 앉아 주세요", "평소 앉는 자세면 돼요", 3),
    ("눕거나 뒤로 기대 주세요", "어려우면 건너뛰어도 돼요", 3),
    ("이번엔 빠르고 대충 해 주세요", "급할 때처럼 해 보세요", 4),
]


def draw_caption(path: Path, status: str, title: str, detail: str) -> None:
    image = Image.new("RGBA", (1400, 440))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, 1399, 439), 48, fill=(12, 12, 16, 190))
    details = detail.split("\n")
    rows = [
        (status, 40, 66, (190, 190, 200, 255)),
        (title, 74, 180, (255, 255, 255, 255)),
    ]
    rows += [
        (text, 48, 330 + 70 * (index - (len(details) - 1) / 2), (255, 221, 170, 255))
        for index, text in enumerate(details)
    ]
    for text, size, y, color in rows:
        font = ImageFont.truetype(str(FONT), size, index=1)
        draw.text((700, y), text, font=font, fill=color, anchor="mm")
    image.save(path)


class Recorder:
    def __init__(self, process: asyncio.subprocess.Process, output: Path, captions: Path) -> None:
        self._process = process
        self._output = output
        self._captions = captions
        self._caption = 0
        self._fresh = asyncio.Condition()
        self._file = None
        self._origin = 0.0
        self._error: str | None = None
        self.caption_height = CAPTION_LOW
        self.counts: dict[str, int] = {}
        self.devices: dict | None = None
        self.sample: dict | None = None
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        ended = "SteamVR 연결이 끊어졌어요"
        try:
            async for line in self._process.stdout:
                text = line.decode("utf-8", "replace")
                if text.startswith("mirror:"):
                    await self._take(json.loads(text.removeprefix("mirror:")))
        except (OSError, ValueError) as error:
            ended = f"녹화를 이어가지 못했어요: {error}"
        async with self._fresh:
            self._error = ended
            self._fresh.notify_all()

    async def _take(self, row: dict) -> None:
        kind = row.pop("event")
        async with self._fresh:
            if kind == "devices":
                self.devices = row
            elif kind == "sample":
                self.sample = row
                if self._file is not None:
                    name, stream = self._file
                    stream.write(json.dumps({**row, "t": row["t"] - self._origin}) + "\n")
                    self.counts[name] += 1
            self._fresh.notify_all()

    async def _send(self, command: str) -> None:
        self._process.stdin.write((command + "\n").encode())
        await self._process.stdin.drain()

    async def wait(self, ready: Callable[[], bool], timeout: float | None = None) -> bool:
        async with self._fresh:
            try:
                async with asyncio.timeout(timeout):
                    await self._fresh.wait_for(lambda: self._error is not None or ready())
            except TimeoutError:
                return False
        if self._error is not None:
            raise RuntimeError(self._error)
        return True

    async def start(self) -> None:
        if not await self.wait(lambda: self.sample is not None, 20):
            raise RuntimeError("SteamVR에서 위치를 받지 못했어요")
        asked = False
        while True:
            self.devices = None
            await self._send("devices")
            if not await self.wait(lambda: self.devices is not None, 5):
                raise RuntimeError("SteamVR에서 기기 정보를 받지 못했어요")
            if all(self.devices[hand]["controller_type"] for hand in ("left", "right")):
                return
            if not asked:
                asked = True
                await self.say("준비", "컨트롤러를 켜 주세요", "양손 모두 켜지면 시작해요")
            await asyncio.sleep(1)

    async def say(self, status: str, title: str, detail: str = "") -> None:
        print(f"[{status}] {title} / {detail}", flush=True)
        self._caption += 1
        path = self._captions / f"{self._caption:04}.png"
        draw_caption(path, status, title, detail)
        await self._send(f"show {self.caption_height} {path}")

    async def hide(self) -> None:
        await self._send("hide")

    def mark(self, event: str, **fields: object) -> None:
        name = self._file[0] if self._file else None
        moment = self.sample["t"] - self._origin if self._file else None
        with (self._output / "events.jsonl").open("a", encoding="utf-8") as out:
            print(json.dumps({"recording": name, "t": moment, "event": event, **fields}), file=out)

    @contextlib.contextmanager
    def recording(self, name: str):
        path = self._output / f"{name}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            self._origin = self.sample["t"]
            self.counts[name] = 0
            self._file = (name, stream)
            try:
                yield
            finally:
                self._file = None

    def pressed(self, hand: str, *controls: str) -> bool:
        return all((self.sample[hand][name] or 0) > PRESSED for name in controls)

    def lost(self, *hands: str) -> bool:
        return any(
            self.sample[hand][name] is None for hand in hands for name in ("trigger", "grip")
        )

    def _both(self) -> bool:
        return self.pressed("left", "grip") and self.pressed("right", "grip")

    async def gate(self, status: str, title: str, detail: str) -> bool:
        await self.say(status, title, detail)
        while True:
            await self.wait(self._both)
            started = self.sample["t"]
            await self.wait(lambda: not self._both() or self.sample["t"] - started >= 3)
            held = self.sample["t"] - started
            if held >= 3:
                await self.say(status, "건너뛸게요", "그립을 놓아 주세요")
                await self.wait(lambda: not self._both())
                return False
            if held >= 0.7 and not self.lost("left", "right"):
                return True


GATE = "양손 그립을 함께 1초 눌렀다 떼면 시작, 3초는 건너뛰기"


async def hold_gestures(
    recorder: Recorder, status: str, hand: str, count: int, title: str, detail: str
) -> None:
    def chord() -> bool:
        return recorder.pressed(hand, "trigger", "grip")

    done = 0
    await recorder.say(f"{status} · 0/{count}", title, detail)
    while done < count:
        await recorder.wait(chord)
        started = recorder.sample["t"]
        await recorder.wait(lambda: not chord())
        held = recorder.sample["t"] - started
        lost = recorder.lost(hand)
        counted = held >= 0.3 and not lost
        recorder.mark("hold", hand=hand, held_s=round(held, 3), counted=counted, input_lost=lost)
        if not counted:
            continue
        done += 1
        if done < count:
            await recorder.say(f"{status} · {done}/{count}", "좋아요, 팔을 내렸다가 다시", detail)
    await recorder.say(f"{status} · {count}/{count}", "다 했어요", "잠깐 쉬세요")
    await asyncio.sleep(2)


VOICE_DETAIL = "명령을 말하는 척하고 손을 떼면 1번이에요"


async def voice_phase(recorder: Recorder, number: int, hand: str, count: int) -> None:
    label = "왼손" if hand == "left" else "오른손"
    status = f"{number}/5 {label} 음성 동작"
    title = f"{label}을 머리 옆에 대고 트리거+그립"
    if not await recorder.gate(status, title, GATE):
        return
    with recorder.recording(f"{number}-{hand}"):
        await hold_gestures(recorder, status, hand, count, title, VOICE_DETAIL)


class PracticePhotos:
    def __init__(self, recorder: Recorder, process: asyncio.subprocess.Process, home: Path) -> None:
        self._recorder = recorder
        self._process = process
        self._home = home
        self._revision = 0
        self._photo: dict | None = None
        self._changed = asyncio.Event()
        self._ended = False
        self.ready = False
        self.pulled = False
        self.released = False
        self.faded = False

    async def listen(self) -> None:
        async for line in self._process.stdout:
            self._hear(json.loads(line))
            self._changed.set()
        self._ended = True
        self._changed.set()

    def _hear(self, value: dict) -> None:
        kind = value["type"]
        self.ready |= kind == "photo_ready"
        if self._photo is None or value.get("photo_id") != self._photo["photo_id"]:
            return
        if kind == "photo_interaction":
            fields = {k: v for k, v in value.items() if k not in ("type", "photo_id", "attempt_id")}
            self._recorder.mark("photo", **fields)
            self.released |= value["interaction"] in ("hold_released", "photo_placed")
            self.faded |= value["interaction"] == "photo_faded"
        elif kind == "photo_pull":
            self.pulled = True
            self._photo |= {"attempt_id": 1, "phase": "requesting", "visible": True}
            self._publish()

    def _tell(self, message: dict) -> None:
        self._process.stdin.write(json.dumps(message).encode() + b"\n")

    def _publish(self) -> None:
        self._revision += 1
        self._tell({"type": "photo_snapshot", "revision": self._revision, "photo": self._photo})

    async def start(self) -> None:
        self._tell(
            {
                "type": "start",
                "contract": 1,
                "backend": "openvr",
                "model": str(MASK_MODEL),
                "runtime": str(MASK_RUNTIME),
                "wrist_calibration": _saved_wrist(),
            }
        )
        self._publish()
        if not await self.until(lambda: self.ready, 20):
            raise RuntimeError("사진 창을 켜지 못했어요")

    def offer(self, number: int, count: int) -> None:
        path = self._home / f"practice-{number}-{self._revision}.png"
        image = Image.new("RGB", (1920, 1080), (238, 120, 96))
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(str(FONT), 150, index=1)
        draw.text((960, 480), "연습 사진", font=font, fill="white", anchor="mm")
        draw.text((960, 690), f"{number} / {count}", font=font, fill="white", anchor="mm")
        image.save(path)
        stat = path.stat()
        self.pulled = self.released = self.faded = False
        self._photo = {
            "photo_id": str(uuid4()),
            "path": str(path),
            "expected_file_id": [str(stat.st_dev), str(stat.st_ino)],
            "file_size": stat.st_size,
            "shutter_unix_ms": int(time.time() * 1000),
            "attempt_id": 0,
            "target_language": "ko",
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
        self._publish()

    def finish(self) -> None:
        self._photo["phase"] = "no_text"
        self._publish()

    def clear(self) -> None:
        self._photo = None
        self._publish()

    async def until(self, ready: Callable[[], bool], timeout: float) -> bool:
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(timeout):
                while not ready():
                    if self._ended:
                        raise RuntimeError("사진 창이 꺼졌어요. photo.log를 확인해 주세요")
                    self._changed.clear()
                    await self._changed.wait()
        return ready()


def _saved_wrist() -> dict | None:
    try:
        return json.loads((Path(os.environ["LOCALAPPDATA"]) / WRIST).read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None


@contextlib.asynccontextmanager
async def practice_photos(
    recorder: Recorder, overlay: Path, home: Path, output: Path, env: Mapping[str, str]
) -> AsyncIterator[PracticePhotos]:
    stage = home / "photo"
    stage.mkdir(exist_ok=True)
    executable = stage / overlay.name
    shutil.copyfile(overlay, executable)
    shutil.copyfile(LOADER, stage / LOADER.name)
    with (output / "photo.log").open("wb") as log:
        process = await asyncio.create_subprocess_exec(
            executable,
            "--role",
            "photo",
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env={**os.environ, **env},
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        photos = PracticePhotos(recorder, process, stage)
        listening = asyncio.create_task(photos.listen())
        try:
            await photos.start()
            yield photos
        finally:
            process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), 5)
            except TimeoutError:
                process.kill()
                await process.wait()
            await listening


async def photo_phase(
    recorder: Recorder,
    number: int,
    count: int,
    overlay: Path,
    home: Path,
    output: Path,
    env: Mapping[str, str],
) -> None:
    status = f"{number}/5 사진 당기기"
    title = "오른 손목의 아이콘을 왼손으로 당기기"
    detail = "왼손 그립으로 잡아서 쭉 당긴 뒤 놓으세요"
    async with practice_photos(recorder, overlay, home, output, env) as photos:
        if not await recorder.gate(status, title, GATE):
            return
        with recorder.recording(f"{number}-photo"):
            done = missed = 0
            while done < count:
                await recorder.say(f"{status} · {done}/{count}", title, detail)
                photos.offer(done + 1, count)
                recorder.mark("offer", attempt=done + 1)
                if not await photos.until(lambda: photos.pulled, OFFER_SECONDS):
                    recorder.mark("offer_expired", attempt=done + 1)
                    photos.clear()
                    missed += 1
                    if missed == MISSED_OFFERS:
                        recorder.mark("photo_skipped", done=done)
                        await recorder.say(status, "사진은 건너뛸게요", "다음으로 넘어가요")
                        await asyncio.sleep(2)
                        return
                    await recorder.say(
                        f"{status} · {done}/{count}", "아이콘이 사라졌어요", "곧 다시 나와요"
                    )
                    await asyncio.sleep(2)
                    continue
                missed = 0
                done += 1
                await asyncio.sleep(1)
                photos.finish()
                await photos.until(lambda: photos.released, 20)
                await recorder.say(
                    f"{status} · {done}/{count}", "좋아요", "양팔을 편하게 내려 주세요"
                )
                await photos.until(lambda: photos.faded, 6)
                photos.clear()
                await asyncio.sleep(1)
    await recorder.say(f"{status} · {count}/{count}", "다 했어요", "잠깐 쉬세요")
    await asyncio.sleep(2)


async def daily_phase(recorder: Recorder, number: int, minutes: float) -> None:
    status = f"{number}/5 평소처럼 놀기"
    if not await recorder.gate(status, f"{minutes:g}분 동안 평소처럼 놀아 주세요", GATE):
        return
    with recorder.recording(f"{number}-daily"):
        await recorder.say(status, "머리 만지기, 물건 잡기, 인사하기", "안내는 곧 사라져요")
        ends = recorder.sample["t"] + minutes * 60
        await recorder.wait(lambda: recorder.sample["t"] >= min(ends, ends - minutes * 60 + 6))
        await recorder.hide()
        await recorder.wait(lambda: recorder.sample["t"] >= ends)
    await recorder.say(status, "다 했어요", "잠깐 쉬세요")
    await asyncio.sleep(2)


async def posture_phase(recorder: Recorder, number: int) -> None:
    for index, (title, note, count) in enumerate(POSTURES, 1):
        status = f"{number}/5 여러 자세 {index}/{len(POSTURES)}"
        if not await recorder.gate(status, title, f"{note}\n{GATE}"):
            continue
        with recorder.recording(f"{number}-posture-{index}"):
            await hold_gestures(
                recorder, status, "left", count, "왼손을 머리 옆에 대고 트리거+그립", VOICE_DETAIL
            )


async def record(
    probe: Path,
    overlay: Path,
    output: Path,
    *,
    phases: list[int],
    count: int = 10,
    minutes: float = 5,
    env: Mapping[str, str] | None = None,
) -> dict[str, int]:
    env = env or {}
    output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="puri-vr-record-", ignore_cleanup_errors=True) as temp:
        home = Path(temp)
        captions = home / "captions"
        captions.mkdir()
        with (output / "recorder.log").open("wb") as log:
            process = await asyncio.create_subprocess_exec(
                _stage(probe, home),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                cwd=home,
                env={**os.environ, **env},
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            process.stdin.write(b"record\n")
            recorder = Recorder(process, output, captions)
            try:
                await recorder.start()
                (output / "session.json").write_text(
                    json.dumps({"devices": recorder.devices, "phases": phases, "count": count}),
                    encoding="utf-8",
                )
                for phase in phases:
                    if phase in (1, 2):
                        await voice_phase(recorder, phase, PHASES[phase], count)
                    elif phase == 3:
                        recorder.caption_height = CAPTION_HIGH
                        await photo_phase(recorder, phase, count, overlay, home, output, env)
                        recorder.caption_height = CAPTION_LOW
                    elif phase == 4:
                        await daily_phase(recorder, phase, minutes)
                    else:
                        await posture_phase(recorder, phase)
                await recorder.say("녹화 끝", "모두 끝났어요, 고마워요", "헤드셋을 벗어도 돼요")
                await asyncio.sleep(3)
            finally:
                process.stdin.close()
                try:
                    await asyncio.wait_for(process.wait(), 5)
                except TimeoutError:
                    process.kill()
                    await process.wait()
            return recorder.counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Record guided VR motions for replay.")
    parser.add_argument("probe", type=Path, help="Built null_mirror.exe")
    parser.add_argument("--overlay", type=Path, help="Built PuriPulyHeartOverlay.exe")
    parser.add_argument("--phases", default="1,2,3,4,5", help="Comma-separated phases to record")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--minutes", type=float, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    phases = [int(value) for value in args.phases.split(",")]
    if not set(phases) <= PHASES.keys():
        parser.error("phases must be 1 through 5")
    overlay = args.overlay or args.probe.parent.parent / "PuriPulyHeartOverlay.exe"
    if 3 in phases and not overlay.exists():
        parser.error(f"build PuriPulyHeartOverlay first: {overlay}")
    if "vrserver.exe" not in _running():
        parser.error("SteamVR을 켜고 헤드셋을 연결한 뒤 다시 실행해 주세요")
    if _app_running():
        parser.error("퓨리퓨리가 켜져 있으면 동작에 반응해요. 끄고 다시 실행해 주세요")
    output = args.output or ROOT / "build/vr-recordings" / time.strftime("%Y%m%d-%H%M%S")
    counts = asyncio.run(
        record(args.probe, overlay, output, phases=phases, count=args.count, minutes=args.minutes)
    )
    print(output)
    for name, samples in counts.items():
        print(f"  {name}: {samples}")


def _app_running() -> bool:
    listing = subprocess.run(
        ["tasklist", "/fi", "imagename eq PuriPulyHeart.exe", "/fo", "csv", "/nh"],
        capture_output=True,
        check=True,
        text=True,
        errors="replace",
    )
    return "PuriPulyHeart.exe" in listing.stdout


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
