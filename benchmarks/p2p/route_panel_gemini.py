from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from puripuly_heart.providers.stt.gemini_transcribe import (  # noqa: E402
    GEMINI_TRANSCRIBE_STT_MODEL,
    _build_live_config_sync,
    gemini_transcribe_language_codes,
)

CHUNK_MS = 100
IDLE_S = 2.5
MAX_WAIT_S = 12.0


def api_key(env_file: Path) -> str:
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:]
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("GEMINI_API_KEY not found")


def pcm16(path: Path) -> bytes:
    with wave.open(str(path), "rb") as stream:
        assert (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) == (16000, 1, 2)
        return stream.readframes(stream.getnframes())


def join(parts):
    out = ""
    for part in parts:
        if out and part and not out[-1].isspace() and not part[0].isspace() and out[-1].isascii() and part[0].isascii() and part[0].isalnum():
            out += " "
        out += part
    return out.strip()


async def transcribe(client, config, pcm: bytes) -> dict:
    texts = []
    step = 16000 * 2 * CHUNK_MS // 1000
    async with client.aio.live.connect(model=GEMINI_TRANSCRIBE_STT_MODEL, config=config) as session:
        done = asyncio.Event()
        last = {"t": None, "finished": False}

        async def receive():
            async for message in session.receive():
                content = getattr(message, "server_content", None)
                final = getattr(content, "input_transcription", None)
                if final is not None and (final.text or ""):
                    texts.append(final.text)
                    last["t"] = time.perf_counter()
                    if getattr(final, "finished", None):
                        last["finished"] = True
                        done.set()

        receiver = asyncio.create_task(receive())
        start = time.perf_counter()
        for offset in range(0, len(pcm), step):
            await session.send_realtime_input(audio={"data": pcm[offset : offset + step], "mime_type": "audio/pcm;rate=16000"})
            target = start + (offset + step) / 32000
            await asyncio.sleep(max(0.0, target - time.perf_counter()))
        await session.send_realtime_input(audio_stream_end=True)
        ended = time.perf_counter()
        while True:
            now = time.perf_counter()
            if done.is_set() or now - ended > MAX_WAIT_S:
                break
            if now - max(last["t"] or ended, ended) > IDLE_S:
                break
            await asyncio.sleep(0.05)
        receiver.cancel()
    return {"text": join(texts), "finished": last["finished"], "last_text_after_end_ms": None if last["t"] is None else (last["t"] - ended) * 1000}


async def main_async(args):
    from google import genai

    client = genai.Client(api_key=api_key(args.env_file))
    rows = [json.loads(l) for l in (args.directory / "asr-inputs" / f"{args.language}.jsonl").read_text(encoding="utf-8").splitlines() if l]
    if args.limit:
        rows = rows[: args.limit]
    config = _build_live_config_sync(gemini_transcribe_language_codes(args.language), ())
    out_path = args.directory / "asr-results" / f"{args.language}-{args.tag}-primary.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if out_path.exists():
        done_ids = {json.loads(l)["id"] for l in out_path.read_text(encoding="utf-8").splitlines() if l and json.loads(l)["status"] == "ok"}
    queue = [r for r in rows if r["id"] not in done_ids]
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    count = {"n": 0}

    async def one(row):
        async with sem:
            pcm = pcm16(args.directory / "asr-data" / row["path"])
            result = {k: row.get(k) for k in ("id", "language", "reference", "duration_s", "variant", "path")}
            started = time.perf_counter()
            for attempt in range(3):
                try:
                    r = await asyncio.wait_for(transcribe(client, config, pcm), timeout=60)
                    result.update(status="ok", error=None, **r)
                    break
                except Exception as error:
                    result.update(status="failed", text="", error=f"{type(error).__name__}: {str(error)[:200]}")
                    await asyncio.sleep(2 * (attempt + 1))
            result["elapsed_ms"] = result.get("last_text_after_end_ms") or 0.0
            result["wall_ms"] = (time.perf_counter() - started) * 1000
            result["model"] = GEMINI_TRANSCRIBE_STT_MODEL
            async with lock:
                with out_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                count["n"] += 1
                if count["n"] % 25 == 0 or result["status"] != "ok":
                    print(f"{count['n']}/{len(queue)} {result['status']} {result.get('error') or ''}", flush=True)

    await asyncio.gather(*(one(r) for r in queue))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--language", required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--tag", default="gemini")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
