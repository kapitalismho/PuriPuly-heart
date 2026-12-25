from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import unicodedata
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar, cast

import numpy as np

from puripuly_heart.core.local_asr.local_stt_assets import (
    KANARIA_JAPANESE_MODEL_ID,
    LocalKanariaLoadError,
)
from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_CPU_DIRECT_PROVIDER_BY_MODEL
from puripuly_heart.core.owned_thread import run_owned_thread_call, wait_for_owned_future
from puripuly_heart.providers.stt.local_session import (
    LOCAL_ASR_SAMPLE_RATE_HZ,
    LocalOfflineSTTBackend,
)
from puripuly_heart.runtime_layout import current_runtime_layout

logger = logging.getLogger(__name__)

KANARIA_WORKER_DIRNAME = "kanaria_asr_worker"
KANARIA_WORKER_EXECUTABLE = "PuriPulyHeartKanariaASRWorker.exe"
KANARIA_ORT_DYLIB = "onnxruntime.dll"
KANARIA_BEAM_SIZE = 4
KANARIA_MAX_SAMPLES = LOCAL_ASR_SAMPLE_RATE_HZ * 600
KANARIA_READY_TIMEOUT_S = 60.0
KANARIA_CLOSE_TIMEOUT_S = 5.0
_T = TypeVar("_T")


class LocalKanariaInferenceError(RuntimeError):
    pass


class KanariaWorkerRequestError(RuntimeError):
    pass


class KanariaWorkerFailure(RuntimeError):
    pass


def kanaria_worker_executable() -> Path:
    return current_runtime_layout().native(KANARIA_WORKER_DIRNAME, KANARIA_WORKER_EXECUTABLE)


def kanaria_ort_dylib(executable: Path) -> Path:
    return executable.with_name(KANARIA_ORT_DYLIB)


def kanaria_worker_command(
    executable: Path, *, model_dir: Path, threads: int, await_hotwords: bool
) -> list[str]:
    command = [
        str(executable),
        "--model-dir",
        str(model_dir),
        "--ort-dylib",
        str(kanaria_ort_dylib(executable)),
        "--threads",
        str(threads),
        "--beam-size",
        str(KANARIA_BEAM_SIZE),
    ]
    if await_hotwords:
        command.append("--await-hotwords")
    return command


def _kana_reading(term: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", term)
    if not normalized:
        return []
    reading = []
    for char in normalized:
        code = ord(char)
        if 0x30A1 <= code <= 0x30F6 or 0x30FD <= code <= 0x30FE:
            reading.append(chr(code - 0x60))
        elif 0x3041 <= code <= 0x3096 or 0x3099 <= code <= 0x309E or char == "ー":
            reading.append(char)
        elif 0x30F7 <= code <= 0x30FA:
            reading.append(chr(0x308F + code - 0x30F7) + "\u3099")
        else:
            return []
    return ["".join(reading)]


def kanaria_hotword_entries(terms: Sequence[str]) -> list[dict[str, object]]:
    return [{"surface": term, "readings": _kana_reading(term)} for term in terms]


class KanariaWorkerProcess:
    def __init__(self, command: Sequence[str]) -> None:
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._next_id = 0

    @property
    def pid(self) -> int:
        return self._process.pid

    @property
    def returncode(self) -> int | None:
        return self._process.poll()

    async def call(self, operation: Callable[[], _T], timeout_s: float) -> _T:
        loop = asyncio.get_running_loop()
        async with asyncio.timeout(timeout_s):
            return await wait_for_owned_future(
                loop.run_in_executor(None, operation), on_cancel=self.kill
            )

    def _read_message(self) -> dict[str, object]:
        stdout = self._process.stdout
        assert stdout is not None
        try:
            line = stdout.readline()
            if not line:
                raise KanariaWorkerFailure("Kanaria ASR worker closed its output")
            message = json.loads(line.decode("utf-8"))
        except OSError as exc:
            raise KanariaWorkerFailure("Cannot read from the Kanaria ASR worker") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise KanariaWorkerFailure("Kanaria ASR worker sent malformed output") from exc
        if not isinstance(message, dict):
            raise KanariaWorkerFailure("Kanaria ASR worker sent malformed output")
        return message

    def _write(self, header: dict[str, object], payload: memoryview | None = None) -> None:
        stdin = self._process.stdin
        assert stdin is not None
        try:
            stdin.write(json.dumps(header).encode("utf-8") + b"\n")
            if payload is not None:
                stdin.write(payload)
            stdin.flush()
        except OSError as exc:
            raise KanariaWorkerFailure("Cannot write to the Kanaria ASR worker") from exc

    def wait_ready(self, hotwords: Sequence[str]) -> int:
        if hotwords:
            self._write({"type": "hotwords", "entries": kanaria_hotword_entries(hotwords)})
        message = self._read_message()
        if message.get("event") == "fatal":
            raise KanariaWorkerFailure("Kanaria ASR worker failed to start")
        if message.get("event") != "ready" or message.get("protocol") != 1:
            raise KanariaWorkerFailure("Kanaria ASR worker did not announce protocol 1 readiness")
        if not hotwords:
            return 0
        counts = message.get("hotwords")
        rejected = counts.get("rejected") if isinstance(counts, dict) else None
        if not isinstance(rejected, int) or isinstance(rejected, bool):
            raise KanariaWorkerFailure("Kanaria ASR worker omitted hotword validation results")
        return rejected

    def _request(
        self, header: dict[str, object], payload: memoryview | None = None
    ) -> dict[str, object]:
        self._next_id += 1
        header["id"] = self._next_id
        self._write(header, payload)
        response = self._read_message()
        if response.get("id") != self._next_id:
            raise KanariaWorkerFailure("Kanaria ASR worker answered out of order")
        if response.get("status") == "error":
            raise KanariaWorkerRequestError("Kanaria ASR worker rejected the recognition request")
        if response.get("status") != "ok":
            raise KanariaWorkerFailure("Kanaria ASR worker sent an unexpected response")
        return response

    def recognize(self, samples_f32: np.ndarray, hotwords: Sequence[str] = ()) -> str:
        if samples_f32.size > KANARIA_MAX_SAMPLES:
            raise KanariaWorkerRequestError("Audio exceeds the Kanaria request limit")
        samples = np.asarray(samples_f32, dtype="<f4", order="C")
        header: dict[str, object] = {"type": "recognize", "samples": samples.size}
        if hotwords:
            header["hotwords"] = kanaria_hotword_entries(hotwords)
        result = self._request(header, memoryview(samples).cast("B"))
        text = result.get("text")
        if not isinstance(text, str):
            raise KanariaWorkerFailure("Kanaria ASR worker omitted recognition text")
        return text.strip()

    def kill(self) -> None:
        with suppress(OSError):
            self._process.kill()

    def close(self) -> None:
        stdin = self._process.stdin
        stdout = self._process.stdout
        assert stdin is not None and stdout is not None
        with suppress(OSError):
            stdin.close()
        try:
            self._process.wait(timeout=KANARIA_CLOSE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self.kill()
            self._process.wait()
        finally:
            stdout.close()


@dataclass(slots=True)
class LocalKanariaJapaneseSTTBackend(LocalOfflineSTTBackend):
    joins_continuations = True

    model_id: str = field(default=KANARIA_JAPANESE_MODEL_ID, init=False)
    provider_id: str = field(
        default=LOCAL_CPU_DIRECT_PROVIDER_BY_MODEL[KANARIA_JAPANESE_MODEL_ID], init=False
    )
    hotwords: tuple[str, ...] = ()
    worker_executable: Path | None = None

    def _worker_command(self) -> list[str]:
        return kanaria_worker_command(
            self.worker_executable or kanaria_worker_executable(),
            model_dir=self.model_dir,
            threads=self.num_threads,
            await_hotwords=bool(self.hotwords),
        )

    def _validate_runtime_assets(self) -> None:
        LocalOfflineSTTBackend._validate_runtime_assets(self)
        executable = self.worker_executable or kanaria_worker_executable()
        for path in (executable, kanaria_ort_dylib(executable)):
            if not path.is_file():
                raise LocalKanariaLoadError(f"Kanaria ASR runtime file is missing: {path}")

    async def _load_resource(self) -> object:
        command = self._worker_command()
        client = None

        def spawn() -> None:
            nonlocal client
            client = KanariaWorkerProcess(command)

        try:
            await run_owned_thread_call(spawn)
            assert client is not None
            rejected = await client.call(
                lambda: client.wait_ready(self.hotwords), KANARIA_READY_TIMEOUT_S
            )
        except BaseException as exc:
            if client is not None:
                client.kill()
                await self._close_resource(client)
            if isinstance(exc, TimeoutError):
                raise LocalKanariaLoadError("Kanaria ASR startup timed out") from exc
            if isinstance(exc, (KanariaWorkerFailure, OSError)):
                raise LocalKanariaLoadError(f"Kanaria ASR startup failed: {exc}") from exc
            raise
        if rejected:
            logger.warning(
                "[STT][%s] Kanaria rejected %d word recognition hints",
                self.provider_id,
                rejected,
            )
        return client

    @property
    def is_loaded(self) -> bool:
        client = cast(KanariaWorkerProcess | None, self._recognizer)
        return client is not None and not self._failed_recognizer and client.returncode is None

    @property
    def worker_pid(self) -> int | None:
        client = cast(KanariaWorkerProcess | None, self._recognizer)
        return client.pid if client is not None else None

    async def _close_resource(self, resource: object) -> None:
        await run_owned_thread_call(cast(KanariaWorkerProcess, resource).close)

    async def decode_command_f32(self, samples_f32: np.ndarray, terms: tuple[str, ...]) -> str:
        async with self._decode_lock:
            return await self._decode_owned(samples_f32, terms)

    async def _decode_owned(self, samples_f32: np.ndarray, terms: tuple[str, ...] = ()) -> str:
        client = cast(KanariaWorkerProcess, await self._ensure_recognizer())
        if self._closed:
            raise RuntimeError("Local STT backend is closed")
        try:
            return await client.call(
                lambda: client.recognize(samples_f32, terms), self.active_decode_timeout_s
            )
        except KanariaWorkerRequestError as exc:
            raise LocalKanariaInferenceError(str(exc)) from exc
        except asyncio.CancelledError:
            self._failed_recognizer = True
            raise
        except (KanariaWorkerFailure, TimeoutError) as exc:
            self._failed_recognizer = True
            client.kill()
            message = (
                "Kanaria ASR recognition timed out" if isinstance(exc, TimeoutError) else str(exc)
            )
            raise LocalKanariaInferenceError(message) from exc

    def decode_failure_retryable(self, error: BaseException | None) -> bool:
        return isinstance(error, LocalKanariaInferenceError)
