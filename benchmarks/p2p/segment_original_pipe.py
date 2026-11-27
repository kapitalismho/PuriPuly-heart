from __future__ import annotations

import asyncio
import ctypes
import io
import time
import wave
from ctypes import wintypes
from dataclasses import asdict
from pathlib import WindowsPath
from uuid import uuid4

from . import source_latency as source


kernel = ctypes.WinDLL("kernel32", use_last_error=True)
create = kernel.CreateNamedPipeW
create.argtypes = [wintypes.LPCWSTR, *(wintypes.DWORD,) * 6, wintypes.LPVOID]
create.restype = wintypes.HANDLE
connect = kernel.ConnectNamedPipe
connect.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
connect.restype = wintypes.BOOL
write = kernel.WriteFile
write.argtypes = [wintypes.HANDLE, wintypes.LPCVOID, wintypes.DWORD,
                  ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
write.restype = wintypes.BOOL
close = kernel.CloseHandle
close.argtypes = [wintypes.HANDLE]
close.restype = wintypes.BOOL
INVALID_HANDLE = ctypes.c_void_p(-1).value
PIPE_ACCESS_OUTBOUND = 2
FILE_FLAG_FIRST_PIPE_INSTANCE = 0x80000
PIPE_NOWAIT = 1
PIPE_REJECT_REMOTE_CLIENTS = 8
ERROR_PIPE_CONNECTED = 535
ERROR_PIPE_LISTENING = 536


class PipePath(WindowsPath):
    def resolve(self, strict=False):
        return self


class MemoryWaveFactory(source.ObservedFactory):
    def __init__(self, worker):
        super().__init__(worker)
        self.waves = {}
        self.activations = {}
        self.last_response = {}
        self.worker_pids = set()
        self.encoded_paths = set()

    def encode(self, path, samples):
        clipped = source.np.clip(samples, -1.0, 1.0)
        clipped *= 32767.0
        pcm = clipped.astype("<i2", order="C")
        output = io.BytesIO()
        with wave.open(output, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(16000)
            writer.writeframes(memoryview(pcm).cast("B"))
        self.waves[path] = output.getvalue()
        self.encoded_paths.add(path)

    async def start(self, **kwargs):
        client = await self.factory.start(**kwargs)
        self.worker_pids.add(client.pid)
        return MemoryWaveClient(client, self)


class MemoryWaveClient:
    def __init__(self, client, owner):
        self.client, self.owner = client, owner

    def __getattr__(self, name):
        return getattr(self.client, name)

    async def activate(self, **kwargs):
        activation = await self.client.activate(**kwargs)
        self.owner.activations[kwargs["channel"]] = asdict(activation)
        return activation

    async def transcribe(self, *, audio_path, request_id, channel, **kwargs):
        if audio_path.exists():
            raise RuntimeError("unexpected audio file at the native worker boundary")
        data = self.owner.waves.pop(audio_path)
        name = rf"\\.\pipe\puri-source-compare-{uuid4().hex}"
        handle = create(name, PIPE_ACCESS_OUTBOUND | FILE_FLAG_FIRST_PIPE_INSTANCE,
                        PIPE_NOWAIT | PIPE_REJECT_REMOTE_CLIENTS, 1, len(data), 0, 0, None)
        if handle == INVALID_HANDLE:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            async with asyncio.TaskGroup() as tasks:
                feeder = tasks.create_task(deliver(handle, data))
                try:
                    response = await self.client.transcribe(
                        audio_path=PipePath(name), request_id=request_id, channel=channel, **kwargs,
                    )
                except BaseException:
                    feeder.cancel()
                    raise
            self.owner.last_response[channel] = {
                "request_id": request_id, "at_ns": time.perf_counter_ns(),
                "decode_seconds": response.decode_seconds, "audio_seconds": response.audio_seconds,
                "worker_pid": self.client.pid,
            }
            return response
        finally:
            if not close(handle):
                raise ctypes.WinError(ctypes.get_last_error())


async def deliver(handle, data):
    deadline = time.monotonic() + 4
    while not connect(handle, None):
        error = ctypes.get_last_error()
        if error == ERROR_PIPE_CONNECTED:
            break
        if error != ERROR_PIPE_LISTENING:
            raise ctypes.WinError(error)
        if time.monotonic() >= deadline:
            raise TimeoutError("local native worker never opened the audio pipe")
        await asyncio.sleep(.001)
    count = wintypes.DWORD()
    if not write(handle, data, len(data), ctypes.byref(count), None):
        raise ctypes.WinError(ctypes.get_last_error())
    if count.value != len(data):
        raise RuntimeError("local native worker did not receive a complete in-memory WAV")
