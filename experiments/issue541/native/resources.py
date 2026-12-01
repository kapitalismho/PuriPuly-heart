from __future__ import annotations

import ctypes as C
import subprocess
import threading
import time
import types

import psutil

HISTORICAL_SAMPLER = "c451f1b04a940f8d3e297ca58d13eefc338baee8:experiments/gemma4_26b_qat/windows_metrics.py"
MIB = 1024**2
GIB = 1024 * MIB
RUNTIMES = {"llama-server.exe", "llama-cli.exe", "ollama.exe", "ollama app.exe", "llama-run.exe"}
ENVELOPES = {"cpu": (5841555456, 3476008960, 0),
             "vulkan": (3611041792, 3825758208, 2854768640),
             "26b": (10519420928, 19011859097, 8697308774)}


def historical_sampler():
    module = types.ModuleType("issue254_windows_metrics")
    source = subprocess.check_output(["git", "show", HISTORICAL_SAMPLER], timeout=15)
    exec(compile(source, HISTORICAL_SAMPLER, "exec"), vars(module))
    return module


METRICS = historical_sampler()
KERNEL = C.WinDLL("kernel32", use_last_error=True)


def headroom():
    state = METRICS.MemoryStatus()
    state.length = C.sizeof(state)
    if not KERNEL.GlobalMemoryStatusEx(C.byref(state)):
        raise C.WinError(C.get_last_error())
    return {"physical_total_bytes": state.total_physical,
            "available_bytes": state.available_physical,
            "commit_headroom_bytes": state.available_pagefile,
            "commit_ceiling_bytes": state.total_pagefile}


def conflicts(exclude=None):
    return [{"pid": p.pid, "name": p.info["name"]} for p in psutil.process_iter(["name"], ad_value="")
            if p.pid != exclude and (p.info["name"] or "").lower() in RUNTIMES]


def preflight(track, adapter, device_bytes):
    state = headroom()
    ws, commit, dedicated = ENVELOPES[track]
    physical_margin = 512 * MIB if track == "26b" else (1536 + 128) * MIB
    commit_margin = 512 * MIB if track == "26b" else (512 + 128) * MIB
    state.update(required_available_bytes=max(ws + physical_margin, 16_000_000_000 if track == "26b" else 0),
                 required_commit_headroom_bytes=commit + commit_margin,
                 reference_working_set_bytes=ws, reference_private_commit_bytes=commit,
                 reference_dedicated_bytes=dedicated, adapter=adapter,
                 device_dedicated_total_bytes=device_bytes, competing_known_runtimes=conflicts())
    if dedicated and adapter:
        sampler = METRICS.Sampler(0, adapter)
        try:
            state["adapter_dedicated_before_bytes"] = sampler.sample()["device_gpu_dedicated_bytes"]
            state["counter_add_errors"] = sampler.errors
        finally:
            sampler.close()
    blockers = []
    if state["available_bytes"] < state["required_available_bytes"]:
        blockers.append("available physical RAM below inherited envelope plus margin")
    if state["commit_headroom_bytes"] < state["required_commit_headroom_bytes"]:
        blockers.append("system commit headroom below inherited envelope plus margin")
    if state["competing_known_runtimes"]:
        blockers.append("competing known runtime")
    if dedicated:
        observed = state.get("adapter_dedicated_before_bytes")
        if device_bytes is None or observed is None:
            blockers.append("adapter capacity or dedicated-use counter unavailable")
        elif device_bytes - observed < dedicated + 512 * MIB:
            blockers.append("GPU dedicated headroom below historical or policy need plus 512 MiB margin")
    state["blockers"] = blockers
    return state


class Watchdog:
    def __init__(self, process, track, adapter, started):
        self.process = process
        self.track = track
        self.adapter = adapter or "unmatched"
        self.started = started
        self.phase = "load"
        self.stop = threading.Event()
        self.resource_stop = None
        self.samples = []
        self.details = {}
        self.worker = threading.Thread(target=self.sample_loop, daemon=True)
        self.worker.start()

    def trip(self, reason, sample):
        if not self.resource_stop:
            self.resource_stop = {"reason": reason, "sample": sample}
        if self.process.poll() is None:
            self.process.terminate()

    def sample_loop(self):
        sampler = None
        low_since = None
        try:
            sampler = METRICS.Sampler(self.process.pid, self.adapter)
            self.details["counter_add_errors"] = sampler.errors
            while not self.stop.is_set() and self.process.poll() is None:
                sample = sampler.sample()
                now = sample["time"]
                sample.update(time=now - self.started, phase=self.phase, pid=self.process.pid)
                self.samples.append(sample)
                low = (sample["system_available_physical_bytes"] < 256 * MIB or
                       sample["system_commit_headroom_bytes"] < 512 * MIB)
                low_since = (low_since if low_since is not None else now) if low else None
                if low_since is not None and now - low_since >= 8:
                    self.trip("8 continuous sampled seconds below historical RAM/commit floor", sample)
                    break
                if self.track != "26b" and sample.get("PrivateUsage", 0) > 14 * GIB:
                    self.trip("E4B owned private commit above 14 GiB", sample)
                    break
                self.stop.wait(max(0, 0.25 - (time.perf_counter() - now)))
        except Exception as error:
            self.trip(f"monitor failed: {type(error).__name__}: {error}", {})
        finally:
            if sampler:
                self.details["counter_instances"] = sampler.instances
                sampler.close()

    def checkpoint(self):
        state = headroom()
        if self.track != "26b" and state["available_bytes"] < 1536 * MIB:
            self.trip("E4B available physical RAM below 1536 MiB between requests", state)
        if self.resource_stop:
            raise RuntimeError(self.resource_stop["reason"])
        if self.process.poll() is not None:
            raise RuntimeError(f"owned server exited: {self.process.returncode}")

    def close(self):
        self.stop.set()
        self.worker.join(timeout=5)
        self.details["sampler_settled"] = not self.worker.is_alive()
