from __future__ import annotations

import ctypes as C
import subprocess
import threading
import time
import types

import psutil

from device import device_gates, dxgi_adapters, match_adapter, probe_selected, read_dedicated_counter, vulkan_ids
from limits import E4B_AVAILABLE_BYTES, E4B_PRIVATE_LIMIT_BYTES, REFERENCE_ENVELOPES, SUSTAINED_SECONDS, admission_limits, pressure_since

HISTORICAL_SAMPLER = "c451f1b04a940f8d3e297ca58d13eefc338baee8:experiments/gemma4_26b_qat/windows_metrics.py"
RUNTIMES = {"llama-server.exe", "llama-cli.exe", "ollama.exe", "ollama app.exe", "llama-run.exe"}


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


def preflight(track, binary, selected_device, expected_adapter, env):
    required_physical, required_commit, required_device = admission_limits(track)
    ws, commit, dedicated = REFERENCE_ENVELOPES[track]
    state, blockers = {}, []
    if required_device:
        try:
            vulkan, text = probe_selected(binary, selected_device, env)
            state["package_list_devices"] = text
            dxgi = match_adapter(vulkan, vulkan_ids(), dxgi_adapters())
            sampler = METRICS.Sampler(0, dxgi["luid"])
            try:
                state["counter_add_errors"] = sampler.errors
                rows = read_dedicated_counter(sampler, METRICS.CounterItem, dxgi["luid"])
                state["wddm_raw_rows"] = rows
            finally:
                sampler.close()
            instances = [label for label, _ in rows]
            used = rows[0][1] if len(rows) == 1 else None
            observations, gpu_blockers = device_gates(vulkan, dxgi, used, instances, expected_adapter, required_device)
            state.update(observations)
            blockers.extend(gpu_blockers)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            blockers.append(f"selected device telemetry unavailable: {error}")
    state.update(headroom(), required_available_bytes=required_physical,
                 required_commit_headroom_bytes=required_commit, required_device_headroom_bytes=required_device,
                 reference_working_set_bytes=ws, reference_private_commit_bytes=commit,
                 reference_dedicated_bytes=dedicated, competing_known_runtimes=conflicts())
    if state["available_bytes"] < required_physical:
        blockers.append("available physical RAM below inherited envelope plus margin")
    if state["commit_headroom_bytes"] < required_commit:
        blockers.append("system commit headroom below inherited envelope plus margin")
    if state["competing_known_runtimes"]:
        blockers.append("competing known runtime")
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

    def start(self):
        self.worker.start()

    def trip(self, reason, sample):
        if self.process.poll() is not None:
            return
        if not self.resource_stop:
            self.resource_stop = {"reason": reason, "sample": sample}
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
                if self.process.poll() is not None:
                    break
                if self.track != "26b":
                    commit = sample.get("PrivateUsage")
                    if type(commit) is not int or commit < 0:
                        self.trip("E4B owned private commit unavailable or invalid", sample)
                        break
                    if commit > E4B_PRIVATE_LIMIT_BYTES:
                        self.trip("E4B owned private commit above 14 GiB", sample)
                        break
                low_since = pressure_since(low_since, now, sample["system_available_physical_bytes"],
                                           sample["system_commit_headroom_bytes"])
                if low_since is not None and now - low_since >= SUSTAINED_SECONDS:
                    self.trip("8 continuous sampled seconds below historical RAM/commit floor", sample)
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
        if self.track != "26b" and state["available_bytes"] < E4B_AVAILABLE_BYTES:
            self.trip("E4B available physical RAM below 1536 MiB between requests", state)
        if self.resource_stop:
            raise RuntimeError(self.resource_stop["reason"])
        if self.process.poll() is not None:
            raise RuntimeError(f"owned server exited: {self.process.returncode}")

    def close(self):
        self.stop.set()
        if self.worker.ident is not None:
            self.worker.join(timeout=5)
        self.details["sampler_settled"] = not self.worker.is_alive()
