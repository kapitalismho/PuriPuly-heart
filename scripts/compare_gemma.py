from __future__ import annotations

import argparse
import asyncio
import ctypes
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from benchmarks.asr.resources import ResourceSampler, display_drivers, sha256
from puripuly_heart.config.prompts import resolve_system_prompt
from puripuly_heart.core.gpu_devices import managed_process_environment
from puripuly_heart.core.local_translation.assets import e4b_gemma_spec, gemma_26b_spec
from puripuly_heart.core.local_translation.devices import parse_llama_list_devices
from puripuly_heart.core.local_translation.runtime import (
    _allocate_loopback_port,
    validate_gemma_runtime_version,
)
from puripuly_heart.core.local_translation.runtime_profile import (
    GEMMA_RUNTIME_PROFILE_VERSION,
    LLAMA_CPP_BUILD,
    LLAMA_CPP_COMMIT,
    build_gemma_server_command,
)
from puripuly_heart.core.orchestrator.translation_request import render_translation_system_prompt
from puripuly_heart.providers.llm.error_details import LLMResponseError
from puripuly_heart.providers.llm.managed_gemma import HttpxManagedGemmaTransport
from puripuly_heart.providers.llm.messages import build_translation_user_message


def host():
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    else:
        cpu = next(
            line.partition(":")[2].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        )
    return {
        "os": platform.platform(),
        "cpu": cpu,
        "logical_cores": psutil.cpu_count(),
        "ram_bytes": psutil.virtual_memory().total,
        "display_drivers": display_drivers(),
    }


def pod_gpu(server, info):
    import pynvml as nv

    capabilities = os.environ.get("NVIDIA_DRIVER_CAPABILITIES", "").split(",")
    if not {"compute", "utility", "graphics"}.issubset(capabilities):
        raise RuntimeError("Start the Pod with NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics")
    if nv.nvmlDeviceGetCount() != 1:
        raise RuntimeError("Expose exactly one GeForce GPU to this Pod")
    gpu = nv.nvmlDeviceGetHandleByIndex(0)
    pci = nv.nvmlDeviceGetPciInfo(gpu)
    info.update(
        gpu=nv.nvmlDeviceGetName(gpu),
        pci=f"{pci.domain:04x}:{pci.bus:02x}:{pci.device:02x}.0",
        driver=nv.nvmlSystemGetDriverVersion(),
        cuda_driver_api=nv.nvmlSystemGetCudaDriverVersion_v2(),
    )
    driver_branch = int(info["driver"].split(".")[0])
    full_driver = driver_branch >= 620 and info["cuda_driver_api"] >= 13050
    info["compute_capability"] = nv.nvmlDeviceGetCudaComputeCapability(gpu)
    if "GeForce" not in info["gpu"] or not (
        full_driver
        or (
            info["gpu"] == "NVIDIA GeForce RTX 4090"
            and info["compute_capability"] == (8, 9)
            and driver_branch >= 595
            and info["cuda_driver_api"] >= 13020
        )
    ):
        raise RuntimeError("Require a CUDA 13.5 driver or a native SM89 RTX 4090 on R595+")
    info["cuda_minor_compatibility"] = not full_driver
    for library in ("libcublas.so.13", "libcublasLt.so.13"):
        if not (server.parent / library).is_file():
            raise RuntimeError(f"Missing CUDA 13.5 companion library {library}")
    version = ctypes.c_int()
    runtime = ctypes.CDLL(str(server.parent / "libcudart.so.13"))
    if runtime.cudaRuntimeGetVersion(ctypes.byref(version)) or version.value != 13050:
        raise RuntimeError("Expected the matching CUDA 13.5 runtime beside llama-server")
    info["cuda_runtime_api"] = version.value
    if not full_driver:
        subprocess.run(
            [sys.executable, "-c", "from compare_gemma import probe_blas; probe_blas()"],
            cwd=Path(__file__).resolve().parent,
            env=environment(server),
            check=True,
            timeout=45,
        )
        info["cuda_native_gemm"] = True
    if gpu_processes(gpu):
        raise RuntimeError("Use an idle Pod with no other GPU processes")
    return gpu


def probe_blas():
    runtime = ctypes.CDLL("libcudart.so.13")
    blas = ctypes.CDLL("libcublas.so.13")

    def check(status):
        if status:
            raise RuntimeError(f"CUDA 13.5 GEMM preflight failed with status {status}")

    handle = ctypes.c_void_p()
    check(blas.cublasCreate_v2(ctypes.byref(handle)))
    size = 64
    data = (ctypes.c_float * (size * size))(*([1.0] * (size * size)))
    src, dst = ctypes.c_void_p(), ctypes.c_void_p()
    length = ctypes.c_size_t(ctypes.sizeof(data))
    check(runtime.cudaMalloc(ctypes.byref(src), length))
    check(runtime.cudaMalloc(ctypes.byref(dst), length))
    check(runtime.cudaMemcpy(src, data, length, 1))
    alpha, beta = ctypes.c_float(1), ctypes.c_float(0)
    check(
        blas.cublasSgemm_v2(
            handle,
            0,
            0,
            size,
            size,
            size,
            ctypes.byref(alpha),
            src,
            size,
            src,
            size,
            ctypes.byref(beta),
            dst,
            size,
        )
    )
    check(runtime.cudaMemcpy(data, dst, length, 2))
    if any(value != size for value in data):
        raise RuntimeError("CUDA 13.5 GEMM preflight returned incorrect values")


def gpu_processes(gpu):
    import pynvml as nv

    processes = nv.nvmlDeviceGetComputeRunningProcesses(gpu)
    processes.extend(nv.nvmlDeviceGetGraphicsRunningProcesses(gpu))
    return {p.pid: p.usedGpuMemory for p in processes}


async def sample_gpu(gpu, process, result):
    result.update(
        source="NVML compute + graphics, sole process on idle Pod",
        sample_interval_ms=250,
        samples=0,
    )
    while process.returncode is None:
        processes = gpu_processes(gpu)
        for pid, used in processes.items():
            if pid != result.setdefault("nvml_pid", pid):
                result["error"] = "Multiple GPU processes; cannot attribute VRAM"
                return
            result["pid_match"] = pid == process.pid
            if used is not None:
                result["samples"] += 1
                result["sampled_peak_bytes"] = max(result.get("sampled_peak_bytes", 0), used)
        await asyncio.sleep(0.25)


def environment(server):
    env = managed_process_environment(server)
    if os.name != "nt":
        env["CUDA_DISABLE_PTX_JIT"] = "1"
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, (str(server.parent), env.get("LD_LIBRARY_PATH")))
        )
    return env


async def probe(server, backend, gpu):
    await validate_gemma_runtime_version(server)
    probe = subprocess.run(
        [server, "--list-devices"],
        env=environment(server),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    devices = [
        d
        for d in parse_llama_list_devices(probe.stdout)
        if d.device_id.startswith(backend) and gpu.casefold() in d.display_name.casefold()
    ]
    if probe.returncode or len(devices) != 1:
        raise RuntimeError(f"Expected one {backend} device matching {gpu}: {probe.stdout}")
    device = devices[0]
    return {
        "device": device.device_id,
        "name": device.display_name,
        "server_sha256": sha256(server),
    }


def elapsed(start):
    return round((perf_counter() - start) * 1000, 3)


async def replay(transport, prompt, turns, result):
    async def request(turn, slot, batch):
        start = perf_counter()
        response = await transport.translate(
            system_prompt=prompt,
            user_message=build_translation_user_message(text=turn["reference"], context=""),
            slot_id=slot,
        )
        return {
            "elapsed_ms": elapsed(start),
            "batch_start_ms": round((start - batch) * 1000, 3),
            "slot": slot,
            "turn": turn["id"],
            "output": response.text,
            "check_output": not re.search("[가-힣]", response.text) or "<input>" in response.text,
            **asdict(response.metrics),
        }

    for mode, count in (("ordinary", 1), ("dual", 2)):
        rows = []
        result[mode] = {"requests": rows}
        for i in range(0, len(turns), count):
            batch = perf_counter()
            responses = await asyncio.gather(
                *(request(turns[i + slot], slot, batch) for slot in range(count)),
                return_exceptions=True,
            )
            for response in responses:
                if isinstance(response, BaseException):
                    raise response
                rows.append(response)
        result[mode]["median_ms"] = statistics.median(row["elapsed_ms"] for row in rows)


async def trial(server, device, path, spec, prompt, turns, gpu, result):
    port = _allocate_loopback_port()
    command = build_gemma_server_command(
        executable=server,
        install_dir=path.parent,
        spec=replace(spec, model_filename=path.name),
        backend="gpu",
        device=device,
        port=port,
    ) + ("--verbosity", "4")
    result["profile"] = [path.name if arg == str(path) else arg for arg in command[1:]]
    transport = HttpxManagedGemmaTransport(f"http://127.0.0.1:{port}")
    with tempfile.TemporaryFile() as log:
        start = perf_counter()
        process = await asyncio.create_subprocess_exec(
            *command, cwd=server.parent, env=environment(server), stdout=log, stderr=log
        )
        result["pid"] = process.pid
        sampler = ResourceSampler(worker_pid=(lambda: process.pid) if gpu is None else None)
        vram = {}
        monitor = asyncio.create_task(sample_gpu(gpu, process, vram)) if gpu is not None else None
        ready = asyncio.create_task(transport.wait_until_ready(timeout_s=180))
        exited = asyncio.create_task(process.wait())
        try:
            await asyncio.wait((ready, exited), return_when=asyncio.FIRST_COMPLETED)
            if exited.done():
                raise RuntimeError(f"Server exited during startup ({process.returncode})")
            await ready
            result["health_ms"] = elapsed(start)
            for slot in (0, 1):
                await transport.prepare_prefix(system_prompt=prompt, slot_id=slot)
            result["ready_with_prefixes_ms"] = elapsed(start)
            await replay(transport, prompt, turns, result)
        finally:
            ready.cancel()
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(asyncio.shield(exited), timeout=10)
                except TimeoutError:
                    process.kill()
            await exited
            await asyncio.gather(ready, return_exceptions=True)
            await transport.close()
            memory = sampler.close()
            result["server_peak_rss_bytes"] = sampler.peaks.get(process.pid)
            result["resource_errors"] = memory["resource_errors"]
            if monitor:
                await monitor
            else:
                vram = memory["worker_vram"]
                vram["scope"] = "llama-server PID; dedicated WDDM memory across adapters"
            result["vram"] = vram
            log.seek(0)
            text = log.read().decode(errors="replace")
            match = re.search(rf"using device {device} \((.+)\) \(([^)]+)\) -", text)
            layers = re.search(r"offloaded (\d+/\d+) layers to GPU", text)
            if match and layers:
                result.update(actual_gpu=match[1], pci=match[2].lower(), offloaded_layers=layers[1])
            if not match or not layers or "median_ms" not in result.get("dual", {}):
                result["device_log"] = [
                    line
                    for line in text.splitlines()
                    if "using device" in line or "offload" in line
                ]
                result["log_tail"] = text[-2000:]
        if not match or not layers or layers[1].startswith("0/"):
            raise RuntimeError("Server log did not confirm selected device and GPU offload")
        if (
            vram.get("error")
            or not vram.get("sampled_peak_bytes")
            or not result["server_peak_rss_bytes"]
        ):
            raise RuntimeError("Incomplete server memory observations")


async def compare(args, report):
    servers = {"Vulkan": args.vulkan}
    if args.cuda:
        servers["CUDA"] = args.cuda
    report.update(
        host=host(),
        build=LLAMA_CPP_BUILD,
        commit=LLAMA_CPP_COMMIT,
        profile=GEMMA_RUNTIME_PROFILE_VERSION,
        backends={},
        runs=[],
    )
    gpu = pod_gpu(args.cuda, report["host"]) if os.name != "nt" else None
    for backend, server in servers.items():
        report["backends"][backend] = await probe(server, backend, args.gpu)
    names = {d["name"] for d in report["backends"].values()}
    if len(names) != 1 or (gpu is not None and report["host"]["gpu"] not in names):
        raise RuntimeError("Device names disagree; cannot establish a same-GPU comparison")
    if args.preflight:
        return
    prompt = render_translation_system_prompt(
        resolve_system_prompt(None), source_language="en", target_language="ko"
    )
    corpus = json.loads((ROOT / "benchmarks/asr/inputs/replay-en.json").read_text(encoding="utf-8"))
    turns = [t for t in corpus["turns"] if 4 <= len(t["reference"].split()) <= 25][:12]
    report.update(
        language_pair="en->ko",
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        inputs={t["id"]: t["reference"] for t in turns},
        models={},
    )
    pci = report["host"].get("pci")
    for spec, path in ((e4b_gemma_spec(), args.e4b), (gemma_26b_spec(), args.model_26b)):
        asset = next(a for a in spec.assets if a.filename == spec.model_filename)
        if path.stat().st_size != asset.size_bytes or sha256(path) != asset.sha256:
            raise ValueError(f"Model does not match pinned {spec.model_filename}")
        report["models"][spec.model_id] = {"revision": spec.revision, **asdict(asset)}
        for backend, server in servers.items():
            result = {"backend": backend, "model": spec.model_id}
            report["runs"].append(result)
            device = report["backends"][backend]["device"]
            print(f"{spec.model_id} {device}", flush=True)
            try:
                await trial(server, device, path, spec, prompt, turns, gpu, result)
                if result["actual_gpu"] not in names:
                    raise RuntimeError("Server and preflight GPU names disagree")
                if result["pci"] != "unknown id":
                    pci = pci or result["pci"]
                    if pci != result["pci"]:
                        raise RuntimeError("Different PCI devices; discard this comparison")
            except (RuntimeError, OSError, httpx.HTTPError, LLMResponseError) as error:
                result["error"] = f"{type(error).__name__}: {error}"
            save(args, report)


def save(args, report):
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main():
    def absolute(value):
        return Path(value).resolve()

    parser = argparse.ArgumentParser(
        description="Replay managed Gemma GPU profiles without fallback"
    )
    parser.add_argument("--vulkan", type=absolute, required=True)
    parser.add_argument("--cuda", type=absolute, required=os.name != "nt")
    parser.add_argument(
        "--gpu", required=True, help="Unique GPU name substring in both device lists"
    )
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--e4b", type=absolute)
    parser.add_argument("--26b", dest="model_26b", type=absolute)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.preflight and not (args.e4b and args.model_26b):
        parser.error("Supply both --e4b and --26b GGUF files or use --preflight")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    errors = (RuntimeError, ValueError, OSError, subprocess.SubprocessError)
    if os.name != "nt":
        import pynvml as nv

        errors += (nv.NVMLError,)
    try:
        if os.name != "nt":
            nv.nvmlInit()
        try:
            asyncio.run(compare(args, report))
        finally:
            if os.name != "nt":
                nv.nvmlShutdown()
    except errors as error:
        report["error"] = f"{type(error).__name__}: {error}"
        print(report["error"], file=sys.stderr)
    finally:
        save(args, report)
    return int("error" in report or any("error" in row for row in report["runs"]))


if __name__ == "__main__":
    raise SystemExit(main())
