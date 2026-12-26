"""Replay the app's local Gemma requests on two GPU backends of llama.cpp, side by side.

The launch arguments, request bodies, prompt and model hashes come from protocol/values, where the
tests of the Rust core hold the shipped app to them.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import hashlib
import json
import os
import platform
import re
import socket
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.asr.resources import ResourceSampler, display_drivers, sha256

VALUES = ROOT / "protocol/values"
GEMMA = json.loads((VALUES / "gemma/decisions.json").read_text(encoding="utf-8"))
PROMPTS = json.loads((VALUES / "gemma/prompts.json").read_text(encoding="utf-8"))
CATALOG = json.loads((VALUES / "models/catalog.json").read_text(encoding="utf-8"))
WARM_UP, TRANSLATE = (r["body"] for r in GEMMA["requests"] if r["path"] == "/completion")
BUILD, COMMIT = next(
    found.groups()
    for version in GEMMA["versions"]
    if version["fits"]
    and (found := re.search(r"build (\d+), commit ([0-9a-f]{40})\)", version["text"]))
)
VERSION = re.compile(r"^version: \S+ \(build (\d{1,9}), commit ([0-9a-f]{9,40})\)\r?$", re.M)
DEVICE = re.compile(r"((?:Vulkan|CUDA)\d+)\s*:\s*(.+?)(?:\s*\([^)]*\))?", re.I)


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
    excluded = {"HF_TOKEN", "GGML_BACKEND_PATH"}
    if os.name == "nt":
        excluded |= {"APPDATA", "PROGRAMDATA", "PATH"}
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.upper().startswith(("LLAMA_ARG_", "CUDA_", "GGML_CUDA_", "GGML_VK_"))
        and name.upper() not in excluded
    }
    if os.name == "nt":
        system = Path(os.environ["SystemRoot"])
        env["PATH"] = os.pathsep.join(map(str, (server.parent, system / "System32", system)))
    else:
        env["CUDA_DISABLE_PTX_JIT"] = "1"
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, (str(server.parent), env.get("LD_LIBRARY_PATH")))
        )
    return env


def ask_server(server, question):
    answer = subprocess.run(
        [server, question],
        env=environment(server),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=True,
    )
    return answer.stdout


def probe(server, backend, gpu):
    version = VERSION.search(text := ask_server(server, "--version"))
    if not version or version[1] != BUILD or not COMMIT.startswith(version[2]):
        raise RuntimeError(f"Expected llama.cpp build {BUILD} ({COMMIT}): {text}")
    listing = ask_server(server, "--list-devices")
    found = filter(None, (DEVICE.fullmatch(line.strip()) for line in listing.splitlines()))
    names = {
        device: name
        for device, name in (match.groups() for match in found)
        if device.startswith(backend) and gpu.casefold() in name.casefold()
    }
    if len(names) != 1:
        raise RuntimeError(f"Expected one {backend} device matching {gpu}: {listing}")
    ((device, name),) = names.items()
    return {"device": device, "name": name, "server_sha256": sha256(server)}


def server_command(server, model, path, device, port):
    launch = next(
        launch["command"]
        for launch in GEMMA["launches"]
        if launch["model"] == model and launch["route"] == "vulkan"
    )
    cache = launch.index("--slot-save-path")
    command = [str(server), *launch[1:cache], *launch[cache + 2 :], "--verbosity", "4"]
    for option, value in (("--model", path), ("--device", device), ("--port", port)):
        command[command.index(option) + 1] = str(value)
    return command


async def wait_until_ready(client):
    while True:
        try:
            if (await client.get("/health")).status_code == 200:
                return
        except httpx.TransportError:
            pass
        await asyncio.sleep(0.15)


async def complete(client, body, slot, prompt, message):
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": message}]
    question = {"messages": messages, "add_generation_prompt": True}
    templated = (await client.post("/apply-template", json=question)).raise_for_status().json()
    asked = {**body, "prompt": templated["prompt"], "id_slot": slot}
    return (await client.post("/completion", json=asked)).raise_for_status().json()


def metrics(timings):
    return {
        "prompt_tokens": timings["prompt_n"],
        "cached_prompt_tokens": timings.get("cache_n"),
        "completion_tokens": timings["predicted_n"],
        "prompt_ms": timings["prompt_ms"],
        "generation_ms": timings["predicted_ms"],
        "generation_tps": timings["predicted_per_second"],
        "drafted_tokens": timings.get("draft_n"),
        "accepted_tokens": timings.get("draft_n_accepted"),
    }


def elapsed(start):
    return round((perf_counter() - start) * 1000, 3)


async def replay(client, prompt, turns, result):
    async def request(turn, slot, batch):
        start = perf_counter()
        message = f"<input>\n{turn['reference']}\n</input>"
        answer = await complete(client, TRANSLATE, slot, prompt, message)
        text = answer["content"].strip()
        return {
            "elapsed_ms": elapsed(start),
            "batch_start_ms": round((start - batch) * 1000, 3),
            "slot": slot,
            "turn": turn["id"],
            "output": text,
            "check_output": not re.search("[A-Za-z]", text) or bool(re.search("[가-힣<]", text)),
            **metrics(answer["timings"]),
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


async def trial(server, device, path, model, prompt, turns, gpu, result):
    with socket.create_server(("127.0.0.1", 0)) as reserved:
        port = reserved.getsockname()[1]
    command = server_command(server, model, path, device, port)
    result["profile"] = [path.name if arg == str(path) else arg for arg in command[1:]]
    client = httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{port}", timeout=httpx.Timeout(5, read=120), trust_env=False
    )
    with tempfile.TemporaryFile() as log:
        start = perf_counter()
        process = await asyncio.create_subprocess_exec(
            *command, cwd=server.parent, env=environment(server), stdout=log, stderr=log
        )
        result["pid"] = process.pid
        sampler = ResourceSampler(worker_pid=(lambda: process.pid) if gpu is None else None)
        vram = {}
        monitor = asyncio.create_task(sample_gpu(gpu, process, vram)) if gpu is not None else None
        ready = asyncio.create_task(asyncio.wait_for(wait_until_ready(client), 180))
        exited = asyncio.create_task(process.wait())
        try:
            await asyncio.wait((ready, exited), return_when=asyncio.FIRST_COMPLETED)
            if exited.done():
                raise RuntimeError(f"Server exited during startup ({process.returncode})")
            await ready
            result["health_ms"] = elapsed(start)
            for slot in (0, 1):
                await complete(client, WARM_UP, slot, prompt, " ")
            result["ready_with_prefixes_ms"] = elapsed(start)
            await replay(client, prompt, turns, result)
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
            await client.aclose()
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
        build=BUILD,
        commit=COMMIT,
        backends={},
        runs=[],
    )
    gpu = pod_gpu(args.cuda, report["host"]) if os.name != "nt" else None
    for backend, server in servers.items():
        report["backends"][backend] = probe(server, backend, args.gpu)
    names = {d["name"] for d in report["backends"].values()}
    if len(names) != 1 or (gpu is not None and report["host"]["gpu"] not in names):
        raise RuntimeError("Device names disagree; cannot establish a same-GPU comparison")
    if args.preflight:
        return
    prompt = next(
        p["system"]
        for p in PROMPTS
        if (p["prompt"], p["source"], p["target"], p["channel"]) == (None, "ko", "en", "self")
    )
    corpus = json.loads((ROOT / "benchmarks/asr/inputs/replay-ko.json").read_text(encoding="utf-8"))
    turns = [t for t in corpus["turns"] if 4 <= len(t["reference"].split()) <= 25][:12]
    report.update(
        language_pair="ko->en",
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        inputs={t["id"]: t["reference"] for t in turns},
        models={},
    )
    pci = report["host"].get("pci")
    for model, path in (("e4b", args.e4b), ("26b", args.model_26b)):
        name = f"gemma-4-{model}-"
        pinned = next(known for known in CATALOG["models"] if known["id"].startswith(name))
        asset = pinned["files"][0]
        if path.stat().st_size != asset["bytes"] or sha256(path) != asset["sha256"]:
            raise ValueError(f"Model does not match pinned {asset['path']}")
        report["models"][pinned["id"]] = asset
        for backend, server in servers.items():
            result = {"backend": backend, "model": pinned["id"]}
            report["runs"].append(result)
            device = report["backends"][backend]["device"]
            print(f"{pinned['id']} {device}", flush=True)
            try:
                await trial(server, device, path, model, prompt, turns, gpu, result)
                if result["actual_gpu"] not in names:
                    raise RuntimeError("Server and preflight GPU names disagree")
                if result["pci"] != "unknown id":
                    pci = pci or result["pci"]
                    if pci != result["pci"]:
                        raise RuntimeError("Different PCI devices; discard this comparison")
            except (RuntimeError, OSError, httpx.HTTPError) as error:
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
