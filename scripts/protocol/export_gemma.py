"""Write how the Python core runs local Gemma to protocol/values/gemma/.

python scripts/protocol/export_gemma.py            write the files
python scripts/protocol/export_gemma.py --check    compare with the files already there
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from puripuly_heart.config.prompts import UNSPECIFIED_SOURCE_TEXT_REF, resolve_system_prompt
from puripuly_heart.core import gpu_devices
from puripuly_heart.core.local_translation import cuda_package, devices, runtime, runtime_profile
from puripuly_heart.core.local_translation.assets import e4b_gemma_spec, gemma_26b_spec
from puripuly_heart.core.local_translation.prefix_cache import GemmaPrefixCache
from puripuly_heart.core.orchestrator.translation_request import render_translation_system_prompt
from puripuly_heart.providers.llm.managed_gemma import HttpxManagedGemmaTransport
from puripuly_heart.providers.llm.messages import build_translation_user_message

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "protocol" / "values" / "gemma"

HOME = Path("C:/Gemma")
SERVERS = {name: HOME / name / "llama-server.exe" for name in ("cpu", "vulkan", "cuda")}
CACHE = HOME / "gemma-prefix-cache"
MODELS = {"e4b": e4b_gemma_spec(), "26b": gemma_26b_spec()}
CARD = "NVIDIA GeForce RTX 4070"
PORT = 38191
THREADS = runtime_profile.derive_thread_profile(8, 16)
VERSION = "version: 0.0.9774 (build 12774, commit 171527522)"
SYSTEM = "Translate ko to en.\n안녕"


class Process:
    returncode = None

    def __init__(self) -> None:
        self.ended = asyncio.Event()

    def terminate(self) -> None:
        self.returncode = 0
        self.ended.set()

    kill = terminate

    async def wait(self) -> int:
        await self.ended.wait()
        return 0


class Transport:
    def __init__(self, room: Room) -> None:
        self.room = room
        self.backend = room.started[-1]

    async def wait_until_ready(self, *, timeout_s: float) -> None:
        return None

    async def wait_slot_idle(self, *, slot_id: int, task_id: int | None = None) -> None:
        return None

    async def restore_prefix(self, *, filename: str, slot_id: int) -> bool:
        return False

    async def save_prefix(self, *, filename: str, slot_id: int) -> None:
        self.room.files.append(filename)

    async def prepare_prefix(self, *, system_prompt: str, slot_id: int, completion=None) -> None:
        if self.backend in self.room.no_warm_up:
            raise RuntimeError("warm-up")
        self.room.warmed.append(slot_id)

    async def translate(self, *, user_message: str, slot_id: int, **_rest):
        gate = self.room.gates[user_message] = asyncio.Event()
        self.room.asked.append((user_message, slot_id))
        await gate.wait()
        metrics = runtime.ManagedGemmaMetrics(1, 1, 1, 1.0, 1.0, 1.0)
        return runtime.ManagedGemmaResponse("text", metrics)

    async def close(self) -> None:
        return None


class Room:
    def __init__(self, *, cuda: bool, no_start: tuple = (), no_warm_up: tuple = ()) -> None:
        self.no_start = no_start
        self.no_warm_up = no_warm_up
        self.cuda = cuda
        self.started: list[str] = []
        self.commands: list[list[str]] = []
        self.files: list[str] = []
        self.warmed: list[int] = []
        self.asked: list[tuple[str, int]] = []
        self.gates: dict[str, asyncio.Event] = {}
        self.owner = runtime.ManagedGemmaRuntimeOwner(
            install_dir=HOME / "models",
            runtime_paths=runtime_profile.GemmaRuntimePaths(SERVERS["cpu"], SERVERS["vulkan"]),
            provisioner=self.nothing,
            process_factory=self.launch,
            transport_factory=lambda _url: Transport(self),
            port_allocator=lambda: PORT,
            prefix_cache=GemmaPrefixCache(CACHE),
            version_validator=self.nothing,
        )

    async def nothing(self, *_args, **_kwargs) -> None:
        return None

    async def launch(self, command: tuple[str, ...], _folder: Path) -> Process:
        backend = Path(command[0]).parent.name
        self.started.append(backend)
        self.commands.append(list(command))
        if backend in self.no_start:
            raise RuntimeError("start")
        return Process()

    def choose(self, _server: Path, device: str) -> devices.GpuSelection:
        package = cuda_package.PACKAGE if self.cuda else None
        return devices.GpuSelection(devices.LlamaDevice("Vulkan1", CARD), package)

    async def package(self, *_args, **_kwargs) -> Path:
        return SERVERS["cuda"]

    def __enter__(self) -> Room:
        self.patches = [
            patch.object(Path, "is_file", lambda _: True),
            patch.object(Path, "mkdir", lambda *_, **__: None),
            patch.object(GemmaPrefixCache, "has", lambda *_: False),
            patch.object(GemmaPrefixCache, "remember", lambda *_: None),
            patch.object(runtime, "select_gpu", self.choose),
            patch.object(runtime, "ensure_gpu_package", self.package),
            patch.object(runtime, "match_gpu", lambda *_: devices.LlamaDevice("CUDA0", CARD)),
            patch.object(runtime_profile, "load_or_detect_thread_profile", lambda: THREADS),
        ]
        for each in self.patches:
            each.start()
        return self

    def __exit__(self, *_error) -> None:
        for each in self.patches:
            each.stop()


async def starts() -> list[dict[str, object]]:
    rows = []
    for model in MODELS:
        for backend in ("cpu", "gpu"):
            if (model, backend) == ("26b", "cpu"):
                continue
            for cuda in (False, True) if backend == "gpu" else (False,):
                for no_start in ((), ("cuda",), ("vulkan",), ("cuda", "vulkan"), ("cpu", "vulkan")):
                    for no_warm_up in ((), ("cuda",), ("vulkan",), ("cpu",)):
                        row = {
                            "model": model,
                            "backend": backend,
                            "cuda": cuda,
                            "no_start": list(no_start),
                            "no_warm_up": list(no_warm_up),
                        }
                        with Room(cuda=cuda, no_start=no_start, no_warm_up=no_warm_up) as room:
                            try:
                                ready = await room.owner.prepare(
                                    backend=backend,
                                    source_language="ko",
                                    target_language="en",
                                    system_prompt=SYSTEM,
                                    provision_kwargs={},
                                    spec=MODELS[model],
                                )
                                row["effective"] = ready.effective_backend
                                row["reason"] = ready.backend_reason
                            except RuntimeError:
                                row["effective"] = row["reason"] = None
                            row["started"] = room.started
                            await room.owner.close()
                        rows.append(row)
    return rows


async def launches() -> list[dict[str, object]]:
    rows = []
    for model, backend, cuda in (
        ("e4b", "cpu", False),
        ("e4b", "gpu", False),
        ("e4b", "gpu", True),
        ("26b", "gpu", False),
        ("26b", "gpu", True),
    ):
        with Room(cuda=cuda) as room:
            ready = await room.owner.prepare(
                backend=backend,
                source_language="ko",
                target_language="en",
                system_prompt=SYSTEM,
                provision_kwargs={},
                spec=MODELS[model],
            )
            await room.owner.close()
        rows.append(
            {
                "model": model,
                "route": ready.effective_backend,
                "device": ready.device_id,
                "command": room.commands[0],
                "file": room.files[0],
            }
        )
    return rows


async def slots() -> list[dict[str, object]]:
    draw = random.Random(719)
    rows = []
    for number in range(40):
        limit = 1 if number % 4 == 0 else 2
        steps = []
        with Room(cuda=False) as room:
            running: dict[str, asyncio.Task] = {}
            for index in range(24):
                if running and (len(running) == limit or draw.random() < 0.4):
                    name = draw.choice(sorted(running))
                    room.gates[name].set()
                    await running.pop(name)
                    steps.append({"finish": int(name)})
                    continue
                name, prefix = str(index), draw.choice("aabbcde")
                before = len(room.warmed)
                running[name] = asyncio.create_task(
                    room.owner.translate(
                        backend="cpu" if limit == 1 else "gpu",
                        source_language="ko",
                        target_language="en",
                        system_prompt=prefix,
                        user_message=name,
                        spec=MODELS["e4b"],
                    )
                )
                while not room.asked or room.asked[-1][0] != name:
                    await asyncio.sleep(0.001)
                steps.append(
                    {
                        "ask": index,
                        "prefix": prefix,
                        "slot": room.asked[-1][1],
                        "warmed": len(room.warmed) > before,
                    }
                )
            for name, task in running.items():
                room.gates[name].set()
                await task
            await room.owner.close()
        rows.append({"at_once": limit, "steps": steps})
    return rows


async def requests() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        rows.append({"path": request.url.raw_path.decode(), "body": body})
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "<templated>"})
        return httpx.Response(200, json={"content": " text "})

    transport = HttpxManagedGemmaTransport("http://127.0.0.1:1")
    transport._client = httpx.AsyncClient(
        base_url="http://127.0.0.1:1", transport=httpx.MockTransport(answer)
    )
    await transport.restore_prefix(filename="a.bin", slot_id=2)
    await transport.prepare_prefix(system_prompt=SYSTEM, slot_id=2)
    await transport.save_prefix(filename="a.bin", slot_id=2)
    await transport.translate(
        system_prompt=SYSTEM,
        user_message=build_translation_user_message(text="물 한 잔", context="[self] earlier"),
        slot_id=1,
    )
    await transport.close()
    return rows


async def answers() -> list[dict[str, object]]:
    rows = []
    full = {
        "prompt_n": 12,
        "cache_n": 700,
        "predicted_n": 8,
        "prompt_ms": 20.5,
        "predicted_ms": 160.0,
        "predicted_per_second": 50.0,
        "draft_n": 6,
        "draft_n_accepted": 4,
    }
    for payload in (
        {"content": " Hello.\n", "timings": full},
        {"content": "Hello."},
        {"content": "Hello.", "timings": {"predicted_n": 8, "generation_ms": 160.0}},
        {"content": "Hello.", "timings": {"cache_n": "700", "predicted_per_second": 0}},
        {"content": " \n", "timings": full},
        {"content": None},
        {},
        [],
    ):

        def answer(request: httpx.Request, payload=payload) -> httpx.Response:
            template = request.url.path == "/apply-template"
            return httpx.Response(200, json={"prompt": "p"} if template else payload)

        transport = HttpxManagedGemmaTransport("http://127.0.0.1:1")
        transport._client = httpx.AsyncClient(
            base_url="http://127.0.0.1:1", transport=httpx.MockTransport(answer)
        )
        row: dict[str, object] = {"payload": payload}
        try:
            read = await transport.translate(system_prompt="s", user_message="u", slot_id=0)
        except Exception:
            row["reply"] = None
        else:
            row["reply"] = {
                "text": read.text,
                "prompt_tokens": read.metrics.prompt_tokens,
                "cached": read.metrics.cached_prompt_tokens,
                "completion_tokens": read.metrics.completion_tokens,
                "prompt_ms": read.metrics.prompt_ms,
                "generation_ms": read.metrics.generation_ms,
                "speed": read.metrics.generation_tps,
                "drafted": read.metrics.drafted_tokens,
                "accepted": read.metrics.accepted_tokens,
            }
        rows.append(row)
    return rows


def gpus() -> list[dict[str, object]]:
    new, old = "32.0.16.2101", "32.0.16.2100"
    rows = []
    for listing, drivers in (
        ("", {}),
        (f"Available devices:\n  Vulkan0: {CARD} (12282 MiB, 11000 MiB free)\n", {CARD: new}),
        (f"  Vulkan0: {CARD} (12282 MiB, 11000 MiB free)\n", {CARD: old}),
        (f"  Vulkan0: {CARD} (12282 MiB, 11000 MiB free)\n", {}),
        (
            f"Vulkan0: AMD Radeon(TM) Graphics (512 MiB, 400 MiB free)\nVulkan1: {CARD} (1 MiB)",
            {CARD: new, "AMD Radeon(TM) Graphics": "31.0.1.1"},
        ),
        (f"Vulkan0: {CARD} (1 MiB)\nVulkan1: {CARD} (1 MiB)", {CARD: new}),
        (f"Vulkan0: {CARD} (1 MiB)\nVulkan0: Other\nVulkan1: NVIDIA GeForce RTX 2080", {CARD: new}),
        (
            "Vulkan0: NVIDIA GeForce RTX 5090 Laptop GPU\nnoise: x\nCUDA0: NVIDIA GeForce RTX 5090",
            {"NVIDIA GeForce RTX 5090 Laptop GPU": "32.0.20.1"},
        ),
    ):
        found = devices.parse_llama_list_devices(listing)

        def adapter(name: str, drivers=drivers) -> tuple[str, str] | None:
            return (f"{{key-{name}}}", drivers[name]) if name in drivers else None

        with (
            patch.object(devices, "list_llama_devices", lambda *_, found=found: found),
            patch.object(devices, "windows_adapter", adapter),
            patch.object(gpu_devices, "windows_adapter", adapter),
        ):
            ids = [devices._selection_id(device, found) for device in found]
            alone = [
                sum(
                    other.display_name.casefold() == device.display_name.casefold()
                    for other in found
                )
                == 1
                for device in found
            ]
            asked = ["auto", "Vulkan1", "Vulkan7", "vulkan:auto", "vulkan:Vulkan1", "gpu:0"]
            asked += [f"pick:{index}" for index in range(len(found))]
            choices = []
            for request in asked:
                picked = request.removeprefix("pick:")
                name = ids[int(picked)] if picked != request else request
                try:
                    chosen = devices.select_gpu(Path("server"), name)
                except RuntimeError:
                    choices.append({"asked": request, "device": None})
                    continue
                choices.append(
                    {
                        "asked": request,
                        "device": chosen.vulkan.device_id,
                        "name": chosen.vulkan.display_name,
                        "cuda": chosen.package is not None,
                        "reason": chosen.reason,
                    }
                )
        rows.append(
            {
                "listing": listing,
                "drivers": drivers,
                "devices": [[device.device_id, device.display_name] for device in found],
                "ids": [value if only else None for value, only in zip(ids, alone, strict=True)],
                "choices": choices,
            }
        )
    return rows


async def versions() -> list[dict[str, object]]:
    rows = []
    for text in (
        VERSION,
        f"noise\r\n{VERSION}\r\nbuilt with x",
        "version: 0.0.9774 (build 12774, commit 171527522610996f5f0acf12334e185156ca8f44)",
        "version: 0.0.1 (build 12773, commit 171527522)",
        "version: 0.0.1 (build 12774, commit 171527523)",
        "version: 12774 (171527522)",
        f" {VERSION}",
        "",
    ):

        async def communicate(text=text) -> tuple[bytes, None]:
            return text.encode(), None

        async def execute(*_args, communicate=communicate, **_kwargs):
            return SimpleNamespace(communicate=communicate, returncode=0)

        with patch.object(asyncio, "create_subprocess_exec", execute):
            try:
                await runtime.validate_gemma_runtime_version(SERVERS["cpu"])
                fits = True
            except runtime.ManagedGemmaRuntimeVersionError:
                fits = False
        rows.append({"text": text, "fits": fits})
    return rows


async def values() -> dict[str, object]:
    return {
        "system": SYSTEM,
        "home": str(HOME),
        "card": CARD,
        "launches": await launches(),
        "starts": await starts(),
        "slots": await slots(),
        "requests": await requests(),
        "answers": await answers(),
        "gpus": gpus(),
        "versions": await versions(),
        "threads": [
            {
                "physical": physical,
                "logical": logical,
                "threads": profile.threads,
                "batch": profile.threads_batch,
            }
            for physical in (1, 2, 4, 6, 7, 8, 11, 12, 16, 24)
            for logical in (physical, 2 * physical)
            for profile in (runtime_profile.derive_thread_profile(physical, logical),)
        ],
    }


def prompts() -> list[dict[str, object]]:
    rows = []
    for prompt in (
        None,
        "Translate into {target_language}.",
        "Translate from {source_language}.",
        "From {source_language} to {target_language}, {target_language} only.",
        "From ${sourceName} to ${targetName}. Codes: {target_language}",
        'Into {target_language}: {{"keep": "braces"}}',
        'No language: {{"stays": "double"}} {and} {}',
        "Into {target_language} with {tone}.",
        "Into {target_language} with { a brace.",
    ):
        for source, target, channel in (
            ("ko", "en", "self"),
            ("ko", "en", "peer"),
            ("auto", "zh-CN", "peer"),
        ):
            system = render_translation_system_prompt(
                resolve_system_prompt(prompt),
                source_language=source,
                target_language=target,
                source_name=UNSPECIFIED_SOURCE_TEXT_REF if source == "auto" else None,
                input_channel=channel,
                source_specified=source != "auto",
            )
            try:
                system = runtime.build_managed_gemma_system_prompt(
                    system_prompt=system, source_language=source, target_language=target
                )
            except KeyError, ValueError:
                system = None
            rows.append(
                {
                    "prompt": prompt,
                    "source": source,
                    "target": target,
                    "channel": channel,
                    "system": system,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    same = True
    for name, content in (("decisions", asyncio.run(values())), ("prompts", prompts())):
        text = json.dumps(content, ensure_ascii=False, indent=1) + "\n"
        path = TARGET / f"{name}.json"
        if check:
            same &= path.is_file() and path.read_text(encoding="utf-8") == text
            continue
        TARGET.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    if check:
        print("same" if same else "different")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
