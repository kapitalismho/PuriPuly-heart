from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import httpx
import pytest

from puripuly_heart.core.local_translation import cuda_package, devices, gpu_package, rocm_package
from puripuly_heart.core.local_translation.assets import GEMMA_26B_MODEL_ID, GEMMA_MODEL_ID
from puripuly_heart.core.local_translation.devices import LlamaDevice
from puripuly_heart.core.local_translation.provisioning import GemmaProvisioningError


@pytest.mark.parametrize(
    "name,driver,eligible",
    [
        ("NVIDIA GeForce RTX 4090", "32.0.16.2101", True),
        ("NVIDIA GeForce RTX 4090", "32.0.16.2100", False),
        ("NVIDIA GeForce RTX 4090", "unknown", False),
        ("NVIDIA GeForce GTX 1080", "32.0.16.2101", False),
    ],
)
def test_cuda_is_explicit_and_gated_by_driver_and_gpu(monkeypatch, name, driver, eligible):
    monkeypatch.setattr(devices, "_driver_version", lambda _: driver)
    monkeypatch.setattr(devices, "list_llama_devices", lambda _: (LlamaDevice("Vulkan0", name),))
    assert devices.select_gpu(Path(), "auto", GEMMA_MODEL_ID).package is None
    assert devices.select_gpu(Path(), "cuda:Vulkan0", GEMMA_MODEL_ID).package is (
        cuda_package.PACKAGE if eligible else None
    )


def test_profile_preference_and_unique_device_across_different_enumerations(monkeypatch):
    name = "AMD Radeon RX 7900 XTX"
    monkeypatch.setattr(devices, "_driver_version", lambda _: "32.0.32029.2010")
    adapters = [LlamaDevice("Vulkan0", name), LlamaDevice("Vulkan1", "Other")]
    monkeypatch.setattr(devices, "list_llama_devices", lambda _: tuple(adapters))
    choice = devices.select_gpu(Path(), "auto", GEMMA_MODEL_ID)
    assert choice.package is rocm_package.PACKAGE
    assert devices.select_gpu(Path(), "Vulkan0", GEMMA_MODEL_ID).package is None
    assert devices.select_gpu(Path(), "auto", GEMMA_26B_MODEL_ID).package is None
    assert devices.select_gpu(Path(), "hip:Vulkan0", GEMMA_26B_MODEL_ID).package is choice.package
    adapters.append(LlamaDevice("Vulkan2", name))
    assert devices.select_gpu(Path(), "auto", GEMMA_MODEL_ID).package is None
    adapters[:] = devices.parse_llama_list_devices(
        "  ROCm0: Other (1024 MiB)\n  ROCm2: AMD Radeon RX 7900 XTX (24560 MiB, 24411 MiB free)"
    )
    assert devices.match_gpu(Path(), choice).device_id == "ROCm2"
    adapters.append(LlamaDevice("ROCm3", name))
    with pytest.raises(RuntimeError, match="uniquely identify"):
        devices.match_gpu(Path(), choice)


async def test_cancelled_or_corrupt_runtime_cannot_activate_and_retry_reuses_verified_tree(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(gpu_package, "user_config_dir", lambda: tmp_path)
    payload = b"trusted"
    sha = hashlib.sha256(payload).hexdigest()
    tree = hashlib.sha256(f"{sha}  llama-server.exe\n".encode()).hexdigest()
    download = gpu_package.Download("https://example.invalid/engine", len(payload), sha)
    incoming = [b"corrupt", payload, payload, payload]

    def get(request):
        return httpx.Response(200, content=incoming.pop(0))

    monkeypatch.setattr(
        gpu_package,
        "external_async_client",
        lambda **_: httpx.AsyncClient(transport=httpx.MockTransport(get)),
    )

    def extract(paths, dest):
        paths[0].replace(dest / "llama-server.exe")

    package = gpu_package.GpuPackage("cuda", "test", (download,), extract, tree)
    ensure = gpu_package.ensure_gpu_package
    with pytest.raises(GemmaProvisioningError, match="integrity"):
        await ensure(package, allow_download=True)

    async def cancel(update):
        if update.state == "preparing":
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await ensure(package, allow_download=True, on_status=cancel)
    assert not list(tmp_path.rglob("llama-server.exe"))
    installed = await ensure(package, allow_download=True)
    assert installed.read_bytes() == payload
    assert await ensure(package, allow_download=True) == installed
    injected = installed.parent / "extra.dll"
    injected.write_bytes(b"bad")
    with pytest.raises(GemmaProvisioningError, match="corrupt"):
        await ensure(package, allow_download=False)
    installed.write_bytes(b"corrupt")
    assert (await ensure(package, allow_download=True)).read_bytes() == payload
    assert not injected.exists()
    assert not incoming
