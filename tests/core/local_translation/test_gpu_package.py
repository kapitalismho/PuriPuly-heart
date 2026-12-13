from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import httpx
import pytest

from puripuly_heart.config.settings_vnext.schema import TranslationIntent
from puripuly_heart.core import gpu_devices
from puripuly_heart.core.local_translation import cuda_package, devices, gpu_package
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
def test_cuda_is_automatic_and_gated_by_driver_and_gpu(monkeypatch, name, driver, eligible):
    monkeypatch.setattr(gpu_devices, "_driver_version", lambda _: driver)
    monkeypatch.setattr(devices, "list_llama_devices", lambda _: (LlamaDevice("Vulkan0", name),))
    for requested in ("auto", "Vulkan0"):
        assert devices.select_gpu(Path(), requested).package is (
            cuda_package.PACKAGE if eligible else None
        )


def test_split_driver_floors_and_physical_adapter_preference(monkeypatch):
    name = "NVIDIA GeForce RTX 4090"
    adapters = (LlamaDevice("Vulkan0", "Intel"), LlamaDevice("Vulkan1", name))
    monkeypatch.setattr(devices, "list_llama_devices", lambda _: adapters)
    monkeypatch.setattr(gpu_devices, "_driver_version", lambda _: "32.0.15.7657")
    assert gpu_devices.supports_cuda(name, asr=True)
    assert devices.select_gpu(Path(), "auto").vulkan == adapters[0]
    assert devices.select_gpu(Path(), "Vulkan1").package is None
    monkeypatch.setattr(gpu_devices, "_driver_version", lambda _: "32.0.16.2101")
    assert [d.display_name for d in devices.gemma_device_choices()] == [
        d.display_name for d in adapters
    ]
    assert devices.select_gpu(Path(), "auto") == devices.GpuSelection(
        adapters[1], cuda_package.PACKAGE
    )
    assert devices.select_gpu(Path(), "Vulkan0") == devices.GpuSelection(adapters[0])
    assert TranslationIntent(gpu_device_id="cuda:Vulkan1").gpu_device_id == "Vulkan1"
    forced = TranslationIntent(gpu_device_id="vulkan:Vulkan1")
    assert devices.select_gpu(Path(), forced.gpu_device_id) == devices.GpuSelection(adapters[1])


def test_amd_uses_vulkan_and_retired_backend_keeps_the_selected_gpu(monkeypatch):
    adapters = (LlamaDevice("Vulkan0", "AMD Radeon RX 7900 XTX"), LlamaDevice("Vulkan1", "Other"))
    monkeypatch.setattr(gpu_devices, "_driver_version", lambda _: "32.0.32029.2010")
    monkeypatch.setattr(devices, "list_llama_devices", lambda _: adapters)
    assert [d.display_name for d in devices.gemma_device_choices()] == [
        d.display_name for d in adapters
    ]
    assert devices.select_gpu(Path(), "auto") == devices.GpuSelection(adapters[0])
    saved = TranslationIntent(gpu_device_id="retired:Vulkan1")
    assert devices.select_gpu(Path(), saved.gpu_device_id) == devices.GpuSelection(adapters[1])


def test_saved_adapter_survives_reorder_but_not_replacement(monkeypatch):
    name = "NVIDIA GeForce RTX 4090"
    adapters = [LlamaDevice("Vulkan0", name), LlamaDevice("Vulkan1", "Other")]
    monkeypatch.setattr(devices, "list_llama_devices", lambda _: tuple(adapters))
    monkeypatch.setattr(devices, "windows_adapter", lambda _: ("adapter-a", "32.0.16.2101"))
    monkeypatch.setattr(gpu_devices, "_driver_version", lambda _: "32.0.16.2101")
    chosen = devices.gemma_device_choices()[0].device_id
    saved = TranslationIntent(gpu_device_id=chosen).gpu_device_id
    adapters[:] = [LlamaDevice("Vulkan0", "Other"), LlamaDevice("Vulkan1", name)]
    selected = devices.select_gpu(Path(), saved)
    assert selected.vulkan == adapters[1] and selected.package is cuda_package.PACKAGE
    assert devices.select_gpu(Path(), "vulkan:" + saved) == devices.GpuSelection(adapters[1])
    adapters.append(LlamaDevice("Vulkan2", name))
    with pytest.raises(RuntimeError, match="reselect"):
        devices.select_gpu(Path(), saved)
    adapters.pop()
    monkeypatch.setattr(devices, "windows_adapter", lambda _: ("adapter-b", "32.0.16.2101"))
    with pytest.raises(RuntimeError, match="reselect"):
        devices.select_gpu(Path(), saved)


async def test_cancel_with_locked_staging_is_not_an_engine_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_package, "user_config_dir", lambda: tmp_path)

    async def cancel(*_):
        raise asyncio.CancelledError

    def locked(_):
        raise PermissionError

    monkeypatch.setattr(gpu_package, "_fetch", cancel)
    monkeypatch.setattr(gpu_package.shutil, "rmtree", locked)
    with pytest.raises(asyncio.CancelledError) as cancelled:
        await gpu_package.ensure_gpu_package(cuda_package.PACKAGE, allow_download=True)
    assert isinstance(cancelled.value.__cause__, PermissionError)


def test_unique_cuda_device_across_different_enumerations(monkeypatch):
    name = "NVIDIA GeForce RTX 4090"
    monkeypatch.setattr(gpu_devices, "_driver_version", lambda _: "32.0.16.2101")
    adapters = [LlamaDevice("Vulkan0", name), LlamaDevice("Vulkan1", "Other")]
    monkeypatch.setattr(devices, "list_llama_devices", lambda _: tuple(adapters))
    choice = devices.select_gpu(Path(), "Vulkan0")
    assert choice.package is cuda_package.PACKAGE
    adapters.append(LlamaDevice("Vulkan2", name))
    assert devices.select_gpu(Path(), "Vulkan0").package is None
    adapters[:] = devices.parse_llama_list_devices(
        "  CUDA0: Other (1024 MiB)\n  CUDA2: NVIDIA GeForce RTX 4090 (24560 MiB, 24411 MiB free)"
    )
    assert devices.match_gpu(Path(), choice).device_id == "CUDA2"
    adapters.append(LlamaDevice("CUDA3", name))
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
