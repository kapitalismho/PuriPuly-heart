from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

from tests.helpers.paths import REPO_ROOT, SOURCE_ROOT


def _imports_flet_desktop(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
            alias.name == "flet_desktop" for alias in node.names
        ):
            return True
        if isinstance(node, ast.ImportFrom) and node.module == "flet_desktop":
            return True
    return False


def test_flet_desktop_dependency_is_confined_to_one_ui_runtime_adapter() -> None:
    importers = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in SOURCE_ROOT.rglob("*.py")
        if _imports_flet_desktop(path)
    }

    assert importers == {"src/puripuly_heart/ui/flet_desktop_runtime.py"}


def test_the_private_hooks_the_adapter_depends_on_exist_in_the_installed_runtime() -> None:
    """The adapter reaches two `flet_desktop` internals. This fails at import time on a runtime that
    renames or removes them, instead of failing when the overlay is first revealed."""
    import flet_desktop

    assert callable(getattr(flet_desktop, "__locate_and_unpack_flet_view"))
    assert callable(flet_desktop.open_flet_view_async)


def test_the_launcher_patch_restores_the_original_hook() -> None:
    import flet_desktop

    from puripuly_heart.ui.flet_desktop_runtime import patch_hidden_view_launcher

    original = flet_desktop.open_flet_view_async
    with patch_hidden_view_launcher():
        assert flet_desktop.open_flet_view_async is not original
    assert flet_desktop.open_flet_view_async is original


def test_a_runtime_without_the_hooks_is_reported_by_name_instead_of_attribute_error() -> None:
    from puripuly_heart.ui.flet_desktop_runtime import (
        UnsupportedFletDesktopRuntimeError,
        require_flet_desktop_hooks,
    )

    class _RenamedRuntime:
        pass

    with pytest.raises(UnsupportedFletDesktopRuntimeError) as excinfo:
        require_flet_desktop_hooks(_RenamedRuntime())

    message = str(excinfo.value)
    assert "__locate_and_unpack_flet_view" in message
    assert "open_flet_view_async" in message
    assert "flet-desktop" in message


def test_a_runtime_missing_only_one_hook_names_only_that_hook() -> None:
    from puripuly_heart.ui.flet_desktop_runtime import (
        UnsupportedFletDesktopRuntimeError,
        require_flet_desktop_hooks,
    )

    class _PartialRuntime:
        @staticmethod
        def open_flet_view_async() -> None:
            return None

    with pytest.raises(UnsupportedFletDesktopRuntimeError) as excinfo:
        require_flet_desktop_hooks(_PartialRuntime())

    message = str(excinfo.value)
    assert "__locate_and_unpack_flet_view" in message
    assert "open_flet_view_async" not in message.split("does not expose", 1)[1].split(",", 1)[0]


def test_the_launcher_patch_refuses_an_unsupported_runtime_without_patching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    from puripuly_heart.ui.flet_desktop_runtime import (
        UnsupportedFletDesktopRuntimeError,
        patch_hidden_view_launcher,
    )

    stub = types.ModuleType("flet_desktop")
    monkeypatch.setitem(sys.modules, "flet_desktop", stub)

    with pytest.raises(UnsupportedFletDesktopRuntimeError):
        with patch_hidden_view_launcher():
            pass

    assert not hasattr(stub, "open_flet_view_async")


async def test_opening_the_hidden_view_on_an_unsupported_runtime_fails_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    from puripuly_heart.ui.flet_desktop_runtime import (
        UnsupportedFletDesktopRuntimeError,
        open_hidden_view,
    )

    stub = types.ModuleType("flet_desktop")
    monkeypatch.setitem(sys.modules, "flet_desktop", stub)

    with pytest.raises(UnsupportedFletDesktopRuntimeError):
        await open_hidden_view("http://127.0.0.1:0", None, True)


@pytest.fixture
def development_client(tmp_path, monkeypatch):
    monkeypatch.delenv("FLET_VIEW_PATH", raising=False)
    root = tmp_path / "source"
    client = root / "build" / "flet-dev" / "windows"
    (client / "data").mkdir(parents=True)
    exe = b"development launcher"
    app = b"compiled application with extension"
    (client / "flet.exe").write_bytes(exe)
    (client / "data" / "app.so").write_bytes(app)
    wheel_hash = hashlib.sha256(b"locked extension wheel").hexdigest()
    flet_version = version("flet")
    scroll_version = version("puri-scroll")
    (root / "uv.lock").write_text(
        f'[[package]]\nname = "flet"\nversion = "{flet_version}"\n'
        f'[[package]]\nname = "puri-scroll"\nversion = "{scroll_version}"\n'
        f'wheels = [{{hash = "sha256:{wheel_hash}"}}]\n',
        encoding="utf-8",
    )
    (client / "puripuly-flet-client.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "flet": flet_version,
                "puri_scroll": scroll_version,
                "wheel_sha256": wheel_hash,
                "exe_sha256": hashlib.sha256(exe).hexdigest(),
                "app_sha256": hashlib.sha256(app).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    return root, client


@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
async def test_source_launch_uses_matching_client_instead_of_workspace_stock(
    tmp_path, monkeypatch, development_client, explicit
):
    from puripuly_heart.ui.flet_desktop_runtime import open_hidden_view

    root, client = development_client
    if explicit:
        client = client.rename(tmp_path / "explicit")
        monkeypatch.setenv("FLET_VIEW_PATH", str(client))
    unrelated = tmp_path / "unrelated"
    stock = unrelated / "build" / "windows"
    stock.mkdir(parents=True)
    (stock / "flet.exe").write_bytes(b"stock launcher")
    monkeypatch.chdir(unrelated)
    endpoint = "tcp://localhost:12345"
    assets = str(root / "assets")
    process = object()

    async def spawn(executable, url, pid_file, assets_dir, *, env, **kwargs):
        assert Path(executable) == client / "flet.exe"
        assert url == endpoint
        assert assets_dir == assets
        assert env["FLET_HIDE_WINDOW_ON_START"] == "true"
        assert not Path(pid_file).exists()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    result, pid_file = await open_hidden_view(endpoint, assets, True, dev_source_root=root)
    assert result is process
    assert pid_file


@pytest.mark.parametrize("preview", [False, True])
async def test_caption_source_window_rejects_a_stock_viewer(monkeypatch, tmp_path, preview):
    import flet as ft
    import flet_desktop

    from puripuly_heart.ui import desktop_overlay
    from puripuly_heart.ui.flet_desktop_runtime import UnsupportedFletDesktopRuntimeError

    stock = tmp_path / "stock"
    stock.mkdir()
    (stock / "flet.exe").write_bytes(b"missing custom caption controls")
    monkeypatch.setenv("FLET_VIEW_PATH", str(stock))

    async def open_window(**kwargs):
        await flet_desktop.open_flet_view_async("tcp://localhost:12345", None, not preview)

    async def unexpected_spawn(*args, **kwargs):
        pytest.fail("the stock viewer would show unknown caption controls")

    monkeypatch.setattr(ft, "run_async", open_window)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", unexpected_spawn)
    runner = (
        desktop_overlay._default_preview_app_runner
        if preview
        else desktop_overlay._default_flet_app_runner
    )
    with pytest.raises(UnsupportedFletDesktopRuntimeError, match="build-flet-dev-client.ps1"):
        await runner(lambda page: None)


@pytest.mark.parametrize("mismatch", ["stock_override", "locked_wheel", "exe", "dart"])
async def test_source_launch_rejects_missing_or_stale_client_before_spawn(
    mismatch, tmp_path, monkeypatch, development_client
):
    from puripuly_heart.ui.flet_desktop_runtime import (
        UnsupportedFletDesktopRuntimeError,
        open_hidden_view,
    )

    root, client = development_client
    if mismatch == "stock_override":
        stock = tmp_path / "stock"
        stock.mkdir()
        (stock / "flet.exe").write_bytes(b"stock launcher")
        monkeypatch.setenv("FLET_VIEW_PATH", str(stock))
    elif mismatch == "locked_wheel":
        lock = root / "uv.lock"
        current = lock.read_text(encoding="utf-8")
        lock.write_text(current.split("sha256:")[0] + f'sha256:{"0" * 64}"}}]\n', encoding="utf-8")
    else:
        target = client / ("flet.exe" if mismatch == "exe" else "data/app.so")
        target.write_bytes(b"incompatible replacement")

    async def spawn(*args, **kwargs):
        pytest.fail("an incompatible viewer must not be started")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(UnsupportedFletDesktopRuntimeError, match="build-flet-dev-client.ps1"):
        await open_hidden_view("tcp://localhost:12345", None, True, dev_source_root=root)
