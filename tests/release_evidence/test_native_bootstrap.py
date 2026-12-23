from __future__ import annotations

import importlib.util
import json
import marshal
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from puripuly_heart.release_evidence.native_distribution import bundle_runtime, compile_runtime


@pytest.mark.skipif(sys.version_info[:2] != (3, 14), reason="native SDK uses CPython 3.14")
def test_stdlib_archive_supports_early_interpreter_bootstrap_without_loose_lib(
    tmp_path: Path, staged_archive_runtime: tuple[Path, Path, dict[str, object]]
) -> None:
    import encodings

    layout, bytecode, _ = staged_archive_runtime
    shutil.copytree(
        Path(encodings.__file__).parent,
        tmp_path / "Lib/encodings",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    bytecode.write_text(json.dumps(compile_runtime(tmp_path, layout)), encoding="utf-8")
    bundle_runtime(tmp_path, layout, bytecode)
    shutil.rmtree(tmp_path / "Lib")
    archive = tmp_path / "python314.zip"
    executable = sys.executable
    if sys.platform == "win32":
        executable = str(tmp_path / "python.exe")
        shutil.copy2(sys._base_executable, executable)
        shutil.copy2(Path(sys.base_prefix) / "python314.dll", tmp_path / "python314.dll")
    else:
        (tmp_path / "lib").mkdir()
        shutil.copy2(archive, tmp_path / "lib/python314.zip")
        archive = tmp_path / "lib/python314.zip"
    environment = dict(os.environ)
    for name in tuple(environment):
        if name.startswith("PYTHON") or name.startswith("PURIPULY_HEART_NATIVE_"):
            del environment[name]
    environment.update(PYTHONHOME=str(tmp_path), PYTHONUTF8="1")
    script = (
        "import encodings, sys, sdk_probe\n"
        f"assert encodings.__file__.startswith({str(archive)!r})\n"
        "assert sdk_probe.VALUE == 77\n"
        "assert sys.flags.no_site == 1\n"
        "print('stdlib archive bootstrap')\n"
    )
    script_path = tmp_path / "bootstrap_probe.py"
    script_path.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [executable, "-S", "-B", str(script_path)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=30,
    )
    assert result.stdout.strip() == "stdlib archive bootstrap"
    assert not (tmp_path / "Lib").exists()


def test_bundled_runtime_imports_code_and_resources_without_recompilation(
    tmp_path: Path, staged_archive_runtime: tuple[Path, Path, dict[str, object]]
) -> None:
    layout, bytecode, _ = staged_archive_runtime
    bundled = bundle_runtime(tmp_path, layout, bytecode)
    app = tmp_path / "app"
    archive = app / "python.zip"
    dependencies = tmp_path / "site-packages"
    socket_spec = importlib.util.find_spec("_socket")
    assert socket_spec is not None and socket_spec.origin is not None
    assert (dependencies / Path(socket_spec.origin).name).read_bytes() == Path(
        socket_spec.origin
    ).read_bytes()
    assert (app / "product_bootstrap.pyc").is_file()
    assert not (app / "product_bootstrap.py").exists()
    assert list(app.rglob("*.py")) == []
    assert list(app.rglob("*.pyc")) == [app / "product_bootstrap.pyc"]
    assert (dependencies / "dependency.py").is_file()
    assert list(dependencies.rglob("*.pyc")) == []
    assert list((tmp_path / "Lib").rglob("*.py")) == []
    assert list((tmp_path / "Lib").rglob("*.pyc")) == []
    assert (dependencies / "shared_ns/empty").is_dir()
    with zipfile.ZipFile(archive) as packed:
        names = packed.namelist()
        assert names == sorted(names)
        assert "puripuly_heart/core/" in names
        assert "puripuly_heart/core/consumer.pyc" in names
        assert "puripuly_heart/core/consumer.py" in names
        assert "puripuly_heart/data/payload.txt" not in names
        assert not any(name.startswith("product_bootstrap.") for name in names)
        index = marshal.loads(packed.read("_native_dependencies.index"))["modules"]
        assert index["mixed"] == "mixed/__init__.py"
        assert index["choice"] == "choice/__init__.py"
        assert "mixed._socket" not in index
        assert "masked.child" not in index
        assert index["shared_ns.child"] == "shared_ns/child.py"
    stale = app / "puripuly_heart"
    (stale / "__init__.py").write_text(
        "raise AssertionError('stale app selected')\n", encoding="utf-8"
    )
    (stale / "core" / "consumer.py").write_text(
        "raise AssertionError('stale module selected')\n", encoding="utf-8"
    )
    script = (
        "import importlib.machinery, importlib.metadata, importlib.resources, importlib.util, inspect, json, os, pkgutil, sys, traceback, zipimport\n"
        f"sys.path[:0] = [{str(archive)!r}, {str(tmp_path / 'python314.zip')!r}, {str(app)!r}, {str(dependencies)!r}]\n"
        "from _puripuly_native_runtime import install\n"
        f"install({str(tmp_path)!r})\n"
        f"os.environ['PURIPULY_HEART_NATIVE_RESOURCE_ROOT'] = {str(app)!r}\n"
        "def reject_source_compilation(*args, **kwargs):\n"
        "    raise AssertionError('archive source compilation')\n"
        "zipimport._compile_source = reject_source_compilation\n"
        "original_get_data = importlib.machinery.SourceFileLoader.get_data\n"
        "def reject_source_reads(self, path):\n"
        f"    if path.endswith('.py') and (path.startswith({str(app)!r}) or path.startswith({str(dependencies)!r})):\n"
        "        raise AssertionError('loose runtime source read')\n"
        "    return original_get_data(self, path)\n"
        "importlib.machinery.SourceFileLoader.get_data = reject_source_reads\n"
        "from puripuly_heart.core import consumer\n"
        "import mixed, mixed.code, mixed._socket, shared_ns.child, choice, masked, sdk_probe, source_stdlib\n"
        "assert mixed.VALUE == 23 and mixed._socket.socket is not None\n"
        "assert shared_ns.child.VALUE == 5 and choice.VALUE == 31 and masked.VALUE == 17\n"
        "assert sdk_probe.VALUE == 77 and source_stdlib.VALUE == 12\n"
        "assert importlib.import_module('hyphen-module').VALUE == 7\n"
        "assert importlib.metadata.version('mixed') == '1.0'\n"
        "assert importlib.resources.files(mixed).joinpath('payload.txt').read_text() == 'mixed resource'\n"
        "assert importlib.resources.files(source_stdlib).joinpath('payload.txt').read_text() == 'stdlib resource'\n"
        f"assert mixed.__file__ == {str(dependencies / 'mixed/__init__.py')!r}\n"
        f"assert list(mixed.__path__) == [{str(dependencies / 'mixed')!r}]\n"
        f"assert mixed._socket.__file__ == {str(dependencies / 'mixed' / Path(socket_spec.origin).name)!r}\n"
        "assert {'code', '_socket'} <= {entry.name for entry in pkgutil.iter_modules(mixed.__path__)}\n"
        "importlib.machinery.SourceFileLoader.get_data = original_get_data\n"
        "assert \"raise RuntimeError('physical source traceback')\" in inspect.getsource(mixed.code.fail)\n"
        "try:\n"
        "    mixed.code.fail()\n"
        "except RuntimeError:\n"
        "    formatted = traceback.format_exc()\n"
        f"    assert {str(dependencies / 'mixed/code.py')!r} in formatted\n"
        "    assert \"raise RuntimeError('physical source traceback')\" in formatted\n"
        "from puripuly_heart.runtime_layout import current_runtime_layout\n"
        "layout = current_runtime_layout()\n"
        f"assert consumer.__file__.startswith({str(archive)!r})\n"
        f"spec = importlib.util.spec_from_file_location('bootstrap', {str(app / 'product_bootstrap.pyc')!r})\n"
        "bootstrap = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(bootstrap)\n"
        "print(json.dumps([consumer.RESULT, bootstrap.RESULT, "
        "layout.package_resource('data', 'payload.txt').read_text(), "
        "layout.package_resource('data', 'prompts', 'system.txt').read_text()]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script], check=True, capture_output=True, text=True
    )
    assert json.loads(result.stdout) == [42, 9, "filesystem package data", "filesystem prompt"]
    assert {entry["source"] for entry in bundled["bytecode"]} == {"app/product_bootstrap.py"}
