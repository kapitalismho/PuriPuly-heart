from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import io
import tarfile
import threading
from pathlib import Path

import httpx
import pytest

from puripuly_heart.app.services import model_assets
from puripuly_heart.app.services.model_assets import ModelAssetsApplication, ModelAssetsError
from puripuly_heart.core import network_clients
from puripuly_heart.core.readings.assets import (
    READING_DICTIONARY_ID,
    DictionaryArchive,
    japanese_dictionary_dir,
)


def _archive():
    data = {"sys.dic": b"synthetic dictionary", "mecabrc": b"synthetic configuration"}
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path, value in [
            ("setup.py", b"not data"),
            *(("dict/" + k, v) for k, v in data.items()),
        ]:
            member = tarfile.TarInfo(path)
            member.size = len(value)
            tar.addfile(member, io.BytesIO(value))
    body = buffer.getvalue()
    spec = DictionaryArchive(
        "https://dictionary.invalid/data.tar.gz",
        len(body),
        hashlib.sha256(body).hexdigest(),
        "dict/",
        tuple((k, len(v), hashlib.sha256(v).hexdigest()) for k, v in data.items()),
    )
    return body, spec


@pytest.mark.asyncio
async def test_dictionary_interruption_retry_integrity_and_installed_reuse(tmp_path, monkeypatch):
    body, spec = _archive()
    mode = "interrupt"
    paused = asyncio.Event()
    resume = threading.Event()
    loop = asyncio.get_running_loop()
    requests = []

    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            yield body[: len(body) // 2]
            loop.call_soon_threadsafe(paused.set)
            if not resume.wait(timeout=5):
                raise TimeoutError("test did not release transfer")
            yield body[len(body) // 2 :]

    def send(request):
        requests.append(str(request.url))
        if mode == "interrupt":
            return httpx.Response(200, stream=Stream())
        if mode == "corrupt":
            return httpx.Response(200, content=b"x" + body[1:])
        return httpx.Response(200, content=body)

    monkeypatch.setattr(model_assets, "UNIDIC_LITE", spec)
    monkeypatch.setattr(
        network_clients,
        "external_client",
        lambda **kw: httpx.Client(transport=httpx.MockTransport(send), **kw),
    )
    active = frozenset({READING_DICTIONARY_ID})
    app = ModelAssetsApplication(
        provisioning=lambda: None,
        gemma=lambda: None,
        locale=lambda: "en",
        active_model_ids=lambda: active,
        model_root=tmp_path,
    )
    paths = []
    app.reading_dictionary_changed = lambda: paths.append(app.verified_reading_dictionary_dir())
    await app.refresh()
    assert app.entry(READING_DICTIONARY_ID).status == "missing" and requests == []
    first = asyncio.create_task(app.ensure_reading_dictionary())
    try:
        await asyncio.wait_for(paused.wait(), timeout=5)
        entry = app.entry(READING_DICTIONARY_ID)
        assert entry.status == "downloading" and 0 < entry.progress_percent < 100
        assert app.verified_reading_dictionary_dir() is None
        assert await app.cancel(READING_DICTIONARY_ID)
    finally:
        resume.set()
    with pytest.raises(ModelAssetsError) as cancelled:
        await first
    assert cancelled.value.failure_code == "cancelled"
    directory = japanese_dictionary_dir(tmp_path)
    assert not directory.exists() and not app.busy
    assert app.entry(READING_DICTIONARY_ID).failure_code is None

    mode = "corrupt"
    with pytest.raises(ModelAssetsError) as failure:
        await app.download(READING_DICTIONARY_ID)
    assert failure.value.failure_code == "checksum_failed"
    entry = app.entry(READING_DICTIONARY_ID)
    assert entry.failure_code == "checksum_failed" and entry.status == "missing"
    assert paths == []

    mode = "good"
    assert (await app.download(READING_DICTIONARY_ID)).status == "installed"
    assert paths == [directory]
    assert {p.name for p in directory.iterdir()} == {"sys.dic", "mecabrc"}
    assert (directory / "sys.dic").read_bytes() == b"synthetic dictionary"
    mode = "corrupt"
    with pytest.raises(ModelAssetsError):
        await app.download(READING_DICTIONARY_ID)
    assert (await app.ensure_reading_dictionary()).status == "installed"
    assert requests == [spec.url] * 4
    assert app.entry(READING_DICTIONARY_ID).failure_code is None
    with pytest.raises(ModelAssetsError) as in_use:
        await app.delete(READING_DICTIONARY_ID)
    assert in_use.value.failure_code == "model_in_use"

    active = frozenset()
    await app.refresh()
    assert directory.is_dir() and paths == [directory]
    (directory / "sys.dic").write_bytes(b"Synthetic dictionary")
    await app.refresh()
    assert app.entry(READING_DICTIONARY_ID).status == "invalid" and paths[-1] is None
    mode = "good"
    assert (await app.ensure_reading_dictionary()).status == "installed"
    assert paths[-1] == directory and requests == [spec.url] * 5
    unrelated = directory / "personal.txt"
    unrelated.write_bytes(b"keep")
    with pytest.raises(ModelAssetsError):
        await app.delete(READING_DICTIONARY_ID)
    assert unrelated.read_bytes() == b"keep" and (directory / "sys.dic").is_file()
    unrelated.unlink()
    assert (await app.delete(READING_DICTIONARY_ID)).status == "missing"
    assert not directory.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("locale", "expected"),
    [
        ("en", ["primary", "mirror-a", "mirror-b"]),
        ("zh-CN", ["mirror-a", "mirror-b"]),
    ],
)
async def test_dictionary_download_falls_back_across_sources_in_locale_order(
    tmp_path, monkeypatch, locale, expected
):
    body, spec = _archive()
    spec = dataclasses.replace(
        spec,
        url="https://primary.invalid/data.tar.gz",
        mirrors=("https://mirror-a.invalid/data.tar.gz", "https://mirror-b.invalid/data.tar.gz"),
    )
    hosts = []

    def send(request):
        host = request.url.host.removesuffix(".invalid")
        hosts.append(host)
        if host == "primary":
            return httpx.Response(503)
        if host == "mirror-a":
            return httpx.Response(200, content=b"x" + body[1:])
        return httpx.Response(200, content=body)

    monkeypatch.setattr(model_assets, "UNIDIC_LITE", spec)
    monkeypatch.setattr(
        network_clients,
        "external_client",
        lambda **kw: httpx.Client(transport=httpx.MockTransport(send), **kw),
    )
    app = ModelAssetsApplication(lambda: None, lambda: None, lambda: locale, model_root=tmp_path)

    assert (await app.download(READING_DICTIONARY_ID)).status == "installed"
    assert hosts == expected
    directory = japanese_dictionary_dir(tmp_path)
    assert (directory / "sys.dic").read_bytes() == b"synthetic dictionary"


@pytest.mark.asyncio
async def test_shared_dictionary_can_be_reused_and_replaced_without_changing_other_links(
    tmp_path, monkeypatch
):
    body, spec = _archive()
    monkeypatch.setattr(model_assets, "UNIDIC_LITE", spec)
    requests = []

    def send(request):
        requests.append(request.url)
        return httpx.Response(200, content=body)

    monkeypatch.setattr(
        network_clients,
        "external_client",
        lambda **kw: httpx.Client(transport=httpx.MockTransport(send), **kw),
    )
    app = ModelAssetsApplication(lambda: None, lambda: None, lambda: "en", model_root=tmp_path)
    directory = japanese_dictionary_dir(tmp_path)
    directory.mkdir()
    shared = tmp_path / "shared.dic"
    shared.write_bytes(b"synthetic dictionary")
    installed = directory / "sys.dic"
    installed.hardlink_to(shared)
    (directory / "mecabrc").write_bytes(b"synthetic configuration")

    await app.refresh()
    assert app.verified_reading_dictionary_dir() == directory
    assert (await app.ensure_reading_dictionary()).status == "installed"
    assert not requests
    shared.write_bytes(b"corrupt")
    await app.refresh()
    assert app.verified_reading_dictionary_dir() is None
    assert (await app.download(READING_DICTIONARY_ID)).status == "installed"
    assert installed.read_bytes() == b"synthetic dictionary"
    assert not installed.samefile(shared)
    assert shared.read_bytes() == b"corrupt"


@pytest.mark.asyncio
async def test_dictionary_download_reports_last_source_failure(tmp_path, monkeypatch):
    body, spec = _archive()
    spec = dataclasses.replace(spec, mirrors=("https://mirror.invalid/data.tar.gz",))
    monkeypatch.setattr(model_assets, "UNIDIC_LITE", spec)
    monkeypatch.setattr(
        network_clients,
        "external_client",
        lambda **kw: httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    503 if request.url.host == "dictionary.invalid" else 200,
                    content=b"x" + body[1:],
                )
            ),
            **kw,
        ),
    )
    app = ModelAssetsApplication(lambda: None, lambda: None, lambda: "en", model_root=tmp_path)

    with pytest.raises(ModelAssetsError) as failure:
        await app.download(READING_DICTIONARY_ID)
    assert failure.value.failure_code == "checksum_failed"
    assert not japanese_dictionary_dir(tmp_path).exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    ["cancel", "shutdown", "rollback", "commit", "shutdown_in_commit", "shutdown_in_scan"],
)
async def test_replacement_fences_mapped_dictionary_until_terminal_integrity(
    tmp_path, monkeypatch, outcome
):
    body, spec = _archive()
    monkeypatch.setattr(model_assets, "UNIDIC_LITE", spec)
    monkeypatch.setattr(
        network_clients,
        "external_client",
        lambda **kw: httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body)), **kw
        ),
    )
    app = ModelAssetsApplication(lambda: None, lambda: None, lambda: "en", model_root=tmp_path)
    assert (await app.download(READING_DICTIONARY_ID)).status == "installed"
    directory = japanese_dictionary_dir(tmp_path)
    original = (directory / "sys.dic").stat()
    withdrawn = asyncio.Event()
    drained = asyncio.Event()
    published = []

    async def retire():
        assert app.verified_reading_dictionary_dir() is None
        withdrawn.set()
        await drained.wait()

    app.reading_dictionary_will_change = retire
    app.reading_dictionary_changed = lambda: published.append(app.verified_reading_dictionary_dir())
    staging = directory.with_suffix(directory.suffix + ".staging")
    backup = directory.with_suffix(directory.suffix + ".backup")
    entered_swap = asyncio.Event()
    allow_swap = threading.Event()
    loop = asyncio.get_running_loop()
    entered_scan = asyncio.Event()
    allow_scan = threading.Event()
    inspect = ModelAssetsApplication._inspect_one

    def inspect_terminal(self, choice):
        if outcome == "shutdown_in_scan" and choice.purpose == "reading" and entered_swap.is_set():
            loop.call_soon_threadsafe(entered_scan.set)
            if not allow_scan.wait(5):
                raise TimeoutError("test did not release inspection")
        return inspect(self, choice)

    monkeypatch.setattr(ModelAssetsApplication, "_inspect_one", inspect_terminal)
    rename = Path.rename

    def swap(path, target):
        if path == staging:
            assert (backup / "sys.dic").stat().st_ino == original.st_ino
            if outcome == "rollback":
                raise PermissionError("staging directory unavailable")
            loop.call_soon_threadsafe(entered_swap.set)
            if not allow_swap.wait(5):
                raise TimeoutError("test did not release swap")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", swap)
    replacement = asyncio.create_task(app.download(READING_DICTIONARY_ID))
    try:
        await asyncio.wait_for(withdrawn.wait(), 5)
        await app.refresh()
        assert app.verified_reading_dictionary_dir() is None
        assert (directory / "sys.dic").stat().st_ino == original.st_ino and not backup.exists()
        if outcome == "cancel":
            assert await app.cancel(READING_DICTIONARY_ID)
        elif outcome == "shutdown":
            replacement.cancel()
            await asyncio.sleep(0)
            replacement.cancel()
            assert not replacement.done()
        drained.set()
        if outcome in {"commit", "shutdown_in_commit", "shutdown_in_scan"}:
            await asyncio.wait_for(entered_swap.wait(), 5)
            assert not await app.cancel(READING_DICTIONARY_ID)
            assert app.verified_reading_dictionary_dir() is None and not directory.exists()
            if outcome == "shutdown_in_scan":
                allow_swap.set()
                await asyncio.wait_for(entered_scan.wait(), 5)
            if outcome.startswith("shutdown_in_"):
                replacement.cancel()
                await asyncio.sleep(0)
                replacement.cancel()
                assert not replacement.done() and app.verified_reading_dictionary_dir() is None
                assert not published
    finally:
        drained.set()
        allow_swap.set()
        allow_scan.set()
    if outcome.startswith("shutdown"):
        with pytest.raises(asyncio.CancelledError):
            await replacement
    elif outcome in {"cancel", "rollback"}:
        with pytest.raises(ModelAssetsError) as failure:
            await replacement
        if outcome == "cancel":
            assert failure.value.failure_code == "cancelled"
        else:
            assert isinstance(failure.value.__cause__, PermissionError)
    else:
        assert (await replacement).status == "installed"
    assert not app.busy and not staging.exists() and not backup.exists()
    assert published == [directory] and app.entry(READING_DICTIONARY_ID).status == "installed"
    assert (directory / "sys.dic").read_bytes() == b"synthetic dictionary"
    preserved = outcome in {"cancel", "rollback", "shutdown"}
    assert ((directory / "sys.dic").stat().st_ino == original.st_ino) == preserved
