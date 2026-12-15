from __future__ import annotations

import asyncio
import hashlib

import httpx
import pytest

from puripuly_heart.core.language import SUPPORTED_LANGUAGES
from puripuly_heart.core.photo import fonts


@pytest.mark.parametrize(
    "language, family",
    [
        ("ko-KR", "KR"),
        ("ja", "JP"),
        ("zh-CN", "SC"),
        ("zh-TW", "TC"),
        ("ar", "Arabic"),
        ("hi", "Devanagari"),
        ("th", "Thai"),
        ("vi", ""),
        ("uk", ""),
    ],
)
def test_downloads_are_scoped_to_the_output_script(language, family):
    (font,) = fonts.fonts_for_language(language)
    assert font.filename.rsplit(".", 1)[0] == f"NotoSans{family}-Bold"
    assert len(bytes.fromhex(font.digest)) == 32
    assert 0 < font.size < 9_000_000


def test_target_switches_share_general_assets_without_requesting_cjk():
    general = fonts.fonts_for_language("en")
    for code in SUPPORTED_LANGUAGES.keys() - {"ko", "ja", "zh-CN", "zh-TW", "ar", "hi", "th"}:
        assert fonts.fonts_for_language(code) == general


async def test_same_size_corruption_mirror_failure_and_atomic_recovery(tmp_path, monkeypatch):
    payload = b"validated bytes"
    font = fonts.PhotoFont(len(payload), hashlib.sha256(payload).hexdigest(), "test/font.otf")
    dest = tmp_path / font.filename
    damaged = b"x" * len(payload)
    dest.write_bytes(damaged)
    monkeypatch.setattr(fonts, "photo_font_dir", lambda: tmp_path)
    monkeypatch.setattr(fonts, "fonts_for_language", lambda code: [font])
    requests = []
    results = []
    allow = False

    def respond(request):
        requests.append(request.url.host)
        if request.url.host == "gh-proxy.com":
            return httpx.Response(200, stream=httpx.ByteStream(damaged))
        if not allow:
            raise httpx.ConnectError("offline")
        return httpx.Response(200, stream=httpx.ByteStream(payload))

    monkeypatch.setattr(
        fonts,
        "external_async_client",
        lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(respond), **kw),
    )

    async def provision():
        await fonts.provision_photo_fonts("ko", "zh-CN", lambda stage, data: results.append(data))

    await provision()
    assert dest.read_bytes() == damaged
    assert requests == ["gh-proxy.com", "raw.githubusercontent.com"]
    assert [d.get("failure_code") for d in results if "failure_code" in d] == [
        "photo_font_checksum",
        "photo_font_checksum",
        "photo_font_unavailable",
    ]
    assert results[-1]["outcome"] == "bundled_fallback"
    allow = True
    await provision()
    assert dest.read_bytes() == payload
    assert results[-1]["outcome"] == "ready"
    await provision()
    assert len(requests) == 4
    assert list(tmp_path.iterdir()) == [dest]


async def test_target_switch_repairs_stale_fonts_and_reuses_setup_fonts(tmp_path, monkeypatch):
    from types import SimpleNamespace

    cache = tmp_path / "user"
    installed = tmp_path / "app"
    installed.mkdir()
    data = b"valid"
    digest = hashlib.sha256(data).hexdigest()
    korean = fonts.PhotoFont(len(data), digest, "test/NotoSansKR-Bold.otf")
    japanese = fonts.PhotoFont(len(data), digest, "test/NotoSansJP-Bold.otf")
    packs = {"ko": [korean], "ja": [japanese]}
    monkeypatch.setattr(fonts, "photo_font_dir", lambda: cache)
    monkeypatch.setattr(fonts, "fonts_for_language", packs.__getitem__)
    monkeypatch.setattr(
        fonts,
        "current_runtime_layout",
        lambda: SimpleNamespace(package_resource=lambda *parts: installed),
    )
    requests = []
    diagnostics = []

    def respond(request):
        name = request.url.path.split("/")[-1]
        requests.append(name)
        if name == korean.filename:
            return httpx.Response(503)
        return httpx.Response(200, stream=httpx.ByteStream(data))

    monkeypatch.setattr(
        fonts,
        "external_async_client",
        lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(respond), **kw),
    )

    async def provision(language):
        await fonts.provision_photo_fonts(language, "en", lambda _, data: diagnostics.append(data))

    (installed / japanese.filename).write_bytes(b"stale")
    await provision("ko")
    assert diagnostics[-1]["outcome"] == "bundled_fallback"
    await provision("ja")
    assert diagnostics[-1]["outcome"] == "ready"
    assert (cache / japanese.filename).read_bytes() == data
    assert (installed / japanese.filename).read_bytes() == b"stale"
    assert requests == [korean.filename, korean.filename, japanese.filename]
    requests.clear()
    (installed / korean.filename).write_bytes(data)
    await provision("ko")
    await provision("ja")
    assert not requests
    assert not (cache / korean.filename).exists()


async def test_cancelled_download_never_exposes_a_partial_font(tmp_path):
    started = asyncio.Event()

    class Interrupted(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"a" * 131072
            started.set()
            await asyncio.Event().wait()

    def respond(request):
        return httpx.Response(200, stream=Interrupted())

    font = fonts.PhotoFont(200000, "", "test/font.otf")
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        task = asyncio.create_task(fonts._fetch(client, font.urls("en")[0], font, tmp_path))
        try:
            await asyncio.wait_for(started.wait(), 2)
            assert not (tmp_path / font.filename).exists()
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert not list(tmp_path.iterdir())
