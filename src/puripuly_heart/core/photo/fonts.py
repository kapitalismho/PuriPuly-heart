from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from puripuly_heart.core.language import get_language_info
from puripuly_heart.core.model_download_sources import prefers_china_mirrors
from puripuly_heart.core.network_clients import external_async_client
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.runtime_layout import current_runtime_layout


@dataclass(frozen=True, slots=True)
class PhotoFont:
    size: int
    digest: str
    path: str

    @property
    def filename(self) -> str:
        return self.path.rsplit("/", 1)[1]

    def urls(self, locale: str | None) -> tuple[str, str]:
        origin = f"https://raw.githubusercontent.com/{self.path}"
        mirror = f"https://gh-proxy.com/{origin}"
        return (mirror, origin) if prefers_china_mirrors(locale) else (origin, mirror)

    def valid(self, path: Path) -> bool:
        try:
            if not path.is_file() or path.stat().st_size != self.size:
                return False
            with path.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest() == self.digest
        except OSError:
            return False


def photo_font_dir() -> Path:
    return current_runtime_layout().model_cache_root / "photo-fonts"


def fonts_for_language(language: str) -> list[PhotoFont]:
    catalog = current_runtime_layout().package_resource("data", "photo-fonts.txt")
    info = get_language_info(language)
    bucket = (
        info.code
        if info and info.code in {"ar", "hi", "th", "ja", "ko", "zh-CN", "zh-TW"}
        else "general"
    )
    fonts = []
    for row in catalog.read_text(encoding="ascii").splitlines():
        code, slot, _, size, digest, path = row.split("|")
        if code == bucket and slot == "bold":
            fonts.append(PhotoFont(int(size), digest, path))
    return fonts


def _pending(root: Path, installed: Path, language: str) -> list[PhotoFont]:
    if root.is_symlink() or root.is_junction():
        raise OSError("unsafe font cache")
    pending = [
        font
        for font in fonts_for_language(language)
        if not font.valid(installed / font.filename) and not font.valid(root / font.filename)
    ]
    if pending:
        root.mkdir(parents=True, exist_ok=True)
    return pending


async def _fetch(client: httpx.AsyncClient, url: str, font: PhotoFont, root: Path) -> bool:
    digest = hashlib.sha256()
    total = 0
    async with asyncio.timeout(60), client.stream("GET", url) as response:
        response.raise_for_status()
        with tempfile.NamedTemporaryFile(dir=root, suffix=".part", delete_on_close=False) as file:
            async for chunk in response.aiter_raw(128 * 1024):
                total += len(chunk)
                if total > font.size:
                    return False
                digest.update(chunk)
                await run_owned_thread_call(lambda: file.write(chunk))
            if total != font.size or digest.hexdigest() != font.digest:
                return False
            file.close()
            os.replace(file.name, root / font.filename)
    return True


async def provision_photo_fonts(
    language: str, locale: str | None, diagnostic: Callable[[str, dict], None]
) -> None:
    try:
        root = photo_font_dir()
        installed = current_runtime_layout().package_resource("data", "fonts", "photo")
        pending = await run_owned_thread_call(lambda: _pending(root, installed, language))
        if not pending:
            return
        for font in pending:
            if (installed / font.filename).exists() or (root / font.filename).exists():
                diagnostic(
                    "fonts", {"failure_code": "photo_font_checksum", "reason": font.filename}
                )
        diagnostic("fonts", {"outcome": "downloading", "reason": language})
        if shutil.disk_usage(root).free < sum(font.size for font in pending):
            diagnostic("fonts", {"failure_code": "photo_font_disk_space"})
            return
        outcome = "ready"
        async with external_async_client(
            timeout=httpx.Timeout(15, connect=5),
            follow_redirects=False,
            headers={"Accept-Encoding": "identity"},
        ) as client:
            for font in pending:
                for url in font.urls(locale):
                    try:
                        if await _fetch(client, url, font, root):
                            break
                        failure = "photo_font_checksum"
                    except httpx.HTTPError, TimeoutError:
                        failure = "photo_font_unavailable"
                    except OSError:
                        diagnostic(
                            "fonts", {"failure_code": "photo_font_cache", "reason": font.filename}
                        )
                        outcome = "bundled_fallback"
                        break
                    diagnostic("fonts", {"failure_code": failure, "reason": font.filename})
                else:
                    outcome = "bundled_fallback"
        diagnostic("fonts", {"outcome": outcome, "reason": language})
    except (OSError, ValueError) as exc:
        diagnostic("fonts", {"failure_code": "photo_font_cache", "reason": type(exc).__name__})
