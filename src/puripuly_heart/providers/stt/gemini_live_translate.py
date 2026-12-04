from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Callable
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
from functools import partial
from typing import Any

from google.genai import types

from puripuly_heart.core.owned_thread import wait_for_owned_future
from puripuly_heart.providers.stt.gemini_transcribe import (
    _GeminiClientResources,
    _live_resource_closers,
    _prepare_live_resources_sync,
)

GEMINI_LIVE_TRANSLATE_MODEL = "gemini-4-live-translate"
_MAX_GO_AWAY_GRACE_S = 60.0
_TARGET_ALIASES = {"zh-cn": "zh-Hans", "zh-tw": "zh-Hant", "pt": "pt-BR"}

logger = logging.getLogger(__name__)


async def _release_prepared(preparation: asyncio.Future[_GeminiClientResources]) -> None:
    async with AsyncExitStack() as cleanup:
        try:
            resources = await preparation
        except Exception as error:
            for close in reversed(getattr(error, "_gemini_cleanup_retry", ())):
                cleanup.push_async_callback(asyncio.to_thread, close)
        else:
            for close in reversed(_live_resource_closers(resources)):
                cleanup.push_async_callback(close)


def _go_away_grace(time_left: str | None) -> float:
    if time_left and time_left.endswith("s"):
        try:
            grace = float(time_left[:-1])
            if math.isfinite(grace):
                return min(_MAX_GO_AWAY_GRACE_S, max(0.0, grace))
        except ValueError:
            pass
    return 0.0


@dataclass(slots=True)
class GeminiLiveTranslateBackend:
    api_key: str

    async def open_session(
        self,
        *,
        source_language: str,
        target_language: str,
        on_source: Callable[[str, str | None], None],
        on_translation: Callable[[str], None],
        on_error: Callable[[], None],
    ) -> _GeminiLiveTranslateSession:
        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            translation_config=types.TranslationConfig(
                target_language_code=_TARGET_ALIASES.get(target_language.lower(), target_language),
                echo_target_language=False,
            ),
        )
        loop = asyncio.get_running_loop()
        preparation = loop.run_in_executor(
            None, partial(_prepare_live_resources_sync, self.api_key, config)
        )
        cleanup = AsyncExitStack()
        cleanup.push_async_callback(_release_prepared, preparation)
        try:
            resources = await asyncio.shield(preparation)
            live = await cleanup.enter_async_context(
                resources.client.aio.live.connect(
                    model=GEMINI_LIVE_TRANSLATE_MODEL, config=resources.config
                )
            )
        except BaseException:
            try:
                await wait_for_owned_future(asyncio.create_task(cleanup.aclose()))
            except Exception:
                logger.warning("Gemini Live Translate startup cleanup failed")
            raise
        return _GeminiLiveTranslateSession(live, cleanup, on_source, on_translation, on_error)


class _GeminiLiveTranslateSession:
    def __init__(
        self,
        live: Any,
        cleanup: AsyncExitStack,
        on_source: Callable[[str, str | None], None],
        on_translation: Callable[[str], None],
        on_error: Callable[[], None],
    ) -> None:
        self._live = live
        self._cleanup = cleanup
        self._on_source = on_source
        self._on_translation = on_translation
        self._on_error = on_error
        self._closing: asyncio.Task[None] | None = None
        self._reader = asyncio.create_task(self._receive())

    async def send_audio(self, pcm: bytes) -> None:
        await self._live.send_realtime_input(
            audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000")
        )

    async def _receive(self) -> None:
        try:
            async with asyncio.timeout(None) as timeout:
                loop = asyncio.get_running_loop()
                while self._closing is None:
                    received = False
                    async for message in self._live.receive():
                        if self._closing is not None:
                            return
                        received = True
                        content = message.server_content
                        if content is not None:
                            source = content.input_transcription
                            target = content.output_transcription
                            if source is not None and (source.text or source.language_code):
                                self._on_source(source.text or "", source.language_code)
                            if target is not None and target.text:
                                self._on_translation(target.text)
                        if message.go_away is not None and timeout.when() is None:
                            timeout.reschedule(
                                loop.time() + _go_away_grace(message.go_away.time_left)
                            )
                    if not received:
                        break
        except Exception:
            pass
        if self._closing is None:
            self._on_error()

    async def _finish_close(self) -> None:
        try:
            with suppress(asyncio.CancelledError):
                await self._reader
        finally:
            await self._cleanup.aclose()

    async def close(self) -> None:
        if self._closing is None:
            self._reader.cancel()
            self._closing = asyncio.create_task(self._finish_close())
        await wait_for_owned_future(self._closing)
