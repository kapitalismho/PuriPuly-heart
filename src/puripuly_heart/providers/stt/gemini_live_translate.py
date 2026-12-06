from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from google.genai import types
from websockets.asyncio.client import ClientConnection
from websockets.protocol import State

from puripuly_heart.core.owned_thread import wait_for_owned_future
from puripuly_heart.core.runtime.direct_voice import DirectVoiceStartupCleanupError
from puripuly_heart.providers.stt.gemini_transcribe import (
    _GeminiClientResources,
    _live_resource_closers,
    _prepare_live_resources_sync,
)

GEMINI_LIVE_TRANSLATE_MODEL = "gemini-4-live-translate"
_MAX_GO_AWAY_GRACE_S = 60.0
_TARGET_ALIASES = {"zh-cn": "zh-Hans", "zh-tw": "zh-Hant", "pt": "pt-BR"}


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
        session = _GeminiLiveTranslateSession(preparation, on_source, on_translation, on_error)
        try:
            try:
                await session.start()
            except Exception:
                on_error()
                raise
        except BaseException:
            try:
                await session.close()
            except asyncio.CancelledError:
                if session.cleanup_pending:
                    raise DirectVoiceStartupCleanupError(session.close) from None
                raise
            except Exception:
                raise DirectVoiceStartupCleanupError(session.close) from None
            raise
        return session


class _GeminiLiveTranslateSession:
    def __init__(
        self,
        preparation: asyncio.Future[_GeminiClientResources],
        on_source: Callable[[str, str | None], None],
        on_translation: Callable[[str], None],
        on_error: Callable[[], None],
    ) -> None:
        self._preparation: asyncio.Future[_GeminiClientResources] | None = preparation
        self._live: Any = None
        self._live_context: Any = None
        self._remaining: list[Callable[[], Awaitable[None]]] = []
        self._on_source = on_source
        self._on_translation = on_translation
        self._on_error = on_error
        self._closing: asyncio.Task[None] | None = None
        self._reader: asyncio.Task[None] | None = None
        self._retired = False

    @property
    def cleanup_pending(self) -> bool:
        return self._preparation is not None or bool(self._remaining)

    async def start(self) -> None:
        assert self._preparation is not None
        resources = await asyncio.shield(self._preparation)
        websocket_options = resources.client._api_client._websocket_ssl_ctx
        create_connection = websocket_options["create_connection"]
        socket: ClientConnection | None = None

        def track_socket(*args: Any, **kwargs: Any) -> ClientConnection:
            nonlocal socket
            socket = create_connection(*args, **kwargs)
            return socket

        websocket_options["create_connection"] = track_socket
        try:
            context = resources.client.aio.live.connect(
                model=GEMINI_LIVE_TRANSLATE_MODEL, config=resources.config
            )
            self._live = await context.__aenter__()
        except BaseException:
            if (
                socket is not None
                and hasattr(socket, "transport")
                and socket.state is not State.CLOSED
            ):
                self._remaining.append(socket.close)
            raise
        finally:
            websocket_options["create_connection"] = create_connection
        self._live_context = context
        self._remaining.append(self._close_socket)
        self._reader = asyncio.create_task(self._receive())

    async def _close_socket(self) -> None:
        context, self._live_context = self._live_context, None
        if context is not None:
            await context.__aexit__(None, None, None)
        else:
            await self._live.close()
        self._live = None

    async def send_audio(self, pcm: bytes) -> None:
        await self._live.send_realtime_input(
            audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000")
        )

    async def _receive(self) -> None:
        try:
            async with asyncio.timeout(None) as timeout:
                loop = asyncio.get_running_loop()
                while not self._retired:
                    received = False
                    async for message in self._live.receive():
                        if self._retired:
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
        if not self._retired:
            self._on_error()

    async def _finish_close(self) -> None:
        if self._reader is not None:
            await asyncio.gather(self._reader, return_exceptions=True)
            self._reader = None
        if self._preparation is not None:
            try:
                resources = await self._preparation
            except Exception as error:
                self._remaining.extend(
                    partial(asyncio.to_thread, close)
                    for close in getattr(error, "_gemini_cleanup_retry", ())
                )
            else:
                self._remaining.extend(_live_resource_closers(resources))
            self._preparation = None
        pending, self._remaining = self._remaining, []
        for close in pending:
            try:
                await close()
            except Exception, asyncio.CancelledError:
                self._remaining.append(close)
        if self._remaining:
            raise RuntimeError("Gemini Live Translate cleanup incomplete")

    async def close(self) -> None:
        if not self._retired:
            self._retired = True
            if self._reader is not None:
                self._reader.cancel()
        if self._closing is None or self._closing.done():
            if not self.cleanup_pending:
                return
            self._closing = asyncio.create_task(self._finish_close())
        await wait_for_owned_future(self._closing)
