from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from websockets.asyncio.client import ClientConnection
from websockets.protocol import State

from puripuly_heart.core.language import get_language_info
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
_BOUNDARY_SIGNALS = ("turn_complete", "generation_complete", "interrupted", "waiting_for_input")

logger = logging.getLogger(__name__)


def _source_instruction(source_language: str, target_language: str) -> str | None:
    source = get_language_info(source_language)
    target = get_language_info(target_language)
    if source is None or target is None or source.code == target.code:
        return None
    return (
        f"The speaker is speaking {source.name}. "
        f"Translate the {source.name} speech into {target.name}."
    )


def _go_away_grace(time_left: str | None) -> float:
    if time_left and time_left.endswith("s"):
        try:
            grace = float(time_left[:-1])
            if math.isfinite(grace):
                return min(_MAX_GO_AWAY_GRACE_S, max(0.0, grace))
        except ValueError:
            pass
    return 0.0


def _prepare_live_translate_resources_sync(
    api_key: str, source_language: str, target_language: str, echo_target_language: bool
) -> _GeminiClientResources:
    from google.genai import types

    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=_source_instruction(source_language, target_language),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        translation_config=types.TranslationConfig(
            target_language_code=_TARGET_ALIASES.get(target_language.lower(), target_language),
            echo_target_language=echo_target_language,
        ),
    )
    return _prepare_live_resources_sync(api_key, config)


@dataclass(slots=True)
class GeminiLiveTranslateBackend:
    api_key: str

    async def open_session(
        self,
        *,
        source_language: str,
        target_language: str,
        echo_target_language: bool,
        on_source: Callable[[str, str | None], None],
        on_translation: Callable[[str], None],
        on_error: Callable[[], None],
    ) -> _GeminiLiveTranslateSession:
        loop = asyncio.get_running_loop()
        preparation = loop.run_in_executor(
            None,
            _prepare_live_translate_resources_sync,
            self.api_key,
            source_language,
            target_language,
            echo_target_language,
        )
        session = _GeminiLiveTranslateSession(
            preparation, on_source, on_translation, on_error, target_language
        )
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
        target_language: str,
    ) -> None:
        self._preparation: asyncio.Future[_GeminiClientResources] | None = preparation
        self._target_language = target_language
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
        from google.genai import types

        await self._live.send_realtime_input(
            audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000")
        )

    async def _receive(self) -> None:
        try:
            async with asyncio.timeout(None) as timeout:
                loop = asyncio.get_running_loop()
                started = loop.time()
                language: str | None = None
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
                            elapsed = loop.time() - started
                            if source is not None and source.language_code not in (None, language):
                                language = source.language_code
                                logger.info(
                                    "Gemini Live Translate input language target=%s "
                                    "language=%s elapsed=%.2f",
                                    self._target_language,
                                    language,
                                    elapsed,
                                )
                            signals = [
                                name for name in _BOUNDARY_SIGNALS if getattr(content, name, None)
                            ]
                            signals += [
                                f"{name}_finished"
                                for name, item in (("input", source), ("output", target))
                                if item is not None and item.finished
                            ]
                            if signals:
                                logger.info(
                                    "Gemini Live Translate boundary target=%s signals=%s "
                                    "elapsed=%.2f",
                                    self._target_language,
                                    ",".join(signals),
                                    elapsed,
                                )
                            logger.debug(
                                "Gemini Live Translate fragment target=%s source_chars=%d "
                                "translation_chars=%d elapsed=%.2f",
                                self._target_language,
                                len(source.text or "") if source is not None else 0,
                                len(target.text or "") if target is not None else 0,
                                elapsed,
                            )
                            if source is not None and (source.text or source.language_code):
                                self._on_source(source.text or "", source.language_code)
                            if target is not None and target.text:
                                self._on_translation(target.text)
                        if message.go_away is not None:
                            logger.info(
                                "Gemini Live Translate go_away target=%s time_left=%s",
                                self._target_language,
                                message.go_away.time_left,
                            )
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
