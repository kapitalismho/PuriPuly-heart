from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

from puripuly_heart.app.services.model_assets import ModelAssetsApplication, ModelAssetsError
from puripuly_heart.config.settings_vnext.schema import ReadingsIntent
from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.readings import ReadingService


class ReadingApplicationOwner:
    def __init__(
        self,
        service: ReadingService,
        assets: ModelAssetsApplication,
        *,
        refresh_consumers: Callable[[], None],
    ) -> None:
        self._service = service
        self._assets = assets
        self._refresh_consumers = refresh_consumers
        self._scope = LifecycleScope("ReadingApplicationOwner")
        self._intent = ReadingsIntent()
        self._enabled: frozenset[str] = frozenset()
        self._dictionary: Path | None = None
        self._ensure_task: asyncio.Task[None] | None = None
        self._closed = False

    def apply(self, intent: ReadingsIntent) -> None:
        if self._closed or intent == self._intent:
            return
        start_dictionary = intent.japanese_furigana and not self._intent.japanese_furigana
        self._intent = intent
        self._enabled = frozenset(
            language
            for language, enabled in (
                ("ja", intent.japanese_furigana),
                ("ko", intent.korean_romanization),
                ("zh", intent.mandarin_pinyin),
            )
            if enabled
        )
        if not intent.japanese_furigana:
            self._dictionary = None
        self._configure()
        if start_dictionary and (self._ensure_task is None or self._ensure_task.done()):
            self._ensure_task = start_lifecycle_task(
                self._scope,
                self._ensure_dictionary(),
                name=f"dictionary-{self._service.generation}",
            )

    def dictionary_changed(self) -> None:
        if not self._closed and self._intent.japanese_furigana:
            self._dictionary = self._assets.verified_reading_dictionary_dir()
            self._configure()

    async def retire_dictionary(self) -> None:
        # The asset owner withholds the verified path until promotion or rollback settles.
        self.dictionary_changed()
        # Off and shutdown may already have retired a reader that is still doing native work.
        await self._service.drain_retired_dictionary()

    def _configure(self) -> None:
        previous = self._service.generation
        self._service.configure(enabled=self._enabled, dictionary_path=self._dictionary)
        if self._service.generation != previous:
            self._refresh_consumers()

    async def _ensure_dictionary(self) -> None:
        if self._closed or not self._intent.japanese_furigana:
            return
        try:
            await self._assets.ensure_reading_dictionary()
        except ModelAssetsError:
            return
        self.dictionary_changed()

    def freeze(self) -> None:
        self._closed = True
        self._service.close()

    async def drain_assets(self) -> None:
        try:
            await self._scope.close()
        finally:
            await self._assets.cancel_reading_dictionary_and_wait()
