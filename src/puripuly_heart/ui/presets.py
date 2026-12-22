from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Protocol

from puripuly_heart.app.ports.client_messages import Message
from puripuly_heart.app.services.preset_presentation import (
    PresetEditorValues,
    PresetLanguages,
    PresetPresentation,
    PresetSlotPresentation,
)
from puripuly_heart.config.translation_values import GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
from puripuly_heart.core.language import get_language_info
from puripuly_heart.ui.i18n import language_name, localize_message, provider_label, t

logger = logging.getLogger(__name__)

PEER_SOURCE_AUTO = "auto"


class PresetApplication(Protocol):
    def preset_presentation(self) -> PresetPresentation | None: ...

    def observe_preset_presentation(
        self, callback: Callable[[PresetPresentation], None]
    ) -> Callable[[], None]: ...

    async def apply_preset(self, slot: int, *, slot_revision: int) -> dict: ...

    async def save_preset(
        self,
        slot: int,
        *,
        slot_revision: int,
        configuration: dict[str, object] | None = None,
    ) -> dict: ...

    async def rename_preset(self, slot: int, alias: str) -> dict: ...

    def preset_editor_values(self, base_slot: int | None) -> PresetEditorValues: ...

    def preset_editor_configuration(
        self, *, base_slot: int | None, values: PresetEditorValues
    ) -> dict[str, object]: ...

    def preset_editor_secondary_source_codes(
        self, *, base_slot: int | None, values: PresetEditorValues
    ) -> frozenset[str]: ...


def short_language(code: str) -> str:
    info = get_language_info(code)
    return (info.code if info else code).split("-")[0].upper()


def effective_peer_source(languages: PresetLanguages) -> str:
    if languages.peer_source_mode == PEER_SOURCE_AUTO:
        return PEER_SOURCE_AUTO
    return languages.peer_source or languages.source


def effective_peer_target(languages: PresetLanguages) -> str:
    return languages.peer_target or languages.target


def peer_source_label(code: str) -> str:
    return t("dashboard.peer_source.automatic") if code == PEER_SOURCE_AUTO else language_name(code)


def engine_label(value: str) -> str:
    if value == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
        return t(f"settings.voice_translation.{value}")
    return provider_label(value).replace("\n", " ")


def pair_label(entry: PresetSlotPresentation) -> str:
    if entry.languages is None:
        return "+"
    return f"{short_language(entry.languages.source)} → {short_language(entry.languages.target)}"


def slot_name(entry: PresetSlotPresentation) -> str:
    if entry.alias:
        return entry.alias
    if entry.languages is None:
        return t("presets.empty")
    return language_name(entry.languages.target)


def slot_title(entry: PresetSlotPresentation) -> str:
    return f"{entry.slot} · {slot_name(entry)}"


def state_label(entry: PresetSlotPresentation) -> str:
    return t(f"presets.state.{entry.state}")


def first_reason(entry: PresetSlotPresentation) -> str | None:
    return localize_message(entry.reasons[0]) if entry.reasons else None


def result_problem(result: dict) -> str | None:
    problems = result.get("problems")
    return localize_message(Message.from_json(problems[0]["message"])) if problems else None


def result_message(result: dict) -> str | None:
    error = result.get("error")
    if isinstance(error, dict):
        problem = result_problem(error)
        if problem is not None:
            return problem
        code = error.get("code")
        return t(f"presets.error.{code}", default=t("presets.error.default"))
    if result.get("status") in {"failed", "persistence_failed", "interrupted"}:
        return t("presets.error.default")
    return None


class PresetController:

    def __init__(self, application: PresetApplication, run_task: Callable[..., object]) -> None:
        self.application = application
        self._run_task = run_task
        self._listeners: list[Callable[[PresetPresentation], None]] = []
        self._unsubscribe: Callable[[], None] | None = None
        self._applying = False
        self._queued: tuple[int, Callable[[int, dict], None] | None] | None = None
        self.presentation: PresetPresentation | None = None

    def attach(self) -> None:
        if self._unsubscribe is None:
            self._unsubscribe = self.application.observe_preset_presentation(self._publish)

    def detach(self) -> None:
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None
        self._listeners.clear()

    def listen(self, callback: Callable[[PresetPresentation], None]) -> None:
        self._listeners.append(callback)
        if self.presentation is not None:
            callback(self.presentation)

    def _publish(self, presentation: PresetPresentation) -> None:
        self.presentation = presentation
        for callback in tuple(self._listeners):
            try:
                callback(presentation)
            except Exception:
                logger.exception("Preset view refresh failed")

    def slot(self, number: int) -> PresetSlotPresentation | None:
        return self.presentation.slot(number) if self.presentation is not None else None

    def apply(self, slot: int, on_result: Callable[[int, dict], None] | None = None) -> None:
        self._queued = (slot, on_result)
        if not self._applying:
            self._applying = True
            self._run_task(self._drain)

    async def _drain(self) -> None:
        try:
            while self._queued is not None:
                slot, on_result = self._queued
                self._queued = None
                entry = self.slot(slot)
                result: dict = {"status": "failed"}
                if entry is not None:
                    try:
                        result = await self.application.apply_preset(
                            slot, slot_revision=entry.slot_revision
                        )
                    except Exception as exc:
                        logger.warning("Preset apply failed: %s", type(exc).__name__)
                if self._queued is None and on_result is not None:
                    on_result(slot, result)
        finally:
            self._applying = False

    async def save_current(self, slot: int) -> dict:
        entry = self.slot(slot)
        return await self.application.save_preset(
            slot, slot_revision=entry.slot_revision if entry is not None else 0
        )

    async def save_values(
        self, slot: int, values: PresetEditorValues, *, base_slot: int | None
    ) -> dict:
        entry = self.slot(slot)
        configuration = self.application.preset_editor_configuration(
            base_slot=base_slot, values=values
        )
        return await self.application.save_preset(
            slot,
            slot_revision=entry.slot_revision if entry is not None else 0,
            configuration=configuration,
        )

    async def rename(self, slot: int, alias: str) -> dict:
        return await self.application.rename_preset(slot, alias)

    def editor_values(self, base_slot: int | None) -> PresetEditorValues:
        return self.application.preset_editor_values(base_slot)

    def editor_secondary_source_codes(
        self, values: PresetEditorValues, *, base_slot: int | None
    ) -> frozenset[str]:
        return self.application.preset_editor_secondary_source_codes(
            base_slot=base_slot, values=values
        )


__all__ = [
    "PEER_SOURCE_AUTO",
    "PresetApplication",
    "PresetController",
    "effective_peer_source",
    "effective_peer_target",
    "engine_label",
    "first_reason",
    "pair_label",
    "peer_source_label",
    "result_message",
    "result_problem",
    "short_language",
    "slot_name",
    "slot_title",
    "state_label",
]
