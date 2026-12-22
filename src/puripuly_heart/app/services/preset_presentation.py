from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Literal

from puripuly_heart.app.ports.client_messages import Message, Need
from puripuly_heart.config.translation_values import GEMINI_LIVE_TRANSLATE_VOICE_ROUTE

logger = logging.getLogger(__name__)

PresetSlotState = Literal["empty", "unavailable", "running", "not_running", "modified", "saved"]


@dataclass(frozen=True, slots=True)
class PresetLanguages:
    source: str
    target: str
    secondary_target: str
    peer_source: str
    peer_target: str
    peer_source_mode: str
    secondary_source: str = ""


@dataclass(frozen=True, slots=True)
class PresetEditorValues:
    languages: PresetLanguages
    self_stt: str
    peer_stt: str
    translation: str
    self_direct: bool = False
    peer_direct: bool = False


@dataclass(frozen=True, slots=True)
class PresetSlotPresentation:
    slot: int
    alias: str
    slot_revision: int
    state: PresetSlotState
    active: bool
    reasons: tuple[Message, ...] = ()
    needs: Need | None = None
    languages: PresetLanguages | None = None
    self_stt: str | None = None
    peer_stt: str | None = None
    translation_model: str | None = None


@dataclass(frozen=True, slots=True)
class PresetPresentation:
    revision: int
    active_slot: int | None
    slots: tuple[PresetSlotPresentation, ...]

    def slot(self, number: int) -> PresetSlotPresentation | None:
        return next((entry for entry in self.slots if entry.slot == number), None)


def preset_presentation_from_inspection(inspection: Mapping[str, object]) -> PresetPresentation:
    slots = []
    for raw in inspection["slots"]:
        state = raw["state"]
        active = bool(raw.get("active"))
        if state in {"matching", "modified"} and not active:
            state = "saved"
        elif state == "matching":
            state = "running" if raw.get("runtime_converged") is True else "not_running"
        configuration = raw.get("configuration")
        languages = self_stt = peer_stt = translation = None
        if isinstance(configuration, Mapping):
            lang = configuration["languages"]
            languages = PresetLanguages(
                source=lang["source_language"],
                target=lang["target_language"],
                secondary_target=lang["secondary_target_language"],
                peer_source=lang["peer_source_language"],
                peer_target=lang["peer_target_language"],
                peer_source_mode=lang["peer_source_mode"],
                secondary_source=raw.get("effective_secondary_source_language", ""),
            )
            self_stt = configuration["stt"]["provider"]
            peer_stt = configuration["peer_stt"]["provider"]
            routed = configuration["translation"]
            translation = routed["model"]
            if routed["self_voice_route"] == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
                self_stt = translation = GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
            if routed["peer_voice_route"] == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
                peer_stt = GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
        slots.append(
            PresetSlotPresentation(
                slot=raw["slot"],
                alias=raw["alias"],
                slot_revision=raw["slot_revision"],
                state=state,
                active=active,
                reasons=tuple(
                    Message.from_json(problem["message"]) for problem in raw.get("problems", ())
                ),
                needs=next(
                    (
                        Need(problem["needs"]["kind"], problem["needs"]["id"])
                        for problem in raw.get("problems", ())
                        if problem["needs"] is not None
                    ),
                    None,
                ),
                languages=languages,
                self_stt=self_stt,
                peer_stt=peer_stt,
                translation_model=translation,
            )
        )
    return PresetPresentation(
        revision=inspection["revision"],
        active_slot=inspection.get("active_slot"),
        slots=tuple(slots),
    )


class PresetPresentationOwner:
    def __init__(self, inspect: Callable[[], Awaitable[Mapping[str, object]]]) -> None:
        self._inspect = inspect
        self._observers: list[Callable[[PresetPresentation], None]] = []
        self._task: asyncio.Task | None = None
        self._dirty = True
        self._closed = False
        self._retry_handle: asyncio.TimerHandle | None = None
        self._retries = 0
        self.current: PresetPresentation | None = None

    def observe(self, callback: Callable[[PresetPresentation], None]) -> Callable[[], None]:
        self._observers.append(callback)
        if self.current is not None:
            callback(self.current)
        if self._dirty:
            self._schedule()

        def unsubscribe() -> None:
            if callback in self._observers:
                self._observers.remove(callback)

        return unsubscribe

    def invalidate(self) -> None:
        self._dirty = True
        self._retries = 0
        if self._retry_handle is not None:
            self._retry_handle.cancel()
            self._retry_handle = None
        if self._observers:
            self._schedule()

    def close(self) -> None:
        self._closed = True
        self._observers.clear()
        if self._retry_handle is not None:
            self._retry_handle.cancel()
            self._retry_handle = None
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def _schedule(self) -> None:
        if self._closed or (self._task is not None and not self._task.done()):
            return
        if self._retry_handle is not None:
            self._retry_handle.cancel()
            self._retry_handle = None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._task = loop.create_task(self._refresh(), name="preset-presentation-refresh")

    def _schedule_retry(self) -> None:
        if (
            self._closed
            or not self._observers
            or self._retry_handle is not None
            or self._retries >= 3
        ):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        delay = 0.25 * (2**self._retries)
        self._retries += 1
        self._retry_handle = loop.call_later(delay, self._retry)

    def _retry(self) -> None:
        self._retry_handle = None
        if not self._closed and self._dirty:
            self._schedule()

    async def _refresh(self) -> None:
        while self._dirty and not self._closed:
            self._dirty = False
            try:
                presentation = preset_presentation_from_inspection(await self._inspect())
            except Exception as exc:
                logger.warning("Preset presentation refresh failed: %s", type(exc).__name__)
                self._dirty = True
                self._schedule_retry()
                return
            self._retries = 0
            self.current = presentation
            for callback in tuple(self._observers):
                try:
                    callback(presentation)
                except Exception:
                    logger.exception("Preset presentation observer failed")
