from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace

from puripuly_heart.app.ports.peer_sharing import (
    PeerSharingPresentation,
    PeerSharingSpeech,
    unavailable_presentation,
)
from puripuly_heart.app.services.peer_sharing import PeerSharingRuntime
from puripuly_heart.core.peer_sharing.invitation import decode_invitation, encode_invitation

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PeerSharingPreferences:
    notice_accepted: bool = False
    enabled: bool = False


class PeerSharingAccess:
    def __init__(
        self,
        *,
        preferences: Callable[[], PeerSharingPreferences],
        save: Callable[[PeerSharingPreferences], Awaitable[None]],
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._preferences = preferences
        self._save = save
        self._clock = clock
        self._resume: asyncio.Task[None] | None = None
        self._runtime: PeerSharingRuntime | None = None
        self._detach: tuple[Callable[[], None], ...] = ()
        self._observers: set[Callable[[PeerSharingPresentation], None]] = set()
        self._speech_observers: set[Callable[[PeerSharingSpeech], None]] = set()

    def attach(self, runtime: PeerSharingRuntime | None) -> None:
        for detach in self._detach:
            detach()
        self.cancel_resume()
        self._runtime = runtime
        self._detach = (
            (runtime.observe(self._publish), runtime.observe_speech(self._publish_speech))
            if runtime is not None
            else ()
        )
        self._publish(self.presentation())
        preferences = self._preferences()
        if runtime is not None and preferences.enabled and preferences.notice_accepted:
            self._resume = asyncio.create_task(
                self._resume_auto(runtime), name="direct-link-resume"
            )

    @staticmethod
    async def _resume_auto(runtime: PeerSharingRuntime) -> None:
        try:
            await runtime.start_auto()
        except Exception as exc:
            logger.error("Direct Link could not resume: %s", type(exc).__name__)

    @staticmethod
    def _notify[T](observers: set[Callable[[T], None]], value: T) -> None:
        for callback in tuple(observers):
            try:
                callback(value)
            except Exception as exc:
                logger.error("Direct Link observer failed: %s", type(exc).__name__)

    def _publish(self, presentation: PeerSharingPresentation) -> None:
        self._notify(self._observers, presentation)

    def _publish_speech(self, speech: PeerSharingSpeech) -> None:
        self._notify(self._speech_observers, speech)

    @property
    def notice_accepted(self) -> bool:
        return self._preferences().notice_accepted

    async def accept_notice(self) -> None:
        await self._save(replace(self._preferences(), notice_accepted=True))

    def cancel_resume(self) -> asyncio.Task[None] | None:
        resume, self._resume = self._resume, None
        if resume is not None:
            resume.cancel()
        return resume

    async def _remember(self, enabled: bool) -> None:
        preferences = self._preferences()
        if preferences.enabled != enabled:
            await self._save(replace(preferences, enabled=enabled))
            if self._preferences().enabled != enabled:
                raise RuntimeError("Direct Link preference was not saved")

    def presentation(self) -> PeerSharingPresentation:
        if self._runtime is None:
            return unavailable_presentation()
        return self._runtime.presentation()

    def observe(self, callback: Callable[[PeerSharingPresentation], None]) -> Callable[[], None]:
        self._observers.add(callback)
        return lambda: self._observers.discard(callback)

    def observe_speech(self, callback: Callable[[PeerSharingSpeech], None]) -> Callable[[], None]:
        self._speech_observers.add(callback)
        return lambda: self._speech_observers.discard(callback)

    def _authorized(self) -> PeerSharingRuntime:
        if self._runtime is None:
            raise RuntimeError("Peer sharing is not available")
        if not self.notice_accepted:
            raise PermissionError("The Direct Link notice has not been accepted")
        return self._runtime

    async def start(self) -> None:
        runtime = self._authorized()
        await self._remember(True)
        await runtime.start_auto()

    async def leave(self) -> None:
        await self._authorized().start_auto()

    async def stop(self) -> None:
        resume = self.cancel_resume()
        try:
            await self._remember(False)
        finally:
            if resume is not None:
                await asyncio.wait((resume,))
            if self._runtime is not None:
                await self._runtime.stop()

    async def invite(self) -> str:
        runtime = self._authorized()
        group = runtime.reinvite_manual() or await runtime.create_manual()
        return encode_invitation(group)

    async def join(self, invitation: str) -> bool:
        runtime = self._authorized()
        group = decode_invitation(invitation)
        if group is None or group.expires_at <= self._clock():
            return False
        was_active = runtime.presentation().active
        await runtime.join_manual(group)
        if runtime.presentation().mode == "manual":
            return True
        if was_active:
            await runtime.start_auto()
        else:
            await runtime.stop()
        return False


__all__ = ["PeerSharingAccess"]
