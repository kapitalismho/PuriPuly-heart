from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, TypeVar

DIRECT_VOICE_PROVIDER_ID = "gemini-4-live-translate"


class DirectVoiceCapture(Protocol):
    def prepare(self) -> None: ...
    def feed(self, pcm: bytes, *, speech: bool) -> None: ...
    def gate_closed(self) -> None: ...
    def retire(self) -> None: ...
    async def close(self) -> None: ...


_ConfigT = TypeVar("_ConfigT")
DirectVoiceCaptureFactory = Callable[[_ConfigT], DirectVoiceCapture | None]
