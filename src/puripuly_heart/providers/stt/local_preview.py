from __future__ import annotations

from dataclasses import dataclass, field

from puripuly_heart.core.stt.backend import STTProviderTurnIdentity


@dataclass(frozen=True, slots=True)
class LocalPreviewText:
    identity: STTProviderTurnIdentity
    attempt: int
    text: str
    detected_language: str = ""
    audio_ms: float = 0.0
    inference_ms: float = 0.0


@dataclass(slots=True)
class LocalPreviewResult:
    confirmed: LocalPreviewText | None = field(init=False, default=None, repr=False)
    _finished: LocalPreviewText | None = field(init=False, default=None, repr=False)

    def finish(self, preview: LocalPreviewText) -> None:
        self._finished = preview

    def confirm(self, identity: STTProviderTurnIdentity, attempt: int) -> None:
        preview = self._finished
        if (
            preview is not None
            and preview.identity == identity
            and preview.attempt == attempt
            and any(char.isalnum() for char in preview.text)
        ):
            self.confirmed = preview

    def clear(self) -> None:
        self.confirmed = None
        self._finished = None


__all__ = ["LocalPreviewResult", "LocalPreviewText"]
