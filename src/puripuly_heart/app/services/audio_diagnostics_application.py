from __future__ import annotations

from dataclasses import dataclass

from puripuly_heart.app.services.application_runtime_logging import (
    ApplicationRuntimeLoggingOwner,
)
from puripuly_heart.core.stt.notifications import FinalTranscriptSuppressedNotification


@dataclass(slots=True)
class AudioDiagnosticsApplicationOwner:
    runtime_logging: ApplicationRuntimeLoggingOwner

    def on_final_transcript_suppressed(
        self,
        notification: FinalTranscriptSuppressedNotification,
    ) -> None:
        self.runtime_logging.emit_diagnostic(
            "[STT][SuppressedFinalNotification] "
            f"provider={notification.stt_provider_name.value} "
            f"channel={notification.channel} "
            f"utterance_id={str(notification.utterance_id)[:8]}"
        )


__all__ = [
    "AudioDiagnosticsApplicationOwner",
]
