from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from puripuly_heart.core.stt.backend import (
    STTNativeProvenance,
    STTProviderTurnIdentity,
    STTProviderTurnTerminal,
    STTProviderTurnUpdate,
    STTTextContribution,
)
from puripuly_heart.domain.models import FinalLanguageRun, FinalSpeakerRun
from puripuly_heart.domain.recognition import RecognitionTextOrigin


class STTNormalizationError(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class STTNormalizationDiagnostic:
    identity: STTProviderTurnIdentity
    reason: str


class STTScopedTurnNormalizer:
    MAX_ASSEMBLY_BYTES = 1024 * 1024
    MAX_LANGUAGE_RUNS = 256
    MAX_SPEAKER_RUNS = 256

    def __init__(
        self,
        identity: STTProviderTurnIdentity,
        *,
        diagnostic_sink: Callable[[STTNormalizationDiagnostic], object] | None = None,
        preserve_text: bool = False,
    ) -> None:
        self.identity = identity
        self._diagnostic_sink = diagnostic_sink
        self._preserve_text = preserve_text
        self._recognition_origins: tuple[RecognitionTextOrigin, ...] = ()
        self._stable_text = ""
        self._stable_raw_text = ""
        self._stable_raw_runs: tuple[FinalLanguageRun, ...] = ()
        self._stable_runs: tuple[FinalLanguageRun, ...] = ()
        self._stable_raw_speaker_runs: tuple[FinalSpeakerRun, ...] = ()
        self._stable_speaker_runs: tuple[FinalSpeakerRun, ...] = ()
        self._stable_size: int | None = 0
        self._provisional_text = ""
        self._provisional_runs: tuple[FinalLanguageRun, ...] = ()
        self._provisional_speaker_runs: tuple[FinalSpeakerRun, ...] = ()
        self._last_sequence = -1
        self._native_event_ids: set[str] = set()
        self._provenance: list[STTNativeProvenance] = []
        self._contributions: list[STTTextContribution] = []
        self._terminal: STTProviderTurnTerminal | None = None

    @property
    def stable_text(self) -> str:
        return self._stable_text

    @property
    def provisional_text(self) -> str:
        return self._provisional_text

    @property
    def terminal(self) -> STTProviderTurnTerminal | None:
        return self._terminal

    def apply_update(self, update: STTProviderTurnUpdate) -> STTProviderTurnUpdate | None:
        self._require_identity(update.identity)
        if self._terminal is not None:
            return None
        native_event_id = update.provenance.native_event_id
        if native_event_id is not None and native_event_id in self._native_event_ids:
            return None
        if update.sequence <= self._last_sequence:
            raise STTNormalizationError("provider_update_sequence_disorder")
        self._last_sequence = update.sequence
        if native_event_id is not None:
            self._native_event_ids.add(native_event_id)
        self._remember_provenance(update.provenance)
        if update.recognition_origins:
            self._recognition_origins = update.recognition_origins
        contribution: STTTextContribution | None = None
        if update.stability == "stable":
            previous_length = len(self._stable_text)
            raw_text, raw_runs, raw_speaker_runs = self._assemble(
                self._stable_raw_text,
                self._stable_raw_runs,
                self._stable_raw_speaker_runs,
                update,
            )
            extended = self._extend_stable(update, raw_text, raw_runs, raw_speaker_runs)
            if extended is None:
                text, runs = self._normalize_text_and_runs(raw_text, raw_runs)
                speaker_runs = self._normalize_speaker_runs(raw_text, raw_speaker_runs)
                if (
                    update.assembly == "replace"
                    and self._stable_text
                    and not text.startswith(self._stable_text)
                ):
                    raise STTNormalizationError("provider_stable_prefix_inconsistent")
                stable_size = _stable_bytes(
                    text, runs, speaker_runs, raw_text, raw_runs, raw_speaker_runs
                )
            else:
                text, runs, speaker_runs, stable_size = extended
            self._ensure_bounded(stable_size=stable_size)
            self._stable_raw_text = raw_text
            self._stable_raw_runs = raw_runs
            self._stable_raw_speaker_runs = raw_speaker_runs
            self._stable_text = text
            self._stable_runs = runs
            self._stable_speaker_runs = speaker_runs
            self._stable_size = stable_size
            if len(text) > previous_length:
                contribution = STTTextContribution(
                    contribution_id=f"{self.identity.provider_turn_id}:{update.sequence}",
                    text_start=previous_length,
                    text_end=len(text),
                )
                self._contributions.append(contribution)
        else:
            (
                self._provisional_text,
                self._provisional_runs,
                self._provisional_speaker_runs,
            ) = self._assemble(
                self._provisional_text,
                self._provisional_runs,
                self._provisional_speaker_runs,
                update,
            )
            text = self._provisional_text
            runs = self._provisional_runs
            speaker_runs = self._provisional_speaker_runs
        if update.stability != "stable":
            self._ensure_bounded()
        return STTProviderTurnUpdate(
            identity=update.identity,
            sequence=update.sequence,
            stability=update.stability,
            assembly="replace",
            text=text,
            final_language_runs=runs,
            final_speaker_runs=speaker_runs,
            provenance=update.provenance,
            contribution=contribution,
            recognition_origins=() if update.non_retracting_empty else self._recognition_origins,
            observed_at=update.observed_at,
            first_nonempty_at=update.first_nonempty_at,
            non_retracting_empty=update.non_retracting_empty,
        )

    def apply_terminal(self, terminal: STTProviderTurnTerminal) -> STTProviderTurnTerminal:
        self._require_identity(terminal.identity)
        if self._terminal is not None:
            return self._terminal
        for item in terminal.provenance:
            if item.native_event_id is not None:
                self._native_event_ids.add(item.native_event_id)
            self._remember_provenance(item)
        if terminal.recognition_origins:
            self._recognition_origins = terminal.recognition_origins
        raw_text = terminal.text if terminal.text else self._stable_text
        runs = terminal.final_language_runs if terminal.text else self._stable_runs
        speaker_runs = terminal.final_speaker_runs if terminal.text else self._stable_speaker_runs
        if terminal.text and not speaker_runs and terminal.text == self._stable_text:
            speaker_runs = self._stable_speaker_runs
        normalized_speaker_runs = self._normalize_speaker_runs(raw_text, speaker_runs)
        text, runs = self._normalize_text_and_runs(raw_text, runs)
        speaker_runs = self._normalize_speaker_runs(text, normalized_speaker_runs)
        if text and self._stable_text and not text.startswith(self._stable_text):
            raise STTNormalizationError("provider_stable_prefix_inconsistent")
        outcome = terminal.outcome
        authority = terminal.text_authority
        failure_reason = terminal.failure_reason
        if outcome == "final" and not text:
            outcome = "empty"
            authority = "authoritative"
        elif outcome == "empty" and text:
            outcome = "final"
            authority = "authoritative"
        elif outcome == "failed" and text:
            outcome = "degraded"
            authority = "degraded"
        elif outcome == "degraded" and not text:
            outcome = "failed"
            authority = "none"
        elif outcome in ("suppressed", "expired", "cancelled"):
            text = ""
            runs = ()
            speaker_runs = ()
            self._recognition_origins = ()
            self._contributions.clear()
            authority = "none"
        elif outcome == "final":
            authority = "authoritative"
        elif outcome == "empty":
            authority = "authoritative"
        elif outcome == "degraded":
            authority = "degraded"
        elif outcome == "failed":
            authority = "none"
        self._provisional_text = ""
        self._provisional_runs = ()
        self._provisional_speaker_runs = ()
        self._stable_text = text
        self._stable_runs = runs
        self._stable_speaker_runs = speaker_runs
        self._stable_size = None
        self._ensure_bounded()
        self._terminal = STTProviderTurnTerminal(
            identity=terminal.identity,
            outcome=outcome,
            text=text,
            final_language_runs=runs,
            reading_detected_language=terminal.reading_detected_language,
            final_speaker_runs=speaker_runs,
            text_authority=authority,
            failure_reason=failure_reason,
            epoch_disposition=terminal.epoch_disposition,
            failure_retryable=terminal.failure_retryable,
            channel_availability=terminal.channel_availability,
            provenance=tuple(self._provenance),
            included_contributions=tuple(self._contributions),
            failure_diagnostics=terminal.failure_diagnostics,
            recognition_origins=self._recognition_origins,
            is_current=terminal.is_current,
            failure_resource_id=terminal.failure_resource_id,
            native_segment=terminal.native_segment if outcome == "final" else None,
            observed_at=terminal.observed_at,
            continued_segment_ids=(terminal.continued_segment_ids if outcome == "final" else ()),
            from_preview=terminal.from_preview,
        )
        return self._terminal

    def failure_terminal(
        self,
        *,
        reason: str,
        failure_retryable: bool = False,
        allow_provisional: bool = False,
    ) -> STTProviderTurnTerminal:
        if self._terminal is not None:
            return self._terminal
        text = self._stable_text
        runs = self._stable_runs
        speaker_runs = self._stable_speaker_runs
        if not text and allow_provisional:
            text = self._provisional_text
            runs = self._provisional_runs
            speaker_runs = self._provisional_speaker_runs
        outcome = "degraded" if text.strip() else "failed"
        return self.apply_terminal(
            STTProviderTurnTerminal(
                identity=self.identity,
                outcome=outcome,
                text=text,
                final_language_runs=runs,
                final_speaker_runs=speaker_runs,
                text_authority="degraded" if outcome == "degraded" else "none",
                failure_reason=reason,
                failure_retryable=failure_retryable,
                epoch_disposition="retire",
                provenance=tuple(self._provenance),
            )
        )

    def _extend_stable(
        self,
        update: STTProviderTurnUpdate,
        raw_text: str,
        raw_runs: tuple[FinalLanguageRun, ...],
        raw_speaker_runs: tuple[FinalSpeakerRun, ...],
    ) -> tuple[str, tuple[FinalLanguageRun, ...], tuple[FinalSpeakerRun, ...], int] | None:
        size = self._stable_size
        if (
            update.assembly != "append"
            or self._preserve_text
            or size is None
            or not self._stable_text
            or self._stable_raw_text[-1].isspace()
            or not update.text
            or update.text[-1].isspace()
            or bool(raw_runs) != bool(self._stable_raw_runs)
            or len(raw_runs) != len(self._stable_raw_runs) + bool(raw_runs)
            or bool(raw_speaker_runs) != bool(self._stable_raw_speaker_runs)
            or len(raw_speaker_runs) != len(self._stable_raw_speaker_runs) + bool(raw_speaker_runs)
            or len(raw_speaker_runs) > self.MAX_SPEAKER_RUNS
        ):
            return None

        text = (
            raw_text
            if self._stable_text is self._stable_raw_text
            else self._stable_text + update.text
        )
        runs = self._stable_runs
        speaker_runs = self._stable_speaker_runs
        size += (2 + bool(raw_runs) + 2 * bool(raw_speaker_runs)) * len(update.text.encode("utf-8"))
        if raw_runs:
            incoming = raw_runs[-1]
            language_bytes = len(incoming.language.encode("utf-8"))
            size += language_bytes
            if runs[-1].language == incoming.language:
                joined = text if len(runs) == 1 else runs[-1].text + incoming.text
                runs = runs[:-1] + (FinalLanguageRun(joined, incoming.language),)
            else:
                runs += (incoming,)
                size += language_bytes
        if raw_speaker_runs:
            incoming_speaker = raw_speaker_runs[-1]
            key_bytes = _speaker_key_bytes(incoming_speaker)
            size += key_bytes
            previous = speaker_runs[-1]
            if _same_speaker(previous, incoming_speaker):
                joined = text if len(speaker_runs) == 1 else previous.text + incoming_speaker.text
                speaker_runs = speaker_runs[:-1] + (
                    _merge_speaker_runs(previous, incoming_speaker, joined),
                )
            else:
                speaker_runs += (incoming_speaker,)
                size += key_bytes
        return text, runs, speaker_runs, size

    def _assemble(
        self,
        current_text: str,
        current_runs: tuple[FinalLanguageRun, ...],
        current_speaker_runs: tuple[FinalSpeakerRun, ...],
        update: STTProviderTurnUpdate,
    ) -> tuple[str, tuple[FinalLanguageRun, ...], tuple[FinalSpeakerRun, ...]]:
        incoming_runs = update.final_language_runs if update.text else ()
        if incoming_runs:
            if "".join(item.text for item in incoming_runs) != update.text:
                incoming_runs = self._fallback_language_run(
                    update.text, "language_run_conservation_fallback"
                )
            elif any(item.language and not item.language.strip() for item in incoming_runs):
                incoming_runs = self._fallback_language_run(
                    update.text, "invalid_language_run_fallback"
                )
        if update.assembly == "replace":
            text = update.text
            runs = incoming_runs
            speaker_runs = update.final_speaker_runs
        else:
            text = current_text + update.text
            if current_runs or incoming_runs:
                prefix_runs = current_runs or (
                    (FinalLanguageRun(current_text, ""),) if current_text else ()
                )
                suffix_runs = incoming_runs or (
                    (FinalLanguageRun(update.text, ""),) if update.text else ()
                )
                runs = prefix_runs + suffix_runs
            else:
                runs = ()
            speaker_runs = current_speaker_runs + update.final_speaker_runs
        if not text:
            return "", (), ()
        if len(runs) > self.MAX_LANGUAGE_RUNS:
            runs = self._fallback_language_run(text, "language_run_limit_fallback")
        if speaker_runs and "".join(item.text for item in update.final_speaker_runs) != (
            update.text if update.assembly != "replace" and current_speaker_runs else text
        ):
            self._diagnose("speaker_run_conservation_fallback")
            speaker_runs = (FinalSpeakerRun(text, None, "", attribution_state="malformed"),)
        return text, runs, speaker_runs

    def _normalize_text_and_runs(
        self,
        text: str,
        runs: tuple[FinalLanguageRun, ...],
    ) -> tuple[str, tuple[FinalLanguageRun, ...]]:
        normalized = text if self._preserve_text else text.strip()
        if not normalized:
            return "", ()
        if not runs:
            return normalized, ()
        if "".join(item.text for item in runs) != text:
            return normalized, self._fallback_language_run(
                normalized, "language_run_conservation_fallback"
            )
        trimmed = list(runs)
        left = 0 if self._preserve_text else len(text) - len(text.lstrip())
        right = 0 if self._preserve_text else len(text) - len(text.rstrip())
        while left and trimmed:
            item = trimmed[0]
            amount = min(left, len(item.text))
            item = FinalLanguageRun(item.text[amount:], item.language)
            left -= amount
            if item.text:
                trimmed[0] = item
            else:
                trimmed.pop(0)
        while right and trimmed:
            item = trimmed[-1]
            amount = min(right, len(item.text))
            item = FinalLanguageRun(item.text[: len(item.text) - amount], item.language)
            right -= amount
            if item.text:
                trimmed[-1] = item
            else:
                trimmed.pop()
        if any(item.language and not item.language.strip() for item in trimmed):
            return normalized, self._fallback_language_run(
                normalized, "invalid_language_run_fallback"
            )
        merged: list[FinalLanguageRun] = []
        for item in trimmed:
            if not item.text:
                continue
            if merged and merged[-1].language == item.language:
                previous = merged[-1]
                merged[-1] = FinalLanguageRun(previous.text + item.text, item.language)
            else:
                merged.append(item)
        if (
            len(merged) > self.MAX_LANGUAGE_RUNS
            or "".join(item.text for item in merged) != normalized
        ):
            return normalized, self._fallback_language_run(
                normalized, "language_run_limit_fallback"
            )
        return normalized, tuple(merged)

    def _normalize_speaker_runs(
        self,
        text: str,
        runs: tuple[FinalSpeakerRun, ...],
    ) -> tuple[FinalSpeakerRun, ...]:
        if not runs:
            return ()
        if "".join(item.text for item in runs) != text:
            self._diagnose("speaker_run_conservation_fallback")
            return (FinalSpeakerRun(text.strip(), None, "", attribution_state="malformed"),)
        if self._preserve_text:
            return runs
        if len(runs) > self.MAX_SPEAKER_RUNS:
            self._diagnose("speaker_run_limit_fallback")
            return (FinalSpeakerRun(text.strip(), None, "", attribution_state="malformed"),)
        left = len(text) - len(text.lstrip())
        right = len(text) - len(text.rstrip())
        trimmed = list(runs)
        while left and trimmed:
            item = trimmed[0]
            amount = min(left, len(item.text))
            item = replace(item, text=item.text[amount:])
            left -= amount
            if item.text:
                trimmed[0] = item
            else:
                trimmed.pop(0)
        while right and trimmed:
            item = trimmed[-1]
            amount = min(right, len(item.text))
            item = replace(item, text=item.text[: len(item.text) - amount])
            right -= amount
            if item.text:
                trimmed[-1] = item
            else:
                trimmed.pop()
        merged: list[FinalSpeakerRun] = []
        for item in trimmed:
            if not item.text:
                continue
            if merged and _same_speaker(merged[-1], item):
                previous = merged[-1]
                merged[-1] = _merge_speaker_runs(previous, item, previous.text + item.text)
            else:
                merged.append(item)
        normalized = text.strip()
        if "".join(item.text for item in merged) != normalized:
            self._diagnose("invalid_speaker_run_fallback")
            return (FinalSpeakerRun(normalized, None, "", attribution_state="malformed"),)
        return tuple(merged)

    def _fallback_language_run(self, text: str, reason: str) -> tuple[FinalLanguageRun, ...]:
        self._diagnose(reason)
        return (FinalLanguageRun(text=text, language=""),)

    def _ensure_bounded(self, *, stable_size: int | None = None) -> None:
        if stable_size is None:
            stable_size = self._stable_size
        if stable_size is None:
            stable_size = _stable_bytes(
                self._stable_text,
                self._stable_runs,
                self._stable_speaker_runs,
                self._stable_raw_text,
                self._stable_raw_runs,
                self._stable_raw_speaker_runs,
            )
        size = stable_size + len(self._provisional_text.encode("utf-8"))
        for run in self._provisional_runs:
            size += len(run.language.encode("utf-8"))
        size += _speaker_runs_bytes(self._provisional_speaker_runs)
        for provenance in self._provenance:
            size += sum(
                len(value.encode("utf-8"))
                for value in (
                    provenance.native_event_id,
                    provenance.native_request_id,
                    provenance.native_item_id,
                    provenance.native_task_id,
                    provenance.barrier,
                )
                if value is not None
            )
            if provenance.transcription is not None:
                size += provenance.transcription.retained_bytes
        size += sum(
            128 + (origin.native.retained_bytes if origin.native is not None else 0)
            for origin in self._recognition_origins
        )
        if size > self.MAX_ASSEMBLY_BYTES:
            raise STTNormalizationError("provider_result_too_large")

    def _remember_provenance(self, provenance: STTNativeProvenance) -> None:
        if (
            provenance.native_event_id is None
            and provenance.native_request_id is None
            and provenance.native_item_id is None
            and provenance.native_task_id is None
            and provenance.barrier is None
            and provenance.from_finalize is None
        ):
            return
        if provenance not in self._provenance:
            self._provenance.append(provenance)

    def _require_identity(self, identity: STTProviderTurnIdentity) -> None:
        if identity != self.identity:
            raise STTNormalizationError("provider_turn_identity_mismatch")

    def _diagnose(self, reason: str) -> None:
        if self._diagnostic_sink is not None:
            self._diagnostic_sink(STTNormalizationDiagnostic(identity=self.identity, reason=reason))


def _speaker_key_bytes(run: FinalSpeakerRun) -> int:
    return len(run.session_scope.encode("utf-8")) + (
        len(run.speaker_id.encode("utf-8")) if run.speaker_id is not None else 0
    )


def _speaker_runs_bytes(runs: tuple[FinalSpeakerRun, ...]) -> int:
    return sum(len(run.text.encode("utf-8")) + _speaker_key_bytes(run) for run in runs)


def _stable_bytes(
    text: str,
    runs: tuple[FinalLanguageRun, ...],
    speaker_runs: tuple[FinalSpeakerRun, ...],
    raw_text: str,
    raw_runs: tuple[FinalLanguageRun, ...],
    raw_speaker_runs: tuple[FinalSpeakerRun, ...],
) -> int:
    return (
        len(text.encode("utf-8"))
        + len(raw_text.encode("utf-8"))
        + sum(len(run.language.encode("utf-8")) for run in runs)
        + sum(len(run.text.encode("utf-8")) + len(run.language.encode("utf-8")) for run in raw_runs)
        + _speaker_runs_bytes(speaker_runs)
        + _speaker_runs_bytes(raw_speaker_runs)
    )


def _same_speaker(left: FinalSpeakerRun, right: FinalSpeakerRun) -> bool:
    return (
        left.speaker_id == right.speaker_id
        and left.session_scope == right.session_scope
        and left.source == right.source
        and left.attribution_state == right.attribution_state
    )


def _merge_speaker_runs(
    previous: FinalSpeakerRun, current: FinalSpeakerRun, text: str
) -> FinalSpeakerRun:
    return FinalSpeakerRun(
        text,
        current.speaker_id,
        current.session_scope,
        source_start_ms=previous.source_start_ms,
        source_end_ms=current.source_end_ms,
        overlaps_previous=previous.overlaps_previous or current.overlaps_previous,
        source=previous.source,
        attribution_state=previous.attribution_state,
    )


__all__ = [
    "STTNormalizationDiagnostic",
    "STTNormalizationError",
    "STTScopedTurnNormalizer",
]
