from __future__ import annotations

from dataclasses import replace
from uuid import UUID

import pytest

from puripuly_heart.core.audio.ownership import AudioSegmentIdentity
from puripuly_heart.core.stt.backend import (
    STTContributionConsumptionLedger,
    STTNativeProvenance,
    STTProviderTurnIdentity,
    STTProviderTurnTerminal,
    STTProviderTurnUpdate,
    STTTextContribution,
)
from puripuly_heart.core.stt.scoped_normalizer import (
    STTNormalizationDiagnostic,
    STTNormalizationError,
    STTScopedTurnNormalizer,
)
from puripuly_heart.domain.models import FinalLanguageRun, FinalSpeakerRun

_IDENTITY = STTProviderTurnIdentity(AudioSegmentIdentity(1, 1, UUID(int=1), 1), "epoch", "turn")


def _append(
    sequence: int,
    speaker: FinalSpeakerRun,
    language: str | None = None,
) -> STTProviderTurnUpdate:
    return STTProviderTurnUpdate(
        _IDENTITY,
        sequence,
        "stable",
        "append",
        speaker.text,
        final_language_runs=() if language is None else (FinalLanguageRun(speaker.text, language),),
        final_speaker_runs=(speaker,),
    )


@pytest.mark.parametrize("second_speaker", ["A", "B"])
def test_appended_words_preserve_speaker_timing_whitespace_and_contribution_identity(
    second_speaker: str,
) -> None:
    normalizer = STTScopedTurnNormalizer(_IDENTITY)
    ledger = STTContributionConsumptionLedger()
    first = FinalSpeakerRun("\t世界", "A", "scope-a", 10, 20, False, "soniox", "identified")
    second = FinalSpeakerRun(
        " café", second_speaker, "scope-a", 18, 35, True, "soniox", "identified"
    )
    results = [
        normalizer.apply_update(_append(1, first, "ja")),
        normalizer.apply_update(
            replace(_append(2, second, "fr"), provenance=STTNativeProvenance(native_event_id="2"))
        ),
    ]
    left = replace(first, text="世界")
    assert results[0] is not None and results[0].final_speaker_runs == (left,)
    if second_speaker == "A":
        expected = (replace(left, text="世界 café", source_end_ms=35, overlaps_previous=True),)
    else:
        expected = (left, second)
    assert results[1] is not None and results[1].final_speaker_runs == expected
    assert results[1].final_language_runs == (
        FinalLanguageRun("世界", "ja"),
        FinalLanguageRun(" café", "fr"),
    )
    assert results[1].contribution == STTTextContribution("turn:2", 2, 7)
    assert ledger.consume(results[0]) + ledger.consume(results[1]) == "世界 café"
    assert ledger.consume(results[1]) == ""
    assert (
        normalizer.apply_update(
            replace(_append(99, second), provenance=STTNativeProvenance(native_event_id="2"))
        )
        is None
    )

    gap = replace(second, text="  ", source_start_ms=35, source_end_ms=46)
    spaced = normalizer.apply_update(_append(3, gap, "fr"))
    assert spaced is not None and spaced.text == "世界 café"
    assert spaced.contribution is None and spaced.final_speaker_runs == expected
    tail = replace(
        second, text=" 안녕", session_scope="scope-b", source_start_ms=46, source_end_ms=60
    )
    extended = normalizer.apply_update(_append(4, tail, "ko"))
    assert extended is not None
    assert extended.final_speaker_runs == (
        *expected[:-1],
        replace(expected[-1], text=expected[-1].text + "  ", source_end_ms=46),
        tail,
    )
    assert extended.final_language_runs == (
        FinalLanguageRun("世界", "ja"),
        FinalLanguageRun(" café  ", "fr"),
        FinalLanguageRun(" 안녕", "ko"),
    )
    assert ledger.consume(extended) == "   안녕"

    rewritten = replace(first, text=extended.text + " fin", session_scope="scope-c")
    replacement = normalizer.apply_update(replace(_append(5, rewritten, "ja"), assembly="replace"))
    assert replacement is not None and replacement.final_speaker_runs == (rewritten,)
    assert replacement.contribution == STTTextContribution(
        "turn:5", len(extended.text), len(rewritten.text)
    )
    end = replace(rewritten, text="!", source_start_ms=60, source_end_ms=63)
    appended = normalizer.apply_update(_append(6, end, "ja"))
    assert appended is not None
    assert appended.final_speaker_runs == (
        replace(rewritten, text=rewritten.text + "!", source_end_ms=63),
    )
    terminal = normalizer.apply_terminal(STTProviderTurnTerminal(_IDENTITY, "final"))
    assert (terminal.text, terminal.final_speaker_runs) == (
        appended.text,
        appended.final_speaker_runs,
    )
    assert ledger.consume(terminal) == " fin!"
    assert ledger.consume(terminal) == ""


def test_multibyte_append_measures_exact_raw_and_normalized_metadata_budget() -> None:
    normalizer = STTScopedTurnNormalizer(_IDENTITY)
    language = "日本"
    first = FinalSpeakerRun("\u3000" + "é" * 104_852, "話", "室ab", source="soniox")
    second = replace(first, text="x")
    limit = STTScopedTurnNormalizer.MAX_ASSEMBLY_BYTES
    text_bytes = len((first.text.lstrip() + second.text).encode("utf-8"))
    assert (5 * text_bytes + 3 * len("\u3000日本話室ab".encode("utf-8"))) == limit
    normalizer.apply_update(_append(1, first, language))
    exact = normalizer.apply_update(_append(2, second, language))
    assert exact is not None and exact.text == first.text.lstrip() + "x"
    with pytest.raises(STTNormalizationError, match="provider_result_too_large"):
        normalizer.apply_update(_append(3, second, language))
    terminal = normalizer.apply_terminal(STTProviderTurnTerminal(_IDENTITY, "final"))
    assert terminal.text == exact.text
    assert terminal.final_language_runs == (FinalLanguageRun(exact.text, language),)
    assert terminal.final_speaker_runs == (replace(first, text=exact.text),)


def test_replacement_then_different_keys_obeys_exact_byte_budget() -> None:
    normalizer = STTScopedTurnNormalizer(_IDENTITY)
    initial = FinalSpeakerRun("x", "A", "old", source="soniox", attribution_state="identified")
    replacement = replace(initial, text="x" + "é" * 104_852, speaker_id="話", session_scope="室")
    suffix = replace(initial, text="語", speaker_id="B", session_scope="部")
    full_text = replacement.text + suffix.text
    size = 5 * len(full_text.encode("utf-8")) + 2 * len("日本話室enB部".encode("utf-8"))
    assert size == STTScopedTurnNormalizer.MAX_ASSEMBLY_BYTES

    normalizer.apply_update(_append(1, initial, "fr"))
    rewritten = normalizer.apply_update(
        replace(_append(2, replacement, "日本"), assembly="replace")
    )
    assert rewritten is not None and rewritten.final_speaker_runs == (replacement,)

    oversized = replace(suffix, session_scope="部!")
    with pytest.raises(STTNormalizationError, match="provider_result_too_large"):
        normalizer.apply_update(_append(3, oversized, "en"))
    assert normalizer.stable_text == replacement.text

    exact = normalizer.apply_update(_append(4, suffix, "en"))
    assert exact is not None and exact.text == full_text
    assert exact.final_speaker_runs == (replacement, suffix)
    assert exact.final_language_runs == (
        FinalLanguageRun(replacement.text, "日本"),
        FinalLanguageRun(suffix.text, "en"),
    )
    terminal = normalizer.apply_terminal(STTProviderTurnTerminal(_IDENTITY, "final"))
    assert terminal.text == full_text
    assert terminal.final_language_runs == exact.final_language_runs
    assert terminal.final_speaker_runs == exact.final_speaker_runs


def test_speaker_run_limit_and_malformed_append_keep_text_without_false_attribution() -> None:
    diagnostics: list[STTNormalizationDiagnostic] = []
    normalizer = STTScopedTurnNormalizer(_IDENTITY, diagnostic_sink=diagnostics.append)
    speaker = FinalSpeakerRun(
        "語", "A", "scope", 0, 20, source="soniox", attribution_state="identified"
    )
    run_limit = STTScopedTurnNormalizer.MAX_SPEAKER_RUNS
    accepted = None
    for seq in range(1, run_limit + 1):
        accepted = normalizer.apply_update(_append(seq, speaker))
    assert accepted is not None and accepted.final_speaker_runs == (
        replace(speaker, text="語" * run_limit),
    )
    bounded = normalizer.apply_update(_append(run_limit + 1, speaker))
    assert bounded is not None and bounded.text == "語" * (run_limit + 1)
    assert bounded.final_speaker_runs == (
        FinalSpeakerRun(bounded.text, None, "", attribution_state="malformed"),
    )
    malformed = normalizer.apply_update(replace(_append(run_limit + 2, speaker), text="!"))
    assert malformed is not None and malformed.text == bounded.text + "!"
    assert malformed.final_speaker_runs == (
        replace(bounded.final_speaker_runs[0], text=malformed.text),
    )
    recovered = normalizer.apply_update(_append(run_limit + 3, speaker))
    assert recovered is not None and recovered.final_speaker_runs == (
        *malformed.final_speaker_runs,
        speaker,
    )
    assert [item.reason for item in diagnostics] == [
        "speaker_run_limit_fallback",
        "speaker_run_conservation_fallback",
    ]
