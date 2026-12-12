from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .models import FinalLanguageRun


@dataclass(frozen=True, slots=True)
class ReadingContext:
    source_mode: Literal["explicit", "auto", "multilingual"] = "auto"
    source_language: str = ""
    detected_language: str = ""
    language_runs: tuple[FinalLanguageRun, ...] = ()
    target_language: str = ""

    @classmethod
    def selection(cls, mode: str, language: str, expected: tuple[str, ...] = ()) -> ReadingContext:
        if mode == "manual":
            return cls(source_mode="explicit", source_language=language)
        return cls(source_mode="multilingual" if len(expected) > 1 else "auto")

    def sliced(self, text: str, start: int, end: int) -> ReadingContext:
        if not self.language_runs or (start == 0 and end == len(text)):
            return self
        runs = []
        offset = 0
        for run in self.language_runs:
            stop = offset + len(run.text)
            if offset < end and start < stop:
                runs.append(
                    replace(run, text=run.text[max(start - offset, 0) : min(stop, end) - offset])
                )
            offset = stop
        return replace(self, language_runs=tuple(runs))


def merge_reading_contexts(parts: tuple[tuple[str, ReadingContext], ...]) -> ReadingContext:
    from .models import FinalLanguageRun

    if not parts:
        return ReadingContext()
    first = parts[0][1]
    if len(parts) == 1:
        return first
    base = replace(first, detected_language="", language_runs=())
    if any(
        (c.source_mode, c.source_language) != (base.source_mode, base.source_language)
        for text, c in parts
        if text.strip()
    ):
        base = ReadingContext()
    if not any(c.detected_language or c.language_runs for _, c in parts):
        return base
    detected = next((c.detected_language for text, c in parts if text.strip()), "")
    if detected and all(c.detected_language == detected for text, c in parts if text.strip()):
        base = replace(base, detected_language=detected)
    runs = tuple(
        run
        for text, context in parts
        for run in (context.language_runs or (FinalLanguageRun(text, context.detected_language),))
        if run.text
    )
    return replace(base, language_runs=runs)
