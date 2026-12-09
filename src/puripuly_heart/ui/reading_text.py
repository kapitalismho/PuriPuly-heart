from __future__ import annotations

from math import ceil

from puri_scroll import PuriReadingText

from puripuly_heart.core.readings import ReadingAnnotation


def reading_band_height(reading_size: float) -> int:
    return ceil(reading_size * 1.24) + 2


def apply_readings(
    control: PuriReadingText,
    annotation: ReadingAnnotation | None,
    *,
    eligible: bool,
    reading_size: float,
    offset: int = 0,
) -> bool:
    parts = ((offset, annotation),) if annotation is not None else ()
    return apply_reading_parts(control, parts, eligible=eligible, reading_size=reading_size)


def apply_reading_parts(
    control: PuriReadingText,
    parts: tuple[tuple[int, ReadingAnnotation], ...],
    *,
    eligible: bool,
    reading_size: float,
) -> bool:
    text = control.value or ""
    key = (text, parts) if parts else None
    changed = False
    if key != getattr(control, "_reading_key", None):
        runs: list[tuple[str, str | None]] = []
        start = 0
        for offset, annotation in parts:
            if offset < start or not text.startswith(annotation.text, offset):
                continue
            for span in annotation.spans:
                if span.reading is None:
                    continue
                left = offset + span.start
                if left != start:
                    runs.append((text[start:left], None))
                runs.append((span.text, span.reading))
                start = offset + span.end
        if runs and start < len(text):
            runs.append((text[start:], None))
        control.reading_runs = runs
        control._reading_key = key
        changed = True
    reserve = eligible or bool(control.reading_runs)
    if control.reserve_readings != reserve or (reserve and control.reading_size != reading_size):
        control.reserve_readings = reserve
        control.reading_size = reading_size
        control.reading_band = reading_band_height(reading_size)
        changed = True
    return changed
