from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

import regex

type ReadingScheme = Literal["furigana", "rr", "pinyin"]

_GRAPHEME = regex.compile(r"\X")
_HIRAGANA = re.compile(r"[ぁ-ゖゝゞー]+")
_RR = re.compile(r"[a-zA-Z]+(?:[ '\-’][a-zA-Z]+)*")
_PINYIN_LETTER = r"[A-Za-z][\u0300\u0301\u0302\u0304\u0308\u030c]*"
_PINYIN = re.compile(rf"(?:{_PINYIN_LETTER})+(?:[ '\-’](?:{_PINYIN_LETTER})+)*")


def grapheme_ends(text: str) -> set[int]:
    return {0, *(match.end() for match in _GRAPHEME.finditer(text))}


def valid_reading(language: str | None, scheme: str | None, reading: str) -> bool:
    match (language, scheme):
        case ("ja", "furigana"):
            return _HIRAGANA.fullmatch(reading) is not None
        case ("ko", "rr"):
            return _RR.fullmatch(reading) is not None
        case ("zh", "pinyin"):
            return _PINYIN.fullmatch(unicodedata.normalize("NFD", reading)) is not None
    return False


@dataclass(frozen=True, slots=True)
class ReadingSpan:
    start: int
    end: int
    text: str
    reading: str | None = None
    language: str | None = None
    scheme: ReadingScheme | None = None

    def __post_init__(self) -> None:
        if (
            type(self.start) is not int
            or type(self.end) is not int
            or not isinstance(self.text, str)
            or not self.text
            or self.start < 0
            or self.end - self.start != len(self.text)
        ):
            raise ValueError("Invalid reading span source range")
        if self.reading is None:
            if self.language is not None or self.scheme is not None:
                raise ValueError("Plain span cannot specify a reading scheme")
        elif not isinstance(self.reading, str) or not valid_reading(
            self.language, self.scheme, self.reading
        ):
            raise ValueError("Invalid reading for language and scheme")


@dataclass(frozen=True, slots=True)
class ReadingAnnotation:
    text: str
    spans: tuple[ReadingSpan, ...]

    def __post_init__(self) -> None:
        boundaries = grapheme_ends(self.text) if len(self.spans) > 1 else {len(self.text)}
        offset = 0
        for span in self.spans:
            if (
                span.start != offset
                or span.end not in boundaries
                or not self.text.startswith(span.text, offset)
            ):
                raise ValueError("Reading spans must preserve source graphemes and text")
            offset = span.end
        if offset != len(self.text):
            raise ValueError("Reading spans must cover the complete source")

    @classmethod
    def plain(cls, text: str) -> ReadingAnnotation:
        return cls(text, (ReadingSpan(0, len(text), text),) if text else ())

    def fragment(self, start: int, end: int) -> ReadingAnnotation:
        if start == 0 and end == len(self.text):
            return self
        boundaries = grapheme_ends(self.text)
        if start > end or start not in boundaries or end not in boundaries:
            raise ValueError("Fragment range must be on source grapheme boundaries")
        spans = []
        for span in self.spans:
            left, right = max(start, span.start), min(end, span.end)
            if left >= right:
                continue
            if left == span.start and right == span.end:
                spans.append(
                    ReadingSpan(
                        left - start,
                        right - start,
                        span.text,
                        span.reading,
                        span.language,
                        span.scheme,
                    )
                )
            else:
                spans.append(ReadingSpan(left - start, right - start, self.text[left:right]))
        return ReadingAnnotation(self.text[start:end], tuple(spans))

    def to_payload(self) -> list[dict[str, str | int]]:
        result = []
        for span in self.spans:
            item = {"start": span.start, "end": span.end, "text": span.text}
            if span.reading is not None:
                item.update(reading=span.reading, language=span.language, scheme=span.scheme)
            result.append(item)
        return result

    @classmethod
    def from_payload(cls, text: str, payload: object) -> ReadingAnnotation:
        if not isinstance(payload, list):
            raise ValueError("Reading annotation must be a span array")
        spans = []
        for item in payload:
            if not isinstance(item, dict):
                raise ValueError("Reading span must be an object")
            spans.append(
                ReadingSpan(
                    item.get("start"),
                    item.get("end"),
                    item.get("text"),
                    item.get("reading"),
                    item.get("language"),
                    item.get("scheme"),
                )
            )
        return cls(text, tuple(spans))
