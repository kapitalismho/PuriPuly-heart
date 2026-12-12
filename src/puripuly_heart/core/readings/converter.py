from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

from .annotation import ReadingAnnotation, ReadingScheme, ReadingSpan, grapheme_ends, valid_reading
from .resolution import HAN, HANGUL, LanguageRuns

_KANA_TO_HIRAGANA = str.maketrans(
    {code: code - 0x60 for code in (*range(0x30A1, 0x30F7), 0x30FD, 0x30FE)}
)


def _mandarin(text: str) -> Iterator[tuple[int, int, str]]:
    from pypinyin import Style, lazy_pinyin

    syllables = lazy_pinyin(text, style=Style.TONE, errors=list, v_to_u=True)
    if len(syllables) != len(text):
        return
    for match in HAN.finditer(text):
        index = match.start()
        yield index, index + 1, syllables[index]


def _korean(text: str) -> Iterator[tuple[int, int, str]]:
    from ko_pron import romanise

    for match in HANGUL.finditer(text):
        yield *match.span(), romanise(match.group(), "rr")


class ReadingConverter:
    def __init__(self, dictionary_path: Path | None):
        self._dictionary = dictionary_path
        self._tagger = None

    def release_dictionary(self) -> None:
        self._tagger = None

    def _japanese(self, text: str) -> Iterator[tuple[int, int, str]]:
        directory = self._dictionary
        if directory is None:
            raise FileNotFoundError("Japanese dictionary not installed")
        from MeCab import MECAB_NOR_NODE, _MeCab

        if self._tagger is None:
            args = [
                b"",
                b"-C",
                b"-r",
                str(directory / "mecabrc").encode(),
                b"-d",
                str(directory).encode(),
            ]
            self._tagger = _MeCab.Tagger(args)
        node = self._tagger.parseToNode(text)
        offset = 0
        while node is not None:
            word, node = node, node.next
            base = word.surface
            if not base:
                continue
            start = text.find(base, offset)
            if start < offset or (start > offset and not text[offset:start].isspace()):
                raise ValueError("Japanese token does not match source range")
            offset = start + len(base)
            if not HAN.search(base) or word.stat != MECAB_NOR_NODE:
                continue
            fields = next(csv.reader([word.feature]))
            if len(fields) <= 17:
                continue
            reading = fields[17].translate(_KANA_TO_HIRAGANA)
            if base == "日本" and node is not None and node.surface in {"語", "人"}:
                if text.startswith(node.surface, offset):
                    reading = "にほん"
            left, right = 0, len(base)
            while left < right and reading and base[left] == reading[0]:
                left += 1
                reading = reading[1:]
            while left < right and reading and base[right - 1] == reading[-1]:
                right -= 1
                reading = reading[:-1]
            if reading and left < right:
                yield start + left, start + right, reading

    def convert(self, text: str, runs: LanguageRuns) -> tuple[ReadingAnnotation, bool]:
        boundaries = grapheme_ends(text)
        spans = []
        offset = 0
        cacheable = True
        for start, end, language in runs:
            section = text[start:end]
            scheme: ReadingScheme
            if language == "ja":
                tokens, scheme = self._japanese(section), "furigana"
            elif language == "zh":
                tokens, scheme = _mandarin(section), "pinyin"
            else:
                tokens, scheme = _korean(section), "rr"
            try:
                for left, right, reading in tokens:
                    left += start
                    right += start
                    if (
                        left not in boundaries
                        or right not in boundaries
                        or not valid_reading(language, scheme, reading)
                    ):
                        continue
                    if offset < left:
                        spans.append(ReadingSpan(offset, left, text[offset:left]))
                    spans.append(
                        ReadingSpan(left, right, text[left:right], reading, language, scheme)
                    )
                    offset = right
            except Exception:
                cacheable = False
        if offset < len(text):
            spans.append(ReadingSpan(offset, len(text), text[offset:]))
        return ReadingAnnotation(text, tuple(spans)), cacheable
