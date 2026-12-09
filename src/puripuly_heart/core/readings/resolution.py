from __future__ import annotations

from collections.abc import Iterator

import regex

from puripuly_heart.domain.readings import ReadingContext

HAN = regex.compile(r"\p{sc=Han}")
HANGUL = regex.compile("[가-힣]+")
_KANA = regex.compile(r"[\p{sc=Hiragana}\p{sc=Katakana}]")
_SCRIPT_RUN = regex.compile(r"[가-힣]+|[\p{sc=Han}\p{sc=Hiragana}\p{sc=Katakana}ー]+")
_ALIASES = {"jpn": "ja", "kor": "ko", "zho": "zh", "chi": "zh", "cmn": "zh"}
_UNSPECIFIED = {"auto", "mul", "und", "unknown", "multilingual"}
MAX_INPUT_SIZE = 8192

type LanguageRuns = tuple[tuple[int, int, str], ...]


def _language(value: str) -> str:
    primary, _, rest = value.strip().lower().replace("_", "-").partition("-")
    if primary in _UNSPECIFIED:
        return ""
    if primary == "zh" and rest.partition("-")[0] in {"yue", "nan", "wuu", "hak", "gan", "hsn"}:
        return rest
    return _ALIASES.get(primary, primary)


def _evidence(text: str, context: ReadingContext) -> Iterator[tuple[int, int, str]]:
    if context.target_language:
        yield 0, len(text), _language(context.target_language)
        return
    fallback = _language(context.detected_language)
    if not fallback and context.source_mode == "explicit":
        fallback = _language(context.source_language)
    runs = context.language_runs
    if runs and len(runs) <= MAX_INPUT_SIZE and sum(len(r.text) for r in runs) == len(text):
        offset = 0
        for run in runs:
            if not text.startswith(run.text, offset):
                break
            offset += len(run.text)
        else:
            start = offset = 0
            language = None
            for run in runs:
                if not run.text:
                    continue
                current = _language(run.language) or fallback
                if language is not None and current != language:
                    yield start, offset, language
                    start = offset
                language = current
                offset += len(run.text)
            if language is not None:
                yield start, offset, language
            return
    yield 0, len(text), fallback


def resolve(text: str, context: ReadingContext, enabled: frozenset[str]) -> LanguageRuns:
    result = []
    for start, end, language in _evidence(text, context):
        if language:
            if language in enabled:
                pattern = HANGUL if language == "ko" else HAN
                if pattern.search(text, start, end):
                    result.append((start, end, language))
        else:
            for token in _SCRIPT_RUN.finditer(text, start, end):
                left, right = token.span()
                if "가" <= text[left] <= "힣":
                    if "ko" in enabled:
                        result.append((left, right, "ko"))
                elif (
                    "ja" in enabled
                    and _KANA.search(text, left, right)
                    and HAN.search(text, left, right)
                ):
                    result.append((left, right, "ja"))
    return tuple(result)
