from __future__ import annotations

import asyncio
import shutil
import threading
from pathlib import Path

import pytest

from puripuly_heart.core.readings import ReadingAnnotation, ReadingService, ReadingSpan
from puripuly_heart.core.readings.converter import ReadingConverter
from puripuly_heart.core.readings.resolution import resolve
from puripuly_heart.domain.models import FinalLanguageRun
from puripuly_heart.domain.readings import ReadingContext
from tests.helpers.reading_dictionary import compile_reading_dictionary

ALL = frozenset({"ja", "zh", "ko"})


@pytest.fixture(scope="module")
def dictionary(tmp_path_factory) -> Path:
    return compile_reading_dictionary(tmp_path_factory.mktemp("辞書 fixture"))


def annotate(text, context, dictionary=None):
    annotation, cacheable = ReadingConverter(dictionary).convert(text, resolve(text, context, ALL))
    assert cacheable
    assert "".join(s.text for s in annotation.spans) == text
    assert all(s.text == text[s.start : s.end] for s in annotation.spans)
    assert ReadingAnnotation.from_payload(text, annotation.to_payload()) == annotation
    return annotation


def readings(annotation):
    return [(s.text, s.reading) for s in annotation.spans if s.reading is not None]


def test_explicit_managed_japanese_dictionary_and_okurigana(dictionary, monkeypatch):
    import MeCab

    monkeypatch.setattr(MeCab, "try_import_unidic", lambda: pytest.fail("autodiscovery"))
    text = " 今日は 日本語で 食べる　VRChat! 👩🏽‍🚀 e\u0301\n"
    a = annotate(text, ReadingContext(source_mode="explicit", source_language="ja-JP"), dictionary)
    assert readings(a) == [("今日", "きょう"), ("日本", "にほん"), ("語", "ご"), ("食", "た")]
    assert a.fragment(1, 2) == ReadingAnnotation.plain("今")
    assert readings(a.fragment(1, 3)) == [("今日", "きょう")]
    with pytest.raises(ValueError):
        a.fragment(0, text.index("🚀"))


async def test_retired_japanese_dictionary_can_be_replaced_and_reopened(dictionary, tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "replacement"
    shutil.copytree(dictionary, first)
    service = ReadingService()
    ctx = ReadingContext(target_language="ja")
    for path in (first, second):
        service.configure(enabled=frozenset({"ja"}), dictionary_path=path)
        done = asyncio.get_running_loop().create_future()
        service.subscribe("今日", ctx, done.set_result)
        assert readings(await asyncio.wait_for(done, 2)) == [("今日", "きょう")]
        if path == first:
            service.configure(enabled=frozenset())
            first.rename(second)
        else:
            await service.aclose()
            shutil.rmtree(second)


@pytest.mark.parametrize("running_language", ["ja", "ko"])
async def test_dictionary_swap_fences_mapped_reader_and_reopens_same_path(
    dictionary, tmp_path, monkeypatch, running_language
):
    service = ReadingService()
    path = tmp_path / "installed"
    shutil.copytree(dictionary, path)
    replacement = compile_reading_dictionary(tmp_path / "staged", today_kana="コンニチ")
    loop = asyncio.get_running_loop()
    ja = ReadingContext(target_language="ja")
    ko = ReadingContext(target_language="ko")
    languages = frozenset({"ja", "ko"})
    started = asyncio.Event()
    release = threading.Event()
    fence = None
    try:
        service.configure(enabled=languages, dictionary_path=path)
        first = loop.create_future()
        service.subscribe("今日", ja, first.set_result)
        assert readings(await asyncio.wait_for(first, 3)) == [("今日", "きょう")]
        before = service.signature("今日", ja)
        convert = ReadingConverter.convert

        def hold(converter, text, runs):
            result = convert(converter, text, runs)
            loop.call_soon_threadsafe(started.set)
            assert release.wait(3)
            return result

        monkeypatch.setattr(ReadingConverter, "convert", hold)
        active = loop.create_future()
        text, ctx = ("今日は", ja) if running_language == "ja" else ("같이", ko)
        service.subscribe(text, ctx, active.set_result)
        await asyncio.wait_for(started.wait(), 3)
        service.configure(enabled=languages, dictionary_path=None)
        assert service.eligible("今日", ja) and service.lookup("今日", ja) is None
        fence = asyncio.create_task(service.drain_retired_dictionary())
        await asyncio.sleep(0)
        assert not fence.done()
        release.set()
        await asyncio.wait_for(fence, 3)
        if running_language == "ja":
            assert not active.done()
        else:
            assert readings(active.result()) == [("같이", "gachi")]
        path.rename(tmp_path / "backup")
        replacement.rename(path)
        service.configure(enabled=languages, dictionary_path=path)
        assert service.signature("今日", ja) != before
        after = loop.create_future()
        service.subscribe("今日", ja, after.set_result)
        assert readings(await asyncio.wait_for(after, 3)) == [("今日", "こんにち")]
    finally:
        release.set()
        if fence is not None:
            await fence
        await service.aclose()


def test_chinese_phrase_context_and_tone_diacritics():
    text = "重庆 银行　音乐 VRChat 👩🏽‍🚀 西安 绿女略"
    a = annotate(text, ReadingContext(target_language="zh-Hant"))
    assert readings(a) == list(
        zip(
            "重庆银行音乐西安绿女略",
            "chóng qìng yín háng yīn yuè xī ān lǜ nǚ lüè".split(),
            strict=True,
        )
    )
    assert readings(a.fragment(4, 5)) == [("行", "háng")]


def test_korean_context_and_protected_spans():
    text = "안녕 VRChat! 😊 ㅋㅋ 가 Hangul's 같이 먹는 신라 합니다 한국어"
    a = annotate(
        text,
        ReadingContext(detected_language="ko_KR", source_mode="explicit", source_language="ja"),
    )
    assert readings(a) == [
        ("안녕", "annyeong"),
        ("같이", "gachi"),
        ("먹는", "meongneun"),
        ("신라", "silla"),
        ("합니다", "hamnida"),
        ("한국어", "han-gugeo"),
    ]


def test_auto_and_mixed_runs_keep_ambiguous_han_plain(dictionary):
    text = "東京 | 食べる ㅋㅋ 같이 重庆"
    for mode in ("auto", "multilingual"):
        a = annotate(text, ReadingContext(source_mode=mode, source_language="zh"), dictionary)
        assert readings(a) == [("食", "た"), ("같이", "gachi")]
    runs = (
        FinalLanguageRun("東京 | ", "en"),
        FinalLanguageRun("食べる ㅋㅋ ", "ja"),
        FinalLanguageRun("같이 ", "ko"),
        FinalLanguageRun("重", "zh_CN"),
        FinalLanguageRun("庆", "zh"),
    )
    context = ReadingContext(language_runs=runs)
    a = annotate(text, context, dictionary)
    assert readings(a) == [("食", "た"), ("같이", "gachi"), ("重", "chóng"), ("庆", "qìng")]
    assert not readings(annotate("東京", context, dictionary))
    assert not readings(
        annotate(
            "京都",
            ReadingContext(source_mode="explicit", source_language="ja", detected_language="en"),
            dictionary,
        )
    )
    assert readings(
        annotate("重庆", ReadingContext(target_language="zh", detected_language="ja"))
    ) == [("重", "chóng"), ("庆", "qìng")]


def test_empty_language_runs_do_not_discard_usable_evidence():
    context = ReadingContext(
        language_runs=(FinalLanguageRun("", "ja"), FinalLanguageRun("绿", "zh"))
    )
    assert readings(annotate("绿", context)) == [("绿", "lǜ")]


def test_never_split_ideographic_variants_hangul_or_emoji_clusters():
    text = "绿\U000e0100👩🏽‍🚀女"
    a = annotate(text, ReadingContext(target_language="zh"))
    assert readings(a) == [("女", "nǚ")]
    assert not readings(annotate("한́", ReadingContext(target_language="ko")))
    with pytest.raises(ValueError):
        a.fragment(0, 1)


def test_wire_validates_multisyllable_pinyin_and_internal_separators():
    text = "西安 女绿"
    a = ReadingAnnotation(
        text,
        (
            ReadingSpan(0, 2, "西安", "xī'ān", "zh", "pinyin"),
            ReadingSpan(2, 3, " "),
            ReadingSpan(3, 5, "女绿", "nǚ lü\u0300", "zh", "pinyin"),
        ),
    )
    assert ReadingAnnotation.from_payload(text, a.to_payload()) == a


@pytest.mark.parametrize(
    "changes",
    [
        {"start": False},
        {"end": 2},
        {"text": "安"},
        {"reading": "foo💣"},
        {"scheme": "rr"},
        {"reading": " xī"},
        {"reading": "xi''an"},
        {"reading": "\u0304x"},
        {"reading": None},
        {"language": None},
        {"reading": ""},
    ],
)
def test_malformed_optional_payload_is_rejected(changes):
    span = {
        "start": 0,
        "end": 1,
        "text": "西",
        "language": "zh",
        "scheme": "pinyin",
        "reading": "xī",
        **changes,
    }
    with pytest.raises(ValueError):
        ReadingAnnotation.from_payload("西", [span])
