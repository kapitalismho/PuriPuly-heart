from __future__ import annotations

import asyncio
import subprocess
import sys
import threading

from puripuly_heart.core.readings import ReadingAnnotation, ReadingService
from puripuly_heart.core.readings.converter import ReadingConverter
from puripuly_heart.domain.models import FinalLanguageRun
from puripuly_heart.domain.readings import ReadingContext

KO = ReadingContext(target_language="ko")
ZH = ReadingContext(target_language="zh")


async def ready(service, text, context):
    done = asyncio.get_running_loop().create_future()
    assert service.subscribe(text, context, done.set_result) is not None
    return await asyncio.wait_for(done, 3)


def hold_conversion(monkeypatch):
    start = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    calls = []
    original = ReadingConverter.convert

    def convert(self, text, runs):
        calls.append(text)
        if len(calls) == 1:
            loop.call_soon_threadsafe(start.set)
            assert release.wait(3)
        return original(self, text, runs)

    monkeypatch.setattr(ReadingConverter, "convert", convert)
    return start, release, calls


async def test_compatible_cache_and_inflight_survive_unrelated_language_toggle(monkeypatch):
    service = ReadingService()
    service.configure(enabled=frozenset({"ko"}))
    contexts = tuple(
        ReadingContext(
            language_runs=(FinalLanguageRun("같이 ", "ko"), FinalLanguageRun("重庆", lang))
        )
        for lang in ("en", "zh")
    )
    text = "같이 重庆"
    old = service.signature(text, contexts[0])
    assert old == service.signature(text, contexts[1])
    cached = await ready(service, "한글", KO)
    called = asyncio.get_running_loop().create_future()
    start, release, calls = hold_conversion(monkeypatch)
    compatible = asyncio.get_running_loop().create_future()
    changed = []
    try:
        service.subscribe(text, contexts[0], compatible.set_result)
        service.subscribe(text, contexts[1], changed.append)
        await asyncio.wait_for(start.wait(), 2)
        service.subscribe("한글", KO, called.set_result)
        service.configure(enabled=frozenset({"ko", "zh"}))
        assert old == service.signature(text, contexts[0])
        assert old != service.signature(text, contexts[1])
        assert service.lookup("한글", KO) is cached
        assert await asyncio.wait_for(called, 2) is cached
        later = asyncio.get_running_loop().create_future()
        service.subscribe(text, contexts[0], later.set_result)
        release.set()
        a = await asyncio.wait_for(compatible, 2)
        assert a.spans[0].reading == "gachi"
        assert await asyncio.wait_for(later, 2) is a and calls == [text]
        assert not changed and service.lookup(text, contexts[1]) is None
        b = await ready(service, text, contexts[1])
        assert [span.reading for span in b.spans if span.reading] == ["gachi", "chóng", "qìng"]
        assert calls == [text, text]
    finally:
        release.set()
        await service.aclose()


def test_fragment_eligibility_checks_visible_script_but_resolves_full_context():
    service = ReadingService()
    service.configure(enabled=frozenset({"ja", "ko", "zh"}))
    assert not service.eligible("Latin 같이", KO, start=0, end=5)
    assert service.eligible("Latin 같이", KO, start=6)
    auto = ReadingContext()
    assert service.eligible("東京へ", auto, start=0, end=2)
    assert not service.eligible("東京へ", auto, start=2)
    assert not service.eligible("東京", auto, start=0, end=2)
    assert not service.eligible("重庆", ZH, start=2, end=3)


async def test_nonblocking_inflight_sharing_bounded_work_and_obsolete_queue(monkeypatch):
    service = ReadingService(max_requests=2, max_subscriptions=3)
    service.configure(enabled=frozenset({"ko"}))
    start, release, calls = hold_conversion(monkeypatch)
    done = asyncio.get_running_loop().create_future()
    obsolete = []
    try:
        first = service.subscribe("안녕", KO, obsolete.append)
        await asyncio.wait_for(start.wait(), 2)
        assert service.lookup("안녕", KO) is None
        original = ReadingContext(source_mode="explicit", source_language="ko")
        assert service.subscribe("안녕", original, done.set_result) is not None
        queued = service.subscribe("먹는", KO, obsolete.append)
        assert service.subscribe("다른", KO, obsolete.append) is None
        assert service.subscribe("안녕", KO, obsolete.append) is None
        queued.cancel()
        first.cancel()
        fresh = asyncio.get_running_loop().create_future()
        assert service.subscribe("같이", KO, fresh.set_result) is not None
        release.set()
        assert (await asyncio.wait_for(done, 2)).spans[0].reading == "annyeong"
        assert (await asyncio.wait_for(fresh, 2)).spans[0].reading == "gachi"
        assert calls == ["안녕", "같이"] and not obsolete
    finally:
        release.set()
        await service.aclose()


async def test_reconfigure_retires_old_callbacks_but_not_fresh_results(monkeypatch):
    service = ReadingService()
    service.configure(enabled=frozenset({"ko"}))
    start, release, _ = hold_conversion(monkeypatch)
    stale = []
    try:
        service.subscribe("안녕", KO, stale.append)
        await asyncio.wait_for(start.wait(), 2)
        generation = service.generation
        service.configure(enabled=frozenset({"ko"}))
        assert generation == service.generation
        service.configure(enabled=frozenset({"zh"}))
        assert generation != service.generation
        release.set()
        assert (await ready(service, "银行", ZH)).spans[-1].reading == "háng"
        assert not stale and service.lookup("안녕", KO) is None
    finally:
        release.set()
        await service.aclose()


async def test_lookup_lru_eviction_and_cached_delivery_cancel():
    service = ReadingService(cache_size=2)
    service.configure(enabled=frozenset({"ko"}))
    stale = []
    a = await ready(service, "안녕", KO)
    await ready(service, "신라", KO)
    assert service.lookup("안녕", KO) is a
    await ready(service, "같이", KO)
    assert service.lookup("신라", KO) is None
    assert await ready(service, "안녕", KO) is a
    service.subscribe("안녕", KO, stale.append).cancel()
    service.subscribe("안녕", KO, stale.append)
    service.close()
    await asyncio.sleep(0)
    assert not stale
    assert not service.eligible("안녕", KO)
    assert service.lookup("안녕", KO) is None
    assert service.subscribe("안녕", KO, stale.append) is None
    await service.aclose()


async def test_teardown_drains_active_work_without_publish(monkeypatch):
    service = ReadingService()
    service.configure(enabled=frozenset({"ko"}))
    start, release, calls = hold_conversion(monkeypatch)
    stale = []
    try:
        service.subscribe("안녕", KO, stale.append)
        await asyncio.wait_for(start.wait(), 2)
        service.subscribe("같이", KO, stale.append)
        service.close()
    finally:
        release.set()
        await service.aclose()
    assert calls == ["안녕"] and not stale


async def test_unavailable_reader_preserves_other_languages_and_can_retry(monkeypatch, tmp_path):
    service = ReadingService()
    service.configure(enabled=frozenset({"ja", "ko"}), dictionary_path=tmp_path)
    context = ReadingContext(
        language_runs=(FinalLanguageRun("東京 ", "ja"), FinalLanguageRun("안녕", "ko"))
    )
    text = "東京 안녕"
    assert service.eligible(text, context)
    a = await ready(service, text, context)
    assert a.text == text
    assert [(s.text, s.reading) for s in a.spans] == [("東京 ", None), ("안녕", "annyeong")]
    assert service.lookup(text, context) is None
    monkeypatch.setattr(ReadingConverter, "_japanese", lambda self, section: [(0, 2, "とうきょう")])
    b = await ready(service, text, context)
    assert [(s.text, s.reading) for s in b.spans] == [
        ("東京", "とうきょう"),
        (" ", None),
        ("안녕", "annyeong"),
    ]
    assert service.lookup(text, context) is b
    await service.aclose()


async def test_conversion_failure_does_not_poison_cache_or_stop_worker(monkeypatch):
    service = ReadingService()
    service.configure(enabled=frozenset({"ko"}))
    with monkeypatch.context() as child:

        def broken(self, text, runs):
            raise RuntimeError("reader unavailable")

        child.setattr(ReadingConverter, "convert", broken)
        assert await ready(service, "안녕", KO) == ReadingAnnotation.plain("안녕")
    assert service.lookup("안녕", KO) is None
    assert (await ready(service, "안녕", KO)).spans[0].reading == "annyeong"
    await service.aclose()


def test_disabled_backends_never_import_or_run():
    code = """
import asyncio, sys
from puripuly_heart.core.readings import ReadingService
from puripuly_heart.domain.readings import ReadingContext
async def main():
    service = ReadingService()
    ctx = ReadingContext(target_language="ko")
    def unexpected(_): raise AssertionError("unexpected callback")
    assert service.subscribe("안녕", ctx, unexpected) is None
    assert all(m not in sys.modules for m in ("ko_pron", "MeCab", "pypinyin"))
    service.configure(enabled=frozenset({"ko"}))
    assert not service.eligible("東京", ReadingContext(detected_language="ja"))
    done = asyncio.get_running_loop().create_future()
    service.subscribe("안녕", ctx, done.set_result)
    assert (await asyncio.wait_for(done, 3)).spans[0].reading == "annyeong"
    assert "ko_pron" in sys.modules and "MeCab" not in sys.modules and "pypinyin" not in sys.modules
    await service.aclose()
asyncio.run(main())
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=8)
