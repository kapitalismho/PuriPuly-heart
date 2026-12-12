from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from puripuly_heart.core.owned_thread import wait_for_owned_future
from puripuly_heart.domain.readings import ReadingContext

from .annotation import ReadingAnnotation
from .converter import ReadingConverter
from .resolution import HAN, HANGUL, MAX_INPUT_SIZE, LanguageRuns, resolve

type _Key = tuple[str, ReadingSignature]
type _Result = tuple[ReadingAnnotation, bool]
_SUPPORTED = frozenset({"ja", "ko", "zh"})


@dataclass(frozen=True, slots=True)
class ReadingSignature:
    runs: LanguageRuns
    generation: int


@dataclass(slots=True, eq=False)
class _Job:
    key: _Key
    subscribers: set[ReadingSubscription] = field(default_factory=set)


class ReadingSubscription:
    def __init__(
        self,
        owner: ReadingService,
        callback: Callable[[ReadingAnnotation], None],
        job: _Job,
        context: ReadingContext,
    ):
        self._owner: ReadingService | None = owner
        self._callback: Callable[[ReadingAnnotation], None] | None = callback
        self._job: _Job | None = job
        self._context: ReadingContext | None = context
        self._handle: asyncio.Handle | None = None

    def cancel(self) -> None:
        if self._owner is not None:
            self._owner._remove(self)
            self._owner = None
            self._callback = None
            self._job = None
            self._context = None
            if self._handle is not None:
                self._handle.cancel()
                self._handle = None

    def _deliver(self, annotation: ReadingAnnotation) -> None:
        callback = self._callback
        self.cancel()
        if callback is not None:
            try:
                callback(annotation)
            except Exception as exc:
                asyncio.get_running_loop().call_exception_handler(
                    {"message": "Caption reading subscriber failed", "exception": exc}
                )


class ReadingService:
    def __init__(
        self, *, cache_size: int = 128, max_requests: int = 16, max_subscriptions: int = 128
    ):
        if min(cache_size, max_requests, max_subscriptions) <= 0:
            raise ValueError("Reading service capacities must be positive")
        self._cache_size = cache_size
        self._max_requests = max_requests
        self._max_subscriptions = max_subscriptions
        self._closed = False
        self._generation = 0
        self._language_generations = dict.fromkeys(_SUPPORTED, 0)
        self._enabled: frozenset[str] = frozenset()
        self._dictionary: Path | None = None
        self._converter: ReadingConverter | None = None
        self._active_converter: ReadingConverter | None = None
        self._cache: OrderedDict[_Key, ReadingAnnotation] = OrderedDict()
        self._subscribers: set[ReadingSubscription] = set()
        self._pending: OrderedDict[_Key, _Job] = OrderedDict()
        self._running: _Job | None = None
        self._future: asyncio.Future[_Result] | None = None

    @property
    def generation(self) -> int:
        return self._generation

    def configure(self, *, enabled: frozenset[str], dictionary_path: Path | None = None) -> None:
        enabled = _SUPPORTED.intersection(enabled)
        path = dictionary_path if "ja" in enabled else None
        if self._closed or (enabled == self._enabled and path == self._dictionary):
            return
        self._generation += 1
        changed = self._enabled ^ enabled
        if path != self._dictionary:
            changed = changed | {"ja"}
        for language in changed:
            self._language_generations[language] = self._generation
        if path != self._dictionary or bool(self._enabled) != bool(enabled):
            if self._converter is not None and self._converter is not self._active_converter:
                self._converter.release_dictionary()
            self._converter = ReadingConverter(path) if enabled else None
        self._enabled = enabled
        self._dictionary = path
        for sub in tuple(self._subscribers):
            assert sub._job is not None and sub._context is not None
            text, signature = sub._job.key
            if self.signature(text, sub._context) != signature:
                sub.cancel()
        for key in tuple(self._cache):
            if not self._current(key[1]):
                del self._cache[key]

    def _runs(self, text: str, context: ReadingContext) -> LanguageRuns:
        if self._enabled and 0 < len(text) <= MAX_INPUT_SIZE:
            return resolve(text, context, self._enabled)
        return ()

    def _generation_for(self, runs: LanguageRuns) -> int:
        return max(self._language_generations[language] for _, _, language in runs)

    def _current(self, signature: ReadingSignature) -> bool:
        return signature.generation == self._generation_for(signature.runs)

    def signature(self, text: str, context: ReadingContext) -> ReadingSignature | None:
        runs = self._runs(text, context)
        return ReadingSignature(runs, self._generation_for(runs)) if runs else None

    def eligible(
        self, text: str, context: ReadingContext, *, start: int = 0, end: int | None = None
    ) -> bool:
        runs = self._runs(text, context)
        if start <= 0 and (end is None or end >= len(text)):
            return bool(runs)
        stop = len(text) if end is None else end
        for left, right, language in runs:
            left, right = max(left, start), min(right, stop)
            if left < right and (HANGUL if language == "ko" else HAN).search(text, left, right):
                return True
        return False

    def lookup(self, text: str, context: ReadingContext) -> ReadingAnnotation | None:
        signature = self.signature(text, context)
        if signature is None:
            return None
        key = text, signature
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def subscribe(
        self, text: str, context: ReadingContext, on_ready: Callable[[ReadingAnnotation], None]
    ) -> ReadingSubscription | None:
        signature = self.signature(text, context)
        if signature is None or len(self._subscribers) >= self._max_subscriptions:
            return None
        loop = asyncio.get_running_loop()
        key = text, signature
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            job = _Job(key)
        else:
            job = self._running
            if job is None or job.key != key:
                job = self._pending.get(key)
                if job is None:
                    if len(self._pending) + (self._running is not None) >= self._max_requests:
                        return None
                    job = self._pending[key] = _Job(key)
        sub = ReadingSubscription(self, on_ready, job, context)
        job.subscribers.add(sub)
        self._subscribers.add(sub)
        if cached is not None:
            sub._handle = loop.call_soon(sub._deliver, cached)
        else:
            self._pump()
        return sub

    def _remove(self, sub: ReadingSubscription) -> None:
        self._subscribers.remove(sub)
        job = sub._job
        if job is not None:
            job.subscribers.remove(sub)
            if not job.subscribers and self._pending.get(job.key) is job:
                del self._pending[job.key]

    def _pump(self) -> None:
        if self._running is not None or not self._pending or self._converter is None:
            return
        _, self._running = self._pending.popitem(last=False)
        text, signature = self._running.key
        self._active_converter = self._converter
        self._future = asyncio.get_running_loop().run_in_executor(
            None, self._active_converter.convert, text, signature.runs
        )
        self._future.add_done_callback(self._completed)

    def _completed(self, future: asyncio.Future[_Result]) -> None:
        job = self._running
        assert job is not None
        if self._active_converter is not self._converter:
            assert self._active_converter is not None
            self._active_converter.release_dictionary()
        self._active_converter = None
        self._running = self._future = None
        try:
            annotation, cacheable = future.result()
        except Exception, asyncio.CancelledError:
            annotation, cacheable = ReadingAnnotation.plain(job.key[0]), False
        if not self._closed and self._current(job.key[1]):
            if cacheable:
                self._cache[job.key] = annotation
                if len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
            for sub in tuple(job.subscribers):
                sub._deliver(annotation)
        self._pump()

    async def drain_retired_dictionary(self) -> None:
        if self._future is not None and self._active_converter is not self._converter:
            await wait_for_owned_future(asyncio.gather(self._future, return_exceptions=True))

    def close(self) -> None:
        if not self._closed:
            self.configure(enabled=frozenset())
            self._closed = True

    async def aclose(self) -> None:
        self.close()
        if self._future is not None:
            await wait_for_owned_future(asyncio.gather(self._future, return_exceptions=True))
