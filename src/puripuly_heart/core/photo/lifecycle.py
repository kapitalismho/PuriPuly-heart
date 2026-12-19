from __future__ import annotations

import asyncio
import contextlib
import tempfile
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from puripuly_heart.core.lifecycle import LifecycleScope
from puripuly_heart.core.owned_thread import run_owned_thread_call, wait_for_owned_future

from .capture import PhotoCapture
from .image import PhotoImageError, PreparedPhoto
from .parsing import PhotoBlockParser, PhotoParseError, PhotoParseEvent
from .protocol import (
    GEMINI_PHOTO_PRIMARY_MODEL,
    PhotoProviderConnection,
    PhotoProviderError,
    PhotoRequestSent,
    PhotoStreamCompleted,
    PhotoTextDelta,
)
from .quota import HeliumQuota

_TRANSLATED_PHASES = frozenset({"completed", "completed_corrected", "partial"})


@dataclass(frozen=True, slots=True)
class PhotoRoute:
    identity: str
    connect: Callable[[str | None], PhotoProviderConnection] = field(repr=False, compare=False)
    helium: HeliumQuota | None = None
    fallback_model: str | None = None
    managed_exhausted: Callable[[], Awaitable[bool]] | None = None

    @property
    def skip_helium(self) -> bool:
        return self.helium is not None and not self.helium.remaining


@dataclass(slots=True)
class _Photo:
    capture: PhotoCapture
    route: PhotoRoute
    is_current: Callable[[], bool] = field(default=lambda: True, repr=False)
    photo_id: str = field(default_factory=lambda: str(uuid4()))
    attempt_id: int = 0
    target_language: str | None = None
    starts: int = 0
    phase: str = "offer"
    visible: bool = False
    failure_code: str | None = None
    preview: dict[str, str | int] | None = None
    preparations: dict[int, dict] = field(default_factory=dict)
    blocks: list[dict] = field(default_factory=list)
    excluded: dict[int, str] = field(default_factory=dict)
    corrected: set[int] = field(default_factory=set)
    first_block_drawn: bool = False
    accepted_at: float | None = None
    pull: asyncio.Event = field(default_factory=asyncio.Event)
    events: deque[str] = field(default_factory=lambda: deque(maxlen=64))
    task: asyncio.Task | None = None
    release_task: asyncio.Task | None = None
    directory: tempfile.TemporaryDirectory | None = None


class PhotoLifecycle:
    def __init__(
        self,
        *,
        resolve_route: Callable[[], Awaitable[PhotoRoute | None]],
        target_language: Callable[[], str],
        publish: Callable[[dict], None],
        diagnostic: Callable[[str, dict], None],
        prepare: Callable[..., Awaitable[PreparedPhoto]],
        clock: Callable[[], float] = time.monotonic,
        temporary_root: Path | None = None,
        discard_translated: Callable[[PhotoCapture], Awaitable[None]] | None = None,
    ) -> None:
        self._resolve_route = resolve_route
        self._discard_translated = discard_translated
        self._target_language = target_language
        self._publish = publish
        self._diagnostic = diagnostic
        self._prepare = prepare
        self._clock = clock
        self._temporary_root = temporary_root
        self._scope = LifecycleScope("PhotoLifecycle")
        self._release_scope = LifecycleScope("PhotoLifecycleRelease")
        self._current: _Photo | None = None
        self._retired: list[_Photo] = []
        self._revision = 0
        self._capture_generation = 0
        self._changed_event = asyncio.Event()
        self._cleanup_lock = asyncio.Lock()
        self._frozen = False
        self._renderer_generation = 0
        self._draw_eligible: set[tuple[str, int]] = set()
        self._limited_until: dict[str, float] = {}
        self.debug_limited = False

    @property
    def request_starts(self) -> int:
        return self._current.starts if self._current else 0

    @property
    def snapshot(self) -> dict:
        photo = self._current
        value = None
        if photo is not None:
            capture = photo.capture
            value = {
                "photo_id": photo.photo_id,
                "path": str(capture.path),
                "expected_file_id": [str(item) for item in capture.file_id],
                "file_size": capture.file_size,
                "shutter_unix_ms": capture.shutter_unix_ns // 1_000_000,
                "attempt_id": photo.attempt_id,
                "target_language": photo.target_language,
                "phase": photo.phase,
                "offer_open": photo.phase == "offer" and self._age(photo) < 10,
                "visible": photo.visible,
                "image": None if photo.preview is None else photo.preview.copy(),
                "preparations": [dict(item) for item in photo.preparations.values()],
                "blocks": [dict(item) for item in photo.blocks],
                "excluded_blocks": list(photo.excluded),
                "failure_code": photo.failure_code,
                "first_block_drawn": photo.first_block_drawn,
            }
        return {"type": "photo_snapshot", "revision": self._revision, "photo": value}

    @property
    def refresh_delay(self) -> float | None:
        photo = self._current
        if photo is None:
            return None
        lifetime = 10 if photo.phase in ("offer", "limited") else 600
        return max(0, lifetime - self._age(photo))

    async def wait_changed(self) -> None:
        await self._changed_event.wait()
        self._changed_event.clear()

    def renderer_changed(self, generation: int) -> None:
        self._renderer_generation = generation
        self._draw_eligible.clear()
        photo = self._current
        if photo is not None and not photo.blocks:
            self._draw_eligible.add((photo.photo_id, photo.attempt_id))

    def stop_ingress(self) -> None:
        self._frozen = True

    def _age(self, photo: _Photo) -> float:
        return self._clock() - photo.capture.observed_monotonic

    def _active(self, photo: _Photo) -> bool:
        return (
            not self._frozen
            and self._current is photo
            and self._age(photo) < 600
            and photo.is_current()
        )

    def _changed(self) -> None:
        self._revision += 1
        self._changed_event.set()
        self._publish(self.snapshot)

    async def captured(
        self, capture: PhotoCapture, *, is_current: Callable[[], bool] = lambda: True
    ) -> bool:
        if self._frozen or not is_current() or self._clock() - capture.observed_monotonic >= 10:
            return False
        if (
            self._current is not None
            and capture.shutter_unix_ns < self._current.capture.shutter_unix_ns
        ):
            return False
        self._capture_generation += 1
        generation = self._capture_generation
        route = await self._resolve_route()
        limited = False
        if route is not None:
            key = route.identity
            if route.skip_helium and route.managed_exhausted is not None:
                key = "managed-luna"
            limited = self._clock() < self._limited_until.get(key, 0)
            if not limited:
                self._limited_until.pop(key, None)
                if key == "managed-luna" and route.managed_exhausted is not None:
                    limited = await route.managed_exhausted()
        if self._frozen or generation != self._capture_generation or not is_current():
            return False
        self._retire_current()
        if route is None or self._clock() - capture.observed_monotonic >= 10:
            self._changed()
            return False
        photo = _Photo(capture=capture, route=route, is_current=is_current)
        self._current = photo
        if self.debug_limited or limited:
            photo.phase = "limited"
        else:
            photo.task = self._scope.create_task(self._run(photo), name=photo.photo_id)
            photo.task.add_done_callback(lambda task: self._changed_event.set())
        self._changed()
        return True

    def _retire_current(self) -> None:
        photo = self._current
        self._current = None
        self._draw_eligible.clear()
        if photo is not None:
            if photo.task is not None and not photo.task.done():
                photo.task.cancel()
            self._retired.append(photo)

    async def refresh(self, route: PhotoRoute | None) -> None:
        photo = self._current
        if photo is not None:
            if self._age(photo) >= 600 or route is None or route.identity != photo.route.identity:
                self._retire_current()
                self._changed()
            elif photo.phase in ("offer", "limited") and self._age(photo) >= 10:
                photo.phase = "expired"
                if photo.task is not None:
                    photo.task.cancel()
                self._changed()
        await self._cleanup_retired()

    async def _cleanup_retired(self) -> None:
        async with self._cleanup_lock:
            for retired in tuple(self._retired):
                if retired.task is not None and not retired.task.done():
                    continue
                if retired.release_task is None:
                    retired.release_task = self._release_scope.create_task(
                        self._release(retired), name=retired.photo_id
                    )
                error = await asyncio.shield(retired.release_task)
                if error is not None:
                    raise error
                self._retired.remove(retired)

    def pull(self, photo_id: str, event_id: str) -> bool:
        photo = self._current
        if photo is None or not self._active(photo) or photo.photo_id != photo_id:
            return False
        if not event_id or len(event_id) > 128 or event_id in photo.events:
            return False
        photo.events.append(event_id)
        if photo.phase in ("expired", "limited") or (
            photo.attempt_id == 0 and self._age(photo) >= 10
        ):
            return False
        photo.visible = True
        if photo.phase == "offer":
            photo.attempt_id = 1
            photo.phase = "preparing"
            photo.accepted_at = self._clock()
            self._measure(photo, "accepted", route=photo.route.identity)
            photo.pull.set()
            self._draw_eligible.add((photo.photo_id, photo.attempt_id))
        self._changed()
        return True

    def hidden(self, photo_id: str) -> None:
        photo = self._current
        if photo is not None and self._active(photo) and photo.photo_id == photo_id:
            photo.visible = False
            self._changed()

    def first_block_drawn(
        self, photo_id: str, attempt_id: int, block_id: int, generation: int
    ) -> dict | None:
        photo = self._current
        if (
            photo is None
            or not self._active(photo)
            or generation != self._renderer_generation
            or photo.photo_id != photo_id
            or photo.attempt_id != attempt_id
            or not any(block["block_id"] == block_id for block in photo.blocks)
            or photo.first_block_drawn
            or (photo_id, attempt_id) not in self._draw_eligible
        ):
            return None
        photo.first_block_drawn = True
        self._draw_eligible.discard((photo_id, attempt_id))
        self._measure(photo, "first_display", block_id=block_id)
        self._changed()
        return {
            "type": "photo_haptic",
            "photo_id": photo_id,
            "attempt_id": attempt_id,
            "block_id": block_id,
        }

    def _measure(self, photo: _Photo, stage: str, **fields: object) -> None:
        self._diagnostic(
            stage,
            {
                "photo_id": photo.photo_id,
                "attempt_id": photo.attempt_id,
                **(
                    {"request_elapsed_ms": (self._clock() - photo.accepted_at) * 1000}
                    if photo.accepted_at is not None
                    else {}
                ),
                **fields,
            },
        )

    def _exclude(self, photo: _Photo, index: int, reason: str) -> None:
        photo.excluded[index] = reason
        photo.preparations.pop(index, None)
        photo.corrected.discard(index)
        self._measure(photo, "block_excluded", block_id=index, failure_code=reason)
        self._changed()

    def _discard_unfinished(self, photo: _Photo) -> None:
        completed = {block["block_id"] for block in photo.blocks}
        for index in tuple(photo.preparations):
            if index not in completed:
                self._exclude(photo, index, "photo_incomplete_block")

    def _accept_parsed(
        self,
        photo: _Photo,
        image: PreparedPhoto,
        parsed: PhotoParseEvent,
        google: bool,
        elapsed: float,
        coordinates: str | None,
    ) -> None:
        if parsed.index in photo.excluded:
            return
        if parsed.kind == "bbox_ready":
            try:
                mapped = image.map_box(parsed.bbox, google=google, coordinates=coordinates)
            except PhotoImageError as error:
                self._exclude(photo, parsed.index, error.code)
                return
            photo.preparations[parsed.index] = {
                "block_id": parsed.index,
                "bbox": list(mapped.bbox),
                "source": None,
                "source_line_count": None,
            }
            if mapped.corrected:
                photo.corrected.add(parsed.index)
                self._measure(photo, "block_corrected", block_id=parsed.index)
        else:
            if not parsed.source.strip():
                self._exclude(photo, parsed.index, "photo_source_empty")
                return
            preparation = photo.preparations[parsed.index]
            if parsed.kind == "source_ready":
                preparation["source"] = parsed.source
                preparation["source_line_count"] = parsed.source_line_count
            else:
                if not parsed.translation.strip():
                    self._exclude(photo, parsed.index, "photo_translation_empty")
                    return
                photo.blocks.append(
                    {
                        "block_id": parsed.index,
                        "bbox": preparation["bbox"],
                        "source": parsed.source,
                        "translation": parsed.translation,
                        **({"layout": parsed.layout} if parsed.layout else {}),
                        **({"font": parsed.font} if parsed.font else {}),
                    }
                )
                if len(photo.blocks) == 1:
                    self._measure(photo, "first_block", duration_ms=elapsed)
        self._measure(photo, parsed.kind, duration_ms=elapsed, block_id=parsed.index)
        self._changed()

    async def _route_for(self, photo: _Photo) -> PhotoRoute:
        route = await self._resolve_route()
        if not self._active(photo) or route is None or route.identity != photo.route.identity:
            raise PhotoProviderError("photo_route_changed", retryable=False)
        return route

    async def _prepare_on_pull(self, photo: _Photo) -> PreparedPhoto:
        if not photo.pull.is_set():
            async with asyncio.timeout(max(0, 10 - self._age(photo))):
                await photo.pull.wait()
        if not self._active(photo):
            raise PhotoProviderError("photo_route_changed", retryable=False)
        photo.directory = tempfile.TemporaryDirectory(
            prefix="puripuly-photo-", dir=self._temporary_root
        )
        image = await self._prepare(
            photo.photo_id,
            photo.attempt_id,
            photo.capture.path,
            Path(photo.directory.name),
            expected_file_id=photo.capture.file_id,
        )
        if self._active(photo):
            self._measure(
                photo,
                "preparation",
                duration_ms=image.preparation_ms,
                image_base64_bytes=len(image.jpeg_base64),
            )
        return image

    async def _close_connection(self, photo: _Photo, connection: PhotoProviderConnection) -> bool:
        try:
            await wait_for_owned_future(asyncio.create_task(connection.close()))
        except Exception:
            self._measure(photo, "cleanup_failed", failure_code="photo_connection_close_failed")
            return False
        return True

    async def _run(self, photo: _Photo) -> None:
        connection: PhotoProviderConnection | None = None
        preparation = asyncio.create_task(
            self._prepare_on_pull(photo), name="photo-prepare-on-pull"
        )

        helium = photo.route.helium
        fallback = photo.route.fallback_model
        switched = photo.route.skip_helium
        model = fallback if switched else (GEMINI_PHOTO_PRIMARY_MODEL if helium else None)

        async def open_connection() -> None:
            nonlocal connection, model, switched
            attempt = 0
            while True:
                attempt += 1
                try:
                    route = await self._route_for(photo)
                    if preparation.done():
                        preparation.result()
                    connection = route.connect(model)
                    async with asyncio.timeout(10):
                        await connection.preopen()
                    if not self._active(photo):
                        raise PhotoProviderError("photo_route_changed", retryable=False)
                    self._measure(photo, "connection", duration_ms=connection.connect_ms)
                    return
                except Exception as exc:
                    switched_now = False
                    if (
                        not switched
                        and helium is not None
                        and model == GEMINI_PHOTO_PRIMARY_MODEL
                        and isinstance(exc, PhotoProviderError)
                    ):
                        if exc.quota:
                            await helium.record(helium.today(), exhausted=True)
                        if exc.quota or exc.code == "photo_provider_unavailable":
                            model = fallback
                            switched = True
                            switched_now = True
                    elif switched:
                        raise
                    if isinstance(exc, PhotoProviderError) and not exc.retryable:
                        raise
                    if not switched_now and (switched or attempt >= 2):
                        raise
                    if preparation.done():
                        preparation.result()
                    if connection is not None:
                        closing, connection = connection, None
                        if not await self._close_connection(photo, closing):
                            raise

        setup_task = asyncio.create_task(open_connection(), name="photo-preopen")
        tasks = (preparation, setup_task)
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in tasks:
                if task in done:
                    task.result()
            if pending:
                await asyncio.wait(pending)
            setup_task.result()
            if not self._active(photo):
                return
            image = preparation.result()
            photo.preview = {
                "path": str(image.source_path),
                "width": image.source_width,
                "height": image.source_height,
            }
            self._changed()
            target_language = self._target_language()
            photo.target_language = target_language
            for execution in range(2):
                assert connection is not None
                parser = None
                sent: float | None = None
                completed = False
                first_text = True
                helium_day = None
                try:
                    await self._route_for(photo)
                    async with contextlib.aclosing(
                        connection.stream(image, target_language)
                    ) as stream:
                        async for event in stream:
                            if not self._active(photo):
                                return
                            if isinstance(event, PhotoRequestSent):
                                if sent is not None or photo.starts >= 2:
                                    raise PhotoProviderError("photo_send_contract", retryable=False)
                                sent = event.monotonic_time
                                coordinates = event.coordinates
                                parser = PhotoBlockParser(
                                    google=connection.google, custom=coordinates is not None
                                )
                                photo.starts += 1
                                if (
                                    helium is not None
                                    and connection.model == GEMINI_PHOTO_PRIMARY_MODEL
                                ):
                                    helium_day = helium.today()
                                    await helium.record(helium_day)
                                    if not self._active(photo):
                                        return
                                photo.phase = "requesting"
                                self._measure(photo, "request_sent", model=connection.model)
                                self._changed()
                            elif isinstance(event, PhotoTextDelta):
                                if parser is None or sent is None:
                                    raise PhotoProviderError("photo_send_contract", retryable=False)
                                elapsed = (self._clock() - sent) * 1000
                                if first_text:
                                    self._measure(photo, "ttft", duration_ms=elapsed)
                                    first_text = False
                                for parsed in parser.feed(event.text):
                                    self._accept_parsed(
                                        photo,
                                        image,
                                        parsed,
                                        connection.google,
                                        elapsed,
                                        coordinates,
                                    )
                            elif isinstance(event, PhotoStreamCompleted):
                                if parser is None or sent is None or completed:
                                    raise PhotoProviderError("photo_send_contract", retryable=False)
                                parser.finish()
                                completed = True
                                self._measure(
                                    photo,
                                    "total",
                                    duration_ms=(self._clock() - sent) * 1000,
                                    model=connection.model if helium is not None else event.model,
                                    output_blocks=len(photo.blocks),
                                    corrected_blocks=len(photo.corrected),
                                    excluded_blocks=len(photo.excluded),
                                    usage=event.usage,
                                )
                            else:
                                raise PhotoProviderError("photo_stream_contract", retryable=False)
                    if not self._active(photo):
                        return
                    if not completed:
                        raise PhotoProviderError("photo_incomplete")
                    if photo.excluded:
                        if not photo.blocks:
                            code = (
                                "photo_coordinate_space_mismatch"
                                if "photo_coordinate_space_mismatch" in photo.excluded.values()
                                else "photo_no_usable_blocks"
                            )
                            raise PhotoProviderError(code, retryable=False)
                        photo.phase = "partial"
                    elif not photo.blocks:
                        photo.phase = "no_text"
                    elif photo.corrected:
                        photo.phase = "completed_corrected"
                    else:
                        photo.phase = "completed"
                    self._measure(
                        photo,
                        "result",
                        outcome=photo.phase,
                        output_blocks=len(photo.blocks),
                        corrected_blocks=len(photo.corrected),
                        excluded_blocks=len(photo.excluded),
                    )
                    self._changed()
                    return
                except Exception as exc:
                    error = (
                        exc
                        if isinstance(exc, PhotoProviderError)
                        else PhotoProviderError(
                            (
                                "photo_parse_failed"
                                if isinstance(exc, (PhotoParseError, ValueError))
                                else "photo_request_failed"
                            ),
                            retryable=not isinstance(exc, (PhotoParseError, ValueError)),
                        )
                    )
                    self._measure(
                        photo, "request_failed", failure_code=error.code, model=connection.model
                    )
                    primary = helium is not None and connection.model == GEMINI_PHOTO_PRIMARY_MODEL
                    if primary and error.quota:
                        await helium.record(helium_day or helium.today(), exhausted=True)
                    if not self._active(photo):
                        return
                    if (
                        not error.retryable
                        or execution
                        or photo.starts >= 2
                        or helium is not None
                        and not primary
                        or sent is not None
                        and not connection.google
                    ):
                        raise error from None
                    if (
                        primary
                        and not photo.blocks
                        and (error.quota or error.code == "photo_provider_unavailable")
                    ):
                        model = fallback
                    elif primary and not helium.remaining:
                        raise error from None
                    else:
                        model = connection.model
                    await connection.close()
                    connection = None
                    if not self._active(photo):
                        return
                    if sent is not None:
                        photo.attempt_id += 1
                    photo.preparations.clear()
                    photo.blocks.clear()
                    photo.excluded.clear()
                    photo.corrected.clear()
                    photo.first_block_drawn = False
                    photo.phase = "preparing"
                    self._draw_eligible = {(photo.photo_id, photo.attempt_id)}
                    self._changed()
                    route = await self._route_for(photo)
                    connection = route.connect(model)
                    await asyncio.wait_for(connection.preopen(), timeout=10)
                    self._measure(photo, "connection", duration_ms=connection.connect_ms)
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            if self._active(photo):
                if photo.attempt_id == 0:
                    photo.phase = "expired"
                else:
                    photo.phase = "failed"
                    photo.failure_code = "photo_timeout"
                    self._discard_unfinished(photo)
                    self._measure(photo, "failed", failure_code=photo.failure_code, model=model)
                self._changed()
        except Exception as exc:
            if self._active(photo):
                photo.phase = "failed"
                photo.failure_code = (
                    exc.code if isinstance(exc, PhotoProviderError) else "photo_preparation_failed"
                )
                if isinstance(exc, PhotoProviderError) and exc.retry_after is not None:
                    key = (
                        "managed-luna"
                        if helium is not None and model == fallback and fallback == "gpt-6-luna"
                        else photo.route.identity
                    )
                    self._limited_until[key] = self._clock() + exc.retry_after
                self._discard_unfinished(photo)
                failed_model = connection.model if connection is not None else model
                self._measure(photo, "failed", failure_code=photo.failure_code, model=failed_model)
                self._changed()
        finally:
            for task in tasks:
                task.cancel()
            try:
                await wait_for_owned_future(asyncio.gather(*tasks, return_exceptions=True))
            finally:
                if connection is not None:
                    await self._close_connection(photo, connection)

    async def _release(self, photo: _Photo) -> Exception | None:
        if photo.directory is not None:
            try:
                await run_owned_thread_call(photo.directory.cleanup)
            except Exception as exc:
                return exc
            photo.directory = None
        if self._discard_translated is not None and photo.phase in _TRANSLATED_PHASES:
            try:
                await self._discard_translated(photo.capture)
            except Exception:
                self._measure(photo, "cleanup_failed", failure_code="photo_discard_failed")
        return None

    async def close(self) -> None:
        self.stop_ingress()
        self._retire_current()
        self._changed()
        try:
            await self._scope.close()
        finally:
            try:
                await self._cleanup_retired()
            finally:
                await self._release_scope.close()
