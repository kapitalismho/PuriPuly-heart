from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from puripuly_heart.core.photo.capture import PhotoCapture
from puripuly_heart.core.photo.image import PreparedPhoto
from puripuly_heart.core.photo.lifecycle import PhotoLifecycle, PhotoRoute
from puripuly_heart.core.photo.protocol import (
    PhotoProviderError,
    PhotoRequestSent,
    PhotoStreamCompleted,
    PhotoTextDelta,
)
from puripuly_heart.core.photo.quota import HeliumQuota


async def eventually(predicate) -> None:
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.001)


class Connection:
    def __init__(self, model, script, *, google=False, preopen_error=None, clock=time.monotonic):
        self.model = model
        self.google = google
        self.script = script
        self.preopen_error = preopen_error
        self.opened = False
        self.closed = False
        self.starts = 0
        self.connect_ms = 1.0
        self.clock = clock

    async def preopen(self):
        self.opened = True
        if self.preopen_error:
            raise self.preopen_error

    async def stream(self, image, target_language):
        self.starts += 1
        yield PhotoRequestSent(self.clock())
        for event in self.script:
            if isinstance(event, asyncio.Event):
                await event.wait()
            elif isinstance(event, Exception):
                raise event
            else:
                yield event

    async def close(self):
        self.closed = True


def block(source="source", translation="translated", *, google=False):
    key = "box_2d" if google else "bbox"
    return PhotoTextDelta(
        f'{{"blocks":[{{"{key}":[0,0,100,100],"source":"{source}","translation":"{translation}"}}]}}'
    )


def capture(path, clock=0):
    return PhotoCapture(path, 1, (1, 2), 1_234_000_000, clock)


class Harness:
    def __init__(self, tmp_path, scripts, *, google=False, prepare=None, discard=None):
        self.time = 0.0
        self.connections = []
        self.snapshots = []
        self.measurements = []
        self.prepares = []
        self.scripts = list(scripts)
        self.google = google
        self.route = (
            PhotoRoute("google", self.connect, HeliumQuota(), "gemini-3.5-flash-lite")
            if google
            else PhotoRoute("luna", self.connect)
        )

        async def resolve():
            return self.route

        async def prepare_image(photo_id, attempt_id, source, directory, *, expected_file_id):
            self.prepares.append((photo_id, attempt_id, source, expected_file_id))
            if prepare is not None:
                return await prepare(
                    photo_id, attempt_id, source, directory, expected_file_id=expected_file_id
                )
            snapshot = directory / "source.png"
            snapshot.write_bytes(b"immutable")
            return PreparedPhoto("jpeg", snapshot, 1920, 1080, 2 / 3, 0, 0, 4.5)

        self.owner = PhotoLifecycle(
            resolve_route=resolve,
            target_language=lambda: "ko",
            publish=self.snapshots.append,
            diagnostic=lambda stage, fields: self.measurements.append((stage, fields)),
            prepare=prepare_image,
            clock=lambda: self.time,
            temporary_root=tmp_path,
            discard_translated=discard,
        )

    def connect(self, model):
        connection = Connection(
            model or ("gemini-helium" if self.google else "gpt-6-luna"),
            self.scripts.pop(0),
            google=self.google and model != "gpt-6-luna",
            clock=lambda: self.time,
        )
        self.connections.append(connection)
        return connection

    @property
    def photo(self):
        return self.owner.snapshot["photo"]

    async def offer(self):
        await self.owner.captured(capture(Path("capture.png"), self.time))
        await eventually(lambda: self.connections and self.connections[-1].opened)
        return self.photo["photo_id"]


async def test_offer_preopens_without_preparation_or_send_then_reopen_reuses_result(tmp_path):
    h = Harness(tmp_path, [[block(), PhotoStreamCompleted({}, "gpt-6-luna")]])
    try:
        photo_id = await h.offer()
        assert h.prepares == []
        assert h.photo["expected_file_id"] == ["1", "2"]
        assert h.photo["attempt_id"] == 0
        assert h.photo["image"] is None
        assert h.photo["preparations"] == []
        assert h.photo["blocks"] == []
        assert h.owner.request_starts == 0
        assert h.owner.pull(photo_id, "pull-1")
        await eventually(lambda: h.photo["phase"] == "completed")
        assert h.owner.request_starts == 1
        assert len(h.prepares) == 1
        assert h.prepares[0] == (photo_id, 1, Path(h.photo["path"]), (1, 2))
        assert h.photo["blocks"][0]["bbox"] == [0.0, 0.0, 150.0, 150.0]
        assert h.photo["preparations"][0]["source_line_count"] == 1
        preview = h.photo["image"]
        snapshot_path = Path(preview["path"])
        assert snapshot_path.read_bytes() == b"immutable"
        preview.clear()
        h.owner.hidden(photo_id)
        assert not h.photo["visible"]
        h.time = 100
        assert h.owner.pull(photo_id, "pull-2")
        assert h.photo["visible"]
        assert h.photo["image"] == {"path": str(snapshot_path), "width": 1920, "height": 1080}
        assert not h.owner.pull(photo_id, "pull-2")
        assert h.owner.request_starts == 1
        await eventually(lambda: h.connections[0].closed)
        stages = [stage for stage, _ in h.measurements]
        assert {"connection", "preparation", "ttft", "first_block", "total"} <= set(stages)
    finally:
        await h.owner.close()
    assert list(tmp_path.iterdir()) == []


async def test_translated_photo_is_discarded_only_after_retention_ends(tmp_path):
    discarded = []

    async def discard(photo_capture):
        discarded.append(photo_capture)

    h = Harness(tmp_path, [[block(), PhotoStreamCompleted({}, "gpt-6-luna")]], discard=discard)
    try:
        photo_id = await h.offer()
        assert h.owner.pull(photo_id, "pull")
        await eventually(lambda: h.photo["phase"] == "completed")
        await eventually(lambda: h.owner._current.task.done())
        h.time = 599
        await h.owner.refresh(h.route)
        assert discarded == []
        h.time = 600
        await h.owner.refresh(h.route)
        assert [item.path for item in discarded] == [Path("capture.png")]
        await h.owner.refresh(h.route)
        assert len(discarded) == 1
    finally:
        await h.owner.close()
    assert len(discarded) == 1


@pytest.mark.parametrize("outcome", ["unpulled", "failed", "no_text"])
async def test_photos_without_a_translation_are_never_discarded(tmp_path, outcome):
    discarded = []

    async def discard(photo_capture):
        discarded.append(photo_capture)

    script = {
        "unpulled": [],
        "failed": [PhotoProviderError("photo_authentication_failed", retryable=False)],
        "no_text": [PhotoTextDelta('{"blocks":[]}'), PhotoStreamCompleted({}, "gpt-6-luna")],
    }[outcome]
    h = Harness(tmp_path, [script], discard=discard)
    try:
        photo_id = await h.offer()
        if outcome != "unpulled":
            assert h.owner.pull(photo_id, "pull")
            await eventually(lambda: h.photo["phase"] in {"failed", "no_text"})
        h.time = 600
        await h.owner.refresh(h.route)
    finally:
        await h.owner.close()
    assert discarded == []


async def test_capture_identity_is_immutable_through_prepare_reopen_and_replacement(tmp_path):
    h = Harness(
        tmp_path,
        [
            [block(), PhotoStreamCompleted({}, "gpt-6-luna")],
            [block(), PhotoStreamCompleted({}, "gpt-6-luna")],
        ],
    )
    first = PhotoCapture(tmp_path / "first.png", 17, (9, 2**100), 1_234_000_000, 0)
    second = PhotoCapture(tmp_path / "second.png", 23, (10, 2**101), 1_234_000_001, 0)
    try:
        assert await h.owner.captured(first)
        await eventually(lambda: h.connections and h.connections[0].opened)
        before_pull = h.photo
        first_id = before_pull["photo_id"]
        assert before_pull["path"] == str(first.path)
        assert before_pull["expected_file_id"] == ["9", str(2**100)]
        assert before_pull["attempt_id"] == 0
        assert before_pull["image"] is None
        assert before_pull["preparations"] == before_pull["blocks"] == []
        assert not before_pull["visible"]
        assert h.prepares == []
        assert h.owner.request_starts == h.connections[0].starts == 0
        before_pull["expected_file_id"][0] = "mutated-consumer-copy"
        assert h.photo["expected_file_id"] == ["9", str(2**100)]
        assert h.owner.pull(first_id, "authorize")
        await eventually(lambda: h.photo["phase"] == "completed")
        assert h.prepares == [(first_id, 1, first.path, first.file_id)]
        h.owner.hidden(first_id)
        assert h.owner.pull(first_id, "reopen")
        assert len(h.prepares) == h.owner.request_starts == 1
        assert h.photo["path"] == str(first.path)
        assert h.photo["expected_file_id"] == ["9", str(2**100)]
        assert await h.owner.captured(second)
        assert not await h.owner.captured(first)
        second_id = h.photo["photo_id"]
        assert second_id != first_id
        assert h.photo["shutter_unix_ms"] == before_pull["shutter_unix_ms"] == 1234
        assert h.photo["path"] == str(second.path)
        assert h.photo["expected_file_id"] == ["10", str(2**101)]
        assert h.photo["attempt_id"] == 0 and h.photo["image"] is None
        assert not h.owner.pull(first_id, "stale")
        assert h.owner.pull(second_id, "authorize-second")
        await eventually(lambda: h.photo["phase"] == "completed")
        assert h.prepares[-1] == (second_id, 1, second.path, second.file_id)
    finally:
        await h.owner.close()


async def test_offer_expiry_and_started_request_retention_are_distinct(tmp_path):
    gate = asyncio.Event()
    h = Harness(tmp_path, [[gate, block(), PhotoStreamCompleted({}, "gpt-6-luna")], []])
    try:
        photo_id = await h.offer()
        h.time = 9.9
        assert h.owner.pull(photo_id, "valid")
        await eventually(lambda: h.owner.request_starts == 1)
        h.time = 11
        await h.owner.refresh(h.route)
        assert h.photo["phase"] == "requesting"
        gate.set()
        await eventually(lambda: h.photo["phase"] == "completed")
        h.time = 599
        await h.owner.refresh(h.route)
        assert h.photo["phase"] == "completed"
        h.time = 600
        await h.owner.refresh(h.route)
        assert h.photo is None
        h.time = 700
        new_id = await h.offer()
        h.time = 710
        assert not h.owner.pull(new_id, "late")
        await h.owner.refresh(h.route)
        await eventually(lambda: h.connections[-1].closed)
        assert h.photo["phase"] == "expired"
        assert h.prepares and len(h.prepares) == 1
    finally:
        await h.owner.close()


async def test_google_quota_fallback_consumes_second_send_and_does_not_retry_again(tmp_path):
    h = Harness(
        tmp_path,
        [
            [PhotoProviderError("photo_quota_exhausted", quota=True)],
            [PhotoProviderError("photo_transport_failed")],
        ],
        google=True,
    )
    try:
        photo_id = await h.offer()
        h.owner.pull(photo_id, "pull")
        await eventually(lambda: h.photo["phase"] == "failed")
        assert [c.model for c in h.connections] == [
            "gemini-helium",
            "gemini-3.5-flash-lite",
        ]
        assert h.owner.request_starts == 2
        assert h.photo["attempt_id"] == 2
        assert len(h.prepares) == 1
        assert h.photo["expected_file_id"] == ["1", "2"]
        assert all(
            snapshot["photo"]["expected_file_id"] == ["1", "2"]
            for snapshot in h.snapshots
            if snapshot["photo"] is not None
        )
        assert h.prepares[0][3] == (1, 2)
    finally:
        await h.owner.close()


async def test_partial_failure_clears_attempt_and_does_not_switch_model(tmp_path):
    second = asyncio.Event()
    first_text = block("old", "old translated", google=True)
    h = Harness(
        tmp_path,
        [
            [first_text, PhotoProviderError("photo_provider_unavailable")],
            [
                second,
                block("new", "new translated", google=True),
                PhotoStreamCompleted({}, "gemini-helium"),
            ],
        ],
        google=True,
    )
    try:
        photo_id = await h.offer()
        h.owner.pull(photo_id, "pull")
        await eventually(lambda: h.photo["attempt_id"] == 2)
        assert h.photo["blocks"] == []
        assert h.photo["preparations"] == []
        assert [c.model for c in h.connections] == ["gemini-helium"] * 2
        assert any(
            s["photo"] and s["photo"]["attempt_id"] == 1 and s["photo"]["blocks"]
            for s in h.snapshots
        )
        second.set()
        await eventually(lambda: h.photo["phase"] == "completed")
        assert [b["source"] for b in h.photo["blocks"]] == ["new"]
    finally:
        await h.owner.close()


async def test_helium_preopen_failure_switches_and_records_primary_model(tmp_path):
    done = [block(google=True), PhotoStreamCompleted({}, "gemini-3.5-flash-lite")]
    h = Harness(tmp_path, [], google=True)
    usage = HeliumQuota()
    primary = Connection(
        "gemini-helium",
        [],
        google=True,
        preopen_error=PhotoProviderError("photo_quota_exhausted", quota=True),
    )
    fallback = Connection("gemini-3.5-flash-lite", done, google=True)
    connections = iter((primary, fallback))

    def connect(model):
        connection = next(connections)
        assert connection.model == model
        h.connections.append(connection)
        return connection

    h.route = PhotoRoute("google", connect, usage, "gemini-3.5-flash-lite")
    try:
        h.owner.pull(await h.offer(), "pull")
        await eventually(lambda: h.photo["phase"] == "completed")
        assert [c.model for c in h.connections] == ["gemini-helium", "gemini-3.5-flash-lite"]
        assert not any(stage == "failed" for stage, _ in h.measurements)
        assert usage.remaining == 0
    finally:
        await h.owner.close()


async def test_helium_preopen_failure_records_primary_model_diagnostic(tmp_path):
    h = Harness(tmp_path, [], google=True)
    error = PhotoProviderError("photo_authentication_failed", retryable=False)

    def connect(model):
        connection = Connection("gemini-helium", [], google=True, preopen_error=error)
        h.connections.append(connection)
        return connection

    h.route = PhotoRoute("google", connect, HeliumQuota(), "gemini-3.5-flash-lite")
    try:
        h.owner.pull(await h.offer(), "pull")
        await eventually(lambda: h.photo["phase"] == "failed")
        assert any(
            stage == "failed" and fields.get("model") == "gemini-helium"
            for stage, fields in h.measurements
        )
    finally:
        await h.owner.close()


async def test_preparation_failure_records_primary_model_diagnostic(tmp_path):
    async def fail_prepare(*args, **kwargs):
        raise RuntimeError("private")

    done = [block(google=True), PhotoStreamCompleted({}, "gemini-helium")]
    h = Harness(tmp_path, [done], google=True, prepare=fail_prepare)
    try:
        h.owner.pull(await h.offer(), "pull")
        await eventually(lambda: h.photo["phase"] == "failed")
        assert any(
            stage == "failed" and fields.get("model") == "gemini-helium"
            for stage, fields in h.measurements
        )
    finally:
        await h.owner.close()


@pytest.mark.parametrize("model", ["gpt-6-luna", "gemini-3.5-flash-lite"])
@pytest.mark.parametrize("quota", [True, False])
async def test_helium_fallback_switches_parser_and_only_quota_skips_next_primary(
    tmp_path, model, quota
):
    code = "photo_quota_exhausted" if quota else "photo_provider_unavailable"
    success = [block(google=model != "gpt-6-luna"), PhotoStreamCompleted({}, model)]
    h = Harness(
        tmp_path,
        [
            [
                PhotoTextDelta('{"blocks":[{"box_2d":[1,2,20,30],'),
                PhotoProviderError(code, quota=quota),
            ],
            success,
            success if quota else [block(google=True), PhotoStreamCompleted({}, "gemini-helium")],
        ],
        google=True,
    )
    usage = HeliumQuota()
    h.route = PhotoRoute("google", h.connect, usage, model)
    try:
        h.owner.pull(await h.offer(), "pull")
        await eventually(lambda: h.photo["phase"] == "completed")
        assert h.owner.request_starts == 2
        assert h.photo["blocks"][0]["translation"] == "translated"
        assert usage.remaining == (0 if quota else 19)
        h.owner.pull(await h.offer(), "second")
        await eventually(lambda: h.photo["phase"] == "completed")
        assert [c.model for c in h.connections] == [
            "gemini-helium",
            model,
            model if quota else "gemini-helium",
        ]
    finally:
        await h.owner.close()


@pytest.mark.parametrize(("month", "hour"), [(1, 8), (7, 7)])
async def test_helium_twentieth_send_persists_and_resets_at_pacific_midnight(tmp_path, month, hour):
    now = datetime(2026, month, 5, hour - 1, 59, 59, tzinfo=timezone.utc)

    def today():
        return now.astimezone(ZoneInfo("America/Los_Angeles")).date()

    path = tmp_path / "usage.json"
    usage = HeliumQuota(path, today=today)
    for _ in range(19):
        await usage.record(today())
    done = [block(google=True), PhotoStreamCompleted({}, "gemini-helium")]
    h = Harness(
        tmp_path,
        [
            done,
            [PhotoProviderError("photo_allowance_exhausted", retryable=False, retry_after=86400)],
            done,
        ],
        google=True,
    )

    async def not_limited():
        return False

    h.route = PhotoRoute("google", h.connect, usage, "gpt-6-luna", not_limited)
    try:
        first = await h.offer()
        assert usage.remaining == 1
        h.owner.pull(first, "pull")
        await eventually(lambda: h.photo["phase"] == "completed")
        restored = HeliumQuota(path, today=today)
        assert restored.remaining == 0
        h.route = PhotoRoute("google", h.connect, restored, "gpt-6-luna", not_limited)
        h.owner.pull(await h.offer(), "direct")
        await eventually(lambda: h.photo["phase"] == "failed")
        assert h.owner.request_starts == 1
        assert h.photo["failure_code"] == "photo_allowance_exhausted"
        assert await h.owner.captured(capture(Path("capture.png")))
        assert h.photo["phase"] == "limited"
        assert not h.owner.pull(h.photo["photo_id"], "limited")
        yesterday = today()
        now = datetime(2026, month, 5, hour, tzinfo=timezone.utc)
        await restored.record(yesterday, exhausted=True)
        assert restored.remaining == 20
        h.owner.pull(await h.offer(), "reset")
        await eventually(lambda: h.photo["phase"] == "completed")
        assert [c.model for c in h.connections] == ["gemini-helium", "gpt-6-luna", "gemini-helium"]
        assert restored.remaining == 19
    finally:
        await h.owner.close()


async def test_quota_after_first_block_neither_switches_nor_resends_exhausted_helium(tmp_path):
    h = Harness(
        tmp_path,
        [[block(google=True), PhotoProviderError("photo_quota_exhausted", quota=True)]],
        google=True,
    )
    try:
        h.owner.pull(await h.offer(), "pull")
        await eventually(lambda: h.photo["phase"] == "failed")
        assert h.route.helium.remaining == 0
        assert [c.model for c in h.connections] == ["gemini-helium"]
    finally:
        await h.owner.close()


@pytest.mark.parametrize("code", ["photo_authentication_failed", "photo_usage_limit"])
async def test_nonretryable_failures_immediately_fail_with_safe_diagnostics(tmp_path, code):
    h = Harness(tmp_path, [[PhotoProviderError(code, retryable=False)]])
    try:
        photo_id = await h.offer()
        h.owner.pull(photo_id, "pull")
        await eventually(lambda: h.photo["phase"] == "failed")
        assert h.owner.request_starts == 1
        assert h.photo["failure_code"] == code
        assert all(
            "capture.png" not in str(item) and "jpeg" not in str(item) for item in h.measurements
        )
    finally:
        await h.owner.close()


async def test_allowance_exhaustion_disables_later_offers_until_reset_without_requests(tmp_path):
    h = Harness(
        tmp_path,
        [
            [PhotoProviderError("photo_allowance_exhausted", retryable=False, retry_after=60)],
            [block(), PhotoStreamCompleted({}, "gpt-6-luna")],
        ],
    )
    try:
        photo_id = await h.offer()
        assert h.owner.pull(photo_id, "pull")
        await eventually(lambda: h.photo["phase"] == "failed")
        assert h.photo["failure_code"] == "photo_allowance_exhausted"
        assert h.owner.request_starts == 1
        h.time = 30
        assert await h.owner.captured(capture(Path("capture.png"), h.time))
        limited_id = h.photo["photo_id"]
        assert limited_id != photo_id
        assert h.photo["phase"] == "limited"
        assert not h.photo["offer_open"]
        assert not h.owner.pull(limited_id, "pull-limited")
        assert not h.photo["visible"]
        assert h.photo["attempt_id"] == 0
        assert len(h.connections) == 1
        h.time = 40
        await h.owner.refresh(h.route)
        assert h.photo["phase"] == "expired"
        h.time = 61
        renewed_id = await h.offer()
        assert h.photo["phase"] == "offer"
        assert h.owner.pull(renewed_id, "pull-renewed")
        await eventually(lambda: h.photo["phase"] == "completed")
        assert len(h.connections) == 2
    finally:
        await h.owner.close()


async def test_debug_limited_disables_new_offers_until_turned_off(tmp_path):
    h = Harness(tmp_path, [[block(), PhotoStreamCompleted({}, "gpt-6-luna")]])
    try:
        h.owner.debug_limited = True
        assert await h.owner.captured(capture(Path("capture.png"), h.time))
        limited_id = h.photo["photo_id"]
        assert h.photo["phase"] == "limited"
        assert not h.photo["offer_open"]
        assert not h.owner.pull(limited_id, "pull-limited")
        assert h.connections == []
        h.owner.debug_limited = False
        renewed_id = await h.offer()
        assert h.photo["phase"] == "offer"
        assert h.owner.pull(renewed_id, "pull-renewed")
        await eventually(lambda: h.photo["phase"] == "completed")
    finally:
        await h.owner.close()


async def test_allowance_exhaustion_is_scoped_to_its_route(tmp_path):
    h = Harness(
        tmp_path,
        [
            [PhotoProviderError("photo_allowance_exhausted", retryable=False, retry_after=60)],
            [block(), PhotoStreamCompleted({}, "gpt-6-luna")],
        ],
    )
    try:
        h.owner.pull(await h.offer(), "pull")
        await eventually(lambda: h.photo["phase"] == "failed")
        h.route = PhotoRoute("own-key", h.connect)
        other_id = await h.offer()
        assert h.photo["phase"] == "offer"
        assert h.owner.pull(other_id, "pull-other")
        await eventually(lambda: h.photo["phase"] == "completed")
    finally:
        await h.owner.close()


@pytest.mark.parametrize("code", ["photo_quota_exhausted", "photo_usage_limit"])
async def test_other_rate_limits_fail_only_the_current_photo(tmp_path, code):
    h = Harness(
        tmp_path,
        [
            [PhotoProviderError(code, retryable=False, quota=True)],
            [block(), PhotoStreamCompleted({}, "gpt-6-luna")],
        ],
    )
    try:
        h.owner.pull(await h.offer(), "pull")
        await eventually(lambda: h.photo["phase"] == "failed")
        next_id = await h.offer()
        assert h.photo["phase"] == "offer"
        assert h.owner.pull(next_id, "pull-next")
        await eventually(lambda: h.photo["phase"] == "completed")
    finally:
        await h.owner.close()


async def test_haptic_requires_draw_and_is_not_replayed_after_reopen_or_recovery(tmp_path):
    h = Harness(
        tmp_path,
        [
            [block(), PhotoStreamCompleted({}, "gpt-6-luna")],
            [block(), PhotoStreamCompleted({}, "gpt-6-luna")],
        ],
    )
    try:
        h.owner.renderer_changed(1)
        photo_id = await h.offer()
        h.owner.pull(photo_id, "pull")
        assert h.owner.first_block_drawn(photo_id, 1, 0, 1) is None
        await eventually(lambda: h.photo["phase"] == "completed")
        assert h.owner.first_block_drawn(photo_id, 1, 0, 2) is None
        assert h.owner.first_block_drawn(photo_id, 1, 1, 1) is None
        assert h.owner.first_block_drawn(photo_id, 1, 0, 1)["type"] == "photo_haptic"
        h.owner.hidden(photo_id)
        h.owner.pull(photo_id, "reopen")
        assert h.owner.first_block_drawn(photo_id, 1, 0, 1) is None
        h.owner.renderer_changed(2)
        assert h.owner.first_block_drawn(photo_id, 1, 0, 2) is None
        new_id = await h.offer()
        h.owner.pull(new_id, "pull-new")
        await eventually(lambda: h.photo["phase"] == "completed")
        h.owner.renderer_changed(3)
        assert h.owner.first_block_drawn(new_id, 1, 0, 3) is None
        assert h.owner.request_starts == 1
    finally:
        await h.owner.close()


async def test_renderer_recovery_keeps_inflight_photo_and_rejects_stale_draw(tmp_path):
    ready = asyncio.Event()
    h = Harness(tmp_path, [[ready, block(), PhotoStreamCompleted({}, "gpt-6-luna")]])
    try:
        h.owner.renderer_changed(1)
        photo_id = await h.offer()
        assert h.owner.first_block_drawn(photo_id, 0, 0, 1) is None
        assert h.owner.pull(photo_id, "authorize")
        await eventually(lambda: h.owner.request_starts == 1)
        h.owner.hidden(photo_id)
        assert h.owner.first_block_drawn(photo_id, 1, 0, 1) is None
        h.owner.renderer_changed(2)
        ready.set()
        await eventually(lambda: h.photo["phase"] == "completed")
        before = h.photo
        assert not before["visible"] and not before["first_block_drawn"]
        assert [item["translation"] for item in before["blocks"]] == ["translated"]
        assert h.owner.first_block_drawn("stale-photo", 1, 0, 2) is None
        assert h.owner.first_block_drawn(photo_id, 0, 0, 2) is None
        assert h.owner.first_block_drawn(photo_id, 1, 1, 2) is None
        assert h.owner.first_block_drawn(photo_id, 1, 0, 1) is None
        assert h.photo == before
        assert h.owner.first_block_drawn(photo_id, 1, 0, 2) == {
            "type": "photo_haptic",
            "photo_id": photo_id,
            "attempt_id": 1,
            "block_id": 0,
        }
        assert h.photo == {**before, "first_block_drawn": True}
        assert h.owner.first_block_drawn(photo_id, 1, 0, 2) is None
        assert h.owner.pull(photo_id, "full-pull")
        h.owner.hidden(photo_id)
        assert h.owner.pull(photo_id, "reopen")
        assert h.owner.first_block_drawn(photo_id, 1, 0, 2) is None
        h.owner.renderer_changed(3)
        assert h.owner.first_block_drawn(photo_id, 1, 0, 3) is None
        assert len(h.prepares) == h.owner.request_starts == h.connections[0].starts == 1
    finally:
        ready.set()
        await h.owner.close()


async def test_replaced_preparation_drains_and_cannot_publish_stale_image(tmp_path):
    started = asyncio.Event()
    finish = asyncio.Event()
    drained = asyncio.Event()

    async def prepare(photo_id, attempt_id, source, directory, **kwargs):
        started.set()
        try:
            await finish.wait()
        except asyncio.CancelledError:
            await finish.wait()
        snapshot = directory / "source.png"
        snapshot.write_bytes(b"old")
        drained.set()
        return PreparedPhoto("jpeg", snapshot, 1280, 720, 1, 0, 0, 1)

    h = Harness(tmp_path, [[], []], prepare=prepare)
    try:
        old_id = await h.offer()
        h.owner.pull(old_id, "old-pull")
        await started.wait()
        new_id = await h.offer()
        assert old_id != new_id
        assert not h.owner.pull(old_id, "stale")
        finish.set()
        await drained.wait()
        await eventually(lambda: h.connections[0].closed)
        await h.owner.refresh(h.route)
        assert h.photo["photo_id"] == new_id
        assert h.photo["image"] is None
        assert h.owner.request_starts == 0
    finally:
        finish.set()
        await h.owner.close()
    assert list(tmp_path.iterdir()) == []


async def test_route_revocation_suppresses_offer_and_cancels_active_request(tmp_path):
    gate = asyncio.Event()
    h = Harness(tmp_path, [[gate]])
    try:
        photo_id = await h.offer()
        h.owner.pull(photo_id, "pull")
        await eventually(lambda: h.owner.request_starts == 1)
        h.route = None
        await h.owner.refresh(None)
        assert h.photo is None
        await eventually(lambda: h.connections[0].closed)
        assert not await h.owner.captured(capture(Path("unsupported.png")))
        assert h.photo is None
    finally:
        await h.owner.close()


async def test_every_block_accumulates_and_stage_timing_starts_at_send_not_pull(tmp_path):
    bbox = asyncio.Event()
    source = asyncio.Event()
    complete = asyncio.Event()
    h = Harness(
        tmp_path,
        [
            [
                bbox,
                PhotoTextDelta('{"blocks":[{"bbox":[0,0,100,100],'),
                source,
                PhotoTextDelta('"source":"one\\ntwo",'),
                complete,
                PhotoTextDelta(
                    '"layout":"center","font":"hand","translation":"translated"},'
                    '{"bbox":[100,100,200,200],"source":"second","translation":"second translated"}]}'
                ),
                PhotoStreamCompleted({}, "gpt-6-luna"),
            ]
        ],
    )
    try:
        photo_id = await h.offer()
        h.time = 8
        h.owner.pull(photo_id, "pull")
        await eventually(lambda: h.owner.request_starts == 1)
        h.time = 11
        bbox.set()
        await eventually(lambda: len(h.photo["preparations"]) == 1)
        assert h.photo["preparations"][0]["source_line_count"] is None
        assert h.photo["blocks"] == []
        source.set()
        await eventually(lambda: h.photo["preparations"][0]["source_line_count"] == 2)
        assert h.photo["blocks"] == []
        h.time = 12
        complete.set()
        await eventually(lambda: h.photo["phase"] == "completed")
        assert [b["block_id"] for b in h.photo["blocks"]] == [0, 1]
        assert h.photo["blocks"][0]["layout"] == "center"
        assert h.photo["blocks"][0]["font"] == "hand"
        assert "font" not in h.photo["blocks"][1]
        assert "layout" not in h.photo["blocks"][1]
        assert (
            next(fields["duration_ms"] for stage, fields in h.measurements if stage == "ttft")
            == 3000
        )
        assert (
            next(
                fields["duration_ms"] for stage, fields in h.measurements if stage == "first_block"
            )
            == 4000
        )
        assert not any(stage == "first_display" for stage, _ in h.measurements)
        h.time = 14
        assert h.owner.first_block_drawn(photo_id, 1, 0, 0) is not None
        display = [fields for stage, fields in h.measurements if stage == "first_display"]
        assert display[0]["request_elapsed_ms"] == 6000
        assert h.owner.first_block_drawn(photo_id, 1, 0, 0) is None
        assert len([stage for stage, _ in h.measurements if stage == "first_display"]) == 1
        assert (
            next(
                fields["request_elapsed_ms"] for stage, fields in h.measurements if stage == "total"
            )
            == 4000
        )
    finally:
        await h.owner.close()


async def test_preopen_failure_is_bounded_without_spending_send_budget(tmp_path):
    h = Harness(tmp_path, [[], []])
    original = h.route.connect

    def connect(model):
        connection = original(model)
        connection.preopen_error = PhotoProviderError("photo_transport_failed")
        return connection

    h.route = PhotoRoute("luna", connect)
    try:
        await h.offer()
        await eventually(lambda: h.photo["phase"] == "failed")
        assert len(h.connections) == 2
        assert h.owner.request_starts == 0
        assert h.prepares == []
        await eventually(lambda: all(connection.closed for connection in h.connections))
    finally:
        await h.owner.close()


@pytest.mark.parametrize("failed_branch", ["setup", "preparation"])
async def test_failed_prerequisite_cancels_peer_and_keeps_original_failure(tmp_path, failed_branch):
    entered = {branch: asyncio.Event() for branch in ("setup", "preparation")}
    fail = asyncio.Event()
    cancelled = asyncio.Event()
    settle = asyncio.Event()
    code = "photo_authentication_failed" if failed_branch == "setup" else "photo_preparation_failed"

    async def block_branch(branch):
        entered[branch].set()
        if branch == failed_branch:
            await fail.wait()
            raise PhotoProviderError(code, retryable=False)
        try:
            await settle.wait()
        except asyncio.CancelledError:
            cancelled.set()
            await settle.wait()

    async def prepare(photo_id, attempt_id, source, directory, **kwargs):
        snapshot = directory / "source.png"
        snapshot.write_bytes(b"immutable")
        await block_branch("preparation")
        return PreparedPhoto("jpeg", snapshot, 1280, 720, 1, 0, 0, 1)

    h = Harness(tmp_path, [[]], prepare=prepare)
    original = h.route.connect

    def connect(model):
        connection = original(model)

        async def preopen():
            connection.opened = True
            await block_branch("setup")

        connection.preopen = preopen
        return connection

    h.route = PhotoRoute("luna", connect)
    try:
        photo_id = await h.offer()
        assert h.owner.pull(photo_id, "pull")
        async with asyncio.timeout(2):
            await entered["preparation"].wait()
            fail.set()
            await cancelled.wait()
        assert h.photo["phase"] == "failed"
        assert h.photo["failure_code"] == code
        assert h.photo["image"] is None
        assert len(h.connections) == 1
        assert h.owner.request_starts == h.connections[0].starts == 0
        assert next(tmp_path.glob("*/source.png")).read_bytes() == b"immutable"
        await h.owner.refresh(None)
        assert next(tmp_path.glob("*/source.png")).exists()
        settle.set()
        await eventually(lambda: h.connections[0].closed)
        failures = [fields["failure_code"] for stage, fields in h.measurements if stage == "failed"]
        assert failures == [code]
    finally:
        settle.set()
        await h.owner.close()
    assert len(h.connections) == len(h.prepares) == 1
    assert list(tmp_path.iterdir()) == []


async def test_failed_preparation_prevents_setup_retry_after_in_progress_close(tmp_path):
    closing = asyncio.Event()
    finish_close = asyncio.Event()

    async def prepare(*args, **kwargs):
        await closing.wait()
        raise PhotoProviderError("photo_preparation_failed", retryable=False)

    h = Harness(tmp_path, [[], []], prepare=prepare)
    original = h.route.connect

    def connect(model):
        connection = original(model)
        connection.preopen_error = PhotoProviderError("photo_transport_failed")

        async def close():
            closing.set()
            await finish_close.wait()
            connection.closed = True

        connection.close = close
        return connection

    h.route = PhotoRoute("luna", connect)
    try:
        assert await h.owner.captured(capture(Path("capture.png")))
        assert h.owner.pull(h.photo["photo_id"], "pull")
        await eventually(lambda: h.photo["phase"] == "failed")
        assert h.photo["failure_code"] == "photo_preparation_failed"
        assert len(h.connections) == 1 and not h.connections[0].closed
        finish_close.set()
        await eventually(lambda: h.connections[0].closed)
        assert h.owner.request_starts == 0
    finally:
        finish_close.set()
        await h.owner.close()
    assert len(h.connections) == 1
    assert list(tmp_path.iterdir()) == []


async def test_revocation_during_final_route_lookup_cannot_upload(tmp_path):
    h = Harness(tmp_path, [[block(), PhotoStreamCompleted({}, "gpt-6-luna")]])
    checking = asyncio.Event()
    finish = asyncio.Event()
    current = True

    async def resolve():
        if any(stage == "preparation" for stage, _ in h.measurements):
            checking.set()
            await finish.wait()
        return h.route

    h.owner._resolve_route = resolve
    try:
        assert await h.owner.captured(capture(Path("capture.png")), is_current=lambda: current)
        await eventually(lambda: any(stage == "connection" for stage, _ in h.measurements))
        assert h.owner.pull(h.photo["photo_id"], "pull")
        async with asyncio.timeout(2):
            await checking.wait()
        current = False
        finish.set()
        await eventually(lambda: h.connections[0].closed)
        assert h.connections[0].starts == 0
        assert not h.photo["blocks"]
    finally:
        finish.set()
        await h.owner.close()
    assert list(tmp_path.iterdir()) == []


async def test_interrupted_luna_keeps_attempt_without_blind_paid_replay(tmp_path):
    fail = asyncio.Event()
    h = Harness(
        tmp_path,
        [
            [block(), fail, PhotoProviderError("photo_transport_failed")],
        ],
    )
    try:
        h.owner.renderer_changed(1)
        photo_id = await h.offer()
        h.owner.pull(photo_id, "pull")
        await eventually(lambda: bool(h.photo["blocks"]))
        assert h.owner.first_block_drawn(photo_id, 1, 0, 1) is not None
        fail.set()
        await eventually(lambda: h.photo["phase"] == "failed")
        assert h.photo["attempt_id"] == 1
        assert h.owner.request_starts == 1
        assert h.photo["first_block_drawn"]
        assert h.owner.first_block_drawn(photo_id, 1, 0, 1) is None
        assert h.photo["failure_code"] == "photo_transport_failed"
    finally:
        await h.owner.close()


async def test_geometry_quarantine_preserves_later_blocks_and_removes_empty_preparation(tmp_path):
    translation = asyncio.Event()
    h = Harness(
        tmp_path,
        [
            [
                PhotoTextDelta(
                    '{"blocks":[{"bbox":[51,722,271,730],"source":"outside","translation":"외부"},'
                    '{"bbox":[-1,100,100,200],"source":"edge","translation":"가장자리"},'
                    '{"bbox":[100,100,200,200],"source":"empty",'
                ),
                translation,
                PhotoTextDelta(
                    '"translation":"  "},{"bbox":[200,100,300,200],"source":"last","translation":"마지막"}]}'
                ),
                PhotoStreamCompleted({}, "gpt-6-luna"),
            ]
        ],
    )
    try:
        photo_id = await h.offer()
        h.owner.pull(photo_id, "pull")
        await eventually(
            lambda: any(
                p["block_id"] == 2 and p["source"] == "empty" for p in h.photo["preparations"]
            )
        )
        assert h.photo["excluded_blocks"] == [0]
        assert [b["block_id"] for b in h.photo["blocks"]] == [1]
        assert h.photo["blocks"][0]["bbox"] == [0, 150, 150, 300]
        assert all(
            p["block_id"] != 0
            for snapshot in h.snapshots
            if snapshot["photo"]
            for p in snapshot["photo"]["preparations"]
        )
        translation.set()
        await eventually(lambda: h.photo["phase"] == "partial")
        assert h.photo["excluded_blocks"] == [0, 2]
        assert [b["block_id"] for b in h.photo["blocks"]] == [1, 3]
        assert [p["block_id"] for p in h.photo["preparations"]] == [1, 3]
        assert h.owner.request_starts == 1
        assert h.owner.first_block_drawn(photo_id, 1, 0, 0) is None
        assert h.owner.first_block_drawn(photo_id, 1, 1, 0) is not None
        h.owner.hidden(photo_id)
        assert h.owner.pull(photo_id, "reopen")
        assert h.owner.request_starts == 1
        result = next(fields for stage, fields in h.measurements if stage == "result")
        assert (result["output_blocks"], result["corrected_blocks"], result["excluded_blocks"]) == (
            2,
            1,
            2,
        )
    finally:
        translation.set()
        await h.owner.close()


@pytest.mark.parametrize("google", [False, True])
@pytest.mark.parametrize(
    "boxes, source, translation, phase, failure",
    [
        ([], "source", "translated", "no_text", None),
        ([[-1, 100, 100, 200]], "source", "translated", "completed_corrected", None),
        ([[100, 100, 100, 200]], "source", "translated", "failed", "photo_no_usable_blocks"),
        ([[100, 100, 200, 200]], "  ", "translated", "failed", "photo_no_usable_blocks"),
        ([[100, 100, 200, 200]], "source", "  ", "failed", "photo_no_usable_blocks"),
    ],
)
async def test_photo_result_distinguishes_correction_empty_and_rejected_output(
    tmp_path, google, boxes, source, translation, phase, failure
):
    document = {
        "blocks": [
            {"box_2d" if google else "bbox": box, "source": source, "translation": translation}
            for box in boxes
        ]
    }
    h = Harness(
        tmp_path,
        [[PhotoTextDelta(json.dumps(document)), PhotoStreamCompleted({}, "model")]],
        google=google,
    )
    try:
        photo_id = await h.offer()
        h.owner.pull(photo_id, "pull")
        await eventually(lambda: h.photo["phase"] == phase)
        assert h.photo["failure_code"] == failure
        assert h.owner.request_starts == 1
        assert len(h.connections) == 1
        assert h.photo["excluded_blocks"] == ([0] if failure else [])
        if failure:
            assert h.photo["preparations"] == []
            assert h.photo["blocks"] == []
    finally:
        await h.owner.close()


@pytest.mark.parametrize("google", [False, True])
async def test_truncated_structure_keeps_accepted_blocks_without_retry_or_pending_erase(
    tmp_path, google
):
    field = "box_2d" if google else "bbox"
    text = (
        '{"blocks":[{"' + field + '":[0,0,100,100],"source":"one","translation":"하나"},'
        '{"' + field + '":[100,100,200,200],"source":"unfinished"'
    )
    h = Harness(
        tmp_path, [[PhotoTextDelta(text), PhotoStreamCompleted({}, "model")]], google=google
    )
    try:
        photo_id = await h.offer()
        h.owner.pull(photo_id, "pull")
        await eventually(lambda: h.photo["phase"] == "failed")
        assert h.photo["failure_code"] == "photo_parse_failed"
        assert [b["block_id"] for b in h.photo["blocks"]] == [0]
        assert [p["block_id"] for p in h.photo["preparations"]] == [0]
        assert h.photo["excluded_blocks"] == [1]
        assert h.owner.request_starts == 1
        assert len(h.connections) == 1
    finally:
        await h.owner.close()


async def test_deadlines_are_capture_relative_and_only_offers_use_ten_seconds(tmp_path):
    h = Harness(tmp_path, [[], []])
    try:
        h.time = 8
        assert await h.owner.captured(capture(Path("earlier.png"), 0))
        assert h.owner.refresh_delay == 2
        h.time = 10
        await h.owner.refresh(h.route)
        assert h.photo["phase"] == "expired"
        assert h.owner.refresh_delay == 590
        h.time = 20
        photo_id = await h.offer()
        assert h.owner.pull(photo_id, "accepted")
        assert h.owner.refresh_delay == 600
        h.time = 25
        assert h.owner.refresh_delay == 595
        await h.owner.refresh(None)
        assert h.owner.refresh_delay is None
    finally:
        await h.owner.close()


async def test_stale_capture_and_revoked_generation_do_not_resolve_or_replace(tmp_path):
    h = Harness(tmp_path, [[]])
    try:
        photo_id = await h.offer()
        calls = 0

        async def resolve():
            nonlocal calls
            calls += 1
            return h.route

        h.owner._resolve_route = resolve
        h.time = 10
        assert not await h.owner.captured(capture(Path("stale.png"), 0))
        assert not await h.owner.captured(
            capture(Path("revoked.png"), 10), is_current=lambda: False
        )
        assert calls == 0
        assert h.photo["photo_id"] == photo_id
    finally:
        await h.owner.close()


async def test_reordered_capture_resolution_cannot_replace_newer_offer(tmp_path):
    h = Harness(tmp_path, [[]])
    first_entered = asyncio.Event()
    first_finish = asyncio.Event()
    calls = 0

    async def resolve():
        nonlocal calls
        calls += 1
        if calls == 1:
            first_entered.set()
            await first_finish.wait()
        return h.route

    h.owner._resolve_route = resolve
    first = asyncio.create_task(h.owner.captured(capture(Path("first.png"))))
    try:
        await first_entered.wait()
        assert await h.owner.captured(capture(Path("second.png")))
        first_finish.set()
        assert not await first
        assert h.photo["path"] == "second.png"
    finally:
        first_finish.set()
        await first
        await h.owner.close()


async def test_revoked_capture_generation_blocks_pull_and_provider_work(tmp_path):
    h = Harness(tmp_path, [[]])
    current = True
    try:
        assert await h.owner.captured(capture(Path("capture.png")), is_current=lambda: current)
        photo_id = h.photo["photo_id"]
        current = False
        assert not h.owner.pull(photo_id, "revoked")
        await eventually(lambda: h.owner._current.task.done())
        assert h.prepares == []
        assert h.owner.request_starts == 0
    finally:
        await h.owner.close()


async def test_retired_task_settlement_notifies_cleanup_without_repeated_refresh(tmp_path):
    entered = asyncio.Event()
    finish = asyncio.Event()

    async def prepare(photo_id, attempt_id, source, directory, **kwargs):
        entered.set()
        try:
            await finish.wait()
        except asyncio.CancelledError:
            await finish.wait()
        snapshot = directory / "source.png"
        snapshot.write_bytes(b"retired")
        return PreparedPhoto("jpeg", snapshot, 100, 100, 1, 0, 0, 1)

    h = Harness(tmp_path, [[]], prepare=prepare)
    try:
        photo_id = await h.offer()
        assert h.owner.pull(photo_id, "pull")
        await entered.wait()
        await h.owner.refresh(None)
        assert h.photo is None
        await h.owner.wait_changed()
        settled = asyncio.create_task(h.owner.wait_changed())
        finish.set()
        await settled
        await eventually(lambda: h.owner._retired[0].task.done())
        await h.owner.refresh(None)
        assert h.owner._retired == []
        assert list(tmp_path.iterdir()) == []
    finally:
        finish.set()
        await h.owner.close()


async def test_cancelled_cleanup_waiter_does_not_duplicate_release_or_leak_tasks(tmp_path):
    entered = asyncio.Event()
    finish = asyncio.Event()
    discarded = []

    async def discard(photo_capture):
        discarded.append(photo_capture)
        entered.set()
        await finish.wait()

    h = Harness(tmp_path, [[block(), PhotoStreamCompleted({}, "gpt-6-luna")]], discard=discard)
    try:
        photo_id = await h.offer()
        assert h.owner.pull(photo_id, "pull")
        await eventually(lambda: h.photo["phase"] == "completed")
        await eventually(lambda: h.owner._current.task.done())
        h.time = 600
        releasing = asyncio.create_task(h.owner.refresh(h.route))
        await entered.wait()
        releasing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await releasing
        resumed = asyncio.create_task(h.owner.refresh(h.route))
        closing = asyncio.create_task(h.owner.close())
        finish.set()
        await asyncio.gather(resumed, closing)
        assert len(discarded) == 1
        assert h.owner._retired == []
        assert h.owner._scope.active_task_names == ()
        assert h.owner._release_scope.active_task_names == ()
        assert list(tmp_path.iterdir()) == []
    finally:
        finish.set()
        await h.owner.close()


async def test_failed_directory_cleanup_retains_resource_and_surfaces_on_close(
    tmp_path, monkeypatch
):
    h = Harness(tmp_path, [[block(), PhotoStreamCompleted({}, "gpt-6-luna")]])
    photo = None
    original_cleanup = None
    attempts = []

    def failing_cleanup():
        attempts.append(1)
        raise OSError("temporary directory still in use")

    try:
        photo_id = await h.offer()
        assert h.owner.pull(photo_id, "pull")
        await eventually(lambda: h.photo["phase"] == "completed")
        photo = h.owner._current
        await eventually(lambda: photo.task.done())
        directory = photo.directory
        original_cleanup = directory.cleanup
        monkeypatch.setattr(directory, "cleanup", failing_cleanup)
        h.time = 600
        with pytest.raises(OSError, match="temporary directory still in use"):
            await h.owner.refresh(h.route)
        assert h.owner._retired == [photo]
        assert photo.directory is directory
        with pytest.raises(OSError, match="temporary directory still in use"):
            await h.owner.refresh(h.route)
        assert attempts == [1]
        with pytest.raises(OSError, match="temporary directory still in use"):
            await h.owner.close()
        assert h.owner._retired == [photo]
        assert photo.directory is directory
        assert h.owner._scope.active_task_names == ()
        assert h.owner._release_scope.active_task_names == ()
        assert attempts == [1]
    finally:
        if original_cleanup is not None:
            await asyncio.to_thread(original_cleanup)
        if photo is None:
            await h.owner.close()
