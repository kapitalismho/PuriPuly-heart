from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any
from uuid import uuid4

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosedError

from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.overlay.bridge import OverlayBridge
from puripuly_heart.core.overlay.diagnostics import OverlayDiagnosticsRecorder
from puripuly_heart.core.overlay.manifest import (
    OVERLAY_CONTRACT_VERSION,
    OVERLAY_EXECUTION_CONTRACT,
    OVERLAY_NATIVE_RETRY_CONTRACT,
    OVERLAY_SPEAKER_IDENTITY_CONTRACT,
)
from puripuly_heart.core.overlay.presenter import OverlayPresenter
from puripuly_heart.core.overlay.protocol import (
    NativeFreshRenderTargets,
    NativeQuietTailEpisode,
    NativeQuietTailEpisodes,
    OverlayPresentationBlock,
    OverlayPresentationCalibration,
    OverlayPresentationSnapshot,
    OverlayPrivateNotice,
)
from puripuly_heart.core.overlay.sink import OverlayEventAdapter
from puripuly_heart.core.readings import ReadingAnnotation, ReadingSpan


def _native_auth() -> str:
    return json.dumps(
        {
            "type": "auth",
            "session_token": "expected-token",
            "contract_version": OVERLAY_CONTRACT_VERSION,
            "overlay_instance_id": "overlay-test",
            "runtime_generation": 1,
            "capabilities": {
                "execution_contract": OVERLAY_EXECUTION_CONTRACT,
                "native_presentation_retry": OVERLAY_NATIVE_RETRY_CONTRACT,
                "speaker_identity_presentation": OVERLAY_SPEAKER_IDENTITY_CONTRACT,
            },
        }
    )


class _AbruptAuthenticatedConnection:
    def __init__(self) -> None:
        self.sent_payloads: list[dict[str, object]] = []
        self.closed = False

    async def recv(self) -> str:
        return json.dumps({"type": "auth", "session_token": "expected-token"})

    async def send(self, payload: str) -> None:
        self.sent_payloads.append(json.loads(payload))

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        raise ConnectionClosedError(None, None)

    async def close(self) -> None:
        self.closed = True


class _BlockingInitialSnapshotConnection:
    def __init__(self) -> None:
        self.sent_payloads: list[dict[str, object]] = []
        self.closed = False
        self.initial_send_started = asyncio.Event()
        self.release_initial_send = asyncio.Event()
        self.allow_disconnect = asyncio.Event()

    async def recv(self) -> str:
        return json.dumps({"type": "auth", "session_token": "expected-token"})

    async def send(self, payload: str) -> None:
        message = json.loads(payload)
        if (
            message.get("type") == "snapshot"
            and message.get("payload", {}).get("revision") == 0
            and not self.initial_send_started.is_set()
        ):
            self.initial_send_started.set()
            await self.release_initial_send.wait()
        self.sent_payloads.append(message)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        await self.allow_disconnect.wait()
        raise ConnectionClosedError(None, None)

    async def close(self) -> None:
        self.closed = True


class _FailingSendConnection:
    def __init__(self) -> None:
        self.close_calls = 0

    async def send(self, payload: str) -> None:
        _ = payload
        raise RuntimeError("boom")

    async def close(self) -> None:
        self.close_calls += 1


class _RecordingSendConnection:
    def __init__(self) -> None:
        self.sent_payloads: list[dict[str, object]] = []

    async def send(self, payload: str) -> None:
        self.sent_payloads.append(json.loads(payload))

    async def close(self) -> None:
        return None


class _BlockingSendConnection(_RecordingSendConnection):
    def __init__(self) -> None:
        super().__init__()
        self.send_started = asyncio.Event()
        self.release_send = asyncio.Event()

    async def send(self, payload: str) -> None:
        self.send_started.set()
        await self.release_send.wait()
        await super().send(payload)


async def _wait_until(condition) -> None:
    async def poll() -> None:
        while not condition():
            await asyncio.sleep(0)

    await asyncio.wait_for(poll(), timeout=10)


def _coalescing_snapshot(
    *,
    revision: int,
    peer_session_scope: str | None,
    self_session_scope: str | None,
) -> OverlayPresentationSnapshot:
    return OverlayPresentationSnapshot(
        revision=revision,
        calibration=OverlayPresentationCalibration(),
        blocks=[
            OverlayPresentationBlock(
                id="peer:refresh-turn",
                occupant_key="peer:refresh-turn",
                appearance_seq=1,
                channel="peer",
                block_variant="finalized",
                primary_text="peer translated text",
                secondary_text="peer source text",
                secondary_enabled=True,
                update_id="peer-refresh-update",
                session_scope=peer_session_scope,
            ),
            OverlayPresentationBlock(
                id="self:refresh-turn",
                occupant_key="self:refresh-turn",
                appearance_seq=2,
                channel="self",
                block_variant="finalized",
                primary_text="self source text",
                secondary_text="",
                secondary_enabled=True,
                session_scope=self_session_scope,
            ),
        ],
    )


@pytest.mark.asyncio
async def test_overlay_bridge_stop_bounds_and_tracks_failed_connection_close() -> None:
    class FailingOnceCloseConnection:
        def __init__(self) -> None:
            self.close_calls = 0

        async def close(self) -> None:
            self.close_calls += 1
            if self.close_calls == 1:
                raise RuntimeError("connection close failed")

    bridge = OverlayBridge(session_token="expected-token")
    connection = FailingOnceCloseConnection()
    bridge._authenticated_connections.add(connection)

    with pytest.raises(ExceptionGroup, match="OverlayBridge stop failed"):
        await bridge.stop()

    assert connection not in bridge._authenticated_connections
    assert connection in bridge._unresolved_connections

    with pytest.raises(ExceptionGroup, match="OverlayBridge stop failed"):
        await bridge.stop()

    assert connection.close_calls == 1
    assert connection in bridge._unresolved_connections


@pytest.mark.asyncio
async def test_overlay_bridge_stop_clears_server_state_when_wait_closed_fails() -> None:
    class FailingServer:
        def __init__(self) -> None:
            self.close_calls = 0
            self.wait_closed_calls = 0

        def close(self) -> None:
            self.close_calls += 1

        async def wait_closed(self) -> None:
            self.wait_closed_calls += 1
            raise RuntimeError("server close failed")

    bridge = OverlayBridge(session_token="expected-token")
    server = FailingServer()
    bridge._server = server
    bridge.url = "ws://127.0.0.1:9999"
    bridge._session_health.token_consumed = True
    await bridge.messages.put({"type": "pending"})

    with pytest.raises(ExceptionGroup, match="OverlayBridge stop failed"):
        await bridge.stop()

    assert server.close_calls == 1
    assert server.wait_closed_calls == 1
    assert bridge._server is None
    assert bridge.url == ""
    assert bridge._session_health.token_consumed is False
    assert bridge.messages.empty()


@pytest.mark.asyncio
async def test_overlay_bridge_requires_session_token() -> None:
    bridge = OverlayBridge(session_token="expected-token")
    await bridge.start()

    try:
        async with connect(bridge.url) as ws:
            await ws.send(json.dumps({"type": "auth", "session_token": "wrong-token"}))
            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5))
    finally:
        await bridge.stop()

    assert message["type"] == "auth_error"


@pytest.mark.asyncio
@pytest.mark.parametrize("authenticated", [False, True])
async def test_overlay_bridge_rejects_unfinished_excessive_fragments_and_recovers(
    tmp_path, authenticated: bool
) -> None:
    diagnostics = OverlayDiagnosticsRecorder(
        overlay_instance_id="overlay-test", diagnostics_dir=tmp_path, capture_measurements=True
    )
    bridge = OverlayBridge(
        session_token="expected-token",
        overlay_instance_id="overlay-test",
        diagnostics=diagnostics,
    )
    await bridge.start()
    release_final_fragment = asyncio.Event()

    async def unfinished_message() -> AsyncIterator[str]:
        for _ in range(4097):
            yield ""
        await release_final_fragment.wait()
        yield _native_auth()

    try:
        async with connect(
            bridge.url, proxy=None, compression=None, ping_interval=None, close_timeout=1
        ) as ws:
            if authenticated:
                await ws.send(_native_auth())
                snapshot = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                assert snapshot["type"] == "snapshot"
            sender = asyncio.create_task(ws.send(unfinished_message()))
            try:
                with pytest.raises(ConnectionClosedError) as caught:
                    await asyncio.wait_for(ws.recv(), timeout=2.0)
                assert caught.value.rcvd is not None
                assert caught.value.rcvd.code == 1009
                assert caught.value.rcvd.reason == "too many fragments"
                assert not release_final_fragment.is_set()
            finally:
                release_final_fragment.set()
                await asyncio.wait_for(asyncio.gather(sender, return_exceptions=True), timeout=2.0)

        await _wait_until(
            lambda: any(
                event["event"] == "connection_closed" for event in diagnostics.bridge_events
            )
        )
        closed = next(
            event for event in diagnostics.bridge_events if event["event"] == "connection_closed"
        )
        assert closed["authenticated"] is authenticated
        assert (
            any(event["event"] == "connection_authenticated" for event in diagnostics.bridge_events)
            is authenticated
        )
        assert not bridge._session_health.token_consumed
        assert not bridge._authenticated_connections
        assert bridge.messages.empty()

        async with connect(bridge.url, proxy=None, compression=None, ping_interval=None) as ws:
            auth = _native_auth()
            await ws.send(["", auth[:20], auth[20:], ""])
            snapshot = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
            assert snapshot["type"] == "snapshot"
            message = {"type": "overlay_event", "event": "fragmented-recovery"}
            encoded = json.dumps(message)
            await ws.send(["", encoded[:10], encoded[10:], ""])
            assert await asyncio.wait_for(bridge.messages.get(), timeout=2.0) == message
    finally:
        await bridge.stop()


@pytest.mark.asyncio
async def test_overlay_bridge_accepts_auth_at_fragment_limit() -> None:
    bridge = OverlayBridge(session_token="expected-token", overlay_instance_id="overlay-test")
    await bridge.start()
    try:
        async with connect(bridge.url, proxy=None, compression=None, ping_interval=None) as ws:
            await ws.send([""] * 4094 + [_native_auth()])
            snapshot = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
            assert snapshot["type"] == "snapshot"
            assert bridge._session_health.token_consumed
    finally:
        await bridge.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("authenticated", [False, True])
async def test_overlay_bridge_preserves_fragmented_message_byte_limit(authenticated: bool) -> None:
    bridge = OverlayBridge(session_token="expected-token", overlay_instance_id="overlay-test")
    await bridge.start()
    try:
        async with connect(bridge.url, proxy=None, compression=None, ping_interval=None) as ws:
            if authenticated:
                await ws.send(_native_auth())
                snapshot = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                assert snapshot["type"] == "snapshot"
            payload = (
                json.dumps({"type": "overlay_event"}) if authenticated else _native_auth()
            ).ljust(1024 * 1024 + 1)
            await ws.send([payload[: 512 * 1024], payload[512 * 1024 :]])
            with pytest.raises(ConnectionClosedError) as caught:
                await asyncio.wait_for(ws.recv(), timeout=2.0)
            assert caught.value.rcvd is not None
            assert caught.value.rcvd.code == 1009
            assert caught.value.rcvd.reason != "too many fragments"
            assert bridge.messages.empty()
    finally:
        await bridge.stop()


@pytest.mark.asyncio
async def test_overlay_bridge_sends_authenticated_initial_snapshot() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    await bridge.start()

    try:
        async with connect(bridge.url) as ws:
            await ws.send(json.dumps({"type": "auth", "session_token": "expected-token"}))
            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5))
    finally:
        await bridge.stop()

    assert message["type"] == "snapshot"
    assert message["payload"]["revision"] == 0
    assert message["payload"]["blocks"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "with_controls", [False, True], ids=["oversized-seed", "controls-cross-limit"]
)
async def test_authenticated_seed_sheds_only_unfitting_guides_until_original_expiry(
    with_controls: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limit = 1024 * 1024
    clock = FakeClock(_now=10.0)
    epoch_ms = 1_800_000_000_000
    monkeypatch.setattr(time, "time_ns", lambda: (epoch_ms + int(clock.now() * 1000)) * 1_000_000)
    controls = [{"command": "set_interaction_mode", "mode": "locked"}] if with_controls else None
    source = ReadingSpan(0, 2, "같이", "gachi", "ko", "rr")

    def seed(extra: int) -> OverlayPresentationSnapshot:
        guided = replace(source, reading="gachi" + "a" * extra)
        return OverlayPresentationSnapshot(
            revision=7,
            blocks=[
                OverlayPresentationBlock(
                    id="peer:seed",
                    occupant_key="captured speaker",
                    appearance_seq=3,
                    channel="peer",
                    block_variant="finalized",
                    primary_text="같\n이",
                    secondary_text="学校",
                    secondary_enabled=True,
                    primary_language="ko",
                    secondary_language="ja",
                    peer_primary_is_source=True,
                    primary_reading_text="같이\r\n",
                    primary_reading_eligible=True,
                    secondary_reading_eligible=True,
                    primary_readings=ReadingAnnotation(
                        "같이\r\n", (guided, ReadingSpan(2, 4, "\r\n"))
                    ),
                    secondary_readings=ReadingAnnotation(
                        "学校", (ReadingSpan(0, 2, "学校", "がっこう", "ja", "furigana"),)
                    ),
                )
            ],
        )

    def wire_size(scene, startup_controls):
        packet = {"type": "snapshot", "payload": scene.to_dict()}
        if startup_controls is not None:
            packet["startup_runtime_controls"] = startup_controls
        return len(json.dumps(packet, ensure_ascii=False, separators=(",", ":")).encode())

    empty_controls = [] if with_controls else None
    scene = seed(limit + int(not with_controls) - wire_size(seed(0), empty_controls))
    assert wire_size(scene, empty_controls) == limit + int(not with_controls)
    assert wire_size(scene, controls) > limit
    block = scene.blocks[0]
    secondary_only = replace(scene, blocks=[replace(block, primary_readings=None)])
    bridge = OverlayBridge(
        session_token="expected-token",
        overlay_instance_id="overlay-test",
        initial_snapshot=scene,
        initial_block_expirations={block.id: 12.0},
        desktop_runtime_controls_enabled=with_controls,
        clock=clock,
    )
    if controls is not None:
        bridge.set_initial_desktop_runtime_controls(controls)

    async def first_frame(expected, expected_controls, expires_at_ms=None):
        async with connect(bridge.url, max_size=limit, compression=None, ping_interval=None) as ws:
            await ws.send(_native_auth())
            frame = await asyncio.wait_for(ws.recv(), timeout=2.0)
            assert len(frame.encode()) <= limit
            message = json.loads(frame)
            assert message["type"] == "snapshot"
            assert message.get("startup_runtime_controls") == expected_controls
            assert message.get("caption_expires_at_ms") == expires_at_ms
            assert OverlayPresentationSnapshot.from_dict(message["payload"]) == expected
        await _wait_until(lambda: not bridge._authenticated_connections)

    assert bridge.retained_scene_bytes <= limit
    await bridge.start()
    try:
        await first_frame(secondary_only, controls, [epoch_ms + 12_000])
        clock.advance(1.0)
        if with_controls:
            bridge.set_initial_desktop_runtime_controls([])
        await first_frame(
            scene if with_controls else secondary_only,
            empty_controls,
            None if with_controls else [epoch_ms + 12_000],
        )
        clock.advance(1.0)
        await first_frame(replace(scene, blocks=[]), empty_controls)
    finally:
        await bridge.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "contract_version", [OVERLAY_CONTRACT_VERSION - 1, OVERLAY_CONTRACT_VERSION + 1]
)
@pytest.mark.parametrize("desktop_runtime", [False, True])
async def test_overlay_bridge_rejects_unmatched_contract_before_sending_snapshot(
    contract_version: int,
    desktop_runtime: bool,
) -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        overlay_instance_id="overlay-test",
        runtime_generation=1,
        initial_snapshot=OverlayPresentationSnapshot(revision=1),
        desktop_runtime_controls_enabled=desktop_runtime,
    )
    auth = json.loads(_native_auth())
    auth["contract_version"] = contract_version
    await bridge.start()

    try:
        async with connect(bridge.url) as ws:
            await ws.send(json.dumps(auth))
            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5))
            await asyncio.wait_for(ws.wait_closed(), timeout=0.5)
    finally:
        await bridge.stop()

    assert message == {"type": "auth_error"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "native_retry_contract",
    [
        {"version": 1, "ownership": "exclusive"},
        {"version": 3, "ownership": "exclusive"},
        {"version": 2, "ownership": "shared"},
        {"version": 2, "ownership": "exclusive", "extension": True},
    ],
)
async def test_overlay_bridge_rejects_unmatched_native_retry_contract_before_sending_snapshot(
    native_retry_contract: dict[str, object],
) -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        overlay_instance_id="overlay-test",
        runtime_generation=1,
        initial_snapshot=OverlayPresentationSnapshot(revision=1),
    )
    auth = json.loads(_native_auth())
    auth["capabilities"]["native_presentation_retry"] = native_retry_contract
    await bridge.start()

    try:
        async with connect(bridge.url) as ws:
            await ws.send(json.dumps(auth))
            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5))
            await asyncio.wait_for(ws.wait_closed(), timeout=0.5)
    finally:
        await bridge.stop()

    assert message == {"type": "auth_error"}


@pytest.mark.asyncio
async def test_overlay_bridge_accepts_matched_native_contract_before_sending_snapshot() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        overlay_instance_id="overlay-test",
        runtime_generation=1,
        initial_snapshot=OverlayPresentationSnapshot(revision=1),
    )
    await bridge.start()

    try:
        async with connect(bridge.url) as ws:
            await ws.send(_native_auth())
            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5))
    finally:
        await bridge.stop()

    assert message["type"] == "snapshot"
    assert message["payload"]["revision"] == 1


@pytest.mark.asyncio
async def test_overlay_bridge_emits_heartbeat_after_authentication() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
        heartbeat_interval_ms=50,
    )
    await bridge.start()

    try:
        async with connect(bridge.url) as ws:
            await ws.send(json.dumps({"type": "auth", "session_token": "expected-token"}))
            await asyncio.wait_for(ws.recv(), timeout=0.5)
            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5))
    finally:
        await bridge.stop()

    assert message["type"] == "heartbeat"


@pytest.mark.asyncio
async def test_overlay_bridge_keeps_desktop_first_visible_connection_alive() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    await bridge.start()

    try:
        async with connect(bridge.url) as ws:
            await ws.send(json.dumps({"type": "auth", "session_token": "expected-token"}))
            await asyncio.wait_for(ws.recv(), timeout=0.5)
            await ws.send(
                json.dumps(
                    {
                        "type": "desktop_first_visible",
                        "overlay_instance_id": "overlay-test",
                        "generation": 1,
                    }
                )
            )
            queued = await asyncio.wait_for(bridge.messages.get(), timeout=0.5)

            assert queued["type"] == "desktop_first_visible"
            assert len(bridge._authenticated_connections) == 1
    finally:
        await bridge.stop()


@pytest.mark.asyncio
async def test_overlay_bridge_reserves_reverse_lifecycle_messages_during_diagnostic_flood() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    await bridge.start()
    try:
        async with connect(bridge.url) as ws:
            await ws.send(_native_auth())
            await asyncio.wait_for(ws.recv(), timeout=0.5)
            for sequence in range(200):
                await ws.send(json.dumps({"type": "overlay_event", "sequence": sequence}))
            await ws.send(json.dumps({"type": "startup_error", "cause": "renderer_failed"}))
            await ws.send(json.dumps({"type": "shutdown_complete", "status": "complete"}))
            await _wait_until(
                lambda: {"startup_error", "shutdown_complete"} <= set(bridge.messages._controls)
            )

            first = await asyncio.wait_for(bridge.messages.get(), timeout=0.5)
            second = await asyncio.wait_for(bridge.messages.get(), timeout=0.5)
    finally:
        await bridge.stop()

    assert [first["type"], second["type"]] == ["startup_error", "shutdown_complete"]
    assert bridge.messages.dropped_diagnostics > 0


@pytest.mark.asyncio
async def test_overlay_bridge_resets_one_time_token_after_stop_and_restart() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )

    await bridge.start()
    try:
        async with connect(bridge.url) as ws:
            await ws.send(json.dumps({"type": "auth", "session_token": "expected-token"}))
            first_message = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5))
            await ws.send(json.dumps({"type": "runtime_error", "failure_reason": "boom"}))
            queued = await asyncio.wait_for(bridge.messages.get(), timeout=0.5)
            assert queued["type"] == "runtime_error"
    finally:
        await bridge.stop()

    assert bridge.messages.empty()

    await bridge.start()
    try:
        async with connect(bridge.url) as ws:
            await ws.send(json.dumps({"type": "auth", "session_token": "expected-token"}))
            second_message = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5))
    finally:
        await bridge.stop()

    assert first_message["type"] == "snapshot"
    assert second_message["type"] == "snapshot"


@pytest.mark.asyncio
async def test_overlay_bridge_swallows_authenticated_disconnect_without_close_frame() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    connection = _AbruptAuthenticatedConnection()

    await bridge._handle_connection(connection)

    assert connection.closed is True
    assert connection.sent_payloads == [
        {
            "type": "snapshot",
            "payload": {
                "revision": 0,
                "calibration": OverlayPresentationCalibration().to_dict(),
                "blocks": [],
            },
        }
    ]
    assert bridge._authenticated_connections == set()


@pytest.mark.asyncio
async def test_overlay_bridge_broadcasts_full_snapshot_replacements() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    await bridge.start()

    try:
        async with connect(bridge.url) as ws:
            await ws.send(json.dumps({"type": "auth", "session_token": "expected-token"}))
            await asyncio.wait_for(ws.recv(), timeout=0.5)

            await bridge.replace_snapshot(
                OverlayPresentationSnapshot(
                    revision=1,
                    calibration=OverlayPresentationCalibration(distance=1.4),
                    blocks=[],
                )
            )

            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5))
    finally:
        await bridge.stop()

    assert message["type"] == "snapshot"
    assert message["payload"]["revision"] == 1
    assert message["payload"]["calibration"]["distance"] == 1.4


@pytest.mark.asyncio
async def test_overlay_bridge_coalesces_unsent_revisions_to_latest_scene() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=_coalescing_snapshot(
            revision=1,
            peer_session_scope="session:peer",
            self_session_scope=None,
        ),
    )
    connection = _RecordingSendConnection()
    bridge._authenticated_connections.add(connection)  # type: ignore[arg-type]

    await bridge.replace_snapshot(
        _coalescing_snapshot(
            revision=2,
            peer_session_scope="session:peer:translated",
            self_session_scope="session:self",
        )
    )
    await bridge.replace_snapshot(
        _coalescing_snapshot(
            revision=3,
            peer_session_scope="session:peer:retranslated",
            self_session_scope="session:self:updated",
        )
    )
    await bridge.replace_snapshot(
        _coalescing_snapshot(
            revision=4,
            peer_session_scope="session:peer",
            self_session_scope=None,
        )
    )
    await _wait_until(lambda: len(connection.sent_payloads) == 1)

    snapshot_payloads = [
        payload["payload"]
        for payload in connection.sent_payloads
        if payload.get("type") == "snapshot"
    ]
    assert [payload["revision"] for payload in snapshot_payloads] == [4]
    assert [
        (
            payload["blocks"][0]["primary_text"],
            payload["blocks"][0]["secondary_text"],
            payload["blocks"][1]["primary_text"],
        )
        for payload in snapshot_payloads
    ] == [("peer translated text", "peer source text", "self source text")]
    assert [payload["blocks"][0].get("session_scope") for payload in snapshot_payloads] == [
        "session:peer"
    ]
    assert [payload["blocks"][1].get("session_scope") for payload in snapshot_payloads] == [None]


@pytest.mark.asyncio
async def test_overlay_bridge_does_not_send_stale_initial_snapshot_after_newer_live_snapshot() -> (
    None
):
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    connection = _BlockingInitialSnapshotConnection()

    handle_task = asyncio.create_task(bridge._handle_connection(connection))
    await asyncio.wait_for(connection.initial_send_started.wait(), timeout=0.5)

    replace_task = asyncio.create_task(
        bridge.replace_snapshot(
            OverlayPresentationSnapshot(
                revision=1,
                calibration=OverlayPresentationCalibration(distance=1.6),
                blocks=[],
            )
        )
    )
    await asyncio.sleep(0)
    connection.release_initial_send.set()
    await asyncio.wait_for(replace_task, timeout=0.5)
    await _wait_until(lambda: len(connection.sent_payloads) == 2)
    connection.allow_disconnect.set()
    await handle_task

    assert [payload["payload"]["revision"] for payload in connection.sent_payloads] == [0, 1]


@pytest.mark.asyncio
async def test_overlay_bridge_ignores_stale_snapshot_replacements() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=OverlayPresentationSnapshot(
            revision=2,
            calibration=OverlayPresentationCalibration(distance=1.4),
            blocks=[],
        ),
    )

    await bridge.replace_snapshot(
        OverlayPresentationSnapshot(
            revision=1,
            calibration=OverlayPresentationCalibration(distance=1.8),
            blocks=[],
        )
    )

    assert bridge.snapshot().revision == 2
    assert bridge.snapshot().calibration.distance == 1.4


@pytest.mark.asyncio
async def test_overlay_bridge_revalidates_successor_age_after_stalled_send() -> None:
    clock = FakeClock(_now=10.0)
    bridge = OverlayBridge(session_token="expected-token", clock=clock)
    connection = _BlockingSendConnection()
    bridge._authenticated_connections.add(connection)  # type: ignore[arg-type]

    await bridge.replace_snapshot(
        OverlayPresentationSnapshot(
            revision=1,
            calibration=OverlayPresentationCalibration(),
            blocks=[
                OverlayPresentationBlock(
                    id="peer:first",
                    occupant_key="peer:first",
                    appearance_seq=1,
                    channel="peer",
                    block_variant="finalized",
                    primary_text="first",
                    secondary_text="",
                    secondary_enabled=False,
                )
            ],
        )
    )
    await connection.send_started.wait()
    await bridge.replace_snapshot(
        OverlayPresentationSnapshot(
            revision=2,
            calibration=OverlayPresentationCalibration(),
            blocks=[
                OverlayPresentationBlock(
                    id="peer:expired",
                    occupant_key="peer:expired",
                    appearance_seq=2,
                    channel="peer",
                    block_variant="finalized",
                    primary_text="expired",
                    secondary_text="",
                    secondary_enabled=False,
                )
            ],
            native_fresh_render_targets=NativeFreshRenderTargets(peer="peer:expired"),
            native_quiet_tail_episodes=NativeQuietTailEpisodes(
                peer=NativeQuietTailEpisode(phase="final", generation=1)
            ),
        ),
        block_expirations={"peer:expired": 11.0},
    )
    clock.advance(2.0)
    connection.release_send.set()
    await _wait_until(lambda: len(connection.sent_payloads) == 2)

    assert connection.sent_payloads[0]["payload"]["revision"] == 1
    assert connection.sent_payloads[1]["payload"] == {
        "revision": 2,
        "calibration": OverlayPresentationCalibration().to_dict(),
        "blocks": [],
    }
    await bridge.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("source_closed", [False, True])
async def test_delayed_renderer_replays_long_self_caption_only_while_unexpired(
    source_closed: bool,
) -> None:
    clock = FakeClock()
    bridge = OverlayBridge(
        session_token="expected-token", overlay_instance_id="overlay-test", clock=clock
    )
    expiry_waiting = asyncio.Event()

    async def hold_timer(_delay: float) -> None:
        expiry_waiting.set()
        await asyncio.Future()

    presenter = OverlayPresenter(
        calibration=OverlayCalibration(), clock=clock, bridge=bridge, sleep=hold_timer
    )
    adapter = OverlayEventAdapter(clock=clock)
    uid = uuid4()

    async def publish(revision: int, *, closed: bool) -> None:
        receipt = await presenter.emit(
            adapter.self_active_update(
                utterance_id=uid,
                occupant_key=f"self:{uid}",
                text="A complete sentence.",
                secondary_text="A translation.",
                caption_source_closed=closed,
                caption_complete=False,
                caption_revision=revision,
            )
        )
        assert receipt.outcome == "applied"
        assert [block.id for block in presenter.snapshot().blocks] == [f"self:{uid}"]

    await bridge.start()
    try:
        await publish(1, closed=False)
        clock.advance(9)
        if source_closed:
            await publish(2, closed=True)
            await asyncio.wait_for(expiry_waiting.wait(), timeout=1.0)
        clock.advance(9)
        async with connect(bridge.url, ping_interval=None, compression=None) as ws:
            await ws.send(_native_auth())
            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
            assert message["type"] == "snapshot"
            assert [block["primary_text"] for block in message["payload"]["blocks"]] == (
                [] if source_closed else ["A complete sentence."]
            )
    finally:
        await presenter.close()
        await bridge.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("expired", [False, True])
async def test_overlay_bridge_delayed_authentication_replays_only_latest_valid_scene(
    expired: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock(_now=10.0)
    sent_ms = 1_800_000_000_000
    monkeypatch.setattr(time, "time_ns", lambda: sent_ms * 1_000_000)
    bridge = OverlayBridge(
        session_token="expected-token",
        overlay_instance_id="overlay-test",
        clock=clock,
    )
    await bridge.start()
    try:
        for revision, text in [(1, "replaced during initialization"), (2, "latest scene")]:
            block_id = f"peer:{revision}"
            await bridge.replace_snapshot(
                OverlayPresentationSnapshot(
                    revision=revision,
                    blocks=[
                        OverlayPresentationBlock(
                            id=block_id,
                            occupant_key=block_id,
                            appearance_seq=revision,
                            channel="peer",
                            block_variant="finalized",
                            primary_text=text,
                            secondary_text="",
                            secondary_enabled=False,
                        )
                    ],
                ),
                block_expirations={block_id: 11.0 if expired else 20.0},
            )
        clock.advance(2.5)
        assert not any(receipt.outcome == "written" for receipt in bridge.delivery_receipts)
        async with connect(bridge.url, ping_interval=None, compression=None) as ws:
            await ws.send(_native_auth())
            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
            assert message["type"] == "snapshot"
            blocks = message["payload"]["blocks"]
            assert [block["primary_text"] for block in blocks] == (
                [] if expired else ["latest scene"]
            )
            assert message["payload"]["revision"] >= 2
            assert message.get("caption_expires_at_ms") == (None if expired else [sent_ms + 7500])
    finally:
        await bridge.stop()


@pytest.mark.asyncio
async def test_overlay_bridge_cancellation_is_ambiguous_and_replays_latest_on_reconnect() -> None:
    bridge = OverlayBridge(session_token="expected-token")
    stalled = _BlockingSendConnection()
    bridge._authenticated_connections.add(stalled)  # type: ignore[arg-type]

    await bridge.replace_snapshot(
        OverlayPresentationSnapshot(
            revision=1,
            calibration=OverlayPresentationCalibration(distance=1.6),
            blocks=[],
        )
    )
    await stalled.send_started.wait()
    writer = bridge._writer_task
    assert writer is not None
    writer.cancel()
    await asyncio.gather(writer, return_exceptions=True)

    ambiguous = [
        receipt
        for receipt in bridge.delivery_receipts
        if receipt.outcome == "ambiguous" and receipt.scene_revision == 1
    ]
    assert len(ambiguous) == 1
    assert ambiguous[0].stage == "ambiguous_receipt"
    assert stalled not in bridge._authenticated_connections
    assert len(bridge._unresolved_transport_tasks) == 1

    stalled.release_send.set()
    await _wait_until(lambda: not bridge._unresolved_transport_tasks)
    reconnected = _AbruptAuthenticatedConnection()
    await bridge._handle_connection(reconnected)  # type: ignore[arg-type]

    assert [payload["payload"]["revision"] for payload in reconnected.sent_payloads] == [1]
    assert reconnected.sent_payloads[0]["payload"]["calibration"]["distance"] == 1.6
    await bridge.stop()


@pytest.mark.asyncio
async def test_overlay_bridge_desktop_runtime_control_broadcasts_payload_when_enabled() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        desktop_runtime_controls_enabled=True,
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    connection = _RecordingSendConnection()
    bridge._authenticated_connections.add(connection)  # type: ignore[arg-type]
    payload = {"command": "set_interaction_mode", "mode": "edit"}

    await bridge.broadcast_desktop_runtime_control(payload)
    await _wait_until(lambda: len(connection.sent_payloads) == 1)

    assert connection.sent_payloads == [
        {
            "type": "runtime_control",
            "payload": payload,
        }
    ]


@pytest.mark.asyncio
async def test_overlay_bridge_desktop_initial_control_replay_after_snapshot() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        desktop_runtime_controls_enabled=True,
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    initial_controls = [
        {"command": "set_interaction_mode", "mode": "edit"},
        {
            "command": "apply_window_bounds",
            "x": 320,
            "y": 720,
            "width": 1280,
            "height": 330,
        },
    ]
    bridge.set_initial_desktop_runtime_controls(initial_controls)
    await bridge.start()

    try:
        async with connect(bridge.url) as ws:
            await ws.send(json.dumps({"type": "auth", "session_token": "expected-token"}))
            messages = [json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5))]
    finally:
        await bridge.stop()

    assert messages == [
        {
            "type": "snapshot",
            "payload": {
                "revision": 0,
                "calibration": OverlayPresentationCalibration().to_dict(),
                "blocks": [],
            },
            "startup_runtime_controls": initial_controls,
        },
    ]


@pytest.mark.asyncio
async def test_overlay_bridge_keeps_desktop_connection_after_first_visible() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        desktop_runtime_controls_enabled=True,
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    await bridge.start()

    try:
        async with connect(bridge.url) as ws:
            await ws.send(json.dumps({"type": "auth", "session_token": "expected-token"}))
            await asyncio.wait_for(ws.recv(), timeout=0.5)
            await ws.send(json.dumps({"type": "desktop_first_visible"}))
            first_visible = await asyncio.wait_for(bridge.messages.get(), timeout=0.5)
            await ws.send(json.dumps({"type": "overlay_ready"}))
            ready = await asyncio.wait_for(bridge.messages.get(), timeout=0.5)
    finally:
        await bridge.stop()

    assert first_visible == {"type": "desktop_first_visible"}
    assert ready == {"type": "overlay_ready"}


@pytest.mark.asyncio
async def test_overlay_bridge_desktop_runtime_control_is_target_gated_from_steamvr_path() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    connection = _RecordingSendConnection()
    bridge._authenticated_connections.add(connection)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="desktop runtime controls"):
        await bridge.broadcast_desktop_runtime_control(
            {"command": "set_interaction_mode", "mode": "edit"}
        )
    with pytest.raises(RuntimeError, match="desktop runtime controls"):
        bridge.set_initial_desktop_runtime_controls(
            [{"command": "set_interaction_mode", "mode": "edit"}]
        )

    assert connection.sent_payloads == []


@pytest.mark.asyncio
async def test_overlay_bridge_private_notice_replaces_pending_and_clears_with_revisions() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    connection = _RecordingSendConnection()
    bridge._authenticated_connections.add(connection)  # type: ignore[arg-type]

    bridge.show_private_notice("  Captions\nON  ", ttl_s=1.5)
    bridge.show_private_notice("Captions OFF", ttl_s=1.5)

    await _wait_until(
        lambda: any(payload.get("type") == "private_notice" for payload in connection.sent_payloads)
    )
    notices = [p for p in connection.sent_payloads if p.get("type") == "private_notice"]
    assert notices == [
        {
            "type": "private_notice",
            "revision": 2,
            "text": "Captions OFF",
            "ttl_ms": 1500,
        }
    ]
    assert bridge._private_notice_revision == 2

    bridge.clear_private_notice()
    await _wait_until(
        lambda: len([p for p in connection.sent_payloads if p.get("type") == "private_notice"]) == 2
    )
    notices = [p for p in connection.sent_payloads if p.get("type") == "private_notice"]
    assert notices[-1] == {
        "type": "private_notice",
        "revision": 3,
        "text": None,
        "ttl_ms": 0,
    }
    assert bridge._private_notice_revision == 3


@pytest.mark.asyncio
async def test_overlay_bridge_private_notice_is_noop_without_renderer_or_on_desktop() -> None:
    no_renderer = OverlayBridge(session_token="expected-token")
    no_renderer.show_private_notice("Captions ON", ttl_s=1.0)
    no_renderer.clear_private_notice()
    assert no_renderer._private_notice_revision == 0
    assert no_renderer._mailbox.pending_private_notice is None

    desktop = OverlayBridge(
        session_token="expected-token",
        desktop_runtime_controls_enabled=True,
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    connection = _RecordingSendConnection()
    desktop._authenticated_connections.add(connection)  # type: ignore[arg-type]
    desktop.show_private_notice("Captions ON", ttl_s=1.0)
    desktop.clear_private_notice()
    assert desktop._private_notice_revision == 0
    assert desktop._mailbox.pending_private_notice is None
    assert connection.sent_payloads == []
    assert no_renderer.private_notice_available() is False
    assert desktop.private_notice_available() is False


@pytest.mark.asyncio
async def test_overlay_bridge_private_notice_is_cleared_when_connection_retires() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    connection = _RecordingSendConnection()
    bridge._authenticated_connections.add(connection)  # type: ignore[arg-type]
    bridge._connection_epochs[connection] = 1  # type: ignore[index]
    assert bridge.private_notice_available() is True
    bridge._mailbox.enqueue_private_notice(
        OverlayPrivateNotice(revision=1, text="Captions ON", ttl_ms=1000),
        connection_epoch=1,
    )
    assert bridge._mailbox.pending_private_notice is not None

    await bridge._retire_connection(connection, 1, cause="native_restarted")  # type: ignore[arg-type]

    assert bridge._mailbox.pending_private_notice is None
    assert bridge.private_notice_available() is False
    assert connection.sent_payloads == []


@pytest.mark.asyncio
async def test_overlay_bridge_private_notice_uses_available_protocol_validation() -> None:
    bridge = OverlayBridge(session_token="expected-token")
    connection = _RecordingSendConnection()
    bridge._authenticated_connections.add(connection)  # type: ignore[arg-type]
    bridge.show_private_notice("x", ttl_s=0)
    await _wait_until(
        lambda: any(payload.get("type") == "private_notice" for payload in connection.sent_payloads)
    )
    notice = next(p for p in connection.sent_payloads if p.get("type") == "private_notice")
    assert notice == {"type": "private_notice", "revision": 1, "text": None, "ttl_ms": 0}
    assert bridge._mailbox.pending_private_notice is None


@pytest.mark.asyncio
async def test_overlay_bridge_replace_snapshot_does_not_log_snapshot_updated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        overlay_instance_id="quiet-overlay",
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    connection = _RecordingSendConnection()
    bridge._authenticated_connections.add(connection)  # type: ignore[arg-type]
    caplog.set_level(logging.INFO, logger="puripuly_heart.core.overlay.bridge")

    await bridge.replace_snapshot(
        OverlayPresentationSnapshot(
            revision=1,
            calibration=OverlayPresentationCalibration(distance=1.5),
            blocks=[],
        )
    )
    await _wait_until(lambda: len(connection.sent_payloads) == 1)

    assert connection.sent_payloads[-1]["type"] == "snapshot"
    assert not any(
        "[OverlayBridge] Snapshot updated" in record.getMessage() for record in caplog.records
    )


@pytest.mark.asyncio
async def test_overlay_bridge_records_disconnect_code_and_reason(
    tmp_path,
) -> None:
    diagnostics = OverlayDiagnosticsRecorder(
        overlay_instance_id="overlay-test", diagnostics_dir=tmp_path
    )
    bridge = OverlayBridge(
        session_token="expected-token",
        overlay_instance_id="overlay-test",
        diagnostics=diagnostics,
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    await bridge.start()

    async def _wait_until_connection_closed() -> None:
        while not any(event["event"] == "connection_closed" for event in diagnostics.bridge_events):
            await asyncio.sleep(0)

    try:
        async with connect(bridge.url) as ws:
            await ws.send(_native_auth())
            await asyncio.wait_for(ws.recv(), timeout=0.5)
            await ws.close(code=4001, reason="client_bye")
            await ws.wait_closed()
            await asyncio.wait_for(_wait_until_connection_closed(), timeout=2.0)
    finally:
        await bridge.stop()
    events = list(diagnostics.bridge_events)

    assert [event["event"] for event in events] == ["connection_closed"]
    assert events[0]["code"] == 4001
    assert events[0]["reason"] == "client_bye"


@pytest.mark.asyncio
async def test_overlay_bridge_records_send_failures_and_prunes_stale_connections(
    tmp_path,
) -> None:
    diagnostics = OverlayDiagnosticsRecorder(
        overlay_instance_id="overlay-test", diagnostics_dir=tmp_path
    )
    bridge = OverlayBridge(
        session_token="expected-token",
        overlay_instance_id="overlay-test",
        diagnostics=diagnostics,
        initial_snapshot=OverlayPresentationSnapshot(
            revision=0,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        ),
    )
    connection = _FailingSendConnection()
    bridge._authenticated_connections.add(connection)  # type: ignore[arg-type]

    await bridge.replace_snapshot(
        OverlayPresentationSnapshot(
            revision=1,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        )
    )
    await _wait_until(
        lambda: any(event["event"] == "connection_retired" for event in diagnostics.bridge_events)
    )

    events = list(diagnostics.bridge_events)
    assert [event["event"] for event in events] == [
        "send_failure",
        "connection_retired",
    ]
    assert events[0]["removed"] is True
    assert events[0]["exception_type"]
    assert bridge._authenticated_connections == set()


@pytest.mark.asyncio
async def test_overlay_bridge_unresolved_transport_caps_one_epoch_and_rejects_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import puripuly_heart.core.overlay.bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_SCENE_WRITE_TIMEOUT_SECONDS", 0.02)
    monkeypatch.setattr(bridge_module, "_CLOSE_TIMEOUT_SECONDS", 0.02)

    class IneffectiveTransport:
        def __init__(self) -> None:
            self.abort_calls = 0

        def abort(self) -> None:
            self.abort_calls += 1

    class CancellationResistantConnection:
        def __init__(self) -> None:
            self.transport = IneffectiveTransport()
            self.send_started = asyncio.Event()
            self.close_started = asyncio.Event()
            self.release = asyncio.Event()
            self.send_calls = 0
            self.send_completions = 0
            self.close_calls = 0

        async def send(self, _payload: str) -> None:
            self.send_calls += 1
            self.send_started.set()
            while not self.release.is_set():
                try:
                    await self.release.wait()
                except asyncio.CancelledError:
                    continue
            self.send_completions += 1

        async def close(self) -> None:
            self.close_calls += 1
            self.close_started.set()
            while not self.release.is_set():
                try:
                    await self.release.wait()
                except asyncio.CancelledError:
                    continue

    bridge = OverlayBridge(session_token="expected-token")
    original = CancellationResistantConnection()
    bridge._authenticated_connections.add(original)  # type: ignore[arg-type]
    await bridge.replace_snapshot(
        OverlayPresentationSnapshot(
            revision=1,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        )
    )
    await original.send_started.wait()
    await original.close_started.wait()
    await _wait_until(lambda: len(bridge._unresolved_transport_tasks) == 2)

    replacements = [CancellationResistantConnection() for _ in range(6)]
    for replacement in replacements:
        await bridge._handle_connection(replacement)  # type: ignore[arg-type]

    assert original.send_calls == 1
    assert len(bridge._unresolved_connections) == 1
    assert len(bridge._unresolved_transport_tasks) == 2
    assert sum(replacement.transport.abort_calls for replacement in replacements) == 6
    assert all(replacement.send_calls == 0 for replacement in replacements)
    assert all(replacement.close_calls == 0 for replacement in replacements)

    with pytest.raises(ExceptionGroup) as raised:
        await bridge.stop()
    assert len(raised.value.exceptions) == 2
    assert original.close_calls == 1

    original.release.set()
    await _wait_until(lambda: not bridge._unresolved_transport_tasks)
    assert original.send_completions == 1


@pytest.mark.asyncio
async def test_overlay_bridge_reserves_shutdown_and_coalesces_control_overflow_retirement() -> None:
    bridge = OverlayBridge(session_token="expected-token")
    for index in range(8):
        bridge._enqueue_control(
            f"control-{index}",
            {"type": f"control-{index}"},
        )
    await bridge.broadcast_shutdown()

    assert len(bridge._mailbox.pending_controls) == 8
    assert "shutdown" in bridge._mailbox.pending_controls

    connection = _BlockingSendConnection()
    bridge._authenticated_connections.add(connection)  # type: ignore[arg-type]
    bridge._ensure_writer()
    bridge._writer_wakeup.set()
    await connection.send_started.wait()

    bridge._enqueue_control("fill-after-shutdown", {"type": "fill-after-shutdown"})
    for index in range(200):
        with pytest.raises(RuntimeError, match="control capacity"):
            bridge._enqueue_control(
                f"overflow-{index}",
                {"type": f"overflow-{index}"},
            )
    retirement_tasks = [
        task
        for task in asyncio.all_tasks()
        if task.get_name() == "OverlayBridge:connection-retirement" and not task.done()
    ]
    assert len(retirement_tasks) == 1

    connection.release_send.set()
    await asyncio.gather(*retirement_tasks)
    assert connection.sent_payloads[0]["type"] == "shutdown"
    await bridge.stop()


@pytest.mark.asyncio
async def test_overlay_bridge_stop_closes_ingress_and_terminalizes_pending_scene() -> None:
    class ControlledServer:
        def __init__(self) -> None:
            self.release = asyncio.Event()

        def close(self) -> None:
            return None

        async def wait_closed(self) -> None:
            await self.release.wait()

    bridge = OverlayBridge(session_token="expected-token")
    server = ControlledServer()
    bridge._server = server  # type: ignore[assignment]
    admitted = await bridge.replace_snapshot(
        OverlayPresentationSnapshot(
            revision=1,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        )
    )
    stop_task = asyncio.create_task(bridge.stop())
    await asyncio.sleep(0)
    assert bridge._stopping

    stopping = await bridge.replace_snapshot(
        OverlayPresentationSnapshot(
            revision=2,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        )
    )
    server.release.set()
    await stop_task
    stopped = await bridge.replace_snapshot(
        OverlayPresentationSnapshot(
            revision=3,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        )
    )

    assert admitted.outcome == "admitted"
    assert stopping.outcome == "delivery_rejected"
    assert stopping.cause == "bridge_stopping"
    assert stopped.outcome == "delivery_rejected"
    assert stopped.cause == "bridge_stopped"
    assert any(
        receipt.scene_revision == 1
        and receipt.outcome == "delivery_rejected"
        and receipt.cause == "bridge_stopping"
        for receipt in bridge.delivery_receipts
    )


@pytest.mark.asyncio
async def test_overlay_bridge_real_socket_stopped_reader_stops_bounded_and_truthfully() -> None:
    bridge = OverlayBridge(session_token="real-smoke-token")
    await bridge.start()
    client = await connect(
        bridge.url,
        ping_interval=None,
        compression=None,
        max_size=2 * 1024 * 1024,
    )
    raw_socket = client.transport.get_extra_info("socket")
    raw_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    await client.send('{"type":"auth","session_token":"real-smoke-token"}')
    await client.recv()
    client.transport.pause_reading()
    payload = "x" * 900_000
    blocked_revision = None

    try:
        for revision in range(1, 65):
            await bridge.replace_snapshot(
                OverlayPresentationSnapshot(
                    revision=revision,
                    calibration=OverlayPresentationCalibration(),
                    blocks=[
                        OverlayPresentationBlock(
                            id="self:real-socket",
                            occupant_key="self:real-socket",
                            appearance_seq=1,
                            channel="self",
                            block_variant="finalized",
                            primary_text=payload,
                            secondary_text="",
                            secondary_enabled=False,
                            update_id=f"real-socket-{revision}",
                        )
                    ],
                )
            )
            await asyncio.sleep(0.02)
            if bridge._mailbox.active_scene is not None:
                await asyncio.sleep(0.08)
                if bridge._mailbox.active_scene is not None:
                    blocked_revision = bridge._mailbox.active_scene.snapshot.revision
                    break
        assert blocked_revision is not None

        started = time.perf_counter()
        await bridge.stop()
        elapsed = time.perf_counter() - started

        assert elapsed < 3.0
        assert bridge._stopped
        assert bridge._authenticated_connections == set()
        assert [task for task in bridge._unresolved_transport_tasks if not task.done()] == []
    finally:
        client.transport.resume_reading()
        try:
            await asyncio.wait_for(client.close(), timeout=1.0)
        except Exception:
            client.transport.abort()
        if not bridge._stopped:
            await bridge.stop()


class _DeferredWriterFactory:
    def __init__(self, held_task: str = "writer") -> None:
        self.held_task = held_task
        self.release = asyncio.Event()
        self.writer_started = asyncio.Event()

    def __call__(self, coroutine: Any, *, task_name: str) -> asyncio.Task[Any]:
        if task_name != self.held_task:
            return asyncio.create_task(coroutine, name=f"OverlayBridge:{task_name}")

        async def deferred_writer() -> None:
            self.writer_started.set()
            await self.release.wait()
            await coroutine

        return asyncio.create_task(deferred_writer(), name=f"OverlayBridge:{task_name}")


async def _wait_for_pending_control(bridge: OverlayBridge, key: str) -> None:
    deadline = asyncio.get_running_loop().time() + 2.0
    while key not in bridge._mailbox.pending_controls:
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(f"control never became pending: {key}")
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_overlay_bridge_real_socket_initial_snapshot_precedes_pending_controls() -> None:
    writer_factory = _DeferredWriterFactory()
    presenter = OverlayPresenter(
        calibration=OverlayCalibration(),
    )
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=presenter.snapshot(),
        overlay_instance_id="overlay-test",
        runtime_generation=1,
        task_factory=writer_factory,
    )
    presenter.attach_bridge(bridge)
    turn_id = uuid4()
    receipt = await presenter.emit(
        OverlayEventAdapter().self_active_update(
            text="bridge startup caption",
            utterance_id=turn_id,
            occupant_key="bridge-startup",
        )
    )
    published_revision = bridge.snapshot().revision
    assert published_revision == presenter.snapshot().revision
    await bridge.start()
    received: list[dict[str, Any]] = []

    try:
        async with connect(bridge.url, ping_interval=None, compression=None) as ws:
            await ws.send(_native_auth())
            await writer_factory.writer_started.wait()
            await _wait_for_pending_control(bridge, "health_challenge")
            writer_factory.release.set()

            received.append(json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0)))
            while len(received) < 2:
                received.append(json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0)))
    finally:
        await presenter.close()
        await bridge.stop()

    assert receipt.outcome == "applied"
    assert [message["type"] for message in received] == [
        "snapshot",
        "health_challenge",
    ]
    assert received[0]["payload"]["revision"] == published_revision
    assert [block["id"] for block in received[0]["payload"]["blocks"]] == [f"self:{turn_id}"]


@pytest.mark.asyncio
@pytest.mark.parametrize("held_task, initial_seed", [("writer", False), ("send", True)])
async def test_overlay_bridge_prunes_retired_direct_caption_at_dispatch(
    held_task: str, initial_seed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer_factory = _DeferredWriterFactory(held_task)
    if held_task == "send":

        def create_transport_task(self, coroutine, task_name):
            return writer_factory(coroutine, task_name=task_name)

        monkeypatch.setattr(OverlayBridge, "_create_transport_task", create_transport_task)
    presenter = OverlayPresenter(calibration=OverlayCalibration(), translation_enabled=False)
    adapter = OverlayEventAdapter()
    self_id, retired_id, fresh_id = uuid4(), uuid4(), uuid4()
    route_current = True

    def is_current() -> bool:
        return route_current

    async def publish_peer(turn_id, text, is_current):
        return await presenter.emit(
            replace(
                adapter.translation_stream_update(
                    utterance_id=turn_id,
                    channel="peer",
                    text=text,
                    source_language="en",
                    target_language="ja",
                    applied_context_mode=None,
                    peer_caption_revision=1,
                ),
                direct_voice_is_current=is_current,
            )
        )

    async def publish_initial():
        await presenter.emit(
            adapter.self_active_update(
                text="unrelated self", utterance_id=self_id, occupant_key=f"self:{self_id}"
            )
        )
        receipt = await publish_peer(retired_id, "retired peer", is_current)
        assert receipt.outcome == "applied"

    if initial_seed:
        await publish_initial()
    bridge = OverlayBridge(
        session_token="expected-token",
        initial_snapshot=presenter.snapshot(),
        overlay_instance_id="overlay-test",
        task_factory=writer_factory,
        desktop_runtime_controls_enabled=initial_seed,
    )
    presenter.attach_bridge(bridge)

    async def read_snapshot(ws):
        async with asyncio.timeout(1.0):
            while True:
                message = json.loads(await ws.recv())
                if message["type"] == "snapshot":
                    return {
                        block["id"]: block["primary_text"] for block in message["payload"]["blocks"]
                    }

    try:
        if not initial_seed:
            await publish_initial()
        await bridge.start()
        async with connect(bridge.url, ping_interval=None, compression=None) as ws:
            await ws.send(_native_auth())
            await asyncio.wait_for(writer_factory.writer_started.wait(), timeout=0.5)
            route_current = False
            writer_factory.release.set()
            assert await read_snapshot(ws) == {f"self:{self_id}": "unrelated self"}

        await _wait_until(lambda: not bridge._authenticated_connections)
        async with connect(bridge.url, ping_interval=None, compression=None) as ws:
            await ws.send(_native_auth())
            assert await read_snapshot(ws) == {f"self:{self_id}": "unrelated self"}

            await publish_peer(fresh_id, "fresh peer", lambda: True)
            assert await read_snapshot(ws) == {
                f"self:{self_id}": "unrelated self",
                f"peer:{fresh_id}": "fresh peer",
            }
    finally:
        writer_factory.release.set()
        await presenter.close()
        await bridge.stop()


@pytest.mark.asyncio
async def test_overlay_bridge_shutdown_during_startup_does_not_publish_pending_scene() -> None:
    class _AuthOnceConnection:
        def __init__(self) -> None:
            self.sent_payloads: list[dict[str, Any]] = []
            self.allow_disconnect = asyncio.Event()

        async def recv(self) -> str:
            return _native_auth()

        async def send(self, payload: str) -> None:
            self.sent_payloads.append(json.loads(payload))

        def __aiter__(self):
            return self

        async def __anext__(self) -> str:
            await self.allow_disconnect.wait()
            raise ConnectionClosedError(None, None)

        async def close(self) -> None:
            return None

    writer_factory = _DeferredWriterFactory()
    bridge = OverlayBridge(
        session_token="expected-token",
        overlay_instance_id="overlay-test",
        runtime_generation=1,
        task_factory=writer_factory,
    )
    admitted = await bridge.replace_snapshot(
        OverlayPresentationSnapshot(
            revision=1,
            calibration=OverlayPresentationCalibration(),
            blocks=[],
        )
    )
    connection = _AuthOnceConnection()
    handler_task = asyncio.create_task(bridge._handle_connection(connection))  # type: ignore[arg-type]

    try:
        await _wait_until(lambda: bool(bridge._authenticated_connections))
        await bridge.broadcast_shutdown()
        writer_factory.release.set()

        def _shutdown_sent() -> bool:
            payloads = connection.sent_payloads
            return bool(payloads) and payloads[0]["type"] == "shutdown"

        await _wait_until(_shutdown_sent)
        await asyncio.sleep(0.05)
        sent_types = [payload["type"] for payload in connection.sent_payloads]
        assert sent_types[0] == "shutdown"
        assert "snapshot" not in sent_types
    finally:
        connection.allow_disconnect.set()
        await asyncio.gather(handler_task, return_exceptions=True)
        await bridge.stop()

    assert admitted.outcome == "admitted"
    assert bridge.snapshot().revision == 1
    assert not any(receipt.outcome == "written" for receipt in bridge.delivery_receipts)
    assert any(
        receipt.outcome == "delivery_rejected"
        and receipt.cause == "shutdown_during_startup"
        and receipt.scene_revision == 1
        for receipt in bridge.delivery_receipts
    )


def test_overlay_bridge_health_challenge_window_is_bounded_at_cap_plus_one() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        overlay_instance_id="overlay-test",
        clock=FakeClock(_now=100.0),
    )
    for challenge_id in range(1, 6):
        bridge._session_health.record_challenge(challenge_id, 100.0)

    assert tuple(bridge._session_health.challenges) == (2, 3, 4, 5)


def test_overlay_bridge_only_challenged_current_status_clears_acceptance_deadline() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        overlay_instance_id="overlay-test",
        clock=FakeClock(_now=100.0),
    )
    bridge._session_health.native_acceptance_revision = 7
    bridge._session_health.native_acceptance_deadline = 102.0
    status = {
        "type": "owner_status",
        "overlay_instance_id": "overlay-test",
        "runtime_generation": 1,
        "health_challenge_id": 5,
        "latest_applied_revision": 7,
    }

    assert bridge._session_health.handle_owner_status(status)
    assert bridge._session_health.native_acceptance_deadline == 102.0
    bridge._session_health.record_challenge(5, 100.0)
    assert bridge._session_health.handle_owner_status(status)
    assert bridge._session_health.native_acceptance_deadline is None


def test_overlay_bridge_post_startup_unaccepted_scene_keeps_two_second_deadline() -> None:
    clock = FakeClock(_now=100.0)
    bridge = OverlayBridge(
        session_token="expected-token",
        overlay_instance_id="overlay-test",
        clock=clock,
    )
    health = bridge._session_health
    health.begin()
    health.record_scene_written(1)
    health.record_challenge(1, clock.now())
    status = {
        "type": "owner_status",
        "overlay_instance_id": "overlay-test",
        "runtime_generation": 1,
        "health_challenge_id": 1,
        "latest_applied_revision": 1,
    }
    assert health.handle_owner_status(status)["health_challenge_validated"]
    assert health.native_acceptance_deadline is None
    clock.advance(1.0)
    health.record_scene_written(2)
    clock.advance(1.999)
    health.record_challenge(2, clock.now())
    status["health_challenge_id"] = 2
    assert health.handle_owner_status(status)["health_challenge_validated"]
    health.record_scene_written(3)
    assert health.failure_due() is None
    clock.advance(0.001)
    assert health.failure_due() == "native_acceptance_timeout"


@pytest.mark.asyncio
async def test_overlay_bridge_retires_connection_on_obsolete_validity_challenge() -> None:
    bridge = OverlayBridge(
        session_token="expected-token",
        overlay_instance_id="overlay-test",
        runtime_generation=1,
    )
    await bridge.start()
    try:
        async with connect(bridge.url) as ws:
            await ws.send(_native_auth())
            await asyncio.wait_for(ws.recv(), timeout=0.5)
            await ws.send(
                json.dumps(
                    {
                        "type": "validity_challenge",
                        "challenge_id": 11,
                        "overlay_instance_id": "overlay-test",
                        "runtime_generation": 1,
                    }
                )
            )
            await _wait_until(lambda: not bridge._authenticated_connections)
    finally:
        await bridge.stop()
    assert "validity_response" not in bridge._mailbox.pending_controls
    assert bridge.messages.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("remove", ["expiry", "clear", "off"])
async def test_active_self_stalled_bridge_coalesces_and_never_replays_removed_target(
    remove: str,
) -> None:
    clock = FakeClock(_now=10.0)
    bridge = OverlayBridge(session_token="expected-token", clock=clock)
    presenter = OverlayPresenter(
        bridge=bridge,
        calibration=OverlayCalibration(),
        clock=clock,
        native_retry_enabled=True,
    )
    adapter = OverlayEventAdapter(clock=clock)
    turn = uuid4()
    stalled = _BlockingSendConnection()
    bridge._authenticated_connections.add(stalled)
    try:
        await presenter.emit(
            adapter.self_active_update(
                text="source", utterance_id=turn, occupant_key=f"self:{turn}"
            )
        )
        await stalled.send_started.wait()
        for index in range(20):
            await presenter.emit(
                adapter.self_active_update(
                    text=f"source {index}",
                    secondary_text="synthetic translation",
                    utterance_id=turn,
                    occupant_key=f"self:{turn}",
                )
            )
        accepted = presenter.snapshot()
        assert accepted.blocks[0].secondary_text == "synthetic translation"
        assert accepted.native_quiet_tail_episodes.self.phase == "stream"
        assert not stalled.sent_payloads
        if remove == "expiry":
            clock.advance(9.0)
        elif remove == "clear":
            await presenter.clear_for_runtime_detach()
        else:
            await presenter.close()
        stalled.release_send.set()
        await _wait_until(lambda: len(stalled.sent_payloads) == 2)
        revisions = [message["payload"]["revision"] for message in stalled.sent_payloads]
        assert revisions[0] == 1
        assert revisions[1] > accepted.revision
        assert stalled.sent_payloads[-1]["payload"]["blocks"] == []
        assert "native_quiet_tail_episodes" not in stalled.sent_payloads[-1]["payload"]
        bridge._authenticated_connections.discard(stalled)
        reconnected = _BlockingInitialSnapshotConnection()
        replay = asyncio.create_task(bridge._handle_connection(reconnected))
        await _wait_until(lambda: bool(reconnected.sent_payloads))
        reconnected.allow_disconnect.set()
        await replay
        assert len(reconnected.sent_payloads) == 1
        assert reconnected.sent_payloads[0]["payload"]["blocks"] == []
        assert "native_quiet_tail_episodes" not in reconnected.sent_payloads[0]["payload"]
    finally:
        stalled.release_send.set()
        await presenter.close()
        await bridge.stop()
