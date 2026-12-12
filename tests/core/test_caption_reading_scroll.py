from __future__ import annotations

import threading
from dataclasses import replace
from uuid import uuid4

import pytest

from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.core.overlay.presenter import OverlayPresenter
from puripuly_heart.core.overlay.protocol import OverlayPresentationSnapshot
from puripuly_heart.core.overlay.sink import SelfTranscriptFinal
from puripuly_heart.core.readings import ReadingService
from puripuly_heart.core.readings.converter import ReadingConverter
from puripuly_heart.domain.readings import ReadingContext
from puripuly_heart.ui.desktop_overlay import FletDesktopRendererWindow
from tests.core.test_peer_overlay_policy import Surface, Timeline, caption
from tests.helpers.self_stream import until
from tests.ui.test_desktop_overlay_renderer import FakeFletApp, RecordingWindowZOrderPort


@pytest.mark.parametrize("swap", (False, True), ids=("secondary-source", "primary-source"))
async def test_delayed_local_guide_preserves_scroll_target_and_original_expiry(monkeypatch, swap):
    release = threading.Event()
    convert = ReadingConverter.convert

    def delayed(converter, text, runs):
        if not release.wait(5):
            raise TimeoutError("Korean conversion was not released")
        return convert(converter, text, runs)

    monkeypatch.setattr(ReadingConverter, "convert", delayed)
    service = ReadingService()
    service.configure(enabled=frozenset({"ko"}))
    timeline, surface, app = Timeline(), Surface(), FakeFletApp()
    presenter = OverlayPresenter(
        OverlayCalibration(),
        clock=timeline.clock,
        sleep=timeline.sleep,
        bridge=surface,
        reading_service=service,
        native_retry_enabled=True,
    )
    window = FletDesktopRendererWindow(
        app_runner=app.run,
        window_z_order_port=RecordingWindowZOrderPort(),
        window_process_info_provider=lambda: None,
    )
    window.prime_startup_runtime_controls(
        (
            {"command": "apply_window_bounds", "x": 20, "y": 40, "width": 1344, "height": 336},
            {
                "command": "apply_visual_config",
                "background_alpha": 0.6,
                "text_scale": 1.0,
                "swap_caption_languages": swap,
            },
        )
    )

    def wire():
        return OverlayPresentationSnapshot.from_dict(surface.snapshots[-1].to_dict())

    try:
        await presenter.emit(
            SelfTranscriptFinal(
                event_id="self",
                seq=1,
                utterance_id=uuid4(),
                channel="self",
                created_at=0,
                text="Ready",
                source_language="en",
                target_language="en",
            )
        )
        await window.start(wire())
        await timeline.advance(1)
        peer = uuid4()
        receipt = await presenter.register_peer_caption(
            replace(
                caption(2, peer, "Together", source="같이"),
                source_language="en",
                reading_context=ReadingContext("explicit", "ko"),
                reading_target_language="en",
            ),
            publication_generation=1,
        )
        pending = wire()
        await window.dispatch_snapshot(pending)
        model = window._retained_caption_surface
        column = model.slot_column
        pitch = model.slot_containers[0].height + column.spacing
        epoch, turns = column.reset_epoch, column.turns
        assert [turn[1] for turn in turns] == [0, pitch]
        source_region = (model.primary_regions if swap else model.secondary_regions)[1]
        translation_region = (model.secondary_regions if swap else model.primary_regions)[1]
        assert source_region.content.value == "같이" and not source_region.content.reading_runs
        assert source_region.content.reserve_readings
        assert translation_region.content.value == "Together"
        assert not translation_region.content.reserve_readings
        registration = presenter.peer_fragment_state(peer, 0)
        deadlines = dict(surface.expirations)
        await timeline.advance(0.1)
        release.set()
        await until(lambda: surface.snapshots[-1].blocks[-1].secondary_readings is not None)
        ready = wire()
        await window.dispatch_snapshot(ready)
        assert source_region.content.reading_runs == [("같이", "gachi")]
        assert (model.slot_column.reset_epoch, model.slot_column.turns) == (epoch, turns)
        assert ready.native_quiet_tail_episodes == pending.native_quiet_tail_episodes
        assert presenter.application_receipt(receipt.publication_id) is receipt
        assert presenter.peer_fragment_state(peer, 0) == registration
        assert surface.expirations == deadlines
        await timeline.advance(deadlines[ready.blocks[0].id] - timeline.clock.now())
        survivor = wire()
        assert survivor.lower_slot and survivor.blocks == [ready.blocks[1]]
        await window.dispatch_snapshot(survivor)
        source_region = (model.primary_regions if swap else model.secondary_regions)[0]
        assert source_region.content.reading_runs == [("같이", "gachi")]
        assert column.reset_epoch == epoch and column.turns == [turns[1]]
        await timeline.advance(deadlines[f"peer:{peer}"] - timeline.clock.now())
        await window.dispatch_snapshot(wire())
        assert not wire().blocks and not any(slot.visible for slot in model.slot_containers)
    finally:
        release.set()
        await presenter.close()
        await window.close()
        await service.aclose()
