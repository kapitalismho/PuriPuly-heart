from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from uuid import UUID, uuid4

import pytest

from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.overlay.peer_caption_layout import (
    estimate_peer_translation_lines,
    peer_translation_fragments,
)
from puripuly_heart.core.overlay.presenter import OverlayPresenter
from puripuly_heart.core.overlay.protocol import OverlayPresentationSnapshot
from puripuly_heart.core.overlay.sink import (
    PeerCaptionAdmissionPort,
    PeerCaptionLayoutPort,
    PeerPreviewLifetime,
    SelfActiveUpdate,
    TranslationFinal,
    TranslationStreamUpdate,
)
from puripuly_heart.domain.models import SpeakerAssignment, SpeakerAttribution, SpeakerKey


@dataclass
class Timeline:
    clock: FakeClock = field(default_factory=FakeClock)
    sleepers: list[tuple[float, asyncio.Future[None]]] = field(default_factory=list)

    async def sleep(self, seconds: float) -> None:
        future = asyncio.get_running_loop().create_future()
        self.sleepers.append((self.clock.now() + seconds, future))
        await future

    async def advance(self, seconds: float) -> None:
        self.clock.advance(seconds)
        for _ in range(12):
            for deadline, future in self.sleepers:
                if deadline <= self.clock.now() and not future.done():
                    future.set_result(None)
            await asyncio.sleep(0)


@dataclass
class Surface:
    snapshots: list[OverlayPresentationSnapshot] = field(default_factory=list)
    expirations: dict[str, float | None] = field(default_factory=dict)

    async def replace_snapshot(self, snapshot, *, block_expirations=None) -> None:
        self.snapshots.append(snapshot)
        self.expirations = dict(block_expirations or {})

    async def broadcast_shutdown(self) -> None:
        return None


def caption(
    seq: int,
    unit: UUID,
    text: str,
    *,
    revision: int = 1,
    final: bool = True,
    superseded: tuple[UUID, ...] = (),
    source: str = "source",
    assignment: SpeakerAssignment | None = None,
) -> TranslationStreamUpdate:
    kind = TranslationFinal if final else TranslationStreamUpdate
    return kind(
        event_id=str(uuid4()),
        seq=seq,
        utterance_id=unit,
        channel="peer",
        created_at=0.0,
        text=text,
        source_text=source,
        source_language="en",
        target_language="ko",
        peer_caption_revision=revision,
        peer_superseded_unit_ids=superseded,
        speaker_assignment=assignment,
    )


def presenter_for(timeline: Timeline, surface: Surface | None = None) -> OverlayPresenter:
    return OverlayPresenter(
        calibration=OverlayCalibration(),
        clock=timeline.clock,
        sleep=timeline.sleep,
        bridge=surface,
    )


@pytest.mark.asyncio
async def test_continuations_use_ordinary_slots_and_wait_instead_of_page_timer() -> None:
    timeline, surface = Timeline(), Surface()
    presenter = presenter_for(timeline, surface)
    first, second = uuid4(), uuid4()
    text = "가" * 64
    fragments = peer_translation_fragments(text)
    try:
        await presenter.emit(caption(1, first, text))
        await timeline.advance(0)
        assert [block.primary_text for block in presenter.snapshot().blocks] == list(fragments)
        assert set(surface.expirations.values()) == {8.0}
        await timeline.advance(0.1)
        receipt = await presenter.register_peer_caption(
            caption(2, second, "next"), publication_generation=1
        )
        assert receipt.outcome == "registered" and receipt.scene_revision is None
        assert presenter.peer_fragment_state(second, 0).pending
        await timeline.advance(1)
        assert not presenter.peer_fragment_state(second, 0).pending
        assert presenter.snapshot().blocks[-1].primary_text == "next"
        assert all(block.id != f"peer:{first}" for block in presenter.snapshot().blocks)
        await timeline.advance(3)
        assert presenter.snapshot().blocks[-1].primary_text == "next"
    finally:
        await presenter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh_upper", [False, True])
async def test_partial_expiry_keeps_the_survivors_slot_until_the_next_turn(refresh_upper):
    timeline = Timeline()
    presenter = presenter_for(timeline)
    a, b, c = uuid4(), uuid4(), uuid4()
    try:
        await presenter.emit(caption(1, a, "first"))
        assert not presenter.snapshot().lower_slot
        await timeline.advance(2)
        await presenter.emit(caption(2, b, "second"))
        await timeline.advance(1)
        if refresh_upper:
            await presenter.emit(caption(3, a, "revised", revision=2))
        await timeline.advance(7.1 if refresh_upper else 5.1)
        survivor = a if refresh_upper else b
        current = OverlayPresentationSnapshot.from_dict(presenter.snapshot().to_dict())
        assert [block.id for block in current.blocks] == [f"peer:{survivor}"]
        assert current.lower_slot is not refresh_upper
        await presenter.emit(caption(4, survivor, "updated", revision=3))
        assert presenter.snapshot().lower_slot is not refresh_upper
        await presenter.emit(caption(5, c, "third"))
        assert [block.id for block in presenter.snapshot().blocks] == [
            f"peer:{survivor}",
            f"peer:{c}",
        ]
        assert not presenter.snapshot().lower_slot
        await timeline.advance(8.1)
        assert not presenter.snapshot().blocks
        await presenter.emit(caption(6, uuid4(), "fresh"))
        assert not presenter.snapshot().lower_slot
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_correction_extends_expiry_and_obsolete_timer_cannot_remove_current_version() -> None:
    timeline, surface = Timeline(), Surface()
    presenter = presenter_for(timeline, surface)
    upper, lower = uuid4(), uuid4()
    try:
        await presenter.emit(caption(1, upper, "short"))
        await presenter.emit(caption(2, lower, "lower"))
        old_revision = presenter._entries[("peer", upper)].expiration_revision
        assert surface.expirations[f"peer:{upper}"] == 8.0
        await timeline.advance(1.7)
        receipt = await presenter.register_peer_caption(
            caption(3, upper, "정" * 40, revision=2), publication_generation=1
        )
        assert receipt.outcome == "applied"
        assert timeline.clock.now() == 1.7
        assert surface.expirations[f"peer:{upper}"] == pytest.approx(9.7)
        await presenter._expire_entry_after_ttl(("peer", upper), old_revision)
        await timeline.advance(0.4)
        assert presenter.snapshot().blocks[0].primary_text == "정" * 28 + "\n" + "정" * 12
        await timeline.advance(7.6)
        assert all(block.id != f"peer:{upper}" for block in presenter.snapshot().blocks)
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_new_preview_waits_at_most_one_second_then_evicts_protected_upper() -> None:
    timeline = Timeline()
    presenter = presenter_for(timeline)
    first, second, third = uuid4(), uuid4(), uuid4()
    try:
        await presenter.emit(caption(1, first, "가" * 40))
        await presenter.emit(caption(2, second, "lower"))
        receipt = await presenter.register_peer_caption(
            caption(3, third, "new preview", final=False), publication_generation=1
        )
        assert receipt.outcome == "registered" and receipt.scene_revision is None
        await timeline.advance(0.9)
        assert presenter.peer_fragment_state(third, 0).pending
        await timeline.advance(0.1)
        assert not presenter.peer_fragment_state(third, 0).pending
        assert [block.id for block in presenter.snapshot().blocks] == [
            f"peer:{second}",
            f"peer:{third}",
        ]
        stale = await presenter.emit(caption(4, first, "late repair", revision=2))
        assert stale.outcome == "stale"
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_new_full_revision_reconciles_fragments_and_settlement_is_immediate() -> None:
    timeline = Timeline()
    presenter = presenter_for(timeline)
    unit = uuid4()
    text = "가" * 64
    try:
        await presenter.register_peer_caption(
            caption(1, unit, text, final=False), publication_generation=1
        )
        await timeline.advance(0)
        original_ids = [block.id for block in presenter.snapshot().blocks]
        await timeline.advance(0.2)
        await presenter.register_peer_caption(
            caption(2, unit, "나" * 64, revision=2, final=False), publication_generation=1
        )
        assert [block.id for block in presenter.snapshot().blocks] == original_ids
        assert [block.primary_text for block in presenter.snapshot().blocks] == list(
            peer_translation_fragments("나" * 64)
        )
        await timeline.advance(0.2)
        await presenter.register_peer_caption(
            caption(3, unit, "settled", revision=3), publication_generation=1
        )
        assert timeline.clock.now() == 0.4
        assert [block.primary_text for block in presenter.snapshot().blocks] == ["settled"]
        await timeline.advance(3)
        assert presenter.snapshot().blocks[0].primary_text == "settled"
        stale = await presenter.emit(caption(4, unit, "obsolete", revision=2))
        preview_after_final = await presenter.emit(
            caption(5, unit, "late preview", revision=4, final=False)
        )
        assert stale.outcome == preview_after_final.outcome == "stale"
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_repair_absorbs_preview_atomically_and_stale_chained_repair_cannot_resurrect_it() -> (
    None
):
    timeline, surface = Timeline(), Surface()
    presenter = presenter_for(timeline, surface)
    unit, preview, next_preview = uuid4(), uuid4(), uuid4()
    try:
        await presenter.emit(caption(1, unit, "first"))
        await presenter.emit(caption(2, preview, "preview", final=False))
        await presenter.register_peer_caption(
            caption(3, unit, "first repaired", revision=2, superseded=(preview,)),
            publication_generation=1,
        )
        assert len(surface.snapshots[-1].blocks) == 1
        assert surface.snapshots[-1].blocks[0].primary_text == "first repaired"
        await presenter.emit(caption(4, next_preview, "next preview", final=False))
        await presenter.register_peer_caption(
            caption(5, unit, "chained repair", revision=4, superseded=(preview, next_preview)),
            publication_generation=1,
        )
        old = await presenter.emit(
            caption(6, unit, "old chained repair", revision=3, superseded=(preview,))
        )
        retired = [
            await presenter.emit(caption(7 + index, target, "late", revision=10))
            for index, target in enumerate((preview, next_preview))
        ]
        assert old.outcome == "stale"
        assert all(receipt.outcome == "stale" for receipt in retired)
        assert [(block.id, block.primary_text) for block in presenter.snapshot().blocks] == [
            (f"peer:{unit}", "chained repair")
        ]
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_self_preempts_peer_protection_without_waiting_and_keeps_its_translation() -> None:
    timeline = Timeline()
    presenter = presenter_for(timeline)
    first, second, own = uuid4(), uuid4(), uuid4()
    try:
        await presenter.emit(caption(1, first, "가" * 40))
        await presenter.emit(caption(2, second, "나" * 40))
        await presenter.emit(
            SelfActiveUpdate(
                event_id=str(uuid4()),
                seq=3,
                utterance_id=own,
                channel="self",
                created_at=0,
                text="Self source",
                secondary_text="Self translation",
                occupant_key=f"self:{own}",
                source_language="en",
                target_language="ko",
                caption_revision=1,
                caption_source_closed=False,
            )
        )
        assert timeline.clock.now() == 0
        assert [block.id for block in presenter.snapshot().blocks] == [
            f"peer:{second}",
            f"self:{own}",
        ]
        assert presenter.snapshot().blocks[-1].secondary_text == "Self translation"
        await timeline.advance(0.2)
        await presenter.emit(caption(4, uuid4(), "other peer"))
        assert any(block.id == f"self:{own}" for block in presenter.snapshot().blocks)
        assert (
            next(
                block for block in presenter.snapshot().blocks if block.channel == "self"
            ).secondary_text
            == "Self translation"
        )
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_genuine_repeated_units_remain_distinct_and_new_visible_occurrence_resets_budget() -> (
    None
):
    timeline = Timeline()
    presenter = presenter_for(timeline)
    first, second = uuid4(), uuid4()
    try:
        await presenter.emit(caption(1, first, "yes", source=""))
        await presenter.emit(caption(2, second, "yes", source=""))
        assert len(presenter.snapshot().blocks) == 2
        await timeline.advance(0.5)
        await presenter.update_translation_enabled(False)
        assert presenter.snapshot().blocks == []
        await timeline.advance(0.4)
        await presenter.update_translation_enabled(True)
        entry = presenter._entries[("peer", first)]
        assert entry.visible_since == pytest.approx(0.9)
        assert entry.peer_protected_until == pytest.approx(2.9)
        await timeline.advance(1.2)
        assert len(presenter.snapshot().blocks) == 2
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_metadata_only_version_does_not_extend_actual_upper_reading_clock() -> None:
    timeline = Timeline()
    presenter = presenter_for(timeline)
    upper, lower = uuid4(), uuid4()
    try:
        await presenter.emit(caption(1, upper, "same page"))
        await presenter.emit(caption(2, lower, "lower"))
        await timeline.advance(0.8)
        await presenter.emit(caption(3, upper, "same page", revision=2))
        entry = presenter._entries[("peer", upper)]
        assert entry.last_meaningful_visible_at == 0.0
        assert entry.peer_protected_until == 2.0
        await timeline.advance(1.2)
        assert any(block.id == f"peer:{upper}" for block in presenter.snapshot().blocks)
        await timeline.advance(6)
        assert all(block.id != f"peer:{upper}" for block in presenter.snapshot().blocks)
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_calibration_changes_reflow_current_fragments_without_page_timer() -> None:
    timeline = Timeline()
    presenter = presenter_for(timeline)
    unit = uuid4()
    text = "가" * 64
    try:
        await presenter.emit(caption(1, unit, text))
        await presenter.update_calibration(OverlayCalibration(text_scale=2.0))
        assert (
            presenter.snapshot().blocks[0].primary_text
            == peer_translation_fragments(text, text_scale=2.0)[0]
        )
        await timeline.advance(0.5)
        assert (
            presenter.snapshot().blocks[0].primary_text
            == peer_translation_fragments(text, text_scale=2.0)[0]
        )
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_effective_layout_port_tracks_supported_large_calibration_in_join_estimate() -> None:
    timeline = Timeline()
    presenter = presenter_for(timeline)
    source = "가" * 50
    try:
        assert isinstance(presenter, PeerCaptionLayoutPort)
        initial_lines = estimate_peer_translation_lines(
            source, "ko", "ko", text_scale=presenter.peer_caption_text_scale
        )
        await presenter.update_calibration(OverlayCalibration(text_scale=1.2))
        effective_lines = estimate_peer_translation_lines(
            source, "ko", "ko", text_scale=presenter.peer_caption_text_scale
        )
        assert presenter.peer_caption_text_scale == 1.2
        assert initial_lines <= 2 < effective_lines
        assert effective_lines == pytest.approx(initial_lines * 1.2)
        assert len(peer_translation_fragments(source)) == 1
        assert (
            len(peer_translation_fragments(source, text_scale=presenter.peer_caption_text_scale))
            == 2
        )
    finally:
        await presenter.close()


def overflow_assignment(speaker: str, *, revision: str = "first-final") -> SpeakerAssignment:
    return SpeakerAssignment(
        attribution=SpeakerAttribution(
            state="identified",
            key=SpeakerKey("soniox", "same-scope", speaker),
            source="soniox",
            speaker_scope_id="same-scope",
        ),
        scope_order=(1, 1, 1),
        palette_overflow=True,
        source_text_range=(0, 6),
        source_text_revision=revision,
    )


def native_assignment(speaker: str | None, *, scope: str = "same-scope", order: int = 1):
    return SpeakerAssignment(
        SpeakerAttribution(
            "identified" if speaker is not None else "missing",
            SpeakerKey("soniox", scope, speaker) if speaker is not None else None,
            "soniox",
            scope,
        ),
        scope_order=(1, order, 0),
        palette_index=1 if speaker is not None else None,
    )


@pytest.mark.asyncio
async def test_native_preview_final_and_source_only_repair_settle_matching_presentation() -> None:
    timeline, surface = Timeline(), Surface()
    presenter = presenter_for(timeline, surface)
    unit = uuid4()
    known = native_assignment("B")
    try:
        await presenter.emit(
            caption(1, unit, "preview", final=False, source="provisional", assignment=known)
        )
        assert presenter.snapshot().blocks[0].speaker_style == "gray"
        await presenter.emit(
            caption(2, unit, "확정 번역", revision=2, source="final source", assignment=known)
        )
        settled = surface.snapshots[-1]
        assert settled.blocks[0].primary_text == "확정 번역"
        assert settled.blocks[0].secondary_text == "final source"
        assert settled.blocks[0].speaker_style == "cyan"
        assert presenter._entries[("peer", unit)].speaker_assignment == known
        assert presenter._entries[("peer", unit)].speaker_gray_reason is None
        await presenter.emit(
            caption(3, unit, "", revision=3, source="source-only repair", assignment=known)
        )
        repaired = presenter.snapshot()
        assert repaired.blocks[0].primary_text == "source-only repair"
        assert repaired.blocks[0].speaker_style == "cyan"
        assert presenter._entries[("peer", unit)].peer_source_only is True
        stale = await presenter.emit(
            caption(4, unit, "obsolete", revision=2, assignment=native_assignment(None))
        )
        assert stale.outcome == "stale"
        assert presenter.snapshot() == repaired
        payload = repaired.to_dict()
        assert payload["blocks"][0]["speaker_style"] == "cyan"
        assert "speaker_scope_id" not in str(payload)
        assert "local_speaker_id" not in str(payload)
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_native_attribution_repair_and_duplicate_preserve_fragments_and_lifetime() -> None:
    timeline, surface = Timeline(), Surface()
    presenter = presenter_for(timeline, surface)
    unit = uuid4()
    text = "가" * 64
    try:
        await presenter.emit(caption(1, unit, text, assignment=native_assignment(None)))
        await timeline.advance(0)
        before = [
            (block.id, block.primary_text, surface.expirations[block.id])
            for block in presenter.snapshot().blocks
        ]
        await timeline.advance(0.5)
        known = native_assignment("B")
        accepted = caption(2, unit, text, revision=2, assignment=known)
        assert (await presenter.emit(accepted)).outcome == "applied"
        assert all(block.speaker_style == "cyan" for block in presenter.snapshot().blocks)
        assert before == [
            (block.id, block.primary_text, surface.expirations[block.id])
            for block in presenter.snapshot().blocks
        ]
        snapshot = presenter.snapshot()
        duplicate = replace(
            accepted, event_id=str(uuid4()), seq=3, speaker_assignment=native_assignment(None)
        )
        assert (await presenter.emit(duplicate)).outcome == "stale"
        assert presenter.snapshot() == snapshot
        await timeline.advance(7.5)
        assert not presenter.snapshot().blocks
        late = await presenter.emit(caption(4, unit, text, revision=3, assignment=known))
        assert late.outcome == "stale"
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_native_gray_repairs_gain_overflow_divider_without_extending_reading() -> None:
    timeline, surface = Timeline(), Surface()
    presenter = presenter_for(timeline, surface)
    first, second = uuid4(), uuid4()
    try:
        await presenter.emit(caption(1, first, "first", assignment=native_assignment(None)))
        await presenter.emit(caption(2, second, "second", assignment=native_assignment(None)))
        deadlines = dict(surface.expirations)
        await timeline.advance(0.5)
        await presenter.emit(
            caption(3, first, "first", revision=2, assignment=overflow_assignment("E"))
        )
        assert presenter.snapshot().speaker_divider is False
        await presenter.emit(
            caption(4, second, "second", revision=2, assignment=overflow_assignment("F"))
        )
        snapshot = presenter.snapshot()
        assert [block.speaker_style for block in snapshot.blocks] == ["gray", "gray"]
        assert snapshot.speaker_divider is True
        assert surface.snapshots[-1].to_dict()["speaker_divider"] is True
        assert surface.expirations == deadlines
        assert all(
            entry.speaker_gray_reason == "palette_overflow" for entry in presenter._entries.values()
        )
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_native_revisions_preserve_handoff_gray_after_old_color_leaves() -> None:
    timeline = Timeline()
    presenter = presenter_for(timeline)
    old, handoff, later = uuid4(), uuid4(), uuid4()
    old_assignment = native_assignment("A", scope="old", order=1)
    new_assignment = native_assignment("A", scope="new", order=2)
    try:
        await presenter.emit(caption(1, old, "old", assignment=old_assignment))
        await presenter.emit(caption(2, handoff, "new", assignment=new_assignment))
        assert presenter._entries[("peer", handoff)].speaker_gray_reason == "scope_handoff"
        await presenter.emit(
            caption(3, old, "old corrected", revision=2, assignment=old_assignment)
        )
        assert presenter._entries[("peer", old)].speaker_style == "cyan"
        await timeline.advance(1)
        await presenter.emit(
            caption(4, later, "later", assignment=replace(new_assignment, scope_order=(1, 3, 0)))
        )
        await timeline.advance(1)
        assert ("peer", old) not in presenter._entries
        await presenter.emit(
            caption(
                5,
                handoff,
                "new corrected",
                revision=2,
                assignment=replace(new_assignment, source_text_revision="corrected"),
            )
        )
        assert presenter._entries[("peer", handoff)].speaker_gray_reason == "scope_handoff"
        assert presenter._entries[("peer", handoff)].speaker_style == "gray"
        assert presenter._entries[("peer", later)].speaker_style == "cyan"
        await presenter.emit(
            caption(
                6,
                handoff,
                "now unknown",
                revision=3,
                assignment=native_assignment(None, scope="new", order=2),
            )
        )
        assert presenter._entries[("peer", handoff)].speaker_gray_reason == "missing"
        await presenter.emit(
            caption(7, handoff, "known again", revision=4, assignment=new_assignment)
        )
        assert presenter._entries[("peer", handoff)].speaker_gray_reason == "scope_handoff"
        assert presenter._entries[("peer", handoff)].speaker_style == "gray"
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_other_provider_caption_revisions_keep_first_readable_style() -> None:
    timeline = Timeline()
    presenter = presenter_for(timeline)
    unit = uuid4()
    missing = SpeakerAssignment(SpeakerAttribution("missing", source="other"))
    known = replace(native_assignment("B"), attribution=SpeakerAttribution("non_diarized"))
    try:
        await presenter.emit(caption(1, unit, "first", assignment=missing))
        await presenter.emit(caption(2, unit, "repaired", revision=2, assignment=known))
        assert presenter._entries[("peer", unit)].speaker_style == "gray"
        assert presenter.snapshot().blocks[0].primary_text == "repaired"
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_cross_final_mixed_repair_clears_semantic_ranges_and_overflow_divider() -> None:
    timeline = Timeline()
    presenter = presenter_for(timeline)
    repaired, other = uuid4(), uuid4()
    initial_assignment = overflow_assignment("speaker-5")
    mixed = SpeakerAssignment(
        attribution=SpeakerAttribution("mixed", source="soniox", speaker_scope_id="same-scope"),
        scope_order=(1, 1, 1),
    )
    try:
        await presenter.emit(
            caption(1, repaired, "first", source="alpha,", assignment=initial_assignment)
        )
        await presenter.emit(
            caption(2, other, "second", assignment=overflow_assignment("speaker-6"))
        )
        first = presenter._entries[("peer", repaired)]
        initial_style = first.speaker_style
        assert initial_style == "gray"
        assert presenter.snapshot().speaker_divider is True
        receipt = await presenter.register_peer_caption(
            caption(3, repaired, "combined", revision=2, source="alpha, beta", assignment=mixed),
            publication_generation=1,
        )
        assert receipt.outcome == "applied"
        assert first.original_text == "alpha, beta"
        assert first.speaker_assignment is mixed
        assert first.speaker_assignment.attribution.state == "mixed"
        assert first.speaker_assignment.source_text_range is None
        assert first.speaker_assignment.source_text_revision is None
        assert first.speaker_gray_reason == "mixed"
        assert presenter.snapshot().speaker_divider is False
        stale = await presenter.emit(
            caption(4, repaired, "obsolete", revision=1, assignment=initial_assignment)
        )
        assert stale.outcome == "stale"
        assert first.speaker_assignment is mixed
        assert presenter.snapshot().speaker_divider is False
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_authoritative_identity_corrections_refresh_style_and_divider_together() -> None:
    timeline = Timeline()
    presenter = presenter_for(timeline)
    corrected, other = uuid4(), uuid4()
    try:
        await presenter.emit(caption(1, corrected, "first", assignment=overflow_assignment("five")))
        await presenter.emit(caption(2, other, "second", assignment=overflow_assignment("six")))
        assert presenter.snapshot().speaker_divider is True
        current = overflow_assignment("seven", revision="corrected-final")
        current = replace(current, source_text_range=(2, 12))
        await presenter.emit(caption(3, corrected, "corrected", revision=2, assignment=current))
        entry = presenter._entries[("peer", corrected)]
        assert entry.speaker_assignment is current
        assert entry.speaker_assignment.source_text_range == (2, 12)
        assert entry.speaker_assignment.source_text_revision == "corrected-final"
        assert entry.speaker_style == "gray"
        assert presenter.snapshot().speaker_divider is True
        same_speaker = overflow_assignment("six", revision="same-speaker-correction")
        await presenter.emit(
            caption(4, corrected, "same speaker", revision=3, assignment=same_speaker)
        )
        assert presenter.snapshot().speaker_divider is False
        allocated = replace(overflow_assignment("two"), palette_index=1, palette_overflow=False)
        await presenter.emit(
            caption(5, corrected, "allocated speaker", revision=4, assignment=allocated)
        )
        assert entry.speaker_assignment is allocated
        assert entry.speaker_style == "cyan"
        assert entry.speaker_gray_reason is None
        assert presenter.snapshot().speaker_divider is False
        missing = replace(
            allocated,
            attribution=SpeakerAttribution(
                "missing", source="soniox", speaker_scope_id="same-scope"
            ),
            palette_index=None,
        )
        await presenter.emit(
            caption(6, corrected, "unknown speaker", revision=5, assignment=missing)
        )
        assert entry.speaker_assignment is missing
        assert entry.speaker_style == "gray"
        assert presenter.snapshot().speaker_divider is False
    finally:
        await presenter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("show_original", [False, True])
@pytest.mark.parametrize("with_preview", [False, True])
async def test_source_only_settlement_replaces_preview_with_authoritative_fragments(
    show_original: bool,
    with_preview: bool,
) -> None:
    timeline = Timeline()
    presenter = presenter_for(timeline)
    presenter.show_peer_original = show_original
    unit = uuid4()
    source = "Authoritative source with all final words. " * 6
    try:
        if with_preview:
            await presenter.emit(caption(1, unit, "obsolete preview", final=False))
        settled = replace(
            caption(2, unit, "", revision=2, source=source),
            update_id="source-only-settlement",
        )
        receipt = await presenter.register_peer_caption(settled, publication_generation=1)
        assert receipt.outcome == "applied"
        assert timeline.clock.now() == 0
        entry = presenter._entries[("peer", unit)]
        assert entry.translation_text == ""
        assert entry.peer_source_only is True
        assert entry.peer_caption_final is True
        assert entry.peer_caption_revision == 2
        first = presenter.snapshot().blocks[0]
        assert first.primary_text == peer_translation_fragments(source)[0]
        assert first.peer_primary_is_source
        assert first.primary_language == "en"
        assert first.secondary_text == ""
        assert first.secondary_enabled is False
        assert first.update_id == "source-only-settlement"
        await timeline.advance(0.1)
        await presenter.update_calibration(OverlayCalibration(text_scale=1.2))
        assert (
            presenter.snapshot().blocks[0].primary_text
            == peer_translation_fragments(source, text_scale=1.2)[0]
        )
        late_preview = await presenter.emit(
            caption(3, unit, "late preview", revision=3, final=False)
        )
        obsolete = await presenter.emit(caption(4, unit, "obsolete final", revision=1))
        assert late_preview.outcome == obsolete.outcome == "stale"
        await presenter.emit(caption(5, unit, "successful later repair", revision=4, source=source))
        assert entry.peer_source_only is False
        assert presenter.snapshot().blocks[0].primary_text == "successful later repair"
        assert not presenter.snapshot().blocks[0].peer_primary_is_source
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_source_only_repair_absorbs_all_previews_and_rejects_obsolete_retirement() -> None:
    timeline, surface = Timeline(), Surface()
    presenter = presenter_for(timeline, surface)
    presenter.show_peer_original = False
    unit, preview, absent_preview, unrelated = uuid4(), uuid4(), uuid4(), uuid4()
    try:
        await presenter.emit(caption(1, unit, "first final"))
        await presenter.emit(caption(2, preview, "preview to absorb", final=False))
        await presenter.register_peer_caption(
            caption(
                3,
                unit,
                "",
                revision=3,
                source="first source and corrected next source",
                superseded=(preview, absent_preview),
            ),
            publication_generation=1,
        )
        assert len(surface.snapshots[-1].blocks) == 1
        assert surface.snapshots[-1].blocks[0].id == f"peer:{unit}"
        assert "corrected next source" in surface.snapshots[-1].blocks[0].primary_text
        assert ("peer", preview) not in presenter._entries
        for index, absorbed in enumerate((preview, absent_preview), start=4):
            late = await presenter.emit(
                caption(index, absorbed, "late absorbed final", revision=10)
            )
            assert late.outcome == "stale"
        await presenter.emit(caption(6, unrelated, "unrelated"))
        stale = await presenter.emit(
            caption(7, unit, "", revision=2, source="", superseded=(unrelated,))
        )
        assert stale.outcome == "stale"
        assert [block.id for block in presenter.snapshot().blocks] == [
            f"peer:{unit}",
            f"peer:{unrelated}",
        ]
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_empty_authoritative_retirement_cancels_fragments_without_waiting_or_resurrection() -> (
    None
):
    timeline = Timeline()
    presenter = presenter_for(timeline)
    preview, unrelated, absent = uuid4(), uuid4(), uuid4()
    try:
        await presenter.emit(caption(1, preview, "가" * 120, final=False))
        await presenter.emit(caption(2, unrelated, "unrelated final"))
        retired_absent = await presenter.register_peer_caption(
            caption(3, absent, "", revision=2, source=""), publication_generation=1
        )
        assert retired_absent.outcome == "applied"
        assert timeline.clock.now() == 0
        assert len(presenter.snapshot().blocks) == 2
        retired = await presenter.register_peer_caption(
            caption(4, preview, "", revision=2, source="", superseded=(absent,)),
            publication_generation=1,
        )
        assert retired.outcome == "applied"
        assert ("peer", preview) not in presenter._entries
        assert ("peer", preview) not in presenter._expiration_tasks
        assert [block.id for block in presenter.snapshot().blocks] == [f"peer:{unrelated}"]
        await timeline.advance(3.1)
        for index, unit in enumerate((preview, absent), start=5):
            late = await presenter.emit(caption(index, unit, "must not return", revision=5))
            assert late.outcome == "stale"
        assert [block.id for block in presenter.snapshot().blocks] == [f"peer:{unrelated}"]
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_legacy_local_empty_translation_keeps_existing_source_presentation() -> None:
    timeline = Timeline()
    presenter = presenter_for(timeline)
    unit = uuid4()
    try:
        await presenter.emit(caption(1, unit, "", revision=0, source="legacy local source"))
        entry = presenter._entries[("peer", unit)]
        assert entry.peer_source_only is False
        block = presenter.snapshot().blocks[0]
        assert block.primary_text == ""
        assert block.secondary_text == "legacy local source"
        await presenter.update_display_preferences(show_translation=True, show_peer_original=False)
        assert presenter.snapshot().blocks == []
        await presenter.emit(caption(2, unit, "", revision=0, source=""))
        assert ("peer", unit) in presenter._entries
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_superseding_final_uses_remaining_original_caption_admission_budget() -> None:
    timeline = Timeline()
    presenter = presenter_for(timeline)
    upper, lower, unit = uuid4(), uuid4(), uuid4()
    try:
        assert isinstance(presenter, PeerCaptionAdmissionPort)
        await presenter.emit(caption(1, upper, "가" * 40))
        await presenter.emit(caption(2, lower, "lower"))
        admission_started_at = timeline.clock.now()
        preview_receipt = await presenter.register_peer_caption(
            caption(3, unit, "waiting preview", final=False), publication_generation=1
        )
        assert preview_receipt.outcome == "registered"
        await timeline.advance(0.6)
        final_receipt = await presenter.register_peer_caption(
            caption(4, unit, "authoritative final", revision=2),
            admission_started_at=admission_started_at,
            publication_generation=1,
        )
        assert final_receipt.outcome == "registered" and final_receipt.scene_revision is None
        assert presenter.peer_fragment_state(unit, 0).registered_at == admission_started_at
        await timeline.advance(0.39)
        assert presenter.peer_fragment_state(unit, 0).pending
        await timeline.advance(0.01)
        assert not presenter.peer_fragment_state(unit, 0).pending
        assert timeline.clock.now() == pytest.approx(1.0)
        assert [block.id for block in presenter.snapshot().blocks] == [
            f"peer:{lower}",
            f"peer:{unit}",
        ]
        assert presenter.snapshot().blocks[-1].primary_text == "authoritative final"
        stale = await presenter.emit(caption(5, unit, "waiting preview", final=False))
        assert stale.outcome == "stale"
        assert presenter.application_receipt(preview_receipt.publication_id) is preview_receipt
        assert presenter.application_receipt(final_receipt.publication_id) is final_receipt
    finally:
        await presenter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("condition", "cause"),
    [
        ("unfrozen", "stale"),
        ("non-gemini", "stale"),
        ("split-evicted", "stale"),
        ("retired", "stale"),
        ("stale-order", "stale"),
        ("generation-retired", "publication_revoked"),
        ("revoked", "publication_revoked"),
    ],
)
async def test_expired_peer_preview_does_not_revive_disallowed_outputs(condition, cause):
    timeline = Timeline()
    presenter = presenter_for(timeline)
    unit = uuid4()
    lifetime = (
        None
        if condition == "non-gemini"
        else PeerPreviewLifetime(None if condition == "unfrozen" else 0.6)
    )
    text = "가" * 64 if condition == "split-evicted" else "preview"
    scope = dict(turn_kind="peer", turn_generation=1, turn_order=1)
    try:
        preview = replace(
            caption(1, unit, text, final=False), peer_preview_lifetime=lifetime, **scope
        )
        receipt = await presenter.register_peer_caption(preview, publication_generation=1)
        assert receipt.outcome == "applied"
        await timeline.advance(0)
        if condition == "split-evicted":
            await presenter.emit(
                replace(
                    caption(2, uuid4(), "newer"), turn_kind="peer", turn_generation=1, turn_order=2
                )
            )
            await timeline.advance(1)
            assert presenter.peer_fragment_state(unit, 0).departed
            assert not presenter.peer_fragment_state(unit, 1).departed
            await timeline.advance(7.01)
        else:
            await timeline.advance(8)
        assert presenter.peer_fragment_states(unit) == ()
        if condition == "retired":
            retirement = replace(
                caption(3, unit, "", revision=2, source=""), peer_preview_lifetime=lifetime, **scope
            )
            assert (
                await presenter.register_peer_caption(retirement, publication_generation=1)
            ).outcome == "applied"
        elif condition == "stale-order":
            await presenter.emit(
                replace(
                    caption(3, uuid4(), "newer"), turn_kind="peer", turn_generation=1, turn_order=2
                )
            )
            await timeline.advance(8)
        elif condition == "generation-retired":
            presenter.retire_peer_generation(1)
        before = presenter.snapshot().blocks
        settled = replace(
            caption(4, unit, "final", revision=3), peer_preview_lifetime=lifetime, **scope
        )
        result = await presenter.register_peer_caption(
            settled, publication_generation=1, is_current=lambda: condition != "revoked"
        )
        assert result.cause == cause
        assert presenter.snapshot().blocks == before
    finally:
        await presenter.close()


@pytest.mark.asyncio
async def test_frozen_preview_final_revises_surviving_fragment_without_replaying_expired_head():
    timeline = Timeline()
    presenter = presenter_for(timeline)
    unit = uuid4()
    lifetime = PeerPreviewLifetime(1.6)
    scope = dict(turn_kind="peer", turn_generation=1, turn_order=1, peer_preview_lifetime=lifetime)
    text = "가" * 64
    head = peer_translation_fragments(text)[0].replace("\n", "")
    try:
        await presenter.register_peer_caption(
            replace(caption(1, unit, head, final=False), **scope), publication_generation=1
        )
        await timeline.advance(1)
        await presenter.register_peer_caption(
            replace(caption(2, unit, text, revision=2, final=False), **scope),
            publication_generation=1,
        )
        assert presenter.peer_fragment_state(unit, 0).expires_at == 8
        tail = presenter.peer_fragment_state(unit, 1)
        assert tail.expires_at == 9
        await timeline.advance(7.01)
        assert [block.id for block in presenter.snapshot().blocks] == [tail.id]
        final_text = "나" * 64
        result = await presenter.register_peer_caption(
            replace(caption(3, unit, final_text, revision=3), **scope), publication_generation=1
        )
        assert result.outcome == "applied"
        assert [(block.id, block.primary_text) for block in presenter.snapshot().blocks] == [
            (tail.id, peer_translation_fragments(final_text)[1])
        ]
    finally:
        await presenter.close()
