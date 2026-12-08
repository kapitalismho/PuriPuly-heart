"""Matched Basic scroll inputs for the production desktop renderer probe."""

from __future__ import annotations

from dataclasses import replace
from uuid import UUID

from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.overlay.presenter import OverlayPresenter
from puripuly_heart.core.overlay.protocol import (
    OverlayPresentationBlock,
    OverlayPresentationSnapshot,
)
from puripuly_heart.core.overlay.sink import OverlayEventAdapter
from puripuly_heart.core.speaker_identity import PeerSpeakerIdentityAllocator
from puripuly_heart.domain.models import FinalSpeakerRun, Transcript


def _replay():
    def card(seq, label, main, secondary="", *, style=None, lang="ko", secondary_lang="ja"):
        return OverlayPresentationBlock(
            id=label,
            occupant_key=label,
            appearance_seq=seq,
            channel="peer" if style else "self",
            block_variant="finalized" if style else "active_self",
            primary_text=f"{label} · {main}",
            secondary_text=secondary,
            secondary_enabled=True,
            primary_language=lang,
            secondary_language=secondary_lang,
            speaker_style=style,
        )

    s1 = card(1, "S1", "다리 너머의 파란 하늘")
    s1t = replace(s1, secondary_text="橋の向こうの青い空")
    p1 = card(
        2,
        "P1",
        "橋の向こうに青い空が見えます。川沿いの静かな道を歩いて、駅の近くの小さな喫茶店でひと休みしましょう。",
        "다리 너머에서 만나요",
        style="cyan",
        lang="ja",
        secondary_lang="ko",
    )
    s2 = card(3, "S2", "산책을 마치고 돌아왔어요", "散歩から帰りました")
    p2 = card(4, "P2", "도서관에서 다시 만나요", "在图书馆见", style="coral", secondary_lang="zh")
    final = replace(p2, primary_text="P2 · 공원을 지나 도서관에서 다시 만나요")
    head = card(
        5,
        "P3a",
        "雨后的海岸线沿着弯曲的小路延伸，路灯下的脚步声越来越近。我们走过小桥，在能听到海浪的地方停下来看看远方。",
        "비가 그친 바닷길",
        style="gold",
        lang="zh",
        secondary_lang="ko",
    )
    head = replace(head, logical_turn_key="peer:P3")
    tail = replace(
        card(
            6,
            "P3b",
            "天边的云被晚霞染成金色。",
            style=head.speaker_style,
            lang="zh",
            secondary_lang="ko",
        ),
        logical_turn_key=head.logical_turn_key,
    )
    yield 0.0, "first_self", [s1]
    yield 0.8, "self_translation", [s1t]
    yield 1.1, "peer_joins", [s1t, p1]
    yield 1.5, "self_still_hidden", [s1t, p1]
    yield 0.7, "self_admitted", [p1, s2]
    yield 2.1, "peer_preview", [s2, p2]
    yield 4.0, "peer_final", [s2, final]
    yield 1.5, "fragment_head", [final, head]
    yield 1.1, "fragment_tail", [head, tail]
    yield 6.9, "expire_upper_peer", [tail]
    yield 1.1, "expire_last_fragment", []

    yield 0.35, "lone_peer", [p1]
    yield 0.35, "insert_above_peer", [s1t, p1]
    yield 0.35, "expire_lower_recenter_down", [s1t]

    def fresh(sample, label, seq):
        return replace(
            sample,
            id=label,
            occupant_key=label,
            appearance_seq=seq,
            logical_turn_key=None,
            primary_text=f"{label} · {sample.primary_text.partition(' · ')[2]}",
        )

    p4 = fresh(p1, "P4", 7)
    s3 = fresh(s2, "S3", 8)
    yield 0.35, "disjoint_pair_after_expiry", [p4, s3]
    yield 0.35, "expire_upper_recenter_up", [s3]
    yield 0.35, "restore_two", [p4, s3]
    yield 0.35, "expire_lower_peer_down", [p4]
    yield 0.35, "two_before_interrupt", [s1t, p4]
    s4 = fresh(s2, "S4", 9)
    yield 0.35, "scroll_before_reverse", [p4, replace(s4, secondary_text="")]
    yield 0.055, "revision_and_fill", [replace(p4, secondary_text="수정한 번역"), s4]
    yield 0.045, "reverse_to_bottom", [p4]
    yield 0.40, "source_before_next", [s1t, p4]
    s5 = fresh(s2, "S5", 10)
    p5 = fresh(p2, "P5", 11)
    yield 0.35, "scroll_before_retarget", [p4, s5]
    yield 0.08, "retarget_same_direction", [s5, p5]
    p6 = fresh(head, "P6", 12)
    yield 0.40, "before_replacement", [p5, p6]
    s6 = fresh(s1t, "S6", 13)
    p7 = fresh(p1, "P7", 14)
    yield 0.07, "disjoint_replacement_during_motion", [s6, p7]
    s7 = fresh(s2, "S7", 15)
    yield 0.35, "before_clear", [p7, s7]
    yield 0.07, "clear_active", []
    yield 0.40, "fresh_after_clear", [fresh(tail, "P8", 16)]


async def fixture():
    cases = [
        (delay, label, OverlayPresentationSnapshot(blocks=blocks))
        for delay, label, blocks in _replay()
    ]
    appearance_base = max(b.appearance_seq for _, _, scene in cases for b in scene.blocks)
    allocator = PeerSpeakerIdentityAllocator()
    clock = FakeClock()
    adapter = OverlayEventAdapter(clock=clock)
    presenter = OverlayPresenter(calibration=OverlayCalibration(), clock=clock)
    overflow_cases = {
        "E": ("overflow_lone", "East"),
        "F": ("overflow_pair", "Follow the surviving middle speaker"),
        "G": ("overflow_rotation", "Gate"),
    }
    try:
        for order, speaker in enumerate("ABCDEFG", 1):
            clock.advance(3.1)
            source = f"화자 {speaker}"
            turn = Transcript(
                utterance_id=UUID(int=order),
                channel="peer",
                text=source,
                is_final=True,
                publication_generation=1,
                source_order=order,
                final_speaker_runs=(
                    FinalSpeakerRun(
                        source,
                        speaker,
                        "basic-scroll",
                        source="soniox",
                        attribution_state="identified",
                    ),
                ),
            )
            assignment = allocator.observe(turn, child_sequence=0)
            if speaker not in overflow_cases:
                continue
            label, translation = overflow_cases[speaker]
            await presenter.emit(
                adapter.translation_final(
                    utterance_id=turn.utterance_id,
                    channel="peer",
                    text=translation,
                    source_text=source,
                    target_language="en",
                    source_language="ko",
                    applied_context_mode="integrated",
                    update_id=label,
                    speaker_assignment=assignment,
                )
            )
            scene = presenter.snapshot()
            blocks = [
                replace(block, appearance_seq=appearance_base + block.appearance_seq)
                for block in scene.blocks
            ]
            cases.append((0.45, label, replace(scene, blocks=blocks)))
    finally:
        await presenter.close()
    return cases
