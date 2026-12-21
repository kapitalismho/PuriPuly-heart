from __future__ import annotations

from uuid import uuid4

from puripuly_heart.core.speaker_identity import PeerSpeakerIdentityAllocator
from puripuly_heart.domain.models import FinalSpeakerRun, Transcript


def test_game_audio_speakers_never_use_a_connected_persons_color():
    allocator = PeerSpeakerIdentityAllocator()
    order = 0

    def color(speaker):
        nonlocal order
        order += 1
        run = FinalSpeakerRun(
            "hi", speaker, "room", source="diarizer", attribution_state="identified"
        )
        transcript = Transcript(
            uuid4(),
            "hi",
            True,
            0.0,
            "peer",
            final_speaker_runs=(run,),
            publication_generation=1,
            source_order=order,
        )
        return allocator.observe(transcript, child_sequence=0).palette_index

    assert (color("one"), color("two")) == (0, 1)
    allocator.reserve((1, 2))
    assert color("one") == 0
    assert color("two") == 3
    assert color("three") is None
    allocator.reserve(())
    assert (color("two"), color("three")) == (3, 2)
