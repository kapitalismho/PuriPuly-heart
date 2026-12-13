from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from uuid import UUID, uuid4, uuid5

from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.overlay.presenter import OverlayPresenter
from puripuly_heart.core.overlay.protocol import OverlayPresentationSnapshot
from puripuly_heart.core.overlay.sink import (
    SelfActiveUpdate,
    TranslationFinal,
    TranslationStreamUpdate,
)
from puripuly_heart.domain.models import SpeakerAssignment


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


def identity(number: int) -> UUID:
    return UUID(int=number)


def fragment_id(unit: UUID, index: int) -> str:
    return f"peer:{unit if index == 0 else uuid5(unit, f'fragment:{index}')}"


def own_speech(seq: int = 100) -> SelfActiveUpdate:
    unit = identity(900)
    return SelfActiveUpdate(
        event_id=f"self-{seq}",
        seq=seq,
        utterance_id=unit,
        channel="self",
        created_at=0,
        text="Self source",
        secondary_text="Self translation",
        occupant_key=f"self:{unit}",
        caption_revision=seq,
        caption_source_closed=False,
    )
