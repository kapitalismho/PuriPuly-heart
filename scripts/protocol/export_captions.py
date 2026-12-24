"""Write what the Python caption presenter shows for typed lines to protocol/values/captions.

python scripts/protocol/export_captions.py            write every file
python scripts/protocol/export_captions.py --check    compare with the files already there

typed-lines.json   lines, translations, failures, waits and display changes in many orders,
                   and the captions after each of them
all-lines.json     the same for everything captions are made of: the other side's pieces, the user's
                   spoken and typed lines and voices that translate directly
fragments.json     texts, text scales, the fragments they are cut into and their reading times
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid5

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/captions"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

SEQUENCES = 60
STEPS = 24
WAITS = (0.5, 1.0, 3.0, 4.5, 8.0)
ALL_SEQUENCES = 120
ALL_STEPS = 45
FRAGMENT_TEXTS = 260
WORDS = {
    "en": ("so", "I", "think", "we", "should", "go", "3.14", "extraordinarily", "(really)", "U.S."),
    "ko": ("그래서", "나는", "오늘", "漢字", "친구랑", "3.14", "했습니다", "OK"),
    "ja": ("今日は", "とても", "良い", "天気", "ですね", "「はい」", "OK", "行きましょう"),
}
ENDS = ("", "", "", "", ",", ".", "?", "!", "...", "。", "、", ".\n", "\r\n\r\n", '."', " 😀")
READABLE = re.compile(r"[가-힣一-鿿々]+")


async def sequence(seed: int) -> list[dict[str, Any]]:
    from puripuly_heart.core.overlay.sink import (
        SelfTranscriptFinal,
        TranslationFinal,
        UtteranceClosed,
    )
    from tests.helpers.caption_timeline import Timeline, presenter_for

    choose = random.Random(seed)
    timeline = Timeline()
    presenter = presenter_for(timeline)
    waiting: list[int] = []
    lines = 0
    events = 0

    async def emit(kind: type, line: int, **fields: Any) -> None:
        nonlocal events
        events += 1
        await presenter.emit(
            kind(
                event_id=str(events),
                seq=events,
                utterance_id=UUID(int=line),
                channel="self",
                created_at=timeline.clock.now(),
                **fields,
            )
        )

    steps = []
    for _ in range(STEPS):
        event = choose.choices(("typed", "translated", "failed", "wait", "view"), (5, 5, 1, 4, 1))[
            0
        ]
        step: dict[str, Any] = {"event": event}
        if event == "typed":
            lines += 1
            waiting.append(lines)
            step["line"] = lines
            await emit(
                SelfTranscriptFinal,
                lines,
                text=f" line {lines} ",
                source_language="ko",
                target_language="en",
            )
        elif event in ("translated", "failed"):
            if not waiting:
                continue
            line = waiting.pop(choose.randrange(len(waiting)))
            step["line"] = line
            if event == "translated":
                await emit(
                    TranslationFinal,
                    line,
                    text=f"translation {line}",
                    source_language="ko",
                    target_language="en",
                )
            await emit(UtteranceClosed, line, is_final=event == "translated")
        elif event == "wait":
            seconds = choose.choice(WAITS)
            step["ms"] = round(seconds * 1000)
            await timeline.advance(seconds)
        else:
            step["show_translation"] = choose.random() < 0.5
            await presenter.update_display_preferences(
                show_translation=step["show_translation"], show_peer_original=True
            )
        await timeline.advance(0)
        snapshot = presenter.snapshot()
        expirations = presenter.snapshot_expirations()
        step["lower_slot"] = snapshot.lower_slot
        step["blocks"] = [
            {
                "line": UUID(block.id.split(":", 1)[1]).int,
                "appearance": block.appearance_seq,
                "variant": block.block_variant,
                "primary": [block.primary_text, block.primary_language],
                "secondary": (
                    [block.secondary_text, block.secondary_language]
                    if block.secondary_enabled and block.secondary_text
                    else None
                ),
                "secondary_enabled": block.secondary_enabled,
                "expires_ms": round((expirations[block.id] or 0) * 1000),
            }
            for block in snapshot.blocks
        ]
        steps.append(step)
    await presenter.close()
    return steps


def text_of(choose: random.Random, language: str, words: int) -> str:
    parts = []
    for _ in range(words):
        parts.append(choose.choice(WORDS[language]) + choose.choice(ENDS))
    joint = "" if language == "ja" and choose.random() < 0.7 else " "
    return joint.join(parts).strip() or "OK"


class Readings:
    generation = 0

    def signature(self, text: str, context: Any) -> tuple[str, Any] | None:
        return (text, context) if READABLE.search(text) else None

    def eligible(self, text: str, context: Any, *, start: int, end: int) -> bool:
        return READABLE.search(text, start, end) is not None

    def lookup(self, text: str, context: Any) -> Any:
        from puripuly_heart.core.readings import ReadingAnnotation, ReadingSpan

        spans = []
        offset = 0
        for match in READABLE.finditer(text):
            if offset < match.start():
                spans.append(ReadingSpan(offset, match.start(), text[offset : match.start()]))
            spans.append(ReadingSpan(*match.span(), match.group(), "a", "ko", "rr"))
            offset = match.end()
        if offset < len(text):
            spans.append(ReadingSpan(offset, len(text), text[offset:]))
        return ReadingAnnotation(text, tuple(spans))


@dataclass
class Known:
    """What the other side's piece was when it was last told."""

    told: dict[str, Any]
    revision: int
    current: list[bool] = field(default_factory=lambda: [True])
    lifetime: Any = None
    lineage: Any = None


class Room:
    """Python captions behind the real projection, told in the terms the Rust captions use."""

    def __init__(self, seed: int) -> None:
        from puripuly_heart.core.orchestrator.configuration import (
            TranslationRuntimeConfig,
            TranslationRuntimeConfigSnapshot,
        )
        from puripuly_heart.core.orchestrator.translation_output_projection import (
            TranslationOutputProjectionOwner,
        )
        from puripuly_heart.core.overlay.sink import OverlayEventAdapter
        from tests.helpers.caption_timeline import Timeline, presenter_for

        room = self

        class Projection(TranslationOutputProjectionOwner):
            has_overlay_destination = True

            async def publish_ui(self, message: Any) -> None:
                return None

            async def publish_overlay_event(self, event: Any, **_: Any) -> None:
                await room.emit(event)

            def _record_conversation(self, **_: Any) -> None:
                return None

        self.choose = random.Random(seed)
        self.timeline = Timeline()
        self.presenter = presenter_for(self.timeline)
        self.presenter.reading_service = Readings()
        self.configuration = TranslationRuntimeConfigSnapshot(1, TranslationRuntimeConfig())
        self.projection = Projection(
            output_runtime=MagicMock(
                state="open",
                publish_self_turn=AsyncMock(),
                overlay_event_adapter=OverlayEventAdapter(),
            ),
            ui_messages=MagicMock(),
            diagnostics=MagicMock(),
            clock=self.timeline.clock,
            reserve_direct_voice_turn=lambda channel: (0, self.last),
        )
        self.seq = 0
        self.last = 0
        self.generation = 1
        self.pieces: dict[int, Known] = {}
        self.stopped: set[int] = set()
        self.own: dict[int, dict[str, Any]] = {}
        self.voices: dict[int, dict[str, Any]] = {}
        self.revisions: dict[int, int] = {}
        self.content = {"translation": True, "original": True, "translating": True}
        self.scale = 1.0
        self.scopes = 1
        self.events: list[dict[str, Any]] = []

    async def emit(self, event: Any) -> bool:
        self.seq += 1000
        self.presenter._appearance_seq = self.seq
        event = replace(event, seq=self.seq, event_id=str(self.seq), sequence_namespace=0)
        if event.channel == "peer" and event.direct_voice_is_current is None:
            receipt = await self.presenter.register_peer_caption(
                event, publication_generation=self.generation
            )
        else:
            receipt = await self.presenter.emit(event)
        return receipt.outcome in ("applied", "registered")

    def next(self) -> int:
        self.last += 1
        return self.last

    def fields(self, line: int, channel: str) -> dict[str, Any]:
        return {
            "event_id": "",
            "seq": 0,
            "utterance_id": UUID(int=line),
            "channel": channel,
            "created_at": 0.0,
        }

    def voice(self) -> list[Any]:
        kind = self.choose.choices(("undivided", "unclear", "known"), (2, 1, 7))[0]
        if kind != "known":
            return [kind]
        if self.choose.random() < 0.12:
            self.scopes += 1
        scope = max(1, self.scopes - (self.choose.random() < 0.15))
        speaker = self.choose.randrange(7)
        return [kind, "soniox", str(scope), str(speaker), speaker if speaker < 4 else None]

    def assignment(self, voice: list[Any], place: int) -> Any:
        from puripuly_heart.domain.models import SpeakerAssignment, SpeakerAttribution, SpeakerKey

        order = (0, place, 0)
        if voice[0] == "undivided":
            return SpeakerAssignment(SpeakerAttribution("non_diarized"), order)
        if voice[0] == "unclear":
            return SpeakerAssignment(SpeakerAttribution("mixed", None, "soniox", ""), order)
        _, service, scope, label, color = voice
        return SpeakerAssignment(
            SpeakerAttribution("identified", SpeakerKey(service, scope, label), service, scope),
            order,
            color,
            color is None,
        )

    def visible_pieces(self) -> list[int]:
        entries = self.presenter._entries
        return [
            line
            for line, known in self.pieces.items()
            if ("peer", UUID(int=line)) in entries and line not in self.stopped
        ]

    async def piece(self, plain: bool = False, lineage: Any = None, **told: Any) -> None:
        from puripuly_heart.core.overlay.sink import (
            PeerCaptionRevision,
            PeerPreviewLifetime,
            PeerTranscriptFinal,
            TranslationFinal,
            TranslationStreamUpdate,
            UtteranceClosed,
        )

        line = told["id"]
        told = {
            "place": line,
            "translation": None,
            "preview": False,
            "as_original": False,
            "absorbs": [],
            "needs": [],
            **told,
        }
        self.events.append({"piece": told})
        before = self.pieces.get(line)
        revision = 0 if plain else (before.revision + 1 if before else 1)
        known = Known(told, revision, lineage=lineage or (before.lineage if before else None))
        self.pieces[line] = known
        languages = {"source_language": "en", "target_language": "ko"}
        assignment = self.assignment(told["voice"], told["place"])
        if told["as_original"]:
            fields = self.fields(line, "peer")
            await self.emit(
                PeerTranscriptFinal(
                    **fields, text=told["source"], speaker_assignment=assignment, **languages
                )
            )
            self.presenter._entries["peer", UUID(int=line)].speaker_assignment = assignment
            await self.emit(UtteranceClosed(**self.fields(line, "peer")))
            return
        common = {
            "text": told["translation"] or "",
            "source_text": told["source"],
            "speaker_assignment": assignment,
            "peer_caption_revision": revision,
            "peer_superseded_unit_ids": tuple(UUID(int=unit) for unit in told["absorbs"]),
            "update_id": f"{line}:{revision}",
            **languages,
        }
        if told["preview"]:
            known.lifetime = PeerPreviewLifetime() if told["place"] % 2 else None
            known.current = [True]
            fields = self.fields(line, "peer")
            await self.emit(
                TranslationStreamUpdate(
                    **fields,
                    **common,
                    peer_preview_is_current=lambda: known.current[0],
                    peer_preview_lifetime=known.lifetime,
                )
            )
            return
        if known.lineage is not None:
            common["peer_lineage_revision"] = PeerCaptionRevision(
                known.lineage, tuple(UUID(int=unit) for unit in told["needs"])
            )
        taken = await self.emit(TranslationFinal(**self.fields(line, "peer"), **common))
        if not taken and before is not None:
            self.pieces[line] = before
        elif not taken and told["needs"]:
            del self.pieces[line]
        if plain:
            await self.emit(UtteranceClosed(**self.fields(line, "peer")))

    def said(self, longest: int = 14) -> dict[str, Any]:
        choose = self.choose
        return {
            "source": text_of(choose, "ja", choose.randint(1, 5)),
            "translation": text_of(choose, "ko", choose.randint(1, longest)),
        }

    async def new_piece(self) -> None:
        kind = self.choose.choices(("cloud", "plain", "original", "untranslated"), (6, 2, 2, 1))[0]
        lineage = None
        if kind == "cloud":
            family = [known.lineage for known in self.pieces.values() if known.lineage is not None]
            if (
                family
                and self.choose.random() < 0.7
                and self.presenter.peer_caption_lineage_is_live(family[-1])
            ):
                lineage = family[-1]
            else:
                lineage = self.presenter.open_peer_caption_lineage()
        said = self.said()
        if kind in ("original", "untranslated"):
            said["translation"] = None
        line = self.next()
        await self.piece(
            plain=kind in ("plain", "original"),
            lineage=lineage,
            id=line,
            voice=["undivided"] if kind == "original" else self.voice(),
            as_original=kind == "original",
            **said,
        )

    async def preview(self) -> None:
        early = [
            line
            for line, known in self.pieces.items()
            if known.told["preview"] and known.current[0] and line not in self.stopped
        ]
        line = self.choose.choice(early) if early and self.choose.random() < 0.6 else self.next()
        await self.piece(id=line, voice=["unclear"], preview=True, **self.said())

    async def settle(self) -> None:
        early = [
            line
            for line, known in self.pieces.items()
            if known.told["preview"] and line not in self.stopped
        ]
        if not early:
            return
        line = self.choose.choice(early)
        said = self.said()
        if self.choose.random() < 0.3:
            said["translation"] = self.pieces[line].told["translation"]
        await self.piece(id=line, voice=self.voice(), **said)

    async def freeze(self) -> None:
        early = [
            line
            for line, known in self.pieces.items()
            if known.told["preview"] and known.current[0] and line not in self.stopped
        ]
        if not early:
            return
        line = self.choose.choice(early)
        known = self.pieces[line]
        known.current[0] = False
        if known.lifetime is not None:
            known.lifetime.deadline_at = self.timeline.clock.now()
        self.events.append({"frozen": [line, known.lifetime is not None]})

    async def revise(self) -> None:
        final = [
            line
            for line, known in self.pieces.items()
            if known.lineage is not None and line not in self.stopped
        ]
        if not final:
            return
        line = self.choose.choice(final[-4:])
        told = self.pieces[line].told
        more: dict[str, Any] = {}
        lineage = self.pieces[line].lineage
        others = [
            other for other in final[-4:] if other != line and self.pieces[other].lineage is lineage
        ]
        if others and self.choose.random() < 0.4:
            other = self.choose.choice(others)
            more = {"needs": [other]}
            if self.choose.random() < 0.6:
                more["absorbs"] = [other]
        voice = told["voice"] if self.choose.random() < 0.7 else self.voice()
        said = self.said()
        if more and self.choose.random() < 0.4:
            line, voice = self.next(), self.voice()
            await self.piece(id=line, voice=voice, lineage=lineage, **said, **more)
            return
        await self.piece(id=line, voice=voice, **said, **{"needs": [line], **more})

    async def recolor(self) -> None:
        from puripuly_heart.core.overlay.sink import PeerCaptionRevision, TranslationFinal

        final = [line for line in self.visible_pieces() if self.pieces[line].lineage is not None]
        if not final:
            return
        line = self.choose.choice(final)
        known = self.pieces[line]
        voice = self.voice()
        if voice[0] == "undivided":
            return
        known.told = {**known.told, "voice": voice}
        self.events.append({"piece": {**known.told, "absorbs": [], "needs": []}})
        await self.emit(
            TranslationFinal(
                **self.fields(line, "peer"),
                text="",
                source_language="en",
                target_language="ko",
                speaker_assignment=self.assignment(voice, known.told["place"]),
                peer_lineage_revision=PeerCaptionRevision(known.lineage, attribution_only=True),
            )
        )

    async def gone(self) -> None:
        from puripuly_heart.core.overlay.sink import TranslationFinal

        early = [
            line
            for line, known in self.pieces.items()
            if known.told["preview"] and line not in self.stopped
        ]
        if not early:
            return
        line = self.choose.choice(early)
        known = self.pieces.pop(line)
        self.stopped.add(line)
        self.events.append({"gone": line})
        await self.emit(
            TranslationFinal(
                **self.fields(line, "peer"),
                text="",
                source_language="en",
                target_language="ko",
                peer_caption_revision=known.revision + 1,
            )
        )

    async def stop(self) -> None:
        self.presenter.retire_peer_generation(self.generation)
        self.generation += 1
        self.stopped.update(self.pieces)
        self.events.append({"stopped": True})

    def turn(self, line: int, **told: Any) -> dict[str, Any]:
        turn = {"id": line, "place": line, **told}
        self.events.append({"turn": turn})
        return turn

    def own_line_comes(self, line: int) -> None:
        from puripuly_heart.core.orchestrator.translation_output_projection import (
            _SelfPresentationAuthority,
        )

        self.projection._dashboard_order("self", UUID(int=line))
        current = self.projection._self_presentation_authority
        if (
            current is None
            or current.order_watermark is None
            or (0, line) > current.order_watermark
        ):
            self.projection._set_non_direct_self_authority(
                _SelfPresentationAuthority((0, line), UUID(int=line))
            )

    async def typed(self) -> None:
        from puripuly_heart.core.overlay.sink import SelfTranscriptFinal

        line = self.next()
        text = text_of(self.choose, "ko", 2)
        self.own[line] = {"origin": "typed", "source": text}
        self.turn(line, channel="own", origin="typed", source=text, state="pending", phase="closed")
        self.own_line_comes(line)
        await self.emit(
            SelfTranscriptFinal(
                **self.fields(line, "self"),
                text=text,
                source_language="ko",
                target_language="en",
            )
        )

    async def typed_result(self, line: int) -> None:
        from puripuly_heart.core.overlay.sink import TranslationFinal, UtteranceClosed

        source = self.own.pop(line)["source"]
        translated = self.choose.random() < 0.8
        text = text_of(self.choose, "en", 2) if translated else ""
        self.turn(
            line,
            channel="own",
            origin="typed",
            source=source,
            state="ready" if translated else "failed",
            translation=text,
            phase="complete" if translated else "failed",
        )
        if translated:
            await self.emit(
                TranslationFinal(
                    **self.fields(line, "self"),
                    text=text,
                    source_language="ko",
                    target_language="en",
                )
            )
        await self.emit(UtteranceClosed(**self.fields(line, "self"), is_final=translated))

    async def spoken(self) -> None:
        from puripuly_heart.domain.events import SelfTurnPresentation, SelfTurnTargetPresentation
        from puripuly_heart.domain.models import Translation

        choose = self.choose
        open_lines = [line for line, own in self.own.items() if own["origin"] == "spoken"]
        if open_lines and choose.random() < 0.8:
            line = choose.choice(open_lines)
            own = self.own[line]
        else:
            line = self.next()
            own = {"origin": "spoken", "source": "", "closed": False, "changes": 0}
            self.own[line] = own
        grows = not own["closed"] and choose.random() < 0.7
        if grows or not own["source"]:
            own["source"] = (own["source"] + " " + text_of(choose, "ko", 1)).strip()
            own["changes"] += 1
        own["closed"] = own["closed"] or choose.random() < 0.3
        state = choose.choice(("pending", "ready", "ready"))
        phase = "closed" if own["closed"] else "open"
        if own["closed"] and choose.random() < 0.5:
            phase = choose.choice(("complete", "complete", "failed", "cancelled", "expired"))
            state = {"complete": choose.choice(("ready", "source_only"))}.get(phase, phase)
        text = text_of(choose, "en", 2) if state == "ready" else ""
        self.turn(
            line,
            channel="own",
            origin="spoken",
            source=own["source"],
            state=state,
            translation=text,
            phase=phase,
        )
        self.own_line_comes(line)
        if phase in ("complete", "failed", "cancelled", "expired"):
            del self.own[line]
        self.revisions[line] = self.revisions.get(line, 0) + 1
        await self.projection._project_self_caption(
            SelfTurnPresentation(
                utterance_id=UUID(int=line),
                turn_generation=0,
                turn_order=line,
                revision=self.revisions[line],
                source_revision=own["changes"],
                source_text=own["source"],
                source_language="ko",
                source_closed=own["closed"],
                status="active" if phase in ("open", "closed") else phase,
                targets=(
                    SelfTurnTargetPresentation(
                        "en",
                        own["changes"],
                        state,
                        (
                            Translation(
                                UUID(int=line),
                                text,
                                source_language="ko",
                                target_language="en",
                                channel="self",
                            )
                            if text
                            else None
                        ),
                    ),
                ),
                created_at=0.0,
            ),
            self.configuration,
        )

    async def direct(self) -> None:
        choose = self.choose
        if self.voices and choose.random() < 0.8:
            line = choose.choice(list(self.voices))
        else:
            line = self.next()
            channel = choose.choice(("own", "peer"))
            self.voices[line] = {"channel": channel, "source": "", "translation": ""}
            self.projection.reserve_direct_voice(
                "self" if channel == "own" else "peer", UUID(int=line)
            )
        voice = self.voices[line]
        for name, language in (("source", "ja"), ("translation", "ko")):
            if choose.random() < 0.6:
                size = choose.choice((1, 1, 2, 60))
                voice[name] = (voice[name] + " " + text_of(choose, language, size)).strip()
        final = choose.random() < 0.25
        own = voice["channel"] == "own"
        self.turn(
            line,
            channel=voice["channel"],
            origin="direct",
            source=voice["source"],
            source_language="ja",
            target_language="ko",
            state="ready" if voice["translation"] else "failed" if final else "pending",
            translation=voice["translation"],
            phase="complete" if final else "open",
        )
        self.revisions[line] = self.revisions.get(line, 0) + 1
        await self.projection.publish_direct_voice(
            SimpleNamespace(
                channel="self" if own else "peer",
                utterance_id=UUID(int=line),
                source_language="ja",
                target_languages=("ko",),
                source_text=voice["source"],
                translations=(voice["translation"],),
                revision=self.revisions[line],
                final=final,
            ),
            is_current=lambda: True,
        )
        if final:
            del self.voices[line]

    async def view(self) -> None:
        name = self.choose.choice(tuple(self.content))
        self.content[name] = not self.content[name]
        self.events.append({"content": dict(self.content)})
        await self.presenter.update_display_preferences(
            show_translation=self.content["translation"],
            show_peer_original=self.content["original"],
        )
        await self.presenter.update_translation_enabled(self.content["translating"])

    async def resize(self, scale: float) -> None:
        self.scale = scale
        self.events.append({"scale": scale})
        await self.presenter.update_calibration(
            replace(self.presenter.calibration, text_scale=scale)
        )

    async def rest(self) -> None:
        await self.timeline.advance(0)
        await self.presenter._publish_if_changed(admit_peer=False)
        for _ in range(4):
            await self.timeline.advance(0)

    async def wait(self) -> None:
        for _ in range(self.choose.choice((1, 1, 2, 3, 5, 9, 18, 33))):
            self.events.append({"wait": 250})
            await self.timeline.advance(0.25)
            await self.rest()

    async def step(self) -> dict[str, Any]:
        choices: tuple[tuple[Callable[[], Any], int], ...] = (
            (self.new_piece, 6),
            (self.preview, 3),
            (self.settle, 2),
            (self.freeze, 1),
            (self.revise, 5),
            (self.recolor, 1),
            (self.gone, 1),
            (self.typed, 2),
            (self.spoken, 5),
            (self.direct, 4),
            (self.view, 1),
            (self.wait, 9),
            (self.stop, 1 if self.choose.random() < 0.3 else 0),
        )
        self.events = []
        waiting = [line for line, own in self.own.items() if own["origin"] == "typed"]
        if waiting and self.choose.random() < 0.15:
            await self.typed_result(self.choose.choice(waiting))
        elif self.choose.random() < 0.02:
            await self.resize(self.choose.choice((3.0, 4.0, 6.0)))
        else:
            kinds, weights = zip(*choices)
            await self.choose.choices(kinds, weights)[0]()
        await self.rest()
        return {"events": self.events, **self.shown()}

    def shown(self) -> dict[str, Any]:
        snapshot = self.presenter.snapshot()
        expirations = self.presenter.snapshot_expirations()
        blocks = []
        for block in snapshot.blocks:
            unit = UUID(block.id.split(":", 1)[1])
            line, part = next(
                (line, part)
                for line in range(1, self.last + 1)
                for part in range(1 if block.channel == "self" else 24)
                if unit
                == (UUID(int=line) if part == 0 else uuid5(UUID(int=line), f"fragment:{part}"))
            )

            def words(name: str) -> list[Any] | None:
                text = getattr(block, f"{name}_text")
                if not text or (name == "secondary" and not block.secondary_enabled):
                    return None
                language = getattr(block, f"{name}_language")
                if line in self.stopped:
                    return [text, language, None, None, None]
                readings = getattr(block, f"{name}_readings")
                return [
                    text,
                    language,
                    getattr(block, f"{name}_reading_eligible"),
                    getattr(block, f"{name}_reading_text"),
                    readings
                    and [[span.start, span.end] for span in readings.spans if span.reading],
                ]

            expires = expirations[block.id]
            blocks.append(
                {
                    "id": [line, part],
                    "at": block.appearance_seq,
                    "live": block.block_variant == "active_self",
                    "primary": words("primary"),
                    "secondary": words("secondary"),
                    "room": block.secondary_enabled,
                    "source": block.peer_primary_is_source,
                    "style": block.speaker_style,
                    "until": None if expires is None else round(expires * 1000),
                }
            )
        entries = self.presenter._entries
        return {
            "blocks": blocks,
            "lower": snapshot.lower_slot,
            "divider": snapshot.speaker_divider,
            "held": sorted(line for line in self.pieces if ("peer", UUID(int=line)) in entries),
            "whole": sorted(
                line
                for line, known in self.pieces.items()
                if line not in self.stopped
                and self.presenter.peer_caption_translation_is_shown(
                    UUID(int=line),
                    self.generation,
                    known.revision,
                    "ko",
                    known.told["translation"] or "",
                )
            ),
        }


async def everything(seed: int) -> list[dict[str, Any]]:
    room = Room(seed)
    room.events = []
    await room.resize(room.choose.choice((3.0, 4.0, 6.0)))
    steps = [{"events": room.events, **room.shown()}]
    shown = dict(steps[0])
    for _ in range(ALL_STEPS):
        step = await room.step()
        if step["events"]:
            steps.append(
                {
                    name: value
                    for name, value in step.items()
                    if name == "events" or shown.get(name) != value
                }
            )
            shown = step
    await room.presenter.close()
    return steps


def fragments() -> list[list[Any]]:
    from puripuly_heart.core.overlay.peer_caption_layout import (
        peer_caption_fragments,
        peer_fragment_reading_budget,
    )

    choose = random.Random(0)
    values = []
    for number in range(FRAGMENT_TEXTS):
        language = choose.choice(tuple(WORDS))
        text = text_of(choose, language, choose.choice((1, 3, 8, 20, 45, 90)))
        if number % 7 == 0:
            text = choose.choice(("é", "👩‍👩‍👧", "가나", "🇰🇷")).join(text[:60])
        scale = choose.choice((0.5, 1.0, 1.3, 2.0, 5.0))
        values.append(
            [
                text,
                scale,
                [
                    [
                        part.text,
                        [part.start, part.end],
                        part.omissions,
                        round(peer_fragment_reading_budget(part.text), 6),
                    ]
                    for part in peer_caption_fragments(text, text_scale=scale)
                ],
            ]
        )
    return values


def written(values: list[Any]) -> str:
    lines = ",\n".join(json.dumps(value, ensure_ascii=False) for value in values)
    return f"[\n{lines}\n]\n"


def exported() -> dict[str, str]:
    return {
        "typed-lines.json": written([asyncio.run(sequence(seed)) for seed in range(SEQUENCES)]),
        "all-lines.json": written([asyncio.run(everything(seed)) for seed in range(ALL_SEQUENCES)]),
        "fragments.json": written(fragments()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    different = []
    for name, content in exported().items():
        path = VALUES / name
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                different.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
    if different:
        print("differs:", ", ".join(different))
    return bool(different)


if __name__ == "__main__":
    sys.exit(main())
