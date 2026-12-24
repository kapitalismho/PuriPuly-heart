"""Write what the Python channels do with recognized speech to protocol/values/conversation.

python scripts/protocol/export_conversation.py            write every file
python scripts/protocol/export_conversation.py --check    compare with the files already there

own.json      the user's own speech in many orders, and what is asked, stopped, shown and finished
peer.json     the same for the other side, with previews, joined pieces and corrected speakers
joins.json    pairs of texts and how they are joined, widths of translations, and preview texts
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import random
import selectors
import sys
from collections.abc import Callable, Coroutine
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/conversation"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

OWN_SEQUENCES = 120
REFUTED_GUESS = 852
DISCARDED_GUESS = 749
REFUSED_WITH_OTHER_TEXT = 688
PEER_SEQUENCES = 180
EARLY_PIECE_IN_NEW_LANGUAGE = 190
MOVED_LINE = 714
STEPS = 36
FRAME = np.ones(512, dtype=np.float32)
PROMPT = (
    "${completeSourceOnly}whole${endCompleteSourceOnly}"
    "${peerProvisionalSection}${peerContinuationSection}"
)
WORDS = ("one", "two", "three", "네", "그래서", "going", "Tokyo", "and", "3.14", "はい", "못")
ENDS = ("", "", "", ".", "?", ",", "...", "!", "。")
LETTERS = ("a", "b", "c", None)


class VirtualTime(selectors.BaseSelector):
    def __init__(self) -> None:
        self.real = selectors.DefaultSelector()
        self.now = 0.0

    def register(self, fileobj: Any, events: int, data: Any = None) -> Any:
        return self.real.register(fileobj, events, data)

    def unregister(self, fileobj: Any) -> Any:
        return self.real.unregister(fileobj)

    def select(self, timeout: float | None = None) -> Any:
        if timeout is not None and timeout > 0:
            self.now += timeout
        return self.real.select(0 if timeout is not None else None)

    def close(self) -> None:
        self.real.close()

    def get_map(self) -> Any:
        return self.real.get_map()


class VirtualLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        self.virtual = VirtualTime()
        super().__init__(self.virtual)

    def time(self) -> float:
        return self.virtual.now


def run(work: Callable[[], Coroutine[Any, Any, Any]]) -> Any:
    loop = VirtualLoop()
    try:
        return loop.run_until_complete(work())
    finally:
        loop.close()


async def settle() -> None:
    for _ in range(60):
        await asyncio.sleep(0)


class Clock:
    def now(self) -> float:
        return asyncio.get_running_loop().time()


class Log:
    def __init__(self) -> None:
        self.entries: list[list[Any]] = []

    def add(self, *entry: Any) -> None:
        self.entries.append([round(asyncio.get_running_loop().time() * 1000), *entry])

    def replace(self, kind: str, number: int, *rest: Any) -> None:
        """Keep only what a client sees at the end of the moment."""
        now = round(asyncio.get_running_loop().time() * 1000)
        self.entries = [entry for entry in self.entries if entry[:3] != [now, kind, number]]
        self.add(kind, number, *rest)

    def take(self) -> list[list[Any]]:
        """Requests stopped together have no order of their own."""
        entries, self.entries = self.entries, []
        runs = groupby(entries, key=lambda entry: entry[1] == "stop")
        return [entry for stops, run in runs for entry in (sorted(run) if stops else run)]


def backend_for(log: Log, count: int = 0, insists: bool = False) -> Any:
    from puripuly_heart.core.translation_backend import TranslationBackend
    from puripuly_heart.domain.models import Translation

    class Backend(TranslationBackend):
        def __init__(self) -> None:
            self.waiting: dict[int, asyncio.Future[str | None]] = {}
            self.count = count
            self.insists = insists

        async def translate(self, request: Any) -> Translation:
            self.count += 1
            number = self.count
            self.waiting[number] = asyncio.get_running_loop().create_future()
            prompt = request.system_prompt
            kind = (
                "final"
                if prompt.startswith("whole")
                else "continuation"
                if "continu" in prompt.lower()
                else "preview"
            )
            log.add(
                "ask",
                number,
                kind,
                request.text,
                request.source_language,
                request.target_language,
                json.loads(request.context.splitlines()[0]) if request.context[:1] == "[" else [],
            )
            try:
                text = await self.waiting[number]
            except asyncio.CancelledError:
                log.add("stop", number)
                raise
            finally:
                del self.waiting[number]
            if text is None:
                raise RuntimeError("the service failed")
            return Translation(utterance_id=request.utterance_id, text=text)

        async def close(self) -> None:
            for number, answer in self.waiting.items():
                log.add("stop", number)
                answer.set_result(None)

    return Backend()


def insist() -> None:
    """Take a failed early translation as final, as only Index-Translate does."""
    from puripuly_heart.core.orchestrator.translation_request import (
        TerminalTranslationFailure,
        TranslationRequestOwner,
    )

    def capture(
        owner: Any, exception: Exception, *, provider_generation: int, **request: Any
    ) -> Any:
        backend, generation = owner._capture_provider_request() or (None, None)
        if generation != provider_generation or not backend.insists:
            return None
        return TerminalTranslationFailure(
            exception, provider_generation=provider_generation, **request
        )

    TranslationRequestOwner.capture_terminal_failure = capture


def render(entries: Any, target: str, *, shared_speakers: bool = False) -> str:
    return json.dumps(
        [
            [entry.channel, entry.text, entry.source_language, entry.translation_for(target)]
            for entry in entries
        ],
        ensure_ascii=False,
    )


def harness_for(log: Log, backend: Any, sink: Any, **config: Any) -> Any:
    from tests.helpers.fakes import RecordingOscQueue
    from tests.helpers.translation_owners import compose_translation_test_harness

    return compose_translation_test_harness(
        stt=None,
        llm=backend,
        osc=RecordingOscQueue(),
        clock=Clock(),
        overlay_sink=sink,
        system_prompt=PROMPT,
        integrated_context_enabled=True,
        peer_translation_enabled=True,
        **config,
    )


async def stop(harness: Any) -> None:
    with contextlib.suppress(TimeoutError, BaseExceptionGroup):
        async with asyncio.timeout(100):
            await harness.stop()
    left = asyncio.all_tasks() - {asyncio.current_task()}
    for task in left:
        task.cancel()
    await asyncio.gather(*left, return_exceptions=True)


def ledger_for(provider: str, language: str, detected: bool = False) -> Any:
    from puripuly_heart.core.audio.ownership import (
        AudioSegmentSettingsSnapshot,
        PeerAudioSegmentLedger,
    )

    return PeerAudioSegmentLedger(
        activation_generation=1,
        settings=AudioSegmentSettingsSnapshot(
            provider_id=provider,
            provider_signature=(provider,),
            runtime_signature=("export",),
            source_mode="auto" if detected else "manual",
            source_language=language,
            expected_languages=(language,),
            target_sample_rate_hz=16000,
            vad_speech_threshold=0.6,
            vad_hangover_ms=600,
            vad_pre_roll_ms=0,
        ),
    )


def record_history(history: list[list[Any]]) -> None:
    """Keep the other side's lines as the conversation page does."""
    from puripuly_heart.core.orchestrator.translation_output_projection import (
        TranslationOutputProjectionOwner,
    )

    def record(_owner: Any, submission: Any) -> None:
        if submission.channel != "peer":
            return
        unit = submission.child_utterance_id
        translation = submission.translation
        line = [
            unit,
            submission.source_text.strip(),
            submission.outcome,
            translation.text.strip() if translation is not None else None,
            submission.source_order,
        ]
        gone = set(submission.peer_history_removals) - {unit}
        history[:] = [known for known in history if known[0] not in gone]
        units = [known[0] for known in history]
        if unit in units:
            history[units.index(unit)] = line
        elif submission.peer_history_after in units:
            history.insert(units.index(submission.peer_history_after) + 1, line)
        else:
            history.append(line)

    TranslationOutputProjectionOwner._record_conversation_submission = record


def record_lines(log: Log) -> None:
    from puripuly_heart.core.orchestrator.translation_output_projection import (
        TranslationOutputProjectionOwner,
    )

    def record(_owner: Any, submission: Any) -> None:
        if submission.turn_kind == "manual":
            translation = submission.translation
            log.add(
                "line",
                submission.source_text,
                submission.target_language,
                submission.outcome,
                translation.text if translation is not None else None,
            )

    TranslationOutputProjectionOwner._record_conversation_submission = record


class Script:
    """One sequence of events, each at its own millisecond."""

    def __init__(self, seed: int) -> None:
        self.choose = random.Random(seed)
        self.log = Log()
        self.steps: list[dict[str, Any]] = []
        self.at = 0
        self.said = 0

    async def wait(self, low: int, high: int) -> None:
        number = len(self.steps) + 1
        target = self.at + self.choose.randint(low, high)
        target += (number - target) % 100
        self.at = target
        await asyncio.sleep(target / 1000 - asyncio.get_running_loop().time())

    def pace(self) -> tuple[int, int]:
        return self.choose.choice(((5, 150), (5, 150), (100, 600), (300, 1500), (1500, 5000)))

    def note(self, event: str, **fields: Any) -> None:
        self.steps.append({"at": self.at, "event": event, **fields})

    async def done(self) -> None:
        await settle()
        step = self.steps[-1]
        step["then"] = self.log.take()

    def words(self, most: int = 4) -> str:
        chosen = self.choose.choices(WORDS, k=self.choose.randint(1, most))
        self.said += 1
        return " ".join([*chosen, str(self.said)]) + self.choose.choice(ENDS)

    def shift(self, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Put what happened while time passed with the step before it."""
        for before, step in zip(steps, steps[1:], strict=False):
            early = [entry for entry in step["then"] if entry[0] < step["at"]]
            before["then"] += early
            step["then"] = step["then"][len(early) :]
        return steps


async def own(seed: int) -> dict[str, Any]:
    from puripuly_heart.core.orchestrator.configuration import TranslationRuntimeConfig
    from puripuly_heart.core.stt.backend import (
        STTProviderInputTerminal,
        STTProviderTurnIdentity,
        STTProviderTurnTerminal,
        STTProviderTurnUpdate,
        STTRecognitionUnit,
        STTTextContribution,
    )
    from puripuly_heart.core.vad.gating import SpeechChunk, SpeechEnd, SpeechStart
    from puripuly_heart.domain.recognition import RecognitionStreamIdentity, RecognitionUnitIdentity

    script = Script(seed)
    choose, log = script.choose, script.log
    provider = ("local_cohere_nano", "local_cohere_nano", "soniox", "gemini_transcribe")[seed % 4]
    local, units = provider == "local_cohere_nano", provider == "gemini_transcribe"
    targets = ("en", "ja") if seed % 3 == 0 else ("en",)
    insists = seed % 5 == 3
    backend = backend_for(log, insists=insists)
    harness = harness_for(
        log,
        backend,
        None,
        source_language="ko",
        target_language="en",
        self_target_languages=targets,
        low_latency_mode=True,
        low_latency_finalize_wait_ms=400,
        low_latency_awaiting_vad_timeout_s=3.0,
    )
    owner = harness.self_owner
    held: dict[int, Any] = {}

    async def owned(_channel: str, event: Any) -> None:
        if isinstance(event.event, SpeechEnd):
            held[event.segment.identity.segment_id.int] = event.continuation

    async def nothing(*_args: Any) -> None:
        return None

    owner.local_asr_runtime = SimpleNamespace(
        handle_owned_vad_event=owned, commit_handoff=nothing, handle_vad_event=nothing
    )
    project = harness.translation_turns.on_draft_updated
    turns: dict[UUID, tuple[int, Any]] = {}

    async def draft(snapshot: Any, request: Any) -> None:
        number, known = turns.get(snapshot.utterance_id, (len(turns) + 1, None))
        turn = [
            snapshot.source_text,
            snapshot.source_closed or snapshot.status == "cancelled",
            snapshot.status,
            [
                [
                    target.target_language,
                    target.status,
                    target.translation.text if target.translation is not None else None,
                ]
                for target in snapshot.targets
            ],
        ]
        if turn != known:
            turns[snapshot.utterance_id] = (number, turn)
            log.replace("turn", number, *turn)
        await project(snapshot, request)

    harness.translation_turns.on_draft_updated = draft
    record_lines(log)
    await harness.start()
    ledger = ledger_for(provider, "ko")
    stream = RecognitionStreamIdentity("self", 1, 0, "epoch", ledger._settings.recognition_scope)
    segments: list[dict[str, Any]] = []
    count = 0
    unit_count = 0
    translating = True
    translated_into = targets
    typed: set[int] = set()

    async def confirm(segment: dict[str, Any]) -> None:
        for _ in range(3):
            await asyncio.sleep(0.032)
            if not segment["ended"]:
                await owner.handle_vad_event(
                    ledger.observe_vad_event(
                        SpeechChunk(segment["id"], FRAME), now_monotonic_s=owner.clock.now()
                    )
                )

    def identity(segment: dict[str, Any]) -> Any:
        return STTProviderTurnIdentity(
            segment=segment["identity"],
            provider_epoch_id="epoch",
            provider_turn_id=str(segment["number"]),
            settings_scope=ledger._settings.recognition_scope,
        )

    tasks = []
    for number in range(STEPS + 24):
        closing = number >= STEPS
        await script.wait(*script.pace())
        speaking = next((segment for segment in segments if not segment["ended"]), None)
        ended = [segment for segment in segments if segment["ended"]]
        acts = []
        if speaking is None and not closing:
            acts += ["began"] * 4
        if speaking is not None:
            acts += ["ended"] * 4
            if provider == "soniox":
                acts += ["guess"] * 2
            if local and len(segments) == 1 and script.at - speaking["began"] > 100:
                acts += ["early"] * 3
        if ended:
            acts += ["closed"] * 5
            if provider == "soniox":
                acts += ["guess"]
        if units and not closing:
            acts += ["unit"] * 5
        if backend.waiting:
            acts += ["answered"] * 5
        if not closing:
            if not backend.waiting:
                acts += ["typed"]
            if seed % 5 == 0 and (len(targets) == 1 or not segments and owner.merge_buffer is None):
                acts += ["switched"]
            if seed % 5 in (1, 2) and not any(segment["text"] for segment in segments):
                acts += ["languages"]
            if seed % 5 == 2 or seed % 10 == 3:
                acts += ["service"]
        if not acts:
            script.note("tick")
            await script.done()
            continue
        act = "answered" if typed & backend.waiting.keys() else choose.choice(acts)
        if act == "began":
            count += 1
            segment = {
                "number": count,
                "id": UUID(int=count),
                "ended": False,
                "text": "",
                "sequence": 0,
                "attempts": 0,
                "began": script.at,
                "stable": [],
            }
            segments.append(segment)
            script.note(act, segment=count)
            start = ledger.observe_vad_event(
                SpeechStart(segment["id"], FRAME[:0], FRAME), now_monotonic_s=owner.clock.now()
            )
            segment["identity"] = start.segment.identity
            await owner.handle_vad_event(start)
            tasks.append(asyncio.create_task(confirm(segment)))
        elif act == "ended":
            speaking["ended"] = True
            script.note(act, segment=speaking["number"])
            await owner.handle_vad_event(
                ledger.observe_vad_event(
                    SpeechEnd(speaking["id"], trailing_silence_ms=600),
                    now_monotonic_s=owner.clock.now(),
                )
            )
            continuation = held.get(speaking["number"])
            if continuation is not None:
                script.steps[-1]["holding"] = [part.int for part in continuation.segment_ids]
        elif act == "guess":
            segment = segments[0]
            start = len(segment["text"])
            segment["text"] += (" " if segment["text"] else "") + script.words(2)
            segment["sequence"] += 1
            stable = STTTextContribution(str(segment["sequence"]), start, len(segment["text"]))
            segment["stable"].append(stable)
            script.note(act, segment=segment["number"], text=segment["text"])
            await owner.handle_stt_event(
                STTProviderTurnUpdate(
                    identity(segment),
                    segment["sequence"],
                    "stable",
                    "append",
                    segment["text"],
                    contribution=stable,
                )
            )
        elif act == "early":
            observation = owner._acoustic_continuations.get(speaking["identity"])
            if speaking["attempts"] >= 2 or observation is None:
                script.note("tick")
            elif speaking["attempts"] and not speaking["resumed"]:
                speaking["resumed"] = True
                script.note(act, segment=speaking["number"], text="")
                observation.resumed_speech_samples += 16000
                owner._discard_pretranslation(observation)
            else:
                speaking["attempts"] += 1
                speaking["resumed"] = False
                speaking["early"] = script.words(3)
                script.note(act, segment=speaking["number"], text=speaking["early"])
                observation.preview_attempt = speaking["attempts"]
                observation.resumed_speech_samples = 0
                await owner.handle_stt_event(
                    STTProviderTurnUpdate(
                        identity(speaking),
                        speaking["attempts"],
                        "provisional",
                        "replace",
                        speaking["early"],
                    )
                )
        elif act == "closed":
            segment = ended[0]
            segments.remove(segment)
            if units:
                script.note(act, segment=segment["number"], outcome="streamed", text="")
                await owner.release_input_segment(
                    STTProviderInputTerminal(
                        identity(segment), "submitted", "self", independent_recognition=True
                    )
                )
                await script.done()
                continue
            result = choose.choices(("final", "degraded", "empty", "cancelled"), (12, 2, 1, 1))[0]
            text = segment["text"]
            joined: tuple[UUID, ...] = ()
            if result in ("final", "degraded"):
                if segment.get("early") and choose.random() < 0.7:
                    text = segment["early"].rstrip(".,!?。") + choose.choice(ENDS)
                elif not text or choose.random() < 0.6:
                    text += (" " if text else "") + script.words(3)
                if insists and not segment["text"] and choose.random() < 0.3:
                    text = "."
                continuation = held.get(segment["number"])
                if (
                    result == "final"
                    and continuation is not None
                    and continuation.segment_ids
                    and continuation.is_current()
                    and choose.random() < 0.6
                ):
                    joined = continuation.segment_ids
                    text = "joined " + text
            script.note(
                act,
                segment=segment["number"],
                outcome=result,
                text=text,
                joined=[part.int for part in joined],
            )
            receipt = ledger.terminalize(
                segment["id"],
                outcome=result,
                now_monotonic_s=owner.clock.now(),
                text_authority={"degraded": "degraded", "cancelled": "none"}.get(
                    result, "authoritative"
                ),
            )
            await owner.handle_stt_event(
                STTProviderTurnTerminal(
                    identity(segment),
                    result,
                    text=text if result in ("final", "degraded") else "",
                    text_authority={"final": "authoritative", "degraded": "degraded"}.get(
                        result, "none"
                    ),
                    failure_reason="stopped" if result == "cancelled" else None,
                    included_contributions=(
                        tuple(segment["stable"]) if result in ("final", "degraded") else ()
                    ),
                    continued_segment_ids=joined,
                )
            )
            await owner.handle_source_segment_retired(receipt)
            await settle()
        elif act == "unit":
            unit_count += 1
            text = choose.choice(("", " ")) + script.words(3) + choose.choice(("", " "))
            text = choose.choice((text, text, text, " ? " + text, ".", " ! ", "?" + text))
            if choose.random() < 0.12:
                stream = replace(stream, provider_epoch_id=f"epoch {unit_count}")
            epoch = stream.provider_epoch_id.rpartition(" ")[2]
            script.note(
                act, number=unit_count, stream=int(epoch) if epoch.isdigit() else 0, text=text
            )
            await owner.handle_recognition_unit(
                STTRecognitionUnit(
                    RecognitionUnitIdentity(stream, UUID(int=1000 + unit_count), unit_count), text
                )
            )
        elif act == "answered":
            request = min(typed & backend.waiting.keys(), default=0) or choose.choice(
                sorted(backend.waiting)
            )
            fails = choose.random() < 0.15
            text = None if fails else f"<{request}>"
            script.note(act, request=request, text=text)
            backend.waiting[request].set_result(text)
        elif act == "typed":
            text = script.words(3)
            script.note(act, text=text)
            asked = backend.count
            await owner.submit_text(text)
            await settle()
            typed = set(range(asked + 1, backend.count + 1))
        elif act == "languages":
            translated_into = tuple("ja" if target == "en" else "en" for target in translated_into)
            script.note(act, targets=list(translated_into))
            harness.replace_configuration(
                target_language=translated_into[0], self_target_languages=translated_into
            )
            await owner.clear_language_runtime_state()
        elif act == "service":
            available = choose.random() < 0.7
            insisting = insists and choose.random() < 0.6
            script.note(act, available=available, insists=insisting)
            backend = backend_for(log, backend.count, insisting)
            await harness.replace_llm_provider(backend if available else None)
            await settle()
        else:
            translating = not translating
            script.note(act, on=translating)
            harness.replace_configuration(translation_enabled=translating)
            owner.translation_requests.clear_context()
        await script.done()
    for task in tasks:
        await task
    result = {
        "provider": provider,
        "targets": list(targets),
        "insists": insists,
        "concurrency": TranslationRuntimeConfig().concurrency_limit,
        "steps": script.shift(script.steps),
    }
    await stop(harness)
    return result


class Captions:
    """A caption surface whose pieces end when the script says so."""

    peer_caption_text_scale = 1.0

    def __init__(self, log: Log) -> None:
        self.log = log
        self.scene = object()
        self.labels: dict[UUID, str] = {}
        self.over: set[UUID] = set()
        self.shown: dict[UUID, tuple[str, int]] = {}
        self.whole: set[UUID] = set()
        self.early: set[UUID] = set()
        self.left: set[UUID] = set()

    def active_self_overlay_metadata(self) -> None:
        return None

    def open_peer_caption_lineage(self) -> Any:
        from puripuly_heart.core.overlay.sink import PeerCaptionLineage

        return PeerCaptionLineage(self.scene)

    def peer_caption_lineage_is_live(self, lineage: Any) -> bool:
        admitted = lineage.admitted_members
        return not admitted or any(member not in self.over for member in admitted)

    def peer_caption_lineage_members_are_live(self, lineage: Any, members: Any) -> bool:
        return self.peer_caption_lineage_is_live(lineage) and all(
            member not in lineage.admitted_members or member not in self.over for member in members
        )

    def peer_caption_translation_is_shown(
        self, unit: UUID, _generation: int, revision: int, _target: str, text: str
    ) -> bool:
        return unit in self.whole and self.shown.get(unit) == (text, revision)

    def named(self, unit: UUID, source: str) -> str:
        now = round(asyncio.get_running_loop().time() * 1000)
        return self.labels.setdefault(unit, f"{now} {source.strip()}")

    async def emit(self, event: Any) -> None:
        raise AssertionError("captions are taken before the paced writer")

    def follow(self, runtime: Any) -> None:
        """Take each caption as soon as it is ready: pacing belongs to the captions."""

        async def submit(_runtime: Any, event: Any, **_identity: Any) -> Any:
            update = getattr(event, "peer_lineage_revision", None)
            if runtime._peer_preview_is_current(event) and (
                update is None
                or (update.is_current is None or update.is_current())
                and self.peer_caption_lineage_members_are_live(
                    update.lineage, update.required_members
                )
            ):
                self.draw(event)
            return runtime._observe_result(
                status="published",
                route="subtitle_overlay",
                publication_id=event.event_id,
                publication_kind="peer_subtitle",
                reason="accepted_handoff",
                metadata={"channel": "peer"},
            )

        type(runtime)._submit_peer_overlay_event = submit

    def start_over(self) -> None:
        self.left |= self.early
        for unit in self.left & self.over:
            self.forget(unit)

    def forget(self, unit: UUID) -> None:
        self.labels.pop(unit, None)
        self.left.discard(unit)

    def draw(self, event: Any) -> None:
        if event.type == "peer_transcript_final":
            self.log.add("original", event.text)
            return
        if event.type not in (
            "translation_stream_update",
            "translation_final",
        ):
            return
        unit = event.utterance_id
        lineage = event.peer_lineage_revision
        assignment = event.speaker_assignment
        voice = None
        if assignment is not None and assignment.attribution.state != "non_diarized":
            voice = [
                assignment.attribution.key.local_speaker_id if assignment.attribution.key else None,
                assignment.palette_index,
            ]
        if lineage is not None and lineage.attribution_only:
            if unit not in self.over:
                self.log.add("voice", self.labels[unit], voice)
            return
        if lineage is not None:
            if unit in lineage.lineage.admitted_members and unit in self.over:
                return
            lineage.lineage.admitted_members.add(unit)
        if not event.text and not event.source_text:
            if unit in self.shown:
                self.log.add("gone", self.labels[unit])
                del self.shown[unit]
            return
        for old in event.peer_superseded_unit_ids:
            self.over.add(old)
            self.shown.pop(old, None)
        self.over.discard(unit)
        self.whole.discard(unit)
        self.left.discard(unit)
        self.shown[unit] = (event.text, event.peer_caption_revision)
        preview = event.type == "translation_stream_update"
        (self.early.add if preview else self.early.discard)(unit)
        self.log.add(
            "piece",
            self.named(unit, event.source_text),
            "preview" if preview else "final",
            event.source_text,
            event.source_language or "auto",
            event.text,
            [self.labels[old] for old in event.peer_superseded_unit_ids if old in self.labels],
            None if preview else voice,
        )


def free_previews() -> None:
    """Translate early text on its own clock.

    The Python version lets a shown early translation wait for the line of the speech before it,
    which holds back the next one.
    """
    from puripuly_heart.core.orchestrator.peer_caption import PeerCaptionOwner

    execute = PeerCaptionOwner._execute

    def run_freely(owner: Any, *args: Any, predecessor: Any, **options: Any) -> Any:
        kind = args[2]
        waits = None if kind == "preview" else predecessor
        return execute(owner, *args, predecessor=waits, **options)

    PeerCaptionOwner._execute = run_freely


def keep_colors() -> None:
    """Let a person keep the color while the languages change.

    The Python version gives the colors out again, although older captions are still shown.
    """
    from puripuly_heart.core.speaker_identity import PeerSpeakerIdentityAllocator

    PeerSpeakerIdentityAllocator.reset = lambda _identities: None


def keep_shown_lines() -> None:
    """Record a line that was shown when the languages change before an earlier line is done.

    The Python version forgets it, so the conversation lacks a translation the user has seen.
    """
    from puripuly_heart.core.orchestrator.peer_caption import PeerCaptionOwner
    from puripuly_heart.core.orchestrator.translation_output_projection import (
        TranslationOutputProjectionOwner,
    )

    show = TranslationOutputProjectionOwner.project_peer_overlay
    conclude = TranslationOutputProjectionOwner.project_peer_caption
    reset = PeerCaptionOwner.reset
    waiting: dict[UUID, tuple[Any, Any]] = {}

    async def shown(self: Any, submission: Any, **options: Any) -> None:
        await show(self, submission, **options)
        if submission.peer_request_kind != "preview" and submission.source_text.strip():
            for old in submission.peer_superseded_unit_ids:
                waiting.pop(old, None)
            waiting[submission.child_utterance_id] = (self, submission)

    async def concluded(self: Any, submission: Any, **options: Any) -> None:
        await conclude(self, submission, **options)
        waiting.pop(submission.child_utterance_id, None)

    async def reset_with_lines(self: Any) -> None:
        places = [
            caption.utterance_id
            for family in self._scribe_families.values()
            for caption in family.captions
        ]
        lines = [
            (places.index(unit) if unit in places else -1, submission)
            for unit, (output, submission) in waiting.items()
            if output is self.output
            and (unit in places or submission.peer_lineage_revision is None)
        ]
        await reset(self)
        for _place, submission in sorted(lines, key=lambda line: line[0]):
            self.output._record_conversation_submission(submission)
        waiting.clear()

    TranslationOutputProjectionOwner.project_peer_overlay = shown
    TranslationOutputProjectionOwner.project_peer_caption = concluded
    PeerCaptionOwner.reset = reset_with_lines


async def peer(seed: int) -> dict[str, Any] | None:
    from puripuly_heart.core.orchestrator.peer_translation_channel import (
        PeerTranslationChannelOwner,
    )
    from puripuly_heart.core.stt.backend import (
        STTFinalSpeakerRevision,
        STTNativeSegmentRef,
        STTNativeSpeakerMerge,
        STTProviderTurnIdentity,
        STTProviderTurnTerminal,
        STTProviderTurnUpdate,
        STTRecognitionPreviewDeadline,
        STTRecognitionUnit,
        STTRecognitionUnitTerminal,
    )
    from puripuly_heart.core.vad.gating import SpeechEnd, SpeechStart
    from puripuly_heart.domain.models import FinalLanguageRun, FinalSpeakerRun
    from puripuly_heart.domain.recognition import RecognitionStreamIdentity, RecognitionUnitIdentity

    script = Script(100_000 + seed)
    choose, log = script.choose, script.log
    provider = (
        "soniox",
        "elevenlabs_scribe",
        "gemini_transcribe",
        "deepgram",
        "elevenlabs_scribe",
        "local_cohere_nano",
        "qwen_audio",
        "elevenlabs_scribe",
        "soniox",
        "custom_offline",
    )[seed % 10]
    speakers = provider == "elevenlabs_scribe" or (provider == "soniox" and seed % 20 == 8)
    detected = provider in ("soniox", "local_cohere_nano", "custom_offline") and seed % 3 == 0
    units = provider == "gemini_transcribe"
    captions = Captions(log)
    backend = backend_for(log)
    harness = harness_for(
        log,
        backend,
        captions,
        source_language="ko",
        target_language="en",
        peer_source_language="en",
        peer_target_language="ko",
        peer_source_mode="auto" if detected else "manual",
    )
    owner: PeerTranslationChannelOwner = harness.peer_owner
    owner.cloud_captions.speaker_diarization = lambda _provider: speakers
    history: list[list[Any]] = []
    record_history(history)
    captions.follow(harness.output_projection.output_runtime)
    await harness.start()
    ledger = ledger_for(provider, "en", detected)
    stream = RecognitionStreamIdentity("peer", 1, 0, "epoch", ledger._settings.recognition_scope)
    count = 0
    typed: set[int] = set()
    speeches: list[dict[str, Any]] = []
    committed: list[dict[str, Any]] = []
    terminals: list[asyncio.Task[None]] = []
    translating = True
    translated_into = "ko"

    def identity(speech: dict[str, Any]) -> Any:
        return STTProviderTurnIdentity(
            segment=speech["identity"],
            provider_epoch_id="epoch",
            provider_turn_id=str(speech["number"]),
            settings_scope=ledger._settings.recognition_scope,
        )

    def unit(speech: dict[str, Any], text: str, final: bool) -> Any:
        return STTRecognitionUnit(
            RecognitionUnitIdentity(stream, speech["id"], speech["number"]),
            text,
            is_final=final,
            observed_at=owner.clock.now(),
        )

    def divide(text: str) -> list[tuple[str, str | None]]:
        words = text.split(" ")
        cuts = sorted(
            choose.sample(range(1, len(words)), min(len(words) - 1, choose.randint(0, 2)))
        )
        parts = []
        for start, end in zip([0, *cuts], [*cuts, len(words)], strict=True):
            part = " ".join(words[start:end]) + (" " if end < len(words) else "")
            parts.append((part, choose.choice(LETTERS)))
        return parts

    def runs(parts: list[tuple[str, str | None]]) -> tuple[Any, ...]:
        return tuple(
            FinalSpeakerRun(
                text,
                speaker,
                "session",
                source=provider,
                attribution_state="identified" if speaker else "missing",
            )
            for text, speaker in parts
        )

    for number in range(STEPS + 30):
        closing = number >= STEPS
        await script.wait(*script.pace())
        acts = []
        open_speech = next((speech for speech in speeches if not speech["ended"]), None)
        if not closing and open_speech is None and len(speeches) < 2:
            acts += ["began"] * 4
        if open_speech is not None:
            acts += ["ended"] * 3
        if provider not in ("local_cohere_nano", "custom_offline") and speeches:
            acts += ["guess"] * 3
        if (
            provider == "local_cohere_nano"
            and open_speech is not None
            and not open_speech["guessed"]
        ):
            acts += ["guess"] * 3
        if speeches and speeches[0]["ended"]:
            acts += ["closed"] * 4
        if units and speeches and not speeches[0]["frozen"]:
            acts += ["frozen"]
        if backend.waiting:
            acts += ["answered"] * 6
        shown = [one for one in captions.shown if one not in captions.over]
        if shown:
            acts += ["whole", "over"]
        if committed and translating and not closing:
            acts += ["speakers"] * 4
        if not closing and seed % 7 == 0 and not typed & backend.waiting.keys():
            acts += ["typed"]
        if not closing and seed % 9 == 0:
            acts += ["switched"]
        early = provider == "local_cohere_nano" and any(
            speech["id"] in captions.early - captions.over for speech in speeches
        )
        correcting = provider == "elevenlabs_scribe" and any(
            task.get_name().startswith("peer:repair:") for task in owner.cloud_captions._tasks
        )
        if not closing and seed % 9 == 1 and not early and not correcting:
            acts += ["languages"]
        if not acts:
            script.note("tick")
            await script.done()
            continue
        act = choose.choice(acts)
        if act == "began":
            count += 1
            speech = {
                "number": count,
                "id": UUID(int=count),
                "ended": units,
                "text": "",
                "guessed": False,
                "heard": False,
                "frozen": False,
                "sequence": 0,
            }
            speeches.append(speech)
            script.note(act, speech=count)
            if not units:
                start = ledger.observe_vad_event(
                    SpeechStart(speech["id"], FRAME[:0], FRAME), now_monotonic_s=owner.clock.now()
                )
                speech["identity"] = start.segment.identity
                speech["began"] = script.at
        elif act == "ended":
            open_speech["ended"] = True
            reason = choose.choice(("silence", "silence", "delivery_pause", "delivery_deadline"))
            pause = choose.choice((300, 600))
            incomplete = choose.random() < 0.15
            script.note(
                act,
                speech=open_speech["number"],
                boundary=reason,
                silence=pause,
                unfinished=incomplete,
                length=script.at - open_speech["began"],
            )
            open_speech["sealed"] = ledger.observe_vad_event(
                SpeechEnd(open_speech["id"], trailing_silence_ms=pause, reason=reason),
                now_monotonic_s=owner.clock.now(),
                delivery_pause_s=pause / 1000,
                smart_turn_incomplete=incomplete,
            )
        elif act == "guess":
            silent = [index for index, known in enumerate(speeches) if not known["heard"]]
            speech = (
                open_speech
                if provider == "local_cohere_nano"
                else choose.choice(speeches[: min(silent, default=len(speeches)) + 1])
            )
            speech["guessed"] = True
            if choose.random() < 0.08:
                speech["text"] = ""
            else:
                speech["text"] += (" " if speech["text"] else "") + script.words(5)
                speech["heard"] = True
            speech["sequence"] += 1
            script.note(act, speech=speech["number"], text=speech["text"])
            if units:
                await owner.handle_recognition_unit(unit(speech, speech["text"], False))
            else:
                if provider == "local_cohere_nano":
                    owner._local_preview_segment = (
                        speech["identity"] if owner.cloud_captions.can_preview_local() else None
                    )
                await owner.handle_provider_update(
                    STTProviderTurnUpdate(
                        identity(speech),
                        speech["sequence"],
                        "provisional",
                        "replace",
                        speech["text"],
                        observed_at=owner.clock.now(),
                        first_nonempty_at=owner.clock.now(),
                    )
                )
        elif act == "switched":
            translating = not translating
            script.note(act, on=translating)
            harness.replace_configuration(translation_enabled=translating)
            owner.translation_requests.clear_context()
        elif act == "languages":
            translated_into = "ja" if translated_into == "ko" else "ko"
            script.note(act, targets=[translated_into])
            harness.replace_configuration(peer_target_language=translated_into)
            await owner.clear_language_runtime_state(channel="peer")
            captions.start_over()
        elif act == "frozen":
            speech = speeches[0]
            speech["frozen"] = True
            script.note(act, speech=speech["number"])
            await owner.handle_recognition_preview_deadline(
                STTRecognitionPreviewDeadline(stream, speech["id"], owner.clock.now())
            )
        elif act == "closed":
            speech = speeches.pop(0)
            captions.left.discard(speech["id"])
            empty = choose.random() < 0.1
            text = "" if empty else (speech["text"] or script.words(5))
            if text and choose.random() < 0.4:
                text += " " + script.words(5)
            divided = divide(text) if speakers and text else []
            languages = []
            if detected and text and provider != "local_cohere_nano":
                half = len(text) // 2
                languages = choose.choice(
                    (
                        [(text, "en")],
                        [(text, "ja")],
                        [(text, "zh")],
                        [(text, "xx")],
                        [(text[:half], "en"), (text[half:], "ja")],
                        [],
                    )
                )
            script.note(
                act,
                speech=speech["number"],
                text=text,
                speakers=[[part, speaker] for part, speaker in divided],
                languages=[[part, language] for part, language in languages],
            )
            if units:
                terminal = owner.handle_recognition_unit_terminal(
                    STTRecognitionUnitTerminal(
                        unit(speech, text, True), "empty" if empty else "final"
                    )
                )
            else:
                receipt = ledger.terminalize(
                    speech["id"],
                    outcome="empty" if empty else "final",
                    now_monotonic_s=owner.clock.now(),
                    text_authority="authoritative",
                )
                native = None
                if provider == "elevenlabs_scribe":
                    native = STTNativeSegmentRef("session", speech["number"])
                    if text:
                        speech["committed"] = text
                        speech["divided"] = divided
                        committed.append(speech)
                terminal = owner.handle_provider_turn_terminal(
                    receipt,
                    STTProviderTurnTerminal(
                        identity(speech),
                        "empty" if empty else "final",
                        text=text,
                        final_language_runs=tuple(
                            FinalLanguageRun(part, language) for part, language in languages
                        ),
                        final_speaker_runs=runs(divided),
                        text_authority="none" if empty else "authoritative",
                        native_segment=native,
                    ),
                )
            terminals.append(asyncio.create_task(terminal))
        elif act == "answered":
            request = choose.choice(sorted(backend.waiting))
            text = None if choose.random() < 0.1 else f"<{request}>"
            script.note(act, request=request, text=text)
            backend.waiting[request].set_result(text)
        elif act == "whole":
            one = choose.choice(shown)
            captions.whole.add(one)
            script.note(act, piece=captions.labels[one], text=captions.shown[one][0])
        elif act == "over":
            one = shown[0]
            captions.over.add(one)
            captions.whole.discard(one)
            script.note(act, piece=captions.labels[one])
            if one in captions.left:
                captions.forget(one)
        elif act == "speakers":
            speech = choose.choice(committed[-3:])
            merge = None
            if choose.random() < 0.2:
                old, new = choose.sample(LETTERS[:3], 2)
                merge = (old, new)
                speech["divided"] = [
                    (part, new if speaker == old else speaker)
                    for part, speaker in speech["divided"]
                ]
            else:
                speech["divided"] = divide(speech["committed"])
            script.note(
                act,
                speech=speech["number"],
                speakers=[[part, speaker] for part, speaker in speech["divided"]],
                merged=list(merge) if merge else None,
            )
            await owner.handle_speaker_evidence(
                (
                    STTFinalSpeakerRevision(
                        identity(speech),
                        STTNativeSegmentRef("session", speech["number"]),
                        runs(speech["divided"]),
                    ),
                ),
                is_current=None,
                speaker_merge=STTNativeSpeakerMerge("session", *merge) if merge else None,
            )
        else:
            text = script.words(3)
            script.note(act, text=text)
            asked = backend.count
            await harness.self_owner.submit_text(text)
            await settle()
            typed |= set(range(asked + 1, backend.count + 1))
        await script.done()
    places = {
        caption.utterance_id: place
        for family in owner.cloud_captions._scribe_families.values()
        for place, caption in enumerate(family.captions)
    }
    history.sort(key=lambda line: (line[-1], places.get(line[0], 0)))
    result = {
        "provider": provider,
        "speakers": speakers,
        "detected": detected,
        "steps": script.shift(script.steps),
        "history": [line[1:-1] for line in history],
    }
    stuck = any(
        kind in task.get_name()
        for task in asyncio.all_tasks()
        for kind in ("peer:final:", "peer:repair:", "peer:continuation:")
    )
    await stop(harness)
    if stuck:
        return None
    return result


def joins() -> dict[str, Any]:
    from puripuly_heart.core.orchestrator.peer_caption import join_action, preview_source
    from puripuly_heart.core.overlay.peer_caption_layout import estimate_peer_translation_lines

    choose = random.Random(7)
    texts = {
        "en": (
            "I was going to the",
            "I was going to the.",
            "We went home.",
            "Really?",
            "so then",
            "well—",
            "First:",
            "uh-huh",
            "Yes, right!",
            "yeah okay",
            "Tokyo is big",
            "\u201cHello\u201d",
            "wait...",
            "'Because'",
            "one, two; " * 14,
            "Then we left " * 18,
        ),
        "ko": (
            "저는 집에 갔는데",
            "집에 갔습니다.",
            "네",
            "네, 맞아요",
            "그래서.",
            "밥을 먹고",
            "정말?",
            "그건 말이죠, " * 9,
        ),
        "ja": ("はい", "そうです。", "今日は、", "ええ、うん", "東京に行って", "いいえ！"),
        "zh-CN": ("你好，", "我们走吧。", "因为…"),
        "": ("hello", "Hello."),
    }
    sealed = [None]
    for reason in ("silence", "delivery_pause", "delivery_deadline"):
        for length in (2000, 4000):
            for pause in (300, 500):
                for incomplete in (False, True):
                    sealed.append((reason, length, pause, incomplete))
    pairs = []
    for language, options in texts.items():
        for before in options:
            for after in options:
                for _ in range(3):
                    gap = choose.choice((None, 0, 1500, 1501))
                    gap = choose.choice((gap, 0, 700))
                    cut = choose.choice(sealed)
                    target = choose.choice(("ko", "en", "ja", "zh-TW"))
                    scale = choose.choice((95, 100, 105, 130))
                    space = "" if before[-1:].isspace() else " "
                    lines = estimate_peer_translation_lines(
                        before + space + after, language, target, text_scale=scale / 100
                    )
                    snapshot = None
                    if cut is not None:
                        snapshot = SimpleNamespace(
                            seal_reason=cut[0],
                            opened_at_monotonic_s=0.0,
                            sealed_at_monotonic_s=cut[1] / 1000,
                            delivery_pause_s=cut[2] / 1000,
                            smart_turn_incomplete=cut[3],
                        )
                    pairs.append(
                        {
                            "before": before,
                            "after": after,
                            "language": language,
                            "target": target,
                            "scale": scale,
                            "gap": gap,
                            "cut": list(cut) if cut else None,
                            "lines": lines,
                            "join": join_action(
                                before,
                                after,
                                language=language,
                                gap_s=None if gap is None else gap / 1000,
                                expected_lines=lines,
                                provider_id="soniox",
                                sealed=snapshot,
                            ),
                        }
                    )
    marks = (".", "!?", "。", ",", "、", ";", "：", "…", "—", "...", " ", "")
    previews = []
    for _ in range(120):
        text = "".join(
            choose.choice(("ab", "가나", "x", "東京都", "😀", " word")) + choose.choice(marks)
            for _ in range(choose.randint(1, 7))
        )
        previews.append([text, preview_source(text)])
    return {"pairs": pairs, "previews": previews}


def dumped(entries: list[Any]) -> str:
    lines = ",\n".join(json.dumps(entry, ensure_ascii=False) for entry in entries)
    return f"[\n{lines}\n]\n"


def exported() -> dict[str, str]:
    from puripuly_heart.core.orchestrator.context import ContextResolver

    logging.disable(logging.CRITICAL)
    ContextResolver.render = staticmethod(render)
    insist()
    free_previews()
    keep_colors()
    keep_shown_lines()
    found = joins()
    owns = (*range(OWN_SEQUENCES), REFUSED_WITH_OTHER_TEXT, DISCARDED_GUESS, REFUTED_GUESS)
    peers = (*range(PEER_SEQUENCES), EARLY_PIECE_IN_NEW_LANGUAGE, MOVED_LINE)
    others = [run(lambda seed=seed: peer(seed)) for seed in peers]
    return {
        "own.json": dumped([run(lambda seed=seed: own(seed)) for seed in owns]),
        "peer.json": dumped([sequence for sequence in others if sequence is not None]),
        "joins.json": (
            '{"pairs": '
            + dumped(found["pairs"])
            + ', "previews": '
            + dumped(found["previews"])
            + "}\n"
        ),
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
        print("Different from the Python version:", ", ".join(different))
    return 1 if different else 0


if __name__ == "__main__":
    raise SystemExit(main())
