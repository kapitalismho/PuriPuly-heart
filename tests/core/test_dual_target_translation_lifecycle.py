from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from uuid import UUID, uuid4

import pytest

from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.overlay.bridge import OverlayBridge
from puripuly_heart.core.overlay.presenter import OverlayPresenter
from puripuly_heart.core.vad.gating import SpeechEnd
from puripuly_heart.domain.events import STTFinalEvent, UIEventType
from puripuly_heart.domain.models import FinalLanguageRun, Transcript, Translation
from tests.helpers.self_stream import until
from tests.helpers.translation_owners import compose_translation_test_harness


@dataclass
class ConcurrentRecordingProvider:
    started: asyncio.Queue[dict[str, object]] = field(default_factory=asyncio.Queue)
    release: asyncio.Event = field(default_factory=asyncio.Event)

    async def translate(
        self,
        *,
        utterance_id: UUID,
        text: str,
        system_prompt: str,
        source_language: str,
        target_language: str,
        context: str = "",
        scene_participant_count: int | None = None,
    ) -> Translation:
        await self.started.put(
            {
                "utterance_id": utterance_id,
                "text": text,
                "system_prompt": system_prompt,
                "source_language": source_language,
                "target_language": target_language,
                "context": context,
            }
        )
        await self.release.wait()
        return Translation(
            utterance_id=utterance_id,
            text=f"translated-{target_language}",
            source_text=text,
            source_language=source_language,
            target_language=target_language,
        )

    async def close(self) -> None:
        return None


@dataclass
class TargetControlledProvider:
    started: asyncio.Queue[tuple[str, str]] = field(default_factory=asyncio.Queue)
    releases: dict[tuple[str, str], asyncio.Event] = field(default_factory=dict)
    failed_targets: set[str] = field(default_factory=set)

    async def translate(
        self,
        *,
        utterance_id: UUID,
        text: str,
        system_prompt: str,
        source_language: str,
        target_language: str,
        context: str = "",
        scene_participant_count: int | None = None,
    ) -> Translation:
        _ = system_prompt, context
        key = (text, target_language)
        release = self.releases.setdefault(key, asyncio.Event())
        await self.started.put(key)
        await release.wait()
        if target_language in self.failed_targets:
            raise RuntimeError("target failed")
        return Translation(
            utterance_id=utterance_id,
            text=f"translated-{target_language}",
            source_text=text,
            source_language=source_language,
            target_language=target_language,
        )

    async def close(self) -> None:
        return None


class RecordingOsc:
    def __init__(self) -> None:
        self.messages: list[object] = []

    def enqueue(self, message: object) -> None:
        self.messages.append(message)

    def send_immediate(self, _text: str) -> tuple[bool, None]:

        return True, None

    def send_typing(self, _is_typing: bool) -> None:
        return None

    def set_typing_reason(self, _reason: str, _active: bool) -> None:
        return None

    def clear_typing_reasons(self) -> None:
        return None

    def process_due(self) -> None:
        return None


@dataclass
class RecordingOverlay:
    events: list[object] = field(default_factory=list)

    async def emit(self, event: object) -> None:
        self.events.append(event)

    def active_self_overlay_metadata(self) -> None:
        return None


class RecordingRuntimeLogging:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def emit_basic(self, message: str, *, level: int = 20) -> None:
        _ = level
        self.messages.append(message)

    def emit_diagnostic(self, message: str, *, level: int = 20) -> bool:
        _ = level
        self.messages.append(message)
        return True

    def emit_diagnostic_lazy(self, build_message, *, level: int = 20) -> bool:
        _ = level
        self.messages.append(build_message())
        return True


class StalledBridgeConnection:
    def __init__(self) -> None:
        self.send_started = asyncio.Event()
        self.release_send = asyncio.Event()
        self.sent_payloads: list[str] = []

    async def send(self, payload: str) -> None:
        self.send_started.set()
        await self.release_send.wait()
        self.sent_payloads.append(payload)

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_dual_target_turns_admit_in_order_and_execute_without_provider_barriers() -> None:
    provider = ConcurrentRecordingProvider()
    harness = compose_translation_test_harness(
        stt=None,
        llm=provider,
        osc=RecordingOsc(),
        source_language="en",
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )

    try:
        first_parent = (await harness.self_owner.submit_text("first source")).turn_id
        first_calls = [
            await asyncio.wait_for(provider.started.get(), timeout=1),
            await asyncio.wait_for(provider.started.get(), timeout=1),
        ]
        second_parent = (await harness.self_owner.submit_text("second source")).turn_id
        second_calls = [
            await asyncio.wait_for(provider.started.get(), timeout=1),
            await asyncio.wait_for(provider.started.get(), timeout=1),
        ]

        assert {call["target_language"] for call in first_calls} == {"zh-CN", "ja"}
        assert {call["target_language"] for call in second_calls} == {"zh-CN", "ja"}
        assert len({call["utterance_id"] for call in first_calls}) == 2
        assert len({call["utterance_id"] for call in second_calls}) == 2
        assert first_parent != second_parent
        assert all(call["context"] == "" for call in first_calls)
        assert all(call["context"] == '- [self] "first source"' for call in second_calls)
    finally:
        provider.release.set()
        await harness.translation_turns.wait_for_idle()
        await harness.translation_turns.close()


@pytest.mark.asyncio
async def test_failed_child_creation_does_not_retain_prepared_self_request() -> None:
    provider = ConcurrentRecordingProvider()
    provider.release.set()
    harness = compose_translation_test_harness(
        stt=None,
        llm=provider,
        osc=RecordingOsc(),
        source_language="en",
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    original_child_created = harness.translation_turns.on_child_created

    async def fail_primary_creation(child) -> None:
        if child.channel == "self" and child.target_index == 0:
            raise RuntimeError("primary child creation failed")
        await original_child_created(child)

    harness.translation_turns.on_child_created = fail_primary_creation
    try:
        await harness.self_owner.submit_text("source")
        await harness.translation_turns.wait_for_idle()
        assert harness.self_owner._admitted_requests == {}
        assert harness.translation_turns.has_resources is False
    finally:
        await harness.translation_turns.close()


@pytest.mark.asyncio
async def test_end_to_end_secondary_first_publishes_progressive_parent_snapshots() -> None:
    provider = TargetControlledProvider()
    osc = RecordingOsc()
    overlay = RecordingOverlay()
    harness = compose_translation_test_harness(
        stt=None,
        llm=provider,
        osc=osc,
        overlay_sink=overlay,
        source_language="en",
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )

    try:
        parent_id = (await harness.self_owner.submit_text("source text")).turn_id
        started = {
            await asyncio.wait_for(provider.started.get(), timeout=1),
            await asyncio.wait_for(provider.started.get(), timeout=1),
        }
        assert started == {("source text", "zh-CN"), ("source text", "ja")}

        provider.releases[("source text", "ja")].set()
        for _ in range(100):
            if len(osc.messages) == 1:
                break
            await asyncio.sleep(0)
        assert [(message.utterance_id, message.text) for message in osc.messages] == [
            (parent_id, "translated-ja")
        ]
        assert osc.messages[0].target_indexes == (1,)
        assert osc.messages[0].target_languages == ("ja",)
        first_ui_events = []
        while not harness.ui_events.empty():
            first_ui_events.append(harness.ui_events.get_nowait())
        assert sum(event.type == UIEventType.TRANSCRIPT_FINAL for event in first_ui_events) == 1
        assert sum(event.type == UIEventType.TRANSLATION_DONE for event in first_ui_events) == 0
        assert sum(event.type == UIEventType.OSC_SENT for event in first_ui_events) == 1
        assert [event.type for event in overlay.events] == ["self_transcript_final"]
        requests = harness.translation_requests
        assert requests.prepare("next turn", target_language="ja").context == (
            '- [self] "source text" => "translated-ja"'
        )
        assert requests.prepare("next turn", target_language="zh-CN").context == (
            '- [self] "source text"'
        )

        provider.releases[("source text", "zh-CN")].set()
        await harness.translation_turns.wait_for_idle()
        assert [(message.utterance_id, message.text) for message in osc.messages] == [
            (parent_id, "translated-ja"),
            (parent_id, "translated-zh-CN\ntranslated-ja"),
        ]
        assert osc.messages[1].target_indexes == (0, 1)
        assert osc.messages[1].target_languages == ("zh-CN", "ja")
        assert requests.prepare("next turn", target_language="zh-CN").context == (
            '- [self] "source text" => "translated-zh-CN"'
        )
        assert requests.prepare("next turn", target_language="ja").context == (
            '- [self] "source text" => "translated-ja"'
        )
        final_ui_events = []
        while not harness.ui_events.empty():
            final_ui_events.append(harness.ui_events.get_nowait())
        translation_events = [
            event for event in final_ui_events if event.type == UIEventType.TRANSLATION_DONE
        ]
        assert [event.utterance_id for event in translation_events] == [parent_id]
        assert [event.payload.target_language for event in translation_events] == ["zh-CN"]
        assert [event.type for event in overlay.events] == [
            "self_transcript_final",
            "translation_final",
            "utterance_closed",
        ]
        assert all(event.utterance_id == parent_id for event in overlay.events)
        assert len(harness.self_runtime.utterances) == 2
        assert all(
            bundle.final is not None and bundle.final.text == "source text"
            for bundle in harness.self_runtime.utterances.values()
        )
        assert harness.output_projection.self_turn_aggregate_count == 0
    finally:
        for release in provider.releases.values():
            release.set()
        await harness.translation_turns.close()


@pytest.mark.asyncio
async def test_auto_self_speech_translates_whole_utterance_once_for_each_target() -> None:
    provider = ConcurrentRecordingProvider()
    provider.release.set()
    harness = compose_translation_test_harness(
        llm=provider,
        osc=RecordingOsc(),
        source_language="ko",
        self_source_mode="auto",
        target_language="en",
        self_target_languages=("en", "ja"),
        low_latency_mode=False,
    )
    utterance_id = uuid4()
    text = "Hello. How are you?"
    try:
        await harness.dispatch_stt_event(
            STTFinalEvent(
                utterance_id,
                Transcript(
                    utterance_id,
                    text,
                    True,
                    final_language_runs=(
                        FinalLanguageRun("Hello. ", "en"),
                        FinalLanguageRun("How are you?", "en"),
                    ),
                ),
            )
        )
        await asyncio.wait_for(harness.translation_turns.wait_for_idle(), timeout=1)

        calls = []
        while not provider.started.empty():
            call = provider.started.get_nowait()
            calls.append((call["text"], call["source_language"], call["target_language"]))
        assert sorted(calls) == [(text, "en", "en"), (text, "en", "ja")]
    finally:
        await harness.stop()


@pytest.mark.asyncio
async def test_auto_low_latency_merge_translates_whole_utterance_with_unspecified_source() -> None:
    provider = ConcurrentRecordingProvider()
    osc = RecordingOsc()
    harness = compose_translation_test_harness(
        stt=None,
        llm=provider,
        osc=osc,
        source_language="ko",
        self_source_mode="auto",
        target_language="en",
        self_target_languages=("en", "ja"),
        low_latency_mode=True,
        low_latency_finalize_wait_ms=0,
        chatbox_include_source=False,
    )
    first_id, second_id = uuid4(), uuid4()
    try:
        await harness.start()
        for utterance_id, text in ((first_id, "  Hello. "), (second_id, " Goodbye ")):
            await harness.dispatch_stt_event(
                STTFinalEvent(
                    utterance_id,
                    Transcript(
                        utterance_id,
                        text,
                        True,
                        final_language_runs=(FinalLanguageRun(text, "en"),),
                    ),
                )
            )
        await harness.self_owner.handle_vad_event(SpeechEnd(first_id))
        await harness.self_owner.handle_vad_event(SpeechEnd(second_id))
        provider.release.set()
        await asyncio.wait_for(harness.translation_turns.wait_for_idle(), timeout=1)
        await until(lambda: bool(osc.messages))

        text = "Hello. Goodbye"
        calls = []
        while not provider.started.empty():
            call = provider.started.get_nowait()
            if call["text"] == text:
                calls.append((call["source_language"], call["target_language"]))
        assert sorted(calls) == [("auto", "en"), ("auto", "ja")]
        assert osc.messages[-1].text == "translated-en\ntranslated-ja"
        (entry,) = harness.self_runtime.translation_history
        assert (entry.text, entry.source_language) == (text, "auto")
        assert entry.translation_for("en") == "translated-en"
        assert entry.translation_for("ja") == "translated-ja"
    finally:
        provider.release.set()
        await harness.stop()


@pytest.mark.asyncio
async def test_split_dual_target_chatbox_remembers_whole_source_text() -> None:
    provider = TargetControlledProvider()
    osc = RecordingOsc()
    harness = compose_translation_test_harness(
        stt=None,
        llm=provider,
        osc=osc,
        source_language="en",
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
        chatbox_source_format="{previous_original}\\n{translation}",
    )
    parent_id = uuid4()
    try:
        await harness.start()
        await harness.dispatch_stt_event(
            STTFinalEvent(
                utterance_id=parent_id,
                transcript=Transcript(
                    utterance_id=parent_id,
                    channel="self",
                    text="alpha beta",
                    is_final=True,
                    final_language_runs=(
                        FinalLanguageRun("alpha ", "en"),
                        FinalLanguageRun("beta", "ko"),
                    ),
                ),
            )
        )
        for _ in range(4):
            await asyncio.wait_for(provider.started.get(), timeout=1)
        for key in (("alpha ", "zh-CN"), ("alpha ", "ja"), ("beta", "ja"), ("beta", "zh-CN")):
            provider.releases[key].set()
        await until(lambda: any(m.text.count("translated-") == 4 for m in osc.messages))

        retention = osc.messages[-1].retention
        assert retention is not None
        assert retention.original == "alpha beta"
    finally:
        for release in provider.releases.values():
            release.set()
        await harness.stop()


@pytest.mark.asyncio
async def test_low_latency_primary_failure_keeps_secondary_in_chatbox_not_overlay() -> None:
    provider = TargetControlledProvider(failed_targets={"zh-CN"})
    osc = RecordingOsc()
    presenter = OverlayPresenter(calibration=OverlayCalibration())
    harness = compose_translation_test_harness(
        stt=None,
        llm=provider,
        osc=osc,
        overlay_sink=presenter,
        source_language="en",
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
        low_latency_mode=True,
        low_latency_finalize_wait_ms=0,
        chatbox_include_source=False,
    )
    source_id = uuid4()
    try:
        await harness.start()
        await harness.self_owner.handle_vad_event(SpeechEnd(source_id))
        await harness.dispatch_stt_event(
            STTFinalEvent(source_id, Transcript(source_id, "source text", True))
        )
        started = {
            await asyncio.wait_for(provider.started.get(), timeout=1),
            await asyncio.wait_for(provider.started.get(), timeout=1),
        }
        assert started == {("source text", "zh-CN"), ("source text", "ja")}
        provider.releases[("source text", "ja")].set()
        await until(lambda: bool(osc.messages))
        assert osc.messages[-1].text == "translated-ja"
        assert presenter.snapshot().blocks[0].secondary_text == ""
        provider.releases[("source text", "zh-CN")].set()
        await asyncio.wait_for(harness.translation_turns.wait_for_idle(), timeout=2)
        await until(
            lambda: any(block.block_variant == "finalized" for block in presenter.snapshot().blocks)
        )
        block = presenter.snapshot().blocks[0]
        assert block.primary_text == "source text"
        assert block.secondary_text == ""
        assert block.secondary_language is None
        assert osc.messages[-1].text == "translated-ja"
    finally:
        for release in provider.releases.values():
            release.set()
        await harness.stop()
        await presenter.close()


@pytest.mark.asyncio
async def test_split_self_primary_a_survives_b_retirement_until_its_own_deadline() -> None:
    clock = FakeClock(_now=10.0)
    provider = TargetControlledProvider()
    expiration_sleeps: asyncio.Queue[tuple[asyncio.Task[None], float, asyncio.Event]] = (
        asyncio.Queue()
    )

    async def controlled_sleep(delay: float) -> None:
        release = asyncio.Event()
        task = asyncio.current_task()
        assert task is not None
        await expiration_sleeps.put((task, delay, release))
        await release.wait()

    class SnapshotBridge:
        def __init__(self) -> None:
            self.snapshots: list[object] = []
            self.published = asyncio.Event()

        async def replace_snapshot(
            self, snapshot: object, *, block_expirations: object | None = None
        ) -> None:
            self.snapshots.append(snapshot)
            self.published.set()

    class ForwardingOverlay:
        def __init__(self, presenter: OverlayPresenter) -> None:
            self.presenter = presenter
            self.translations: asyncio.Queue[object] = asyncio.Queue()
            self.closed: asyncio.Queue[object] = asyncio.Queue()

        async def emit(self, event: object) -> None:
            await self.presenter.emit(event)
            if getattr(event, "type", None) == "translation_final":
                await self.translations.put(event)
            if getattr(event, "type", None) == "utterance_closed":
                await self.closed.put(event)

        def active_self_overlay_metadata(self) -> object:
            return self.presenter.active_self_overlay_metadata()

    bridge = SnapshotBridge()
    presenter = OverlayPresenter(
        calibration=OverlayCalibration(),
        bridge=bridge,
        clock=clock,
        sleep=controlled_sleep,
        visible_window_target_blocks=3,
    )

    async def current_expiration_sleep(
        utterance_id: UUID,
    ) -> tuple[float, asyncio.Event]:
        while True:
            task, delay, release = await asyncio.wait_for(expiration_sleeps.get(), timeout=1)
            if task is presenter._expiration_tasks.get(("self", utterance_id)):
                return delay, release

    overlay = ForwardingOverlay(presenter)
    harness = compose_translation_test_harness(
        stt=None,
        llm=provider,
        osc=RecordingOsc(),
        overlay_sink=overlay,
        clock=clock,
        source_language="en",
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    parent_id = uuid4()

    try:
        await harness.dispatch_stt_event(
            STTFinalEvent(
                utterance_id=parent_id,
                transcript=Transcript(
                    utterance_id=parent_id,
                    channel="self",
                    text="alpha beta",
                    is_final=True,
                    created_at=clock.now(),
                    final_language_runs=(
                        FinalLanguageRun("alpha ", "en"),
                        FinalLanguageRun("beta", "ko"),
                    ),
                ),
            )
        )
        started = {await asyncio.wait_for(provider.started.get(), timeout=1) for _ in range(4)}
        assert started == {
            ("alpha ", "zh-CN"),
            ("alpha ", "ja"),
            ("beta", "zh-CN"),
            ("beta", "ja"),
        }
        original_blocks = presenter.snapshot().blocks
        assert {block.primary_text for block in original_blocks} == {
            "alpha beta",
            "alpha",
            "beta",
        }
        assert all(block.secondary_text == "" for block in original_blocks)
        assert any(block.id == f"self:{parent_id}" for block in original_blocks)
        a_id = next(block.id for block in original_blocks if block.primary_text == "alpha")
        b_id = next(block.id for block in original_blocks if block.primary_text == "beta")
        assert len({f"self:{parent_id}", a_id, b_id}) == 3

        provider.releases[("beta", "zh-CN")].set()
        b_event = await asyncio.wait_for(overlay.translations.get(), timeout=1)
        assert b_event.utterance_id == UUID(b_id.removeprefix("self:"))
        b_closed = await asyncio.wait_for(overlay.closed.get(), timeout=1)
        assert b_closed.utterance_id == b_event.utterance_id
        b_sleep, release_b = await current_expiration_sleep(b_event.utterance_id)
        assert b_sleep == 8.0
        blocks = {block.id: block for block in presenter.snapshot().blocks}
        assert blocks[b_id].primary_text == "beta"
        assert blocks[b_id].secondary_text == "translated-zh-CN"
        assert blocks[a_id].primary_text == "alpha"
        assert blocks[a_id].secondary_text == ""

        clock.advance(4.0)
        provider.releases[("alpha ", "zh-CN")].set()
        a_event = await asyncio.wait_for(overlay.translations.get(), timeout=1)
        assert a_event.utterance_id == UUID(a_id.removeprefix("self:"))
        a_closed = await asyncio.wait_for(overlay.closed.get(), timeout=1)
        assert a_closed.utterance_id == a_event.utterance_id
        a_sleep, release_a = await current_expiration_sleep(a_event.utterance_id)
        assert a_sleep == 8.0
        blocks = {block.id: block for block in presenter.snapshot().blocks}
        assert blocks[a_id].primary_text == "alpha"
        assert blocks[a_id].secondary_text == "translated-zh-CN"
        assert blocks[b_id].secondary_text == "translated-zh-CN"

        bridge.published.clear()
        clock.advance(4.0)
        release_b.set()
        await asyncio.wait_for(bridge.published.wait(), timeout=1)
        blocks = {block.id: block for block in presenter.snapshot().blocks}
        assert b_id not in blocks
        assert blocks[a_id].primary_text == "alpha"
        assert blocks[a_id].secondary_text == "translated-zh-CN"

        bridge.published.clear()
        clock.advance(4.0)
        release_a.set()
        await asyncio.wait_for(bridge.published.wait(), timeout=1)
        assert a_id not in {block.id for block in presenter.snapshot().blocks}
        expired_snapshot = presenter.snapshot()
        published_count = len(bridge.snapshots)
        await presenter.emit(
            replace(
                a_event,
                seq=a_event.seq + 100,
                event_id=uuid4().hex,
                created_at=clock.now(),
                text="late A translation",
            )
        )
        assert presenter.snapshot() == expired_snapshot
        assert len(bridge.snapshots) == published_count
    finally:
        for release in provider.releases.values():
            release.set()
        await harness.translation_turns.close()
        await harness.output_runtime.close()
        await presenter.close()


@pytest.mark.asyncio
async def test_two_dual_target_parents_complete_secondary_first_through_stalled_bridge() -> None:
    provider = TargetControlledProvider()
    osc = RecordingOsc()
    bridge = OverlayBridge(session_token="dual-target-token")
    connection = StalledBridgeConnection()
    bridge._authenticated_connections.add(connection)  # type: ignore[arg-type]
    presenter = OverlayPresenter(
        calibration=OverlayCalibration(),
        bridge=bridge,
    )
    harness = compose_translation_test_harness(
        stt=None,
        llm=provider,
        osc=osc,
        overlay_sink=presenter,
        source_language="en",
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )

    try:
        first_parent = (await harness.self_owner.submit_text("first parent")).turn_id
        first_started = {
            await asyncio.wait_for(provider.started.get(), timeout=1) for _ in range(2)
        }
        assert first_started == {
            ("first parent", "zh-CN"),
            ("first parent", "ja"),
        }
        await connection.send_started.wait()
        provider.releases[("first parent", "ja")].set()
        for _ in range(100):
            if len(osc.messages) == 1:
                break
            await asyncio.sleep(0)
        assert osc.messages[0].utterance_id == first_parent
        assert osc.messages[0].target_indexes == (1,)
        provider.releases[("first parent", "zh-CN")].set()
        await harness.translation_turns.wait_for_parent(first_parent)

        second_parent = (await harness.self_owner.submit_text("second parent")).turn_id
        second_started = {
            await asyncio.wait_for(provider.started.get(), timeout=1) for _ in range(2)
        }
        assert second_started == {
            ("second parent", "zh-CN"),
            ("second parent", "ja"),
        }
        provider.releases[("second parent", "ja")].set()
        for _ in range(100):
            if len(osc.messages) == 3:
                break
            await asyncio.sleep(0)
        assert osc.messages[2].utterance_id == second_parent
        assert osc.messages[2].target_indexes == (1,)
        provider.releases[("second parent", "zh-CN")].set()
        await harness.translation_turns.wait_for_idle()
        parent_ids = [first_parent, second_parent]

        by_parent = {
            parent_id: [
                message.target_indexes
                for message in osc.messages
                if message.utterance_id == parent_id
            ]
            for parent_id in parent_ids
        }
        assert by_parent == {
            parent_ids[0]: [(1,), (0, 1)],
            parent_ids[1]: [(1,), (0, 1)],
        }
        assert harness.output_runtime.overlay_admission_snapshot() == {
            "active": 0,
            "unsent": 0,
            "batches": 0,
            "reserved_bytes": 0,
            "scopes": {},
        }
        assert connection.sent_payloads == []
    finally:
        for release in provider.releases.values():
            release.set()
        connection.release_send.set()
        await harness.translation_turns.close()
        await harness.output_runtime.close()
        await presenter.close()
        await bridge.stop()


@pytest.mark.asyncio
async def test_overlapping_dual_target_parent_projects_ready_surfaces_before_chatbox() -> None:
    provider = TargetControlledProvider()
    osc = RecordingOsc()
    bridge = OverlayBridge(session_token="dual-target-overlap-token")
    connection = StalledBridgeConnection()
    bridge._authenticated_connections.add(connection)
    presenter = OverlayPresenter(
        calibration=OverlayCalibration(),
        bridge=bridge,
    )
    harness = compose_translation_test_harness(
        stt=None,
        llm=provider,
        osc=osc,
        overlay_sink=presenter,
        source_language="en",
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    observed_ui = []

    async def wait_for_second_primary_surface(parent_id: UUID) -> None:
        while True:
            while not harness.ui_events.empty():
                observed_ui.append(harness.ui_events.get_nowait())
            second_translation_visible = any(
                event.type == UIEventType.TRANSLATION_DONE and event.utterance_id == parent_id
                for event in observed_ui
            )
            block = next(
                (item for item in bridge.snapshot().blocks if item.id == f"self:{parent_id}"),
                None,
            )
            if (
                second_translation_visible
                and block is not None
                and block.secondary_text == "translated-zh-CN"
            ):
                return
            await asyncio.sleep(0)

    try:
        first_parent = (await harness.self_owner.submit_text("first overlap")).turn_id
        first_started = {
            await asyncio.wait_for(provider.started.get(), timeout=1) for _ in range(2)
        }
        assert first_started == {
            ("first overlap", "zh-CN"),
            ("first overlap", "ja"),
        }
        second_parent = (await harness.self_owner.submit_text("second overlap")).turn_id
        second_started = {
            await asyncio.wait_for(provider.started.get(), timeout=1) for _ in range(2)
        }
        assert second_started == {
            ("second overlap", "zh-CN"),
            ("second overlap", "ja"),
        }
        await connection.send_started.wait()
        provider.releases[("first overlap", "zh-CN")].set()

        provider.releases[("second overlap", "zh-CN")].set()
        await asyncio.wait_for(
            wait_for_second_primary_surface(second_parent),
            timeout=1,
        )

        assert not harness.translation_turns.is_parent_closed(first_parent)
        assert not harness.translation_turns.is_parent_closed(second_parent)
        admission = harness.output_runtime.overlay_admission_snapshot()
        chatbox_scope = admission["scopes"]["manual:chatbox"]
        assert chatbox_scope["active"] == 1
        assert chatbox_scope["unsent"] == 1
        assert 0 < chatbox_scope["reserved_bytes"] <= 2 * 1024 * 1024
        assert connection.sent_payloads == []

        provider.releases[("first overlap", "ja")].set()
        provider.releases[("second overlap", "ja")].set()
        await harness.translation_turns.wait_for_idle()
        assert harness.output_runtime.overlay_admission_snapshot()["reserved_bytes"] == 0
    finally:
        for release in provider.releases.values():
            release.set()
        connection.release_send.set()
        await harness.translation_turns.close()
        await harness.output_runtime.close()
        await presenter.close()
        await bridge.stop()


@pytest.mark.asyncio
async def test_newer_transcript_visibility_suppresses_older_primary_latest_surfaces() -> None:
    provider = TargetControlledProvider()
    osc = RecordingOsc()
    overlay = RecordingOverlay()
    harness = compose_translation_test_harness(
        stt=None,
        llm=provider,
        osc=osc,
        overlay_sink=overlay,
        source_language="en",
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )

    try:
        older_parent_id = (await harness.self_owner.submit_text("older source")).turn_id
        await asyncio.wait_for(provider.started.get(), timeout=1)
        await asyncio.wait_for(provider.started.get(), timeout=1)
        newer_parent_id = (await harness.self_owner.submit_text("newer source")).turn_id
        await asyncio.wait_for(provider.started.get(), timeout=1)
        await asyncio.wait_for(provider.started.get(), timeout=1)

        provider.releases[("older source", "zh-CN")].set()
        for _ in range(100):
            older_bundle = harness.self_runtime.utterances.get(older_parent_id)
            if older_bundle is not None and older_bundle.translation is not None:
                break
            await asyncio.sleep(0)

        ui_events = []
        while not harness.ui_events.empty():
            ui_events.append(harness.ui_events.get_nowait())
        assert [
            event.utterance_id for event in ui_events if event.type == UIEventType.TRANSCRIPT_FINAL
        ] == [older_parent_id, newer_parent_id]
        assert not any(event.type == UIEventType.TRANSLATION_DONE for event in ui_events)
        assert not any(event.type == UIEventType.OSC_SENT for event in ui_events)
        assert osc.messages == []
        assert [event.type for event in overlay.events] == [
            "self_transcript_final",
            "self_transcript_final",
        ]
        assert [event.utterance_id for event in overlay.events] == [
            older_parent_id,
            newer_parent_id,
        ]
        assert harness.self_runtime.utterances[older_parent_id].translation is not None
    finally:
        for release in provider.releases.values():
            release.set()
        await harness.translation_turns.wait_for_idle()
        await harness.translation_turns.close()


@pytest.mark.asyncio
async def test_direct_self_translation_uses_dual_target_turn_lifecycle() -> None:
    provider = TargetControlledProvider()
    osc = RecordingOsc()
    harness = compose_translation_test_harness(
        stt=None,
        llm=provider,
        osc=osc,
        source_language="en",
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    parent_id = uuid4()
    task = asyncio.create_task(harness.self_owner.translate_and_enqueue(parent_id, "source text"))

    try:
        started = {
            await asyncio.wait_for(provider.started.get(), timeout=1),
            await asyncio.wait_for(provider.started.get(), timeout=1),
        }
        assert started == {("source text", "zh-CN"), ("source text", "ja")}

        provider.releases[("source text", "ja")].set()
        for _ in range(100):
            if len(osc.messages) == 1:
                break
            await asyncio.sleep(0)
        assert [(message.utterance_id, message.text) for message in osc.messages] == [
            (parent_id, "translated-ja")
        ]

        provider.releases[("source text", "zh-CN")].set()
        await asyncio.wait_for(task, timeout=1)
        assert [(message.utterance_id, message.text) for message in osc.messages] == [
            (parent_id, "translated-ja"),
            (parent_id, "translated-zh-CN\ntranslated-ja"),
        ]
    finally:
        for release in provider.releases.values():
            release.set()
        await asyncio.gather(task, return_exceptions=True)
        await harness.translation_turns.close()
