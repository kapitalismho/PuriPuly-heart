from __future__ import annotations

import asyncio
import socket
from contextlib import closing
from dataclasses import replace
from uuid import uuid4

import pytest
from pythonosc.osc_message import OscMessage

from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.orchestrator.configuration import (
    TranslationRuntimeConfig,
    TranslationRuntimeConfigurationOwner,
)
from puripuly_heart.core.orchestrator.translation_diagnostics import (
    LatencyInheritanceDiagnostic,
    LatencyStageDiagnostic,
    OverlayEmitDiagnostic,
    SelfOverlayDecisionDiagnostic,
    SttEventLoopFailureDiagnostic,
    TranslationLatencyDiagnosticsOwner,
)
from puripuly_heart.core.orchestrator.translation_output_projection import (
    TranslationOutputProjectionOwner,
    TranslationUiMessageQueue,
)
from puripuly_heart.core.osc.chatbox_paginator import ChatboxPaginator
from puripuly_heart.core.osc.udp_sender import VrchatOscUdpSender
from puripuly_heart.core.runtime.output import OutputRuntime
from puripuly_heart.core.stt.backend import STTRecognitionUnit
from puripuly_heart.core.vad.gating import SpeechEnd
from puripuly_heart.domain.events import SelfTurnPresentation, SelfTurnTargetPresentation
from puripuly_heart.domain.models import ChannelId, OSCMessage, Translation
from puripuly_heart.domain.recognition import RecognitionStreamIdentity, RecognitionUnitIdentity
from tests.helpers.fakes import FakeSender
from tests.helpers.self_stream import Provider, begin, until
from tests.helpers.translation_owners import compose_translation_test_harness


class RuntimeLogging:
    def __init__(self) -> None:
        self.basic: list[str] = []
        self.detailed: list[str] = []

    def emit_failure(
        self,
        diagnostics,
        *,
        severity="error",
        disposition="failed",
        stage=None,
        exception=None,
    ) -> dict:
        from puripuly_heart.core.diagnostics import normalize_diagnostic

        record = normalize_diagnostic(
            diagnostics,
            instance_id=None,
            severity=severity,
            disposition=disposition,
            stage=stage,
            exception=exception,
        )
        self.basic.append(f"[Failure] code={record['code']}")
        return record

    def emit_basic(self, message: str, *, level: int = 20) -> None:
        _ = level
        self.basic.append(message)

    def emit_diagnostic(self, message: str, *, level: int = 20) -> bool:
        _ = level
        self.detailed.append(message)
        return True

    def emit_diagnostic_lazy(self, build_message, *, level: int = 20) -> bool:
        _ = level
        self.detailed.append(build_message())
        return True


class OverlayDiagnostics:
    def __init__(self) -> None:
        self.records: list[tuple[str, dict[str, object]]] = []

    def record_translation(self, event: str, **fields: object) -> None:
        self.records.append((event, fields))


class SttProvider:
    stt_provider_name = "soniox"
    channel = "peer"


class ExplodingSttProvider:
    @property
    def stt_provider_name(self) -> str:
        raise AssertionError("fallback-only STT diagnostics read provider metadata")


def make_owner(
    *,
    clock: FakeClock | None = None,
    runtime_logging: RuntimeLogging | None = None,
    overlay_diagnostics: OverlayDiagnostics | None = None,
) -> TranslationLatencyDiagnosticsOwner:
    config = TranslationRuntimeConfigurationOwner(
        replace(
            TranslationRuntimeConfig(),
            hangover_s=0.4,
            peer_hangover_s=0.9,
        )
    )
    return TranslationLatencyDiagnosticsOwner(
        clock=clock or FakeClock(_now=10.0),
        config_snapshot=config.snapshot,
        runtime_logging=runtime_logging,
        overlay_diagnostics=overlay_diagnostics,
    )


@pytest.mark.parametrize(
    "channel,stage,endpoint",
    [
        ("self", "self_chatbox_send", "chatbox_send"),
        ("self", "self_chatbox_final_accepted", "chatbox_final_accepted"),
        ("peer", "peer_overlay_applied", "overlay_applied"),
    ],
)
@pytest.mark.parametrize(
    "anchor,expected_ms",
    [(8.0, 8000), (0.0, 16000), (None, None), (17.0, None)],
)
def test_native_recognition_measures_frozen_anchor_at_actual_endpoint(
    channel: ChannelId,
    stage: str,
    endpoint: str,
    anchor: float | None,
    expected_ms: int | None,
) -> None:
    clock = FakeClock(_now=10.0)
    logging = RuntimeLogging()
    owner = make_owner(clock=clock, runtime_logging=logging)
    stream = RecognitionStreamIdentity(channel, 1, 1, "epoch", ("gemini_transcribe",))
    unit = STTRecognitionUnit(
        RecognitionUnitIdentity(stream, uuid4(), 1),
        "native final",
        estimated_last_speech_at=anchor,
    )
    clock.advance(5.0)
    owner.record_recognition_latency(unit)
    owner.retain_latency_until_output(channel, unit.identity.unit_id)
    owner.clear_latency_timeline(channel, unit.identity.unit_id)
    clock.advance(1.0)
    owner.record_output_latency_stage(LatencyStageDiagnostic(channel, unit.identity.unit_id, stage))

    if expected_ms is None:
        assert logging.basic == []
    else:
        assert len(logging.basic) == 1
        fields = dict(part.split("=", 1) for part in logging.basic[0].split()[1:])
        assert fields["channel"] == channel
        assert fields["endpoint"] == endpoint
        assert fields[f"last_speech_to_{endpoint}_ms"] == str(expected_ms)
        assert fields["estimated"] == "true"
    assert owner.snapshot().timeline_keys == frozenset()


@pytest.mark.parametrize(
    "channel,stage,endpoint",
    [
        ("self", "self_chatbox_send", "chatbox_send"),
        ("self", "self_chatbox_final_accepted", "chatbox_final_accepted"),
        ("peer", "peer_overlay_applied", "overlay_applied"),
    ],
)
@pytest.mark.parametrize("anchor", [8.0, None])
def test_native_recognition_fanout_finishes_without_local_speech_end(
    channel: ChannelId,
    stage: str,
    endpoint: str,
    anchor: float | None,
) -> None:
    logging = RuntimeLogging()
    owner = make_owner(runtime_logging=logging)
    stream = RecognitionStreamIdentity(channel, 1, 1, "epoch", ("gemini_transcribe",))
    unit = STTRecognitionUnit(
        RecognitionUnitIdentity(stream, uuid4(), 1),
        "native final",
        estimated_last_speech_at=anchor,
    )
    source_id = unit.identity.unit_id
    publication_id, first_id, second_id = (uuid4() for _ in range(3))
    owner.record_recognition_latency(unit)
    owner.inherit_latency(LatencyInheritanceDiagnostic(channel, publication_id, (source_id,)))
    for output_id in (first_id, second_id):
        owner.inherit_latency(LatencyInheritanceDiagnostic(channel, output_id, (publication_id,)))
        owner.retain_latency_until_output(channel, output_id)
        owner.clear_latency_timeline(channel, output_id)
    owner.clear_latency_timeline(channel, publication_id)
    owner.clear_latency_timeline(channel, source_id)
    assert owner.snapshot().timeline_keys == frozenset({(channel, first_id), (channel, second_id)})
    owner.record_output_latency_stage(
        LatencyStageDiagnostic(channel, first_id, stage, timestamp=11.0)
    )
    assert owner.snapshot().timeline_keys == frozenset({(channel, second_id)})
    owner.record_output_latency_stage(
        LatencyStageDiagnostic(channel, second_id, stage, timestamp=13.0)
    )

    if anchor is None:
        assert logging.basic == []
    else:
        fields = [
            dict(part.split("=", 1) for part in message.split()[1:]) for message in logging.basic
        ]
        assert [int(row[f"last_speech_to_{endpoint}_ms"]) for row in fields] == [3000, 5000]
        assert all(row["estimated"] == "true" for row in fields)
    assert owner.snapshot().timeline_keys == frozenset()


@pytest.mark.parametrize(
    "estimated_anchor,expected_ms,estimated",
    [(8.0, 1000, False), (9.0, 1000, True), (9.5, 500, True)],
)
def test_merged_anchor_preserves_estimate_metadata_for_latest_speech(
    estimated_anchor: float, expected_ms: int, estimated: bool
) -> None:
    logging = RuntimeLogging()
    owner = make_owner(runtime_logging=logging)
    stream = RecognitionStreamIdentity("self", 1, 1, "epoch", ("gemini_transcribe",))
    unit = STTRecognitionUnit(
        RecognitionUnitIdentity(stream, uuid4(), 1),
        "native final",
        estimated_last_speech_at=estimated_anchor,
    )
    owner.record_recognition_latency(unit)
    exact_id, output_id = uuid4(), uuid4()
    owner.record_latency_stage(
        LatencyStageDiagnostic("self", exact_id, "last_speech", timestamp=9.0)
    )
    owner.record_latency_stage(
        LatencyStageDiagnostic("self", exact_id, "speech_end", timestamp=9.4)
    )
    owner.inherit_latency(
        LatencyInheritanceDiagnostic("self", output_id, (unit.identity.unit_id, exact_id))
    )
    owner.clear_latency_timeline("self", unit.identity.unit_id)
    owner.clear_latency_timeline("self", exact_id)
    owner.record_output_latency_stage(
        LatencyStageDiagnostic("self", output_id, "self_chatbox_send", timestamp=10.0)
    )

    assert len(logging.basic) == 1
    fields = dict(part.split("=", 1) for part in logging.basic[0].split()[1:])
    assert int(fields["last_speech_to_chatbox_send_ms"]) == expected_ms
    assert ("estimated" in fields) is estimated
    assert owner.snapshot().timeline_keys == frozenset()


def test_owner_summarizes_actual_delayed_chatbox_send_from_last_speech() -> None:
    clock = FakeClock(_now=10.0)
    logging = RuntimeLogging()
    configuration = TranslationRuntimeConfig(hangover_s=0.4)
    owner = TranslationLatencyDiagnosticsOwner(
        clock=clock,
        config_snapshot=lambda: TranslationRuntimeConfigurationOwner(configuration).snapshot(),
        runtime_logging=logging,
    )
    paginator = ChatboxPaginator(
        sender=FakeSender(),
        clock=clock,
        max_chars=4,
        page_interval_s=3.0,
        stage_recorder=owner.record_chatbox_stage,
    )
    paginator.enqueue(OSCMessage(utterance_id=uuid4(), text="abcdefgh", created_at=clock.now()))
    utterance_id = uuid4()
    owner.record_latency_stage(
        LatencyStageDiagnostic(
            channel="self",
            utterance_id=utterance_id,
            stage="last_speech",
            timestamp=8.0,
        )
    )
    owner.record_latency_stage(
        LatencyStageDiagnostic(
            channel="self",
            utterance_id=utterance_id,
            stage="speech_end",
            timestamp=9.0,
        )
    )
    paginator.enqueue(OSCMessage(utterance_id=utterance_id, text="done", created_at=clock.now()))
    owner.retain_latency_until_output("self", utterance_id)
    owner.clear_latency_timeline("self", utterance_id)

    assert logging.basic == []

    configuration = replace(configuration, hangover_s=9.0)
    clock.advance(3.0)
    paginator.process_due()

    assert logging.basic == [
        "[Basic][Latency] channel=self endpoint=chatbox_send last_speech_to_chatbox_send_ms=5000"
    ]
    assert owner.snapshot().timeline_keys == frozenset()


def test_first_successful_page_keeps_latency_after_earlier_page_failures() -> None:
    class SelectiveSender(FakeSender):
        def send_chatbox(self, text: str) -> None:
            if text != "ijkl":
                raise OSError("send failed")
            super().send_chatbox(text)

    clock = FakeClock(_now=10.0)
    logging = RuntimeLogging()
    owner = make_owner(clock=clock, runtime_logging=logging)
    sender = SelectiveSender()
    paginator = ChatboxPaginator(
        sender=sender, clock=clock, max_chars=4, stage_recorder=owner.record_chatbox_stage
    )
    utterance_id = uuid4()
    owner.record_latency_stage(
        LatencyStageDiagnostic(
            channel="self", utterance_id=utterance_id, stage="last_speech", timestamp=9.0
        )
    )
    owner.retain_latency_until_output("self", utterance_id)
    paginator.enqueue(OSCMessage(utterance_id=utterance_id, text="abcdefghijkl", created_at=10.0))
    owner.clear_latency_timeline("self", utterance_id)
    clock.advance(3.0)
    paginator.process_due()
    assert logging.basic == []
    clock.advance(3.0)
    paginator.process_due()

    assert sender.sent == ["ijkl"]
    assert len(logging.basic) == 1
    assert "last_speech_to_chatbox_send_ms=7000" in logging.basic[0]
    assert owner.snapshot().timeline_keys == frozenset()

    failed_id = uuid4()
    owner.record_latency_stage(
        LatencyStageDiagnostic(
            channel="self", utterance_id=failed_id, stage="last_speech", timestamp=16.0
        )
    )
    owner.retain_latency_until_output("self", failed_id)
    paginator.enqueue(OSCMessage(utterance_id=failed_id, text="abcdefgh", created_at=16.0))
    clock.advance(3.0)
    paginator.process_due()
    assert len(logging.basic) == 1
    assert owner.snapshot().timeline_keys == frozenset()


@pytest.mark.parametrize("same_parent", [False, True])
def test_pending_self_replacement_retires_only_superseded_timing(same_parent: bool) -> None:
    clock = FakeClock(_now=10.0)
    logging = RuntimeLogging()
    owner = make_owner(clock=clock, runtime_logging=logging)
    sender = FakeSender()
    paginator = ChatboxPaginator(
        sender=sender, clock=clock, max_chars=4, stage_recorder=owner.record_chatbox_stage
    )
    paginator.enqueue(OSCMessage(utterance_id=uuid4(), text="abcdefgh", created_at=10.0))
    old_id = uuid4()
    new_id = old_id if same_parent else uuid4()
    for revision, utterance_id, text in ((1, old_id, "old"), (2, new_id, "new")):
        owner.record_latency_stage(
            LatencyStageDiagnostic(
                channel="self", utterance_id=utterance_id, stage="last_speech", timestamp=9.0
            )
        )
        owner.retain_latency_until_output("self", utterance_id)
        paginator.enqueue(
            OSCMessage(
                utterance_id=utterance_id,
                text=text,
                created_at=10.0,
                self_speech=True,
                turn_generation=1,
                turn_order=1 if same_parent else revision,
                presentation_revision=revision,
            )
        )
        owner.clear_latency_timeline("self", utterance_id)
    clock.advance(3.0)
    paginator.process_due()

    assert sender.sent == ["abcd", "efgh", "new"]
    assert len(logging.basic) == 1
    assert "last_speech_to_chatbox_send_ms=4000" in logging.basic[0]
    assert owner.snapshot().timeline_keys == frozenset()


def test_late_source_end_reaches_committed_outputs_after_source_cleanup() -> None:
    clock = FakeClock(_now=13.0)
    logging = RuntimeLogging()
    owner = make_owner(clock=clock, runtime_logging=logging)
    source_id, publication_id, first_id, second_id = (uuid4() for _ in range(4))
    owner.record_latency_stage(
        LatencyStageDiagnostic("self", source_id, "stt_final", timestamp=9.0)
    )
    owner.inherit_latency(LatencyInheritanceDiagnostic("self", publication_id, (source_id,)))
    for output_id in (first_id, second_id):
        owner.inherit_latency(LatencyInheritanceDiagnostic("self", output_id, (publication_id,)))
        owner.retain_latency_until_output("self", output_id)
        owner.clear_latency_timeline("self", output_id)
    owner.clear_latency_timeline("self", publication_id)
    owner.clear_latency_timeline("self", source_id)
    owner.record_output_latency_stage(
        LatencyStageDiagnostic("self", first_id, "self_chatbox_send", timestamp=13.0)
    )
    assert logging.basic == []
    owner.record_latency_stage(
        LatencyStageDiagnostic("self", source_id, "last_speech", timestamp=9.5, publish_now=False)
    )
    owner.record_latency_stage(
        LatencyStageDiagnostic("self", source_id, "speech_end", timestamp=10.1)
    )
    owner.record_output_latency_stage(
        LatencyStageDiagnostic("self", second_id, "self_chatbox_send", timestamp=15.0)
    )

    assert len(logging.basic) == 2
    assert "last_speech_to_chatbox_send_ms=3500" in logging.basic[0]
    assert "last_speech_to_chatbox_send_ms=5500" in logging.basic[1]
    assert all("estimated=" not in message for message in logging.basic)
    assert owner.snapshot().timeline_keys == frozenset()


@pytest.mark.parametrize("late_last_speech,expected_ms", [(9.5, 500), (11.0, None)])
def test_merged_output_waits_for_latest_source_without_fabricating_zero_latency(
    late_last_speech: float, expected_ms: int | None
) -> None:
    logging = RuntimeLogging()
    owner = make_owner(runtime_logging=logging)
    first_id, late_id, output_id = (uuid4() for _ in range(3))
    owner.record_latency_stage(LatencyStageDiagnostic("self", late_id, "stt_final", timestamp=9.0))
    owner.record_latency_stage(
        LatencyStageDiagnostic("self", first_id, "last_speech", timestamp=8.0)
    )
    owner.record_latency_stage(
        LatencyStageDiagnostic("self", first_id, "speech_end", timestamp=8.5)
    )
    owner.inherit_latency(LatencyInheritanceDiagnostic("self", output_id, (first_id, late_id)))
    owner.retain_latency_until_output("self", output_id)
    owner.clear_latency_timeline("self", first_id)
    owner.clear_latency_timeline("self", late_id)
    owner.clear_latency_timeline("self", output_id)
    owner.record_output_latency_stage(
        LatencyStageDiagnostic("self", output_id, "self_chatbox_send", timestamp=10.0)
    )
    assert logging.basic == []
    owner.record_latency_stage(
        LatencyStageDiagnostic(
            "self", late_id, "last_speech", timestamp=late_last_speech, publish_now=False
        )
    )
    owner.record_latency_stage(
        LatencyStageDiagnostic("self", late_id, "speech_end", timestamp=late_last_speech + 0.5)
    )

    if expected_ms is None:
        assert logging.basic == []
    else:
        assert len(logging.basic) == 1
        assert f"last_speech_to_chatbox_send_ms={expected_ms}" in logging.basic[0]
    assert owner.snapshot().timeline_keys == frozenset()


def test_owner_does_not_measure_output_without_last_speech_origin() -> None:
    logging = RuntimeLogging()
    owner = make_owner(runtime_logging=logging)
    utterance_id = uuid4()
    owner.record_latency_stage(
        LatencyStageDiagnostic(
            channel="self",
            utterance_id=utterance_id,
            stage="speech_end",
            timestamp=10.0,
        )
    )
    owner.record_output_latency_stage(
        LatencyStageDiagnostic(
            channel="self",
            utterance_id=utterance_id,
            stage="self_chatbox_send",
            timestamp=10.5,
        )
    )

    assert logging.basic == []


def test_owner_inherits_and_clears_only_the_selected_timeline() -> None:
    owner = make_owner()
    source_id = uuid4()
    output_id = uuid4()
    peer_id = uuid4()
    owner.record_latency_stage(
        LatencyStageDiagnostic(
            channel="self",
            utterance_id=source_id,
            stage="speech_end",
            timestamp=10.0,
            publish_now=False,
        )
    )
    owner.record_latency_stage(
        LatencyStageDiagnostic(
            channel="peer",
            utterance_id=peer_id,
            stage="speech_end",
            timestamp=10.0,
            publish_now=False,
        )
    )
    owner.inherit_latency(
        LatencyInheritanceDiagnostic(
            channel="self",
            output_utterance_id=output_id,
            source_utterance_ids=(source_id,),
        )
    )

    assert owner.snapshot().timeline_keys == frozenset(
        {
            ("self", source_id),
            ("self", output_id),
            ("peer", peer_id),
        }
    )
    owner.clear_latency_state("self")
    assert owner.snapshot().timeline_keys == frozenset({("peer", peer_id)})


def test_owner_suppresses_duplicate_overlay_decisions() -> None:
    overlay = OverlayDiagnostics()
    owner = make_owner(overlay_diagnostics=overlay)
    diagnostic = SelfOverlayDecisionDiagnostic.create(
        merge_id=uuid4(),
        source="spec",
        active_text="active value",
        secondary_text="subtitle",
        spec_text_len=12,
        spec_translation_len=8,
        cached_secondary_len=0,
        reuse_mode="exact",
        resume_pending=False,
        resume_confirmed=False,
    )

    owner.record_self_overlay_decision(diagnostic)
    owner.record_self_overlay_decision(diagnostic)

    assert [event for event, _fields in overlay.records] == ["active_self_secondary"]


def test_owner_does_not_suppress_changed_overlay_text_with_same_length() -> None:
    overlay = OverlayDiagnostics()
    owner = make_owner(overlay_diagnostics=overlay)
    merge_id = uuid4()

    for active_text, secondary_text in (("alpha", "beta"), ("bravo", "zeta")):
        owner.record_self_overlay_decision(
            SelfOverlayDecisionDiagnostic.create(
                merge_id=merge_id,
                source="spec",
                active_text=active_text,
                secondary_text=secondary_text,
                spec_text_len=5,
                spec_translation_len=4,
                cached_secondary_len=0,
                reuse_mode=None,
                resume_pending=False,
                resume_confirmed=False,
            )
        )

    assert [event for event, _fields in overlay.records] == [
        "active_self_secondary",
        "active_self_secondary",
    ]


def test_owner_preserves_overlay_suppression_across_detach_and_replacement() -> None:
    first = OverlayDiagnostics()
    second = OverlayDiagnostics()
    owner = make_owner(overlay_diagnostics=first)
    merge_id = uuid4()
    unchanged = SelfOverlayDecisionDiagnostic.create(
        merge_id=merge_id,
        source="spec",
        active_text="alpha",
        secondary_text="beta",
        spec_text_len=5,
        spec_translation_len=4,
        cached_secondary_len=0,
        reuse_mode=None,
        resume_pending=False,
        resume_confirmed=False,
    )
    changed = SelfOverlayDecisionDiagnostic.create(
        merge_id=merge_id,
        source="spec",
        active_text="bravo",
        secondary_text="zeta",
        spec_text_len=5,
        spec_translation_len=4,
        cached_secondary_len=0,
        reuse_mode=None,
        resume_pending=False,
        resume_confirmed=False,
    )

    owner.record_self_overlay_decision(unchanged)
    assert owner.replace_overlay_diagnostics(
        None,
        expected_current=first,
        require_match=True,
    )
    assert owner.replace_overlay_diagnostics(second)
    owner.record_self_overlay_decision(unchanged)
    owner.record_self_overlay_decision(changed)

    assert [event for event, _fields in first.records] == ["active_self_secondary"]
    assert [event for event, _fields in second.records] == ["active_self_secondary"]


def test_owner_sanitizes_stt_failure_and_tracks_overlay_failure_state() -> None:
    logging = RuntimeLogging()
    owner = make_owner(runtime_logging=logging)
    owner.record_stt_event_loop_failure(
        SttEventLoopFailureDiagnostic(
            exception=RuntimeError("private speech secret-token"),
            provider=SttProvider(),
            default_channel="self",
        )
    )
    owner.record_overlay_sink_failure()

    combined = "\n".join(logging.basic + logging.detailed)
    assert "private speech" not in combined
    assert "secret-token" not in combined
    assert "code=stt.unknown" in combined
    assert owner.snapshot().last_error_source == "overlay_sink"


def test_owner_fallback_stt_failure_does_not_read_provider_metadata(caplog) -> None:
    owner = make_owner()

    owner.record_stt_event_loop_failure(
        SttEventLoopFailureDiagnostic(
            exception=RuntimeError("private speech secret-token"),
            provider=ExplodingSttProvider(),
            default_channel="self",
        )
    )

    assert "private speech" not in caplog.text
    assert any(record.levelname == "ERROR" for record in caplog.records)
    assert "secret-token" not in caplog.text


def test_owner_replaces_overlay_diagnostics_by_expected_identity() -> None:
    first = OverlayDiagnostics()
    second = OverlayDiagnostics()
    owner = make_owner(overlay_diagnostics=first)

    assert not owner.replace_overlay_diagnostics(
        second,
        expected_current=second,
        require_match=True,
    )
    assert owner.overlay_diagnostics is first
    assert owner.replace_overlay_diagnostics(
        second,
        expected_current=first,
        require_match=True,
    )
    owner.record_overlay_emit(
        OverlayEmitDiagnostic(
            event_kind="translation_final",
            utterance_id=uuid4(),
            channel="peer",
            secondary_len=7,
            sink_type="OverlayPresenter",
        )
    )

    assert owner.overlay_diagnostics is second
    assert [event for event, _fields in second.records] == ["overlay_emit"]


def _stream_latency_projection(clock, logging, sender):
    owner = make_owner(clock=clock, runtime_logging=logging)
    paginator = ChatboxPaginator(
        sender=sender, clock=clock, max_chars=4, stage_recorder=owner.record_chatbox_stage
    )
    runtime = OutputRuntime(chatbox=paginator, clock=clock)
    projection = TranslationOutputProjectionOwner(
        output_runtime=runtime,
        ui_messages=TranslationUiMessageQueue(asyncio.Queue(), runtime),
        diagnostics=owner,
        clock=clock,
    )
    return owner, paginator, runtime, projection


def _stream_latency_snapshot(utterance_id, *, final):
    translation = Translation(utterance_id=utterance_id, text="abcdefghijkl", target_language="en")
    return SelfTurnPresentation(
        utterance_id=utterance_id,
        turn_generation=0,
        turn_order=0,
        revision=1,
        source_revision=1,
        source_text="source",
        source_language="en",
        source_closed=final,
        status="complete" if final else "active",
        targets=(SelfTurnTargetPresentation("en", 1, "ready", translation),),
        created_at=10.0,
    )


@pytest.mark.asyncio
async def test_managed_failed_first_page_releases_guard_but_retains_first_success_latency():
    class SelectiveSender(FakeSender):
        def __init__(self):
            super().__init__()
            self.attempted = []

        def send_chatbox(self, text):
            self.attempted.append(text)
            if text != "ijkl":
                raise OSError("send failed")
            super().send_chatbox(text)

    clock = FakeClock(_now=10.0)
    logging = RuntimeLogging()
    sender = SelectiveSender()
    owner, paginator, runtime, projection = _stream_latency_projection(clock, logging, sender)
    utterance_id = uuid4()
    owner.record_latency_stage(
        LatencyStageDiagnostic(
            channel="self", utterance_id=utterance_id, stage="last_speech", timestamp=9.0
        )
    )
    configuration = replace(
        owner.config_snapshot(),
        value=replace(owner.config_snapshot().value, chatbox_include_source=False),
    )
    try:
        await projection.project_self_turn(
            _stream_latency_snapshot(utterance_id, final=True), configuration, source="Mic"
        )
        owner.clear_latency_timeline("self", utterance_id)
        clock.advance(3.0)
        paginator.process_due()
        assert logging.basic == []
        clock.advance(3.0)
        paginator.process_due()
        assert sender.sent == ["ijkl"]
        assert logging.basic == [
            "[Basic][Latency] channel=self endpoint=chatbox_send last_speech_to_chatbox_send_ms=7000"
        ]
        dispositions = [
            decision.reason
            for decision in runtime.routing_decisions
            if decision.metadata.get("stage") == "self_stream_delivery"
        ]
        assert dispositions == ["output_send_failed"]
        page_failures = [
            decision
            for decision in runtime.routing_decisions
            if decision.metadata.get("stage") == "chatbox_page_delivery"
        ]
        assert len(page_failures) == 1
        assert page_failures[0].reason == "page_send_failed"
        stream_failure = next(
            decision
            for decision in runtime.routing_decisions
            if decision.metadata.get("stage") == "self_stream_delivery"
        )
        assert stream_failure.publication_id == page_failures[0].publication_id == str(utterance_id)
        assert stream_failure.metadata["presentation_revision"] == (
            page_failures[0].metadata["presentation_revision"]
        )
        assert stream_failure.diagnostics.code == "osc_local_send_failed"
        assert page_failures[0].diagnostics.code == "osc_local_send_failed"
        assert (
            stream_failure.diagnostics.diagnostic_id != page_failures[0].diagnostics.diagnostic_id
        )
        assert page_failures[0].diagnostics.diagnostic_id == (
            paginator.last_failure_diagnostics.diagnostic_id
        )
        assert sender.attempted == ["abcd", "efgh", "ijkl"]
        assert "send failed" not in repr([stream_failure, *page_failures])
        assert owner.snapshot().timeline_keys == frozenset()
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_later_page", [False, True])
async def test_promoted_preview_measures_final_acceptance_without_inventing_final_send(
    fail_later_page,
):
    class SelectiveSender(FakeSender):
        def send_chatbox(self, text):
            if fail_later_page and text == "efgh":
                raise OSError("private-page-failure")
            super().send_chatbox(text)

    clock = FakeClock(_now=10.0)
    logging = RuntimeLogging()
    sender = SelectiveSender()
    owner, paginator, runtime, projection = _stream_latency_projection(clock, logging, sender)
    pages = []

    def record(event, **fields):
        if event == "page_send":
            pages.append(
                (fields["page_index"], fields["first_successful_page"], fields["self_turn_final"])
            )
        owner.record_chatbox_stage(event, **fields)

    paginator.stage_recorder = record
    utterance_id = uuid4()
    owner.record_latency_stage(
        LatencyStageDiagnostic(
            channel="self", utterance_id=utterance_id, stage="last_speech", timestamp=9.0
        )
    )
    configuration = replace(
        owner.config_snapshot(),
        value=replace(owner.config_snapshot().value, chatbox_include_source=False),
    )
    preview = _stream_latency_snapshot(utterance_id, final=False)
    try:
        await projection.project_self_turn(preview, configuration, source="Mic")
        assert logging.basic == []
        clock.advance(2.0)
        await projection.project_self_turn(
            replace(preview, revision=2, source_closed=True, status="complete"),
            configuration,
            source="Mic",
        )
        assert sender.sent == ["abcd"]
        assert len(logging.basic) == 1
        fields = dict(part.split("=", 1) for part in logging.basic[0].split()[1:])
        assert fields == {
            "channel": "self",
            "endpoint": "chatbox_final_accepted",
            "last_speech_to_chatbox_final_accepted_ms": "3000",
        }
        await projection.project_self_turn(
            replace(preview, revision=3, source_closed=True, status="complete"),
            configuration,
            source="Mic",
        )
        assert len(logging.basic) == 1
        clock.advance(3.0)
        paginator.process_due()
        assert sender.sent == (["abcd"] if fail_later_page else ["abcd", "efgh"])
        assert pages == (
            [(0, True, False)] if fail_later_page else [(0, True, False), (1, False, True)]
        )
        page_failures = [
            decision
            for decision in runtime.routing_decisions
            if decision.metadata.get("stage") == "chatbox_page_delivery"
        ]
        assert len(page_failures) == int(fail_later_page)
        if fail_later_page:
            assert page_failures[0].reason == "page_send_failed"
            assert page_failures[0].publication_id == str(utterance_id)
            assert page_failures[0].diagnostics.code == "osc_local_send_failed"
            assert "private-page-failure" not in repr(page_failures)
        assert [
            decision.reason
            for decision in runtime.routing_decisions
            if decision.metadata.get("stage") == "self_stream_delivery"
        ] == ["first_page_sent"]
        clock.advance(3.0)
        paginator.process_due()
        assert sender.sent == (["abcd", "ijkl"] if fail_later_page else ["abcd", "efgh", "ijkl"])
        assert pages[-1] == (2, False, True)
        assert len(logging.basic) == 1
        assert owner.snapshot().timeline_keys == frozenset()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_final_retracts_unsent_tail_and_accepts_already_sent_page():
    clock, logging, sender = FakeClock(_now=10.0), RuntimeLogging(), FakeSender()
    owner, paginator, runtime, projection = _stream_latency_projection(clock, logging, sender)
    uid = uuid4()
    owner.record_latency_stage(
        LatencyStageDiagnostic(channel="self", utterance_id=uid, stage="last_speech", timestamp=9.0)
    )
    config = owner.config_snapshot()
    config = replace(config, value=replace(config.value, chatbox_include_source=False))
    long = _stream_latency_snapshot(uid, final=False)
    target = long.targets[0]
    short = replace(
        long, targets=(replace(target, translation=Translation(uid, "abcd", target_language="en")),)
    )
    try:
        await projection.project_self_turn(short, config, source="Mic")
        clock.advance(1)
        await projection.project_self_turn(replace(long, revision=2), config, source="Mic")
        clock.advance(1)
        await projection.project_self_turn(
            replace(short, revision=3, source_closed=True, status="complete"), config, source="Mic"
        )
        clock.advance(3)
        paginator.process_due()
        assert sender.sent == ["abcd"]
        assert logging.basic == [
            "[Basic][Latency] channel=self endpoint=chatbox_final_accepted last_speech_to_chatbox_final_accepted_ms=3000"
        ]
    finally:
        await runtime.close()


@pytest.mark.parametrize("coverage_change", ["source", "source_epoch", "target"])
async def test_legacy_final_with_incompatible_coverage_needs_its_own_send(coverage_change):
    clock, logging, sender = FakeClock(_now=10.0), RuntimeLogging(), FakeSender()
    owner, _, runtime, projection = _stream_latency_projection(clock, logging, sender)
    config = owner.config_snapshot()
    config = replace(config, value=replace(config.value, chatbox_include_source=False))
    uid = uuid4()
    owner.record_latency_stage(
        LatencyStageDiagnostic(channel="self", utterance_id=uid, stage="last_speech", timestamp=9.0)
    )
    preview = _stream_latency_snapshot(uid, final=False)
    target = replace(preview.targets[0], translation=Translation(uid, "Okay", target_language="en"))
    preview = replace(preview, targets=(target,))
    language = "fr" if coverage_change == "target" else "en"
    source_revision = 1 if coverage_change == "target" else 2
    final = replace(
        preview,
        revision=2,
        source_text="revised source" if coverage_change == "source" else preview.source_text,
        source_revision=source_revision,
        targets=(
            SelfTurnTargetPresentation(
                language,
                source_revision,
                "ready",
                Translation(uid, "Okay", target_language=language),
            ),
        ),
        source_closed=True,
        status="complete",
    )
    try:
        await projection.project_self_turn(preview, config, source="Mic")
        clock.advance(1)
        await projection.project_self_turn(final, config, source="Mic")
        assert sender.sent == ["Okay", "Okay"]
        assert logging.basic == [
            "[Basic][Latency] channel=self endpoint=chatbox_send last_speech_to_chatbox_send_ms=2000"
        ]
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_failed_preview_later_success_stays_preview_until_genuine_final_send():
    class FailsOnceSender(FakeSender):
        def __init__(self):
            super().__init__()
            self.attempted = []

        def send_chatbox(self, text):
            self.attempted.append(text)
            if len(self.attempted) == 1:
                raise OSError("send failed")
            super().send_chatbox(text)

    clock = FakeClock(_now=10.0)
    logging = RuntimeLogging()
    sender = FailsOnceSender()
    owner, paginator, runtime, projection = _stream_latency_projection(clock, logging, sender)
    pages = []

    def record(event, **fields):
        if event == "page_send":
            pages.append(
                (fields["page_index"], fields["first_successful_page"], fields["self_turn_final"])
            )
        owner.record_chatbox_stage(event, **fields)

    paginator.stage_recorder = record
    utterance_id = uuid4()
    owner.record_latency_stage(
        LatencyStageDiagnostic(
            channel="self", utterance_id=utterance_id, stage="last_speech", timestamp=9.0
        )
    )
    configuration = replace(
        owner.config_snapshot(),
        value=replace(owner.config_snapshot().value, chatbox_include_source=False),
    )
    preview = _stream_latency_snapshot(utterance_id, final=False)
    try:
        await projection.project_self_turn(preview, configuration, source="Mic")
        assert sender.attempted == ["abcd"]
        assert sender.sent == []
        clock.advance(3.0)
        paginator.process_due()
        assert sender.sent == ["efgh"]
        assert pages == [(1, True, False)]
        assert logging.basic == []
        clock.advance(3.0)
        paginator.process_due()
        assert sender.attempted == ["abcd", "efgh", "ijkl"]
        assert sender.sent == ["efgh", "ijkl"]
        assert pages == [(1, True, False), (2, False, False)]
        assert not preview.source_closed and preview.status == "active"
        assert logging.basic == []
        assert owner.snapshot().timeline_keys == frozenset({("self", utterance_id)})
        dispositions = [
            decision.reason
            for decision in runtime.routing_decisions
            if decision.metadata.get("stage") == "self_stream_delivery"
        ]
        assert dispositions == ["output_send_failed"]
        clock.advance(1.0)
        await projection.project_self_turn(
            replace(preview, revision=2, source_closed=True, status="complete"),
            configuration,
            source="Mic",
        )
        assert sender.sent == ["efgh", "ijkl", "abcd"]
        assert pages[-1] == (0, True, True)
        assert logging.basic == [
            "[Basic][Latency] channel=self endpoint=chatbox_send last_speech_to_chatbox_send_ms=8000"
        ]
        clock.advance(3.0)
        paginator.process_due()
        clock.advance(3.0)
        paginator.process_due()
        assert sender.attempted == ["abcd", "efgh", "ijkl", "abcd"]
        assert sender.sent == ["efgh", "ijkl", "abcd"]
        assert len(logging.basic) == 1
        assert owner.snapshot().timeline_keys == frozenset()
        dispositions = [
            decision.reason
            for decision in runtime.routing_decisions
            if decision.metadata.get("stage") == "self_stream_delivery"
        ]
        assert dispositions == ["output_send_failed", "first_page_sent"]
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("final_send_fails", [False, True])
async def test_exhausted_en_preview_preserves_latency_until_ja_final_delivery(final_send_fails):
    attempted = []

    class Sender(VrchatOscUdpSender):
        def send_chatbox(self, text):
            attempted.append(text)
            if text == "alp" and attempted.count(text) <= 2:
                raise OSError("controlled middle-page failure")
            super().send_chatbox(text)

    provider, clock, logging = Provider(), FakeClock(_now=10.0), RuntimeLogging()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx:
        rx.bind(("127.0.0.1", 0))
        rx.settimeout(0.1)
        with closing(Sender(port=rx.getsockname()[1])) as tx:
            pages = ChatboxPaginator(sender=tx, clock=clock, max_chars=3)
            harness = compose_translation_test_harness(
                clock=clock,
                llm=provider,
                osc=pages,
                runtime_logging=logging,
                low_latency_mode=True,
                low_latency_finalize_wait_ms=0,
                low_latency_awaiting_vad_timeout_s=0,
                chatbox_include_source=False,
                self_target_languages=("en", "ja"),
            )
            owner = harness.translation_diagnostics
            pages.stage_recorder = owner.record_chatbox_stage
            try:
                source_id = await begin(harness, "alpha")
                parent_id = harness.self_owner.merge_buffer.merge_id
                provider.release("alpha", "en")
                await until(lambda: attempted == ["en:"])
                for _ in range(2):
                    clock.advance(3)
                    pages.process_due()
                assert attempted == ["en:", "alp", "ha"]
                await harness.self_owner.handle_vad_event(
                    SpeechEnd(source_id, trailing_silence_ms=400)
                )
                assert attempted == ["en:", "alp", "ha", "alp"]
                assert ("self", parent_id) in owner.snapshot().timeline_keys
                assert not any("[Latency]" in message for message in logging.basic)
                assert [
                    (decision.reason, decision.diagnostics.code)
                    for decision in harness.output_runtime.routing_decisions
                    if decision.publication_id == str(parent_id) and decision.diagnostics
                ] == [
                    ("page_send_failed", "osc_local_send_failed"),
                    ("output_send_failed", "osc_local_send_failed"),
                ]

                clock.advance(3)
                if final_send_fails:
                    tx.close()
                provider.release("alpha", "ja")
                await asyncio.wait_for(harness.translation_turns.wait_for_idle(), 2)
                final_pages = ["en:", "alp", "ha\n", "ja:", "alp", "ha"]
                for _ in final_pages[1:]:
                    clock.advance(3)
                    pages.process_due()
                assert attempted == ["en:", "alp", "ha", "alp", *final_pages]
                packets = []
                while True:
                    try:
                        packet = OscMessage(rx.recv(65535))
                    except TimeoutError:
                        break
                    if packet.address == "/chatbox/input":
                        packets.append(packet.params[0])
                assert packets == ["en:", "ha"] + ([] if final_send_fails else final_pages)
                assert [
                    decision.reason
                    for decision in harness.output_runtime.routing_decisions
                    if decision.publication_id == str(parent_id)
                    and decision.metadata.get("stage") == "self_stream_delivery"
                    and decision.metadata["self_turn_final"]
                ] == ["output_send_failed" if final_send_fails else "first_page_sent"]
                assert [message for message in logging.basic if "[Latency]" in message] == (
                    []
                    if final_send_fails
                    else [
                        "[Basic][Latency] channel=self endpoint=chatbox_send "
                        "last_speech_to_chatbox_send_ms=3400"
                    ]
                )
                assert owner.snapshot().timeline_keys == frozenset()
            finally:
                await harness.stop()


@pytest.mark.asyncio
async def test_queued_preview_promoted_before_send_keeps_genuine_final_send_endpoint():
    clock = FakeClock(_now=10.0)
    logging = RuntimeLogging()
    sender = FakeSender()
    owner, paginator, runtime, projection = _stream_latency_projection(clock, logging, sender)
    paginator.enqueue(OSCMessage(uuid4(), "xxxxxxxx", created_at=clock.now()))
    utterance_id = uuid4()
    owner.record_latency_stage(
        LatencyStageDiagnostic("self", utterance_id, "last_speech", timestamp=9.0)
    )
    configuration = replace(
        owner.config_snapshot(),
        value=replace(owner.config_snapshot().value, chatbox_include_source=False),
    )
    preview = _stream_latency_snapshot(utterance_id, final=False)
    try:
        await projection.project_self_turn(preview, configuration, source="Mic")
        clock.advance(1.0)
        await projection.project_self_turn(
            replace(preview, revision=2, source_closed=True, status="complete"),
            configuration,
            source="Mic",
        )
        assert sender.sent == ["xxxx"]
        assert logging.basic == []
        clock.advance(2.0)
        paginator.process_due()
        assert sender.sent == ["xxxx", "xxxx", "abcd"]
        assert len(logging.basic) == 1
        fields = dict(part.split("=", 1) for part in logging.basic[0].split()[1:])
        assert fields["endpoint"] == "chatbox_send"
        assert fields["last_speech_to_chatbox_send_ms"] == "4000"
        assert owner.snapshot().timeline_keys == frozenset()
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,source_closed",
    [("failed", True), ("cancelled", True), ("expired", True), ("complete", False)],
)
async def test_nonfinal_or_unsuccessful_snapshot_never_summarizes_sent_preview(
    status, source_closed
):
    clock = FakeClock(_now=10.0)
    logging = RuntimeLogging()
    sender = FakeSender()
    owner, paginator, runtime, projection = _stream_latency_projection(clock, logging, sender)
    utterance_id = uuid4()
    owner.record_latency_stage(
        LatencyStageDiagnostic("self", utterance_id, "last_speech", timestamp=9.0)
    )
    configuration = replace(
        owner.config_snapshot(),
        value=replace(owner.config_snapshot().value, chatbox_include_source=False),
    )
    preview = _stream_latency_snapshot(utterance_id, final=False)
    try:
        await projection.project_self_turn(preview, configuration, source="Mic")
        clock.advance(1.0)
        await projection.project_self_turn(
            replace(preview, revision=2, source_closed=source_closed, status=status),
            configuration,
            source="Mic",
        )
        clock.advance(3.0)
        paginator.process_due()
        assert logging.basic == []
        assert owner.snapshot().timeline_keys == frozenset()
    finally:
        await runtime.close()


def test_promoted_final_retains_pending_source_until_actual_speech_anchor_arrives() -> None:
    logging = RuntimeLogging()
    owner = make_owner(runtime_logging=logging)
    source_id, output_id = uuid4(), uuid4()
    owner.record_latency_stage(
        LatencyStageDiagnostic("self", source_id, "stt_final", timestamp=10.0)
    )
    owner.inherit_latency(LatencyInheritanceDiagnostic("self", output_id, (source_id,)))
    owner.retain_latency_until_output("self", output_id)
    owner.clear_latency_timeline("self", source_id)
    owner.clear_latency_timeline("self", output_id)
    owner.record_output_latency_stage(
        LatencyStageDiagnostic("self", output_id, "self_chatbox_preview_send", timestamp=10.0)
    )
    owner.record_output_latency_stage(
        LatencyStageDiagnostic("self", output_id, "self_chatbox_final_accepted", timestamp=12.0)
    )
    assert logging.basic == []
    owner.record_latency_stage(
        LatencyStageDiagnostic("self", source_id, "last_speech", timestamp=9.0, publish_now=False)
    )
    owner.record_latency_stage(
        LatencyStageDiagnostic("self", source_id, "speech_end", timestamp=9.5)
    )
    assert len(logging.basic) == 1
    fields = dict(part.split("=", 1) for part in logging.basic[0].split()[1:])
    assert fields["endpoint"] == "chatbox_final_accepted"
    assert fields["last_speech_to_chatbox_final_accepted_ms"] == "3000"
    assert owner.snapshot().timeline_keys == frozenset()
    assert not owner.record_output_latency_stage(
        LatencyStageDiagnostic("self", output_id, "self_chatbox_send", timestamp=13.0)
    )
    assert len(logging.basic) == 1
