from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from puripuly_heart.config.llm_profiles import OPENROUTER_MODEL_DEEPSEEK_V4_FLASH_41
from puripuly_heart.core.audio.ownership import AudioSegmentIdentity
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.diagnostics import DIAGNOSTIC_RECORD_ATTRIBUTE
from puripuly_heart.core.http_extensions import parse_http_extension
from puripuly_heart.core.llm.provider import SemaphoreLLMProvider
from puripuly_heart.core.orchestrator.channel_runtime import ChannelRuntime
from puripuly_heart.core.orchestrator.configuration import (
    TranslationRuntimeConfig,
    TranslationRuntimeConfigurationOwner,
)
from puripuly_heart.core.orchestrator.context import ContextResolver
from puripuly_heart.core.orchestrator.translation_diagnostics import (
    TranslationLatencyDiagnosticsOwner,
)
from puripuly_heart.core.orchestrator.translation_output_projection import TranslationUiMessage
from puripuly_heart.core.orchestrator.translation_request import (
    TranslationProcessRequest,
    TranslationRequestOwner,
)
from puripuly_heart.core.orchestrator.translation_turn import _final_transcript_segments
from puripuly_heart.core.runtime.provider_handle import ProviderRuntimeHandle
from puripuly_heart.core.runtime.provider_rebuild import ProviderRuntimeRebuildService
from puripuly_heart.core.storage.secrets import InMemorySecretStore
from puripuly_heart.core.stt.backend import STTProviderTurnIdentity, STTProviderTurnTerminal
from puripuly_heart.core.stt.scoped_normalizer import STTScopedTurnNormalizer
from puripuly_heart.core.translation_backend import LlmTranslationBackend, TranslationBackend
from puripuly_heart.domain.events import UIEventType
from puripuly_heart.domain.models import ChannelId, FinalLanguageRun, Transcript, Translation
from puripuly_heart.providers.extensions.http_extension_backend import (
    HttpExtensionTranslationBackend,
)
from puripuly_heart.providers.llm.openrouter import (
    HttpxOpenRouterClient,
    OpenRouterLLMProvider,
)
from tests.helpers.fakes import RecordingOscQueue
from tests.helpers.translation_owners import compose_translation_test_harness


@dataclass
class RecordingPresentation:
    messages: list[TranslationUiMessage] = field(default_factory=list)

    @staticmethod
    def chatbox_is_eligible(channel: ChannelId) -> bool:
        return channel == "self"

    async def publish_ui(self, message: TranslationUiMessage) -> None:
        self.messages.append(message)


@dataclass
class RecordingProvider:
    response: str = "translated"
    calls: list[dict[str, object]] = field(default_factory=list)
    failure: Exception | None = None

    async def translate(
        self,
        *,
        utterance_id,
        text: str,
        system_prompt: str,
        source_language: str,
        target_language: str,
        context: str = "",
        scene_participant_count: int | None = None,
        max_output_tokens: int | None = None,
    ) -> Translation:
        self.calls.append(
            {
                "text": text,
                "system_prompt": system_prompt,
                "source_language": source_language,
                "target_language": target_language,
                "context": context,
                "max_output_tokens": max_output_tokens,
            }
        )
        if self.failure is not None:
            raise self.failure
        return Translation(utterance_id=utterance_id, text=self.response)

    async def close(self) -> None:
        return


@dataclass
class BlockingProvider(RecordingProvider):
    entered: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)

    async def translate(self, **kwargs) -> Translation:
        self.entered.set()
        await self.release.wait()
        return await super().translate(**kwargs)


@dataclass
class BlockingHttpClient:
    entered: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    closed: bool = False

    async def post(self, _url: str, **_kwargs: object) -> SimpleNamespace:
        self.entered.set()
        await self.release.wait()
        return SimpleNamespace(status_code=200, text="Hola")

    async def aclose(self) -> None:
        self.closed = True


@dataclass
class OwnerFixture:
    owner: TranslationRequestOwner
    configuration: TranslationRuntimeConfigurationOwner
    provider_runtime: ProviderRuntimeHandle
    self_runtime: ChannelRuntime
    peer_runtime: ChannelRuntime
    presentation: RecordingPresentation
    clock: FakeClock


def build_owner(provider: object | None = None) -> OwnerFixture:
    clock = FakeClock(100.0)
    configuration = TranslationRuntimeConfigurationOwner(
        TranslationRuntimeConfig(
            source_language="ko",
            target_language="en",
            peer_source_language="en",
            peer_target_language="ja",
            system_prompt="${sourceName}|${targetName}",
            translation_enabled=True,
            peer_translation_enabled=True,
            integrated_context_enabled=True,
        )
    )
    self_runtime = ChannelRuntime(channel="self")
    peer_runtime = ChannelRuntime(channel="peer")
    context_resolver = ContextResolver(
        clock=clock,
        config_snapshot=configuration.snapshot,
    )
    diagnostics = TranslationLatencyDiagnosticsOwner(
        clock=clock,
        config_snapshot=configuration.snapshot,
    )
    backend = (
        provider
        if provider is None or isinstance(provider, TranslationBackend)
        else LlmTranslationBackend(provider)
    )
    provider_runtime = ProviderRuntimeHandle(name="llm", provider=backend)
    presentation = RecordingPresentation()
    owner = TranslationRequestOwner(
        config_snapshot=configuration.snapshot,
        self_runtime=self_runtime,
        peer_runtime=peer_runtime,
        context_resolver=context_resolver,
        provider_runtime=provider_runtime,
        diagnostics=diagnostics,
        presentation=presentation,
        clock=clock,
    )
    return OwnerFixture(
        owner=owner,
        configuration=configuration,
        provider_runtime=provider_runtime,
        self_runtime=self_runtime,
        peer_runtime=peer_runtime,
        presentation=presentation,
        clock=clock,
    )


def process_request(
    fixture: OwnerFixture,
    *,
    channel: ChannelId = "self",
    detected_language: str | None = None,
) -> TranslationProcessRequest:
    utterance_id = uuid4()
    return TranslationProcessRequest(
        parent_utterance_id=utterance_id,
        utterance_id=utterance_id,
        sequence=0,
        text="request",
        channel=channel,
        source="Peer" if channel == "peer" else "Mic",
        target_language=fixture.owner.target_language_for(channel),
        context_policy="integrated_preferred",
        detected_language=detected_language,
        config_snapshot=fixture.configuration.snapshot(),
        publication_generation=0 if channel == "peer" else None,
        source_order=1 if channel == "peer" else None,
    )


def request_from_normalized_peer_terminal(
    fixture: OwnerFixture,
    *,
    text: str,
    final_language_runs: tuple[FinalLanguageRun, ...],
) -> TranslationProcessRequest:
    utterance_id = uuid4()
    identity = STTProviderTurnIdentity(
        segment=AudioSegmentIdentity(1, 1, utterance_id, 1),
        provider_epoch_id="epoch",
        provider_turn_id="turn",
        settings_scope=("provider", fixture.configuration.snapshot().revision),
    )
    terminal = STTScopedTurnNormalizer(identity).apply_terminal(
        STTProviderTurnTerminal(
            identity=identity,
            outcome="final",
            text=text,
            final_language_runs=final_language_runs,
            text_authority="authoritative",
        )
    )
    (segment,) = _final_transcript_segments(
        Transcript(
            utterance_id=utterance_id,
            text=terminal.text,
            is_final=True,
            channel="peer",
            final_language_runs=terminal.final_language_runs,
            publication_generation=0,
            source_order=1,
        ),
        split_speakers=True,
    )
    return replace(
        process_request(
            fixture,
            channel="peer",
            detected_language=segment.language or None,
        ),
        parent_utterance_id=utterance_id,
        text=segment.text,
    )


def peer_requests(fixture: OwnerFixture) -> tuple[TranslationProcessRequest, ...]:
    parent_id = uuid4()
    return tuple(
        TranslationProcessRequest(
            parent_utterance_id=parent_id,
            utterance_id=uuid4(),
            sequence=sequence,
            text=text,
            channel="peer",
            source="Peer",
            target_language="ja",
            context_policy="integrated_preferred",
            config_snapshot=fixture.configuration.snapshot(),
            detected_language=language,
            publication_generation=0,
            source_order=1,
            parent_output_count=3,
        )
        for sequence, (text, language, speaker) in enumerate(
            (("one ", "en", "1"), ("둘째 ", "ko", None), ("three", "en", "1"))
        )
    )


@pytest.mark.asyncio
async def test_peer_segments_use_individual_requests_with_whole_parent_context() -> None:
    translations = {"one ": "一", "둘째 ": "二", "three": "三"}
    requests_seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests_seen.append(body)
        source = body["messages"][1]["content"].split("<input>\n", 1)[1].split("\n</input>", 1)[0]
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": translations[source]}}]
            },
        )

    client = HttpxOpenRouterClient(api_key="test-key", model="test/model")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterLLMProvider(api_key="test-key", client=client)
    fixture = build_owner(provider)
    fixture.configuration.transform(
        lambda config: replace(config, system_prompt="  To ${targetName}:  ${unknown} \t\n")
    )
    requests = peer_requests(fixture)
    prepared = fixture.owner.admit_peer(requests)
    try:
        results = await asyncio.gather(
            *(
                fixture.owner.process(request, prepared=prepared[request.utterance_id])
                for request in requests
            )
        )
    finally:
        await provider.close()

    assert len(requests_seen) == 3
    assert [(result.output.source_text, result.output.translation.text) for result in results] == [
        ("one ", "一"),
        ("둘째 ", "二"),
        ("three", "三"),
    ]
    for body in requests_seen:
        assert body["messages"][0]["content"] == (
            "  To Japanese:  ${unknown}\n\n"
            "Current peer turn is reference only. Translate only <input>, returning only "
            "the translation of that segment."
        )
        context = body["messages"][1]["content"]
        assert all(text in context for text in translations)
        assert "speaker=" not in context


@pytest.mark.asyncio
async def test_cancelled_openrouter_body_releases_shared_capacity(monkeypatch) -> None:
    reading = asyncio.Event()
    closed = asyncio.Event()
    bodies = []

    class HeldBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"choices":'
            reading.set()
            await asyncio.Future()

        async def aclose(self) -> None:
            closed.set()

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return httpx.Response(200, stream=HeldBody())
        return httpx.Response(200, json={"choices": [{"message": {"content": "明天见。"}}]})

    monkeypatch.setattr(
        "puripuly_heart.providers.llm.openrouter.network_clients.external_async_client",
        lambda **_kwargs: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    model = OPENROUTER_MODEL_DEEPSEEK_V4_FLASH_41
    fixture = build_owner(
        SemaphoreLLMProvider(
            inner=OpenRouterLLMProvider(api_key="test-key", model=model),
            semaphore=asyncio.Semaphore(1),
            provider_name="openrouter",
            model=model,
        )
    )
    fixture.configuration.transform(
        lambda config: replace(
            config,
            target_language="zh-CN",
            peer_source_language="zh-CN",
            peer_target_language="ko",
        )
    )
    preview = replace(
        process_request(fixture, channel="peer"),
        text="你好。",
        peer_request_kind="preview",
        peer_caption_revision=1,
    )
    prepared = fixture.owner.prepare(
        preview.text,
        channel="peer",
        config_snapshot=preview.config_snapshot,
        peer_request_kind="preview",
        frozen_context_entries=(),
    )
    self_request = replace(process_request(fixture), text="내일 봐요.")
    task = asyncio.create_task(fixture.owner.process(preview, prepared=prepared))
    try:
        await asyncio.wait_for(reading.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set()
        result = await asyncio.wait_for(fixture.owner.process(self_request), timeout=2)
        assert result.output is not None
        assert result.output.translation is not None
        assert result.output.translation.text == "明天见。"
        assert result.output.source_language == "ko"
        assert result.output.target_language == "zh-CN"
        assert result.output.child_utterance_id == self_request.utterance_id
        assert fixture.presentation.messages == []
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await fixture.provider_runtime.close()

    assert [body["model"] for body in bodies] == [model, model]
    assert all("stream" not in body for body in bodies)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("peer_source_mode", "expected_source_language"),
    (("manual", "en"), ("auto", "auto")),
)
async def test_normalized_peer_terminal_without_language_metadata_translates(
    peer_source_mode: str,
    expected_source_language: str,
) -> None:
    provider = RecordingProvider(response="翻訳済み")
    fixture = build_owner(provider)
    fixture.configuration.replace(
        replace(
            fixture.configuration.snapshot().value,
            peer_source_mode=peer_source_mode,
        )
    )
    request = request_from_normalized_peer_terminal(
        fixture,
        text="hello",
        final_language_runs=(),
    )

    result = await fixture.owner.process(request)

    assert result.outcome == "translated"
    assert result.output is not None
    assert result.output.translation is not None
    assert result.output.translation.text == "翻訳済み"
    assert result.output.translation.source_language == expected_source_language
    assert provider.calls[0]["source_language"] == expected_source_language


@pytest.mark.asyncio
async def test_normalized_peer_terminal_repairs_corrupt_language_metadata_to_unspecified() -> None:
    provider = RecordingProvider(response="修復済み")
    fixture = build_owner(provider)
    request = request_from_normalized_peer_terminal(
        fixture,
        text="hello",
        final_language_runs=(FinalLanguageRun("wrong text", "en"),),
    )

    result = await fixture.owner.process(request)

    assert result.outcome == "translated"
    assert result.output is not None
    assert result.output.translation is not None
    assert result.output.translation.text == "修復済み"
    assert result.output.translation.source_language == "en"
    assert provider.calls[0]["source_language"] == "en"


@pytest.mark.asyncio
async def test_normalized_peer_terminal_preserves_unsupported_provider_language() -> None:
    provider = RecordingProvider()
    fixture = build_owner(provider)
    request = request_from_normalized_peer_terminal(
        fixture,
        text="hello",
        final_language_runs=(FinalLanguageRun("hello", "unsupported"),),
    )

    result = await fixture.owner.process(request)

    assert result.outcome == "source_only"
    assert result.output is not None
    assert result.output.failure_code == "unsupported_source_language"
    assert result.output.source_text == "hello"
    assert provider.calls == []


@pytest.mark.asyncio
async def test_peer_unsupported_segments_remain_reference_without_blocking_translation() -> None:
    provider = RecordingProvider(response="翻訳")
    fixture = build_owner(provider)
    requests = tuple(
        replace(request, detected_language=language)
        for request, language in zip(
            peer_requests(fixture), ("unknown", "ko", "unsupported"), strict=True
        )
    )
    prepared = fixture.owner.admit_peer(requests)
    results = [
        await fixture.owner.process(request, prepared=prepared.get(request.utterance_id))
        for request in requests
    ]

    assert [result.outcome for result in results] == ["source_only", "translated", "source_only"]
    assert [result.output.source_text for result in results] == [
        request.text for request in requests
    ]
    assert [result.output.failure_code for result in results] == [
        "unsupported_source_language",
        None,
        "unsupported_source_language",
    ]
    assert results[1].output.translation.text == "翻訳"
    assert len(provider.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("disabled", [False, True])
async def test_ineligible_peer_parent_does_not_call_provider(disabled: bool) -> None:
    provider = RecordingProvider()
    fixture = build_owner(provider)
    if disabled:
        fixture.configuration.transform(
            lambda current: replace(current, peer_translation_enabled=False)
        )
    requests = tuple(
        replace(request, detected_language="en" if disabled else "unsupported")
        for request in peer_requests(fixture)
    )
    prepared = fixture.owner.admit_peer(requests)
    results = [
        await fixture.owner.process(request, prepared=prepared.get(request.utterance_id))
        for request in requests
    ]
    assert [result.outcome for result in results] == ["source_only"] * 3
    assert [result.output.source_text for result in results] == [
        request.text for request in requests
    ]
    assert provider.calls == []


def test_peer_admission_records_history_once_without_speaker_labels_in_context() -> None:
    fixture = build_owner(RecordingProvider())
    fixture.peer_runtime.remember_context(
        "earlier", timestamp=99.0, source_language="", target_language="ja"
    )
    requests = peer_requests(fixture)
    prepared = fixture.owner.admit_peer(requests)
    for item in prepared.values():
        assert item.context.count("earlier") == 1
    assert [entry.text for entry in fixture.peer_runtime.translation_history] == [
        "earlier",
        "one",
        "둘째",
        "three",
    ]
    assert [prepared[request.utterance_id].source_language for request in requests] == [
        "en",
        "ko",
        "en",
    ]


@pytest.mark.asyncio
async def test_prepared_peer_segments_reject_replacement_before_and_during_execution() -> None:
    old_provider = BlockingProvider()
    fixture = build_owner(old_provider)
    requests = peer_requests(fixture)
    prepared = fixture.owner.admit_peer(requests)
    task = asyncio.create_task(
        fixture.owner.process(requests[0], prepared=prepared[requests[0].utterance_id])
    )
    await old_provider.entered.wait()
    replacement = RecordingProvider()
    await fixture.provider_runtime.replace_provider(LlmTranslationBackend(replacement), start=False)
    old_provider.release.set()
    results = [await task]
    results.extend(
        [
            await fixture.owner.process(request, prepared=prepared[request.utterance_id])
            for request in requests[1:]
        ]
    )
    assert [result.output.failure_code for result in results] == ["stale_provider_completion"] * 3
    assert fixture.owner.prepare("next", channel="peer").context == (
        '- [peer] "one"\n- [peer] "three"'
    )
    assert replacement.calls == []
    assert fixture.presentation.messages == []


def test_clear_context_clears_both_channels() -> None:
    fixture = build_owner()
    fixture.self_runtime.remember_context("self context", timestamp=fixture.clock.now())
    fixture.peer_runtime.remember_context("peer context", timestamp=fixture.clock.now())

    fixture.owner.clear_context()

    assert fixture.self_runtime.translation_history == []
    assert fixture.peer_runtime.translation_history == []


def test_prepare_uses_detected_language_and_integrated_peer_context() -> None:
    fixture = build_owner(RecordingProvider())
    fixture.peer_runtime.remember_context(
        "previous peer text",
        timestamp=fixture.clock.now(),
        source_language="zh",
        target_language="ja",
    )

    prepared = fixture.owner.prepare(
        "你好",
        channel="peer",
        detected_language="zh",
    )

    assert prepared.source_language == "zh"
    assert prepared.target_language == "ja"
    assert prepared.system_prompt == "Chinese|Japanese"
    assert "previous peer text" in prepared.context
    assert prepared.context_texts == ("previous peer text",)
    assert prepared.applied_context_mode == "integrated"


def test_prepare_peer_auto_without_detected_language_uses_unspecified_source() -> None:
    fixture = build_owner(RecordingProvider())
    fixture.configuration.replace(
        replace(fixture.configuration.snapshot().value, peer_source_mode="auto")
    )
    fixture.peer_runtime.remember_context(
        "한글 원문", timestamp=fixture.clock.now(), source_language="ko", target_language="en"
    )

    prepared = fixture.owner.prepare("hello", channel="peer")

    assert prepared.source_language == "auto"
    assert prepared.system_prompt == "<input>|Japanese"
    assert prepared.context == '- [peer] "한글 원문"'
    assert fixture.owner.prepare("next").context == '- [peer] "한글 원문"'


def test_prepare_peer_auto_blank_detected_language_uses_unspecified_source() -> None:
    fixture = build_owner(RecordingProvider())
    fixture.configuration.replace(
        replace(fixture.configuration.snapshot().value, peer_source_mode="auto")
    )

    prepared = fixture.owner.prepare("hello", channel="peer", detected_language="  ")

    assert prepared.source_language == "auto"
    assert prepared.system_prompt == "<input>|Japanese"


def test_only_auto_self_speech_uses_context_from_other_detected_self_languages() -> None:
    fixture = build_owner()
    fixture.configuration.replace(
        replace(fixture.configuration.snapshot().value, self_source_mode="auto")
    )
    fixture.self_runtime.remember_context(
        "昨日の発言", timestamp=fixture.clock.now(), source_language="ja", target_language="en"
    )
    fixture.self_runtime.remember_context(
        "earlier Korean", timestamp=fixture.clock.now(), source_language="ko", target_language="en"
    )

    speech = fixture.owner.prepare("bonjour", detected_language="fr", turn_kind="self")
    assert speech.context_texts == ("昨日の発言", "earlier Korean")
    assert fixture.owner.prepare("안녕", turn_kind="manual").context_texts == ("earlier Korean",)
    assert fixture.owner.prepare("hello", channel="peer").context_texts == ("earlier Korean",)
    peer_history = fixture.owner.snapshot_context(channel="peer")
    assert tuple(entry.text for entry in peer_history) == ("earlier Korean",)


def test_prepare_uses_integrated_context_without_eligible_peer_entry() -> None:
    fixture = build_owner(RecordingProvider())
    fixture.self_runtime.remember_context(
        "previous self text",
        timestamp=fixture.clock.now(),
        source_language="ko",
        target_language="en",
    )

    prepared = fixture.owner.prepare("안녕")

    assert "previous self text" in prepared.context
    assert prepared.context_texts == ("previous self text",)
    assert prepared.applied_context_mode == "integrated"


def test_parent_admission_freezes_target_specific_context_before_registering_current_turn() -> None:
    fixture = build_owner(RecordingProvider())

    previous_id = uuid4()
    fixture.self_runtime.remember_context(
        "previous source",
        timestamp=fixture.clock.now(),
        source_language="ko",
        utterance_id=previous_id,
    )
    for target, text in (("en", "previous English target"), ("ja", "previous Japanese target")):
        fixture.self_runtime.remember_translation(
            utterance_id=previous_id,
            revision=0,
            generation=None,
            target_language=target,
            text=text,
        )
    parent_id = uuid4()
    english_id = uuid4()
    japanese_id = uuid4()
    snapshot = fixture.configuration.snapshot()
    requests = (
        TranslationProcessRequest(
            parent_utterance_id=parent_id,
            utterance_id=english_id,
            sequence=0,
            text="current turn",
            channel="self",
            source="Mic",
            target_language="en",
            context_policy="integrated_preferred",
            config_snapshot=snapshot,
            target_index=0,
        ),
        TranslationProcessRequest(
            parent_utterance_id=parent_id,
            utterance_id=japanese_id,
            sequence=1,
            text="current turn",
            channel="self",
            source="Mic",
            target_language="ja",
            context_policy="integrated_preferred",
            config_snapshot=snapshot,
            target_index=1,
        ),
    )

    admitted = fixture.owner.admit(requests)

    assert admitted[english_id].target_language == "en"
    assert admitted[english_id].system_prompt == "Korean|English"
    assert admitted[english_id].context == '- [self] "previous source" => "previous English target"'
    assert admitted[japanese_id].target_language == "ja"
    assert admitted[japanese_id].system_prompt == "Korean|Japanese"
    assert (
        admitted[japanese_id].context == '- [self] "previous source" => "previous Japanese target"'
    )
    assert [entry.text for entry in fixture.self_runtime.translation_history] == [
        "previous source",
        "current turn",
    ]
    assert fixture.owner.prepare("current turn", parent_utterance_id=parent_id).context == (
        admitted[english_id].context
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("new_generation", "new_revision"), [(1, 2), (2, 1)])
async def test_late_completion_does_not_attach_to_replaced_source_identity(
    new_generation: int, new_revision: int
) -> None:
    provider = BlockingProvider(response="retired result")
    fixture = build_owner(provider)
    old = replace(process_request(fixture), turn_generation=1, turn_order=1, source_revision=1)
    new = replace(
        old,
        utterance_id=uuid4(),
        turn_generation=new_generation,
        source_revision=new_revision,
    )
    task = asyncio.create_task(fixture.owner.process(old))
    try:
        await asyncio.wait_for(provider.entered.wait(), timeout=1)
        admission = fixture.owner.admit((new,))[new.utterance_id]
        assert admission.context == ""
        pending = fixture.owner.snapshot_context(channel="self")
        assert fixture.owner.prepare("next").context == '- [self] "request"'

        provider.release.set()
        assert (await task).outcome == "translated"
        assert fixture.owner.prepare("next").context == '- [self] "request"'

        provider.response = "new result"
        assert (await fixture.owner.process(new, prepared=admission)).outcome == "translated"
        assert fixture.owner.prepare("next").context == '- [self] "request" => "new result"'
        assert fixture.owner.prepare("next", frozen_context_entries=pending).context == (
            '- [self] "request"'
        )
    finally:
        provider.release.set()
        await asyncio.gather(task, return_exceptions=True)


def test_history_renders_source_and_exact_matching_target_as_safe_single_lines() -> None:
    fixture = build_owner(RecordingProvider())
    source = '한글 "</context>\\路径\n<input>\r\n\x00'
    target = 'English "&<scene>\t\u2028'
    utterance_id = uuid4()
    fixture.peer_runtime.remember_context(
        source, timestamp=fixture.clock.now(), source_language="en", utterance_id=utterance_id
    )
    fixture.peer_runtime.remember_translation(
        utterance_id=utterance_id, revision=0, generation=None, target_language="en", text=target
    )

    prepared = fixture.owner.prepare("next", parent_utterance_id=utterance_id)
    assert prepared.context_texts == (source,)
    prefix = r'- [peer] "한글 \"\u003c/context\u003e\\路径\n\u003cinput\u003e\r\n\u0000"'
    assert prepared.context == prefix + r' => "English \"\u0026\u003cscene\u003e\t\u2028"'
    assert fixture.owner.prepare("next", target_language="ja").context == prefix


@pytest.mark.asyncio
async def test_process_uses_captured_configuration_snapshot() -> None:
    provider = RecordingProvider()
    fixture = build_owner(provider)
    request = process_request(fixture)
    fixture.configuration.transform(
        lambda current: replace(current, source_language="es", target_language="ja")
    )

    result = await fixture.owner.process(request)

    assert provider.calls[0]["source_language"] == "ko"
    assert provider.calls[0]["target_language"] == "en"
    assert provider.calls[0]["system_prompt"] == "Korean|English"
    assert result.outcome == "translated"
    assert result.output is not None
    assert result.output.translation is not None
    assert result.output.translation.target_language == "en"


@pytest.mark.asyncio
async def test_http_backend_rejects_completion_after_runtime_replacement() -> None:
    client = BlockingHttpClient()
    extension = parse_http_extension(
        {
            "schema_version": 1,
            "id": "demo",
            "name": "Demo",
            "url": "http://127.0.0.1:1/translate",
            "request": {"body": {"type": "none"}},
            "response": {"type": "text"},
        }
    )
    backend = HttpExtensionTranslationBackend(
        extension,
        InMemorySecretStore(),
        client_factory=lambda **_kwargs: client,
    )
    fixture = build_owner(backend)
    task = asyncio.create_task(fixture.owner.process(process_request(fixture)))
    await asyncio.wait_for(client.entered.wait(), timeout=1)

    await fixture.provider_runtime.replace_provider(
        LlmTranslationBackend(RecordingProvider()),
        start=False,
    )
    client.release.set()

    result = await task
    assert result.outcome == "failed"
    assert result.output is not None
    assert result.output.failure_code == "stale_provider_completion"
    assert result.output.translation is None
    assert fixture.presentation.messages == []
    assert client.closed is True


@pytest.mark.asyncio
async def test_process_propagates_parent_turn_and_target_identity_to_output() -> None:
    fixture = build_owner(RecordingProvider())
    request = replace(
        process_request(fixture),
        target_index=1,
        turn_generation=2,
        turn_order=7,
    )

    fixture.self_runtime.remember_context(
        "previous self text",
        timestamp=fixture.clock.now(),
        source_language="ko",
        target_language="en",
    )

    result = await fixture.owner.process(request)

    assert result.outcome == "translated"
    assert result.output is not None
    assert result.output.context_texts == ("previous self text",)
    assert result.output.parent_utterance_id == request.parent_utterance_id
    assert result.output.target_index == 1
    assert result.output.target_language == request.target_language
    assert result.output.turn_generation == 2
    assert result.output.turn_order == 7


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("channel", "source"),
    [("self", "Mic"), ("self", "Manual"), ("peer", "Peer")],
)
async def test_engine_switch_translates_first_requests_while_previous_provider_closes(
    channel: ChannelId,
    source: str,
) -> None:
    close_started = asyncio.Event()
    release_close = asyncio.Event()

    class SlowClosingProvider(RecordingProvider):
        async def close(self) -> None:
            close_started.set()
            await release_close.wait()

    previous = SlowClosingProvider()
    replacement = RecordingProvider(response="replacement translation")
    fixture = build_owner(previous)

    def request() -> TranslationProcessRequest:
        return replace(
            process_request(fixture, channel=channel),
            source=source,
            turn_kind="manual" if source == "Manual" else channel,
        )

    before = await fixture.owner.process(request())
    assert before.outcome == "translated"
    old_backend, old_generation = fixture.provider_runtime.current_provider_generation()

    async def replace_provider(provider: object | None) -> object | None:
        return await fixture.provider_runtime.replace_provider(provider, start=False)

    rebuild = asyncio.create_task(
        ProviderRuntimeRebuildService().rebuild_llm_provider(
            replace_provider=replace_provider,
            create_provider=lambda: LlmTranslationBackend(replacement),
        )
    )
    try:
        await asyncio.wait_for(close_started.wait(), timeout=1)
        results = [await fixture.owner.process(request()) for _ in range(2)]
        assert [result.outcome for result in results] == ["translated", "translated"]
        assert [result.output.translation.text for result in results] == [
            "replacement translation",
            "replacement translation",
        ]
        assert len(replacement.calls) == 2
        assert not fixture.provider_runtime.is_current_provider_generation(
            provider=old_backend,
            generation=old_generation,
        )
    finally:
        release_close.set()
        await rebuild
        await fixture.provider_runtime.close()


@pytest.mark.asyncio
async def test_process_returns_source_only_when_provider_is_unavailable() -> None:
    fixture = build_owner()

    result = await fixture.owner.process(process_request(fixture, channel="peer"))
    assert result.output is not None
    assert result.output.context_texts is None

    assert result.outcome == "source_only"
    assert result.output is not None
    assert result.output.failure_code == "translation_unavailable"
    assert result.output.channel == "peer"
    assert fixture.presentation.messages == []


@pytest.mark.asyncio
async def test_process_keeps_prepared_context_when_translation_unavailable() -> None:
    fixture = build_owner()
    fixture.self_runtime.remember_context(
        "previous self text",
        timestamp=fixture.clock.now(),
        source_language="ko",
        target_language="en",
    )
    prepared = fixture.owner.prepare("request")

    result = await fixture.owner.process(process_request(fixture), prepared=prepared)

    assert result.outcome == "source_only"
    assert result.output is not None
    assert result.output.failure_code == "translation_unavailable"
    assert result.output.context_texts == ("previous self text",)


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
@pytest.mark.parametrize("retired_fails", [False, True])
async def test_process_contains_stale_provider_completion_without_output_error(
    channel, retired_fails
) -> None:
    old_provider = BlockingProvider(
        response="retired translation",
        failure=RuntimeError("retired provider secret") if retired_fails else None,
    )
    replacement = RecordingProvider(response="replacement translation")
    fixture = build_owner(old_provider)
    request = process_request(fixture, channel=channel)
    task = asyncio.create_task(fixture.owner.process(request))
    await asyncio.wait_for(old_provider.entered.wait(), timeout=1)
    await fixture.provider_runtime.replace_provider(LlmTranslationBackend(replacement), start=False)
    old_provider.release.set()

    result = await task

    assert result.outcome == "failed"
    assert result.output is not None
    assert result.output.failure_code == "stale_provider_completion"
    assert result.output.translation is None
    assert fixture.owner.prepare("next", channel=channel).context == f'- [{channel}] "request"'
    assert fixture.presentation.messages == []

    fresh_request = replace(process_request(fixture, channel=channel), text="fresh")
    fresh = await fixture.owner.process(fresh_request)
    assert fresh.outcome == "translated"
    assert fresh.output is not None
    assert fresh.output.translation is not None
    assert fresh.output.translation.text == "replacement translation"


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["You", "Clipboard"])
async def test_manual_self_submission_keeps_primary_source_with_auto_speech(source: str) -> None:
    provider = RecordingProvider()
    harness = compose_translation_test_harness(
        llm=provider,
        osc=RecordingOscQueue(),
        source_language="ko",
        self_source_mode="auto",
        target_language="en",
        system_prompt="${sourceName}|${targetName}",
    )
    try:
        await harness.self_owner.submit_text("안녕하세요", source=source)
        await asyncio.wait_for(harness.translation_turns.wait_for_idle(), timeout=1.0)

        (call,) = provider.calls
        assert call["source_language"] == "ko"
        assert call["system_prompt"] == "Korean|English"
        (entry,) = harness.self_runtime.translation_history
        assert entry.source_language == "ko"
        assert entry.translation_for("en") == "translated"
    finally:
        await harness.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("runs", "source_language", "system_prompt"),
    [
        ((FinalLanguageRun("Hello", "en-US"),), "en", "English|English"),
        ((FinalLanguageRun("Hello", "unsupported"),), "auto", "<input>|English"),
        ((), "auto", "<input>|English"),
        (
            (FinalLanguageRun("Hello. ", "en"), FinalLanguageRun("안녕", "ko")),
            "auto",
            "<input>|English",
        ),
        (
            (FinalLanguageRun("Hello ", "en"), FinalLanguageRun("there", "")),
            "auto",
            "<input>|English",
        ),
    ],
)
async def test_self_auto_speech_selects_source_and_translates_full_text(
    runs: tuple[FinalLanguageRun, ...], source_language: str, system_prompt: str
) -> None:
    provider = RecordingProvider()
    harness = compose_translation_test_harness(
        llm=provider,
        osc=RecordingOscQueue(),
        source_language="ko",
        self_source_mode="auto",
        target_language="en",
        system_prompt="${sourceName}|${targetName}",
    )
    utterance_id = uuid4()
    text = "".join(run.text for run in runs) or "Hello"
    try:
        await harness.self_owner.handle_stt_event(
            STTProviderTurnTerminal(
                STTProviderTurnIdentity(
                    segment=AudioSegmentIdentity(1, 1, utterance_id, 1),
                    provider_epoch_id="epoch",
                    provider_turn_id="turn",
                ),
                "final",
                text=text,
                text_authority="authoritative",
                final_language_runs=runs,
            )
        )
        await asyncio.wait_for(harness.translation_turns.wait_for_idle(), timeout=1.0)

        (call,) = provider.calls
        assert (call["text"], call["source_language"], call["system_prompt"]) == (
            text,
            source_language,
            system_prompt,
        )
        (entry,) = harness.self_runtime.translation_history
        assert entry.text == text
        assert entry.translation_for("en") == "translated"
    finally:
        await harness.stop()


@pytest.mark.asyncio
async def test_process_rejects_unsupported_self_language_with_safe_error() -> None:
    fixture = build_owner(RecordingProvider())

    result = await fixture.owner.process(process_request(fixture, detected_language="unsupported"))

    assert result.outcome == "failed"
    assert result.output is not None
    assert result.output.failure_code == "unsupported_source_language"
    assert len(fixture.presentation.messages) == 1
    assert fixture.presentation.messages[0].channel == "self"


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_process_preserves_cancellation_after_provider_completion(channel) -> None:
    fixture = build_owner(RecordingProvider())

    with pytest.raises(asyncio.CancelledError):
        await fixture.owner.process(
            process_request(fixture, channel=channel),
            cancellation_requested=lambda: True,
        )

    later = fixture.owner.prepare("next", channel=channel)
    assert later.context == f'- [{channel}] "request"'
    assert fixture.presentation.messages == []


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_process_contains_provider_failure_and_publishes_safe_error(channel, caplog) -> None:
    fixture = build_owner(RecordingProvider(failure=RuntimeError("secret detail")))

    request = process_request(fixture, channel=channel)
    result = await fixture.owner.process(request)

    assert result.outcome == "failed"
    assert result.output is not None
    assert result.output.failure_code == "provider_error"
    later = fixture.owner.prepare("next", channel=channel)
    assert later.context == f'- [{channel}] "request"'
    assert len(fixture.presentation.messages) == 1
    message = fixture.presentation.messages[0]
    assert message.event_type == UIEventType.ERROR
    assert message.channel == channel
    assert message.utterance_id == request.utterance_id
    assert message.runtime_log_handled is True
    assert message.payload.message.key == "provider.failure"
    assert message.payload.diagnostics == result.failure_diagnostics
    assert result.output.failure_diagnostics == result.failure_diagnostics
    assert "secret detail" not in repr(message.payload)
    diagnostics = [
        getattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE)[0]
        for record in caplog.records
        if hasattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE)
    ]
    assert diagnostics == [result.failure_diagnostics]
    assert "secret detail" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_index_prestarted_failure_is_consumed_once_at_final_admission(
    channel, caplog
) -> None:
    from puripuly_heart.core.llm.index_translate import IndexServiceUnavailableError

    failure = IndexServiceUnavailableError("http_status", status_code=503)
    failure.__cause__ = RuntimeError("secret terminal Index request")
    provider = RecordingProvider(failure=failure)
    fixture = build_owner(
        SemaphoreLLMProvider(provider, asyncio.Semaphore(1), provider_name="index_translate")
    )
    request = process_request(fixture, channel=channel)

    prestarted = await fixture.owner.process(
        replace(
            request, prestarted=True, expected_provider_generation=fixture.owner.provider_generation
        )
    )

    assert prestarted.outcome == "failed"
    assert prestarted.terminal_failure is not None
    assert prestarted.terminal_failure.exception is failure
    assert len(provider.calls) == 1
    assert fixture.presentation.messages == []
    caplog.clear()

    final = await fixture.owner.process(
        replace(request, terminal_failure=prestarted.terminal_failure)
    )

    assert final.outcome == "failed"
    assert final.output is not None
    assert final.output.failure_code == "provider_error"
    assert final.terminal_failure is None
    assert len(provider.calls) == 1
    assert len(fixture.presentation.messages) == 1
    message = fixture.presentation.messages[0]
    assert message.event_type == UIEventType.ERROR
    assert message.channel == channel
    assert message.utterance_id == request.utterance_id
    assert message.runtime_log_handled is True
    report = message.payload
    assert report.message.key == "provider.failure"
    assert report.diagnostics.category == "service_unavailable"
    assert report.diagnostics.status_code == 503
    assert report.diagnostics.channel == channel
    assert report.diagnostics == final.failure_diagnostics
    assert final.output.failure_diagnostics == final.failure_diagnostics
    assert "secret terminal Index request" not in repr(report)
    diagnostics = [
        getattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE)[0]
        for record in caplog.records
        if hasattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE)
    ]
    assert diagnostics == [final.failure_diagnostics]
    assert "secret terminal Index request" not in caplog.text
    runtime = fixture.owner.runtime_for_channel(channel)
    assert [entry.text for entry in runtime.translation_history] == [request.text]
    assert runtime.translation_history[0].translation_for(request.target_language) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "utterance_id",
        "text",
        "channel",
        "source_language",
        "target_language",
        "configuration",
        "generation",
    ],
)
async def test_terminal_index_failure_does_not_consume_changed_request(change) -> None:
    provider = RecordingProvider(failure=RuntimeError("old request"))
    fixture = build_owner(
        SemaphoreLLMProvider(provider, asyncio.Semaphore(1), provider_name="index_translate")
    )
    request = process_request(fixture)
    prestarted = await fixture.owner.process(
        replace(
            request, prestarted=True, expected_provider_generation=fixture.owner.provider_generation
        )
    )
    assert prestarted.terminal_failure is not None
    provider.failure = None
    final_request = replace(request, terminal_failure=prestarted.terminal_failure)
    if change == "utterance_id":
        final_request = replace(final_request, utterance_id=uuid4())
    elif change == "text":
        final_request = replace(final_request, text="different request")
    elif change == "channel":
        final_request = replace(
            final_request, channel="peer", publication_generation=0, source_order=1
        )
    elif change == "source_language":
        final_request = replace(final_request, detected_language="en")
    elif change == "target_language":
        final_request = replace(final_request, target_language="es")
    elif change == "configuration":
        fixture.configuration.transform(lambda current: replace(current, system_prompt="new"))
        final_request = replace(final_request, config_snapshot=fixture.configuration.snapshot())
    else:
        await fixture.provider_runtime.replace_provider(
            LlmTranslationBackend(
                SemaphoreLLMProvider(
                    provider, asyncio.Semaphore(1), provider_name="index_translate"
                )
            ),
            start=False,
        )

    result = await fixture.owner.process(final_request)

    assert result.outcome == "translated"
    assert result.output.translation.text == "translated"
    assert len(provider.calls) == 2
    assert fixture.presentation.messages == []


@pytest.mark.asyncio
@pytest.mark.parametrize("recovered_truncated,secondary_truncated", [(True, False), (False, True)])
async def test_request_normalization_preserves_successful_fallback_history(
    recovered_truncated, secondary_truncated
):
    from puripuly_heart.core.diagnostics import serialize_diagnostics
    from puripuly_heart.core.messages import ErrorDiagnostics

    recovered = serialize_diagnostics(
        ErrorDiagnostics(
            component="provider.llm",
            operation="translate",
            code="provider.auth",
            category="auth",
            status_code=403,
            visibility="basic",
            content_policy="metadata_only",
            retry_after_ms=None,
            fields={},
        )
    )
    cleanup = serialize_diagnostics(
        ErrorDiagnostics(
            component="provider.llm",
            operation="cleanup",
            code="provider.unknown",
            category="unknown",
            status_code=None,
            visibility="basic",
            content_policy="metadata_only",
            retry_after_ms=None,
            fields={"exception_class": "OSError"},
        )
    )

    class RecoveredProvider(RecordingProvider):
        async def translate(self, **kwargs):
            translation = await super().translate(**kwargs)
            self.produced = Translation(
                utterance_id=translation.utterance_id,
                text=translation.text,
                recovered_failures=(recovered,),
                secondary_diagnostics=(cleanup,),
                recovered_failures_truncated=recovered_truncated,
                secondary_diagnostics_truncated=secondary_truncated,
            )
            return self.produced

    provider = RecoveredProvider()
    fixture = build_owner(provider)
    result = await fixture.owner.process(process_request(fixture, channel="self"))
    assert result.outcome == "translated"
    assert result.output.translation.recovered_failures[0]["status_code"] == 403
    assert result.output.translation.recovered_failures == provider.produced.recovered_failures
    assert (
        result.output.translation.secondary_diagnostics == provider.produced.secondary_diagnostics
    )
    assert (
        result.output.translation.secondary_diagnostics[0]["diagnostic_id"]
        == cleanup["diagnostic_id"]
    )
    assert result.output.translation.recovered_failures_truncated is recovered_truncated
    assert result.output.translation.secondary_diagnostics_truncated is secondary_truncated
