from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from puripuly_heart.app.ports.settings_runtime_effects import SettingsRuntimeTransition
from puripuly_heart.app.services.settings.settings_runtime_effects import (
    SettingsRuntimeEffectsAdapter,
    managed_gemma_prefix_refresh_required,
)
from puripuly_heart.app.wiring.wiring_provider_runtime import (
    project_translation_runtime_settings_from_vnext,
)
from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_peer_capture_session_config_from_vnext,
    build_peer_stt_runtime_signature_from_vnext,
    build_self_stt_provider_request_from_vnext,
)
from puripuly_heart.app.wiring.wiring_translation_runtime_configuration import (
    build_translation_runtime_config,
)
from puripuly_heart.config.prompts import get_translation_prompt_template
from puripuly_heart.config.runtime_resolution import OPENAI_MODEL_GPT_6_LUNA
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.orchestrator.configuration import TranslationRuntimeConfigurationOwner
from puripuly_heart.core.runtime.local_asr_lifecycle import LOCAL_ASR_IDLE_RELEASE_SECONDS
from tests.app.test_recognition_probe import ProbeRuntime, assert_isolated
from tests.core.test_self_translation_low_latency import BlockingLLMProvider
from tests.helpers.fakes import RecordingOscQueue
from tests.helpers.translation_owners import compose_translation_test_harness


class _AsyncNoop:
    async def apply_controls(self, _controls) -> None:
        return None

    async def sync(self, **_kwargs) -> None:
        return None

    async def inspect_cpu(self) -> None:
        return None

    async def inspect_gpu(self, **_kwargs) -> None:
        return None


class _Overlay:
    snapshot = SimpleNamespace(fallback_active=False)

    def current_presenter(self):
        return None

    def runtime_is_active(self) -> bool:
        return False

    def set_enabled(self, _enabled):
        return None

    def publish_presentation(self) -> None:
        return None


class _VrcMic:
    last_enabled = False

    async def configure(self, **_kwargs) -> None:
        return None


def _adapter_for_apply(
    owner: TranslationRuntimeConfigurationOwner, *, self_owner=None
) -> SettingsRuntimeEffectsAdapter:
    adapter = object.__new__(SettingsRuntimeEffectsAdapter)
    adapter._sync_voice_authority = None
    adapter._desktop_overlay = _AsyncNoop()
    adapter._clipboard = SimpleNamespace(strict_runtime_errors=False, sync=_AsyncNoop().sync)
    adapter._provisioning = _AsyncNoop()
    adapter._clear_local_pending = lambda: None
    adapter._pipeline = SimpleNamespace(
        output_runtime=None,
        translation_runtime_configuration=owner,
        peer_translation_channel=None,
        self_translation_channel=self_owner,
    )
    adapter._peer = SimpleNamespace(
        owner=SimpleNamespace(
            effective_enabled=lambda _state: False,
            activation_requested=lambda **_kwargs: False,
        ),
        state_for=lambda _channel: None,
    )
    adapter._settings = SimpleNamespace(
        overlay_enabled=lambda: False,
        peer_translation_enabled=lambda: False,
    )
    adapter._gpu = SimpleNamespace(state_provider=lambda: SimpleNamespace(selected_model_ids=()))
    adapter._overlay = _Overlay()
    adapter._vrc_mic_sync = _VrcMic()
    adapter._canonical_settings = lambda value: value
    adapter._self_runtime_converged = lambda _settings: None
    adapter._peer_runtime_converged = lambda _settings: None
    adapter._sync_stt_signatures = lambda _settings: None
    adapter._rebuild_managed_gemma = _AsyncNoop().inspect_cpu
    return adapter


def _transition_without_capture(
    previous: AppSettingsVNext, settings: AppSettingsVNext
) -> SettingsRuntimeTransition:
    return SettingsRuntimeTransition(
        settings=settings,
        previous_settings=previous,
        previous_locale=previous.intent.ui.locale,
        previous_overlay_enabled=False,
        previous_self_signature=None,
        previous_peer_signature=None,
        previous_peer_translation_enabled=False,
        previous_peer_activation_requested=False,
        source_language_changed=False,
        target_language_changed=False,
        secondary_source_language_changed=(
            previous.intent.languages.secondary_source_language
            != settings.intent.languages.secondary_source_language
        ),
        effective_peer_source_changed=False,
        effective_peer_target_changed=False,
        peer_source_language_changed=False,
        peer_target_language_changed=False,
        peer_source_mode_changed=False,
        desktop_runtime_controls=(),
    )


@pytest.mark.parametrize(
    "changed_field",
    [
        "effective_peer_source_changed",
        "effective_peer_target_changed",
        "peer_source_mode_changed",
    ],
)
def test_managed_gemma_prefix_refresh_required_for_peer_direction_change(
    changed_field: str,
) -> None:
    previous = AppSettingsVNext()
    previous = replace(
        previous,
        intent=replace(
            previous.intent,
            translation=replace(
                previous.intent.translation,
                model="managed_gemma",
                connection="cpu",
            ),
        ),
    )
    transition = _transition_without_capture(previous, previous)
    transition = replace(transition, **{changed_field: True})

    assert managed_gemma_prefix_refresh_required(transition) is True


@pytest.mark.asyncio
async def test_prepare_detects_peer_source_mode_change_after_canonical_commit() -> None:
    base = AppSettingsVNext()
    manual = replace(
        base,
        intent=replace(
            base.intent,
            translation=replace(
                base.intent.translation,
                model="managed_gemma",
                connection="cpu",
            ),
            languages=replace(
                base.intent.languages,
                peer_source_mode="manual",
                peer_source_language="en",
                peer_target_language="ko",
            ),
        ),
    )
    automatic = replace(
        manual,
        intent=replace(
            manual.intent,
            languages=replace(manual.intent.languages, peer_source_mode="auto"),
        ),
    )
    owner = TranslationRuntimeConfigurationOwner(
        build_translation_runtime_config(project_translation_runtime_settings_from_vnext(manual))
    )
    adapter = object.__new__(SettingsRuntimeEffectsAdapter)
    adapter._state = SimpleNamespace(audio_test_signature=None)
    adapter._audio_test = SimpleNamespace(
        audio_signature=lambda _settings: "audio",
        stop=_AsyncNoop().inspect_cpu,
    )
    adapter._presentation = SimpleNamespace(current_locale=lambda: "en")
    adapter._settings = SimpleNamespace(
        overlay_enabled=lambda: False,
        peer_translation_enabled=lambda: False,
        set_overlay_enabled=lambda _enabled: None,
    )
    adapter._overlay = SimpleNamespace(
        snapshot=SimpleNamespace(fallback_active=False),
        target_for_state=lambda _state: "desktop",
        previous_target_for_apply=lambda: "desktop",
        clear_fallback=lambda: None,
        current_presenter=lambda: None,
    )
    adapter._overlay_state_provider = lambda _settings, overlay_enabled: "desktop"
    adapter._desktop_overlay = SimpleNamespace(prepare_settings_update=lambda _prev, _next: ())
    adapter._peer = SimpleNamespace(
        owner=SimpleNamespace(
            last_intent_enabled=False,
            last_activation_requested=False,
            last_runtime_signature=None,
        )
    )
    adapter._runtime_signatures = SimpleNamespace(last_self_runtime=None)
    adapter._pipeline = SimpleNamespace(
        translation_output_projection=None,
        translation_runtime_configuration=owner,
    )
    adapter._canonical_settings = lambda value: value

    transition = await adapter.prepare(automatic, automatic)

    assert transition.peer_source_mode_changed is True


@pytest.mark.asyncio
async def test_preset_peer_source_change_refreshes_managed_gemma_prefix() -> None:
    base = AppSettingsVNext()
    manual = replace(
        base,
        intent=replace(
            base.intent,
            translation=replace(
                base.intent.translation,
                model="managed_gemma",
                connection="cpu",
            ),
            languages=replace(
                base.intent.languages,
                peer_source_mode="manual",
                peer_source_language="en",
                peer_target_language="ko",
            ),
        ),
    )
    automatic = replace(
        manual,
        intent=replace(
            manual.intent,
            languages=replace(manual.intent.languages, peer_source_mode="auto"),
        ),
    )
    owner = TranslationRuntimeConfigurationOwner(
        build_translation_runtime_config(project_translation_runtime_settings_from_vnext(manual))
    )
    adapter = _adapter_for_apply(owner)
    adapter._state = SimpleNamespace(preset_language_cleanup=set())
    adapter._runtime_signatures = SimpleNamespace(
        last_llm_selection=("managed_gemma", "managed_gemma", "cpu"),
    )
    rebuilt: list[bool] = []

    async def rebuild() -> bool:
        rebuilt.append(True)
        return True

    adapter._rebuild_managed_gemma = rebuild

    await adapter.apply_preset_configuration(automatic)

    assert rebuilt == [True]
    assert owner.snapshot().value.peer_source_mode == "auto"


@pytest.mark.asyncio
async def test_kanaria_hint_change_rebinds_idle_self_for_recognition_probe(
    tmp_path, monkeypatch
) -> None:
    base = AppSettingsVNext()
    initial = replace(
        base,
        intent=replace(
            base.intent,
            languages=replace(base.intent.languages, source_language="ja"),
            stt=replace(base.intent.stt, provider="local_kanaria_ja", custom_terms={}),
        ),
    )
    updated = replace(
        initial,
        intent=replace(
            initial.intent,
            stt=replace(initial.intent.stt, custom_terms={"ja": ["アイリ"]}),
        ),
    )
    fixture = ProbeRuntime(tmp_path, monkeypatch)
    fixture.requests["self"] = build_self_stt_provider_request_from_vnext(initial)
    owner = TranslationRuntimeConfigurationOwner(
        build_translation_runtime_config(project_translation_runtime_settings_from_vnext(initial))
    )
    adapter = _adapter_for_apply(owner)
    del adapter._self_runtime_converged
    adapter._pipeline.local_asr_runtime = fixture.runtime
    adapter._self_capture = lambda: SimpleNamespace(
        snapshot=SimpleNamespace(desired_active=False, failure_reason=None)
    )

    async def prepare_idle_provider(_smooth: bool) -> None:
        await fixture.attach("self")

    adapter._replace_self_stt = prepare_idle_provider
    try:
        await fixture.attach("self")
        fixture.requests["self"] = build_self_stt_provider_request_from_vnext(updated)
        await adapter.apply_after_persist(
            _transition_without_capture(initial, updated),
            strict_runtime_errors=True,
            reload_settings_view=False,
        )
        result = await fixture.submit("self")
        assert_isolated(result)
        assert result["recognition_result"] == "succeeded"
        assert fixture.construction[-1].custom_terms == {"ja": ("アイリ",)}
    finally:
        await fixture.close()


@pytest.mark.parametrize("provider", ["local_cpu_auto", "local_kanaria_ja"])
def test_peer_japanese_cpu_backend_releases_after_idle(provider: str) -> None:
    base = AppSettingsVNext()
    settings = replace(
        base,
        intent=replace(
            base.intent,
            peer_stt=replace(base.intent.peer_stt, provider=provider),
            languages=replace(
                base.intent.languages, peer_source_mode="manual", peer_source_language="ja"
            ),
        ),
    )

    config = build_peer_capture_session_config_from_vnext(settings)

    assert config.model_id == "kanaria-v1.0-ja-q8"
    assert config.release_backend_after == LOCAL_ASR_IDLE_RELEASE_SECONDS


@pytest.mark.asyncio
@pytest.mark.parametrize("connection", ("official_byok", "openrouter", "chatgpt"))
@pytest.mark.parametrize("override", (None, "  Custom translation prompt.\n"))
async def test_live_model_settings_refresh_runtime_prompt_without_changing_override(
    connection: str,
    override: str | None,
) -> None:
    baseline = AppSettingsVNext()
    generic = replace(
        baseline,
        intent=replace(
            baseline.intent,
            prompts=replace(baseline.intent.prompts, system_prompt_override=override),
        ),
    )
    luna = replace(
        generic,
        intent=replace(
            generic.intent,
            translation=replace(
                generic.intent.translation,
                model="gpt_6_luna",
                connection=connection,
            ),
        ),
    )
    owner = TranslationRuntimeConfigurationOwner(
        build_translation_runtime_config(project_translation_runtime_settings_from_vnext(generic))
    )
    adapter = _adapter_for_apply(owner)

    previous = generic
    for target in (luna, generic):
        transition = _transition_without_capture(previous, target)

        await adapter.apply_after_persist(
            transition,
            strict_runtime_errors=True,
            reload_settings_view=False,
        )

        prompt_model = OPENAI_MODEL_GPT_6_LUNA if target is luna else None
        expected = (
            override
            if override is not None
            else get_translation_prompt_template(model=prompt_model)
        )
        assert owner.snapshot().value.system_prompt == expected
        assert target.intent.prompts.system_prompt_override == override
        previous = target


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["secondary", "mode"])
@pytest.mark.parametrize("source", ["You", "Clipboard"])
async def test_speech_language_changes_keep_in_flight_manual_translation(
    change: str, source: str
) -> None:
    baseline = AppSettingsVNext()
    initial_intent = replace(
        baseline.intent,
        languages=replace(
            baseline.intent.languages,
            source_language="ko",
            target_language="en",
            secondary_source_language="en",
        ),
        stt=replace(baseline.intent.stt, provider="soniox"),
    )
    previous = replace(baseline, intent=initial_intent)
    if change == "secondary":
        intent = replace(
            initial_intent,
            languages=replace(initial_intent.languages, secondary_source_language="ja"),
        )
    else:
        intent = replace(initial_intent, stt=replace(initial_intent.stt, provider="deepgram"))
    target = replace(baseline, intent=intent)
    owner = TranslationRuntimeConfigurationOwner(
        build_translation_runtime_config(project_translation_runtime_settings_from_vnext(previous))
    )
    assert owner.snapshot().value.self_source_mode == "auto"
    provider = BlockingLLMProvider(response_text="translated")
    osc = RecordingOscQueue()
    harness = compose_translation_test_harness(
        llm=provider,
        osc=osc,
        translation_runtime_configuration=owner,
    )
    adapter = _adapter_for_apply(owner, self_owner=harness.self_owner)
    try:
        await harness.self_owner.submit_text("typed text", source=source)
        await asyncio.wait_for(provider.started.wait(), 1)
        await adapter.apply_after_persist(
            _transition_without_capture(previous, target),
            strict_runtime_errors=True,
            reload_settings_view=False,
        )
        expected_mode = "auto" if change == "secondary" else "manual"
        assert owner.snapshot().value.self_source_mode == expected_mode

        provider.release.set()
        await asyncio.wait_for(harness.translation_turns.wait_for_idle(), 1)

        assert [message.text for message in osc.messages] == ["translated"]
    finally:
        provider.release.set()
        await harness.stop()


def test_peer_runtime_convergence_requires_capture_and_committed_live_provider() -> None:
    settings = AppSettingsVNext()
    adapter = object.__new__(SettingsRuntimeEffectsAdapter)
    capture_results = iter((None, True, True))
    adapter._peer = SimpleNamespace(
        owner=SimpleNamespace(
            capture_runtime_convergence=lambda _config, _state: next(capture_results)
        ),
        state_for=lambda _channel: object(),
    )
    channel = SimpleNamespace(
        provider_id=build_peer_capture_session_config_from_vnext(settings).provider_id,
        has_resources=True,
        provider_live=True,
        pending_handoff=True,
        phase="ready",
    )
    adapter._pipeline = SimpleNamespace(
        output_runtime=None,
        local_asr_runtime=SimpleNamespace(
            snapshot=SimpleNamespace(channel_for=lambda _channel: channel)
        ),
    )
    adapter._canonical_settings = lambda value: value

    assert adapter._peer_runtime_converged(settings) is None
    assert adapter._peer_runtime_converged(settings) is False
    channel.pending_handoff = False
    assert adapter._peer_runtime_converged(settings) is True


@pytest.mark.asyncio
async def test_failed_self_runtime_apply_does_not_write_target_signature_cache_first() -> None:
    previous = AppSettingsVNext()
    target = replace(
        previous,
        intent=replace(
            previous.intent,
            stt=replace(previous.intent.stt, provider="soniox"),
        ),
    )
    events: list[str] = []

    async def refresh_idle_peer() -> None:
        events.append("peer_refresh")

    adapter = object.__new__(SettingsRuntimeEffectsAdapter)
    adapter._sync_voice_authority = None
    adapter._desktop_overlay = _AsyncNoop()
    adapter._clipboard = SimpleNamespace(strict_runtime_errors=False, sync=_AsyncNoop().sync)
    adapter._provisioning = _AsyncNoop()
    adapter._clear_local_pending = lambda: None
    adapter._pipeline = SimpleNamespace(
        output_runtime=None,
        translation_runtime_configuration=None,
        peer_translation_channel=object(),
    )
    adapter._peer = SimpleNamespace(
        owner=SimpleNamespace(
            effective_enabled=lambda: False,
            activation_requested=lambda **_kwargs: False,
            refresh_runtime=refresh_idle_peer,
        )
    )
    adapter._settings = SimpleNamespace(
        overlay_enabled=lambda: False,
        peer_translation_enabled=lambda: False,
    )
    adapter._gpu = SimpleNamespace(state_provider=lambda: SimpleNamespace(selected_model_ids=()))
    adapter._overlay = _Overlay()
    adapter._vrc_mic_sync = _VrcMic()
    adapter._runtime_logging = SimpleNamespace(emit_diagnostic=lambda *_args, **_kwargs: None)
    adapter._presentation = SimpleNamespace(current_locale=lambda: "en")
    adapter._projection = SimpleNamespace()
    adapter._rebuild_managed_gemma = lambda: None
    adapter._canonical_settings = lambda value: value
    adapter._sync_effective_translation_flags = lambda _settings: None
    adapter._peer_runtime_converged = lambda _settings: None
    adapter._sync_stt_signatures = lambda _settings: events.append("signature_cache_write")

    async def fail_self_replace(_smooth: bool) -> None:
        events.append("self_replace")
        raise RuntimeError("boundary handoff failed")

    adapter._replace_self_stt = fail_self_replace
    transition = SettingsRuntimeTransition(
        settings=target,
        previous_settings=previous,
        previous_locale="en",
        previous_overlay_enabled=False,
        previous_self_signature=("previous",),
        previous_peer_signature=None,
        previous_peer_translation_enabled=False,
        previous_peer_activation_requested=False,
        source_language_changed=False,
        target_language_changed=False,
        secondary_source_language_changed=False,
        effective_peer_source_changed=False,
        effective_peer_target_changed=False,
        peer_source_language_changed=False,
        peer_target_language_changed=False,
        peer_source_mode_changed=False,
        desktop_runtime_controls=(),
    )

    with pytest.raises(RuntimeError, match="boundary handoff failed"):
        await adapter.apply_after_persist(
            transition,
            strict_runtime_errors=False,
            reload_settings_view=False,
        )

    assert events == ["self_replace"]


@pytest.mark.asyncio
async def test_peer_refresh_recomputes_activation_after_eula_transition() -> None:
    previous = AppSettingsVNext()
    target = replace(
        previous,
        state=replace(
            previous.state,
            peer_translation=replace(
                previous.state.peer_translation,
                eula_accepted=True,
            ),
        ),
    )
    events: list[str] = []
    activation_calls: list[tuple[bool, bool]] = []
    adapter = object.__new__(SettingsRuntimeEffectsAdapter)
    adapter._sync_voice_authority = None
    adapter._desktop_overlay = _AsyncNoop()
    adapter._clipboard = SimpleNamespace(strict_runtime_errors=False, sync=_AsyncNoop().sync)
    adapter._provisioning = _AsyncNoop()
    adapter._clear_local_pending = lambda: None
    adapter._pipeline = SimpleNamespace(
        output_runtime=None,
        translation_runtime_configuration=None,
        peer_translation_channel=object(),
    )

    def activation_requested(*, intent_enabled: bool, eula_accepted: bool) -> bool:
        activation_calls.append((intent_enabled, eula_accepted))
        return intent_enabled and eula_accepted

    async def refresh_peer() -> None:
        events.append("peer_refresh")

    adapter._peer = SimpleNamespace(
        owner=SimpleNamespace(
            effective_enabled=lambda _state=None: True,
            activation_requested=activation_requested,
            refresh_runtime=refresh_peer,
        ),
        state_for=lambda _channel: object(),
    )
    adapter._settings = SimpleNamespace(
        authoritative=False,
        overlay_enabled=lambda: False,
        peer_translation_enabled=lambda: True,
    )
    adapter._gpu = SimpleNamespace(state_provider=lambda: SimpleNamespace(selected_model_ids=()))
    adapter._overlay = _Overlay()
    adapter._vrc_mic_sync = _VrcMic()
    adapter._runtime_logging = SimpleNamespace(
        emit_diagnostic=lambda *_args, **_kwargs: None,
        emit_basic=lambda *_args, **_kwargs: None,
    )
    adapter._presentation = SimpleNamespace(current_locale=lambda: "en")
    adapter._projection = SimpleNamespace()
    adapter._rebuild_managed_gemma = lambda: None
    adapter._canonical_settings = lambda value: value
    adapter._sync_effective_translation_flags = lambda _settings: events.append("peer_flags")
    adapter._peer_runtime_converged = lambda _settings: None
    adapter._sync_stt_signatures = lambda _settings: events.append("signature_cache_write")

    async def no_self_replace(_smooth: bool) -> None:
        events.append("self_replace")

    adapter._replace_self_stt = no_self_replace
    transition = SettingsRuntimeTransition(
        settings=target,
        previous_settings=previous,
        previous_locale="en",
        previous_overlay_enabled=False,
        previous_self_signature=None,
        previous_peer_signature=build_peer_stt_runtime_signature_from_vnext(target),
        previous_peer_translation_enabled=True,
        previous_peer_activation_requested=False,
        source_language_changed=False,
        target_language_changed=False,
        secondary_source_language_changed=False,
        effective_peer_source_changed=False,
        effective_peer_target_changed=False,
        peer_source_language_changed=False,
        peer_target_language_changed=False,
        peer_source_mode_changed=False,
        desktop_runtime_controls=(),
    )

    await adapter.apply_after_persist(
        transition,
        strict_runtime_errors=False,
        reload_settings_view=False,
    )

    assert activation_calls == [(True, True)]
    assert events == ["peer_refresh", "peer_flags", "signature_cache_write"]


@pytest.mark.asyncio
async def test_stale_active_peer_with_matching_cache_retries_without_caching_non_convergence() -> (
    None
):
    target = AppSettingsVNext()
    events: list[str] = []
    adapter = object.__new__(SettingsRuntimeEffectsAdapter)
    adapter._sync_voice_authority = None
    adapter._desktop_overlay = _AsyncNoop()
    adapter._clipboard = SimpleNamespace(strict_runtime_errors=False, sync=_AsyncNoop().sync)
    adapter._provisioning = _AsyncNoop()
    adapter._clear_local_pending = lambda: None
    adapter._pipeline = SimpleNamespace(
        output_runtime=None,
        translation_runtime_configuration=None,
        peer_translation_channel=object(),
    )

    async def refresh_peer() -> None:
        events.append("peer_refresh")

    adapter._peer = SimpleNamespace(
        owner=SimpleNamespace(
            effective_enabled=lambda _state=None: False,
            activation_requested=lambda **_kwargs: True,
            refresh_runtime=refresh_peer,
        ),
        state_for=lambda _channel: object(),
    )
    adapter._settings = SimpleNamespace(
        overlay_enabled=lambda: False,
        peer_translation_enabled=lambda: True,
    )
    adapter._gpu = SimpleNamespace(state_provider=lambda: SimpleNamespace(selected_model_ids=()))
    adapter._overlay = _Overlay()
    adapter._vrc_mic_sync = _VrcMic()
    adapter._runtime_logging = SimpleNamespace(
        emit_diagnostic=lambda *_args, **_kwargs: None,
        emit_basic=lambda *_args, **_kwargs: None,
    )
    adapter._presentation = SimpleNamespace(current_locale=lambda: "en")
    adapter._projection = SimpleNamespace()
    adapter._rebuild_managed_gemma = lambda: None
    adapter._canonical_settings = lambda value: value
    adapter._sync_effective_translation_flags = lambda _settings: events.append("peer_flags")
    adapter._sync_stt_signatures = lambda _settings: events.append("signature_cache_write")
    adapter._peer_runtime_converged = lambda _settings: False

    async def no_self_replace(_smooth: bool) -> None:
        events.append("self_replace")

    adapter._replace_self_stt = no_self_replace
    transition = SettingsRuntimeTransition(
        settings=target,
        previous_settings=target,
        previous_locale="en",
        previous_overlay_enabled=False,
        previous_self_signature=None,
        previous_peer_signature=build_peer_stt_runtime_signature_from_vnext(target),
        previous_peer_translation_enabled=True,
        previous_peer_activation_requested=True,
        source_language_changed=False,
        target_language_changed=False,
        secondary_source_language_changed=False,
        effective_peer_source_changed=False,
        effective_peer_target_changed=False,
        peer_source_language_changed=False,
        peer_target_language_changed=False,
        peer_source_mode_changed=False,
        desktop_runtime_controls=(),
    )

    with pytest.raises(RuntimeError, match="Peer STT runtime did not converge"):
        await adapter.apply_after_persist(
            transition,
            strict_runtime_errors=False,
            reload_settings_view=False,
        )

    assert events == ["peer_refresh", "peer_flags"]
