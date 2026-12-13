from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from puripuly_heart.app.services.osc.state_publisher import state_from_settings
from puripuly_heart.app.services.settings.settings_application import (
    settings_view_surface_snapshots,
)
from puripuly_heart.app.wiring.wiring_provider_runtime import (
    project_translation_runtime_settings_from_vnext,
)
from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_self_capture_session_config_from_vnext,
)
from puripuly_heart.composition.application_runtime import compose_application_runtime
from puripuly_heart.config.settings_vnext.facade import load_vnext_settings, save_vnext_settings
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.ui.components.settings.settings_modal import SettingsModal
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.presentation_adapter import FletUiPresentationAdapter
from puripuly_heart.ui.views.dashboard import DashboardView
from puripuly_heart.ui.views.settings import SettingsView
from tests.helpers.flet_page import attach_dummy_page


def _diarization_values(settings: AppSettingsVNext) -> dict[str, bool]:
    return {
        "soniox": settings.intent.stt.soniox.enable_speaker_diarization,
        "elevenlabs_scribe": settings.intent.stt.elevenlabs_scribe.enable_speaker_diarization,
    }


@pytest.mark.parametrize("already_selected", [False, True])
@pytest.mark.parametrize("peer_provider", ["soniox", "elevenlabs_scribe", "rolling_free"])
async def test_peer_provider_options_survive_composed_apply_and_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    already_selected: bool,
    peer_provider: str,
) -> None:
    monkeypatch.setattr(SettingsView, "_load_secrets", lambda self, *args: None)
    monkeypatch.setattr(SettingsView, "update", lambda self: None)
    view = SettingsView()
    presentation = FletUiPresentationAdapter(
        SimpleNamespace(debug_ui_preview=False, view_settings=view)
    )
    config_path = tmp_path / "settings.json"
    app = compose_application_runtime(presentation=presentation, config_path=config_path)
    base = AppSettingsVNext()
    initial = replace(
        base,
        intent=replace(
            base.intent,
            stt=replace(base.intent.stt, provider="soniox"),
            peer_stt=replace(
                base.intent.peer_stt,
                provider=peer_provider if already_selected else "qwen_audio",
            ),
        ),
    )
    assert save_vnext_settings(config_path, initial).ok
    app._settings.settings.canonical = initial
    provider, general, prompt, overlay = settings_view_surface_snapshots(initial)
    presentation.render_settings(
        provider=provider,
        general=general,
        prompt=prompt,
        overlay=overlay,
        config_path=config_path,
    )
    pending = []
    view.on_providers_changed = lambda: pending.append(view.build_provider_apply_settings())
    view._on_peer_stt_selected(peer_provider)
    selected_label = view._peer_stt_text.content.value

    diarization = peer_provider != "rolling_free"
    for step in range(3):
        selection = step % 2 == 0
        if diarization:
            view._on_speaker_diarization_click(None)
        else:
            pool = ("deepgram",) if selection else ("elevenlabs_scribe", "gemini_transcribe")
            view._on_cloud_free_tier_changed(pool)

        assert len(pending) == 1
        intent = pending.pop()
        assert intent is not None
        outcome = await app.apply_settings_change(intent)
        assert outcome.saved is True
        assert outcome.transaction is not None
        view.acknowledge_provider_apply_settings(intent)
        app.refresh_settings_projection()

        canonical = app._settings.settings.canonical
        loaded = load_vnext_settings(config_path)
        assert loaded.ok
        assert canonical is not None
        assert loaded.settings is not None
        for settings in (canonical, loaded.settings):
            assert settings.intent.peer_stt.provider == peer_provider
            assert settings.intent.stt.provider == "soniox"
            if diarization:
                assert _diarization_values(settings) == {
                    "soniox": selection,
                    "elevenlabs_scribe": selection,
                }
            else:
                assert tuple(settings.intent.stt.cloud_free_tier_providers) == pool
        assert view._peer_stt_text.content.value == selected_label
        assert not view.has_provider_changes
        if diarization:
            assert not view.speaker_diarization_control().ignore_interactions
            assert view._speaker_diarization_text.content.value == t(
                "settings.option.on" if selection else "settings.option.off"
            )
        else:
            assert not view.cloud_free_tier_control().ignore_interactions


async def test_shared_speaker_recognition_survives_overlapping_apply_and_provider_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(SettingsView, "_load_secrets", lambda self, *args: None)
    monkeypatch.setattr(SettingsView, "update", lambda self: None)
    view = SettingsView()
    presentation = FletUiPresentationAdapter(
        SimpleNamespace(debug_ui_preview=False, view_settings=view)
    )
    config_path = tmp_path / "settings.json"
    app = compose_application_runtime(presentation=presentation, config_path=config_path)
    base = AppSettingsVNext()
    initial = replace(
        base,
        intent=replace(
            base.intent,
            peer_stt=replace(base.intent.peer_stt, provider="elevenlabs_scribe"),
        ),
    )
    assert save_vnext_settings(config_path, initial).ok
    app._settings.settings.canonical = initial
    provider, general, prompt, overlay = settings_view_surface_snapshots(initial)
    presentation.render_settings(
        provider=provider,
        general=general,
        prompt=prompt,
        overlay=overlay,
        config_path=config_path,
    )
    pending = []
    view.on_providers_changed = lambda: pending.append(view.build_provider_apply_settings())

    def shown() -> str:
        return view._speaker_diarization_text.content.value

    async def apply(intent) -> None:
        outcome = await app.apply_settings_change(intent)
        assert outcome.saved is True
        view.acknowledge_provider_apply_settings(intent)
        app.refresh_settings_projection()

    view._on_speaker_diarization_click(None)
    view._on_speaker_diarization_click(None)
    view._on_speaker_diarization_click(None)
    first = pending[-1]
    view._on_peer_stt_selected("soniox")
    view._on_speaker_diarization_click(None)
    latest = pending[-1]

    await apply(first)
    committed = app._settings.settings.canonical
    assert committed is not None
    assert _diarization_values(committed) == {"soniox": True, "elevenlabs_scribe": True}
    assert view._peer_stt_text.content.value == t("provider.soniox")
    assert shown() == t("settings.option.off")
    assert view.has_provider_changes

    await apply(latest)
    assert not view.has_provider_changes
    assert shown() == t("settings.option.off")
    view._on_peer_stt_selected("elevenlabs_scribe")
    assert shown() == t("settings.option.off")

    loaded = load_vnext_settings(config_path)
    assert loaded.ok and loaded.settings is not None
    assert loaded.settings.intent.peer_stt.provider == "soniox"
    assert _diarization_values(loaded.settings) == {"soniox": False, "elevenlabs_scribe": False}
    reopened, *_ = settings_view_surface_snapshots(loaded.settings)
    assert reopened.scribe_speaker_diarization_enabled is False
    assert reopened.soniox_speaker_diarization_enabled is False


async def test_custom_realtime_gui_profile_draft_is_committed_with_endpoint_and_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(SettingsView, "_load_secrets", lambda self, *args: None)
    monkeypatch.setattr(SettingsView, "update", lambda self: None)
    view = SettingsView()
    presentation = FletUiPresentationAdapter(
        SimpleNamespace(debug_ui_preview=False, view_settings=view)
    )
    path = tmp_path / "settings.json"
    app = compose_application_runtime(presentation=presentation, config_path=path)
    base = AppSettingsVNext()
    initial = replace(
        base,
        intent=replace(base.intent, stt=replace(base.intent.stt, provider="custom_realtime")),
    )
    assert save_vnext_settings(path, initial).ok
    app._settings.settings.canonical = initial
    provider, general, prompt, overlay = settings_view_surface_snapshots(initial)
    presentation.render_settings(
        provider=provider, general=general, prompt=prompt, overlay=overlay, config_path=path
    )
    view._custom_stt_endpoint.value = "ws://127.0.0.1:8000/v1"
    view._on_custom_stt_endpoint_change_end(None)
    view._custom_stt_model.value = "gpt-live-transcribe"
    view._on_custom_stt_model_change_end(None)
    view._on_custom_stt_profile_selected("official")
    intent = view.build_provider_apply_settings()
    assert intent is not None
    applied = await app.apply_settings_change(intent)
    assert applied.saved
    reloaded = load_vnext_settings(path).settings
    assert reloaded is not None
    assert reloaded.intent.stt.custom == replace(
        initial.intent.stt.custom,
        endpoint="ws://127.0.0.1:8000/v1",
        model="gpt-live-transcribe",
        realtime_profile="official",
    )


@pytest.mark.parametrize(("enter", "leave"), [(0, 1), (1, 2), (2, 0)])
async def test_live_translate_links_all_pickers_and_restores_the_previous_engines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enter: int, leave: int
) -> None:
    monkeypatch.setattr(SettingsView, "_load_secrets", lambda self, *_: None)
    monkeypatch.setattr(SettingsView, "update", lambda self: None)
    view = SettingsView()
    attach_dummy_page(monkeypatch, view)
    dashboard = DashboardView()
    presentation = FletUiPresentationAdapter(
        SimpleNamespace(debug_ui_preview=False, view_settings=view, view_dashboard=dashboard)
    )
    path = tmp_path / "settings.json"
    app = compose_application_runtime(presentation=presentation, config_path=path)
    base = AppSettingsVNext()
    initial = replace(
        base,
        intent=replace(
            base.intent,
            stt=replace(base.intent.stt, provider="soniox"),
            languages=replace(base.intent.languages, secondary_source_language="en"),
        ),
    )
    assert save_vnext_settings(path, initial).ok
    app._settings.settings.canonical = initial
    provider, general, prompt, overlay = settings_view_surface_snapshots(initial)
    presentation.render_settings(
        provider=provider, general=general, prompt=prompt, overlay=overlay, config_path=path
    )
    assert not view._gemini_key.visible
    opened = []
    monkeypatch.setattr(
        SettingsModal, "open", lambda modal, current: opened.append((modal, current))
    )

    direct = "gemini-4-live-translate"
    legacy = "asr_llm"
    controls = (view._stt_text, view._peer_stt_text, view._llm_text)
    previous = tuple(control.content.value for control in controls)
    original = (
        initial.intent.stt.provider,
        initial.intent.peer_stt.provider,
        initial.intent.translation.model,
    )
    controls[enter].on_click(None)
    modal, current = opened.pop()
    assert current == original[enter]
    sections = list(dict.fromkeys(opt.section for opt in modal._options if opt.section))
    option = next(option for option in modal._options if option.value == direct)
    assert option.description == ""
    if enter == 2:
        assert option.section == t("settings.translation_model.section.all_in_one")
        assert sections.index(option.section) == (
            sections.index(t("settings.translation_model.section.local")) + 1
        )
    else:
        assert option.section == t("settings.stt.section.all_in_one")
        assert sections.index(option.section) == (
            sections.index(t("settings.stt.section.gpu_inference")) + 1
        )
    modal._on_select(option.value)
    assert all(control.content.value == option.label for control in controls)
    assert view._gemini_key.visible
    assert not hasattr(view, "_voice_translation_help")
    assert not view._soniox_key.visible and not view._custom_vocab_card.visible
    assert load_vnext_settings(path).settings == initial

    intent = view.build_provider_apply_settings()
    assert intent is not None
    assert (await app.apply_settings_change(intent)).saved
    view.acknowledge_provider_apply_settings(intent)
    first_saved = load_vnext_settings(path).settings
    assert first_saved is not None
    assert first_saved.intent.translation.self_voice_route == direct
    assert first_saved.intent.translation.peer_voice_route == direct
    assert first_saved.intent.languages.secondary_source_language == "en"
    assert dashboard._effective_secondary_source_code() == ""
    assert state_from_settings(first_saved).self_secondary_source_language == ""
    assert project_translation_runtime_settings_from_vnext(first_saved).self_source_mode == "manual"

    controls[leave].on_click(None)
    modal, current = opened.pop()
    assert current == direct
    modal._on_select(original[leave])
    assert not view._gemini_key.visible and view._soniox_key.visible
    assert tuple(control.content.value for control in controls) == previous
    revert = view.build_provider_apply_settings()
    assert revert is not None
    assert (await app.apply_settings_change(revert)).saved

    saved = load_vnext_settings(path).settings
    assert saved is not None
    assert saved.intent.translation.self_voice_route == legacy
    assert saved.intent.translation.peer_voice_route == legacy
    assert saved.intent.translation.model == initial.intent.translation.model
    assert saved.intent.translation.connection == initial.intent.translation.connection
    assert saved.intent.stt == initial.intent.stt
    assert saved.intent.peer_stt == initial.intent.peer_stt
    assert saved.intent.languages.secondary_source_language == "en"
    assert dashboard._effective_secondary_source_code() == "en"
    assert state_from_settings(saved).self_secondary_source_language == "en"
    assert project_translation_runtime_settings_from_vnext(saved).self_source_mode == "auto"


async def test_secondary_source_survives_composed_provider_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(SettingsView, "_load_secrets", lambda self, *args: None)
    monkeypatch.setattr(SettingsView, "update", lambda self: None)
    view = SettingsView()
    presentation = FletUiPresentationAdapter(
        SimpleNamespace(debug_ui_preview=False, view_settings=view)
    )
    path = tmp_path / "settings.json"
    app = compose_application_runtime(presentation=presentation, config_path=path)
    base = AppSettingsVNext()
    initial = replace(
        base,
        intent=replace(
            base.intent,
            stt=replace(base.intent.stt, provider="soniox"),
            languages=replace(base.intent.languages, secondary_source_language="en"),
        ),
    )
    assert save_vnext_settings(path, initial).ok
    app._settings.settings.canonical = initial
    app.refresh_settings_projection()

    for provider, expected in (("deepgram", ("ko",)), ("soniox", ("ko", "en"))):
        view._on_stt_selected(provider)
        intent = view.build_provider_apply_settings()
        assert intent is not None
        result = await app.apply_settings_change(intent)
        assert result.saved
        view.acknowledge_provider_apply_settings(intent)
        app.refresh_settings_projection()

        loaded = load_vnext_settings(path)
        assert loaded.ok and loaded.settings is not None
        assert loaded.settings.intent.stt.provider == provider
        assert loaded.settings.intent.languages.secondary_source_language == "en"
        capture = build_self_capture_session_config_from_vnext(loaded.settings)
        assert capture.expected_languages == expected
