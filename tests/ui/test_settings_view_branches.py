from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import replace
from math import isfinite
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import flet as ft
import msgpack
import pytest
from flet.messaging.connection import Connection
from flet.messaging.protocol import PatchControlBody, configure_encode_object_for_msgpack
from flet.messaging.session import Session
from flet.pubsub.pubsub_hub import PubSubHub

pytest.importorskip("flet")

from puripuly_heart.app.ports.chatgpt_account import ChatGptAccountSnapshot
from puripuly_heart.app.ports.provider_verifier import ProviderCredentialVerificationOutcome
from puripuly_heart.app.ports.settings_view import (
    CustomSttEndpointEdit,
    OverlayTargetSettingsIntent,
    OverlayTranslationSettingsIntent,
    PeerSttProviderEdit,
    PhotoStatusSnapshot,
    ScribeSpeakerDiarizationEdit,
    SelfSttProviderEdit,
    SonioxSpeakerDiarizationEdit,
    SystemPromptEdit,
    TranslationSelectionEdit,
)
from puripuly_heart.app.ports.ui_models import OscControlPresentationName
from puripuly_heart.app.services.canonical_settings_persistence import (
    materialize_canonical_translation_settings,
)
from puripuly_heart.app.services.osc.state_publisher import state_from_settings
from puripuly_heart.app.services.settings.settings_application import (
    settings_view_surface_snapshots,
)
from puripuly_heart.app.services.settings_secrets import SettingsSecretsOwner
from puripuly_heart.app.wiring.wiring_provider_runtime_policy import (
    provider_llm_for_translation,
)
from puripuly_heart.config.alibaba_connection import AlibabaRegionalSettings
from puripuly_heart.config.audio_host_api import WINDOWS_WASAPI_COMPATIBILITY_HOST_API
from puripuly_heart.config.provider_values import (
    LOCAL_LLM_RESERVED_EXTRA_BODY_KEYS,
    LOCAL_LLM_SENSITIVE_EXTRA_BODY_KEYS,
    DeepSeekLLMModel,
    LLMProviderName,
    LocalLLMBackend,
    OpenRouterCredentialSource,
    OpenRouterLLMModel,
    OpenRouterSelectionAlias,
    QwenLLMModel,
    QwenRegion,
    STTProviderName,
)
from puripuly_heart.config.settings_vnext.schema import (
    AppSettingsVNext,
    LocalLLMIntent,
    ProviderVerificationEntry,
)
from puripuly_heart.config.translation_values import TranslationConnection, TranslationModel
from puripuly_heart.core.openrouter_routing import OpenRouterProviderRouting
from puripuly_heart.ui import i18n as i18n_module
from puripuly_heart.ui import motion
from puripuly_heart.ui.app import TranslatorApp
from puripuly_heart.ui.components import subtab_shell as subtab_shell_module
from puripuly_heart.ui.components.bottom_nav import BottomNavBar
from puripuly_heart.ui.fonts import font_for_language
from puripuly_heart.ui.gpu_device import GpuDeviceOption
from puripuly_heart.ui.i18n import language_name, t
from puripuly_heart.ui.overlay_calibration import OverlayCalibration
from puripuly_heart.ui.theme import COLOR_NEUTRAL_DARK, COLOR_ON_BACKGROUND, COLOR_PRIMARY
from puripuly_heart.ui.views import settings as settings_view
from tests.helpers.flet_page import attach_dummy_page
from tests.helpers.osc_presentation import osc_control_presentation_state
from tests.helpers.settings_view import apply_provider_intent
from tests.helpers.ui_application import compose_test_ui_application_boundary
from tests.ui.test_motion import LoopPage, Mount


def _llm(pending) -> str:
    translation = pending.intent.translation
    return provider_llm_for_translation(translation.model, translation.connection)


class DummySecretStore:
    def __init__(self, values: dict[str, str] | None = None) -> None:
        self.values = dict(values or {})
        self.set_calls: list[tuple[str, str]] = []
        self.delete_calls: list[str] = []
        self.get_calls: list[str] = []
        self.get_failure_key: str | None = None

    def get(self, key: str) -> str | None:
        self.get_calls.append(key)
        if key == self.get_failure_key:
            raise OSError("unavailable")
        return self.values.get(key)

    def set(self, key: str, value: str) -> None:
        self.values[key] = value
        self.set_calls.append((key, value))

    def delete(self, key: str) -> None:
        self.values.pop(key, None)
        self.delete_calls.append(key)


def _make_settings_view(
    monkeypatch: pytest.MonkeyPatch,
    settings_events,
    store: DummySecretStore | None = None,
    settings: AppSettingsVNext | None = None,
):
    monkeypatch.setattr(settings_view.SettingsView, "update", lambda self: None)
    store = store or DummySecretStore()
    view = settings_view.SettingsView()
    view._settings_secrets = SettingsSecretsOwner(secret_store_factory=lambda: store)
    if settings is not None:
        settings_events.load(view, settings, config_path=Path("settings.json"))
    return view, store


def test_settings_projects_each_osc_owned_field_and_preserves_unrelated_drafts(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    baseline = AppSettingsVNext()
    view, _store = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, baseline, config_path=Path("settings.json"))
    assert view._provider_snapshot is not None
    draft_translation = replace(
        view._provider_snapshot.translation,
        model=TranslationModel.LOCAL_LLM,
        connection=TranslationConnection.OLLAMA,
    )
    view._provider_draft = replace(
        view._provider_snapshot,
        translation=draft_translation,
        custom_stt_endpoint="https://draft.invalid/v1/audio/transcriptions",
    )
    view._record_provider_edit(
        TranslationSelectionEdit(
            draft_translation,
            ((draft_translation.model, draft_translation.connection),),
        )
    )
    view._record_provider_edit(CustomSttEndpointEdit(view._provider_draft.custom_stt_endpoint))
    view._prompt_editor.value = "unsaved prompt"
    view._stage_prompt_draft("unsaved prompt")
    view._custom_vocab_tag_editor._input_field.value = "unsubmitted vocabulary"
    emitted: list[str] = []
    view.on_settings_changed = lambda _settings: emitted.append("settings")
    view.on_providers_changed = lambda: emitted.append("providers")
    canonical = _vnext(
        model=TranslationModel.GPT_6_LUNA.value,
        connection=TranslationConnection.OFFICIAL_BYOK.value,
        stt_provider=STTProviderName.SONIOX.value,
        peer_stt_provider=STTProviderName.LOCAL_QWEN_GPU.value,
        source_language="ja",
        target_language="fr",
        peer_source_language="de",
        peer_target_language="ko",
        peer_source_mode="auto",
        custom_terms={"en": ["existing"], "ja": ["osc-term"]},
        custom_vocabulary_enabled=True,
    )
    canonical = replace(
        canonical,
        intent=replace(
            canonical.intent,
            languages=replace(
                canonical.intent.languages,
                secondary_source_language="en",
                secondary_target_language="en",
            ),
            osc=replace(
                canonical.intent.osc,
                vrc_mic_intercept=True,
                chatbox_include_source=False,
            ),
        ),
    )
    canonical_state = state_from_settings(
        canonical,
        peer_capture=True,
        captions=True,
    )
    assert canonical_state.self_secondary_source_language == "en"
    assert canonical_state.self_secondary_target_language == "en"

    view.project_osc_control_state(
        osc_control_presentation_state(
            "PuriPuly_MuteSync",
            settings=canonical,
            canonical_state=canonical_state,
        )
    )

    assert view._provider_draft is not None
    assert view._provider_draft.translation.model == TranslationModel.LOCAL_LLM
    assert view._provider_draft.translation.connection == TranslationConnection.OLLAMA

    controls: tuple[OscControlPresentationName, ...] = (
        "PuriPuly_Talk",
        "PuriPuly_Trans",
        "PuriPuly_Listen",
        "PuriPuly_Captions",
        "PuriPuly_PeerAuto",
        "PuriPuly_ChatboxSource",
        "PuriPuly_SelfSrcLang",
        "PuriPuly_SelfSrcLang2",
        "PuriPuly_SelfDstLang",
        "PuriPuly_SelfDstLang2",
        "PuriPuly_PeerSrcLang",
        "PuriPuly_PeerDstLang",
        "PuriPuly_SelfASR",
        "PuriPuly_PeerASR",
        "PuriPuly_Translator",
    )
    for control in controls:
        view.project_osc_control_state(
            osc_control_presentation_state(
                control,
                settings=canonical,
                canonical_state=canonical_state,
            )
        )

    for projected in (view._provider_snapshot, view._provider_draft):
        assert projected is not None
        assert projected.stt_provider == STTProviderName.SONIOX
        assert projected.peer_stt_provider == STTProviderName.LOCAL_QWEN_GPU
        assert projected.custom_stt_mode == canonical.intent.stt.custom.mode
        assert projected.custom_stt_compatibility == canonical.intent.stt.custom.compatibility
        assert projected.llm_provider == LLMProviderName.OPENAI
        assert projected.translation.model == TranslationModel.GPT_6_LUNA
        assert projected.translation.connection == TranslationConnection.OFFICIAL_BYOK
    assert view._provider_draft is not None
    assert (
        view._provider_draft.custom_stt_endpoint == "https://draft.invalid/v1/audio/transcriptions"
    )
    assert view._prompt_snapshot is not None
    assert view._prompt_snapshot.source_language == "ja"
    assert view._prompt_snapshot.custom_vocabulary_terms == ("osc-term",)
    assert view._prompt_snapshot.custom_vocabulary_other_languages_have_terms is True
    assert view._prompt_editor.value == "unsaved prompt"
    assert view._provider_edits[SystemPromptEdit] == SystemPromptEdit("unsaved prompt")
    assert view._provider_edits[CustomSttEndpointEdit].endpoint == (
        "https://draft.invalid/v1/audio/transcriptions"
    )
    assert view._provider_edits[TranslationSelectionEdit].selection.model == (
        TranslationModel.GPT_6_LUNA
    )
    assert view._custom_vocab_tag_editor._terms == ["osc-term"]
    assert view._custom_vocab_tag_editor._input_field.value == "unsubmitted vocabulary"
    assert view._vrc_mic_text.content.value == t("settings.vrc_mic.on")
    assert view._chatbox_source_text.content.value == t("settings.chatbox_source.off")
    assert view._custom_vocab_card.visible
    assert emitted == []


def test_settings_rejects_malformed_osc_ports_without_mutating_snapshot() -> None:
    view = settings_view.SettingsView.__new__(settings_view.SettingsView)
    _provider, general, _prompt, _overlay = settings_view_surface_snapshots(AppSettingsVNext())
    view._general_snapshot = general

    view._on_osc_connection_selected("manual", "invalid", "9001")
    view._on_osc_connection_selected("manual", "9000", object())

    assert view._general_snapshot == general


def test_cpu_stt_picker_uses_only_the_model_name_for_gigaam_and_keeps_cpu_auto_selectable(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _store = _make_settings_view(monkeypatch, settings_events)

    gigaam = view._stt_option_item(STTProviderName.LOCAL_GIGAAM)
    assert gigaam.description == ""

    cpu_auto = view._stt_option_item(STTProviderName.LOCAL_CPU_AUTO)
    assert cpu_auto.disabled is False
    assert cpu_auto.description == t("provider.local_cpu_auto.description")


def test_telemetry_card_loads_state_and_toggles_enabled(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _store = _make_settings_view(monkeypatch, settings_events)
    attach_dummy_page(monkeypatch, view)
    settings = _vnext(telemetry_last_sent="2026-07-03")
    calls: list[bool] = []
    view.on_telemetry_enabled_change = calls.append
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._telemetry_enabled_text.content.value == t("settings.telemetry.state.on")
    view._on_telemetry_enabled_click(None)
    assert calls[-1] is False
    assert view._general_snapshot.telemetry_enabled is False
    assert settings.intent.telemetry.enabled is True
    assert settings.state.telemetry.last_sent_date_utc == "2026-07-03"

    view._on_telemetry_enabled_click(None)
    assert calls[-1] is True
    assert view._general_snapshot.telemetry_enabled is True


def test_telemetry_card_uses_callback_instead_of_send(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _store = _make_settings_view(monkeypatch, settings_events)
    attach_dummy_page(monkeypatch, view)
    settings_events.load(view, AppSettingsVNext(), config_path=Path("settings.json"))
    calls: list[bool] = []
    view.on_telemetry_enabled_change = calls.append

    view._on_telemetry_enabled_click(None)

    assert calls == [False]
    assert not hasattr(view, "telemetry_client")


def _enum_value(value: object) -> str:
    return str(getattr(value, "value", value))


def _verified_entry(provider: str) -> ProviderVerificationEntry:
    secret_key = "alibaba_api_key" if provider.startswith("alibaba_") else f"{provider}_api_key"
    return ProviderVerificationEntry(
        status="verified",
        provider=provider,
        secret_key=secret_key,
        secret_fingerprint="sha256:test",
        verifier_context={"flow": "test"},
        verifier_evidence={"source": "test"},
    )


def _vnext(
    settings: AppSettingsVNext | None = None,
    *,
    llm: str | None = None,
    model: str | None = None,
    connection: str | None = None,
    openrouter_source: str | None = None,
    openrouter_alias: str | None = None,
    stt_provider: str | None = None,
    peer_stt_provider: str | None = None,
    cloud_free_tier_providers: list[str] | None = None,
    source_language: str | None = None,
    target_language: str | None = None,
    peer_source_language: str | None = None,
    peer_target_language: str | None = None,
    peer_source_mode: str | None = None,
    peer_expected_languages: list[str] | None = None,
    qwen_region: str | None = None,
    custom_terms: dict[str, list[str]] | None = None,
    custom_vocabulary_enabled: bool | None = None,
    gpu_device_id: str | None = None,
    input_device: str | None = None,
    input_host_api: str | None = None,
    desktop_output_device: str | None = None,
    system_prompt: str | None = None,
    local_llm: LocalLLMIntent | None = None,
    connection_history: dict[str, str] | None = None,
    managed_credential_ref: str | None = None,
    verified_hardware_hash: str | None = None,
    verified_hardware_hash_salt_version: int | None = None,
    verified_providers: tuple[str, ...] | None = None,
    telemetry_last_sent: str | None = None,
    overlay_target: str | None = None,
    overlay_size_preset: str | None = None,
    overlay_locked: bool | None = None,
    overlay_background_alpha: float | None = None,
    overlay_swap_captions: bool | None = None,
    overlay_distance: float | None = None,
    overlay_offset_x: float | None = None,
    overlay_offset_y: float | None = None,
    overlay_anchor: str | None = None,
    overlay_text_scale: float | None = None,
    overlay_pos_x: int | float | None = None,
    overlay_pos_y: int | float | None = None,
    locale: str | None = None,
    vrc_mic_intercept: bool | None = None,
) -> AppSettingsVNext:
    current = AppSettingsVNext() if settings is None else settings
    llm = None if llm is None else _enum_value(llm)
    model = None if model is None else _enum_value(model)
    connection = None if connection is None else _enum_value(connection)
    openrouter_source = None if openrouter_source is None else _enum_value(openrouter_source)
    openrouter_alias = None if openrouter_alias is None else _enum_value(openrouter_alias)
    stt_provider = None if stt_provider is None else _enum_value(stt_provider)
    peer_stt_provider = None if peer_stt_provider is None else _enum_value(peer_stt_provider)
    qwen_region = None if qwen_region is None else _enum_value(qwen_region)
    translation = current.intent.translation
    apply_llm_defaults = llm is not None and model is None and connection is None
    if apply_llm_defaults and llm == "openai":
        model = model or "gpt_6_luna"
        connection = connection or "official_byok"
    elif apply_llm_defaults and llm == "qwen":
        model = model or "qwen38_flash"
        connection = connection or "official_byok"
    elif apply_llm_defaults and llm == "deepseek":
        model = model or "deepseek_v4_flash_41"
        connection = connection or "official_byok"
    elif apply_llm_defaults and llm == "local_llm":
        model = model or "local_llm"
        connection = connection or "ollama"
    elif apply_llm_defaults and llm == "openrouter":
        if openrouter_source == "managed":
            model = model or "gemma4_26b_31b"
            connection = connection or "managed"
        else:
            model = model or "gemma4_26b_31b"
            connection = connection or "openrouter"
    elif apply_llm_defaults and llm == "managed_gemma":
        model = model or "managed_gemma"
        connection = connection or "cpu"
    if model is not None or connection is not None:
        translation = replace(
            translation,
            model=model or translation.model,
            connection=connection or translation.connection,
        )
    if openrouter_source is not None:
        translation = replace(translation, openrouter_selected_source=openrouter_source)
    if openrouter_alias is not None:
        translation = replace(translation, openrouter_selection_alias=openrouter_alias)
    if connection_history is not None:
        translation = replace(
            translation,
            connection_history={
                _enum_value(key): _enum_value(value) for key, value in connection_history.items()
            },
        )
    if qwen_region is not None:
        translation = replace(
            translation,
            qwen=replace(translation.qwen, region=qwen_region),
        )
    stt = current.intent.stt
    if stt_provider is not None:
        stt = replace(stt, provider=stt_provider)
    if cloud_free_tier_providers is not None:
        stt = replace(stt, cloud_free_tier_providers=cloud_free_tier_providers)
    if custom_terms is not None:
        stt = replace(stt, custom_terms=custom_terms)
    if custom_vocabulary_enabled is not None:
        stt = replace(stt, custom_vocabulary_enabled=custom_vocabulary_enabled)
    if gpu_device_id is not None:
        stt = replace(stt, gpu_device_id=gpu_device_id)
    peer_stt = current.intent.peer_stt
    if peer_stt_provider is not None:
        peer_stt = replace(peer_stt, provider=peer_stt_provider)
    languages = current.intent.languages
    if source_language is not None:
        languages = replace(languages, source_language=source_language)
    if target_language is not None:
        languages = replace(languages, target_language=target_language)
    if peer_source_language is not None:
        languages = replace(languages, peer_source_language=peer_source_language)
    if peer_target_language is not None:
        languages = replace(languages, peer_target_language=peer_target_language)
    if peer_source_mode is not None:
        languages = replace(languages, peer_source_mode=peer_source_mode)
    if peer_expected_languages is not None:
        languages = replace(languages, peer_expected_languages=peer_expected_languages)
    audio = current.intent.audio
    if input_device is not None:
        audio = replace(audio, input_device=input_device)
    if input_host_api is not None:
        audio = replace(audio, input_host_api=input_host_api)
    desktop_audio = current.intent.desktop_audio
    if desktop_output_device is not None:
        desktop_audio = replace(desktop_audio, output_device=desktop_output_device)
    prompts = current.intent.prompts
    if system_prompt is not None:
        prompts = replace(prompts, system_prompt_override=system_prompt)
    overlay = current.intent.overlay
    if overlay_target is not None:
        overlay = replace(overlay, target=overlay_target)
    calibration = overlay.calibration
    if overlay_distance is not None:
        calibration = replace(calibration, distance=overlay_distance)
    if overlay_offset_x is not None:
        calibration = replace(calibration, offset_x=overlay_offset_x)
    if overlay_offset_y is not None:
        calibration = replace(calibration, offset_y=overlay_offset_y)
    if overlay_anchor is not None:
        calibration = replace(calibration, anchor=overlay_anchor)
    if overlay_text_scale is not None:
        calibration = replace(calibration, text_scale=overlay_text_scale)
    if calibration is not overlay.calibration:
        overlay = replace(overlay, calibration=calibration)
    desktop = overlay.desktop_flet
    if overlay_size_preset is not None:
        desktop = replace(desktop, size_preset=overlay_size_preset)
    if overlay_swap_captions is not None:
        desktop = replace(desktop, swap_caption_languages=overlay_swap_captions)
    if overlay_background_alpha is not None:
        desktop = replace(
            desktop,
            visual=replace(desktop.visual, background_alpha=overlay_background_alpha),
        )
    if overlay_pos_x is not None or overlay_pos_y is not None:
        desktop = replace(
            desktop,
            position=replace(
                desktop.position,
                x=desktop.position.x if overlay_pos_x is None else overlay_pos_x,
                y=desktop.position.y if overlay_pos_y is None else overlay_pos_y,
            ),
        )
    if desktop is not overlay.desktop_flet:
        overlay = replace(overlay, desktop_flet=desktop)
    local = current.intent.local_llm if local_llm is None else local_llm
    state = current.state
    managed = state.managed_connection
    if (
        managed_credential_ref is not None
        or verified_hardware_hash is not None
        or verified_hardware_hash_salt_version is not None
    ):
        managed = replace(
            managed,
            active_managed_credential_ref=(
                managed.active_managed_credential_ref
                if managed_credential_ref is None
                else managed_credential_ref
            ),
            verified_hardware_hash=(
                managed.verified_hardware_hash
                if verified_hardware_hash is None
                else verified_hardware_hash
            ),
            verified_hardware_hash_salt_version=(
                managed.verified_hardware_hash_salt_version
                if verified_hardware_hash_salt_version is None
                else verified_hardware_hash_salt_version
            ),
        )
        state = replace(state, managed_connection=managed)
    if telemetry_last_sent is not None:
        state = replace(
            state,
            telemetry=replace(state.telemetry, last_sent_date_utc=telemetry_last_sent),
        )
    if verified_providers:
        state = replace(
            state,
            provider_verification=replace(
                state.provider_verification,
                **{name: _verified_entry(name) for name in verified_providers},
            ),
        )
    ui = current.intent.ui
    if locale is not None:
        ui = replace(ui, locale=locale)
    osc = current.intent.osc
    if vrc_mic_intercept is not None:
        osc = replace(osc, vrc_mic_intercept=vrc_mic_intercept)
    current = replace(
        current,
        intent=replace(
            current.intent,
            translation=translation,
            stt=stt,
            peer_stt=peer_stt,
            languages=languages,
            audio=audio,
            desktop_audio=desktop_audio,
            prompts=prompts,
            local_llm=local,
            overlay=overlay,
            ui=ui,
            osc=osc,
        ),
        state=state,
    )
    return materialize_canonical_translation_settings(current)


def _make_llm_selection_view(
    monkeypatch: pytest.MonkeyPatch,
    settings_events,
    settings: AppSettingsVNext,
) -> settings_view.SettingsView:
    monkeypatch.setattr(ft.Control, "update", lambda self: None)
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    return view


def _row_cards(container: ft.Container) -> list[ft.Control]:
    return list(container.content.controls)


def _subtab_controls(view: settings_view.SettingsView, key: str) -> list[ft.Control]:
    return list(view._settings_subtab_shell.body_by_key[key].content.controls)


def _layout_cards(control: ft.Control) -> list[ft.Control]:
    content = getattr(control, "content", None)
    if isinstance(content, ft.Row):
        return list(content.controls)
    if _card_title(control) is not None:
        return [control]
    return []


def _full_width_cards(view: settings_view.SettingsView) -> list[ft.Control]:
    return [*_subtab_controls(view, "api"), *_subtab_controls(view, "general")]


def _overlay_tab_cards(view: settings_view.SettingsView) -> list[ft.Control]:
    cards: list[ft.Control] = []
    for control in _subtab_controls(view, "overlay"):
        if getattr(control, "visible", True) is False:
            continue
        for card in _layout_cards(control):
            try:
                title = _card_title(card)
            except Exception:
                continue
            if title is not None:
                cards.append(card)
    return cards


def _wrapped_card_column(card: ft.Control) -> ft.Control:
    content = card.content.content
    if isinstance(content, ft.Stack):
        for control in content.controls:
            if isinstance(control, ft.TransparentPointer):
                return control.content
    return content


def _card_title(card: ft.Control) -> str | None:
    if isinstance(card, ft.Switch):
        return card.label
    if isinstance(card, ft.Column) and not hasattr(card, "content"):
        titles = [title for control in card.controls if (title := _card_title(control)) is not None]
        return titles[0] if titles else None
    column = _wrapped_card_column(card)
    controls = getattr(column, "controls", None)
    if not controls:
        return None
    title = column.controls[0]
    if isinstance(title, ft.Text):
        return title.value
    if isinstance(title, ft.Row):
        for child in title.controls:
            if isinstance(child, ft.Text) and child.value:
                return child.value
    return None


def _general_tab_card_titles(view: settings_view.SettingsView) -> list[str]:
    titles: list[str] = []
    for row in _subtab_controls(view, "general"):
        titles.extend(
            title for card in _layout_cards(row) if (title := _card_title(card)) is not None
        )
    return titles


def _api_tab_card_titles(view: settings_view.SettingsView) -> list[str]:
    titles: list[str] = []
    for row in _subtab_controls(view, "api"):
        titles.extend(
            title for card in _layout_cards(row) if (title := _card_title(card)) is not None
        )
    return titles


def _general_tab_card(view: settings_view.SettingsView, title: str) -> ft.Control:
    for row in _subtab_controls(view, "general"):
        for card in _layout_cards(row):
            if _card_title(card) == title:
                return card
    raise AssertionError(f"General tab card not found: {title}")


def _api_tab_card(view: settings_view.SettingsView, title: str) -> ft.Control:
    for row in _subtab_controls(view, "api"):
        for card in _layout_cards(row):
            if _card_title(card) == title:
                if isinstance(card, ft.Column):
                    return next(
                        control for control in card.controls if _card_title(control) == title
                    )
                return card
    raise AssertionError(f"API tab card not found: {title}")


def _row_card_titles(control: ft.Control) -> list[str]:
    return [title for card in _layout_cards(control) if (title := _card_title(card)) is not None]


def _full_width_card(view: settings_view.SettingsView, title: str) -> ft.Control:
    for card in _full_width_cards(view):
        try:
            card_title = _card_title(card)
        except Exception:
            continue
        if card_title == title:
            return card
    raise AssertionError(f"settings card not found: {title}")


def _overlay_tab_card_titles(view: settings_view.SettingsView) -> list[str]:
    titles: list[str] = []
    for card in _overlay_tab_cards(view):
        if (title := _card_title(card)) is not None:
            titles.append(title)
    return titles


def _overlay_tab_card(view: settings_view.SettingsView, title: str) -> ft.Control:
    for card in _overlay_tab_cards(view):
        if _card_title(card) == title:
            return card
    raise AssertionError(f"overlay tab card not found: {title}")


def _iter_control_tree(control: ft.Control, *, visible_only: bool = False):
    if visible_only and not control.visible:
        return
    yield control
    content = getattr(control, "content", None)
    if content is not None:
        yield from _iter_control_tree(content, visible_only=visible_only)
    controls = getattr(control, "controls", None) or []
    for child in controls:
        yield from _iter_control_tree(child, visible_only=visible_only)


def _control_labels(control: ft.Control) -> list[str]:
    labels: list[str] = []
    for node in _iter_control_tree(control):
        if isinstance(node, ft.Text) and node.value:
            labels.append(node.value)
        elif isinstance(node, ft.TextField) and node.label:
            labels.append(node.label)
        elif isinstance(node, ft.TextButton) and node.content:
            labels.append(node.content)
    return labels


def _tree_contains_control(root: ft.Control, target: ft.Control) -> bool:
    return any(node is target for node in _iter_control_tree(root))


def _control_tooltips(control: ft.Control) -> list[str]:
    return [
        tooltip
        for node in _iter_control_tree(control)
        if (tooltip := getattr(node, "tooltip", None))
    ]


def _custom_vocab_chip_terms(view: settings_view.SettingsView) -> list[str]:
    return [
        str(getattr(chip, "data", ""))
        for chip in view._custom_vocab_tag_editor._chips_wrap.controls  # noqa: SLF001
    ]


def _button_style_value(
    button: ft.TextButton,
    attribute: str,
    state: ft.ControlState = ft.ControlState.DEFAULT,
):
    return getattr(button.style, attribute)[state]


def _subtab_label(button: ft.Control) -> ft.Text:
    if isinstance(button, ft.Container) and isinstance(button.content, ft.Text):
        return button.content
    raise AssertionError(f"Expected subtab container label, got {type(button)!r}")


def _subtab_text_color(button: ft.Control) -> str | None:
    if isinstance(button, ft.TextButton):
        return _button_style_value(button, "color")
    return _subtab_label(button).color


def _container_text_size(control: ft.Container) -> int | None:
    if not isinstance(control.content, ft.Text):
        raise AssertionError(
            f"Expected container-backed text control, got {type(control.content)!r}"
        )
    return control.content.size


def test_peer_language_card_removed_from_general_tab(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    general_titles = _general_tab_card_titles(view)
    api_titles = _api_tab_card_titles(view)
    general_labels: list[str] = []
    api_labels: list[str] = []
    for row in _subtab_controls(view, "general"):
        general_labels.extend(_control_labels(row))
    for row in _subtab_controls(view, "api"):
        api_labels.extend(_control_labels(row))

    assert t("settings.peer_language") not in general_titles
    assert t("settings.section.peer_stt") not in general_titles
    assert t("settings.section.peer_stt") in api_titles
    assert t("settings.peer_language.source") not in general_labels
    assert t("settings.peer_language.target") not in general_labels


def test_load_from_settings_peer_stt_card_has_no_peer_subsetting_controls(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(peer_stt_provider="qwen_audio")

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    peer_card = _api_tab_card(view, t("settings.section.peer_stt"))
    labels = _control_labels(peer_card)

    assert t("settings.peer_qwen_region") not in labels
    assert t("settings.peer_qwen_model") not in labels
    assert t("settings.peer_soniox_model") not in labels


def test_clipboard_auto_translate_click_toggles_immediately_without_modal(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _store = _make_settings_view(monkeypatch, settings_events)
    settings = AppSettingsVNext()
    emitted: list[AppSettingsVNext] = []
    settings_events.on_change = emitted.append

    settings_events.load(view, settings, config_path=Path("settings.json"))
    view._on_clipboard_auto_translate_click(None)

    assert settings_events.settings.intent.clipboard.auto_translate_enabled is True
    assert view._clipboard_auto_translate_text.content.value == t(
        "settings.clipboard_auto_translate.on"
    )
    assert emitted[-1].intent.clipboard.auto_translate_enabled is True

    view._on_clipboard_auto_translate_click(None)

    assert settings_events.settings.intent.clipboard.auto_translate_enabled is False
    assert view._clipboard_auto_translate_text.content.value == t(
        "settings.clipboard_auto_translate.off"
    )
    assert emitted[-1].intent.clipboard.auto_translate_enabled is False


def test_load_from_settings_uses_system_prompt_when_provider_prompt_missing(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="openai", system_prompt="LEGACY PROMPT")

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._prompt_editor.value == "LEGACY PROMPT"


def test_load_from_settings_uses_default_prompt_when_all_empty(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="qwen", system_prompt="")

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert bool(view._prompt_editor.value.strip())
    assert settings_events.settings.intent.prompts.system_prompt_override is None


def test_load_secrets_failure_is_ignored(monkeypatch: pytest.MonkeyPatch, settings_events) -> None:
    settings = AppSettingsVNext()
    basic_messages: list[str] = []

    monkeypatch.setattr(settings_view.SettingsView, "update", lambda self: None)

    def raise_store():
        raise RuntimeError("boom")

    view = settings_view.SettingsView()
    view._settings_secrets = SettingsSecretsOwner(secret_store_factory=raise_store)
    view.runtime_log_basic = lambda message, *, level=logging.INFO: basic_messages.append(message)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._gemini_key.value == ""
    assert view._deepgram_key.value == ""
    assert view._soniox_key.value == ""
    assert len(basic_messages) == 1
    assert "boom" not in repr(basic_messages)


def test_restore_api_key_icons_sets_idle_success_error(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(verified_providers=("deepgram",))

    view, _ = _make_settings_view(monkeypatch, settings_events)
    view._deepgram_key.value = "deepgram-secret"
    view._gemini_key.value = "google-secret"
    view._soniox_key.value = ""
    view._alibaba_key_beijing.value = ""
    view._alibaba_key_singapore.value = ""

    provider, _general, _prompt, _overlay = settings_view_surface_snapshots(_vnext(settings))
    view._restore_api_key_icons(provider)

    assert view._deepgram_key._current_status == "success"
    assert view._deepgram_key._last_verified_hash
    assert view._gemini_key._current_status == "error"
    assert view._soniox_key._current_status == "idle"


def test_update_api_visibility_tracks_provider_and_region(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(
        llm="openai",
        stt_provider="qwen_audio",
        qwen_region=QwenRegion.BEIJING.value,
    )

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._update_api_visibility()

    assert view._qwen_region_btn.visible is True
    assert view._alibaba_key_beijing.visible is True
    assert view._alibaba_key_singapore.visible is False

    settings = _vnext(
        llm="qwen",
        stt_provider="qwen_audio",
        qwen_region=QwenRegion.SINGAPORE.value,
    )
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view._update_api_visibility()

    assert view._alibaba_key_beijing.visible is False
    assert view._alibaba_key_singapore.visible is True


def test_soniox_result_after_provider_hide_and_show_updates_without_motion(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    local_provider = STTProviderName.LOCAL_COHERE_NANO
    settings = _vnext(stt_provider=STTProviderName.SONIOX, peer_stt_provider=local_provider)
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    page = LoopPage()
    field = view._soniox_key
    icon = field._status_icon
    for control in (field, field._text_field, icon):
        Mount(monkeypatch, control, page)

    async def verify(provider: str, _key: str) -> ProviderCredentialVerificationOutcome:
        view._on_stt_selected(local_provider.value)
        assert not field.visible
        view._on_stt_selected(STTProviderName.SONIOX.value)
        assert field.visible
        return ProviderCredentialVerificationOutcome(status="verified", provider=provider)

    view.on_verify_api_key = verify
    try:
        assert field.visible
        field.value = "synthetic-key"
        page.loop.run_until_complete(field.controller.verify_direct(field.value))

        assert icon.icon == ft.Icons.CHECK_CIRCLE_ROUNDED
        assert icon.scale == 1.0
        assert not motion.is_animating(icon)
    finally:
        page.loop.close()


def test_update_api_visibility_shows_openrouter_key(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    monkeypatch.delenv("PURIPULY_HEART_OPENROUTER_LEGACY_CONNECT", raising=False)
    settings = _vnext(
        llm="openrouter",
        openrouter_source="byok",
        openrouter_alias=OpenRouterSelectionAlias.GEMMA4_26B_31B_BYOK.value,
    )

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._update_api_visibility()

    assert view._alibaba_key_beijing.visible is False
    assert view._alibaba_key_singapore.visible is False
    assert view._openrouter_key.visible is True
    assert view._openrouter_pkce_button_row.visible is True
    assert view._translation_connection_row.visible is True


def test_update_api_visibility_shows_deepseek_key(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(
        llm="deepseek",
        model=TranslationModel.DEEPSEEK_V4_FLASH_41.value,
        connection=TranslationConnection.OFFICIAL_BYOK.value,
    )

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._update_api_visibility()

    assert view._openrouter_key.visible is False
    assert view._deepseek_key.visible is True
    assert view._alibaba_key_beijing.visible is False
    assert view._alibaba_key_singapore.visible is False


def test_update_api_visibility_hides_openrouter_key_for_managed_trial(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(
        llm="openrouter",
        openrouter_source="managed",
    )

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._update_api_visibility()

    assert view._openrouter_key.visible is False
    assert view._openrouter_pkce_button_row.visible is False
    assert view._managed_trial_usage_bar.visible is True
    assert view._translation_connection_row.visible is True


def test_load_from_settings_shows_managed_usage_bar_in_managed_key_card(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(
        llm="openrouter",
        openrouter_source="managed",
    )

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._managed_key_card not in view._api_keys_column.controls
    assert view._managed_key_card in _subtab_controls(view, "api")
    assert view._managed_trial_usage_bar not in view._api_keys_column.controls
    assert _tree_contains_control(view._managed_key_card, view._managed_trial_usage_bar)
    assert view._managed_key_card.visible is True
    assert view._managed_trial_usage_bar.visible is True
    assert view._openrouter_key.visible is False
    assert view._openrouter_pkce_button_row.visible is False


@pytest.mark.parametrize(
    (
        "model",
        "connection",
        "selected_source",
        "active_ref",
        "expected_visible",
    ),
    [
        (
            TranslationModel.GEMMA4_26B_31B,
            TranslationConnection.MANAGED,
            OpenRouterCredentialSource.MANAGED,
            None,
            True,
        ),
        (
            TranslationModel.DEEPSEEK_V4_FLASH_41,
            TranslationConnection.MANAGED_CHINA,
            OpenRouterCredentialSource.MANAGED,
            None,
            True,
        ),
        (
            TranslationModel.GEMMA4_26B_31B,
            TranslationConnection.OPENROUTER,
            OpenRouterCredentialSource.BYOK,
            "managed-ref",
            False,
        ),
    ],
)
def test_managed_key_card_visibility_follows_translation_connection(
    monkeypatch: pytest.MonkeyPatch,
    model: TranslationModel,
    connection: TranslationConnection,
    selected_source: OpenRouterCredentialSource,
    active_ref: str | None,
    expected_visible: bool,
    settings_events,
) -> None:
    settings = _vnext(
        llm="openrouter",
        model=_enum_value(model),
        connection=_enum_value(connection),
        openrouter_source=_enum_value(selected_source),
        connection_history={_enum_value(model): _enum_value(connection)},
        managed_credential_ref=active_ref,
    )

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._managed_key_card.visible is expected_visible


def test_set_managed_trial_usage_state_tracks_visible_and_remaining_percent(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="openrouter", openrouter_source="managed")

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view.set_managed_trial_usage_state(visible=True, remaining_percent=71)

    assert view.managed_trial_usage_state == {
        "visible": True,
        "remaining_percent": 71,
    }
    assert view._managed_trial_usage_bar.visible is True
    assert view._managed_trial_usage_bar.percent == 71

    view.set_managed_trial_usage_state(visible=False, remaining_percent=12)

    assert view.managed_trial_usage_state == {
        "visible": False,
        "remaining_percent": None,
    }
    assert view._managed_trial_usage_bar.visible is True
    assert view._managed_trial_usage_bar.percent is None


def test_set_managed_key_state_updates_card_controls_and_api_section_repaint(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="openrouter", openrouter_source="managed")

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    attach_dummy_page(monkeypatch, view)
    updates: list[str] = []
    mounted_page = object()
    view._managed_key_card = SimpleNamespace(
        visible=False,
        page=mounted_page,
        update=lambda: updates.append("managed_key_card"),
    )
    view._api_keys_column = SimpleNamespace(
        controls=view._api_keys_column.controls,
        page=mounted_page,
        update=lambda: updates.append("api_keys_column"),
    )

    view.set_managed_key_state(
        visible=True,
        remaining_percent=64,
    )

    assert view._managed_key_card.visible is True
    assert view._managed_trial_usage_bar.visible is True
    assert view._managed_trial_usage_bar.percent == 64
    assert "api_keys_column" in updates


def test_set_managed_key_state_hides_card_for_openrouter_connection(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, llm=LLMProviderName.OPENROUTER)
    settings = _vnext(settings, connection=TranslationConnection.OPENROUTER)
    settings = _vnext(
        settings,
        connection_history={
            **settings.intent.translation.connection_history,
            TranslationModel.GEMMA4_26B_31B.value: TranslationConnection.OPENROUTER,
        },
    )
    settings = _vnext(settings, openrouter_source=OpenRouterCredentialSource.BYOK)

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    attach_dummy_page(monkeypatch, view)

    view.set_managed_key_state(
        visible=True,
        remaining_percent=64,
    )

    assert view._managed_key_card.visible is False
    assert view._managed_trial_usage_bar.visible is False
    assert view._managed_trial_usage_bar.percent is None


def test_set_managed_key_state_keeps_card_visible_for_managed_connection_when_usage_hidden(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, llm=LLMProviderName.OPENROUTER)
    settings = _vnext(settings, connection=TranslationConnection.MANAGED)
    settings = _vnext(
        settings,
        connection_history={
            **settings.intent.translation.connection_history,
            TranslationModel.GEMMA4_26B_31B.value: TranslationConnection.MANAGED,
        },
    )
    settings = _vnext(settings, openrouter_source=OpenRouterCredentialSource.MANAGED)

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)

    view.set_managed_key_state(
        visible=False,
        remaining_percent=64,
    )

    assert view._managed_key_card.visible is True
    assert view._managed_trial_usage_bar.visible is True
    assert view._managed_trial_usage_bar.percent is None


@pytest.mark.parametrize(
    (
        "initial_connection",
        "initial_source",
        "initial_alias",
        "selected_connection",
        "expected_visible",
    ),
    [
        (
            TranslationConnection.OPENROUTER,
            OpenRouterCredentialSource.BYOK,
            OpenRouterSelectionAlias.GEMMA4_26B_31B_BYOK,
            TranslationConnection.MANAGED,
            True,
        ),
        (
            TranslationConnection.MANAGED,
            OpenRouterCredentialSource.MANAGED,
            OpenRouterSelectionAlias.GEMMA4_26B_31B_MANAGED,
            TranslationConnection.OPENROUTER,
            False,
        ),
    ],
)
def test_translation_connection_selected_repaints_managed_key_card_immediately(
    monkeypatch: pytest.MonkeyPatch,
    initial_connection: TranslationConnection,
    initial_source: OpenRouterCredentialSource,
    initial_alias: OpenRouterSelectionAlias,
    selected_connection: TranslationConnection,
    expected_visible: bool,
    settings_events,
) -> None:
    settings = _vnext(
        llm="openrouter",
        model=TranslationModel.GEMMA4_26B_31B,
        connection=initial_connection,
        openrouter_source=initial_source,
        openrouter_alias=initial_alias,
        connection_history={TranslationModel.GEMMA4_26B_31B.value: initial_connection},
    )
    view = _make_llm_selection_view(monkeypatch, settings_events, settings)
    updates: list[str] = []
    mounted_page = object()
    view._managed_key_card = SimpleNamespace(
        visible=initial_connection == TranslationConnection.MANAGED,
        page=mounted_page,
        update=lambda: updates.append("managed_key_card"),
    )
    view._api_keys_column = SimpleNamespace(
        controls=view._api_keys_column.controls,
        page=mounted_page,
        update=lambda: updates.append("api_keys_column"),
    )
    view._settings_subtab_shell = SimpleNamespace(
        body_by_key={
            "api": SimpleNamespace(
                page=mounted_page,
                update=lambda: updates.append("api_body"),
            )
        }
    )
    attach_dummy_page(monkeypatch, view)

    view._on_translation_connection_selected(selected_connection.value)

    assert view._managed_key_card.visible is expected_visible
    assert "managed_key_card" in updates
    assert "api_body" in updates


def test_update_api_visibility_treats_peer_cohere_nano_as_local_provider(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, stt_provider=STTProviderName.LOCAL_COHERE_NANO)
    settings = _vnext(settings, peer_stt_provider=STTProviderName.LOCAL_COHERE_NANO)
    settings = _vnext(settings, llm=LLMProviderName.OPENAI)

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._update_api_visibility()

    assert view._deepgram_key.visible is False
    assert view._soniox_key.visible is False
    assert view._qwen_region_btn.visible is False
    assert view._alibaba_key_beijing.visible is False
    assert view._alibaba_key_singapore.visible is False


def test_deepseek_connection_selection_controls_api_key_visibility(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    monkeypatch.delenv("PURIPULY_HEART_OPENROUTER_LEGACY_CONNECT", raising=False)
    settings = _vnext(
        llm="openai",
        model=TranslationModel.GPT_6_LUNA.value,
        connection=TranslationConnection.OFFICIAL_BYOK.value,
    )

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)

    view._on_llm_selected(TranslationModel.DEEPSEEK_V4_FLASH_41.value)
    assert view._managed_trial_usage_bar.visible is True
    assert view._openrouter_key.visible is False
    assert view._deepseek_key.visible is False

    view._on_translation_connection_selected(TranslationConnection.OPENROUTER.value)
    assert view._managed_trial_usage_bar.visible is False
    assert view._openrouter_key.visible is True
    assert view._deepseek_key.visible is False

    view._on_translation_connection_selected(TranslationConnection.MANAGED_CHINA.value)
    assert view._managed_trial_usage_bar.visible is True
    assert view._openrouter_key.visible is False
    assert view._deepseek_key.visible is False

    view._on_translation_connection_selected(TranslationConnection.OFFICIAL_BYOK.value)
    assert view._managed_trial_usage_bar.visible is False
    assert view._openrouter_key.visible is False
    assert view._deepseek_key.visible is True


def test_on_llm_selected_updates_to_local_llms_with_ollama_connection(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(
        llm="openai",
        model=TranslationModel.GPT_6_LUNA.value,
        connection=TranslationConnection.OFFICIAL_BYOK.value,
    )
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)

    view._on_llm_selected(TranslationModel.LOCAL_LLM.value)

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.model
        == TranslationModel.LOCAL_LLM.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == TranslationConnection.OLLAMA.value
    )
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending))
        == LLMProviderName.LOCAL_LLM.value
    )
    assert view._llm_text.content.value == t("provider.local_llms")
    assert view._translation_connection_text.content.value == t(
        "settings.translation_connection.ollama"
    )
    assert view.has_provider_changes is True


def test_managed_gemma_selection_auto_applies_and_exposes_only_cpu_gpu(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(
        settings,
        model=TranslationModel.GPT_6_LUNA,
        connection=TranslationConnection.OFFICIAL_BYOK,
    )
    settings = _vnext(settings, llm=LLMProviderName.OPENAI)
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    applies: list[bool] = []
    view.on_providers_changed = lambda: applies.append(True)

    view._on_llm_selected("managed_gemma_cpu")

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.model
        == TranslationModel.MANAGED_GEMMA.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == TranslationConnection.CPU.value
    )
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending))
        == LLMProviderName.MANAGED_GEMMA.value
    )
    assert applies == [True]
    assert view._translation_connection_row.visible is True
    assert view._translation_connection_title.value == t("settings.translation_connection")
    assert view._get_llm_display_label(view._provider_draft or view._provider_snapshot) == t(
        "provider.managed_gemma_cpu"
    )

    view._on_llm_selected("managed_gemma_gpu")

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.model
        == TranslationModel.MANAGED_GEMMA.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == TranslationConnection.GPU.value
    )
    assert applies == [True, True]
    assert view._get_llm_display_label(view._provider_draft or view._provider_snapshot) == t(
        "provider.managed_gemma_gpu"
    )

    view._on_llm_selected("managed_gemma_gpu")

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == TranslationConnection.GPU.value
    )
    assert applies == [True, True]


def test_gemma_26b_selection_applies_gpu_only_and_preserves_e4b_history(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(model="managed_gemma", connection="cpu")
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    applies: list[bool] = []
    discoveries: list[bool] = []
    view.on_providers_changed = lambda: applies.append(True)
    view.on_gpu_discovery_requested = lambda: discoveries.append(True)

    view._on_llm_selected("managed_gemma_26b")

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.model
        == "managed_gemma_26b"
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == "gpu"
    )
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending))
        == LLMProviderName.MANAGED_GEMMA.value
    )
    assert view._translation_connection_row.visible is True
    assert view._gpu_device_row.visible is True
    assert view._get_llm_modal_value(view._provider_draft) == "managed_gemma_26b"
    assert view._llm_text.content.value == t("provider.managed_gemma_26b")
    assert applies == [True]
    assert discoveries == [True]

    view._on_translation_connection_selected("cpu")
    pending = view.build_provider_apply_settings()
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.model
        == "managed_gemma_26b"
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == "gpu"
    )
    assert applies == [True]

    view._on_llm_selected("managed_gemma_cpu")
    pending = view.build_provider_apply_settings()
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.model
        == "managed_gemma"
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == "cpu"
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.connection_history["managed_gemma_26b"]
        == "gpu"
    )
    assert applies == [True, True]


def test_local_llm_visibility_shows_connection_card_with_server_api_key_field(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)

    view._update_api_visibility()

    assert view._local_llm_connection_card.visible is True
    assert view._local_llm_api_key.visible is True
    assert view._openrouter_key.visible is False
    assert view._deepseek_key.visible is False
    assert view._alibaba_key_beijing.visible is False
    assert view._alibaba_key_singapore.visible is False


def test_load_from_settings_loads_local_llm_api_key(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    store = DummySecretStore({"local_llm_api_key": "server-secret"})
    view, _ = _make_settings_view(monkeypatch, settings_events, store)

    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._local_llm_api_key.value == "server-secret"


def test_order22_live_settings_view_audio_change_emits_copied_draft(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings = _vnext(
        stt_provider="deepgram",
        peer_stt_provider="deepgram",
        input_device="Built-in Mic",
    )
    settings_events.load(view, settings, config_path=Path("settings.json"))

    emitted: list[AppSettingsVNext] = []
    settings_events.on_change = emitted.append
    view._audio_settings.microphone = "Headset Mic"

    view._on_audio_change()

    assert settings.intent.audio.input_device == "Built-in Mic"
    assert settings_events.settings is not None
    assert settings_events.settings.intent.audio.input_device == "Headset Mic"
    assert len(emitted) == 1
    assert emitted[0] is not settings
    assert emitted[0].intent.audio.input_device == "Headset Mic"


def test_load_from_settings_without_local_llm_api_key_shows_empty_field(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    store = DummySecretStore()
    view, _ = _make_settings_view(monkeypatch, settings_events, store)

    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._local_llm_api_key.value == ""


def test_load_from_settings_does_not_touch_existing_local_llm_api_key(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="openai")
    store = DummySecretStore({"local_llm_api_key": "server-secret"})
    view, _ = _make_settings_view(monkeypatch, settings_events, store)

    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert store.set_calls == []
    assert store.delete_calls == []


def test_local_llm_secret_change_trims_saves_and_requests_rebuild(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    store = DummySecretStore()
    view, _ = _make_settings_view(monkeypatch, settings_events, store)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view._config_path = Path("settings.json")
    callbacks: list[str] = []
    view.on_local_llm_secret_changed = lambda: callbacks.append("changed")

    view._on_local_llm_secret_change("local_llm_api_key", "  server-secret  ")

    assert store.set_calls == [("local_llm_api_key", "server-secret")]
    assert store.delete_calls == []
    assert callbacks == ["changed"]


def test_local_llm_secret_change_whitespace_deletes_and_requests_rebuild(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    store = DummySecretStore({"local_llm_api_key": "server-secret"})
    view, _ = _make_settings_view(monkeypatch, settings_events, store)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view._config_path = Path("settings.json")
    callbacks: list[str] = []
    view.on_local_llm_secret_changed = lambda: callbacks.append("changed")

    view._on_local_llm_secret_change("local_llm_api_key", "   ")

    assert store.set_calls == []
    assert store.delete_calls == ["local_llm_api_key"]
    assert callbacks == ["changed"]


def test_local_llm_secret_change_failure_does_not_request_rebuild(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    class FailingSecretStore(DummySecretStore):
        def set(self, key: str, value: str) -> None:
            raise RuntimeError("keyring unavailable")

    settings = _vnext(llm="local_llm")
    store = FailingSecretStore()
    view, _ = _make_settings_view(monkeypatch, settings_events, store)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view._config_path = Path("settings.json")
    snackbars: list[str] = []
    callbacks: list[str] = []
    view.show_snackbar = lambda message, _bg: snackbars.append(message)
    view.on_local_llm_secret_changed = lambda: callbacks.append("changed")

    view._on_local_llm_secret_change("local_llm_api_key", "server-secret")

    assert callbacks == []
    assert snackbars == [t("settings.local_llm.api_key.save_failed")]


def test_local_llm_secret_delete_failure_does_not_request_rebuild(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    class FailingDeleteSecretStore(DummySecretStore):
        def delete(self, key: str) -> None:
            raise RuntimeError("delete failed for server-secret")

    settings = _vnext(llm="local_llm")
    store = FailingDeleteSecretStore({"local_llm_api_key": "server-secret"})
    view, _ = _make_settings_view(monkeypatch, settings_events, store)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view._config_path = Path("settings.json")
    snackbars: list[str] = []
    callbacks: list[str] = []
    view.show_snackbar = lambda message, _bg: snackbars.append(message)
    view.on_local_llm_secret_changed = lambda: callbacks.append("changed")

    view._on_local_llm_secret_change("local_llm_api_key", "   ")

    assert callbacks == []
    assert snackbars == [t("settings.local_llm.api_key.save_failed")]


def test_local_llm_secret_failure_logs_do_not_include_secret(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, settings_events
) -> None:
    class LeakyFailureSecretStore(DummySecretStore):
        def set(self, key: str, value: str) -> None:
            raise RuntimeError(f"backend echoed {value}")

    settings = _vnext(llm="local_llm")
    store = LeakyFailureSecretStore()
    view, _ = _make_settings_view(monkeypatch, settings_events, store)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view._config_path = Path("settings.json")

    with caplog.at_level(logging.WARNING):
        view._on_local_llm_secret_change("local_llm_api_key", "server-secret")

    assert "server-secret" not in caplog.text
    assert any(record.levelno == logging.WARNING for record in caplog.records)


def test_local_llm_fields_update_provider_draft(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(
        llm="local_llm",
        model=TranslationModel.LOCAL_LLM.value,
        connection=TranslationConnection.OLLAMA.value,
    )
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)

    view._local_llm_base_url.value = "http://127.0.0.1:11434/v1/"
    view._on_local_llm_base_url_change_end(None)
    view._local_llm_model.value = "qwen2.5:7b"
    view._on_local_llm_model_change_end(None)
    view._local_llm_extra_body.value = '{"enable_thinking": false}'
    view._on_local_llm_extra_body_change_end(None)

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.local_llm.base_url
        == "http://127.0.0.1:11434/v1"
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.local_llm.model
        == "qwen2.5:7b"
    )
    assert apply_provider_intent(settings_events.settings, pending).intent.local_llm.extra_body == {
        "enable_thinking": False
    }
    assert view.has_provider_changes is True


def test_local_llm_unblurred_fields_commit_when_building_provider_apply_settings(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._local_llm_base_url.value = "http://mac-studio.local:11434/v1"
    view._local_llm_model.value = "gemma3:4b"
    view._local_llm_extra_body.value = '{"think": false}'

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.local_llm.base_url
        == "http://mac-studio.local:11434/v1"
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.local_llm.model
        == "gemma3:4b"
    )
    assert apply_provider_intent(settings_events.settings, pending).intent.local_llm.extra_body == {
        "think": False
    }


def test_local_llm_invalid_base_url_shows_error_without_saving(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._local_llm_base_url.value = "ftp://127.0.0.1:11434/v1"

    view._on_local_llm_base_url_change_end(None)

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.local_llm.base_url
        == "http://127.0.0.1:11434/v1"
    )
    assert view.has_provider_changes is False
    assert view._local_llm_base_url.value == "ftp://127.0.0.1:11434/v1"
    assert view._local_llm_base_url.error == t("settings.local_llm.base_url.invalid")


def test_local_llm_empty_model_shows_error_without_saving(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._local_llm_model.value = "   "

    view._on_local_llm_model_change_end(None)

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.local_llm.model
        == "llama3.1:8b"
    )
    assert view.has_provider_changes is False
    assert view._local_llm_model.value == "   "
    assert view._local_llm_model.error == t("settings.local_llm.model.required")


def test_local_llm_settings_survive_provider_draft_copy(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(
        llm="local_llm",
        model=TranslationModel.LOCAL_LLM.value,
        connection=TranslationConnection.OLLAMA.value,
    )
    settings = _vnext(
        settings,
        local_llm=LocalLLMIntent(
            backend=LocalLLMBackend.OLLAMA.value,
            base_url="http://127.0.0.1:11434/v1",
            model="llama3.1:8b",
            extra_body={"think": False},
        ),
    )
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)

    view._local_llm_base_url.value = "http://127.0.0.1:11434/v1"
    view._on_local_llm_base_url_change_end(None)
    view._local_llm_model.value = "qwen2.5:7b"
    view._on_local_llm_model_change_end(None)
    view._local_llm_extra_body.value = '{"enable_thinking": false}'
    view._on_local_llm_extra_body_change_end(None)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.local_llm.backend
        == LocalLLMBackend.OLLAMA.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.local_llm.base_url
        == "http://127.0.0.1:11434/v1"
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.local_llm.model
        == "qwen2.5:7b"
    )
    assert apply_provider_intent(settings_events.settings, pending).intent.local_llm.extra_body == {
        "enable_thinking": False
    }


def test_local_llm_extra_body_invalid_json_does_not_save(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._local_llm_extra_body.value = "{invalid-json"

    view._on_local_llm_extra_body_change_end(None)

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert apply_provider_intent(settings_events.settings, pending).intent.local_llm.extra_body == {
        "reasoning_effort": "none",
        "temperature": 0.6,
    }
    assert view.has_provider_changes is False
    assert view._local_llm_extra_body.value == "{invalid-json"
    assert view._local_llm_extra_body_error.visible is True
    assert view._local_llm_extra_body_error.value == t("settings.local_llm.extra_body.invalid_json")


def test_local_llm_blank_extra_body_uses_current_default(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._local_llm_extra_body.value = "  "

    view._on_local_llm_extra_body_change_end(None)

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert apply_provider_intent(settings_events.settings, pending).intent.local_llm.extra_body == {
        "reasoning_effort": "none",
        "temperature": 0.6,
    }


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_local_llm_extra_body_rejects_non_standard_json_constants(
    monkeypatch: pytest.MonkeyPatch, constant: str, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._local_llm_extra_body.value = f'{{"temperature": {constant}}}'

    view._on_local_llm_extra_body_change_end(None)

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert apply_provider_intent(settings_events.settings, pending).intent.local_llm.extra_body == {
        "reasoning_effort": "none",
        "temperature": 0.6,
    }
    assert view.has_provider_changes is False
    assert view._local_llm_extra_body.value == f'{{"temperature": {constant}}}'
    assert view._local_llm_extra_body_error.visible is True
    assert view._local_llm_extra_body_error.value == t("settings.local_llm.extra_body.invalid_json")


def test_local_llm_extra_body_non_object_json_does_not_save(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._local_llm_extra_body.value = '["not", "an", "object"]'

    view._on_local_llm_extra_body_change_end(None)

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert apply_provider_intent(settings_events.settings, pending).intent.local_llm.extra_body == {
        "reasoning_effort": "none",
        "temperature": 0.6,
    }
    assert view.has_provider_changes is False
    assert view._local_llm_extra_body.value == '["not", "an", "object"]'
    assert view._local_llm_extra_body_error.visible is True
    assert view._local_llm_extra_body_error.value == t(
        "settings.local_llm.extra_body.must_be_object"
    )


def test_local_llm_extra_body_non_serializable_value_does_not_save(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._local_llm_extra_body.value = '{"callback": "not actually serializable"}'
    monkeypatch.setattr(settings_view.json, "loads", lambda _raw, **_kwargs: {"callback": object()})

    view._on_local_llm_extra_body_change_end(None)

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert apply_provider_intent(settings_events.settings, pending).intent.local_llm.extra_body == {
        "reasoning_effort": "none",
        "temperature": 0.6,
    }
    assert view.has_provider_changes is False
    assert view._local_llm_extra_body_error.visible is True
    assert view._local_llm_extra_body_error.value == t(
        "settings.local_llm.extra_body.not_serializable"
    )


@pytest.mark.parametrize("key", sorted(LOCAL_LLM_RESERVED_EXTRA_BODY_KEYS))
def test_local_llm_extra_body_reserved_key_does_not_save(
    monkeypatch: pytest.MonkeyPatch, key: str, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._local_llm_extra_body.value = json.dumps({key: True})

    view._on_local_llm_extra_body_change_end(None)

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert apply_provider_intent(settings_events.settings, pending).intent.local_llm.extra_body == {
        "reasoning_effort": "none",
        "temperature": 0.6,
    }
    assert view.has_provider_changes is False
    assert view._local_llm_extra_body_error.visible is True
    assert view._local_llm_extra_body_error.value == t(
        "settings.local_llm.extra_body.reserved_key"
    ).format(key=key)


@pytest.mark.parametrize("key", sorted(LOCAL_LLM_SENSITIVE_EXTRA_BODY_KEYS))
def test_local_llm_extra_body_sensitive_key_does_not_save(
    monkeypatch: pytest.MonkeyPatch, key: str, settings_events
) -> None:
    settings = _vnext(llm="local_llm")
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._local_llm_extra_body.value = json.dumps({key: "do-not-save"})

    view._on_local_llm_extra_body_change_end(None)

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert apply_provider_intent(settings_events.settings, pending).intent.local_llm.extra_body == {
        "reasoning_effort": "none",
        "temperature": 0.6,
    }
    assert view.has_provider_changes is False
    assert view._local_llm_extra_body_error.visible is True
    assert view._local_llm_extra_body_error.value == t(
        "settings.local_llm.extra_body.sensitive_key"
    ).format(key=key)


def test_official_api_connection_hides_openrouter_key(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(
        llm="openrouter",
        model=TranslationModel.DEEPSEEK_V4_FLASH_41,
        connection=TranslationConnection.OPENROUTER,
        openrouter_source=OpenRouterCredentialSource.BYOK,
    )

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._update_api_visibility()
    assert view._openrouter_key.visible is True

    view._on_translation_connection_selected(TranslationConnection.OFFICIAL_BYOK.value)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending))
        == LLMProviderName.DEEPSEEK.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == TranslationConnection.OFFICIAL_BYOK.value
    )
    assert view._openrouter_key.visible is False
    assert view._deepseek_key.visible is True


def test_on_stt_selected_updates_provider_and_pipeline_flags(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    view._on_stt_selected(STTProviderName.SONIOX.value)

    pending = view.build_provider_apply_settings()

    assert settings.intent.stt.provider == STTProviderName.LOCAL_CPU_AUTO.value
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.stt.provider
        == STTProviderName.SONIOX.value
    )
    assert view.has_provider_changes is True
    assert changed == []


def test_on_stt_selected_stages_provider_without_immediate_apply(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(stt_provider=STTProviderName.SONIOX.value)
    applied: list[object] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view.on_providers_changed = lambda: applied.append(True)

    view._on_stt_selected(STTProviderName.ROLLING_FREE.value)

    pending = view.build_provider_apply_settings()
    assert settings.intent.stt.provider == STTProviderName.SONIOX.value
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.stt.provider
        == STTProviderName.ROLLING_FREE.value
    )
    assert applied == []


def test_on_stt_selected_routes_compatibility_warning_through_snackbar_callback(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, source_language="ko")
    snackbars: list[tuple[str, object]] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    page = SimpleNamespace(opened=[])
    page.open = lambda control: page.opened.append(control)
    attach_dummy_page(monkeypatch, view, page)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    monkeypatch.setattr(view._qwen_region_btn, "update", lambda: None)
    monkeypatch.setattr(view._api_keys_column, "update", lambda: None)
    monkeypatch.setattr(view._stt_text, "update", lambda: None)
    monkeypatch.setattr(view._peer_stt_text, "update", lambda: None)
    view.show_snackbar = lambda message, color: snackbars.append((message, color))
    warning = SimpleNamespace(key="warning.deepgram_suggest_qwen", language_code="xx")
    monkeypatch.setattr(
        settings_view,
        "get_stt_compatibility_warning",
        lambda *_args, **_kwargs: warning,
    )

    view._on_stt_selected(STTProviderName.SONIOX.value)

    assert snackbars == [
        (
            t(warning.key, language=language_name(warning.language_code)),
            settings_view.COLOR_WARNING,
        )
    ]
    assert page.opened == []


def test_on_peer_stt_selected_updates_provider_and_pipeline_flags(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    view._on_peer_stt_selected(STTProviderName.SONIOX.value)

    pending = view.build_provider_apply_settings()

    assert settings.intent.peer_stt.provider == STTProviderName.LOCAL_CPU_AUTO.value
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.peer_stt.provider
        == STTProviderName.SONIOX.value
    )
    assert view.has_provider_changes is True
    assert changed == []


@pytest.mark.parametrize(
    ("provider", "language", "supported"),
    [
        (STTProviderName.LOCAL_COHERE_NANO, "en", True),
        (STTProviderName.LOCAL_COHERE_GPU, "en", True),
        (STTProviderName.LOCAL_GIGAAM, "ru", True),
        (STTProviderName.LOCAL_GIGAAM, "en", True),
        (STTProviderName.LOCAL_GIGAAM, "ja", False),
    ],
)
@pytest.mark.parametrize("peer", (False, True))
def test_local_stt_menu_choice_changes_only_the_selected_channel(
    monkeypatch: pytest.MonkeyPatch,
    settings_events,
    provider: STTProviderName,
    language: str,
    supported: bool,
    peer: bool,
) -> None:
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            languages=replace(
                settings.intent.languages,
                source_language=language,
                peer_source_language=language,
            ),
        ),
    )
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    attach_dummy_page(monkeypatch, view)
    for control in (
        view._qwen_region_btn,
        view._api_keys_column,
        view._stt_text,
        view._peer_stt_text,
    ):
        monkeypatch.setattr(control, "update", lambda: None)
    captured: dict[str, object] = {}
    warnings: list[str] = []
    view.show_snackbar = lambda message, _color: warnings.append(message)

    class DummyModal:
        def __init__(self, _page, _title, options, on_select, **_kwargs):
            captured["options"] = options
            captured["select"] = on_select

        def open(self, _current: str) -> None:
            pass

    monkeypatch.setattr(settings_view, "SettingsModal", DummyModal)

    (view._peer_stt_text if peer else view._stt_text).on_click(None)

    option = next(option for option in captured["options"] if option.value == provider.value)
    assert option.disabled is False
    captured["select"](option.value)
    assert warnings == ([] if supported else [t("local_stt.language_unsupported")])

    pending = view.build_provider_apply_settings()
    assert pending is not None
    updated = apply_provider_intent(settings_events.settings, pending).intent
    if peer:
        assert updated.peer_stt.provider == provider.value
        assert updated.stt.provider == settings.intent.stt.provider
    else:
        assert updated.stt.provider == provider.value
        assert updated.peer_stt.provider == settings.intent.peer_stt.provider


def test_selecting_qwen_audio_stores_qwen_audio_provider_without_changing_peer(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view._on_stt_selected(STTProviderName.QWEN_AUDIO.value)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.stt.provider
        == STTProviderName.QWEN_AUDIO.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.peer_stt.provider
        == settings.intent.peer_stt.provider
    )
    assert view._stt_text.content.value == t("provider.qwen_audio")


def test_selecting_peer_qwen_audio_does_not_change_self(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view._on_peer_stt_selected(STTProviderName.QWEN_AUDIO.value)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.peer_stt.provider
        == STTProviderName.QWEN_AUDIO.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.stt.provider
        == settings.intent.stt.provider
    )
    assert view._peer_stt_text.content.value == t("provider.qwen_audio")
    assert view._stt_text.content.value == t("provider.local_cpu_auto")


@pytest.mark.parametrize(
    "provider",
    (
        STTProviderName.LOCAL_COHERE_NANO,
        STTProviderName.LOCAL_COHERE_GPU,
        STTProviderName.LOCAL_GIGAAM,
    ),
)
def test_peer_stt_local_choice_can_be_persisted(
    monkeypatch: pytest.MonkeyPatch, settings_events, provider: STTProviderName
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, peer_stt_provider=STTProviderName.DEEPGRAM)
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view._on_peer_stt_selected(provider.value)

    pending = view.build_provider_apply_settings()

    assert settings.intent.peer_stt.provider == STTProviderName.DEEPGRAM.value
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.peer_stt.provider
        == provider.value
    )
    assert view.has_provider_changes is True

    settings = _vnext(settings, peer_stt_provider=provider)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    normalized_pending = view.build_provider_apply_settings()

    assert normalized_pending is not None
    assert (
        apply_provider_intent(settings_events.settings, normalized_pending).intent.peer_stt.provider
        == provider.value
    )


def test_gpu_selection_shows_one_shared_device_card_and_retains_unavailable_saved_device(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, peer_stt_provider=STTProviderName.LOCAL_QWEN_GPU)
    settings = _vnext(settings, gpu_device_id="vk:saved")
    view, _ = _make_settings_view(monkeypatch, settings_events)

    settings_events.load(view, settings, config_path=Path("settings.json"))
    view.set_gpu_devices(devices=(GpuDeviceOption("vk:0", "NVIDIA GeForce RTX 4070", "Vulkan0"),))

    assert view._gpu_device_row.visible is True
    assert view._gpu_device_text.content.value == t(
        "settings.gpu_device.unavailable",
        device="vk:saved",
    )
    assert view._gpu_llm_text.content.value == t("settings.gpu_device.auto")

    view._on_gpu_device_selected("vk:0")

    assert view._gpu_device_text.content.value == "NVIDIA GeForce RTX 4070"
    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.stt.gpu_device_id == "vk:0"
    )


def test_gpu_card_is_standard_one_by_one_and_contains_only_device_selection(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, stt_provider=STTProviderName.LOCAL_QWEN_GPU)
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    column = _wrapped_card_column(view._gpu_device_card)

    assert len(column.controls) == 2
    assert column.controls[0] is view._gpu_device_title
    assert column.controls[1].content is view._gpu_device_text
    assert view._gpu_device_text.content.size == view._stt_text.content.size
    assert view._gpu_device_text.content.color == view._stt_text.content.color
    assert view._gpu_device_text.content.text_align == view._stt_text.content.text_align
    assert view._gpu_device_row.content.controls == [
        view._gpu_device_card,
        view._gpu_llm_card,
        view._model_assets_card,
    ]


def test_local_model_row_repaints_for_cpu_and_gpu_local_models_and_collapses_for_cloud(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, stt_provider=STTProviderName.DEEPGRAM)
    settings = _vnext(settings, peer_stt_provider=STTProviderName.DEEPGRAM)
    view, _ = _make_settings_view(monkeypatch, settings_events)
    repainted: list[ft.Control] = []
    monkeypatch.setattr(settings_view, "_update_control_if_mounted", repainted.append)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._gpu_device_row.visible is False
    assert view._http_extension_host.visible is False

    for provider in (STTProviderName.LOCAL_COHERE_NANO, STTProviderName.LOCAL_QWEN_GPU):
        repainted.clear()
        view._on_stt_selected(provider.value)

        assert view._gpu_device_row.visible is True
        assert view._http_extension_host.visible is False
        assert view._gpu_device_row in repainted

    repainted.clear()
    view._on_stt_selected(STTProviderName.DEEPGRAM.value)

    assert view._gpu_device_row.visible is False
    assert view._gpu_device_row in repainted


def test_cpu_gemma_shows_the_local_model_row_and_keeps_the_diarization_row(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, stt_provider=STTProviderName.DEEPGRAM)
    settings = _vnext(settings, peer_stt_provider=STTProviderName.DEEPGRAM)
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view._on_llm_selected("managed_gemma_cpu")

    assert view._gpu_device_row.visible is True
    assert view._translation_connection_row.visible is True


def test_gpu_card_shows_split_labels_when_asr_and_gemma_use_different_devices(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, stt_provider=STTProviderName.LOCAL_QWEN_GPU)
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view._on_llm_selected("managed_gemma_gpu")
    view.set_gpu_devices(
        devices=(GpuDeviceOption("vk:0", "NVIDIA GeForce RTX 4070", "Vulkan0"),),
        llm_devices=(GpuDeviceOption("Vulkan1", "AMD Radeon Graphics", "Vulkan1"),),
    )
    view._on_gpu_device_selected("vk:0")
    view._on_llm_gpu_device_selected("Vulkan1")

    assert view._gpu_device_row.visible is True
    assert view._gpu_device_text.content.value == "NVIDIA GeForce RTX 4070"
    assert view._gpu_llm_text.content.value == "AMD Radeon Graphics"
    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.stt.gpu_device_id == "vk:0"
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.gpu_device_id
        == "Vulkan1"
    )

    view._on_stt_selected(STTProviderName.LOCAL_COHERE_NANO.value)

    assert view._gpu_device_row.visible is True
    assert view._gpu_device_text.content.value == "NVIDIA GeForce RTX 4070"
    assert view._gpu_llm_text.content.value == "AMD Radeon Graphics"


def test_gpu_card_click_opens_column_modal_and_refresh_requests_discovery(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, stt_provider=STTProviderName.LOCAL_QWEN_GPU)
    view, _ = _make_settings_view(monkeypatch, settings_events)
    page = attach_dummy_page(monkeypatch, view)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    requests: list[str] = []
    opened: list[object] = []
    view.on_gpu_discovery_requested = lambda: requests.append("discover")

    class CapturingModal:
        def __init__(self, page_arg, title, options, on_select, **kwargs):
            assert page_arg is page
            opened.append((title, options[0].value, on_select))

        def open(self, current: str) -> None:
            opened.append(current)

        def replace_options(self, options):
            opened.append([option.value for option in options])

    monkeypatch.setattr(settings_view, "SettingsModal", CapturingModal)
    view.on_open_model_assets = lambda _model_id: requests.append("model_assets")
    view._on_gpu_device_click(None)
    view._on_llm_gpu_device_click(None)
    view._on_model_assets_click(None)

    assert requests == ["discover", "discover", "model_assets"]
    assert opened[0][0] == t("settings.gpu_device.asr")
    assert opened[0][1] == "auto"
    assert opened[1] == "auto"
    assert opened[2][0] == t("settings.gpu_device.llm")
    assert opened[3] == "auto"
    view.set_gpu_devices(
        devices=(GpuDeviceOption("vk:0", "NVIDIA GeForce RTX 4090", "Vulkan0"),),
        llm_devices=(GpuDeviceOption("gpu:stable", "NVIDIA GeForce RTX 4090", "Vulkan0"),),
    )
    assert opened[-2:] == [["auto", "vk:0"], ["auto", "gpu:stable"]]
    assert view._gpu_column_label("Vulkan0", view._llm_gpu_devices) == "NVIDIA GeForce RTX 4090"
    view._on_llm_gpu_device_selected("gpu:stable")
    assert view._gpu_llm_text.content.value == "NVIDIA GeForce RTX 4090"


def test_selecting_gemma_gpu_requests_discovery_and_shows_card(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, stt_provider=STTProviderName.DEEPGRAM)
    settings = _vnext(settings, peer_stt_provider=STTProviderName.DEEPGRAM)
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    requests: list[str] = []
    view.on_gpu_discovery_requested = lambda: requests.append("discover")

    assert view._gpu_device_row.visible is False
    view._on_llm_selected("managed_gemma_gpu")

    assert requests == ["discover"]
    assert view._gpu_device_row.visible is True


def test_selecting_gpu_for_self_or_peer_requests_discovery_once_per_new_selection(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, stt_provider=STTProviderName.DEEPGRAM)
    settings = _vnext(settings, peer_stt_provider=STTProviderName.DEEPGRAM)
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    requests: list[str] = []
    view.on_gpu_discovery_requested = lambda: requests.append("discover")

    view._on_stt_selected(STTProviderName.LOCAL_QWEN_GPU.value)
    view._on_stt_selected(STTProviderName.LOCAL_QWEN_GPU.value)
    view._on_peer_stt_selected(STTProviderName.LOCAL_QWEN_GPU.value)
    view._on_peer_stt_selected(STTProviderName.LOCAL_QWEN_GPU.value)

    assert requests == ["discover", "discover"]


def test_on_llm_selected_updates_model_and_prompt_state(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(
        llm="openai",
        model=TranslationModel.GPT_6_LUNA.value,
        connection=TranslationConnection.OFFICIAL_BYOK.value,
    )
    settings = _vnext(settings, system_prompt="G")

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view._on_llm_selected(TranslationModel.QWEN_38_FLASH.value)

    pending = view.build_provider_apply_settings()

    assert _llm(settings) == LLMProviderName.OPENAI.value
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.model
        == TranslationModel.QWEN_38_FLASH.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == TranslationConnection.OFFICIAL_BYOK.value
    )
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending)) == LLMProviderName.QWEN.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.qwen.llm_model
        == QwenLLMModel.QWEN_38_FLASH.value
    )
    assert view._prompt_editor.value == "G"
    assert settings.intent.prompts.system_prompt_override == "G"

    view._on_llm_selected(TranslationModel.QWEN_38_FLASH.value)
    assert view.has_provider_changes is True


def test_on_translation_connection_selected_updates_openrouter_model_and_prompt_state(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(
        llm="openai",
        model=TranslationModel.GPT_6_LUNA.value,
        connection=TranslationConnection.OFFICIAL_BYOK.value,
    )
    settings = _vnext(settings, system_prompt="G")

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view.on_request_openrouter_pkce = lambda _settings: (_ for _ in ()).throw(
        AssertionError("BYOK selection should not launch PKCE immediately")
    )

    view._on_llm_selected(TranslationModel.GEMMA4_26B_31B.value)
    view._on_translation_connection_selected(TranslationConnection.OPENROUTER.value)

    pending = view.build_provider_apply_settings()

    assert _llm(settings) == LLMProviderName.OPENAI.value
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.model
        == TranslationModel.GEMMA4_26B_31B.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == TranslationConnection.OPENROUTER.value
    )
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending))
        == LLMProviderName.OPENROUTER.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.openrouter_model
        == OpenRouterLLMModel.GEMMA_4_26B_A4B_IT.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selected_source
        == OpenRouterCredentialSource.BYOK.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selection_alias
        == OpenRouterSelectionAlias.GEMMA4_26B_31B_BYOK.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.prompts.system_prompt_override
        == "G"
    )
    assert view._prompt_editor.value == "G"
    assert settings.intent.prompts.system_prompt_override == "G"
    assert view.has_provider_changes is True


def test_settings_view_selects_openrouter_korea_for_gemma(
    monkeypatch,
    settings_events,
) -> None:
    settings = _vnext(
        AppSettingsVNext(),
        llm="openai",
        model=TranslationModel.GPT_6_LUNA.value,
        connection=TranslationConnection.OFFICIAL_BYOK.value,
    )
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)

    view._on_llm_selected(TranslationModel.GEMMA4_26B_31B.value)
    view._on_translation_connection_selected(TranslationConnection.OPENROUTER_KOREA.value)

    pending = view.build_provider_apply_settings()
    assert pending is not None
    applied = apply_provider_intent(settings_events.settings, pending)
    translation = applied.intent.translation
    assert translation.model == TranslationModel.GEMMA4_26B_31B.value
    assert translation.connection == TranslationConnection.OPENROUTER_KOREA.value
    assert translation.openrouter_model == OpenRouterLLMModel.GEMMA_4_31B_IT.value
    assert (
        translation.openrouter_provider_routing == OpenRouterProviderRouting.GEMMA4_31B_KOREA.value
    )
    assert translation.openrouter_selected_source == OpenRouterCredentialSource.BYOK.value
    assert (
        translation.openrouter_selection_alias == OpenRouterSelectionAlias.GEMMA4_26B_31B_BYOK.value
    )


def test_translation_selection_preserves_all_staged_history_and_unrelated_latest_entry(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(
        settings,
        model=TranslationModel.GEMMA4_26B_31B,
        connection=TranslationConnection.MANAGED,
        connection_history={
            TranslationModel.GEMMA4_26B_31B.value: TranslationConnection.MANAGED,
            TranslationModel.DEEPSEEK_V4_FLASH_41.value: TranslationConnection.MANAGED_CHINA,
            TranslationModel.GPT_6_LUNA.value: TranslationConnection.OFFICIAL_BYOK,
        },
    )
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)

    view._on_translation_connection_selected(TranslationConnection.OPENROUTER.value)
    view._on_llm_selected(TranslationModel.DEEPSEEK_V4_FLASH_41.value)
    view._on_translation_connection_selected(TranslationConnection.OFFICIAL_BYOK.value)
    settings = _vnext(
        settings,
        connection_history={
            **settings.intent.translation.connection_history,
            TranslationModel.GPT_6_LUNA.value: TranslationConnection.OPENROUTER,
        },
    )
    settings_events.load(view, settings, config_path=Path("settings.json"))

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert apply_provider_intent(
        settings_events.settings, pending
    ).intent.translation.connection_history[TranslationModel.GEMMA4_26B_31B.value] == (
        TranslationConnection.OPENROUTER.value
    )
    assert apply_provider_intent(
        settings_events.settings, pending
    ).intent.translation.connection_history[TranslationModel.DEEPSEEK_V4_FLASH_41.value] == (
        TranslationConnection.OFFICIAL_BYOK.value
    )
    assert apply_provider_intent(
        settings_events.settings, pending
    ).intent.translation.connection_history[TranslationModel.GPT_6_LUNA.value] == (
        TranslationConnection.OPENROUTER.value
    )


def test_on_llm_selected_restores_saved_connection_history(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(
        settings,
        model=TranslationModel.GEMMA4_26B_31B,
        connection=TranslationConnection.MANAGED,
        connection_history={
            TranslationModel.GEMMA4_26B_31B.value: TranslationConnection.MANAGED,
            TranslationModel.DEEPSEEK_V4_FLASH_41.value: TranslationConnection.OFFICIAL_BYOK,
        },
    )
    settings = _vnext(settings, llm=LLMProviderName.OPENROUTER)
    settings = _vnext(settings, openrouter_source=OpenRouterCredentialSource.MANAGED)
    settings = _vnext(settings, openrouter_alias=OpenRouterSelectionAlias.GEMMA4_26B_31B_MANAGED)
    settings = _vnext(settings, system_prompt="O")

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)

    view._on_llm_selected(TranslationModel.DEEPSEEK_V4_FLASH_41.value)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.model
        == TranslationModel.DEEPSEEK_V4_FLASH_41.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == TranslationConnection.OFFICIAL_BYOK.value
    )
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending))
        == LLMProviderName.DEEPSEEK.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.deepseek.llm_model
        == DeepSeekLLMModel.FLASH.value
    )
    assert view._llm_text.content.value == t("provider.deepseek_v4_flash_41")
    assert view._translation_connection_text.content.value == t(
        "settings.translation_connection.official_byok"
    )
    assert view._prompt_editor.value == "O"


def test_on_llm_selected_invalid_value_is_noop(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(
        llm="openai",
        model=TranslationModel.GPT_6_LUNA.value,
        connection=TranslationConnection.OFFICIAL_BYOK.value,
    )
    settings = _vnext(settings, system_prompt="G")

    view = _make_llm_selection_view(monkeypatch, settings_events, settings)
    view._llm_text.content.value = "selected model label"
    view._translation_connection_text.content.value = "Official BYOK"

    view._on_llm_selected(LLMProviderName.DEEPSEEK.value)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert view._provider_draft is None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.model
        == TranslationModel.GPT_6_LUNA.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == TranslationConnection.OFFICIAL_BYOK.value
    )
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending))
        == LLMProviderName.OPENAI.value
    )
    assert view._llm_text.content.value == "selected model label"
    assert view._translation_connection_text.content.value == "Official BYOK"
    assert view._prompt_editor.value == "G"
    assert view.has_provider_changes is False


def test_on_llm_selected_stages_openrouter_byok_alias_without_pkce(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view.on_request_openrouter_pkce = lambda _settings: (_ for _ in ()).throw(
        AssertionError("BYOK selection should not launch PKCE immediately")
    )

    view._on_translation_connection_selected(TranslationConnection.OPENROUTER.value)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.model
        == TranslationModel.GEMMA4_26B_31B.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == TranslationConnection.OPENROUTER.value
    )
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending))
        == LLMProviderName.OPENROUTER.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selection_alias
        == OpenRouterSelectionAlias.GEMMA4_26B_31B_BYOK.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selected_source
        == OpenRouterCredentialSource.BYOK.value
    )
    assert view.has_provider_changes is True


def test_on_llm_selected_stages_byok_with_default_openrouter_prompt_when_unsaved(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    monkeypatch.setattr(
        settings_view, "load_prompt_for_provider", lambda _provider: "DEFAULT PROMPT"
    )
    settings = _vnext(
        llm="openai",
        model=TranslationModel.GPT_6_LUNA.value,
        connection=TranslationConnection.OFFICIAL_BYOK.value,
    )
    settings = _vnext(settings, system_prompt="")
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view.on_request_openrouter_pkce = lambda _settings: (_ for _ in ()).throw(
        AssertionError("BYOK selection should not launch PKCE immediately")
    )

    view._on_llm_selected(TranslationModel.GEMMA4_26B_31B.value)
    view._on_translation_connection_selected(TranslationConnection.OPENROUTER.value)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending))
        == LLMProviderName.OPENROUTER.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.prompts.system_prompt_override
        is None
    )

    assert bool(view._prompt_editor.value.strip())


def test_on_llm_selected_updates_managed_openrouter_label_and_source(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(
        llm="openai",
        model=TranslationModel.GPT_6_LUNA.value,
        connection=TranslationConnection.OFFICIAL_BYOK.value,
    )
    settings = _vnext(settings, system_prompt="G")

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._on_llm_selected(TranslationModel.GEMMA4_26B_31B.value)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending))
        == LLMProviderName.OPENROUTER.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.openrouter_model
        == OpenRouterLLMModel.GEMMA_4_26B_A4B_IT.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selected_source
        == OpenRouterCredentialSource.MANAGED.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selection_alias
        == OpenRouterSelectionAlias.GEMMA4_26B_31B_MANAGED.value
    )
    assert view._llm_text.content.value == t("provider.gemma4_26b_31b")
    assert view._translation_connection_text.content.value == t(
        "settings.translation_connection.managed"
    )
    assert view._openrouter_key.visible is False
    assert view._prompt_editor.value == "G"


def test_on_llm_selected_openrouter_provider_value_defaults_to_gemma_managed(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(
        llm="openai",
        model=TranslationModel.GPT_6_LUNA.value,
        connection=TranslationConnection.OFFICIAL_BYOK.value,
    )

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._on_llm_selected(LLMProviderName.OPENROUTER.value)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending))
        == LLMProviderName.OPENROUTER.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selected_source
        == OpenRouterCredentialSource.MANAGED.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selection_alias
        == OpenRouterSelectionAlias.GEMMA4_26B_31B_MANAGED.value
    )
    assert view._llm_text.content.value == t("provider.gemma4_26b_31b")


def test_saved_deepseek_41_displays_its_openrouter_connection(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(
        model=TranslationModel.DEEPSEEK_V4_FLASH_41.value,
        connection=TranslationConnection.OPENROUTER.value,
    )

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)

    assert view._llm_text.content.value == t("provider.deepseek_v4_flash_41")
    assert view._translation_connection_text.content.value == t(
        "settings.translation_connection.openrouter"
    )


def test_on_llm_selected_stages_byok_without_mutating_managed_identity_snapshot(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="openrouter", openrouter_source="managed")
    settings = _vnext(settings, verified_hardware_hash="hardware-hash")
    settings = _vnext(settings, verified_hardware_hash_salt_version=7)

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view.on_request_openrouter_pkce = lambda _settings: (_ for _ in ()).throw(
        AssertionError("BYOK selection should not launch PKCE immediately")
    )

    view._on_translation_connection_selected(TranslationConnection.OPENROUTER.value)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selected_source
        == OpenRouterCredentialSource.BYOK.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).state.managed_connection.verified_hardware_hash
        == "hardware-hash"
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).state.managed_connection.verified_hardware_hash_salt_version
        == 7
    )


def test_on_llm_selected_round_trips_back_to_managed_without_dropping_verified_snapshot(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(llm="openrouter", openrouter_source="managed")
    settings = _vnext(settings, verified_hardware_hash="hardware-hash")
    settings = _vnext(settings, verified_hardware_hash_salt_version=7)

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view._on_translation_connection_selected(TranslationConnection.OPENROUTER.value)
    view._on_translation_connection_selected(TranslationConnection.MANAGED.value)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selected_source
        == OpenRouterCredentialSource.MANAGED.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).state.managed_connection.verified_hardware_hash
        == "hardware-hash"
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).state.managed_connection.verified_hardware_hash_salt_version
        == 7
    )


def test_on_llm_selected_switching_away_from_openrouter_preserves_saved_selection_alias(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(
        settings,
        model=TranslationModel.GEMMA4_26B_31B,
        connection=TranslationConnection.OPENROUTER,
    )
    settings = _vnext(settings, llm=LLMProviderName.OPENROUTER)
    settings = _vnext(settings, openrouter_source=OpenRouterCredentialSource.BYOK)
    settings = _vnext(settings, openrouter_alias=OpenRouterSelectionAlias.GEMMA4_26B_31B_BYOK)
    settings = _vnext(settings, system_prompt="O")

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view._on_llm_selected(TranslationModel.QWEN_38_FLASH.value)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending)) == LLMProviderName.QWEN.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selected_source
        == OpenRouterCredentialSource.BYOK.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selection_alias
        == OpenRouterSelectionAlias.GEMMA4_26B_31B_BYOK.value
    )


def test_luna_ui_selection_switches_applicable_keys_and_restores_connection(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, AppSettingsVNext(), config_path=Path("settings.json"))

    view._on_llm_selected(TranslationModel.GPT_6_LUNA.value)
    first = view.build_provider_apply_settings()
    assert first is not None
    assert (
        apply_provider_intent(settings_events.settings, first).intent.translation.connection
        == TranslationConnection.CHATGPT.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, first
        ).intent.translation.openrouter_selection_alias
        is None
    )
    assert view._chatgpt_account_card.visible
    assert not view._openrouter_key.visible
    assert not view._openrouter_pkce_button_row.visible
    assert not view._openai_key.visible

    view._on_translation_connection_selected(TranslationConnection.OPENROUTER.value)
    routed = view.build_provider_apply_settings()
    assert routed is not None
    assert (
        apply_provider_intent(
            settings_events.settings, routed
        ).intent.translation.openrouter_selection_alias
        == "gpt_6_luna_byok"
    )
    assert view._openrouter_key.visible
    assert view._openrouter_pkce_button_row.visible
    assert not view._chatgpt_account_card.visible
    assert not view._openai_key.visible

    view._on_translation_connection_selected(TranslationConnection.OFFICIAL_BYOK.value)
    direct = view.build_provider_apply_settings()
    assert direct is not None
    assert (
        apply_provider_intent(
            settings_events.settings, direct
        ).intent.translation.connection_history["gpt_6_luna"]
        == "official_byok"
    )
    assert (
        apply_provider_intent(
            settings_events.settings, direct
        ).intent.translation.openrouter_selection_alias
        is None
    )
    assert (
        apply_provider_intent(
            settings_events.settings, direct
        ).intent.translation.openrouter_selected_source
        == "none"
    )
    assert view._openai_key.visible
    assert not view._openrouter_key.visible
    assert not view._openrouter_pkce_button_row.visible

    view._on_llm_selected(TranslationModel.GEMMA4_26B_31B.value)
    view._on_llm_selected(TranslationModel.GPT_6_LUNA.value)
    restored = view.build_provider_apply_settings()
    assert restored is not None
    assert (
        apply_provider_intent(settings_events.settings, restored).intent.translation.connection
        == TranslationConnection.OFFICIAL_BYOK.value
    )
    assert view._openai_key.visible


def test_on_translation_connection_selected_updates_settings_and_flags(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(
        settings,
        model=TranslationModel.DEEPSEEK_V4_FLASH_41,
        connection=TranslationConnection.MANAGED,
        connection_history={
            TranslationModel.DEEPSEEK_V4_FLASH_41.value: TranslationConnection.MANAGED,
        },
    )
    changed: list[AppSettingsVNext] = []

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    view._on_translation_connection_selected(TranslationConnection.OFFICIAL_BYOK.value)

    pending = view.build_provider_apply_settings()

    assert settings.intent.translation.connection == TranslationConnection.MANAGED.value
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == TranslationConnection.OFFICIAL_BYOK.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.connection_history[TranslationModel.DEEPSEEK_V4_FLASH_41.value]
        == TranslationConnection.OFFICIAL_BYOK
    )
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending))
        == LLMProviderName.DEEPSEEK.value
    )
    assert view._translation_connection_text.content.value == t(
        "settings.translation_connection.official_byok"
    )
    assert view.has_provider_changes is True
    assert changed == []


def test_on_translation_connection_selected_auto_applies_managed_connection(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(
        settings,
        model=TranslationModel.GEMMA4_26B_31B,
        connection=TranslationConnection.OPENROUTER,
        connection_history={
            TranslationModel.GEMMA4_26B_31B.value: TranslationConnection.OPENROUTER
        },
    )
    settings = _vnext(settings, llm=LLMProviderName.OPENROUTER)
    settings = _vnext(settings, openrouter_source=OpenRouterCredentialSource.BYOK)
    provider_changes: list[str] = []

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view.on_providers_changed = lambda: provider_changes.append("apply")

    view._on_translation_connection_selected(TranslationConnection.MANAGED.value)

    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == TranslationConnection.MANAGED.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selected_source
        == OpenRouterCredentialSource.MANAGED.value
    )
    assert provider_changes == ["apply"]


def test_on_translation_connection_selected_stages_deepseek_managed_china_routing(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(
        settings,
        model=TranslationModel.DEEPSEEK_V4_FLASH_41,
        connection=TranslationConnection.MANAGED,
        connection_history={
            TranslationModel.DEEPSEEK_V4_FLASH_41.value: TranslationConnection.MANAGED,
        },
    )

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view._on_translation_connection_selected(TranslationConnection.MANAGED_CHINA.value)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.model
        == TranslationModel.DEEPSEEK_V4_FLASH_41.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == TranslationConnection.MANAGED_CHINA.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.connection_history[TranslationModel.DEEPSEEK_V4_FLASH_41.value]
        == TranslationConnection.MANAGED_CHINA
    )
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending))
        == LLMProviderName.OPENROUTER.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selected_source
        == OpenRouterCredentialSource.MANAGED.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selection_alias
        == OpenRouterSelectionAlias.DEEPSEEK_V4_FLASH_41_MANAGED.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_provider_routing
        == OpenRouterProviderRouting.DEEPSEEK_V4_FLASH_41_STRICT.value
    )
    assert view._translation_connection_text.content.value == t(
        "settings.translation_connection.managed_china"
    )
    assert view._managed_trial_usage_bar.visible is True


def test_openrouter_key_field_and_pkce_button_are_visible_for_byok_without_break_glass(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    monkeypatch.delenv("PURIPULY_HEART_OPENROUTER_LEGACY_CONNECT", raising=False)
    view, _store = _make_settings_view(monkeypatch, settings_events)
    settings = AppSettingsVNext()
    settings = _vnext(settings, llm=LLMProviderName.OPENROUTER)
    settings = _vnext(settings, openrouter_source=OpenRouterCredentialSource.BYOK)

    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._openrouter_key.visible is True
    assert view._openrouter_pkce_button_row.visible is True
    assert view._api_keys_column.controls.index(
        view._openrouter_key
    ) < view._api_keys_column.controls.index(view._openrouter_pkce_button_row)
    assert view._openrouter_pkce_button.content == t("settings.openrouter_authenticate")
    assert view._openrouter_pkce_button.disabled is False
    assert view._openrouter_pkce_button.style.color[ft.ControlState.DEFAULT] == COLOR_NEUTRAL_DARK
    assert view._openrouter_pkce_button.style.color[ft.ControlState.DISABLED] == COLOR_NEUTRAL_DARK
    assert (
        view._openrouter_pkce_button.style.color[ft.ControlState.HOVERED]
        == settings_view.COLOR_PRIMARY
    )


def test_openrouter_pkce_button_shows_authenticated_state_after_verified_key(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    store = DummySecretStore({"openrouter_api_key": "sk-or-v1-pkce"})
    view, _ = _make_settings_view(monkeypatch, settings_events, store)
    settings = _vnext(
        llm="openrouter",
        openrouter_source="byok",
        verified_providers=("openrouter",),
    )

    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._openrouter_pkce_button.content == t("settings.openrouter_authenticated")
    assert view._openrouter_pkce_button.disabled is True
    assert (
        view._openrouter_pkce_button.style.color[ft.ControlState.DEFAULT]
        == settings_view.COLOR_SECONDARY
    )
    assert (
        view._openrouter_pkce_button.style.color[ft.ControlState.DISABLED]
        == settings_view.COLOR_SECONDARY
    )
    assert (
        view._openrouter_pkce_button.style.color[ft.ControlState.HOVERED]
        == settings_view.COLOR_PRIMARY
    )


def test_openrouter_pkce_button_returns_to_authenticate_when_key_is_cleared(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    store = DummySecretStore({"openrouter_api_key": "sk-or-v1-pkce"})
    view, _ = _make_settings_view(monkeypatch, settings_events, store)
    settings = _vnext(
        llm="openrouter",
        openrouter_source="byok",
        verified_providers=("openrouter",),
    )
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view._openrouter_key.value = ""
    view._on_secret_change("openrouter_api_key", "")

    assert view._openrouter_pkce_button.content == t("settings.openrouter_authenticate")
    assert view._openrouter_pkce_button.disabled is False
    assert view._openrouter_pkce_button.style.color[ft.ControlState.DEFAULT] == COLOR_NEUTRAL_DARK


def test_openrouter_pkce_button_preview_renders_states_without_side_effects(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    store = DummySecretStore({"openrouter_api_key": "sk-or-v1-pkce"})
    view, _ = _make_settings_view(monkeypatch, settings_events, store)
    view.on_verify_api_key = lambda *_args, **_kwargs: pytest.fail("preview must not verify keys")
    key_before = view._openrouter_key.value

    view.preview_openrouter_pkce_button_state(True)

    assert view._openrouter_pkce_button.content == t("settings.openrouter_authenticated")
    assert view._openrouter_pkce_button.disabled is True
    assert (
        view._openrouter_pkce_button.style.color[ft.ControlState.DEFAULT]
        == settings_view.COLOR_SECONDARY
    )

    view.preview_openrouter_pkce_button_state(False)

    assert view._openrouter_pkce_button.content == t("settings.openrouter_authenticate")
    assert view._openrouter_pkce_button.disabled is False
    assert view._openrouter_pkce_button.style.color[ft.ControlState.DEFAULT] == COLOR_NEUTRAL_DARK
    assert view._openrouter_key.value == key_before


@pytest.mark.asyncio
async def test_openrouter_pkce_button_disables_after_manual_key_verification(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings = AppSettingsVNext()
    settings = _vnext(settings, llm=LLMProviderName.OPENROUTER)
    settings = _vnext(settings, openrouter_source=OpenRouterCredentialSource.BYOK)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view._openrouter_key.value = "sk-or-v1-manual"

    async def fake_verify(provider: str, key: str) -> ProviderCredentialVerificationOutcome:
        assert provider == "openrouter"
        assert key == "sk-or-v1-manual"
        return ProviderCredentialVerificationOutcome(
            status="verified", provider=provider, error_text="ok"
        )

    view.on_verify_api_key = fake_verify

    await view._openrouter_key._verify_async(
        "sk-or-v1-manual",
        view._openrouter_key._get_key_hash("sk-or-v1-manual"),
    )

    assert view._openrouter_pkce_button.content == t("settings.openrouter_authenticated")
    assert view._openrouter_pkce_button.disabled is True


@pytest.mark.asyncio
async def test_openrouter_pkce_button_reenables_after_manual_key_verification_failure(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    store = DummySecretStore({"openrouter_api_key": "sk-or-v1-old"})
    view, _ = _make_settings_view(monkeypatch, settings_events, store)
    settings = _vnext(
        llm="openrouter",
        openrouter_source="byok",
        verified_providers=("openrouter",),
    )
    settings_events.load(view, settings, config_path=Path("settings.json"))
    assert view._openrouter_pkce_button.disabled is True
    view._openrouter_key.value = "invalid-openrouter-key"

    async def fake_verify(provider: str, key: str) -> ProviderCredentialVerificationOutcome:
        assert provider == "openrouter"
        assert key == "invalid-openrouter-key"
        return ProviderCredentialVerificationOutcome(
            status="failed", provider=provider, error_text="401 unauthorized"
        )

    view.on_verify_api_key = fake_verify

    await view._openrouter_key._verify_async(
        "invalid-openrouter-key",
        view._openrouter_key._get_key_hash("invalid-openrouter-key"),
    )

    assert view._openrouter_pkce_button.content == t("settings.openrouter_authenticate")
    assert view._openrouter_pkce_button.disabled is False


def test_on_llm_selected_stages_byok_even_when_legacy_openrouter_key_exists(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, llm=LLMProviderName.OPENAI)
    store = DummySecretStore({"openrouter_api_key": "legacy-openrouter-key"})
    view, _ = _make_settings_view(monkeypatch, settings_events, store)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view.on_request_openrouter_pkce = lambda _settings: (_ for _ in ()).throw(
        AssertionError("BYOK selection should not launch PKCE immediately")
    )

    assert view._openrouter_key.value == "legacy-openrouter-key"

    view._on_translation_connection_selected(TranslationConnection.OPENROUTER.value)

    pending = view.build_provider_apply_settings()

    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.model
        == TranslationModel.GPT_6_LUNA.value
    )
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.connection
        == TranslationConnection.OPENROUTER.value
    )
    assert (
        _llm(apply_provider_intent(settings_events.settings, pending))
        == LLMProviderName.OPENROUTER.value
    )
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.openrouter_selection_alias
        == OpenRouterSelectionAlias.GPT_6_LUNA_BYOK.value
    )


@pytest.mark.parametrize(
    ("model", "expected_alias"),
    [
        (TranslationModel.GPT_6_LUNA, OpenRouterSelectionAlias.GPT_6_LUNA_BYOK),
        (TranslationModel.DEEPSEEK_V4_FLASH_41, OpenRouterSelectionAlias.DEEPSEEK_V4_FLASH_41_BYOK),
    ],
)
def test_openrouter_pkce_button_requests_auth_for_current_byok_selection(
    monkeypatch: pytest.MonkeyPatch,
    settings_events,
    model: TranslationModel,
    expected_alias: OpenRouterSelectionAlias,
) -> None:
    settings = _vnext(
        model=model,
        connection=TranslationConnection.OFFICIAL_BYOK,
        system_prompt="G",
    )
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    requested: list[object] = []
    view.on_request_openrouter_pkce = requested.append

    view._on_translation_connection_selected(TranslationConnection.OPENROUTER.value)
    view._on_openrouter_pkce_click(None)

    assert requested[0].selection_alias == expected_alias
    assert requested[0].system_prompt == "G"
    assert any(
        isinstance(edit, TranslationSelectionEdit) for edit in requested[0].provider_intent.edits
    )


def test_refresh_after_openrouter_pkce_success_preserves_unrelated_drafts(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    store = DummySecretStore({"openrouter_api_key": "pkce-openrouter-key"})
    initial = _vnext(llm="openai", source_language="ko", system_prompt="G")

    view, _ = _make_settings_view(monkeypatch, settings_events, store)
    settings_events.load(view, initial, config_path=Path("settings.json"))
    store.values["alibaba_api_key"] = "unrelated-legacy-secret"
    store.get_calls.clear()
    store.set_calls.clear()
    view._custom_vocab_tag_editor._input_field.value = "VRChat"  # noqa: SLF001
    view._gemini_key.value = "typed-google-draft"

    updated = _vnext(
        llm="openrouter",
        source_language="ko",
        openrouter_source="byok",
        openrouter_alias=OpenRouterSelectionAlias.GEMMA4_26B_31B_BYOK.value,
        system_prompt="O",
        verified_providers=("openrouter",),
    )

    provider, _general, prompt, _overlay = settings_view_surface_snapshots(updated)
    view.refresh_after_openrouter_pkce_success(
        provider=provider, prompt=prompt, config_path=Path("settings.json")
    )

    assert view._custom_vocab_tag_editor._input_field.value == ""  # noqa: SLF001
    assert _custom_vocab_chip_terms(view) == []
    assert view._gemini_key.value == "typed-google-draft"
    assert view._openrouter_key.value == "pkce-openrouter-key"
    assert view._openrouter_key._current_status == "success"
    assert view._llm_text.content.value == view._get_llm_display_label(
        view._provider_draft or view._provider_snapshot
    )
    assert view.has_provider_changes is False
    assert view.has_pending_prompt_changes is False
    assert store.get_calls == [
        "openrouter_api_key",
        "deepseek_api_key",
    ]
    assert store.set_calls == []


def test_on_llm_selected_skips_log_when_selection_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(
        settings,
        model=TranslationModel.QWEN_38_FLASH,
        connection=TranslationConnection.OFFICIAL_BYOK,
    )
    settings = _vnext(settings, llm=LLMProviderName.QWEN)
    basic_messages: list[str] = []

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view.runtime_log_basic = lambda message, *, level=logging.INFO: basic_messages.append(message)

    view._on_llm_selected(TranslationModel.QWEN_38_FLASH.value)

    assert basic_messages == []


def test_on_ui_and_region_selection_emit_changes(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    view._on_ui_selected("ko")
    view._on_qwen_region_selected(QwenRegion.SINGAPORE.value)

    assert settings.intent.ui.locale == "en"
    assert settings.intent.translation.qwen.region == QwenRegion.BEIJING.value
    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.qwen.region
        == QwenRegion.SINGAPORE.value
    )
    assert view.has_provider_changes is True
    assert len(changed) == 1
    assert changed[0].intent.ui.locale == "ko"
    assert changed[0].intent.translation.qwen.region == QwenRegion.BEIJING.value


def test_provider_draft_does_not_leak_into_immediate_settings_apply(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    view._on_stt_selected(STTProviderName.SONIOX.value)
    view._on_ui_selected("ko")

    pending = view.build_provider_apply_settings()

    assert len(changed) == 1
    assert changed[0].intent.ui.locale == "ko"
    assert changed[0].intent.stt.provider == STTProviderName.LOCAL_CPU_AUTO.value
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.stt.provider
        == STTProviderName.SONIOX.value
    )


def test_provider_selection_equality_guards_skip_noop_draft_changes(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    view._on_stt_selected(STTProviderName.LOCAL_CPU_AUTO.value)
    view._on_peer_stt_selected(STTProviderName.LOCAL_CPU_AUTO.value)
    view._on_translation_connection_selected(TranslationConnection.MANAGED.value)
    view._on_qwen_region_selected(QwenRegion.BEIJING.value)

    assert view.has_provider_changes is False
    assert changed == []


def test_on_secret_change_saves_and_clears_keys(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    store = DummySecretStore()
    cleared: list[str] = []
    view, _ = _make_settings_view(monkeypatch, settings_events, store)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view.on_secret_cleared = lambda key: cleared.append(key)

    view._on_secret_change("gemini_api_key", "abc")
    view._on_secret_change("gemini_api_key", "")

    assert store.values.get("gemini_api_key") is None
    assert store.set_calls == [("gemini_api_key", "abc")]
    assert store.delete_calls == ["gemini_api_key"]
    assert cleared == ["gemini_api_key"]


def test_audio_and_vad_handlers_update_state(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    assert view._vad_slider.min == 0.10
    assert view._vad_slider.max == 1.00
    assert view._vad_slider.divisions == 18
    assert view._peer_vad_slider.min == 0.10
    assert view._peer_vad_slider.max == 1.00
    assert view._peer_vad_slider.divisions == 18

    view._audio_settings.host_api = "MME"
    view._audio_settings.microphone = "Mic 2"
    view._on_audio_change()

    visual_event = SimpleNamespace(control=SimpleNamespace(value=0.72))
    monkeypatch.setattr(type(view._vad_slider), "update", lambda self: None)
    view._handle_vad_visual_change(visual_event)
    view._handle_vad_change(visual_event)
    view._handle_peer_vad_change(SimpleNamespace(control=SimpleNamespace(value=0.61)))

    assert settings_events.settings.intent.audio.input_host_api == "MME"
    assert settings_events.settings.intent.audio.input_device == "Mic 2"
    assert settings_events.settings.intent.stt.vad_speech_threshold == 0.72
    assert settings_events.settings.intent.desktop_audio.vad_speech_threshold == 0.61


def test_peer_vad_slider_change_updates_state_and_emits_intent(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    class UpdateRecorder:
        def __init__(self) -> None:
            self.updated: list[object] = []

        def update(self, control: object) -> None:
            self.updated.append(control)

    settings = AppSettingsVNext()
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)
    attach_dummy_page(monkeypatch, view)
    slider_page = UpdateRecorder()
    attach_dummy_page(monkeypatch, view._peer_vad_slider, slider_page)

    view._handle_peer_vad_change(SimpleNamespace(control=SimpleNamespace(value=0.77)))

    assert settings_events.settings.intent.desktop_audio.vad_speech_threshold == 0.77
    assert view._peer_vad_slider.label == "0.77"
    assert slider_page.updated == [view._peer_vad_slider]
    assert len(changed) == 1
    assert changed[0] is not settings
    assert changed[0].intent.desktop_audio.vad_speech_threshold == 0.77


def test_audio_test_threshold_changes_share_the_settings_sliders_and_intents(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)
    monkeypatch.setattr(type(view._vad_slider), "update", lambda self: None)

    view.apply_vad_threshold("self", 0.65)
    view.apply_vad_threshold("peer", 0.35)

    assert view.vad_thresholds() == {"self": 0.65, "peer": 0.35}
    assert (view._vad_slider.value, view._vad_slider.label) == (0.65, "0.65")
    assert (view._peer_vad_slider.value, view._peer_vad_slider.label) == (0.35, "0.35")
    assert changed[-1].intent.stt.vad_speech_threshold == 0.65
    assert changed[-1].intent.desktop_audio.vad_speech_threshold == 0.35


def test_audio_change_messages_use_basic_runtime_log(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, input_host_api=WINDOWS_WASAPI_COMPATIBILITY_HOST_API)
    settings = _vnext(settings, input_device="Old Mic")
    settings = _vnext(settings, desktop_output_device="Old Speakers")
    basic_messages: list[str] = []
    changed: list[AppSettingsVNext] = []

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view.runtime_log_basic = lambda message, *, level=logging.INFO: basic_messages.append(message)
    settings_events.on_change = lambda incoming: changed.append(incoming)

    view._audio_settings.host_api = "MME"
    view._audio_settings.microphone = "New Mic"
    view._audio_settings.desktop_output_device = "New Speakers"
    view._on_audio_change()

    expected_messages = [
        f"[Settings] Audio Host changed: {WINDOWS_WASAPI_COMPATIBILITY_HOST_API} -> MME",
        "[Settings] Microphone changed: Old Mic -> New Mic",
        "[Settings] Desktop loopback output changed: Old Speakers -> New Speakers",
    ]

    assert all(message in basic_messages for message in expected_messages)
    assert settings_events.settings.intent.audio.input_host_api == "MME"
    assert settings_events.settings.intent.audio.input_device == "New Mic"
    assert settings_events.settings.intent.desktop_audio.output_device == "New Speakers"
    assert len(changed) == 1
    assert changed[0] is not settings
    assert changed[0].intent.audio.input_host_api == "MME"
    assert changed[0].intent.audio.input_device == "New Mic"
    assert changed[0].intent.desktop_audio.output_device == "New Speakers"


def test_update_api_visibility_shows_selected_peer_deepgram_credentials(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, stt_provider=STTProviderName.LOCAL_COHERE_NANO)
    settings = _vnext(settings, peer_stt_provider=STTProviderName.DEEPGRAM)
    settings = _vnext(settings, llm=LLMProviderName.OPENAI)

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._update_api_visibility()

    assert view._deepgram_key.visible is True
    assert view._soniox_key.visible is False


def test_update_api_visibility_keeps_peer_qwen_credentials_visible_when_peer_disabled(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, stt_provider=STTProviderName.LOCAL_COHERE_NANO)
    settings = _vnext(settings, peer_stt_provider=STTProviderName.QWEN_AUDIO)
    settings = _vnext(settings, llm=LLMProviderName.OPENAI)
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._update_api_visibility()

    assert view._alibaba_key_beijing.visible is True
    assert view._alibaba_key_singapore.visible is False


def test_update_api_visibility_uses_shared_qwen_region_for_peer_and_self(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, stt_provider=STTProviderName.QWEN_AUDIO)
    settings = _vnext(settings, peer_stt_provider=STTProviderName.QWEN_AUDIO)
    settings = _vnext(settings, qwen_region=QwenRegion.BEIJING)

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._update_api_visibility()

    assert view._alibaba_key_beijing.visible is True
    assert view._alibaba_key_singapore.visible is False


def test_update_api_visibility_shows_shared_qwen_region_for_peer_qwen_only(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, stt_provider=STTProviderName.SONIOX)
    settings = _vnext(settings, peer_stt_provider=STTProviderName.QWEN_AUDIO)
    settings = _vnext(settings, llm=LLMProviderName.OPENAI)
    settings = _vnext(settings, qwen_region=QwenRegion.BEIJING)

    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._update_api_visibility()

    assert view._soniox_key.visible is True
    assert view._qwen_region_btn.visible is True
    assert view._alibaba_key_beijing.visible is True
    assert view._alibaba_key_singapore.visible is False


def test_on_peer_stt_selected_refreshes_api_visibility_and_redraws_immediately(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, stt_provider=STTProviderName.LOCAL_COHERE_NANO)
    settings = _vnext(settings, peer_stt_provider=STTProviderName.DEEPGRAM)

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    attach_dummy_page(monkeypatch, view)

    api_key_updates: list[str] = []
    monkeypatch.setattr(
        type(view._peer_stt_text),
        "update",
        lambda self: api_key_updates.append("peer_stt_text"),
    )
    monkeypatch.setattr(
        type(view._api_keys_column),
        "update",
        lambda self: api_key_updates.append("api_keys_column"),
    )
    monkeypatch.setattr(
        view._qwen_region_btn,
        "update",
        lambda: api_key_updates.append("qwen_region_btn"),
    )

    view._on_peer_stt_selected(STTProviderName.SONIOX.value)

    pending = view.build_provider_apply_settings()

    assert settings.intent.peer_stt.provider == STTProviderName.DEEPGRAM.value
    assert pending is not None
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.peer_stt.provider
        == STTProviderName.SONIOX.value
    )
    assert view._peer_stt_text.content.value == t("provider.soniox")
    assert "peer_stt_text" in api_key_updates
    assert "qwen_region_btn" in api_key_updates
    assert "api_keys_column" in api_key_updates


@pytest.mark.parametrize(
    ("route", "model", "chatgpt", "openai", "gemini", "remaining"),
    [
        ("managed", "luna", False, False, False, True),
        ("chatgpt", "luna", True, False, False, False),
        ("openai", "luna", False, True, False, False),
        ("gemini", "gemini", False, False, True, False),
    ],
)
def test_photo_route_shows_only_its_own_card(
    monkeypatch: pytest.MonkeyPatch,
    settings_events,
    route: str,
    model: str,
    chatgpt: bool,
    openai: bool,
    gemini: bool,
    remaining: bool,
) -> None:
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(settings.intent, photo=replace(settings.intent.photo, route=route)),
    )
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    photo_controls = _subtab_controls(view, "photo")
    assert view._photo_chatgpt_view.card in photo_controls
    assert view._photo_openai_card in photo_controls
    assert view._photo_gemini_card in photo_controls
    assert view._photo_remaining_card in photo_controls
    assert view._photo_chatgpt_view.card is not view._chatgpt_account_card
    assert view._photo_chatgpt_view.card.visible is chatgpt
    assert view._photo_openai_card.visible is openai
    assert view._photo_gemini_card.visible is gemini
    assert view._photo_remaining_card.visible is remaining
    assert view._photo_model_text.content.value == t(f"settings.photo.model.{model}")
    assert view._photo_route_text.content.value == t(f"settings.photo.route.{route}")
    assert _row_card_titles(photo_controls[0]) == [
        t("settings.photo.enabled.title"),
        t("settings.photo.model.title"),
        t("settings.photo.route.title"),
    ]


@pytest.mark.parametrize("route", ["gemini", "openai"])
def test_photo_result_after_credential_card_hide_and_show_updates_without_motion(
    monkeypatch: pytest.MonkeyPatch, settings_events, route: str
) -> None:
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(settings.intent, photo=replace(settings.intent.photo, route=route)),
    )
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._settings_subtab_shell.select_tab("photo")
    page = LoopPage()
    field = getattr(view, f"_photo_{route}_key")
    card = getattr(view, f"_photo_{route}_card")
    icon = field._status_icon
    for control in (field, field._text_field, icon):
        Mount(monkeypatch, control, page)

    async def verify(provider: str, _key: str) -> ProviderCredentialVerificationOutcome:
        view._on_photo_route_selected("managed")
        assert not card.visible
        view._on_photo_route_selected(route)
        assert card.visible
        return ProviderCredentialVerificationOutcome(status="verified", provider=provider)

    view.on_verify_api_key = verify
    try:
        assert card.visible
        field.value = "synthetic-key"
        page.loop.run_until_complete(field.controller.verify_direct(field.value))

        assert icon.icon == ft.Icons.CHECK_CIRCLE_ROUNDED
        assert icon.scale == 1.0
        assert not motion.is_animating(icon)
    finally:
        page.loop.close()


@pytest.mark.parametrize(
    ("route", "options"),
    [
        ("chatgpt", ["managed", "chatgpt", "openai"]),
        ("gemini", ["gemini"]),
    ],
)
def test_photo_connection_choices_follow_the_selected_model(
    monkeypatch: pytest.MonkeyPatch, settings_events, route: str, options: list[str]
) -> None:
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(settings.intent, photo=replace(settings.intent.photo, route=route)),
    )
    view, _ = _make_settings_view(monkeypatch, settings_events)
    attach_dummy_page(monkeypatch, view)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    opened: list[tuple[list[str], str]] = []
    descriptions: dict[str, str | None] = {}

    class CapturingModal:
        def __init__(self, page_arg, title, options, on_select, **kwargs):
            self._values = [option.value for option in options]
            if kwargs.get("show_description"):
                descriptions.update({option.value: option.description for option in options})

        def open(self, current: str) -> None:
            opened.append((self._values, current))

    monkeypatch.setattr(settings_view, "SettingsModal", CapturingModal)
    view._on_photo_model_click(None)
    view._on_photo_route_click(None)

    model = "gemini" if route == "gemini" else "luna"
    assert opened == [(["luna", "gemini"], model), (options, route)]
    assert descriptions == {
        option: (t("settings.photo.route.managed.description") if option == "managed" else None)
        for option in options
    }


def test_photo_model_choice_switches_to_that_models_default_connection(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(settings.intent, photo=replace(settings.intent.photo, route="openai")),
    )
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view._on_photo_model_selected("luna")
    assert settings_events.settings.intent.photo.route == "openai"

    view._on_photo_model_selected("gemini")
    assert settings_events.settings.intent.photo.route == "gemini"
    assert view._photo_model_text.content.value == t("settings.photo.model.gemini")
    assert view._photo_gemini_card.visible is True

    view._on_photo_model_selected("luna")
    assert settings_events.settings.intent.photo.route == "managed"
    assert view._photo_route_text.content.value == t("settings.photo.route.managed")
    assert view._photo_remaining_card.visible is True


def test_photo_remaining_card_uses_the_managed_usage_bar_with_the_daily_count(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    from puripuly_heart.ui.components.managed_trial_usage_bar import ManagedTrialUsageBar

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, AppSettingsVNext(), config_path=Path("settings.json"))

    bar = view._photo_remaining_bar
    assert isinstance(bar, ManagedTrialUsageBar)
    assert _tree_contains_control(view._photo_remaining_card, bar)
    assert _tree_contains_control(view._photo_remaining_card, view._photo_remaining_promotion)
    assert view._photo_remaining_title.value == t("settings.photo.remaining.title")
    assert view._photo_remaining_promotion.value == t("settings.photo.remaining.promotion")
    assert bar._remaining_text.value == t("settings.managed_trial_usage.remaining_placeholder")

    view.set_photo_status(PhotoStatusSnapshot(route="managed", remaining=20, allowance=25))

    assert bar.percent == 80
    assert bar._remaining_text.value == t(
        "settings.photo.remaining.value", remaining=20, allowance=25
    )


def test_agent_navigation_opens_the_tab_that_holds_each_section(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    opened = []

    for section, tab in (("photo", "photo"), ("prompts", "api"), ("api", "api")):
        result = view.open_agent_section(section, None, show_settings=lambda: opened.append(1))
        assert result["opened"] is True
        assert view._settings_subtab_shell.active_key == tab
    assert len(opened) == 3


def test_photo_gemini_field_shares_the_gemini_secret(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    saved = []
    monkeypatch.setattr(view, "_on_secret_change", lambda key, value: saved.append((key, value)))

    view._on_gemini_secret_change("gemini_api_key", "synthetic-gemini")

    assert view._gemini_key.value == "synthetic-gemini"
    assert view._photo_gemini_key.value == "synthetic-gemini"
    assert saved == [("gemini_api_key", "synthetic-gemini")]


def test_photo_openai_field_shares_the_openai_secret(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    saved = []
    monkeypatch.setattr(view, "_on_secret_change", lambda key, value: saved.append((key, value)))

    view._on_openai_secret_change("openai_api_key", "synthetic-openai")

    assert view._openai_key.value == "synthetic-openai"
    assert view._photo_openai_key.value == "synthetic-openai"
    assert saved == [("openai_api_key", "synthetic-openai")]


def test_speech_hint_cards_precede_api_keys_and_system_prompt_ends_translation_tab(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)

    api_controls = _subtab_controls(view, "api")
    assert api_controls[-4] is _full_width_card(view, t("settings.section.custom_vocabulary"))
    assert api_controls[-3] is view._peer_auto_languages_card
    assert _row_card_titles(api_controls[-2]) == [t("settings.section.api_keys")]
    assert api_controls[-1] is _full_width_card(view, t("settings.section.persona"))
    general_controls = _subtab_controls(view, "general")
    assert all(
        not _tree_contains_control(control, view._persona_card) for control in general_controls
    )
    assert settings_view._SETTINGS_SUBTAB_ORDER == ("api", "photo", "general", "overlay")


@pytest.mark.parametrize(
    ("stt_provider", "peer_stt_provider", "source", "peer_source_mode", "vocabulary", "hints"),
    [
        (STTProviderName.SONIOX, STTProviderName.SONIOX, "en", "auto", True, True),
        (STTProviderName.DEEPGRAM, STTProviderName.GEMINI_TRANSCRIBE, "en", "auto", True, True),
        (STTProviderName.SONIOX, STTProviderName.SONIOX, "en", "manual", True, True),
        (STTProviderName.DEEPGRAM, STTProviderName.QWEN_AUDIO, "en", "manual", True, True),
        (
            STTProviderName.LOCAL_CPU_AUTO,
            STTProviderName.LOCAL_CPU_AUTO,
            "en",
            "auto",
            False,
            False,
        ),
        (
            STTProviderName.LOCAL_CPU_AUTO,
            STTProviderName.ELEVENLABS_SCRIBE,
            "en",
            "auto",
            False,
            False,
        ),
        (STTProviderName.LOCAL_CPU_AUTO, STTProviderName.LOCAL_CPU_AUTO, "ja", "auto", True, False),
        (
            STTProviderName.LOCAL_KANARIA_JAPANESE,
            STTProviderName.LOCAL_CPU_AUTO,
            "ja",
            "auto",
            True,
            False,
        ),
    ],
)
def test_speech_hint_cards_appear_only_when_the_selected_recognizer_uses_them(
    monkeypatch: pytest.MonkeyPatch,
    settings_events,
    stt_provider: STTProviderName,
    peer_stt_provider: STTProviderName,
    source: str,
    peer_source_mode: str,
    vocabulary: bool,
    hints: bool,
) -> None:
    settings = _vnext(
        AppSettingsVNext(),
        stt_provider=stt_provider,
        peer_stt_provider=peer_stt_provider.value,
        source_language=source,
        peer_source_mode=peer_source_mode,
    )
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._custom_vocab_card.visible is vocabulary
    assert view._peer_auto_languages_card.visible is hints


def test_peer_auto_detection_languages_card_loads_saved_hints(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(
        settings,
        peer_expected_languages=["ja", "zh-TW"],
        peer_stt_provider=STTProviderName.SONIOX.value,
        peer_source_mode="auto",
    )
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._peer_auto_languages_card.visible is True
    assert view._peer_auto_languages_editor._terms == ["ja", "zh-TW"]


def test_hint_language_add_keeps_the_selected_language_when_settings_reload(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view._on_peer_auto_languages_add("ja")
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._peer_auto_languages_editor._terms == ["ja"]
    assert view._general_snapshot.peer_expected_languages == ("ja",)

    view._on_peer_auto_languages_add("ar")
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._peer_auto_languages_editor._terms == ["ja", "ar"]

    view._on_peer_auto_languages_add("en")
    settings_events.load(
        view,
        _vnext(settings, peer_expected_languages=["ja"]),
        config_path=Path("settings.json"),
    )

    assert view._peer_auto_languages_editor._terms == ["ja", "ar", "en"]

    settings_events.load(
        view,
        _vnext(settings, peer_expected_languages=["ja", "ar", "en"]),
        config_path=Path("settings.json"),
    )
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._peer_auto_languages_editor._terms == []


def test_hint_language_add_saves_hints_without_a_language_selection_change(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    recent: list[str] = ["zh-CN", "ca", "ja"]

    class Dashboard:
        def recent_language_codes(self) -> list[str]:
            return list(recent)

        def remember_recent_language(self, code: str) -> None:
            if code in recent:
                recent.remove(code)
            recent.insert(0, code)
            del recent[3:]

    view.bind_recent_language_queue(Dashboard())
    emitted: list[AppSettingsVNext] = []
    settings_events.on_change = emitted.append
    editor = view._peer_auto_languages_editor

    editor._handle_select("ja")
    editor._handle_select("ar")
    editor._handle_select("en")
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert editor._terms == ["ja", "ar", "en"]
    assert [item.intent.languages.peer_expected_languages for item in emitted] == [
        ["ja"],
        ["ja", "ar"],
        ["ja", "ar", "en"],
    ]
    assert [item.intent.languages.recent_source_languages for item in emitted] == [
        ["ja", "zh-CN", "ca"],
        ["ar", "ja", "zh-CN"],
        ["en", "ar", "ja"],
    ]
    assert [item.intent.languages.recent_target_languages for item in emitted] == [
        ["ja", "zh-CN", "ca"],
        ["ar", "ja", "zh-CN"],
        ["en", "ar", "ja"],
    ]


def test_peer_auto_languages_add_button_uses_region_tone(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    add_button = view._peer_auto_languages_editor._add_button

    assert add_button.style.color[ft.ControlState.DEFAULT] == settings_view.COLOR_SECONDARY
    assert add_button.style.color[ft.ControlState.HOVERED] == settings_view.COLOR_PRIMARY

    view._peer_auto_languages_editor.apply_locale()

    assert add_button.style.color[ft.ControlState.DEFAULT] == settings_view.COLOR_SECONDARY
    assert add_button.style.color[ft.ControlState.HOVERED] == settings_view.COLOR_PRIMARY


def test_overlay_display_toggles_update_persistent_settings(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings_calls: list[AppSettingsVNext] = []

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: settings_calls.append(incoming)
    attach_dummy_page(monkeypatch, view)

    view._on_overlay_translation_click(None)
    view._on_overlay_peer_original_click(None)
    view._on_desktop_overlay_swap_caption_languages_click(None)

    assert settings.intent.overlay.show_translation is True
    assert settings.intent.overlay.show_peer_original is True
    assert settings.intent.overlay.desktop_flet.swap_caption_languages is False
    assert settings_events.settings.intent.overlay.show_translation is False
    assert settings_events.settings.intent.overlay.show_peer_original is False
    assert settings_events.settings.intent.overlay.desktop_flet.swap_caption_languages is True
    assert len(settings_calls) == 3
    assert all(incoming is not settings for incoming in settings_calls)
    assert settings_calls[-1].intent.overlay.show_translation is False
    assert settings_calls[-1].intent.overlay.show_peer_original is False
    assert settings_calls[-1].intent.overlay.desktop_flet.swap_caption_languages is True


def test_overlay_single_action_cards_use_broad_value_slot_click_targets(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    desktop_settings = AppSettingsVNext()
    desktop_settings = _vnext(desktop_settings, overlay_target="desktop")
    desktop_view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(desktop_view, desktop_settings, config_path=Path("settings.json"))

    cases = [
        (
            _overlay_tab_card(view, t("settings.overlay.caption_location")),
            view._overlay_target_button,
            t("settings.overlay.target.steamvr"),
        ),
        (
            _overlay_tab_card(view, t("settings.overlay.show_translation")),
            view._overlay_translation_button,
            t("settings.option.on"),
        ),
        (
            _overlay_tab_card(view, t("settings.overlay.show_peer_original")),
            view._overlay_peer_original_button,
            t("settings.option.on"),
        ),
        (
            _overlay_tab_card(view, t("settings.overlay.calibration.anchor")),
            view._overlay_anchor_button,
            t("settings.overlay.calibration.anchor.head_locked"),
        ),
        (
            _overlay_tab_card(view, t("settings.readings")),
            view._overlay_vr_readings_text,
            t("settings.option.off"),
        ),
        (
            _overlay_tab_card(desktop_view, t("settings.overlay.desktop.size.title")),
            desktop_view._desktop_overlay_size_button,
            t("settings.overlay.desktop.size.option.medium"),
        ),
        (
            _overlay_tab_card(desktop_view, t("settings.overlay.desktop.lock.title")),
            desktop_view._desktop_overlay_lock_button,
            t("settings.overlay.desktop.lock.value.move"),
        ),
        (
            _overlay_tab_card(desktop_view, t("settings.readings")),
            desktop_view._overlay_desktop_readings_text,
            t("settings.option.off"),
        ),
    ]

    for card, control, expected in cases:
        value_control = _wrapped_card_column(card).controls[1].content

        assert value_control is control
        assert isinstance(control, ft.Container)
        assert control.expand is True
        assert control.content.value == expected
        assert control.content.color == settings_view.COLOR_ON_BACKGROUND


def test_overlay_text_scale_modal_selection_updates_settings_immediately(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    view._on_overlay_text_scale_selected("large")

    assert settings.intent.overlay.calibration.text_scale == 1.0
    assert settings_events.settings.intent.overlay.calibration.text_scale == 1.05
    assert view._overlay_text_scale_text.content.value == t(
        "settings.overlay.calibration.text_scale.large"
    )
    assert len(changed) == 1
    assert changed[0].intent.overlay.calibration.text_scale == 1.05


def test_desktop_gui_caption_location_selector_updates_settings_with_localized_choices(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(overlay_target="steamvr")
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)
    attach_dummy_page(monkeypatch, view)

    captured: dict[str, object] = {}

    class DummyModal:
        def __init__(self, _page, title, options, on_select, *, show_description=False):
            captured["title"] = title
            captured["options"] = options
            captured["on_select"] = on_select
            captured["show_description"] = show_description

        def open(self, current: str) -> None:
            captured["current"] = current

    monkeypatch.setattr(settings_view, "SettingsModal", DummyModal)

    view._on_overlay_target_click(None)

    assert captured["title"] == t("settings.overlay.caption_location")
    assert captured["show_description"] is True
    assert [option.value for option in captured["options"]] == [
        "steamvr",
        "steamvr_compatibility",
        "desktop",
    ]
    assert [option.label for option in captured["options"]] == [
        t("settings.overlay.target.steamvr"),
        t("settings.overlay.target.steamvr_compatibility"),
        t("settings.overlay.target.desktop"),
    ]
    assert [option.description for option in captured["options"]] == ["", "", ""]
    assert captured["current"] == "steamvr"

    captured_on_select = captured["on_select"]
    assert callable(captured_on_select)
    captured_on_select("steamvr_compatibility")

    assert settings.intent.overlay.target == "steamvr"
    assert settings.intent.overlay.vr_compatibility_mode is False
    assert settings_events.settings.intent.overlay.target == "steamvr"
    assert settings_events.settings.intent.overlay.vr_compatibility_mode is True
    assert view._overlay_target_button.content.value == t(
        "settings.overlay.target.steamvr_compatibility"
    )
    assert len(changed) == 1
    assert changed[0].intent.overlay.target == "steamvr"
    assert changed[0].intent.overlay.vr_compatibility_mode is True

    view._on_overlay_target_click(None)
    assert captured["current"] == "steamvr_compatibility"

    captured_on_select = captured["on_select"]
    assert callable(captured_on_select)
    captured_on_select("desktop")

    assert settings_events.settings.intent.overlay.target == "desktop"
    assert settings_events.settings.intent.overlay.vr_compatibility_mode is False
    assert view._overlay_target_button.content.value == t("settings.overlay.target.desktop")
    assert len(changed) == 2
    assert changed[1].intent.overlay.target == "desktop"
    assert changed[1].intent.overlay.vr_compatibility_mode is False


def test_desktop_reselection_clears_saved_vr_compatibility(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            overlay=replace(settings.intent.overlay, target="desktop", vr_compatibility_mode=True),
        ),
    )
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    changed: list[AppSettingsVNext] = []
    settings_events.on_change = changed.append

    view._on_overlay_target_selected("desktop")
    view._on_overlay_target_selected("desktop")

    assert len(changed) == 1
    assert changed[0].intent.overlay.target == "desktop"
    assert changed[0].intent.overlay.vr_compatibility_mode is False


def test_desktop_gui_product_standard_cards_show_current_values_and_desktop_only_controls(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    previous_locale = i18n_module.get_locale()
    try:
        i18n_module.set_locale("ko")
        settings = AppSettingsVNext()
        settings = _vnext(settings, overlay_target="desktop")
        settings = _vnext(settings, overlay_size_preset="large")
        view, _ = _make_settings_view(monkeypatch, settings_events)
        settings_events.load(view, settings, config_path=Path("settings.json"))

        overlay_titles = _overlay_tab_card_titles(view)
        reset_card = _overlay_tab_card(view, t("settings.overlay.position_reset.desktop.title"))
        reset_actions = _wrapped_card_column(reset_card).controls[1].content

        assert t("settings.overlay.desktop.size.title") in overlay_titles
        assert t("settings.overlay.desktop.background_alpha.title") in overlay_titles
        assert t("settings.overlay.desktop.lock.title") in overlay_titles
        assert t("settings.overlay.desktop.swap_caption_languages.title") in overlay_titles
        assert t("settings.overlay.position_reset.desktop.title") in overlay_titles
        assert t("settings.overlay.calibration.anchor") not in overlay_titles
        assert t("settings.overlay.calibration.distance") not in overlay_titles
        assert t("settings.overlay.calibration.offset_x") not in overlay_titles
        assert t("settings.overlay.calibration.offset_y") not in overlay_titles
        assert t("settings.overlay.calibration.text_scale") not in overlay_titles
        assert all(row.visible is False for row in view._overlay_vr_rows)
        assert all(row.visible is True for row in view._overlay_desktop_rows)
        assert view._desktop_overlay_size_button.content.value == t(
            "settings.overlay.desktop.size.option.large"
        )
        assert view._desktop_overlay_background_alpha_value_text.value == "40%"
        assert view._desktop_overlay_lock_button.content.value == t(
            "settings.overlay.desktop.lock.value.move"
        )
        assert view._desktop_overlay_status_card.visible is False
        assert view._desktop_overlay_recovery_row.visible is False

        assert reset_actions is view._overlay_desktop_reset_button
        assert view._overlay_desktop_reset_button.on_click is not None
        assert view._overlay_desktop_reset_button.content.value == t(
            "settings.overlay.position_reset.action.desktop"
        )

        visible_overlay_labels: list[str] = []
        for row in _subtab_controls(view, "overlay"):
            if getattr(row, "visible", True) is not False:
                visible_overlay_labels.extend(_control_labels(row))
        normal_technical_fragments = ("bridge", "renderer", "runtime", "logs")
        assert not [
            (label, fragment)
            for label in visible_overlay_labels
            for fragment in normal_technical_fragments
            if fragment in label.lower()
        ]
    finally:
        i18n_module.set_locale(previous_locale)


def test_overlay_tab_switches_visible_cards_when_caption_location_changes(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(overlay_target="steamvr")
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view._on_overlay_target_selected("desktop")

    overlay_titles = _overlay_tab_card_titles(view)
    assert t("settings.overlay.desktop.size.title") in overlay_titles
    assert t("settings.overlay.desktop.background_alpha.title") in overlay_titles
    assert t("settings.overlay.desktop.lock.title") in overlay_titles
    assert t("settings.overlay.desktop.swap_caption_languages.title") in overlay_titles
    assert t("settings.overlay.position_reset.desktop.title") in overlay_titles
    assert t("settings.overlay.calibration.anchor") not in overlay_titles
    assert all(row.visible is False for row in view._overlay_vr_rows)
    assert all(row.visible is True for row in view._overlay_desktop_rows)


def test_desktop_gui_background_transparency_card_adjusts_in_ten_percent_steps(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(overlay_target="desktop")
    settings = _vnext(settings, overlay_background_alpha=0.5)
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    assert view._desktop_overlay_background_alpha_value_text.value == "50%"

    view._desktop_overlay_background_alpha_increase_button.on_click(None)

    assert settings_events.settings is not None
    assert (
        settings_events.settings.intent.overlay.desktop_flet.visual.background_alpha
        == pytest.approx(0.4)
    )
    assert view._desktop_overlay_background_alpha_value_text.value == "60%"
    assert settings.intent.overlay.desktop_flet.visual.background_alpha == pytest.approx(0.5)
    assert changed[-1] is not settings

    view._desktop_overlay_background_alpha_decrease_button.on_click(None)
    view._desktop_overlay_background_alpha_decrease_button.on_click(None)

    assert (
        settings_events.settings.intent.overlay.desktop_flet.visual.background_alpha
        == pytest.approx(0.6)
    )
    assert view._desktop_overlay_background_alpha_value_text.value == "40%"
    assert [
        incoming.intent.overlay.desktop_flet.visual.background_alpha for incoming in changed
    ] == pytest.approx([0.4, 0.5, 0.6])


def test_desktop_overlay_swap_caption_languages_emits_copy_without_mutating_loaded_settings_reference(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(overlay_target="desktop")
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    view._on_desktop_overlay_swap_caption_languages_click(None)

    assert settings.intent.overlay.desktop_flet.swap_caption_languages is False
    assert changed
    assert changed[-1] is not settings
    assert changed[-1].intent.overlay.desktop_flet.swap_caption_languages is True
    assert settings_events.settings is not None
    assert settings_events.settings.intent.overlay.desktop_flet.swap_caption_languages is True


def test_desktop_gui_background_transparency_card_clamps_to_zero_and_one(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(overlay_target="desktop")
    settings = _vnext(settings, overlay_background_alpha=0.05)
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view._desktop_overlay_background_alpha_increase_button.on_click(None)
    view._desktop_overlay_background_alpha_increase_button.on_click(None)

    assert settings_events.settings is not None
    assert (
        settings_events.settings.intent.overlay.desktop_flet.visual.background_alpha
        == pytest.approx(0.0)
    )
    assert view._desktop_overlay_background_alpha_value_text.value == "100%"

    current = settings_events.settings
    settings_events.load(
        view,
        replace(
            current,
            intent=replace(
                current.intent,
                overlay=replace(
                    current.intent.overlay,
                    desktop_flet=replace(
                        current.intent.overlay.desktop_flet,
                        visual=replace(
                            current.intent.overlay.desktop_flet.visual, background_alpha=0.95
                        ),
                    ),
                ),
            ),
        ),
        config_path=Path("settings.json"),
    )
    view._sync_desktop_overlay_main_controls()
    view._desktop_overlay_background_alpha_decrease_button.on_click(None)
    view._desktop_overlay_background_alpha_decrease_button.on_click(None)

    assert (
        settings_events.settings.intent.overlay.desktop_flet.visual.background_alpha
        == pytest.approx(1.0)
    )
    assert view._desktop_overlay_background_alpha_value_text.value == "0%"


@pytest.mark.parametrize("locale", ["en", "ko", "ja", "ru", "zh-CN"])
def test_overlay_tab_places_readings_card_in_row_2_col_1_for_vr_and_desktop(
    monkeypatch, settings_events, locale
):
    old_locale = i18n_module.get_locale()
    try:
        i18n_module.set_locale(locale)
        view, _ = _make_settings_view(monkeypatch, settings_events, settings=AppSettingsVNext())
        general_rows = _subtab_controls(view, "general")
        assert len(general_rows) == 5
        assert t("settings.model_assets") not in _general_tab_card_titles(view)
        assert t("settings.readings") not in _general_tab_card_titles(view)
        assert _row_card_titles(general_rows[4]) == [t("settings.activation_notice.title")]
        assert len(_row_cards(general_rows[4])) == 3

        assert _row_card_titles(view._overlay_vr_rows[0]) == [
            t("settings.readings"),
            t("settings.overlay.calibration.anchor"),
            t("settings.overlay.calibration.distance"),
        ]
        assert _row_card_titles(view._overlay_vr_rows[1]) == [
            t("settings.overlay.calibration.offset_x"),
            t("settings.overlay.calibration.offset_y"),
            t("settings.overlay.calibration.text_scale"),
        ]
        assert _row_card_titles(view._overlay_vr_rows[2]) == [
            t("settings.overlay.position_reset.vr.title")
        ]
        assert len(_row_cards(view._overlay_vr_rows[2])) == 3
        assert view._overlay_vr_readings_text.content.value == t("settings.option.off")

        view._on_overlay_target_selected("desktop")
        assert _row_card_titles(view._overlay_desktop_rows[0]) == [
            t("settings.readings"),
            t("settings.overlay.desktop.size.title"),
            t("settings.overlay.desktop.lock.title"),
        ]
        assert _row_card_titles(view._overlay_desktop_rows[1]) == [
            t("settings.overlay.desktop.background_alpha.title"),
            t("settings.overlay.desktop.swap_caption_languages.title"),
            t("settings.overlay.position_reset.desktop.title"),
        ]
        assert len(_row_cards(view._overlay_desktop_rows[1])) == 3
        assert view._overlay_desktop_readings_text.content.value == t("settings.option.off")
        assert "\n" not in t("settings.readings.modal_title")
    finally:
        i18n_module.set_locale(old_locale)


def test_caption_readings_modal_multi_select_updates_summary_and_reloads(
    monkeypatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=AppSettingsVNext())
    page = attach_dummy_page(monkeypatch, view)
    captured: dict[str, object] = {}

    class DummyModal:
        def __init__(self, page_arg, title, options, on_select, **kwargs) -> None:
            assert page_arg is page
            captured["title"] = title
            captured["options"] = options
            captured["kwargs"] = kwargs

        def open(self, current) -> None:
            captured["current"] = current

    monkeypatch.setattr(settings_view, "SettingsModal", DummyModal)
    view._on_readings_click(None)

    assert captured["title"] == t("settings.readings.modal_title")
    assert captured["current"] == ()
    assert [(item.value, item.label, item.description) for item in captured["options"]] == [
        ("japanese_furigana", t("settings.readings.japanese_furigana"), ""),
        ("korean_romanization", t("settings.readings.korean_romanization"), ""),
        ("mandarin_pinyin", t("settings.readings.mandarin_pinyin"), ""),
    ]
    assert captured["kwargs"]["show_description"] is False
    assert captured["kwargs"]["multi_select"] is True
    assert captured["kwargs"]["min_selected"] == 0

    on_change = captured["kwargs"]["on_selection_change"]
    on_change(("korean_romanization",))
    assert view._overlay_vr_readings_text.content.value == t(
        "settings.readings.korean_romanization"
    )
    assert view._overlay_desktop_readings_text.content.value == t(
        "settings.readings.korean_romanization"
    )

    on_change(("korean_romanization", "japanese_furigana"))
    assert view._overlay_vr_readings_text.content.value == t("settings.readings.count", count=2)
    assert view._overlay_desktop_readings_text.content.value == t(
        "settings.readings.count", count=2
    )

    on_change(("korean_romanization", "japanese_furigana", "mandarin_pinyin"))
    assert view._overlay_vr_readings_text.content.value == t("settings.readings.count", count=3)
    assert view._overlay_desktop_readings_text.content.value == t(
        "settings.readings.count", count=3
    )

    on_change(("korean_romanization", "mandarin_pinyin"))
    saved = settings_events.settings
    assert saved.intent.readings.korean_romanization and saved.intent.readings.mandarin_pinyin
    assert not saved.intent.readings.japanese_furigana
    settings_events.load(view, saved, config_path=Path("settings.json"))
    assert view._overlay_vr_readings_text.content.value == t("settings.readings.count", count=2)
    assert view._overlay_desktop_readings_text.content.value == t(
        "settings.readings.count", count=2
    )

    view._on_overlay_target_selected("desktop")
    assert view._overlay_desktop_readings_text.content.value == t(
        "settings.readings.count", count=2
    )

    on_change(())
    assert view._overlay_vr_readings_text.content.value == t("settings.option.off")
    assert view._overlay_desktop_readings_text.content.value == t("settings.option.off")
    assert not settings_events.settings.intent.readings.korean_romanization
    assert not settings_events.settings.intent.readings.mandarin_pinyin
    assert not settings_events.settings.intent.readings.japanese_furigana


@pytest.fixture
def settings_motion_page():
    page = LoopPage()
    yield page
    page.loop.close()


@pytest.mark.parametrize("field", ["distance", "background_alpha"])
def test_stepper_limit_rechecks_and_shakes_without_applying(
    monkeypatch: pytest.MonkeyPatch, settings_events, settings_motion_page: LoopPage, field: str
) -> None:
    settings = _vnext(
        overlay_target="desktop" if field == "background_alpha" else "steamvr",
        overlay_background_alpha=0.0,
        overlay_distance=2.0,
    )
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    card_name = "_overlay_distance" if field == "distance" else "_desktop_overlay_background_alpha"
    card = getattr(view, f"{card_name}_card")
    lane = getattr(view, f"{card_name}_increase_button")
    glyph = getattr(view, f"{card_name}_increase_glyph")
    label = getattr(view, f"{card_name}_value_text")
    for control in (card, glyph, label):
        Mount(monkeypatch, control, settings_motion_page)
    updates = Mount(monkeypatch, view, settings_motion_page)
    applies: list[None] = []
    view.on_overlay_calibration_apply = lambda: applies.append(None) or OverlayCalibration()

    if field == "distance":
        view.set_overlay_calibration(OverlayCalibration(distance=1.95))
        lane.on_tap_down(None)
        assert card.scale == motion.BOUNCE_SCALE
        view.set_overlay_calibration(OverlayCalibration(distance=2.0))
        lane.on_click(None)
        assert card.offset.x == motion.SHAKE_AMPLITUDE

    for _ in range(2):
        lane.on_tap_down(None)
        assert card.offset.x == motion.SHAKE_AMPLITUDE
        assert card.offset.transform_hit_tests is False
        lane.on_click(None)
    assert card.scale == 1.0
    assert glyph.offset == label.offset == ft.Offset(0, 0)
    assert label.opacity == 1.0
    assert label.value == ("2.00" if field == "distance" else "100%")
    assert settings_events.immediate_intents == []
    assert applies == []
    assert updates.updates == 0

    settings_motion_page.drain(0.31)
    assert card.offset == ft.Offset(0, 0)


def test_hovered_toggle_keeps_its_label_and_settles_to_pointer_leave(
    monkeypatch: pytest.MonkeyPatch, settings_events, settings_motion_page: LoopPage
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=AppSettingsVNext())
    card = view._overlay_translation_card
    action = view._overlay_translation_button
    label = action.content
    for control in (card, label):
        Mount(monkeypatch, control, settings_motion_page)
    settings_events.on_change = lambda incoming: settings_events.load(
        view, incoming, config_path=Path("settings.json")
    )
    enter = SimpleNamespace(data="true", control=action)
    leave = SimpleNamespace(data="false", control=action)

    card.on_hover(enter)
    action.on_hover(enter)
    assert card.scale == motion.HOVER_LIFT_SCALE
    assert label.color == COLOR_PRIMARY
    action.on_click(None)
    assert card.scale == motion.BOUNCE_SCALE
    assert action.content is label and isinstance(label, ft.Text)
    assert label.value == t("settings.option.off")
    assert label.offset.y == -motion.TEXT_SWAP_OFFSET and label.opacity == 0.0
    action.on_click(None)
    assert label.value == t("settings.option.on")
    assert label.offset.y == motion.TEXT_SWAP_OFFSET and label.opacity == 0.0

    card.on_hover(leave)
    action.on_hover(leave)
    settings_motion_page.drain(0.12)
    assert card.scale == 1.0
    assert label.color == COLOR_ON_BACKGROUND
    assert label.offset == ft.Offset(0, 0) and label.opacity == 1.0
    assert settings_events.immediate_intents == [
        OverlayTranslationSettingsIntent(False),
        OverlayTranslationSettingsIntent(True),
    ]


@pytest.mark.parametrize("native_return_started", [False, True])
def test_vr_reset_retires_step_roll_before_publishing_default(
    monkeypatch: pytest.MonkeyPatch,
    settings_events,
    settings_motion_page: LoopPage,
    native_return_started: bool,
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=AppSettingsVNext())
    view._settings_subtab_shell.select_tab("overlay")
    label = view._overlay_distance_value_text
    glyph = view._overlay_distance_increase_glyph
    card = view._overlay_distance_card
    for control in (view, card, label, glyph, view._overlay_vr_reset_card):
        Mount(monkeypatch, control, settings_motion_page)
    displayed = []
    monkeypatch.setattr(
        label, "update", lambda: displayed.append((label.value, label.offset.x, label.opacity))
    )

    lane = view._overlay_distance_increase_button
    lane.on_tap_down(None)
    lane.on_click(None)
    assert displayed[-1] == ("1.15", -motion.TEXT_SWAP_OFFSET, 0.0)
    assert glyph.offset.x == motion.NUDGE_DISTANCE
    if native_return_started:
        settings_motion_page.drain(0.11)
        assert label.animate_offset == motion.TEXT_SWAP
        assert glyph.animate_offset == motion.NUDGE_RETURN

    view._overlay_vr_reset_button.on_click(None)
    assert [state for state in displayed if state[0] == "1.10"] == [("1.10", 0.0, 1.0)]
    assert label.animate_offset == label.animate_opacity == glyph.animate_offset == motion.INSTANT
    assert glyph.offset == ft.Offset(0, 0)
    assert card.scale == 1.0
    assert (
        settings_events.settings.intent.overlay.calibration.distance
        == OverlayCalibration().distance
    )

    settings_motion_page.drain(0.37)
    assert [state for state in displayed if state[0] == "1.10"] == [
        ("1.10", 0.0, 1.0),
        ("1.10", motion.TEXT_SWAP_OFFSET, 0.0),
        ("1.10", 0.0, 1.0),
    ]


@pytest.mark.parametrize(
    "superseding", [None, "step", "reset", "snapshot", "locale", "subtab", "unmount"]
)
def test_vr_position_reset_cascades_only_current_changed_cards(
    monkeypatch: pytest.MonkeyPatch,
    settings_events,
    settings_motion_page: LoopPage,
    superseding: str | None,
) -> None:
    settings = _vnext(overlay_distance=1.35, overlay_offset_y=0.5)
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    view._settings_subtab_shell.select_tab("overlay")
    distance = view._overlay_distance_value_text
    vertical = view._overlay_offset_y_value_text
    down = view._overlay_offset_y_increase_glyph
    reset = view._overlay_vr_reset_card
    for control in (view, distance, vertical, down, reset):
        Mount(monkeypatch, control, settings_motion_page)
    distance_card = Mount(monkeypatch, view._overlay_distance_card, settings_motion_page)
    vertical_card = Mount(monkeypatch, view._overlay_offset_y_card, settings_motion_page)
    untouched_card = Mount(monkeypatch, view._overlay_offset_x_card, settings_motion_page)
    rolls = []

    def observe_roll(label, field, axis):
        if label.opacity == 0.0:
            rolls.append((field, getattr(label.offset, axis), label.value))

    monkeypatch.setattr(distance, "update", lambda: observe_roll(distance, "distance", "x"))
    monkeypatch.setattr(vertical, "update", lambda: observe_roll(vertical, "vertical", "y"))

    view._overlay_vr_reset_button.on_click(None)
    assert reset.scale == motion.BOUNCE_SCALE
    assert distance.value == "1.10" and vertical.value == "-0.45"
    assert settings_events.settings.intent.overlay.calibration == OverlayCalibration()

    expected = ("1.10", "-0.45")
    if superseding == "step":
        lane = view._overlay_offset_y_increase_button
        lane.on_tap_down(None)
        lane.on_click(None)
        assert down.offset.y == motion.NUDGE_DISTANCE
        assert down.offset.transform_hit_tests is False
        assert vertical.offset.y == -motion.TEXT_SWAP_OFFSET
        expected = ("1.10", "-0.40")
    elif superseding == "reset":
        view._overlay_vr_reset_button.on_click(None)
    elif superseding == "snapshot":
        view.set_overlay_calibration(OverlayCalibration(distance=1.55, offset_y=0.75))
        expected = ("1.55", "0.75")
    elif superseding == "locale":
        view.apply_locale()
    elif superseding == "subtab":
        view._settings_subtab_shell.select_tab("general")
        view._settings_subtab_shell.select_tab("overlay")
    elif superseding == "unmount":
        view.will_unmount()
        view.did_mount()

    settings_motion_page.drain(0.37)
    assert (distance.value, vertical.value) == expected
    assert untouched_card.updates == 0
    if superseding is None:
        assert rolls == [
            ("distance", motion.TEXT_SWAP_OFFSET, "1.10"),
            ("vertical", motion.TEXT_SWAP_OFFSET, "-0.45"),
        ]
    elif superseding == "step":
        assert rolls == [("vertical", -motion.TEXT_SWAP_OFFSET, "-0.40")]
    else:
        assert rolls == []
    assert distance_card.updates == (2 if superseding is None else 0)
    assert vertical_card.updates == (2 if superseding in {None, "step"} else 0)
    assert all(
        label.offset == ft.Offset(0, 0) and label.opacity == 1 for label in (distance, vertical)
    )


@pytest.mark.parametrize("confirmation", ["confirmed", "failed", "superseded", "adjusted"])
def test_desktop_position_reset_cascades_only_when_unlocking(
    monkeypatch: pytest.MonkeyPatch,
    settings_events,
    settings_motion_page: LoopPage,
    confirmation: str,
) -> None:
    view, _ = _make_settings_view(
        monkeypatch, settings_events, settings=_vnext(overlay_target="desktop")
    )
    label = view._desktop_overlay_lock_button.content
    card = view._desktop_overlay_lock_card
    reset = view._overlay_desktop_reset_card
    for control in (view, reset):
        Mount(monkeypatch, control, settings_motion_page)
    lock_motion = Mount(monkeypatch, card, settings_motion_page)
    offsets = []
    Mount(monkeypatch, label, settings_motion_page)
    monkeypatch.setattr(label, "update", lambda: offsets.append(label.offset.y))
    view.set_overlay_runtime_state(
        "running", overlay_target="desktop", desktop_captions_locked=True
    )
    completion_callbacks = []
    view.on_desktop_overlay_position_reset = completion_callbacks.append

    view._overlay_desktop_reset_button.on_click(None)
    assert reset.scale == motion.BOUNCE_SCALE
    settings_motion_page.drain(0.14)
    view.sync_desktop_overlay_settings(view._overlay_snapshot)
    assert label.value == t("settings.overlay.desktop.lock.value.locked")
    assert lock_motion.updates == 0
    assert offsets == []

    if confirmation == "superseded":
        view._overlay_desktop_reset_button.on_click(None)
    elif confirmation == "adjusted":
        size_requests = []
        view.on_desktop_overlay_size_change = size_requests.append
        view._on_desktop_overlay_size_selected("xlarge")
        assert size_requests == ["xlarge"]
    unlocked = confirmation != "failed"
    view.set_overlay_runtime_state(
        "running", overlay_target="desktop", desktop_captions_locked=not unlocked
    )
    if confirmation == "confirmed":
        settings_motion_page.drain(0.10)
        assert offsets == []
        assert lock_motion.updates == 0
    completion_callbacks[0](unlocked)
    if confirmation == "superseded":
        completion_callbacks[1](False)
    settings_motion_page.drain(0.20)

    assert label.value == t(
        "settings.overlay.desktop.lock.value.move"
        if unlocked
        else "settings.overlay.desktop.lock.value.locked"
    )
    if confirmation == "confirmed":
        assert offsets == [-motion.TEXT_SWAP_OFFSET, 0]
        assert lock_motion.updates == 2
        view._overlay_desktop_reset_button.on_click(None)
        completion_callbacks[1](False)
        settings_motion_page.drain(0.20)
        assert offsets.count(-motion.TEXT_SWAP_OFFSET) == 1 and offsets[-1] == 0
        assert card.scale == motion.rest_scale(card)
        assert not motion.is_animating(card)
    else:
        assert offsets == []
        assert lock_motion.updates == 0


def test_snapshot_hydration_and_locale_do_not_replay_card_entrances(
    monkeypatch: pytest.MonkeyPatch, settings_events, settings_motion_page: LoopPage
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    label = view._overlay_translation_button.content
    card = view._overlay_translation_card
    for control in (view, card):
        Mount(monkeypatch, control, settings_motion_page)
    Mount(monkeypatch, label, settings_motion_page)
    opacities = []
    monkeypatch.setattr(label, "update", lambda: opacities.append(label.opacity))
    monkeypatch.setattr(view, "update", lambda: opacities.append(label.opacity))
    settings = AppSettingsVNext()
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view.apply_locale()
    view.sync_desktop_overlay_settings(replace(view._overlay_snapshot, show_translation=False))
    view.apply_locale()
    settings_motion_page.drain()

    assert label.value == t("settings.option.off")
    assert label.opacity == 1.0
    assert opacities and set(opacities) == {1.0}
    assert card.scale == 1.0


def test_desktop_gui_size_selection_persists_and_emits_settings(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(overlay_target="desktop")
    settings = _vnext(settings, overlay_size_preset="medium")
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    view._on_desktop_overlay_size_selected("xlarge")

    assert settings.intent.overlay.desktop_flet.size_preset == "medium"
    assert settings_events.settings.intent.overlay.desktop_flet.size_preset == "xlarge"
    assert view._desktop_overlay_size_button.content.value == t(
        "settings.overlay.desktop.size.option.xlarge"
    )
    assert len(changed) == 1
    assert changed[0].intent.overlay.desktop_flet.size_preset == "xlarge"


def test_desktop_gui_size_selection_uses_runtime_callback_when_available(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, overlay_size_preset="medium")
    changed: list[AppSettingsVNext] = []
    runtime_size_requests: list[str] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)
    view.on_desktop_overlay_size_change = runtime_size_requests.append

    view._on_desktop_overlay_size_selected("xlarge")

    assert runtime_size_requests == ["xlarge"]
    assert changed == []
    assert settings.intent.overlay.desktop_flet.size_preset == "medium"
    assert view._desktop_overlay_size_button.content.value == t(
        "settings.overlay.desktop.size.option.xlarge"
    )


def test_desktop_gui_runtime_size_selection_keeps_visible_pending_size_without_stale_emit(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, overlay_size_preset="medium")
    changed: list[AppSettingsVNext] = []
    runtime_size_requests: list[str] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)
    view.on_desktop_overlay_size_change = runtime_size_requests.append

    view._on_desktop_overlay_size_selected("xlarge")
    view._on_overlay_translation_selected("off")

    assert runtime_size_requests == ["xlarge"]
    assert settings.intent.overlay.desktop_flet.size_preset == "medium"
    assert settings_events.immediate_intents == [OverlayTranslationSettingsIntent(False)]
    assert changed[-1].intent.overlay.show_translation is False
    assert view._desktop_overlay_size_button.content.value == t(
        "settings.overlay.desktop.size.option.xlarge"
    )


def test_desktop_gui_size_runtime_callback_can_return_to_previous_preset(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, overlay_size_preset="medium")
    runtime_size_requests: list[str] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view.on_desktop_overlay_size_change = runtime_size_requests.append

    view._on_desktop_overlay_size_selected("xlarge")
    view._on_desktop_overlay_size_selected("medium")

    assert runtime_size_requests == ["xlarge", "medium"]
    assert view._desktop_overlay_size_button.content.value == t(
        "settings.overlay.desktop.size.option.medium"
    )


def test_desktop_gui_lock_card_displays_move_for_legacy_saved_lock_when_off(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(overlay_target="desktop")
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    assert view._desktop_overlay_lock_button.content.value == t(
        "settings.overlay.desktop.lock.value.move"
    )
    assert view._desktop_overlay_lock_button.content.value != t(
        "settings.overlay.desktop.action.lock_captions"
    )
    assert not hasattr(settings.intent.overlay.desktop_flet, "locked")
    assert changed == []


def test_desktop_gui_runtime_lock_callback_is_authoritative_without_settings_emit(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(overlay_target="desktop")
    changed: list[AppSettingsVNext] = []
    runtime_lock_requests: list[bool] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)
    view.on_desktop_overlay_lock_change = runtime_lock_requests.append
    view.set_overlay_runtime_state(
        "connected",
        overlay_target="desktop",
        desktop_captions_locked=False,
    )

    view._on_desktop_overlay_lock_selected("locked")

    assert runtime_lock_requests == [True]
    assert changed == []
    assert not hasattr(settings.intent.overlay.desktop_flet, "locked")
    assert view._desktop_overlay_lock_button.content.value == t(
        "settings.overlay.desktop.lock.value.locked"
    )

    view._on_overlay_peer_original_selected("off")

    assert changed
    assert changed[-1].intent.overlay.show_peer_original is False
    assert not hasattr(changed[-1].intent.overlay.desktop_flet, "locked")


def test_desktop_gui_non_desktop_runtime_lock_sync_displays_move_for_legacy_saved_lock(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(overlay_target="steamvr")
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)
    view.on_desktop_overlay_lock_change = lambda _locked: None

    view.set_overlay_runtime_state(
        "connected",
        overlay_target="steamvr",
        desktop_captions_locked=False,
    )
    view._on_overlay_translation_selected("off")

    assert view._desktop_overlay_lock_button.content.value == t(
        "settings.overlay.desktop.lock.value.move"
    )
    assert changed
    assert changed[-1].intent.overlay.show_translation is False
    assert not hasattr(changed[-1].intent.overlay.desktop_flet, "locked")


def test_desktop_gui_runtime_lock_notification_controls_next_toggle(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(overlay_target="desktop")
    runtime_lock_requests: list[bool] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view.on_desktop_overlay_lock_change = runtime_lock_requests.append

    view.set_overlay_runtime_state(
        "running",
        overlay_target="desktop",
        desktop_captions_locked=True,
    )
    assert view._desktop_overlay_lock_button.content.value == t(
        "settings.overlay.desktop.lock.value.locked"
    )

    view._on_desktop_overlay_lock_click(None)

    assert runtime_lock_requests == [False]
    assert view._desktop_overlay_lock_button.content.value == t(
        "settings.overlay.desktop.lock.value.move"
    )


def test_desktop_gui_clears_pending_runtime_lock_when_runtime_becomes_inactive(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(overlay_target="desktop")
    runtime_lock_requests: list[bool] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view.on_desktop_overlay_lock_change = runtime_lock_requests.append
    view.set_overlay_runtime_state(
        "connected",
        overlay_target="desktop",
        desktop_captions_locked=False,
    )

    view._on_desktop_overlay_lock_click(None)

    assert runtime_lock_requests == [True]
    assert view._desktop_overlay_lock_button.content.value == t(
        "settings.overlay.desktop.lock.value.locked"
    )

    view.set_overlay_runtime_state(
        "off",
        overlay_target="desktop",
        desktop_captions_locked=True,
    )

    assert view._desktop_overlay_lock_button.content.value == t(
        "settings.overlay.desktop.lock.value.move"
    )

    view._on_desktop_overlay_lock_click(None)

    assert runtime_lock_requests == [True]
    assert view._desktop_overlay_lock_button.content.value == t(
        "settings.overlay.desktop.lock.value.move"
    )


@pytest.mark.parametrize("state", ["starting", "failed", "stopping", "off"])
def test_desktop_gui_ignores_stale_runtime_lock_when_desktop_runtime_is_not_active(
    monkeypatch: pytest.MonkeyPatch, state: str, settings_events
) -> None:
    settings = _vnext(overlay_target="desktop")
    runtime_lock_requests: list[bool] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view.on_desktop_overlay_lock_change = runtime_lock_requests.append

    view.set_overlay_runtime_state(
        state,
        overlay_target="desktop",
        desktop_captions_locked=True,
    )

    assert view._desktop_overlay_lock_button.content.value == t(
        "settings.overlay.desktop.lock.value.move"
    )

    view._on_desktop_overlay_lock_click(None)

    assert runtime_lock_requests == []
    assert view._desktop_overlay_lock_button.content.value == t(
        "settings.overlay.desktop.lock.value.move"
    )


def test_overlay_position_reset_card_separates_vr_and_desktop_reset_actions(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, overlay_distance=1.2)
    settings = _vnext(settings, overlay_offset_y=0.5)
    settings = _vnext(settings, overlay_pos_x=80)
    settings = _vnext(settings, overlay_pos_y=90)
    settings = _vnext(settings, overlay_size_preset="large")
    settings = _vnext(settings, overlay_background_alpha=0.44)
    changed: list[AppSettingsVNext] = []
    desktop_resets: list[bool] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view.set_overlay_calibration(settings.intent.overlay.calibration)
    settings_events.on_change = lambda incoming: changed.append(incoming)

    view._on_overlay_position_reset(None)

    assert settings.intent.overlay.calibration.distance == 1.2
    assert (
        settings_events.settings.intent.overlay.calibration.distance
        == OverlayCalibration().distance
    )
    assert settings.intent.overlay.desktop_flet.position.x == 80
    assert settings.intent.overlay.desktop_flet.position.y == 90
    assert settings.intent.overlay.desktop_flet.size_preset == "large"
    assert not hasattr(settings.intent.overlay.desktop_flet, "locked")
    assert desktop_resets == []

    view._on_desktop_overlay_position_reset(None)

    assert settings.intent.overlay.calibration.offset_y == 0.5
    assert settings.intent.overlay.desktop_flet.position.x == 80
    assert settings.intent.overlay.desktop_flet.position.y == 90
    assert settings.intent.overlay.desktop_flet.size_preset == "large"
    assert not hasattr(settings.intent.overlay.desktop_flet, "locked")
    assert settings.intent.overlay.desktop_flet.visual.background_alpha == 0.44
    assert (
        settings_events.settings.intent.overlay.calibration.offset_y
        == OverlayCalibration().offset_y
    )
    assert settings_events.settings.intent.overlay.desktop_flet.position.x is None
    assert settings_events.settings.intent.overlay.desktop_flet.position.y is None
    assert view._desktop_overlay_lock_button.content.value == t(
        "settings.overlay.desktop.lock.value.move"
    )
    assert desktop_resets == []
    assert len(changed) == 2
    assert all(incoming is not settings for incoming in changed)
    assert changed[-1].intent.overlay.desktop_flet.position.x is None
    assert changed[-1].intent.overlay.desktop_flet.position.y is None


def test_desktop_gui_runtime_position_reset_defers_to_callback_without_stale_emit(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, overlay_pos_x=80)
    settings = _vnext(settings, overlay_pos_y=90)
    settings = _vnext(settings, overlay_size_preset="large")
    settings = _vnext(settings, overlay_background_alpha=0.44)
    changed: list[AppSettingsVNext] = []
    desktop_resets: list[bool] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)
    view.on_desktop_overlay_position_reset = lambda _complete: desktop_resets.append(True)

    view._on_desktop_overlay_position_reset(None)

    assert desktop_resets == [True]
    assert changed == []
    assert settings.intent.overlay.desktop_flet.position.x == 80
    assert settings.intent.overlay.desktop_flet.position.y == 90
    assert not hasattr(settings.intent.overlay.desktop_flet, "locked")
    assert view._desktop_overlay_lock_button.content.value == t(
        "settings.overlay.desktop.lock.value.move"
    )

    view._on_overlay_translation_selected("off")

    assert settings_events.immediate_intents == [OverlayTranslationSettingsIntent(False)]
    assert changed[-1].intent.overlay.show_translation is False
    assert view._desktop_overlay_lock_button.content.value == t(
        "settings.overlay.desktop.lock.value.move"
    )


def test_overlay_failure_i18n_desktop_gui_recovery_actions_are_user_facing(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    previous_locale = i18n_module.get_locale()
    try:
        i18n_module.set_locale("en")
        settings = AppSettingsVNext()
        settings = _vnext(settings, overlay_target="desktop")
        recovery_actions: list[str] = []
        details_opened: list[bool] = []
        view, _ = _make_settings_view(monkeypatch, settings_events)
        settings_events.load(view, settings, config_path=Path("settings.json"))
        view.on_desktop_overlay_recovery_action = recovery_actions.append
        view.on_open_agent = lambda: details_opened.append(True)

        view.set_overlay_runtime_state(
            "failed",
            failure_reason="window_configuration_failed",
            overlay_target="desktop",
            desktop_captions_locked=False,
        )

        failure_labels = _control_labels(view._desktop_overlay_status_card)
        assert view._desktop_overlay_status_card.visible is True
        assert t("settings.overlay.desktop.status.failed") in failure_labels
        assert t("settings.overlay.desktop.recovery.message.reopen") in failure_labels
        assert t("settings.overlay.desktop.recovery.action.reopen") in failure_labels
        assert t("settings.overlay.desktop.recovery.action.view_details") in failure_labels

        raw_key_labels = [label for label in failure_labels if "settings." in label]
        assert raw_key_labels == []
        technical_fragments = ("executable", "bridge", "renderer", "runtime", "logs")
        assert not [
            (label, fragment)
            for label in failure_labels
            for fragment in technical_fragments
            if fragment in label.lower()
        ]

        view._on_desktop_overlay_primary_action(None)
        view._on_desktop_overlay_open_agent(None)

        assert recovery_actions == ["reopen"]
        assert details_opened == [True]

        view.set_overlay_runtime_state(
            "failed",
            failure_reason="bridge_auth_failed",
            overlay_target="desktop",
            desktop_captions_locked=False,
        )
        retry_labels = _control_labels(view._desktop_overlay_status_card)
        view._on_desktop_overlay_primary_action(None)

        assert t("settings.overlay.desktop.recovery.message.retry") in retry_labels
        assert t("settings.overlay.desktop.recovery.action.retry") in retry_labels
        assert not [label for label in retry_labels if "settings." in label]
        assert not [
            (label, fragment)
            for label in retry_labels
            for fragment in technical_fragments
            if fragment in label.lower()
        ]
        assert recovery_actions == ["reopen", "retry"]
    finally:
        i18n_module.set_locale(previous_locale)


def test_audio_change_updates_desktop_loopback_controls(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    view._audio_settings.desktop_output_device = "Speakers (Loopback)"
    view._on_audio_change()
    view._handle_peer_vad_change(SimpleNamespace(control=SimpleNamespace(value=0.72)))

    assert settings_events.settings.intent.desktop_audio.output_device == "Speakers (Loopback)"
    assert settings_events.settings.intent.desktop_audio.vad_speech_threshold == 0.72
    assert len(changed) == 2
    assert all(incoming is not settings for incoming in changed)
    assert changed[-1].intent.desktop_audio.output_device == "Speakers (Loopback)"
    assert changed[-1].intent.desktop_audio.vad_speech_threshold == 0.72


def test_api_translation_connection_row_places_cloud_free_tier_card(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    from puripuly_heart.ui.components.settings.settings_unit_card import SettingsUnitCard

    view, _ = _make_settings_view(monkeypatch, settings_events)
    cards = _row_cards(view._translation_connection_row)

    assert len(cards) == 3
    assert _row_card_titles(view._translation_connection_row) == [
        t("settings.cloud_free_tier"),
        t("settings.speaker_diarization"),
        t("settings.translation_connection"),
    ]
    assert {card.height for card in cards} == {SettingsUnitCard.DEFAULT_HEIGHT}
    assert all(card.expand is True for card in cards)
    assert cards[0] is view._cloud_free_tier_card
    assert view._cloud_free_tier_text.content.value == t("settings.cloud_free_tier.inactive")
    assert view._cloud_free_tier_text.on_click is None
    assert view._cloud_free_tier_card.ignore_interactions is True
    assert cards[1] is view._speaker_diarization_card
    assert view._speaker_diarization_text.content.value == t(
        "settings.speaker_diarization.inactive"
    )
    assert view._speaker_diarization_text.on_click is None
    assert cards[1].ignore_interactions is True
    assert cards[2] is view._translation_connection_card


def test_speaker_recognition_card_shares_one_value_across_peer_providers(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(
        view,
        _vnext(stt_provider="elevenlabs_scribe", peer_stt_provider="deepgram"),
        config_path=Path("settings.json"),
    )
    title = t("settings.speaker_diarization")

    def shown() -> tuple[str, str, bool]:
        return (
            view._speaker_diarization_title.value,
            view._speaker_diarization_text.content.value,
            view.speaker_diarization_control().ignore_interactions,
        )

    inactive = (title, t("settings.speaker_diarization.inactive"), True)
    assert shown() == inactive
    view._on_speaker_diarization_click(None)
    assert view.build_provider_apply_settings().edits == ()

    view._on_peer_stt_selected("elevenlabs_scribe")
    assert shown() == (title, t("settings.option.off"), False)
    view._on_speaker_diarization_click(None)
    assert shown() == (title, t("settings.option.on"), False)

    view._on_peer_stt_selected("soniox")
    assert shown() == (title, t("settings.option.on"), False)
    view._on_speaker_diarization_click(None)
    assert shown() == (title, t("settings.option.off"), False)

    view._on_peer_stt_selected("elevenlabs_scribe")
    assert shown() == (title, t("settings.option.off"), False)

    view._on_peer_stt_selected("rolling_free")
    assert shown() == inactive
    view._on_speaker_diarization_click(None)

    intent = view.build_provider_apply_settings()
    assert intent is not None
    diarization = {
        type(edit): edit.enabled
        for edit in intent.edits
        if isinstance(edit, ScribeSpeakerDiarizationEdit | SonioxSpeakerDiarizationEdit)
    }
    assert diarization == {
        ScribeSpeakerDiarizationEdit: False,
        SonioxSpeakerDiarizationEdit: False,
    }


def test_speaker_recognition_card_follows_saved_value_of_selected_provider(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings = _vnext(stt_provider="deepgram", peer_stt_provider="soniox")
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            stt=replace(
                settings.intent.stt,
                soniox=replace(settings.intent.stt.soniox, enable_speaker_diarization=True),
            ),
        ),
    )
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._speaker_diarization_text.content.value == t("settings.option.on")
    view._on_peer_stt_selected("elevenlabs_scribe")
    assert view._speaker_diarization_text.content.value == t("settings.option.off")
    view._on_speaker_diarization_click(None)
    assert view._speaker_diarization_text.content.value == t("settings.option.on")
    view._on_peer_stt_selected("soniox")
    assert view._speaker_diarization_text.content.value == t("settings.option.on")
    assert view._provider_draft.soniox_speaker_diarization_enabled is True
    assert view._provider_draft.scribe_speaker_diarization_enabled is True


@pytest.mark.parametrize("locale", ["en", "ko", "ja", "ru", "zh-CN"])
def test_general_osc_card_is_locale_independent(
    monkeypatch: pytest.MonkeyPatch, locale: str, settings_events
) -> None:
    old_locale = i18n_module.get_locale()
    try:
        i18n_module.set_locale(locale)
        view, _ = _make_settings_view(monkeypatch, settings_events)
        general_row = _subtab_controls(view, "general")[0]
        api_row = view._translation_connection_row

        assert len(_row_cards(general_row)) == 3
        assert len(_row_cards(api_row)) == 3
        assert _row_card_titles(general_row) == [
            t("settings.section.ui"),
            t("settings.chatbox_include_source"),
            t("settings.osc.connection.title"),
        ]
        assert _row_card_titles(api_row) == [
            t("settings.cloud_free_tier"),
            t("settings.speaker_diarization"),
            t("settings.translation_connection"),
        ]
        assert t("settings.cloud_free_tier") in _control_labels(_row_cards(api_row)[0])
    finally:
        i18n_module.set_locale(old_locale)


def test_audio_test_card_clicks_always_request_start_without_inline_state(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    card = _general_tab_card(view, t("settings.audio_test"))
    calls: list[str] = []
    view.on_start_audio_test = lambda: calls.append("start")

    assert not any(isinstance(node, ft.Slider) for node in _iter_control_tree(card))
    assert view._audio_test_text.content.value == t("settings.audio_test.action")

    view._on_audio_test_click(None)
    assert calls == ["start"]

    view._on_audio_test_click(None)
    assert calls == ["start", "start"]
    assert view._audio_test_text.content.value == t("settings.audio_test.action")


def test_api_tab_places_independent_managed_key_card_above_api_keys(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    api_controls = _subtab_controls(view, "api")

    assert _row_card_titles(api_controls[0]) == [
        t("settings.section.stt"),
        t("settings.section.peer_stt"),
        t("settings.section.translation"),
    ]
    assert _row_card_titles(api_controls[1]) == [
        t("settings.cloud_free_tier"),
        t("settings.speaker_diarization"),
        t("settings.translation_connection"),
    ]
    assert api_controls[2] is view._http_extension_host
    assert api_controls[2].content is view._http_extension_row
    assert api_controls[2].visible is False
    assert _row_card_titles(api_controls[2]) == [
        t("settings.http_extension.title"),
        t("settings.http_extension.path"),
        t("settings.http_extension.refresh"),
    ]
    assert _row_card_titles(view._gpu_device_row) == [
        t("settings.gpu_device.asr"),
        t("settings.gpu_device.llm"),
        t("settings.model_assets"),
    ]
    assert view._gpu_device_row.visible is False
    assert view._local_llm_connection_card in api_controls
    assert view._custom_stt_connection_card in api_controls
    assert view._chatgpt_account_card in api_controls
    assert view._custom_vocab_card in api_controls
    assert view._peer_auto_languages_card in api_controls
    managed_index = api_controls.index(view._managed_key_card)
    api_keys_index = api_controls.index(view._api_keys_card)
    assert managed_index < api_keys_index
    assert api_controls.index(view._persona_card) > api_keys_index


def test_api_tab_primary_value_typography_is_consistent_across_rows(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert {
        _container_text_size(view._stt_text),
        _container_text_size(view._peer_stt_text),
        _container_text_size(view._llm_text),
        _container_text_size(view._translation_connection_text),
        _container_text_size(view._cloud_free_tier_text),
    } == {28}


def test_general_tab_host_api_card_exposes_host_api_only(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    host_api_card = _general_tab_card(view, t("settings.audio_host_api"))
    host_api_labels = _control_labels(host_api_card)

    assert t("settings.desktop_audio.section.device") not in host_api_labels
    assert t("settings.section.microphone_audio") not in host_api_labels
    assert _tree_contains_control(host_api_card, view._audio_host_api_text)


def test_general_tab_microphone_audio_card_exposes_microphone_only(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    mic_audio_card = _general_tab_card(view, t("settings.section.microphone_audio"))
    mic_audio_labels = _control_labels(mic_audio_card)

    assert t("settings.audio_host_api") not in mic_audio_labels
    assert _tree_contains_control(mic_audio_card, view._mic_audio_text)
    assert not _tree_contains_control(mic_audio_card, view._audio_host_api_text)


def test_general_tab_loopback_audio_card_exposes_loopback_device_only(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    loopback_audio_card = _general_tab_card(view, t("settings.section.loopback_audio"))
    loopback_audio_labels = _control_labels(loopback_audio_card)

    assert t("settings.audio_host_api") not in loopback_audio_labels
    assert _tree_contains_control(loopback_audio_card, view._loopback_audio_text)


def test_general_tab_self_vad_card_contains_only_self_vad_slider(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    self_vad_card = _general_tab_card(view, t("settings.section.self_vad_sensitivity"))

    assert _tree_contains_control(self_vad_card, view._vad_slider)
    assert not _tree_contains_control(self_vad_card, view._peer_vad_slider)


def test_general_tab_peer_vad_card_contains_peer_fields_only(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    peer_vad_card = _general_tab_card(view, t("settings.section.peer_vad_sensitivity"))
    peer_vad_labels = _control_labels(peer_vad_card)

    assert peer_vad_labels == [t("settings.section.peer_vad_sensitivity")]
    assert _tree_contains_control(peer_vad_card, view._peer_vad_slider)
    assert not _tree_contains_control(peer_vad_card, view._vad_slider)


def test_overlay_tab_exposes_target_controls_and_applies_compatibility_mode_option(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    assert not hasattr(view, "_overlay_vr_compatibility_card")
    assert not hasattr(view, "_overlay_vr_compatibility_button")
    assert t("settings.overlay.target.steamvr_compatibility") not in _overlay_tab_card_titles(view)

    shared_controls = (
        view._overlay_target_button,
        view._overlay_translation_button,
        view._overlay_peer_original_button,
    )
    steamvr_controls = (
        view._overlay_anchor_button,
        view._overlay_distance_increase_button,
        view._overlay_offset_x_increase_button,
        view._overlay_offset_y_increase_button,
        view._overlay_text_scale_text,
        view._overlay_vr_reset_button,
    )
    desktop_controls = (
        view._desktop_overlay_size_button,
        view._desktop_overlay_lock_button,
        view._desktop_overlay_background_alpha_increase_button,
        view._desktop_overlay_swap_caption_languages_button,
        view._overlay_desktop_reset_button,
    )

    def visible_controls() -> set[int]:
        return {
            id(control)
            for row in _subtab_controls(view, "overlay")
            for control in _iter_control_tree(row, visible_only=True)
        }

    steamvr = visible_controls()
    assert all(id(control) in steamvr for control in (*shared_controls, *steamvr_controls))
    assert all(id(control) not in steamvr for control in desktop_controls)
    assert id(view._desktop_overlay_status_card) not in steamvr
    assert view._overlay_target_button.content.value == t("settings.overlay.target.steamvr")

    view._on_overlay_target_selected("steamvr_compatibility")
    assert settings_events.immediate_intents[-1] == OverlayTargetSettingsIntent(
        "steamvr", vr_compatibility_mode=True
    )
    assert settings_events.settings.intent.overlay.target == "steamvr"
    assert settings_events.settings.intent.overlay.vr_compatibility_mode is True
    assert view._overlay_target_button.content.value == t(
        "settings.overlay.target.steamvr_compatibility"
    )
    steamvr_compat = visible_controls()
    assert all(id(control) in steamvr_compat for control in (*shared_controls, *steamvr_controls))
    assert all(id(control) not in steamvr_compat for control in desktop_controls)

    view._on_overlay_target_selected("desktop")
    assert settings_events.immediate_intents[-1] == OverlayTargetSettingsIntent(
        "desktop", vr_compatibility_mode=False
    )
    desktop = visible_controls()
    assert all(id(control) in desktop for control in (*shared_controls, *desktop_controls))
    assert all(id(control) not in desktop for control in steamvr_controls)
    assert id(view._desktop_overlay_status_card) not in desktop
    assert settings_events.settings.intent.overlay.target == "desktop"
    assert settings_events.settings.intent.overlay.vr_compatibility_mode is False
    assert view._overlay_target_button.content.value == t("settings.overlay.target.desktop")

    view._on_overlay_target_selected("steamvr_compatibility")
    assert settings_events.immediate_intents[-1] == OverlayTargetSettingsIntent(
        "steamvr", vr_compatibility_mode=True
    )
    assert settings_events.settings.intent.overlay.target == "steamvr"
    assert settings_events.settings.intent.overlay.vr_compatibility_mode is True
    assert view._overlay_target_button.content.value == t(
        "settings.overlay.target.steamvr_compatibility"
    )

    view._on_overlay_target_selected("steamvr")
    assert settings_events.immediate_intents[-1] == OverlayTargetSettingsIntent(
        "steamvr", vr_compatibility_mode=False
    )
    assert settings_events.settings.intent.overlay.target == "steamvr"
    assert settings_events.settings.intent.overlay.vr_compatibility_mode is False
    assert view._overlay_target_button.content.value == t("settings.overlay.target.steamvr")


def test_apply_locale_updates_general_clickable_value_fonts_to_zh_cn(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, locale="en")
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    zh_font = font_for_language("zh-CN")
    assert zh_font is not None

    previous_locale = i18n_module.get_locale()
    try:
        i18n_module.set_locale("zh-CN")
        settings = _vnext(settings, locale="zh-CN")
        view.apply_locale()

        for control in (
            view._ui_text,
            view._chatbox_source_text,
            view._vrc_mic_text,
            view._mic_audio_text,
            view._audio_host_api_text,
            view._loopback_audio_text,
        ):
            assert control.content.font_family == zh_font
    finally:
        i18n_module.set_locale(previous_locale)


def test_apply_locale_updates_all_settings_clickable_value_fonts_to_zh_cn(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, locale="ko")
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    zh_font = font_for_language("zh-CN")
    assert zh_font is not None

    previous_locale = i18n_module.get_locale()
    try:
        i18n_module.set_locale("zh-CN")
        settings = _vnext(settings, locale="zh-CN")
        view.apply_locale()

        for control in (
            view._stt_text,
            view._peer_stt_text,
            view._llm_text,
            view._translation_connection_text,
            view._overlay_target_button,
            view._overlay_text_scale_text,
            view._desktop_overlay_size_button,
            view._desktop_overlay_lock_button,
            view._overlay_vr_reset_button,
            view._overlay_desktop_reset_button,
            view._desktop_overlay_primary_action,
            view._desktop_overlay_open_agent_action,
        ):
            assert control.content.font_family == zh_font
    finally:
        i18n_module.set_locale(previous_locale)


def test_apply_locale_relocalizes_chatgpt_account_card(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    previous_locale = i18n_module.get_locale()
    i18n_module.set_locale("en")
    try:
        view, _ = _make_settings_view(monkeypatch, settings_events)
        settings_events.load(view, AppSettingsVNext(), config_path=Path("settings.json"))
        view._on_llm_selected(TranslationModel.GPT_6_LUNA.value)

        i18n_module.set_locale("ko")
        view.apply_locale()

        ko_font = font_for_language("ko")
        assert view._chatgpt_account_title.value == t("settings.chatgpt_account.title")
        assert not view._chatgpt_account_status.visible
        for button, key in (
            (view._chatgpt_connect_button, "settings.chatgpt_account.connect"),
            (view._chatgpt_usage_button, "settings.chatgpt_account.manage_usage"),
            (view._chatgpt_sign_out_button, "settings.chatgpt_account.sign_out"),
        ):
            assert button.content == t(key)
            assert button.style.text_style.font_family == ko_font
    finally:
        i18n_module.set_locale(previous_locale)


@pytest.mark.parametrize(
    ("email", "expected_text"),
    [
        (
            "user@example.com",
            lambda: t("settings.chatgpt_account.account_email", email="user@example.com"),
        ),
        (None, lambda: t("settings.chatgpt_account.connected")),
    ],
)
def test_signed_in_chatgpt_card_shows_account_line_instead_of_description(
    monkeypatch: pytest.MonkeyPatch,
    email: str | None,
    expected_text: Callable[[], str],
    settings_events,
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, AppSettingsVNext(), config_path=Path("settings.json"))
    view._on_llm_selected(TranslationModel.GPT_6_LUNA.value)
    view._chatgpt_intents = SimpleNamespace(
        account_snapshot=lambda: ChatGptAccountSnapshot(signed_in=True, email=email)
    )

    view.refresh_chatgpt_account()

    assert not view._chatgpt_account_status.visible
    assert view._chatgpt_account_email.visible
    assert view._chatgpt_account_email.value == expected_text()
    assert view._chatgpt_account_email.size == view._chatgpt_usage_button.style.text_style.size
    assert view._chatgpt_usage_button.visible
    assert view._chatgpt_sign_out_button.visible
    assert not view._chatgpt_connect_button.visible

    view._chatgpt_intents = SimpleNamespace(
        account_snapshot=lambda: ChatGptAccountSnapshot(signed_in=False)
    )
    view.refresh_chatgpt_account()

    assert not view._chatgpt_account_status.visible
    assert not view._chatgpt_account_email.visible
    assert view._chatgpt_connect_button.visible


def test_overlay_reset_card_restores_defaults_immediately(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, overlay_distance=1.2)
    settings = _vnext(settings, overlay_offset_y=0.5)
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view.set_overlay_calibration(settings.intent.overlay.calibration)

    defaults = OverlayCalibration()

    view._on_overlay_position_reset(None)

    assert settings_events.settings.intent.overlay.calibration.distance == defaults.distance
    assert settings_events.settings.intent.overlay.calibration.offset_y == -0.45
    assert view._overlay_distance_value_text.value == view._format_overlay_calibration_number(
        defaults.distance
    )
    assert view._overlay_offset_y_value_text.value == view._format_overlay_calibration_number(
        defaults.offset_y
    )


@pytest.mark.parametrize(
    ("field", "title_key", "left_glyph", "right_glyph", "initial", "decreased"),
    [
        ("distance", "settings.overlay.calibration.distance", "－", "＋", "1.25", "1.20"),
        ("offset_x", "settings.overlay.calibration.offset_x", "◀", "▶", "0.20", "0.15"),
        ("offset_y", "settings.overlay.calibration.offset_y", "▲", "▼", "-0.30", "-0.35"),
    ],
)
def test_overlay_stepper_controls_emit_and_display_both_directions(
    monkeypatch: pytest.MonkeyPatch,
    settings_events,
    field: str,
    title_key: str,
    left_glyph: str,
    right_glyph: str,
    initial: str,
    decreased: str,
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings = _vnext(overlay_distance=1.25, overlay_offset_x=0.20, overlay_offset_y=-0.30)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    card = _overlay_tab_card(view, t(title_key))
    decrease = getattr(view, f"_overlay_{field}_decrease_button")
    increase = getattr(view, f"_overlay_{field}_increase_button")
    value = getattr(view, f"_overlay_{field}_value_text")

    assert _tree_contains_control(card, decrease)
    assert _tree_contains_control(card, increase)
    assert _tree_contains_control(card, value)
    assert {left_glyph, right_glyph} <= set(_control_labels(card))
    assert value.value == initial
    assert not decrease.disabled
    assert not increase.disabled

    decrease.on_click(None)

    assert value.value == decreased
    assert len(settings_events.immediate_intents) == 1
    assert getattr(settings_events.settings.intent.overlay.calibration, field) == pytest.approx(
        float(decreased)
    )
    assert getattr(settings.intent.overlay.calibration, field) == float(initial)

    increase.on_click(None)

    assert value.value == initial
    assert len(settings_events.immediate_intents) == 2
    assert getattr(settings_events.settings.intent.overlay.calibration, field) == pytest.approx(
        float(initial)
    )


@pytest.mark.asyncio
async def test_verify_key_reports_unavailable_or_provider_result(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    unavailable = await view._verify_key("gemini", "abc")
    assert unavailable == ProviderCredentialVerificationOutcome(
        status="unknown", provider="gemini", error_text="Verification not available"
    )

    async def fake_verify(provider: str, key: str) -> ProviderCredentialVerificationOutcome:
        return ProviderCredentialVerificationOutcome(
            status="verified" if provider == "gemini" else "failed",
            provider=provider,
            error_text=key,
        )

    view.on_verify_api_key = fake_verify
    available = await view._verify_key("gemini", "abc")
    assert available == ProviderCredentialVerificationOutcome(
        status="verified", provider="gemini", error_text="abc"
    )


def test_prompt_change_only_updates_draft_until_commit(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    original_prompt = settings.intent.prompts.system_prompt_override
    view._on_prompt_change("custom prompt")

    pending = view.build_provider_apply_settings()

    assert settings.intent.prompts.system_prompt_override == original_prompt
    assert view.has_pending_prompt_changes is True
    assert pending is not None
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.prompts.system_prompt_override
        == "custom prompt"
    )

    assert changed == []


def test_prompt_commit_preserves_peer_cohere_nano_before_emit(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, peer_stt_provider=STTProviderName.LOCAL_COHERE_NANO)
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    view._on_prompt_change("custom prompt")
    view._on_prompt_commit("custom prompt")

    assert changed
    assert changed[-1] is not settings
    assert changed[-1].intent.peer_stt.provider == STTProviderName.LOCAL_COHERE_NANO.value
    assert settings.intent.peer_stt.provider == STTProviderName.LOCAL_COHERE_NANO.value
    assert changed[-1].intent.prompts.system_prompt_override == "custom prompt"


def test_prompt_commit_noops_when_value_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    current_prompt = view._prompt_editor.value
    view._on_prompt_commit(current_prompt)

    assert changed == []
    assert view.has_pending_prompt_changes is False


def test_prompt_reverting_to_committed_value_clears_pending_state(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)

    original_prompt = view._prompt_editor.value

    view._on_prompt_change("temporary prompt")
    assert view.has_pending_prompt_changes is True

    view._on_prompt_change(original_prompt)
    view._on_prompt_commit(original_prompt)

    assert view.has_pending_prompt_changes is False
    assert changed == []


def test_refresh_prompt_if_empty_displays_default_without_staging_override(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    blank_prompt_settings = settings_events.settings
    settings_events.load(
        view,
        replace(
            blank_prompt_settings,
            intent=replace(
                blank_prompt_settings.intent,
                prompts=replace(blank_prompt_settings.intent.prompts, system_prompt_override=None),
            ),
        ),
        config_path=Path("settings.json"),
    )
    view._provider_draft = None
    view.has_provider_changes = False
    view.has_pending_prompt_changes = False
    view._prompt_editor.value = ""

    view.refresh_prompt_if_empty()
    pending = view.build_provider_apply_settings()

    assert bool(view._prompt_editor.value.strip())
    assert view.has_pending_prompt_changes is False
    assert pending is not None
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.prompts.system_prompt_override
        is None
    )


def test_modal_opening_card_keeps_hover_without_bouncing(
    monkeypatch: pytest.MonkeyPatch, settings_events, settings_motion_page: LoopPage
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=AppSettingsVNext())
    card = view._overlay_target_card
    action = view._overlay_target_button
    label = action.content
    for control in (view, card, label):
        Mount(monkeypatch, control, settings_motion_page)
    colors = []
    monkeypatch.setattr(label, "update", lambda: colors.append(label.color))

    hover = SimpleNamespace(control=action, data="true")
    card.on_hover(hover)
    action.on_hover(hover)
    action.on_hover(hover)
    action.on_click(None)

    assert settings_motion_page.opened
    assert card.scale == motion.HOVER_LIFT_SCALE
    assert label.color == COLOR_PRIMARY
    assert colors == [COLOR_PRIMARY]


def test_apply_locale_refreshes_deepseek_api_key_field(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    calls: list[str] = []
    view._deepseek_key.apply_locale = lambda: calls.append("deepseek")

    view.apply_locale()

    assert calls == ["deepseek"]


def test_on_vrc_mic_click_toggles_without_page(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(vrc_mic_intercept=False)
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)
    modal_calls: list[str] = []

    class DummyModal:
        def __init__(self, *_args, **_kwargs) -> None:
            modal_calls.append("created")

    monkeypatch.setattr(settings_view, "SettingsModal", DummyModal)

    view._on_vrc_mic_click(None)

    assert settings.intent.osc.vrc_mic_intercept is False
    assert settings_events.settings.intent.osc.vrc_mic_intercept is True
    assert view._vrc_mic_text.content.value == t("settings.vrc_mic.on")
    assert len(changed) == 1
    assert changed[0].intent.osc.vrc_mic_intercept is True
    assert modal_calls == []


def test_on_vrc_mic_click_toggles_immediately_without_modal(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(vrc_mic_intercept=True)
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)
    attach_dummy_page(monkeypatch, view)

    modal_calls: list[str] = []

    class DummyModal:
        def __init__(self, *_args, **_kwargs) -> None:
            modal_calls.append("created")

        def open(self, current: str) -> None:
            modal_calls.append(f"opened:{current}")

    monkeypatch.setattr(settings_view, "SettingsModal", DummyModal)
    monkeypatch.setattr(type(view._vrc_mic_text), "update", lambda self: None)

    view._on_vrc_mic_click(None)

    assert settings.intent.osc.vrc_mic_intercept is True
    assert settings_events.settings.intent.osc.vrc_mic_intercept is False
    assert view._vrc_mic_text.content.value == t("settings.vrc_mic.off")
    assert len(changed) == 1
    assert changed[0].intent.osc.vrc_mic_intercept is False
    assert modal_calls == []


def test_on_vrc_mic_selected_without_settings_returns_early(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    changed: list[AppSettingsVNext] = []
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.on_change = lambda incoming: changed.append(incoming)

    view._on_vrc_mic_selected("on")

    assert changed == []


def test_custom_vocabulary_loads_current_source_language_bucket_as_tags(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, stt_provider=STTProviderName.SONIOX)
    settings = _vnext(settings, source_language="ko")
    settings = _vnext(settings, custom_vocabulary_enabled=True)
    settings = _vnext(settings, custom_terms={"ko": ["Puripuly", "VRChat"], "en": ["Avatar"]})

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    custom_vocab_card = _full_width_card(view, t("settings.section.custom_vocabulary"))

    assert _tree_contains_control(custom_vocab_card, view._custom_vocab_tag_editor)
    assert not hasattr(view, "_custom_vocab_terms")
    assert _custom_vocab_chip_terms(view) == ["Puripuly", "VRChat"]
    assert view._custom_vocab_tag_editor._input_field.hint_text == ""  # noqa: SLF001
    text_fields = [
        node for node in _iter_control_tree(custom_vocab_card) if isinstance(node, ft.TextField)
    ]
    assert text_fields == [view._custom_vocab_tag_editor._input_field]  # noqa: SLF001
    assert view._custom_vocab_tag_editor._input_field.multiline is False  # noqa: SLF001
    assert view._custom_vocab_tag_editor._input_field.max_lines == 1  # noqa: SLF001


@pytest.mark.parametrize(
    "source_language",
    ["ko", "en", "zh-CN", "ja"],
)
def test_custom_vocabulary_loads_empty_tags_for_fresh_settings(
    monkeypatch: pytest.MonkeyPatch, source_language: str, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, source_language=source_language)

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert _custom_vocab_chip_terms(view) == []
    assert view._custom_vocab_tag_editor._chips_wrap.visible is False  # noqa: SLF001


def test_custom_vocabulary_card_header_is_only_the_title(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)

    custom_vocab_card = _full_width_card(view, t("settings.section.custom_vocabulary"))
    custom_vocab_column = _wrapped_card_column(custom_vocab_card)

    assert custom_vocab_column.controls[0] is view._custom_vocab_title
    assert _control_labels(custom_vocab_card) == [t("settings.section.custom_vocabulary")]
    assert not hasattr(view, "_custom_vocab_info_icon")
    assert t("settings.custom_vocabulary_tooltip") not in _control_tooltips(custom_vocab_card)


def test_prompt_and_hint_cards_allow_their_content_to_set_height(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)

    prompt_cards = [
        view._custom_vocab_card,
        view._peer_auto_languages_card,
        view._persona_card,
    ]

    assert all(card.height is None for card in prompt_cards)
    assert all(card.expand is False for card in prompt_cards)


def test_fixed_settings_cards_fit_declared_row_bounds(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    from puripuly_heart.ui.components.shared_card_wrapper import SharedCardWrapper

    view, _ = _make_settings_view(monkeypatch, settings_events)

    for tab in ("api", "general", "overlay"):
        for row in _subtab_controls(view, tab):
            row_height = getattr(row, "height", None)
            if row_height is not None:
                assert isfinite(row_height) and row_height > 0
            for card in _iter_control_tree(row):
                if not isinstance(card, SharedCardWrapper) or card.height is None:
                    continue
                assert isfinite(card.height) and card.height > 0
                if row_height is not None:
                    assert card.height <= row_height

    for card, action in (
        (view._overlay_vr_reset_card, view._overlay_vr_reset_button),
        (view._overlay_desktop_reset_card, view._overlay_desktop_reset_button),
    ):
        body = card.content
        assert _tree_contains_control(body, action)
        padding = body.padding
        vertical_padding = (
            padding.top + padding.bottom if isinstance(padding, ft.Padding) else 2 * (padding or 0)
        )
        reserved_height = sum(
            slot.size if isinstance(slot, ft.Text) else (slot.height or 0)
            for slot in body.content.controls
            if slot.visible
        )
        action_height = action.height if action.height is not None else action.content.size
        minimum_height = vertical_padding + reserved_height + action_height
        assert (
            card.height >= minimum_height
        ), f"Action needs at least {minimum_height}px within a {card.height}px card"


def test_api_keys_card_allows_its_content_to_set_height(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)

    api_card = _api_tab_card(view, t("settings.section.api_keys"))

    assert api_card.height is None
    assert api_card.expand is False


def test_integrated_context_controls_are_removed_from_overlay_tab(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)

    overlay_labels: list[str] = []
    for control in _subtab_controls(view, "overlay"):
        overlay_labels.extend(_control_labels(control))

    assert t("settings.integrated_context") not in overlay_labels


def test_custom_vocabulary_switching_source_language_updates_tags_and_clears_add_input(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, source_language="ko")
    settings = _vnext(settings, custom_terms={"ko": ["Puripuly"], "en": ["Avatar", "OSC"]})

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    assert _custom_vocab_chip_terms(view) == ["Puripuly"]
    view._custom_vocab_tag_editor._input_field.value = "unsubmitted hint"  # noqa: SLF001

    settings = _vnext(settings, source_language="en")
    settings_events.load(
        view,
        settings,
        config_path=Path("settings.json"),
        preserve_custom_vocab_draft=True,
    )

    assert _custom_vocab_chip_terms(view) == ["Avatar", "OSC"]
    assert view._custom_vocab_tag_editor._input_field.value == ""  # noqa: SLF001


def test_custom_vocabulary_preserve_reload_discards_unsubmitted_add_input(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, source_language="ko")
    settings = _vnext(settings, custom_terms={"ko": ["Puripuly"], "en": ["Avatar"]})

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view._custom_vocab_tag_editor._input_field.value = "VRChat"  # noqa: SLF001

    settings = _vnext(settings, source_language="en")
    settings_events.load(
        view,
        settings,
        config_path=Path("settings.json"),
        preserve_custom_vocab_draft=True,
    )
    assert _custom_vocab_chip_terms(view) == ["Avatar"]
    assert view._custom_vocab_tag_editor._input_field.value == ""  # noqa: SLF001

    settings = _vnext(settings, source_language="ko")
    view._custom_vocab_tag_editor._input_field.value = "Puripuly draft"  # noqa: SLF001
    settings_events.load(
        view,
        settings,
        config_path=Path("settings.json"),
        preserve_custom_vocab_draft=True,
    )

    assert _custom_vocab_chip_terms(view) == ["Puripuly"]
    assert view._custom_vocab_tag_editor._input_field.value == ""  # noqa: SLF001


def test_custom_vocabulary_default_load_refreshes_from_settings(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, source_language="ko")
    settings = _vnext(settings, custom_terms={"ko": ["Puripuly"]})

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view._custom_vocab_tag_editor.set_terms(["Puripuly", "VRChat"])
    view._custom_vocab_tag_editor._input_field.value = "unsubmitted"  # noqa: SLF001

    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert _custom_vocab_chip_terms(view) == ["Puripuly"]
    assert view._custom_vocab_tag_editor._input_field.value == ""  # noqa: SLF001


def test_custom_vocabulary_token_input_persists_unique_space_terms_and_emits_once(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, source_language="ko")
    settings = _vnext(settings, custom_terms={"ko": ["Puripuly"], "en": ["Avatar"]})
    settings = _vnext(settings, custom_vocabulary_enabled=False)
    changed: list[AppSettingsVNext] = []

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = lambda incoming: changed.append(incoming)
    view._custom_vocab_tag_editor._input_field.value = " VRChat Soniox\nPuripuly "  # noqa: SLF001

    view._custom_vocab_tag_editor._input_field.on_change(None)  # noqa: SLF001

    assert view._custom_vocab_tag_editor.on_add_terms is not None
    assert view._custom_vocab_tag_editor._input_field.value == ""  # noqa: SLF001
    assert settings_events.settings.intent.stt.custom_vocabulary_enabled is True
    assert settings_events.settings.intent.stt.custom_terms == {
        "ko": ["Puripuly", "VRChat", "Soniox"],
        "en": ["Avatar"],
    }
    assert _custom_vocab_chip_terms(view) == ["Puripuly", "VRChat", "Soniox"]
    assert len(changed) == 1
    assert changed[-1].intent.stt.custom_terms == settings_events.settings.intent.stt.custom_terms
    assert changed[-1].intent.stt.custom_vocabulary_enabled is True


def test_custom_vocabulary_pasted_terms_are_exact_case_sensitive(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, source_language="ko")
    settings = _vnext(settings, custom_terms={"ko": ["Puripuly"], "en": ["Avatar"]})
    changed: list[AppSettingsVNext] = []

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = changed.append
    field = view._custom_vocab_tag_editor._input_field
    field.value = " puripuly Puripuly\nPURIPULY  "

    field.on_change(None)

    assert view._custom_vocab_tag_editor._input_field.value == ""  # noqa: SLF001
    assert settings_events.settings.intent.stt.custom_terms == {
        "ko": ["Puripuly", "puripuly", "PURIPULY"],
        "en": ["Avatar"],
    }
    assert _custom_vocab_chip_terms(view) == ["Puripuly", "puripuly", "PURIPULY"]
    assert len(changed) == 1


def test_custom_vocabulary_empty_and_duplicate_adds_clear_input_without_emit(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, source_language="ko")
    settings = _vnext(settings, custom_terms={"ko": ["Puripuly"], "en": ["Avatar"]})
    settings = _vnext(settings, custom_vocabulary_enabled=True)
    changed: list[AppSettingsVNext] = []

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = changed.append
    view._custom_vocab_tag_editor._input_field.value = " Puripuly  Puripuly  \n "  # noqa: SLF001

    view._custom_vocab_tag_editor._input_field.on_change(None)  # noqa: SLF001

    assert view._custom_vocab_tag_editor._input_field.value == ""  # noqa: SLF001
    assert settings.intent.stt.custom_terms == {"ko": ["Puripuly"], "en": ["Avatar"]}
    assert _custom_vocab_chip_terms(view) == ["Puripuly"]
    assert changed == []


def test_custom_vocabulary_typing_add_input_does_not_emit_or_persist(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, source_language="ko")
    settings = _vnext(settings, custom_terms={"ko": ["Puripuly"], "en": ["Avatar"]})
    changed: list[AppSettingsVNext] = []

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = changed.append

    view._custom_vocab_tag_editor._input_field.value = "Puripuly\nVRChat"  # noqa: SLF001

    assert changed == []
    assert settings.intent.stt.custom_terms == {"ko": ["Puripuly"], "en": ["Avatar"]}
    assert view._custom_vocab_tag_editor._input_field.value == "Puripuly\nVRChat"  # noqa: SLF001


def test_custom_vocabulary_remove_control_persists_current_bucket_and_emits_once(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, source_language="ko")
    settings = _vnext(settings, custom_terms={"ko": ["Puripuly", "VRChat"], "en": ["Avatar"]})
    settings = _vnext(settings, custom_vocabulary_enabled=True)
    changed: list[AppSettingsVNext] = []

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = changed.append

    chip = view._custom_vocab_tag_editor._chips_wrap.controls[0]  # noqa: SLF001
    chip.on_click(None)

    assert settings_events.settings.intent.stt.custom_vocabulary_enabled is True
    assert settings_events.settings.intent.stt.custom_terms == {"ko": ["VRChat"], "en": ["Avatar"]}
    assert _custom_vocab_chip_terms(view) == ["VRChat"]
    assert len(changed) == 1
    assert changed[-1].intent.stt.custom_terms == settings_events.settings.intent.stt.custom_terms


def test_custom_vocabulary_remove_last_term_derives_disabled_state(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, source_language="ko")
    settings = _vnext(settings, custom_terms={"ko": ["Puripuly"], "en": []})
    settings = _vnext(settings, custom_vocabulary_enabled=True)
    changed: list[AppSettingsVNext] = []

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = changed.append

    view._on_custom_vocabulary_remove_term("Puripuly")

    assert settings_events.settings.intent.stt.custom_terms == {"ko": [], "en": []}
    assert settings_events.settings.intent.stt.custom_vocabulary_enabled is False
    assert _custom_vocab_chip_terms(view) == []
    assert len(changed) == 1
    assert changed[-1].intent.stt.custom_vocabulary_enabled is False


def test_custom_vocabulary_add_caps_partial_terms_and_shows_snackbar(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, source_language="ko")
    existing_terms = [f"term-{i:03d}" for i in range(99)]
    settings = _vnext(settings, custom_terms={"ko": existing_terms, "en": ["Avatar"]})
    settings = _vnext(settings, custom_vocabulary_enabled=True)
    changed: list[AppSettingsVNext] = []
    snackbars: list[tuple[str, str]] = []

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = changed.append
    view.show_snackbar = lambda msg, bg: snackbars.append((msg, bg))

    field = view._custom_vocab_tag_editor._input_field
    field.value = "fits overflow"
    field.on_change(None)

    assert settings_events.settings.intent.stt.custom_terms == {
        "ko": [*existing_terms, "fits"],
        "en": ["Avatar"],
    }
    assert settings_events.settings.intent.stt.custom_vocabulary_enabled is True
    assert _custom_vocab_chip_terms(view)[-1] == "fits"
    assert len(changed) == 1
    assert snackbars == [
        (t("snackbar.custom_vocabulary_limit", max_terms=100), settings_view.COLOR_WARNING)
    ]


def test_custom_vocabulary_add_when_bucket_full_shows_limit_without_emit(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    settings = _vnext(settings, source_language="ko")
    existing_terms = [f"term-{i:03d}" for i in range(100)]
    settings = _vnext(settings, custom_terms={"ko": existing_terms, "en": []})
    settings = _vnext(settings, custom_vocabulary_enabled=True)
    changed: list[AppSettingsVNext] = []
    snackbars: list[tuple[str, str]] = []

    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    settings_events.on_change = changed.append
    view.show_snackbar = lambda msg, bg: snackbars.append((msg, bg))

    field = view._custom_vocab_tag_editor._input_field
    field.value = "overflow"
    field.on_submit(None)

    assert settings.intent.stt.custom_terms == {"ko": existing_terms, "en": []}
    assert settings.intent.stt.custom_vocabulary_enabled is True
    assert _custom_vocab_chip_terms(view) == existing_terms
    assert changed == []
    assert snackbars == [
        (t("snackbar.custom_vocabulary_limit", max_terms=100), settings_view.COLOR_WARNING)
    ]


def test_on_qwen_region_selected_updates_provider_draft(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = AppSettingsVNext()
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    view._on_qwen_region_selected(QwenRegion.SINGAPORE.value)

    assert view._provider_draft is not None
    assert view._provider_draft.qwen_region is QwenRegion.SINGAPORE


def test_settings_subtab_shell_preserves_per_tab_scroll_state(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    shell = view._settings_subtab_shell

    api_body = shell.body_by_key["api"]
    general_body = shell.body_by_key["general"]

    shell.record_scroll("api", SimpleNamespace(pixels=144.0))
    shell.select_tab("general")
    shell.record_scroll("general", SimpleNamespace(pixels=320.0))
    shell.select_tab("api")

    assert shell.active_key == "api"
    assert api_body.scroll == ft.ScrollMode.AUTO
    assert general_body.scroll == ft.ScrollMode.AUTO
    assert shell.scroll_offsets["api"] == 144.0
    assert shell.scroll_offsets["general"] == 320.0
    assert api_body.visible is True
    assert general_body.visible is False


async def test_settings_scroll_remembers_offset_without_triggering_page_diff(monkeypatch):
    ft.context.reset_auto_update()
    connection = Connection()
    connection.pubsubhub = PubSubHub()
    sent = []
    monkeypatch.setattr(connection, "send_message", sent.append)
    session = Session(connection)
    label = ft.Text("Before")
    button = ft.TextButton("Edit", on_click=lambda: setattr(label, "value", "After"))
    shell = subtab_shell_module.TextSubtabShell(
        tabs=[subtab_shell_module.TextSubtab("api", "API", (label, button))]
    )
    session.page.controls.append(shell)
    msgpack.packb(
        session.get_page_patch(), default=configure_encode_object_for_msgpack(ft.BaseControl)
    )
    diff = Mock(wraps=session.patch_control)
    monkeypatch.setattr(session, "patch_control", diff)

    body = shell.body_by_key["api"]
    await asyncio.create_task(
        session.dispatch_event(
            body._i,
            "scroll",
            {
                "event_type": "update",
                "pixels": 72.5,
                "min_scroll_extent": 0,
                "max_scroll_extent": 300,
                "viewport_dimension": 100,
                "scroll_delta": 12.5,
            },
        )
    )
    assert shell.scroll_offsets["api"] == 72.5
    diff.assert_not_called()

    await asyncio.create_task(session.dispatch_event(button._i, "click", {}))
    assert label.value == "After"
    assert any(isinstance(message.body, PatchControlBody) for message in sent)


def test_settings_subtab_shell_restores_scroll_on_tab_switch_for_mounted_body(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    shell = view._settings_subtab_shell
    api_body = shell.body_by_key["api"]
    scroll_calls: list[tuple[float, int]] = []

    monkeypatch.setattr(type(api_body), "page", property(lambda self: object()))
    monkeypatch.setattr(
        api_body,
        "scroll_to",
        lambda **kwargs: scroll_calls.append((kwargs["offset"], kwargs["duration"])),
    )

    shell.record_scroll("api", SimpleNamespace(pixels=144.0))
    shell.select_tab("general")
    shell.select_tab("api")

    assert scroll_calls == [(144.0, 0)]


def test_settings_subtab_bar_matches_bottom_nav_family_structure(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    shell = view._settings_subtab_shell
    main_nav = BottomNavBar(on_change=lambda _idx: None)

    buttons = [shell.button_by_key[key] for key in settings_view._SETTINGS_SUBTAB_ORDER]
    dividers = [
        control for control in shell.subtab_row.controls if isinstance(control, ft.VerticalDivider)
    ]
    border = shell.subtab_bar.border
    nav_row = main_nav.content
    nav_dividers = [
        control for control in nav_row.controls if isinstance(control, ft.VerticalDivider)
    ]

    assert shell.subtab_bar.content is shell.subtab_row
    assert shell.controls[-1] is shell.subtab_bar
    assert shell.spacing == 0
    assert shell.subtab_row.expand is True
    assert shell.subtab_row.wrap is False
    assert shell.subtab_row.scroll is None
    assert shell.subtab_row.spacing == 0
    assert all(isinstance(button, ft.Container) for button in buttons)
    assert all(button.expand is True for button in buttons)
    assert all(button.alignment == ft.Alignment.CENTER for button in buttons)
    assert all(callable(button.on_click) for button in buttons)
    assert all(callable(button.on_hover) for button in buttons)
    assert all(isinstance(button.content, ft.Text) for button in buttons)
    assert len(dividers) == len(settings_view._SETTINGS_SUBTAB_ORDER) - 1
    assert shell.subtab_bar.bgcolor == main_nav.bgcolor
    assert shell.subtab_bar.height == int(main_nav.height * 0.8)
    assert shell.subtab_bar.border_radius is None
    assert border.top.width == main_nav.border.top.width
    assert border.top.color == main_nav.border.top.color
    assert border.left.style == ft.BorderStyle.NONE
    assert border.right.style == ft.BorderStyle.NONE
    assert border.bottom.style == ft.BorderStyle.NONE
    assert shell.subtab_bar.padding is None
    assert len(nav_dividers) == len(dividers)
    assert all(divider.width == nav_dividers[0].width for divider in dividers)
    assert all(divider.thickness == nav_dividers[0].thickness for divider in dividers)
    assert all(divider.color == nav_dividers[0].color for divider in dividers)
    assert _subtab_text_color(buttons[0]) == subtab_shell_module.COLOR_PRIMARY
    assert _subtab_text_color(buttons[1]) == subtab_shell_module.COLOR_SECONDARY

    buttons[1].on_hover(SimpleNamespace(data="true"))
    assert _subtab_text_color(buttons[1]) == subtab_shell_module.COLOR_PRIMARY

    buttons[1].on_hover(SimpleNamespace(data="false"))
    assert _subtab_text_color(buttons[1]) == subtab_shell_module.COLOR_SECONDARY

    buttons[1].on_click(SimpleNamespace())
    assert shell.active_key == "photo"
    assert _subtab_text_color(buttons[0]) == subtab_shell_module.COLOR_SECONDARY
    assert _subtab_text_color(buttons[1]) == subtab_shell_module.COLOR_PRIMARY


def test_text_subtab_shell_keeps_floating_treatment_when_bar_is_top() -> None:
    from puripuly_heart.ui.components.subtab_shell import TextSubtab, TextSubtabShell

    shell = TextSubtabShell(
        title=ft.Text("Settings"),
        tabs=[
            TextSubtab("api", "API", (ft.Text("One"),)),
            TextSubtab("general", "General", (ft.Text("Two"),)),
        ],
    )

    assert shell.controls == [shell.title_region, shell.subtab_bar, shell.body_host]
    assert shell.spacing == 16
    assert shell.subtab_row.scroll == ft.ScrollMode.AUTO
    assert shell.subtab_row.spacing == 8
    assert shell.subtab_bar.bgcolor == subtab_shell_module.COLOR_SURFACE
    assert _button_style_value(shell.button_by_key["api"], "bgcolor") == (
        subtab_shell_module.COLOR_PRIMARY_CONTAINER
    )
    assert _button_style_value(shell.button_by_key["general"], "bgcolor") == (ft.Colors.TRANSPARENT)


def test_text_subtab_shell_rejects_duplicate_keys() -> None:
    from puripuly_heart.ui.components.subtab_shell import TextSubtab, TextSubtabShell

    with pytest.raises(ValueError, match="unique tab keys"):
        TextSubtabShell(
            title=ft.Text("Settings"),
            tabs=[
                TextSubtab("api", "API", (ft.Text("One"),)),
                TextSubtab("api", "Again", (ft.Text("Two"),)),
            ],
        )


def test_text_subtab_shell_rejects_unknown_initial_key() -> None:
    from puripuly_heart.ui.components.subtab_shell import TextSubtab, TextSubtabShell

    with pytest.raises(ValueError, match="Unknown initial tab key"):
        TextSubtabShell(
            title=ft.Text("Settings"),
            tabs=[
                TextSubtab("api", "API", (ft.Text("One"),)),
                TextSubtab("general", "General", (ft.Text("Two"),)),
            ],
            initial_key="overlay",
        )


def test_text_subtab_shell_can_render_without_title_and_pin_subtab_bar_to_bottom() -> None:
    from puripuly_heart.ui.components.subtab_shell import TextSubtab, TextSubtabShell

    shell = TextSubtabShell(
        title=None,
        tabs=[
            TextSubtab("api", "API", (ft.Text("One"),)),
            TextSubtab("general", "General", (ft.Text("Two"),)),
        ],
        subtab_bar_position="bottom",
    )

    assert shell.title_region is None
    assert isinstance(shell.body_region, ft.Container)
    assert shell.body_region.content is shell.body_host
    assert shell.controls == [shell.body_region, shell.subtab_bar]


@pytest.mark.parametrize("channel", ["self", "peer"])
def test_gemini_key_visibility_tracks_stt_selection(
    monkeypatch: pytest.MonkeyPatch, settings_events, channel: str
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=AppSettingsVNext())
    assert view._gemini_key.visible is False
    assert view._api_keys_card.visible is False
    select_provider = view._on_stt_selected if channel == "self" else view._on_peer_stt_selected

    select_provider(STTProviderName.GEMINI_TRANSCRIBE.value)

    assert view._gemini_key.visible is True
    assert view._api_keys_card.visible is True

    select_provider(STTProviderName.LOCAL_CPU_AUTO.value)

    assert view._gemini_key.visible is False
    assert view._api_keys_card.visible is False


def test_update_api_visibility_shows_selected_cloud_free_tier_keys_when_rolling_on(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(stt_provider=STTProviderName.ROLLING_FREE.value)
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    assert view._gemini_key.visible is True
    assert view._deepgram_key.visible is False
    assert view._elevenlabs_scribe_key.visible is False
    assert view._cloud_free_tier_text.content.value == t(
        "settings.cloud_free_tier.count",
        count=1,
    )
    assert view._cloud_free_tier_text.on_click is not None
    assert view._cloud_free_tier_card.ignore_interactions is False

    settings = _vnext(
        stt_provider=STTProviderName.ROLLING_FREE.value,
        cloud_free_tier_providers=[
            STTProviderName.GEMINI_TRANSCRIBE.value,
            STTProviderName.DEEPGRAM.value,
        ],
    )
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    assert view._gemini_key.visible is True
    assert view._deepgram_key.visible is True
    assert view._elevenlabs_scribe_key.visible is False


def test_recommended_cloud_modal_places_qwen_audio_below_soniox(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    assert STTProviderName.ROLLING_FREE in settings_view._STT_UI_PROVIDERS
    assert settings_view._STT_SECTION_BY_PROVIDER[STTProviderName.SONIOX] == (
        "settings.stt.section.recommended_cloud"
    )
    assert settings_view._STT_SECTION_BY_PROVIDER[STTProviderName.QWEN_AUDIO] == (
        "settings.stt.section.recommended_cloud"
    )
    for provider in (
        STTProviderName.DEEPGRAM,
        STTProviderName.GEMINI_TRANSCRIBE,
        STTProviderName.ELEVENLABS_SCRIBE,
    ):
        assert settings_view._STT_SECTION_BY_PROVIDER[provider] == "settings.stt.section.cloud"
    recommended_cloud_providers = [
        provider
        for provider in settings_view._STT_UI_PROVIDERS
        if settings_view._STT_SECTION_BY_PROVIDER.get(provider)
        == "settings.stt.section.recommended_cloud"
    ]
    assert recommended_cloud_providers.index(STTProviderName.QWEN_AUDIO) == (
        recommended_cloud_providers.index(STTProviderName.SONIOX) + 1
    )

    view, _ = _make_settings_view(monkeypatch, settings_events)
    for provider in (
        STTProviderName.DEEPGRAM,
        STTProviderName.GEMINI_TRANSCRIBE,
        STTProviderName.ELEVENLABS_SCRIBE,
    ):
        assert view._stt_option_item(provider).description == ""
    assert view._stt_option_item(STTProviderName.QWEN_AUDIO).description == t(
        "provider.qwen_audio.description"
    )
    rolling_option = view._stt_option_item(STTProviderName.ROLLING_FREE)
    assert "\n" not in rolling_option.label
    assert rolling_option.label == t("provider.rolling_free").replace("\n", " ")


def test_update_api_visibility_shows_selected_cloud_free_tier_keys_when_peer_rolling(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(peer_stt_provider=STTProviderName.ROLLING_FREE.value)
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    assert view._gemini_key.visible is True
    assert view._deepgram_key.visible is False
    assert view._elevenlabs_scribe_key.visible is False
    assert view._cloud_free_tier_text.on_click is not None
    assert view._cloud_free_tier_card.ignore_interactions is False


def test_cloud_free_tier_modal_is_single_column_multi_select(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    captured: dict[str, object] = {}

    class DummyModal:
        def __init__(self, _page, title, options, _on_select, **kwargs):
            captured["title"] = title
            captured["options"] = options
            captured["kwargs"] = kwargs

        def open(self, current) -> None:
            captured["current"] = current

    monkeypatch.setattr(settings_view, "SettingsModal", DummyModal)
    view, _ = _make_settings_view(monkeypatch, settings_events)
    attach_dummy_page(monkeypatch, view)
    settings_events.load(
        view,
        _vnext(stt_provider=STTProviderName.ROLLING_FREE.value),
        config_path=Path("settings.json"),
    )
    view._on_cloud_free_tier_click(None)

    assert captured["title"] == t("settings.cloud_free_tier.modal_title")
    assert "\n" in captured["title"]
    assert captured["kwargs"]["show_description"] is False
    assert captured["kwargs"]["multi_select"] is True
    assert [option.value for option in captured["options"]] == [
        STTProviderName.ELEVENLABS_SCRIBE.value,
        STTProviderName.GEMINI_TRANSCRIBE.value,
        STTProviderName.DEEPGRAM.value,
    ]
    assert [option.label for option in captured["options"]] == [
        t("provider.elevenlabs_scribe"),
        t("provider.gemini_transcribe"),
        t("provider.deepgram"),
    ]
    assert captured["current"] == (STTProviderName.GEMINI_TRANSCRIBE.value,)


def test_cloud_free_tier_selection_gates_member_api_keys(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(
        view,
        _vnext(stt_provider=STTProviderName.ROLLING_FREE.value),
        config_path=Path("settings.json"),
    )

    view._on_cloud_free_tier_changed(
        (
            STTProviderName.GEMINI_TRANSCRIBE.value,
            STTProviderName.ELEVENLABS_SCRIBE.value,
        )
    )

    assert view._gemini_key.visible is True
    assert view._elevenlabs_scribe_key.visible is True
    assert view._deepgram_key.visible is False
    assert view._cloud_free_tier_text.content.value == t(
        "settings.cloud_free_tier.count",
        count=2,
    )

    view._on_cloud_free_tier_changed((STTProviderName.ELEVENLABS_SCRIBE.value,))

    assert view._gemini_key.visible is False
    assert view._elevenlabs_scribe_key.visible is True
    assert view._deepgram_key.visible is False


def test_cloud_free_tier_change_applies_providers(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, AppSettingsVNext(), config_path=Path("settings.json"))
    applied: list[bool] = []
    view.on_providers_changed = lambda: applied.append(True)

    view._on_cloud_free_tier_changed(
        (
            STTProviderName.GEMINI_TRANSCRIBE.value,
            STTProviderName.DEEPGRAM.value,
        )
    )

    assert applied == [True]


def test_dedicated_deepgram_stt_still_shows_deepgram_key(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    settings = _vnext(stt_provider=STTProviderName.DEEPGRAM.value)
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)
    settings_events.load(view, settings, config_path=Path("settings.json"))

    assert view._deepgram_key.visible is True
    assert view._cloud_free_tier_text.content.value == t("settings.cloud_free_tier.inactive")
    assert view._cloud_free_tier_text.on_click is None
    assert view._cloud_free_tier_card.ignore_interactions is True


def test_cloud_free_tier_card_is_inactive_without_auto_select(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    attach_dummy_page(monkeypatch, view)
    captured: dict[str, object] = {}

    class DummyModal:
        def __init__(self, _page, title, options, _on_select, **kwargs):
            captured["title"] = title

        def open(self, current) -> None:
            captured["opened"] = current

    monkeypatch.setattr(settings_view, "SettingsModal", DummyModal)
    settings_events.load(view, AppSettingsVNext(), config_path=Path("settings.json"))

    assert view._deepgram_key.visible is False
    assert view._elevenlabs_scribe_key.visible is False
    assert view._cloud_free_tier_text.content.value == t("settings.cloud_free_tier.inactive")
    assert view._cloud_free_tier_text.on_click is None
    assert view._cloud_free_tier_card.ignore_interactions is True

    view._on_cloud_free_tier_click(None)
    assert captured == {}


class ProviderApplyBackend:
    def __init__(self, settings: AppSettingsVNext, *, result: bool = True) -> None:
        self.settings = settings
        self.result = result
        self.applied_settings: list[AppSettingsVNext] = []
        self.apply_started: asyncio.Event | None = None
        self.release_apply: asyncio.Event | None = None
        self.view: settings_view.SettingsView | None = None

    async def apply_providers(self, settings: AppSettingsVNext) -> bool:
        self.applied_settings.append(settings)
        if self.apply_started is not None:
            self.apply_started.set()
        if self.release_apply is not None:
            await self.release_apply.wait()
        if self.result:
            self.settings = settings
        self.refresh_settings_projection()
        return self.result

    def refresh_settings_projection(self, *, preserve_custom_vocab_draft: bool = False) -> bool:
        if self.view is None:
            return False
        provider, general, prompt, overlay = settings_view_surface_snapshots(self.settings)
        self.view.load_from_settings(
            provider=provider,
            general=general,
            prompt=prompt,
            overlay=overlay,
            config_path=Path("settings.json"),
            preserve_custom_vocab_draft=preserve_custom_vocab_draft,
        )
        return True


def _make_provider_apply_app(
    view: settings_view.SettingsView,
    backend: ProviderApplyBackend,
) -> tuple[TranslatorApp, list[Callable[[], Awaitable[None]]]]:

    backend.view = view
    app = TranslatorApp.__new__(TranslatorApp)
    app._current_tab = 2
    app.view_settings = view
    app.view_dashboard = object()
    app.view_about = object()
    app.content_area = SimpleNamespace(content=None, padding=None, update=lambda: None)
    app._close_open_dialog_for_navigation = lambda: None
    scheduled: list[Callable[[], Awaitable[None]]] = []
    app._queue_settings_mutation_task = scheduled.append
    app._ui_application = compose_test_ui_application_boundary(backend)
    return app, scheduled


def _provider_baseline() -> AppSettingsVNext:
    return _vnext(
        stt_provider=STTProviderName.SONIOX.value,
        peer_stt_provider=STTProviderName.SONIOX.value,
    )


def _stage_peer_provider(
    monkeypatch: pytest.MonkeyPatch,
    settings_events,
    settings: AppSettingsVNext,
):
    view, _store = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, settings, config_path=Path("settings.json"))
    view._on_peer_stt_selected(STTProviderName.ROLLING_FREE.value)
    return view


@pytest.mark.asyncio
async def test_failed_provider_apply_retains_the_settings_draft(
    settings_events,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = _provider_baseline()
    view = _stage_peer_provider(monkeypatch, settings_events, baseline)
    backend = ProviderApplyBackend(baseline, result=False)
    app, scheduled = _make_provider_apply_app(view, backend)

    app._on_nav_change(0)
    await scheduled[0]()

    pending = view._build_provider_apply_intent()
    assert backend.settings is baseline
    assert pending is not None
    assert any(
        isinstance(edit, PeerSttProviderEdit) and edit.provider == STTProviderName.ROLLING_FREE
        for edit in pending.edits
    )
    assert view.has_provider_changes is True


@pytest.mark.asyncio
async def test_provider_apply_preserves_unrelated_external_settings_edits(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    baseline = _provider_baseline()
    view = _stage_peer_provider(monkeypatch, settings_events, baseline)
    latest = _vnext(baseline, locale="ja", target_language="fr")
    backend = ProviderApplyBackend(latest)
    settings_events.load(view, latest, config_path=Path("settings.json"))
    app, scheduled = _make_provider_apply_app(view, backend)

    app._on_nav_change(0)
    await scheduled[0]()

    assert backend.settings.intent.ui.locale == "ja"
    assert backend.settings.intent.languages.target_language == "fr"
    assert backend.settings.intent.peer_stt.provider == STTProviderName.ROLLING_FREE.value


@pytest.mark.asyncio
async def test_provider_apply_uses_local_draft_over_same_field_external_edit(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    baseline = _provider_baseline()
    view = _stage_peer_provider(monkeypatch, settings_events, baseline)
    latest = _vnext(
        baseline,
        peer_stt_provider=STTProviderName.DEEPGRAM.value,
        locale="ja",
    )
    backend = ProviderApplyBackend(latest)
    settings_events.load(view, latest, config_path=Path("settings.json"))
    dialogs: list[object] = []
    attach_dummy_page(
        monkeypatch,
        view,
        page=SimpleNamespace(show_dialog=dialogs.append),
    )
    app, scheduled = _make_provider_apply_app(view, backend)

    app._on_nav_change(0)
    await scheduled[0]()

    assert backend.settings.intent.peer_stt.provider == STTProviderName.ROLLING_FREE.value
    assert backend.settings.intent.ui.locale == "ja"
    assert view.has_provider_changes is False
    assert dialogs == []


@pytest.mark.asyncio
async def test_translation_apply_clears_draft_after_history_order_changes(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    baseline = _vnext(
        model=TranslationModel.GPT_6_LUNA,
        connection=TranslationConnection.OFFICIAL_BYOK,
        connection_history={
            TranslationModel.GEMMA4_26B_31B.value: TranslationConnection.MANAGED,
            TranslationModel.GPT_6_LUNA.value: TranslationConnection.OFFICIAL_BYOK,
        },
    )
    view, _store = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, baseline, config_path=Path("settings.json"))
    view._on_llm_selected(TranslationModel.DEEPSEEK_V4_FLASH_41.value)
    backend = ProviderApplyBackend(baseline)
    app, scheduled = _make_provider_apply_app(view, backend)

    app._on_nav_change(0)
    await scheduled[0]()

    assert backend.settings.intent.translation.model == TranslationModel.DEEPSEEK_V4_FLASH_41.value
    assert backend.settings.intent.translation.connection_history == {
        TranslationModel.GEMMA4_26B_31B.value: TranslationConnection.MANAGED.value,
        TranslationModel.GPT_6_LUNA.value: TranslationConnection.OFFICIAL_BYOK.value,
        TranslationModel.DEEPSEEK_V4_FLASH_41.value: TranslationConnection.MANAGED.value,
    }
    assert view.has_provider_changes is False
    assert view._build_provider_apply_intent().edits == ()


@pytest.mark.asyncio
async def test_successful_provider_apply_acknowledgement_clears_the_draft(
    settings_events,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = _provider_baseline()
    view = _stage_peer_provider(monkeypatch, settings_events, baseline)
    backend = ProviderApplyBackend(baseline)
    app, scheduled = _make_provider_apply_app(view, backend)

    app._on_nav_change(0)
    await scheduled[0]()

    assert backend.settings.intent.peer_stt.provider == STTProviderName.ROLLING_FREE.value
    assert view.has_provider_changes is False


@pytest.mark.asyncio
async def test_provider_apply_acknowledgement_preserves_edits_staged_while_pending(
    settings_events,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = _provider_baseline()
    view = _stage_peer_provider(monkeypatch, settings_events, baseline)
    backend = ProviderApplyBackend(baseline)
    backend.apply_started = asyncio.Event()
    backend.release_apply = asyncio.Event()
    app, scheduled = _make_provider_apply_app(view, backend)

    app._on_nav_change(0)
    apply_task = asyncio.create_task(scheduled[0]())
    await backend.apply_started.wait()
    view._on_stt_selected(STTProviderName.ROLLING_FREE.value)
    backend.release_apply.set()
    await apply_task

    assert backend.settings.intent.peer_stt.provider == STTProviderName.ROLLING_FREE.value
    assert backend.settings.intent.stt.provider == STTProviderName.SONIOX.value
    assert view.has_provider_changes is True
    pending = view._build_provider_apply_intent()
    assert pending is not None
    assert any(
        isinstance(edit, SelfSttProviderEdit) and edit.provider == STTProviderName.ROLLING_FREE
        for edit in pending.edits
    )


@pytest.mark.asyncio
async def test_provider_apply_acknowledgement_preserves_a_newer_edit_to_the_same_field(
    settings_events,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = _provider_baseline()
    view = _stage_peer_provider(monkeypatch, settings_events, baseline)
    backend = ProviderApplyBackend(baseline)
    backend.apply_started = asyncio.Event()
    backend.release_apply = asyncio.Event()
    app, scheduled = _make_provider_apply_app(view, backend)

    app._on_nav_change(0)
    apply_task = asyncio.create_task(scheduled[0]())
    await backend.apply_started.wait()
    view._on_peer_stt_selected(STTProviderName.DEEPGRAM.value)
    backend.release_apply.set()
    await apply_task

    assert backend.settings.intent.peer_stt.provider == STTProviderName.ROLLING_FREE.value
    assert view.has_provider_changes is True
    assert view._build_settings_with_provider_draft().peer_stt_provider == STTProviderName.DEEPGRAM
    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert PeerSttProviderEdit(STTProviderName.DEEPGRAM) in pending.edits


@pytest.mark.asyncio
async def test_provider_auto_apply_keeps_prompt_staged_after_request(
    settings_events,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = _provider_baseline()
    view = _stage_peer_provider(monkeypatch, settings_events, baseline)
    backend = ProviderApplyBackend(baseline)
    backend.apply_started = asyncio.Event()
    backend.release_apply = asyncio.Event()
    app, scheduled = _make_provider_apply_app(view, backend)
    app._log_basic = lambda _message: None

    app._on_providers_changed()
    apply_task = asyncio.create_task(scheduled[0]())
    await backend.apply_started.wait()
    view._on_prompt_change("NEW PROMPT")
    backend.release_apply.set()
    await apply_task

    assert backend.settings.intent.prompts.system_prompt_override != "NEW PROMPT"
    assert view.has_provider_changes is False
    assert view.has_pending_prompt_changes is True
    assert view._prompt_editor.value == "NEW PROMPT"
    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert SystemPromptEdit("NEW PROMPT") in pending.edits


@pytest.mark.asyncio
async def test_provider_apply_acknowledgement_preserves_a_newer_prompt_edit(
    settings_events,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = _provider_baseline()
    view = _stage_peer_provider(monkeypatch, settings_events, baseline)
    view._on_prompt_change("FIRST PROMPT")
    backend = ProviderApplyBackend(baseline)
    backend.apply_started = asyncio.Event()
    backend.release_apply = asyncio.Event()
    app, scheduled = _make_provider_apply_app(view, backend)

    app._on_nav_change(0)
    apply_task = asyncio.create_task(scheduled[0]())
    await backend.apply_started.wait()
    view._on_prompt_change("SECOND PROMPT")
    backend.release_apply.set()
    await apply_task

    assert backend.settings.intent.prompts.system_prompt_override == "FIRST PROMPT"
    assert view.has_provider_changes is False
    assert view.has_pending_prompt_changes is True
    assert view._prompt_editor.value == "SECOND PROMPT"
    pending = view.build_provider_apply_settings()
    assert pending is not None
    assert SystemPromptEdit("SECOND PROMPT") in pending.edits


class PromptApplyBackend:
    def __init__(self, view: settings_view.SettingsView, settings: AppSettingsVNext) -> None:
        self.view = view
        self.settings = settings
        self.succeed = True
        self.apply_started = asyncio.Event()
        self.release_apply = asyncio.Event()

    async def apply_settings(
        self,
        settings: AppSettingsVNext,
        *,
        provider_requested: bool = False,
    ) -> bool:
        self.apply_started.set()
        await self.release_apply.wait()
        if self.succeed:
            self.settings = settings
        self.refresh_settings_projection()
        return self.succeed

    def refresh_settings_projection(self, *, preserve_custom_vocab_draft: bool = False) -> bool:
        provider, general, prompt, overlay = settings_view_surface_snapshots(self.settings)
        self.view.load_from_settings(
            provider=provider,
            general=general,
            prompt=prompt,
            overlay=overlay,
            config_path=Path("settings.json"),
            preserve_custom_vocab_draft=preserve_custom_vocab_draft,
        )
        return True


def _make_prompt_apply_app(
    monkeypatch: pytest.MonkeyPatch,
    settings_events,
) -> tuple[
    TranslatorApp,
    settings_view.SettingsView,
    PromptApplyBackend,
    list[Callable[[], Awaitable[None]]],
]:
    baseline = AppSettingsVNext()
    view, _store = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, baseline, config_path=Path("settings.json"))
    backend = PromptApplyBackend(view, baseline)
    app, scheduled = _make_provider_apply_app(view, backend)
    view.on_prompt_apply_settings = app._on_prompt_apply_settings
    return app, view, backend, scheduled


@pytest.mark.asyncio
@pytest.mark.parametrize("apply_on_navigation", [False, True])
async def test_prompt_apply_preserves_newer_uncommitted_edit_and_can_apply_it_later(
    settings_events,
    monkeypatch: pytest.MonkeyPatch,
    apply_on_navigation: bool,
) -> None:
    app, view, backend, scheduled = _make_prompt_apply_app(monkeypatch, settings_events)

    view._on_prompt_change("FIRST PROMPT")
    if apply_on_navigation:
        app._on_nav_change(0)
    else:
        view._on_prompt_commit("FIRST PROMPT")
    apply_a = asyncio.create_task(scheduled.pop(0)())
    await backend.apply_started.wait()
    view._on_prompt_change("SECOND PROMPT")
    backend.release_apply.set()
    await apply_a

    assert backend.settings.intent.prompts.system_prompt_override == "FIRST PROMPT"
    assert view._prompt_editor.value == "SECOND PROMPT"
    assert view.has_pending_prompt_changes is True
    assert SystemPromptEdit("SECOND PROMPT") in view._build_provider_apply_intent().edits

    view._on_prompt_commit("SECOND PROMPT")
    await scheduled.pop(0)()

    assert backend.settings.intent.prompts.system_prompt_override == "SECOND PROMPT"
    assert view._prompt_editor.value == "SECOND PROMPT"
    assert view.has_pending_prompt_changes is False


@pytest.mark.asyncio
async def test_failed_prompt_apply_keeps_submitted_edit_for_retry(
    settings_events,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _app, view, backend, scheduled = _make_prompt_apply_app(monkeypatch, settings_events)
    backend.succeed = False
    backend.release_apply.set()

    view._on_prompt_change("RETRY PROMPT")
    view._on_prompt_commit("RETRY PROMPT")
    await scheduled.pop(0)()

    assert backend.settings.intent.prompts.system_prompt_override != "RETRY PROMPT"
    assert view._prompt_editor.value == "RETRY PROMPT"
    assert view.has_pending_prompt_changes is True
    assert SystemPromptEdit("RETRY PROMPT") in view._build_provider_apply_intent().edits

    backend.succeed = True
    view._on_prompt_commit("RETRY PROMPT")
    await scheduled.pop(0)()

    assert backend.settings.intent.prompts.system_prompt_override == "RETRY PROMPT"
    assert view.has_pending_prompt_changes is False


@pytest.mark.asyncio
@pytest.mark.parametrize("apply_on_navigation", [False, True])
async def test_prompt_apply_uses_local_draft_over_external_prompt_edit(
    settings_events,
    monkeypatch: pytest.MonkeyPatch,
    apply_on_navigation: bool,
) -> None:
    app, view, backend, scheduled = _make_prompt_apply_app(monkeypatch, settings_events)
    view._on_prompt_change("LOCAL PROMPT")
    backend.settings = _vnext(backend.settings, system_prompt="EXTERNAL PROMPT", locale="ja")
    backend.refresh_settings_projection()
    backend.release_apply.set()

    assert view._prompt_editor.value == "LOCAL PROMPT"
    if apply_on_navigation:
        app._on_nav_change(0)
    else:
        view._on_prompt_commit("LOCAL PROMPT")
    await scheduled.pop(0)()

    assert backend.settings.intent.prompts.system_prompt_override == "LOCAL PROMPT"
    assert backend.settings.intent.ui.locale == "ja"
    assert view.has_pending_prompt_changes is False


def _qwen_view_settings(
    *,
    region: str = QwenRegion.BEIJING.value,
    beijing_host: str = "",
) -> AppSettingsVNext:
    settings = _vnext(llm="qwen", stt_provider="qwen_audio", qwen_region=region)
    if not beijing_host:
        return settings
    translation = settings.intent.translation
    return replace(
        settings,
        intent=replace(
            settings.intent,
            translation=replace(
                translation,
                qwen=replace(
                    translation.qwen,
                    beijing=AlibabaRegionalSettings("workspace_dedicated", beijing_host, 1),
                ),
            ),
        ),
    )


def test_qwen_api_host_selects_its_region_and_disables_region_button(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, _qwen_view_settings(), config_path=Path("settings.json"))
    applied: list[None] = []
    view.on_providers_changed = lambda: applied.append(None)

    assert view._qwen_region_btn.disabled is False
    assert view._qwen_api_host_row.visible is True
    assert view._qwen_api_host.label == t("settings.qwen_api_host")
    assert view._qwen_api_host_status == "idle"

    view._qwen_api_host.value = "https://Work-9.AP-Southeast-1.maas.aliyuncs.com/compatible-mode/v1"
    view._on_qwen_api_host_change_end(None)

    assert view._qwen_api_host.value == "work-9.ap-southeast-1.maas.aliyuncs.com"
    assert view._qwen_api_host_status == "success"
    assert view._qwen_region_btn.disabled is True
    assert view._qwen_region_btn.content == (f"{t('settings.qwen_region')} {t('region.singapore')}")
    assert view._alibaba_key_singapore.visible is True
    assert view._alibaba_key_beijing.visible is False
    assert len(applied) == 1
    pending = view.build_provider_apply_settings()
    qwen = apply_provider_intent(settings_events.settings, pending).intent.translation.qwen
    assert qwen.region == QwenRegion.SINGAPORE.value
    assert qwen.singapore.endpoint_mode == "workspace_dedicated"
    assert qwen.singapore.api_host == "work-9.ap-southeast-1.maas.aliyuncs.com"
    assert qwen.beijing.endpoint_mode == "legacy_shared"


def test_invalid_qwen_api_host_is_rejected_without_staging_or_echo(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(view, _qwen_view_settings(), config_path=Path("settings.json"))
    applied: list[None] = []
    view.on_providers_changed = lambda: applied.append(None)
    toasts: list[str] = []
    view.show_snackbar = lambda message, _bgcolor: toasts.append(message)

    view._qwen_api_host.value = "https://user:sk-secret@dashscope.aliyuncs.com"
    view._on_qwen_api_host_change_end(None)
    view._on_qwen_api_host_change_end(None)

    assert toasts == [t("settings.qwen_api_host.invalid")]
    assert view._qwen_api_host_status == "error"
    assert view._qwen_region_btn.disabled is False
    assert view.has_provider_changes is False
    assert applied == []


def test_clearing_qwen_api_host_returns_to_shared_and_enables_region_button(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    host = "work-1.cn-beijing.maas.aliyuncs.com"
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(
        view,
        _qwen_view_settings(beijing_host=host),
        config_path=Path("settings.json"),
    )
    view.on_providers_changed = lambda: None

    assert view._qwen_api_host.value == host
    assert view._qwen_region_btn.disabled is True

    view._qwen_api_host.value = ""
    view._on_qwen_api_host_change_end(None)

    assert view._qwen_region_btn.disabled is False
    pending = view.build_provider_apply_settings()
    beijing = apply_provider_intent(
        settings_events.settings, pending
    ).intent.translation.qwen.beijing
    assert (beijing.endpoint_mode, beijing.api_host) == ("legacy_shared", "")
    assert (
        apply_provider_intent(settings_events.settings, pending).intent.translation.qwen.region
        == QwenRegion.BEIJING.value
    )


def test_region_button_shows_each_region_host_and_keeps_other_region(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    host = "work-1.cn-beijing.maas.aliyuncs.com"
    view, _ = _make_settings_view(monkeypatch, settings_events)
    settings_events.load(
        view,
        _qwen_view_settings(region=QwenRegion.SINGAPORE.value, beijing_host=host),
        config_path=Path("settings.json"),
    )

    assert view._qwen_api_host.value == ""
    assert view._qwen_region_btn.disabled is False

    view._on_qwen_region_selected(QwenRegion.BEIJING.value)

    assert view._qwen_api_host.value == host
    assert view._qwen_region_btn.disabled is True
    pending = view.build_provider_apply_settings()
    assert (
        apply_provider_intent(
            settings_events.settings, pending
        ).intent.translation.qwen.beijing.api_host
        == host
    )


def test_qwen_api_host_change_reverifies_region_key_after_apply(
    monkeypatch: pytest.MonkeyPatch, settings_events
) -> None:
    store = DummySecretStore({"alibaba_api_key_singapore": "sk-singapore"})
    view, _ = _make_settings_view(monkeypatch, settings_events, store)
    settings_events.load(
        view,
        _qwen_view_settings(region=QwenRegion.SINGAPORE.value),
        config_path=Path("settings.json"),
    )
    view.on_providers_changed = lambda: None
    verified: list[tuple[str, str]] = []

    async def verify(provider: str, key: str) -> ProviderCredentialVerificationOutcome:
        verified.append((provider, key))
        return ProviderCredentialVerificationOutcome(
            status="verified", provider=provider, error_text="ok"
        )

    view.on_verify_api_key = verify
    view._alibaba_key_singapore._set_status("success")
    assert view.consume_alibaba_key_verification() is None

    view._qwen_api_host.value = "work-9.ap-southeast-1.maas.aliyuncs.com"
    view._on_qwen_api_host_change_end(None)

    assert view._alibaba_key_singapore._current_status == "idle"
    verification = view.consume_alibaba_key_verification()
    assert verification is not None
    assert view.consume_alibaba_key_verification() is None
    asyncio.run(verification())
    assert verified == [("alibaba_singapore", "sk-singapore")]
    assert view._alibaba_key_singapore._current_status == "success"


@pytest.mark.parametrize("failure", ["migration", "read"])
def test_secret_load_evidence_reaches_real_render_transaction(
    monkeypatch, settings_events, failure
):
    from puripuly_heart.app.services import settings_secrets as secret_module
    from puripuly_heart.app.services.settings.settings_projection import SettingsProjectionOwner
    from puripuly_heart.app.services.settings.settings_transaction_result import (
        SettingsTransactionResultOwner,
    )
    from puripuly_heart.core.messages import (
        TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
        TransactionResult,
    )
    from puripuly_heart.ui.presentation_adapter import FletUiPresentationAdapter

    class Store(DummySecretStore):
        def set(self, key, value):
            if failure == "migration":
                raise PermissionError(13, "synthetic-private-path")
            super().set(key, value)

    store = Store({"alibaba_api_key": "synthetic-private-key"})
    if failure == "read":
        store.get_failure_key = "deepgram_api_key"
    view, _ = _make_settings_view(monkeypatch, settings_events, store=store)
    view.on_settings_changed = settings_events.record_immediate
    view.on_prompt_apply_settings = settings_events.record_prompt
    monkeypatch.setattr(
        view,
        "_emit_runtime_basic",
        lambda *_args, **_kwargs: pytest.fail("secret evidence must not add notifications"),
    )

    def fail_sink(*_args, **_kwargs):
        raise RuntimeError("synthetic sink failure")

    monkeypatch.setattr(secret_module.logger, "log", fail_sink)
    settings = AppSettingsVNext()
    results = SettingsTransactionResultOwner()
    projection = SettingsProjectionOwner(
        presentation=FletUiPresentationAdapter(SimpleNamespace(view_settings=view)),
        config_path=Path("settings.json"),
        current_settings=lambda: settings,
        failure_sink=results.add_presentation_result,
    )
    with results.capture() as captured:
        results.set(
            TransactionResult(
                status=TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
                message=None,
                diagnostics=None,
            )
        )
        rendered = projection.render(settings)
        assert rendered.loaded is True, (
            rendered.diagnostics.fields if rendered.diagnostics else None
        )
        assert rendered.diagnostics is None
        assert len(captured.current.secondary_diagnostics) == (2 if failure == "migration" else 1)
    assert captured.current.status == TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert projection.capture(settings).can_rebase is True
    if failure == "migration":
        assert view._alibaba_key_beijing.value == "synthetic-private-key"
        assert view._alibaba_key_singapore.value == "synthetic-private-key"
    assert "synthetic-private" not in str(rendered)
    assert "synthetic-private" not in str(captured.current)


@pytest.mark.parametrize("pkce", [False, True])
def test_store_creation_and_basic_log_cofailure_preserves_secret_render_evidence(
    monkeypatch, settings_events, pkce
):
    from puripuly_heart.app.services.settings.settings_projection import SettingsProjectionOwner
    from puripuly_heart.app.services.settings.settings_transaction_result import (
        SettingsTransactionResultOwner,
    )
    from puripuly_heart.core.diagnostics import exception_diagnostics
    from puripuly_heart.core.messages import (
        TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
        TransactionResult,
    )
    from puripuly_heart.ui.presentation_adapter import FletUiPresentationAdapter

    settings = AppSettingsVNext()
    view, _ = _make_settings_view(monkeypatch, settings_events, settings=settings)

    def fail_store():
        raise PermissionError(13, "synthetic-private-store")

    upstream = exception_diagnostics(
        OSError(5, "synthetic-private-upstream"),
        component="settings_secrets",
        operation="secret_read",
        code="settings_secret_failed",
    )
    method = "load_openrouter_pkce" if pkce else "load"
    original_load = getattr(SettingsSecretsOwner, method)
    original_results = []

    def observed_load(owner):
        result = original_load(owner)
        original_results.append(result)
        return replace(
            result,
            secondary_diagnostics=(
                replace(upstream, cause_id=result.diagnostics.diagnostic_id),
                *result.secondary_diagnostics,
            ),
        )

    monkeypatch.setattr(SettingsSecretsOwner, method, observed_load)
    view._settings_secrets = SettingsSecretsOwner(fail_store)
    warnings = []

    def fail_basic_log(message, **_kwargs):
        warnings.append(message)
        raise RuntimeError("synthetic-private-logger")

    view.runtime_log_basic = fail_basic_log
    view.show_snackbar = lambda *_args: pytest.fail("cofailure must not add a notification")
    results = SettingsTransactionResultOwner()
    projection = SettingsProjectionOwner(
        presentation=FletUiPresentationAdapter(SimpleNamespace(view_settings=view)),
        config_path=Path("settings.json"),
        current_settings=lambda: settings,
        failure_sink=results.add_presentation_result,
    )
    with results.capture() as captured:
        results.set(
            TransactionResult(
                status=TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
                message=None,
                diagnostics=None,
            )
        )
        if pkce:
            provider, _, prompt, _ = settings_view_surface_snapshots(settings)
            rendered = projection.refresh_after_openrouter_pkce_success(
                provider=provider, prompt=prompt, compatibility_settings=settings
            )
        else:
            rendered = projection.render(settings)
        assert rendered.loaded is True
        assert rendered.diagnostics is None
        retained = captured.current.secondary_diagnostics
        assert retained[0].diagnostic_id == original_results[0].diagnostics.diagnostic_id
        assert retained[0].code == "settings_secret_failed"
        assert retained[0].fields["errno"] == 13
        assert retained[1].diagnostic_id == upstream.diagnostic_id
        assert retained[2].code == "settings_failure_notification_failed"
        assert retained[2].cause_id == retained[0].diagnostic_id
        assert retained[2].fields["exception_class"] == "RuntimeError"
        assert captured.current.status == TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert len(warnings) == 1
    assert projection.capture(settings).can_rebase is True
    assert "synthetic-private" not in str(rendered)
    assert "synthetic-private" not in str(captured.current)
