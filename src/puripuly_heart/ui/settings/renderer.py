from __future__ import annotations

from collections.abc import Callable

import flet as ft

from puripuly_heart.ui.foundation.tokens import FOUNDATION_DESIGN_TOKENS
from puripuly_heart.ui.settings.contract import (
    SettingsApiSurfaceRegions,
    SettingsApiSurfaceSlots,
    SettingsGeneralSurfaceRegions,
    SettingsGeneralSurfaceSlots,
    SettingsOverlaySurfaceRegions,
    SettingsOverlaySurfaceSlots,
    SettingsPhotoSurfaceRegions,
    SettingsPhotoSurfaceSlots,
)

SETTINGS_ROW_SPACING = FOUNDATION_DESIGN_TOKENS.spacing.page


def compose_settings_api_surface(
    slots: SettingsApiSurfaceSlots,
) -> SettingsApiSurfaceRegions:
    provider_controls = ft.Row(
        [slots.self_stt, slots.peer_stt, slots.translation_provider],
        spacing=SETTINGS_ROW_SPACING,
        expand=True,
    )
    provider_row = ft.Container(content=provider_controls)

    translation_connection_controls = ft.Row(
        [
            slots.cloud_free_tier,
            slots.speaker_diarization,
            slots.translation_connection,
        ],
        spacing=SETTINGS_ROW_SPACING,
        expand=True,
    )
    translation_connection_row = ft.Container(
        content=translation_connection_controls,
        visible=True,
    )

    gpu_device_controls = ft.Row(
        [slots.gpu_device, slots.gpu_llm, slots.model_assets],
        spacing=SETTINGS_ROW_SPACING,
        expand=True,
    )
    gpu_device_row = ft.Container(content=gpu_device_controls)
    gpu_device_row.visible = False

    rows: list[ft.Control] = [
        provider_row,
        translation_connection_row,
        gpu_device_row,
        slots.local_llm_connection,
        slots.custom_stt_connection,
        slots.managed_key,
        *(
            control
            for control in (slots.custom_vocabulary, slots.peer_expected_language)
            if control is not None
        ),
        slots.api_keys,
        *((slots.system_prompt,) if slots.system_prompt is not None else ()),
    ]
    if slots.chatgpt_account is not None:
        rows.insert(rows.index(slots.managed_key), slots.chatgpt_account)
    if slots.http_extension is not None:
        rows.insert(2, slots.http_extension)

    return SettingsApiSurfaceRegions(
        rows=tuple(rows),
        provider_row=provider_row,
        provider_controls=provider_controls,
        translation_connection_row=translation_connection_row,
        translation_connection_controls=translation_connection_controls,
        gpu_device_row=gpu_device_row,
        gpu_device_controls=gpu_device_controls,
    )


def compose_settings_triple_row(
    first: ft.Control,
    second: ft.Control,
    third: ft.Control,
    *,
    visible: bool = True,
) -> ft.Container:
    row = ft.Container(
        content=ft.Row(
            [first, second, third],
            spacing=SETTINGS_ROW_SPACING,
            expand=True,
        ),
    )
    row.visible = visible
    return row


def compose_settings_general_surface(
    slots: SettingsGeneralSurfaceSlots,
    *,
    placeholder_factory: Callable[[], ft.Control],
) -> SettingsGeneralSurfaceRegions:
    primary_row_placeholder = placeholder_factory()
    primary_row = compose_settings_triple_row(
        slots.ui,
        slots.chatbox_source,
        primary_row_placeholder,
    )
    audio_row = compose_settings_triple_row(
        slots.audio_host_api,
        slots.microphone,
        slots.loopback,
    )
    vad_row = compose_settings_triple_row(
        slots.audio_test,
        slots.self_vad,
        slots.peer_vad,
    )
    clipboard_row = compose_settings_triple_row(
        slots.clipboard_auto_translate,
        slots.vrchat_mic_intercept,
        slots.telemetry_enabled,
    )
    activation_notice_row = compose_settings_triple_row(
        slots.activation_notice,
        slots.activation_notice_middle,
        slots.activation_notice_trailing,
    )
    return SettingsGeneralSurfaceRegions(
        rows=(
            primary_row,
            audio_row,
            vad_row,
            clipboard_row,
            activation_notice_row,
        ),
        primary_row=primary_row,
        audio_row=audio_row,
        vad_row=vad_row,
        clipboard_row=clipboard_row,
        activation_notice_row=activation_notice_row,
        primary_row_placeholder=primary_row_placeholder,
    )


def compose_settings_photo_surface(
    slots: SettingsPhotoSurfaceSlots,
    *,
    placeholder_factory: Callable[[], ft.Control],
) -> SettingsPhotoSurfaceRegions:
    return SettingsPhotoSurfaceRegions(
        rows=(
            compose_settings_triple_row(slots.enabled, slots.model, slots.route),
            compose_settings_triple_row(
                slots.delete_translated,
                (
                    slots.gemini_fallback
                    if slots.gemini_fallback is not None
                    else placeholder_factory()
                ),
                placeholder_factory(),
            ),
            slots.remaining,
            *(
                control
                for control in (
                    slots.chatgpt_account,
                    slots.openai_key,
                    slots.gemini_key,
                    slots.custom_server,
                )
                if control is not None
            ),
        )
    )


def compose_settings_overlay_surface(
    slots: SettingsOverlaySurfaceSlots,
    *,
    placeholder_factory: Callable[[], ft.Control],
) -> SettingsOverlaySurfaceRegions:
    target_row = compose_settings_triple_row(
        slots.overlay_target,
        slots.overlay_translation,
        slots.overlay_peer_original,
    )
    vr_anchor_row = compose_settings_triple_row(
        slots.vr_readings,
        slots.anchor,
        slots.distance,
    )
    vr_offset_row = compose_settings_triple_row(
        slots.offset_x,
        slots.offset_y,
        slots.text_scale,
    )
    vr_reset_row = compose_settings_triple_row(
        slots.vr_reset,
        placeholder_factory(),
        placeholder_factory(),
    )
    desktop_controls_row = compose_settings_triple_row(
        slots.desktop_readings,
        slots.desktop_size,
        slots.desktop_lock,
    )
    desktop_reset_row = compose_settings_triple_row(
        slots.desktop_background_alpha,
        slots.desktop_swap_caption_languages,
        slots.desktop_reset,
    )
    recovery_row_placeholder = placeholder_factory()
    recovery_row = compose_settings_triple_row(
        slots.desktop_status,
        recovery_row_placeholder,
        slots.desktop_status_trailing,
        visible=False,
    )
    return SettingsOverlaySurfaceRegions(
        rows=(
            target_row,
            vr_anchor_row,
            vr_offset_row,
            vr_reset_row,
            desktop_controls_row,
            desktop_reset_row,
            recovery_row,
        ),
        target_row=target_row,
        vr_rows=(vr_anchor_row, vr_offset_row, vr_reset_row),
        desktop_rows=(desktop_controls_row, desktop_reset_row),
        desktop_controls_row=desktop_controls_row,
        recovery_row=recovery_row,
        recovery_row_placeholder=recovery_row_placeholder,
    )


__all__ = [
    "SETTINGS_ROW_SPACING",
    "compose_settings_api_surface",
    "compose_settings_general_surface",
    "compose_settings_overlay_surface",
    "compose_settings_photo_surface",
    "compose_settings_triple_row",
]
