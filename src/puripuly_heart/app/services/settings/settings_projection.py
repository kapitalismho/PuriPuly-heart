from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from puripuly_heart.app.ports.settings_view import (
    PromptSettingsSnapshot,
    ProviderSettingsSnapshot,
)
from puripuly_heart.app.ports.ui_presentation import SettingsRenderResult, UiPresentationPort
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.diagnostics import exception_diagnostics

from .settings_mutation_legacy import (
    ORDER22_STT_LANGUAGE_AUDIO_SETTINGS_PATHS,
    ORDER23_OVERLAY_OSC_OUTPUT_SETTINGS_PATHS,
    ORDER24_UI_PROMPT_CLIPBOARD_STATE_SETTINGS_PATHS,
    _canonical_settings_dict,
    _SettingsPathSnapshot,
    build_overlay_osc_output_settings_path_patch,
    build_stt_language_audio_settings_path_patch,
    build_ui_prompt_clipboard_state_settings_path_patch,
    settings_path_snapshot_for_overlay_osc_output,
    settings_path_snapshot_for_stt_language_audio,
    settings_path_snapshot_for_ui_prompt_clipboard_state,
)


@dataclass(slots=True)
class SettingsProjectionOwner:
    presentation: UiPresentationPort
    current_settings: Callable[[], AppSettingsVNext | None]
    failure_sink: Callable[[SettingsRenderResult], None] | None = None
    _order22_baseline: _SettingsPathSnapshot | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _order23_baseline: _SettingsPathSnapshot | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _order24_baseline: _SettingsPathSnapshot | None = field(
        init=False,
        default=None,
        repr=False,
    )

    @property
    def order22_baseline(self) -> object | None:
        return self._order22_baseline

    def remember_order22(self, settings: AppSettingsVNext | None) -> None:
        self._order22_baseline = (
            settings_path_snapshot_for_stt_language_audio(settings)
            if settings is not None
            else None
        )

    def remember_order23(self, settings: AppSettingsVNext | None) -> None:
        self._order23_baseline = (
            settings_path_snapshot_for_overlay_osc_output(settings)
            if settings is not None
            else None
        )

    def remember_order24(self, settings: AppSettingsVNext | None) -> None:
        self._order24_baseline = (
            settings_path_snapshot_for_ui_prompt_clipboard_state(settings)
            if settings is not None
            else None
        )

    def remember_all(self, settings: AppSettingsVNext | None) -> None:
        if settings is None:
            self._order22_baseline = self._order23_baseline = self._order24_baseline = None
            return
        data = _canonical_settings_dict(settings)
        self._order22_baseline = _SettingsPathSnapshot.from_dict(
            data, paths=ORDER22_STT_LANGUAGE_AUDIO_SETTINGS_PATHS
        )
        self._order23_baseline = _SettingsPathSnapshot.from_dict(
            data, paths=ORDER23_OVERLAY_OSC_OUTPUT_SETTINGS_PATHS
        )
        self._order24_baseline = _SettingsPathSnapshot.from_dict(
            data, paths=ORDER24_UI_PROMPT_CLIPBOARD_STATE_SETTINGS_PATHS
        )

    def render(
        self,
        settings: AppSettingsVNext,
    ) -> SettingsRenderResult:
        from .settings_application import settings_view_surface_snapshots

        provider, general, prompt, overlay = settings_view_surface_snapshots(settings)
        try:
            result = self.presentation.render_settings(
                provider=provider,
                general=general,
                prompt=prompt,
                overlay=overlay,
            )
        except Exception as exc:
            return self._render_result(
                SettingsRenderResult(
                    False,
                    exception_diagnostics(
                        exc,
                        component="settings_projection",
                        operation="render_settings",
                        code="settings_render_failed",
                    ),
                )
            )
        self.remember_all(settings)
        return self._render_result(result)

    def refresh_after_openrouter_pkce_success(
        self,
        *,
        provider: ProviderSettingsSnapshot,
        prompt: PromptSettingsSnapshot,
        compatibility_settings: AppSettingsVNext,
    ) -> SettingsRenderResult:
        try:
            result = self.presentation.refresh_settings_after_openrouter_pkce_success(
                provider=provider,
                prompt=prompt,
            )
        except Exception as exc:
            return self._render_result(
                SettingsRenderResult(
                    False,
                    exception_diagnostics(
                        exc,
                        component="settings_projection",
                        operation="refresh_settings_after_openrouter_pkce_success",
                        code="settings_render_failed",
                    ),
                )
            )
        self.remember_all(compatibility_settings)
        return self._render_result(result)

    def _render_result(self, result: SettingsRenderResult) -> SettingsRenderResult:
        if self.failure_sink is not None:
            self.failure_sink(result)
        return result

    def order22_patch_base_and_values(
        self,
        next_settings: AppSettingsVNext,
    ) -> tuple[AppSettingsVNext, dict[str, object]] | None:
        return self._patch_base_and_values(
            next_settings,
            baseline=self._order22_baseline,
            build_patch=build_stt_language_audio_settings_path_patch,
        )

    def order23_patch_base_and_values(
        self,
        next_settings: AppSettingsVNext,
    ) -> tuple[AppSettingsVNext, dict[str, object]] | None:
        return self._patch_base_and_values(
            next_settings,
            baseline=self._order23_baseline,
            build_patch=build_overlay_osc_output_settings_path_patch,
        )

    def order24_patch_base_and_values(
        self,
        next_settings: AppSettingsVNext,
    ) -> tuple[AppSettingsVNext, dict[str, object]] | None:
        return self._patch_base_and_values(
            next_settings,
            baseline=self._order24_baseline,
            build_patch=build_ui_prompt_clipboard_state_settings_path_patch,
        )

    def _patch_base_and_values(
        self,
        next_settings: AppSettingsVNext,
        *,
        baseline: _SettingsPathSnapshot | None,
        build_patch: Callable[[AppSettingsVNext, AppSettingsVNext], dict[str, object]],
    ) -> tuple[AppSettingsVNext, dict[str, object]] | None:
        settings = self.current_settings()
        if settings is None:
            return None
        patch_values = build_patch(settings, next_settings)
        if patch_values or next_settings is settings:
            return settings, patch_values
        if baseline is not None:
            baseline_patch_values = baseline.patch_to(next_settings)
            if baseline_patch_values:
                return baseline.materialize_base_from(settings), baseline_patch_values
        return settings, patch_values
