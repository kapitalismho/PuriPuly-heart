from __future__ import annotations

from collections.abc import Callable

import flet as ft

from puripuly_heart.app.overlay_peer_contract import (
    DashboardCapturePresentation,
)
from puripuly_heart.ui.components.power_button import PowerButton
from puripuly_heart.ui.dashboard.link_tile import ListenLinkTile
from puripuly_heart.ui.dashboard.renderer import (
    DASHBOARD_POWER_BUTTON_ICON_SIZE,
    DASHBOARD_POWER_BUTTON_LABEL_SIZE,
)
from puripuly_heart.ui.i18n import t


class DashboardCaptureControls:
    def __init__(
        self,
        *,
        on_self_capture_click: Callable[[], None],
        on_peer_capture_click: Callable[[], None],
        on_overlay_click: Callable[[], None],
        on_open_direct_link: Callable[[], None],
    ) -> None:
        self._self_button = PowerButton(
            label=t("dashboard.stt_label"),
            icon=ft.Icons.MIC,
            on_click=on_self_capture_click,
            icon_size=DASHBOARD_POWER_BUTTON_ICON_SIZE,
            label_size=DASHBOARD_POWER_BUTTON_LABEL_SIZE,
        )
        self._peer_button = PowerButton(
            label=t("dashboard.peer_label"),
            icon=ft.Icons.RECORD_VOICE_OVER,
            on_click=on_peer_capture_click,
            icon_size=DASHBOARD_POWER_BUTTON_ICON_SIZE,
            label_size=DASHBOARD_POWER_BUTTON_LABEL_SIZE,
        )
        self._peer_tile = ListenLinkTile(self._peer_button, on_open=on_open_direct_link)
        self._overlay_button = PowerButton(
            label=t("dashboard.overlay_label"),
            icon=ft.Icons.SUBTITLES,
            on_click=on_overlay_click,
            icon_size=DASHBOARD_POWER_BUTTON_ICON_SIZE,
            label_size=DASHBOARD_POWER_BUTTON_LABEL_SIZE,
        )

    def self_capture_control(self) -> ft.Control:
        return self._self_button

    def peer_capture_control(self) -> ft.Control:
        return self._peer_tile

    def set_direct_link(self, linked: bool) -> None:
        self._peer_tile.set_linked(linked)

    def overlay_control(self) -> ft.Control:
        return self._overlay_button

    def apply_self_capture_state(
        self,
        *,
        enabled: bool,
        starting: bool,
        warning: bool,
    ) -> None:
        self._self_button.set_state(enabled, needs_key=warning, is_starting=starting)

    def apply_peer_capture_state(
        self,
        *,
        enabled: bool,
        starting: bool = False,
        warning: bool = False,
    ) -> None:
        self._peer_button.set_state(enabled, needs_key=warning, is_starting=starting)

    def apply_overlay_state(
        self, *, enabled: bool, warning: bool = False, starting: bool = False
    ) -> None:
        self._overlay_button.set_state(enabled, needs_key=warning, is_starting=starting)

    def apply_presentation(self, presentation: DashboardCapturePresentation) -> None:
        self.apply_peer_capture_state(
            enabled=presentation.peer.enabled,
            starting=presentation.peer.starting,
            warning=presentation.peer.warning,
        )
        self.apply_overlay_state(
            enabled=presentation.overlay.enabled,
            warning=presentation.overlay.warning,
            starting=presentation.overlay.starting,
        )

    def apply_locale(self) -> None:
        self._self_button.set_label(t("dashboard.stt_label"))
        self._peer_tile.apply_locale()
        self._overlay_button.set_label(t("dashboard.overlay_label"))


__all__ = ["DashboardCaptureControls"]
