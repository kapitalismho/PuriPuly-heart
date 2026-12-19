from __future__ import annotations

import contextlib
from collections.abc import Callable

import flet as ft

from puripuly_heart.app.ports.peer_sharing import (
    PeerSharingActions,
    PeerSharingPresentation,
    unavailable_presentation,
)
from puripuly_heart.core.peer_sharing.session import ManualSnapshot
from puripuly_heart.ui.components.modal_kit import (
    CARD_DETAIL_SIZE,
    CARD_PADDING,
    CARD_RADIUS,
    CARD_SPACING,
    MODAL_COLUMN_SPACING,
    ModalCard,
    build_modal_dialog,
    build_modal_surface,
    build_section_header,
)
from puripuly_heart.ui.components.settings.card_kit import SettingsCardKit
from puripuly_heart.ui.flet_runtime import FILL_PARENT_WIDTH, update_control_if_mounted
from puripuly_heart.ui.fonts import font_for_language
from puripuly_heart.ui.i18n import get_locale, t
from puripuly_heart.ui.motion import close_modal, show_modal
from puripuly_heart.ui.theme import (
    COLOR_ERROR,
    COLOR_ON_BACKGROUND,
    COLOR_ON_PRIMARY_CONTAINER,
    COLOR_PRIMARY_CONTAINER,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    COLOR_WINDOW_BACKGROUND,
)

_FALLBACK_CODES = frozenset(
    {
        "listen_off",
        "listen_unavailable",
        "fifth_participant",
        "room_ineligible",
        "roster_unknown",
        "roster_mismatch",
        "peer_not_ready",
        "heartbeat_timeout",
        "receiver_saturated",
        "receiver_unavailable",
    }
)


def _modal_text(
    text: str,
    *,
    size: int = CARD_DETAIL_SIZE,
    color: str = COLOR_ON_BACKGROUND,
    bold: bool = False,
) -> ft.Text:
    return ft.Text(
        text,
        size=size,
        weight=ft.FontWeight.BOLD if bold else ft.FontWeight.NORMAL,
        font_family=font_for_language(get_locale()),
        color=color,
    )


def _text_box(*controls: ft.Control, expand: bool | None = None) -> ft.Container:
    return ft.Container(
        content=ft.Column(
            controls=list(controls),
            spacing=10,
            horizontal_alignment=ft.CrossAxisAlignment.START,
        ),
        alignment=ft.Alignment.TOP_LEFT,
        bgcolor=COLOR_WINDOW_BACKGROUND,
        border_radius=CARD_RADIUS,
        padding=ft.Padding.all(CARD_PADDING),
        expand=expand,
    )


class SourceSharingPanel:
    def __init__(
        self,
        kit: SettingsCardKit,
        *,
        sharing: Callable[[], PeerSharingActions | None],
        run_task: Callable[..., object],
    ) -> None:
        self._kit = kit
        self._sharing = sharing
        self._run_task = run_task
        self._actions: PeerSharingActions | None = None
        self._unsubscribe: Callable[[], None] | None = None
        self._visible = False
        self._dialog: ft.AlertDialog | None = None
        self._presentation = unavailable_presentation("pipeline_stopped")
        self._build_rows()
        self._render(self._presentation, animate=False, repaint=False)

    def _build_rows(self) -> None:
        font = font_for_language(get_locale())
        self._sharing_title = self._kit.title(t("settings.sharing.title"))
        self._sharing_value = self._kit.clickable(
            t("settings.sharing.state.off"),
            self._on_sharing_click,
            toggle=True,
        )
        self._source_note = ft.Text(
            "",
            size=14,
            font_family=font,
            color=COLOR_SECONDARY,
            text_align=ft.TextAlign.CENTER,
        )
        self._source_note_box = ft.Container(
            content=self._source_note,
            width=FILL_PARENT_WIDTH,
            alignment=ft.Alignment.CENTER,
            visible=False,
        )
        self._sharing_card = self._kit.unit_card(
            title=self._sharing_title,
            value=self._sharing_value,
            extra_controls=(self._source_note_box,),
        )

        self._outgoing_title = self._kit.title(t("settings.sharing.outgoing"))
        self._outgoing_value = self._display_value(t("settings.sharing.outgoing.stopped"))
        self._outgoing_card = self._kit.unit_card(
            title=self._outgoing_title,
            value=self._outgoing_value,
        )

        self._mode_title = self._kit.title(t("settings.sharing.mode"))
        self._mode_value = self._display_value(t("settings.sharing.mode.auto"))
        self._mode_card = self._kit.unit_card(
            title=self._mode_title,
            value=self._mode_value,
        )

        self._manual_title = self._kit.title(t("settings.sharing.manual_group"))
        self._manual_value = self._kit.clickable(
            t("settings.sharing.open"),
            self._on_manual_click,
        )
        self._manual_card = self._kit.unit_card(
            title=self._manual_title,
            value=self._manual_value,
        )

        self._policy_title = self._kit.title(t("settings.sharing.auto_policy"))
        self._policy_value = self._display_value(t("settings.sharing.policy.per_session"))
        self._policy_card = self._kit.unit_card(
            title=self._policy_title,
            value=self._policy_value,
        )

        self._control_title = self._kit.title(t("settings.sharing.control"))
        self._control_value = self._kit.clickable(
            t("settings.sharing.control.idle"),
            self._on_control_click,
            toggle=True,
        )
        self._control_value.on_hover = self._on_control_hover
        self._control_card = self._kit.unit_card(
            title=self._control_title,
            value=self._control_value,
        )

        self.rows: tuple[ft.Control, ...] = (
            self._kit.triple_row(self._sharing_card, self._outgoing_card, self._mode_card),
            self._kit.triple_row(self._manual_card, self._policy_card, self._control_card),
        )
        self._rows = self.rows

    def _display_value(self, text: str) -> ft.Container:
        label = ft.Text(
            text,
            size=28,
            font_family=font_for_language(get_locale()),
            color=COLOR_ON_BACKGROUND,
            text_align=ft.TextAlign.CENTER,
        )
        return ft.Container(
            content=label,
            alignment=ft.Alignment.CENTER,
            expand=True,
        )

    def on_visible(self) -> None:
        self._visible = True
        self._unbind()
        actions = self._sharing()
        if actions is None:
            self._actions = None
            self._render(unavailable_presentation("pipeline_stopped"), animate=False)
            return
        self._actions = actions
        self._unsubscribe = actions.observe(self._on_presentation)
        self._render(actions.presentation(), animate=False)

    def on_hidden(self) -> None:
        self._visible = False
        self._unbind()
        self._actions = None
        self._close_active_modal()

    def apply_locale(self) -> None:
        font = font_for_language(get_locale())
        for control, key in (
            (self._sharing_title, "settings.sharing.title"),
            (self._outgoing_title, "settings.sharing.outgoing"),
            (self._mode_title, "settings.sharing.mode"),
            (self._manual_title, "settings.sharing.manual_group"),
            (self._policy_title, "settings.sharing.auto_policy"),
            (self._control_title, "settings.sharing.control"),
        ):
            control.value = t(key)
            control.font_family = font
        self._kit.set_value(self._manual_value, t("settings.sharing.open"), size=28)
        self._kit.set_value(self._policy_value, t("settings.sharing.policy.per_session"), size=28)
        for container in (
            self._sharing_value,
            self._outgoing_value,
            self._mode_value,
            self._manual_value,
            self._policy_value,
            self._control_value,
        ):
            content = container.content
            if isinstance(content, ft.Text):
                content.font_family = font
        self._source_note.font_family = font
        self._close_active_modal()
        self._render(self._presentation, animate=False)

    def _unbind(self) -> None:
        unsubscribe = self._unsubscribe
        self._unsubscribe = None
        if unsubscribe is not None:
            with contextlib.suppress(Exception):
                unsubscribe()

    def _on_presentation(self, presentation: PeerSharingPresentation) -> None:
        if not self._visible:
            return
        self._render(presentation, animate=True)

    def _render(
        self,
        presentation: PeerSharingPresentation,
        *,
        animate: bool,
        repaint: bool = True,
    ) -> None:
        previous = self._presentation
        self._presentation = presentation
        active = presentation.available and presentation.active

        self._kit.set_value(self._sharing_value, self._source_text(presentation), size=28)
        self._sharing_value.disabled = not presentation.available
        note = self._source_note_text(presentation)
        self._source_note.value = note
        self._source_note_box.visible = bool(note)

        self._kit.set_value(
            self._outgoing_value,
            t(
                "settings.sharing.outgoing.ready"
                if presentation.outgoing_ready
                else "settings.sharing.outgoing.stopped"
            ),
            size=28,
        )
        mode_key = "manual" if presentation.mode == "manual" else "auto"
        self._kit.set_value(self._mode_value, t(f"settings.sharing.mode.{mode_key}"), size=28)

        self._kit.set_value(
            self._control_value,
            t("settings.sharing.control.stop" if active else "settings.sharing.control.idle"),
            size=28,
        )
        self._control_value.disabled = not active
        self._control_card.bgcolor = COLOR_PRIMARY_CONTAINER if active else COLOR_SURFACE
        self._control_title.color = COLOR_ON_PRIMARY_CONTAINER if active else COLOR_SECONDARY
        control_label = self._control_value.content
        if isinstance(control_label, ft.Text):
            control_label.color = COLOR_ON_PRIMARY_CONTAINER if active else COLOR_ON_BACKGROUND

        if animate and previous.available and presentation.available and previous.active != active:
            self._kit.animate_toggle(self._sharing_value, active)
            self._kit.animate_toggle(self._control_value, active)

        if repaint:
            for row in self._rows:
                update_control_if_mounted(row)

    def _source_text(self, presentation: PeerSharingPresentation) -> str:
        if not presentation.available or not presentation.active:
            return t("settings.sharing.state.off")
        route = presentation.receive_route
        if route == "direct":
            return t("settings.sharing.state.direct", count=presentation.direct_count)
        if route == "waiting":
            return t("settings.sharing.state.waiting")
        if route == "connecting":
            return t("settings.sharing.state.connecting")
        if route == "game_audio":
            return t("settings.sharing.state.game_audio")
        if route == "confirmation_needed":
            return t("settings.sharing.state.confirmation_needed")
        return t("settings.sharing.state.off")

    def _source_note_text(self, presentation: PeerSharingPresentation) -> str:
        if not presentation.available:
            if presentation.unavailable_reason == "pipeline_stopped":
                return t("settings.sharing.unavailable.pipeline_stopped")
            return t("settings.sharing.unavailable.other")
        if presentation.active and presentation.fallback_reason:
            if presentation.fallback_reason in _FALLBACK_CODES:
                return t(f"settings.sharing.fallback.{presentation.fallback_reason}")
            return t("settings.sharing.fallback.other")
        return ""

    def _on_sharing_click(self, _event: object = None) -> None:
        if not self._presentation.available:
            return
        actions = self._actions
        if actions is None:
            return
        if self._presentation.active:
            self._run_task(self._stop_task, actions)
            return
        self._open_disclosure_modal(actions)

    def _on_control_click(self, _event: object = None) -> None:
        if not self._presentation.available or not self._presentation.active:
            return
        actions = self._actions
        if actions is None:
            return
        self._run_task(self._stop_task, actions)

    def _on_control_hover(self, _event: object = None) -> None:
        if self._control_value.disabled or not self._presentation.active:
            return
        label = self._control_value.content
        if isinstance(label, ft.Text) and label.color != COLOR_ON_PRIMARY_CONTAINER:
            label.color = COLOR_ON_PRIMARY_CONTAINER
            update_control_if_mounted(label)

    def _on_manual_click(self, _event: object = None) -> None:
        self._open_manual_modal()

    async def _start_auto_task(self, actions: PeerSharingActions) -> None:
        try:
            await actions.start_auto()
        except Exception:
            self._kit.show_snackbar(t("settings.sharing.error.start"), COLOR_ERROR)
        self._refresh_actions(actions)

    async def _stop_task(self, actions: PeerSharingActions) -> None:
        try:
            await actions.stop()
        except Exception:
            self._kit.show_snackbar(t("settings.sharing.error.stop"), COLOR_ERROR)
        self._refresh_actions(actions)

    def _refresh_actions(self, actions: PeerSharingActions) -> None:
        if self._visible and self._actions is not None and self._actions is not actions:
            return
        try:
            presentation = actions.presentation()
        except Exception:
            presentation = unavailable_presentation("pipeline_stopped")
        self._render(presentation, animate=self._visible, repaint=self._visible)

    def _confirm_manual(
        self,
        actions: PeerSharingActions | None,
        snapshot: ManualSnapshot | None,
    ) -> None:
        self._close_active_modal()
        if actions is None or snapshot is None:
            self._kit.show_snackbar(t("settings.sharing.error.confirm"), COLOR_ERROR)
            return
        try:
            actions.confirm_manual(snapshot)
        except Exception:
            self._kit.show_snackbar(t("settings.sharing.error.confirm"), COLOR_ERROR)
        self._refresh_actions(actions)

    def _open_disclosure_modal(self, actions: PeerSharingActions) -> None:
        network_box = _text_box(
            build_section_header(t("settings.sharing.disclosure.network_title")),
            _modal_text(t("settings.sharing.disclosure.discovery"), bold=True),
            _modal_text(t("settings.sharing.disclosure.ip")),
            _modal_text(t("settings.sharing.disclosure.no_relay")),
            expand=True,
        )
        consent_box = _text_box(
            build_section_header(t("settings.sharing.disclosure.consent_title")),
            _modal_text(t("settings.sharing.disclosure.recipients"), bold=True),
            _modal_text(t("settings.sharing.disclosure.providers")),
            _modal_text(t("settings.sharing.disclosure.listen")),
            expand=True,
        )
        start_card = ModalCard(
            t("settings.sharing.start.confirm"),
            on_click=lambda: self._start_from_modal(actions),
        )
        cancel_card = ModalCard(t("settings.sharing.cancel"), on_click=self._close_active_modal)
        start_card.expand = True
        cancel_card.expand = True
        content = build_modal_surface(
            t("settings.sharing.start.title"),
            ft.Column(
                controls=[
                    ft.Row(
                        controls=[network_box, consent_box],
                        spacing=MODAL_COLUMN_SPACING,
                        vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                        expand=True,
                    ),
                    ft.Row(
                        controls=[start_card, cancel_card],
                        spacing=CARD_SPACING,
                    ),
                ],
                spacing=CARD_SPACING,
                expand=True,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
        )
        dialog = build_modal_dialog(content)
        self._show_dialog(dialog)

    def _start_from_modal(self, actions: PeerSharingActions) -> None:
        self._close_active_modal()
        self._run_task(self._start_auto_task, actions)

    def _open_manual_modal(self) -> None:
        actions = self._actions if self._actions is not None else self._sharing()
        snapshot: ManualSnapshot | None = None
        if actions is not None:
            try:
                presentation = actions.presentation()
            except Exception:
                presentation = unavailable_presentation("pipeline_stopped")
            with contextlib.suppress(Exception):
                snapshot = actions.manual_snapshot
        else:
            presentation = unavailable_presentation("pipeline_stopped")
        confirmation_pending = presentation.confirmation_pending

        disclosure_box = _text_box(
            _modal_text(t("settings.sharing.manual.disclosure"), bold=True),
            _modal_text(
                t("settings.sharing.manual.disclosure_note"),
                size=14,
                color=COLOR_SECONDARY,
            ),
        )
        unavailable_box = _text_box(
            _modal_text(t("settings.sharing.manual.not_available"), bold=True),
        )
        participant_lines = [
            _modal_text(
                participant.label
                if participant.verified
                else t("settings.sharing.participant.unverified", label=participant.label)
            )
            for participant in presentation.participants
        ]

        body_controls: list[ft.Control] = [disclosure_box, unavailable_box]
        if confirmation_pending:
            review_controls: list[ft.Control] = [
                build_section_header(t("settings.sharing.manual.review_title"))
            ]
            if snapshot is not None:
                review_controls.append(
                    _modal_text(
                        t("settings.sharing.manual.member_count", count=len(snapshot.members)),
                        bold=True,
                    )
                )
            else:
                review_controls.append(
                    _modal_text(t("settings.sharing.manual.snapshot_unavailable"))
                )
            review_controls.extend(participant_lines)
            body_controls.append(_text_box(*review_controls))
        elif presentation.mode == "manual" and participant_lines:
            body_controls.append(
                _text_box(
                    build_section_header(t("settings.sharing.participants.title")),
                    *participant_lines,
                )
            )

        close_card = ModalCard(t("settings.sharing.close"), on_click=self._close_active_modal)
        close_card.expand = True
        button_cards: list[ft.Control] = []
        if confirmation_pending and snapshot is not None:
            confirm_card = ModalCard(
                t("settings.sharing.manual.confirm"),
                on_click=lambda: self._confirm_from_modal(actions, snapshot),
            )
            confirm_card.expand = True
            button_cards.append(confirm_card)
        button_cards.append(close_card)

        content = build_modal_surface(
            t("settings.sharing.manual.title"),
            ft.Column(
                controls=[
                    ft.Column(
                        controls=body_controls,
                        spacing=CARD_SPACING,
                        scroll=ft.ScrollMode.AUTO,
                        expand=True,
                        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                    ),
                    ft.Row(
                        controls=button_cards,
                        spacing=CARD_SPACING,
                    ),
                ],
                spacing=CARD_SPACING,
                expand=True,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
        )
        dialog = build_modal_dialog(content)
        self._show_dialog(dialog)

    def _confirm_from_modal(
        self,
        actions: PeerSharingActions | None,
        snapshot: ManualSnapshot,
    ) -> None:
        self._confirm_manual(actions, snapshot)

    def _show_dialog(self, dialog: ft.AlertDialog) -> None:
        page = self._kit.page()
        if page is None:
            return
        self._close_active_modal()
        self._dialog = dialog
        dialog.on_dismiss = lambda _event=None, active=dialog: self._on_dialog_dismissed(active)
        show_modal(page, dialog)

    def _on_dialog_dismissed(self, dialog: ft.AlertDialog) -> None:
        if self._dialog is dialog:
            self._dialog = None

    def _close_active_modal(self) -> None:
        dialog = self._dialog
        if dialog is None:
            return
        self._dialog = None
        page = self._kit.page()
        if page is None:
            return
        with contextlib.suppress(Exception):
            close_modal(page, dialog)


__all__ = ["SourceSharingPanel"]
