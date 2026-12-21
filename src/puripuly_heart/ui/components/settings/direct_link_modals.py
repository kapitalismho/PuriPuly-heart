from __future__ import annotations

from collections.abc import Callable

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.components.modal_kit import (
    CARD_SPACING,
    MODAL_PADDING,
    MODAL_RADIUS,
    MODAL_WIDTH,
    TITLE_TEXT_SIZE,
    ModalCard,
    build_modal_dialog,
    build_modal_surface,
)
from puripuly_heart.ui.flet_runtime import is_hover_active, update_control_if_mounted
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.theme import (
    COLOR_ACTIVE_CONTROL,
    COLOR_ON_ACTIVE_CONTROL,
    COLOR_ON_BACKGROUND,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    COLOR_WINDOW_BACKGROUND,
    SPEAKER_COLORS,
    secondary_text_button_style,
)

_BENTO_GAP = 16
_TILE_RADIUS = 18
_TILE_PADDING = 24
_TILE_TEXT = 30
_HERO_TEXT = 42
_HERO_ICON = 84
_TILE_ICON = 44
_DOT = 44
_PILL_HEIGHT = 72
_PILL_WIDTH = 200
_PILL_TEXT = 28
_PILL_WAITING_OPACITY = 0.35
_TILE_ENTER_OFFSET = 0.06
_TILE_STAGGER_S = 0.22


def _tile(
    mark: ft.Control,
    text: str,
    *,
    size: int = _TILE_TEXT,
    bgcolor: str = COLOR_WINDOW_BACKGROUND,
    color: str = COLOR_ON_BACKGROUND,
) -> ft.Container:
    return ft.Container(
        ft.Column(
            [
                mark,
                ft.Text(
                    text, size=size, weight=ft.FontWeight.BOLD, color=color, style=_tight_lines()
                ),
            ],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            horizontal_alignment=ft.CrossAxisAlignment.START,
        ),
        bgcolor=bgcolor,
        border_radius=_TILE_RADIUS,
        padding=_TILE_PADDING,
        expand=True,
        offset=ft.Offset(0, 0),
        opacity=1.0,
    )


def _tight_lines() -> ft.TextStyle:
    return ft.TextStyle(height=1.25)


class DirectLinkNotice:
    def __init__(self, page: ft.Page, *, on_accept: Callable[[], None]) -> None:
        self._page = page
        self._on_accept = on_accept
        self._scope = motion.MotionScope()
        self._ready = False
        self._hovered = False
        hero = _tile(
            ft.Icon(ft.Icons.LINK, size=_HERO_ICON, color=COLOR_ON_ACTIVE_CONTROL),
            t("direct_link.notice.direct"),
            size=_HERO_TEXT,
            bgcolor=COLOR_ACTIVE_CONTROL,
            color=COLOR_ON_ACTIVE_CONTROL,
        )
        auto = _tile(
            ft.Icon(ft.Icons.MEETING_ROOM_ROUNDED, size=_TILE_ICON, color=COLOR_SECONDARY),
            t("direct_link.notice.auto"),
        )
        speakers = _tile(
            ft.Row(
                [
                    ft.Container(
                        width=_DOT,
                        height=_DOT,
                        border_radius=_DOT / 2,
                        bgcolor=SPEAKER_COLORS[style],
                    )
                    for style in ("cyan", "coral", "blue")
                ],
                spacing=10,
                tight=True,
            ),
            t("direct_link.notice.speakers"),
        )
        faster = _tile(
            ft.Icon(ft.Icons.BOLT_ROUNDED, size=_TILE_ICON, color=COLOR_SECONDARY),
            t("direct_link.notice.faster"),
        )
        self._tiles = (hero, auto, speakers, faster)
        self._pill = ft.Container(
            ft.Text(
                t("direct_link.notice.start"),
                size=_PILL_TEXT,
                weight=ft.FontWeight.BOLD,
                color=COLOR_ON_ACTIVE_CONTROL,
            ),
            width=_PILL_WIDTH,
            height=_PILL_HEIGHT,
            border_radius=_PILL_HEIGHT / 2,
            bgcolor=COLOR_ACTIVE_CONTROL,
            alignment=ft.Alignment.CENTER,
            on_click=self._accept,
            on_hover=self._hover,
            on_tap_down=self._press,
            scale=1.0,
            animate_scale=motion.HOVER_LIFT,
            animate_opacity=motion.TEXT_SWAP,
        )
        self.dialog = build_modal_dialog(
            build_modal_surface(
                t("settings.subtab.sharing"),
                ft.Column(
                    [
                        ft.Row(
                            [
                                ft.Container(hero, expand=12),
                                ft.Column(
                                    [
                                        ft.Row([auto], expand=True),
                                        ft.Row([speakers, faster], spacing=_BENTO_GAP, expand=True),
                                    ],
                                    spacing=_BENTO_GAP,
                                    expand=20,
                                ),
                            ],
                            spacing=_BENTO_GAP,
                            expand=True,
                            vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                        ),
                        ft.Row(
                            [
                                ft.TextButton(
                                    content=t("direct_link.notice.cancel"),
                                    style=secondary_text_button_style(size=22),
                                    on_click=lambda _e: self.close(),
                                ),
                                self._pill,
                            ],
                            alignment=ft.MainAxisAlignment.END,
                            spacing=18,
                        ),
                    ],
                    spacing=20,
                    expand=True,
                ),
            ),
            on_dismiss=lambda _e: self._scope.reset(update=False),
        )
        self._set_ready(False)

    def _set_ready(self, ready: bool) -> None:
        self._ready = ready
        self._pill.disabled = not ready
        self._pill.opacity = 1.0 if ready else _PILL_WAITING_OPACITY

    def _arrive(self) -> None:
        self._set_ready(True)
        update_control_if_mounted(self._pill)

    def _hover(self, event: ft.ControlEvent) -> None:
        motion.hover_lift(self._pill, is_hover_active(event))

    def _press(self, _event: object) -> None:
        if self._ready:
            motion.press(self._pill, scope=self._scope)

    def _accept(self, _event: object = None) -> None:
        if self._ready:
            self.close()
            self._on_accept()

    def open(self) -> None:
        motion.show_modal(self._page, self.dialog)
        for index, tile in enumerate(self._tiles):
            motion.slide_in(
                tile,
                dy=_TILE_ENTER_OFFSET,
                animation=motion.MODAL_OPEN,
                delay=index * _TILE_STAGGER_S,
                page=self._page,
                scope=self._scope,
            )
        settled_s = (len(self._tiles) - 1) * _TILE_STAGGER_S + motion.MODAL_OPEN.duration / 1000
        if not self._scope.later(self._pill, settled_s, self._arrive, key="ready"):
            self._arrive()

    def close(self) -> None:
        self._scope.reset(update=False)
        motion.close_modal(self._page, self.dialog)


def build_invite_dialog(
    *, on_create: Callable[[], None], on_paste: Callable[[], None]
) -> ft.AlertDialog:
    return build_modal_dialog(
        ft.Container(
            ft.Column(
                [
                    ft.Text(
                        t("direct_link.invite.title"),
                        size=TITLE_TEXT_SIZE,
                        weight=ft.FontWeight.BOLD,
                        color=COLOR_SECONDARY,
                    ),
                    ft.Container(height=8),
                    ModalCard(t("direct_link.invite.create"), on_click=on_create),
                    ModalCard(t("direct_link.invite.paste"), on_click=on_paste),
                ],
                spacing=CARD_SPACING,
                tight=True,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
            width=MODAL_WIDTH,
            padding=MODAL_PADDING,
            bgcolor=COLOR_SURFACE,
            border_radius=MODAL_RADIUS,
        )
    )


__all__ = ["DirectLinkNotice", "build_invite_dialog"]
