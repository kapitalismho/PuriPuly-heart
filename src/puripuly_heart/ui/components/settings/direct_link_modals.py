from __future__ import annotations

from collections.abc import Callable

import flet as ft

from puripuly_heart.ui.components.modal_kit import (
    CARD_SPACING,
    MODAL_PADDING,
    MODAL_RADIUS,
    MODAL_WIDTH,
    TITLE_TEXT_SIZE,
    ModalCard,
    build_modal_dialog,
)
from puripuly_heart.ui.components.settings.bento_notice import BentoNotice, Cell, bento_tile
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.theme import (
    COLOR_ON_ACCENT,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    SPEAKER_COLORS,
)

_HERO_TEXT = 72
_HERO_ICON = 320
_ART_RIGHT = 28
_ART_BOTTOM = 24
_AUTO_ICON = 124
_FASTER_ICON = 148
_DOT = 56


def _corner(art: ft.Control) -> ft.Container:
    return ft.Container(art, right=_ART_RIGHT, bottom=_ART_BOTTOM)


class DirectLinkNotice(BentoNotice):
    def __init__(self, page: ft.Page, *, on_accept: Callable[[], None]) -> None:
        self._on_accept = on_accept
        super().__init__(
            page,
            tiles=(
                bento_tile(
                    Cell(1, 5, 1, 12),
                    t("direct_link.notice.direct"),
                    ft.Container(
                        ft.Icon(ft.Icons.LINK, size=_HERO_ICON, color=COLOR_ON_ACCENT),
                        left=0,
                        right=0,
                        top=340,
                        alignment=ft.Alignment.CENTER,
                    ),
                    primary=True,
                    size=_HERO_TEXT,
                    lines=3,
                ),
                bento_tile(
                    Cell(6, 7, 1, 4),
                    t("direct_link.notice.auto"),
                    _corner(
                        ft.Icon(
                            ft.Icons.MEETING_ROOM_ROUNDED, size=_AUTO_ICON, color=COLOR_SECONDARY
                        )
                    ),
                ),
                bento_tile(
                    Cell(6, 3, 5, 5),
                    t("direct_link.notice.speakers"),
                    _corner(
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
                            spacing=12,
                            tight=True,
                        )
                    ),
                ),
                bento_tile(
                    Cell(9, 4, 5, 5),
                    t("direct_link.notice.faster"),
                    _corner(
                        ft.Icon(ft.Icons.BOLT_ROUNDED, size=_FASTER_ICON, color=COLOR_SECONDARY)
                    ),
                ),
            ),
            later=Cell(6, 3, 10, 3),
            start=Cell(9, 4, 10, 3),
            on_start=self._accept,
        )

    def _accept(self) -> None:
        self.close()
        self._on_accept()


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
