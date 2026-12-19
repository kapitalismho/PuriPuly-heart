from __future__ import annotations

import contextlib
import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import flet as ft
from puri_scroll import PuriScrollView

from puripuly_heart.ui import motion
from puripuly_heart.ui.components.settings.settings_unit_card import SettingsUnitCard
from puripuly_heart.ui.components.shared_card_wrapper import SharedCardWrapper
from puripuly_heart.ui.flet_runtime import control_page, is_hover_active, update_control_if_mounted
from puripuly_heart.ui.theme import COLOR_PRIMARY, COLOR_SECONDARY

HUB_COLUMNS = 3
HUB_TILE_HEIGHT = SettingsUnitCard.DEFAULT_HEIGHT
HUB_SPACING = 16
HUB_ICON_SIZE = 58
HUB_LABEL_SIZE = 24
DETAIL_ENTER_OFFSET = 0.008


@dataclass(frozen=True, slots=True)
class SettingsCategory:
    key: str
    label: str
    icon: ft.IconData
    controls: Sequence[ft.Control]


class _HubTile(SharedCardWrapper):
    def __init__(
        self,
        category: SettingsCategory,
        *,
        font_family: str | None,
        on_open: Callable[[str], None],
        motion_scope: motion.MotionScope,
    ) -> None:
        self.category_key = category.key
        self._on_open = on_open
        self._motion_scope = motion_scope
        self.icon = ft.Icon(icon=category.icon, size=HUB_ICON_SIZE, color=COLOR_SECONDARY)
        self.label = ft.Text(
            category.label,
            size=HUB_LABEL_SIZE,
            weight=ft.FontWeight.BOLD,
            font_family=font_family,
            color=COLOR_SECONDARY,
            text_align=ft.TextAlign.CENTER,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        body = ft.Container(
            content=ft.Column(
                [self.icon, self.label],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=14,
            ),
            alignment=ft.Alignment.CENTER,
            expand=True,
            on_click=self._click,
            on_tap_down=lambda _e: motion.press(self, scope=self._motion_scope),
            on_hover=self._hover,
        )
        super().__init__(body, expand=True, height=HUB_TILE_HEIGHT, padding=20, interactive=True)

    def _click(self, _event: object) -> None:
        self._on_open(self.category_key)

    def _hover(self, event: ft.ControlEvent) -> None:
        self.set_hovered(is_hover_active(event))

    def set_hovered(self, hovered: bool, *, animate: bool = True) -> None:
        color = COLOR_PRIMARY if hovered else COLOR_SECONDARY
        self.icon.color = color
        self.label.color = color
        motion.hover_lift(
            self, hovered, animation=motion.HOVER_LIFT if animate else motion.INSTANT, update=False
        )
        update_control_if_mounted(self)

    def set_label(self, label: str, font_family: str | None) -> None:
        self.label.value = label
        self.label.font_family = font_family


class _DetailBody(ft.Container):
    def __init__(self, key: str, controls: Sequence[ft.Control], *, record_scroll) -> None:
        def on_scroll(event: ft.OnScrollEvent) -> None:
            ft.context.disable_auto_update()
            record_scroll(key, event)

        self.category_key = key
        self.scroller = PuriScrollView(
            content=ft.Container(
                content=ft.Column(controls=list(controls), spacing=HUB_SPACING),
                padding=ft.Padding.only(left=16, top=16, right=16, bottom=16),
            ),
            expand=True,
            scroll=ft.ScrollMode.AUTO,
            on_scroll=on_scroll,
            scroll_interval=0,
        )
        super().__init__(
            content=self.scroller,
            expand=True,
            visible=False,
            offset=ft.Offset(0, 0),
            opacity=1.0,
        )

    def restore_scroll(self, offset: float) -> None:
        page = control_page(self)
        if page is None:
            return
        run_task = getattr(page, "run_task", None)
        if callable(run_task):
            run_task(self._restore_scroll, offset)
            return
        with contextlib.suppress(Exception):
            result = self.scroller.scroll_to(offset=offset, duration=0)
            if inspect.isawaitable(result):
                result.close()

    async def _restore_scroll(self, offset: float) -> None:
        result = self.scroller.scroll_to(offset=offset, duration=0)
        if inspect.isawaitable(result):
            await result


class SettingsHubShell(ft.Stack):

    def __init__(
        self,
        *,
        categories: Sequence[SettingsCategory],
        font_family: str | None,
        on_detail_change: Callable[[str | None], None],
    ) -> None:
        keys = tuple(category.key for category in categories)
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("SettingsHubShell requires unique categories")
        self.category_order = keys
        self._on_detail_change = on_detail_change
        self._motion = motion.MotionScope()
        self.active_key: str | None = None
        self.scroll_offsets = dict.fromkeys(keys, 0.0)
        self.tiles = {
            category.key: _HubTile(
                category,
                font_family=font_family,
                on_open=self.open_category,
                motion_scope=self._motion,
            )
            for category in categories
        }
        self.body_by_key = {
            category.key: _DetailBody(
                category.key, category.controls, record_scroll=self._record_scroll
            )
            for category in categories
        }
        rows: list[ft.Control] = []
        tiles = list(self.tiles.values())
        for start in range(0, len(tiles), HUB_COLUMNS):
            chunk: list[ft.Control] = list(tiles[start : start + HUB_COLUMNS])
            while len(chunk) < HUB_COLUMNS:
                chunk.append(ft.Container(expand=True, height=HUB_TILE_HEIGHT))
            rows.append(ft.Row(chunk, spacing=HUB_SPACING))
        self.hub = ft.Container(
            content=ft.Column(rows, spacing=HUB_SPACING),
            padding=ft.Padding.all(16),
            expand=True,
            offset=ft.Offset(0, 0),
            opacity=1.0,
        )
        super().__init__(controls=[self.hub, *self.body_by_key.values()], expand=True)

    def open_category(self, key: str) -> None:
        if key not in self.body_by_key or self.active_key == key:
            return
        self._reset_tiles()
        self.active_key = key
        self.hub.visible = False
        for body_key, body in self.body_by_key.items():
            body.visible = body_key == key
        body = self.body_by_key[key]
        motion.slide_in(body, dy=DETAIL_ENTER_OFFSET, scope=self._motion)
        body.restore_scroll(self.scroll_offsets[key])
        self._on_detail_change(key)
        update_control_if_mounted(self)

    def return_to_hub(self) -> bool:
        if self.active_key is None:
            return False
        self.active_key = None
        for body in self.body_by_key.values():
            motion.cancel(body, update=False)
            body.visible = False
        self.hub.visible = True
        motion.slide_in(self.hub, dy=DETAIL_ENTER_OFFSET, scope=self._motion)
        self._on_detail_change(None)
        update_control_if_mounted(self)
        return True

    def set_category_label(self, key: str, label: str, font_family: str | None) -> None:
        self.tiles[key].set_label(label, font_family)

    def _reset_tiles(self) -> None:
        for tile in self.tiles.values():
            motion.cancel(tile, update=False)
            tile.set_hovered(False, animate=False)

    def _record_scroll(self, key: str, event: object) -> None:
        self.scroll_offsets[key] = float(getattr(event, "pixels", 0.0) or 0.0)

    def will_unmount(self) -> None:
        self._motion.reset(update=False)
