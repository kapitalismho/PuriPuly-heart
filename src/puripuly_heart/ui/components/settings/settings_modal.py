"""Settings selection modal component.

Provides a reusable modal dialog for selecting settings options
with optional descriptions for each option.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import flet as ft
from puri_scroll import PuriListView

from puripuly_heart.app.ports.ui_models import OptionItem
from puripuly_heart.ui import motion
from puripuly_heart.ui.flet_runtime import is_hover_active, update_control_if_mounted
from puripuly_heart.ui.theme import (
    COLOR_ACTIVE_CONTROL,
    COLOR_NEUTRAL_DARK,
    COLOR_ON_ACTIVE_CONTROL,
    COLOR_ON_BACKGROUND,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    COLOR_WINDOW_BACKGROUND,
)

_SELECTION_POP = ft.Animation(220, ft.AnimationCurve.EASE_OUT_BACK)


class SettingsModal:
    """Modal dialog for settings selection.

    Features:
    - Scrollable option list with current selection highlighted
    - Optional descriptions for each option
    - Closes on selection or outside click
    """

    def __init__(
        self,
        page: ft.Page,
        title: str,
        options: Sequence[OptionItem],
        on_select: Callable[[str], None],
        *,
        show_description: bool = False,
        two_column: bool = False,
        left_column_sections: int = 1,
        multi_select: bool = False,
        min_selected: int = 1,
        on_selection_change: Callable[[tuple[str, ...]], None] | None = None,
    ):
        """Initialize settings modal.

        Args:
            page: Flet page for dialog management.
            title: Modal title text.
            options: List of OptionItem objects.
            on_select: Callback when an option is selected (receives value).
            show_description: Whether to show descriptions for options.
            two_column: Whether to force a 2-column layout. When False, the
                modal always renders as a single column regardless of how
                many sections the options carry.
            left_column_sections: Number of sections placed in the left column
                of a two-column layout. Only used when two_column is True.
        """
        self._page = page
        self._title = title
        self._options = options
        self._on_select = on_select
        self._show_description = show_description
        self._two_column = two_column
        self._left_column_sections = left_column_sections
        self._multi_select = multi_select
        self._min_selected = max(0, int(min_selected))
        self._on_selection_change = on_selection_change
        self._dialog: ft.AlertDialog | None = None
        self._option_list: PuriListView | ft.Row | None = None
        self._section_lists: list[tuple[PuriListView, list[str]]] | None = None
        self._current: str = ""
        self._selected: set[str] = set()
        self._loading_section: str = ""
        self._partition_left_sections = left_column_sections
        self._motion = motion.MotionScope()
        self._multi_cards: dict[str, ft.Container] = {}
        self._hovered_card: ft.Container | None = None

    def open(self, current: str | Sequence[str] = "", *, loading_section: str = "") -> None:
        """Open the settings selection dialog.

        Args:
            current: Currently selected option value.
            loading_section: Section label to show as loading placeholder.
                When set, a spinner is shown for that section instead of options.
        """
        self._reset_option_motion()
        if isinstance(current, str):
            self._current = current
            self._selected = {current} if current else set()
        else:
            self._selected = {str(value) for value in current if str(value)}
            self._current = next(iter(self._selected), "")
        self._loading_section = loading_section
        sections = self._collect_sections()
        is_two_column = self._two_column
        option_list = self._build_option_list(current, sections, is_two_column)

        content_controls: list[ft.Control] = [
            ft.Text(
                self._title,
                size=24,
                weight=ft.FontWeight.BOLD,
                color=COLOR_SECONDARY,
            ),
            ft.Container(height=16),
            option_list,
        ]

        modal_content = ft.Container(
            content=ft.Column(
                content_controls,
                spacing=8,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
            width=880 if is_two_column else 600,
            height=700,
            padding=ft.Padding.symmetric(horizontal=32, vertical=32),
            bgcolor=COLOR_SURFACE,
            border_radius=28,
        )

        # Transparent AlertDialog
        self._dialog = ft.AlertDialog(
            modal=False,
            content=modal_content,
            content_padding=0,
            bgcolor=ft.Colors.TRANSPARENT,
            on_dismiss=self._handle_dismiss,
        )

        motion.show_modal(self._page, self._dialog)

    def replace_options(self, options: Sequence[OptionItem]) -> None:
        """Replace the option list after the modal is open.

        Args:
            options: New list of OptionItem objects.
        """
        self._reset_option_motion()
        self._options = options
        self._loading_section = ""
        if self._section_lists is not None:
            for list_view, assigned_sections in self._section_lists:
                list_view.controls = self._build_column_items(self._current, assigned_sections)
                try:
                    list_view.update()
                except Exception:
                    pass
        elif self._option_list is not None:
            self._option_list.controls = self._build_option_items(self._current)
            try:
                self._option_list.update()
            except Exception:
                pass

    def _collect_sections(self) -> list[str]:
        """Collect distinct section labels in order of appearance."""
        seen: list[str] = []
        for option in self._options:
            if option.section and option.section not in seen:
                seen.append(option.section)
        return seen

    def _build_option_list(
        self,
        current: str,
        sections: list[str] | None = None,
        is_two_column: bool | None = None,
    ) -> ft.Control:
        """Build scrollable list of options."""
        if sections is None:
            sections = self._collect_sections()
        if is_two_column is None:
            is_two_column = self._two_column
        if is_two_column:
            return self._build_two_column_list(current, sections)
        return self._build_single_column_list(current)

    def _build_single_column_list(self, current: str) -> PuriListView:
        items = self._build_option_items(current)
        self._option_list = PuriListView(
            controls=items,
            expand=True,
            spacing=12,
            padding=ft.Padding.only(right=8, bottom=12),
        )
        self._section_lists = None
        return self._option_list

    def _build_two_column_list(self, current: str, sections: list[str]) -> ft.Row:
        columns: list[ft.Control] = []
        self._section_lists = []
        for assigned_sections in self._partition_sections(sections, 2):
            list_view = PuriListView(
                controls=self._build_column_items(current, assigned_sections),
                expand=True,
                spacing=12,
                padding=ft.Padding.only(right=8, bottom=12),
            )
            self._section_lists.append((list_view, assigned_sections))
            columns.append(ft.Container(content=list_view, width=400))
        self._option_list = ft.Row(
            controls=columns,
            spacing=16,
            expand=True,
        )
        return self._option_list

    def _partition_sections(self, sections: list[str], n_columns: int) -> list[list[str]]:
        """Distribute sections across a fixed number of columns.

        The first column receives ``left_column_sections`` leading groups;
        the remaining sections are balanced across the other columns.
        """
        n = len(sections)
        if n == 0:
            return [[] for _ in range(n_columns)]
        if n_columns <= 1:
            return [list(sections)]
        left_count = self._partition_left_sections
        left_count = max(1, min(left_count, n))
        left = list(sections[:left_count])
        rest = sections[left_count:]
        remaining = n_columns - 1
        if not rest:
            return [left, []]
        base = len(rest) // remaining
        extra = len(rest) % remaining
        cols: list[list[str]] = [left]
        idx = 0
        for i in range(remaining):
            size = base + (1 if i < extra else 0)
            cols.append(list(rest[idx : idx + size]))
            idx += size
        return cols

    def _build_column_items(
        self,
        current: str,
        assigned_sections: list[str],
    ) -> list[ft.Control]:
        """Build items for a single column, including headers for each assigned section."""
        items: list[ft.Control] = []
        is_first = True
        for section in assigned_sections:
            items.append(self._build_section_header(section, is_first=is_first))
            if self._loading_section and section == self._loading_section:
                items.append(self._build_loading_placeholder())
            else:
                for option in self._options:
                    if option.section != section:
                        continue
                    items.append(self._build_option_card(option, current))
            is_first = False
        return items

    def _build_option_items(self, current: str) -> list[ft.Control]:
        """Build list of option item controls (1-column mode)."""
        items: list[ft.Control] = []
        previous_section: str | None = None
        is_first_section = True
        for option in self._options:
            if option.section and option.section != previous_section:
                items.append(self._build_section_header(option.section, is_first_section))
                previous_section = option.section
                is_first_section = False
                if self._loading_section and option.section == self._loading_section:
                    items.append(self._build_loading_placeholder())
                    continue
            if self._loading_section and option.section == self._loading_section:
                continue
            items.append(self._build_option_card(option, current))
        return items

    def _build_option_card(self, option: OptionItem, current: str) -> ft.Control:
        """Build a single option card."""
        is_selected = (
            option.value in self._selected if self._multi_select else option.value == current
        ) and not option.disabled

        if option.disabled:
            bg_color = COLOR_WINDOW_BACKGROUND
            text_color = ft.Colors.with_opacity(0.35, COLOR_NEUTRAL_DARK)
            desc_color = ft.Colors.with_opacity(0.35, COLOR_NEUTRAL_DARK)
            border = None
        else:
            bg_color = COLOR_ACTIVE_CONTROL if is_selected else COLOR_WINDOW_BACKGROUND
            text_color = COLOR_ON_ACTIVE_CONTROL if is_selected else COLOR_ON_BACKGROUND
            desc_color = (
                ft.Colors.with_opacity(0.8, COLOR_ON_ACTIVE_CONTROL)
                if is_selected
                else COLOR_NEUTRAL_DARK
            )
            border = None

        if self._show_description and option.description:
            content = ft.Column(
                controls=[
                    ft.Text(
                        option.label,
                        size=20,
                        color=text_color,
                        weight=ft.FontWeight.BOLD,
                        text_align=ft.TextAlign.CENTER,
                    ),
                    ft.Text(
                        option.description,
                        size=16,
                        color=desc_color,
                        text_align=ft.TextAlign.CENTER,
                    ),
                ],
                spacing=8,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                tight=True,
            )
        else:
            content = ft.Text(
                option.label,
                size=20,
                color=text_color,
                weight=ft.FontWeight.BOLD,
                text_align=ft.TextAlign.CENTER,
            )

        card = ft.Container(
            content=content,
            bgcolor=bg_color,
            border_radius=16,
            border=border,
            padding=ft.Padding.symmetric(horizontal=24, vertical=12),
            alignment=ft.Alignment.CENTER,
            on_click=None if option.disabled else lambda e, val=option.value: self._select(val),
            on_hover=None if option.disabled else self._on_item_hover,
            on_tap_down=None if option.disabled else self._on_item_tap_down,
            animate=ft.Animation(150, ft.AnimationCurve.EASE_OUT),
            animate_scale=motion.PRESS,
            scale=1.0,
            height=110,
        )
        if self._multi_select and not option.disabled:
            self._multi_cards[option.value] = card
        return card

    def _build_loading_placeholder(self) -> ft.Control:
        """Build a loading placeholder with a spinner."""
        from puripuly_heart.ui.components.loading_spinner import create_section_spinner

        return ft.Container(
            content=ft.Row(
                controls=[
                    create_section_spinner(size=32, stroke_width=3),
                ],
                alignment=ft.MainAxisAlignment.CENTER,
            ),
            bgcolor=COLOR_WINDOW_BACKGROUND,
            border_radius=16,
            padding=ft.Padding.all(24),
            height=110,
        )

    def _build_section_header(self, label: str, is_first: bool) -> ft.Control:
        """Build a section header label."""
        controls: list[ft.Control] = []
        if not is_first:
            controls.append(ft.Container(height=8))
        controls.append(
            ft.Text(
                label,
                size=18,
                weight=ft.FontWeight.BOLD,
                color=COLOR_SECONDARY,
            )
        )
        return ft.Container(
            content=ft.Column(controls, spacing=0),
            padding=ft.Padding.symmetric(horizontal=4),
        )

    def _on_item_tap_down(self, event: ft.ControlEvent) -> None:
        motion.press(event.control, scope=self._motion)

    def _on_item_hover(self, event: ft.ControlEvent) -> None:
        card = event.control
        if is_hover_active(event):
            self._hovered_card = card
        elif self._hovered_card is card:
            self._hovered_card = None
        if card.bgcolor != COLOR_ACTIVE_CONTROL:
            self._paint_option_card(card, selected=False)
            update_control_if_mounted(card)

    def _paint_option_card(self, card: ft.Container, *, selected: bool) -> None:
        hovered = self._hovered_card is card
        text_color = (
            COLOR_ON_ACTIVE_CONTROL
            if selected
            else (COLOR_PRIMARY if hovered else COLOR_ON_BACKGROUND)
        )
        card.bgcolor = COLOR_ACTIVE_CONTROL if selected else COLOR_WINDOW_BACKGROUND
        content = card.content
        if isinstance(content, ft.Text):
            content.color = text_color
        else:
            title, detail = content.controls
            title.color = text_color
            detail.color = (
                ft.Colors.with_opacity(0.8, COLOR_ON_ACTIVE_CONTROL)
                if selected
                else COLOR_PRIMARY if hovered else COLOR_NEUTRAL_DARK
            )

    def _selected_values(self) -> tuple[str, ...]:
        return tuple(option.value for option in self._options if option.value in self._selected)

    def _reset_option_motion(self) -> None:
        self._motion.reset(update=False)
        self._hovered_card = None
        self._multi_cards.clear()

    def _handle_dismiss(self, event: ft.ControlEvent) -> None:
        if event.control is self._dialog:
            self._reset_option_motion()
            self._dialog = None

    def _select(self, value: str) -> None:
        """Handle option selection."""
        if self._multi_select:
            if value in self._selected:
                if len(self._selected) <= self._min_selected:
                    return
                self._selected.remove(value)
            else:
                self._selected.add(value)
            card = self._multi_cards.get(value)
            if card is not None:
                self._paint_option_card(card, selected=value in self._selected)
                motion.pop(
                    card, start=0.96, peak=1.02, animation=_SELECTION_POP, scope=self._motion
                )
                if not motion.is_animating(card):
                    update_control_if_mounted(card)
            if self._on_selection_change is not None:
                self._on_selection_change(self._selected_values())
            return
        if self._dialog:
            self._reset_option_motion()
            motion.close_modal(self._page, self._dialog)
        self._on_select(value)
