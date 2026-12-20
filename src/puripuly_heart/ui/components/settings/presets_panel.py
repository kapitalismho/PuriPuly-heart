from __future__ import annotations

from collections.abc import Callable, Sequence

import flet as ft

from puripuly_heart.app.services.preset_presentation import (
    PresetPresentation,
    PresetSlotPresentation,
)
from puripuly_heart.config.settings_vnext.preset_schema import PRESET_SLOTS
from puripuly_heart.ui import motion
from puripuly_heart.ui.components.settings.card_kit import SettingsCardKit
from puripuly_heart.ui.components.settings.settings_unit_card import SettingsUnitCard
from puripuly_heart.ui.flet_runtime import is_hover_active, update_control_if_mounted
from puripuly_heart.ui.fonts import font_for_language
from puripuly_heart.ui.i18n import get_locale, language_name, provider_label, t
from puripuly_heart.ui.presets import (
    PresetController,
    effective_peer_source,
    effective_peer_target,
    first_reason,
    peer_source_label,
    result_message,
)
from puripuly_heart.ui.theme import (
    COLOR_ACTIVE_CONTROL,
    COLOR_DISPLAY_SOURCE,
    COLOR_ERROR,
    COLOR_ON_ACTIVE_CONTROL,
    COLOR_ON_BACKGROUND,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    secondary_text_button_style,
    text_style,
)

_CJK_START = 0x3000
_CARD_SPACING = 16
_CARD_PADDING = 24
_CARD_RADIUS = 16
_CARD_HEIGHT = 3 * SettingsUnitCard.DEFAULT_HEIGHT + 2 * _CARD_SPACING
_CARD_INNER_WIDTH = 309.0
_TITLE_SIZE = 24
_EDIT_SIZE = 20
_ASR_SIZE = 20
_LANG_SIZE_CANDIDATES: tuple[int, ...] = (32, 28, 24, 20, 18, 16, 14)
_TRANS_SIZE_CANDIDATES: tuple[int, ...] = (24, 20, 16)
_EMPTY_PLUS_SIZE = 62
_EMPTY_PLUS_HOVER_SCALE = 1.08
_PIPELINE_GAP = 36
_CHANNEL_GAP = 8
_LANG_ROW_GAP = 8
_TRANS_ROW_GAP = 10
_COLOR_MORPH = ft.Animation(200, ft.AnimationCurve.EASE_OUT_CUBIC)


def _weighted_len(text: str) -> int:
    return sum(2 if ord(ch) >= _CJK_START else 1 for ch in text)


def _widest(*texts: str) -> str:
    return max(texts, key=_weighted_len)


def _fit_language_size(pairs: Sequence[tuple[str, str]]) -> int:
    for size in _LANG_SIZE_CANDIDATES:
        icon_w = size - 6
        arrow_w = size - 2
        overhead = icon_w + arrow_w + 3 * _LANG_ROW_GAP
        available = _CARD_INNER_WIDTH - overhead
        if all(
            (_weighted_len(src) + _weighted_len(dst)) * size * 0.54 <= available
            for src, dst in pairs
        ):
            return size
    return _LANG_SIZE_CANDIDATES[-1]


def _fit_translation_size(label: str) -> int:
    for size in _TRANS_SIZE_CANDIDATES:
        available = _CARD_INNER_WIDTH - size - _TRANS_ROW_GAP
        if _weighted_len(label) * size * 0.54 <= available:
            return size
    return _TRANS_SIZE_CANDIDATES[-1]


def _active_edit_button_style() -> ft.ButtonStyle:
    color = {
        ft.ControlState.HOVERED: ft.Colors.with_opacity(0.75, COLOR_ON_ACTIVE_CONTROL),
        ft.ControlState.DEFAULT: COLOR_ON_ACTIVE_CONTROL,
    }
    return ft.ButtonStyle(
        color=color,
        icon_color=color,
        text_style=text_style(size=_EDIT_SIZE, weight=ft.FontWeight.BOLD),
        overlay_color=ft.Colors.TRANSPARENT,
        animation_duration=0,
    )


def _inactive_edit_button_style() -> ft.ButtonStyle:
    style = secondary_text_button_style(size=_EDIT_SIZE)
    style.text_style = text_style(size=_EDIT_SIZE, weight=ft.FontWeight.BOLD)
    return style


class _PresetSlotCard(ft.Container):
    def __init__(
        self,
        slot: int,
        *,
        on_activate: Callable[[int], None],
        on_edit: Callable[[int], None],
        motion_scope: motion.MotionScope,
    ) -> None:
        self.slot = slot
        self._on_activate = on_activate
        self._on_edit = on_edit
        self._motion = motion_scope
        self._actionable = True
        self._empty = True

        self._title = ft.Text(
            "",
            size=_TITLE_SIZE,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._edit_button = ft.TextButton(
            content="",
            on_click=self._handle_edit_click,
            style=_inactive_edit_button_style(),
            visible=False,
        )
        header = ft.Row(
            controls=[
                ft.Container(content=self._title, expand=True),
                self._edit_button,
            ],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=8,
        )

        self._self_icon = ft.Icon(ft.Icons.MIC, size=26, color=COLOR_DISPLAY_SOURCE)
        self._self_src = ft.Text(
            "", size=32, weight=ft.FontWeight.BOLD, color=COLOR_ON_BACKGROUND, no_wrap=True
        )
        self._self_src2 = ft.Text(
            "",
            size=32,
            weight=ft.FontWeight.BOLD,
            color=COLOR_ON_BACKGROUND,
            no_wrap=True,
            visible=False,
        )
        self._self_arrow = ft.Icon(ft.Icons.ARROW_RIGHT_ALT, size=30, color=COLOR_SECONDARY)
        self._self_dst = ft.Text(
            "", size=32, weight=ft.FontWeight.BOLD, color=COLOR_ON_BACKGROUND, no_wrap=True
        )
        self._self_dst2 = ft.Text(
            "",
            size=32,
            weight=ft.FontWeight.BOLD,
            color=COLOR_ON_BACKGROUND,
            no_wrap=True,
            visible=False,
        )
        self._self_asr = ft.Text(
            "",
            size=_ASR_SIZE,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
            text_align=ft.TextAlign.CENTER,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )

        self._peer_icon = ft.Icon(ft.Icons.RECORD_VOICE_OVER, size=26, color=COLOR_DISPLAY_SOURCE)
        self._peer_src = ft.Text(
            "", size=32, weight=ft.FontWeight.BOLD, color=COLOR_ON_BACKGROUND, no_wrap=True
        )
        self._peer_arrow = ft.Icon(ft.Icons.ARROW_RIGHT_ALT, size=30, color=COLOR_SECONDARY)
        self._peer_dst = ft.Text(
            "", size=32, weight=ft.FontWeight.BOLD, color=COLOR_ON_BACKGROUND, no_wrap=True
        )
        self._peer_asr = ft.Text(
            "",
            size=_ASR_SIZE,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
            text_align=ft.TextAlign.CENTER,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )

        self._trans_icon = ft.Icon(ft.Icons.TRANSLATE, size=24, color=COLOR_DISPLAY_SOURCE)
        self._trans_text = ft.Text(
            "",
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_ON_BACKGROUND,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )

        self_group = ft.Column(
            controls=[
                ft.Row(
                    [
                        self._self_icon,
                        ft.Column(
                            [self._self_src, self._self_src2],
                            spacing=0,
                            tight=True,
                            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                        self._self_arrow,
                        ft.Column(
                            [self._self_dst, self._self_dst2],
                            spacing=0,
                            tight=True,
                            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                    ],
                    spacing=_LANG_ROW_GAP,
                    alignment=ft.MainAxisAlignment.CENTER,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    tight=True,
                ),
                self._self_asr,
            ],
            spacing=_CHANNEL_GAP,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            tight=True,
        )
        peer_group = ft.Column(
            controls=[
                ft.Row(
                    [self._peer_icon, self._peer_src, self._peer_arrow, self._peer_dst],
                    spacing=_LANG_ROW_GAP,
                    alignment=ft.MainAxisAlignment.CENTER,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    tight=True,
                ),
                self._peer_asr,
            ],
            spacing=_CHANNEL_GAP,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            tight=True,
        )

        self._pipelines = ft.Container(
            content=ft.Column(
                controls=[self_group, peer_group],
                spacing=_PIPELINE_GAP,
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            alignment=ft.Alignment.CENTER,
            expand=True,
        )
        self._footer = ft.Container(
            content=ft.Row(
                controls=[
                    self._trans_icon,
                    self._trans_text,
                ],
                spacing=_TRANS_ROW_GAP,
                alignment=ft.MainAxisAlignment.CENTER,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                tight=True,
            ),
            alignment=ft.Alignment.CENTER,
            padding=ft.Padding.only(bottom=6),
        )
        self._saved_body = ft.Column(
            controls=[self._pipelines, self._footer],
            spacing=0,
            expand=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            visible=False,
        )

        self._empty_icon = ft.Icon(
            ft.Icons.ADD_ROUNDED, size=_EMPTY_PLUS_SIZE, color=COLOR_SECONDARY
        )
        self._empty_plus = ft.Container(
            content=self._empty_icon,
            alignment=ft.Alignment.CENTER,
            scale=1.0,
            animate_scale=motion.HOVER_LIFT,
        )
        self._empty_body = ft.Container(
            content=self._empty_plus,
            alignment=ft.Alignment.CENTER,
            expand=True,
            visible=True,
        )

        super().__init__(
            content=ft.Column(
                controls=[header, self._saved_body, self._empty_body],
                spacing=0,
                expand=True,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
            bgcolor=COLOR_SURFACE,
            border_radius=_CARD_RADIUS,
            padding=ft.Padding.all(_CARD_PADDING),
            height=_CARD_HEIGHT,
            expand=True,
            clip_behavior=ft.ClipBehavior.HARD_EDGE,
            scale=1.0,
            animate_scale=motion.HOVER_LIFT,
            offset=ft.Offset(0, 0),
            animate_offset=motion.INSTANT,
            animate=_COLOR_MORPH,
            on_click=self._handle_click,
            on_hover=self._handle_hover,
            on_tap_down=self._handle_tap_down,
        )

    def _handle_click(self, _event: object) -> None:
        if self._actionable:
            self._on_activate(self.slot)

    def _handle_edit_click(self, _event: object) -> None:
        self._on_edit(self.slot)

    def _handle_tap_down(self, _event: object) -> None:
        if self._actionable:
            motion.press(self, scope=self._motion)

    def _handle_hover(self, event: ft.ControlEvent) -> None:
        hovered = is_hover_active(event)
        if self._empty:
            self._empty_icon.color = COLOR_PRIMARY if hovered else COLOR_SECONDARY
            motion.hover_lift(
                self._empty_plus,
                hovered,
                scale=_EMPTY_PLUS_HOVER_SCALE,
                animation=motion.HOVER_LIFT,
                update=False,
            )
        motion.hover_lift(
            self,
            hovered and self._actionable,
            animation=motion.HOVER_LIFT,
            update=False,
        )
        update_control_if_mounted(self)

    def set_font_family(self, font_family: str | None) -> None:
        for text in (
            self._title,
            self._self_src,
            self._self_src2,
            self._self_dst,
            self._self_dst2,
            self._self_asr,
            self._peer_src,
            self._peer_dst,
            self._peer_asr,
            self._trans_text,
        ):
            text.font_family = font_family

    def render_slot(
        self,
        entry: PresetSlotPresentation | None,
        *,
        translation_label: Callable[[str], str],
    ) -> None:
        available = entry is not None
        empty = entry is None or entry.state == "empty" or entry.languages is None
        self._empty = empty
        self._edit_button.content = t("presets.edit")
        self._edit_button.visible = not empty and available

        if empty:
            self._actionable = available
            self._title.value = t("presets.slot", slot=self.slot)
            self._title.color = COLOR_SECONDARY
            self._saved_body.visible = False
            self._empty_body.visible = True
            self.bgcolor = COLOR_SURFACE
            self.border = None
            self._empty_icon.color = COLOR_SECONDARY
            self._empty_plus.scale = 1.0
            update_control_if_mounted(self)
            return

        languages = entry.languages
        self_src = language_name(languages.source)
        self_dst = language_name(languages.target)
        self_src2 = (
            language_name(languages.secondary_source)
            if languages.secondary_source and languages.secondary_source != languages.source
            else ""
        )
        self_dst2 = (
            language_name(languages.secondary_target)
            if languages.secondary_target and languages.secondary_target != languages.target
            else ""
        )
        peer_src = peer_source_label(effective_peer_source(languages))
        peer_dst = language_name(effective_peer_target(languages))
        lang_size = _fit_language_size(
            (
                (_widest(self_src, self_src2), _widest(self_dst, self_dst2)),
                (peer_src, peer_dst),
            )
        )

        self_asr = provider_label(entry.self_stt).replace("\n", " ") if entry.self_stt else ""
        peer_asr = provider_label(entry.peer_stt).replace("\n", " ") if entry.peer_stt else ""
        trans_name = translation_label(entry.translation_model) if entry.translation_model else ""
        trans_size = _fit_translation_size(trans_name)

        self._title.value = entry.alias if entry.alias else t("presets.slot", slot=self.slot)
        self._self_src.value = self_src
        self._self_src2.value = self_src2
        self._self_src2.visible = bool(self_src2)
        self._self_dst.value = self_dst
        self._self_dst2.value = self_dst2
        self._self_dst2.visible = bool(self_dst2)
        self._self_asr.value = self_asr
        self._peer_src.value = peer_src
        self._peer_dst.value = peer_dst
        self._peer_asr.value = peer_asr
        self._trans_text.value = trans_name

        for text in (
            self._self_src,
            self._self_src2,
            self._self_dst,
            self._self_dst2,
            self._peer_src,
            self._peer_dst,
        ):
            text.size = lang_size
        self._self_icon.size = lang_size - 6
        self._peer_icon.size = lang_size - 6
        self._self_arrow.size = lang_size - 2
        self._peer_arrow.size = lang_size - 2
        self._trans_text.size = trans_size
        self._trans_icon.size = trans_size

        is_running = entry.state == "running"
        is_modified = entry.state in {"modified", "not_running"}
        is_unavailable = entry.state == "unavailable"
        self._actionable = available and not is_running
        if not self._actionable:
            motion.hover_lift(self, False, animation=motion.HOVER_LIFT, update=False)

        if is_running:
            on_active_sub = ft.Colors.with_opacity(0.84, COLOR_ON_ACTIVE_CONTROL)
            self.bgcolor = COLOR_ACTIVE_CONTROL
            self.border = None
            self._title.color = COLOR_ON_ACTIVE_CONTROL
            self._edit_button.style = _active_edit_button_style()
            main_color = COLOR_ON_ACTIVE_CONTROL
            icon_color = COLOR_ON_ACTIVE_CONTROL
            arrow_color = COLOR_ON_ACTIVE_CONTROL
            asr_color = on_active_sub
        else:
            self.bgcolor = COLOR_SURFACE
            self.border = ft.Border.all(2.5, COLOR_PRIMARY) if is_modified else None
            self._title.color = (
                COLOR_ERROR
                if is_unavailable
                else (COLOR_PRIMARY if is_modified else COLOR_SECONDARY)
            )
            self._edit_button.style = _inactive_edit_button_style()
            main_color = COLOR_ON_BACKGROUND
            icon_color = COLOR_DISPLAY_SOURCE
            arrow_color = COLOR_SECONDARY
            asr_color = COLOR_SECONDARY

        for text in (
            self._self_src,
            self._self_src2,
            self._self_dst,
            self._self_dst2,
            self._peer_src,
            self._peer_dst,
            self._trans_text,
        ):
            text.color = main_color
        for icon in (self._self_icon, self._peer_icon, self._trans_icon):
            icon.color = icon_color
        for arrow in (self._self_arrow, self._peer_arrow):
            arrow.color = arrow_color
        for asr in (self._self_asr, self._peer_asr):
            asr.color = asr_color

        body_opacity = 0.42 if is_unavailable else 1.0
        self._pipelines.opacity = body_opacity
        self._footer.opacity = body_opacity
        self._saved_body.visible = True
        self._empty_body.visible = False
        update_control_if_mounted(self)


class PresetsPanel:
    def __init__(
        self,
        kit: SettingsCardKit,
        *,
        open_editor: Callable[[int], None],
        run_task: Callable[..., object],
        translation_label: Callable[[str], str],
    ) -> None:
        self.kit = kit
        self._translation_label = translation_label
        self._open_editor = open_editor
        self._run_task = run_task
        self._controller: PresetController | None = None
        self._presentation: PresetPresentation | None = None
        self._motion = motion.MotionScope()
        self._cards = {
            slot: _PresetSlotCard(
                slot,
                on_activate=self.activate,
                on_edit=self.edit,
                motion_scope=self._motion,
            )
            for slot in PRESET_SLOTS
        }
        self.rows: tuple[ft.Control, ...] = (
            ft.Row(
                controls=[self._cards[slot] for slot in PRESET_SLOTS],
                spacing=_CARD_SPACING,
                vertical_alignment=ft.CrossAxisAlignment.START,
            ),
        )
        self.apply_locale()

    def bind(self, controller: PresetController) -> None:
        self._controller = controller
        controller.listen(self.render)

    def _entry(self, slot: int) -> PresetSlotPresentation | None:
        return self._presentation.slot(slot) if self._presentation is not None else None

    def render(self, presentation: PresetPresentation | None = None) -> None:
        if presentation is not None:
            self._presentation = presentation
        for slot, card in self._cards.items():
            card.render_slot(self._entry(slot), translation_label=self._translation_label)

    def apply_locale(self) -> None:
        font_family = font_for_language(get_locale())
        for card in self._cards.values():
            card.set_font_family(font_family)
        self.render()

    def edit(self, slot: int) -> None:
        if self._entry(slot) is not None:
            self._open_editor(slot)

    def activate(self, slot: int) -> None:
        entry = self._entry(slot)
        controller = self._controller
        if entry is None or controller is None:
            return
        card = self._cards[slot]
        if entry.state == "empty":
            self._open_editor(slot)
            return
        if entry.state == "unavailable":
            motion.shake(card, scope=self._motion)
            reason = first_reason(entry)
            if reason:
                self.kit.show_snackbar(reason, COLOR_ERROR)
            return
        if entry.state == "running":
            return
        motion.bounce(card, scope=self._motion)
        controller.apply(slot, self._applied)

    def _applied(self, slot: int, result: dict) -> None:
        message = result_message(result)
        if message is not None:
            motion.shake(self._cards[slot], scope=self._motion)
            self.kit.show_snackbar(message, COLOR_ERROR)

    def will_hide(self) -> None:
        self._motion.reset(update=False)


__all__ = ["PresetsPanel"]
