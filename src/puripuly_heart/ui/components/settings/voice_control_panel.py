from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import flet as ft
from puri_scroll import PuriScrollView

from puripuly_heart.app.ports.settings_view import (
    GeneralSettingsSnapshot,
    VoiceInputSettingsIntent,
)
from puripuly_heart.app.services.voice_feedback import (
    GoalLine,
    outcome_summary,
    reason_text,
    receipt_lines,
)
from puripuly_heart.ui import motion
from puripuly_heart.ui.components.modal_kit import (
    CARD_DETAIL_SIZE,
    CARD_RADIUS,
    CARD_SPACING,
    SECTION_TEXT_SIZE,
    build_modal_dialog,
    build_modal_surface,
    build_section_header,
)
from puripuly_heart.ui.components.settings.card_kit import SettingsCardKit
from puripuly_heart.ui.flet_runtime import update_control_if_mounted
from puripuly_heart.ui.fonts import font_for_language
from puripuly_heart.ui.i18n import get_locale, t
from puripuly_heart.ui.theme import (
    COLOR_ERROR,
    COLOR_ON_BACKGROUND,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_WINDOW_BACKGROUND,
    secondary_text_button_style,
)

_VOLUME_MIN = 0
_VOLUME_MAX = 100
_VOLUME_STEP = 10
_AVAILABILITY_SIZE = 16
_FOOTNOTE_SIZE = 14
_STEPPER_HEIGHT = 64
_MODAL_BOX_PADDING = ft.Padding.symmetric(horizontal=20, vertical=16)


class VoiceControlPanel:
    def __init__(
        self,
        kit: SettingsCardKit,
        *,
        on_preferences_change: Callable[[VoiceInputSettingsIntent], None],
        latest_receipt: Callable[[], dict | None],
    ) -> None:
        self._kit = kit
        self._on_preferences_change = on_preferences_change
        self._latest_receipt = latest_receipt
        self._has_general = False
        self._enabled = False
        self._hand = "left"
        self._volume = 70
        self._muted = False
        self._haptics = False
        self._guide_seen = False
        self._availability: dict | None = None
        self._receipt: dict | None = None
        self._dialog: ft.AlertDialog | None = None
        self._dialog_kind: str | None = None
        self._dialog_page: ft.Page | None = None

        font_family = font_for_language(get_locale())
        self._enabled_title = self._make_title("settings.voice.title", font_family)
        self._enabled_value = self._make_clickable(
            self._enabled_label(), self._on_enabled_click, toggle=True
        )
        self._availability_text = ft.Text(
            "",
            size=_AVAILABILITY_SIZE,
            color=COLOR_SECONDARY,
            font_family=font_family,
            text_align=ft.TextAlign.CENTER,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
            visible=False,
        )
        self._enabled_card = kit.unit_card(
            title=self._enabled_title,
            value=self._enabled_value,
            extra_controls=(self._availability_text,),
        )

        self._hand_title = self._make_title("settings.voice.hand.title", font_family)
        self._hand_value = self._make_clickable(
            self._hand_label(), self._on_hand_click, toggle=True
        )
        self._hand_card = kit.unit_card(title=self._hand_title, value=self._hand_value)

        self._sound_title = self._make_title("settings.voice.sound.title", font_family)
        self._sound_minus = self._make_clickable("−", self._on_sound_decrease, toggle=True)
        self._sound_value = self._make_clickable(
            self._sound_label(), self._on_sound_value_click, toggle=True
        )
        self._sound_plus = self._make_clickable("+", self._on_sound_increase, toggle=True)
        self._sound_minus.height = _STEPPER_HEIGHT
        self._sound_value.height = _STEPPER_HEIGHT
        self._sound_plus.height = _STEPPER_HEIGHT
        self._sound_row = ft.Row(
            controls=[self._sound_minus, self._sound_value, self._sound_plus],
            spacing=4,
            alignment=ft.MainAxisAlignment.CENTER,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
        self._sound_card = kit.unit_card(
            title=self._sound_title,
            value=self._sound_row,
            actions=(self._sound_minus, self._sound_value, self._sound_plus),
        )

        self._haptics_title = self._make_title("settings.voice.haptics.title", font_family)
        self._haptics_value = self._make_clickable(
            self._haptics_label(), self._on_haptics_click, toggle=True
        )
        self._haptics_card = kit.unit_card(title=self._haptics_title, value=self._haptics_value)

        self._guide_title = self._make_title("settings.voice.guide.title", font_family)
        self._guide_value = self._make_clickable(
            t("settings.voice.guide.open"), self._on_guide_click
        )
        self._guide_card = kit.unit_card(title=self._guide_title, value=self._guide_value)

        self._result_title = self._make_title("settings.voice.result.title", font_family)
        self._result_value = self._make_clickable(
            t("settings.voice.result.none"), self._on_result_click
        )
        self._result_card = kit.unit_card(title=self._result_title, value=self._result_value)

        self.rows: tuple[ft.Control, ...] = (
            kit.triple_row(self._enabled_card, self._hand_card, self._sound_card),
            kit.triple_row(self._haptics_card, self._guide_card, self._result_card),
        )
        self._render_state()
        self.refresh_latest_result()

    def sync(self, general: GeneralSettingsSnapshot | None) -> None:
        self._has_general = general is not None
        if general is not None:
            self._enabled = bool(general.voice_input_enabled)
            self._hand = (
                general.voice_input_hand
                if general.voice_input_hand in ("left", "right")
                else "left"
            )
            self._volume = max(_VOLUME_MIN, min(_VOLUME_MAX, int(general.voice_input_sound_volume)))
            self._muted = bool(general.voice_input_sound_muted)
            self._haptics = bool(general.voice_input_haptics)
            self._guide_seen = bool(general.voice_input_guide_seen)
        self._render_state()

    def refresh_latest_result(self) -> None:
        self._receipt = self._latest_receipt()
        self._kit.set_value(self._result_value, t(self._result_summary_key()))
        update_control_if_mounted(self._result_value)

    def set_availability(self, status: dict | None) -> None:
        self._availability = status
        self._sync_availability()

    def apply_locale(self) -> None:
        font_family = font_for_language(get_locale())
        self._enabled_title.value = t("settings.voice.title")
        self._hand_title.value = t("settings.voice.hand.title")
        self._sound_title.value = t("settings.voice.sound.title")
        self._haptics_title.value = t("settings.voice.haptics.title")
        self._guide_title.value = t("settings.voice.guide.title")
        self._result_title.value = t("settings.voice.result.title")
        for title in self._titles():
            title.font_family = font_family
            update_control_if_mounted(title)
        for control in self._value_controls():
            content = control.content
            if isinstance(content, ft.Text):
                content.font_family = font_family
        self._availability_text.font_family = font_family
        self._kit.set_value(self._enabled_value, self._enabled_label())
        self._kit.set_value(self._hand_value, self._hand_label())
        self._kit.set_value(self._sound_value, self._sound_label())
        self._kit.set_value(self._haptics_value, self._haptics_label())
        self._kit.set_value(self._guide_value, t("settings.voice.guide.open"))
        self._kit.set_value(self._result_value, t(self._result_summary_key()))
        for control in self._value_controls():
            update_control_if_mounted(control)
        self._sync_availability()
        kind = self._dialog_kind
        if kind is not None:
            self._close_modal()
            if kind == "gesture":
                self._open_gesture_modal()
            else:
                self._open_result_modal()

    def will_hide(self) -> None:
        self._close_modal()

    def _make_title(self, key: str, font_family: str | None) -> ft.Text:
        title = self._kit.title(t(key))
        title.font_family = font_family
        return title

    def _make_clickable(
        self, text: str, on_click: Callable[..., None], *, toggle: bool = False
    ) -> ft.Container:
        return self._kit.clickable(text, on_click, size=28, toggle=toggle)

    def _titles(self) -> tuple[ft.Text, ...]:
        return (
            self._enabled_title,
            self._hand_title,
            self._sound_title,
            self._haptics_title,
            self._guide_title,
            self._result_title,
        )

    def _value_controls(self) -> tuple[ft.Container, ...]:
        return (
            self._enabled_value,
            self._hand_value,
            self._sound_minus,
            self._sound_value,
            self._sound_plus,
            self._haptics_value,
            self._guide_value,
            self._result_value,
        )

    def _enabled_label(self) -> str:
        return t("settings.option.on" if self._enabled else "settings.option.off")

    def _hand_label(self) -> str:
        key = "settings.voice.hand.right" if self._hand == "right" else "settings.voice.hand.left"
        return t(key)

    def _sound_label(self) -> str:
        if self._muted:
            return t("settings.voice.sound.muted")
        return f"{self._volume}%"

    def _haptics_label(self) -> str:
        return t("settings.option.on" if self._haptics else "settings.option.off")

    def _result_summary_key(self) -> str:
        if self._receipt is None:
            return "settings.voice.result.none"
        status = self._receipt.get("status")
        if status == "applied":
            return "settings.voice.result.applied"
        if status in {"partial", "degraded"}:
            return "settings.voice.result.partial"
        if status == "noop":
            return "settings.voice.result.noop"
        if status in {"pending", "accepted"}:
            return "settings.voice.result.pending"
        return "settings.voice.result.not_applied"

    def _render_state(self) -> None:
        self._kit.set_value(self._enabled_value, self._enabled_label())
        self._kit.set_value(self._hand_value, self._hand_label())
        self._kit.set_value(self._sound_value, self._sound_label())
        self._kit.set_value(self._haptics_value, self._haptics_label())
        self._kit.set_value(self._guide_value, t("settings.voice.guide.open"))
        self._kit.set_value(self._result_value, t(self._result_summary_key()))
        disabled = not self._has_general
        for control in self._value_controls():
            control.disabled = disabled
        self._sync_availability()
        for control in self._value_controls():
            update_control_if_mounted(control)

    def _sync_availability(self) -> None:
        text = ""
        status = self._availability
        if self._has_general and self._enabled and status is not None and status.get("enabled"):
            if not status.get("available"):
                text = t("settings.voice.availability.steamvr")
            elif not status.get("capture_available"):
                text = t("settings.voice.availability.microphone")
        self._availability_text.value = text
        self._availability_text.visible = bool(text)
        self._availability_text.font_family = font_for_language(get_locale())
        update_control_if_mounted(self._availability_text)

    def _emit(self) -> None:
        self._on_preferences_change(
            VoiceInputSettingsIntent(
                enabled=self._enabled,
                hand=self._hand,
                sound_volume=self._volume,
                sound_muted=self._muted,
                haptics=self._haptics,
                guide_seen=self._guide_seen,
            )
        )

    def _on_enabled_click(self, _event: object | None = None) -> None:
        if not self._has_general:
            return
        enabled = not self._enabled
        disclose = enabled and not self._guide_seen
        self._enabled = enabled
        if disclose:
            self._guide_seen = True
        self._kit.set_value(self._enabled_value, self._enabled_label())
        self._kit.animate_toggle(self._enabled_value, enabled)
        self._sync_availability()
        self._emit()
        if disclose:
            self._open_gesture_modal()

    def _on_hand_click(self, _event: object | None = None) -> None:
        if not self._has_general:
            return
        self._hand = "right" if self._hand == "left" else "left"
        self._kit.set_value(self._hand_value, self._hand_label())
        self._kit.animate_toggle(self._hand_value, self._hand == "right")
        self._emit()

    def _on_haptics_click(self, _event: object | None = None) -> None:
        if not self._has_general:
            return
        self._haptics = not self._haptics
        self._kit.set_value(self._haptics_value, self._haptics_label())
        self._kit.animate_toggle(self._haptics_value, self._haptics)
        self._emit()

    def _on_sound_decrease(self, _event: object | None = None) -> None:
        self._step_volume(-_VOLUME_STEP, self._sound_minus)

    def _on_sound_increase(self, _event: object | None = None) -> None:
        self._step_volume(_VOLUME_STEP, self._sound_plus)

    def _step_volume(self, delta: int, action: ft.Container) -> None:
        if not self._has_general:
            return
        target = max(_VOLUME_MIN, min(_VOLUME_MAX, self._volume + delta))
        if target == self._volume:
            self._shake_sound_card(action)
            return
        self._volume = target
        self._muted = False
        motion.cancel(self._sound_card, channels=("offset",), update=False)
        self._kit.bounce(action)
        glyph = action.content
        if isinstance(glyph, ft.Text):
            motion.nudge(
                glyph,
                dx=math.copysign(motion.NUDGE_DISTANCE, delta),
                dy=0,
            )
        self._kit.set_value(self._sound_value, self._sound_label())
        label = self._sound_value.content
        if isinstance(label, ft.Text):
            self._kit.slide_label(label, dx=-math.copysign(motion.TEXT_SWAP_OFFSET, delta))
        self._emit()

    def _shake_sound_card(self, action: ft.Container) -> None:
        glyph = action.content
        if isinstance(glyph, ft.Text):
            motion.cancel(glyph)
        label = self._sound_value.content
        if isinstance(label, ft.Text):
            motion.cancel(label)
        motion.shake(self._sound_card)

    def _on_sound_value_click(self, _event: object | None = None) -> None:
        if not self._has_general:
            return
        self._muted = not self._muted
        self._kit.set_value(self._sound_value, self._sound_label())
        self._kit.animate_toggle(self._sound_value, not self._muted)
        self._emit()

    def _on_guide_click(self, _event: object | None = None) -> None:
        if not self._has_general:
            return
        self._open_gesture_modal()

    def _on_result_click(self, _event: object | None = None) -> None:
        if not self._has_general:
            return
        self._open_result_modal()

    def _open_gesture_modal(self) -> None:
        body = self._build_modal_body(self._gesture_blocks())
        self._show_modal("gesture", t("settings.voice.guide.modal_title"), body)

    def _open_result_modal(self) -> None:
        self.refresh_latest_result()
        body = self._build_modal_body(self._result_blocks())
        self._show_modal("result", t("settings.voice.result.modal_title"), body)

    def _show_modal(self, kind: str, title: str, body: ft.Control) -> None:
        page = self._kit.page()
        if page is None:
            return
        if self._dialog is not None:
            self._close_modal()
        surface = build_modal_surface(title, body)
        content = surface.content
        if isinstance(content, ft.Column) and content.controls:
            header = content.controls[0]
            if isinstance(header, ft.Text):
                header.font_family = font_for_language(get_locale())
        dialog = build_modal_dialog(surface, on_dismiss=self._on_dialog_dismiss)
        self._dialog = dialog
        self._dialog_kind = kind
        self._dialog_page = page
        motion.show_modal(page, dialog)

    def _on_dialog_dismiss(self, _event: object | None = None) -> None:
        self._dialog = None
        self._dialog_kind = None
        self._dialog_page = None

    def _close_modal(self) -> None:
        dialog = self._dialog
        page = self._dialog_page if self._dialog_page is not None else self._kit.page()
        self._dialog = None
        self._dialog_kind = None
        self._dialog_page = None
        if dialog is None or page is None:
            return
        try:
            motion.close_modal(page, dialog)
        except Exception:
            return

    def _build_modal_body(self, blocks: Sequence[ft.Control]) -> ft.Control:
        scroll = PuriScrollView(
            content=ft.Container(
                content=ft.Column(
                    controls=list(blocks),
                    spacing=CARD_SPACING,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
                padding=ft.Padding.only(right=8, bottom=8),
            ),
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )
        close_button = ft.TextButton(
            content=t("settings.voice.close"),
            style=secondary_text_button_style(size=SECTION_TEXT_SIZE),
            on_click=lambda _event: self._close_modal(),
        )
        close_row = ft.Row(
            controls=[ft.Container(expand=True), close_button],
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
        return ft.Column(
            controls=[scroll, close_row],
            spacing=CARD_SPACING,
            expand=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )

    def _modal_header(self, key: str) -> ft.Text:
        header = build_section_header(t(key))
        header.font_family = font_for_language(get_locale())
        return header

    def _text_value(
        self,
        value: str,
        *,
        size: int = CARD_DETAIL_SIZE,
        weight: ft.FontWeight | None = None,
        color: str = COLOR_ON_BACKGROUND,
    ) -> ft.Text:
        return ft.Text(
            value,
            size=size,
            weight=weight,
            color=color,
            font_family=font_for_language(get_locale()),
        )

    def _modal_text(
        self,
        key: str,
        *,
        size: int = CARD_DETAIL_SIZE,
        weight: ft.FontWeight | None = None,
        color: str = COLOR_ON_BACKGROUND,
        **params: object,
    ) -> ft.Text:
        return self._text_value(t(key, **params), size=size, weight=weight, color=color)

    @staticmethod
    def _modal_box(content: ft.Control) -> ft.Container:
        return ft.Container(
            content=content,
            bgcolor=COLOR_WINDOW_BACKGROUND,
            border_radius=CARD_RADIUS,
            padding=_MODAL_BOX_PADDING,
        )

    def _gesture_blocks(self) -> list[ft.Control]:
        hand = self._hand_label()
        return [
            self._modal_header("settings.voice.guide.how_title"),
            self._modal_box(
                ft.Column(
                    controls=[
                        self._modal_text(
                            "settings.voice.guide.step_hold",
                            hand=hand,
                            weight=ft.FontWeight.BOLD,
                        ),
                        self._modal_text(
                            "settings.voice.guide.step_speak",
                            weight=ft.FontWeight.BOLD,
                        ),
                        self._modal_text("settings.voice.guide.ready_meaning"),
                    ],
                    spacing=10,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                )
            ),
            self._modal_header("settings.voice.guide.examples_title"),
            self._modal_box(
                ft.Column(
                    controls=[
                        self._modal_text("settings.voice.guide.examples_intro"),
                        self._modal_text(
                            "settings.voice.guide.example_short",
                            weight=ft.FontWeight.BOLD,
                        ),
                        self._modal_text(
                            "settings.voice.guide.example_natural",
                            weight=ft.FontWeight.BOLD,
                        ),
                        self._modal_text("settings.voice.guide.combination"),
                    ],
                    spacing=10,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                )
            ),
            self._modal_box(self._modal_text("settings.voice.guide.captions_off")),
            self._modal_header("settings.voice.guide.data_title"),
            self._modal_box(
                ft.Column(
                    controls=[
                        self._modal_text("settings.voice.guide.data_asr"),
                        self._modal_text("settings.voice.guide.data_local"),
                        self._modal_text("settings.voice.guide.data_controls"),
                    ],
                    spacing=10,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                )
            ),
        ]

    def _result_blocks(self) -> list[ft.Control]:
        receipt = self._receipt
        if receipt is None:
            empty = self._text_value(
                t("settings.voice.result.empty"),
                size=SECTION_TEXT_SIZE,
                weight=ft.FontWeight.BOLD,
            )
            return [
                self._modal_box(
                    ft.Container(
                        content=empty,
                        alignment=ft.Alignment.CENTER,
                        padding=ft.Padding.symmetric(vertical=24),
                    )
                )
            ]
        lines = receipt_lines(receipt, t)
        summary = outcome_summary(receipt, t)
        blocks: list[ft.Control] = []
        if summary:
            blocks.append(
                self._modal_box(
                    self._text_value(summary, weight=ft.FontWeight.BOLD),
                )
            )
        if lines:
            blocks.append(
                self._modal_box(
                    ft.Column(
                        controls=[self._result_line_control(line) for line in lines],
                        spacing=12,
                        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                    )
                )
            )
        using_current = t("voice.feedback.using_current")
        if (
            self._preset_failed_with_controls(receipt)
            and using_current
            and using_current not in summary
        ):
            blocks.append(
                self._modal_box(self._text_value(using_current, weight=ft.FontWeight.BOLD))
            )
        blocks.append(
            self._modal_box(
                self._text_value(
                    t("settings.voice.result.isolation_note"),
                    size=_FOOTNOTE_SIZE,
                    color=COLOR_SECONDARY,
                )
            )
        )
        return blocks

    def _result_line_control(self, line: GoalLine) -> ft.Control:
        status_key, status_color = self._line_status(line.status)
        status_text = self._text_value(
            t(status_key),
            size=_FOOTNOTE_SIZE,
            weight=ft.FontWeight.BOLD,
            color=status_color,
        )
        controls: list[ft.Control] = [
            ft.Row(
                controls=[
                    ft.Container(
                        content=self._text_value(line.text, weight=ft.FontWeight.BOLD),
                        expand=True,
                    ),
                    status_text,
                ],
                spacing=12,
                vertical_alignment=ft.CrossAxisAlignment.START,
            )
        ]
        if line.status not in {"applied", "noop"} and line.reason:
            controls.append(
                self._text_value(
                    reason_text(line.reason, t),
                    size=_FOOTNOTE_SIZE,
                    color=COLOR_SECONDARY,
                )
            )
        return ft.Column(
            controls=controls,
            spacing=4,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )

    @staticmethod
    def _line_status(status: str) -> tuple[str, str]:
        if status == "applied":
            return "settings.voice.result.status.applied", COLOR_PRIMARY
        if status == "noop":
            return "settings.voice.result.status.noop", COLOR_SECONDARY
        if status in {"failed", "degraded"}:
            return "settings.voice.result.status.failed", COLOR_ERROR
        return "settings.voice.result.status.blocked", COLOR_ERROR

    @staticmethod
    def _preset_failed_with_controls(receipt: Mapping[str, object]) -> bool:
        goals = receipt.get("goals")
        if not isinstance(goals, (list, tuple)):
            return False
        preset_failed = False
        controls_ran = False
        for row in goals:
            if not isinstance(row, Mapping):
                continue
            if row.get("intent") == "apply_preset" and row.get("status") not in {"applied", "noop"}:
                preset_failed = True
            facts = row.get("controls")
            if isinstance(facts, Mapping):
                for fact in facts.values():
                    if isinstance(fact, Mapping) and fact.get("status") in {"applied", "noop"}:
                        controls_ran = True
        return preset_failed and controls_ran


__all__ = ["VoiceControlPanel"]
