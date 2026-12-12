import random
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable
from uuid import UUID

import flet as ft
from puri_scroll import PuriReadingText

from puripuly_heart.core.readings import ReadingAnnotation
from puripuly_heart.ui import motion
from puripuly_heart.ui.dashboard.contract import InputActivityEffect
from puripuly_heart.ui.flet_runtime import (
    control_page,
    run_control_method,
    update_control_if_mounted,
)
from puripuly_heart.ui.fonts import TypeFace, metrics_strut_typeface
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.reading_text import apply_readings
from puripuly_heart.ui.theme import (
    COLOR_DISPLAY_SOURCE,
    COLOR_NEUTRAL_DARK,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    text_style,
)

# CJK (Chinese, Japanese, Korean) characters start at this Unicode point.
_CJK_START = 0x3000

DISPLAY_SOURCE_COLOR = COLOR_DISPLAY_SOURCE
DISPLAY_MESSAGE_COLOR = COLOR_NEUTRAL_DARK
DISPLAY_SOURCE_WEIGHT = ft.FontWeight.W_500
DISPLAY_MESSAGE_WEIGHT = ft.FontWeight.BOLD

DISPLAY_CARD_PADDING = 32
DISPLAY_INPUT_TEXT_SIZE = 20
DISPLAY_ENTRANCE_DISTANCE = 5
DISPLAY_ENTRANCE = ft.Animation(195, ft.AnimationCurve.EASE_OUT_CUBIC)
DISPLAY_TURN_LIMIT = 1000

DISPLAY_TEXT_WIDTH = 526
DISPLAY_TEXT_HEIGHT = 210
DISPLAY_LINE_HEIGHT_RATIO = 1.4
DISPLAY_WEIGHTED_UNIT_WIDTH_RATIO = 0.55
DISPLAY_SIZE_CANDIDATES: tuple[int, ...] = (48, 44, 40, 36, 32, 28, 24, 20, 16)

DISPLAY_INPUT_HINT_KEY = "display.input_hint"
DISPLAY_INPUT_HINT_KEYS: tuple[str, ...] = (
    DISPLAY_INPUT_HINT_KEY,
    "display.input_hint_tip.cloud_stt",
    "display.input_hint_tip.tab_swap",
    "display.input_hint_tip.earmuffs",
    "display.input_hint_tip.puri_help",
)


def choose_input_hint_key(*, first_launch: bool, rng: random.Random | None = None) -> str:
    if first_launch:
        return DISPLAY_INPUT_HINT_KEY
    return (rng or random).choice(DISPLAY_INPUT_HINT_KEYS)


def _weighted_len(text: str) -> int:
    """Calculate weighted length for CJK-aware font sizing."""
    return sum(2 if ord(char) >= _CJK_START else 1 for char in text)


def _lines_for_size(size: int) -> int:
    return max(1, int(DISPLAY_TEXT_HEIGHT // (size * DISPLAY_LINE_HEIGHT_RATIO)))


def _capacity_for_size(size: int) -> int:
    units_per_line = DISPLAY_TEXT_WIDTH / (size * DISPLAY_WEIGHTED_UNIT_WIDTH_RATIO)
    return int(_lines_for_size(size) * units_per_line)


def _display_layout_for_length(length: int) -> tuple[int, int]:
    for size in DISPLAY_SIZE_CANDIDATES:
        if length <= _capacity_for_size(size):
            return size, _lines_for_size(size)
    smallest = DISPLAY_SIZE_CANDIDATES[-1]
    return smallest, _lines_for_size(smallest)


def _status_label(status: str) -> str:
    if status == "connecting":
        return t("display.connecting")
    if status == "connected":
        return t("display.connected")
    if status == "stopping":
        return t("display.stopping")
    if status == "failed":
        return t("display.failed")
    return t("display.disconnected")


def _apply_debug_prefix(text: str, debug_prefix: str | None) -> str:
    prefix = (debug_prefix or "").strip()
    if not prefix or not text:
        return text
    return f"{prefix} {text}"


def _content_face(font_family: str | None, letter_spacing: float | None) -> TypeFace:
    return TypeFace(font_family, letter_spacing)


def _display_tracking(letter_spacing: float | None) -> float:
    return 0 if letter_spacing is None else letter_spacing


@dataclass(slots=True)
class _TurnDisplay:
    utterance_id: UUID | None = None
    size_cap: int | None = None
    translation_presented: bool = False


class DisplayCard(ft.Container):
    """Single-state display card with input field.

    The card shows exactly one thing at a time. A turn moves through the source
    text and then the translation, replacing the same slot rather than stacking
    two lines. Colour distinguishes the two.
    """

    def __init__(
        self,
        on_submit: Callable[[str], None],
        on_input_focus_change: Callable[[bool], None] | None = None,
        on_input_activity: Callable[[bool], InputActivityEffect | None] | None = None,
        *,
        motion_scope: motion.MotionScope | None = None,
    ):
        self._on_submit = on_submit
        self._on_input_focus_change = on_input_focus_change
        self._on_input_activity = on_input_activity
        self._motion_scope = motion_scope if motion_scope is not None else motion.MotionScope()
        self._owns_motion_scope = motion_scope is None
        self._motion_mounted = False
        self._status = "disconnected"
        self._showing_status = True
        self._source_value = _status_label(self._status)
        self._translation_value: str | None = None
        self._caption_reading: ReadingAnnotation | None = None
        self._reading_eligible = False
        self._source_face = TypeFace(None, None)
        self._translation_face: TypeFace | None = None
        self._debug_prefix: str | None = None
        self._notice_value: str | None = None
        self._notice_identity: tuple[str, ...] | None = None
        self._notice_action: Callable[[], None] | None = None
        self._notice_yields_to_content = False
        self._legacy_turn = _TurnDisplay()
        self._turns: OrderedDict[UUID, _TurnDisplay] = OrderedDict()
        self._self_turn: _TurnDisplay | None = None
        self._display_turn = self._legacy_turn
        self._source_as_message = False
        self._showing_notice = False
        self.input_is_focused = False
        self._input_hint_key = DISPLAY_INPUT_HINT_KEY

        initial_size, initial_max_lines = _display_layout_for_length(
            _weighted_len(self._source_value)
        )
        self._display_text = PuriReadingText(
            self._source_value,
            size=initial_size,
            weight=DISPLAY_MESSAGE_WEIGHT,
            color=DISPLAY_MESSAGE_COLOR,
            selectable=True,
            no_wrap=False,
            max_lines=initial_max_lines,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._display_content = ft.Container(
            content=self._display_text,
            expand=True,
            padding=ft.Padding.only(bottom=DISPLAY_ENTRANCE_DISTANCE),
            opacity=1.0,
            animate_opacity=motion.INSTANT,
            animate=motion.INSTANT,
        )

        self._notice_action_button = ft.TextButton(
            content="",
            visible=False,
            height=36,
            on_click=lambda _event: self._run_notice_action(),
        )

        self._input_field = ft.TextField(
            hint_text=t(self._input_hint_key),
            border={
                state: ft.NoInputBorder()
                for state in (
                    ft.ControlState.DEFAULT,
                    ft.ControlState.FOCUSED,
                    ft.ControlState.ERROR,
                    ft.ControlState.DISABLED,
                )
            },
            text_size=DISPLAY_INPUT_TEXT_SIZE,
            strut_style=ft.StrutStyle(
                size=DISPLAY_INPUT_TEXT_SIZE,
                font_family=metrics_strut_typeface().font_family,
                force_strut_height=True,
            ),
            color=COLOR_NEUTRAL_DARK,
            hint_style=text_style(color=COLOR_SECONDARY, italic=True),
            expand=True,
            on_submit=self._handle_submit,
            on_change=self._handle_input_change,
            on_focus=self._handle_input_focus,
            on_blur=self._handle_input_blur,
        )

        display_region = ft.Container(
            content=ft.Row(
                [
                    self._display_content,
                    self._notice_action_button,
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.START,
            ),
            alignment=ft.Alignment.TOP_LEFT,
            padding=ft.Padding.only(left=8),
            expand=True,
            clip_behavior=ft.ClipBehavior.HARD_EDGE,
        )
        input_footer = ft.Column(
            [
                ft.Container(
                    content=ft.Divider(
                        height=1, color=ft.Colors.with_opacity(0.2, COLOR_SECONDARY)
                    ),
                    padding=ft.Padding.only(bottom=4),
                ),
                ft.Row(
                    [self._input_field],
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
            ],
            spacing=0,
            tight=True,
        )

        main_content = ft.Column(
            [display_region, input_footer],
            expand=True,
            alignment=ft.MainAxisAlignment.START,
            spacing=8,
        )

        content_container = ft.Container(
            content=main_content, expand=True, padding=DISPLAY_CARD_PADDING
        )

        super().__init__(
            content=content_container,
            bgcolor=COLOR_SURFACE,
            border_radius=16,
            expand=True,
            clip_behavior=ft.ClipBehavior.HARD_EDGE,
        )

    def did_mount(self) -> None:
        self._motion_mounted = True

    def will_unmount(self) -> None:
        self._motion_mounted = False
        self.input_is_focused = False
        if self._owns_motion_scope:
            self._motion_scope.reset(update=False)

    def _handle_submit(self, e):
        text = e.control.value.strip()
        if text:
            self._emit_input_activity(False)
            self._on_submit(text)
            e.control.value = ""
            e.control.update()
            run_control_method(e.control, "focus")

    def _handle_input_change(self, e) -> None:
        page = control_page(ft.context)
        effect = self._emit_input_activity(bool((e.control.value or "").strip()))
        if (
            effect is InputActivityEffect.NOTIFICATION_ONLY
            and page is not None
            and control_page(e) is page
        ):
            ft.context.reset_auto_update()
            ft.context.disable_auto_update()

    def _handle_input_focus(self, _e) -> None:
        self._set_input_focus(True)

    def _handle_input_blur(self, _e) -> None:
        self._set_input_focus(False)
        self._emit_input_activity(False)

    def _set_input_focus(self, focused: bool) -> None:
        self.input_is_focused = bool(focused)
        if self._on_input_focus_change is not None:
            self._on_input_focus_change(self.input_is_focused)

    def _emit_input_activity(self, has_text: bool) -> InputActivityEffect | None:
        if self._on_input_activity is not None:
            return self._on_input_activity(bool(has_text))
        return None

    def set_input_hint_key(self, key: str) -> None:
        self._input_hint_key = key
        self._input_field.hint_text = t(key)
        update_control_if_mounted(self._input_field)

    def focus_input(self) -> None:
        run_control_method(self._input_field, "focus")

    def _remember_turn(self, utterance_id: UUID) -> _TurnDisplay:
        turn = self._turns.get(utterance_id)
        if turn is not None:
            self._turns.move_to_end(utterance_id)
            return turn
        turn = _TurnDisplay(utterance_id=utterance_id)
        self._turns[utterance_id] = turn
        if len(self._turns) > DISPLAY_TURN_LIMIT:
            self._turns.popitem(last=False)
        return turn

    def set_display(
        self,
        text: str,
        is_error: bool = False,
        font_family: str | None = None,
        *,
        letter_spacing: float | None = None,
        debug_prefix: str | None = None,
        as_translation: bool = False,
        utterance_id: UUID | None = None,
        animate: bool = True,
        enter: bool = True,
    ):
        """Show source text and start a new turn, dropping any prior translation."""
        _ = is_error
        if utterance_id is None:
            new_turn = (
                self._showing_status
                or self._source_value != text
                or self._source_as_message != bool(as_translation)
                or self._translation_value is not None
            )
            if new_turn:
                if self._legacy_turn.utterance_id is None:
                    self._legacy_turn.translation_presented = False
                else:
                    self._legacy_turn = _TurnDisplay()
        else:
            new_turn = utterance_id not in self._turns
            self._legacy_turn = self._remember_turn(utterance_id)
        self._display_turn = self._legacy_turn
        self._showing_status = False
        self._source_value = text
        self._source_face = _content_face(font_family, letter_spacing)
        self._source_as_message = bool(as_translation)
        self._translation_value = None
        self._translation_face = None
        self._debug_prefix = debug_prefix
        self._display_turn.size_cap = _display_layout_for_length(
            _weighted_len(_apply_debug_prefix(text or "", debug_prefix))
        )[0]
        self._sync_display(enter=new_turn and enter, animate=animate)

    def set_display_translation(
        self,
        text: str | None,
        font_family: str | None = None,
        *,
        letter_spacing: float | None = None,
        debug_prefix: str | None = None,
        utterance_id: UUID | None = None,
    ) -> None:
        """Replace the visible slot with the translation."""
        if utterance_id is not None:
            self._legacy_turn = self._remember_turn(utterance_id)
        self._display_turn = self._legacy_turn
        self._showing_status = False
        self._source_as_message = False
        self._translation_value = text or None
        self._translation_face = (
            _content_face(font_family, letter_spacing) if self._translation_value else None
        )
        self._debug_prefix = debug_prefix
        self._sync_display()

    def set_turn(
        self,
        source_text: str,
        translation_text: str | None,
        *,
        source_face: TypeFace,
        translation_face: TypeFace,
        utterance_id: UUID,
        progressive: bool = False,
    ) -> None:
        if progressive:
            new_turn = utterance_id not in self._turns
            turn = self._remember_turn(utterance_id)
            if new_turn:
                turn.size_cap = _display_layout_for_length(_weighted_len(source_text))[0]
        else:
            turn = self._self_turn
            new_turn = turn is None or turn.utterance_id != utterance_id
            if turn is None or new_turn:
                turn = _TurnDisplay(
                    utterance_id=utterance_id,
                    size_cap=_display_layout_for_length(_weighted_len(source_text))[0],
                )
                self._self_turn = turn
        translation_text = translation_text or None
        visible_translation_face = translation_face if translation_text is not None else None
        if (
            not new_turn
            and self._display_turn is turn
            and not self._showing_status
            and not self._source_as_message
            and self._debug_prefix is None
            and self._source_value == source_text
            and self._source_face == source_face
            and self._translation_value == translation_text
            and self._translation_face == visible_translation_face
        ):
            if self._sync_reading() and self._motion_mounted:
                update_control_if_mounted(self._display_text)
            return
        self._display_turn = turn
        self._showing_status = False
        self._source_as_message = False
        self._source_value = source_text
        self._source_face = source_face
        self._translation_value = translation_text
        self._translation_face = visible_translation_face
        self._debug_prefix = None
        if progressive and not new_turn and translation_text is not None:
            turn.translation_presented = True
        self._sync_display(enter=new_turn)

    def set_status(
        self,
        status: str,
        font_family: str | None = None,
        *,
        letter_spacing: float | None = None,
        replace_content: bool = False,
    ) -> bool:
        """Update capture readiness without replacing existing content."""
        status_changed = not self._showing_status or status != self._status
        self._status = status
        if not self._showing_status and not replace_content:
            return False
        self._showing_status = True
        self._source_as_message = False
        self._source_value = _status_label(status)
        self._source_face = _content_face(font_family, letter_spacing)
        self._translation_value = None
        self._translation_face = None
        self._debug_prefix = None
        if self._legacy_turn.utterance_id is not None:
            self._legacy_turn = _TurnDisplay(
                translation_presented=self._legacy_turn.translation_presented
            )
        self._display_turn = self._legacy_turn
        self._display_turn.size_cap = None
        self._sync_display(enter=status_changed)
        return True

    def set_notice(
        self,
        text: str | None,
        tone: str | None = None,
        *,
        action_label: str | None = None,
        on_action: Callable[[], None] | None = None,
        yields_to_content: bool = False,
        identity: tuple[str, ...] | None = None,
        animate: bool = True,
    ) -> None:
        _ = tone
        text = text or None
        identity = (identity or (text,)) if text else None
        notice_changed = identity != self._notice_identity
        self._notice_identity = identity
        self._notice_value = text
        self._notice_yields_to_content = bool(yields_to_content) if self._notice_value else False
        self._notice_action = on_action if self._notice_value and action_label else None
        label = action_label or ""
        action_visible = self._notice_action is not None
        action_changed = (
            self._notice_action_button.content != label
            or self._notice_action_button.visible != action_visible
        )
        self._notice_action_button.content = label
        self._notice_action_button.visible = action_visible
        self._sync_display(notice_changed=notice_changed, animate=animate)
        if action_changed and self._motion_mounted:
            update_control_if_mounted(self._notice_action_button)

    def _run_notice_action(self) -> None:
        action = self._notice_action
        if action is not None:
            action()

    def clear_input(self):
        """Clear the input field."""
        self._input_field.value = ""
        update_control_if_mounted(self._input_field)

    def set_input_font(
        self,
        font_family: str | None,
        *,
        letter_spacing: float | None = None,
    ) -> None:
        # Force strict system fallback if None (to break theme inheritance)
        final_font = font_family if font_family else ""
        self._input_field.text_style = text_style(
            _content_face(final_font, _display_tracking(letter_spacing)),
        )
        # Hint style is now managed separately by apply_locale (using UI font)
        update_control_if_mounted(self._input_field)

    def apply_locale(
        self,
        *,
        display_font_family: str | None = None,
        input_font_family: str | None = None,
        display_letter_spacing: float | None = None,
        input_letter_spacing: float | None = None,
    ) -> None:
        self._input_field.hint_text = t(self._input_hint_key)
        # Explicitly set hint font to UI font (Display font)
        self._input_field.hint_style = text_style(
            _content_face(display_font_family or "", _display_tracking(display_letter_spacing)),
            color=COLOR_SECONDARY,
            italic=True,
        )

        if input_font_family is not None:
            self.set_input_font(input_font_family, letter_spacing=input_letter_spacing)
        else:
            update_control_if_mounted(self._input_field)
        if self._showing_status:
            self._source_value = _status_label(self._status)
            self._source_face = _content_face(display_font_family, display_letter_spacing)
            self._translation_value = None
            self._translation_face = None
            self._sync_display(animate=False)

    def set_caption_reading(
        self, annotation: ReadingAnnotation | None, *, eligible: bool, repaint: bool = True
    ) -> None:
        self._caption_reading = annotation
        self._reading_eligible = eligible
        if repaint and self._sync_reading() and self._motion_mounted:
            update_control_if_mounted(self._display_text)

    def _sync_reading(self) -> bool:
        annotation = None if self._showing_notice or self._showing_status else self._caption_reading
        text = self._display_text.value or ""
        return apply_readings(
            self._display_text,
            annotation,
            eligible=not self._showing_notice
            and not self._showing_status
            and self._reading_eligible,
            reading_size=max(14, (self._display_text.size or 20) * 22 / 41),
            offset=len(text) - len(annotation.text) if annotation else 0,
        )

    def _sync_display(
        self, *, enter: bool = False, notice_changed: bool = False, animate: bool = True
    ) -> None:
        notice_blocks = self._notice_value is not None and (
            not self._notice_yields_to_content or self._showing_status
        )
        if notice_blocks:
            visible_text = self._notice_value or ""
            face = self._source_face
            showing_translation = False
            showing_source = False
        elif self._translation_value:
            visible_text = _apply_debug_prefix(self._translation_value, self._debug_prefix)
            face = self._translation_face or TypeFace(None, None)
            showing_translation = True
            showing_source = False
        else:
            visible_text = _apply_debug_prefix(self._source_value or "", self._debug_prefix)
            face = self._source_face
            showing_translation = False
            showing_source = not self._showing_status

        same_notice = notice_blocks and self._showing_notice and not notice_changed
        enter = (
            notice_blocks != self._showing_notice
            or (notice_changed if notice_blocks else enter)
            or (showing_translation and not self._display_turn.translation_presented)
        )
        self._showing_notice = notice_blocks
        if showing_translation:
            self._display_turn.translation_presented = True
        new_size, new_max_lines = _display_layout_for_length(_weighted_len(visible_text))
        size_cap = self._display_turn.size_cap
        if showing_translation and size_cap is not None:
            new_size = min(size_cap, new_size)
            new_max_lines = _lines_for_size(new_size)

        show_as_message = showing_translation or not showing_source or self._source_as_message
        color = DISPLAY_MESSAGE_COLOR if show_as_message else DISPLAY_SOURCE_COLOR
        weight = DISPLAY_MESSAGE_WEIGHT if show_as_message else DISPLAY_SOURCE_WEIGHT
        tracking = _display_tracking(face.letter_spacing)
        same_text = self._display_text.value == visible_text
        self._display_text.value = visible_text
        same_size = self._display_text.size == new_size
        self._display_text.size = new_size
        reading_changed = self._sync_reading()
        if (
            not (enter and animate)
            and (animate or not motion.is_animating(self._display_content))
            and same_text
            and same_size
            and not reading_changed
            and self._display_text.color == color
            and self._display_text.weight == weight
            and self._display_text.font_family == face.font_family
            and getattr(self._display_text.style, "letter_spacing", None) == tracking
        ):
            return

        self._display_text.max_lines = new_max_lines
        self._display_text.color = color
        self._display_text.weight = weight
        self._display_text.font_family = face.font_family
        self._display_text.style = ft.TextStyle(letter_spacing=tracking)

        if not self._motion_mounted:
            return
        if animate and enter:
            motion.shift_in(
                self._display_content,
                dy=DISPLAY_ENTRANCE_DISTANCE,
                animation=DISPLAY_ENTRANCE,
                scope=self._motion_scope,
            )
            if motion.is_animating(self._display_content):
                return
        elif not (animate and same_notice) and motion.is_animating(self._display_content):
            motion.cancel(self._display_content, update=False)
            update_control_if_mounted(self._display_content)
            return
        update_control_if_mounted(self._display_text)
