from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import flet as ft

from puripuly_heart.app.ports.settings_view import (
    GeneralSettingsSnapshot,
    VoiceInputSettingsIntent,
)
from puripuly_heart.app.services.voice_feedback import voice_result
from puripuly_heart.ui import motion
from puripuly_heart.ui.components.power_button import PowerButton
from puripuly_heart.ui.components.settings.card_kit import SettingsCardKit
from puripuly_heart.ui.components.settings.highlighter import fit_text, font_for_text
from puripuly_heart.ui.components.settings.voice_control_cuts import (
    BUTTON_SIZE,
    CUT_RADIUS,
    PICTURE_TOP,
    PICTURE_WIDTH,
    RESULT_WIDTH,
    TITLE_LEFT,
    TITLE_SIZE,
    Cut,
    Picture,
    ResultView,
    RoundButton,
)
from puripuly_heart.ui.components.settings.voice_control_intro import (
    Box,
    Landing,
    VoiceControlIntro,
)
from puripuly_heart.ui.components.settings.voice_control_notice import (
    VoiceControlNotice,
    examples,
    quoted,
)
from puripuly_heart.ui.components.settings.voice_gesture import (
    ON_SURFACE,
    HoldLoop,
    Pad,
    Person,
    Rings,
    VoiceBars,
    hand_badge,
    haptics_badge,
    sound_badge,
)
from puripuly_heart.ui.components.window_cover import WindowCover
from puripuly_heart.ui.flet_runtime import is_hover_active, update_control_if_mounted
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.theme import (
    COLOR_ACTIVE_CONTROL,
    COLOR_ON_ACCENT,
    COLOR_ON_BACKGROUND,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SURFACE,
)

_HEIGHT = 689
_TILE_WIDTH = 240
_GAP = 16
_CUTS_WIDTH = 848
_WIDE_SHARE = 1.6
_WINDOW_LEFT = 16
_WINDOW_TOP = 64

_PERSON_SCALE = 0.46
_PERSON_Y = 200
_PERSON_LEAN = 8
_PAD_SCALE = 1.25
_PAD_CENTER = (PICTURE_WIDTH / 2, 200)
_RING_RADIUS = 130
_BUTTON_EDGE = 16
_BUTTON_GAP = 8
_BUTTON_LABEL = 24
_BUTTON_LABEL_WIDTH = 96

_EXAMPLE_SIZE = 44
_EXAMPLE_WIDTH = 228
_EXAMPLE_LINES = 4
_EXAMPLE_TURN_S = 4.0
_FOOT_SIZE = 26
_SPEAK_EDGE = 110
_BAR_SHAPE = (22 / 3,) * 7
_BAR_LEVELS = (1.0, 0.5, 0.16, 0.6)
_ASLEEP_SIZE = 72

_FADE_ASLEEP = ft.Animation(300, ft.AnimationCurve.EASE_OUT)

_LIVE_S = 3.0
_LISTENING_S = 20.0
_VOLUMES = (0, 30, 70, 100)
_LEFT = hand_badge(False)
_RIGHT = hand_badge(True)
_SOUNDS = tuple(sound_badge(level) for level in range(len(_VOLUMES)))

type Phase = Literal["idle", "listening", "live", "kept"]


def sound_level(volume: int, muted: bool) -> int:
    if muted or volume <= 0:
        return 0
    return 1 if volume <= 40 else 2 if volume <= 80 else 3


class _Cuts(ft.Stack):
    def __init__(
        self,
        controls: list[ft.Control],
        *,
        on_mount: Callable[[], None],
        on_unmount: Callable[[], None],
    ) -> None:
        self._on_mount = on_mount
        self._on_unmount = on_unmount
        super().__init__(
            controls, width=_CUTS_WIDTH, height=_HEIGHT, clip_behavior=ft.ClipBehavior.NONE
        )

    def did_mount(self) -> None:
        self._on_mount()

    def will_unmount(self) -> None:
        self._on_unmount()


class VoiceControlPanel:
    def __init__(
        self,
        kit: SettingsCardKit,
        *,
        on_preferences_change: Callable[[VoiceInputSettingsIntent], None],
    ) -> None:
        self._kit = kit
        self._on_preferences_change = on_preferences_change
        self._scope = motion.MotionScope()
        self._has_general = False
        self._enabled = False
        self._previewing = False
        self._hand = "left"
        self._volume = 70
        self._muted = False
        self._haptics = False
        self._guide_seen = False
        self._microphone_ready = True
        self._shown = False
        self._shown_hand = "left"
        self._phase: Phase = "idle"
        self._turn: tuple[str, int, int] | None = None
        self._outcome: tuple[dict, dict | None, str | None] | None = None
        self._result: ResultView | None = None
        self._example = 0
        self._cover: WindowCover | None = None
        self._intro: VoiceControlIntro | None = None

        self._tile = PowerButton("VOICE", ft.Icons.GRAPHIC_EQ_ROUNDED, self._on_tile)

        self._person = Person(_PERSON_SCALE, ON_SURFACE, x=self._person_x, y=_PERSON_Y)
        self._head_picture = Picture(
            self._person, on_click=lambda: self._choose_hand(self._other_hand())
        )
        self._left = RoundButton(lambda: self._choose_hand("left"))
        self._right = RoundButton(lambda: self._choose_hand("right"))
        self._head = Cut(self._head_picture, self._left, self._right)

        center_x, center_y = _PAD_CENTER
        self._rings = Rings(1.0, COLOR_PRIMARY, x=center_x, y=center_y, radius=_RING_RADIUS)
        self._pad = Pad(_PAD_SCALE, ON_SURFACE, x=center_x, y=center_y)
        self._loop = HoldLoop(self._pad, self._rings, self._scope)
        self._hold_picture = Picture(self._rings, self._pad)
        self._sound = RoundButton(self._on_sound)
        self._buzz = RoundButton(self._on_haptics)
        self._hold = Cut(self._hold_picture, self._sound, self._buzz)

        self._bars = VoiceBars(
            unit=15, gap=16 / 15, color=COLOR_ON_ACCENT, shape=_BAR_SHAPE, levels=_BAR_LEVELS
        )
        self._phrase = ft.Text(weight=ft.FontWeight.BOLD, style=ft.TextStyle(height=1.3))
        self._phrase_box = self._link(self._phrase)
        self._phrase_box.width = _EXAMPLE_WIDTH
        self._speech = ft.Container(
            left=TITLE_LEFT,
            top=_SPEAK_EDGE,
            bottom=_SPEAK_EDGE,
            width=RESULT_WIDTH,
            alignment=ft.Alignment.CENTER_LEFT,
        )
        self._foot = ft.Text(weight=ft.FontWeight.BOLD, style=ft.TextStyle(height=1.25))
        self._foot_box = self._link(self._foot)
        self._foot_box.left = TITLE_LEFT
        self._foot_box.right = _BUTTON_EDGE
        self._foot_box.bottom = 20
        self._speak = Cut(self._speech, self._foot_box)

        self._asleep = ft.Container(
            ft.Text("Zzz...", size=_ASLEEP_SIZE, weight=ft.FontWeight.BOLD, color=COLOR_SECONDARY),
            left=0,
            top=0,
            right=0,
            bottom=0,
            alignment=ft.Alignment.CENTER,
            ignore_interactions=True,
            animate_opacity=_FADE_ASLEEP,
        )
        self._cuts = (self._head, self._hold, self._speak)
        self._board = _Cuts(
            [*self._cuts, self._asleep], on_mount=self._mounted, on_unmount=self._unmounted
        )
        self.rows: tuple[ft.Control, ...] = (
            ft.Row(
                [ft.Container(self._tile, width=_TILE_WIDTH, height=_HEIGHT), self._board],
                spacing=_GAP,
            ),
        )
        self._write_labels()
        self._render(animate=False)

    @property
    def _on(self) -> bool:
        return self._previewing or (self._has_general and self._enabled)

    @property
    def _wide(self) -> bool:
        return self._phase != "idle"

    @property
    def _person_x(self) -> float:
        return PICTURE_WIDTH / 2 + (_PERSON_LEAN if self._hand == "left" else -_PERSON_LEAN)

    def _link(self, text: ft.Text) -> ft.Container:
        def hover(event: ft.ControlEvent) -> None:
            text.color = COLOR_PRIMARY if is_hover_active(event) else text.data
            update_control_if_mounted(text)

        return ft.Container(
            text,
            on_click=lambda _e: self._replay(),
            on_hover=hover,
            offset=ft.Offset(0, 0),
            opacity=1.0,
        )

    def sync(self, general: GeneralSettingsSnapshot | None) -> None:
        was_on = self._on
        self._has_general = general is not None
        if general is not None:
            self._enabled = bool(general.voice_input_enabled)
            self._hand = "right" if general.voice_input_hand == "right" else "left"
            self._volume = max(0, min(100, int(general.voice_input_sound_volume)))
            self._muted = bool(general.voice_input_sound_muted)
            self._haptics = bool(general.voice_input_haptics)
            self._guide_seen = bool(general.voice_input_guide_seen)
        if was_on and not self._on:
            self._forget_result()
        self._render(animate=self._shown)

    def set_availability(self, status: dict | None) -> None:
        ready = (
            status is None
            or not status.get("enabled")
            or not status.get("available")
            or bool(status.get("capture_available"))
        )
        if ready != self._microphone_ready:
            self._microphone_ready = ready
            self._render(animate=self._shown)

    def on_visible(self) -> None:
        self._shown = True
        self._resume()

    def on_hidden(self) -> None:
        self._shown = False
        self._previewing = False
        self._close_cover()
        self._rest()
        self._render(animate=False)

    def apply_locale(self) -> None:
        self._close_cover()
        self._write_labels()
        self._result = None
        self._render(animate=False)

    def preview(self, on: bool) -> None:
        self._previewing = on
        if not on:
            self._forget_result()
        self._render(animate=self._shown)

    def preview_intro(self) -> None:
        self.preview(True)
        self._replay()

    def observe(self, event: dict, *, receipt: dict | None, heard: str | None) -> None:
        turn = self._turn_of(event)
        if turn is None or not self._on:
            return
        self._turn = turn
        kind = event.get("kind")
        if kind == "capture_ready":
            self._listen()
        elif kind == "capture_ended":
            self._bars.rest(self._scope)
        elif (
            kind in {"cancelled", "failed"}
            or (kind == "decision" and event.get("status") != "accepted")
            or (kind == "execution" and event.get("terminal"))
        ):
            self._finish(event, receipt, heard)

    def _turn_of(self, event: dict) -> tuple[str, int, int] | None:
        session = event.get("session")
        if not isinstance(session, str):
            return None
        turn = (session, int(event.get("epoch") or 0), int(event.get("turn") or 0))
        newest = self._turn
        if newest is not None and newest[0] == session and turn[1:] < newest[1:]:
            return None
        return turn

    def _listen(self) -> None:
        self._phase = "listening"
        self._scope.cancel("live")
        self._render(animate=self._shown)
        self._scope.later(self._board, _LISTENING_S, self._stop_listening, key="listening")

    def _stop_listening(self) -> None:
        self._scope.cancel("listening")
        if self._phase == "listening":
            self._phase = "kept" if self._outcome is not None else "idle"
            self._render(animate=self._shown)

    def _finish(self, event: dict, receipt: dict | None, heard: str | None) -> None:
        if voice_result(event, receipt, t) is None:
            self._stop_listening()
            return
        self._scope.cancel("listening")
        self._outcome = (event, receipt, heard)
        self._result = None
        self._phase = "live"
        if not self._shown or not self._scope.later(self._board, _LIVE_S, self._settle, key="live"):
            self._phase = "kept"
        self._render(animate=self._shown)

    def _settle(self) -> None:
        if self._phase == "live":
            self._phase = "kept"
            self._render(animate=self._shown)

    def _forget_result(self) -> None:
        self._scope.cancel("live")
        self._scope.cancel("listening")
        self._phase = "idle"
        self._outcome = None
        self._result = None

    def _mounted(self) -> None:
        if self._shown:
            self._resume()

    def _unmounted(self) -> None:
        self._close_cover()
        self._rest()

    def _resume(self) -> None:
        self._render(animate=False)
        if self._on:
            self._play()

    def _play(self) -> None:
        self._loop.start()
        self._scope.later(self._board, _EXAMPLE_TURN_S, self._next_example, key="example")

    def _rest(self) -> None:
        self._scope.reset(update=False)
        self._loop.rest()
        self._person.stand(self._hand == "right", x=self._person_x)
        if self._phase in {"live", "listening"}:
            self._phase = "kept" if self._outcome is not None else "idle"

    def _next_example(self) -> None:
        self._example = (self._example + 1) % len(examples())
        self._write_example()
        if self._phase == "idle" and self._microphone_ready and self._cover is None:
            motion.slide_in(self._phrase_box, dy=0.12, scope=self._scope)
        elif self._phase == "kept" and self._microphone_ready:
            motion.slide_in(self._foot_box, dy=0.3, scope=self._scope)
        update_control_if_mounted(self._speak)
        self._scope.later(self._board, _EXAMPLE_TURN_S, self._next_example, key="example")

    def _write_labels(self) -> None:
        steps = (
            "settings.voice.step.head",
            "settings.voice.step.hold",
            "settings.voice.step.speak",
        )
        names = [t(key) for key in steps]
        width = self._widths(wide=True)[0] - TITLE_LEFT - _BUTTON_EDGE
        fitted = [fit_text(name, width, TITLE_SIZE) for name in names]
        size = min(size for _text, size in fitted)
        for cut, (text, _size) in zip(self._cuts, fitted, strict=True):
            cut.name(text, size)
        labels = {
            self._left: t("settings.voice.hand.left"),
            self._right: t("settings.voice.hand.right"),
            self._sound: t("settings.voice.sound"),
            self._buzz: t("settings.voice.haptics"),
        }
        size = min(
            fit_text(label, _BUTTON_LABEL_WIDTH, _BUTTON_LABEL)[1] for label in labels.values()
        )
        for button, label in labels.items():
            button.name(label, size)

    def _write_example(self) -> None:
        if self._microphone_ready:
            phrases = [quoted(said) for said, _done in examples()]
            text = phrases[self._example]
        else:
            text = t("settings.voice.availability.microphone")
            phrases = [text]
        size = min(
            fit_text(phrase, _EXAMPLE_WIDTH, _EXAMPLE_SIZE, lines=_EXAMPLE_LINES)[1]
            for phrase in phrases
        )
        self._phrase.value = fit_text(text, _EXAMPLE_WIDTH, size, lines=_EXAMPLE_LINES)[0]
        self._phrase.size = size
        self._foot.value, self._foot.size = fit_text(text, RESULT_WIDTH, _FOOT_SIZE)
        self._phrase.data = COLOR_ON_BACKGROUND if self._microphone_ready else COLOR_SECONDARY
        self._foot.data = COLOR_SECONDARY
        for label, box in ((self._phrase, self._phrase_box), (self._foot, self._foot_box)):
            label.font_family = font_for_text(text)
            label.color = label.data
            box.ignore_interactions = not self._microphone_ready
        if self._phase != "kept":
            self._foot_box.ignore_interactions = True

    @staticmethod
    def _widths(*, wide: bool) -> tuple[float, float, float]:
        share = (_CUTS_WIDTH - 2 * _GAP) / (2 + (_WIDE_SHARE if wide else 1))
        return share, share, share * (_WIDE_SHARE if wide else 1)

    def _render(self, *, animate: bool) -> None:
        on, live = self._on, self._phase in {"listening", "live"}
        self._tile.disabled = not self._has_general
        self._tile.set_state(on)
        self._place(on, animate=animate)
        for cut in self._cuts:
            cut.body.opacity = 1.0 if on else 0.0
            cut.body.ignore_interactions = not on
        self._asleep.opacity = 0.0 if on else 1.0
        self._speak.bgcolor = COLOR_PRIMARY if on and live else COLOR_SURFACE
        self._speak.title.color = COLOR_ON_ACCENT if live else COLOR_ON_BACKGROUND
        motion.cancel(self._foot_box, update=False)
        self._foot_box.opacity = 1.0 if self._phase == "kept" else 0.0
        self._write_example()
        self._speak_now(animate=animate)
        self._show_hand(animate=animate)
        level = sound_level(self._volume, self._muted)
        self._rings.level = level
        self._loop.haptics = self._haptics
        self._left.show(self._hand == "left", _LEFT)
        self._right.show(self._hand == "right", _RIGHT)
        self._sound.show(level > 0, _SOUNDS[level])
        self._buzz.show(self._haptics, haptics_badge)
        update_control_if_mounted(self._board)
        if on and self._shown and not self._scope.pending("example"):
            self._play()
        elif not on and self._scope.pending("example"):
            self._rest()

    def _place(self, on: bool, *, animate: bool) -> None:
        if on:
            widths, gap = self._widths(wide=self._wide), _GAP
            corners = (ft.BorderRadius.all(CUT_RADIUS),) * 3
        else:
            widths, gap = (_CUTS_WIDTH / 3,) * 3, 0
            corners = (
                ft.BorderRadius.only(top_left=CUT_RADIUS, bottom_left=CUT_RADIUS),
                ft.BorderRadius.all(0),
                ft.BorderRadius.only(top_right=CUT_RADIUS, bottom_right=CUT_RADIUS),
            )
        left = 0.0
        for cut, width, corner in zip(self._cuts, widths, corners, strict=True):
            cut.place(left, width, _CUTS_WIDTH, animate=animate)
            cut.border_radius = corner
            left += width + gap
        width = widths[0]
        size = min(BUTTON_SIZE, (width - 2 * _BUTTON_EDGE - _BUTTON_GAP) / 2)
        reach = (size + _BUTTON_GAP) / 2 + (width - 2 * _BUTTON_EDGE - 2 * size - _BUTTON_GAP) / 6
        for picture in (self._head_picture, self._hold_picture):
            picture.center_in(width, animate=animate)
        for first, second in ((self._left, self._right), (self._sound, self._buzz)):
            first.place(width / 2 - reach, size, animate=animate)
            second.place(width / 2 + reach, size, animate=animate)

    def _speak_now(self, *, animate: bool) -> None:
        if self._phase == "listening":
            if self._speech.content is not self._bars:
                self._speech.content = self._bars
                update_control_if_mounted(self._board)
                self._bars.start(self._scope)
            return
        self._scope.cancel(self._bars)
        if self._phase == "idle":
            self._speech.content = self._phrase_box
            return
        fresh = self._result is None
        if fresh:
            event, receipt, heard = self._outcome
            self._result = ResultView(voice_result(event, receipt, t), heard)
        self._speech.content = self._result
        self._result.paint(live=self._phase == "live")
        if fresh:
            update_control_if_mounted(self._board)
            self._result.draw(self._scope if animate else None)

    def _show_hand(self, *, animate: bool) -> None:
        if self._hand == self._shown_hand:
            return
        self._shown_hand = self._hand
        right = self._hand == "right"
        self._pad.face(right)
        if animate:
            self._person.change_hand(right, self._scope, x=self._person_x)
            motion.pop(self._pad, scope=self._scope)
        else:
            self._person.stand(right, x=self._person_x)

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

    def _change(self) -> None:
        self._render(animate=True)
        self._emit()

    def _on_tile(self) -> None:
        if not self._has_general:
            return
        if self._previewing and not self._enabled:
            self.preview(False)
            return
        self._previewing = False
        if self._enabled:
            self._enabled = False
            self._forget_result()
        elif self._guide_seen:
            self._enabled = True
        else:
            self.open_notice()
            return
        self._change()

    def _other_hand(self) -> str:
        return "right" if self._hand == "left" else "left"

    def _choose_hand(self, hand: str) -> None:
        if hand != self._hand:
            self._hand = hand
            self._change()

    def _on_sound(self) -> None:
        level = (sound_level(self._volume, self._muted) + 1) % len(_VOLUMES)
        self._muted = level == 0
        if level:
            self._volume = _VOLUMES[level]
        self._change()

    def _on_haptics(self) -> None:
        self._haptics = not self._haptics
        self._change()
        if self._haptics:
            motion.shake(self._pad, amplitude=0.05, scope=self._scope)

    def open_notice(self) -> None:
        page = self._kit.page()
        if page is None or self._cover is not None:
            return
        notice = VoiceControlNotice(
            page, on_accept=lambda: self._accept(notice), on_closed=self._covered_no_more
        )
        self._cover = notice.cover
        notice.open()

    def _accept(self, notice: VoiceControlNotice) -> None:
        self._enabled = True
        self._guide_seen = True
        self._example = 0
        self._render(animate=False)
        self._emit()
        cell = notice.start_cell
        self._introduce(
            notice.cover,
            Box(cell.left, cell.top, cell.width, cell.height, 24),
            on_covered=notice.remove_grid,
        )

    def _replay(self) -> None:
        page = self._kit.page()
        if page is None or self._cover is not None:
            return
        self._cover = WindowCover(page, on_closed=self._covered_no_more)
        self._cover.open()
        self._introduce(self._cover, self._cut_boxes()[-1], on_covered=lambda: None)

    def _introduce(
        self, cover: WindowCover, origin: Box, *, on_covered: Callable[[], None]
    ) -> None:
        self._intro = VoiceControlIntro(
            cover,
            origin=origin,
            right_hand=self._hand == "right",
            phrase=examples()[self._example],
            landing=self._landing,
            on_covered=on_covered,
        )
        self._intro.play()

    def _cut_boxes(self) -> list[Box]:
        left = _WINDOW_LEFT + _TILE_WIDTH + _GAP
        return [
            Box(left + cut.span[0], _WINDOW_TOP, cut.span[1], _HEIGHT, CUT_RADIUS, cut.bgcolor)
            for cut in self._cuts
        ]

    def _landing(self) -> Landing:
        cuts = self._cut_boxes()
        tile = Box(
            _WINDOW_LEFT, _WINDOW_TOP, _TILE_WIDTH, _HEIGHT, CUT_RADIUS, COLOR_ACTIVE_CONTROL
        )
        return Landing(
            (tile, *cuts),
            cuts[0].left + (cuts[0].width - PICTURE_WIDTH) / 2 + self._person_x,
            _WINDOW_TOP + PICTURE_TOP + _PERSON_Y,
            _PERSON_SCALE,
        )

    def _covered_no_more(self) -> None:
        self._cover = None
        self._intro = None

    def _close_cover(self) -> None:
        cover = self._cover
        if cover is not None:
            cover.close()
            self._covered_no_more()


__all__ = ["VoiceControlPanel", "sound_level"]
