from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import flet as ft
import pytest

from puripuly_heart.app.ports.client_messages import Message
from puripuly_heart.app.ports.ui_models import OptionItem
from puripuly_heart.app.services.preset_presentation import (
    PresetEditorValues,
    PresetLanguages,
    PresetPresentation,
    PresetSlotPresentation,
)
from puripuly_heart.ui import motion
from puripuly_heart.ui.components.preset_deck import (
    BOTTOM_FAR_REVEAL_OPACITY,
    BOTTOM_FAR_REVEAL_PEEK,
    BOTTOM_NEAR_REVEAL_OPACITY,
    BOTTOM_NEAR_REVEAL_PEEK,
    DECK_PEEK_BAND,
    DECK_WIDTH,
    DRAG_DEADZONE_PX,
    DRAG_LIMIT_X_PX,
    DeckSlot,
    PresetDeck,
)
from puripuly_heart.ui.components.preset_editor_modal import PresetEditorModal
from puripuly_heart.ui.components.settings.presets_panel import PresetsPanel
from puripuly_heart.ui.i18n import language_name
from puripuly_heart.ui.presets import effective_peer_target
from puripuly_heart.ui.theme import COLOR_ACTIVE_CONTROL, COLOR_ERROR, COLOR_SURFACE
from puripuly_heart.ui.views.dashboard import DashboardView


def test_refused_apply_returns_front_card_to_active_slot() -> None:
    selected: list[int] = []
    refused: list[str] = []
    deck = PresetDeck(
        language_card=ft.Container(),
        on_select=lambda slot, *_: selected.append(slot),
        on_create=lambda _slot: None,
        on_refuse=refused.append,
        motion_scope=motion.MotionScope(),
    )
    deck.set_slots(
        {
            1: DeckSlot(1, "running", "EN → JA", "1 · Room"),
            2: DeckSlot(2, "running", "EN → KO", "2 · Work"),
        },
        1,
    )
    deck.switched(2)
    assert deck._position == 2 and selected == []
    deck.refuse("Preset could not be applied")
    assert deck._position == 1
    assert refused == ["Preset could not be applied"]
    assert not hasattr(deck, "_whisper")
    assert not hasattr(deck, "_sides")


def test_deck_grip_and_bottom_stack_reveal_on_hover_without_scaling_front() -> None:
    deck = PresetDeck(
        language_card=ft.Container(),
        on_select=lambda *_: None,
        on_create=lambda _slot: None,
        motion_scope=motion.MotionScope(),
    )
    assert deck._grip.opacity == 0.0
    assert deck._front.scale == ft.Scale(1.0)
    assert deck._gesture.mouse_cursor == ft.MouseCursor.GRAB
    assert deck._bottom_near.opacity == 0.0
    assert deck._bottom_far.opacity == 0.0
    assert isinstance(deck._empty_card.content, ft.Container)
    assert isinstance(deck._empty_card.content.content, ft.Icon)
    assert deck._empty_card.content.content.icon == ft.Icons.ADD_ROUNDED

    deck._stage_hover(SimpleNamespace(data="true"))
    assert deck._grip.opacity == 1.0
    assert deck._front.scale == ft.Scale(1.0)
    assert deck._front.bottom == DECK_PEEK_BAND
    assert deck._front.bottom - deck._bottom_near.bottom == BOTTOM_NEAR_REVEAL_PEEK
    assert deck._front.bottom - deck._bottom_far.bottom == BOTTOM_FAR_REVEAL_PEEK
    assert deck._bottom_far.bottom >= 0
    assert deck._bottom_near.opacity == BOTTOM_NEAR_REVEAL_OPACITY
    assert deck._bottom_far.opacity == BOTTOM_FAR_REVEAL_OPACITY

    deck._stage_hover(SimpleNamespace(data="false"))
    assert deck._grip.opacity == 0.0
    assert deck._front.scale == ft.Scale(1.0)
    assert deck._bottom_near.opacity == 0.0
    assert deck._bottom_far.opacity == 0.0


def test_deck_supports_axis_locked_horizontal_and_vertical_drag() -> None:
    selected: list[tuple[int, int, str]] = []
    deck = PresetDeck(
        language_card=ft.Container(),
        on_select=lambda slot, direction, axis: selected.append((slot, direction, axis)),
        on_create=lambda _slot: None,
        motion_scope=motion.MotionScope(),
    )
    deck.set_slots(
        {
            1: DeckSlot(1, "running", "KO → EN", "1 · English"),
            2: DeckSlot(2, "saved", "KO → JA", "2 · Japanese"),
            3: DeckSlot(3, "saved", "KO → ZH", "3 · Chinese"),
        },
        1,
    )

    def _pt(
        x: float,
        y: float,
        *,
        lx: float | None = None,
        ly: float | None = None,
        vx: float = 0.0,
        vy: float = 0.0,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            global_position=SimpleNamespace(x=x, y=y),
            local_position=SimpleNamespace(x=x if lx is None else lx, y=y if ly is None else ly),
            velocity=SimpleNamespace(x=vx, y=vy),
        )

    deck._drag_begin(_pt(100, 100))
    deck._drag_update(_pt(30, 112, lx=70, ly=112))
    assert deck._drag_axis == "x"
    assert deck._front.offset.x < 0
    assert deck._front.offset.y == 0
    deck._drag_end(_pt(30, 112))
    assert selected == [(2, 1, "x")]
    assert deck.position == 2
    assert deck._front.offset == ft.Offset(0, 0)

    deck._drag_begin(_pt(100, 100))
    deck._drag_update(_pt(108, 45, lx=108, ly=78))
    assert deck._drag_axis == "y"
    assert deck._front.offset.x == 0
    assert deck._front.offset.y < 0
    deck._drag_end(_pt(108, 45))
    assert selected == [(2, 1, "x"), (3, 1, "y")]
    assert deck.position == 3

    deck._drag_begin(_pt(100, 100))
    deck._drag_update(_pt(104, 155, lx=104, ly=120))
    assert deck._drag_axis == "y"
    assert deck._front.offset.x == 0
    assert deck._front.offset.y > 0
    deck._drag_end(_pt(104, 155))
    assert selected == [(2, 1, "x"), (3, 1, "y"), (2, -1, "y")]
    assert deck.position == 2

    deck._drag_begin(_pt(100, 100))
    deck._drag_update(_pt(100, 72))
    deck._drag_end(_pt(100, 72, vy=-500.0))
    assert selected == [(2, 1, "x"), (3, 1, "y"), (2, -1, "y"), (3, 1, "y")]
    assert deck.position == 3


def test_deck_vertical_drag_to_empty_slot_stays_visible_when_released_outside() -> None:
    deck = PresetDeck(
        language_card=ft.Container(),
        on_select=lambda *_: None,
        on_create=lambda _slot: None,
        motion_scope=motion.MotionScope(),
    )
    deck.set_slots(
        {
            1: DeckSlot(1, "running", "KO → EN", "1 · English"),
            2: DeckSlot(2, "empty", "+", "Preset 2"),
            3: DeckSlot(3, "empty", "+", "Preset 3"),
        },
        1,
    )
    deck._stage_hover(SimpleNamespace(data="true"))
    deck._drag_begin(SimpleNamespace(global_position=SimpleNamespace(x=200, y=500)))
    deck._drag_update(SimpleNamespace(global_position=SimpleNamespace(x=200, y=440)))
    deck._stage_hover(SimpleNamespace(data="false"))
    deck._drag_end(
        SimpleNamespace(
            global_position=SimpleNamespace(x=200, y=440),
            velocity=SimpleNamespace(x=0.0, y=0.0),
        )
    )
    assert deck.position == 2
    assert deck._browsing is True
    assert deck._empty_card.visible is True


def test_deck_drag_starts_without_a_jump_and_eases_into_its_travel_limit() -> None:
    deck = PresetDeck(
        language_card=ft.Container(),
        on_select=lambda *_: None,
        on_create=lambda _slot: None,
        motion_scope=motion.MotionScope(),
    )
    deck.set_slots({1: DeckSlot(1, "running", "KO → EN", "1 · English")}, 1)
    deck._drag_begin(SimpleNamespace(global_position=SimpleNamespace(x=300, y=200)))

    shifts = []
    for x in range(300 - int(DRAG_DEADZONE_PX), -1000, -4):
        deck._drag_update(SimpleNamespace(global_position=SimpleNamespace(x=x, y=200)))
        shifts.append(-deck._front.offset.x * DECK_WIDTH)

    assert shifts[0] == 0.0
    steps = [later - earlier for earlier, later in zip(shifts, shifts[1:])]
    assert all(step >= 0 for step in steps)
    assert max(steps) < 5.0
    assert sum(0.1 < step < 2.0 for step in steps) >= 5
    assert DRAG_LIMIT_X_PX - 1.0 < shifts[-1] <= DRAG_LIMIT_X_PX


def test_dashboard_preset_switch_rolls_preset_languages_in_and_back_on_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exits: list[tuple[object, float, float]] = []
    monkeypatch.setattr(
        motion,
        "slide_out",
        lambda control, *, dx=0.0, dy=0.0, **_kw: exits.append((control, dx, dy)),
    )
    monkeypatch.setattr(motion, "slide_in", lambda *_a, **_kw: None)

    def languages(target: str) -> PresetLanguages:
        return PresetLanguages(
            source="ko",
            target=target,
            secondary_target="",
            peer_source="",
            peer_target="",
            peer_source_mode="manual",
        )

    def slot(number: int, target: str) -> PresetSlotPresentation:
        return PresetSlotPresentation(
            slot=number,
            alias="",
            slot_revision=1,
            state="running" if number == 1 else "saved",
            active=number == 1,
            languages=languages(target),
        )

    view = DashboardView()
    view.set_languages_from_codes("ko", "en")
    view.set_preset_presentation(
        PresetPresentation(
            revision=1,
            active_slot=1,
            slots=(slot(1, "en"), slot(2, "ja"), slot(3, "en")),
        )
    )
    applied: list[int] = []
    view.on_preset_select = applied.append
    card = view.language_card
    self_row, peer_row = card._self_row, card._peer_row

    def rolled() -> dict[object, tuple[float, float]]:
        batch = {control: (dx, dy) for control, dx, dy in exits}
        exits.clear()
        return batch

    view.preset_deck._choose(2, 1, axis="x")
    assert applied == [2]
    assert self_row._target_slot.value == language_name("ja")
    assert peer_row._target_slot.value == language_name("ja")
    assert rolled() == {
        self_row._target_slot._roll_out: (-0.7, 0.0),
        peer_row._target_slot._roll_out: (-0.7, 0.0),
    }

    view.preset_apply_finished(2, {"status": "failed"})
    assert view.preset_deck.position == 1
    assert self_row._target_slot.value == language_name("en")
    assert peer_row._target_slot.value == language_name("en")
    assert rolled() == {
        self_row._target_slot._roll_out: (0.7, 0.0),
        peer_row._target_slot._roll_out: (0.7, 0.0),
    }

    view.preset_deck._choose(3, 1, axis="y")
    assert applied == [2, 3]
    assert rolled() == {
        self_row._source_slot._roll_out: (0.0, -1.0),
        self_row._target_slot._roll_out: (0.0, -1.0),
        peer_row._source_slot._roll_out: (0.0, -1.0),
        peer_row._target_slot._roll_out: (0.0, -1.0),
    }

    view.preset_deck._choose(2, -1, axis="x")
    assert rolled() == {
        self_row._target_slot._roll_out: (0.7, 0.0),
        peer_row._target_slot._roll_out: (0.7, 0.0),
    }
    view.set_languages_from_codes("ko", "en")
    assert self_row._target_slot.value == language_name("ja")
    view.set_languages_from_codes("ko", "ja")
    view.preset_apply_finished(2, {"status": "applied"})
    assert self_row._target_slot.value == language_name("ja")
    assert peer_row._target_slot.value == language_name("ja")
    assert rolled() == {}


@pytest.mark.asyncio
async def test_preset_editor_modal_auto_saves_on_dismiss_and_inline_renames() -> None:
    dialogs: list[ft.AlertDialog] = []
    tasks: list[asyncio.Task[object]] = []

    class _FakePage:
        def show_dialog(self, dialog: ft.AlertDialog) -> None:
            dialog.open = True
            dialogs.append(dialog)

        def pop_dialog(self) -> ft.AlertDialog | None:
            if not dialogs:
                return None
            dlg = dialogs.pop()
            dlg.open = False
            return dlg

    saved: list[tuple[int, PresetEditorValues]] = []
    renamed: list[tuple[int, str]] = []
    closed_flags: list[bool] = []

    async def on_save(slot: int, values: PresetEditorValues) -> dict:
        saved.append((slot, values))
        return {"saved": True}

    async def on_rename(slot: int, alias: str) -> dict:
        renamed.append((slot, alias))
        return {"saved": True}

    def run_task(coro_fn, *args):
        task = asyncio.create_task(coro_fn(*args))
        tasks.append(task)
        return task

    modal = PresetEditorModal(
        _FakePage(),
        stt_options=(OptionItem(value="soniox", label="Soniox"),),
        translation_options=(OptionItem(value="gemma4", label="Gemma 4"),),
        on_save=on_save,
        on_rename=on_rename,
        secondary_source_codes=lambda values: (
            frozenset({"ko", "ja"}) if values.self_stt == "soniox" else frozenset()
        ),
        on_closed=closed_flags.append,
        run_task=run_task,
    )
    initial = PresetEditorValues(
        languages=PresetLanguages(
            source="ko",
            target="en",
            secondary_target="",
            peer_source="en",
            peer_target="ko",
            peer_source_mode="manual",
        ),
        self_stt="soniox",
        peer_stt="soniox",
        translation="gemma4",
    )
    modal.open(2, initial, alias="", is_empty=False)
    assert modal.is_open

    modal._start_inline_rename()
    assert modal._renaming is True
    assert modal._rename_field is not None
    modal._rename_field.value = "Japan Room"
    modal._set_languages(target="ja")
    modal._swap_self_languages()
    modal._swap_self_languages()
    assert modal._values.languages.peer_source == "en"
    assert effective_peer_target(modal._values.languages) == "ko"
    modal._set_languages(secondary_source="ja")
    self_row = modal._self_row
    assert self_row._secondary_source.value == language_name("ja")
    assert self_row._source_line._spacer.visible is False

    modal._values = replace(modal._values, self_stt="deepgram")
    modal._sync_secondary_codes()
    modal._render_languages()
    assert self_row._secondary_source.value == ""
    assert self_row._secondary_source.on_click is None
    modal._values = replace(modal._values, self_stt="soniox")
    modal._sync_secondary_codes()
    modal._render_languages()
    assert self_row._secondary_source.value == language_name("ja")

    modal.close()
    await asyncio.gather(*tasks)

    assert renamed == [(2, "Japan Room")]
    assert len(saved) == 1
    assert saved[0][0] == 2
    assert saved[0][1].languages.target == "ja"
    assert saved[0][1].languages.secondary_source == "ja"
    assert closed_flags == [True]


def test_preset_editor_shows_direct_voice_in_every_engine_until_another_is_chosen() -> None:
    direct = "gemini-4-live-translate"

    class _FakePage:
        def show_dialog(self, _dialog: ft.AlertDialog) -> None:
            return None

    modal = PresetEditorModal(
        _FakePage(),
        stt_options=(
            OptionItem(value="soniox", label="Soniox"),
            OptionItem(value="deepgram", label="Deepgram"),
            OptionItem(value=direct, label="Live"),
        ),
        translation_options=(
            OptionItem(value="gemma4", label="Gemma 4"),
            OptionItem(value=direct, label="Live"),
        ),
        on_save=lambda _slot, _values: None,
        run_task=lambda *_args: None,
    )
    languages = PresetLanguages("ko", "en", "", "en", "ko", "manual")
    modal.open(1, PresetEditorValues(languages, "soniox", "soniox", "gemma4"))

    def shown() -> list[str]:
        return [
            modal._model_cards[key].label_text.value
            for key in ("self_stt", "peer_stt", "translation")
        ]

    modal._select_engine("translation", direct)
    assert shown() == ["Live", "Live", "Live"]
    modal._select_engine("peer_stt", "deepgram")
    assert shown() == ["Soniox", "Deepgram", "Gemma 4"]


def test_presets_panel_renders_equal_pipelines_and_routes_actions() -> None:
    opened_editors: list[int] = []
    applied_slots: list[int] = []
    snackbars: list[tuple[str, str]] = []

    class _FakeKit:
        def show_snackbar(self, message: str, bgcolor: str) -> None:
            snackbars.append((message, bgcolor))

    class _FakeController:
        def __init__(self) -> None:
            self.listeners: list[object] = []

        def listen(self, callback: object) -> None:
            self.listeners.append(callback)

        def apply(self, slot: int, on_done: object) -> None:
            applied_slots.append(slot)

    panel = PresetsPanel(
        _FakeKit(),
        open_editor=opened_editors.append,
        run_task=lambda *_args: None,
        translation_label=lambda model: f"Model:{model}",
    )
    controller = _FakeController()
    panel.bind(controller)

    ko_en = PresetLanguages(
        source="ko",
        target="en",
        secondary_target="",
        peer_source="en",
        peer_target="ko",
        peer_source_mode="manual",
    )
    ko_ja = PresetLanguages(
        source="ko",
        target="ja",
        secondary_target="en",
        peer_source="ja",
        peer_target="ko",
        peer_source_mode="manual",
        secondary_source="zh-TW",
    )
    panel.render(
        PresetPresentation(
            revision=1,
            active_slot=1,
            slots=(
                PresetSlotPresentation(
                    slot=1,
                    alias="English Room",
                    slot_revision=1,
                    state="running",
                    active=True,
                    languages=ko_en,
                    self_stt="soniox",
                    peer_stt="deepgram",
                    translation_model="gemma4",
                ),
                PresetSlotPresentation(
                    slot=2,
                    alias="Japan",
                    slot_revision=1,
                    state="saved",
                    active=False,
                    languages=ko_ja,
                    self_stt="deepgram",
                    peer_stt="soniox",
                    translation_model="qwen3",
                ),
                PresetSlotPresentation(
                    slot=3,
                    alias="",
                    slot_revision=0,
                    state="empty",
                    active=False,
                ),
            ),
        )
    )

    card1 = panel._cards[1]
    card2 = panel._cards[2]
    card3 = panel._cards[3]

    assert card1.bgcolor == COLOR_ACTIVE_CONTROL
    assert card1._actionable is False
    assert card1._self_src.size == card1._peer_src.size == 32
    assert card1._self_asr.value != card1._peer_asr.value
    assert card1._trans_text.value == "Model:gemma4"

    assert card2.bgcolor == COLOR_SURFACE
    assert card2._actionable is True
    assert card2._self_src.size == card2._peer_src.size == card2._self_src2.size
    assert card2._self_src.size in (32, 28, 24, 20, 18)
    assert card1._self_src2.visible is False and card1._self_dst2.visible is False
    assert card2._self_src2.value == language_name("zh-TW")
    assert card2._self_dst2.value == language_name("en")

    assert card3._empty is True
    assert card3._edit_button.visible is False
    assert card3._empty_icon.icon == ft.Icons.ADD_ROUNDED

    panel.activate(1)
    assert applied_slots == []

    panel.activate(2)
    assert applied_slots == [2]

    panel.activate(3)
    assert opened_editors == [3]

    panel.edit(1)
    assert opened_editors == [3, 1]

    panel.render(
        PresetPresentation(
            revision=2,
            active_slot=1,
            slots=(
                PresetSlotPresentation(
                    slot=1,
                    alias="Blocked",
                    slot_revision=2,
                    state="unavailable",
                    active=False,
                    reasons=(Message("availability.chatgpt_sign_in"),),
                    languages=ko_en,
                    self_stt="soniox",
                    peer_stt="deepgram",
                    translation_model="gemma4",
                ),
                PresetSlotPresentation(
                    slot=2, alias="", slot_revision=0, state="empty", active=False
                ),
                PresetSlotPresentation(
                    slot=3, alias="", slot_revision=0, state="empty", active=False
                ),
            ),
        )
    )
    assert card1._title.color == COLOR_ERROR
    assert card1._pipelines.opacity < 1.0
    panel.activate(1)
    assert applied_slots == [2]
    assert len(snackbars) == 1 and snackbars[0][1] == COLOR_ERROR
