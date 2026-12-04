from __future__ import annotations

import asyncio
import random
from types import SimpleNamespace
from uuid import uuid4

import pytest

pytest.importorskip("flet")

from puripuly_heart.ui import i18n as i18n_module
from puripuly_heart.ui.components import display_card as display_card_module
from puripuly_heart.ui.components.display_card import DisplayCard
from puripuly_heart.ui.fonts import default_font_family
from puripuly_heart.ui.presentation_adapter import FletUiPresentationAdapter
from puripuly_heart.ui.views.dashboard import DashboardView
from tests.helpers.flet_page import attach_dummy_page
from tests.ui.test_motion import LoopPage, Mount


def _visible_text(card: DisplayCard) -> str:
    return card._display_text.value or ""


def _visible_color(card: DisplayCard) -> str:
    return card._display_text.color


def _visible_size(card: DisplayCard) -> int:
    return card._display_text.size


def _mute_display_updates(monkeypatch: pytest.MonkeyPatch, card: DisplayCard) -> None:
    monkeypatch.setattr(type(card._display_text), "update", lambda self: None)


def test_weighted_length_counts_cjk_as_two() -> None:
    assert display_card_module._weighted_len("abc") == 3
    assert display_card_module._weighted_len("한a") == 3


def test_layout_picks_the_largest_size_whose_capacity_holds_the_text() -> None:
    for size in display_card_module.DISPLAY_SIZE_CANDIDATES:
        capacity = display_card_module._capacity_for_size(size)
        assert display_card_module._display_layout_for_length(capacity) == (
            size,
            display_card_module._lines_for_size(size),
        )


def test_layout_falls_back_to_the_smallest_size_beyond_every_capacity() -> None:
    smallest = display_card_module.DISPLAY_SIZE_CANDIDATES[-1]
    overflowing = display_card_module._capacity_for_size(smallest) + 1

    assert display_card_module._display_layout_for_length(overflowing) == (
        smallest,
        display_card_module._lines_for_size(smallest),
    )


def test_display_size_never_grows_with_length() -> None:
    sizes = [display_card_module._display_layout_for_length(length)[0] for length in range(0, 600)]

    assert sizes == sorted(sizes, reverse=True)
    assert max(sizes) == display_card_module.DISPLAY_SIZE_CANDIDATES[0]
    assert min(sizes) == display_card_module.DISPLAY_SIZE_CANDIDATES[-1]


def test_only_the_source_text_uses_the_dimmed_colour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_display("source text", font_family="font-source")
    assert _visible_text(card) == "source text"
    source_color = _visible_color(card)
    assert source_color == display_card_module.COLOR_DISPLAY_SOURCE
    assert card._display_text.weight == display_card_module.DISPLAY_SOURCE_WEIGHT
    assert card._display_text.weight != display_card_module.ft.FontWeight.BOLD
    assert card._display_text.font_family == "font-source"

    card.set_display_translation("translated text", font_family="font-target")
    assert _visible_text(card) == "translated text"
    assert _visible_color(card) == display_card_module.COLOR_NEUTRAL_DARK
    assert _visible_color(card) != source_color
    assert card._display_text.weight == display_card_module.ft.FontWeight.BOLD
    assert card._display_text.font_family == "font-target"


def test_source_flagged_as_translation_uses_the_message_colour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_display("api key warning", as_translation=True)
    assert _visible_text(card) == "api key warning"
    assert _visible_color(card) == display_card_module.DISPLAY_MESSAGE_COLOR
    assert card._display_text.weight == display_card_module.DISPLAY_MESSAGE_WEIGHT

    card.set_display("live source")
    assert _visible_color(card) == display_card_module.DISPLAY_SOURCE_COLOR
    assert card._display_text.weight == display_card_module.DISPLAY_SOURCE_WEIGHT


def test_status_and_notice_keep_the_undimmed_message_colour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_status("connected")
    assert _visible_color(card) == display_card_module.DISPLAY_MESSAGE_COLOR
    assert card._display_text.weight == display_card_module.DISPLAY_MESSAGE_WEIGHT

    card.set_notice("STT files are missing", tone="warning")
    assert _visible_color(card) == display_card_module.DISPLAY_MESSAGE_COLOR
    assert card._display_text.weight == display_card_module.DISPLAY_MESSAGE_WEIGHT


def test_notice_preserves_source_across_background_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_display("source text")
    assert _visible_color(card) == display_card_module.DISPLAY_SOURCE_COLOR

    card.set_notice("STT files are missing", tone="warning")
    assert _visible_text(card) == "STT files are missing"
    assert _visible_color(card) == display_card_module.DISPLAY_MESSAGE_COLOR
    card.set_status("failed")
    assert _visible_text(card) == "STT files are missing"

    card.set_notice(None, None)
    assert _visible_text(card) == "source text"
    assert _visible_color(card) == display_card_module.DISPLAY_SOURCE_COLOR


def test_translation_replaces_the_source_in_the_same_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_display("source text")
    card.set_display_translation("translated text")

    assert _visible_text(card) == "translated text"
    assert "source text" not in _visible_text(card)


def test_new_source_drops_the_previous_translation(monkeypatch: pytest.MonkeyPatch) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_display("first source")
    card.set_display_translation("first translation")
    card.set_display("second source")

    assert _visible_text(card) == "second source"
    assert _visible_color(card) == display_card_module.DISPLAY_SOURCE_COLOR


def test_clearing_the_translation_restores_the_source(monkeypatch: pytest.MonkeyPatch) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_display("source text")
    card.set_display_translation("translated text")
    card.set_display_translation(None)

    assert _visible_text(card) == "source text"
    assert _visible_color(card) == display_card_module.DISPLAY_SOURCE_COLOR


@pytest.mark.parametrize("content", ["source", "translation", "error", "api_warning"])
def test_background_status_preserves_content_until_explicit_restore(
    content: str,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    card.set_status("connected")
    card.set_display(
        content,
        is_error=content == "error",
        as_translation=content == "api_warning",
        font_family="content-font",
        letter_spacing=0.5,
    )
    if content == "translation":
        card.set_display_translation(content, font_family="content-font", letter_spacing=0.5)
    color = _visible_color(card)
    weight = card._display_text.weight

    for status in ("connected", "connecting", "stopping", "disconnected", "failed"):
        assert card.set_status(status, font_family="status-font") is False
        assert _visible_text(card) == content
        assert card._display_text.font_family == "content-font"
        assert card._display_text.style.letter_spacing == 0.5
        assert _visible_color(card) == color
        assert card._display_text.weight == weight

    assert card.set_status("failed", font_family="status-font", replace_content=True) is True
    assert _visible_text(card) == display_card_module.t("display.failed")
    assert card._display_text.font_family == "status-font"
    card.set_display_translation(None)
    assert _visible_text(card) == display_card_module.t("display.failed")


def test_display_text_is_selectable_and_wraps_within_the_line_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    assert card._display_text.selectable is True
    assert card._display_text.no_wrap is False
    assert card._display_text.overflow == display_card_module.ft.TextOverflow.ELLIPSIS

    card.set_display("hi")
    biggest_size = _visible_size(card)
    fewest_lines = card._display_text.max_lines
    assert card._display_text.max_lines == display_card_module._lines_for_size(biggest_size)

    card.set_display("x" * 300)
    smallest_size = _visible_size(card)
    assert smallest_size < biggest_size
    assert card._display_text.max_lines > fewest_lines
    assert card._display_text.max_lines == display_card_module._lines_for_size(smallest_size)


def test_translation_never_grows_the_text_beyond_its_source_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_display("x" * 300)
    source_size = _visible_size(card)
    source_lines = card._display_text.max_lines
    assert source_size == 20

    card.set_display_translation("hi")
    assert _visible_size(card) == source_size
    assert card._display_text.max_lines == source_lines


def test_translation_may_shrink_the_text_below_its_source_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_display("hi")
    assert _visible_size(card) == 48
    assert card._display_text.max_lines == 3

    card.set_display_translation("x" * 300)
    assert _visible_size(card) == 20
    assert card._display_text.max_lines == 7


def test_each_turn_resets_the_size_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_display("x" * 300)
    card.set_display_translation("hi")
    assert _visible_size(card) == 20

    card.set_display("hi")
    card.set_display_translation("hello")
    assert _visible_size(card) == 48


def test_blocking_notice_does_not_lower_the_turn_size_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_display("hi")
    card.set_notice("x" * 300, tone="warning")
    assert _visible_size(card) == 20

    card.set_notice(None, None)
    card.set_display_translation("hello")
    assert _visible_size(card) == 48


def test_turn_size_ceiling_survives_a_source_hidden_behind_a_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_notice("busy", tone="warning")
    card.set_display("x" * 300)
    card.set_display_translation("hi")
    assert _visible_text(card) == "busy"

    card.set_notice(None, None)

    assert _visible_text(card) == "hi"
    assert _visible_size(card) == 20


def test_turn_size_ceiling_accounts_for_the_debug_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    source = "x" * 60
    source_prefix = "[P 41c6/src]"
    unprefixed_size = display_card_module._display_layout_for_length(
        display_card_module._weighted_len(source)
    )[0]
    prefixed_size = display_card_module._display_layout_for_length(
        display_card_module._weighted_len(
            display_card_module._apply_debug_prefix(source, source_prefix)
        )
    )[0]
    assert prefixed_size < unprefixed_size

    card.set_display(source, debug_prefix=source_prefix)
    assert _visible_size(card) == prefixed_size

    card.set_display_translation("hi", debug_prefix="[P 41c6/3bd7]")

    assert _visible_size(card) == prefixed_size


def test_notice_takes_the_display_slot_and_restores_after_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_status("other", font_family="status-font")
    card.set_notice("STT files are missing", tone="warning")
    assert _visible_text(card) == "STT files are missing"
    card.set_status("failed", font_family="status-font")
    assert _visible_text(card) == "STT files are missing"

    card.set_notice(None, None)
    assert _visible_text(card) == display_card_module.t("display.failed")
    assert card._display_text.font_family == "status-font"

    card.set_notice("STT 다운로드 중 63%", tone="info")
    assert _visible_text(card) == "STT 다운로드 중 63%"


def test_notice_action_button_is_exposed_only_with_a_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    actions: list[str] = []
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_notice("needs attention", tone="warning")
    assert card._notice_action_button.visible is False

    card.set_notice(
        "needs attention",
        tone="warning",
        action_label="Fix",
        on_action=lambda: actions.append("fixed"),
    )
    assert card._notice_action_button.visible is True
    assert card._notice_action_button.content == "Fix"

    card._run_notice_action()
    assert actions == ["fixed"]


def test_yielding_notice_defers_to_live_turn_content(monkeypatch: pytest.MonkeyPatch) -> None:
    card = DisplayCard(on_submit=lambda _text: None)

    card.set_display("source text")
    card.set_notice(
        "SteamVR isn't on. Ran the desktop overlay instead.",
        tone="info",
        yields_to_content=True,
    )
    assert _visible_text(card) == "source text"

    attach_dummy_page(monkeypatch, card._display_text)
    _mute_display_updates(monkeypatch, card)

    card.set_display_translation("translated text")

    assert _visible_text(card) == "translated text"


def test_yielding_notice_returns_once_the_card_is_idle_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)
    notice = "SteamVR isn't on. Ran the desktop overlay instead."

    card.set_status("connected")
    card.set_notice(notice, tone="info", yields_to_content=True)
    assert _visible_text(card) == notice

    card.set_display("source text")
    card.set_display_translation("translated text")
    assert _visible_text(card) == "translated text"

    card.set_status("failed")
    assert _visible_text(card) == "translated text"

    card.set_status("failed", replace_content=True)
    assert _visible_text(card) == notice
    card.set_notice(None)
    assert _visible_text(card) == display_card_module.t("display.failed")


def test_non_yielding_notice_suppresses_the_translation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)

    card.set_display("source text")
    card.set_notice("STT files are missing", tone="warning")
    attach_dummy_page(monkeypatch, card._display_text)
    _mute_display_updates(monkeypatch, card)

    card.set_display_translation("translated text")

    assert _visible_text(card) == "STT files are missing"


def test_debug_prefix_applies_to_the_visible_text_only(monkeypatch: pytest.MonkeyPatch) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_display("source text", debug_prefix="[P 41c6/src]")
    assert _visible_text(card) == "[P 41c6/src] source text"

    card.set_display_translation("translated text", debug_prefix="[P 41c6/3bd7]")
    assert _visible_text(card) == "[P 41c6/3bd7] translated text"

    card.set_status("connected", replace_content=True)
    assert _visible_text(card) == display_card_module.t("display.connected")
    assert "[P 41c6" not in _visible_text(card)


def test_clear_input_empties_the_field(monkeypatch: pytest.MonkeyPatch) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    monkeypatch.setattr(type(card._input_field), "update", lambda self: None)

    card._input_field.value = "hello"
    card.clear_input()

    assert card._input_field.value == ""


def test_clear_input_empties_the_field_while_unmounted() -> None:
    card = DisplayCard(on_submit=lambda _text: None)

    def explode(_self) -> None:
        raise AssertionError("Control must be added to the page first")

    card._input_field.__class__ = type(
        "_UnmountedTextField",
        (type(card._input_field),),
        {"update": explode},
    )
    card._input_field.value = "hello"

    card.clear_input()

    assert card._input_field.value == ""


@pytest.mark.asyncio
async def test_submit_trims_clears_and_refocuses(monkeypatch: pytest.MonkeyPatch) -> None:
    submitted: list[str] = []
    tasks: list[asyncio.Task[object]] = []

    def run_task(func, *args):
        task = asyncio.create_task(func(*args))
        tasks.append(task)
        return task

    async def focus() -> None:
        submitted.append("focused")

    card = DisplayCard(on_submit=lambda text: submitted.append(text))
    monkeypatch.setattr(type(card._input_field), "update", lambda self: None)

    event = SimpleNamespace(
        control=SimpleNamespace(
            value="  hello  ",
            update=lambda: None,
            focus=focus,
            page=SimpleNamespace(run_task=run_task),
        )
    )
    card._handle_submit(event)
    await asyncio.gather(*tasks)

    assert submitted == ["hello", "focused"]
    assert event.control.value == ""


def test_blank_submit_is_ignored() -> None:
    submitted: list[str] = []
    card = DisplayCard(on_submit=submitted.append)

    card._handle_submit(
        SimpleNamespace(
            control=SimpleNamespace(value="   ", update=lambda: None, focus=lambda: None)
        )
    )

    assert submitted == []


@pytest.mark.asyncio
async def test_input_focus_is_tracked_and_can_be_restored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    focus_changes: list[bool] = []
    focus_calls: list[str] = []
    tasks: list[asyncio.Task[object]] = []

    def run_task(func, *args):
        task = asyncio.create_task(func(*args))
        tasks.append(task)
        return task

    async def focus(_self) -> None:
        focus_calls.append("focus")

    card = DisplayCard(
        on_submit=lambda _text: None,
        on_input_focus_change=focus_changes.append,
    )
    monkeypatch.setattr(type(card._input_field), "focus", focus)
    attach_dummy_page(
        monkeypatch,
        card._input_field,
        SimpleNamespace(run_task=run_task),
    )

    card._handle_input_focus(SimpleNamespace(control=card._input_field))
    card._handle_input_blur(SimpleNamespace(control=card._input_field))
    card.focus_input()
    await asyncio.gather(*tasks)

    assert focus_changes == [True, False]
    assert card.input_is_focused is False
    assert focus_calls == ["focus"]


def test_input_activity_is_reported_without_exposing_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    activity: list[bool] = []
    submitted: list[str] = []
    card = DisplayCard(on_submit=submitted.append, on_input_activity=activity.append)
    monkeypatch.setattr(type(card._input_field), "update", lambda self: None)

    card._handle_input_change(SimpleNamespace(control=SimpleNamespace(value="  hello  ")))
    card._handle_input_change(SimpleNamespace(control=SimpleNamespace(value="   ")))
    card._handle_input_blur(SimpleNamespace(control=SimpleNamespace(value="ignored")))
    card._handle_submit(
        SimpleNamespace(
            control=SimpleNamespace(value=" secret text ", update=lambda: None, focus=lambda: None)
        )
    )

    assert activity == [True, False, False, False]
    assert submitted == ["secret text"]
    assert all(isinstance(item, bool) for item in activity)


def test_input_font_and_locale_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    monkeypatch.setattr(type(card._input_field), "update", lambda self: None)
    _mute_display_updates(monkeypatch, card)

    card.set_input_font(None)
    assert card._input_field.text_style.font_family == ""

    card._showing_status = True
    card._status = "stopping"
    card.apply_locale(display_font_family="display-font", input_font_family="input-font")

    assert card._input_field.hint_text == display_card_module.t("display.input_hint")
    assert card._input_field.hint_style.font_family == "display-font"
    assert card._input_field.text_style.font_family == "input-font"
    assert _visible_text(card) == display_card_module.t("display.stopping")


def test_input_line_metrics_do_not_follow_the_source_language_font(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    monkeypatch.setattr(type(card._input_field), "update", lambda self: None)

    strut_styles = []
    for font_family in ("NanumSquareRound", "MPLUSRounded1c", "ResourceHanRoundedCN", None):
        card.set_input_font(font_family)
        strut_styles.append(card._input_field.strut_style)

    strut = strut_styles[0]
    assert all(style == strut for style in strut_styles)
    assert strut.force_strut_height is True
    assert strut.size == card._input_field.text_size
    assert strut.font_family == default_font_family()


def test_display_text_uses_content_language_tracking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    _mute_display_updates(monkeypatch, card)

    card.set_display("안녕", font_family="NanumSquareRound")
    assert card._display_text.font_family == "NanumSquareRound"
    assert card._display_text.style.letter_spacing == 0

    card.set_display("こんにちは", font_family="MPLUSRounded1c", letter_spacing=0.5)
    assert card._display_text.font_family == "MPLUSRounded1c"
    assert card._display_text.style.letter_spacing == 0.5

    card.set_display_translation("你好", font_family="ResourceHanRoundedCN", letter_spacing=0.4)
    assert card._display_text.font_family == "ResourceHanRoundedCN"
    assert card._display_text.style.letter_spacing == 0.4


def test_input_and_hint_keep_each_language_typeface(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    monkeypatch.setattr(type(card._input_field), "update", lambda self: None)
    _mute_display_updates(monkeypatch, card)
    card.set_input_font("MPLUSRounded1c", letter_spacing=0.5)

    card.set_input_font(None)
    assert card._input_field.text_style.font_family == ""
    assert card._input_field.text_style.letter_spacing == 0

    card.apply_locale(
        display_font_family="MPLUSRounded1c",
        input_font_family="NanumSquareRound",
        display_letter_spacing=0.5,
        input_letter_spacing=None,
    )
    assert card._input_field.hint_style.font_family == "MPLUSRounded1c"
    assert card._input_field.hint_style.letter_spacing == 0.5
    assert card._input_field.hint_style.italic is True
    assert card._input_field.text_style.font_family == "NanumSquareRound"
    assert card._input_field.text_style.letter_spacing == 0

    card.set_input_font("MPLUSRounded1c", letter_spacing=0.5)
    assert card._input_field.text_style.font_family == "MPLUSRounded1c"
    assert card._input_field.text_style.letter_spacing == 0.5
    assert card._input_field.strut_style.font_family == default_font_family()

    card.set_input_font("ResourceHanRoundedCN", letter_spacing=0.4)
    assert card._input_field.text_style.font_family == "ResourceHanRoundedCN"
    assert card._input_field.text_style.letter_spacing == 0.4


@pytest.mark.parametrize(
    ("input_font", "input_spacing"),
    [("MPLUSRounded1c", 0.5), ("ResourceHanRoundedCN", 0.4), ("NanumSquareRound", None)],
)
def test_hint_does_not_inherit_input_language_typeface(
    monkeypatch: pytest.MonkeyPatch,
    input_font: str,
    input_spacing: float | None,
) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    monkeypatch.setattr(type(card._input_field), "update", lambda self: None)
    _mute_display_updates(monkeypatch, card)

    for display_font in ("NanumSquareRound", None):
        card.apply_locale(
            display_font_family=display_font,
            input_font_family="NanumSquareRound",
            display_letter_spacing=None,
            input_letter_spacing=None,
        )
        card.set_input_font(input_font, letter_spacing=input_spacing)

        hint = card._input_field.hint_style
        assert hint.font_family == (display_font or "")
        assert hint.letter_spacing == 0


def test_display_updates_preserve_unsubmitted_input(monkeypatch: pytest.MonkeyPatch) -> None:
    submitted: list[str] = []
    card = DisplayCard(on_submit=submitted.append)
    _mute_display_updates(monkeypatch, card)
    card._input_field.value = "still editing"

    for source, translated in (("short", "brief"), ("long source " * 30, "long result " * 30)):
        card.set_display(source)
        assert _visible_text(card) == source
        assert card._input_field.value == "still editing"
        card.set_display_translation(translated)
        assert _visible_text(card) == translated
        assert card._input_field.value == "still editing"

    card.set_status("disconnected")
    assert card._input_field.value == "still editing"
    assert submitted == []


INPUT_HINT_POOL = {
    "display.input_hint",
    "display.input_hint_tip.cloud_stt",
    "display.input_hint_tip.tab_swap",
    "display.input_hint_tip.earmuffs",
    "display.input_hint_tip.puri_help",
}


def test_first_launch_always_uses_the_default_input_hint() -> None:
    for seed in range(50):
        key = display_card_module.choose_input_hint_key(
            first_launch=True,
            rng=random.Random(seed),
        )
        assert key == "display.input_hint"


def test_later_launches_draw_from_the_whole_input_hint_pool() -> None:
    drawn = {
        display_card_module.choose_input_hint_key(first_launch=False, rng=random.Random(seed))
        for seed in range(200)
    }

    assert drawn == INPUT_HINT_POOL


@pytest.mark.parametrize("locale", i18n_module.available_locales())
def test_every_input_hint_is_translated_in_every_locale(locale: str) -> None:
    bundle = i18n_module._load_bundle(locale)

    for key in INPUT_HINT_POOL:
        assert bundle.get(key, "").strip()


def test_chosen_input_hint_survives_a_locale_change(monkeypatch: pytest.MonkeyPatch) -> None:
    card = DisplayCard(on_submit=lambda _text: None)
    monkeypatch.setattr(type(card._input_field), "update", lambda self: None)
    _mute_display_updates(monkeypatch, card)

    i18n_module.set_locale("ko")
    card.set_input_hint_key("display.input_hint_tip.tab_swap")
    assert card._input_field.hint_text == "Tab 키를 누르면 언어 쌍이 전환되어요"

    i18n_module.set_locale("en")
    card.apply_locale()

    assert card._input_field.hint_text == "Press Tab to switch the language pair"


def test_launch_input_hint_reaches_the_dashboard_input(monkeypatch: pytest.MonkeyPatch) -> None:
    dashboard = DashboardView()
    field = dashboard.display_card._input_field
    adapter = FletUiPresentationAdapter(SimpleNamespace(view_dashboard=dashboard))
    i18n_module.set_locale("ko")

    adapter.set_dashboard_launch_input_hint(first_launch=True)
    assert field.hint_text == "여기를 눌러 직접 메시지를 입력할 수도 있어요"

    monkeypatch.setattr(
        display_card_module.random,
        "choice",
        lambda keys: "display.input_hint_tip.puri_help",
    )
    adapter.set_dashboard_launch_input_hint(first_launch=False)
    assert field.hint_text == "문제가 생겼나요? Puri에게 맡겨보세요."


def test_display_notice_and_status_edges_do_not_replay_on_locale_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dashboard = DashboardView()
    card = dashboard.display_card
    holder = card._display_content
    page = LoopPage()
    try:
        mount = Mount(monkeypatch, holder, page)
        card.set_status("connecting")
        card.did_mount()
        card.set_status("connecting")
        assert holder.opacity == 1.0

        card.set_status("connected")
        assert holder.opacity == 0.0
        assert holder.padding.top == 5
        page.drain(0.05)
        assert holder.opacity == 1.0
        assert holder.padding.top == 0

        card.set_status("connected")
        assert holder.opacity == 1.0
        dashboard.set_managed_auth_pending(True)
        assert holder.opacity == 0.0
        assert _visible_text(card) == i18n_module.t("dashboard.managed_auth_pending")
        page.drain(0.25)
        updates = mount.updates
        dashboard.set_managed_auth_pending(True)
        assert mount.updates == updates

        previous_locale = i18n_module.get_locale()
        try:
            i18n_module.set_locale("ko" if previous_locale != "ko" else "en")
            dashboard.apply_locale()
            assert _visible_text(card) == i18n_module.t("dashboard.managed_auth_pending")
            assert holder.opacity == 1.0
            assert mount.updates == updates
        finally:
            i18n_module.set_locale(previous_locale)
        dashboard.apply_locale()

        dashboard.set_managed_auth_pending(False)
        assert holder.opacity == 0.0
        card.will_unmount()
        dashboard.will_unmount()
        updates = mount.updates
        page.drain(0.05)
        card.did_mount()
        dashboard.set_managed_auth_pending(False)
        assert _visible_text(card) == i18n_module.t("display.connected")
        assert holder.opacity == 1.0
        assert holder.padding.top == 0
        assert mount.updates == updates
    finally:
        page.loop.close()


def test_revisiting_interleaved_direct_captions_does_not_repeat_their_entrance(monkeypatch):
    card = DisplayCard(on_submit=lambda _text: None)
    holder = card._display_content
    page = LoopPage()
    face = display_card_module.TypeFace(None, None)
    self_id, peer_id = uuid4(), uuid4()

    def show(utterance_id, source, target):
        card.set_turn(
            source,
            target,
            source_face=face,
            translation_face=face,
            utterance_id=utterance_id,
            progressive=True,
        )

    try:
        Mount(monkeypatch, holder, page)
        card.did_mount()
        show(self_id, "", "Self first")
        assert holder.opacity == 0.0
        page.drain(0.25)
        show(peer_id, "Peer source", None)
        assert holder.opacity == 0.0
        page.drain(0.25)
        show(self_id, "", "Self extended")
        assert holder.opacity == 1.0
        assert _visible_text(card) == "Self extended"
        show(peer_id, "Peer source", "Peer translated")
        assert holder.opacity == 1.0
        assert _visible_text(card) == "Peer translated"
    finally:
        card.will_unmount()
        page.loop.close()
