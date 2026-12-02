from __future__ import annotations

from types import SimpleNamespace

import pytest

ft = pytest.importorskip("flet")

from puripuly_heart.ui.components.settings import custom_vocabulary_tag_editor as editor_module
from puripuly_heart.ui.components.settings.language_hint_editor import LanguageHintEditor
from tests.ui.test_motion import LoopPage, Mount


def _make_editor():
    return editor_module.CustomVocabularyTagEditor()


def _chip_controls(editor) -> list[ft.Container]:
    return list(editor._chips_wrap.controls)


def _chip_term_text(chip: ft.Container) -> ft.Text:
    term_text = chip.label
    assert isinstance(term_text, ft.Text)
    return term_text


def _iter_controls(control: ft.Control):
    yield control
    content = getattr(control, "content", None)
    if content is not None:
        yield from _iter_controls(content)
    for child in getattr(control, "controls", []) or []:
        yield from _iter_controls(child)


def test_set_terms_renders_compact_chips_above_native_input() -> None:
    editor = _make_editor()
    module = editor_module

    editor.set_terms(["Puripuly", "VRChat"])

    chips = _chip_controls(editor)
    assert editor._chips_wrap.wrap is True
    assert len(chips) == 2
    assert [_chip_term_text(chip).value for chip in chips] == ["Puripuly", "VRChat"]
    assert [chip.data for chip in chips] == ["Puripuly", "VRChat"]
    assert editor._chips_wrap.visible is True
    assert list(editor.controls) == [editor._chips_wrap, editor._input_field]
    assert editor._input_field not in editor._chips_wrap.controls
    assert _chip_term_text(chips[0]).width is None
    assert _chip_term_text(chips[0]).size == module._CHIP_TEXT_SIZE
    padding = chips[0].content.controls[0].padding
    assert padding.left == padding.right == module._CHIP_HORIZONTAL_PADDING
    assert padding.top == padding.bottom == module._CHIP_VERTICAL_PADDING
    assert callable(chips[0].on_click)
    assert callable(chips[0].on_hover)
    assert chips[0].tooltip is None
    assert _chip_term_text(chips[0]).tooltip is None
    assert not any(isinstance(node, ft.IconButton) for node in _iter_controls(editor))


def test_empty_terms_show_only_native_input_without_placeholder_help() -> None:
    editor = _make_editor()

    editor.set_terms([])

    assert _chip_controls(editor) == []
    assert editor._chips_wrap.visible is False
    assert list(editor.controls) == [editor._input_field]
    assert editor._input_field.hint_text == ""


def test_input_uses_native_focus_styling_without_outer_token_field() -> None:
    editor = _make_editor()

    assert not isinstance(editor._input_field.border, ft.NoInputBorder)  # noqa: SLF001
    assert editor._input_field.focus_color != ft.Colors.TRANSPARENT  # noqa: SLF001
    assert editor._input_field.focused_bgcolor != ft.Colors.TRANSPARENT  # noqa: SLF001
    assert (
        editor._input_field.border[ft.ControlState.FOCUSED].side.color
        == editor_module.COLOR_PRIMARY
    )  # noqa: SLF001


def test_input_size_matches_api_key_fields() -> None:
    editor = _make_editor()
    module = editor_module

    assert (
        editor._input_field.border[ft.ControlState.DEFAULT].border_radius
        == module._INPUT_FIELD_RADIUS
    )  # noqa: SLF001
    assert editor._input_field.dense is not True  # noqa: SLF001
    assert editor._input_field.content_padding is None  # noqa: SLF001


def test_space_delimited_input_change_commits_tokens_and_clears_input() -> None:
    editor = _make_editor()
    added: list[list[str]] = []
    editor.on_add_terms = added.append
    editor._input_field.value = "  Puripuly VRChat\nSoniox  "

    editor._input_field.on_change(None)

    assert added == [["Puripuly", "VRChat", "Soniox"]]
    assert editor._input_field.value == ""


def test_input_change_waits_for_separator_before_committing_token() -> None:
    editor = _make_editor()
    added: list[list[str]] = []
    editor.on_add_terms = added.append
    editor._input_field.value = "Puripuly"

    editor._input_field.on_change(None)

    assert added == []
    assert editor._input_field.value == "Puripuly"


def test_submit_commits_current_token_without_trailing_space() -> None:
    editor = _make_editor()
    added: list[list[str]] = []
    editor.on_add_terms = added.append
    editor._input_field.value = "Puripuly"

    editor._input_field.on_submit(None)

    assert added == [["Puripuly"]]
    assert editor._input_field.value == ""


def test_blur_commits_current_token_for_tab_navigation() -> None:
    editor = _make_editor()
    added: list[list[str]] = []
    editor.on_add_terms = added.append
    editor._input_field.value = "VRChat"

    editor._input_field.on_blur(None)

    assert added == [["VRChat"]]
    assert editor._input_field.value == ""


def test_token_input_preserves_input_when_no_add_callback_is_installed() -> None:
    editor = _make_editor()
    editor._input_field.value = "Puripuly VRChat "

    editor._input_field.on_change(None)

    assert editor._input_field.value == "Puripuly VRChat "


def test_clicking_chip_calls_remove_callback_with_visible_term() -> None:
    editor = _make_editor()
    removed: list[str] = []
    editor.on_remove_term = removed.append
    editor.set_terms(["Puripuly"])

    chip = _chip_controls(editor)[0]
    chip.on_click(None)

    assert removed == ["Puripuly"]
    assert chip.tooltip is None
    assert not any(isinstance(node, ft.IconButton) for node in _iter_controls(chip))


def test_chip_hover_blends_between_theme_roles() -> None:
    module = editor_module
    editor = _make_editor()
    editor.set_terms(["Puripuly"])
    chip = _chip_controls(editor)[0]
    normal, active = chip.content.controls

    chip.on_hover(SimpleNamespace(data="true", control=chip))

    assert active.opacity == 1.0
    assert active.animate_opacity == ft.Animation(150, ft.AnimationCurve.EASE_OUT)
    assert active.bgcolor == module.COLOR_ACTIVE_CONTROL
    assert active.border.top.color == module.COLOR_PRIMARY
    assert active.content.content.color == module.COLOR_ON_ACTIVE_CONTROL
    assert normal.bgcolor == module.COLOR_PRIMARY_CONTAINER
    assert normal.border.top.color == module.COLOR_DIVIDER
    assert normal.content.color == module.COLOR_ON_PRIMARY_CONTAINER

    chip.on_hover(SimpleNamespace(data="false", control=chip))

    assert active.opacity == 0.0


def test_clear_input_clears_unsubmitted_add_text() -> None:
    editor = _make_editor()
    editor._input_field.value = "draft hint"

    editor.clear_input()

    assert editor._input_field.value == ""


def test_long_hint_text_is_constrained_without_hover_tooltips() -> None:
    editor = _make_editor()
    long_term = "A very long Speech Recognition Hint " * 8

    editor.set_terms([long_term])

    chip = _chip_controls(editor)[0]
    term_text = _chip_term_text(chip)

    assert chip.clip_behavior == ft.ClipBehavior.HARD_EDGE
    assert chip.tooltip is None
    assert term_text.value == long_term
    assert term_text.tooltip is None
    assert term_text.semantics_label == long_term
    assert term_text.width is not None
    assert term_text.width <= 240
    assert term_text.max_lines == 1
    assert term_text.overflow == ft.TextOverflow.ELLIPSIS


@pytest.mark.parametrize(
    "editor_type", [editor_module.CustomVocabularyTagEditor, LanguageHintEditor]
)
def test_only_user_added_chips_animate_and_locale_refresh_does_not_replay(
    monkeypatch, editor_type
) -> None:
    page = LoopPage()
    editor = editor_type()
    Mount(monkeypatch, editor, page)
    Mount(monkeypatch, editor._chips_wrap, page)
    try:
        editor.set_terms(["en"])
        existing = _chip_controls(editor)[0]
        assert (existing.scale, existing.opacity) == (1.0, 1.0)

        editor.set_terms(["en", "ja"], animate_new=True)
        retained, added = _chip_controls(editor)
        assert retained is existing
        assert (retained.scale, retained.opacity) == (1.0, 1.0)
        assert (added.scale, added.opacity) == (0.82, 0.0)

        Mount(monkeypatch, added, page)
        page.drain(0.08)
        assert added.animate_scale == ft.Animation(220, ft.AnimationCurve.EASE_OUT_BACK)
        assert added.animate_opacity == ft.Animation(150, ft.AnimationCurve.EASE_OUT)
        editor.set_terms(["en", "ja"])
        editor.apply_locale()

        after = _chip_controls(editor)
        assert after[0] is existing
        assert after[1] is added
        assert all((chip.scale, chip.opacity) == (1.0, 1.0) for chip in after)

        editor.set_terms(["en", "ja", "ko"], animate_new=True)
        pending = _chip_controls(editor)[-1]
        mount = Mount(monkeypatch, pending, page)
        assert (pending.scale, pending.opacity) == (0.82, 0.0)
        editor.cancel_motion(update=False)
        assert (pending.scale, pending.opacity) == (1.0, 1.0)
        page.drain(0.08)
        assert mount.updates == 0
    finally:
        page.loop.close()
