from __future__ import annotations

from puripuly_heart.core.chatbox_format import (
    DEFAULT_CHATBOX_SOURCE_FORMAT,
    TWO_LINE_CHATBOX_SOURCE_FORMAT,
)
from puripuly_heart.ui.components.settings.chatbox_format_modal import ChatboxFormatModal
from puripuly_heart.ui.theme import COLOR_ACTIVE_CONTROL, COLOR_WINDOW_BACKGROUND


class DummyPage:
    def __init__(self) -> None:
        self.dialogs: list[object] = []

    def show_dialog(self, dialog: object) -> None:
        self.dialogs.append(dialog)

    def pop_dialog(self) -> object | None:
        return self.dialogs.pop() if self.dialogs else None


def _open(include_source: bool = True, source_format: str = DEFAULT_CHATBOX_SOURCE_FORMAT):
    selected: list[tuple[bool, str]] = []
    modal = ChatboxFormatModal(DummyPage(), lambda *values: selected.append(values))
    modal.open(include_source, source_format)
    return modal, selected


def test_open_shows_current_format_and_mode_without_committing() -> None:
    modal, selected = _open(True, "{translation} | {original}")

    assert modal.format_field is not None
    assert modal.format_field.value == "{translation} | {original}"
    assert modal.mode_cards[True].bgcolor == COLOR_ACTIVE_CONTROL
    assert modal.mode_cards[False].bgcolor == COLOR_WINDOW_BACKGROUND
    assert modal.preview is not None
    assert " | " in modal.preview.value
    modal._commit()
    assert selected == []


def test_two_line_preset_commits_and_previews_line_break() -> None:
    modal, selected = _open()

    modal.use_preset(TWO_LINE_CHATBOX_SOURCE_FORMAT)

    assert selected == [(True, TWO_LINE_CHATBOX_SOURCE_FORMAT)]
    assert modal.preview is not None
    assert "\n" in modal.preview.value


def test_invalid_format_shows_error_and_keeps_last_valid_format() -> None:
    modal, selected = _open()
    assert modal.format_field is not None

    modal.format_field.value = "{original}"
    modal._on_format_change()
    modal._commit()

    assert modal.format_field.error_text
    assert selected == []

    modal.select(False)
    assert selected == [(False, DEFAULT_CHATBOX_SOURCE_FORMAT)]
    assert modal.mode_cards[False].bgcolor == COLOR_ACTIVE_CONTROL


def test_edited_format_commits_on_submit() -> None:
    modal, selected = _open()
    assert modal.format_field is not None

    modal.format_field.value = "{original} → {translation}"
    modal._on_format_change()
    modal._commit()
    modal._commit()

    assert modal.format_field.error_text is None
    assert selected == [(True, "{original} → {translation}")]
