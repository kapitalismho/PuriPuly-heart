from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.chatbox_format import (
    DEFAULT_CHATBOX_CUSTOM_FORMAT,
    DEFAULT_CHATBOX_SOURCE_FORMAT,
)
from puripuly_heart.ui.components.settings.chatbox_format_modal import ChatboxFormatModal
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.views.settings import SettingsView
from tests.helpers.osc_presentation import osc_control_presentation_state
from tests.helpers.settings_view import SettingsIntentRecorder

_CUSTOM = "[{translation}] {original}"


class DummyPage:
    def __init__(self) -> None:
        self.dialogs: list[object] = []

    def show_dialog(self, dialog: object) -> None:
        self.dialogs.append(dialog)

    def pop_dialog(self) -> object | None:
        return self.dialogs.pop() if self.dialogs else None


def _open(
    include_source: bool = True,
    source_format: str = DEFAULT_CHATBOX_SOURCE_FORMAT,
    custom_format: str = DEFAULT_CHATBOX_CUSTOM_FORMAT,
):
    selected: list[tuple[bool | None, str, str]] = []
    page = DummyPage()
    modal = ChatboxFormatModal(page, lambda *values: selected.append(values))
    modal.open(include_source, source_format, custom_format)
    return modal, selected, page


def _type(modal: ChatboxFormatModal, value: str) -> None:
    assert modal.format_field is not None
    modal.format_field.value = value
    modal._on_format_change()


def test_open_selects_mode_from_saved_settings_without_committing() -> None:
    for include_source, source_format, expected in (
        (False, _CUSTOM, "off"),
        (True, DEFAULT_CHATBOX_SOURCE_FORMAT, "on"),
        (True, _CUSTOM, "custom"),
    ):
        modal, selected, _page = _open(include_source, source_format)

        assert modal.mode == expected
        assert [mode for mode, card in modal.mode_cards.items() if card.selected] == [expected]
        modal._commit()
        assert selected == []


def test_preview_follows_mode() -> None:
    original = t("settings.chatbox_source.sample_original")
    translation = t("settings.chatbox_source.sample_translation")
    modal, _selected, _page = _open(False, _CUSTOM, _CUSTOM)
    assert modal.preview is not None and modal.format_field is not None

    assert modal.preview.value == translation
    assert modal.format_field.read_only

    modal.select("custom")
    assert modal.preview.value == f"[{translation}] {original}"
    assert not modal.format_field.read_only


def test_preset_selection_commits_and_closes() -> None:
    modal, selected, page = _open(False, DEFAULT_CHATBOX_SOURCE_FORMAT, _CUSTOM)

    modal.select("on")

    assert selected == [(True, DEFAULT_CHATBOX_SOURCE_FORMAT, _CUSTOM)]
    assert page.dialogs == []


def test_custom_starts_from_multiline_format_and_stays_open() -> None:
    modal, selected, page = _open()

    modal.select("custom")

    assert modal.format_field is not None
    assert modal.format_field.value == DEFAULT_CHATBOX_CUSTOM_FORMAT.replace("\\n", "\n")
    previous = t("settings.chatbox_source.sample_previous_translation")
    current = t("settings.chatbox_source.sample_translation")
    assert modal.preview is not None
    assert previous in modal.preview.value.splitlines()[0]
    assert modal.preview.value.splitlines()[-1] == current
    assert selected == [(True, DEFAULT_CHATBOX_CUSTOM_FORMAT, DEFAULT_CHATBOX_CUSTOM_FORMAT)]
    assert page.dialogs == [modal.dialog]


def test_edited_custom_format_commits_once_on_blur() -> None:
    modal, selected, _page = _open(True, DEFAULT_CHATBOX_CUSTOM_FORMAT)

    _type(modal, _CUSTOM)
    modal._commit()
    modal._commit()

    assert selected == [(None, _CUSTOM, _CUSTOM)]


def test_field_lines_are_saved_as_escaped_newlines() -> None:
    modal, selected, _page = _open(True, _CUSTOM)

    _type(modal, "{previous_translation}\r\n{original}\n{translation}")
    modal._commit()

    saved = "{previous_translation}\\n{original}\\n{translation}"
    assert selected == [(None, saved, saved)]


@pytest.mark.parametrize("action", ["on_submit", "on_blur", "on_dismiss", "reset"])
def test_saving_custom_format_preserves_source_mode_changed_by_osc(
    action: str, settings_events: SettingsIntentRecorder, tmp_path: Path
) -> None:
    initial = AppSettingsVNext()
    osc = replace(
        initial.intent.osc,
        chatbox_include_source=True,
        chatbox_source_format=_CUSTOM,
        chatbox_custom_format=_CUSTOM,
    )
    initial = replace(initial, intent=replace(initial.intent, osc=osc))
    view = SettingsView()
    settings_events.load(view, initial, config_path=tmp_path / "settings.json")
    modal = ChatboxFormatModal(DummyPage(), view._on_chatbox_format_committed)
    modal.open(True, _CUSTOM, _CUSTOM)

    osc_off = replace(
        initial, intent=replace(initial.intent, osc=replace(osc, chatbox_include_source=False))
    )
    settings_events.settings = osc_off
    view.project_osc_control_state(
        osc_control_presentation_state("PuriPuly_ChatboxSource", settings=osc_off)
    )

    if action == "reset":
        expected = DEFAULT_CHATBOX_CUSTOM_FORMAT
        modal.reset_custom_format()
    else:
        expected = "{original} | {translation}"
        _type(modal, expected)
        control = modal.dialog if action == "on_dismiss" else modal.format_field
        getattr(control, action)(None)

    osc = settings_events.settings.intent.osc
    assert osc.chatbox_include_source is False
    assert osc.chatbox_source_format == expected
    assert osc.chatbox_custom_format == expected
    assert view._chatbox_source_text.content.value == t("settings.chatbox_source.off")

    if action == "on_submit":
        modal.select("custom")
        assert settings_events.settings.intent.osc.chatbox_include_source is True


def test_invalid_custom_format_is_discarded_instead_of_saving_partial_edit() -> None:
    modal, selected, _page = _open(True, _CUSTOM)
    assert modal.format_field is not None and modal.format_error is not None

    _type(modal, "[{translation}")
    _type(modal, "{original}")
    assert modal.format_error.visible
    assert modal.format_error.value == t("settings.chatbox_source.format_invalid")

    modal._commit()

    assert selected == []
    assert modal.format_field.value == _CUSTOM
    assert not modal.format_error.visible

    _type(modal, "{original}")
    modal.select("off")

    assert selected == [(False, _CUSTOM, _CUSTOM)]


def test_switching_modes_keeps_custom_format() -> None:
    modal, selected, _page = _open(True, _CUSTOM)

    modal.select("off")
    modal.select("on")

    assert selected == [
        (False, _CUSTOM, _CUSTOM),
        (True, DEFAULT_CHATBOX_SOURCE_FORMAT, _CUSTOM),
    ]


def test_too_long_custom_format_explains_the_limit() -> None:
    modal, selected, _page = _open(True, _CUSTOM)

    _type(modal, "{translation}" + "x" * 120)

    assert modal.format_error is not None and modal.format_error.visible
    assert modal.format_error.value == t("settings.chatbox_source.format_too_long")
    modal._commit()
    assert selected == []


def test_reset_restores_default_custom_format_only_in_custom_mode() -> None:
    modal, selected, _page = _open(True, _CUSTOM, _CUSTOM)
    assert modal.reset_button is not None and modal.format_field is not None
    assert modal.reset_button.visible

    modal.reset_custom_format()

    assert modal.format_field.value == DEFAULT_CHATBOX_CUSTOM_FORMAT.replace("\\n", "\n")
    assert selected == [(None, DEFAULT_CHATBOX_CUSTOM_FORMAT, DEFAULT_CHATBOX_CUSTOM_FORMAT)]

    modal.select("on")
    assert not modal.reset_button.visible
    modal.reset_custom_format()
    assert selected[-1] == (True, DEFAULT_CHATBOX_SOURCE_FORMAT, DEFAULT_CHATBOX_CUSTOM_FORMAT)
