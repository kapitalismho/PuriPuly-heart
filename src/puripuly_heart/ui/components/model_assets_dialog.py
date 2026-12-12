from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

import flet as ft
from puri_scroll import PuriScrollView

from puripuly_heart.app.services.model_assets import ModelAssetsError
from puripuly_heart.core.diagnostics import emit_failure, exception_diagnostics
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.ui.components.modal_kit import (
    CARD_HEIGHT,
    CARD_LABEL_SIZE,
    CARD_PADDING,
    CARD_RADIUS,
    CARD_SPACING,
    MODAL_COLUMN_SPACING,
    ModalCard,
    build_modal_dialog,
    build_modal_surface,
    build_section_header,
)
from puripuly_heart.ui.flet_runtime import is_control_mounted, update_control_if_mounted
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.motion import ENTER_FRAME_S, close_modal, show_modal
from puripuly_heart.ui.theme import COLOR_PRIMARY, COLOR_WARNING, COLOR_WINDOW_BACKGROUND

logger = logging.getLogger(__name__)

RENDER_INTERVAL_S = 0.25
_NOTICE_TEXT_SIZE = 18
_ERROR_KEYS = frozenset(
    {
        "connection_failed",
        "proxy_failed",
        "download_timeout",
        "disk_full",
        "checksum_failed",
        "file_size_mismatch",
        "missing_file",
        "model_in_use",
        "task_busy",
    }
)
_BUSY_STATUSES = frozenset({"downloading", "importing", "deleting"})

ModelAssetsRunTask = Callable[[Callable[[], Awaitable[None]]], object]


def _status_label(entry: object) -> str:
    status = str(getattr(entry, "status", "missing"))
    percent = getattr(entry, "progress_percent", None) or 0
    if status in {"downloading", "importing"}:
        return t(f"model_assets.status.{status}", percent=percent)
    return t(f"model_assets.status.{status}")


def _size_label(entry: object) -> str:
    size = int(getattr(entry, "size_bytes", 0) or 0)
    if size < 1024**3:
        return f"{size / 1024**2:.1f} MB"
    return f"{size / 1024**3:.1f} GB"


def _failure_label(entry: object) -> str | None:
    code = getattr(entry, "failure_code", None)
    if not code:
        return None
    return t("model_assets.error." + (code if code in _ERROR_KEYS else "download_failed"))


class ModelAssetsDialog:
    """Two-column model manager: models on the left, actions for the selection on the right."""

    def __init__(
        self,
        page: ft.Page,
        application,
        run_task: ModelAssetsRunTask,
        *,
        picker_factory: Callable[[], object] = ft.FilePicker,
    ) -> None:
        self.page = page
        self.application = application
        self.run_task = run_task
        self._picker_factory = picker_factory
        self._picker = None
        self._selected: str | None = None
        self._confirm_delete: str | None = None
        self._scroll_revision = 0
        self._is_open = False
        self._dialog: ft.AlertDialog | None = None
        self._content: ft.Container | None = None
        self._model_list: PuriScrollView | None = None
        self._pending_reveal: tuple[str, bool, int] | None = None
        self._scroll_draining_for: PuriScrollView | None = None
        self._cards: dict[str, ModalCard] = {}
        self._actions = ft.Column(
            spacing=CARD_SPACING,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )
        self._failure = ft.Text(
            "",
            size=_NOTICE_TEXT_SIZE,
            weight=ft.FontWeight.BOLD,
            color=COLOR_WARNING,
            text_align=ft.TextAlign.CENTER,
            visible=False,
        )
        self._progress_text: ft.Text | None = None
        self._action_signature: tuple | None = None
        self.failure_diagnostics: ErrorDiagnostics | None = None
        self.secondary_diagnostics: tuple[ErrorDiagnostics, ...] = ()

    def _retain_failure(self, operation: str, error: Exception) -> None:
        if isinstance(error, ModelAssetsError):
            if error.failure_code == "cancelled":
                return
            diagnostics = getattr(error, "failure_diagnostics", None)
            if isinstance(diagnostics, ErrorDiagnostics):
                self.failure_diagnostics = diagnostics
                self.secondary_diagnostics = error.secondary_diagnostics
                return
        diagnostics = exception_diagnostics(
            error,
            component="ui_model_assets",
            operation=operation,
            code="model_assets_ui_failed",
        )
        self.failure_diagnostics = diagnostics
        self.secondary_diagnostics = ()
        emit_failure(
            logger, diagnostics, severity="warning", disposition="degraded", stage=operation
        )

    @property
    def dialog(self) -> ft.AlertDialog | None:
        return self._dialog

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def selected_model_id(self) -> str | None:
        return self._selected

    def open(self, model_id: str | None = None) -> None:
        if self._is_open:
            if model_id is not None:
                self.select(model_id)
            return
        entries = self.application.model_asset_entries()
        if model_id is not None:
            self._selected = model_id
        if self._selected is None and entries:
            self._selected = next(
                (entry.model_id for entry in entries if entry.status in _BUSY_STATUSES),
                entries[0].model_id,
            )
        self._confirm_delete = None
        self._action_signature = None
        dialog = self._build_dialog(entries)
        self._dialog = dialog
        self._is_open = True
        self.render()
        show_modal(self.page, dialog)
        self._queue_reveal(entering=True)

        async def refresh_and_watch() -> None:
            await self._refresh_and_watch(dialog)

        self.run_task(refresh_and_watch)

    def close(self) -> None:
        if not self._is_open:
            return
        self._stop_watching()
        close_modal(self.page, self._dialog)

    def select(self, model_id: str) -> None:
        if self._selected == model_id:
            return
        self._confirm_delete = None
        self._selected = model_id
        self.render()
        if self._is_open:
            self._queue_reveal()

    def render(self) -> None:
        entries = {entry.model_id: entry for entry in self.application.model_asset_entries()}
        busy = any(entry.status in _BUSY_STATUSES for entry in entries.values())
        for model_id, card in self._cards.items():
            entry = entries.get(model_id)
            if entry is None:
                continue
            card.set_detail(f"{_size_label(entry)} ({_status_label(entry)})")
            selected = model_id == self._selected
            if card.selected != selected:
                card.set_state(selected=selected)
        entry = entries.get(self._selected) if self._selected else None
        if entry is not None:
            self._render_actions(entry, busy)
        if self._content is not None:
            update_control_if_mounted(self._content)

    def _render_actions(self, entry: object, busy: bool) -> None:
        status = entry.status
        failure = _failure_label(entry)
        self._failure.value = failure or ""
        self._failure.visible = failure is not None and status not in _BUSY_STATUSES
        signature = (
            entry.model_id,
            status,
            busy,
            self._confirm_delete == entry.model_id,
        )
        if signature == self._action_signature:
            if self._progress_text is not None:
                self._progress_text.value = _status_label(entry)
            return
        self._action_signature = signature
        self._progress_text = None
        controls: list[ft.Control] = []
        if status in _BUSY_STATUSES:
            self._progress_text = ft.Text(
                _status_label(entry),
                size=CARD_LABEL_SIZE,
                weight=ft.FontWeight.BOLD,
                color=COLOR_PRIMARY,
                text_align=ft.TextAlign.CENTER,
                max_lines=1,
            )
            controls.append(
                ft.Container(
                    content=self._progress_text,
                    height=CARD_HEIGHT,
                    padding=ft.Padding.symmetric(horizontal=CARD_PADDING),
                    alignment=ft.Alignment.CENTER,
                    bgcolor=COLOR_WINDOW_BACKGROUND,
                    border_radius=CARD_RADIUS,
                )
            )
            if status != "deleting":
                controls.append(
                    ModalCard(t("model_assets.action.cancel"), on_click=self._on_cancel)
                )
        else:
            enabled = not busy
            controls.append(
                ModalCard(
                    t(
                        "model_assets.action.redownload"
                        if status == "installed"
                        else "model_assets.action.download"
                    ),
                    on_click=self._on_download,
                    enabled=enabled,
                )
            )
            if entry.importable:
                controls.append(
                    ModalCard(
                        t("model_assets.action.import"),
                        on_click=self._on_import,
                        enabled=enabled,
                    )
                )
            if status in {"installed", "invalid"}:
                confirming = self._confirm_delete == entry.model_id
                controls.append(
                    ModalCard(
                        t(
                            "model_assets.action.delete_confirm"
                            if confirming
                            else "model_assets.action.delete"
                        ),
                        on_click=self._on_delete,
                        selected=confirming,
                        enabled=enabled,
                    )
                )
        self._actions.controls = controls

    def _build_dialog(self, entries) -> ft.AlertDialog:
        self._cards = {}
        items: list[ft.Control] = []
        for purpose in dict.fromkeys(entry.purpose for entry in entries):
            items.append(build_section_header(t("model_assets.group." + purpose)))
            for entry in (item for item in entries if item.purpose == purpose):
                card = ModalCard(
                    entry.name,
                    on_click=lambda model_id=entry.model_id: self.select(model_id),
                    detail="",
                    selected=entry.model_id == self._selected,
                )
                card.key = ft.ScrollKey(entry.model_id)
                self._cards[entry.model_id] = card
                items.append(card)
        model_list = PuriScrollView(
            content=ft.Container(
                content=ft.Column(
                    controls=items,
                    spacing=CARD_SPACING,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
                padding=ft.Padding.only(right=8, bottom=12),
            ),
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )
        self._model_list = model_list
        actions = ft.Column(
            controls=[build_section_header(" "), self._actions, self._failure],
            spacing=CARD_SPACING,
            expand=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )
        self._content = build_modal_surface(
            t("settings.model_assets"),
            ft.Row(
                controls=[model_list, actions],
                spacing=MODAL_COLUMN_SPACING,
                vertical_alignment=ft.CrossAxisAlignment.START,
                expand=True,
            ),
        )
        return build_modal_dialog(
            self._content,
            semantics_label=t("settings.model_assets"),
            on_dismiss=self._handle_dismiss,
        )

    def _handle_dismiss(self, event: ft.ControlEvent) -> None:
        if event.control is self._dialog:
            self._stop_watching()

    def _stop_watching(self) -> None:
        self._is_open = False
        self._pending_reveal = None
        self._scroll_draining_for = None

    async def _refresh_and_watch(self, dialog: ft.AlertDialog) -> None:
        if not self._is_open or self._dialog is not dialog:
            return
        try:
            await self.application.refresh_model_assets()
        except Exception as exc:
            self._retain_failure("refresh", exc)
        while self._is_open and self._dialog is dialog:
            self.render()
            await asyncio.sleep(RENDER_INTERVAL_S)

    def _queue_reveal(self, *, entering: bool = False) -> None:
        model_list = self._model_list
        model_id = self._selected
        if model_list is None or model_id is None or model_id not in self._cards:
            return
        self._scroll_revision += 1
        self._pending_reveal = (model_id, entering, self._scroll_revision)
        if self._scroll_draining_for is model_list:
            return
        self._scroll_draining_for = model_list

        async def drain_reveals() -> None:
            try:
                while self._scroll_draining_for is model_list and self._pending_reveal:
                    request = self._pending_reveal
                    self._pending_reveal = None
                    await self._reveal(model_list, *request)
            finally:
                if self._scroll_draining_for is model_list:
                    self._scroll_draining_for = None

        self.run_task(drain_reveals)

    async def _reveal(
        self, model_list: PuriScrollView, model_id: str, entering: bool, revision: int
    ) -> None:
        def is_current() -> bool:
            return (
                self._scroll_draining_for is model_list
                and self._scroll_revision == revision
                and is_control_mounted(model_list)
            )

        if entering:
            await asyncio.sleep(ENTER_FRAME_S)
        if not is_current():
            return
        try:
            if not entering:
                await model_list.scroll_to(delta=0, duration=0)
                if not is_current():
                    return
            await model_list.scroll_to(
                scroll_key=ft.ScrollKey(model_id),
                duration=220,
                curve=ft.AnimationCurve.EASE_OUT_CUBIC,
            )
        except Exception as exc:
            if is_current():
                self._retain_failure("model_list_scroll", exc)

    def _on_download(self) -> None:
        model_id = self._selected
        if model_id is None:
            return
        self._confirm_delete = None
        self._run(lambda: self.application.download_model_asset(model_id))

    def _on_cancel(self) -> None:
        model_id = self._selected
        if model_id is not None:
            self._run(lambda: self.application.cancel_model_asset(model_id))

    def _on_delete(self) -> None:
        model_id = self._selected
        if model_id is None:
            return
        if self._confirm_delete != model_id:
            self._confirm_delete = model_id
            self.render()
            return
        self._confirm_delete = None
        self._run(lambda: self.application.delete_model_asset(model_id))

    def _on_import(self) -> None:
        model_id = self._selected
        if model_id is None:
            return
        self._confirm_delete = None

        async def choose() -> None:
            if self._picker is None:
                self._picker = self._picker_factory()
            directory = await self._picker.get_directory_path()
            if directory:
                await self.application.import_model_asset(model_id, Path(directory))

        self._run(choose)

    def _run(self, operation: Callable[[], Awaitable[object]]) -> None:
        async def task() -> None:
            try:
                await operation()
            except Exception as exc:
                self._retain_failure("asset_operation", exc)
            finally:
                if self._is_open:
                    self.render()

        self.run_task(task)
        self.render()


__all__ = ["ModelAssetsDialog"]
