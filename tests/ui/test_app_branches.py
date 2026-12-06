from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from dataclasses import replace
from datetime import datetime as real_datetime
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("flet")

import flet as ft

import puripuly_heart.ui.app as app_module
from puripuly_heart.app.adapters.settings_vnext_canonical_persistence import (
    SettingsVNextCanonicalPersistenceAdapter,
)
from puripuly_heart.app.adapters.ui_runtime import UiProviderRuntimeAdapter
from puripuly_heart.app.ports.chatgpt_account import (
    ChatGptAccountSnapshot,
    ChatGptConnectResult,
)
from puripuly_heart.app.ports.provider_verifier import ProviderCredentialVerificationOutcome
from puripuly_heart.app.ports.settings_view import (
    OpenRouterPkceTarget,
    OverlaySettingsSnapshot,
    PromptApplyIntent,
)
from puripuly_heart.app.ports.ui_models import OverlayPeerPresentationState
from puripuly_heart.app.services.application_shutdown import (
    application_shutdown_callback,
)
from puripuly_heart.app.services.canonical_settings_persistence import (
    SettingsOwner,
    materialize_canonical_translation_settings,
)
from puripuly_heart.app.services.http_extension_registry import HttpExtensionRegistryService
from puripuly_heart.app.services.telemetry_reporting import APP_ACTIVE_DAY_RETRY_DELAY_S
from puripuly_heart.app.services.translation_enable import (
    ManagedTranslationPreparation,
    TranslationEnableOwner,
    TranslationEnableState,
)
from puripuly_heart.app.services.ui_application import UiApplicationBoundary
from puripuly_heart.composition.ui_application import compose_ui_application
from puripuly_heart.config.provider_values import (
    OpenRouterCredentialSource,
    OpenRouterLLMModel,
    OpenRouterSelectionAlias,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import TranslationConnection, TranslationModel
from puripuly_heart.core.http_extensions import HttpExtensionRegistry
from puripuly_heart.core.lifecycle import (
    SHUTDOWN_PHASE_CLOSE_LOGGING_DIAGNOSTICS,
    SHUTDOWN_PHASE_CLOSE_PROVIDERS_OUTPUT_ADAPTERS,
)
from puripuly_heart.core.openrouter_routing import OpenRouterProviderRouting
from puripuly_heart.core.runtime_logging import SessionRuntimeLoggingService, configure_main_logging
from puripuly_heart.ui import i18n as i18n_module
from puripuly_heart.ui.app import TranslatorApp, _check_and_notify_update
from puripuly_heart.ui.components.power_button import PowerButton
from puripuly_heart.ui.components.title_bar import TitleBar
from puripuly_heart.ui.foundation.window_appearance import load_dark_mode
from puripuly_heart.ui.i18n import set_locale, t, t_for_locale
from puripuly_heart.ui.presentation_adapter import FletUiPresentationAdapter
from puripuly_heart.ui.theme import COLOR_WINDOW_BACKGROUND, WINDOWS_THEME_SUPPORTED
from tests.helpers.ui_application import compose_test_ui_application_boundary


def _vnext(
    *,
    llm: str | None = None,
    model: str | None = None,
    connection: str | None = None,
    openrouter_source: str | None = None,
    openrouter_alias: str | None = None,
    openrouter_model: str | None = None,
    openrouter_routing: str | None = None,
    connection_history: dict[str, str] | None = None,
    telemetry_last_sent: str | None = None,
    overlay_pos_x: int | float | None = None,
    overlay_pos_y: int | float | None = None,
    target_language: str | None = None,
) -> AppSettingsVNext:
    current = AppSettingsVNext()
    translation = current.intent.translation
    if llm == "openai":
        model = model or "gpt_6_luna"
        connection = connection or "official_byok"
    elif llm == "local_llm":
        model = model or "local_llm"
        connection = connection or "ollama"
    elif llm == "openrouter":
        if openrouter_source == "managed":
            model = model or "gemma4_26b_31b"
            connection = connection or "managed"
        else:
            model = model or "gemma4_26b_31b"
            connection = connection or "openrouter"
    if model is not None or connection is not None:
        translation = replace(
            translation,
            model=model or translation.model,
            connection=connection or translation.connection,
        )
    if openrouter_source is not None:
        translation = replace(translation, openrouter_selected_source=openrouter_source)
    if openrouter_alias is not None:
        translation = replace(translation, openrouter_selection_alias=openrouter_alias)
    if openrouter_model is not None:
        translation = replace(translation, openrouter_model=openrouter_model)
    if openrouter_routing is not None:
        translation = replace(translation, openrouter_provider_routing=openrouter_routing)
    if connection_history is not None:
        translation = replace(translation, connection_history=connection_history)
    languages = current.intent.languages
    if target_language is not None:
        languages = replace(languages, target_language=target_language)
    overlay = current.intent.overlay
    if overlay_pos_x is not None or overlay_pos_y is not None:
        overlay = replace(
            overlay,
            desktop_flet=replace(
                overlay.desktop_flet,
                position=replace(
                    overlay.desktop_flet.position,
                    x=overlay.desktop_flet.position.x if overlay_pos_x is None else overlay_pos_x,
                    y=overlay.desktop_flet.position.y if overlay_pos_y is None else overlay_pos_y,
                ),
            ),
        )
    state = current.state
    if telemetry_last_sent is not None:
        state = replace(
            state,
            telemetry=replace(state.telemetry, last_sent_date_utc=telemetry_last_sent),
        )
    current = replace(
        current,
        intent=replace(
            current.intent,
            translation=translation,
            languages=languages,
            overlay=overlay,
        ),
        state=state,
    )
    return materialize_canonical_translation_settings(current)


def _byok_pkce_target(settings: AppSettingsVNext) -> OpenRouterPkceTarget | None:
    owner = SettingsOwner(
        path=Path("settings.json"),
        persistence=SettingsVNextCanonicalPersistenceAdapter(),
        canonical=settings,
    )
    provider = UiProviderRuntimeAdapter(
        settings=owner,
        provider_application=None,
        gpu=None,
        managed=None,
        credential_verification=None,
        provider_settings=None,
        build_byok_target_settings=owner.build_managed_openrouter_byok_target,
    )
    return provider.build_managed_openrouter_byok_target()


def _application_boundary_with_stop(backend: object) -> UiApplicationBoundary:
    boundary = compose_test_ui_application_boundary(backend)
    boundary.register_application_shutdown_callbacks(
        (
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_CLOSE_PROVIDERS_OUTPUT_ADAPTERS,
                owner_name="ApplicationTestRuntime",
                callback_name="stop",
                callback=backend.stop,
            ),
        )
    )
    return boundary


class DummyPage:
    def __init__(self) -> None:
        async def destroy_window() -> None:
            self.window.destroy_calls += 1

        self.opened: list[object] = []

        async def wait_until_ready_to_show() -> None:
            return None

        async def center_window() -> None:
            self.window.center_calls += 1

        self.closed: list[object] = []
        self.tasks: list[object] = []
        self.title: str = ""
        self.theme = None
        self.updated = 0
        self.theme_mode = None
        self.bgcolor = None
        self.padding = None
        self.added: list[object] = []
        self.visibility_updates: list[bool] = []
        self.window = SimpleNamespace(
            frameless=False,
            resizable=False,
            maximizable=True,
            width=0,
            height=0,
            min_width=0,
            max_width=0,
            min_height=0,
            max_height=0,
            prevent_close=False,
            on_event=None,
            destroy_calls=0,
            destroy=destroy_window,
            icon="",
            center_calls=0,
            visible=False,
            center=center_window,
            wait_until_ready_to_show=wait_until_ready_to_show,
        )
        self.dialog = None

    def show_dialog(self, control) -> None:
        if hasattr(control, "open"):
            control.open = True
        self.opened.append(control)
        self.dialog = control

    def pop_dialog(self):
        control = self.dialog
        if control is None:
            return None
        if hasattr(control, "open"):
            control.open = False
        self.closed.append(control)
        self.dialog = None
        return control

    def run_task(self, coro_fn) -> Future:
        handle = Future()

        async def run():
            try:
                return await coro_fn()
            finally:
                if not handle.done():
                    handle.set_result(None)

        self.tasks.append(run)
        return handle

    def update(self) -> None:
        self.updated += 1
        self.visibility_updates.append(self.window.visible)

    def add(self, control) -> None:
        self.added.append(control)


class DummyContent:
    def __init__(self, content=None) -> None:
        self.content = content
        self.update_calls = 0

    def update(self) -> None:
        self.update_calls += 1


class InlineAudioTestSettingsView:
    def __init__(self) -> None:
        self.applied: list[tuple[str, float]] = []

    def vad_thresholds(self) -> dict[str, float]:
        return {"self": 0.4, "peer": 0.55}

    def apply_vad_threshold(self, channel: str, value: float) -> None:
        self.applied.append((channel, value))


class RuntimeLoggingController:
    def __init__(self) -> None:
        self.basic_messages: list[str] = []
        self.detailed_messages: list[str] = []

    def log_basic(self, message: str, *, level: int = app_module.logging.INFO) -> None:
        _ = level
        self.basic_messages.append(message)

    def log_diagnostic(self, message: str, *, level: int = app_module.logging.INFO) -> None:
        _ = level
        self.detailed_messages.append(message)


def _iter_control_tree(control):
    if control is None:
        return
    yield control
    for attr in ("title", "content", "icon"):
        child = getattr(control, attr, None)
        if child is not None and not isinstance(child, str):
            yield from _iter_control_tree(child)
    for attr in ("controls", "actions"):
        for child in getattr(control, attr, None) or []:
            yield from _iter_control_tree(child)


def _dialog_text_values(dialog) -> list[str]:
    return [
        node.value
        for node in _iter_control_tree(dialog)
        if isinstance(node, ft.Text) and node.value
    ]


class FakeTelemetryApplication:
    def __init__(self, settings: AppSettingsVNext) -> None:
        self.settings = settings
        self.applied: list[bool] = []
        self.active_day_results: list[object] = []
        self.active_day_dates: list[str] = []

    async def apply_telemetry_enabled(self, enabled: bool) -> None:
        self.applied.append(enabled)
        if enabled is False:
            self.settings = replace(
                self.settings,
                intent=replace(
                    self.settings.intent,
                    telemetry=replace(self.settings.intent.telemetry, enabled=False),
                ),
                state=replace(
                    self.settings.state,
                    telemetry=replace(
                        self.settings.state.telemetry,
                        anonymous_id=None,
                        last_sent_date_utc=None,
                    ),
                ),
            )

    def settings_general_snapshot(self):
        return SimpleNamespace(telemetry_enabled=self.settings.intent.telemetry.enabled)

    async def record_app_active_day(self, active_date_utc: str) -> object:
        self.active_day_dates.append(active_date_utc)
        if self.active_day_results:
            return self.active_day_results.pop(0)
        return SimpleNamespace(status="sent")


def _make_telemetry_owner(
    application: FakeTelemetryApplication,
    *,
    queued: list | None = None,
    background: list | None = None,
    clock=None,
    sleep=None,
    shutting_down: bool = False,
    synced: list | None = None,
):
    from puripuly_heart.app.services.telemetry_reporting import TelemetryReportingOwner

    return TelemetryReportingOwner(
        application,
        run_background=(
            background.append if background is not None else (lambda coroutine, *args: None)
        ),
        queue_settings_mutation=(
            queued.append if queued is not None else (lambda task_factory: None)
        ),
        is_shutting_down=lambda: shutting_down,
        sync_telemetry=synced.append if synced is not None else None,
        clock=clock,
        sleep=sleep,
    )


def test_telemetry_enabled_choice_persists_and_syncs_settings_view() -> None:
    settings = _vnext(telemetry_last_sent="2026-07-01")
    application = FakeTelemetryApplication(settings)
    synced: list[object] = []
    tasks: list[object] = []
    owner = _make_telemetry_owner(application, background=tasks, synced=synced)

    owner.apply_telemetry_enabled(False)
    assert len(tasks) == 1
    asyncio.run(tasks.pop(0)())
    assert application.applied == [False]
    assert application.settings.intent.telemetry.enabled is False
    assert application.settings.state.telemetry.anonymous_id is None
    assert application.settings.state.telemetry.last_sent_date_utc is None
    assert synced[-1].telemetry_enabled is False

    owner.apply_telemetry_enabled(True)
    asyncio.run(tasks.pop(0)())
    assert application.applied == [False, True]


def test_telemetry_setting_action_does_not_send() -> None:
    application = FakeTelemetryApplication(AppSettingsVNext())
    tasks: list[object] = []
    owner = _make_telemetry_owner(application, background=tasks)

    owner.apply_telemetry_enabled(False)

    assert len(tasks) == 1
    assert application.active_day_dates == []


def test_app_active_day_report_captures_utc_date_before_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    application = FakeTelemetryApplication(AppSettingsVNext())
    queued: list[object] = []

    class CapturedDateTime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return real_datetime.fromisoformat("2026-07-03T23:59:59+00:00")

    owner = _make_telemetry_owner(application, queued=queued, clock=CapturedDateTime.now)
    owner.schedule_app_active_day_report()

    assert len(queued) == 1
    asyncio.run(queued.pop(0)())
    assert application.active_day_dates == ["2026-07-03"]


def test_app_active_day_report_retries_once_after_60_seconds_on_same_utc_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    application = FakeTelemetryApplication(AppSettingsVNext())
    application.active_day_results = [
        SimpleNamespace(status="send_failed"),
        SimpleNamespace(status="sent"),
    ]
    queued: list[object] = []
    background: list[object] = []
    sleeps: list[float] = []

    class CapturedDateTime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return real_datetime.fromisoformat("2026-07-03T12:00:00+00:00")

    async def fake_sleep(delay_s: float) -> None:
        sleeps.append(delay_s)

    owner = _make_telemetry_owner(
        application,
        queued=queued,
        background=background,
        clock=CapturedDateTime.now,
        sleep=fake_sleep,
    )
    owner.schedule_app_active_day_report()
    asyncio.run(queued.pop(0)())

    assert application.active_day_dates == ["2026-07-03"]
    assert len(background) == 1
    asyncio.run(background.pop(0)())
    assert len(queued) == 1
    asyncio.run(queued.pop(0)())

    assert application.active_day_dates == ["2026-07-03", "2026-07-03"]
    assert sleeps == [APP_ACTIVE_DAY_RETRY_DELAY_S]


def test_app_active_day_report_does_not_retry_after_utc_date_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    application = FakeTelemetryApplication(AppSettingsVNext())
    application.active_day_results = [SimpleNamespace(status="send_failed")]
    queued: list[object] = []
    background: list[object] = []
    now_values = iter(
        (
            real_datetime.fromisoformat("2026-07-03T23:59:59+00:00"),
            real_datetime.fromisoformat("2026-07-04T00:00:01+00:00"),
        )
    )

    class CapturedDateTime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return next(now_values)

    async def fake_sleep(delay_s: float) -> None:
        assert delay_s == APP_ACTIVE_DAY_RETRY_DELAY_S

    owner = _make_telemetry_owner(
        application,
        queued=queued,
        background=background,
        clock=CapturedDateTime.now,
        sleep=fake_sleep,
    )
    owner.schedule_app_active_day_report()
    asyncio.run(queued.pop(0)())
    asyncio.run(background.pop(0)())

    assert application.active_day_dates == ["2026-07-03"]
    assert queued == []


def test_app_active_day_report_does_not_retry_when_queue_crosses_utc_midnight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    application = FakeTelemetryApplication(AppSettingsVNext())
    application.active_day_results = [SimpleNamespace(status="send_failed")]
    queued: list[object] = []
    background: list[object] = []
    now_values = iter(
        (
            real_datetime.fromisoformat("2026-07-03T23:59:58+00:00"),
            real_datetime.fromisoformat("2026-07-03T23:59:59+00:00"),
            real_datetime.fromisoformat("2026-07-04T00:00:01+00:00"),
        )
    )

    class CapturedDateTime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return next(now_values)

    async def fake_sleep(delay_s: float) -> None:
        assert delay_s == APP_ACTIVE_DAY_RETRY_DELAY_S

    owner = _make_telemetry_owner(
        application,
        queued=queued,
        background=background,
        clock=CapturedDateTime.now,
        sleep=fake_sleep,
    )
    owner.schedule_app_active_day_report()
    asyncio.run(queued.pop(0)())
    asyncio.run(background.pop(0)())

    assert len(queued) == 1
    asyncio.run(queued.pop(0)())
    assert application.active_day_dates == ["2026-07-03"]


@pytest.mark.asyncio
async def test_app_active_day_retry_does_not_block_settings_mutation_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    application = FakeTelemetryApplication(AppSettingsVNext())
    application.active_day_results = [
        SimpleNamespace(status="send_failed"),
        SimpleNamespace(status="sent"),
    ]
    retry_recorded = asyncio.Event()
    original_record = application.record_app_active_day

    async def record_app_active_day(active_date_utc: str) -> object:
        result = await original_record(active_date_utc)
        if len(application.active_day_dates) == 2:
            retry_recorded.set()
        return result

    application.record_app_active_day = record_app_active_day

    from puripuly_heart.app.services.telemetry_reporting import TelemetryReportingOwner

    queue: list[Callable[[], Awaitable[None]]] = []
    worker_active = False
    retry_sleep_started = asyncio.Event()
    release_retry_sleep = asyncio.Event()
    later_mutation_ran = asyncio.Event()
    tasks: list[asyncio.Task[None]] = []

    def run_background(coroutine_factory, *args):
        task = asyncio.create_task(coroutine_factory(*args))
        tasks.append(task)
        return task

    async def queue_worker() -> None:
        nonlocal worker_active
        try:
            while queue:
                next_task = queue.pop(0)
                await next_task()
        finally:
            worker_active = False

    def queue_settings_mutation(task_factory) -> None:
        nonlocal worker_active
        queue.append(task_factory)
        if worker_active:
            return
        worker_active = True
        tasks.append(asyncio.create_task(queue_worker()))

    async def fake_sleep(delay_s: float) -> None:
        assert delay_s == APP_ACTIVE_DAY_RETRY_DELAY_S
        retry_sleep_started.set()
        await release_retry_sleep.wait()

    async def later_settings_mutation() -> None:
        later_mutation_ran.set()

    now_values = iter(
        (
            real_datetime.fromisoformat("2026-07-03T12:00:00+00:00"),
            real_datetime.fromisoformat("2026-07-03T12:00:00+00:00"),
            real_datetime.fromisoformat("2026-07-03T12:00:00+00:00"),
        )
    )

    class CapturedDateTime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return next(now_values)

    owner = TelemetryReportingOwner(
        application,
        run_background=run_background,
        queue_settings_mutation=queue_settings_mutation,
        sleep=fake_sleep,
        clock=CapturedDateTime.now,
    )
    owner.schedule_app_active_day_report()
    queue_settings_mutation(later_settings_mutation)

    await asyncio.wait_for(retry_sleep_started.wait(), timeout=1)
    await asyncio.wait_for(later_mutation_ran.wait(), timeout=1)
    assert application.active_day_dates == ["2026-07-03"]

    release_retry_sleep.set()
    await asyncio.wait_for(retry_recorded.wait(), timeout=1)
    await asyncio.gather(*tasks)

    assert application.active_day_dates == ["2026-07-03", "2026-07-03"]
    assert owner._retry_task_handle is None


@pytest.mark.asyncio
async def test_close_after_launch_tasks_cancels_app_active_day_retry() -> None:
    from puripuly_heart.app.services.telemetry_reporting import TelemetryReportingOwner

    application = FakeTelemetryApplication(AppSettingsVNext())
    retry_started = asyncio.Event()
    retry_cancelled = asyncio.Event()

    async def retry_task() -> None:
        retry_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            retry_cancelled.set()

    owner = TelemetryReportingOwner(
        application,
        run_background=lambda coroutine, *args: asyncio.create_task(coroutine()),
        queue_settings_mutation=lambda task_factory: None,
    )
    handle = asyncio.create_task(retry_task())
    owner._retry_task_handle = handle
    await retry_started.wait()
    await owner.cancel_retry()

    assert handle.cancelled()
    assert retry_cancelled.is_set()
    assert owner._retry_task_handle is None


@pytest.mark.asyncio
async def test_close_after_launch_cancels_existing_telemetry_retry_only() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    cancelled: list[bool] = []

    class _Owner:
        async def cancel_retry(self) -> None:
            cancelled.append(True)

    app._telemetry_reporting = _Owner()
    app._github_star_prompt_launch_pending = True

    async def _close_handle(_name: str) -> None:
        return None

    app._close_ui_task_handle = _close_handle  # type: ignore[method-assign]
    await app._close_after_launch_ui_tasks()
    assert cancelled == [True]
    assert app._github_star_prompt_launch_pending is False


@pytest.mark.asyncio
async def test_close_after_launch_skips_telemetry_cancel_when_owner_absent() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app._github_star_prompt_launch_pending = True

    async def _close_handle(_name: str) -> None:
        return None

    app._close_ui_task_handle = _close_handle  # type: ignore[method-assign]
    await app._close_after_launch_ui_tasks()
    assert getattr(app, "_telemetry_reporting", None) is None
    assert app._github_star_prompt_launch_pending is False


class ConstructionDummyController:
    def __init__(self, page, app, config_path):
        self.page = page
        self.app = app
        self.config_path = config_path
        self.settings = None
        self.basic_messages: list[str] = []
        self.detailed_messages: list[str] = []
        self.start_calls = 0
        self.window_visible_at_start: bool | None = None

    async def start(self) -> None:
        self.window_visible_at_start = self.app._app.page.window.visible
        self.start_calls += 1

    def log_basic(self, message: str, *, level: int = app_module.logging.INFO) -> None:
        _ = level
        self.basic_messages.append(message)

    def log_diagnostic(self, message: str, *, level: int = app_module.logging.INFO) -> None:
        _ = level
        self.detailed_messages.append(message)

    def cycle_debug_capture_fault_profile(self) -> str:
        self.capture_fault_cycled = True
        return "capture_attenuate_40db"

    def cycle_debug_stt_fault_profile(self) -> str:
        self.stt_fault_cycled = True
        return "stt_input_low_snr_vad_pass"

    def clear_debug_audio_fault_profiles(self) -> None:
        self.audio_faults_cleared = True

    def toggle_debug_photo_limited(self) -> bool:
        self.photo_limited = not getattr(self, "photo_limited", False)
        return self.photo_limited

    def _save_settings(self) -> None:
        return None

    def persist_settings(self) -> None:
        return None

    async def install_selected_gpu_model_if_needed(self) -> bool:
        return False


class ConstructionDummyDashboardView(ft.Container):
    def __init__(self) -> None:
        super().__init__()
        self.on_send_message = None
        self.on_toggle_translation = None
        self.on_toggle_stt = None
        self.on_toggle_overlay = None
        self.on_toggle_peer_translation = None
        self.on_language_change = None
        self.overlay_peer_contract = None

    def bind_dashboard_intents(self, *, translation, capture) -> None:
        self.on_send_message = translation.submit_message
        self.on_toggle_translation = translation.toggle_translation
        self.on_language_change = translation.change_language
        self.on_message_input_activity = translation.report_input_activity
        self.on_toggle_stt = capture.toggle_self_capture
        self.on_toggle_peer_translation = capture.toggle_peer_capture
        self.on_toggle_overlay = capture.toggle_overlay
        self.on_retry_peer_process_capture = capture.retry_peer_process_capture
        self.on_gpu_notice_action = capture.run_gpu_notice_action
        self.on_managed_gemma_notice_action = capture.run_managed_gemma_notice_action

    def set_overlay_peer_contract(self, contract) -> None:
        self.overlay_peer_contract = contract

    def apply_locale(self) -> None:
        return None


class ConstructionDummySettingsView(ft.Container):
    def bind_verification_completion(self, callback):
        return frozenset()

    def __init__(self, *, http_extension_registry=None) -> None:
        super().__init__()
        self.on_settings_changed = None
        self.on_prompt_apply_settings = None
        self.on_providers_changed = None
        self.on_start_audio_test = None
        self.on_request_openrouter_pkce = None
        self.on_verify_api_key = None
        self.on_secret_cleared = None
        self.on_local_llm_secret_changed = None
        self.on_desktop_overlay_lock_change = None
        self.on_desktop_overlay_size_change = None
        self.on_desktop_overlay_recovery_action = None
        self.on_desktop_overlay_position_reset = None
        self.show_snackbar = None
        self.overlay_peer_contract = None
        self.has_provider_changes = False
        self.has_pending_prompt_changes = False
        self.synced_desktop_settings: list[OverlaySettingsSnapshot] = []

    def bind_settings_intents(self, *, surface, provider, general, prompt, overlay) -> None:
        self.on_settings_changed = surface.settings_changed
        self.show_snackbar = surface.show_snackbar
        if surface.runtime_log_basic is not None:
            self.runtime_log_basic = surface.runtime_log_basic
        self.on_providers_changed = provider.providers_changed
        self.on_request_openrouter_pkce = provider.request_openrouter_pkce
        self.on_verify_api_key = provider.verify_api_key
        self.on_provider_secret_change = provider.provider_secret_change
        self.on_secret_cleared = provider.secret_cleared
        self.on_local_llm_secret_changed = provider.local_llm_secret_changed
        self.on_gpu_discovery_requested = provider.gpu_discovery_requested
        self.on_start_audio_test = general.start_audio_test
        self.on_telemetry_enabled_change = general.telemetry_enabled_change
        self.on_list_loopback_capture_options = general.list_loopback_capture_options
        self.on_list_loopback_process_options = general.list_loopback_process_options
        self.on_list_loopback_device_options = general.list_loopback_device_options
        self.on_current_loopback_capture_option = general.current_loopback_capture_option
        self.on_apply_loopback_capture_option = general.apply_loopback_capture_option
        self.on_loopback_capture_summary = general.loopback_capture_summary
        self.on_prompt_apply_settings = prompt.prompt_apply_settings
        self.on_pending_prompt_changed = prompt.pending_prompt_changed
        self.on_desktop_overlay_lock_change = overlay.desktop_overlay_lock_change
        self.on_desktop_overlay_size_change = overlay.desktop_overlay_size_change
        self.on_desktop_overlay_recovery_action = overlay.desktop_overlay_recovery_action
        self.on_desktop_overlay_position_reset = overlay.desktop_overlay_position_reset
        self.on_open_agent = overlay.open_agent
        self.on_overlay_calibration_begin = overlay.calibration_begin
        self.on_overlay_calibration_change = overlay.calibration_change
        self.on_overlay_calibration_apply = overlay.calibration_apply
        self.on_overlay_calibration_cancel = overlay.calibration_cancel

    def bind_recent_language_queue(self, dashboard) -> None:
        self.recent_language_dashboard = dashboard

    def set_overlay_runtime_state(self, *_args, **_kwargs) -> None:
        return None

    def sync_desktop_overlay_settings(self, settings: OverlaySettingsSnapshot) -> None:
        self.synced_desktop_settings.append(settings)

    def set_overlay_peer_contract(self, contract) -> None:
        self.overlay_peer_contract = contract

    def apply_locale(self) -> None:
        return None

    def refresh_prompt_if_empty(self) -> None:
        return None


_construction_backends: list[ConstructionDummyController] = []


def _construction_application_factory(
    *,
    presentation,
    config_path,
    runtime_logging_sinks=None,
    vrchat_osc_presence=None,
):
    _ = (
        runtime_logging_sinks,
        vrchat_osc_presence,
    )
    backend = ConstructionDummyController(
        page=None,
        app=presentation,
        config_path=config_path,
    )
    _construction_backends.append(backend)
    return compose_test_ui_application_boundary(backend)


def _patch_app_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "DashboardView", ConstructionDummyDashboardView)
    monkeypatch.setattr(app_module, "SettingsView", ConstructionDummySettingsView)
    monkeypatch.setattr(app_module, "AboutView", lambda: ft.Container())
    monkeypatch.setattr(
        app_module,
        "TitleBar",
        lambda _page, *, on_close, **_tools: ft.Container(data=on_close),
    )
    monkeypatch.setattr(app_module, "BottomNavBar", lambda on_change: ft.Container(data=on_change))
    monkeypatch.setattr(app_module, "get_app_theme", lambda **_kwargs: "theme")
    monkeypatch.setattr(app_module, "font_for_language", lambda _code: "font")
    monkeypatch.setattr(app_module, "get_locale", lambda: "en")


def test_translator_app_init_builds_layout_and_wires_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_app_construction(monkeypatch)

    page = DummyPage()
    app = TranslatorApp(
        page,
        config_path=Path("settings.json"),
        application_factory=_construction_application_factory,
    )
    backend = _construction_backends[-1]

    assert backend.config_path == Path("settings.json")
    assert page.title == app_module.t("app.title")
    assert page.window.frameless is True
    assert page.window.resizable is False
    assert page.window.maximizable is False
    assert page.window.width == app_module.DEFAULT_WINDOW_WIDTH
    assert page.window.height == app_module.DEFAULT_WINDOW_HEIGHT
    assert page.window.min_width == app_module.DEFAULT_WINDOW_WIDTH
    assert page.window.max_width == app_module.DEFAULT_WINDOW_WIDTH
    assert page.window.min_height == app_module.DEFAULT_WINDOW_HEIGHT
    assert page.window.max_height == app_module.DEFAULT_WINDOW_HEIGHT
    assert page.window.prevent_close is True
    assert page.window.on_event == app._on_window_event
    assert page.window.center_calls == 0
    assert page.added
    assert app.view_dashboard.on_send_message == app._on_manual_submit
    assert app.view_dashboard.on_message_input_activity == app._on_message_input_activity
    assert app.view_dashboard.on_toggle_overlay == app._on_overlay_toggle
    assert app.view_dashboard.on_toggle_peer_translation == app._on_peer_translation_toggle
    assert (
        app.view_dashboard.on_managed_gemma_notice_action
        == app.application.handle_managed_gemma_notice_action
    )
    assert app.view_settings.on_verify_api_key == app._on_verify_api_key
    assert app.view_settings.on_prompt_apply_settings == app._on_prompt_apply_settings
    assert app.view_settings.on_pending_prompt_changed == app._on_pending_prompt_changed
    assert app.view_settings.on_start_audio_test == app._on_start_audio_test
    assert app.view_settings.on_desktop_overlay_lock_change == (app._on_desktop_overlay_lock_change)
    assert app.view_settings.on_desktop_overlay_size_change == (app._on_desktop_overlay_size_change)
    assert app.view_settings.on_desktop_overlay_recovery_action == (
        app._on_desktop_overlay_recovery_action
    )
    assert app.view_settings.on_desktop_overlay_position_reset == (
        app._on_desktop_overlay_position_reset
    )
    assert app.view_settings.on_open_agent == app._open_agent_tab
    assert app.view_settings.runtime_log_basic == app.application.log_basic
    assert isinstance(app.application, UiApplicationBoundary)
    assert app.application is app._ui_application
    assert isinstance(backend.app, FletUiPresentationAdapter)
    assert backend.app is app._presentation_adapter


@pytest.mark.skipif(not WINDOWS_THEME_SUPPORTED, reason="Windows main-window theme")
async def test_title_bar_theme_changes_active_window_and_restores_on_startup(
    tmp_path: Path,
) -> None:
    config = tmp_path / "settings.json"
    existing_settings = b'{"legacy_setting": "unchanged"}'
    config.write_bytes(existing_settings)

    def open_window(settings_path: Path) -> tuple[DummyPage, TranslatorApp]:
        page = DummyPage()
        app = TranslatorApp(
            page,
            config_path=settings_path,
            application_factory=lambda **_: compose_test_ui_application_boundary(None),
        )
        return page, app

    def theme_button(page: DummyPage) -> ft.IconButton:
        title_bar = next(
            node
            for root in page.added
            for node in _iter_control_tree(root)
            if isinstance(node, TitleBar)
        )
        button, minimize, _close = title_bar.content.controls[1].controls
        assert isinstance(button, ft.IconButton)
        assert button.width == minimize.width
        return button

    def theme_glyph(button: ft.IconButton) -> ft.IconData:
        glyphs = {layer.icon for layer in button.icon.controls}
        assert len(glyphs) == 1
        return next(iter(glyphs))

    async def click(page: DummyPage, button: ft.IconButton) -> None:
        if button.on_click is not None:
            button.on_click(None)
        for run in page.tasks:
            await run()

    light_page, light_app = open_window(config)
    assert light_page.theme_mode == ft.ThemeMode.LIGHT
    button = theme_button(light_page)
    assert theme_glyph(button) == ft.Icons.DARK_MODE_OUTLINED
    assert button.tooltip is None
    assert light_page.bgcolor == COLOR_WINDOW_BACKGROUND
    assert light_page.theme_animation_style == ft.AnimationStyle(
        duration=220, curve=ft.AnimationCurve.EASE_OUT
    )
    dashboard = light_app.content_area.content
    draft = next(node for node in _iter_control_tree(dashboard) if isinstance(node, ft.TextField))
    draft.value = "Draft text"
    power_buttons = [
        node for node in _iter_control_tree(dashboard) if isinstance(node, PowerButton)
    ]
    assert len(power_buttons) == 4
    updates = light_page.updated

    await click(light_page, button)
    assert light_page.theme_mode == ft.ThemeMode.DARK, "Title-bar click did not switch to dark"
    assert light_page.updated == updates + 1
    assert light_page.bgcolor == COLOR_WINDOW_BACKGROUND
    assert theme_glyph(button) == ft.Icons.LIGHT_MODE_OUTLINED
    assert button.tooltip is None
    assert light_app.content_area.content is dashboard
    assert any(node is draft for node in _iter_control_tree(dashboard))
    assert draft.value == "Draft text"
    assert all(power_button.animate is None for power_button in power_buttons)
    assert config.read_bytes() == existing_settings

    dark_page, _ = open_window(config)
    assert dark_page.theme_mode == ft.ThemeMode.DARK, "Fresh window did not restore dark mode"
    assert load_dark_mode(config) is True, "Dark mode was saved outside the settings namespace"
    other_page, _ = open_window(tmp_path / "other-settings.json")
    assert other_page.theme_mode == ft.ThemeMode.LIGHT
    button = theme_button(dark_page)
    assert theme_glyph(button) == ft.Icons.LIGHT_MODE_OUTLINED
    updates = dark_page.updated

    await click(dark_page, button)
    assert dark_page.theme_mode == ft.ThemeMode.LIGHT
    assert dark_page.updated == updates + 1
    assert theme_glyph(button) == ft.Icons.DARK_MODE_OUTLINED
    assert config.read_bytes() == existing_settings

    restored_page, _ = open_window(config)
    assert restored_page.theme_mode == ft.ThemeMode.LIGHT
    assert load_dark_mode(config) is False
    assert config.read_bytes() == existing_settings


async def test_rapid_theme_reversal_does_not_wait_for_the_preference_write() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    app.page.theme_mode = ft.ThemeMode.LIGHT
    app._window_close_requested = False
    app._shutting_down = False
    app._theme_preference_pending = None
    app._theme_preference_write = None
    app.title_bar = TitleBar(app.page, on_close=lambda: None)
    scheduled = []
    app._run_page_task = scheduled.append
    started = asyncio.Event()
    allow_write = asyncio.Event()
    persisted: list[bool] = []

    async def save(dark: bool) -> None:
        started.set()
        await allow_write.wait()
        persisted.append(dark)

    app._save_window_theme = save
    app._on_window_theme_toggle()
    assert app.page.theme_mode == ft.ThemeMode.DARK
    write = asyncio.create_task(scheduled[0]())
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        app._on_window_theme_toggle()
        assert app.page.theme_mode == ft.ThemeMode.LIGHT
        assert persisted == []
        assert len(scheduled) == 1
    finally:
        allow_write.set()
        await write

    assert persisted == [True, False]
    assert app.page.theme_mode == ft.ThemeMode.LIGHT


def test_translator_app_consumes_production_application_factory_without_controller_reach_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_app_construction(monkeypatch)

    app = TranslatorApp(
        DummyPage(),
        config_path=Path("settings.json"),
        application_factory=compose_ui_application,
    )

    assert app.application is app._ui_application
    assert app.application.state().config_path == Path("settings.json")
    assert not hasattr(app, "controller")


def test_translator_app_rejects_an_empty_application_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_app_construction(monkeypatch)

    with pytest.raises(
        RuntimeError,
        match="Application factory did not compose an application boundary",
    ):
        TranslatorApp(
            DummyPage(),
            config_path=Path("settings.json"),
            application_factory=lambda **_kwargs: None,
        )


@pytest.mark.asyncio
async def test_window_close_awaits_application_shutdown_before_destroy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_app_construction(monkeypatch)
    page = DummyPage()
    app = TranslatorApp(
        page,
        config_path=Path("settings.json"),
        application_factory=_construction_application_factory,
    )
    transitions: list[str] = []
    page.window.visible = True

    def update() -> None:
        transitions.append("hidden" if page.window.visible is False else "visible")

    async def shutdown() -> None:
        transitions.append("shutdown")

    async def destroy() -> None:
        transitions.append("destroy")

    app.shutdown = shutdown
    page.update = update
    page.window.destroy = destroy

    app._on_window_event(SimpleNamespace(type=ft.WindowEventType.RESIZE))
    assert page.tasks == []

    app.title_bar.data()
    assert len(page.tasks) == 1
    app._on_window_event(SimpleNamespace(type=ft.WindowEventType.CLOSE))
    assert len(page.tasks) == 1

    await page.tasks[0]()

    assert transitions == ["hidden", "shutdown", "destroy"]


@pytest.mark.asyncio
async def test_window_close_continues_shutdown_when_hiding_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_app_construction(monkeypatch)
    page = DummyPage()
    app = TranslatorApp(
        page,
        config_path=Path("settings.json"),
        application_factory=_construction_application_factory,
    )
    transitions: list[str] = []

    def fail_update() -> None:
        raise RuntimeError("window unavailable")

    async def shutdown() -> None:
        transitions.append("shutdown")

    async def destroy() -> None:
        transitions.append("destroy")

    page.update = fail_update
    page.window.destroy = destroy
    app.shutdown = shutdown

    app._request_window_close()
    app._request_window_close()
    assert len(page.tasks) == 1
    await page.tasks[0]()

    assert transitions == ["shutdown", "destroy"]


@pytest.fixture
def theme_diagnostic_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    logger = logging.Logger("window_theme_close_test")
    sinks = configure_main_logging(root_logger=logger, log_dir=tmp_path / "logs")
    session = SessionRuntimeLoggingService(root_logger=logger, sinks=sinks)
    monkeypatch.setattr(app_module, "logger", logger)
    try:
        yield session
    finally:
        session.close_terminal_owner()


@pytest.mark.parametrize("close_from_title_bar", [True, False])
@pytest.mark.parametrize("replace_fails", [False, True])
async def test_window_close_settles_visible_theme_write_before_destroy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    theme_diagnostic_session: SessionRuntimeLoggingService,
    close_from_title_bar: bool,
    replace_fails: bool,
) -> None:
    _patch_app_construction(monkeypatch)
    monkeypatch.setattr(app_module, "TitleBar", TitleBar)
    monkeypatch.setattr(app_module, "WINDOWS_THEME_SUPPORTED", True)

    default_shutdown_deadline = 0.01
    theme_settlement_has_deadline = False
    shutdown_progress = asyncio.Event()

    def register_ui_shutdown_callback(**kwargs):
        nonlocal theme_settlement_has_deadline
        kwargs.setdefault("timeout_seconds", default_shutdown_deadline)
        callback = application_shutdown_callback(**kwargs)
        if callback.callback_name == "settle_window_theme_write":
            theme_settlement_has_deadline = callback.timeout_seconds is not None
        return callback

    monkeypatch.setattr(app_module, "application_shutdown_callback", register_ui_shutdown_callback)

    class ScheduledPage(DummyPage):
        def __init__(self) -> None:
            super().__init__()
            self.session = SimpleNamespace(
                connection=SimpleNamespace(loop=asyncio.get_running_loop())
            )

        def run_task(self, coro_fn) -> Future:
            task = ft.Page.run_task(self, coro_fn)
            self.tasks.append(task)
            return task

    config = tmp_path / "settings" / "settings.json"
    config.parent.mkdir()
    existing = b'{"legacy_setting": "unchanged"}'
    config.write_bytes(existing)
    preference = config.with_name("settings.json.theme")
    previous = "dark" if replace_fails else "light"
    selected = "light" if replace_fails else "dark"
    preference.write_text(f"{previous}\n", encoding="utf-8")
    page = ScheduledPage()
    app = TranslatorApp(
        page, config_path=config, application_factory=_construction_application_factory
    )
    closing_preferences: list[str] = []

    logging_closed = False

    def close_logging() -> None:
        nonlocal logging_closed
        theme_diagnostic_session.close_terminal_owner()
        logging_closed = True
        shutdown_progress.set()

    app.application.register_application_shutdown_callbacks(
        (
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_CLOSE_LOGGING_DIAGNOSTICS,
                owner_name="WindowThemeTest",
                callback_name="close_logging",
                callback=close_logging,
            ),
        )
    )

    async def destroy() -> None:
        closing_preferences.append(preference.read_text(encoding="utf-8").strip())

    page.window.destroy = destroy
    entered_replace = asyncio.Event()
    release_replace = Event()
    loop = asyncio.get_running_loop()
    replace_file = Path.replace
    wait_for_owned_future = app_module.wait_for_owned_future

    async def observe_theme_settlement(write):
        if write is app._theme_preference_write and not theme_settlement_has_deadline:
            shutdown_progress.set()
        return await wait_for_owned_future(write)

    def hold_theme_replace(path: Path, target: Path) -> Path:
        if target == preference:
            loop.call_soon_threadsafe(entered_replace.set)
            if not release_replace.wait(timeout=5):
                raise TimeoutError("test did not release theme replacement")
            if replace_fails:
                raise PermissionError("theme replacement denied")
        return replace_file(path, target)

    monkeypatch.setattr(Path, "replace", hold_theme_replace)
    theme, _, close = app.title_bar.content.controls[1].controls
    theme.on_click(None)
    try:
        await asyncio.wait_for(entered_replace.wait(), timeout=2)
        assert page.theme_mode == ft.ThemeMode(selected)
        assert preference.read_text(encoding="utf-8").strip() == previous
        monkeypatch.setattr(app_module, "wait_for_owned_future", observe_theme_settlement)
        if close_from_title_bar:
            close.on_click(None)
        else:
            page.window.on_event(SimpleNamespace(type=ft.WindowEventType.CLOSE))
        close_request = asyncio.wrap_future(page.tasks[-1])
        await asyncio.wait_for(shutdown_progress.wait(), timeout=2)
        lifecycle = app._get_application_lifecycle()
        assert (
            not logging_closed
        ), f"logging closed with the theme write still held: {lifecycle.snapshot.failures}"
        assert not close_request.done()
        assert not closing_preferences
        assert lifecycle.snapshot.state == "shutting_down"
    finally:
        release_replace.set()
        await asyncio.wait_for(
            asyncio.gather(
                *(asyncio.wrap_future(task) for task in page.tasks), return_exceptions=True
            ),
            timeout=2,
        )
    await close_request
    assert app._get_application_lifecycle().is_terminal
    expected = previous if replace_fails else selected
    assert closing_preferences == [expected]
    assert logging_closed
    failures = [
        record
        for record in theme_diagnostic_session.diagnostic_history({})["records"]
        if record["operation"] == "save_window_theme"
    ]
    assert [record["stage"] for record in failures] == (
        ["save_window_theme"] if replace_fails else []
    )
    assert config.read_bytes() == existing
    assert set(config.parent.iterdir()) == {config, preference}

    reopened = ScheduledPage()
    TranslatorApp(
        reopened, config_path=config, application_factory=_construction_application_factory
    )
    assert reopened.theme_mode == ft.ThemeMode(expected)


@pytest.mark.asyncio
async def test_window_close_orchestration_survives_owned_page_task_cancellation() -> None:
    events: list[str] = []

    class ConcurrentPage:
        def __init__(self) -> None:
            self.tasks: list[asyncio.Task[object]] = []

            async def destroy() -> None:
                events.append("destroy")

            self.window = SimpleNamespace(destroy=destroy)

        def run_task(self, coroutine, *args):
            task = asyncio.create_task(coroutine(*args))
            self.tasks.append(task)
            return task

    class Controller:
        async def stop(self) -> None:
            events.append("critical-start")
            await asyncio.sleep(0)
            events.append("critical-finished")

    async def ordinary_ui_job() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            events.append("ordinary-cancelled")

    app = TranslatorApp.__new__(TranslatorApp)
    app.page = ConcurrentPage()
    app._ui_application = _application_boundary_with_stop(Controller())
    app._shutting_down = False
    app._shutdown_complete = False
    app._window_close_requested = False
    app._settings_mutation_queue = [object()]

    ordinary_task = app._run_page_task(ordinary_ui_job)
    await asyncio.sleep(0)
    app._on_window_event(SimpleNamespace(type=ft.WindowEventType.CLOSE))
    app._on_window_event(SimpleNamespace(type=ft.WindowEventType.CLOSE))

    close_task = app.page.tasks[-1]
    await asyncio.wait_for(close_task, timeout=1.0)

    assert ordinary_task.cancelled()
    assert app._get_application_lifecycle().snapshot.terminal is True
    assert events == [
        "ordinary-cancelled",
        "critical-start",
        "critical-finished",
        "destroy",
    ]
    assert len(app.page.tasks) == 2


@pytest.mark.asyncio
async def test_cancelled_window_close_preserves_shutdown_before_destroy() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    destroyed = asyncio.Event()

    class Controller:
        async def stop(self) -> None:
            started.set()
            await release.wait()

    async def destroy() -> None:
        destroyed.set()

    app = TranslatorApp.__new__(TranslatorApp)
    app.page = SimpleNamespace(window=SimpleNamespace(destroy=destroy))
    app._ui_application = _application_boundary_with_stop(Controller())
    app._shutting_down = False
    app._shutdown_complete = False
    app._settings_mutation_queue = []
    close_task = asyncio.create_task(app._close_after_window_request())
    try:
        await asyncio.wait_for(started.wait(), timeout=1.0)
        close_task.cancel()
        await asyncio.sleep(0)
        assert not destroyed.is_set()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(close_task, timeout=1.0)
        assert app._get_application_lifecycle().is_terminal
        assert destroyed.is_set()
    finally:
        release.set()
        await asyncio.gather(close_task, return_exceptions=True)
        await app.shutdown()


@pytest.mark.asyncio
async def test_main_gui_constructs_the_real_application_and_presentation_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_app_construction(monkeypatch)
    constructed: dict[str, object] = {}

    def application_factory(
        *,
        presentation,
        config_path,
        runtime_logging_sinks=None,
        vrchat_osc_presence=None,
    ):
        _ = (
            runtime_logging_sinks,
            vrchat_osc_presence,
        )
        controller = ConstructionDummyController(
            page=None,
            app=presentation,
            config_path=config_path,
        )
        constructed["controller"] = controller
        return compose_test_ui_application_boundary(controller)

    monkeypatch.setattr(TranslatorApp, "schedule_after_launch_tasks", lambda self: None)

    page = DummyPage()
    await app_module.main_gui(
        page,
        config_path=Path("settings.json"),
        application_factory=application_factory,
    )

    controller = constructed["controller"]
    assert isinstance(controller, ConstructionDummyController)
    assert isinstance(controller.app, FletUiPresentationAdapter)
    translator_app = controller.app._app
    assert isinstance(translator_app, TranslatorApp)
    assert isinstance(translator_app.application, UiApplicationBoundary)
    assert translator_app.application is translator_app._ui_application
    assert controller.start_calls == 1
    assert controller.window_visible_at_start is True
    assert page.window.center_calls == 1
    assert page.window.visible is True
    assert page.visibility_updates[-2:] == [False, True]


@pytest.mark.asyncio
async def test_desktop_gui_state_actions_are_dispatched_through_translator_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_app_construction(monkeypatch)

    page = DummyPage()
    app = TranslatorApp(
        page,
        config_path=Path("settings.json"),
        application_factory=_construction_application_factory,
    )
    backend = _construction_backends[-1]
    locked_requests: list[bool] = []
    size_requests: list[str] = []
    retry_requests: list[bool] = []
    desktop_reset_requests: list[bool] = []

    async def fake_set_locked(locked: bool) -> None:
        locked_requests.append(locked)

    async def fake_set_overlay_enabled(enabled: bool) -> None:
        retry_requests.append(enabled)

    async def fake_set_desktop_overlay_size_preset(size_preset: str) -> None:
        size_requests.append(size_preset)

    async def fake_reset_desktop_overlay_position() -> None:
        desktop_reset_requests.append(True)

    backend.set_desktop_overlay_captions_locked = fake_set_locked
    backend.set_desktop_overlay_size_preset = fake_set_desktop_overlay_size_preset
    backend.set_overlay_enabled = fake_set_overlay_enabled
    backend.reset_desktop_overlay_position = fake_reset_desktop_overlay_position

    app._on_desktop_overlay_lock_change(False)
    app._on_desktop_overlay_size_change("xlarge")
    app._on_desktop_overlay_recovery_action("retry")
    app._on_desktop_overlay_position_reset()

    assert len(page.tasks) == 4
    await page.tasks[0]()
    await page.tasks[1]()
    await page.tasks[2]()
    await page.tasks[3]()

    assert locked_requests == [False]
    assert size_requests == ["xlarge"]
    assert retry_requests == [True]
    assert desktop_reset_requests == [True]


@pytest.mark.asyncio
async def test_desktop_gui_state_actions_refresh_settings_view_after_runtime_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_app_construction(monkeypatch)

    page = DummyPage()
    app = TranslatorApp(
        page,
        config_path=Path("settings.json"),
        application_factory=_construction_application_factory,
    )
    backend = _construction_backends[-1]
    backend.settings = _vnext(overlay_pos_x=80, overlay_pos_y=90)

    async def fake_set_locked(locked: bool) -> None:
        backend.desktop_overlay_captions_locked = locked

    async def fake_set_desktop_overlay_size_preset(size_preset: str) -> None:
        backend.settings = replace(
            backend.settings,
            intent=replace(
                backend.settings.intent,
                overlay=replace(
                    backend.settings.intent.overlay,
                    desktop_flet=replace(
                        backend.settings.intent.overlay.desktop_flet,
                        size_preset=size_preset,
                    ),
                ),
            ),
        )

    async def fake_reset_desktop_overlay_position() -> dict[str, str]:
        overlay = backend.settings.intent.overlay
        backend.settings = replace(
            backend.settings,
            intent=replace(
                backend.settings.intent,
                overlay=replace(
                    overlay,
                    desktop_flet=replace(
                        overlay.desktop_flet,
                        position=replace(overlay.desktop_flet.position, x=None, y=None),
                    ),
                ),
            ),
        )
        backend.desktop_overlay_captions_locked = False
        return {"status": "applied"}

    backend.set_desktop_overlay_captions_locked = fake_set_locked
    backend.set_desktop_overlay_size_preset = fake_set_desktop_overlay_size_preset
    backend.reset_desktop_overlay_position = fake_reset_desktop_overlay_position

    app._on_desktop_overlay_lock_change(True)
    app._on_desktop_overlay_size_change("xlarge")
    completed: list[bool] = []
    app._on_desktop_overlay_position_reset(completed.append)

    assert len(page.tasks) == 3
    await page.tasks[0]()
    await page.tasks[1]()
    await page.tasks[2]()

    synced_settings = app.view_settings.synced_desktop_settings
    assert len(synced_settings) == 3
    assert synced_settings[1].desktop_size_preset == "xlarge"
    assert synced_settings[2].desktop_size_preset == "xlarge"
    assert backend.settings.intent.overlay.desktop_flet.position.x is None
    assert backend.settings.intent.overlay.desktop_flet.position.y is None
    assert getattr(backend, "desktop_overlay_captions_locked", False) is False
    assert completed == [True]


def test_translator_app_does_not_mount_debug_preview_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_app_construction(monkeypatch)

    page = DummyPage()
    app = TranslatorApp(
        page,
        config_path=Path("settings.json"),
        application_factory=_construction_application_factory,
    )

    assert app.debug_ui_preview is False
    assert app.debug_preview_panel is None
    root = page.added[0]
    assert not isinstance(root.content, ft.Stack)


def test_translator_app_mounts_debug_preview_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_app_construction(monkeypatch)
    seen: dict[str, object] = {}

    class FakeDebugPreviewPanel(ft.Container):
        def __init__(self, **callbacks):
            seen["callbacks"] = callbacks
            super().__init__(data="fake-debug-preview-panel")

    monkeypatch.setattr(app_module, "DebugPreviewPanel", FakeDebugPreviewPanel)

    page = DummyPage()
    app = TranslatorApp(
        page,
        config_path=Path("settings.json"),
        application_factory=_construction_application_factory,
        debug_ui_preview=True,
    )

    assert app.debug_ui_preview is True
    assert app.debug_preview_panel is not None
    assert set(seen["callbacks"]) == {
        "on_display_turn_cycle",
        "on_peer_translation_eula",
        "on_discord_auth",
        "on_qq_auth",
        "on_qq_auth_recoverable_error",
        "on_qq_auth_translation_gated",
        "on_discord_callback_page",
        "on_founder_letter",
        "on_github_star_snackbar",
        "on_foundation_primitives",
        "on_agent_report_cycle",
        "on_agent_change_cycle",
        "on_agent_key_cycle",
        "on_agent_account_cycle",
        "on_http_extension_form",
        "on_brake_notice",
        "on_revoked_notice",
        "on_pkce_failure",
        "on_pkce_button_cycle",
        "on_capture_fault_cycle",
        "on_stt_fault_cycle",
        "on_audio_fault_clear",
        "on_gpu_state_cycle",
        "on_stt_loading_button_cycle",
        "on_photo_limited_toggle",
    }
    preview_calls: list[bool] = []
    monkeypatch.setattr(
        app,
        "show_discord_managed_auth_dialog",
        lambda *, preview=False: preview_calls.append(preview),
    )
    seen["callbacks"]["on_discord_auth"]()
    assert preview_calls == [True]
    root = page.added[0]
    assert isinstance(root.content, ft.Stack)
    assert root.content.controls[-1] is app.debug_preview_panel


def test_debug_preview_display_turn_cycles_source_and_translation_examples() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    displayed: list[tuple[str, str, str]] = []
    app.view_dashboard = SimpleNamespace(
        set_display_text=lambda text, *, language_code: displayed.append(
            ("source", language_code, text)
        ),
        set_display_translation_text=lambda text, *, language_code: displayed.append(
            ("translation", language_code, text)
        ),
    )

    for _ in range(4):
        app._cycle_debug_preview_display_turn()

    assert displayed == [
        ("source", "ko", "오늘 같이 뭐 하고 놀까?"),
        ("translation", "en", "What should we do together today?"),
        (
            "source",
            "ko",
            "아까 말한 그 월드 이름이 뭐였지? 다시 가보고 싶은데 검색해도 안 나오더라.",
        ),
        (
            "translation",
            "en",
            "What was the name of that world you mentioned earlier? "
            "I want to visit again but searching turns up nothing.",
        ),
    ]


def test_debug_preview_agent_cards_open_agent_tab_and_hand_back_the_live_owner() -> None:
    from tests.ui.test_agent_chat_view import Owner, snapshot

    app = TranslatorApp.__new__(TranslatorApp)
    live = Owner(snapshot())
    owners: list[object] = []
    opened: list[bool] = []
    app._agent_navigation_owner = live
    app.view_agent = SimpleNamespace(use_owner=owners.append)
    app._open_agent_tab = lambda: opened.append(True)

    app._cycle_debug_agent_card("report")
    preview = owners[-1]
    app._cycle_debug_agent_card("account")

    assert opened == [True, True]
    assert owners[-1] is preview
    assert preview.snapshot.report_offers == ()
    assert preview.snapshot.setup_actions[0].kind == "account_setup"
    preview.reject_report("unused")
    assert owners[-1] is live
    assert live.calls == []


def test_debug_preview_http_extension_form_writes_demo_extension_and_selects_it(
    tmp_path: Path,
) -> None:
    registry = HttpExtensionRegistry(tmp_path)
    registry.reload()
    service = HttpExtensionRegistryService(registry)
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    app._ui_application = SimpleNamespace(http_extension_registry=lambda: service)
    llm_values: list[str] = []
    extension_values: list[str] = []
    app.view_settings = SimpleNamespace(
        set_http_extension_registry=lambda _service: None,
        _on_llm_selected=lambda value: llm_values.append(value),
        _on_http_extension_selected=lambda value: extension_values.append(value),
    )
    app._current_tab = app._tab_index("settings")

    app._preview_http_extension_form()

    demo_path = tmp_path / "debug_demo.json"
    assert demo_path.exists()
    demo = json.loads(demo_path.read_text(encoding="utf-8"))
    assert demo["secrets"] == [{"id": "api_key", "label": "API Key"}]
    assert llm_values == [TranslationModel.CUSTOM_HTTP.value]
    assert extension_values == ["debug_demo"]
    assert registry.snapshot.get("debug_demo") is not None

    app._preview_http_extension_form()
    assert llm_values == [TranslationModel.CUSTOM_HTTP.value] * 2
    assert extension_values == ["debug_demo", "debug_demo"]


def test_debug_preview_panel_wires_audio_fault_actions(monkeypatch) -> None:
    _patch_app_construction(monkeypatch)
    captured_kwargs: dict[str, object] = {}
    snackbars: list[tuple[str, object]] = []

    class FakeDebugPreviewPanel(ft.Container):
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)
            super().__init__()

    monkeypatch.setattr(app_module, "DebugPreviewPanel", FakeDebugPreviewPanel)
    app = app_module.TranslatorApp(
        DummyPage(),
        config_path=Path("settings.json"),
        application_factory=_construction_application_factory,
        debug_ui_preview=True,
    )
    backend = _construction_backends[-1]
    monkeypatch.setattr(
        app, "_show_snackbar", lambda message, color=None: snackbars.append((message, color))
    )

    assert callable(captured_kwargs["on_capture_fault_cycle"])
    assert callable(captured_kwargs["on_stt_fault_cycle"])
    assert callable(captured_kwargs["on_audio_fault_clear"])
    captured_kwargs["on_capture_fault_cycle"]()
    captured_kwargs["on_stt_fault_cycle"]()
    captured_kwargs["on_audio_fault_clear"]()
    assert backend.capture_fault_cycled is True
    assert backend.stt_fault_cycled is True
    assert backend.audio_faults_cleared is True
    assert snackbars[0][0] == app_module.t(
        "debug_preview.capture_fault_snackbar", profile="capture_attenuate_40db"
    )
    assert snackbars[1][0] == app_module.t(
        "debug_preview.stt_fault_snackbar", profile="stt_input_low_snr_vad_pass"
    )
    assert snackbars[2][0] == app_module.t("debug_preview.audio_fault_clear")
    captured_kwargs["on_photo_limited_toggle"]()
    assert backend.photo_limited is True
    assert snackbars[3][0] == app_module.t("debug_preview.photo_limited_on")
    captured_kwargs["on_photo_limited_toggle"]()
    assert backend.photo_limited is False
    assert snackbars[4][0] == app_module.t("debug_preview.photo_limited_off")


def test_debug_audio_fault_actions_do_not_call_persistence_or_providers(monkeypatch) -> None:
    _patch_app_construction(monkeypatch)
    forbidden_calls: list[str] = []
    monkeypatch.setattr(
        ConstructionDummyController,
        "_save_settings",
        lambda self: forbidden_calls.append("save_settings"),
    )
    monkeypatch.setattr(
        ConstructionDummyController,
        "persist_settings",
        lambda self: forbidden_calls.append("persist_settings"),
    )
    monkeypatch.setattr(
        app_module,
        "webbrowser",
        SimpleNamespace(open=lambda *args, **kwargs: forbidden_calls.append("webbrowser.open")),
    )

    app = app_module.TranslatorApp(
        DummyPage(),
        config_path=Path("settings.json"),
        application_factory=_construction_application_factory,
        debug_ui_preview=True,
    )
    monkeypatch.setattr(app, "_show_snackbar", lambda *_args, **_kwargs: None)

    app._preview_capture_fault_cycle()
    app._preview_stt_fault_cycle()
    app._preview_audio_fault_clear()

    assert forbidden_calls == []


def test_debug_preview_discord_callback_page_opens_local_preview_without_oauth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    seen_locales: list[str | None] = []
    opened_urls: list[str] = []

    monkeypatch.setattr(app_module, "get_locale", lambda: "ko")
    monkeypatch.setattr(
        app_module,
        "_write_discord_callback_preview_page",
        lambda locale: seen_locales.append(locale) or "file:///tmp/puripuly-callback.html",
        raising=False,
    )
    monkeypatch.setattr(
        app_module.webbrowser,
        "open",
        lambda url: opened_urls.append(url) or True,
    )
    monkeypatch.setattr(
        app,
        "_start_discord_managed_auth",
        lambda *_args, **_kwargs: pytest.fail("callback page preview must not start OAuth"),
        raising=False,
    )

    app._preview_discord_callback_page()

    assert seen_locales == ["ko"]
    assert opened_urls == ["file:///tmp/puripuly-callback.html"]


def test_mark_discord_managed_auth_callback_received_updates_open_dialog() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app._ui_application = compose_test_ui_application_boundary(None)
    calls: list[str] = []
    app._discord_managed_auth_generation = 7
    app._discord_managed_auth_cancelled = False
    app._discord_managed_auth_dialog = SimpleNamespace(
        set_callback_received=lambda: calls.append("received")
    )

    app.mark_discord_managed_auth_callback_received(7)

    assert calls == ["received"]


def test_mark_discord_managed_auth_callback_received_ignores_stale_generation() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    calls: list[str] = []
    app._discord_managed_auth_generation = 2
    app._discord_managed_auth_cancelled = False
    app._discord_managed_auth_dialog = SimpleNamespace(
        set_callback_received=lambda: calls.append("received")
    )

    app.mark_discord_managed_auth_callback_received(1)

    assert calls == []


def test_translator_app_keeps_debug_ui_preview_out_of_controller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_app_construction(monkeypatch)
    seen: dict[str, object] = {}

    class RecordingController(ConstructionDummyController):
        def __init__(self, page, app, config_path):
            super().__init__(page, app, config_path)
            seen["controller_args"] = (page, app, config_path)

    def application_factory(
        *,
        presentation,
        config_path,
        runtime_logging_sinks=None,
        vrchat_osc_presence=None,
    ):
        _ = (
            runtime_logging_sinks,
            vrchat_osc_presence,
        )
        controller = RecordingController(None, presentation, config_path)
        return compose_test_ui_application_boundary(controller)

    app = TranslatorApp(
        DummyPage(),
        config_path=Path("settings.json"),
        application_factory=application_factory,
        debug_ui_preview=True,
    )

    assert app.debug_ui_preview is True
    assert seen["controller_args"] == (
        None,
        app._presentation_adapter,
        Path("settings.json"),
    )
    assert not hasattr(app._presentation_adapter, "app")


def test_translator_app_4x3_window_keeps_shell_navigation_usable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_app_construction(monkeypatch)

    page = DummyPage()
    app = TranslatorApp(
        page,
        config_path=Path("settings.json"),
        application_factory=_construction_application_factory,
    )
    monkeypatch.setattr(app.content_area, "update", lambda: None)

    assert app.content_area.padding == app_module.APP_CONTENT_PADDING
    assert app.layout.controls == [
        app.title_bar,
        app.content_area,
        app.bottom_nav,
    ]
    assert app.content_area.content is app.view_dashboard

    app._on_nav_change(1)
    assert app.content_area.content is app.view_agent
    assert app.content_area.padding == app_module.APP_CONTENT_PADDING

    app._on_nav_change(2)
    assert app.content_area.content is app.view_settings
    assert app.content_area.padding == 0

    app._on_nav_change(3)
    assert app.content_area.content is app.view_about
    assert app.content_area.padding == app_module.APP_CONTENT_PADDING

    app._on_nav_change(0)
    assert app.content_area.content is app.view_dashboard
    assert app.content_area.padding == app_module.APP_CONTENT_PADDING


def test_app_tab_key_reverses_message_input_languages_only_on_dashboard() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    calls: list[str] = []
    dashboard = SimpleNamespace(handle_message_input_tab_key=lambda: calls.append("tab") or True)
    app.view_dashboard = dashboard
    app.content_area = DummyContent(content=dashboard)

    app._on_keyboard_event(
        SimpleNamespace(key="Tab", shift=False, ctrl=False, alt=False, meta=False)
    )
    app._on_keyboard_event(
        SimpleNamespace(key="Tab", shift=True, ctrl=False, alt=False, meta=False)
    )

    app.content_area.content = SimpleNamespace()
    app._on_keyboard_event(
        SimpleNamespace(key="Tab", shift=False, ctrl=False, alt=False, meta=False)
    )
    app._on_keyboard_event(SimpleNamespace(key="A", shift=False, ctrl=False, alt=False, meta=False))

    assert calls == ["tab"]


def _make_fake_main_gui_app(seen: dict[str, object]) -> type:
    class FakeController:
        async def start(self) -> None:
            seen["started"] = True

        async def check_for_update(self):
            assert seen["started"]
            return SimpleNamespace(version="9.9.9", download_url="https://example.com")

    class FakeApp(TranslatorApp):
        def __init__(
            self,
            incoming_page,
            *,
            config_path,
            application_factory,
            debug_ui_preview=False,
            runtime_logging_sinks=None,
            vrchat_osc_presence=None,
        ):
            seen["init"] = (incoming_page, config_path, debug_ui_preview)
            seen["app"] = self
            self.page = incoming_page
            _ = (
                application_factory,
                runtime_logging_sinks,
                vrchat_osc_presence,
            )
            backend = FakeController()
            self._ui_application = compose_test_ui_application_boundary(backend)
            self._ui_application.check_for_update = backend.check_for_update

        async def _on_page_lifecycle_end(self, _event=None) -> None:
            return None

        async def shutdown(self) -> None:
            await self.application.stop()

        def _log_diagnostic(self, message: str, *, level: int = app_module.logging.INFO) -> None:
            _ = (message, level)

        def schedule_after_launch_tasks(self) -> None:
            seen["after_launch_task"] = asyncio.create_task(self._check_for_update_after_launch())

    return FakeApp


@pytest.mark.asyncio
async def test_main_gui_schedules_update_check_after_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = DummyPage()
    seen: dict[str, object] = {}
    FakeApp = _make_fake_main_gui_app(seen)

    monkeypatch.setattr(app_module, "TranslatorApp", FakeApp)

    await app_module.main_gui(
        page,
        config_path=Path("settings.json"),
        application_factory=_construction_application_factory,
    )
    await seen["after_launch_task"]

    assert seen["started"] is True
    assert page.opened[0].content.controls[1].value == t("update.available", version="9.9.9")
    assert seen["init"] == (page, Path("settings.json"), False)


@pytest.mark.asyncio
async def test_main_gui_forwards_debug_ui_preview_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = DummyPage()
    seen: dict[str, object] = {}
    FakeApp = _make_fake_main_gui_app(seen)

    monkeypatch.setattr(app_module, "TranslatorApp", FakeApp)

    await app_module.main_gui(
        page,
        config_path=Path("settings.json"),
        application_factory=_construction_application_factory,
        debug_ui_preview=True,
    )
    await seen["after_launch_task"]

    assert seen["started"] is True
    assert seen["init"] == (page, Path("settings.json"), True)
    assert page.opened[0].content.controls[1].value == t("update.available", version="9.9.9")


def test_debug_preview_gpu_states_cycle_in_memory() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.debug_ui_preview = True
    app.page = DummyPage()
    app.view_settings = SimpleNamespace(
        devices=[],
        set_gpu_devices=lambda **kwargs: app.view_settings.devices.append(kwargs["devices"]),
    )
    app.view_dashboard = SimpleNamespace(
        notices=[],
        set_gpu_notice=lambda notice: app.view_dashboard.notices.append(notice),
    )
    for _ in range(8):
        app._cycle_debug_preview_gpu_state()

    assert [notice.status for notice in app.view_dashboard.notices] == [
        "discovery_failed",
        "not_installed",
        "invalid",
        "installing",
        "install_failed",
        "unsupported",
        "unavailable_device",
        "activation_failed",
    ]
    assert [notice.action for notice in app.view_dashboard.notices] == [
        "rediscover",
        None,
        None,
        None,
        None,
        None,
        None,
        "restart",
    ]
    assert len(app.view_settings.devices) == 8


def test_debug_preview_founder_letter_opens_dialog_with_readme_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    captured: dict[str, object] = {}
    opened_urls: list[str] = []
    previous_locale = i18n_module.get_locale()

    monkeypatch.setattr(
        app,
        "_on_request_openrouter_pkce",
        lambda *_args, **_kwargs: pytest.fail("debug founder-letter preview must not launch PKCE"),
        raising=False,
    )
    monkeypatch.setattr(
        app_module.webbrowser,
        "open",
        lambda url: opened_urls.append(url),
    )

    class FakeFounderLetterDialog:
        def __init__(
            self, page, *, on_readme=None, on_chatgpt=None, on_connect=None, on_contact=None
        ):
            captured["page"] = page
            captured["on_readme"] = on_readme
            captured["on_connect"] = on_connect
            captured["on_contact"] = on_contact

        def open(self) -> None:
            captured["opened"] = True

    monkeypatch.setattr(app_module, "FounderLetterDialog", FakeFounderLetterDialog)

    try:
        i18n_module.set_locale("ko")

        app._preview_founder_letter()

        assert captured["page"] is app.page
        assert captured["opened"] is True
        assert callable(captured["on_readme"])
        assert captured["on_connect"] is None
        assert captured["on_contact"] is None
        assert opened_urls == []
        captured["on_readme"]()
    finally:
        i18n_module.set_locale(previous_locale)

    assert app._founder_letter_dialog is not None
    assert opened_urls == [
        "https://github.com/kapitalismho/PuriPuly-heart/blob/dev/docs/readme/README.ko.md#자신의-api-키-사용하기"
    ]


class _LetterChatGptApplication:
    def __init__(self, *, signed_in: bool) -> None:
        self.signed_in = signed_in
        self.calls: list[str] = []

    def chatgpt_account_snapshot(self):
        return ChatGptAccountSnapshot(signed_in=self.signed_in, email=None, in_progress=False)

    def cancel_chatgpt_sign_in(self) -> None:
        self.calls.append("cancel")

    async def connect_chatgpt(self, *, authorization_url_sink=None):
        self.calls.append("connect")
        return ChatGptConnectResult(succeeded=True, first_sign_in=True)

    async def select_chatgpt_translation(self):
        self.calls.append("select")
        return True

    def refresh_settings_after_openrouter_pkce_success(self):
        self.calls.append("refresh")
        return True

    async def set_translation_enabled(self, enabled: bool):
        self.calls.append(f"enable:{enabled}")
        return True

    def translation_enable_succeeded(self, result):
        return bool(result)


def _letter_chatgpt_app(
    monkeypatch: pytest.MonkeyPatch, *, signed_in: bool
) -> tuple[TranslatorApp, _LetterChatGptApplication, list, list[str]]:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    application = _LetterChatGptApplication(signed_in=signed_in)
    app._ui_application = application
    tasks: list = []
    dialog_events: list[str] = []

    class FakeChatGptAuthDialog:
        def __init__(self, _page, **_callbacks):
            self.is_open = False

        def open(self) -> None:
            self.is_open = True
            dialog_events.append("open")

        def set_waiting(self) -> None:
            dialog_events.append("waiting")

        def close(self) -> None:
            self.is_open = False
            dialog_events.append("close")

    monkeypatch.setattr(app_module, "ChatGptAuthDialog", FakeChatGptAuthDialog)
    monkeypatch.setattr(app, "_run_page_task", tasks.append, raising=False)
    monkeypatch.setattr(app, "_show_snackbar", lambda *_args, **_kwargs: None, raising=False)
    monkeypatch.setattr(
        app, "_mark_launch_high_priority_feedback_shown", lambda *_args: None, raising=False
    )
    monkeypatch.setattr(
        app,
        "_set_dashboard_translation_visual_state",
        lambda enabled: application.calls.append(f"visual:{enabled}"),
        raising=False,
    )
    return app, application, tasks, dialog_events


def test_founder_letter_chatgpt_signs_in_then_switches_to_luna_and_enables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, application, tasks, dialog_events = _letter_chatgpt_app(monkeypatch, signed_in=False)

    app._start_chatgpt_translation_handoff()
    assert dialog_events == ["open", "waiting"]
    assert len(tasks) == 1
    asyncio.run(tasks[0]())

    assert dialog_events == ["open", "waiting", "close"]
    assert application.calls == ["connect", "select", "refresh", "enable:True", "visual:True"]


def test_founder_letter_chatgpt_when_signed_in_switches_without_browser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, application, tasks, dialog_events = _letter_chatgpt_app(monkeypatch, signed_in=True)

    app._start_chatgpt_translation_handoff()
    assert len(tasks) == 1
    asyncio.run(tasks[0]())

    assert dialog_events == []
    assert application.calls == ["select", "refresh", "enable:True", "visual:True"]


def test_founder_readme_url_for_locale_uses_origin_readme_pages() -> None:
    resolver = getattr(app_module, "founder_readme_url_for_locale", None)

    assert callable(resolver)
    assert resolver("ko") == (
        "https://github.com/kapitalismho/PuriPuly-heart/blob/dev/docs/readme/README.ko.md#자신의-api-키-사용하기"
    )
    assert resolver("zh-CN") == (
        "https://github.com/kapitalismho/PuriPuly-heart/blob/dev/docs/readme/README.zh-CN.md#使用您自己的-api-密钥"
    )
    assert resolver("ja") == (
        "https://github.com/kapitalismho/PuriPuly-heart/blob/dev/docs/readme/README.ja.md#自分のapiキーを使う"
    )
    assert resolver("ru") == (
        "https://github.com/kapitalismho/PuriPuly-heart/blob/dev/docs/readme/README.ru.md#свои-api-ключи"
    )
    assert resolver("en") == (
        "https://github.com/kapitalismho/PuriPuly-heart/blob/dev/README.md#using-your-own-api-keys"
    )
    assert resolver("fr") == (
        "https://github.com/kapitalismho/PuriPuly-heart/blob/dev/README.md#using-your-own-api-keys"
    )
    assert resolver(None) == (
        "https://github.com/kapitalismho/PuriPuly-heart/blob/dev/README.md#using-your-own-api-keys"
    )


def test_debug_preview_pkce_button_cycle_only_renders_button_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    rendered: list[bool] = []
    app.view_settings = SimpleNamespace(
        preview_openrouter_pkce_button_state=lambda authenticated: rendered.append(authenticated),
    )

    monkeypatch.setattr(
        app,
        "_on_request_openrouter_pkce",
        lambda *_args, **_kwargs: pytest.fail("debug preview must not launch PKCE"),
        raising=False,
    )
    monkeypatch.setattr(
        app,
        "_show_snackbar",
        lambda message, bgcolor: pytest.fail("debug preview must not show a snackbar"),
        raising=False,
    )

    app._preview_pkce_button_cycle()
    app._preview_pkce_button_cycle()
    app._preview_pkce_button_cycle()

    assert rendered == [False, True, False]

    app.view_settings = SimpleNamespace()
    app._preview_pkce_button_cycle()


def test_debug_preview_peer_translation_eula_opens_preview_safe_dialog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    seen: dict[str, object] = {}

    class FakeDialog:
        def __init__(self, page, *, on_accept, on_cancel=None):
            seen["page"] = page
            seen["on_accept"] = on_accept
            seen["on_cancel"] = on_cancel

        def open(self):
            seen["opened"] = True

    monkeypatch.setattr(app_module, "PeerTranslationEulaDialog", FakeDialog)

    app._preview_peer_translation_eula()

    assert seen["page"] is app.page
    assert seen["opened"] is True
    seen["on_accept"]()
    if seen["on_cancel"] is not None:
        seen["on_cancel"]()
    assert not hasattr(app, "controller")


def test_debug_preview_discord_auth_actions_only_close_the_preview(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    settings = _vnext(
        llm="openrouter",
        openrouter_source="managed",
        openrouter_alias=OpenRouterSelectionAlias.QWEN35_FLASH_MANAGED.value,
    )
    monkeypatch.setattr(
        app,
        "_start_discord_managed_auth",
        lambda *_args, **_kwargs: pytest.fail(
            "debug Discord-auth preview must not call OAuth start hook"
        ),
        raising=False,
    )
    monkeypatch.setattr(
        app,
        "_on_discord_managed_auth_byok",
        lambda *_args, **_kwargs: pytest.fail(
            "debug Discord-auth preview must not launch BYOK PKCE"
        ),
        raising=False,
    )
    monkeypatch.setattr(
        app,
        "_on_request_openrouter_pkce",
        lambda *_args, **_kwargs: pytest.fail(
            "debug Discord-auth preview must not launch OpenRouter PKCE"
        ),
        raising=False,
    )
    monkeypatch.setattr(
        app_module.webbrowser,
        "open",
        lambda *_args, **_kwargs: pytest.fail(
            "debug Discord-auth preview must not open external URLs"
        ),
    )

    def open_preview_dialog():
        app._preview_discord_auth()
        dialog = app._discord_managed_auth_dialog
        assert dialog._dialog is app.page.opened[-1]
        return dialog, dialog._dialog

    for button_attr in ("_continue_button", "_chatgpt_button"):
        dialog, opened_dialog = open_preview_dialog()
        getattr(dialog, button_attr).on_click(None)
        assert app.page.closed[-1] is opened_dialog

    dialog, opened_dialog = open_preview_dialog()
    dialog.set_waiting()
    dialog._cancel_button.on_click(None)
    assert app.page.closed[-1] is opened_dialog

    assert app.page.tasks == []
    assert (
        settings.intent.translation.openrouter_selected_source
        == OpenRouterCredentialSource.MANAGED.value
    )


def test_debug_preview_qq_auth_states_are_pure_ui_without_tasks_or_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    settings = _vnext(llm="openrouter", openrouter_source="managed")
    monkeypatch.setattr(
        app,
        "_start_qq_managed_auth",
        lambda *_args, **_kwargs: pytest.fail("debug QQ-auth preview must not start auth"),
        raising=False,
    )

    app._preview_qq_auth()
    initial_dialog = app._qq_managed_auth_dialog
    assert initial_dialog._dialog is app.page.opened[-1]
    initial_dialog._continue_button.on_click(None)
    assert app.page.tasks == []
    assert initial_dialog._error_text.value == app_module.t("qq_auth.error.invalid_input")
    initial_dialog._chatgpt_button.on_click(None)
    assert app.page.closed[-1] is initial_dialog._dialog

    app._preview_qq_auth_recoverable_error()
    recoverable_dialog = app._qq_managed_auth_dialog
    assert recoverable_dialog._error_text.value == app_module.t("qq_auth.error.credential_mismatch")

    app._preview_qq_auth_translation_gated()
    gated_dialog = app._qq_managed_auth_dialog
    assert gated_dialog._error_text.value == app_module.t("qq_auth.error.key_unavailable")
    assert app.page.tasks == []
    assert (
        settings.intent.translation.openrouter_selected_source
        == OpenRouterCredentialSource.MANAGED.value
    )


def test_discord_managed_auth_byok_launches_openrouter_pkce_with_byok_target() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    settings = _vnext(
        model=TranslationModel.GEMMA4_26B_31B.value,
        connection=TranslationConnection.MANAGED.value,
        openrouter_source="managed",
        openrouter_alias=OpenRouterSelectionAlias.GEMMA4_26B_31B_MANAGED.value,
        openrouter_model=OpenRouterLLMModel.GEMMA_4_26B_A4B_IT.value,
    )
    app._ui_application = SimpleNamespace(
        build_managed_openrouter_byok_target=lambda: _byok_pkce_target(settings),
    )
    pkce_calls: list[tuple[object, str]] = []
    app._on_request_openrouter_pkce = lambda target, *, launch_source="settings": pkce_calls.append(
        (target, launch_source)
    )
    app._show_snackbar = lambda *_args, **_kwargs: pytest.fail(
        "managed Discord auth BYOK should build a valid OpenRouter target"
    )

    app._on_discord_managed_auth_byok()

    assert len(pkce_calls) == 1
    target, launch_source = pkce_calls[0]
    assert launch_source == "discord_auth"
    assert target.selection_alias is OpenRouterSelectionAlias.GEMMA4_26B_31B_BYOK
    assert (
        settings.intent.translation.openrouter_selected_source
        == OpenRouterCredentialSource.MANAGED.value
    )


def test_discord_managed_auth_byok_clears_managed_china_translation_state() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    settings = _vnext(
        llm="openrouter",
        model=TranslationModel.DEEPSEEK_V4_FLASH_41.value,
        connection=TranslationConnection.MANAGED_CHINA.value,
        openrouter_source="managed",
        openrouter_alias=OpenRouterSelectionAlias.DEEPSEEK_V4_FLASH_41_MANAGED.value,
        openrouter_model=OpenRouterLLMModel.DEEPSEEK_V4_FLASH_41.value,
        openrouter_routing=OpenRouterProviderRouting.DEEPSEEK_V4_FLASH_41_STRICT.value,
        connection_history={
            TranslationModel.DEEPSEEK_V4_FLASH_41.value: TranslationConnection.MANAGED_CHINA.value,
        },
    )
    app._ui_application = SimpleNamespace(
        build_managed_openrouter_byok_target=lambda: _byok_pkce_target(settings),
    )

    target = app._build_managed_openrouter_byok_target()

    assert target is not None
    assert target.selection_alias is OpenRouterSelectionAlias.DEEPSEEK_V4_FLASH_41_BYOK


@pytest.mark.asyncio
async def test_discord_managed_auth_success_enables_translation_and_closes_dialog() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    dialog = SimpleNamespace(set_waiting_calls=0, close_calls=0)
    dialog.set_waiting = lambda: setattr(dialog, "set_waiting_calls", dialog.set_waiting_calls + 1)
    dialog.close = lambda: setattr(dialog, "close_calls", dialog.close_calls + 1)
    app._discord_managed_auth_dialog = dialog
    hub = SimpleNamespace(llm=object(), translation_enabled=False)
    dashboard_translation_calls: list[bool] = []
    app.view_dashboard = SimpleNamespace(
        set_translation_enabled=lambda enabled: dashboard_translation_calls.append(enabled)
    )
    app._show_snackbar = lambda *_args, **_kwargs: None

    async def fake_start_discord_managed_auth_from_dialog(**_kwargs) -> bool:
        return True

    async def fake_set_translation_enabled(
        enabled: bool, *, allow_authorization: bool = True
    ) -> bool:
        hub.translation_enabled = enabled
        return True

    app._ui_application = compose_test_ui_application_boundary(
        SimpleNamespace(
            hub=hub,
            start_discord_managed_auth_from_dialog=fake_start_discord_managed_auth_from_dialog,
            set_translation_enabled=fake_set_translation_enabled,
        )
    )

    app._start_discord_managed_auth()
    await app.page.tasks[0]()

    assert dialog.set_waiting_calls == 1
    assert dialog.close_calls == 1
    assert hub.translation_enabled is True
    assert dashboard_translation_calls == [True]


@pytest.mark.asyncio
async def test_qq_managed_auth_success_enables_translation_and_closes_dialog() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    dialog = SimpleNamespace(
        qq_identity="qq-user",
        credential="credential",
        set_waiting_calls=0,
        close_calls=0,
    )
    dialog.set_waiting = lambda: setattr(dialog, "set_waiting_calls", dialog.set_waiting_calls + 1)
    dialog.close = lambda: setattr(dialog, "close_calls", dialog.close_calls + 1)
    app._qq_managed_auth_dialog = dialog
    app._qq_managed_auth_generation = 0
    app._qq_managed_auth_cancelled = False
    hub = SimpleNamespace(llm=object(), translation_enabled=False)
    dashboard_translation_calls: list[bool] = []
    app._show_snackbar = lambda *_args, **_kwargs: None
    app.view_dashboard = SimpleNamespace(
        set_translation_enabled=lambda enabled: dashboard_translation_calls.append(enabled)
    )

    async def fake_start_qq_managed_auth_from_dialog(**_kwargs) -> bool:
        return True

    async def fake_set_translation_enabled(
        enabled: bool, *, allow_authorization: bool = True
    ) -> bool:
        hub.translation_enabled = enabled
        return True

    app._ui_application = compose_test_ui_application_boundary(
        SimpleNamespace(
            hub=hub,
            start_qq_managed_auth_from_dialog=fake_start_qq_managed_auth_from_dialog,
            set_translation_enabled=fake_set_translation_enabled,
        )
    )

    app._start_qq_managed_auth()
    await app.page.tasks[0]()

    assert dialog.set_waiting_calls == 1
    assert dialog.close_calls == 1
    assert hub.translation_enabled is True
    assert dashboard_translation_calls == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [False, True])
async def test_qq_success_translation_failure_reports_activation_only(raises, caplog) -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    closed, errors, notices = [], [], []
    app._qq_managed_auth_dialog = SimpleNamespace(
        qq_identity="mock-user",
        credential="secret-must-not-leak",
        set_waiting=lambda: None,
        close=lambda: closed.append(True),
        set_error=lambda *args: errors.append(args),
    )
    app._qq_managed_auth_generation = 0
    app._qq_managed_auth_cancelled = False
    app._show_snackbar = lambda message, *args: notices.append(message)
    app.view_dashboard = SimpleNamespace(set_translation_enabled=lambda value: None)
    enable_calls = []

    async def authenticate(**kwargs):
        return True

    async def enable(*args, **kwargs):
        enable_calls.append((args, kwargs))
        if raises:
            raise RuntimeError("secret-must-not-leak")
        return False

    app._ui_application = compose_test_ui_application_boundary(
        SimpleNamespace(
            start_qq_managed_auth_from_dialog=authenticate,
            set_translation_enabled=enable,
        )
    )
    with caplog.at_level(app_module.logging.INFO):
        app._start_qq_managed_auth()
        await app.page.tasks[0]()
    assert closed == [True]
    assert enable_calls == [((True,), {"allow_authorization": True})]
    assert errors == []
    assert notices == [app_module.t("qq_auth.error.translation_start_failed")]
    assert "success stage=authentication code=authentication_succeeded" in caplog.text
    assert "failure stage=translation_start code=translation_init_failed" in caplog.text
    assert "failure stage=authentication" not in caplog.text
    assert "secret-must-not-leak" not in caplog.text
    assert app._qq_managed_auth_task_handle is None


@pytest.mark.asyncio
@pytest.mark.parametrize("locale", ["en", "ja", "ko", "ru", "zh-CN"])
async def test_qq_missing_local_key_feedback_is_displayed_and_logs_known_outcome(locale, caplog):
    previous_locale = i18n_module.get_locale()
    i18n_module.set_locale(locale)
    try:
        app = TranslatorApp.__new__(TranslatorApp)
        app.page = DummyPage()
        dialog = app_module.QqManagedAuthDialog(
            app.page,
            on_continue=lambda: None,
            on_close=lambda: None,
        )
        dialog.open()
        dialog._qq_identity_field.value = "private-qq-identity"
        dialog._credential_field.value = "a" * 64
        app._qq_managed_auth_dialog = dialog
        app._qq_managed_auth_generation = 0
        app._qq_managed_auth_cancelled = False

        async def authenticate(**_kwargs):
            return "qq_auth.error.managed_secret_missing", {}

        async def enable(*_args, **_kwargs):
            pytest.fail("missing local key must not enable translation")

        app._ui_application = compose_test_ui_application_boundary(
            SimpleNamespace(
                start_qq_managed_auth_from_dialog=authenticate,
                set_translation_enabled=enable,
            )
        )
        app._start_qq_managed_auth()
        assert dialog.is_waiting is True
        await app.page.tasks[0]()

        assert dialog.is_open is True
        assert dialog.is_waiting is False
        assert dialog._qq_identity_field.disabled is False
        assert dialog._credential_field.disabled is False
        assert dialog._error_text.visible is True
        assert dialog._error_text.value == app_module.t("qq_auth.error.managed_secret_missing")
        assert dialog._error_text.value != app_module.t("qq_auth.error.delivery_ack_pending")
        assert "failure stage=authentication code=managed_secret_missing" in caplog.text
        assert "code=unknown_error" not in caplog.text
        for sensitive in ("private-qq-identity", "a" * 64):
            assert sensitive not in caplog.text
        assert app._qq_managed_auth_task_handle is None
    finally:
        i18n_module.set_locale(previous_locale)


def test_managed_china_dashboard_prompt_opens_qq_auth_not_discord() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    dashboard_translation_calls: list[bool] = []
    app.view_dashboard = SimpleNamespace(
        set_translation_enabled=lambda enabled: dashboard_translation_calls.append(enabled)
    )
    discord_calls: list[bool] = []
    qq_calls: list[str] = []
    app.show_discord_managed_auth_dialog = lambda *, preview=False: discord_calls.append(preview)
    app.show_qq_managed_auth_dialog = lambda: qq_calls.append("qq")
    controller = SimpleNamespace(
        dashboard_managed_auth_action=lambda: "prompt",
        dashboard_managed_auth_prompt_kind=lambda: "qq",
        set_translation_enabled=lambda _enabled: pytest.fail(
            "dashboard QQ prompt should not bypass auth dialog"
        ),
    )
    app._ui_application = compose_test_ui_application_boundary(controller)
    app._log_basic = lambda *_args, **_kwargs: None
    app._log_diagnostic = lambda *_args, **_kwargs: None

    handled = app._on_translation_toggle(True)

    assert handled is False
    assert qq_calls == ["qq"]
    assert discord_calls == []
    assert dashboard_translation_calls == [False]
    assert app.page.tasks == []


@pytest.mark.asyncio
async def test_start_qq_managed_auth_renders_recoverable_error_without_closing() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    error_calls: list[tuple[str, dict[str, object]]] = []
    dialog = SimpleNamespace(
        qq_identity="qq-user",
        credential="credential",
        set_waiting=lambda: None,
        close=lambda: pytest.fail("recoverable QQ error must keep the dialog open"),
        set_error=lambda key, **kwargs: error_calls.append((key, kwargs)),
    )
    app._qq_managed_auth_dialog = dialog
    app._qq_managed_auth_generation = 0
    app._qq_managed_auth_cancelled = False
    app._show_snackbar = lambda *_args, **_kwargs: pytest.fail(
        "recoverable QQ error must render in dialog"
    )

    async def fake_start_qq_managed_auth_from_dialog(**_kwargs):
        return "qq_auth.error.rate_limited", {"retry_after_ms": 3000}

    controller = SimpleNamespace(
        start_qq_managed_auth_from_dialog=fake_start_qq_managed_auth_from_dialog,
    )
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._start_qq_managed_auth()
    await app.page.tasks[0]()

    assert error_calls == [("qq_auth.error.rate_limited", {"retry_after_ms": 3000})]


@pytest.mark.asyncio
async def test_start_qq_managed_auth_key_unavailable_stays_recoverable_and_translation_off() -> (
    None
):
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    error_calls: list[tuple[str, dict[str, object]]] = []
    dialog = SimpleNamespace(
        qq_identity="qq-user",
        credential="credential",
        set_waiting=lambda: None,
        close=lambda: pytest.fail("key unavailable must keep the QQ auth dialog open"),
        set_error=lambda key, **kwargs: error_calls.append((key, kwargs)),
    )
    app._qq_managed_auth_dialog = dialog
    app._qq_managed_auth_generation = 0
    app._qq_managed_auth_cancelled = False
    app._show_snackbar = lambda *_args, **_kwargs: pytest.fail(
        "key unavailable must not render as success"
    )
    app.view_dashboard = SimpleNamespace(
        set_translation_enabled=lambda _enabled: pytest.fail(
            "key unavailable must not visually enable translation"
        )
    )

    async def fake_start_qq_managed_auth_from_dialog(**_kwargs):
        return "qq_auth.error.key_unavailable", {}

    async def fake_set_translation_enabled(_enabled: bool, *, allow_authorization: bool = True):
        pytest.fail("key unavailable must not enable translation")

    controller = SimpleNamespace(
        start_qq_managed_auth_from_dialog=fake_start_qq_managed_auth_from_dialog,
        set_translation_enabled=fake_set_translation_enabled,
    )
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._start_qq_managed_auth()
    await app.page.tasks[0]()

    assert error_calls == [("qq_auth.error.key_unavailable", {})]


@pytest.mark.asyncio
async def test_start_qq_managed_auth_exception_uses_safe_bounded_log() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    error_calls: list[tuple[str, dict[str, object]]] = []
    dialog = SimpleNamespace(
        qq_identity="raw-qq-user",
        credential="raw-credential",
        set_waiting=lambda: None,
        set_error=lambda key, **kwargs: error_calls.append((key, kwargs)),
    )
    app._qq_managed_auth_dialog = dialog
    app._qq_managed_auth_generation = 0
    app._qq_managed_auth_cancelled = False
    logs: list[tuple[str, object]] = []
    app._log_basic = lambda message, *, level=app_module.logging.INFO: logs.append((message, level))

    async def fake_start_qq_managed_auth_from_dialog(**_kwargs):
        raise RuntimeError("raw broker payload and raw-credential must not leak")

    controller = SimpleNamespace(
        start_qq_managed_auth_from_dialog=fake_start_qq_managed_auth_from_dialog,
    )
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._start_qq_managed_auth()
    await app.page.tasks[0]()

    assert error_calls == [("qq_auth.error.retry", {})]
    rendered_logs = repr(logs)
    assert "raw broker payload" not in rendered_logs
    assert "raw-credential" not in rendered_logs
    assert "Traceback" not in rendered_logs


def test_start_discord_managed_auth_registers_page_task_with_oauth_runtime() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    app._discord_managed_auth_dialog = SimpleNamespace(set_waiting=lambda: None)
    app._show_snackbar = lambda *_args, **_kwargs: None
    app.view_dashboard = SimpleNamespace(set_translation_enabled=lambda _enabled: None)
    controller = SimpleNamespace(
        hub=SimpleNamespace(llm=object(), translation_enabled=False),
        start_discord_managed_auth_from_dialog=lambda **_kwargs: False,
        set_translation_enabled=lambda _enabled: None,
    )
    app._ui_application = compose_test_ui_application_boundary(controller)
    app._start_discord_managed_auth()

    assert app.application.managed_auth_task_names() == ("discord-managed-auth-dialog",)
    assert len(app.page.tasks) == 1


@pytest.mark.asyncio
async def test_start_discord_managed_auth_skips_controller_start_for_stale_generation() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    app._discord_managed_auth_dialog = SimpleNamespace(set_waiting=lambda: None)
    start_calls: list[str] = []

    async def fake_start_discord_managed_auth_from_dialog(**_kwargs) -> bool:
        start_calls.append("start")
        return False

    controller = SimpleNamespace(
        start_discord_managed_auth_from_dialog=fake_start_discord_managed_auth_from_dialog,
    )
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._start_discord_managed_auth()
    app._discord_managed_auth_generation += 1
    await app.page.tasks[0]()

    assert start_calls == []


@pytest.mark.asyncio
async def test_close_oauth_runtime_blocks_late_discord_auth_ui_mutation() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    dialog = SimpleNamespace(close_calls=0, set_waiting=lambda: None)
    dialog.close = lambda: setattr(dialog, "close_calls", dialog.close_calls + 1)
    app._discord_managed_auth_dialog = dialog
    app._discord_managed_auth_generation = 0
    app._discord_managed_auth_cancelled = False
    app._discord_managed_auth_task_handle = None
    snackbar_calls: list[tuple[str, object]] = []
    dashboard_translation_calls: list[bool] = []
    start_entered = asyncio.Event()
    release_start = asyncio.Event()
    hub = SimpleNamespace(llm=object(), translation_enabled=True)
    app.view_dashboard = SimpleNamespace(
        set_translation_enabled=lambda enabled: dashboard_translation_calls.append(enabled)
    )
    app._show_snackbar = lambda message, color: snackbar_calls.append((message, color))

    async def fake_start_discord_managed_auth_from_dialog(**_kwargs) -> bool:
        start_entered.set()
        await release_start.wait()
        return True

    async def fake_set_translation_enabled(
        enabled: bool, *, allow_authorization: bool = True
    ) -> bool:
        hub.translation_enabled = enabled
        return True

    controller = SimpleNamespace(
        hub=hub,
        start_discord_managed_auth_from_dialog=fake_start_discord_managed_auth_from_dialog,
        set_translation_enabled=fake_set_translation_enabled,
    )
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._start_discord_managed_auth()
    auth_task = asyncio.create_task(app.page.tasks[0]())
    await start_entered.wait()

    await app.close_oauth_runtime()
    release_start.set()
    await auth_task

    assert app.application.managed_auth_tasks_open() is False
    assert app._discord_managed_auth_cancelled is True
    assert app._discord_managed_auth_task_handle is None
    assert snackbar_calls == []
    assert dashboard_translation_calls == []
    assert dialog.close_calls == 0


@pytest.mark.asyncio
async def test_start_discord_managed_auth_no_success_when_enable_fails() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    dialog = SimpleNamespace(set_waiting=lambda: None, close=lambda: None)
    app._discord_managed_auth_dialog = dialog
    snackbar_calls: list[tuple[str, object]] = []
    enable_calls: list[bool] = []
    dashboard_translation_calls: list[bool] = []
    app.view_dashboard = SimpleNamespace(
        set_translation_enabled=lambda enabled: dashboard_translation_calls.append(enabled)
    )
    app._show_snackbar = lambda message, color: snackbar_calls.append((message, color))

    async def fake_start_discord_managed_auth_from_dialog(**_kwargs) -> bool:
        return True

    async def fake_set_translation_enabled(
        enabled: bool, *, allow_authorization: bool = True
    ) -> bool:
        enable_calls.append(enabled)
        return False

    controller = SimpleNamespace(
        start_discord_managed_auth_from_dialog=fake_start_discord_managed_auth_from_dialog,
        set_translation_enabled=fake_set_translation_enabled,
    )
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._start_discord_managed_auth()
    await app.page.tasks[0]()

    assert enable_calls == [True]
    assert snackbar_calls == [
        (app_module.t("discord_auth.error.translation_start_failed"), app_module.COLOR_WARNING)
    ]
    assert dashboard_translation_calls == [False]


@pytest.mark.asyncio
async def test_start_discord_managed_auth_no_success_when_llm_unavailable_after_enable() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    dialog = SimpleNamespace(set_waiting=lambda: None, close=lambda: None)
    app._discord_managed_auth_dialog = dialog
    snackbar_calls: list[tuple[str, object]] = []
    enable_calls: list[bool] = []
    dashboard_translation_calls: list[bool] = []
    app.view_dashboard = SimpleNamespace(
        set_translation_enabled=lambda enabled: dashboard_translation_calls.append(enabled)
    )
    app._show_snackbar = lambda message, color: snackbar_calls.append((message, color))

    async def fake_start_discord_managed_auth_from_dialog(**_kwargs) -> bool:
        return True

    async def fake_set_translation_enabled(
        enabled: bool, *, allow_authorization: bool = True
    ) -> bool:
        enable_calls.append(enabled)
        return True

    controller = SimpleNamespace(
        hub=SimpleNamespace(llm=None, translation_enabled=False),
        start_discord_managed_auth_from_dialog=fake_start_discord_managed_auth_from_dialog,
        set_translation_enabled=fake_set_translation_enabled,
    )
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._start_discord_managed_auth()
    await app.page.tasks[0]()

    assert enable_calls == [True]
    assert snackbar_calls == [
        (app_module.t("discord_auth.error.translation_start_failed"), app_module.COLOR_WARNING)
    ]
    assert dashboard_translation_calls == [False]


@pytest.mark.asyncio
async def test_start_discord_managed_auth_failure_does_not_show_success_snackbar() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    app._discord_managed_auth_dialog = SimpleNamespace(set_waiting=lambda: None, close=lambda: None)
    snackbar_calls: list[tuple[str, object]] = []
    enable_calls: list[bool] = []
    app._show_snackbar = lambda message, color: snackbar_calls.append((message, color))

    async def fake_start_discord_managed_auth_from_dialog(**_kwargs) -> bool:
        return False

    async def fake_set_translation_enabled(
        enabled: bool, *, allow_authorization: bool = True
    ) -> None:
        enable_calls.append(enabled)

    controller = SimpleNamespace(
        start_discord_managed_auth_from_dialog=fake_start_discord_managed_auth_from_dialog,
        set_translation_enabled=fake_set_translation_enabled,
    )
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._start_discord_managed_auth()
    await app.page.tasks[0]()

    assert snackbar_calls == []
    assert enable_calls == []


@pytest.mark.asyncio
async def test_cancel_discord_managed_auth_prevents_late_success_and_enable() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    dialog = SimpleNamespace(set_waiting=lambda: None, close_calls=0)
    dialog.close = lambda: setattr(dialog, "close_calls", dialog.close_calls + 1)
    app._discord_managed_auth_dialog = dialog
    snackbar_calls: list[tuple[str, object]] = []
    enable_calls: list[bool] = []
    dashboard_translation_calls: list[bool] = []
    app.view_dashboard = SimpleNamespace(
        set_translation_enabled=lambda enabled: dashboard_translation_calls.append(enabled)
    )
    app._show_snackbar = lambda message, color: snackbar_calls.append((message, color))
    start_entered = asyncio.Event()
    release_start = asyncio.Event()

    async def fake_start_discord_managed_auth_from_dialog(**_kwargs) -> bool:
        start_entered.set()
        await release_start.wait()
        return True

    async def fake_set_translation_enabled(
        enabled: bool, *, allow_authorization: bool = True
    ) -> bool:
        enable_calls.append(enabled)
        return True

    controller = SimpleNamespace(
        start_discord_managed_auth_from_dialog=fake_start_discord_managed_auth_from_dialog,
        set_translation_enabled=fake_set_translation_enabled,
    )
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._start_discord_managed_auth()
    task = asyncio.create_task(app.page.tasks[0]())
    await start_entered.wait()

    app._cancel_discord_managed_auth()
    release_start.set()
    await task

    assert dialog.close_calls == 1
    assert snackbar_calls == []
    assert enable_calls == []
    assert dashboard_translation_calls == []


def _peer_translation_binding_app(
    *,
    eula_accepted: bool,
):
    app = TranslatorApp.__new__(TranslatorApp)
    app._log_basic = lambda *_args, **_kwargs: None
    app._log_diagnostic = lambda *_args, **_kwargs: None
    tasks: list[object] = []
    shown: list[object] = []
    enabled: list[bool] = []
    accepted: list[bool] = []

    async def set_peer_translation_enabled(value: bool) -> None:
        enabled.append(value)

    async def accept_peer_translation_eula_and_enable() -> None:
        accepted.append(True)

    app._run_page_task = lambda coroutine, *args: tasks.append(coroutine)
    app._show_peer_translation_eula = shown.append
    app._ui_application = SimpleNamespace(
        state=lambda: SimpleNamespace(peer_translation_eula_accepted=eula_accepted),
        set_peer_translation_enabled=set_peer_translation_enabled,
        accept_peer_translation_eula_and_enable=accept_peer_translation_eula_and_enable,
    )
    return app, tasks, shown, enabled, accepted


def test_peer_translation_toggle_first_enable_opens_eula_without_running_task() -> None:
    app, tasks, shown, enabled, _accepted = _peer_translation_binding_app(eula_accepted=False)

    app._on_peer_translation_toggle(True)

    assert shown == [app._accept_peer_translation_eula_and_enable]
    assert tasks == []
    assert enabled == []


def test_peer_translation_accept_binding_runs_application_port() -> None:
    app, tasks, _shown, _enabled, accepted = _peer_translation_binding_app(eula_accepted=False)

    app._accept_peer_translation_eula_and_enable()
    assert len(tasks) == 1
    asyncio.run(tasks.pop(0)())

    assert accepted == [True]


def test_peer_translation_toggle_with_existing_acceptance_enables_directly() -> None:
    app, tasks, shown, enabled, _accepted = _peer_translation_binding_app(eula_accepted=True)

    app._on_peer_translation_toggle(True)
    assert shown == []
    assert len(tasks) == 1
    asyncio.run(tasks.pop(0)())

    assert enabled == [True]


def test_peer_translation_disable_does_not_open_eula() -> None:
    app, tasks, shown, enabled, _accepted = _peer_translation_binding_app(eula_accepted=False)

    app._on_peer_translation_toggle(False)
    assert shown == []
    assert len(tasks) == 1
    asyncio.run(tasks.pop(0)())

    assert enabled == [False]


def test_gpu_provider_selection_alone_does_not_start_install() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    app._current_tab = 2
    app.view_dashboard = object()
    app.view_about = object()
    app.view_settings = SimpleNamespace(
        has_provider_changes=True,
        refresh_prompt_if_empty=lambda: None,
    )
    app.content_area = DummyContent()
    controller = SimpleNamespace(
        apply_providers=AsyncMock(),
        install_selected_gpu_model_if_needed=AsyncMock(),
    )
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._on_nav_change(2)

    assert app.page.tasks == []
    assert app.view_settings.has_provider_changes is True


@pytest.mark.asyncio
async def test_prompt_apply_keeps_dashboard_target_for_next_request() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    app.view_settings = SimpleNamespace()
    pending_settings = PromptApplyIntent("new prompt")
    current_settings = _vnext(target_language="ja")
    applied_targets: list[str] = []

    async def fake_apply_settings(settings) -> None:
        applied_targets.append(settings.intent.languages.target_language)

    controller = SimpleNamespace(
        settings=current_settings,
        apply_settings=fake_apply_settings,
    )
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._on_prompt_apply_settings(pending_settings)

    assert len(app.page.tasks) == 1
    await app.page.tasks[0]()
    assert applied_targets == ["ja"]


def _audio_test_app(controller: SimpleNamespace) -> TranslatorApp:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    app.view_settings = InlineAudioTestSettingsView()
    app._run_page_task = lambda coroutine, *args: app.page.tasks.append(coroutine)
    app._ui_application = compose_test_ui_application_boundary(controller)
    return app


def _audio_snapshot(state: str, **channels: dict[str, object]) -> dict[str, object]:
    idle = {
        "state": "off",
        "failure_reason": None,
        "failure_type": None,
        "device": {},
        "meter_level": 0.0,
        "speech_probability": 0.0,
        "speech_detected": False,
        "speech_threshold": None,
    }
    return {
        "state": state,
        "desired_active": state in {"pending", "ready", "degraded"},
        "effective_active": state in {"ready", "degraded"},
        "channels": {
            "self": {**idle, **channels.get("self_", {})},
            "peer": {**idle, **channels.get("peer", {})},
        },
        "restore_capture": [],
    }


@pytest.mark.asyncio
async def test_audio_test_opens_two_column_modal_with_live_channels_and_saved_thresholds() -> None:
    callbacks: list[object] = []
    snapshot = {"value": _audio_snapshot("pending")}

    async def fake_start_audio_test(**kwargs) -> bool:
        callbacks.append(kwargs["observation_callback"])
        return True

    controller = SimpleNamespace(
        start_audio_test=fake_start_audio_test,
        stop_audio_test=lambda: None,
        audio_test_snapshot=lambda: snapshot["value"],
        audio_test_active=True,
    )
    app = _audio_test_app(controller)

    app._on_start_audio_test()
    await app.page.tasks[0]()

    assert len(app.page.opened) == 1
    texts = _dialog_text_values(app.page.opened[0])
    assert t("settings.audio_test") in texts
    assert t("audio_test.channel.self") in texts
    assert t("audio_test.channel.peer") in texts
    dialog = app._audio_test_dialog
    assert dialog.panel("self").slider.value == 0.4
    assert dialog.panel("peer").slider.value == 0.55

    callbacks[0]("peer", (SimpleNamespace(probability=0.8, level=0.3),))
    snapshot["value"] = _audio_snapshot(
        "degraded",
        self_={
            "state": "failed",
            "failure_reason": "input_route_unavailable",
            "device": {"name": "USB Mic", "host_api": "Windows WASAPI"},
        },
        peer={
            "state": "ready",
            "speech_detected": True,
            "device": {"kind": "process", "name": "VRChat.exe"},
        },
    )
    snapshot["value"]["restore_capture"] = ["peer"]
    dialog.refresh()

    texts = _dialog_text_values(app.page.opened[0])
    assert t("audio_test.state.speech") not in texts
    assert t("audio_test.state.listening") not in texts
    assert dialog.panel("peer").status_row.visible is False
    assert dialog.panel("self").status_row.visible is True
    assert t("audio_test.error.input_route_unavailable") in texts
    assert t("audio_test.device.process", name="VRChat.exe") in texts
    assert dialog.panel("peer").history[-1] == (0.8, 0.3)
    assert "USB Mic" in texts
    assert all("·" not in text for text in texts)


@pytest.mark.asyncio
async def test_audio_test_modal_reopens_in_the_current_language() -> None:
    async def fake_start_audio_test(**_kwargs) -> bool:
        return True

    controller = SimpleNamespace(
        start_audio_test=fake_start_audio_test,
        stop_audio_test=lambda: None,
        audio_test_snapshot=lambda: _audio_snapshot("ready"),
        audio_test_active=True,
    )
    app = _audio_test_app(controller)
    set_locale("ko")
    app._on_start_audio_test()
    await app.page.tasks[0]()
    app._audio_test_dialog.close()

    set_locale("en")
    app._on_start_audio_test()
    await app.page.tasks[-1]()

    texts = _dialog_text_values(app.page.opened[-1])
    for key in ("audio_test.threshold", "audio_test.channel.self", "audio_test.channel.peer"):
        assert t_for_locale("en", key) in texts
        assert t_for_locale("ko", key) not in texts


@pytest.mark.asyncio
@pytest.mark.parametrize("already_polling", [False, True])
async def test_reopened_audio_test_only_polls_from_the_current_opening(already_polling) -> None:
    device_name = "First input"

    def snapshot():
        assert device_name is not None, "A retired dialog polled after reopen"
        return _audio_snapshot("ready", self_={"state": "ready", "device": {"name": device_name}})

    app = _audio_test_app(SimpleNamespace(audio_test_snapshot=snapshot))
    dialog = app._get_audio_test_dialog()
    dialog.open()
    old = asyncio.create_task(app.page.tasks[-1]())
    if already_polling:
        await asyncio.sleep(0)
        assert dialog.panel("self").device_text.value == "First input"

    dialog.close()
    dialog.open()
    device_name = None
    await asyncio.wait_for(old, timeout=1)
    device_name = "Current input"
    current = asyncio.create_task(app.page.tasks[-1]())
    try:
        await asyncio.sleep(0)
        assert dialog.panel("self").device_text.value == "Current input"
    finally:
        dialog.close()
        await asyncio.wait_for(current, timeout=1)


@pytest.mark.asyncio
async def test_audio_test_modal_threshold_changes_use_the_settings_view_path() -> None:
    async def fake_start_audio_test(**_kwargs) -> bool:
        return True

    controller = SimpleNamespace(
        start_audio_test=fake_start_audio_test,
        stop_audio_test=lambda: None,
        audio_test_snapshot=lambda: _audio_snapshot("ready"),
        audio_test_active=True,
    )
    app = _audio_test_app(controller)
    app._on_start_audio_test()
    await app.page.tasks[0]()

    slider = app._audio_test_dialog.panel("peer").slider
    slider.on_change_end(SimpleNamespace(control=SimpleNamespace(value=0.7)))

    assert app.view_settings.applied == [("peer", 0.7)]


@pytest.mark.asyncio
async def test_audio_test_start_failure_marks_both_channels_failed() -> None:
    async def fake_start_audio_test(**_kwargs) -> bool:
        return False

    controller = SimpleNamespace(
        start_audio_test=fake_start_audio_test,
        stop_audio_test=lambda: None,
        audio_test_snapshot=lambda: _audio_snapshot("off"),
        audio_test_active=False,
    )
    app = _audio_test_app(controller)
    app._on_start_audio_test()
    await app.page.tasks[0]()

    texts = _dialog_text_values(app.page.opened[0])
    assert texts.count(t("audio_test.error.generic")) == 2
    app._audio_test_dialog.refresh()
    app._audio_test_dialog.refresh()
    assert _dialog_text_values(app.page.opened[0]).count(t("audio_test.error.generic")) == 2
    controller.audio_test_snapshot = lambda: _audio_snapshot(
        "ready", self_={"state": "ready"}, peer={"state": "ready"}
    )
    app._audio_test_dialog.refresh()
    assert t("audio_test.error.generic") not in _dialog_text_values(app.page.opened[0])


@pytest.mark.asyncio
async def test_audio_test_backdrop_dismiss_stops_runtime() -> None:
    stop_calls: list[str] = []

    async def fake_start_audio_test(**_kwargs) -> bool:
        return True

    async def fake_stop_audio_test() -> None:
        stop_calls.append("stop")

    controller = SimpleNamespace(
        start_audio_test=fake_start_audio_test,
        stop_audio_test=fake_stop_audio_test,
        audio_test_snapshot=lambda: _audio_snapshot("ready"),
        audio_test_active=True,
    )
    app = _audio_test_app(controller)

    app._on_start_audio_test()
    await app.page.tasks[0]()

    assert len(app.page.opened) == 1
    app._audio_test_dialog._handle_dismiss(None)

    stop_task = app.page.tasks[-1]
    await stop_task()
    assert stop_calls == ["stop"]
    assert app._audio_test_dialog.is_open is False


@pytest.mark.asyncio
async def test_navigation_cleanup_closes_audio_test_modal_and_stops_runtime() -> None:
    stop_calls: list[str] = []

    async def fake_start_audio_test(**_kwargs) -> bool:
        return True

    async def fake_stop_audio_test() -> None:
        stop_calls.append("stop")

    controller = SimpleNamespace(
        start_audio_test=fake_start_audio_test,
        stop_audio_test=fake_stop_audio_test,
        audio_test_snapshot=lambda: _audio_snapshot("ready"),
        audio_test_active=True,
    )
    app = _audio_test_app(controller)

    app._on_start_audio_test()
    await app.page.tasks[0]()
    opened_dialog = app.page.opened[0]

    app._close_open_dialog_for_navigation()

    assert app.page.closed == [opened_dialog]
    await app.page.tasks[-1]()
    assert stop_calls == ["stop"]


@pytest.mark.asyncio
async def test_settings_apply_closes_audio_test_modal_only_after_the_test_stopped() -> None:
    events: list[str] = []
    snapshot = {"value": _audio_snapshot("failed")}
    controller = SimpleNamespace(audio_test_active=False)

    async def fake_start_audio_test(**_kwargs) -> bool:
        events.append("start")
        return True

    async def fake_apply_settings(settings) -> None:
        events.append(f"apply:{settings}")

    controller.start_audio_test = fake_start_audio_test
    controller.apply_settings = fake_apply_settings
    controller.stop_audio_test = lambda: events.append("stop")
    controller.audio_test_snapshot = lambda: snapshot["value"]
    app = _audio_test_app(controller)

    app._on_start_audio_test()
    await app.page.tasks[0]()

    app._on_settings_changed("threshold")
    await app.page.tasks[-1]()
    assert app.page.closed == []

    snapshot["value"] = _audio_snapshot("off")
    app._on_settings_changed("audio")
    await app.page.tasks[-1]()

    assert events == ["start", "apply:threshold", "apply:audio"]
    assert app.page.closed == [app.page.opened[0]]


def test_on_request_openrouter_pkce_reopens_existing_auth_url_while_flow_active() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    target = OpenRouterPkceTarget(selection_alias=OpenRouterSelectionAlias.GEMMA4_26B_31B_BYOK)
    reopen_calls: list[str] = []

    async def fake_connect_openrouter_via_pkce(
        *,
        target: OpenRouterPkceTarget,
        launch_source: str,
        open_browser: bool = True,
        authorization_url_sink: Callable[[str], None] | None = None,
    ) -> bool:
        return False

    controller = SimpleNamespace(
        connect_openrouter_via_pkce=fake_connect_openrouter_via_pkce,
        reopen_openrouter_pkce_authorization_url=lambda: reopen_calls.append("reopen") or True,
        settings=AppSettingsVNext(),
        config_path=Path("settings.json"),
    )
    app._ui_application = compose_test_ui_application_boundary(controller)
    app._queue_settings_mutation_task = lambda task: task().close()

    app._on_request_openrouter_pkce(target, launch_source="settings")
    app._on_request_openrouter_pkce(target, launch_source="settings")

    assert reopen_calls == ["reopen"]


@pytest.mark.asyncio
async def test_on_request_openrouter_pkce_coalesces_while_active_and_allows_retry() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    target = OpenRouterPkceTarget(selection_alias=OpenRouterSelectionAlias.GEMMA4_26B_31B_BYOK)
    pkce_calls: list[str] = []

    async def fake_connect_openrouter_via_pkce(
        *,
        target: OpenRouterPkceTarget,
        launch_source: str,
        open_browser: bool = True,
        authorization_url_sink: Callable[[str], None] | None = None,
    ) -> bool:
        pkce_calls.append(launch_source)
        return False

    controller = SimpleNamespace(
        connect_openrouter_via_pkce=fake_connect_openrouter_via_pkce,
        reopen_openrouter_pkce_authorization_url=lambda: False,
        settings=AppSettingsVNext(),
        config_path=Path("settings.json"),
    )
    app._ui_application = compose_test_ui_application_boundary(controller)
    tasks: list[object] = []
    app._queue_settings_mutation_task = tasks.append

    app._on_request_openrouter_pkce(target, launch_source="settings")
    app._on_request_openrouter_pkce(target, launch_source="settings")
    first_batch = tuple(tasks)
    for task in first_batch:
        await task()
    assert pkce_calls == ["settings"]

    app._on_request_openrouter_pkce(target, launch_source="settings")
    for task in tuple(tasks[len(first_batch) :]):
        await task()
    assert pkce_calls == ["settings", "settings"]


def test_on_nav_change_closes_open_dialog_before_switching_tabs() -> None:
    events: list[tuple[str, object]] = []

    class RecordingContent:
        def __init__(self, initial) -> None:
            self._content = initial

        @property
        def content(self):
            return self._content

        @content.setter
        def content(self, value) -> None:
            events.append(("content", value))
            self._content = value

        def update(self) -> None:
            events.append(("update", self._content))

    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    dialog = object()
    app.page.dialog = dialog

    def fake_pop_dialog():
        control = app.page.dialog
        events.append(("close", control))
        app.page.closed.append(control)
        app.page.dialog = None
        return control

    app.page.pop_dialog = fake_pop_dialog
    app._current_tab = 0
    app.view_dashboard = object()
    app.view_settings = SimpleNamespace(
        has_provider_changes=False,
        refresh_prompt_if_empty=lambda: None,
    )
    app.view_about = object()
    app.content_area = RecordingContent(app.view_dashboard)
    controller = SimpleNamespace(apply_providers=lambda _settings=None: asyncio.sleep(0))
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._on_nav_change(2)

    assert events[:3] == [
        ("close", dialog),
        ("content", app.view_settings),
        ("update", app.view_settings),
    ]
    assert app.page.closed == [dialog]


def test_apply_locale_updates_views_and_page(monkeypatch: pytest.MonkeyPatch) -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app._ui_application = compose_test_ui_application_boundary(None)
    app.page = DummyPage()
    app.page.theme_mode = ft.ThemeMode.DARK
    app.title_bar = SimpleNamespace(apply_theme=lambda mode: theme_calls.append(mode))
    theme_calls: list[ft.ThemeMode] = []
    view_calls: list[str] = []
    app.view_dashboard = SimpleNamespace(apply_locale=lambda: view_calls.append("dash"))
    app.view_settings = SimpleNamespace(apply_locale=lambda: view_calls.append("settings"))
    monkeypatch.setattr(app_module, "get_app_theme", lambda **_kwargs: "theme")
    monkeypatch.setattr(app_module, "font_for_language", lambda _code: "font")
    monkeypatch.setattr(app_module, "get_locale", lambda: "en")

    app.apply_locale()

    assert app.page.title == app_module.t("app.title")
    assert app.page.theme_mode == ft.ThemeMode.DARK
    assert theme_calls == [ft.ThemeMode.DARK]
    assert view_calls == ["dash", "settings"]
    assert app.page.updated == 1


def test_refresh_overlay_peer_contract_ignores_missing_controller() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app._ui_application = compose_test_ui_application_boundary(None)
    app.view_dashboard = SimpleNamespace(
        set_overlay_peer_contract=lambda contract: (_ for _ in ()).throw(
            AssertionError(f"unexpected dashboard contract: {contract}")
        )
    )
    app.view_settings = SimpleNamespace(
        set_overlay_peer_contract=lambda contract: (_ for _ in ()).throw(
            AssertionError(f"unexpected settings contract: {contract}")
        )
    )

    app.refresh_overlay_peer_contract()

    assert getattr(app, "overlay_peer_contract", None) is None


def test_on_overlay_state_changed_updates_settings_view_runtime_state() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    state = OverlayPeerPresentationState(
        overlay_intent_enabled=True,
        overlay_state="failed",
        overlay_failure_reason="runtime_crashed",
        peer_intent_enabled=True,
        peer_effective_enabled=False,
        peer_warning_reason="overlay_failed",
        peer_activation_starting=False,
    )
    seen: list[tuple[str, str | None, str | None, bool | None]] = []
    refreshed: list[object] = []
    controller = SimpleNamespace(overlay_peer_presentation_state=lambda: state)
    app._ui_application = compose_test_ui_application_boundary(controller)
    app.view_dashboard = SimpleNamespace(
        set_overlay_peer_contract=lambda incoming: refreshed.append(("dashboard", incoming))
    )
    app.view_settings = SimpleNamespace(
        set_overlay_runtime_state=lambda state, failure_reason=None, **kwargs: seen.append(
            (
                state,
                failure_reason,
                kwargs.get("overlay_target"),
                kwargs.get("desktop_captions_locked"),
            )
        ),
        set_overlay_peer_contract=lambda incoming: refreshed.append(("settings", incoming)),
    )

    app.on_overlay_state_changed(state="failed", failure_reason="runtime_crashed")

    assert app.overlay_state == "failed"
    assert app.overlay_failure_reason == "runtime_crashed"
    assert seen == [("failed", "runtime_crashed", None, False)]
    assert refreshed == [
        ("settings", app.overlay_peer_contract),
        ("dashboard", app.overlay_peer_contract),
    ]


@pytest.mark.asyncio
async def test_local_llm_secret_changed_forces_local_llm_rebuild() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    calls: list[bool] = []

    async def fake_apply_providers(
        _settings=None,
        *,
        force_rebuild_llm: bool = False,
    ) -> None:
        calls.append(force_rebuild_llm)

    settings = _vnext(llm="local_llm")
    controller = SimpleNamespace(settings=settings, apply_providers=fake_apply_providers)
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._on_local_llm_secret_changed()

    assert len(app.page.tasks) == 1
    await app.page.tasks[0]()
    assert calls == [True]


@pytest.mark.asyncio
async def test_local_llm_secret_changed_ignores_non_local_llm_provider() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    calls: list[bool] = []

    async def fake_apply_providers(
        _settings=None,
        *,
        force_rebuild_llm: bool = False,
    ) -> None:
        calls.append(force_rebuild_llm)

    settings = _vnext(llm="openai")
    controller = SimpleNamespace(settings=settings, apply_providers=fake_apply_providers)
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._on_local_llm_secret_changed()

    assert len(app.page.tasks) == 1
    await app.page.tasks[0]()
    assert calls == []


def test_toggle_handlers_do_not_log_click_requests() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    app.overlay_state = "connected"
    app.overlay_failure_reason = "runtime_crashed"
    app.view_dashboard = SimpleNamespace(is_translation_on=False, is_stt_on=True)

    controller = RuntimeLoggingController()

    async def fake_translation(enabled: bool, *, allow_authorization: bool = True) -> None:
        _ = enabled

    async def fake_stt(enabled: bool) -> None:
        _ = enabled

    async def fake_overlay(enabled: bool) -> None:
        _ = enabled

    controller.set_translation_enabled = fake_translation
    controller.set_stt_enabled = fake_stt
    controller.set_overlay_enabled = fake_overlay
    app._ui_application = compose_test_ui_application_boundary(controller)

    app._on_translation_toggle(True)
    app._on_stt_toggle(False)
    app._on_overlay_toggle(True)

    assert controller.basic_messages == []
    assert controller.detailed_messages == []


def test_on_overlay_state_changed_synchronizes_every_notification_without_duplicate_logs() -> None:
    controller = RuntimeLoggingController()
    app = TranslatorApp.__new__(TranslatorApp)
    app._ui_application = compose_test_ui_application_boundary(controller)
    seen: list[tuple[str, str | None, str | None, bool | None]] = []
    app.overlay_state = "off"
    app.view_settings = SimpleNamespace(
        set_overlay_runtime_state=lambda state, failure_reason=None, **kwargs: seen.append(
            (
                state,
                failure_reason,
                kwargs.get("overlay_target"),
                kwargs.get("desktop_captions_locked"),
            )
        )
    )

    app.on_overlay_state_changed(state="failed", failure_reason="runtime_crashed")
    app.on_overlay_state_changed(state="failed", failure_reason="runtime_crashed")

    assert controller.basic_messages == []
    assert controller.detailed_messages == []
    assert app.overlay_state == "failed"
    assert app.overlay_failure_reason == "runtime_crashed"
    assert seen == [
        ("failed", "runtime_crashed", None, False),
        ("failed", "runtime_crashed", None, False),
    ]


@pytest.mark.asyncio
async def test_on_language_change_updates_settings_and_shows_warning(monkeypatch) -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    settings = AppSettingsVNext()
    seen = []

    async def fake_on_dashboard_language_change(change) -> None:
        seen.append(change)

    warning = SimpleNamespace(key="dashboard.warn_stt_key", language_code="ko")
    monkeypatch.setattr(
        app_module, "get_stt_compatibility_warning", lambda *_args, **_kwargs: warning
    )
    controller = SimpleNamespace(
        settings=settings,
        on_dashboard_language_change=fake_on_dashboard_language_change,
    )
    app._ui_application = compose_test_ui_application_boundary(controller)

    change = app_module.LanguageSelectionChange(
        source_code="ja",
        target_code="fr",
        peer_source_code="",
        peer_target_code="it",
        peer_source_mode="manual",
        recent_source_codes=("ja",),
        recent_target_codes=("fr",),
    )
    app._on_language_change(change)

    assert settings.intent.languages.source_language == "ko"
    assert settings.intent.languages.target_language == "en"
    assert len(app.page.opened) == 1
    assert len(app.page.tasks) == 1
    await app.page.tasks[0]()
    assert seen == [change]


@pytest.mark.asyncio
async def test_on_language_change_forwards_automatic_peer_mode(
    monkeypatch,
) -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    settings = AppSettingsVNext()
    seen = []

    async def callback(change) -> None:
        seen.append(change)

    monkeypatch.setattr(app_module, "get_stt_compatibility_warning", lambda *_args: None)
    controller = SimpleNamespace(settings=settings, on_dashboard_language_change=callback)
    app._ui_application = compose_test_ui_application_boundary(controller)

    change = app_module.LanguageSelectionChange(
        source_code="ko",
        target_code="en",
        peer_source_code="ja",
        peer_target_code="fr",
        peer_source_mode="auto",
        recent_source_codes=(),
        recent_target_codes=(),
    )
    app._on_language_change(change)
    await app.page.tasks[0]()

    assert seen == [change]


@pytest.mark.asyncio
async def test_on_verify_api_key_persists_and_updates_dashboard_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.view_dashboard = SimpleNamespace(
        stt_calls=[],
        trans_calls=[],
        set_stt_needs_key=lambda value, update_ui=False: app.view_dashboard.stt_calls.append(
            (value, update_ui)
        ),
        set_translation_needs_key=lambda value, update_ui=False: (
            app.view_dashboard.trans_calls.append((value, update_ui))
        ),
    )

    async def fake_verify(provider: str, key: str):
        _ = key
        return ProviderCredentialVerificationOutcome(
            status="verified" if provider in {"deepgram", "deepseek"} else "failed",
            provider=provider,
            error_text="ok",
        )

    settings = SimpleNamespace(
        api_key_verified=SimpleNamespace(
            deepgram=False,
            soniox=False,
            gemini=False,
            openrouter=False,
            deepseek=False,
            alibaba_beijing=False,
            alibaba_singapore=False,
        )
    )
    saves: list[tuple[str, str, bool]] = []

    def persist_verification(provider: str, key: str, success: bool) -> None:
        setattr(settings.api_key_verified, provider, success)
        saves.append((provider, key, success))

    controller = SimpleNamespace(
        verify_api_key=fake_verify,
        persist_api_key_verification=persist_verification,
        settings=settings,
        config_path="settings.json",
    )
    app._ui_application = compose_test_ui_application_boundary(controller)

    deepgram_result = await app._on_verify_api_key("deepgram", "k")
    gemini_result = await app._on_verify_api_key("gemini", "k")
    openrouter_result = await app._on_verify_api_key("openrouter", "k")
    deepseek_result = await app._on_verify_api_key("deepseek", "k")

    assert deepgram_result == ProviderCredentialVerificationOutcome(
        status="verified", provider="deepgram", error_text="ok"
    )
    assert gemini_result == ProviderCredentialVerificationOutcome(
        status="failed", provider="gemini", error_text="ok"
    )
    assert openrouter_result == ProviderCredentialVerificationOutcome(
        status="failed", provider="openrouter", error_text="ok"
    )
    assert deepseek_result == ProviderCredentialVerificationOutcome(
        status="verified", provider="deepseek", error_text="ok"
    )
    assert settings.api_key_verified.deepgram is True
    assert settings.api_key_verified.gemini is False
    assert settings.api_key_verified.openrouter is False
    assert settings.api_key_verified.deepseek is True
    assert app.view_dashboard.stt_calls[-1] == (True, False)
    assert app.view_dashboard.trans_calls[-1] == (False, False)
    assert len(saves) == 4


@pytest.mark.asyncio
async def test_on_verify_api_key_skips_persistence_for_stale_field_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.view_settings = SimpleNamespace(_gemini_key=SimpleNamespace(value="new-key"))
    app.view_dashboard = SimpleNamespace(
        stt_calls=[],
        trans_calls=[],
        set_stt_needs_key=lambda value, update_ui=False: app.view_dashboard.stt_calls.append(
            (value, update_ui)
        ),
        set_translation_needs_key=lambda value, update_ui=False: (
            app.view_dashboard.trans_calls.append((value, update_ui))
        ),
    )

    async def fake_verify(provider: str, key: str):
        assert (provider, key) == ("gemini", "old-key")
        return ProviderCredentialVerificationOutcome(
            status="verified", provider=provider, error_text="ok"
        )

    settings = SimpleNamespace(
        api_key_verified=SimpleNamespace(
            gemini=False,
        )
    )
    saves: list[tuple[str, str, bool]] = []
    controller = SimpleNamespace(
        verify_api_key=fake_verify,
        persist_api_key_verification=lambda provider, key, success: saves.append(
            (provider, key, success)
        ),
        settings=settings,
        config_path="settings.json",
    )
    app._ui_application = compose_test_ui_application_boundary(controller)

    result = await app._on_verify_api_key("gemini", "old-key")

    assert result == ProviderCredentialVerificationOutcome(
        status="verified", provider="gemini", error_text="ok"
    )
    assert settings.api_key_verified.gemini is False
    assert saves == []
    assert app.view_dashboard.stt_calls == []
    assert app.view_dashboard.trans_calls == []


def test_show_snackbar_opens_page_snackbar() -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()

    app._show_snackbar("hello", "green", duration=1234)

    assert len(app.page.opened) == 1
    snackbar = app.page.opened[0]
    assert snackbar.duration == 1234


def test_show_founder_letter_dialog_opens_with_locale_readme_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    captured: dict[str, object] = {}
    pkce_calls: list[tuple[AppSettingsVNext, str]] = []
    opened_urls: list[str] = []
    previous_locale = i18n_module.get_locale()

    class FakeFounderLetterDialog:
        def __init__(
            self, page, *, on_readme=None, on_chatgpt=None, on_connect=None, on_contact=None
        ):
            captured["page"] = page
            captured["on_readme"] = on_readme
            captured["on_connect"] = on_connect
            captured["on_contact"] = on_contact

        def open(self) -> None:
            captured["opened"] = True

    monkeypatch.setattr(app_module, "FounderLetterDialog", FakeFounderLetterDialog)
    monkeypatch.setattr(app_module.webbrowser, "open", lambda url: opened_urls.append(url))
    monkeypatch.setattr(
        app,
        "_on_request_openrouter_pkce",
        lambda target_settings, *, launch_source="settings": pkce_calls.append(
            (target_settings, launch_source)
        ),
    )

    try:
        i18n_module.set_locale("ko")

        app.show_founder_letter_dialog()

        assert captured["page"] is app.page
        assert captured["opened"] is True
        assert callable(captured["on_readme"])
        assert captured["on_connect"] is None
        assert captured["on_contact"] is None
        captured["on_readme"]()
    finally:
        i18n_module.set_locale(previous_locale)

    assert pkce_calls == []
    assert opened_urls == [
        "https://github.com/kapitalismho/PuriPuly-heart/blob/dev/docs/readme/README.ko.md#자신의-api-키-사용하기"
    ]


@pytest.mark.asyncio
async def test_check_and_notify_update_handles_none_and_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = DummyPage()
    marked = []

    async def no_update():
        return None

    await _check_and_notify_update(
        page, load_update_info=no_update, on_launch_snackbar_shown=marked.append
    )
    assert page.opened == []
    assert marked == []

    update_info = SimpleNamespace(version="9.9.9", download_url="https://example.com")

    async def has_update():
        return update_info

    opened_urls: list[str] = []
    monkeypatch.setattr(app_module.webbrowser, "open", lambda url: opened_urls.append(url))
    monkeypatch.setattr(
        app_module.ft, "Icon", lambda *args, **kwargs: SimpleNamespace(args=args, kwargs=kwargs)
    )
    monkeypatch.setattr(
        app_module.ft,
        "TextButton",
        lambda *args, **kwargs: SimpleNamespace(on_click=kwargs.get("on_click")),
    )
    await _check_and_notify_update(
        page, load_update_info=has_update, on_launch_snackbar_shown=marked.append
    )

    assert len(page.opened) == 1
    snackbar = page.opened[0]
    assert marked == [snackbar]
    download_btn = snackbar.content.controls[2]
    download_btn.on_click(None)
    assert opened_urls == ["https://example.com"]
    assert page.updated == 1


@pytest.mark.asyncio
async def test_check_and_notify_update_swallows_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    page = DummyPage()
    app = TranslatorApp.__new__(TranslatorApp)
    controller = RuntimeLoggingController()
    app._ui_application = compose_test_ui_application_boundary(controller)

    async def raise_error():
        raise RuntimeError("network down")

    marked = []
    diagnostics = await _check_and_notify_update(
        page, load_update_info=raise_error, on_launch_snackbar_shown=marked.append
    )
    assert marked == []
    assert page.opened == []
    assert controller.basic_messages == []
    assert controller.detailed_messages == []
    assert diagnostics.code == "ui_boundary_failed"
    assert diagnostics.fields["exception_class"] == "RuntimeError"
    assert "network down" not in repr(diagnostics)


@pytest.mark.asyncio
async def test_shutdown_is_idempotent_and_cancels_tracked_page_tasks() -> None:
    stop_calls = 0
    background_cancelled = asyncio.Event()

    class Controller:
        async def stop(self) -> None:
            nonlocal stop_calls
            stop_calls += 1
            await asyncio.sleep(0)

    async def background() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            background_cancelled.set()

    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    controller = Controller()
    app._ui_application = _application_boundary_with_stop(controller)
    app._shutdown_lock = None
    app._shutdown_complete = False
    app._shutting_down = False
    app._settings_mutation_queue = [object()]
    foundation_runtime = app._ensure_foundation_runtime()
    foundation_runtime._tracked_tasks = {asyncio.create_task(background())}

    await asyncio.gather(app.shutdown(), app.shutdown())

    assert stop_calls == 1
    assert background_cancelled.is_set()
    assert foundation_runtime.snapshot.tracked_task_count == 0
    assert app._settings_mutation_queue == []


@pytest.mark.asyncio
async def test_main_gui_registers_awaited_idempotent_page_lifecycle_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = DummyPage()
    lifecycle_events: list[str] = []

    class Controller:
        async def start(self) -> None:
            lifecycle_events.append("started")

        async def stop(self) -> None:
            lifecycle_events.append("stop_started")
            await asyncio.sleep(0)
            lifecycle_events.append("stop_completed")

    def fake_init(
        self,
        incoming_page,
        *,
        config_path,
        application_factory,
        debug_ui_preview=False,
        runtime_logging_sinks=None,
        vrchat_osc_presence=None,
    ) -> None:
        _ = (
            config_path,
            application_factory,
            debug_ui_preview,
            runtime_logging_sinks,
            vrchat_osc_presence,
        )
        self.page = incoming_page
        backend = Controller()
        self._ui_application = _application_boundary_with_stop(backend)
        self._tracked_page_tasks = set()
        self._shutdown_lock = None
        self._shutdown_complete = False
        self._shutting_down = False
        self._settings_mutation_queue = []
        self.schedule_after_launch_tasks = lambda: None

    monkeypatch.setattr(TranslatorApp, "__init__", fake_init)

    await app_module.main_gui(
        page,
        config_path=Path("settings.json"),
        application_factory=_construction_application_factory,
    )

    assert asyncio.iscoroutinefunction(page.on_close)
    assert page.on_close == page.on_disconnect

    await asyncio.gather(page.on_close(None), page.on_disconnect(None))

    assert lifecycle_events == ["started", "stop_started", "stop_completed"]
    assert page.tasks == []


def _managed_dialog_app(source, login, *, activation=True, failure_key=None, prompt=None):
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    app._mark_launch_high_priority_feedback_shown = lambda *_args: None
    notifications = []
    visuals = []
    hub = SimpleNamespace(llm=object(), translation_enabled=False)

    async def enable(enabled, *, allow_authorization=True):
        hub.translation_enabled = bool(enabled and activation)
        return activation

    backend = SimpleNamespace(
        hub=hub,
        start_qq_managed_auth_from_dialog=login,
        start_discord_managed_auth_from_dialog=login,
        set_translation_enabled=enable,
        dashboard_managed_auth_prompt_kind=lambda: prompt[0] if prompt else source,
        managed_auth_last_failure_kind=lambda: (
            "idle_resumable"
            if failure_key and failure_key.endswith("recovery_pending")
            else "failed"
        ),
        managed_auth_last_message_key=lambda: failure_key,
    )
    app._ui_application = compose_test_ui_application_boundary(backend)
    app._show_snackbar = lambda message, color: notifications.append((message, color))
    app._set_dashboard_translation_visual_state = visuals.append
    if source == "qq":
        app.show_qq_managed_auth_dialog()
        dialog = app._qq_managed_auth_dialog
        dialog._qq_identity_field.value = "qq-user"
        dialog._credential_field.value = "a" * 64
    else:
        app.show_discord_managed_auth_dialog()
        dialog = app._discord_managed_auth_dialog
    return app, dialog, notifications, visuals


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["qq", "discord"])
@pytest.mark.parametrize("warmup_fails", [False, True])
async def test_managed_auth_waits_for_owned_activation_before_reporting_result(
    source, warmup_fails
) -> None:
    app = TranslatorApp.__new__(TranslatorApp)
    app.page = DummyPage()
    app._mark_launch_high_priority_feedback_shown = lambda *_args: None
    hub = SimpleNamespace(llm=object(), translation_enabled=False)
    notifications, visuals, runtime_values, starting_values = [], [], [], []
    entered, release = asyncio.Event(), asyncio.Event()
    state = TranslationEnableState(
        runtime_available=True,
        translation_enabled=False,
        llm_available=True,
        settings_available=True,
        provider_name="openrouter",
        qwen_region=None,
        managed_selected=True,
        managed_china=source == "qq",
        managed_local_key_available=True,
        managed_release_service_available=True,
        ingress_frozen=False,
    )

    def set_runtime(enabled):
        runtime_values.append(enabled)
        hub.translation_enabled = enabled

    async def warmup():
        entered.set()
        await release.wait()
        if warmup_fails:
            raise RuntimeError("isolated provider warmup failure")

    prepare = AsyncMock(return_value=ManagedTranslationPreparation(ready=True))
    owner = TranslationEnableOwner(
        state_provider=lambda: replace(state, translation_enabled=hub.translation_enabled),
        managed_prepare=prepare,
        founder_route=AsyncMock(return_value=False),
        pending_sink=lambda _pending: None,
        runtime_ensurer=AsyncMock(return_value=True),
        usage_refresh_sink=lambda: None,
        usage_refresh_now=AsyncMock(),
        runtime_sink=set_runtime,
        dashboard_sink=lambda _enabled: None,
        clear_context=lambda: None,
        warmup=warmup,
        message_sink=lambda *_args: None,
        qq_dialog_sink=lambda: None,
        result_sink=lambda _result: None,
        log_basic=lambda _message: None,
        log_diagnostic=lambda _message: None,
        log_error=lambda _message: None,
        founder_letter_sink=lambda: None,
        starting_sink=starting_values.append,
    )
    login = AsyncMock(return_value=True)
    app._ui_application = compose_test_ui_application_boundary(
        SimpleNamespace(
            hub=hub,
            start_qq_managed_auth_from_dialog=login,
            start_discord_managed_auth_from_dialog=login,
            set_translation_enabled=owner.set_enabled,
            dashboard_managed_auth_prompt_kind=lambda: source,
        )
    )
    app._show_snackbar = lambda message, color: notifications.append((message, color))
    app._set_dashboard_translation_visual_state = visuals.append
    getattr(app, f"show_{source}_managed_auth_dialog")()
    dialog = getattr(app, f"_{source}_managed_auth_dialog")
    if source == "qq":
        dialog._qq_identity_field.value = "qq-user"
        dialog._credential_field.value = "a" * 64
    start = getattr(app, f"_start_{source}_managed_auth")
    start()
    generation = getattr(app, f"_{source}_managed_auth_generation")
    task = asyncio.create_task(app.page.tasks[0]())
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert hub.translation_enabled is True
        assert starting_values == [True]
        assert dialog.is_waiting is True
        assert app.application.dashboard_managed_auth_action() == "in_progress"
        assert visuals == []
        assert notifications == []
        start()
        assert getattr(app, f"_{source}_managed_auth_generation") == generation
        assert len(app.page.tasks) == 1
    finally:
        release.set()
        await task
    ready = not warmup_fails
    prepare.assert_awaited_once_with(True)
    login.assert_awaited_once()
    assert runtime_values == ([True, False] if warmup_fails else [True])
    assert hub.translation_enabled is ready
    assert starting_values == [True, False]
    assert dialog.is_open is False
    assert dialog.is_waiting is False
    assert visuals == [ready]
    message_key = (
        f"{source}_auth.success" if ready else f"{source}_auth.error.translation_start_failed"
    )
    assert notifications == [
        (
            app_module.t(message_key),
            app_module.COLOR_SUCCESS if ready else app_module.COLOR_WARNING,
        )
    ]
    assert app.application.managed_auth_task_names() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["qq", "discord"])
async def test_repeated_submit_cannot_supersede_admitted_generation(source) -> None:
    calls = []

    async def login(**kwargs):
        calls.append(kwargs)
        return True

    app, dialog, notifications, visuals = _managed_dialog_app(source, login)
    start = getattr(app, f"_start_{source}_managed_auth")
    start()
    generation = getattr(app, f"_{source}_managed_auth_generation")
    assert dialog.is_waiting is True
    assert app.application.dashboard_managed_auth_action() == "in_progress"
    start()
    assert getattr(app, f"_{source}_managed_auth_generation") == generation
    assert len(app.page.tasks) == 1
    await app.page.tasks[0]()
    assert len(calls) == 1
    assert app.application.managed_auth_task_names() == ()
    assert dialog.is_open is False
    assert visuals == [True]
    assert notifications == [(app_module.t(f"{source}_auth.success"), app_module.COLOR_SUCCESS)]


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["qq", "discord"])
@pytest.mark.parametrize("outcome", ["exhausted", "terminal", "exception"])
async def test_finished_auth_task_exposes_action_and_can_retry(source, outcome) -> None:
    calls = []
    failure_key = (
        f"{source}_auth.error.recovery_pending"
        if outcome == "exhausted"
        else f"{source}_auth.error.authorization_expired"
    )

    async def login(**kwargs):
        calls.append(kwargs)
        if len(calls) > 1:
            return True
        if outcome == "exception":
            raise RuntimeError("private response")
        return (failure_key, {}) if source == "qq" else False

    app, dialog, notifications, visuals = _managed_dialog_app(
        source, login, failure_key=failure_key
    )
    start = getattr(app, f"_start_{source}_managed_auth")
    start()
    await app.page.tasks[0]()
    assert dialog.is_open is True
    assert dialog.is_waiting is False
    assert dialog._dialog.modal is False
    assert app.application.managed_auth_task_names() == ()
    assert app.application.dashboard_managed_auth_action() != "in_progress"
    assert visuals == []
    assert notifications == []
    assert dialog._continue_button is not None
    dialog._continue_button.on_click(None)
    assert dialog.is_waiting is True
    assert len(app.page.tasks) == 2
    await app.page.tasks[1]()
    assert len(calls) == 2
    assert dialog.is_open is False
    assert visuals == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["qq", "discord"])
async def test_auth_success_with_failed_activation_is_not_auth_failure_or_spinner(source) -> None:
    async def login(**_kwargs):
        return True

    app, dialog, notifications, visuals = _managed_dialog_app(source, login, activation=False)
    getattr(app, f"_start_{source}_managed_auth")()
    await app.page.tasks[0]()
    assert dialog.is_open is False
    assert dialog.is_waiting is False
    assert visuals == [False]
    assert notifications == [
        (app_module.t(f"{source}_auth.error.translation_start_failed"), app_module.COLOR_WARNING)
    ]
    assert app.application.managed_auth_task_names() == ()


@pytest.mark.asyncio
async def test_source_switch_keeps_admitted_task_and_rejects_other_source_submission() -> None:
    calls = []
    prompt = ["qq"]

    async def login(**kwargs):
        calls.append(kwargs)
        return True

    app, qq_dialog, notifications, visuals = _managed_dialog_app("qq", login, prompt=prompt)
    app._start_qq_managed_auth()
    prompt[0] = "discord"
    app.show_discord_managed_auth_dialog()
    discord_dialog = app._discord_managed_auth_dialog
    app._start_discord_managed_auth()
    assert discord_dialog.is_waiting is False
    assert not hasattr(app, "_discord_managed_auth_generation")
    assert app.application.managed_auth_task_names() == ("qq-managed-auth-dialog",)
    await app.page.tasks[0]()
    assert len(calls) == 1
    assert visuals == []
    assert notifications == []
    assert qq_dialog.is_waiting is False
    assert app.application.managed_auth_task_names() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["qq", "discord"])
async def test_ui_cancel_keeps_settlement_owned_and_blocks_repeated_submit(source) -> None:
    entered = asyncio.Event()
    cancelling = asyncio.Event()
    release = asyncio.Event()

    async def login(**_kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelling.set()
            await release.wait()
            return True

    app, dialog, notifications, visuals = _managed_dialog_app(source, login)
    start = getattr(app, f"_start_{source}_managed_auth")
    start()
    task = asyncio.create_task(app.page.tasks[0]())
    await entered.wait()
    getattr(app, f"_cancel_{source}_managed_auth")()
    await cancelling.wait()
    assert dialog.is_open is False
    assert app.application.managed_auth_task_names() == (f"{source}-managed-auth-dialog",)
    generation = getattr(app, f"_{source}_managed_auth_generation")
    start()
    assert getattr(app, f"_{source}_managed_auth_generation") == generation
    assert len(app.page.tasks) == 1
    assert not task.done()
    release.set()
    await task
    assert app.application.managed_auth_task_names() == ()
    assert notifications == []
    assert visuals == []


@pytest.mark.parametrize("source", ["qq", "discord"])
def test_rejected_page_task_admission_restores_actionable_dialog(source) -> None:
    async def login(**_kwargs):
        pytest.fail("Unadmitted auth must never execute")

    app, dialog, notifications, visuals = _managed_dialog_app(source, login)
    app._run_page_task = lambda _factory: None
    getattr(app, f"_start_{source}_managed_auth")()
    assert getattr(app, f"_{source}_managed_auth_generation") == 0
    assert dialog.is_open is True
    assert dialog.is_waiting is False
    assert dialog._continue_button is not None
    assert app.application.managed_auth_task_names() == ()
    assert notifications == []
    assert visuals == []


@pytest.mark.asyncio
async def test_audio_test_dismiss_preempts_gated_settings_start_and_allows_later_start() -> None:
    from tests.app.test_audio_test_session_owner import Harness

    harness = Harness()
    entered = asyncio.Event()
    release = asyncio.Event()
    original = harness.control.set_enabled
    opened = []

    async def pause(channel, enabled):
        await original(channel, enabled)
        if channel == "peer" and not enabled:
            entered.set()
            await release.wait()

    harness.control.set_enabled = pause
    for channel, opener in harness.openers.items():
        open_source = opener.open

        async def open_owned(*, on_acquired, channel=channel, open_source=open_source):
            opened.append(channel)
            return await open_source(on_acquired=on_acquired)

        opener.open = open_owned
    controller = SimpleNamespace(
        start_audio_test=harness.owner.start,
        stop_audio_test=harness.owner.stop,
        audio_test_snapshot=lambda: harness.owner.snapshot,
        audio_test_active=False,
    )
    app = _audio_test_app(controller)
    app._on_start_audio_test()
    starting = asyncio.create_task(app.page.tasks[0]())
    stopping = None
    try:
        await entered.wait()
        assert app._settings_mutation_worker_active
        app._audio_test_dialog._handle_dismiss(None)
        stopping = asyncio.create_task(app.page.tasks[-1]())
        await asyncio.sleep(0)
        release.set()
        await asyncio.wait_for(asyncio.gather(starting, stopping), timeout=2)
        assert not app._settings_mutation_worker_active
        assert not harness.owner.active
        assert harness.owner.snapshot["state"] == "off"
        assert opened == []
        assert harness.control.enabled == {"self": True, "peer": True}
        app._on_start_audio_test()
        await app.page.tasks[-1]()
        harness.sources["self"].feed(0.0)
        assert await harness.owner.wait_ready()
        assert set(opened) == {"self", "peer"}
        app._audio_test_dialog._handle_dismiss(None)
        await app.page.tasks[-1]()
        assert harness.owner.snapshot["state"] == "off"
        assert all(source.closed for source in harness.sources.values())
    finally:
        release.set()
        await asyncio.gather(
            *(task for task in (starting, stopping) if task is not None), return_exceptions=True
        )
        await harness.owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("locale", ("en", "ko", "ja", "ru", "zh-CN"))
async def test_audio_open_failures_are_channel_specific_persistent_and_recover(locale) -> None:
    previous_locale = i18n_module.get_locale()
    i18n_module.set_locale(locale)
    snapshot = {
        "value": _audio_snapshot(
            "failed",
            self_={"state": "failed", "failure_reason": "source_open_failed"},
            peer={"state": "ready"},
        )
    }

    async def start(**_kwargs):
        return True

    controller = SimpleNamespace(
        start_audio_test=start,
        stop_audio_test=lambda: None,
        audio_test_snapshot=lambda: snapshot["value"],
        audio_test_active=False,
    )
    app = _audio_test_app(controller)
    try:
        app._on_start_audio_test()
        await app.page.tasks[0]()
        dialog = app._audio_test_dialog
        dialog.refresh()
        self_failure = dialog.panel("self").status_text.value
        assert self_failure
        assert not self_failure.startswith("audio_test.")
        snapshot["value"]["channels"]["peer"] = {
            "state": "failed",
            "failure_reason": "source_open_failed",
        }
        dialog.refresh()
        peer_failure = dialog.panel("peer").status_text.value
        assert peer_failure
        assert not peer_failure.startswith("audio_test.")
        assert peer_failure != self_failure
        dialog.refresh()
        dialog.refresh()
        assert dialog.panel("self").status_text.value == self_failure
        assert dialog.panel("peer").status_text.value == peer_failure
        snapshot["value"] = _audio_snapshot(
            "degraded",
            self_={"state": "ready"},
            peer={"state": "failed", "failure_reason": "target_unavailable"},
        )
        dialog.refresh()
        target_failure = dialog.panel("peer").status_text.value
        assert target_failure
        assert not target_failure.startswith("audio_test.")
        assert target_failure not in {self_failure, peer_failure}
        dialog.refresh()
        assert dialog.panel("peer").status_text.value == target_failure
        assert dialog.panel("self").status_text.value not in {self_failure, peer_failure}
        snapshot["value"] = _audio_snapshot(
            "failed",
            self_={"state": "failed", "failure_reason": "vad_unavailable"},
            peer={"state": "failed", "failure_reason": "vad_unavailable"},
        )
        dialog.refresh()
        assert dialog.panel("self").status_text.value == dialog.panel("peer").status_text.value
        snapshot["value"] = _audio_snapshot(
            "ready", self_={"state": "ready"}, peer={"state": "ready"}
        )
        dialog.refresh()
        assert dialog.panel("self").status_text.value not in {self_failure, peer_failure}
        assert dialog.panel("peer").status_text.value not in {self_failure, peer_failure}
    finally:
        app._audio_test_dialog.close()
        i18n_module.set_locale(previous_locale)
