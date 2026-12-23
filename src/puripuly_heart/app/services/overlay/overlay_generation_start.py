from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Literal, cast

from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.config.resolved import OVERLAY_TARGET_DESKTOP, ResolvedOverlayConfig
from puripuly_heart.core.clock import Clock
from puripuly_heart.core.overlay.bridge import OverlayBridge
from puripuly_heart.core.overlay.diagnostics import OverlayDiagnosticsRecorder
from puripuly_heart.core.overlay.presenter import OverlayPresenter
from puripuly_heart.core.overlay.process import (
    OverlayProcessManager,
    OverlayProcessRunner,
)
from puripuly_heart.core.readings import ReadingService
from puripuly_heart.core.runtime.overlay import OverlayRuntimeHandle

OverlayGenerationStartStatus = Literal[
    "connected",
    "detached",
    "failed",
    "stale",
    "stopped",
]
OverlayGenerationRequestFactory = Callable[[], "OverlayGenerationStartRequest"]
OverlayGenerationRuntimeLogger = Callable[..., object]
OverlayGenerationFailureLogger = Callable[[str, int, Exception], None]
OverlayGenerationIsCurrent = Callable[[OverlayRuntimeHandle, str | None], bool]
OverlayGenerationCloseStale = Callable[[OverlayRuntimeHandle], Coroutine[object, object, None]]
OverlayGenerationReplaceSink = Callable[[OverlayPresenter], Coroutine[object, object, None]]
OverlayGenerationSetDiagnostics = Callable[[OverlayDiagnosticsRecorder], None]
OverlayGenerationSetTarget = Callable[[str], None]
OverlayGenerationCalibrationSnapshot = Callable[[], OverlayCalibration]
OverlayGenerationLocale = Callable[[], str]
OverlayGenerationLogDir = Callable[[], str]
OverlayGenerationDesktopControls = Callable[
    [ResolvedOverlayConfig],
    list[dict[str, object]],
]
OverlayGenerationSetInteractionMode = Callable[[str | None], None]
OverlayGenerationTrackBounds = Callable[[dict[str, object]], None]
OverlayGenerationProcessRunnerFactory = Callable[
    [str, object | None],
    OverlayProcessRunner,
]
OverlayGenerationRendererEvents = Callable[
    [asyncio.Queue[dict[str, object]], str],
    Coroutine[object, object, None],
]
OverlayGenerationFailureHandler = Callable[[str | None], Coroutine[object, object, None]]
OverlayGenerationConnectedHandler = Callable[[], None]
OverlayGenerationRefresh = Callable[[], Coroutine[object, object, None]]
OverlayGenerationFirstVisible = Callable[[OverlayRuntimeHandle, str | None], None]
OverlayGenerationMonitor = Callable[
    [OverlayProcessManager, asyncio.Future[None], OverlayRuntimeHandle, str],
    Coroutine[object, object, None],
]


@dataclass(frozen=True, slots=True)
class OverlayGenerationStartRequest:
    config: ResolvedOverlayConfig
    target: str
    clock: Clock
    startup_timeout_ms: int
    fallback_reason: str | None = None
    translation_enabled: bool = True

    @property
    def desktop(self) -> bool:
        return self.target == OVERLAY_TARGET_DESKTOP

    @property
    def vr_compatibility_mode(self) -> bool | None:
        return None if self.desktop else self.config.vr_compatibility_mode


@dataclass(frozen=True, slots=True)
class OverlayGenerationStartEffects:
    log_runtime: OverlayGenerationRuntimeLogger
    log_failure: OverlayGenerationFailureLogger
    is_current: OverlayGenerationIsCurrent
    close_stale: OverlayGenerationCloseStale
    replace_sink: OverlayGenerationReplaceSink
    set_diagnostics: OverlayGenerationSetDiagnostics
    set_target: OverlayGenerationSetTarget
    calibration_snapshot: OverlayGenerationCalibrationSnapshot
    locale: OverlayGenerationLocale
    log_dir: OverlayGenerationLogDir
    build_desktop_controls: OverlayGenerationDesktopControls
    set_interaction_mode: OverlayGenerationSetInteractionMode
    track_bounds_control: OverlayGenerationTrackBounds
    process_runner: OverlayGenerationProcessRunnerFactory
    run_renderer_events: OverlayGenerationRendererEvents
    handle_failure: OverlayGenerationFailureHandler
    mark_connected: OverlayGenerationConnectedHandler
    refresh_dependencies: OverlayGenerationRefresh
    watch_runtime: OverlayGenerationMonitor
    notify_first_visible: OverlayGenerationFirstVisible | None = None


@dataclass(frozen=True, slots=True)
class OverlayGenerationStartDiagnostic:
    outcome: Literal["cancelled", "connected", "detached", "failed", "stale", "stopped"]
    target: str | None
    overlay_instance_id: str | None
    failure_type: str | None = None


OverlayGenerationStartDiagnosticSink = Callable[[OverlayGenerationStartDiagnostic], None]


@dataclass(slots=True)
class OverlayGenerationStartOwner:
    diagnostic_sink: OverlayGenerationStartDiagnosticSink | None = field(
        default=None,
        repr=False,
    )
    instance_token_factory: Callable[[], str] = field(
        default=lambda: secrets.token_hex(8),
        repr=False,
    )
    session_token_factory: Callable[[], str] = field(
        default=lambda: secrets.token_urlsafe(16),
        repr=False,
    )
    reading_service: ReadingService | None = field(default=None, repr=False)

    @property
    def owner_name(self) -> str:
        return "OverlayGenerationStartOwner"

    async def start(
        self,
        runtime: OverlayRuntimeHandle,
        request_factory: OverlayGenerationRequestFactory,
        effects: OverlayGenerationStartEffects,
    ) -> OverlayGenerationStartStatus:
        request: OverlayGenerationStartRequest | None = None
        overlay_instance_id: str | None = None
        try:
            presenter = cast(OverlayPresenter | None, runtime.presenter)
            overlay_instance_id = f"overlay-{self.instance_token_factory()}"
            runtime.set_overlay_instance_id(overlay_instance_id)
            diagnostics = OverlayDiagnosticsRecorder(overlay_instance_id=overlay_instance_id)
            runtime.attach_diagnostics(diagnostics)
            request = request_factory()
            runtime.vr_compatibility_mode = request.vr_compatibility_mode
            effects.set_target(request.target)
            if presenter is None:
                presenter = OverlayPresenter(
                    calibration=effects.calibration_snapshot(),
                    clock=request.clock,
                    show_translation=request.config.show_translation,
                    show_peer_original=request.config.show_peer_original,
                    task_factory=runtime.create_child_task,
                    translation_enabled=request.translation_enabled,
                    reading_service=self.reading_service,
                )
            presenter = cast(OverlayPresenter, runtime.adopt_presenter(presenter))
            await presenter.update_translation_enabled(request.translation_enabled)
            await presenter.update_calibration(effects.calibration_snapshot())
            await presenter.update_display_preferences(
                show_translation=request.config.show_translation,
                show_peer_original=request.config.show_peer_original,
            )
            await presenter.begin_runtime_epoch(
                native_fresh_retry=request.vr_compatibility_mode is True,
            )
            bridge = OverlayBridge(
                session_token=self.session_token_factory(),
                initial_snapshot=presenter.snapshot(),
                initial_block_expirations=presenter.snapshot_expirations(),
                clock=request.clock,
                overlay_instance_id=overlay_instance_id,
                diagnostics=diagnostics,
                desktop_runtime_controls_enabled=request.desktop,
                task_factory=runtime.create_child_task,
            )
            if request.desktop:
                initial_controls = effects.build_desktop_controls(request.config)
                effects.set_interaction_mode(cast(str | None, initial_controls[-1].get("mode")))
                for payload in initial_controls:
                    effects.track_bounds_control(payload)
                bridge.set_initial_desktop_runtime_controls(initial_controls)
            runtime.attach_bridge(bridge)
            await bridge.start()
            if not effects.is_current(runtime, overlay_instance_id):
                await effects.close_stale(runtime)
                self._emit("stale", request, overlay_instance_id)
                return "stale"
            current_presenter = cast(
                OverlayPresenter | None,
                runtime.current_presenter_for_ingress(),
            )
            if current_presenter is not presenter:
                await effects.close_stale(runtime)
                self._emit("stale", request, overlay_instance_id)
                return "stale"
            presenter = current_presenter
            presenter.attach_bridge(bridge)
            latest_snapshot = presenter.snapshot()
            if bridge.snapshot() != latest_snapshot:
                await bridge.replace_snapshot(
                    latest_snapshot, block_expirations=presenter.snapshot_expirations()
                )
            runtime.attach_diagnostics(diagnostics)
            await effects.replace_sink(presenter)
            effects.set_diagnostics(diagnostics)
            renderer_events: asyncio.Queue[dict[str, object]] | None = None
            if request.desktop:
                renderer_events = asyncio.Queue(maxsize=64)
                runtime.attach_renderer_events(renderer_events)
                runtime.create_renderer_event_task(
                    effects.run_renderer_events(
                        renderer_events,
                        overlay_instance_id,
                    )
                )
            else:
                runtime.attach_renderer_events(None)
            notify_first_visible = effects.notify_first_visible
            first_visible_callback: Callable[[], None] | None = None
            if notify_first_visible is not None:

                def first_visible_callback(
                    _runtime: OverlayRuntimeHandle = runtime,
                    _overlay_instance_id: str | None = overlay_instance_id,
                    _notify: Callable[
                        [OverlayRuntimeHandle, str | None], None
                    ] = notify_first_visible,
                ) -> None:
                    try:
                        _notify(_runtime, _overlay_instance_id)
                    except Exception:
                        pass

            manager_kwargs: dict[str, object] = {
                "process_runner": effects.process_runner(
                    request.target,
                    runtime.create_child_task,
                ),
                "bridge_url": bridge.url,
                "bridge_messages": bridge.messages,
                "bridge_messages_authenticated": True,
                "session_token": bridge.session_token,
                "locale": effects.locale(),
                "log_dir": effects.log_dir(),
                "startup_timeout_ms": request.startup_timeout_ms,
                "renderer_events": renderer_events,
                "overlay_instance_id": overlay_instance_id,
                "operation_id": runtime.operation_id,
                "request_id": runtime.request_id,
                "diagnostics": diagnostics,
                "task_factory": runtime.create_child_task,
                "selected_target": request.target,
                "vr_compatibility_mode": request.vr_compatibility_mode is True,
                "fallback_reason": request.fallback_reason,
                "geometry_authority": "client" if request.desktop else "native",
                "graceful_shutdown_request": bridge.broadcast_shutdown,
                "defer_startup_cleanup": not request.desktop,
            }
            if first_visible_callback is not None:
                manager_kwargs["first_visible_callback"] = first_visible_callback
            try:
                manager = OverlayProcessManager(**manager_kwargs)  # type: ignore[arg-type]
            except TypeError:
                manager_kwargs.pop("first_visible_callback", None)
                manager = OverlayProcessManager(**manager_kwargs)  # type: ignore[arg-type]
            runtime.attach_process_manager(manager)
            await manager.start()
            if not effects.is_current(runtime, overlay_instance_id):
                await effects.close_stale(runtime)
                self._emit("stale", request, overlay_instance_id)
                return "stale"
            if runtime.process_manager is not manager:
                self._emit("detached", request, overlay_instance_id)
                return "detached"
            if getattr(manager, "runtime_stop_completed", False):
                completed = asyncio.get_running_loop().create_future()
                completed.set_result(None)
                runtime.create_monitor_task(
                    effects.watch_runtime(manager, completed, runtime, overlay_instance_id)
                )
                self._emit("stopped", request, overlay_instance_id)
                return "stopped"
            if manager.state != "connected":
                await effects.handle_failure(manager.failure_reason)
                self._emit("failed", request, overlay_instance_id)
                return "failed"
            effects.mark_connected()
            if request.fallback_reason is not None:
                try:
                    await effects.refresh_dependencies()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    effects.log_failure(
                        "[Overlay] Peer dependency refresh failed after overlay connect",
                        logging.WARNING,
                        exc,
                    )
            else:
                await effects.refresh_dependencies()
            monitor_task = getattr(manager, "_monitor_task", None)
            if monitor_task is not None:
                runtime.create_monitor_task(
                    effects.watch_runtime(
                        manager,
                        monitor_task,
                        runtime,
                        overlay_instance_id,
                    )
                )
            self._emit("connected", request, overlay_instance_id)
            return "connected"
        except asyncio.CancelledError:
            self._emit("cancelled", request, overlay_instance_id)
            raise
        except Exception as exc:
            if not effects.is_current(runtime, overlay_instance_id):
                effects.log_failure(
                    "[Overlay] Ignoring stale overlay runtime start failure",
                    logging.WARNING,
                    exc,
                )
                await effects.close_stale(runtime)
                self._emit("stale", request, overlay_instance_id, failure=exc)
                return "stale"
            effects.log_failure(
                "[Overlay] Failed to start overlay runtime",
                logging.ERROR,
                exc,
            )
            await effects.handle_failure("unknown")
            self._emit("failed", request, overlay_instance_id, failure=exc)
            return "failed"

    def lifecycle_owner_snapshot(self) -> dict[str, object]:
        return {
            "owner": self.owner_name,
            "resource_owner": "OverlayRuntimeHandle",
            "operation_policy": (
                "assemble one presenter, bridge, renderer and process generation in order"
            ),
            "stale_policy": "close stale generations before returning",
            "cancellation_policy": "propagate cancellation to OverlayRuntimeHandle",
            "failure_policy": "contain ordinary startup failure through the session adapter",
        }

    def _emit(
        self,
        outcome: Literal["cancelled", "connected", "detached", "failed", "stale", "stopped"],
        request: OverlayGenerationStartRequest | None,
        overlay_instance_id: str | None,
        *,
        failure: Exception | None = None,
    ) -> None:
        if self.diagnostic_sink is None:
            return
        with contextlib.suppress(Exception):
            self.diagnostic_sink(
                OverlayGenerationStartDiagnostic(
                    outcome=outcome,
                    target=request.target if request is not None else None,
                    overlay_instance_id=overlay_instance_id,
                    failure_type=type(failure).__name__ if failure is not None else None,
                )
            )


__all__ = [
    "OverlayGenerationCalibrationSnapshot",
    "OverlayGenerationCloseStale",
    "OverlayGenerationConnectedHandler",
    "OverlayGenerationDesktopControls",
    "OverlayGenerationFailureHandler",
    "OverlayGenerationFailureLogger",
    "OverlayGenerationFirstVisible",
    "OverlayGenerationIsCurrent",
    "OverlayGenerationLocale",
    "OverlayGenerationLogDir",
    "OverlayGenerationMonitor",
    "OverlayGenerationProcessRunnerFactory",
    "OverlayGenerationRefresh",
    "OverlayGenerationRendererEvents",
    "OverlayGenerationReplaceSink",
    "OverlayGenerationRequestFactory",
    "OverlayGenerationRuntimeLogger",
    "OverlayGenerationSetDiagnostics",
    "OverlayGenerationSetInteractionMode",
    "OverlayGenerationSetTarget",
    "OverlayGenerationStartDiagnostic",
    "OverlayGenerationStartDiagnosticSink",
    "OverlayGenerationStartEffects",
    "OverlayGenerationStartOwner",
    "OverlayGenerationStartRequest",
    "OverlayGenerationStartStatus",
    "OverlayGenerationTrackBounds",
]
