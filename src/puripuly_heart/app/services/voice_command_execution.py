from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING

from puripuly_heart.app.services.gpu_provider_recovery import GpuCaptureSelection
from puripuly_heart.config.settings_vnext.preset_projection import (
    materialize_preset,
    preset_matches,
)
from puripuly_heart.config.settings_vnext.preset_schema import PresetSlot
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.diagnostics import diagnostic_operation
from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_GPU_MODEL_BY_PROVIDER
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.voice_input.authority import VoiceInputIdentity
from puripuly_heart.core.voice_input.decision import (
    CONTROLS,
    AllPatch,
    CatalogSlot,
    DecisionContext,
    DecisionStatus,
    Intent,
    Operation,
    PresetRef,
    RejectedDecision,
    VoiceDecisionOutcome,
    bind_operation,
    validate_goals,
)

if TYPE_CHECKING:
    from puripuly_heart.app.services.application_control import ApplicationControlOwner
    from puripuly_heart.core.peer_capture import PeerCaptureSessionConfig


EXECUTION_TIMEOUT = 60.0
_RESOURCE_GROUPS = {
    "talk": ("Self",),
    "listen": ("Peer",),
    "translation": ("Translation",),
    "captions": (),
}


@dataclass(frozen=True, slots=True)
class ControlState:
    desired: bool
    effective: bool
    converged: bool
    reason: str | None = None

    def matches(self, enabled: bool) -> bool:
        return self.converged and self.desired is enabled and self.effective is enabled


def capture_ready(channel: dict) -> bool:
    return bool(
        channel["effective_active"]
        and channel["selected_provider"]
        == channel["runtime_provider"]
        == channel["capture_attached_provider"]
        and not channel["pending_handoff"]
        and channel["provider_status"] == "ready"
        and channel["failure_reason"] is None
    )


def captions_state(output: dict) -> ControlState:
    enabled = output["desired_enabled"] is True
    active = output.get("runtime_active") is True
    ready = bool(
        active
        and output.get("presentation_ready")
        and output.get("lifecycle") == "connected"
        and output.get("effective_target") is not None
    )
    stopped = (
        not active
        and output.get("lifecycle") == "off"
        and output.get("effective_target") is None
        and output.get("process_state") is None
    )
    converged = ready if enabled else stopped
    return ControlState(
        enabled,
        ready,
        converged,
        None if converged else output.get("failure_reason") or "overlay_not_converged",
    )


class _Denied(Exception):
    def __init__(self, code: str, reasons: tuple[str, ...] = ()):
        self.code = code
        self.reasons = reasons


@dataclass(slots=True)
class _Run:
    identity: VoiceInputIdentity
    receipt: dict
    revision: int
    goals: tuple[Operation, ...]
    deadline: float
    timer: asyncio.TimerHandle | None = None
    reason: str | None = None
    task: asyncio.Task | None = None
    started: bool = False


@dataclass(frozen=True, slots=True)
class _Step:
    candidate: AppSettingsVNext | None = None
    slot: PresetSlot | None = None
    controls: tuple[tuple[str, bool], ...] = ()
    consent_blocked: bool = False


def _step(op: Operation, current: AppSettingsVNext, consent: bool) -> _Step:
    arg = op.argument
    if op.intent is Intent.STATUS:
        return _Step()
    if isinstance(arg, PresetRef):
        slot = current.intent.presets.resolve(arg.slot)
        if slot is None or slot.revision != arg.revision:
            raise _Denied("slot_revision_conflict")
        if slot.invalid_configuration or slot.configuration is None:
            raise _Denied(
                "invalid_snapshot_resave" if slot.invalid_configuration else "empty_preset"
            )
        return _Step(materialize_preset(current, slot.configuration), slot)
    if op.intent.value.startswith("toggle_"):
        values = (
            tuple((key, on) for on in (False, True) for key in CONTROLS if getattr(arg, key) is on)
            if isinstance(arg, AllPatch)
            else ((op.intent.value.removeprefix("toggle_"), arg),)
        )
        blocked = not consent and ("listen", True) in values
        if blocked and op.intent is not Intent.TOGGLE_ALL:
            raise _Denied("desktop_peer_consent_required")
        return _Step(
            controls=tuple((k, v) for k, v in values if not (blocked and k == "listen")),
            consent_blocked=blocked,
        )
    languages = current.intent.languages
    edits = {}
    if op.intent in (Intent.SET_SELF_TARGET, Intent.SET_LANG_BOTH):
        if arg == languages.secondary_target_language:
            raise _Denied("duplicate_target_language")
        if not languages.peer_target_language and arg != languages.target_language:
            raise _Denied("preset_managed_peer_target_would_change")
        edits["target_language"] = arg
    if op.intent in (Intent.SET_PEER_SOURCE, Intent.SET_LANG_BOTH):
        edits.update(peer_source_language=arg, peer_source_mode="manual")
    elif op.intent is Intent.SET_PEER_AUTO:
        edits["peer_source_mode"] = "auto"
    elif op.intent is Intent.SET_SELF_DST2:
        if arg == languages.target_language:
            raise _Denied("duplicate_target_language")
        edits["secondary_target_language"] = arg or ""
    if not edits:
        raise _Denied("invalid_intent")
    return _Step(
        replace(current, intent=replace(current.intent, languages=replace(languages, **edits)))
    )


class VoiceCommandExecution:
    def __init__(self, control: ApplicationControlOwner):
        self.control = control
        self.identity: VoiceInputIdentity | None = None
        self.revision = 0
        self.reason: str | None = None
        self.current: _Run | None = None
        self._tasks: set[asyncio.Task] = set()
        self.last: dict | None = None

    def authorize(self, identity: VoiceInputIdentity | None) -> None:
        self.retire("superseded" if identity else "input_retired")
        self.identity = identity
        self.reason = None
        self.revision = self.control._current_revision()

    def competing_mutation(self) -> None:
        if self.identity is not None and (
            self.current is None or self.current.task is not asyncio.current_task()
        ):
            self.retire("state_changed")

    def retire(self, reason: str) -> None:
        self.reason = reason
        run = self.current
        self.current = None
        if run is not None:
            run.reason = reason
            if run.started and run.task is not None:
                run.task.cancel()

    def decision(self, outcome: VoiceDecisionOutcome) -> None:
        settings = outcome.result.settings
        if outcome.result.status is not DecisionStatus.ACCEPTED or settings is None:
            if outcome.identity == self.identity:
                self.identity = None
            return
        identity = outcome.identity
        goals = settings.goals
        if len(goals) > 1:
            goals = tuple(
                sorted(
                    goals,
                    key=lambda op: (
                        op.intent is Intent.STATUS,
                        op.intent is not Intent.APPLY_PRESET,
                    ),
                )
            )
        rows = [
            {
                "intent": op.intent.value,
                "argument": (
                    asdict(op.argument)
                    if isinstance(op.argument, (AllPatch, PresetRef))
                    else op.argument
                ),
                "status": "unattempted",
            }
            for op in goals
        ]
        receipt = self.control.new_voice_receipt(identity, rows, list(settings.omissions))
        loop = asyncio.get_running_loop()
        run = _Run(identity, receipt, self.revision, goals, loop.time() + EXECUTION_TIMEOUT)
        if receipt["terminal"]:
            self._finish(run, receipt["status"], receipt["reason"])
            return
        if self.identity != identity or self.reason or not self.control._open:
            self._finish(run, "cancelled", self.reason or "input_retired")
            return
        if len(self._tasks) >= 2:
            self._finish(run, "rejected", "execution_cleanup_busy")
            return
        self.current = run
        run.timer = loop.call_at(run.deadline, self._expire, run)
        self._publish(run)
        task = self.control._start_operation(receipt, "voice_input.execute", self._execute(run))
        run.task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def own_inventory_read[T](self, operation: Callable[[], T]) -> T:
        task = asyncio.current_task()
        run = self.current
        if run is None or run.task is not task:
            if task in self._tasks:
                raise asyncio.CancelledError
            return await run_owned_thread_call(operation)
        self._guard_authority(run)
        result = await self._owned_read(run, run_owned_thread_call(operation))
        self._guard_authority(run)
        return result

    async def _read[T](self, run: _Run, work: Coroutine[object, object, T]) -> T:
        value = await self._owned_read(run, work)
        self._guard(run)
        return value

    async def _owned_read[T](self, run: _Run, work: Coroutine[object, object, T]) -> T:
        task = asyncio.create_task(work, name=f"voice-read:{run.receipt['operation_id']}")
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.done():
                task.cancel()
                self._tasks.discard(run.task)
                self._tasks.add(task)
                task.add_done_callback(self._read_finished)
            raise

    def _read_finished(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled():
            task.exception()

    async def drain(self) -> None:
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    def _publish(self, run: _Run) -> None:
        receipt = run.receipt
        event = {
            key: receipt[key]
            for key in ("operation_id", "request_id", "revision", "status", "terminal")
        }
        event.update(kind="execution", **asdict(run.identity))
        if reason := receipt.get("reason"):
            event["reason"] = reason
        self.control.events.publish({"topic": "voice_input", **event})
        if (
            self.identity == run.identity
            or self.last is None
            or self.last["operation_id"] == event["operation_id"]
        ):
            self.last = event

    def _expire(self, run: _Run) -> None:
        if self.current is run:
            self.retire("execution_timeout")

    def _finish(self, run: _Run, status: str, reason: str | None = None) -> None:
        if run.timer is not None:
            run.timer.cancel()
        run.receipt.update(status=status, terminal=True, revision=self.control._current_revision())
        if reason:
            run.receipt["reason"] = reason
        self._publish(run)
        if self.current is run:
            self.current = None
        if self.current is None and self.identity == run.identity:
            self.identity = None

    def _guard_authority(self, run: _Run) -> None:
        if self.current is not run or run.reason or not self.control._open:
            raise asyncio.CancelledError
        if asyncio.get_running_loop().time() >= run.deadline:
            run.reason = "execution_timeout"
            raise asyncio.CancelledError

    def _guard(self, run: _Run) -> None:
        self._guard_authority(run)
        if run.revision != self.control._current_revision():
            raise _Denied("revision_conflict")

    def _states(self, keys: tuple[str, ...] = CONTROLS) -> dict[str, ControlState]:
        control = self.control
        states = {}
        channels = control._channels(details=False) if "talk" in keys or "listen" in keys else {}
        for name, ch in channels.items():
            peer = name == "peer"
            key = "listen" if peer else "talk"
            if key not in keys:
                continue
            desired = control.settings.peer_translation_enabled() if peer else ch["desired_active"]
            ready = capture_ready(ch)
            if peer and ready and desired:
                attached = self._attached_peer()
                requested = self._peer_config(control.settings.require_committed())
                ready = (
                    attached is not None
                    and requested is not None
                    and attached.runtime_signature == requested.runtime_signature
                )
            converged = (
                ready and ch["desired_active"]
                if desired
                else not (ch["effective_active"] or ch["desired_active"])
            )
            states[key] = ControlState(
                desired,
                ch["effective_active"],
                converged,
                None if converged else ch["failure_reason"] or "capture_not_converged",
            )
        if "translation" in keys:
            if control.translation_control_state is None:
                raise _Denied("translation_owner_unavailable")
            desired, enabled, ready = control.translation_control_state()
            matched = (enabled and ready) if desired else not enabled
            states["translation"] = ControlState(
                desired,
                enabled and ready,
                matched,
                None if matched else "translation_not_converged",
            )
        if "captions" in keys:
            states["captions"] = captions_state(control.application.output_status()["overlay"])
        return states

    def _status(self, current: AppSettingsVNext) -> dict:
        lang = current.intent.languages
        return {
            "revision": self.control._current_revision(),
            "presets": [
                {
                    "slot": slot.slot,
                    "revision": slot.revision,
                    "state": (
                        "unavailable"
                        if slot.invalid_configuration
                        else (
                            "empty"
                            if slot.configuration is None
                            else (
                                "matching"
                                if preset_matches(current, slot.configuration)
                                else "modified"
                            )
                        )
                    ),
                }
                for slot in current.intent.presets.slots
            ],
            "languages": {
                "self_source": lang.source_language,
                "self_target": lang.target_language,
                "self_secondary_target": lang.secondary_target_language or None,
                "peer_source": lang.effective_peer_source,
                "peer_source_mode": lang.peer_source_mode,
                "peer_target": lang.effective_peer_target,
            },
            "controls": {k: asdict(s) for k, s in self._states().items()},
            "configuration_converged": self.control.application.preset_runtime_converged(current),
        }

    def _owners(self, settings: AppSettingsVNext, desired: dict[str, bool], step: _Step) -> None:
        control = self.control
        enabling = {key for key, enabled in step.controls if enabled}
        if step.candidate is not None:
            enabling.update(key for key in ("talk", "listen", "translation") if desired[key])
        if enabling & {"talk", "listen"}:
            if (
                control.pipeline.local_asr_runtime is None
                or control.pipeline.local_asr_runtime.snapshot.closed
            ):
                raise _Denied("recognition_runtime_unavailable")
            if control.application.state().audio_test_active:
                raise _Denied("audio_test_active")
            models = {
                model
                for key, provider in (
                    ("talk", settings.intent.stt.provider),
                    ("listen", settings.intent.peer_stt.provider),
                )
                if desired[key] and (model := LOCAL_GPU_MODEL_BY_PROVIDER.get(provider))
            }
            if len(models) > 1:
                raise _Denied("model_change_requires_quiesce")
            if models and (gpu := control.gpu()) is not None:
                state = gpu.snapshot
                device = settings.intent.stt.gpu_device_id
                if state.discovery_attempted and (
                    state.discovery_failed
                    or not state.devices
                    or (device != "auto" and not any(d.device_id == device for d in state.devices))
                ):
                    raise _Denied("gpu_device_unavailable")
        if (
            step.candidate is not None or "translation" in enabling
        ) and control.pipeline.translation_runtime_configuration is None:
            raise _Denied("translation_runtime_unavailable")
        if "captions" in enabling:
            output = control.application.output_status()["overlay"]
            if not output["settings_available"] or output["ingress_stopped"]:
                raise _Denied("overlay_unavailable")

    @staticmethod
    def _resources(step: _Step) -> frozenset[str] | None:
        if step.candidate is not None:
            return None
        return frozenset(
            group for key, on in step.controls if on for group in _RESOURCE_GROUPS[key]
        )

    def _peer_capture(self):
        pipeline = self.control.pipeline.current
        return pipeline.peer_capture if pipeline is not None else None

    def _attached_peer(self) -> PeerCaptureSessionConfig | None:
        peer = self._peer_capture()
        return peer.running_config if peer is not None else None

    def _peer_config(self, current: AppSettingsVNext) -> PeerCaptureSessionConfig | None:
        if self.control.voice_peer_config is None:
            return None
        try:
            return self.control.voice_peer_config(current)
        except TypeError, ValueError:
            return None

    def _active_gpu(self) -> GpuCaptureSelection:
        runtime = self.control.pipeline.local_asr_runtime
        return (
            GpuCaptureSelection.active(runtime.snapshot.gpu)
            if runtime is not None
            else GpuCaptureSelection()
        )

    @staticmethod
    def _after_preset(
        gpu: GpuCaptureSelection,
        requested: GpuCaptureSelection,
        desired: dict[str, bool],
        attached: PeerCaptureSessionConfig | None,
    ) -> PeerCaptureSessionConfig | None:
        if (
            attached is not None
            and (
                "peer" in requested.channels
                or attached.provider_id in LOCAL_GPU_MODEL_BY_PROVIDER
                or "peer" in gpu.channels
            )
            and gpu.needs_restart(requested, desired["talk"], desired["listen"])
        ):
            return None
        return attached

    async def _project_peer(
        self,
        run: _Run,
        current: AppSettingsVNext,
        step: _Step,
        listen: bool,
        attached: PeerCaptureSessionConfig | None,
    ) -> PeerCaptureSessionConfig | None:
        if not listen:
            return None
        if step.candidate is None and ("listen", True) not in step.controls:
            return attached
        peer = self._peer_capture()
        if peer is None:
            raise _Denied("peer_capture_unavailable")
        config = self._peer_config(current)
        if config is None:
            raise _Denied(
                "configuration_unavailable", ("Peer recognition settings are incompatible.",)
            )
        if not config.retains_source(attached):
            if reason := await self._read(run, peer.target_problem(config)):
                raise _Denied(reason)
        return config

    async def _preflight(self, run: _Run, ops: tuple[Operation, ...], rows: list[dict]) -> None:
        control = self.control
        current = control.settings.require_committed()
        catalog = DecisionContext(
            tuple(CatalogSlot(s.slot, s.alias, s.revision) for s in current.intent.presets.slots)
        )
        for op, row in zip(ops, rows, strict=True):
            arg = op.argument
            value = arg.slot if isinstance(arg, PresetRef) else row["argument"]
            try:
                bound = bind_operation(op.intent, value, catalog)
                if isinstance(arg, PresetRef) and bound.argument != arg:
                    raise _Denied("slot_revision_conflict")
                if type(bound.argument) is not type(arg):
                    raise RejectedDecision("invalid_operand")
            except (RejectedDecision, _Denied) as exc:
                row["preflight_error"] = {
                    "code": exc.code if isinstance(exc, _Denied) else str(exc)
                }
                raise
        validate_goals(ops)
        desired = {key: state.desired for key, state in self._states().items()}
        attached = self._attached_peer() if desired["listen"] else None
        gpu = self._active_gpu()
        consent = control.application.state().peer_translation_eula_accepted is True
        checks = []
        candidates = []
        row = rows[0]
        try:
            for op, row in zip(ops, rows, strict=True):
                self._guard(run)
                step = _step(op, current, consent)
                if step.candidate is not None:
                    current = step.candidate
                if step.controls:
                    for key, on in step.controls:
                        desired[key] = on
                        self._owners(current, desired, _Step(controls=((key, on),)))
                        if key in {"talk", "listen"}:
                            gpu = gpu.after_capture(
                                "self" if key == "talk" else "peer", current, on
                            )
                else:
                    self._owners(current, desired, step)
                if step.candidate is not None:
                    requested = GpuCaptureSelection.requested(
                        current, desired["talk"], desired["listen"]
                    )
                    attached = self._after_preset(gpu, requested, desired, attached)
                    gpu = requested
                attached = await self._project_peer(run, current, step, desired["listen"], attached)
                resources = self._resources(step)
                if resources is None or resources:
                    checks.append((row, step))
                    candidates.append((current, resources))
            if candidates:
                if control.preset_readiness is None:
                    raise _Denied("readiness_unavailable")
                readiness = await self._read(
                    run, control.preset_readiness.inspect_scopes(candidates)
                )
                for (row, step), reasons in zip(checks, readiness, strict=True):
                    if step.slot:
                        problem = control._preset_extension_problem(
                            step.slot,
                            step.candidate,
                            control._selected_http_extension(step.candidate),
                        )
                        if problem:
                            raise _Denied("configuration_unavailable", (problem,))
                    if reasons:
                        raise _Denied("configuration_unavailable", reasons)
        except _Denied as exc:
            row["preflight_error"] = {"code": exc.code, "reasons": list(exc.reasons)}
            raise
        self._guard(run)

    async def _execute(self, run: _Run) -> None:
        run.started = True
        rows = run.receipt["goals"]
        ops = run.goals
        row = None
        status, reason = "failed", "execution_failed"
        try:
            with diagnostic_operation(
                self.control.instance_id, run.receipt["operation_id"], run.receipt["request_id"]
            ):
                self._guard(run)
                await self._preflight(run, ops, rows)
                contended = self.control._resource_lock.locked() or self.control._lock.locked()
                async with self.control.voice_mutation_lock():
                    if contended:
                        await self._preflight(run, ops, rows)
                    for op, row in zip(ops, rows, strict=True):
                        self._guard(run)
                        row["status"] = "pending"
                        await self._apply(run, op, row)
                        if row["status"] not in {"applied", "noop", "partial"}:
                            status, reason = row["status"], row.get("reason")
                            break
                        self._guard(run)
                    else:
                        if any(r["status"] == "partial" for r in rows):
                            status, reason = "partial", "desktop_peer_consent_required"
                        elif run.receipt["omissions"]:
                            status, reason = "partial", "interpretation_omissions"
                        else:
                            status = (
                                "noop" if all(r["status"] == "noop" for r in rows) else "applied"
                            )
                            reason = None
        except _Denied as exc:
            status, reason = "rejected", exc.code
            if row is not None and row["status"] == "pending":
                row.update(status="rejected", reason=reason, reasons=list(exc.reasons))
        except RejectedDecision as exc:
            status, reason = "rejected", str(exc)
        except asyncio.CancelledError:
            status, reason = "cancelled", run.reason or "interrupted"
        except Exception as exc:
            status, reason = "failed", type(exc).__name__
        finally:
            if row is not None and row["status"] == "pending":
                row.update(status=status, reason=reason)
            self._finish(run, status, reason)

    async def _apply(self, run: _Run, op: Operation, row: dict) -> None:
        control = self.control
        current = control.settings.require_committed()
        if op.intent is Intent.STATUS:
            row.update(status="applied", observation=self._status(current))
            return
        step = _step(
            op, current, control.application.state().peer_translation_eula_accepted is True
        )
        desired = {key: state.desired for key, state in self._states().items()}
        desired.update(step.controls)
        self._owners(step.candidate or current, desired, step)
        if step.candidate is not None:
            extension, reasons = await self._read(
                run, control._inspect_candidate(step.candidate, step.slot)
            )
            if not reasons:
                requested = GpuCaptureSelection.requested(
                    step.candidate, desired["talk"], desired["listen"]
                )
                attached = self._after_preset(
                    self._active_gpu(), requested, desired, self._attached_peer()
                )
                await self._project_peer(run, step.candidate, step, desired["listen"], attached)
                self._owners(step.candidate, desired, step)
            self._guard(run)
            with control.results.capture(revision=control._current_revision) as captured:
                try:
                    result = await control._apply_checked_candidate(
                        current, step.candidate, run.revision, extension, reasons
                    )
                finally:
                    if captured.committed_revision is not None:
                        row.update(saved=True, committed_revision=captured.committed_revision)
            run.revision = control._current_revision()
            row.update(result)
            if row["status"] not in {"noop", "applied"}:
                row["reason"] = result.get("error", {}).get(
                    "code", "runtime_not_converged" if result.get("saved") else result["status"]
                )
                row["status"] = {"persistence_failed": "failed", "interrupted": "cancelled"}.get(
                    row["status"], row["status"]
                )
            return
        if required := self._resources(step):
            reasons = (
                await self._read(
                    run, control.preset_readiness.inspect((current,), resources=required)
                )
            )[0]
            if reasons:
                raise _Denied("configuration_unavailable", reasons)
        if ("listen", True) in step.controls:
            await self._project_peer(run, current, step, True, self._attached_peer())
        self._guard(run)
        self._owners(current, desired, step)
        facts = row["controls"] = {
            key: {"requested": on, "status": "unattempted"} for key, on in step.controls
        }
        if step.consent_blocked:
            facts["listen"] = {
                "requested": True,
                "status": "skipped",
                "reason": "desktop_peer_consent_required",
                "unchanged": asdict(self._states(("listen",))["listen"]),
            }
        dispatched = False
        for key, enabled in step.controls:
            self._guard(run)
            before = self._states((key,))[key]
            fact = facts[key] = {"requested": enabled, "before": asdict(before)}
            if before.matches(enabled):
                fact["status"] = "noop"
                continue
            row["status"] = "pending"
            fact["status"] = "pending"
            try:
                if dispatched and key == "listen" and enabled:
                    try:
                        await self._project_peer(run, current, step, True, self._attached_peer())
                    except _Denied as exc:
                        fact.update(status="rejected", reason=exc.code)
                        raise
                dispatched = True
                with control.results.capture(revision=control._current_revision) as captured:
                    try:
                        result = await control.dispatch_voice_toggle(
                            key, enabled, run.receipt["operation_id"]
                        )
                    finally:
                        if captured.committed_revision is not None:
                            fact.update(saved=True, committed_revision=captured.committed_revision)
                run.revision = control._current_revision()
            finally:
                after = self._states((key,))[key]
                fact["after"] = asdict(after)
                if fact["status"] == "pending":
                    fact["status"] = (
                        "applied"
                        if after.matches(enabled)
                        else "cancelled" if run.reason else "failed"
                    )
            if result["status"] != "applied" or not after.matches(enabled):
                status = {
                    "action_required": (
                        "degraded"
                        if after.desired != before.desired or fact.get("saved")
                        else "rejected"
                    ),
                    "persistence_failed": "failed",
                    "interrupted": "cancelled",
                    "applied": "degraded",
                }.get(result["status"], result["status"])
                why = (
                    result.get("reason") or result.get("action") or after.reason or result["status"]
                )
                fact.update(status=status, reason=why)
                row.update(status=status, reason=why)
                break
        else:
            row["status"] = (
                "partial"
                if step.consent_blocked
                else "applied" if any(f["status"] == "applied" for f in facts.values()) else "noop"
            )
            if step.consent_blocked:
                row["reason"] = "desktop_peer_consent_required"
