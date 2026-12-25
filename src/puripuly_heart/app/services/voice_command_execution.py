from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from typing import TYPE_CHECKING

from puripuly_heart.app.ports.client_messages import UnavailableReason, reason_fields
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
    def __init__(
        self,
        code: str,
        reasons: tuple[UnavailableReason, ...] = (),
        *,
        status: str = "rejected",
    ):
        self.code = code
        self.reasons = reasons
        self.status = status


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
class _Configuration:
    goals: tuple[Operation, ...]
    candidate: AppSettingsVNext
    slot: PresetSlot | None


def _controls(op: Operation) -> dict[str, bool]:
    arg = op.argument
    if isinstance(arg, AllPatch):
        return {key: value for key in CONTROLS if isinstance(value := getattr(arg, key), bool)}
    if isinstance(arg, bool):
        return {op.intent.value.removeprefix("toggle_"): arg}
    return {}


def _override(current: AppSettingsVNext, languages: tuple[Operation, ...]) -> AppSettingsVNext:
    if not languages:
        return current
    original = current.intent.languages
    edits = {}
    for op in languages:
        if op.intent in (Intent.SET_SELF_TARGET, Intent.SET_LANG_BOTH):
            if not original.peer_target_language and op.argument != original.target_language:
                raise _Denied("preset_managed_peer_target_would_change")
            edits["target_language"] = op.argument
        if op.intent in (Intent.SET_PEER_SOURCE, Intent.SET_LANG_BOTH):
            edits.update(peer_source_language=op.argument, peer_source_mode="manual")
        elif op.intent is Intent.SET_PEER_AUTO:
            edits["peer_source_mode"] = "auto"
        elif op.intent is Intent.SET_SELF_DST2:
            edits["secondary_target_language"] = op.argument or ""
    if edits.get("target_language", original.target_language) == edits.get(
        "secondary_target_language", original.secondary_target_language
    ):
        raise _Denied("duplicate_target_language")
    return replace(current, intent=replace(current.intent, languages=replace(original, **edits)))


def _already_configured(current: AppSettingsVNext, op: Operation) -> bool:
    lang = current.intent.languages
    if isinstance(op.argument, PresetRef):
        return preset_matches(
            current, current.intent.presets.resolve(op.argument.slot).configuration
        )
    if op.intent is Intent.SET_PEER_AUTO:
        return lang.peer_source_mode == "auto"
    if op.intent is Intent.SET_SELF_DST2:
        return lang.secondary_target_language == (op.argument or "")
    if (
        op.intent in (Intent.SET_LANG_BOTH, Intent.SET_SELF_TARGET)
        and lang.target_language != op.argument
    ):
        return False
    return op.intent is Intent.SET_SELF_TARGET or (
        lang.peer_source_mode == "manual" and lang.peer_source_language == op.argument
    )


def _summary(rows: list[dict], omissions: bool = False) -> tuple[str, str | None]:
    problems = [row for row in rows if row["status"] not in {"applied", "noop"}]
    if not problems:
        if omissions:
            return "partial", "interpretation_omissions"
        return ("noop" if all(row["status"] == "noop" for row in rows) else "applied"), None
    priority = {"cancelled": 0, "degraded": 1, "failed": 2, "partial": 3, "rejected": 4}
    problem = min(problems, key=lambda row: priority.get(row["status"], 5))
    status = problem["status"]
    if status != "cancelled" and (
        len(problems) < len(rows) or any(row["status"] == "partial" for row in problems)
    ):
        status = "partial"
    return ("rejected" if status == "skipped" else status), problem["reason"]


def _reject(row: dict, exc: _Denied) -> None:
    row.update(status=exc.status, reason=exc.code, **reason_fields(exc.reasons))


class VoiceCommandExecution:
    def __init__(self, control: ApplicationControlOwner):
        self.control = control
        self.identity: VoiceInputIdentity | None = None
        self.revision = 0
        self.reason: str | None = None
        self.current: _Run | None = None
        self._tasks: set[asyncio.Task] = set()
        self.last: dict | None = None

    def authorize(self, identity: VoiceInputIdentity | None, reason: str = "input_retired") -> None:
        self.retire("superseded" if identity else reason)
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
        try:
            value = await self._owned_read(run, work)
        except (OSError, RuntimeError) as exc:
            self._guard(run)
            raise _Denied(type(exc).__name__, status="failed") from exc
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
        if (
            self.identity == run.identity
            or self.last is None
            or self.last["operation_id"] == event["operation_id"]
        ):
            self.last = event
        self.control.events.publish({"topic": "voice_input", **event})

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
            run.reason = "revision_conflict"
            raise asyncio.CancelledError

    def _states(self, keys: tuple[str, ...] = CONTROLS) -> dict[str, ControlState]:
        control = self.control
        states = {}
        channels = (
            control.capture_channels(details=False) if "talk" in keys or "listen" in keys else {}
        )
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
                state = control.application.state()
                states["translation"] = ControlState(
                    state.translation_enabled,
                    state.translation_enabled and state.translation_runtime_ready,
                    False,
                    "translation_owner_unavailable",
                )
            else:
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
                    "active": slot.slot == current.intent.presets.active_slot,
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

    def _owners(
        self, settings: AppSettingsVNext, desired: dict[str, bool], key: str | None = None
    ) -> None:
        control = self.control
        if key in {"talk", "listen"} or (key is None and (desired["talk"] or desired["listen"])):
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
            key in {None, "translation"}
            and control.pipeline.translation_runtime_configuration is None
        ):
            raise _Denied("translation_runtime_unavailable")
        if key == "captions":
            output = control.application.output_status()["overlay"]
            if not output["settings_available"] or output["ingress_stopped"]:
                raise _Denied("overlay_unavailable")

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

    async def _check_peer(
        self,
        run: _Run,
        current: AppSettingsVNext,
        attached: PeerCaptureSessionConfig | None,
    ) -> None:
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

    def _validate(self, run: _Run) -> None:
        current = self.control.settings.require_committed()
        catalog = DecisionContext(
            tuple(CatalogSlot(s.slot, s.alias, s.revision) for s in current.intent.presets.slots)
        )
        for op, row in zip(run.goals, run.receipt["goals"], strict=True):
            arg = op.argument
            value = arg.slot if isinstance(arg, PresetRef) else row["argument"]
            bound = bind_operation(op.intent, value, catalog)
            if isinstance(arg, PresetRef) and bound.argument != arg:
                raise _Denied("slot_revision_conflict")
            if type(bound.argument) is not type(arg) or bound.intent is not op.intent:
                raise RejectedDecision("invalid_operand")
        validate_goals(run.goals)

    async def _configuration(
        self,
        run: _Run,
        goals: tuple[Operation, ...],
        desired: dict[str, bool],
        gpu: GpuCaptureSelection,
    ) -> tuple[_Configuration | None, dict[Operation, _Denied]]:
        control = self.control
        current = control.settings.require_committed()
        errors = {}
        preset = goals[0] if goals and goals[0].intent is Intent.APPLY_PRESET else None
        languages = goals[1:] if preset else goals
        bases = []
        if preset:
            slot = current.intent.presets.resolve(preset.argument.slot)
            if slot.invalid_configuration or slot.configuration is None:
                errors[preset] = _Denied(
                    "invalid_snapshot_resave" if slot.invalid_configuration else "empty_preset"
                )
            else:
                bases.append((slot, materialize_preset(current, slot.configuration)))
        if languages:
            bases.append((None, current))
        for slot, base in bases:
            prefix = (preset,) if slot else ()
            for count in range(len(languages), -1 if slot else 0, -1):
                candidates = []
                for subset in combinations(languages, count):
                    selected = prefix + subset
                    try:
                        candidate = _override(base, subset)
                        self._owners(candidate, desired)
                        if slot and (
                            problem := control._preset_extension_problem(
                                slot, candidate, control._selected_http_extension(candidate)
                            )
                        ):
                            raise _Denied("configuration_unavailable", (problem,))
                        if control.preset_readiness is None:
                            raise _Denied("readiness_unavailable")
                    except _Denied as exc:
                        errors.update(dict.fromkeys(selected, exc))
                    else:
                        candidates.append(_Configuration(selected, candidate, slot))
                if not candidates:
                    continue
                try:
                    checks = await self._read(
                        run,
                        control.preset_readiness.inspect_scopes(
                            [(option.candidate, None) for option in candidates]
                        ),
                    )
                except _Denied as exc:
                    return None, {op: errors.get(op, exc) for op in goals}
                for option, reasons in zip(candidates, checks, strict=True):
                    try:
                        if reasons:
                            raise _Denied("configuration_unavailable", reasons)
                        if desired["listen"]:
                            requested = GpuCaptureSelection.requested(
                                option.candidate, desired["talk"], True
                            )
                            attached = self._after_preset(
                                gpu, requested, desired, self._attached_peer()
                            )
                            await self._check_peer(run, option.candidate, attached)
                    except _Denied as exc:
                        errors.update(dict.fromkeys(option.goals, exc))
                    else:
                        return option, {op: errors[op] for op in goals if op not in option.goals}
        return None, errors

    async def _check_toggle(
        self,
        run: _Run,
        key: str,
        enabled: bool,
        current: AppSettingsVNext,
        desired: dict[str, bool],
        *,
        preflight: bool,
    ) -> None:
        control = self.control
        if key == "translation" and control.translation_control_state is None:
            raise _Denied("translation_owner_unavailable")
        if not enabled:
            return
        if (
            key == "listen"
            and control.application.state().peer_translation_eula_accepted is not True
        ):
            raise _Denied("desktop_peer_consent_required")
        self._owners(current, desired, key)
        if key == "listen":
            await self._check_peer(run, current, self._attached_peer())
        if groups := _RESOURCE_GROUPS[key]:
            readiness = control.preset_readiness
            if readiness is None:
                raise _Denied("readiness_unavailable")
            resources = frozenset(groups)
            checks = (
                readiness.inspect_scopes([(current, resources)])
                if preflight
                else readiness.inspect((current,), resources=resources)
            )
            reasons = (await self._read(run, checks))[0]
            if reasons:
                raise _Denied("configuration_unavailable", reasons)
        self._owners(current, desired, key)

    def _desired(self) -> dict[str, bool]:
        return {key: state.desired for key, state in self._states(("talk", "listen")).items()}

    async def _preflight(
        self, run: _Run, config: tuple[Operation, ...], switches: dict[str, dict]
    ) -> tuple[_Configuration | None, dict[Operation, _Denied], dict[str, _Denied]]:
        current = self.control.settings.require_committed()
        desired = self._desired()
        gpu = self._active_gpu() if config else GpuCaptureSelection()
        denied = {}
        for key, fact in switches.items():
            if not fact["requested"]:
                desired[key] = False
                if key in {"talk", "listen"}:
                    gpu = gpu.after_capture("self" if key == "talk" else "peer", current, False)
        option, errors = await self._configuration(run, config, desired, gpu)
        projected = option.candidate if option else current
        for key, fact in switches.items():
            if fact["requested"]:
                next_desired = {**desired, key: True}
                try:
                    await self._check_toggle(
                        run, key, True, projected, next_desired, preflight=True
                    )
                except _Denied as exc:
                    denied[key] = exc
                else:
                    desired = next_desired
        return option, errors, denied

    async def _apply_configuration(
        self, run: _Run, option: _Configuration, rows: dict[Operation, dict]
    ) -> dict:
        control = self.control
        current = control.settings.require_committed()
        candidate = option.candidate
        desired = self._desired()
        for op in option.goals:
            rows[op]["status"] = "pending"
        result = {}
        unchanged = ()
        try:
            extension, reasons = await self._read(
                run, control._inspect_candidate(candidate, option.slot)
            )
            if reasons:
                raise _Denied("configuration_unavailable", reasons)
            if desired["listen"]:
                requested = GpuCaptureSelection.requested(candidate, desired["talk"], True)
                attached = self._after_preset(
                    self._active_gpu(), requested, desired, self._attached_peer()
                )
                await self._check_peer(run, candidate, attached)
            self._owners(candidate, desired)
            self._guard(run)
            if len(option.goals) > 1 and control.application.preset_runtime_converged(current):
                unchanged = tuple(op for op in option.goals if _already_configured(current, op))
            with control.results.capture(revision=control._current_revision) as captured:
                try:
                    result = await control._apply_checked_candidate(
                        current, candidate, run.revision, extension, (), slot=option.slot
                    )
                finally:
                    if captured.committed_revision is not None:
                        result.update(saved=True, committed_revision=captured.committed_revision)
                    if captured.current and captured.current.diagnostics:
                        result["reason"] = captured.current.diagnostics.code
                    run.revision = control._current_revision()
            status = result["status"]
            if status not in {"noop", "applied"}:
                result.setdefault(
                    "reason",
                    result.get("error", {}).get(
                        "code", "runtime_not_converged" if result.get("saved") else status
                    ),
                )
                result["status"] = {"persistence_failed": "failed", "interrupted": "cancelled"}.get(
                    status, status
                )
        except _Denied as exc:
            _reject(result, exc)
        except Exception as exc:
            result.update(
                status="degraded" if result.get("saved") else "failed",
                reason=type(exc).__name__,
                runtime_converged=False,
            )
        finally:
            for op in option.goals:
                if (
                    option.slot
                    and op.intent is not Intent.APPLY_PRESET
                    and result.get("status") in {"rejected", "failed"}
                    and not result.get("saved")
                ):
                    rows[op]["status"] = "unattempted"
                elif op in unchanged and result.get("status") == "applied":
                    rows[op].update(status="noop", saved=True, runtime_converged=True)
                else:
                    rows[op].update(result)
        return result

    async def _toggle(self, run: _Run, key: str, fact: dict, denial: _Denied | None) -> None:
        control = self.control
        enabled = fact["requested"]
        before = self._states((key,))[key]
        fact.update(status="pending", before=asdict(before))
        try:
            if (
                key == "listen"
                and enabled
                and control.application.state().peer_translation_eula_accepted is not True
            ):
                fact.update(status="skipped", reason="desktop_peer_consent_required")
                return
            if before.matches(enabled):
                fact["status"] = "noop"
                return
            if denial:
                raise denial
            current = control.settings.require_committed()
            desired = self._desired()
            desired[key] = enabled
            await self._check_toggle(run, key, enabled, current, desired, preflight=False)
            self._guard(run)
            with control.results.capture(revision=control._current_revision) as captured:
                try:
                    result = await control.dispatch_voice_toggle(
                        key, enabled, run.receipt["operation_id"]
                    )
                finally:
                    if captured.committed_revision is not None:
                        fact.update(saved=True, committed_revision=captured.committed_revision)
                    run.revision = control._current_revision()
            after = self._states((key,))[key]
            status = result["status"]
            if status == "applied" and after.matches(enabled):
                fact["status"] = "applied"
            else:
                fact["status"] = {
                    "action_required": (
                        "degraded"
                        if after.desired != before.desired or fact.get("saved")
                        else "rejected"
                    ),
                    "persistence_failed": "failed",
                    "interrupted": "cancelled",
                    "applied": "degraded",
                }.get(status, status)
                fact["reason"] = (
                    result.get("reason") or result.get("action") or after.reason or status
                )
        except _Denied as exc:
            _reject(fact, exc)
        except Exception as exc:
            fact.update(
                status="degraded" if fact.get("saved") else "failed", reason=type(exc).__name__
            )
        finally:
            after = self._states((key,))[key]
            fact["after"] = asdict(after)
            if fact["status"] == "pending":
                fact["status"] = "applied" if after.matches(enabled) else "cancelled"
                if fact["status"] == "cancelled":
                    fact["reason"] = run.reason or "interrupted"

    async def _configure(
        self,
        run: _Run,
        rows: dict[Operation, dict],
        goals: tuple[Operation, ...],
        option: _Configuration | None,
        errors: dict[Operation, _Denied],
    ) -> bool:
        while option:
            result = await self._apply_configuration(run, option, rows)
            self._guard(run)
            if result["status"] == "cancelled":
                raise asyncio.CancelledError
            if result["status"] in {"applied", "noop"} or result.get("saved"):
                break
            if not option.slot or len(goals) == 1:
                break
            option, errors = await self._configuration(
                run, goals[1:], self._desired(), self._active_gpu()
            )
        for op, exc in errors.items():
            _reject(rows[op], exc)
        return any(rows[op]["status"] not in {"applied", "noop"} for op in goals)

    async def _dispatch(self, run: _Run, rows: dict[Operation, dict]) -> None:
        switches = {}
        config = []
        for op, row in rows.items():
            if values := _controls(op):
                facts = row["controls"] = {
                    key: {"requested": on, "status": "unattempted"} for key, on in values.items()
                }
                switches.update(facts)
            elif op.intent is not Intent.STATUS:
                config.append(op)
        goals = tuple(config)
        if switches or goals:
            option, errors, denied = await self._preflight(run, goals, switches)
            self._guard(run)
            changed = False
            for key, fact in switches.items():
                if not fact["requested"]:
                    await self._toggle(run, key, fact, None)
                    self._guard(run)
                    if fact["status"] == "cancelled":
                        raise asyncio.CancelledError
                    changed |= fact["status"] != "noop"
            if goals:
                if changed:
                    option, errors = await self._configuration(
                        run, goals, self._desired(), self._active_gpu()
                    )
                changed |= await self._configure(run, rows, goals, option, errors)
            for key, fact in switches.items():
                if fact["requested"]:
                    self._guard(run)
                    await self._toggle(run, key, fact, None if changed else denied.get(key))
                    self._guard(run)
                    if fact["status"] == "cancelled":
                        raise asyncio.CancelledError
                    changed |= fact["status"] not in {"noop", "applied"}
        for op, row in rows.items():
            if op.intent is Intent.STATUS:
                self._guard(run)
                row.update(
                    status="applied",
                    observation=self._status(self.control.settings.require_committed()),
                )

    async def _execute(self, run: _Run) -> None:
        run.started = True
        rows = run.receipt["goals"]
        status, reason = "failed", "execution_failed"
        try:
            with diagnostic_operation(
                self.control.instance_id, run.receipt["operation_id"], run.receipt["request_id"]
            ):
                self._guard(run)
                self._validate(run)
                async with self.control.voice_mutation_lock():
                    self._guard(run)
                    await self._dispatch(run, dict(zip(run.goals, rows, strict=True)))
                    self._guard(run)
                    reason = None
        except _Denied as exc:
            status, reason = "rejected", exc.code
        except RejectedDecision as exc:
            status, reason = "rejected", str(exc)
        except asyncio.CancelledError:
            status, reason = "cancelled", run.reason or "interrupted"
        except Exception as exc:
            status, reason = "failed", type(exc).__name__
        finally:
            for row in rows:
                if row["status"] == "pending":
                    row.update(status=status, reason=reason)
                if facts := row.get("controls"):
                    if all(f["status"] != "unattempted" for f in facts.values()):
                        row["status"], why = _summary(list(facts.values()))
                        if why:
                            row["reason"] = why
                    elif any(f["status"] != "unattempted" for f in facts.values()):
                        row.update(status=status, reason=reason)
            if reason is None:
                status, reason = _summary(rows, bool(run.receipt["omissions"]))
            self._finish(run, status, reason)
