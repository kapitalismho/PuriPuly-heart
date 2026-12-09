from __future__ import annotations

import json
from collections import OrderedDict, deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from puripuly_heart.core.clock import Clock
from puripuly_heart.core.diagnostics import current_diagnostic_operation
from puripuly_heart.core.messages import ErrorDiagnostics

from .presenter_projection import NativeRetryIntentProjection
from .protocol import (
    NATIVE_SELF_SCENE_TARGET,
    NativeFreshRenderGenerations,
    NativeFreshRenderTargets,
    NativeQuietTailEpisode,
    NativeQuietTailEpisodes,
    OverlayPresentationSnapshot,
)


@dataclass(frozen=True, slots=True)
class SceneEnvelope:
    snapshot: OverlayPresentationSnapshot
    message: str
    block_expirations: Mapping[str, float | None]
    admitted_at: float
    operation_identity: Mapping[str, str | None] = field(
        default_factory=current_diagnostic_operation
    )


@dataclass(frozen=True, slots=True)
class ControlEnvelope:
    key: str
    message: str
    payload_type: str
    operation_identity: Mapping[str, str | None] = field(
        default_factory=current_diagnostic_operation
    )


@dataclass(frozen=True, slots=True)
class OverlayDeliveryReceipt:
    stage: str
    outcome: str
    scene_revision: int | None
    connection_epoch: int | None
    cause: str | None
    observed_at: float
    diagnostics: ErrorDiagnostics | None = None


@dataclass(frozen=True, slots=True)
class SceneAdmission:
    receipt: OverlayDeliveryReceipt
    stored_snapshot: OverlayPresentationSnapshot
    writer_required: bool


class OverlayBridgeMailbox:
    def __init__(
        self,
        *,
        initial_snapshot: OverlayPresentationSnapshot,
        clock: Clock,
        scene_byte_limit: int,
        control_byte_limit: int,
        control_slot_limit: int,
        delivery_receipt_limit: int,
    ) -> None:
        self._clock = clock
        self._scene_byte_limit = scene_byte_limit
        self._control_byte_limit = control_byte_limit
        self._control_slot_limit = control_slot_limit
        self.snapshot = initial_snapshot
        self.current_scene = self.make_scene(initial_snapshot, {})
        self.pending_scene: SceneEnvelope | None = None
        self.active_scene: SceneEnvelope | None = None
        self.pending_controls: OrderedDict[str, ControlEnvelope] = OrderedDict()
        self.replay_required = False
        self.initial_desktop_runtime_controls: list[dict[str, Any]] = []
        self.startup_barrier_epoch: int | None = None
        self.last_snapshot_revision = initial_snapshot.revision
        self.delivery_receipts: deque[OverlayDeliveryReceipt] = deque(maxlen=delivery_receipt_limit)

    @property
    def retained_scene_bytes(self) -> int:
        envelopes = {id(self.current_scene): self.current_scene}
        if self.active_scene is not None:
            envelopes[id(self.active_scene)] = self.active_scene
        if self.pending_scene is not None:
            envelopes[id(self.pending_scene)] = self.pending_scene
        return sum(len(envelope.message.encode("utf-8")) for envelope in envelopes.values())

    def make_scene(
        self,
        snapshot: OverlayPresentationSnapshot,
        block_expirations: Mapping[str, float | None],
        *,
        startup_runtime_controls: Iterable[Mapping[str, Any]] | None = None,
    ) -> SceneEnvelope:
        payload: dict[str, Any] = {
            "type": "snapshot",
            "payload": snapshot.to_dict(),
        }
        if startup_runtime_controls is not None:
            payload["startup_runtime_controls"] = [
                dict(control) for control in startup_runtime_controls
            ]
        message = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return SceneEnvelope(
            snapshot=snapshot,
            message=message,
            block_expirations=dict(block_expirations),
            admitted_at=self._clock.now(),
        )

    def rebuild_current(
        self,
        *,
        startup_runtime_controls: Iterable[Mapping[str, Any]] | None = None,
    ) -> None:
        self.current_scene = replace(
            self.make_scene(
                self.current_scene.snapshot,
                self.current_scene.block_expirations,
                startup_runtime_controls=startup_runtime_controls,
            ),
            operation_identity=self.current_scene.operation_identity,
        )

    def admit_scene(
        self,
        snapshot: OverlayPresentationSnapshot,
        block_expirations: Mapping[str, float | None],
        *,
        startup_runtime_controls: Iterable[Mapping[str, Any]] | None = None,
    ) -> SceneAdmission:
        if snapshot.revision <= self.last_snapshot_revision:
            return SceneAdmission(
                receipt=self.record_delivery(
                    outcome="superseded_product",
                    scene_revision=snapshot.revision,
                    cause="stale_revision",
                ),
                stored_snapshot=self.snapshot,
                writer_required=False,
            )
        self.last_snapshot_revision = snapshot.revision
        if isinstance(startup_runtime_controls, Iterator):
            startup_runtime_controls = tuple(startup_runtime_controls)
        envelope: SceneEnvelope | None = self.make_scene(
            snapshot,
            block_expirations,
            startup_runtime_controls=startup_runtime_controls,
        )
        if len(envelope.message.encode("utf-8")) > self._scene_byte_limit:
            envelope = self._fit_without_guides(
                snapshot, block_expirations, startup_runtime_controls
            )
        if envelope is None:
            safety_snapshot = replace(
                snapshot,
                blocks=[],
                speaker_divider=False,
                native_fresh_render_generations=None,
                native_fresh_render_targets=None,
                native_quiet_tail_episodes=None,
            )
            envelope = self.make_scene(
                safety_snapshot,
                {},
                startup_runtime_controls=startup_runtime_controls,
            )
            self.snapshot = safety_snapshot
            self.current_scene = envelope
            self.pending_scene = envelope
            receipt = self.record_delivery(
                outcome="delivery_rejected",
                scene_revision=snapshot.revision,
                cause="scene_payload_exhausted",
            )
        else:
            self.snapshot = envelope.snapshot
            self.current_scene = envelope
            if self.pending_scene is not None:
                self.record_delivery(
                    outcome="superseded_product",
                    scene_revision=self.pending_scene.snapshot.revision,
                    cause="newer_scene",
                )
            self.pending_scene = envelope
            receipt = self.record_delivery(
                outcome="admitted",
                scene_revision=snapshot.revision,
                cause=None,
            )
        return SceneAdmission(
            receipt=receipt,
            stored_snapshot=self.snapshot,
            writer_required=True,
        )

    def _fit_without_guides(
        self,
        snapshot: OverlayPresentationSnapshot,
        expirations: Mapping[str, float | None],
        controls: Iterable[Mapping[str, Any]] | None,
    ) -> SceneEnvelope | None:
        primary = any(b.primary_readings is not None for b in snapshot.blocks)
        secondary = any(b.secondary_readings is not None for b in snapshot.blocks)
        for omit_primary, omit_secondary in ((True, False), (False, True), (True, True)):
            if (omit_primary and not primary) or (omit_secondary and not secondary):
                continue
            blocks = [
                (
                    replace(
                        b,
                        primary_readings=None if omit_primary else b.primary_readings,
                        secondary_readings=None if omit_secondary else b.secondary_readings,
                    )
                    if (omit_primary and b.primary_readings is not None)
                    or (omit_secondary and b.secondary_readings is not None)
                    else b
                )
                for b in snapshot.blocks
            ]
            envelope = self.make_scene(
                replace(snapshot, blocks=blocks), expirations, startup_runtime_controls=controls
            )
            if len(envelope.message.encode("utf-8")) <= self._scene_byte_limit:
                return envelope
        return None

    def enqueue_control(
        self,
        key: str,
        payload: Mapping[str, Any],
        *,
        terminal: bool = False,
    ) -> bool:
        message = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if len(message.encode("utf-8")) > self._control_byte_limit:
            raise ValueError("overlay control exceeds maximum size")
        if terminal and key not in self.pending_controls:
            while len(self.pending_controls) >= self._control_slot_limit:
                evicted_key = next(
                    (candidate for candidate in self.pending_controls if candidate != "shutdown"),
                    None,
                )
                if evicted_key is None:
                    break
                self.pending_controls.pop(evicted_key)
        nonterminal_limit = self._control_slot_limit - int("shutdown" in self.pending_controls)
        if (
            key not in self.pending_controls
            and not terminal
            and len(self.pending_controls) >= nonterminal_limit
        ):
            return False
        self.pending_controls.pop(key, None)
        self.pending_controls[key] = ControlEnvelope(
            key=key,
            message=message,
            payload_type=str(payload.get("type", key)),
        )
        return True

    def take_control(self, *, epoch: int) -> ControlEnvelope | None:
        shutdown = self.pending_controls.pop("shutdown", None)
        if shutdown is not None:
            return shutdown
        if self.startup_barrier_epoch == epoch:
            return None
        if not self.pending_controls:
            return None
        _, control = self.pending_controls.popitem(last=False)
        return control

    def abandon_startup_scene(self, *, cause: str) -> None:
        self.startup_barrier_epoch = None
        self.replay_required = False
        scene = self.pending_scene
        self.pending_scene = None
        if scene is not None:
            self.record_delivery(
                outcome="delivery_rejected",
                scene_revision=scene.snapshot.revision,
                cause=cause,
            )

    def take_scene_for_write(self) -> SceneEnvelope | None:
        if self.replay_required:
            self.replay_required = False
            self.pending_scene = None
            return self.current_scene
        scene = self.pending_scene
        self.pending_scene = None
        return scene

    def revalidated_scene_message(
        self,
        envelope: SceneEnvelope,
        *,
        startup_runtime_controls: Iterable[Mapping[str, Any]] | None = None,
    ) -> str:
        now = self._clock.now()
        valid_blocks = [
            block
            for block in envelope.snapshot.blocks
            if envelope.block_expirations.get(block.id) is None
            or now < envelope.block_expirations[block.id]
        ]
        if len(valid_blocks) == len(envelope.snapshot.blocks):
            return envelope.message
        visible = {block.id for block in valid_blocks}
        scene_drawable = any(
            NativeRetryIntentProjection._scene_drawable(block) for block in valid_blocks
        )
        targets = envelope.snapshot.native_fresh_render_targets
        self_target = (
            targets.self
            if targets is not None
            and (
                targets.self in visible
                or (targets.self == NATIVE_SELF_SCENE_TARGET and scene_drawable)
            )
            else None
        )
        peer_target = targets.peer if targets is not None and targets.peer in visible else None
        episodes = envelope.snapshot.native_quiet_tail_episodes
        generations = envelope.snapshot.native_fresh_render_generations
        self_episode = episodes.self if episodes is not None and self_target is not None else None
        self_generation = generations.self if generations is not None else None
        removed_self = any(
            block.channel == "self" and block.id not in visible
            for block in envelope.snapshot.blocks
        )
        rearm_self = bool(scene_drawable and removed_self and self_generation is not None)
        if rearm_self:
            self_target = NATIVE_SELF_SCENE_TARGET
            self_generation = NativeRetryIntentProjection.next_generation(self_generation)
            self_episode = NativeQuietTailEpisode(
                phase=NativeRetryIntentProjection.self_scene_phase(valid_blocks),
                generation=NativeRetryIntentProjection.next_generation(
                    episodes.self.generation if episodes is not None and episodes.self else None
                ),
            )
        self.record_delivery(
            outcome="send_time_pruned",
            scene_revision=envelope.snapshot.revision,
            cause="expired_self_scene_rearmed" if rearm_self else "expired_blocks",
        )
        snapshot = replace(
            envelope.snapshot,
            blocks=valid_blocks,
            speaker_divider=False,
            native_fresh_render_generations=NativeFreshRenderGenerations(
                self=self_generation if self_target is not None else None,
                peer=(
                    generations.peer
                    if generations is not None and peer_target is not None
                    else None
                ),
            ),
            native_fresh_render_targets=NativeFreshRenderTargets(
                self=self_target,
                peer=peer_target,
            ),
            native_quiet_tail_episodes=NativeQuietTailEpisodes(
                self=self_episode,
                peer=(episodes.peer if episodes is not None and peer_target is not None else None),
            ),
        )
        return self.make_scene(
            snapshot,
            {},
            startup_runtime_controls=startup_runtime_controls,
        ).message

    def record_delivery(
        self,
        *,
        outcome: str,
        scene_revision: int | None,
        cause: str | None,
        connection_epoch: int | None = None,
        diagnostics: ErrorDiagnostics | None = None,
    ) -> OverlayDeliveryReceipt:
        stages = {
            "written": "transport_written",
            "ambiguous": "ambiguous_receipt",
            "superseded_product": "superseded_product",
        }
        receipt = OverlayDeliveryReceipt(
            stage=stages.get(outcome, "delivery_admitted"),
            outcome=outcome,
            scene_revision=scene_revision,
            connection_epoch=connection_epoch,
            cause=cause,
            observed_at=self._clock.now(),
            diagnostics=diagnostics,
        )
        self.delivery_receipts.append(receipt)
        return receipt
