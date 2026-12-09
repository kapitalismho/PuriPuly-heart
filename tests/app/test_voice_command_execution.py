from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_peer_capture_session_config_from_vnext,
)
from puripuly_heart.cli.commands import _status_code
from puripuly_heart.core.voice_input.authority import VoiceInputIdentity
from puripuly_heart.core.voice_input.decision import (
    CatalogSlot,
    DecisionContext,
    DecisionResult,
    DecisionStatus,
    VoiceDecisionOutcome,
    decode_plan,
)
from tests.app.test_preset_control import PresetHarness


@dataclass
class Capture:
    provider_id: str
    desired_active: bool = False
    effective_active: bool = False
    has_source: bool = False
    provider_status: str = "inactive"
    failure_reason: str | None = None


class VoiceHarness(PresetHarness):
    def __init__(self, path):
        super().__init__(path)
        self.consent = False
        self.translation = self.translation_ready = self.translation_desired = False
        self.overlay = self.overlay_ready = False
        self.activations = []
        self.unready = set()
        self.audio_test = False
        self.target_reason = None
        self.recognition = {channel: Capture("local_cpu_auto") for channel in ("self", "peer")}
        self.control.pipeline = SimpleNamespace(
            self_capture=SimpleNamespace(snapshot=self.recognition["self"]),
            current=SimpleNamespace(
                peer_capture=SimpleNamespace(
                    snapshot=self.recognition["peer"],
                    running_config=None,
                    target_problem=self.target_problem,
                )
            ),
            local_asr_runtime=SimpleNamespace(
                snapshot=SimpleNamespace(
                    gpu=SimpleNamespace(
                        active_channels=frozenset(),
                        configured_device_id=None,
                        configured_model_id=None,
                    ),
                    closed=False,
                    channels=[
                        SimpleNamespace(
                            channel=c, provider_id="local_cpu_auto", pending_handoff=False
                        )
                        for c in self.recognition
                    ],
                )
            ),
            translation_runtime_configuration=object(),
        )
        self.control.translation_control_state = lambda: (
            self.translation_desired,
            self.translation,
            self.translation_ready,
        )
        self.control.voice_peer_config = build_peer_capture_session_config_from_vnext
        self.control.preset_readiness = self
        self.turn = 0

    async def target_problem(self, settings):
        return self.target_reason

    async def inspect(self, candidates, *, resources=None):
        return await self.inspect_scopes([(candidate, resources) for candidate in candidates])

    async def inspect_scopes(self, candidates):
        return [
            (
                ("Peer auto unsupported by selected provider",)
                if candidate.intent.languages.peer_source_mode == "auto"
                and candidate.intent.peer_stt.provider == "deepgram"
                else self.reasons
            )
            for candidate, _ in candidates
        ]

    def state(self):
        return SimpleNamespace(
            peer_translation_eula_accepted=self.consent,
            translation_enabled=self.translation,
            translation_runtime_ready=self.translation_ready,
            audio_test_active=self.audio_test,
        )

    def compatibility_settings(self):
        return self.settings.require_committed()

    def output_status(self):
        return {
            "overlay": {
                "desired_enabled": self.overlay,
                "lifecycle": (
                    "connected" if self.overlay_ready else "failed" if self.overlay else "off"
                ),
                "runtime_active": self.overlay_ready,
                "presentation_ready": self.overlay_ready,
                "effective_target": "desktop" if self.overlay_ready else None,
                "process_state": "connected" if self.overlay_ready else None,
                "settings_available": True,
                "ingress_stopped": False,
            }
        }

    async def wait_overlay_transition(self):
        return self.output_status()["overlay"]

    async def set_overlay_enabled(self, value):
        self.activations.append(("captions", value))
        self.overlay = value
        self.overlay_ready = value and "captions" not in self.unready

    def dashboard_managed_auth_prompt_kind(self):
        return "none"

    async def set_translation_enabled(self, value, *, allow_authorization):
        assert not allow_authorization
        self.activations.append(("translation", value))
        self.translation = self.translation_desired = value
        self.translation_ready = value and "translation" not in self.unready

    async def set_stt_enabled(self, value):
        self.activations.append(("talk", value))
        self._capture("self", value)

    async def set_peer_translation_enabled(self, value, *, enable_captions=True):
        assert not value or (self.consent and not enable_captions)
        self.activations.append(("listen", value))
        self.settings.set_peer_translation_enabled(value)
        self._capture("peer", value)

    def _capture(self, channel, value):
        state = self.recognition[channel]
        state.desired_active = value
        state.effective_active = state.has_source = value and channel not in self.unready
        if value:
            settings = self.settings.require_committed()
            state.provider_id = (
                settings.intent.stt if channel == "self" else settings.intent.peer_stt
            ).provider
            next(
                c
                for c in self.control.pipeline.local_asr_runtime.snapshot.channels
                if c.channel == channel
            ).provider_id = state.provider_id
        if channel == "peer":
            self.control.pipeline.current.peer_capture.running_config = (
                self.control.voice_peer_config(settings) if state.effective_active else None
            )
        state.provider_status = "ready" if state.effective_active else "inactive"
        state.failure_reason = "provider_failed" if value and not state.effective_active else None

    def plan(self, *blocks):
        ctx = DecisionContext(
            tuple(
                CatalogSlot(s.slot, s.alias, s.revision)
                for s in self.settings.require_committed().intent.presets.slots
            )
        )
        return decode_plan(
            {
                "blocks": [
                    [{"intent": key, "argument": arg} for key, arg in block] for block in blocks
                ]
            },
            ctx,
        )

    def admit(self):
        self.turn += 1
        identity = VoiceInputIdentity("native-session", 3, self.turn)
        self.control.voice_execution.authorize(identity)
        return identity

    def accept(self, identity, plan):
        self.control.voice_execution.decision(
            VoiceDecisionOutcome(
                identity, DecisionResult(DecisionStatus.ACCEPTED, "gemini", plan=plan)
            )
        )
        return self.control.voice_execution.last["operation_id"]

    async def execute(self, *blocks):
        operation = self.accept(self.admit(), self.plan(*blocks))
        return await self.control.wait(operation, timeout=2)


STATUS = [("status", None)]
ALL_ON = {key: True for key in ("talk", "listen", "translation", "captions")}
ALL_OFF = dict.fromkeys(ALL_ON, False)


async def test_all_consent_exception_continues_to_real_status_and_all_off_releases_only_controls(
    tmp_path,
):
    h = VoiceHarness(tmp_path / "settings.json")
    r = await h.execute([("toggle_all", ALL_ON)], STATUS)
    assert r["terminal"] and r["status"] == "partial" and _status_code(r, waiting=True) == 4
    assert (r["session"], r["epoch"], r["turn"]) == ("native-session", 3, 1)
    changed, observed = r["occurrences"]
    assert (
        changed["status"] == "partial"
        and changed["controls"]["listen"]["reason"] == "desktop_peer_consent_required"
    )
    assert {k: v["effective"] for k, v in observed["observation"]["controls"].items()} == {
        **ALL_ON,
        "listen": False,
    }
    assert h.activations == [("talk", True), ("translation", True), ("captions", True)]
    r = await h.execute([("toggle_all", ALL_OFF)], STATUS)
    assert r["status"] == "applied" and all(
        not v["desired"] and not v["effective"]
        for v in r["occurrences"][1]["observation"]["controls"].values()
    )
    assert (await h.execute([("toggle_talk", True)]))["status"] == "applied"
    assert (await h.control.query("voice_input.status", {}))["last_execution"]["turn"] == 3


@pytest.mark.parametrize(
    "tail,reason",
    [
        ([("toggle_listen", True)], "desktop_peer_consent_required"),
        ([("apply_preset", 2)], "empty_preset"),
        ([("set_self_dst2", "en")], "duplicate_target_language"),
    ],
)
async def test_invalid_tail_rejects_whole_including_all_exception(tmp_path, tail, reason):
    h = VoiceHarness(tmp_path / "settings.json")
    path = h.settings.path
    before = path.read_bytes()
    r = await h.execute([("toggle_all", ALL_ON)], tail)
    assert r["status"] == "rejected" and r["reason"] == reason
    assert [row["status"] for row in r["occurrences"]] == ["unattempted"] * 2
    assert not h.activations and path.read_bytes() == before


@pytest.mark.parametrize("captions", [False, "keep"])
async def test_consented_listen_preserves_scoped_caption_request_and_noop(tmp_path, captions):
    h = VoiceHarness(tmp_path / "settings.json")
    h.consent = True
    patch = {"talk": "keep", "listen": True, "translation": "keep", "captions": captions}
    r = await h.execute([("toggle_all", patch)], STATUS)
    observed = r["occurrences"][1]["observation"]["controls"]
    assert (
        r["status"] == "applied"
        and observed["listen"]["effective"]
        and not observed["captions"]["desired"]
    )
    assert (await h.execute([("toggle_listen", True)]))["status"] == "noop"
    assert h.activations == [("listen", True)]
    await h.execute([("toggle_captions", True)])
    after = await h.execute([("toggle_captions", False)], STATUS)
    assert after["occurrences"][1]["observation"]["controls"]["listen"]["effective"]
    assert h.activations == [("listen", True), ("captions", True), ("captions", False)]


async def test_open_block_enumeration_repetitions_and_intermediate_observation(tmp_path):
    h = VoiceHarness(tmp_path / "settings.json")
    r = await h.execute(
        [("toggle_captions", True), ("toggle_talk", True)],
        STATUS,
        [("toggle_captions", True)],
        [
            (
                "toggle_all",
                {"talk": "keep", "listen": False, "translation": "keep", "captions": False},
            )
        ],
    )
    assert h.activations == [("captions", True), ("talk", True), ("captions", False)]
    assert [(x["block"], x["index"], x["intent"], x["status"]) for x in r["occurrences"]] == [
        (0, 0, "toggle_captions", "applied"),
        (0, 1, "toggle_talk", "applied"),
        (1, 0, "status", "applied"),
        (2, 0, "toggle_captions", "noop"),
        (3, 0, "toggle_all", "applied"),
    ]
    assert (
        r["occurrences"][2]["observation"]["controls"]["captions"]["effective"]
        and not h.overlay_ready
    )


async def test_projected_preset_provider_and_later_language_writes_preflight_without_prefix(
    tmp_path,
):
    h = VoiceHarness(tmp_path / "settings.json")
    current = h.settings.require_committed()
    h.change_intent(peer_stt=replace(current.intent.peer_stt, provider="deepgram"))
    await h.operation("save", {"slot": 1})
    h.change_intent(peer_stt=current.intent.peer_stt)
    before = h.settings.path.read_bytes()
    r = await h.execute(
        [("toggle_captions", True)], [("apply_preset", 1)], [("set_peer_auto", None)]
    )
    assert r["status"] == "rejected" and "Peer auto unsupported" in str(
        r["occurrences"][2]["preflight_error"]
    )
    assert not h.activations and h.settings.path.read_bytes() == before
    r = await h.execute(
        [("set_self_target", "fr")], [("set_self_dst2", "ja")], [("set_lang_both", "ja")]
    )
    assert r["reason"] == "duplicate_target_language" and h.settings.path.read_bytes() == before
    plan = h.plan([("toggle_talk", True)], [("apply_preset", 1)])
    await h.operation("rename", {"slot": 1, "alias": "Night"})
    stale = await h.control.wait(h.accept(h.admit(), plan), 2)
    assert stale["reason"] == "slot_revision_conflict" and not h.activations


async def test_preset_directional_and_symmetric_changes_do_not_start_inactive_channels(tmp_path):
    h = VoiceHarness(tmp_path / "settings.json")
    await h.operation("save", {"slot": 1})
    r = await h.execute(
        [("set_peer_auto", None)], [("set_self_target", "ja")], [("set_self_dst2", "fr")], STATUS
    )
    lang = r["occurrences"][-1]["observation"]["languages"]
    assert lang == {
        "self_source": "ko",
        "self_target": "ja",
        "self_secondary_target": "fr",
        "peer_source_mode": "auto",
        "peer_target": "ko",
        "peer_source": "en",
    }
    both = await h.execute(
        [("set_lang_both", "zh-TW")],
        STATUS,
        [("set_peer_source", "ja")],
        [("set_self_dst2", None)],
        STATUS,
    )
    lang = both["occurrences"][1]["observation"]["languages"]
    assert (
        lang["self_target"] == lang["peer_source"] == "zh-TW"
        and lang["peer_source_mode"] == "manual"
        and lang["self_secondary_target"] == "fr"
    )
    last = both["occurrences"][-1]["observation"]
    assert (
        last["languages"]["peer_source"] == "ja"
        and last["languages"]["self_secondary_target"] is None
    )
    assert last["presets"][0]["state"] == "modified"
    r = await h.execute([("apply_preset", 1)], [("apply_preset", 1)], STATUS)
    assert [e["status"] for e in r["occurrences"]] == ["applied", "noop", "applied"] and r[
        "occurrences"
    ][-1]["observation"]["presets"][0]["state"] == "matching"
    assert not h.activations


async def test_unexpected_activation_failure_preserves_commit_and_does_not_observe_tail(tmp_path):
    h = VoiceHarness(tmp_path / "settings.json")
    h.fail_targets.add("ja")
    r = await h.execute([("toggle_captions", True)], [("set_self_target", "ja")], STATUS)
    prefix, failure, tail = r["occurrences"]
    assert r["status"] == "degraded" and prefix["status"] == "applied" and h.overlay_ready
    assert (
        failure["status"] == "degraded"
        and failure["saved"]
        and not failure["runtime_converged"]
        and failure["committed_revision"] == r["revision"]
    )
    assert tail["status"] == "unattempted" and "observation" not in tail
    assert h.settings.require_committed().intent.languages.target_language == "ja"
    assert (await h.execute([("set_self_target", "ja")]))["status"] == "degraded"
    h.fail_targets.clear()
    assert (await h.execute([("set_self_target", "ja")]))["status"] == "applied"
    assert (await h.execute([("set_self_target", "ja")]))["status"] == "noop"


async def test_degraded_all_stops_at_coordinate_and_does_not_turn_consent_skip_into_success(
    tmp_path,
):
    h = VoiceHarness(tmp_path / "settings.json")
    h.unready.add("translation")
    r = await h.execute([("toggle_all", ALL_ON)], STATUS)
    first, tail = r["occurrences"]
    assert (
        r["status"] == first["status"] == "degraded"
        and tail["status"] == "unattempted"
        and "observation" not in tail
    )
    assert {key: f["status"] for key, f in first["controls"].items()} == {
        "talk": "applied",
        "listen": "skipped",
        "translation": "degraded",
        "captions": "unattempted",
    }
    assert first["controls"]["translation"]["after"] == {
        "desired": True,
        "effective": False,
        "converged": False,
        "reason": "translation_not_converged",
    }
    assert (await h.execute([("toggle_translation", True)]))["status"] == "degraded"


@pytest.mark.parametrize(
    "gate,reason",
    [
        ("audio", "audio_test_active"),
        ("target", "process_not_running"),
        ("readiness", "configuration_unavailable"),
    ],
)
async def test_known_owner_denial_rejects_prior_caption_change(tmp_path, gate, reason):
    h = VoiceHarness(tmp_path / "settings.json")
    h.consent = True
    h.audio_test = gate == "audio"
    h.target_reason = reason if gate == "target" else None
    h.reasons = ("missing asset",) if gate == "readiness" else ()
    r = await h.execute([("toggle_captions", True)], [("toggle_listen", True)])
    assert r["status"] == "rejected" and r["reason"] == reason and not h.activations


async def test_replacement_progresses_while_old_preflight_cleanup_resists_cancellation(tmp_path):
    h = VoiceHarness(tmp_path / "settings.json")
    entered, release = asyncio.Event(), asyncio.Event()

    async def stuck(scopes):
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()
        return [() for _ in scopes]

    h.inspect_scopes = stuck
    old = h.accept(h.admit(), h.plan([("set_self_target", "ja")], STATUS))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        fresh = await h.execute([("toggle_captions", True)], STATUS)
        assert (
            fresh["status"] == "applied"
            and fresh["occurrences"][1]["observation"]["controls"]["captions"]["effective"]
        )
    finally:
        release.set()
    r = await h.control.wait(old, 2)
    assert r["status"] == "cancelled" and all(
        e["status"] == "unattempted" for e in r["occurrences"]
    )
    assert (
        h.settings.require_committed().intent.languages.target_language == "en"
        and h.control.voice_execution.last["operation_id"] == fresh["operation_id"]
    )


async def test_newer_control_after_release_or_post_commit_stops_suffix_without_rollback(tmp_path):
    h = VoiceHarness(tmp_path / "settings.json")
    first = h.admit()
    await h.control.submit(
        "capture.set", {"channel": "self", "enabled": False}, request_id="new-talk"
    )
    old = h.accept(first, h.plan([("toggle_talk", True)]))
    assert (await h.control.wait(old, 2))["reason"] == "state_changed"
    entered, release = asyncio.Event(), asyncio.Event()
    original = h.apply_preset_candidate

    async def delayed(candidate, **kwargs):
        committed = await original(candidate, **kwargs)
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()
        return committed

    h.apply_preset_candidate = delayed
    r1 = h.accept(h.admit(), h.plan([("set_self_target", "ja")], [("toggle_talk", True)], STATUS))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        h.admit()
    finally:
        release.set()
    r = await h.control.wait(r1, 2)
    assert r["status"] == "cancelled" and [e["status"] for e in r["occurrences"]] == [
        "applied",
        "unattempted",
        "unattempted",
    ]
    assert (
        r["occurrences"][0]["saved"]
        and h.settings.require_committed().intent.languages.target_language == "ja"
    )
    assert ("talk", True) not in h.activations
    assert all(
        "occurrences" not in e and "argument" not in e and "text" not in e
        for e in h.control.events.history
        if e["topic"] == "voice_input"
    )
    assert "observation" not in json.dumps(h.control.voice_execution.last)


@pytest.mark.parametrize("end", ["new_turn", "epoch_loss", "session_end", "mute_sync"])
async def test_released_native_classification_cannot_overwrite_new_authority(tmp_path, end):
    from puripuly_heart.core.voice_input.authority import VoiceInputEvent
    from puripuly_heart.core.voice_input.capture import VoiceCommandOutcome
    from puripuly_heart.core.voice_input.decision_owner import DecisionOwner, DecisionRoute

    h = VoiceHarness(tmp_path / "settings.json")
    entered, release, cleaned = asyncio.Event(), asyncio.Event(), asyncio.Event()
    observed = asyncio.Queue()

    class Classifier:
        async def classify(self, source, context, checkpoint, resources):
            if source == "older private phrase":
                entered.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    await release.wait()
                finally:
                    cleaned.set()
                return h.plan([("toggle_talk", True)])
            return h.plan([("toggle_captions", True)])

    async def prepare():
        return Classifier()

    def observe(result):
        h.control.voice_execution.decision(result)
        observed.put_nowait(result)

    owner = DecisionOwner(
        lambda: DecisionContext(()),
        lambda: (DecisionRoute("controlled", prepare),),
        native_authority=h.control.voice_execution.authorize,
        observe=observe,
    )

    def release_voice(turn, phrase):
        owner.input_event(VoiceInputEvent("admitted", turn, 2, 150))
        owner.input_event(VoiceInputEvent("released", turn, 3, 250, can_seal=True))
        owner.capture_outcome(VoiceCommandOutcome("transcript_ready", turn, text=phrase))

    old = VoiceInputIdentity("session", 1, 1)
    fresh = VoiceInputIdentity("replacement" if end == "session_end" else "session", 2, 2)
    try:
        release_voice(old, "older private phrase")
        await asyncio.wait_for(entered.wait(), 1)
        if end == "epoch_loss":
            owner.input_event(VoiceInputEvent("lost", VoiceInputIdentity("session", 1, 0), 4, 300))
        elif end == "session_end":
            owner.session_ended("session")
        elif end == "mute_sync":
            current = h.settings.require_committed()
            h.change_intent(
                osc=replace(
                    current.intent.osc, vrc_mic_intercept=not current.intent.osc.vrc_mic_intercept
                )
            )
            release.set()
            assert (await asyncio.wait_for(observed.get(), 1)).identity == old
            execution = await h.control.wait(h.control.voice_execution.last["operation_id"], 1)
            assert execution["status"] == "cancelled" and execution["reason"] == "state_changed"
        release_voice(fresh, "fresh private phrase")
        if end != "mute_sync":
            old_outcome = await asyncio.wait_for(observed.get(), 1)
            assert (
                old_outcome.identity == old
                and old_outcome.result.status is DecisionStatus.CANCELLED
            )
        fresh_outcome = await asyncio.wait_for(observed.get(), 1)
        assert (
            fresh_outcome.identity == fresh
            and fresh_outcome.result.status is DecisionStatus.ACCEPTED
        )
        result = await h.control.wait(h.control.voice_execution.last["operation_id"], 1)
        assert (
            result["turn"] == fresh.turn
            and result["status"] == "applied"
            and h.activations == [("captions", True)]
        )
        if end != "mute_sync":
            assert not cleaned.is_set()
    finally:
        release.set()
        await owner.close()
    assert h.activations == [("captions", True)] and "private phrase" not in str(
        h.control.events.history
    )


async def test_timed_out_preflights_cannot_accumulate_or_start_late_mutations(
    tmp_path, monkeypatch
):
    from puripuly_heart.app.services import voice_command_execution

    h = VoiceHarness(tmp_path / "settings.json")
    cancelled, release = asyncio.Queue(), asyncio.Event()

    async def stuck(scopes):
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.put_nowait(True)
            await release.wait()
        return [() for _ in scopes]

    h.inspect_scopes = stuck
    monkeypatch.setattr(voice_command_execution, "EXECUTION_TIMEOUT", 0.1)
    stale = []
    try:
        for _ in range(2):
            stale.append(h.accept(h.admit(), h.plan([("set_self_target", "ja")])))
            await asyncio.wait_for(cancelled.get(), 2)
        refused = await h.execute([("toggle_captions", True)])
        assert refused["status"] == "rejected" and refused["reason"] == "execution_cleanup_busy"
        assert not h.activations
    finally:
        release.set()
    for operation in stale:
        r = await h.control.wait(operation, 2)
        assert r["status"] == "cancelled" and r["reason"] == "execution_timeout"
        assert r["occurrences"][0]["status"] == "unattempted"
    await h.control.drain_operations()
    fresh = await h.execute([("toggle_captions", True)])
    assert fresh["status"] == "applied" and h.activations == [("captions", True)]
    assert h.settings.require_committed().intent.languages.target_language == "en"


@pytest.mark.parametrize("direct", ["set_self_target", "set_lang_both"])
async def test_direct_primary_write_cannot_retarget_inherited_peer_destination(tmp_path, direct):
    h = VoiceHarness(tmp_path / "settings.json")
    current = h.settings.require_committed()
    h.change_intent(languages=replace(current.intent.languages, peer_target_language=""))
    before = h.settings.path.read_bytes()
    r = await h.execute([("toggle_captions", True)], [(direct, "fr")], STATUS)
    assert r["status"] == "rejected" and r["reason"] == "preset_managed_peer_target_would_change"
    assert not h.activations and h.settings.path.read_bytes() == before
    assert (await h.execute([("set_self_target", current.intent.languages.target_language)]))[
        "status"
    ] == "noop"


async def test_malformed_bound_operand_or_open_conflict_cannot_apply_a_prefix(tmp_path):
    from puripuly_heart.core.voice_input.decision import CommandPlan, Intent, Operation

    h = VoiceHarness(tmp_path / "settings.json")
    start = Operation(Intent.TOGGLE_CAPTIONS, True)
    for tail, reason in [
        ((Operation(Intent.STATUS, False),), "invalid_operand"),
        ((Operation(Intent.SET_SELF_TARGET, "bogus"),), "invalid_operand"),
        (
            (Operation(Intent.TOGGLE_TALK, False), Operation(Intent.TOGGLE_TALK, True)),
            "conflicting_block",
        ),
    ]:
        op = h.accept(h.admit(), CommandPlan(((start,), tail)))
        r = await h.control.wait(op, 2)
        assert r["status"] == "rejected" and r["reason"] == reason and not h.activations
        assert all(row["status"] == "unattempted" for row in r["occurrences"])


async def test_known_gpu_model_conflict_in_later_step_is_not_an_activation_attempt(tmp_path):
    from puripuly_heart.config.provider_values import STTProviderName

    h = VoiceHarness(tmp_path / "settings.json")
    cfg = h.settings.require_committed().intent
    h.change_intent(
        stt=replace(cfg.stt, provider=STTProviderName.LOCAL_QWEN_GPU.value),
        peer_stt=replace(cfg.peer_stt, provider=STTProviderName.LOCAL_COHERE_GPU.value),
    )
    h.consent = True
    before = h.settings.path.read_bytes()
    r = await h.execute(
        [("toggle_captions", True)], [("toggle_talk", True)], [("toggle_listen", True)]
    )
    assert r["status"] == "rejected" and r["reason"] == "model_change_requires_quiesce"
    assert not h.activations and before == h.settings.path.read_bytes()


@pytest.mark.parametrize("op", [[("set_self_target", "ja")], [("toggle_talk", True)]])
async def test_dispatch_owned_thread_read_retires_before_cleanup_and_releases_control(tmp_path, op):
    from puripuly_heart.core.owned_thread import run_owned_thread_call

    h = VoiceHarness(tmp_path / "settings.json")
    entered, release, exited = asyncio.Event(), threading.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def slow_read():
        loop.call_soon_threadsafe(entered.set)
        release.wait()
        exited.set()

    async def inspect(candidates, *, resources=None):
        await run_owned_thread_call(slow_read)
        return [() for _ in candidates]

    h.inspect = inspect
    old = h.accept(h.admit(), h.plan(op, STATUS))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        new = await h.execute([("toggle_captions", True)], STATUS)
        r = await asyncio.wait_for(h.control.wait(old), 2)
        assert r["terminal"] and r["status"] == "cancelled" and r["reason"] == "superseded"
        assert [row["status"] for row in r["occurrences"]] == ["cancelled", "unattempted"]
        assert (
            new["status"] == "applied"
            and new["occurrences"][1]["observation"]["controls"]["captions"]["effective"]
        )
        submitted = await h.control.submit(
            "overlay.set", {"enabled": False}, request_id="ordinary-stop"
        )
        ordinary = await asyncio.wait_for(h.control.wait(submitted["operation_id"]), 2)
        assert ordinary["terminal"] and ordinary["status"] == "applied"
        assert not exited.is_set()
    finally:
        release.set()
        await h.control.drain_operations()
    assert exited.is_set() and h.activations == [("captions", True), ("captions", False)]
    assert h.settings.require_committed().intent.languages.target_language == "en"


@pytest.mark.parametrize("previous,next_", [("listen", "talk"), ("talk", "listen")])
async def test_all_hands_incompatible_gpu_between_explicit_channels_only(tmp_path, previous, next_):
    h = VoiceHarness(tmp_path / "settings.json")
    cfg = h.settings.require_committed().intent
    h.change_intent(
        stt=replace(cfg.stt, provider="local_qwen_gpu"),
        peer_stt=replace(cfg.peer_stt, provider="local_cohere_gpu"),
    )
    h.consent = True
    patch = dict.fromkeys(ALL_ON, "keep")
    assert (await h.execute([(f"toggle_{previous}", True)]))["status"] == "applied"
    for retained in ("keep", True):
        r = await h.execute([("toggle_all", {**patch, previous: retained, next_: True})])
        assert r["status"] == "rejected" and r["reason"] == "model_change_requires_quiesce"
    r = await h.execute([("toggle_all", {**patch, previous: False, next_: True})], STATUS)
    assert r["status"] == "applied"
    observed = r["occurrences"][1]["observation"]["controls"]
    assert observed[next_]["effective"] and not observed[previous]["effective"]
    assert h.activations == [(previous, True), (previous, False), (next_, True)]


async def test_shared_operation_saturation_refuses_native_without_a_phantom_operation(tmp_path):
    h = VoiceHarness(tmp_path / "settings.json")
    ids = []
    for i in range(256):
        receipt = await h.control.submit(
            "presets.save", {"slot": 1}, request_id=f"ordinary-{i}", expected_revision=0
        )
        ids.append(receipt["operation_id"])
    refused = h.accept(h.admit(), h.plan([("toggle_captions", True)]))
    meta = (await h.control.query("voice_input.status", {}))["last_execution"]
    assert refused is None and meta["operation_id"] is None and meta["request_id"]
    assert (
        meta["terminal"]
        and meta["status"] == "rejected"
        and meta["reason"] == "operation_capacity_reached"
    )
    assert meta["turn"] == 1 and not h.activations and set(h.control._operations) == set(ids)
    assert len(h.control._requests) == 256 and meta["request_id"] not in h.control._requests
    await h.control.drain_operations()
    r = await h.execute([("toggle_captions", True)], STATUS)
    assert (
        r["status"] == "applied"
        and r["turn"] == 2
        and len(h.control._operations) == len(h.control._requests) == 256
    )
    assert r["operation_id"] in h.control._operations and ids[0] not in h.control._operations


@pytest.mark.parametrize("candidate", [[("set_peer_source", "ja")], [("apply_preset", 1)]])
async def test_peer_attachment_projection_reuses_ambiguous_running_process_but_requires_restart_target(
    tmp_path, candidate
):
    from puripuly_heart.config.process_capture_resolution import (
        ProcessCaptureResolver,
        ProcessSnapshot,
    )
    from puripuly_heart.config.settings_vnext.schema import (
        CaptureTargetIntent,
        ProcessCaptureTargetIntent,
    )
    from puripuly_heart.core.peer_capture import (
        PeerCaptureResolvedTarget,
        PeerCaptureTargetResolution,
        PeerCaptureTargetStatus,
    )
    from tests.core.runtime.test_peer_capture_session import make_owner, wait_until

    h = VoiceHarness(tmp_path / "settings.json")
    h.consent = True
    exe = r"C:\synthetic\peer.exe"
    target = ProcessCaptureTargetIntent.generic_executable(exe)
    survivors = [ProcessSnapshot(123, None, True, exe, "first")]
    inventory = ProcessCaptureResolver(
        SimpleNamespace(snapshots=lambda: survivors), lambda: SimpleNamespace(available=True)
    )
    queries = []

    async def resolve(intent):
        queries.append(intent)
        if reason := inventory.resolve_for_start(target).unavailable_reason:
            return PeerCaptureTargetResolution(PeerCaptureTargetStatus.UNAVAILABLE, reason=reason)
        return PeerCaptureTargetResolution(
            PeerCaptureTargetStatus.RESOLVED, target=PeerCaptureResolvedTarget(intent=intent)
        )

    ended = asyncio.Event()

    async def run_loop(**_):
        await ended.wait()

    peer, _, _, _, sources, _ = make_owner(
        resolver=SimpleNamespace(resolve=resolve), run_audio_loop=run_loop
    )
    h.control.pipeline.current.peer_capture = peer
    canonical = h.settings.require_committed()
    h.change_intent(
        desktop_audio=replace(
            canonical.intent.desktop_audio,
            capture_target=CaptureTargetIntent(kind="process", process=target),
        )
    )

    async def listen(enabled, *, enable_captions=True):
        assert not enabled or not enable_captions
        h.settings.set_peer_translation_enabled(enabled)
        await peer.apply_policy(
            config=h.control.voice_peer_config(h.settings.require_committed()),
            desired_active=enabled,
        )

    h.set_peer_translation_enabled = listen
    persist = h.apply_preset_candidate

    async def converge(config, **kwargs):
        result = await persist(config, **kwargs)
        await peer.apply_policy(
            config=h.control.voice_peer_config(config),
            desired_active=h.settings.peer_translation_enabled(),
        )
        return result

    h.apply_preset_candidate = converge
    try:
        h.change_language("fr")
        await h.operation("save", {"slot": 1})
        h.change_language("en")
        assert (await h.execute([("toggle_listen", True)]))["status"] == "applied"
        n = len(queries)
        survivors.append(ProcessSnapshot(456, None, True, exe, "second"))
        assert (await h.execute([("toggle_listen", True)]))["status"] == "noop"
        assert (await h.execute([("set_peer_source", "fr")]))["status"] == "applied"
        assert len(queries) == n and len(sources) == 1 and not sources[0].close_calls
        sources[0].terminal_reason = "target_exited"
        ended.set()
        await wait_until(lambda: peer.snapshot.state.value == "faulted")
        ended.clear()
        assert h.settings.peer_translation_enabled() and not peer.snapshot.effective_active
        before = h.settings.path.read_bytes()
        r = await h.execute([("toggle_captions", True)], candidate, STATUS)
        assert r["status"] == "rejected" and r["reason"] == "ambiguous"
        assert all(row["status"] == "unattempted" for row in r["occurrences"])
        assert before == h.settings.path.read_bytes() and not h.overlay
        survivors.pop(0)
        r = await h.execute(candidate, STATUS)
        assert (
            r["status"] == "applied"
            and r["occurrences"][1]["observation"]["controls"]["listen"]["effective"]
        )
        assert len(sources) == 2 and not sources[1].close_calls
    finally:
        await peer.close()


async def test_running_peer_with_incompatible_signature_is_not_a_listen_noop(tmp_path):
    h = VoiceHarness(tmp_path / "settings.json")
    h.consent = True
    cfg = h.settings.require_committed().intent
    h.change_intent(peer_stt=replace(cfg.peer_stt, provider="qwen_audio"))
    assert (await h.execute([("toggle_listen", True)]))["status"] == "applied"
    h.change_intent(languages=replace(cfg.languages, peer_source_language="ja"))
    h.target_reason = "ambiguous"
    state = (await h.execute(STATUS))["occurrences"][0]["observation"]["controls"]["listen"]
    assert state["desired"] and state["effective"] and not state["converged"]
    blocked = await h.execute([("toggle_captions", True)], [("toggle_listen", True)])
    assert blocked["status"] == "rejected" and blocked["reason"] == "ambiguous" and not h.overlay
    h.target_reason = None
    fixed = await h.execute([("toggle_listen", True)], STATUS)
    assert fixed["occurrences"][0]["status"] == "applied"
    assert fixed["occurrences"][1]["observation"]["controls"]["listen"]["converged"]
    assert h.activations == [("listen", True), ("listen", True)]


async def test_two_cancelled_dispatch_workers_hold_their_slots_until_the_reads_exit(tmp_path):
    from puripuly_heart.core.owned_thread import run_owned_thread_call

    h = VoiceHarness(tmp_path / "settings.json")
    release = threading.Event()
    loop = asyncio.get_running_loop()
    entered = asyncio.Queue()

    def wait_read():
        loop.call_soon_threadsafe(entered.put_nowait, True)
        release.wait()

    async def inspect(candidates, **kwargs):
        await run_owned_thread_call(wait_read)
        return [() for _ in candidates]

    h.inspect = inspect
    try:
        for _ in range(2):
            op = h.accept(h.admit(), h.plan([("set_self_target", "ja")]))
            await asyncio.wait_for(entered.get(), 2)
            await h.control.cancel(op)
            result = await asyncio.wait_for(h.control.wait(op), 2)
            assert (
                result["terminal"]
                and result["status"] == "cancelled"
                and result["reason"] == "cancelled"
            )
        refused = await h.execute([("toggle_captions", True)])
        assert refused["status"] == "rejected" and refused["reason"] == "execution_cleanup_busy"
        assert refused["occurrences"][0]["status"] == "unattempted" and not h.activations
    finally:
        release.set()
        await h.control.drain_operations()
    assert (await h.execute([("toggle_captions", True)]))["status"] == "applied"
    assert h.settings.require_committed().intent.languages.target_language == "en"


async def test_lost_peer_start_eligibility_between_all_coordinates_stops_after_release(tmp_path):
    h = VoiceHarness(tmp_path / "settings.json")
    h.consent = True
    assert (await h.execute([("toggle_talk", True)]))["status"] == "applied"
    talk = h.set_stt_enabled

    async def stop(value):
        await talk(value)
        h.target_reason = "target_exited"

    h.set_stt_enabled = stop
    r = await h.execute(
        [
            (
                "toggle_all",
                {"talk": False, "listen": True, "translation": "keep", "captions": "keep"},
            )
        ],
        STATUS,
    )
    first, tail = r["occurrences"]
    assert r["status"] == "rejected" and r["reason"] == "target_exited"
    assert (
        first["controls"]["talk"]["status"] == "applied"
        and first["controls"]["listen"]["status"] == "rejected"
    )
    assert h.activations == [("talk", True), ("talk", False)] and tail["status"] == "unattempted"
