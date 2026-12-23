from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

from puripuly_heart.app.adapters.settings_vnext_canonical_persistence import (
    SettingsVNextCanonicalPersistenceAdapter,
)
from puripuly_heart.app.language_selection import LanguageSelectionChange
from puripuly_heart.app.ports.settings_view import SettingsApplyOutcome
from puripuly_heart.app.services.application_control import ApplicationControlOwner
from puripuly_heart.app.services.application_control_events import ControlEvents
from puripuly_heart.app.services.canonical_settings_persistence import SettingsOwner
from puripuly_heart.app.services.http_extension_registry import HttpExtensionRegistryService
from puripuly_heart.app.services.preset_presentation import (
    PresetPresentationOwner,
    preset_presentation_from_inspection,
)
from puripuly_heart.app.services.settings.settings_transaction_result import (
    SettingsTransactionResultOwner,
)
from puripuly_heart.config.settings_vnext.preset_projection import snapshot_preset
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, CustomSTTIntent
from puripuly_heart.config.settings_vnext.serialization import to_json_text
from puripuly_heart.core.http_extensions import HttpExtensionRegistry
from puripuly_heart.core.messages import (
    TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
    TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED,
    TransactionResult,
)


class PresetHarness:
    def __init__(self, path):
        path.write_text(to_json_text(AppSettingsVNext()), encoding="utf-8")
        self.settings = SettingsOwner(path, SettingsVNextCanonicalPersistenceAdapter())
        self.settings.start()
        self.results = SettingsTransactionResultOwner()
        self.effective = self.settings.require_committed().intent.languages.target_language
        self.reasons = ()
        self.fail_targets = set()
        self.extensions = None
        self.control = ApplicationControlOwner(
            application=self,
            settings=self.settings,
            pipeline=None,
            results=self.results,
            events=ControlEvents(),
            provisioning=lambda: None,
            gpu=lambda: None,
            peer=lambda: None,
            calibration=lambda: None,
            gemma=lambda: None,
            sync_ui=lambda: None,
            locale_choices=("en",),
            localize=str,
            gemma_selection=lambda _value: None,
            preset_readiness=SimpleNamespace(inspect=self.inspect),
        )
        self.control.bind_instance("preset-test-host")
        self.requests = 0

    def http_extension_registry(self):
        return self.extensions

    async def inspect(self, candidates):
        return [self.reasons for _ in candidates]

    def preset_runtime_converged(self, candidate):
        return self.effective == candidate.intent.languages.target_language

    async def apply_preset_candidate(self, candidate, *, http_extension=None):
        current = self.settings.require_committed()
        if current != candidate:
            self.settings.commit_delta(current, candidate)
            self.results.mark_settings_committed()
        target = candidate.intent.languages.target_language
        if target in self.fail_targets:
            self.effective = None
            status = TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED
        else:
            self.effective = target
            status = TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
        transaction = TransactionResult(status, None, None)
        self.results.set(transaction)
        return SettingsApplyOutcome(True, self.effective == target, transaction)

    async def operation(self, verb, args, *, revision=None):
        self.requests += 1
        receipt = await self.control.submit(
            f"presets.{verb}", args, request_id=str(self.requests), expected_revision=revision
        )
        return await self.control.wait(receipt["operation_id"], timeout=5)

    async def presets(self, *, configuration=False):
        return await self.control.query("presets.inspect", {"include_configuration": configuration})

    def change_language(self, target):
        current = self.settings.require_committed()
        languages = replace(current.intent.languages, target_language=target)
        self.change_intent(languages=languages)

    def change_intent(self, **changes):
        current = self.settings.require_committed()
        updated = replace(current, intent=replace(current.intent, **changes))
        self.settings.commit_delta(current, updated)


async def test_inspection_shows_second_source_the_preset_route_will_use(tmp_path) -> None:
    h = PresetHarness(tmp_path / "settings.json")
    current = h.settings.require_committed()
    h.change_intent(
        stt=replace(current.intent.stt, provider="soniox"),
        languages=replace(current.intent.languages, secondary_source_language="ja"),
    )
    saved = await h.operation("save", {"slot": 1}, revision=(await h.presets())["revision"])
    assert saved["status"] == "applied"
    current = h.settings.require_committed()
    h.change_intent(stt=replace(current.intent.stt, provider="deepgram"))

    inspected = await h.presets(configuration=True)
    assert inspected["slots"][0]["state"] == "modified"
    languages = preset_presentation_from_inspection(inspected).slot(1).languages
    assert languages.secondary_source == "ja"
    assert "effective_secondary_source_language" not in (await h.presets())["slots"][0]


async def test_alias_slot_identity_and_reapply_recovery(tmp_path) -> None:
    h = PresetHarness(tmp_path / "settings.json")
    empty = await h.presets()
    assert [item["state"] for item in empty["slots"]] == ["empty", "empty", "empty"]
    saved = await h.operation("save", {"slot": 1}, revision=empty["revision"])
    assert saved["status"] == "applied"
    named = await h.operation("rename", {"slot": 1, "alias": " Ｓｔｕｄｉｏ  East "})
    assert named["status"] == "applied"
    assert named["slot_revision"] != saved["slot_revision"]
    duplicate = await h.operation("rename", {"slot": 2, "alias": "studio east"})
    assert duplicate["error"]["code"] == "duplicate_alias"
    unnamed = await h.operation("rename", {"slot": 1, "alias": ""})
    assert unnamed["status"] == "applied"
    assert (await h.presets())["slots"][0]["alias"] == ""
    named = await h.operation("rename", {"slot": 1, "alias": "Studio East"})
    assert named["status"] == "applied"
    reserved = await h.operation("rename", {"slot": 2, "alias": "Talk off"})
    assert reserved["error"]["code"] == "invalid_or_reserved_alias"
    fuzzy = await h.operation("apply", {"selector": "studio eas"})
    assert fuzzy["error"]["code"] == "unknown_preset"
    stale = await h.operation("apply", {"selector": 1, "slot_revision": saved["slot_revision"]})
    assert stale["error"]["code"] == "slot_revision_conflict"
    stale = await h.operation("save", {"slot": 2}, revision=saved["revision"])
    assert stale["error"]["code"] == "revision_conflict"

    h.change_language("ja")
    assert (await h.presets())["slots"][0]["state"] == "modified"
    local = (await h.presets(configuration=True))["slots"][0]
    assert local["configuration"]["languages"]["target_language"] == "en"
    assert "configuration" not in (await h.presets())["slots"][0]
    assert "presets" not in (await h.control.query("settings.current", {}))["settings"]["intent"]
    h.fail_targets.add("en")
    result = await h.operation(
        "apply", {"selector": "studio east", "slot_revision": named["slot_revision"]}
    )
    assert result["terminal"] and result["status"] == "degraded" and result["saved"]
    assert not result["runtime_converged"]
    match = (await h.presets())["slots"][0]
    assert match["state"] == "matching" and match["runtime_converged"] is False
    assert (await h.operation("apply", {"selector": 1}))["status"] == "degraded"
    h.fail_targets.clear()
    assert (await h.operation("apply", {"selector": 1}))["status"] == "applied"
    noop = await h.operation("apply", {"selector": "1"})
    assert noop["terminal"] and noop["status"] == "noop" and h.effective == "en"


async def test_slot_and_language_change_reject_same_readiness_without_writes(tmp_path) -> None:
    path = tmp_path / "settings.json"
    h = PresetHarness(path)
    await h.operation("save", {"slot": 1})
    before = path.read_bytes()
    h.reasons = ("Peer auto detection is unavailable.",)
    presets = await h.presets()
    assert presets["slots"][0]["state"] == "unavailable"
    assert presets["slots"][1]["state"] == "empty"
    result = await h.operation("apply", {"selector": 1})
    change = LanguageSelectionChange("ko", "ja", "en", "ko", "auto", (), ())
    direct = await h.control.apply_language_candidate(change, expected_revision=presets["revision"])
    assert result["status"] == direct["status"] == "rejected"
    assert (
        result["error"]
        == direct["error"]
        == {
            "code": "configuration_unavailable",
            "reasons": list(h.reasons),
        }
    )
    assert path.read_bytes() == before and h.effective == "en"

    h.reasons = ()
    completed = await h.control.apply_language_candidate(
        change, expected_revision=presets["revision"]
    )
    assert completed["status"] == "applied" and h.effective == "ja"
    assert h.settings.require_committed().intent.languages.peer_source_mode == "auto"
    old = await h.control.apply_language_candidate(change, expected_revision=presets["revision"])
    assert old["error"]["code"] == "revision_conflict"


async def test_candidate_rejects_settings_changed_during_async_preflight(tmp_path) -> None:
    path = tmp_path / "settings.json"
    h = PresetHarness(path)
    await h.operation("save", {"slot": 1})
    h.change_language("ja")
    entered = asyncio.Event()
    proceed = asyncio.Event()

    async def inspect(candidates):
        entered.set()
        await proceed.wait()
        return [() for _ in candidates]

    h.control.preset_readiness = SimpleNamespace(inspect=inspect)
    submitted = await h.control.submit("presets.apply", {"selector": 1}, request_id="mid-preflight")
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        h.change_language("fr")
        competing_commit = path.read_bytes()
    finally:
        proceed.set()
    result = await h.control.wait(submitted["operation_id"], timeout=5)
    assert result["terminal"] and result["error"]["code"] == "revision_conflict"
    assert h.settings.require_committed().intent.languages.target_language == "fr"
    assert path.read_bytes() == competing_commit


async def test_realtime_custom_credentials_reject_save_without_exposing_private_readback(
    tmp_path,
) -> None:
    path = tmp_path / "settings.json"
    h = PresetHarness(path)
    initial = h.settings.require_committed()
    private_prompt = "synthetic private recognition prompt"
    private_word = "synthetic private recognition term"
    options = {"max_tokens": 100, "cache_key": "ordinary-option", "prompt": private_prompt}
    custom = CustomSTTIntent(
        mode="realtime",
        compatibility="openai_realtime",
        endpoint="wss://localhost/v1",
        extra=options,
    )
    stt = replace(
        initial.intent.stt,
        provider="custom_realtime",
        custom=custom,
        custom_terms={"en": [private_word]},
    )
    h.change_intent(stt=stt)
    saved = await h.operation("save", {"slot": 1})
    assert saved["status"] == "applied"
    inspected = await h.presets(configuration=True)
    scoped = inspected["slots"][0]["configuration"]["stt"]
    assert scoped["custom_terms"] == "<redacted>"
    assert scoped["custom"]["extra"] == {**options, "prompt": "<redacted>"}
    assert private_prompt not in json.dumps(inspected) and private_word not in json.dumps(inspected)
    persisted = json.loads(path.read_bytes())["intent"]["presets"]["slots"][0]["configuration"]
    assert persisted["stt"]["custom_terms"] == {"en": [private_word]}
    assert persisted["stt"]["custom"]["extra"] == options

    transport_secret = "synthetic-private-subscription-credential"
    h.change_intent(
        stt=replace(
            stt, custom=replace(custom, extra={**options, "subscription-key": transport_secret})
        )
    )
    before = path.read_bytes()
    current = await h.control.query("settings.current", {})
    assert transport_secret not in json.dumps(current)
    rejected = await h.operation("save", {"slot": 1}, revision=current["revision"])
    assert rejected["status"] == "rejected" and rejected["error"]["code"] == "inline_credentials"
    assert transport_secret not in json.dumps(rejected)
    assert rejected["revision"] == current["revision"] and path.read_bytes() == before
    assert (await h.presets(configuration=True))["slots"][0] == {
        **inspected["slots"][0],
        "state": "modified",
        "runtime_converged": None,
    }

    restored = await h.operation("apply", {"selector": 1, "slot_revision": saved["slot_revision"]})
    assert restored["status"] == "applied"
    assert h.settings.require_committed().intent.stt.custom.extra == options
    assert h.settings.require_committed().intent.stt.custom_terms == {"en": [private_word]}


async def test_presets_differing_only_by_voice_route_or_realtime_profile_restore_each_other(
    tmp_path,
) -> None:
    h = PresetHarness(tmp_path / "settings.json")

    def selection():
        intent = h.settings.require_committed().intent
        return (
            intent.translation.self_voice_route,
            intent.translation.peer_voice_route,
            intent.stt.custom.realtime_profile,
        )

    direct = "gemini-4-live-translate"
    choices = (
        ("asr_llm", "asr_llm", "legacy"),
        (direct, "asr_llm", "legacy"),
        ("asr_llm", direct, "official"),
    )
    for slot, (self_route, peer_route, profile) in enumerate(choices, start=1):
        intent = h.settings.require_committed().intent
        h.change_intent(
            translation=replace(
                intent.translation, self_voice_route=self_route, peer_voice_route=peer_route
            ),
            stt=replace(intent.stt, custom=replace(intent.stt.custom, realtime_profile=profile)),
        )
        assert (await h.operation("save", {"slot": slot}))["status"] == "applied"

    for slot in (1, 2, 3, 1):
        states = [item["state"] for item in (await h.presets())["slots"]]
        assert states[slot - 1] == "modified" and states.count("matching") == 1
        assert (await h.operation("apply", {"selector": slot}))["status"] == "applied"
        assert selection() == choices[slot - 1]
        assert (await h.presets())["slots"][slot - 1]["state"] == "matching"
        assert (await h.operation("apply", {"selector": slot}))["status"] == "noop"


def _http_preset_fixture(h, tmp_path):
    directory = tmp_path / "extensions"
    h.extensions = HttpExtensionRegistryService(HttpExtensionRegistry(directory))
    h.extensions.reload()
    translation = h.settings.require_committed().intent.translation
    h.change_intent(
        translation=replace(
            translation,
            model="custom_http",
            connection="custom_http",
            http_extension_id="synthetic",
        )
    )
    definition = {
        "schema_version": 1,
        "id": "synthetic",
        "name": "Synthetic translator",
        "url": "http://127.0.0.1:8080/original",
        "request": {"body": {"type": "json", "value": {"text": "{{text}}"}}},
        "response": {"type": "text"},
    }
    return directory / "synthetic.json", definition


async def test_http_preset_requires_saved_definition_and_can_rebind_by_explicit_save(
    tmp_path,
) -> None:
    path = tmp_path / "settings.json"
    h = PresetHarness(path)
    source, definition = _http_preset_fixture(h, tmp_path)
    missing = await h.operation("save", {"slot": 1})
    assert missing["saved"] and missing["configuration_state"] == "unavailable"
    assert (await h.presets())["slots"][0]["state"] == "unavailable"

    source.write_text(json.dumps(definition), encoding="utf-8")
    h.extensions.reload()
    before = path.read_bytes()
    unbound = await h.operation("apply", {"selector": 1}, revision=missing["revision"])
    assert unbound["status"] == "rejected"
    assert "save this preset again" in unbound["error"]["reasons"][0]
    assert unbound["revision"] == missing["revision"] and path.read_bytes() == before

    bound = await h.operation("save", {"slot": 1}, revision=missing["revision"])
    assert bound["status"] == "applied" and bound["slot_revision"] != missing["slot_revision"]
    persisted = json.loads(path.read_bytes())["intent"]["presets"]["slots"][0]
    assert (
        persisted["http_extension_fingerprint"]
        == h.extensions.snapshot.get("synthetic").fingerprint
    )
    assert definition["url"] not in json.dumps(persisted)
    assert (await h.operation("apply", {"selector": 1}))["status"] == "noop"

    h.change_language("ja")
    original_bytes = path.read_bytes()
    revision = (await h.presets())["revision"]
    updated = {**definition, "url": "http://127.0.0.1:8080/replacement"}
    changed_body = {**definition, "request": {"body": {"type": "none"}}}
    for changed in (updated, changed_body, None):
        if changed is None:
            source.unlink()
        else:
            source.write_text(json.dumps(changed), encoding="utf-8")
        h.extensions.reload()
        inspect = await h.presets()
        assert inspect["slots"][0]["state"] == "unavailable"
        assert inspect["slots"][0]["runtime_converged"] is None
        result = await h.operation("apply", {"selector": 1}, revision=revision)
        assert result["status"] == "rejected" and result["revision"] == revision
        assert result["error"]["reasons"] == inspect["slots"][0]["reasons"]
        assert path.read_bytes() == original_bytes
        assert h.settings.require_committed().intent.languages.target_language == "ja"

    source.write_text(json.dumps(definition), encoding="utf-8")
    h.extensions.reload()
    assert (await h.presets())["slots"][0]["state"] == "modified"
    restored = await h.operation("apply", {"selector": 1}, revision=revision)
    assert restored["status"] == "applied" and h.effective == "en"

    source.write_text(json.dumps(updated), encoding="utf-8")
    h.extensions.reload()
    assert (await h.presets())["slots"][0]["state"] == "unavailable"
    rebound = await h.operation("save", {"slot": 1}, revision=restored["revision"])
    assert rebound["status"] == "applied" and rebound["slot_revision"] != bound["slot_revision"]
    stale = await h.operation("apply", {"selector": 1, "slot_revision": bound["slot_revision"]})
    assert stale["error"]["code"] == "slot_revision_conflict"
    assert (await h.presets())["slots"][0]["state"] == "matching"
    assert (await h.operation("apply", {"selector": 1}))["status"] == "noop"


async def test_http_registry_reload_during_preflight_cannot_apply_replacement(tmp_path) -> None:
    path = tmp_path / "settings.json"
    h = PresetHarness(path)
    source, definition = _http_preset_fixture(h, tmp_path)
    source.write_text(json.dumps(definition), encoding="utf-8")
    h.extensions.reload()
    await h.operation("save", {"slot": 1})
    h.change_language("ja")
    before = path.read_bytes()
    revision = (await h.presets())["revision"]
    entered = asyncio.Event()
    proceed = asyncio.Event()

    async def inspect(candidates):
        entered.set()
        await proceed.wait()
        return [() for _ in candidates]

    h.control.preset_readiness = SimpleNamespace(inspect=inspect)
    submitted = await h.control.submit("presets.apply", {"selector": 1}, request_id="reload")
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        definition["url"] = "http://127.0.0.1:8080/replacement"
        source.write_text(json.dumps(definition), encoding="utf-8")
        h.extensions.reload()
    finally:
        proceed.set()
    result = await h.control.wait(submitted["operation_id"], timeout=5)
    assert result["status"] == "rejected" and result["revision"] == revision
    assert "HTTP extension changed" in result["error"]["reasons"][0]
    assert path.read_bytes() == before
    assert h.settings.require_committed().intent.languages.target_language == "ja"


async def test_seed_runs_once_and_apply_moves_active_pointer(tmp_path) -> None:
    h = PresetHarness(tmp_path / "settings.json")
    await h.control.seed_presets()
    seeded = await h.presets()
    assert seeded["active_slot"] == 1
    assert [item["state"] for item in seeded["slots"]] == ["matching", "empty", "empty"]
    assert [item["active"] for item in seeded["slots"]] == [True, False, False]

    h.change_language("ja")
    await h.control.seed_presets()
    assert (await h.presets())["slots"][0]["state"] == "modified"

    saved = await h.operation("save", {"slot": 2})
    assert saved["status"] == "applied"
    assert (await h.presets())["active_slot"] == 2
    applied = await h.operation("apply", {"selector": 1})
    assert applied["status"] == "applied" and applied["active_slot"] == 1
    assert h.settings.require_committed().intent.languages.target_language == "en"
    renamed = await h.operation("rename", {"slot": 1, "alias": "Home"})
    assert renamed["status"] == "applied"
    assert (await h.presets())["active_slot"] == 1

    reloaded = SettingsOwner(tmp_path / "settings.json", SettingsVNextCanonicalPersistenceAdapter())
    reloaded.start()
    assert reloaded.require_committed().intent.presets.active_slot == 1


async def test_edited_save_stores_configuration_without_applying_or_moving_pointer(
    tmp_path,
) -> None:
    h = PresetHarness(tmp_path / "settings.json")
    await h.operation("save", {"slot": 1})
    edited = json.loads(json.dumps(snapshot_preset(h.settings.require_committed())))
    edited["languages"]["target_language"] = "ja"
    saved = await h.operation("save", {"slot": 2, "configuration": edited})
    assert saved["status"] == "applied" and "configuration_state" not in saved
    presets = await h.presets(configuration=True)
    assert presets["active_slot"] == 1
    assert presets["slots"][1]["configuration"]["languages"]["target_language"] == "ja"
    assert presets["slots"][1]["state"] == "modified" and not presets["slots"][1]["active"]
    assert h.settings.require_committed().intent.languages.target_language == "en"
    presentation = preset_presentation_from_inspection(presets)
    assert [item.state for item in presentation.slots] == ["running", "saved", "empty"]
    assert presentation.slot(2).languages.target == "ja"
    h.change_language("ja")
    modified = preset_presentation_from_inspection(await h.presets())
    assert [item.state for item in modified.slots] == ["modified", "saved", "empty"]
    h.change_language("en")

    h.reasons = ("Peer auto detection is unavailable.",)
    unavailable = await h.operation("save", {"slot": 1, "configuration": edited})
    assert unavailable["saved"] and unavailable["configuration_state"] == "unavailable"
    assert unavailable["reasons"] == ["Peer auto detection is unavailable."]
    assert (await h.presets())["active_slot"] == 1

    edited["languages"]["target_language"] = 7
    invalid = await h.operation("save", {"slot": 3, "configuration": edited})
    assert invalid["error"]["code"] == "invalid_configuration"
    assert (await h.presets())["slots"][2]["state"] == "empty"


async def test_preset_ignores_changes_to_global_broker_authority(tmp_path) -> None:
    h = PresetHarness(tmp_path / "settings.json")
    await h.operation("save", {"slot": 1})
    broker = "https://new-authority.invalid"
    translation = h.settings.require_committed().intent.translation
    h.change_intent(translation=replace(translation, openrouter_broker_base_url=broker))
    assert (await h.presets())["slots"][0]["state"] == "matching"
    assert (await h.operation("apply", {"selector": 1}))["status"] == "noop"

    h.change_language("ja")
    assert (await h.operation("apply", {"selector": 1}))["status"] == "applied"
    current = h.settings.require_committed().intent
    assert current.translation.openrouter_broker_base_url == broker
    assert current.languages.target_language == "en"


async def test_preset_presentation_owner_retries_after_transient_failure() -> None:
    calls = 0
    received = []
    refreshed = asyncio.Event()

    async def inspect():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient")
        return {"revision": 1, "active_slot": None, "slots": []}

    def observe(presentation):
        received.append(presentation)
        refreshed.set()

    owner = PresetPresentationOwner(inspect)
    try:
        owner.observe(observe)
        await asyncio.wait_for(refreshed.wait(), timeout=2.0)
    finally:
        owner.close()
    assert calls == 2
    assert len(received) == 1 and received[0].revision == 1
