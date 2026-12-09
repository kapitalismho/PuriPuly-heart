from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import secrets
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from puripuly_heart.app.services.application_control import InvalidArgumentsError
from puripuly_heart.cli import commands
from puripuly_heart.cli.main import main
from puripuly_heart.cli.transport import ControlServer
from puripuly_heart.composition.application_runtime import compose_application_runtime
from puripuly_heart.composition.headless_application import HeadlessApplicationPresentation
from puripuly_heart.config.settings_vnext.facade import load_vnext_settings
from puripuly_heart.config.settings_vnext.preset_schema import PresetSettings, PresetSlot
from puripuly_heart.config.settings_vnext.schema import (
    AppSettingsVNext,
    ProviderVerificationEntry,
    SecretsIntent,
)
from puripuly_heart.config.settings_vnext.serialization import to_dict
from puripuly_heart.core.storage.secrets import EncryptedFileSecretStore
from puripuly_heart.core.voice_input.authority import VoiceInputEvent, VoiceInputIdentity
from puripuly_heart.core.voice_input.capture import VoiceCommandOutcome
from puripuly_heart.providers import decision
from tests.app.test_index_translation_composed import composed as composed


def _control(tmp_path, monkeypatch, *, rejected, sink=None, before_response=None):
    passphrase = "test-local"
    key = "synthetic-gemini"
    path = tmp_path / "settings.json"
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", passphrase)
    EncryptedFileSecretStore(tmp_path / "keys.json", passphrase=passphrase).set(
        "gemini_api_key", key
    )
    s = AppSettingsVNext()
    slots = PresetSettings(
        slots=(
            PresetSlot(1, "Morning", 3),
            PresetSlot(2, "Evening", 5),
            PresetSlot(3, "Holiday", 7),
        )
    )
    s = replace(
        s,
        intent=replace(
            s.intent,
            presets=slots,
            secrets=SecretsIntent(backend="encrypted_file", encrypted_file_path="keys.json"),
            telemetry=replace(s.intent.telemetry, enabled=False),
            osc=replace(s.intent.osc, connection_mode="off"),
        ),
        state=replace(
            s.state,
            provider_verification=replace(
                s.state.provider_verification,
                gemini=ProviderVerificationEntry(
                    status="verified",
                    provider="gemini",
                    secret_key="gemini_api_key",
                    secret_fingerprint="sha256:" + hashlib.sha256(key.encode()).hexdigest(),
                    verifier_context={"flow": "key_probe"},
                ),
            ),
        ),
    )
    path.write_text(json.dumps(to_dict(s)), encoding="utf-8")
    presentation = HeadlessApplicationPresentation()
    app = compose_application_runtime(
        presentation=presentation, config_path=path, voice_decision_sink=sink
    )
    presentation.application = app
    control = app.control()
    control.settings.start()
    control.bind_instance("owned-headless")
    calls = []

    async def handle(request):
        body = json.loads(request.content)
        calls.append(body)
        if before_response is not None:
            await before_response()
        assert request.headers["x-goog-api-key"] == key
        assert body["generationConfig"]["responseMimeType"] == "application/json"
        source = body["contents"][0]["parts"][0]["text"]
        assert (
            key not in source
            and "openrouter_broker_base_url" not in source
            and "revision" not in source
        )
        assert "Evening" in source and "private-transcript" in source
        blocks = (
            []
            if rejected
            else [
                [{"intent": "apply_preset", "argument": 2}],
                [{"intent": "toggle_talk", "argument": False}],
                [{"intent": "status", "argument": None}],
            ]
        )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": json.dumps({"blocks": blocks})}]},
                    }
                ]
            },
        )

    async def client():
        return httpx.AsyncClient(transport=httpx.MockTransport(handle))

    monkeypatch.setattr(decision, "open_client", client)
    return control, path, calls


@pytest.mark.parametrize("rejected", [False, True])
def test_cli_returns_terminal_classification_without_changing_settings_or_publishing_transcript(
    tmp_path, monkeypatch, capsys, rejected
):
    control, path, calls = _control(tmp_path, monkeypatch, rejected=rejected)
    prior = (path.read_bytes(), (tmp_path / "keys.json").read_bytes(), control.events.sequence)
    monkeypatch.setattr(commands, "_instance", lambda _: object())

    async def request(_, method, args, **_kwargs):
        assert method == "query" and args["name"] == "voice_input.interpret"
        try:
            return await control.query(args["name"], args["values"])
        finally:
            control.freeze_ingress()
            await control.drain_operations()

    monkeypatch.setattr(commands, "request", request)
    monkeypatch.setattr(commands.sys, "stdin", io.StringIO("private-transcript"))
    assert main(["--config", str(path), "voice-input", "interpret", "--stdin"]) == (
        4 if rejected else 0
    )
    output = capsys.readouterr()
    receipt = json.loads(output.out)
    assert (
        "private-transcript" not in output.out + output.err
        and receipt["instance_id"] == "owned-headless"
    )
    assert (
        receipt["route"] == "gemini"
        and len(calls) == 1
        and receipt["status"] == ("rejected" if rejected else "accepted")
    )
    if rejected:
        assert receipt["plan"] is None
    else:
        assert receipt["plan"]["blocks"] == [
            [{"intent": "apply_preset", "argument": {"slot": 2, "revision": 5}}],
            [{"intent": "toggle_talk", "argument": False}],
            [{"intent": "status", "argument": None}],
        ]
    assert (
        path.read_bytes(),
        (tmp_path / "keys.json").read_bytes(),
        control.events.sequence,
    ) == prior


async def test_model_and_client_cannot_submit_unknown_context_fields(tmp_path, monkeypatch):
    control, _, calls = _control(tmp_path, monkeypatch, rejected=False)
    try:
        for args in (
            {"transcript": "private-transcript", "slots": []},
            {"transcript": 123},
            {"transcript": " "},
            {"transcript": "x" * 513},
        ):
            with pytest.raises(InvalidArgumentsError):
                await control.query("voice_input.interpret", args)
        assert not calls
    finally:
        control.freeze_ingress()
        await control.drain_operations()


async def test_managed_exhaustion_during_classification_retires_native_result(
    tmp_path, monkeypatch
):
    entered, release, decided = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def pause():
        entered.set()
        await release.wait()

    control, _, _ = _control(
        tmp_path, monkeypatch, rejected=False, sink=lambda _: decided.set(), before_response=pause
    )
    native = control.decisions
    turn = VoiceInputIdentity("gesture", 1, 2)
    try:
        native.input_event(VoiceInputEvent("admitted", turn, 2, 0))
        native.capture_outcome(
            VoiceCommandOutcome("transcript_ready", turn, text="private-transcript native")
        )
        await asyncio.wait_for(entered.wait(), 1)
        control.application._input_runtime.translation.disable_for_managed_exhaustion(
            reopen_founder_letter=False
        )
        release.set()
        await asyncio.wait_for(decided.wait(), 1)
        status = await control.query("voice_input.status", {})
        r = await control.wait(status["last_execution"]["operation_id"], 1)
        assert status["last_decision"]["status"] == "accepted" and r["status"] == "cancelled"
        assert r["reason"] == "state_changed" and all(
            entry["status"] == "unattempted" for entry in r["occurrences"]
        )
    finally:
        release.set()
        control.freeze_ingress()
        await control.drain_operations()


async def test_read_only_query_preserves_native_capture_and_classification(tmp_path, monkeypatch):
    entered, release, published = asyncio.Event(), asyncio.Event(), asyncio.Event()
    outcomes = []

    def sink(outcome):
        outcomes.append(outcome)
        published.set()

    async def pause():
        entered.set()
        await release.wait()

    control, _, calls = _control(
        tmp_path, monkeypatch, rejected=False, sink=sink, before_response=pause
    )
    turn = VoiceInputIdentity("gesture", 1, 3)
    native = control.decisions

    async def query():
        return await control.query(
            "voice_input.interpret", {"transcript": "private-transcript diagnostic"}
        )

    try:
        native.input_event(VoiceInputEvent("admitted", turn, 2, 0))
        assert (await query())["reason"] == "native_command_busy"
        assert not calls
        native.capture_outcome(
            VoiceCommandOutcome("transcript_ready", turn, text="private-transcript native")
        )
        await asyncio.wait_for(entered.wait(), 1)
        assert (await query())["reason"] == "native_command_busy"
        release.set()
        await asyncio.wait_for(published.wait(), 1)
        assert (
            len(outcomes) == 1
            and outcomes[0].identity == turn
            and outcomes[0].result.status == "accepted"
        )
        assert (await query())["status"] == "accepted" and len(calls) == 2
        queried_status = await control.query("voice_input.status", {})
        assert queried_status["last_decision"]["turn"] == turn.turn
        assert "private-transcript" not in str(queried_status)
        execution = await control.wait(queried_status["last_execution"]["operation_id"], 2)
        assert (execution["session"], execution["epoch"], execution["turn"]) == (
            turn.session,
            turn.epoch,
            turn.turn,
        )
        assert execution["status"] == "rejected" and execution["reason"] == "empty_preset"
        assert all(row["status"] == "unattempted" for row in execution["occurrences"])
        assert "private-transcript" not in str(control.events.history)
    finally:
        release.set()
        control.freeze_ingress()
        await control.drain_operations()


async def test_new_native_admission_fences_old_query_but_failed_capture_does_not_block_queries(
    tmp_path, monkeypatch
):
    entered, release = asyncio.Event(), asyncio.Event()

    async def pause():
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()

    control, _, calls = _control(tmp_path, monkeypatch, rejected=False, before_response=pause)

    def query():
        return control.query("voice_input.interpret", {"transcript": "private-transcript query"})

    old = asyncio.create_task(query())
    turn = VoiceInputIdentity("voice", 1, 1)
    try:
        await asyncio.wait_for(entered.wait(), 1)
        control.decisions.input_event(VoiceInputEvent("admitted", turn, 2, 0))
        retired = await asyncio.wait_for(old, 0.5)
        assert retired["status"] == "cancelled" and retired["plan"] is None
        control.decisions.capture_outcome(VoiceCommandOutcome("failed", turn))
        new = VoiceInputIdentity("voice", 1, 2)
        control.decisions.capture_outcome(VoiceCommandOutcome("failed", new))
        control.decisions.input_event(VoiceInputEvent("admitted", new, 5, 1))
        release.set()
        assert (await query())["status"] == "accepted" and len(calls) == 2
    finally:
        release.set()
        control.freeze_ingress()
        await control.drain_operations()


async def test_cli_translation_demand_qualifies_only_the_attached_kt_classifier(
    composed, monkeypatch, capsys
):
    path, ordinary_http, create = composed
    settings = load_vnext_settings(path).settings
    key = "synthetic-kt-byok"
    translation = replace(
        settings.intent.translation,
        model="gemma4_26b_31b",
        connection="openrouter_korea",
        openrouter_model=decision.KT_MODEL,
        openrouter_provider_routing="gemma4_31b_korea",
        openrouter_selected_source="byok",
        openrouter_selection_alias="gemma4_26b_31b_byok",
    )
    verified = ProviderVerificationEntry(
        status="verified",
        provider="openrouter",
        secret_key="openrouter_api_key",
        secret_fingerprint="sha256:" + hashlib.sha256(key.encode()).hexdigest(),
        verifier_context={"flow": "key_probe"},
    )
    settings = replace(
        settings,
        intent=replace(settings.intent, translation=translation),
        state=replace(
            settings.state,
            provider_verification=replace(
                settings.state.provider_verification, openrouter=verified
            ),
        ),
    )
    path.write_text(json.dumps(to_dict(settings)), encoding="utf-8")
    EncryptedFileSecretStore(
        path.parent / settings.intent.secrets.encrypted_file_path,
        passphrase=os.environ["PURIPULY_HEART_SECRETS_PASSPHRASE"],
    ).set("openrouter_api_key", key)
    calls = []
    hold, release = asyncio.Event(), asyncio.Event()
    blocks = [
        [{"intent": "toggle_captions", "argument": False}],
        [{"intent": "status", "argument": None}],
    ]

    async def handle(request):
        assert request.headers["authorization"] == "Bearer " + key
        data = json.loads(request.content)
        calls.append((request.url.path, data["model"]))
        if request.url.path == "/api/alpha/decisions":
            return httpx.Response(503)
        assert request.url.path == "/api/v1/chat/completions"
        assert data["provider"] == {
            "only": ["kt"],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
        assert data["response_format"]["json_schema"]["strict"] is True
        if "pending-utterance" in data["messages"][-1]["content"]:
            hold.set()
            await release.wait()
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps({"blocks": blocks})},
                    }
                ]
            },
        )

    async def client():
        return httpx.AsyncClient(transport=httpx.MockTransport(handle))

    monkeypatch.setattr(decision, "open_client", client)
    app, presentation = create()
    await app.start()
    control = app.control()
    token = secrets.token_urlsafe(48)
    server = ControlServer(control, instance_id=control.instance_id, token=token)
    record = SimpleNamespace(
        instance_id=control.instance_id, token=token, port=await server.start()
    )
    monkeypatch.setattr(commands, "_instance", lambda _: record)

    async def cli(*args, stdin=None, exit_code=0):
        if stdin is not None:
            monkeypatch.setattr(commands.sys, "stdin", io.StringIO(stdin))
        assert await asyncio.to_thread(main, ["--config", str(path), *args]) == exit_code
        return json.loads(capsys.readouterr().out)

    decisions_path = ("/api/alpha/decisions", decision.DECIDER_MODEL)
    kt_path = ("/api/v1/chat/completions", decision.KT_MODEL)
    pending = None
    try:
        enabled = await cli("translation", "set", "on")
        assert enabled["status"] == "applied" and enabled["terminal"]
        status = await cli("app", "status")
        assert status["translation_enabled"] and status["translation_runtime_ready"]
        accepted = await cli(
            "voice-input", "interpret", "--stdin", stdin="Turn off captions, then report status."
        )
        assert accepted["route"] == "active_kt_gemma" and accepted["plan"] == {"blocks": blocks}
        assert calls == [decisions_path, kt_path]
        pending = asyncio.create_task(
            control.query(
                "voice_input.interpret", {"transcript": "pending-utterance: report my status"}
            )
        )
        await asyncio.wait_for(hold.wait(), 1)
        disabled = await cli("translation", "set", "off")
        assert disabled["status"] == "applied" and disabled["terminal"]
        assert not (await cli("app", "status"))["translation_enabled"]
        release.set()
        stale = await asyncio.wait_for(pending, 1)
        assert (
            stale["status"] == "unavailable"
            and stale["reason"] == "active_backend_changed"
            and stale["plan"] is None
        )
        inactive = await cli(
            "voice-input", "interpret", "--stdin", stdin="Report status", exit_code=4
        )
        assert inactive["status"] == "unavailable" and inactive["plan"] is None
        assert calls == [decisions_path, kt_path, decisions_path, kt_path, decisions_path]
        assert not ordinary_http.requests and not presentation.messages
    finally:
        release.set()
        if pending is not None:
            await pending
        await server.close()
