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
from tests.app.test_index_translation_composed import index_settings, operation, wait_until
from tests.core.test_voice_decisions import choices, native


def _control(tmp_path, monkeypatch, *, rejected, sink=None, before_response=None):
    passphrase = "test-local"
    key = "synthetic-openrouter"
    path = tmp_path / "settings.json"
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", passphrase)
    EncryptedFileSecretStore(tmp_path / "keys.json", passphrase=passphrase).set(
        "openrouter_api_key", key
    )
    s = index_settings(AppSettingsVNext())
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
                openrouter=ProviderVerificationEntry(
                    status="verified",
                    provider="openrouter",
                    secret_key="openrouter_api_key",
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
        assert request.headers["authorization"] == "Bearer " + key
        assert str(request.url) == decision.DECIDER_ENDPOINT
        source = body["state"]
        assert key not in source and "openrouter_broker_base_url" not in source
        assert "revision" not in source and "Evening" in source and "private-transcript" in source
        if rejected:
            return native(choices(scope="mention"))
        return native(
            choices(
                preset="2",
                talk="off" if "turn off my mic" in source else "absent",
                unsupported="yes",
            )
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
    monkeypatch.setattr(
        commands.sys,
        "stdin",
        io.StringIO("Use preset Evening, turn off my mic and close private-transcript"),
    )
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
        receipt["route"] == "openrouter_decider"
        and len(calls) == 1
        and receipt["status"] == ("rejected" if rejected else "accepted")
    )
    if rejected:
        assert receipt["settings"] is None
    else:
        assert receipt["settings"] == {
            "goals": [
                {"intent": "apply_preset", "argument": {"slot": 2, "revision": 5}},
                {"intent": "toggle_talk", "argument": False},
            ],
            "omissions": ["unsupported"],
        }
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
            VoiceCommandOutcome(
                "transcript_ready",
                turn,
                text="Use preset Evening and close private-transcript native",
            )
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
            entry["status"] == "unattempted" for entry in r["goals"]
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
            "voice_input.interpret",
            {"transcript": "Use preset Evening and close private-transcript diagnostic"},
        )

    try:
        native.input_event(VoiceInputEvent("admitted", turn, 2, 0))
        assert (await query())["reason"] == "native_command_busy"
        assert not calls
        native.capture_outcome(
            VoiceCommandOutcome(
                "transcript_ready",
                turn,
                text="Use preset Evening and close private-transcript native",
            )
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
        receipt = await query()
        assert receipt["status"] == "accepted" and len(calls) == 2
        assert receipt["settings"]["omissions"] == ["unsupported"]
        assert outcomes[0].result.settings.omissions == ("unsupported",)
        queried_status = await control.query("voice_input.status", {})
        assert "settings" not in queried_status["last_decision"]
        assert queried_status["last_decision"]["turn"] == turn.turn
        assert "private-transcript" not in str(queried_status)
        execution = await control.wait(queried_status["last_execution"]["operation_id"], 2)
        assert (execution["session"], execution["epoch"], execution["turn"]) == (
            turn.session,
            turn.epoch,
            turn.turn,
        )
        assert execution["status"] == "rejected" and execution["reason"] == "empty_preset"
        assert execution["omissions"] == ["unsupported"]
        assert execution["goals"][0]["status"] == "rejected"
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
        return control.query(
            "voice_input.interpret",
            {"transcript": "Use preset Evening and close private-transcript query"},
        )

    old = asyncio.create_task(query())
    turn = VoiceInputIdentity("voice", 1, 1)
    try:
        await asyncio.wait_for(entered.wait(), 1)
        control.decisions.input_event(VoiceInputEvent("admitted", turn, 2, 0))
        retired = await asyncio.wait_for(old, 0.5)
        assert retired["status"] == "cancelled" and retired["settings"] is None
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


async def test_late_native_result_cannot_replace_a_fresh_local_turn(tmp_path, monkeypatch):
    held, release, settled = asyncio.Event(), asyncio.Event(), asyncio.Event()
    outcomes = []

    async def pause():
        held.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()

    def observe(outcome):
        outcomes.append(outcome)
        if len(outcomes) == 3:
            settled.set()

    control, path, calls = _control(
        tmp_path, monkeypatch, rejected=False, sink=observe, before_response=pause
    )
    before = path.read_bytes()
    owner = control.decisions
    owner._budget = 0.25

    def submit(number, text):
        turn = VoiceInputIdentity("gesture", 1, number)
        owner.input_event(VoiceInputEvent("admitted", turn, number, 0))
        owner.capture_outcome(VoiceCommandOutcome("capture_ready", turn))
        owner.capture_outcome(VoiceCommandOutcome("transcript_ready", turn, text=text))

    try:
        submit(1, "Use preset Evening and close private-transcript")
        await asyncio.wait_for(held.wait(), 1)
        held.clear()
        submit(2, "Choose preset Evening and close private-transcript")
        await asyncio.wait_for(held.wait(), 1)
        async with asyncio.timeout(1):
            while len(outcomes) < 2:
                await asyncio.sleep(0.005)
        busy = await control.interpret_voice("Hide the words floating in front of me")
        assert busy.reason == "transport_cleanup_busy"
        submit(3, "마이크 꺼 줘")
        await asyncio.wait_for(settled.wait(), 1)
    finally:
        release.set()
        control.freeze_ingress()
        await control.drain_operations()
    assert [(o.identity.turn, o.result.status) for o in outcomes] == [
        (1, "cancelled"),
        (2, "unavailable"),
        (3, "accepted"),
    ]
    assert outcomes[1].result.reason == "deadline"
    [trial] = outcomes[1].trials
    assert (trial.route, trial.outcome) == ("openrouter_decider", "route_timeout")
    assert 200 <= trial.duration_ms < 1000
    assert outcomes[2].result.route == "local" and outcomes[2].trials == ()
    assert len(calls) == 2 and path.read_bytes() == before
    assert owner.last["turn"] == 3 and "private-transcript" not in str(owner.last)


async def test_cli_decider_loss_recovery_and_ordinary_translation(composed, monkeypatch, capsys):
    path, ordinary_http, create = composed
    settings = load_vnext_settings(path).settings
    key = "synthetic-openrouter"
    verified = ProviderVerificationEntry(
        status="verified",
        provider="openrouter",
        secret_key="openrouter_api_key",
        secret_fingerprint="sha256:" + hashlib.sha256(key.encode()).hexdigest(),
        verifier_context={"flow": "key_probe"},
    )
    settings = replace(
        settings,
        state=replace(
            settings.state,
            github_star_prompt=replace(
                settings.state.github_star_prompt, translation_success_observed=True
            ),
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
    response = None

    async def handle(request):
        assert request.headers["authorization"] == "Bearer " + key
        assert str(request.url) == decision.DECIDER_ENDPOINT
        data = json.loads(request.content)
        assert "ordinary" not in data["state"]
        calls.append(data)
        return response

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

    async def interpret(text, exit_code=0):
        return await cli("voice-input", "interpret", "--stdin", stdin=text, exit_code=exit_code)

    try:
        enabled = await cli("translation", "set", "on")
        assert enabled["status"] == "applied" and enabled["terminal"]
        generation = control.pipeline.llm_runtime.generation
        await operation(app, "text.submit", {"text": "ordinary before"}, "before")
        await wait_until(lambda: presentation.dashboard.translation == "Synthetic translation")
        before = "<input>\nordinary before\n</input>"
        assert ordinary_http.sent_texts == {before}
        prior = path.read_bytes()
        text = "Can you hide the text floating in my view?"
        good = native(choices(captions="off")).json()
        for response, reason in (
            (httpx.Response(503), "temporary_provider_failure"),
            (httpx.Response(410), "free_route_unavailable"),
            (
                httpx.Response(200, json={**good, "model": "unexpected"}),
                "classifier_model_unverified",
            ),
            (
                httpx.Response(200, json={**good, "provider": "unexpected"}),
                "classifier_provider_unverified",
            ),
            (httpx.Response(200, json={**good, "usage": {}}), "classifier_cost_unverified"),
            (httpx.Response(200, json={**good, "usage": {"cost": 1}}), "classifier_cost_nonzero"),
        ):
            result = await interpret(text, exit_code=4)
            assert result["status"] == "unavailable" and result["reason"] == reason
            assert result["settings"] is None
            assert (await interpret("마이크 꺼 줘"))["route"] == "local"
        response = native({"scope": "apply", "talk": "on"})
        malformed = await interpret(text, exit_code=4)
        assert malformed["status"] == "rejected" and malformed["settings"] is None
        response = httpx.Response(200, json=good)
        recovered = await interpret(text)
        assert recovered["settings"]["goals"] == [{"intent": "toggle_captions", "argument": False}]
        assert len(calls) == 8 and all(text in body["state"] for body in calls)
        assert path.read_bytes() == prior and control.pipeline.llm_runtime.generation == generation
        assert ordinary_http.sent_texts == {before}
        await operation(app, "text.submit", {"text": "ordinary after"}, "after")
        await wait_until(lambda: len(ordinary_http.sent_texts) == 2)
        (after,) = ordinary_http.sent_texts - {before}
        assert "<input>\nordinary after\n</input>" in after
        assert text not in str(ordinary_http.index_requests)
        disabled = await cli("translation", "set", "off")
        assert disabled["status"] == "applied"
        assert (await interpret("프리셋 2로 바꿔줘"))["route"] == "local"
        assert not (await cli("app", "status"))["translation_enabled"]
        assert len(calls) == 8 and not presentation.messages
    finally:
        await server.close()
