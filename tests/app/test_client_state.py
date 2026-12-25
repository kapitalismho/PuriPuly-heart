from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from puripuly_heart.app.message_catalog import known_message
from puripuly_heart.app.ports.chatgpt_account import ChatGptAccountSnapshot, ChatGptConnectResult
from puripuly_heart.app.ports.client_messages import Message
from puripuly_heart.app.ports.provider_verifier import ProviderCredentialVerificationOutcome
from puripuly_heart.app.services.application_control import ApplicationControlOwner
from puripuly_heart.app.services.audio_levels import AudioLevelMeters
from puripuly_heart.app.services.chatgpt_account import ChatGptAccountOwner
from puripuly_heart.app.services.client_state import service as client_service
from puripuly_heart.app.services.managed.managed_usage import ManagedUsageMetadataResult
from puripuly_heart.app.services.provider.provider_credential_verification import (
    ProviderCredentialVerificationInteractionOwner,
)
from puripuly_heart.app.services.translation_enable import ManagedTranslationPreparation
from puripuly_heart.app.wiring.wiring_managed_account import ManagedUsageRuntimeAdapter
from puripuly_heart.app.wiring.wiring_managed_auth_factory import ManagedTranslationRuntimeAdapter
from puripuly_heart.app.wiring.wiring_secrets_factory import create_secret_store
from puripuly_heart.cli import session as client_session
from puripuly_heart.cli.host import HostedApplication
from puripuly_heart.composition.client_presentation import ClientPresentation
from puripuly_heart.composition.headless_application import compose_headless_application
from puripuly_heart.config.settings_vnext.facade import load_vnext_settings, save_vnext_settings
from puripuly_heart.core.asr_worker import ASRWorkerDevice
from puripuly_heart.core.control_instance import acquire
from puripuly_heart.core.openrouter.openrouter_metadata import OpenRouterKeyMetadata
from puripuly_heart.core.telemetry import HttpAppActiveDayTelemetryClient
from puripuly_heart.protocol.schema import validate
from scripts.protocol.client import CoreClient, ProtocolFailure
from tests.app.test_application_control_contract import isolated_settings
from tests.app.test_voice_decision_routes import managed

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows control instance lease")

PRIVATE_LINE = "a line only the talker should see"
SECRET = "sk-synthetic-private-0123456789"


@asynccontextmanager
async def running_core(tmp_path, monkeypatch, *, attended=False, prepare=None):
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    monkeypatch.setattr(
        client_service,
        "enumerate_audio_devices",
        lambda _settings: {
            "host_apis": ["Host"],
            "microphones": [{"name": "Desk microphone", "host_api": "Host"}],
            "loopback_outputs": [],
            "errors": {},
        },
    )

    async def nothing(_service):
        return None

    monkeypatch.setattr(client_service.ClientService, "_after_launch", nothing)
    config = tmp_path / "settings.json"
    isolated_settings(config)
    if prepare is not None:
        prepare(config)
    presentation = ClientPresentation()
    with acquire(config) as lease:
        host = HostedApplication(
            compose_headless_application(config, presentation=presentation),
            lease,
            presentation=presentation,
            attended=attended,
        )
        try:
            await host.start()
            yield host
        finally:
            await host.close()


def answer_verification(monkeypatch, *statuses):
    answers = iter(statuses)

    async def verify(_owner, provider, _key):
        return ProviderCredentialVerificationOutcome(next(answers), provider)

    monkeypatch.setattr(ProviderCredentialVerificationInteractionOwner, "verify", verify)


def endpoint(host):
    return {"port": host.port, "token": host.token, "instance_id": host.instance_id}


def message_identifiers(value):
    if isinstance(value, dict):
        if value.keys() == {"id", "values"}:
            yield value["id"]
        for item in value.values():
            yield from message_identifiers(item)
    elif isinstance(value, list):
        for item in value:
            yield from message_identifiers(item)


@pytest.mark.asyncio
async def test_first_state_fits_the_schema_and_names_only_known_messages(tmp_path, monkeypatch):
    received = []

    def check(message):
        validate("ServerMessage", message)
        received.append(message)

    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(
            endpoint(host), feeds=("conversation", "chat"), check=check
        ) as client:
            assert client.sections.keys() >= {"dashboard", "choices", "presets", "live", "chat"}
            assert client.sections["choices"]["checked"]

    identifiers = set(message_identifiers(received))
    assert identifiers
    assert {identifier for identifier in identifiers if not known_message(identifier)} == set()


def unexplained(sections):
    fields = sections["choices"]["fields"]
    yield from (
        name for name, rule in fields.items() if not rule["applies"] and "reason" not in rule
    )
    yield from (
        f"{name}={option['value']}"
        for name, rule in fields.items()
        for option in rule.get("options", ())
        if not (option["selectable"] and option["available"]) and "reason" not in option
    )


@pytest.mark.asyncio
async def test_everything_unavailable_says_why_whatever_is_selected(tmp_path, monkeypatch):
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:
            assert list(unexplained(client.sections)) == []
            for changes in (
                {"overlay.mode": "steamvr", "photo.selection": "custom"},
                {"translation.selection": "custom_http", "photo.selection": "gemini"},
                {"languages.source": "ko", "languages.secondary_target": "fr"},
            ):
                previewed = await client.command("settings.preview", changes=changes)
                assert previewed["operation"]["status"] == "applied", previewed
                assert list(unexplained(previewed["result"])) == []


@pytest.mark.asyncio
async def test_direct_voice_asks_for_its_own_key_wherever_it_is_offered(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    answer_verification(monkeypatch, "failed", "verified")

    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:

            def needed():
                fields = client.sections["choices"]["fields"]
                return [
                    option.get("needs")
                    for field in ("recognition.self", "recognition.peer", "translation.selection")
                    for option in fields[field]["options"]
                    if option["value"] == "gemini-4-live-translate"
                ]

            await client.wait(lambda state: state["choices"]["checked"])
            assert needed() == [{"kind": "credential", "id": "gemini_api_key"}] * 3
            await client.command("credentials.set", credential="gemini_api_key", value=SECRET)
            assert needed() == [{"kind": "credential", "id": "gemini_api_key"}] * 3
            await client.command("credentials.verify", credential="gemini_api_key")
            assert needed() == [None] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "error"])
async def test_key_that_cannot_be_checked_never_replaces_the_working_one(
    tmp_path, monkeypatch, status
):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    answer_verification(monkeypatch, "verified", status, "verified")

    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:

            async def put(value):
                reply = await client.command(
                    "credentials.set", credential="deepgram_api_key", value=value
                )
                return reply["operation"]["status"]

            async def kept():
                revealed = await client.command("credentials.reveal", credential="deepgram_api_key")
                entries = client.sections["credentials"]["entries"]
                entry = next(item for item in entries if item["id"] == "deepgram_api_key")
                return revealed["result"]["value"], entry["verification"]

            assert await put("working-key") == "applied"
            assert await put("mistyped-key") == "failed"
            assert await kept() == ("working-key", "verified")
            assert await put("newer-key") == "applied"
            assert await kept() == ("newer-key", "verified")


@pytest.mark.asyncio
async def test_removing_a_key_while_its_replacement_is_checked_leaves_none(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    entered, release = asyncio.Event(), asyncio.Event()

    async def verify(_owner, provider, key):
        if key == "newer-key":
            entered.set()
            await release.wait()
        return ProviderCredentialVerificationOutcome("verified", provider)

    monkeypatch.setattr(ProviderCredentialVerificationInteractionOwner, "verify", verify)
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client, CoreClient(endpoint(host)) as other:
            key = {"credential": "deepgram_api_key"}
            await client.command("credentials.set", **key, value="working-key")
            replacing = asyncio.create_task(
                client.command("credentials.set", **key, value="newer-key")
            )
            await entered.wait()
            await other.command("credentials.clear", **key)
            release.set()
            assert (await replacing)["operation"]["status"] == "cancelled"
            revealed = await other.command("credentials.reveal", **key)
            assert revealed["result"] is None


@pytest.mark.asyncio
async def test_model_starts_on_the_connection_the_user_has_a_key_for(tmp_path, monkeypatch):
    for name in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    answer_verification(monkeypatch, "verified")

    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:

            def choice(value):
                options = client.sections["choices"]["fields"]["translation.selection"]["options"]
                return next(option for option in options if option["value"] == value)

            await client.change(**{"translation.selection": "deepseek_v4_flash_41"})
            values = client.sections["settings"]["values"]
            assert values["translation.connection"] == "managed"
            await client.change(**{"translation.selection": "index_translate_35b"})
            needs = {"kind": "account", "id": "chatgpt"}
            await client.wait(lambda _state: choice("gpt_6_luna").get("needs") == needs)

            await client.command("credentials.set", credential="openrouter_api_key", value=SECRET)
            await client.command("credentials.verify", credential="openrouter_api_key")
            for model in ("deepseek_v4_flash_41", "gpt_6_luna", "gemma4_26b_31b"):
                assert choice(model)["available"]
                await client.change(**{"translation.selection": model})
                values = client.sections["settings"]["values"]
                assert values["translation.connection"] == "openrouter"


@pytest.mark.asyncio
async def test_recognizer_that_lacks_the_language_still_asks_for_its_key(tmp_path, monkeypatch):
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:
            await client.change(**{"languages.source": "th"})

            def choice():
                options = client.sections["choices"]["fields"]["recognition.self"]["options"]
                return next(option for option in options if option["value"] == "deepgram")

            await client.wait(
                lambda _state: choice()["reason"]["id"] == "availability.language_unsupported"
            )
            assert choice()["needs"] == {"kind": "credential", "id": "deepgram_api_key"}


@pytest.mark.asyncio
async def test_talk_asks_again_for_a_rejected_key_but_not_for_one_never_checked(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    answer_verification(monkeypatch, "failed")
    needed = {"kind": "credential", "id": "deepgram_api_key"}

    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:
            await client.change(**{"recognition.self": "deepgram"})
            await client.command("credentials.set", credential="deepgram_api_key", value=SECRET)
            refused = await client.command("capture.set", channel="self", enabled=True)
            assert refused["operation"]["status"] == "action_required"
            assert refused["operation"]["needs"] == needed
            assert client.sections["dashboard"]["talk"]["needs"] == needed

            host.clients.set_verification("deepgram_api_key", None)
            await client.command("photo.refresh")
            assert client.sections["dashboard"]["talk"]["needs"] is None
            choices = client.sections["choices"]["fields"]["recognition.self"]["options"]
            choice = next(option for option in choices if option["value"] == "deepgram")
            assert choice["needs"] == needed


def with_translation(**values):
    def prepare(config):
        settings = load_vnext_settings(config).settings
        translation = replace(settings.intent.translation, **values)
        settings = replace(settings, intent=replace(settings.intent, translation=translation))
        assert save_vnext_settings(config, settings).ok

    return prepare


def signed_in_to_the_managed_connection(config):
    with_translation(
        model="gemma4_26b_31b", connection="managed", openrouter_selected_source="managed"
    )(config)
    connection, secrets = managed("discord")
    settings = load_vnext_settings(config).settings
    settings = replace(settings, state=replace(settings.state, managed_connection=connection))
    assert save_vnext_settings(config, settings).ok
    store = create_secret_store(settings.intent.secrets, config_path=config)
    for key, value in secrets.items():
        store.set(key, value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("selection", "reason", "needs"),
    [
        (
            {"model": "gpt_6_luna", "connection": "official_byok"},
            "availability.credential_missing",
            {"kind": "credential", "id": "openai_api_key"},
        ),
        (
            {
                "model": "custom_http",
                "connection": "custom_http",
                "http_extension_id": "removed",
            },
            "availability.extension_missing",
            {"kind": "extension", "id": "removed"},
        ),
    ],
)
async def test_translation_that_cannot_start_names_what_the_selected_model_lacks(
    tmp_path, monkeypatch, selection, reason, needs
):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    async with running_core(tmp_path, monkeypatch, prepare=with_translation(**selection)) as host:
        async with CoreClient(endpoint(host)) as client:
            refused = (await client.command("translation.set", enabled=True))["operation"]
            assert refused["status"] == "action_required"
            assert refused["message"]["id"] == reason
            assert refused["needs"] == needs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("connection", "account"), [("managed", "discord"), ("managed_china", "qq")]
)
async def test_translation_asks_to_sign_in_while_the_managed_connection_has_no_account(
    tmp_path, monkeypatch, connection, account
):
    prepare = with_translation(
        model="deepseek_v4_flash_41", connection=connection, openrouter_selected_source="managed"
    )
    async with running_core(tmp_path, monkeypatch, prepare=prepare) as host:
        async with CoreClient(endpoint(host)) as client:
            refused = (await client.command("translation.set", enabled=True))["operation"]
            assert refused["status"] == "action_required"
            assert refused["needs"] == {"kind": "account", "id": account}
            control = host.clients.control
            accepted = await control.submit("translation.set", {"enabled": True}, request_id="cli")
            receipt = await control.wait(accepted["operation_id"])
            assert (receipt["status"], receipt["action"]) == ("action_required", account)


@pytest.mark.asyncio
@pytest.mark.parametrize("exhausted", [True, False])
async def test_failed_managed_start_never_asks_a_signed_in_user_to_sign_in(
    tmp_path, monkeypatch, exhausted
):
    async def usage(_adapter):
        return ManagedUsageMetadataResult(
            key_available=True,
            metadata=OpenRouterKeyMetadata(
                limit_usd=1, remaining_usd=0 if exhausted else 1, usage_usd=1 if exhausted else 0
            ),
        )

    async def refused(_adapter, allow_authorization=True):
        return ManagedTranslationPreparation(ready=False, message_key="discord_auth.error.retry")

    monkeypatch.setattr(ManagedUsageRuntimeAdapter, "fetch_metadata", usage)
    monkeypatch.setattr(ManagedTranslationRuntimeAdapter, "prepare", refused)
    prepare = signed_in_to_the_managed_connection
    async with running_core(tmp_path, monkeypatch, prepare=prepare) as host:
        async with CoreClient(endpoint(host)) as client:
            result = (await client.command("translation.set", enabled=True))["operation"]
            assert result["needs"] is None
            assert client.sections["dashboard"]["translation"]["on"] is False
            assert client.sections["launch"]["founder_letter"] is exhausted
            assert result["code"] == (
                "managed_trial_exhausted" if exhausted else "discord_auth.error.retry"
            )
            told = [alert["message"]["id"] for alert in client.sections["alerts"]]
            assert told == ([] if exhausted else ["discord_auth.error.retry"])


@pytest.mark.asyncio
async def test_saved_key_is_revealed_only_to_the_client_that_asks(tmp_path, monkeypatch, caplog):
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as asking, CoreClient(endpoint(host)) as other:
            await other.command("credentials.set", credential="photo_api_key", value=SECRET)
            revealed = await asking.command("credentials.reveal", credential="photo_api_key")
            assert revealed["result"] == {"value": SECRET}
            await other.wait(
                lambda _state: any(
                    item["command"] == "credentials.reveal" and item["status"] == "applied"
                    for item in other.items("operations")
                )
            )
            assert SECRET not in json.dumps(other.messages)
            missing = await asking.command("credentials.reveal", credential="soniox_api_key")
            unknown = await asking.command("credentials.reveal", credential="chatgpt_refresh_token")
            assert missing["result"] is None and unknown["result"] is None
    assert SECRET not in caplog.text


@pytest.mark.asyncio
async def test_saved_gpu_is_missing_only_once_the_search_for_gpus_ended(tmp_path, monkeypatch):
    def seen(phase, *devices):
        return SimpleNamespace(gpu=SimpleNamespace(phase=phase, devices=devices))

    async with running_core(tmp_path, monkeypatch) as host:
        gpu = host.control.gpu()

        def saved():
            host.clients.flush()
            rule = host.clients.store.section("choices")["fields"]["stt.gpu_device_id"]
            return next(option for option in rule["options"] if option["value"] == "gpu:saved")

        async with CoreClient(endpoint(host)) as client:
            changed = await client.change(**{"stt.gpu_device_id": "gpu:saved"})
            assert changed["operation"]["status"] == "applied"
            for unfinished in ("idle", "discovering", "discovery_pending", "failed"):
                gpu.observe_runtime(seen(unfinished))
                assert saved()["available"], unfinished
            other = ASRWorkerDevice("gpu:other", 0, "Vulkan0", "Other GPU", "gpu", 1, 1)
            for finished in (seen("unsupported"), seen("idle", other)):
                gpu.observe_runtime(finished)
                assert not saved()["available"] and saved()["reason"]


@pytest.mark.asyncio
async def test_osc_connection_can_be_changed(tmp_path, monkeypatch):
    connection = {"mode": "manual", "send_port": 9123, "receive_port": 9124}
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:
            changed = await client.change(**{"osc.connection": connection})
            assert changed["operation"]["status"] in ("applied", "degraded")
            assert client.sections["settings"]["values"]["osc.connection"] == connection
            unlisted = await client.change(**{"osc.connection": {**connection, "mode": "radio"}})
            assert unlisted["error"]["code"] == "invalid_arguments"


@pytest.mark.asyncio
async def test_conversation_and_secrets_reach_no_client_that_did_not_ask(
    tmp_path, monkeypatch, caplog
):
    async with running_core(tmp_path, monkeypatch) as host:
        async with (
            CoreClient(endpoint(host), feeds=("conversation",)) as talker,
            CoreClient(endpoint(host)) as other,
        ):
            stored = await talker.command(
                "credentials.set", credential="photo_api_key", value=SECRET
            )
            assert stored["operation"]["status"] == "applied"
            sent = await talker.command("text.submit", text=PRIVATE_LINE)
            assert sent["operation"]["status"] == "applied"
            await talker.wait(lambda _state: talker.items("conversation"))
            await other.wait(
                lambda _state: any(
                    item["command"] == "text.submit" and item["status"] == "applied"
                    for item in other.items("operations")
                )
            )

            assert PRIVATE_LINE in json.dumps(talker.messages)
            assert PRIVATE_LINE not in json.dumps(other.messages)
            assert "conversation" not in other.state["collections"]
            assert SECRET not in json.dumps(talker.messages + other.messages)
    assert SECRET not in caplog.text
    assert PRIVATE_LINE not in caplog.text


@pytest.mark.asyncio
async def test_saved_and_removed_keys_are_shown_by_the_time_their_result_arrives(
    tmp_path, monkeypatch
):
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:

            def present() -> bool:
                entries = client.sections["credentials"]["entries"]
                return next(item["present"] for item in entries if item["id"] == "photo_api_key")

            await client.command("credentials.set", credential="photo_api_key", value=SECRET)
            assert present()
            await client.command("credentials.clear", credential="photo_api_key")
            assert not present()


@pytest.mark.asyncio
async def test_signing_in_to_chatgpt_can_also_choose_it_for_translation(tmp_path, monkeypatch):
    async def connected(_account, **_arguments):
        return ChatGptConnectResult(succeeded=True)

    monkeypatch.setattr(ChatGptAccountOwner, "connect", connected)
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:
            await asyncio.wait_for(
                client.command("accounts.sign_in", provider="chatgpt", select_translation=True), 10
            )
            values = client.sections["settings"]["values"]
    assert values["translation.connection"] == "chatgpt"


@pytest.mark.asyncio
async def test_connected_chatgpt_account_is_chosen_without_signing_in_again(tmp_path, monkeypatch):
    async def unexpected(_account, **_arguments):
        raise AssertionError("signed in again")

    monkeypatch.setattr(ChatGptAccountOwner, "connect", unexpected)
    monkeypatch.setattr(
        ChatGptAccountOwner, "snapshot", lambda _owner: ChatGptAccountSnapshot(signed_in=True)
    )
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:
            chosen = await asyncio.wait_for(
                client.command("accounts.sign_in", provider="chatgpt", select_translation=True), 10
            )
            values = client.sections["settings"]["values"]
    assert chosen["operation"]["status"] in ("applied", "degraded")
    assert values["translation.connection"] == "chatgpt"


@pytest.mark.asyncio
async def test_language_the_chosen_recognizer_cannot_hear_is_applied_with_a_word_about_it(
    tmp_path, monkeypatch
):
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:
            await client.change(**{"languages.source": "en", "recognition.self": "deepgram"})
            unsuited = await client.change(**{"languages.source": "th"})
            suited = await client.change(**{"languages.source": "ko"})
            assert unsuited["operation"]["status"] in ("applied", "degraded")
            assert unsuited["operation"]["message"]["id"] == "warning.deepgram_suggest_qwen"
            assert suited["operation"]["message"] is None


@pytest.mark.asyncio
async def test_swapping_a_preset_with_an_automatic_peer_source_returns_after_two_swaps(
    tmp_path, monkeypatch
):
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:

            async def saved(**arguments):
                slot = client.sections["presets"]["slots"][1]
                base = {"base": 2} if slot["values"] else {}
                reply = await client.command(
                    "presets.save", slot=2, slot_revision=slot["revision"], **base, **arguments
                )
                assert reply["operation"]["status"] in ("applied", "degraded")
                values = client.sections["presets"]["slots"][1]["values"]
                return values["languages.peer_source"], values["languages.peer_target"]

            languages = {
                "languages.source": "ko",
                "languages.target": "en",
                "languages.peer_source": "fr",
                "languages.peer_target": "ko",
                "recognition.peer": "soniox",
            }
            await saved(changes=languages)
            assert await saved(changes={"languages.peer_source": "auto"}) == ("auto", "ko")
            assert await saved(changes={}, swap="peer") == ("auto", "fr")
            assert await saved(changes={}, swap="peer") == ("auto", "ko")


@pytest.mark.asyncio
async def test_slow_usage_report_does_not_hold_back_commands(tmp_path, monkeypatch):
    after_launch = client_service.ClientService._after_launch
    sending, answered = asyncio.Event(), asyncio.Event()

    async def slow(_client, _identifier, _day, *, base_url):
        sending.set()
        await answered.wait()
        return True

    async def nothing(_service):
        return None

    monkeypatch.setattr(HttpAppActiveDayTelemetryClient, "record_app_active_day", slow)
    monkeypatch.setattr(client_service.ClientService, "_announce", nothing)
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:
            await client.change(**{"telemetry.enabled": True})
            await after_launch(host.clients)
            await asyncio.wait_for(sending.wait(), 5)
            await asyncio.wait_for(client.command("translation.set", enabled=False), 5)
            answered.set()
            async with asyncio.timeout(5):
                settings = host.clients.control.settings
                while settings.require_committed().state.telemetry.last_sent_date_utc is None:
                    await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_unsaved_caption_placement_lasts_until_the_last_client_placing_leaves(
    tmp_path, monkeypatch
):
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as watching:
            placing, leaving = CoreClient(endpoint(host)), CoreClient(endpoint(host))
            await placing.connect()
            await leaving.connect()
            await placing.command("overlay.calibrate", action="begin")
            await placing.command("overlay.calibrate", action="change", field="offset_x", value=0.2)
            await leaving.command("overlay.calibrate", action="begin")
            await leaving.close()
            await placing.command("overlay.calibrate", action="change", field="distance", value=1.5)
            await watching.wait(
                lambda state: (
                    (placed := state["captions"]["calibration"]) is not None
                    and (placed["offset_x"], placed["distance"]) == (0.2, 1.5)
                )
            )

            await placing.close()
            await watching.wait(lambda state: state["captions"]["calibration"] is None)


@pytest.mark.asyncio
async def test_placement_command_outliving_its_client_leaves_no_placement_behind(
    tmp_path, monkeypatch
):
    submit = ApplicationControlOwner.submit
    leaving: list[CoreClient] = []

    async def submit_after_leaving(owner, name, *args, **options):
        if name == "overlay.calibrate" and leaving:
            await leaving.pop().close()
            async with asyncio.timeout(5):
                while len(host.clients._clients) > 1:
                    await asyncio.sleep(0.01)
        return await submit(owner, name, *args, **options)

    monkeypatch.setattr(ApplicationControlOwner, "submit", submit_after_leaving)
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as watching:
            client = CoreClient(endpoint(host))
            await client.connect()
            leaving.append(client)
            with pytest.raises(ProtocolFailure):
                await client.command("overlay.calibrate", action="begin")

            placing = CoreClient(endpoint(host))
            await placing.connect()
            await placing.command("overlay.calibrate", action="begin")
            await watching.wait(lambda state: state["captions"]["calibration"] is not None)
            await placing.close()
            await watching.wait(lambda state: state["captions"]["calibration"] is None)


@pytest.mark.asyncio
async def test_quick_changes_from_one_client_are_all_kept(tmp_path, monkeypatch):
    changes = {"languages.target": "ja", "languages.source": "en", "overlay.background_alpha": 0.5}
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:
            replies = await asyncio.gather(
                *(
                    client.command(
                        "settings.apply", revision=client.revision, changes={field: value}
                    )
                    for field, value in changes.items()
                )
            )
            assert [reply["operation"]["status"] for reply in replies] == ["applied"] * 3
            values = client.sections["settings"]["values"]
            assert {field: values[field] for field in changes} == changes


@pytest.mark.asyncio
async def test_command_result_does_not_wait_for_the_next_state_update(tmp_path, monkeypatch):
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as client:
            monkeypatch.setattr(client_session, "STATE_INTERVAL", 5)
            for language in ("ja", "de"):
                changed = await asyncio.wait_for(
                    client.change(**{"languages.target": language}), timeout=2
                )
                assert changed["operation"]["status"] == "applied"
                assert client.sections["settings"]["values"]["languages.target"] == language


@pytest.mark.asyncio
async def test_change_based_on_an_outdated_revision_is_refused(tmp_path, monkeypatch):
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as first, CoreClient(endpoint(host)) as second:
            seen = second.revision
            changed = await first.change(**{"languages.target": "ja"})
            assert changed["operation"]["status"] == "applied"

            stale = await second.command(
                "settings.apply", revision=seen, changes={"languages.target": "de"}
            )
            assert stale["operation"]["code"] == "revision_conflict"
            await second.wait(lambda state: state["settings"]["revision"] > seen)
            assert second.sections["settings"] == first.sections["settings"]
            assert second.sections["settings"]["values"]["languages.target"] == "ja"

            again = await second.change(**{"languages.target": "de"})
            assert again["operation"]["status"] == "applied"


@pytest.mark.asyncio
async def test_client_that_missed_an_update_or_its_connection_returns_to_current_state(
    tmp_path, monkeypatch
):
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as steady:
            client = CoreClient(endpoint(host))
            await client.connect()
            client.version -= 1
            complete = client.full_states
            await steady.change(**{"languages.target": "ja"})
            await client.wait(lambda _state: client.full_states > complete)
            async with asyncio.timeout(10):
                while client.version != steady.version:
                    await asyncio.sleep(0.02)
            assert client.sections == steady.sections

            command, waiting = await client.start("text.submit", text="once")
            await client.drop()
            waiting.exception()
            await steady.change(**{"languages.target": "fr"})
            await client.connect()
            _, repeated = await client.start("text.submit", identifier=command, text="once")
            result = await asyncio.wait_for(repeated, 10)
            assert result["operation"]["status"] == "applied"
            assert [
                item["id"]
                for item in client.items("operations")
                if item["command"] == "text.submit"
            ] == [command]
            assert client.sections["settings"] == steady.sections["settings"]
            await client.close()


@pytest.mark.asyncio
async def test_client_that_stops_reading_does_not_hold_back_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(client_session, "WRITE_TIMEOUT", 0.2)
    async with running_core(tmp_path, monkeypatch) as host:
        async with CoreClient(endpoint(host)) as steady:
            stuck = CoreClient(endpoint(host))
            await stuck.connect()
            stuck._reading.cancel()
            await asyncio.gather(stuck._reading, return_exceptions=True)
            stuck._writer.transport.pause_reading()
            sessions = host.clients._clients
            for index in range(200):
                host.clients.store.set("alerts", [{"id": str(index), "padding": "x" * 200_000}])
                await asyncio.sleep(0.03)
                if len(sessions) == 1:
                    break
            assert len(sessions) == 1
            host.clients.store.set("alerts", [])
            changed = await steady.change(**{"languages.target": "ja"})
            assert changed["operation"]["status"] == "applied"
            stuck._writer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"protocol": 1_000}, "incompatible_protocol"),
        ({"token": "x" * 64}, "unauthorized"),
        ({"instance_id": "another"}, "stale_instance"),
    ],
)
async def test_client_that_cannot_be_served_is_told_why(tmp_path, monkeypatch, change, code):
    async with running_core(tmp_path, monkeypatch) as host:
        protocol = change.get("protocol")
        client = CoreClient({**endpoint(host), **change}, protocol=protocol)
        with pytest.raises(ProtocolFailure) as refused:
            await client.connect()
        assert refused.value.message["code"] == code
        assert "sections" not in refused.value.message
        client._writer.close()


@pytest.mark.asyncio
async def test_lost_window_stops_listening_then_the_core(tmp_path, monkeypatch):
    monkeypatch.setattr(client_service, "UNATTENDED_GRACE", 0.3)
    monkeypatch.setattr(client_service, "UNATTENDED_SHUTDOWN", 0.3)
    async with running_core(tmp_path, monkeypatch, attended=True) as host:
        control = host.control
        listening = {"desired_active": True, "effective_active": True}
        stopped = []
        submit = ApplicationControlOwner.submit
        channels = ApplicationControlOwner.capture_channels

        async def observe(owner, name, arguments, **options):
            if name == "capture.set":
                stopped.append((arguments["channel"], arguments["enabled"]))
                listening.clear()
            return await submit(owner, name, arguments, **options)

        def always_listening(owner, **options):
            return {
                channel: {**state, **listening}
                for channel, state in channels(owner, **options).items()
            }

        watched = []
        monkeypatch.setattr(ApplicationControlOwner, "submit", observe)
        monkeypatch.setattr(ApplicationControlOwner, "capture_channels", always_listening)
        monkeypatch.setattr(AudioLevelMeters, "watch", lambda _meters, sinks: watched.append(sinks))

        window = CoreClient(endpoint(host), attend=True, feeds=("levels.self",))
        await window.connect()
        assert watched[-1].keys() == {"self"}
        window._writer.transport.abort()
        await window.drop()
        await window.connect()
        await asyncio.sleep(0.5)
        assert stopped == []

        window._writer.transport.abort()
        await asyncio.wait_for(control.wait_for_stop_request(), 10)
        assert stopped == [("self", False), ("peer", False)]
        assert watched[-1] == {}
        await window.drop()


@pytest.mark.asyncio
async def test_result_of_an_earlier_voice_command_does_not_replace_a_newer_one(
    tmp_path, monkeypatch
):
    async with running_core(tmp_path, monkeypatch) as host:
        service = host.clients
        monkeypatch.setattr(
            host.control.voice_input,
            "status",
            lambda: {"enabled": True, "available": True, "capture_available": True, "ready": True},
        )
        service._observed(
            {
                "topic": "voice_input",
                "kind": "decision",
                "status": "rejected",
                "reason": "no_command",
                "session": "s",
                "epoch": 1,
                "turn": 2,
            }
        )
        service.flush()
        newest = service.store.section("voice_control")["result"]
        assert newest["lines"][0]["text"] == Message("voice.feedback.not_understood", {}).to_json()

        service._observed(
            {
                "topic": "voice_input",
                "kind": "failed",
                "reason": "capture_failed",
                "session": "s",
                "epoch": 1,
                "turn": 1,
            }
        )
        service.flush()
        assert service.store.section("voice_control")["result"] == newest
