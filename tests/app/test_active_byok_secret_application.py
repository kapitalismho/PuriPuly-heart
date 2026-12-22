from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import socket
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import numpy as np
import pytest

from puripuly_heart.app.services.api_key_verification import (
    ApiKeyVerificationController,
)
from puripuly_heart.app.services.provider.provider_runtime_apply import ProviderRuntimeApplyPlan
from puripuly_heart.app.services.settings.settings_application import (
    settings_view_surface_snapshots,
)
from puripuly_heart.app.wiring import (
    wiring_capture_runtime,
    wiring_direct_voice,
    wiring_provider_runtime,
)
from puripuly_heart.app.wiring.wiring_secrets_factory import create_secret_store
from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_self_capture_session_config_from_vnext,
)
from puripuly_heart.cli import commands
from puripuly_heart.cli import main as cli
from puripuly_heart.cli.transport import ControlServer
from puripuly_heart.composition import application_runtime
from puripuly_heart.composition.headless_application import compose_headless_application
from puripuly_heart.config.settings_vnext.facade import load_vnext_settings
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, SecretsIntent
from puripuly_heart.config.settings_vnext.serialization import to_dict
from puripuly_heart.config.translation_values import (
    ASR_LLM_VOICE_ROUTE,
    GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
)
from puripuly_heart.core import network_clients
from puripuly_heart.core.audio.format import AudioFrameF32
from puripuly_heart.core.llm.fallback_racing import FallbackRacingLLMProvider
from puripuly_heart.core.llm.provider import SemaphoreLLMProvider
from puripuly_heart.core.messages import ErrorDiagnostics, TransactionResult
from puripuly_heart.core.openrouter.openrouter_pkce import (
    OpenRouterPKCEClient,
    OpenRouterPKCEExchangeResult,
)
from puripuly_heart.core.runtime_logging import RuntimeLoggingSinks
from puripuly_heart.core.translation_backend import LlmTranslationBackend, TranslationBackendRequest
from puripuly_heart.core.vad.gating import VadGating
from puripuly_heart.providers.llm.deepseek import DeepSeekLLMProvider
from puripuly_heart.providers.llm.openai import OpenAILLMProvider
from puripuly_heart.providers.llm.openrouter import OpenRouterLLMProvider
from puripuly_heart.ui.views.settings import SettingsView


@dataclass(frozen=True)
class Route:
    model: str
    connection: str
    provider: str
    secret_key: str
    concrete_type: type
    host: str


ROUTES = (
    Route(
        "deepseek_v4_flash_41",
        "official_byok",
        "deepseek",
        "deepseek_api_key",
        DeepSeekLLMProvider,
        "api.deepseek.com",
    ),
    Route(
        "gpt_6_luna",
        "official_byok",
        "openai",
        "openai_api_key",
        OpenAILLMProvider,
        "api.openai.com",
    ),
    Route(
        "gemma4_26b_31b",
        "openrouter",
        "openrouter",
        "openrouter_api_key",
        OpenRouterLLMProvider,
        "openrouter.ai",
    ),
)
ROUTE_IDS = tuple(route.provider for route in ROUTES)
KOREA_ROUTE = replace(ROUTES[-1], connection="openrouter_korea")
INSTANCE_ID = "active-byok-regression"
OLD_CREDENTIAL = "synthetic-active-byok-before"
NEW_CREDENTIAL = "synthetic-active-byok-after"
REJECTED_CREDENTIAL = "synthetic-active-byok-rejected"
STT_CREDENTIAL = "synthetic-inactive-soniox"
KOREA_TEXT = "translated via Korea primary"


def _fingerprint(value: str | None) -> str | None:
    return hashlib.sha256(value.encode()).hexdigest() if value is not None else None


def _assert_credential(actual: str | None, expected: str | None) -> None:
    if _fingerprint(actual) != _fingerprint(expected):
        pytest.fail("credential fingerprint mismatch")


def _assert_saved_credential(app, key, expected) -> None:
    store = create_secret_store(
        app.compatibility_settings().intent.secrets,
        config_path=app.control().settings.path,
    )
    _assert_credential(store.get(key), expected)


def _assert_backend_identity(runtime, expected, *, changed=False) -> None:
    same = runtime.provider is expected
    if same == changed:
        pytest.fail("live translation backend identity did not match the expected handoff")


def _assert_private(value: object) -> None:
    rendered = repr(value)
    if any(
        secret in rendered
        for secret in (OLD_CREDENTIAL, NEW_CREDENTIAL, REJECTED_CREDENTIAL, STT_CREDENTIAL)
    ):
        pytest.fail("consumer-visible result exposed a synthetic credential")


def _runtime(app):
    runtime = app.control().pipeline.llm_runtime
    assert runtime is not None
    return runtime


def _concrete(app, route):
    backend = _runtime(app).provider
    if not isinstance(backend, LlmTranslationBackend):
        pytest.fail("live translation backend is unavailable")
    provider = backend.provider
    if not isinstance(provider, SemaphoreLLMProvider):
        pytest.fail("live translation provider is missing its concurrency wrapper")
    provider = provider.inner
    if isinstance(provider, FallbackRacingLLMProvider):
        provider = provider.primary
    if not isinstance(provider, route.concrete_type):
        pytest.fail("live translation backend has the wrong concrete provider")
    return provider


def _presentation(app):
    return app._startup._presentation.presentation


def _verification(app, route):
    return getattr(app.compatibility_settings().state.provider_verification, route.provider)


async def _assert_disabled(app) -> None:
    status = await app.control().query("app.status", {})
    assert status["translation_enabled"] is False
    assert status["channels"]["self"]["desired_active"] is False
    assert status["channels"]["peer"]["desired_active"] is False
    assert status["channels"]["self"]["effective_active"] is False
    assert status["channels"]["peer"]["effective_active"] is False


async def _submit(app, command, arguments):
    control = app.control()
    receipt = await control.submit(command, arguments, request_id=str(uuid4()))
    result = await control.wait(receipt["operation_id"], timeout=5)
    _assert_private(result)
    return result


async def _verify_explicitly(app, route, credential):
    outcome = await app.verify_api_key(route.provider, credential)
    assert outcome.status == "verified"
    app.persist_api_key_verification(route.provider, credential, True)
    assert _verification(app, route).status == "verified"
    assert await app.apply_providers(force_rebuild_llm=True, persist_settings=False) is True
    assert _presentation(app).projections["translation_needs_key"] is False


def _is_korea_request(body: object) -> bool:
    return (
        isinstance(body, dict)
        and body.get("model") == "google/gemma-4-31b-it"
        and "models" not in body
        and body.get("provider") == {"only": ["kt"], "allow_fallbacks": False}
    )


async def _assert_live_request(app, route, credential, requests):
    concrete = _concrete(app, route)
    start = len(requests)
    translated = await _runtime(app).provider.translate(
        TranslationBackendRequest(
            utterance_id=uuid4(),
            text="local translation input",
            system_prompt="Translate the supplied text.",
            source_language="en",
            target_language="ko",
        )
    )
    assert translated.text == (KOREA_TEXT if route == KOREA_ROUTE else "translated locally")
    sent = requests[start:]
    assert sent
    assert all(host == route.host for host, _method, _path, _credential, _body in sent)
    expected_fingerprint = _fingerprint(credential)
    if any(
        fingerprint != expected_fingerprint for _host, _method, _path, fingerprint, _body in sent
    ):
        pytest.fail("translation request used the wrong credential")
    _assert_credential(concrete.api_key, credential)
    if route == KOREA_ROUTE:
        primary = next(
            body
            for _, method, path, _, body in sent
            if method == "POST" and path.endswith("/chat/completions")
        )
        assert _is_korea_request(primary)


def _assert_openrouter_verification_request(requests, credential):
    assert ("openrouter.ai", "GET", "/api/v1/key", _fingerprint(credential), None) in requests


async def _cli_openrouter_login(path, app, control_addresses, monkeypatch, capsys):
    token = uuid4().hex
    server = ControlServer(app.control(), instance_id=INSTANCE_ID, token=token)
    port = await server.start()
    address = ("127.0.0.1", port)
    control_addresses.add(address)
    try:
        with monkeypatch.context() as discovery:
            record = SimpleNamespace(instance_id=INSTANCE_ID, port=port, token=token)
            discovery.setattr(commands, "_instance", lambda _path: record)
            args = cli.build_parser().parse_args(
                ["--config", str(path), "--timeout", "5", "auth", "login", "openrouter"]
            )
            capsys.readouterr()
            code = await commands._run(args)
            output = capsys.readouterr()
        _assert_private(output)
        result = json.loads(output.out)
        assert result["instance_id"] == INSTANCE_ID
        assert result["terminal"] is True
        return code, result
    finally:
        control_addresses.remove(address)
        await server.close()


@pytest.fixture
def pkce_exchange(monkeypatch):
    def install(credential):
        async def exchange(_self):
            return OpenRouterPKCEExchangeResult(api_key=credential, user_id=None)

        monkeypatch.setattr(OpenRouterPKCEClient, "run_desktop_flow", exchange)

    return install


@pytest.fixture
async def composed(tmp_path, monkeypatch):
    root = logging.getLogger()
    level = root.level
    monkeypatch.setattr(root, "handlers", list(root.handlers))
    monkeypatch.setattr(root, "filters", list(root.filters))
    for handler in root.handlers:
        monkeypatch.setattr(handler, "filters", list(handler.filters))
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    for name in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        application_runtime, "default_http_extensions_dir", lambda: tmp_path / "extensions"
    )
    requests = []

    def local_response(request):
        host = request.url.host
        credential = request.headers.get("authorization", "").removeprefix("Bearer ")
        body = json.loads(request.content) if host == "openrouter.ai" and request.content else None
        requests.append((host, request.method, request.url.path, _fingerprint(credential), body))
        if host in {"api.deepseek.com", "api.openai.com", "openrouter.ai"}:
            if request.method == "POST" and request.url.path.endswith("/chat/completions"):
                text = KOREA_TEXT if _is_korea_request(body) else "translated locally"
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {"content": text},
                                "finish_reason": "stop",
                            }
                        ]
                    },
                )
            if (
                host == "openrouter.ai"
                and request.method == "GET"
                and request.url.path.endswith("/key")
            ):
                if credential == REJECTED_CREDENTIAL:
                    return httpx.Response(401)
                return httpx.Response(
                    200, json={"data": {"limit": 10, "usage": 0, "is_free_tier": False}}
                )
        pytest.fail("unexpected external request in isolated BYOK regression")

    def async_client(**kwargs):
        kwargs.pop("tls", None)
        kwargs.pop("policy", None)
        kwargs["trust_env"] = False
        return httpx.AsyncClient(transport=httpx.MockTransport(local_response), **kwargs)

    def sync_client(**kwargs):
        kwargs.pop("tls", None)
        kwargs.pop("policy", None)
        kwargs["trust_env"] = False
        return httpx.Client(transport=httpx.MockTransport(local_response), **kwargs)

    def forbidden_network(*_args, **_kwargs):
        pytest.fail("isolated BYOK regression attempted a real network connection")

    def only_control(connect, control_addresses):
        def guarded(sock, address):
            if address not in control_addresses:
                forbidden_network()
            return connect(sock, address)

        return guarded

    monkeypatch.setattr(network_clients, "external_async_client", async_client)
    monkeypatch.setattr(network_clients, "external_client", sync_client)
    monkeypatch.setattr(network_clients, "external_websocket_connect", forbidden_network)
    connect, connect_ex = socket.socket.connect, socket.socket.connect_ex

    @asynccontextmanager
    async def open_application(
        route, *, initial=None, connection=None, translation=None, control_addresses=()
    ):
        monkeypatch.setattr(socket.socket, "connect", only_control(connect, control_addresses))
        monkeypatch.setattr(
            socket.socket, "connect_ex", only_control(connect_ex, control_addresses)
        )
        path = tmp_path / "settings.json"
        settings = AppSettingsVNext()
        settings = replace(
            settings,
            intent=replace(
                settings.intent,
                translation=(
                    translation
                    if translation is not None
                    else replace(
                        settings.intent.translation,
                        model=route.model,
                        connection=connection or route.connection,
                        openrouter_selected_source="managed" if connection else "byok",
                        openrouter_selection_alias=None,
                    )
                ),
                secrets=SecretsIntent(backend="encrypted_file", encrypted_file_path="secrets.json"),
                stt=replace(settings.intent.stt, provider="soniox"),
                peer_stt=replace(settings.intent.peer_stt, provider="soniox"),
                osc=replace(settings.intent.osc, connection_mode="off"),
                telemetry=replace(settings.intent.telemetry, enabled=False),
            ),
        )
        path.write_text(json.dumps(to_dict(settings)), encoding="utf-8")
        store = create_secret_store(settings.intent.secrets, config_path=path)
        store.set("soniox_api_key", STT_CREDENTIAL)
        if initial is not None:
            store.set(route.secret_key, initial)
        log_path = tmp_path / "headless.log"
        log_output = io.StringIO()
        sinks = RuntimeLoggingSinks(
            logging.StreamHandler(log_output),
            logging.FileHandler(log_path, encoding="utf-8"),
            log_path,
        )
        app = None
        try:
            app = compose_headless_application(path, runtime_logging_sinks=sinks)
            await app.start()
            app.control().bind_instance(INSTANCE_ID)
            await _assert_disabled(app)
            yield app, store, requests, path
        finally:
            try:
                if app is not None:
                    await app.stop()
            finally:
                sinks.close()
                sinks.stream_handler.close()
                root.setLevel(level)
                _assert_private(log_output.getvalue())
                _assert_private(log_path.read_text(encoding="utf-8"))

    yield open_application
    root.setLevel(level)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", (*ROUTES, KOREA_ROUTE), ids=(*ROUTE_IDS, "openrouter-korea"))
@pytest.mark.parametrize(
    "initial", (None, OLD_CREDENTIAL), ids=("first-registration", "replacement")
)
async def test_active_byok_save_reaches_live_concrete_request_without_restart(
    composed, route, initial
):
    async with composed(route, initial=initial) as (app, _store, requests, _path):
        runtime = _runtime(app)
        before = runtime.provider
        if initial is None:
            _assert_backend_identity(runtime, None)
        else:
            await _verify_explicitly(app, route, initial)
            await _assert_live_request(app, route, initial, requests)
            before = runtime.provider
        selected = app.compatibility_settings().intent.translation
        assert (selected.model, selected.connection) == (route.model, route.connection)
        if route.provider == "openrouter":
            assert selected.openrouter_selected_source == "byok"
            assert "managed" not in (selected.openrouter_selection_alias or "")
        start = len(requests)

        result = await _submit(
            app, "secrets.set", {"name": route.secret_key, "value": NEW_CREDENTIAL}
        )

        assert result["status"] == "applied"
        if _runtime(app) is not runtime:
            pytest.fail("saving the key changed the live translation runtime")
        _assert_saved_credential(app, route.secret_key, NEW_CREDENTIAL)
        verification_status = _verification(app, route).status
        assert verification_status == "unknown"
        assert len(requests) == start
        await _assert_disabled(app)
        await _assert_live_request(app, route, NEW_CREDENTIAL, requests)
        _assert_backend_identity(runtime, before, changed=True)
        verification_status = _verification(app, route).status
        assert verification_status == "unknown"
        needs_key = _presentation(app).projections["translation_needs_key"]
        assert needs_key is True
        await _verify_explicitly(app, route, NEW_CREDENTIAL)
        await _assert_disabled(app)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "source_connection", "entry", "initial"),
    [
        pytest.param(KOREA_ROUTE, "openrouter_korea", "cli", None, id="korea-cli-first"),
        pytest.param(
            KOREA_ROUTE, "openrouter_korea", "cli", OLD_CREDENTIAL, id="korea-cli-replace"
        ),
        pytest.param(KOREA_ROUTE, "openrouter", "settings", None, id="korea-settings-draft"),
        pytest.param(ROUTES[-1], "openrouter", "cli", None, id="global-cli"),
        pytest.param(ROUTES[-1], "managed", "cli", None, id="managed-to-global-cli"),
    ],
)
async def test_browser_login_commits_route_and_applies_verified_key(
    composed,
    pkce_exchange,
    monkeypatch,
    capsys,
    route,
    source_connection,
    entry,
    initial,
):
    pkce_exchange(NEW_CREDENTIAL)
    history = {route.model: source_connection, "qwen38_flash": "official_byok"}
    translation = replace(
        AppSettingsVNext().intent.translation,
        model=route.model,
        connection=source_connection,
        openrouter_selected_source="managed" if source_connection == "managed" else "byok",
        connection_history=history,
    )
    expected_history = history | {route.model: route.connection}
    control_addresses = set()
    async with composed(
        route, initial=initial, translation=translation, control_addresses=control_addresses
    ) as (app, _store, requests, path):
        if initial is not None:
            await _verify_explicitly(app, route, initial)
            await _assert_live_request(app, route, initial, requests)
        start = len(requests)
        if entry == "settings":
            provider, general, prompt, overlay = settings_view_surface_snapshots(
                app.compatibility_settings()
            )
            view = SettingsView()
            view.load_from_settings(
                provider=provider, general=general, prompt=prompt, overlay=overlay, config_path=path
            )
            targets = []
            view.on_request_openrouter_pkce = targets.append
            view._on_llm_selected("gpt_6_luna")
            view._on_translation_connection_selected("official_byok")
            view._on_llm_selected(route.model)
            view._on_translation_connection_selected(route.connection)
            view._openrouter_pkce_button.on_click(None)
            (target,) = targets
            assert app.compatibility_settings().intent.translation.connection == source_connection
            assert await app.connect_openrouter_via_pkce(target=target, launch_source="settings")
            expected_history["gpt_6_luna"] = "official_byok"
        else:
            code, result = await _cli_openrouter_login(
                path, app, control_addresses, monkeypatch, capsys
            )
            assert result["status"] == "applied"
            assert result["authorization"] == "complete"
            assert code == 0

        selected = app.compatibility_settings().intent.translation
        assert (selected.model, selected.connection) == (route.model, route.connection)
        assert selected.openrouter_selected_source == "byok"
        assert selected.connection_history == expected_history
        if route == KOREA_ROUTE:
            assert selected.openrouter_model == "google/gemma-4-31b-it"
            assert selected.openrouter_provider_routing == "gemma4_31b_korea"
        else:
            assert selected.openrouter_model == "google/gemma-4-26b-a4b-it"
            assert selected.openrouter_provider_routing == "gemma4_26b_31b_latency"
        assert _verification(app, route).status == "verified"
        _assert_openrouter_verification_request(requests[start:], NEW_CREDENTIAL)
        _assert_saved_credential(app, route.secret_key, NEW_CREDENTIAL)
        await _assert_live_request(app, route, NEW_CREDENTIAL, requests)
        saved = path.read_bytes()

    reloaded = load_vnext_settings(path)
    assert reloaded.ok and reloaded.settings is not None
    assert reloaded.settings.intent.translation == selected
    assert reloaded.migrated is False
    assert path.read_bytes() == saved


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "connection", "arguments"),
    [
        pytest.param(ROUTES[0], ROUTES[0].connection, {}, id="other-provider"),
        pytest.param(ROUTES[-1], "managed", {"key_only": True}, id="managed-gemma"),
    ],
)
async def test_browser_login_without_a_route_saves_the_key_and_keeps_the_translation(
    composed, pkce_exchange, route, connection, arguments
):
    pkce_exchange(NEW_CREDENTIAL)
    translation = replace(
        AppSettingsVNext().intent.translation,
        model=route.model,
        connection=connection,
        openrouter_selected_source="managed",
        connection_history={route.model: connection},
    )
    async with composed(route, initial=None, translation=translation) as (
        app,
        _store,
        _requests,
        _path,
    ):
        before = app.compatibility_settings().intent.translation
        result = await _submit(app, "auth.login", {"provider": "openrouter", **arguments})
        assert result["status"] == "applied"
        assert app.compatibility_settings().intent.translation == before
        _assert_saved_credential(app, "openrouter_api_key", NEW_CREDENTIAL)
        assert _verification(app, ROUTES[-1]).status == "verified"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ("verification", "settings-replace"))
async def test_failed_korea_browser_login_keeps_previous_key_and_settings(
    composed, pkce_exchange, monkeypatch, capsys, failure
):
    route = KOREA_ROUTE
    credential = REJECTED_CREDENTIAL if failure == "verification" else NEW_CREDENTIAL
    pkce_exchange(credential)
    control_addresses = set()
    async with composed(route, initial=OLD_CREDENTIAL, control_addresses=control_addresses) as (
        app,
        _store,
        requests,
        path,
    ):
        await _verify_explicitly(app, route, OLD_CREDENTIAL)
        original = path.read_bytes()
        selected = app.compatibility_settings().intent.translation
        verification = _verification(app, route)
        backend = _runtime(app).provider
        replaced_settings = []
        replace_path = Path.replace

        def fail_replace(source, destination):
            if destination == path:
                _assert_saved_credential(app, route.secret_key, NEW_CREDENTIAL)
                replaced_settings.append(destination)
                raise OSError("isolated settings replacement failure")
            return replace_path(source, destination)

        if failure == "settings-replace":
            monkeypatch.setattr(Path, "replace", fail_replace)
        start = len(requests)
        code, result = await _cli_openrouter_login(
            path, app, control_addresses, monkeypatch, capsys
        )

        assert code == 4
        _assert_openrouter_verification_request(requests[start:], credential)
        if failure == "settings-replace":
            assert replaced_settings == [path]
            assert result["status"] == "persistence_failed"
            assert result["transaction"]["status"] == "settings_commit_failed_secret_restored"
        else:
            assert result["status"] == "failed"
            assert "transaction" not in result
        assert path.read_bytes() == original
        assert app.compatibility_settings().intent.translation == selected
        assert _verification(app, route) == verification
        _assert_backend_identity(_runtime(app), backend)
        _assert_saved_credential(app, route.secret_key, OLD_CREDENTIAL)
        await _assert_live_request(app, route, OLD_CREDENTIAL, requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES, ids=ROUTE_IDS)
@pytest.mark.parametrize("failure", ("secret-write", "settings-commit"))
async def test_failed_or_rolled_back_byok_save_keeps_old_storage_and_runtime(
    composed, monkeypatch, route, failure
):
    async with composed(route, initial=OLD_CREDENTIAL) as (app, store, requests, path):
        await _verify_explicitly(app, route, OLD_CREDENTIAL)
        runtime = _runtime(app)
        backend = runtime.provider
        generation = runtime.generation
        original_settings = path.read_bytes()
        before_verification = _verification(app, route)
        if failure == "secret-write":
            original_set = type(store).set

            def fail_set(self, key, value):
                if key == route.secret_key:
                    raise OSError("isolated credential write failure")
                return original_set(self, key, value)

            monkeypatch.setattr(type(store), "set", fail_set)
        else:

            def fail_persist(_self, *_args):
                raise OSError("isolated settings commit failure")

            monkeypatch.setattr(type(app.control().settings.persistence), "persist", fail_persist)
        result = await _submit(
            app, "secrets.set", {"name": route.secret_key, "value": NEW_CREDENTIAL}
        )

        assert result["status"] == "persistence_failed"
        transaction = result["transaction"]
        assert transaction["status"] == (
            "secret_write_failed"
            if failure == "secret-write"
            else "settings_commit_failed_secret_restored"
        )
        assert transaction["diagnostics"] is not None
        _assert_backend_identity(runtime, backend)
        assert runtime.generation == generation
        _assert_saved_credential(app, route.secret_key, OLD_CREDENTIAL)
        assert path.read_bytes() == original_settings
        assert _verification(app, route) == before_verification
        await _assert_live_request(app, route, OLD_CREDENTIAL, requests)
        await _assert_disabled(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES, ids=ROUTE_IDS)
async def test_inactive_byok_key_saves_do_not_rebuild_selected_provider(composed, route):
    async with composed(route, initial=OLD_CREDENTIAL) as (app, _store, requests, _path):
        runtime = _runtime(app)
        backend = runtime.provider
        generation = runtime.generation
        for inactive in ROUTES:
            if inactive is route:
                continue
            start = len(requests)
            result = await _submit(
                app, "secrets.set", {"name": inactive.secret_key, "value": NEW_CREDENTIAL}
            )
            assert result["status"] == "applied"
            _assert_saved_credential(app, inactive.secret_key, NEW_CREDENTIAL)
            _assert_backend_identity(runtime, backend)
            assert runtime.generation == generation
            assert len(requests) == start
        await _assert_live_request(app, route, OLD_CREDENTIAL, requests)
        await _assert_disabled(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("connection", ("managed", "managed_china"))
async def test_managed_route_excludes_all_ordinary_byok_key_saves(composed, connection):
    route = ROUTES[-1] if connection == "managed" else ROUTES[0]
    async with composed(route, connection=connection) as (app, _store, requests, _path):
        runtime = _runtime(app)
        backend = runtime.provider
        generation = runtime.generation
        selected = app.compatibility_settings().intent.translation
        assert selected.connection == connection
        assert selected.openrouter_selected_source == "managed"
        for ordinary in ROUTES:
            start = len(requests)
            result = await _submit(
                app, "secrets.set", {"name": ordinary.secret_key, "value": NEW_CREDENTIAL}
            )
            assert result["status"] == "applied"
            _assert_saved_credential(app, ordinary.secret_key, NEW_CREDENTIAL)
            _assert_backend_identity(runtime, backend)
            assert runtime.generation == generation
            assert len(requests) == start
        assert app.compatibility_settings().intent.translation == selected
        await _assert_disabled(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ("unknown", "known", "wrapped-known"))
async def test_stored_key_runtime_failure_is_degraded_and_preserves_known_cause(
    composed, monkeypatch, failure
):
    route = ROUTES[0]
    async with composed(route, initial=OLD_CREDENTIAL) as (app, _store, requests, _path):
        diagnostic = ErrorDiagnostics(
            component="deepseek",
            operation="provider_construction",
            code="provider.auth",
            category="auth",
            visibility="basic",
            content_policy="metadata_only",
            status_code=401,
            retry_after_ms=250,
            fields={"provider": "deepseek"},
        )
        original_backend_factory = wiring_provider_runtime.create_translation_backend

        def fail_backend(**_kwargs):
            error = RuntimeError("isolated provider construction failure")
            if failure != "unknown":
                error.failure_diagnostics = diagnostic
            if failure == "wrapped-known":
                raise RuntimeError("isolated factory wrapper failure") from error
            raise error

        monkeypatch.setattr(wiring_provider_runtime, "create_translation_backend", fail_backend)
        result = await _submit(
            app, "secrets.set", {"name": route.secret_key, "value": NEW_CREDENTIAL}
        )

        assert result["status"] == "degraded"
        transaction = result["transaction"]
        assert transaction["status"] == "settings_commit_success_runtime_degraded"
        _assert_saved_credential(app, route.secret_key, NEW_CREDENTIAL)
        assert _verification(app, route).status == "unknown"
        assert _presentation(app).projections["translation_needs_key"] is True
        actual = transaction["diagnostics"]
        assert actual is not None
        assert actual["code"] != "provider_runtime_apply_unavailable"
        if failure == "unknown":
            assert actual["code"] == "provider_runtime_apply_exception"
            assert actual["fields"]["exception_class"] == "RuntimeError"
        else:
            assert actual["diagnostic_id"] == diagnostic.diagnostic_id
            assert actual["code"] == diagnostic.code
            assert actual["category"] == diagnostic.category
            assert actual["status_code"] == diagnostic.status_code
            assert actual["retry_after_ms"] == diagnostic.retry_after_ms
        await _assert_disabled(app)
        monkeypatch.setattr(
            wiring_provider_runtime, "create_translation_backend", original_backend_factory
        )
        assert await app.apply_providers(persist_settings=False) is True
        await _assert_live_request(app, route, NEW_CREDENTIAL, requests)
        assert _verification(app, route).status == "unknown"
        assert _presentation(app).projections["translation_needs_key"] is True
        await _assert_disabled(app)


@pytest.mark.asyncio
async def test_gui_key_flow_verifies_persisted_key_after_runtime_degradation(composed, monkeypatch):
    route = ROUTES[0]
    async with composed(route, initial=OLD_CREDENTIAL) as (app, _store, requests, _path):
        diagnostic = ErrorDiagnostics(
            component="provider.llm",
            operation="provider_construction",
            code="provider.auth",
            category="auth",
            visibility="basic",
            content_policy="metadata_only",
            status_code=401,
            retry_after_ms=None,
            fields={},
        )

        def fail_backend(**_kwargs):
            error = RuntimeError("controlled provider construction failure")
            error.failure_diagnostics = diagnostic
            raise error

        async def save(key, value):
            persisted = await app.persist_provider_secret_change(key, value)
            assert persisted is True
            return persisted

        async def verify(provider, value):
            outcome = await app.verify_api_key(provider, value)
            app.persist_api_key_verification(provider, value, outcome.status == "verified")
            return outcome

        monkeypatch.setattr(wiring_provider_runtime, "create_translation_backend", fail_backend)
        controller = ApiKeyVerificationController(
            secret_key=route.secret_key,
            provider=route.provider,
            on_save=save,
            on_verify=verify,
        )
        controller.set_value_getter(lambda: NEW_CREDENTIAL)
        controller.notify_edit()
        controller.handle_blur(NEW_CREDENTIAL)
        await controller.run_pending()

        assert controller.status == "success"
        assert _verification(app, route).status == "verified"
        _assert_saved_credential(app, route.secret_key, NEW_CREDENTIAL)
        _assert_backend_identity(_runtime(app), None)
        transaction = app._provider.provider_application.results.current
        assert transaction.status == "settings_commit_success_runtime_degraded"
        assert transaction.diagnostics.diagnostic_id == diagnostic.diagnostic_id
        assert transaction.diagnostics.code == diagnostic.code
        assert requests
        assert all(
            fingerprint == _fingerprint(NEW_CREDENTIAL)
            for _host, _method, _path, fingerprint, _body in requests
        )
        await _assert_disabled(app)


@pytest.mark.asyncio
async def test_failed_managed_to_byok_apply_clears_managed_usage_view(composed, monkeypatch):
    route = ROUTES[-1]
    async with composed(route, initial=OLD_CREDENTIAL, connection="managed") as (
        app,
        _store,
        _requests,
        _path,
    ):
        presentation = _presentation(app)
        presentation.set_settings_managed_key_state(visible=True, remaining_percent=50)
        diagnostic = ErrorDiagnostics(
            component="provider.llm",
            operation="provider_construction",
            code="provider.service_unavailable",
            category="service_unavailable",
            visibility="basic",
            content_policy="metadata_only",
            status_code=503,
            retry_after_ms=None,
            fields={},
        )

        def fail_backend(**_kwargs):
            error = RuntimeError("controlled provider construction failure")
            error.failure_diagnostics = diagnostic
            raise error

        monkeypatch.setattr(wiring_provider_runtime, "create_translation_backend", fail_backend)
        result = await _submit(
            app,
            "settings.apply",
            {
                "changes": {
                    "translation.model": ROUTES[0].model,
                    "translation.connection": "official_byok",
                }
            },
        )

        assert result["status"] == "degraded"
        assert result["transaction"]["diagnostics"]["diagnostic_id"] == diagnostic.diagnostic_id
        assert app.compatibility_settings().intent.translation.connection == "official_byok"
        assert presentation.projections["managed_key"]["visible"] is False
        assert presentation.projections["managed_key"]["remaining_percent"] is None
        _assert_backend_identity(_runtime(app), None)
        await _assert_disabled(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ("peer", "self", "gpu", "convergence"))
async def test_llm_and_stt_failure_preserves_both_causes_and_unforced_recovery(
    composed, monkeypatch, stage
):
    route = ROUTES[0]
    async with composed(route, initial=OLD_CREDENTIAL) as (app, _store, requests, _path):
        owner = app._provider.provider_application.runtime
        llm_diagnostic = ErrorDiagnostics(
            component="provider.llm",
            operation="provider_construction",
            code="provider.auth",
            category="auth",
            visibility="basic",
            content_policy="metadata_only",
            status_code=401,
            retry_after_ms=None,
            fields={},
        )
        stt_diagnostic = ErrorDiagnostics(
            component="provider.stt",
            operation="provider_application",
            code="stt.provider_not_ready",
            category="lifecycle",
            visibility="basic",
            content_policy="metadata_only",
            status_code=None,
            retry_after_ms=None,
            fields={},
        )

        def fail_backend(**_kwargs):
            error = RuntimeError("controlled provider construction failure")
            error.failure_diagnostics = llm_diagnostic
            raise RuntimeError("controlled provider construction wrapper") from error

        async def fail_stt(*_args):
            error = RuntimeError("controlled independent runtime failure")
            error.failure_diagnostics = stt_diagnostic
            raise error

        build_plan = type(owner).build_plan

        def combined_plan(self, *args, **kwargs):
            return replace(
                build_plan(self, *args, **kwargs),
                should_refresh_peer=stage == "peer",
                should_refresh_self_stt=stage == "self",
                coordinated_gpu_restart=stage == "gpu",
            )

        with monkeypatch.context() as failure:
            failure.setattr(type(owner), "build_plan", combined_plan)
            failure.setattr(wiring_provider_runtime, "create_translation_backend", fail_backend)
            if stage == "convergence":
                state = owner.state_provider
                failure.setattr(owner, "self_runtime_convergence", lambda _settings: False)
                failure.setattr(
                    owner,
                    "state_provider",
                    lambda settings: replace(
                        state(settings), self_failure_diagnostics=stt_diagnostic
                    ),
                )
            else:
                failure.setattr(
                    owner,
                    {"peer": "refresh_peer", "self": "refresh_self_stt", "gpu": "recover_gpu"}[
                        stage
                    ],
                    fail_stt,
                )
            result = await _submit(
                app, "secrets.set", {"name": route.secret_key, "value": NEW_CREDENTIAL}
            )

        assert result["status"] == "degraded"
        transaction = result["transaction"]
        assert transaction["diagnostics"]["diagnostic_id"] == llm_diagnostic.diagnostic_id
        assert transaction["diagnostics"]["code"] == llm_diagnostic.code
        secondary = transaction["secondary_diagnostics"]
        assert len(secondary) == 1
        assert secondary[0]["diagnostic_id"] == stt_diagnostic.diagnostic_id
        assert secondary[0]["code"] == stt_diagnostic.code
        assert secondary[0]["cause_id"] == llm_diagnostic.diagnostic_id
        _assert_saved_credential(app, route.secret_key, NEW_CREDENTIAL)
        _assert_backend_identity(_runtime(app), None)
        await _assert_disabled(app)

        assert await app.apply_providers(persist_settings=False) is True
        await _assert_live_request(app, route, NEW_CREDENTIAL, requests)
        assert _verification(app, route).status == "unknown"
        await _assert_disabled(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("restoration_fails", (False, True))
async def test_committed_runtime_resync_retains_both_failures_and_restore_cause(
    composed, monkeypatch, restoration_fails
):
    route = ROUTES[0]
    async with composed(route, initial=OLD_CREDENTIAL) as (app, store, requests, _path):
        application = app._provider.provider_application
        owner = application.runtime
        current = app.compatibility_settings()
        store.set(route.secret_key, NEW_CREDENTIAL)
        save_diagnostic = ErrorDiagnostics(
            component="settings_repository",
            operation="save",
            code="settings_save_failed",
            category="transaction",
            visibility="basic",
            content_policy="metadata_only",
            status_code=None,
            retry_after_ms=None,
            fields={},
        )
        llm_diagnostic = replace(
            save_diagnostic,
            diagnostic_id=uuid4().hex,
            component="provider.llm",
            code="provider.auth",
            category="auth",
            status_code=401,
        )
        stt_diagnostic = replace(
            save_diagnostic,
            diagnostic_id=uuid4().hex,
            component="provider.stt",
            code="stt.provider_not_ready",
            category="lifecycle",
        )
        failure_result = TransactionResult(
            status="settings_commit_success_runtime_degraded",
            message=None,
            diagnostics=save_diagnostic,
        )

        def fail_backend(**_kwargs):
            error = RuntimeError("controlled provider construction failure")
            error.failure_diagnostics = llm_diagnostic
            raise RuntimeError("controlled provider construction wrapper") from error

        async def fail_stt(_settings):
            error = RuntimeError("controlled independent runtime failure")
            error.failure_diagnostics = stt_diagnostic
            raise error

        sync_memory = application.sync_memory
        sync_attempts = 0

        def restore(settings):
            nonlocal sync_attempts
            sync_attempts += 1
            if restoration_fails and sync_attempts == 2:
                raise RuntimeError("controlled memory restoration failure")
            sync_memory(settings)

        with monkeypatch.context() as failure:
            failure.setattr(wiring_provider_runtime, "create_translation_backend", fail_backend)
            failure.setattr(owner, "refresh_self_stt", fail_stt)
            failure.setattr(application, "sync_memory", restore)
            await application._resync_committed_provider_runtime(
                base_settings=current,
                committed_settings=current,
                plan=ProviderRuntimeApplyPlan(True, False, True),
                failure_result=failure_result,
            )

        result = application.results.current
        _assert_private(result)
        assert result.status == "settings_commit_success_runtime_degraded"
        assert result.diagnostics.diagnostic_id == save_diagnostic.diagnostic_id
        secondary = result.secondary_diagnostics
        assert len(secondary) == (3 if restoration_fails else 2)
        assert secondary[0].diagnostic_id == llm_diagnostic.diagnostic_id
        assert secondary[0].cause_id == save_diagnostic.diagnostic_id
        assert secondary[1].diagnostic_id == stt_diagnostic.diagnostic_id
        assert secondary[1].cause_id == llm_diagnostic.diagnostic_id
        if restoration_fails:
            assert secondary[2].code == "settings_memory_restore_failed"
            assert secondary[2].cause_id == llm_diagnostic.diagnostic_id
        _assert_saved_credential(app, route.secret_key, NEW_CREDENTIAL)
        _assert_backend_identity(_runtime(app), None)

        assert await app.apply_providers(persist_settings=False) is True
        await _assert_live_request(app, route, NEW_CREDENTIAL, requests)
        await _assert_disabled(app)


@pytest.mark.asyncio
async def test_live_voice_routes_converge_without_text_credentials_or_peer_consent(
    composed, monkeypatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    async with composed(ROUTES[0]) as (app, _store, requests, path):
        control = app.control()
        applied = await _submit(
            app,
            "settings.apply",
            {
                "changes": {
                    "translation.self_voice_route": GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
                    "translation.peer_voice_route": GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
                }
            },
        )
        assert applied["status"] == "applied"
        reloaded = load_vnext_settings(path)
        assert reloaded.ok and reloaded.settings is not None
        saved = reloaded.settings.intent.translation
        assert saved.self_voice_route == saved.peer_voice_route == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
        assert (saved.model, saved.connection, saved.previous_llm_model) == (
            "index_translate_35b",
            "public_api",
            ROUTES[0].model,
        )
        before = await control.query("app.status", {})
        assert before["text_translation_runtime_ready"] is True
        assert before["translation_runtime_ready"] is False
        assert before["channels"]["self"]["runtime_provider"] is None

        locked = await _submit(app, "translation.set", {"enabled": True})
        assert locked["status"] == "action_required"
        assert locked["action"] == "set_gemini_api_key"
        key_saved = await _submit(
            app, "secrets.set", {"name": "gemini_api_key", "value": NEW_CREDENTIAL}
        )
        assert key_saved["status"] == "applied"
        enabled = await _submit(app, "translation.set", {"enabled": True})
        assert enabled["status"] == "applied"
        active = await control.query("app.status", {})
        assert active["translation_enabled"] is True
        assert active["translation_runtime_ready"] is True
        assert active["text_translation_runtime_ready"] is True
        assert active["channels"]["peer"]["credential_available"] is True
        peer = await _submit(app, "capture.set", {"channel": "peer", "enabled": True})
        assert peer["status"] == "action_required"
        assert not (await control.query("app.status", {}))["channels"]["peer"]["desired_active"]
        assert await app.persist_provider_secret_change("gemini_api_key", "")
        confirmed = await _submit(
            app, "capture.set", {"channel": "peer", "enabled": True, "accept_terms": True}
        )
        assert confirmed["status"] == "action_required"
        assert confirmed["action"] == "set_gemini_api_key"
        assert app.state().peer_translation_eula_accepted is True
        assert not (await control.query("app.status", {}))["channels"]["peer"]["desired_active"]

        assert (await _submit(app, "translation.set", {"enabled": False}))["status"] == "applied"
        reverted = await _submit(
            app,
            "settings.apply",
            {"changes": {"translation.self_voice_route": ASR_LLM_VOICE_ROUTE}},
        )
        assert reverted["status"] == "degraded"
        restored = load_vnext_settings(path).settings.intent.translation
        assert (restored.model, restored.connection, restored.previous_llm_model) == (
            ROUTES[0].model,
            ROUTES[0].connection,
            None,
        )
        status = await control.query("app.status", {})
        assert status["channels"]["self"]["selected_provider"] == "soniox"
        assert status["channels"]["self"]["runtime_provider"] == "soniox"
        assert status["translation_runtime_ready"] is False
        assert not requests


@pytest.mark.asyncio
async def test_unknown_gemini_credential_can_recover_on_toggle_without_rewrite(
    composed, monkeypatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    async with composed(ROUTES[0]) as (app, store, _requests, _path):
        store.set("gemini_api_key", NEW_CREDENTIAL)
        control = app.control()
        voice = control.pipeline.direct_voice
        original_get = type(store).get
        unavailable = True
        reads = 0

        def read_vault(vault, key):
            nonlocal reads
            if vault is voice.secrets and key == "gemini_api_key":
                reads += 1
                if unavailable:
                    raise OSError(f"controlled vault outage {NEW_CREDENTIAL}")
            return original_get(vault, key)

        monkeypatch.setattr(type(store), "get", read_vault)
        assert (
            await _submit(
                app,
                "settings.apply",
                {"changes": {"translation.self_voice_route": GEMINI_LIVE_TRANSLATE_VOICE_ROUTE}},
            )
        )["status"] == "applied"
        for _ in range(3):
            status = await control.query("app.status", {})
            assert status["channels"]["self"]["credential_status"] == "unknown"
            assert status["channels"]["self"]["credential_available"] is None
            assert status["translation_runtime_ready"] is None
        assert reads == 1
        assert _presentation(app).projections["translation_needs_key"] is False

        failed = await _submit(app, "translation.set", {"enabled": True})
        assert failed["action"] == "retry_gemini_credential_read"
        assert reads == 2
        history = (await control.query("diagnostics.history", {}))["records"]
        assert any(
            record["code"] == "gemini_live_translate.credential_read_failed"
            and record["channel"] == "self"
            for record in history
        )
        _assert_private(history)

        unavailable = False
        assert (await _submit(app, "translation.set", {"enabled": True}))["status"] == "applied"
        recovered = await control.query("app.status", {})
        assert recovered["translation_runtime_ready"] is True
        assert recovered["channels"]["self"]["credential_status"] == "available"
        assert reads == 3


@pytest.mark.asyncio
async def test_direct_target_stall_is_retained_and_fresh_speech_recovers(composed, monkeypatch):
    opened = []
    stalled_session_closed = asyncio.Event()
    primary_text = "synthetic primary caption"
    recovered_text = "synthetic recovered caption"
    private_source = "synthetic private speech"

    class VoiceBackend:
        def __init__(self, *, api_key):
            _assert_credential(api_key, NEW_CREDENTIAL)

        async def open_session(self, *, target_language, on_source, on_translation, **_kwargs):
            opened.append(target_language)
            recovery = target_language == "ja" and opened.count("ja") == 2

            class Session:
                async def send_audio(self, pcm):
                    if not any(pcm):
                        return
                    if target_language == "en":
                        on_source(private_source, "ko")
                        on_translation(primary_text)
                    elif recovery:
                        on_translation(recovered_text)

                async def close(self):
                    if target_language == "ja" and not recovery:
                        stalled_session_closed.set()

            return Session()

    monkeypatch.setattr(wiring_direct_voice, "GeminiLiveTranslateBackend", VoiceBackend)
    async with composed(ROUTES[0]) as (app, _store, _requests, _path):
        assert (
            await _submit(
                app,
                "settings.apply",
                {
                    "changes": {
                        "translation.self_voice_route": GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
                        "languages": {"source": "ko", "target": "en", "secondary_target": "ja"},
                    }
                },
            )
        )["status"] == "applied"
        assert (
            await _submit(app, "secrets.set", {"name": "gemini_api_key", "value": NEW_CREDENTIAL})
        )["status"] == "applied"
        assert (await _submit(app, "translation.set", {"enabled": True}))["status"] == "applied"
        control = app.control()
        voice = control.pipeline.direct_voice
        session = voice.acquire(
            "self", build_self_capture_session_config_from_vnext(app.compatibility_settings())
        )
        assert session is not None
        try:
            started_at = asyncio.get_running_loop().time()
            session.feed(bytes((1, 0)) * 160, speech=True)
            async with asyncio.timeout(2):
                while _presentation(app).dashboard.translation != primary_text:
                    await asyncio.sleep(0.01)
            async with asyncio.timeout(7):
                while not voice.target_failures("self"):
                    await asyncio.sleep(0.02)
            assert asyncio.get_running_loop().time() - started_at >= 4.5
            channel = (await control.query("providers.status", {}))["channels"]["self"]
            [failure] = channel["voice_target_failures"]
            assert failure["target_language"] == "ja"
            assert failure["code"] == "gemini_live_translate.translation_stalled"
            assert failure["action"] == "speak_again"
            history = await control.query(
                "diagnostics.history", {"diagnostic_id": failure["diagnostic_id"]}
            )
            [record] = history["records"]
            assert record["component"] == "provider.gemini_live_translate"
            assert record["operation"] == "voice_translate"
            assert record["code"] == failure["code"] and record["category"] == "timeout"
            assert record["channel"] == "self" and record["fields"]["target_language"] == "ja"
            _assert_private(history)
            assert all(text not in repr(history) for text in (private_source, primary_text))
            assert _presentation(app).dashboard.translation == primary_text
            assert _presentation(app).dashboard.issue is None

            await asyncio.wait_for(stalled_session_closed.wait(), timeout=2)
            await asyncio.sleep(0)
            cursor = control.events.sequence
            session.feed(bytes(320), speech=False)
            session.feed(bytes((2, 0)) * 160, speech=True)
            async with asyncio.timeout(2):
                while voice.target_failures("self"):
                    await asyncio.sleep(0.01)
            assert opened.count("ja") == 2
            channel = (await control.query("providers.status", {}))["channels"]["self"]
            assert channel["voice_target_failures"] == []
            async with (
                asyncio.timeout(6),
                aclosing(
                    control.events.subscribe(
                        topics=["translation"],
                        channel="self",
                        include_transcripts=False,
                        include_translations=True,
                        after=cursor,
                    )
                ) as translations,
            ):
                async for event in translations:
                    if event.get("text") == recovered_text:
                        assert event["target_index"] == 1
                        break
                else:
                    pytest.fail("the recovered target did not publish its translation")
        finally:
            await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("retired", [False, True], ids=["active-target", "retired-on-stop"])
async def test_direct_voice_cleanup_failure_is_retained_and_stop_retry_recovers(
    composed, monkeypatch, retired
):
    source_closed = asyncio.Event()
    sessions = []
    late_text = "synthetic retired caption"

    class Source:
        def __init__(self):
            self.closed = asyncio.Event()

        async def frames(self):
            yield AudioFrameF32(
                np.full((1024, 1), 0.25, dtype=np.float32), sample_rate_hz=16_000, channels=1
            )
            await self.closed.wait()

        async def close(self):
            self.closed.set()
            source_closed.set()

    class SignalVad:
        def speech_probability(self, _samples, *, sample_rate_hz):
            assert sample_rate_hz == 16_000
            return 1.0

        def reset(self):
            pass

    class VoiceBackend:
        def __init__(self, *, api_key):
            _assert_credential(api_key, NEW_CREDENTIAL)

        async def open_session(self, *, target_language, on_translation, on_error, **_kwargs):
            assert target_language == "en"
            first = not sessions

            class Session:
                close_calls = 0
                translate = staticmethod(on_translation)
                error = staticmethod(on_error)

                async def send_audio(self, _pcm):
                    self.translate(
                        "synthetic initial caption" if first else "synthetic fresh caption"
                    )

                async def close(self):
                    self.close_calls += 1
                    if first and self.close_calls == 1:
                        if retired:
                            await source_closed.wait()
                        raise OSError(f"controlled cleanup refusal {NEW_CREDENTIAL}")

            session = Session()
            sessions.append(session)
            return session

    monkeypatch.setattr(wiring_direct_voice, "GeminiLiveTranslateBackend", VoiceBackend)
    monkeypatch.setattr(
        wiring_capture_runtime,
        "create_self_capture_source_adapter",
        lambda **_: lambda _cfg: Source(),
    )
    monkeypatch.setattr(
        wiring_capture_runtime,
        "create_self_capture_vad_adapter",
        lambda _tap: (
            lambda _cfg: VadGating(
                SignalVad(), sample_rate_hz=16_000, ring_buffer_ms=50, hangover_ms=0
            )
        ),
    )

    async with composed(ROUTES[0]) as (app, _store, _requests, _path):
        assert (
            await _submit(
                app,
                "settings.apply",
                {
                    "changes": {
                        "translation.self_voice_route": GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
                        "languages": {"source": "ko", "target": "en"},
                    }
                },
            )
        )["status"] == "applied"
        assert (
            await _submit(app, "secrets.set", {"name": "gemini_api_key", "value": NEW_CREDENTIAL})
        )["status"] == "applied"
        assert (await _submit(app, "translation.set", {"enabled": True}))["status"] == "applied"
        capture_on = {"channel": "self", "enabled": True}
        capture_off = {"channel": "self", "enabled": False}
        assert (await _submit(app, "capture.set", capture_on))["status"] == "applied"
        control = app.control()
        dashboard = _presentation(app).dashboard

        async def wait_caption(text):
            async with asyncio.timeout(2):
                while dashboard.translation != text:
                    await asyncio.sleep(0.01)

        async def cleanup_records():
            history = await control.query("diagnostics.history", {})
            _assert_private(history)
            return [
                record
                for record in history["records"]
                if record["code"] == "gemini_live_translate.cleanup_failed"
            ]

        await wait_caption("synthetic initial caption")
        if retired:
            failed_stop = await _submit(app, "capture.set", capture_off)
            assert failed_stop["terminal"] and failed_stop["status"] != "applied"
        else:
            sessions[0].error()
        async with asyncio.timeout(2):
            while not (records := await cleanup_records()):
                await asyncio.sleep(0.01)
        [record] = records
        assert record["component"] == "provider.gemini_live_translate"
        assert record["operation"] == "voice_translate"
        assert record["category"] == "lifecycle"
        assert record["channel"] == "self"
        assert record["fields"] == {"target_language": "en", "action": "retry_capture_stop"}

        channel = (await control.query("providers.status", {}))["channels"]["self"]
        active_failures = channel["voice_target_failures"]
        if retired:
            assert active_failures == []
        else:
            assert [item["diagnostic_id"] for item in active_failures] == [record["diagnostic_id"]]
        assert sessions[0].close_calls == 1

        assert (await _submit(app, "capture.set", capture_off))["status"] == "applied"
        assert sessions[0].close_calls == 2
        assert (await _submit(app, "capture.set", capture_on))["status"] == "applied"
        await wait_caption("synthetic fresh caption")
        sessions[0].translate(late_text)
        sessions[0].error()
        await asyncio.sleep(0)
        assert dashboard.translation == "synthetic fresh caption"
        channel = (await control.query("providers.status", {}))["channels"]["self"]
        assert channel["voice_channel_active"]
        assert channel["voice_target_failures"] == []
        assert [item["diagnostic_id"] for item in await cleanup_records()] == [
            record["diagnostic_id"]
        ]
