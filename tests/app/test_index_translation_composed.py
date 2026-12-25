from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import socket
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from puripuly_heart.app.services.managed.managed_usage import ManagedUsageOwner
from puripuly_heart.app.services.translation_enable import ManagedTranslationPreparation
from puripuly_heart.app.wiring import wiring_provider_runtime, wiring_runtime_pipeline
from puripuly_heart.app.wiring.wiring_managed_auth_factory import (
    CanonicalManagedIdentityStateAdapter,
    ManagedTranslationRuntimeAdapter,
)
from puripuly_heart.app.wiring.wiring_secrets_factory import create_secret_store
from puripuly_heart.composition import application_runtime
from puripuly_heart.composition.application_runtime import compose_application_runtime
from puripuly_heart.composition.headless_application import HeadlessApplicationPresentation
from puripuly_heart.config.settings_vnext.facade import load_vnext_settings
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, SecretsIntent
from puripuly_heart.config.settings_vnext.serialization import to_dict
from puripuly_heart.core import network_clients
from puripuly_heart.core.runtime_logging import RuntimeLoggingSinks
from puripuly_heart.core.translation_backend import TranslationBackend, TranslationBackendRequest
from puripuly_heart.core.vrchat_scene_service import VrchatSceneService
from puripuly_heart.domain.models import Translation
from tests.app.test_stt_provider_apply_vertical import (
    _Admission,
    _PeerAdmission,
    _PeerTargetResolver,
    _ScopedProviderFactory,
    _Source,
)


def index_settings(settings):
    return replace(
        settings,
        intent=replace(
            settings.intent,
            translation=replace(
                settings.intent.translation,
                model="index_translate_35b",
                connection="public_api",
                openrouter_selected_source="none",
                openrouter_selection_alias=None,
            ),
        ),
    )


class ControlledPresentation(HeadlessApplicationPresentation):
    def __init__(self):
        super().__init__()
        self.messages = []

    def show_message(self, key, **kwargs):
        self.messages.append((key, kwargs))


class ControlledHttp:
    def __init__(self):
        self.index_status = 200
        self.unavailable_models = set()
        self.requests = []

    async def handle(self, request):
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.url.host, request.url.path, request.headers, body))
        if request.url.host != "index-translate.bilibili.com":
            raise AssertionError(f"unexpected external request: {request.url.host}")
        if self.index_status != 200:
            return httpx.Response(self.index_status, json={"error": "synthetic outage"})
        if body["model"] in self.unavailable_models:
            return httpx.Response(504, json={"error": "synthetic outage"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Synthetic translation"},
                    }
                ]
            },
        )

    def client(self, **kwargs):
        return httpx.AsyncClient(
            transport=httpx.MockTransport(self.handle),
            headers=kwargs.get("headers"),
            timeout=kwargs.get("timeout", 5),
            base_url=kwargs.get("base_url", ""),
            trust_env=False,
        )

    @property
    def index_requests(self):
        return [
            request for request in self.requests if request[0] == "index-translate.bilibili.com"
        ]

    @property
    def text_requests(self):
        return [request for request in self.index_requests if request[3]["max_tokens"] != 32]

    @property
    def sent_texts(self):
        return {request[3]["messages"][1]["content"] for request in self.text_requests}


@pytest.fixture
async def composed(tmp_path, monkeypatch):
    for variable in ("LOCALAPPDATA", "APPDATA", "USERPROFILE", "HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(variable, str(tmp_path / variable))
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "synthetic-index-test-passphrase")
    for name in tuple(os.environ):
        if name.endswith(("_API_KEY", "_TOKEN")) or name in {
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
        }:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        application_runtime, "default_http_extensions_dir", lambda: tmp_path / "extensions"
    )
    monkeypatch.setattr(
        wiring_runtime_pipeline,
        "_default_vrchat_scene_service",
        lambda: VrchatSceneService(
            snapshots=SimpleNamespace(snapshots=lambda: ()),
            log_directory=tmp_path / "empty-scene",
        ),
    )
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", list(root.handlers))
    monkeypatch.setattr(root, "filters", list(root.filters))
    monkeypatch.setattr(root, "level", root.level)
    for handler in root.handlers:
        monkeypatch.setattr(handler, "filters", list(handler.filters))
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.bind(("127.0.0.1", 0))
    settings = index_settings(AppSettingsVNext())
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            secrets=SecretsIntent(backend="encrypted_file", encrypted_file_path="secrets.json"),
            stt=replace(settings.intent.stt, provider="soniox"),
            peer_stt=replace(settings.intent.peer_stt, provider="soniox"),
            osc=replace(
                settings.intent.osc,
                connection_mode="off",
                host="127.0.0.1",
                port=udp.getsockname()[1],
                send_port=udp.getsockname()[1],
                activation_notice_enabled=False,
                chatbox_send=False,
            ),
            telemetry=replace(settings.intent.telemetry, enabled=False),
            integrated_context=replace(settings.intent.integrated_context, enabled=False),
            clipboard=replace(settings.intent.clipboard, auto_translate_enabled=False),
        ),
    )
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(to_dict(settings)), encoding="utf-8")
    http = ControlledHttp()
    monkeypatch.setattr(network_clients, "external_async_client", http.client)

    def forbidden_external(*_args, **_kwargs):
        raise AssertionError("unexpected external transport in isolated Index control check")

    monkeypatch.setattr(network_clients, "external_client", forbidden_external)
    monkeypatch.setattr(network_clients, "external_websocket_connect", forbidden_external)
    presentations = []
    apps = []
    sinks = []

    def create():
        presentation = ControlledPresentation()
        log_file = tmp_path / f"runtime-{len(apps)}.log"
        sink = RuntimeLoggingSinks(
            logging.StreamHandler(io.StringIO()),
            logging.FileHandler(log_file, encoding="utf-8"),
            log_file,
        )
        application = compose_application_runtime(
            presentation=presentation,
            config_path=path,
            runtime_logging_sinks=sink,
        )
        presentation.application = application
        application.control().bind_instance(f"index-synthetic-{len(apps)}")
        presentations.append(presentation)
        apps.append(application)
        sinks.append(sink)
        return application, presentation

    try:
        yield path, http, create
    finally:
        for app, sink in reversed(list(zip(apps, sinks))):
            try:
                await app.stop()
            finally:
                sink.close()
                sink.stream_handler.close()
        udp.close()


async def operation(app, command, arguments, request_id):
    control = app.control()
    accepted = await control.submit(command, arguments, request_id=request_id)
    return await control.wait(accepted["operation_id"], timeout=10)


async def wait_until(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_unreachable_index_keeps_selection_and_enables_without_account(composed):
    path, http, create = composed
    http.index_status = 503
    app, presentation = create()
    await app.start()
    enabled = await operation(app, "translation.set", {"enabled": True}, "enable-without-account")
    assert enabled["status"] == "applied"
    assert app.state().translation_enabled is True
    await wait_until(lambda: len(http.requests) == 1)
    assert len(http.index_requests) == 1
    assert http.text_requests == []
    assert presentation.messages == []
    current = app.compatibility_settings().intent.translation
    assert (current.model, current.connection) == ("index_translate_35b", "public_api")
    await app.stop()
    persisted = load_vnext_settings(path).settings.intent.translation
    assert (persisted.model, persisted.connection) == ("index_translate_35b", "public_api")
    fresh, fresh_presentation = create()
    await fresh.start()
    restarted = fresh.compatibility_settings().intent.translation
    assert (restarted.model, restarted.connection) == ("index_translate_35b", "public_api")
    assert len(http.requests) == 1
    assert fresh_presentation.messages == []


@pytest.mark.asyncio
@pytest.mark.parametrize("credential_available", [False, True])
@pytest.mark.parametrize(
    "status_code,category", [(429, "rate_limit"), (503, "service_unavailable")]
)
async def test_real_request_failure_preserves_index_and_reports_error(
    composed, credential_available, status_code, category
):
    path, http, create = composed
    if credential_available:
        seed = load_vnext_settings(path).settings
        store = create_secret_store(seed.intent.secrets, config_path=path)
        store.set("openrouter_managed_api_key", "synthetic-managed-key")
    app, presentation = create()
    await app.start()
    enabled = await operation(app, "translation.set", {"enabled": True}, "initial-enable")
    assert enabled["status"] == "applied"
    await wait_until(lambda: len(http.index_requests) == 1)
    assert http.index_requests[0][3]["model"] == "Index-Translate-35B-A3B"
    http.requests.clear()
    http.index_status = status_code
    admitted = await operation(app, "text.submit", {"text": "synthetic user text"}, "failed-turn")
    assert admitted["status"] == "applied"
    await wait_until(lambda: presentation.dashboard.issue is not None)
    history = await app.control().query("diagnostics.history", {"limit": 20})
    failures = [
        record
        for record in history["records"]
        if record["component"] == "provider.llm" and record["operation"] == "translate"
    ]
    assert len(failures) == 1
    assert failures[0]["status_code"] == status_code
    assert failures[0]["category"] == category
    assert len(http.index_requests) == 3
    assert {request[3]["model"] for request in http.index_requests} == {
        "Index-Translate-35B-A3B",
        "Index-Translate-9B",
    }
    assert all(request[0] == "index-translate.bilibili.com" for request in http.requests)
    assert presentation.dashboard.translation is None
    current = app.compatibility_settings().intent.translation
    persisted = load_vnext_settings(path).settings.intent.translation
    assert (current.model, current.connection) == ("index_translate_35b", "public_api")
    assert (persisted.model, persisted.connection) == (current.model, current.connection)
    assert app.state().translation_enabled is True
    http.index_status = 200
    resumed = await operation(
        app, "text.submit", {"text": "synthetic recovery text"}, "next-index-turn"
    )
    assert resumed["status"] == "applied"
    await wait_until(lambda: presentation.dashboard.translation == "Synthetic translation")
    recovery = http.index_requests[3:]
    assert {request[3]["model"] for request in recovery} == {
        "Index-Translate-35B-A3B",
        "Index-Translate-9B",
    }
    assert all("synthetic recovery text" in r[3]["messages"][1]["content"] for r in recovery)


@pytest.mark.asyncio
async def test_35b_outage_translates_with_9b_without_an_error_or_a_selection_change(composed):
    path, http, create = composed
    http.unavailable_models = {"Index-Translate-35B-A3B"}
    app, presentation = create()
    await app.start()
    enabled = await operation(app, "translation.set", {"enabled": True}, "initial-enable")
    assert enabled["status"] == "applied"
    submitted = await operation(app, "text.submit", {"text": "synthetic user text"}, "outage-turn")
    assert submitted["status"] == "applied"
    await wait_until(lambda: presentation.dashboard.translation == "Synthetic translation")
    assert presentation.dashboard.issue is None
    current = app.compatibility_settings().intent.translation
    persisted = load_vnext_settings(path).settings.intent.translation
    assert (current.model, current.connection) == ("index_translate_35b", "public_api")
    assert (persisted.model, persisted.connection) == ("index_translate_35b", "public_api")


def _local_preset_candidate(current):
    return replace(
        current,
        intent=replace(
            current.intent,
            translation=replace(current.intent.translation, model="local_llm", connection="ollama"),
        ),
    )


class _PresetLocalBackend(TranslationBackend):
    async def translate(self, request: TranslationBackendRequest) -> Translation:
        return Translation(request.utterance_id, f"Synthetic local: {request.text}")

    async def close(self) -> None:
        pass


@pytest.mark.asyncio
async def test_inactive_preset_defers_engine_change_until_translation_enable(composed, monkeypatch):
    path, http, create = composed
    app, presentation = create()
    await app.start()
    before = await app.control().query("capture.channels", {})
    previous = app.compatibility_settings()
    candidate = _local_preset_candidate(previous)
    factory = wiring_provider_runtime.create_translation_backend
    built = []

    def build_backend(**kwargs):
        if kwargs["translation_model"] == "local_llm":
            built.append(_PresetLocalBackend())
            return built[-1]
        return factory(**kwargs)

    monkeypatch.setattr(wiring_provider_runtime, "create_translation_backend", build_backend)
    outcome = await app.apply_preset_candidate(candidate)
    assert outcome.saved and outcome.applied
    assert load_vnext_settings(path).settings.intent.translation.model == "local_llm"
    assert built == []
    assert app.state().translation_enabled is False
    assert app.state().translation_runtime_ready is False
    assert app.preset_runtime_converged(candidate)
    after = await app.control().query("capture.channels", {})
    assert after["channels"] == before["channels"]
    assert app.compatibility_settings().state.peer_translation == previous.state.peer_translation

    enabled = await operation(app, "translation.set", {"enabled": True}, "activate-saved-preset")
    assert enabled["status"] == "applied"
    assert len(built) == 1
    assert app.state().translation_runtime_ready
    admitted = await operation(app, "text.submit", {"text": "on the new route"}, "preset-local")
    assert admitted["status"] == "applied"
    await wait_until(
        lambda: presentation.dashboard.translation == "Synthetic local: on the new route"
    )
    assert http.index_requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "status"),
    [
        (RuntimeError, "settings_commit_success_runtime_degraded"),
        (asyncio.CancelledError, "settings_commit_success_runtime_interrupted"),
    ],
)
async def test_failed_preset_keeps_saved_target_and_recovers(
    composed, monkeypatch, failure, status
):
    path, http, create = composed
    app, presentation = create()
    await app.start()
    assert (await operation(app, "translation.set", {"enabled": True}, "activate-index"))[
        "status"
    ] == "applied"
    previous = app.compatibility_settings()
    candidate = _local_preset_candidate(previous)
    factory = wiring_provider_runtime.create_translation_backend
    attempts = 0

    def build_backend(**kwargs):
        nonlocal attempts
        if kwargs["translation_model"] == "local_llm":
            attempts += 1
            if attempts == 1:
                raise failure("synthetic post-commit activation failure")
            return _PresetLocalBackend()
        return factory(**kwargs)

    monkeypatch.setattr(wiring_provider_runtime, "create_translation_backend", build_backend)
    outcome = await app.apply_preset_candidate(candidate)
    assert outcome.saved and not outcome.applied
    assert outcome.transaction is not None
    assert outcome.transaction.status == status
    assert load_vnext_settings(path).settings.intent.translation.model == "local_llm"
    assert app.state().translation_enabled
    assert not app.state().translation_runtime_ready
    assert not app.preset_runtime_converged(candidate)
    committed = await app.control().query("settings.current", {})

    retry = await app.apply_preset_candidate(app.compatibility_settings())
    assert retry.saved and retry.applied
    assert app.preset_runtime_converged(candidate)
    assert attempts == 2
    assert (await app.control().query("settings.current", {}))["revision"] == committed["revision"]
    recovered = await app.apply_preset_candidate(index_settings(app.compatibility_settings()))
    assert recovered.saved and recovered.applied
    assert app.state().translation_enabled
    assert app.state().translation_runtime_ready
    admitted = await operation(app, "text.submit", {"text": "index again"}, "recover-index")
    assert admitted["status"] == "applied"
    await wait_until(lambda: presentation.dashboard.translation == "Synthetic translation")
    assert "index again" in http.text_requests[-1][3]["messages"][1]["content"]


@pytest.mark.asyncio
async def test_active_translation_language_preset_reuses_provider(composed, monkeypatch):
    path, http, create = composed
    app, presentation = create()
    await app.start()
    assert (await operation(app, "translation.set", {"enabled": True}, "activate-for-language"))[
        "status"
    ] == "applied"
    current = app.compatibility_settings()
    candidate = replace(
        current,
        intent=replace(
            current.intent,
            languages=replace(current.intent.languages, target_language="ja"),
        ),
    )

    def unexpected_rebuild(**_kwargs):
        raise AssertionError("changing only the translation target replaced the provider")

    monkeypatch.setattr(wiring_provider_runtime, "create_translation_backend", unexpected_rebuild)
    outcome = await app.apply_preset_candidate(candidate)
    assert outcome.saved and outcome.applied
    assert app.preset_runtime_converged(candidate)
    assert load_vnext_settings(path).settings.intent.languages.target_language == "ja"
    admitted = await operation(
        app, "text.submit", {"text": "new target"}, "translated-after-preset"
    )
    assert admitted["status"] == "applied"
    await wait_until(lambda: presentation.dashboard.translation == "Synthetic translation")
    assert "Japanese" in http.text_requests[-1][3]["messages"][0]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("talk_enabled", [False, True])
async def test_preset_custom_asr_options_reach_self_without_activating_peer(
    composed, monkeypatch, talk_enabled
):
    path, _http, create = composed
    seed = load_vnext_settings(path).settings
    original_stt = replace(
        seed.intent.stt,
        provider="custom_offline",
        custom=replace(
            seed.intent.stt.custom,
            endpoint="http://127.0.0.1:9/v1/audio/transcriptions",
            extra={"temperature": 0.1},
        ),
    )
    seed = replace(seed, intent=replace(seed.intent, stt=original_stt))
    path.write_text(json.dumps(to_dict(seed)), encoding="utf-8")

    provider_factory = _ScopedProviderFactory()
    build_provider = provider_factory.create
    received_options = []

    async def build(config, **kwargs):
        if config.channel == "self":
            received_options.append(config.config.provider_options["extra"])
        return await build_provider(config, **kwargs)

    monkeypatch.setattr(provider_factory, "create", build)
    monkeypatch.setattr(
        application_runtime, "SharedSTTProviderFactory", lambda **_: provider_factory
    )
    compose_self = application_runtime.CaptureOwnerFactory.compose_self

    async def source_factory(_config):
        return _Source()

    async def run_audio_loop(**_kwargs):
        await asyncio.Event().wait()

    def synthetic_capture(factory, *args, **kwargs):
        owner = compose_self(factory, *args, **kwargs)
        owner._admission = _Admission()
        owner._source_factory = source_factory
        owner._vad_factory = lambda _config: object()
        owner._run_audio_loop = run_audio_loop
        return owner

    monkeypatch.setattr(application_runtime.CaptureOwnerFactory, "compose_self", synthetic_capture)
    app, _presentation = create()
    await app.start()
    if talk_enabled:
        opened = await operation(
            app, "capture.set", {"channel": "self", "enabled": True}, "talk-before-preset"
        )
        assert opened["status"] == "applied"
        assert received_options[-1] == {"temperature": 0.1}
    prior_options = list(received_options)
    before = (await app.control().query("capture.channels", {}))["channels"]
    current = app.compatibility_settings()
    next_stt = replace(
        current.intent.stt, custom=replace(original_stt.custom, extra={"temperature": 0.4})
    )
    candidate = replace(current, intent=replace(current.intent, stt=next_stt))

    outcome = await app.apply_preset_candidate(candidate)
    assert outcome.saved and outcome.applied
    assert app.preset_runtime_converged(candidate)
    after = (await app.control().query("capture.channels", {}))["channels"]
    assert after["self"]["desired_active"] is talk_enabled
    assert after["self"]["effective_active"] is talk_enabled
    assert after["peer"] == before["peer"]
    if not talk_enabled:
        assert received_options == prior_options
        opened = await operation(
            app, "capture.set", {"channel": "self", "enabled": True}, "talk-after-preset"
        )
        assert opened["status"] == "applied"
    assert received_options[-1] == {"temperature": 0.4}


@pytest.mark.asyncio
async def test_preset_switches_active_captures_between_recognition_and_direct_voice(
    composed, monkeypatch
):
    path, _http, create = composed
    seed = load_vnext_settings(path).settings
    store = create_secret_store(seed.intent.secrets, config_path=path)
    store.set("gemini_api_key", "synthetic-gemini-key")
    store.set("soniox_api_key", "synthetic-soniox-key")
    monkeypatch.setattr(
        application_runtime, "SharedSTTProviderFactory", lambda **_: _ScopedProviderFactory()
    )

    async def source_factory(*_args):
        return _Source()

    async def run_audio_loop(**_kwargs):
        await asyncio.Event().wait()

    def synthetic(compose, admission):
        def build(factory, *args, **kwargs):
            owner = compose(factory, *args, **kwargs)
            owner._admission = admission
            owner._source_factory = source_factory
            owner._vad_factory = lambda _config: object()
            owner._run_audio_loop = run_audio_loop
            if hasattr(owner, "_target_resolver"):
                owner._target_resolver = _PeerTargetResolver()
            return owner

        return build

    factory = application_runtime.CaptureOwnerFactory
    monkeypatch.setattr(factory, "compose_self", synthetic(factory.compose_self, _Admission()))
    monkeypatch.setattr(factory, "compose_peer", synthetic(factory.compose_peer, _PeerAdmission()))
    app, _presentation = create()
    await app.start()
    for index, (command, arguments) in enumerate(
        (
            ("presets.save", {"slot": 1}),
            ("translation.set", {"enabled": True}),
            ("capture.set", {"channel": "self", "enabled": True}),
            ("capture.set", {"channel": "peer", "enabled": True, "accept_terms": True}),
        )
    ):
        result = await operation(app, command, arguments, f"prepare-{index}")
        assert result["status"] == ("noop" if command == "presets.save" else "applied"), result
    recognition = app.compatibility_settings()
    direct_route = "gemini-4-live-translate"
    direct = replace(
        recognition,
        intent=replace(
            recognition.intent,
            translation=replace(
                recognition.intent.translation,
                self_voice_route=direct_route,
                peer_voice_route=direct_route,
            ),
        ),
    )
    voice = app.control().pipeline.direct_voice

    async def assert_active(provider, *, voice_active):
        status = await app.control().query("app.status", {})
        assert status["translation_enabled"] is True
        for name in ("self", "peer"):
            channel = status["channels"][name]
            assert channel["desired_active"] and channel["effective_active"]
            assert channel["capture_attached_provider"] == provider
            assert voice.active(name) is voice_active

    await assert_active("soniox", voice_active=False)
    outcome = await app.apply_preset_candidate(direct)
    assert outcome.saved and outcome.applied
    assert app.preset_runtime_converged(direct)
    await assert_active(direct_route, voice_active=True)

    restored = await operation(app, "presets.apply", {"selector": 1}, "restore-recognition")
    assert restored["status"] == "applied"
    await assert_active("soniox", voice_active=False)
    saved = load_vnext_settings(path).settings.intent.translation
    assert saved.self_voice_route == saved.peer_voice_route == "asr_llm"


@pytest.mark.asyncio
async def test_leaving_direct_voice_by_preset_clears_its_missing_key_notice(composed, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    path, _http, create = composed
    seed = load_vnext_settings(path).settings
    create_secret_store(seed.intent.secrets, config_path=path).set("soniox_api_key", "synthetic")
    app, presentation = create()
    await app.start()
    saved = await operation(app, "presets.save", {"slot": 1}, "save-recognition")
    assert saved["status"] == "noop"
    routed = await operation(
        app,
        "settings.apply",
        {"changes": {"translation.self_voice_route": "gemini-4-live-translate"}},
        "direct-without-key",
    )
    assert routed["status"] == "applied"
    assert presentation.projections["translation_needs_key"] is True

    restored = await operation(app, "presets.apply", {"selector": 1}, "restore-recognition")
    assert restored["status"] == "applied"
    assert presentation.projections["translation_needs_key"] is False


@pytest.mark.asyncio
async def test_preset_does_not_attach_superseded_route_after_retirement(composed, monkeypatch):
    path, http, create = composed
    app, presentation = create()
    await app.start()
    assert (await operation(app, "translation.set", {"enabled": True}, "enable-before-race"))[
        "status"
    ] == "applied"
    control = app.control()
    current = control.settings.require_committed()
    candidate = _local_preset_candidate(current)
    runtime = control.pipeline.llm_runtime
    retired = asyncio.Event()
    release = asyncio.Event()
    replace_provider = runtime.replace_provider

    async def hold_retirement(provider, *, start):
        previous = await replace_provider(provider, start=start)
        if provider is None:
            retired.set()
            await release.wait()
        return previous

    monkeypatch.setattr(runtime, "replace_provider", hold_retirement)
    factory = wiring_provider_runtime.create_translation_backend

    def build_backend(**kwargs):
        assert kwargs["translation_model"] != "local_llm"
        return factory(**kwargs)

    monkeypatch.setattr(wiring_provider_runtime, "create_translation_backend", build_backend)
    pending = asyncio.create_task(app.apply_preset_candidate(candidate))
    try:
        await asyncio.wait_for(retired.wait(), timeout=1)
        admitted = control.settings.require_committed()
        assert admitted.intent.translation.model == "local_llm"
        control.settings.commit_delta(admitted, index_settings(admitted))
    finally:
        release.set()
        outcome = await pending

    assert outcome.saved and not outcome.applied
    assert outcome.transaction is not None
    assert outcome.transaction.status == "settings_commit_success_runtime_interrupted"
    assert load_vnext_settings(path).settings.intent.translation.model == "index_translate_35b"
    assert not app.state().translation_runtime_ready
    assert not app.preset_runtime_converged(app.compatibility_settings())
    recovered = await app.apply_preset_candidate(app.compatibility_settings())
    assert recovered.saved and recovered.applied
    submitted = await operation(app, "text.submit", {"text": "after the race"}, "post-race-text")
    assert submitted["status"] == "applied"
    await wait_until(lambda: presentation.dashboard.translation == "Synthetic translation")
    assert "after the race" in http.text_requests[-1][3]["messages"][1]["content"]


@pytest.mark.asyncio
async def test_provider_only_edit_keeps_languages_saved_by_interrupted_preset(
    composed, monkeypatch
):
    path, http, create = composed
    provider_factory = _ScopedProviderFactory()
    monkeypatch.setattr(
        application_runtime, "SharedSTTProviderFactory", lambda **_: provider_factory
    )
    app, presentation = create()
    await app.start()
    assert (await operation(app, "translation.set", {"enabled": True}, "enable-before-interrupt"))[
        "status"
    ] == "applied"
    current = app.compatibility_settings()
    candidate = _local_preset_candidate(current)
    candidate = replace(
        candidate,
        intent=replace(
            candidate.intent,
            languages=replace(candidate.intent.languages, target_language="ja"),
        ),
    )
    pipeline = app.control().pipeline
    ready_before = pipeline.translation_runtime_configuration.snapshot().value.target_language
    assert ready_before != "ja"
    replace_provider = pipeline.llm_runtime.replace_provider

    async def interrupt_retirement(provider, *, start):
        if provider is None:
            raise asyncio.CancelledError
        return await replace_provider(provider, start=start)

    with monkeypatch.context() as patch:
        patch.setattr(pipeline.llm_runtime, "replace_provider", interrupt_retirement)
        interrupted = await app.apply_preset_candidate(candidate)
    assert interrupted.saved and not interrupted.applied
    assert interrupted.transaction.status == "settings_commit_success_runtime_interrupted"
    assert load_vnext_settings(path).settings.intent.languages.target_language == "ja"
    assert (
        pipeline.translation_runtime_configuration.snapshot().value.target_language == ready_before
    )

    changed = await operation(
        app,
        "settings.apply",
        {"changes": {"translation.model": "index_translate_35b"}},
        "ordinary-provider-edit",
    )
    assert changed["status"] == "applied"
    assert load_vnext_settings(path).settings.intent.languages.target_language == "ja"
    assert pipeline.translation_runtime_configuration.snapshot().value.target_language == "ja"
    assert (await operation(app, "text.submit", {"text": "show saved language"}, "show-language"))[
        "status"
    ] == "applied"
    await wait_until(lambda: presentation.dashboard.translation == "Synthetic translation")
    assert "Japanese" in http.text_requests[-1][3]["messages"][0]["content"]


@pytest.mark.asyncio
async def test_ready_preset_reconciles_retained_on_without_enabling_capture_or_auth(
    composed, monkeypatch
):
    path, http, create = composed
    initial = load_vnext_settings(path).settings
    state = replace(
        initial.state,
        github_star_prompt=replace(
            initial.state.github_star_prompt, translation_success_observed=True
        ),
    )
    path.write_text(json.dumps(to_dict(replace(initial, state=state))), encoding="utf-8")
    app, presentation = create()
    await app.start()
    monkeypatch.setenv("SONIOX_API_KEY", "synthetic-readiness-only")
    saved = await operation(app, "presets.save", {"slot": 1}, "save-ready-preset")
    assert saved["status"] == "noop"
    factory = wiring_provider_runtime.create_translation_backend

    def isolated_factory(**kwargs):
        if kwargs["translation_model"] == "local_llm":
            raise RuntimeError("synthetic selected provider unavailable")
        return factory(**kwargs)

    async def unexpected_auth(*_args, **_kwargs):
        raise AssertionError("preset recovery must not invoke managed authorization")

    monkeypatch.setattr(wiring_provider_runtime, "create_translation_backend", isolated_factory)
    monkeypatch.setattr(app._input_runtime.translation, "managed_prepare", unexpected_auth)
    selected = await operation(
        app,
        "settings.apply",
        {"changes": {"translation.model": "local_llm"}},
        "select-unavailable-route",
    )
    assert selected["status"] == "degraded"
    failed_enable = await operation(app, "translation.set", {"enabled": True}, "retain-on")
    assert failed_enable["status"] == "failed"
    assert not app.state().translation_enabled
    before = (await app.control().query("capture.channels", {}))["channels"]
    consent = app.compatibility_settings().state.peer_translation

    applied = await operation(app, "presets.apply", {"selector": 1}, "recover-retained-on")
    assert (applied["status"], applied.get("runtime_converged")) == ("applied", True)
    assert app.state().translation_enabled and app.state().translation_runtime_ready
    assert (await app.control().query("capture.channels", {}))["channels"] == before
    assert app.compatibility_settings().state.peer_translation == consent
    assert (await operation(app, "text.submit", {"text": "retained on"}, "recovered-text"))[
        "status"
    ] == "applied"
    await wait_until(lambda: presentation.dashboard.translation == "Synthetic translation")
    await asyncio.wait_for(app.control().pipeline.translation_turns.wait_for_idle(), timeout=2)
    assert "retained on" in http.text_requests[-1][3]["messages"][1]["content"]
    committed = path.read_bytes()
    generation = app.control().pipeline.llm_runtime.generation
    repeat = await operation(app, "presets.apply", {"selector": 1}, "retained-on-noop")
    assert repeat["status"] == "noop", repeat.get("error")
    assert repeat["runtime_converged"]
    assert path.read_bytes() == committed
    assert app.control().pipeline.llm_runtime.generation == generation


@pytest.mark.asyncio
async def test_authorized_managed_enable_refreshes_binding_after_identity_advances(
    composed, monkeypatch
):
    path, _http, create = composed
    seed = load_vnext_settings(path).settings
    seed = replace(
        seed,
        intent=replace(
            seed.intent,
            translation=replace(
                seed.intent.translation,
                model="gemma4_26b_31b",
                connection="managed",
                openrouter_selected_source="managed",
            ),
        ),
    )
    path.write_text(json.dumps(to_dict(seed)), encoding="utf-8")
    prepared = []
    bindings = []

    async def prepare(adapter, allow_authorization=True):
        prepared.append(allow_authorization)
        if not allow_authorization:
            return ManagedTranslationPreparation(ready=False)
        identity = CanonicalManagedIdentityStateAdapter(adapter.settings)
        identity.active_managed_credential_ref = "synthetic-confirmed-credential"
        identity.release_token = None
        identity.persist()
        return ManagedTranslationPreparation(ready=True)

    class AuthorizedBackend(TranslationBackend):
        async def translate(self, request: TranslationBackendRequest) -> Translation:
            return Translation(request.utterance_id, f"confirmed: {request.text}")

        async def close(self) -> None:
            pass

    def build_backend(**_kwargs):
        identity = control.settings.require_committed().state.managed_connection
        ref = identity.active_managed_credential_ref
        bindings.append(ref)
        return _PresetLocalBackend() if ref is None else AuthorizedBackend()

    async def no_founder_route(_owner):
        return False

    monkeypatch.setattr(ManagedUsageOwner, "should_route_to_founder_letter", no_founder_route)
    monkeypatch.setattr(ManagedTranslationRuntimeAdapter, "prepare", prepare)
    monkeypatch.setattr(wiring_runtime_pipeline, "create_translation_backend", build_backend)
    monkeypatch.setattr(wiring_provider_runtime, "create_translation_backend", build_backend)
    app, presentation = create()
    control = app.control()
    await app.start()
    assert app.compatibility_settings().intent.translation.connection == "managed"
    assert app._managed.managed.release.service is not None
    translation = app._input_runtime.translation
    state = translation.state_provider()
    assert state.managed_selected and state.managed_release_service_available, state
    refused = await operation(app, "translation.set", {"enabled": True}, "refused")
    assert refused["status"] == "action_required"
    assert not app.state().translation_enabled
    assert bindings == [None] and prepared == [False]

    assert await app.set_translation_enabled(True, allow_authorization=True)
    assert app.state().translation_enabled and app.state().translation_runtime_ready
    assert bindings == [None, "synthetic-confirmed-credential"] and prepared == [False, True]
    assert (await operation(app, "text.submit", {"text": "authorized route"}, "managed-text"))[
        "status"
    ] == "applied"
    await wait_until(lambda: presentation.dashboard.translation == "confirmed: authorized route")
