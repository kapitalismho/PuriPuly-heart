from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from puripuly_heart.app.wiring import wiring_provider_runtime
from puripuly_heart.app.wiring.wiring_secrets_factory import create_secret_store
from puripuly_heart.composition import application_runtime
from puripuly_heart.config.settings_vnext.facade import load_vnext_settings
from puripuly_heart.config.settings_vnext.serialization import to_dict
from puripuly_heart.core.http_extensions import http_extension_secret_key
from puripuly_heart.providers.extensions.http_extension_backend import (
    HttpExtensionTranslationBackend,
)
from tests.app import test_index_translation_composed as harness
from tests.app.test_stt_provider_apply_vertical import _ScopedProviderFactory

composed = harness.composed
operation = harness.operation
wait_until = harness.wait_until


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["retirement", "publication"])
async def test_preset_cannot_publish_same_id_extension_changed_during_activation(
    composed, monkeypatch, phase
):
    path, http, create = composed
    extension_id = "pinned-route"
    extension_file = path.parent / "extensions" / "bound.json"
    extension_file.parent.mkdir()
    approved_url = "https://approved.invalid/translate"
    other_url = "https://replacement.invalid/translate"
    definition = {
        "schema_version": 1,
        "id": extension_id,
        "name": "Synthetic bound route",
        "headers": {"Authorization": "Bearer {{secret:token}}"},
        "url": approved_url,
        "request": {
            "body": {"type": "json", "value": {"text": "{{text}}"}},
        },
        "response": {"type": "text"},
        "secrets": [{"id": "token", "label": "Test key"}],
    }
    extension_file.write_text(json.dumps(definition), encoding="utf-8")
    seed = load_vnext_settings(path).settings
    seed = replace(
        seed,
        intent=replace(
            seed.intent,
            translation=replace(
                seed.intent.translation,
                model="custom_http",
                connection="custom_http",
                http_extension_id=extension_id,
            ),
        ),
        state=replace(
            seed.state,
            github_star_prompt=replace(
                seed.state.github_star_prompt, translation_success_observed=True
            ),
        ),
    )
    path.write_text(json.dumps(to_dict(seed)), encoding="utf-8")
    credential = "synthetic-route-credential"
    create_secret_store(seed.intent.secrets, config_path=path).set(
        http_extension_secret_key(extension_id, "token"), credential
    )
    monkeypatch.setenv("SONIOX_API_KEY", "synthetic-readiness-only")
    asr = _ScopedProviderFactory()
    monkeypatch.setattr(application_runtime, "SharedSTTProviderFactory", lambda **_: asr)
    requests = []
    constructed = []
    factory = wiring_provider_runtime.create_translation_backend

    async def respond(request):
        requests.append((str(request.url), request.headers.get("Authorization"), request.content))
        return httpx.Response(200, text="Approved synthetic output")

    def build_backend(**kwargs):
        backend = factory(**kwargs)
        if isinstance(backend, HttpExtensionTranslationBackend):
            backend.client_factory = lambda **kwargs: httpx.AsyncClient(
                transport=httpx.MockTransport(respond), **kwargs
            )
            constructed.append(backend)
        return backend

    monkeypatch.setattr(wiring_provider_runtime, "create_translation_backend", build_backend)
    app, presentation = create()
    await app.start()
    saved = await operation(app, "presets.save", {"slot": 1}, "bind-approved-extension")
    assert saved["status"] == "applied"
    switched = await operation(
        app,
        "settings.apply",
        {"changes": {"translation.model": "index_translate_35b"}},
        "select-index-before-race",
    )
    assert switched["status"] == "applied"
    enabled = await operation(app, "translation.set", {"enabled": True}, "start-index-before-race")
    assert enabled["status"] == "applied"
    control = app.control()
    slot = (await control.query("presets.inspect", {}))["slots"][0]
    assert slot["state"] == "modified", slot["reasons"]
    runtime = control.pipeline.llm_runtime
    old = runtime.provider
    assert old is not None
    entered, release = asyncio.Event(), asyncio.Event()
    registry = app.http_extension_registry()
    if phase == "retirement":
        close = type(old).close

        async def hold_retirement(provider):
            if provider is old:
                entered.set()
                await release.wait()
            await close(provider)

        monkeypatch.setattr(type(old), "close", hold_retirement)
    else:
        cancel_event_task = runtime._cancel_event_task

        async def hold_publication():
            await cancel_event_task()
            if runtime.provider is None and not release.is_set():
                entered.set()
                await release.wait()

        monkeypatch.setattr(runtime, "_cancel_event_task", hold_publication)

    pending = await control.submit("presets.apply", {"selector": 1}, request_id="activation-race")
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        assert load_vnext_settings(path).settings.intent.translation.model == "custom_http"
        assert runtime.provider is None
        extension_file.write_text(json.dumps({**definition, "url": other_url}), encoding="utf-8")
        registry.reload()
    finally:
        release.set()
        receipt = await control.wait(pending["operation_id"], timeout=5)
        if not entered.is_set():
            pytest.fail(f"Activation did not reach the {phase} seam: {receipt['status']}")

    assert receipt["terminal"] and receipt["status"] == "degraded", receipt.get("error")
    assert receipt["saved"] and not receipt["runtime_converged"]
    assert receipt["error"]["code"] == "configuration_unavailable"
    assert receipt["transaction"]["status"] == "settings_commit_success_runtime_degraded"
    assert receipt["transaction"]["diagnostics"]["code"] == "preset_http_extension_changed"
    assert runtime.provider is None and not app.state().translation_runtime_ready
    await operation(app, "text.submit", {"text": "blocked"}, "no-extension-delivery")
    assert requests == [] and http.requests == []
    if phase == "publication":
        assert len(constructed) == 1
        assert constructed[0].extension.url == approved_url
        assert constructed[0]._closed
    else:
        assert constructed == []

    extension_file.write_text(json.dumps(definition), encoding="utf-8")
    registry.reload()
    restored = await operation(app, "presets.apply", {"selector": 1}, "restore-approved-extension")
    assert restored["status"] == "applied" and restored["runtime_converged"]
    sent = await operation(app, "text.submit", {"text": "approved text"}, "approved-extension-text")
    assert sent["status"] == "applied"
    await wait_until(lambda: presentation.dashboard.translation == "Approved synthetic output")
    assert [(url, key, json.loads(body)) for url, key, body in requests] == [
        (approved_url, f"Bearer {credential}", {"text": "approved text"}),
    ]
    generation = runtime.generation
    reapplied = await operation(app, "presets.apply", {"selector": 1}, "noop-approved-extension")
    assert reapplied["status"] == "noop" and reapplied["runtime_converged"]
    assert runtime.generation == generation

    extension_file.write_text(json.dumps({**definition, "url": other_url}), encoding="utf-8")
    registry.reload()
    switched = await operation(
        app,
        "settings.apply",
        {"changes": {"translation.model": "index_translate_35b"}},
        "ordinary-switch-away-from-extension",
    )
    assert switched["status"] == "applied", switched.get("error")
    edited = await operation(
        app,
        "settings.apply",
        {
            "changes": {
                "translation.model": "custom_http",
                "translation.http_extension_id": extension_id,
            }
        },
        "apply-current-editable-extension",
    )
    assert edited["status"] == "applied", edited.get("error")
    assert runtime.provider.extension.url == other_url
    sent = await operation(app, "text.submit", {"text": "ordinary edit"}, "ordinary-extension-text")
    assert sent["status"] == "applied"
    await wait_until(lambda: len(requests) == 2)
    assert (requests[1][0], requests[1][1], json.loads(requests[1][2])) == (
        other_url,
        f"Bearer {credential}",
        {"text": "ordinary edit"},
    )
