from __future__ import annotations

import asyncio
import threading
from dataclasses import replace

import pytest

from puripuly_heart.app.wiring.wiring_local_asr_provider_runtime import SharedSTTProviderFactory
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.local_asr.local_asr_provider_runtime import ProviderRuntimeBuildRequest
from puripuly_heart.core.messages import TRANSACTION_STATUS_SETTINGS_COMMIT_FAILED_SECRET_RESTORED
from puripuly_heart.core.runtime.local_asr_provider_runtime import LocalASRProviderRuntimeOwner
from puripuly_heart.providers.stt.deepgram import DeepgramRealtimeSTTBackend
from tests.app.test_canonical_settings_persistence import (
    MemorySecretStore,
    _provider_settings_owner,
)
from tests.app.test_wiring_local_asr_provider_runtime import _TerminalBatchSession
from tests.core.runtime.test_local_asr_provider_runtime import (
    FakeGpuRuntimeFactory,
    FakeProvisioningPort,
    _resolved_config,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("retained_self", [True, False], ids=["retained-self", "cold-first-bind"])
async def test_cold_peer_during_rejected_secret_save_uses_only_committed_credentials(
    tmp_path, monkeypatch, retained_self
) -> None:
    key = "deepgram_api_key"
    store = MemorySecretStore({key: "first"})
    settings = _provider_settings_owner(tmp_path / "settings.json", store)
    factory = SharedSTTProviderFactory(store, FakeClock(), 300, None)
    settings.secret_binding = factory.rolling_credentials
    runtime = LocalASRProviderRuntimeOwner(
        provider_factory=factory,
        gpu_runtime_factory=FakeGpuRuntimeFactory(),
        provisioning=FakeProvisioningPort(),
    )
    opened = []
    entered, release = threading.Event(), threading.Event()

    def fail_persist(_path, _settings):
        entered.set()
        assert release.wait(5)
        raise OSError("controlled settings save failure")

    async def connect(backend, *, projection):
        opened.append((backend.stream_label, await backend.resolve_api_key()))
        return _TerminalBatchSession()

    def request(channel):
        return ProviderRuntimeBuildRequest(
            config=replace(
                _resolved_config(channel, "rolling_free"),
                provider_options={"members": ("deepgram",)},
            ),
            recognition_projection="scoped",
            provider_signature=("rolling_free",),
            runtime_signature=(channel,),
        )

    async def open_self(engine):
        session = await engine.session_factory(engine.probe_settings, "ordinary")
        await session.close()

    monkeypatch.setattr(DeepgramRealtimeSTTBackend, "open_session", connect)
    await runtime.start()
    try:
        original = None
        if retained_self:
            assert (await runtime.replace_provider(request("self"), start=True)).status == "applied"
            original = runtime.current_provider("self")
        with monkeypatch.context() as patch:
            patch.setattr(settings.settings.persistence, "persist", fail_persist)
            save = asyncio.create_task(settings.change_secret(key, "second"))
            try:
                assert await asyncio.to_thread(entered.wait, 3)
                assert store.get(key) == "second"
                async with runtime.recognition_probe_provider("peer", request("peer")) as (peer, _):
                    session, member = await peer.probe_session_factory(peer.probe_settings, "probe")
                    assert member == "deepgram"
                    await session.close()
                assert runtime.current_provider("peer") is None
                assert opened == [("peer", "first")]
            finally:
                release.set()
                committed = await save
        assert not committed
        status = settings.results.current.status
        assert status == TRANSACTION_STATUS_SETTINGS_COMMIT_FAILED_SECRET_RESTORED
        assert store.get(key) == "first"
        if original is None:
            assert (await runtime.replace_provider(request("self"), start=True)).status == "applied"
            original = runtime.current_provider("self")
        await open_self(original)
        assert await settings.change_secret(key, "second")
        assert runtime.current_provider("self") is original
        await open_self(original)
        assert opened == [("peer", "first"), ("self", "first"), ("self", "second")]
    finally:
        await runtime.close()
