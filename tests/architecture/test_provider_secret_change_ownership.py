from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest
from deepgram.listen.v1.socket_client import AsyncV1SocketClient

from puripuly_heart.app.wiring.wiring_local_asr_provider_runtime import SharedSTTProviderFactory
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.local_asr.local_asr_provider_runtime import ProviderRuntimeBuildRequest
from puripuly_heart.core.messages import TRANSACTION_STATUS_SETTINGS_COMMIT_FAILED_SECRET_RESTORED
from puripuly_heart.core.runtime.local_asr_provider_runtime import LocalASRProviderRuntimeOwner
from puripuly_heart.providers.stt import sdk_network
from puripuly_heart.providers.stt.deepgram import DeepgramRealtimeSTTBackend
from puripuly_heart.providers.stt.elevenlabs_scribe import ElevenLabsScribeSTTBackend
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
from tests.providers.test_deepgram_reuse import _InstalledSdkWire

_KEY = "deepgram_api_key"


@pytest.fixture
async def credential_runtime(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    store = MemorySecretStore({_KEY: "first"})
    settings = _provider_settings_owner(tmp_path / "settings.json", store)
    factory = SharedSTTProviderFactory(store, FakeClock(), 300, None)
    settings.secret_binding = factory.stt_credentials
    runtime = LocalASRProviderRuntimeOwner(
        provider_factory=factory,
        gpu_runtime_factory=FakeGpuRuntimeFactory(),
        provisioning=FakeProvisioningPort(),
    )
    await runtime.start()
    try:
        yield runtime, settings, store
    finally:
        await runtime.close()


@asynccontextmanager
async def _rejected_save(monkeypatch, settings, store, value):
    saved = store.get(_KEY)
    entered, release, expired = (threading.Event() for _ in range(3))

    def fail_persist(_path, _settings):
        entered.set()
        if not release.wait(5):
            expired.set()
        raise OSError("controlled settings save failure")

    with monkeypatch.context() as patch:
        patch.setattr(settings.settings.persistence, "persist", fail_persist)
        save = asyncio.create_task(settings.change_secret(_KEY, value))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            assert store.get(_KEY) == (value or None)
            yield
        finally:
            release.set()
            committed = await save
    assert not expired.is_set()
    assert not committed
    status = settings.results.current.status
    assert status == TRANSACTION_STATUS_SETTINGS_COMMIT_FAILED_SECRET_RESTORED
    assert store.get(_KEY) == saved


async def _open_ordinary_session(engine):
    session = await engine.session_factory(engine.probe_settings, "ordinary")
    await session.close()


def _rolling_request(channel, members=("deepgram",)):
    return ProviderRuntimeBuildRequest(
        config=replace(
            _resolved_config(channel, "rolling_free"),
            provider_options={"members": members},
        ),
        recognition_projection="scoped",
        provider_signature=("rolling_free",),
        runtime_signature=(channel,),
    )


async def _open_private_command(runtime, request, epoch):
    async with runtime.isolated_recognition_provider(
        "self", request, revoke_command=pytest.fail
    ) as (private, _):
        session = await private.command_session_factory(private.probe_settings, epoch)
        await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("retained_self", [True, False], ids=["retained-self", "cold-first-bind"])
async def test_cold_peer_during_rejected_secret_save_uses_only_committed_credentials(
    credential_runtime, monkeypatch, retained_self
) -> None:
    runtime, settings, store = credential_runtime
    opened = []

    async def connect(backend, *, projection):
        opened.append((backend.stream_label, await backend.resolve_api_key()))
        return _TerminalBatchSession()

    monkeypatch.setattr(DeepgramRealtimeSTTBackend, "open_session", connect)
    self_request = _rolling_request("self")
    original = None
    if retained_self:
        assert (await runtime.replace_provider(self_request, start=True)).status == "applied"
        original = runtime.current_provider("self")
    async with _rejected_save(monkeypatch, settings, store, "second"):
        async with runtime.isolated_recognition_provider("peer", _rolling_request("peer")) as (
            peer,
            _,
        ):
            session, member = await peer.probe_session_factory(peer.probe_settings, "probe")
            assert member == "deepgram"
            await session.close()
        assert runtime.current_provider("peer") is None
        assert opened == [("peer", "first")]
    if original is None:
        assert (await runtime.replace_provider(self_request, start=True)).status == "applied"
        original = runtime.current_provider("self")
    await _open_ordinary_session(original)
    assert await settings.change_secret(_KEY, "second")
    assert runtime.current_provider("self") is original
    await _open_ordinary_session(original)
    assert opened == [("peer", "first"), ("self", "first"), ("self", "second")]


def _direct_request(channel):
    return ProviderRuntimeBuildRequest(
        config=_resolved_config(channel, "deepgram"),
        recognition_projection="scoped",
        provider_signature=("deepgram",),
        runtime_signature=(channel,),
    )


@pytest.fixture
def deepgram_handshakes(monkeypatch):
    handshakes = []

    @asynccontextmanager
    async def connect(key, **_options):
        handshakes.append(key)
        wire = _InstalledSdkWire()
        try:
            yield AsyncV1SocketClient(websocket=wire)
        finally:
            await wire.close()

    monkeypatch.setattr(sdk_network, "deepgram_listen_connect", connect)
    return handshakes


@pytest.mark.asyncio
async def test_private_rolling_command_handshake_uses_only_committed_keys(
    credential_runtime, deepgram_handshakes, monkeypatch
) -> None:
    runtime, settings, store = credential_runtime
    request = _rolling_request("self")

    async with _rejected_save(monkeypatch, settings, store, "staged"):
        await _open_private_command(runtime, request, "while-staged")
        assert deepgram_handshakes == ["first"]
    assert await settings.change_secret(_KEY, "committed")
    await _open_private_command(runtime, request, "after-commit")
    assert deepgram_handshakes == ["first", "committed"]
    assert runtime.current_provider("self") is None


@pytest.mark.asyncio
async def test_private_rolling_command_can_open_and_close_without_reading_unused_fallback(
    credential_runtime, monkeypatch
) -> None:
    runtime, _, store = credential_runtime
    store.set("elevenlabs_scribe_api_key", "available")
    get = store.get
    opened, fallback_reads = [], []

    def unavailable_fallback(key):
        if key == _KEY:
            fallback_reads.append(key)
            raise OSError("fallback vault unavailable")
        return get(key)

    async def connect(backend, *, projection):
        opened.append((backend.api_key, projection.command))
        return _TerminalBatchSession()

    monkeypatch.setattr(store, "get", unavailable_fallback)
    monkeypatch.setattr(ElevenLabsScribeSTTBackend, "open_session", connect)
    request = _rolling_request("self", ("elevenlabs_scribe", "deepgram"))
    await _open_private_command(runtime, request, "primary-only")
    assert opened == [("available", True)] and not fallback_reads


@pytest.fixture
async def prepared_direct_self(credential_runtime, deepgram_handshakes):
    runtime, _, _ = credential_runtime
    result = await runtime.replace_provider(_direct_request("self"), start=True)
    assert result.status == "applied"
    return runtime.current_provider("self"), deepgram_handshakes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pending", "with_only_env"),
    [("second", False), ("", False), ("second", True)],
    ids=["replace", "delete", "first-stored-key"],
)
async def test_direct_deepgram_uses_saved_key_during_and_after_compensated_edit(
    credential_runtime, prepared_direct_self, monkeypatch, pending, with_only_env
) -> None:
    runtime, settings, store = credential_runtime
    original, handshakes = prepared_direct_self
    expected = "first"
    if with_only_env:
        expected = "fallback"
        store.delete(_KEY)
        monkeypatch.setenv("DEEPGRAM_API_KEY", expected)
    async with _rejected_save(monkeypatch, settings, store, pending):
        await _open_ordinary_session(original)
        async with runtime.isolated_recognition_provider("peer", _direct_request("peer")) as (
            peer,
            _,
        ):
            session, _member = await peer.probe_session_factory(peer.probe_settings, "probe")
            await session.close()
        assert handshakes == [expected, expected]
    assert runtime.current_provider("self") is original
    await _open_ordinary_session(original)
    assert handshakes == [expected, expected, expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_fallback", [True, False], ids=["fallback", "no-fallback"])
async def test_committed_direct_deepgram_edits_apply_on_next_connection_without_replacement(
    credential_runtime, prepared_direct_self, monkeypatch, with_fallback
) -> None:
    runtime, settings, store = credential_runtime
    original, handshakes = prepared_direct_self
    if with_fallback:
        monkeypatch.setenv("DEEPGRAM_API_KEY", "fallback")
    assert await settings.change_secret(_KEY, "second")
    assert runtime.current_provider("self") is original
    await _open_ordinary_session(original)
    assert handshakes == ["second"]

    assert await settings.change_secret(_KEY, "")
    assert runtime.current_provider("self") is original
    if with_fallback:
        await _open_ordinary_session(original)
        assert handshakes == ["second", "fallback"]
    else:
        with pytest.raises(ValueError, match="Missing secret"):
            await _open_ordinary_session(original)
        assert handshakes == ["second"]

    monkeypatch.setenv("DEEPGRAM_API_KEY", "later-fallback")
    await _open_ordinary_session(original)
    assert handshakes[-1] == "later-fallback"

    store.set(_KEY, "externally-saved")
    await _open_ordinary_session(original)
    assert handshakes[-1] == "externally-saved"


@pytest.mark.asyncio
@pytest.mark.parametrize("private", [False, True], ids=["retained-direct", "private-rolling"])
async def test_deepgram_handshake_discards_a_vault_read_that_spanned_a_compensated_edit(
    credential_runtime, prepared_direct_self, monkeypatch, private
) -> None:
    runtime, settings, store = credential_runtime
    original, handshakes = prepared_direct_self
    began, sample, sampled, release = (threading.Event() for _ in range(4))
    get = store.get
    captured = []

    def read_secret(key):
        if key != _KEY or began.is_set():
            return get(key)
        began.set()
        assert sample.wait(5)
        value = get(key)
        captured.append(value)
        sampled.set()
        assert release.wait(5)
        return value

    monkeypatch.setattr(store, "get", read_secret)
    opening = asyncio.create_task(
        _open_private_command(runtime, _rolling_request("self"), "overlapping-edit")
        if private
        else _open_ordinary_session(original)
    )
    try:
        assert await asyncio.to_thread(began.wait, 3)
        async with _rejected_save(monkeypatch, settings, store, "second"):
            sample.set()
            assert await asyncio.to_thread(sampled.wait, 3)
            assert captured == ["second"]
    finally:
        sample.set()
        release.set()
        await opening
    assert handshakes == ["first"]
