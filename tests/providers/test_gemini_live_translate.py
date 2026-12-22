from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from puripuly_heart.core.runtime.direct_voice import (
    DirectVoiceChannel,
    DirectVoiceStartupCleanupError,
)
from puripuly_heart.providers.stt import gemini_live_translate, gemini_transcribe
from puripuly_heart.providers.stt.gemini_live_translate import GeminiLiveTranslateBackend
from puripuly_heart.providers.stt.genai_network import _LiveRedirectGuard
from tests.core.test_external_network import certificates as certificates
from tests.core.test_external_network import (
    isolated_network_environment as isolated_network_environment,
)
from tests.core.test_external_network import loopback_websocket_server


def test_startup_voice_wiring_does_not_load_the_google_sdk() -> None:
    code = (
        "import sys\n"
        "import puripuly_heart.app.wiring.wiring_direct_voice\n"
        "raise SystemExit('google.genai' in sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


@pytest.mark.parametrize(
    ("target", "wire_target", "target_name", "remote_close", "echo"),
    [
        ("zh-TW", "zh-Hant", "Chinese (Traditional)", False, True),
        ("zh-CN", "zh-Hans", "Chinese (Simplified)", True, False),
        ("pt", "pt-BR", "Portuguese", False, True),
    ],
)
async def test_live_translate_wire_delivers_independent_deltas_across_turn_complete(
    certificates, monkeypatch, target, wire_target, target_name, remote_close, echo
):
    root, _, contexts = certificates
    monkeypatch.setenv("SSL_CERT_FILE", str(root))
    messages = []
    requests = []
    clients = []
    received = asyncio.Queue()

    async def handler(ws):
        requests.append(ws.request)
        messages.append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"setupComplete": {}}))
        messages.append(json.loads(await ws.recv()))
        for content in (
            {"outputTranscription": {"text": "先"}},
            {"inputTranscription": {"text": "계속", "languageCode": "ko-KR", "finished": True}},
            {"turnComplete": True},
        ):
            await ws.send(json.dumps({"serverContent": content}))
        messages.append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"serverContent": {"outputTranscription": {"text": "後"}}}))
        if remote_close:
            await ws.close(code=1011, reason="synthetic private server detail")
        else:
            await ws.wait_closed()

    async with (
        asyncio.timeout(5),
        loopback_websocket_server(handler, ssl=contexts["valid"]) as server,
    ):
        create_client = gemini_transcribe._create_genai_client_sync
        url = f"https://localhost:{server.sockets[0].getsockname()[1]}"

        def loopback_client(api_key, options):
            options.base_url = url
            clients.extend((options.httpx_client, options.httpx_async_client))
            return create_client(api_key, options)

        monkeypatch.setattr(gemini_transcribe, "_create_genai_client_sync", loopback_client)
        backend = GeminiLiveTranslateBackend(api_key="test-live-translation-key")
        session = await backend.open_session(
            source_language="ko",
            target_language=target,
            echo_target_language=echo,
            on_source=lambda text, lang: received.put_nowait(("source", text, lang)),
            on_translation=lambda text: received.put_nowait(("translation", text)),
            on_error=lambda: received.put_nowait(("transport_failed",)),
        )
        try:
            await session.send_audio(b"\x01\x00")
            assert await received.get() == ("translation", "先")
            assert await received.get() == ("source", "계속", "ko-KR")
            await session.send_audio(b"\x02\x00")
            assert await received.get() == ("translation", "後")
            if remote_close:
                assert await received.get() == ("transport_failed",)
        finally:
            await session.close()
        assert received.empty()

    assert requests[0].headers["x-goog-api-key"] == "test-live-translation-key"
    assert requests[0].path == (
        "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
    )
    assert messages[0] == {
        "setup": {
            "model": "models/gemini-4-live-translate",
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "translationConfig": {
                    "targetLanguageCode": wire_target,
                    "echoTargetLanguage": echo,
                },
            },
            "systemInstruction": {
                "parts": [
                    {
                        "text": "The speaker is speaking Korean. "
                        f"Translate the Korean speech into {target_name}."
                    }
                ],
                "role": "user",
            },
            "inputAudioTranscription": {},
            "outputAudioTranscription": {},
        }
    }
    assert messages[1:] == [
        {"realtime_input": {"audio": {"data": data, "mime_type": "audio/pcm;rate=16000"}}}
        for data in ("AQA=", "AgA=")
    ]
    assert all(client.is_closed for client in clients)


@pytest.mark.parametrize("stage", ["handshake", "client"])
async def test_failed_setup_releases_fresh_speech_only_after_old_client_cleanup(
    certificates, monkeypatch, stage
):
    root, _, contexts = certificates
    monkeypatch.setenv("SSL_CERT_FILE", str(root))
    cleanup_started, release = asyncio.Event(), asyncio.Event()
    openings = []
    failures = []
    failed_transports = []
    loop = asyncio.get_running_loop()
    packets = {target: asyncio.Queue() for target in ("en", "ja")}
    real_closers = gemini_live_translate._live_resource_closers

    def hold_first_cleanup(resources):
        close, *remaining = real_closers(resources)

        async def held_close():
            if not cleanup_started.is_set():
                cleanup_started.set()
                await release.wait()
            await close()

        return held_close, *remaining

    async def handler(ws):
        setup = json.loads(await ws.recv())["setup"]
        target = setup["generationConfig"]["translationConfig"]["targetLanguageCode"]
        openings.append(target)
        if stage == "handshake" and target == "en" and openings.count("en") == 1:
            await ws.close(code=1011)
            return
        await ws.send(json.dumps({"setupComplete": {}}))
        async for packet in ws:
            packets[target].put_nowait(json.loads(packet)["realtime_input"]["audio"]["data"])

    async def publish(_snapshot):
        pytest.fail("received a caption without a transcription")

    def open_session(*, target_language, **kwargs):
        return GeminiLiveTranslateBackend(api_key=target_language).open_session(
            target_language=target_language, **kwargs
        )

    if stage == "handshake":
        monkeypatch.setattr(gemini_live_translate, "_live_resource_closers", hold_first_cleanup)
    async with (
        asyncio.timeout(5),
        loopback_websocket_server(handler, ssl=contexts["valid"]) as server,
    ):
        create_client = gemini_transcribe._create_genai_client_sync
        url = f"https://localhost:{server.sockets[0].getsockname()[1]}"

        def loopback_client(api_key, options):
            if stage == "client" and api_key == "en" and not failed_transports:
                failed_transports.extend((options.httpx_client, options.httpx_async_client))
                close = options.httpx_client.close

                def held_close():
                    loop.call_soon_threadsafe(cleanup_started.set)
                    asyncio.run_coroutine_threadsafe(release.wait(), loop).result(3)
                    close()

                options.httpx_client.close = held_close
                raise OSError("synthetic client construction failure")
            options.base_url = url
            return create_client(api_key, options)

        monkeypatch.setattr(gemini_transcribe, "_create_genai_client_sync", loopback_client)
        channel = DirectVoiceChannel(
            channel="self",
            source_language="ko",
            target_languages=("en", "ja"),
            open_session=open_session,
            publish=publish,
            on_failure=lambda target, reason: failures.append((target, reason)),
        )
        try:
            channel.prepare()
            await cleanup_started.wait()
            failure_at_cleanup = failures.copy()
            channel.feed(b"\x01\x00", speech=True)
            channel.feed(b"\x02\x00", speech=False)
            assert [await packets["ja"].get(), await packets["ja"].get()] == ["AQA=", "AgA="]
            prior_opens = 1 if stage == "handshake" else 0
            assert openings.count("en") == prior_opens and packets["en"].empty()
            release.set()
            assert await asyncio.wait_for(packets["en"].get(), 1) == "AQA="
            assert await packets["en"].get() == "AgA="
            assert failure_at_cleanup == failures == [("en", "startup_failed")]
            assert openings.count("en") == prior_opens + 1 and openings.count("ja") == 1
            assert all(transport.is_closed for transport in failed_transports)
        finally:
            release.set()
            await channel.close()


@pytest.mark.parametrize("cancel_startup", [False, True])
async def test_socket_close_failure_retries_real_unreleased_connection(
    certificates, monkeypatch, cancel_startup
):
    root, _, contexts = certificates
    monkeypatch.setenv("SSL_CERT_FILE", str(root))
    setup_received = asyncio.Event()
    server_closed = asyncio.Event()
    close_attempts = []
    real_close = _LiveRedirectGuard.close
    failed_attempts = 2 if cancel_startup else 1

    async def fail_then_close(ws, *args, **kwargs):
        close_attempts.append(ws)
        if len(close_attempts) <= failed_attempts:
            raise OSError("private test close failure")
        await real_close(ws, *args, **kwargs)

    async def handler(ws):
        await ws.recv()
        if not cancel_startup:
            await ws.send(json.dumps({"setupComplete": {}}))
        setup_received.set()
        await ws.wait_closed()
        server_closed.set()

    monkeypatch.setattr(_LiveRedirectGuard, "close", fail_then_close)
    async with (
        asyncio.timeout(5),
        loopback_websocket_server(handler, ssl=contexts["valid"]) as server,
    ):
        create_client = gemini_transcribe._create_genai_client_sync
        url = f"https://localhost:{server.sockets[0].getsockname()[1]}"

        def loopback_client(api_key, options):
            options.base_url = url
            return create_client(api_key, options)

        monkeypatch.setattr(gemini_transcribe, "_create_genai_client_sync", loopback_client)
        task = asyncio.create_task(
            GeminiLiveTranslateBackend(api_key="synthetic").open_session(
                source_language="ko",
                target_language="en",
                echo_target_language=True,
                on_source=lambda *_: pytest.fail("retired input"),
                on_translation=lambda *_: pytest.fail("retired output"),
                on_error=lambda: pytest.fail("retired errors"),
            )
        )
        await setup_received.wait()
        if cancel_startup:
            task.cancel()
            with pytest.raises(DirectVoiceStartupCleanupError) as failure:
                await task
            retry = failure.value.retry_cleanup
        else:
            session = await task
            with pytest.raises(RuntimeError, match="Gemini Live Translate cleanup incomplete"):
                await session.close()
            retry = session.close

        assert len(close_attempts) == failed_attempts and not server_closed.is_set()
        await retry()
        await server_closed.wait()
        await retry()
    assert len(close_attempts) == failed_attempts + 1
    assert all(connection is close_attempts[0] for connection in close_attempts)


@pytest.mark.parametrize("fail_cleanup", [False, True])
async def test_cancelled_client_preparation_releases_late_resources(monkeypatch, fail_cleanup):
    preparing = asyncio.Event()
    release = threading.Event()
    closed = []
    async_close_attempts = 0
    loop = asyncio.get_running_loop()

    async def close_async(name):
        nonlocal async_close_attempts
        if name == "client-async":
            async_close_attempts += 1
            if fail_cleanup and async_close_attempts == 1:
                raise OSError("synthetic unconfirmed client cleanup")
        closed.append(name)

    def prepare(_key, config):
        loop.call_soon_threadsafe(preparing.set)
        assert release.wait(3)
        return gemini_transcribe._GeminiClientResources(
            client=SimpleNamespace(
                close=lambda: closed.append("client-sync"),
                aio=SimpleNamespace(aclose=lambda: close_async("client-async")),
            ),
            sync_transport=SimpleNamespace(close=lambda: closed.append("http-sync")),
            async_transport=SimpleNamespace(aclose=lambda: close_async("http-async")),
            config=config,
        )

    monkeypatch.setattr(gemini_live_translate, "_prepare_live_resources_sync", prepare)
    task = asyncio.create_task(
        GeminiLiveTranslateBackend(api_key="synthetic").open_session(
            source_language="ko",
            target_language="en",
            echo_target_language=True,
            on_source=lambda *_: pytest.fail("retired input"),
            on_translation=lambda *_: pytest.fail("retired output"),
            on_error=lambda: pytest.fail("retired errors"),
        )
    )
    try:
        await asyncio.wait_for(preparing.wait(), 3)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        if fail_cleanup:
            with pytest.raises(DirectVoiceStartupCleanupError) as failure:
                await task
            assert closed == ["client-sync", "http-async", "http-sync"]
            await failure.value.retry_cleanup()
            assert closed == ["client-sync", "http-async", "http-sync", "client-async"]
            assert async_close_attempts == 2
        else:
            with pytest.raises(asyncio.CancelledError):
                await task
            assert closed == ["client-async", "client-sync", "http-async", "http-sync"]
