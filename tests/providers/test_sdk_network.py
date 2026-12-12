from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack
from dataclasses import replace
from urllib.parse import parse_qs, urlsplit

import pytest
from websockets.exceptions import SecurityError

from puripuly_heart.app.wiring.wiring_stt_factory import (
    create_stt_backend_from_resolved_config,
    resolve_self_stt_runtime_config_from_vnext,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core import network_clients
from puripuly_heart.core.storage.secrets import InMemorySecretStore
from puripuly_heart.providers.stt import elevenlabs_scribe, gemini_transcribe, sdk_network
from puripuly_heart.providers.stt.genai_network import configure_live_network
from puripuly_heart.providers.stt.sdk_network import deepgram_listen_connect
from tests.core.test_external_network import certificates as certificates
from tests.core.test_external_network import (
    isolated_network_environment as isolated_network_environment,
)
from tests.core.test_external_network import loopback_websocket_server, recording_proxy
from tests.helpers.scoped_provider_sessions import _deepgram_result


@pytest.mark.parametrize("https_proxy", [False, True])
async def test_scribe_raw_verified_proxy_audio_event_flow(certificates, monkeypatch, https_proxy):
    root, _, contexts = certificates
    monkeypatch.setenv("SSL_CERT_FILE", str(root))
    requests = []

    async def handler(ws):
        await ws.send(json.dumps({"message_type": "session_started", "session_id": "native-id"}))
        raw_audio = await ws.recv()
        raw_commit = await ws.recv()
        assert isinstance(raw_audio, str)
        assert isinstance(raw_commit, str)
        audio = json.loads(raw_audio)
        commit = json.loads(raw_commit)
        requests.append((ws.request.path, ws.request.headers, audio, commit))
        await ws.send(json.dumps({"message_type": "committed_transcript", "text": "recognized"}))
        await ws.wait_closed()

    async with recording_proxy(contexts["valid"] if https_proxy else None) as (proxy, recorded):
        monkeypatch.setenv("ALL_PROXY", proxy)
        async with loopback_websocket_server(handler, ssl=contexts["valid"]) as server:
            monkeypatch.setattr(
                elevenlabs_scribe,
                "_SCRIBE_URL",
                f"wss://localhost:{server.sockets[0].getsockname()[1]}/v1/speech-to-text/realtime",
            )
            backend = elevenlabs_scribe.ElevenLabsScribeSTTBackend(
                api_key="test-key", language_code="en", keyterms=("PuriPuly",)
            )
            session = await backend.open_session()
            try:
                await session.send_audio(b"\x00\x00")
                await session.on_speech_end()
                event = await asyncio.wait_for(anext(session.events()), 5)
                assert (event.text, event.is_final) == ("recognized", True)
            finally:
                await session.close()
    path, headers, audio, commit = requests[0]
    query = parse_qs(urlsplit(path).query)
    assert query["model_id"] == ["scribe_v3_live"]
    assert query["language_code"] == ["en"]
    assert query["keyterms"] == ["PuriPuly"]
    assert headers["xi-api-key"] == "test-key"
    assert audio["message_type"] == "input_audio_chunk"
    assert audio["audio_base_64"] == "AAA="
    assert commit["commit"] and not commit["audio_base_64"]
    assert len(recorded) == 1


@pytest.mark.parametrize("https_proxy", [False, True])
async def test_deepgram_sdk_verified_proxy_message_flow(certificates, monkeypatch, https_proxy):
    root, _, contexts = certificates
    monkeypatch.setenv("SSL_CERT_FILE", str(root))
    requests = []
    controls = []

    async def handler(ws):
        requests.append((ws.request.path, ws.request.headers, await ws.recv()))
        await ws.send(
            json.dumps(
                {
                    "type": "Results",
                    "channel_index": [0, 1],
                    "duration": 1.0,
                    "start": 0.0,
                    "is_final": True,
                    "speech_final": True,
                    "channel": {
                        "alternatives": [
                            {"transcript": "recognized", "confidence": 1.0, "words": []}
                        ]
                    },
                    "metadata": {
                        "request_id": "00000000-0000-0000-0000-000000000001",
                        "model_info": {},
                        "model_uuid": "00000000-0000-0000-0000-000000000001",
                    },
                }
            )
        )
        for _ in range(3):
            controls.append(json.loads(await ws.recv()))
        await ws.wait_closed()

    async with recording_proxy(contexts["valid"] if https_proxy else None) as (proxy, recorded):
        monkeypatch.setenv("ALL_PROXY", proxy)
        async with loopback_websocket_server(handler, ssl=contexts["valid"]) as server:
            url = f"wss://localhost:{server.sockets[0].getsockname()[1]}/v1/listen"
            monkeypatch.setattr(sdk_network, "_DEEPGRAM_LISTEN_URL", url)

            async def operation():
                async with deepgram_listen_connect(
                    "test-key",
                    model="nova-3",
                    language="en",
                    encoding="linear16",
                    sample_rate=16000,
                    channels=1,
                    interim_results=False,
                    punctuate=True,
                    vad_events=False,
                    endpointing=False,
                    keyterm=("a +%", "달", "a +%", None, ""),
                    optional=None,
                    extra=["x", 2],
                ) as connection:
                    await connection.send_media(b"\0\0")
                    result = (await connection.recv()).channel.alternatives[0].transcript
                    await connection.send_finalize()
                    await connection.send_keep_alive()
                    await connection.send_close_stream()
                    return result

            assert await asyncio.wait_for(operation(), 10) == "recognized"
    path, headers, audio = requests[0]
    assert path == (
        "/v1/listen?model=nova-3&language=en&encoding=linear16&sample_rate=16000&channels=1"
        "&interim_results=false&punctuate=true&vad_events=false&endpointing=false"
        "&keyterm=a+%2B%25&keyterm=%EB%8B%AC&keyterm=a+%2B%25&keyterm=&keyterm="
        "&extra=%5B%27x%27%2C+2%5D"
    )
    assert headers["Authorization"] == "Token test-key"
    assert headers["x-deepgram-session-id"]
    assert audio == b"\0\0"
    assert controls == [
        {"type": "Finalize"},
        {"type": "KeepAlive"},
        {"type": "CloseStream"},
    ]
    assert len(recorded) == 1


async def test_deepgram_concurrent_connections_keep_proxy_and_stop_independent(
    certificates, monkeypatch
):
    root, _, contexts = certificates
    monkeypatch.setenv("SSL_CERT_FILE", str(root))
    sessions = {}

    async def handler(ws):
        key = ws.request.headers["Authorization"]
        sessions[key] = ws.request.headers["x-deepgram-session-id"]
        async for pcm in ws:
            await ws.send(_deepgram_result(pcm.decode()).model_dump_json())

    async def recognize(connection, pcm):
        await connection.send_media(pcm)
        return (await connection.recv()).channel.alternatives[0].transcript

    async with asyncio.timeout(5), AsyncExitStack() as stack:
        proxy, recorded = await stack.enter_async_context(recording_proxy(contexts["valid"]))
        server = await stack.enter_async_context(
            loopback_websocket_server(handler, ssl=contexts["valid"])
        )
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(
            sdk_network, "_DEEPGRAM_LISTEN_URL", f"wss://localhost:{port}/v1/listen"
        )
        monkeypatch.setenv("ALL_PROXY", proxy)
        monkeypatch.setenv("NO_PROXY", "localhost")
        direct = await stack.enter_async_context(
            deepgram_listen_connect("self-key", model="nova-3")
        )
        monkeypatch.delenv("NO_PROXY")
        async with deepgram_listen_connect("peer-key", model="nova-3") as proxied:
            assert await asyncio.gather(
                recognize(direct, b"self"), recognize(proxied, b"peer")
            ) == ["self", "peer"]
        assert await recognize(direct, b"fresh self") == "fresh self"

    assert len(recorded) == 1
    assert sessions.keys() == {"Token self-key", "Token peer-key"}
    assert sessions["Token self-key"] != sessions["Token peer-key"]


@pytest.mark.parametrize(
    ("provider", "model_override"),
    [
        ("gemini_transcribe", None),
        ("gemini_transcribe", "test-custom-live"),
        ("rolling_free", "test-custom-live"),
    ],
)
@pytest.mark.parametrize("https_proxy", [False, True])
async def test_genai_live_verified_proxy_setup_audio_flow(
    certificates, monkeypatch, https_proxy, provider, model_override
):
    monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1")
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")
    monkeypatch.setenv("GOOGLE_GENAI_HTTP_CLIENT", "httpx2")
    root, _, contexts = certificates
    monkeypatch.setenv("SSL_CERT_FILE", str(root))
    messages = []
    requests = []
    clients = []

    settings = AppSettingsVNext()
    intent = settings.intent
    stt = replace(intent.stt, provider=provider, custom_terms={"en": ["PuriPuly"]})
    if model_override is not None:
        stt = replace(stt, gemini_transcribe=replace(stt.gemini_transcribe, model=model_override))
    settings = replace(
        settings,
        intent=replace(intent, stt=stt, languages=replace(intent.languages, source_language="en")),
    )
    secrets = InMemorySecretStore()
    secrets.set("gemini_api_key", "test-key")
    backend = create_stt_backend_from_resolved_config(
        resolve_self_stt_runtime_config_from_vnext(settings), secrets=secrets
    )

    async def handler(ws):
        requests.append(ws.request)
        messages.append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"setupComplete": {}}))
        messages.append(json.loads(await ws.recv()))
        await ws.send(
            json.dumps(
                {
                    "serverContent": {
                        "inputTranscription": {"text": "recognized", "finished": True},
                        "turnComplete": True,
                    }
                }
            )
        )
        await ws.wait_closed()

    async with recording_proxy(contexts["valid"] if https_proxy else None) as (proxy, recorded):
        monkeypatch.setenv("ALL_PROXY", proxy)
        async with loopback_websocket_server(handler, ssl=contexts["valid"]) as server:
            url = f"https://localhost:{server.sockets[0].getsockname()[1]}"
            prepare = gemini_transcribe._create_genai_client_sync

            def create_client(api_key, options):
                options.base_url = url
                clients.extend((options.httpx_client, options.httpx_async_client))
                return prepare(api_key, options)

            monkeypatch.setattr(gemini_transcribe, "_create_genai_client_sync", create_client)
            async with asyncio.timeout(5):
                session = await backend.open_session()
                try:
                    await session.send_audio(b"\0\0")
                    events = session.events()
                    event = await anext(events)
                    assert (event.text, event.is_final) == ("recognized", True)
                finally:
                    await session.close()
                    await backend.close()
                with pytest.raises(StopAsyncIteration):
                    await anext(events)
    assert requests[0].path == (
        "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
    )
    setup = messages[0]["setup"]
    assert setup["model"] == f"models/{model_override or 'gemini-transcribe-live-1'}"
    assert setup["inputAudioTranscription"] == {
        "language_codes": ["en-US"],
        "custom_vocabulary": ["PuriPuly"],
        "mode": "VERBATIM",
    }
    assert "sessionResumption" not in setup
    assert messages[1]["realtime_input"]["audio"]["data"] == "AAA="
    assert all(client.is_closed for client in clients)
    assert len(recorded) == 1


@pytest.mark.parametrize("initial_direct", [True, False])
async def test_genai_live_cross_route_redirect_rejects_before_contact(
    certificates, monkeypatch, initial_direct
):
    from google import genai
    from google.genai import types

    root, _, contexts = certificates
    monkeypatch.setenv("SSL_CERT_FILE", str(root))
    contacts = []

    async def accept(reader, writer):
        contacts.append(True)
        writer.close()
        await writer.wait_closed()

    destination = await asyncio.start_server(accept, "127.0.0.1", 0)
    try:
        target_port = destination.sockets[0].getsockname()[1]

        def redirect(connection, request):
            response = connection.respond(307, "redirect")
            response.headers["Location"] = f"wss://localhost:{target_port}/destination"
            return response

        async def unused(ws):
            pytest.fail("GenAI redirect source must not complete its handshake")

        async with recording_proxy() as (proxy, recorded):
            async with loopback_websocket_server(
                unused, ssl=contexts["valid"], process_request=redirect
            ) as source:
                source_port = source.sockets[0].getsockname()[1]
                monkeypatch.setenv("HTTPS_PROXY", proxy)
                monkeypatch.setenv(
                    "NO_PROXY", f"localhost:{source_port if initial_direct else target_port}"
                )
                options = types.HttpOptions(
                    **network_clients.genai_http_options(),
                    api_version="v1beta",
                    base_url=f"https://localhost:{source_port}",
                )
                client = genai.Client(api_key="private-test-key", http_options=options)
                configure_live_network(client, options)
                monkeypatch.setenv("NO_PROXY", "*")
                try:
                    with pytest.raises(SecurityError) as caught:
                        async with client.aio.live.connect(model="gemini-test"):
                            pytest.fail("A changed routing policy must not be followed")
                    assert (
                        str(caught.value) == "WebSocket redirect changes the selected proxy route"
                    )
                finally:
                    await client.aio.aclose()
                    client.close()
                    await options.httpx_async_client.aclose()
                    options.httpx_client.close()
            assert contacts == []
            assert len(recorded) == (0 if initial_direct else 1)
    finally:
        destination.close()
        await destination.wait_closed()


@pytest.mark.parametrize("https_proxy", [False, True])
async def test_genai_live_same_route_relative_redirect_retains_sdk_flow(
    certificates, monkeypatch, https_proxy
):
    from google import genai
    from google.genai import types

    root, _, contexts = certificates
    monkeypatch.setenv("SSL_CERT_FILE", str(root))
    messages = []
    requests = []

    def redirect(connection, request):
        requests.append(request)
        if request.path != "/destination":
            response = connection.respond(308, "redirect")
            response.headers["Location"] = "/destination"
            return response
        return None

    async def handler(ws):
        messages.append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"setupComplete": {}}))
        messages.append(json.loads(await ws.recv()))
        await ws.send(
            json.dumps(
                {
                    "serverContent": {
                        "inputTranscription": {"text": "redirect-recognized"},
                        "turnComplete": True,
                    }
                }
            )
        )
        await ws.wait_closed()

    async with recording_proxy(contexts["valid"] if https_proxy else None) as (proxy, recorded):
        monkeypatch.setenv("HTTPS_PROXY", proxy)
        async with loopback_websocket_server(
            handler, ssl=contexts["valid"], process_request=redirect
        ) as server:
            options = types.HttpOptions(
                **network_clients.genai_http_options(),
                api_version="v1beta",
                base_url=f"https://localhost:{server.sockets[0].getsockname()[1]}",
            )
            client = genai.Client(api_key="test-key", http_options=options)
            configure_live_network(client, options)
            try:
                async with client.aio.live.connect(
                    model="gemini-test", config={"response_modalities": ["TEXT"]}
                ) as session:
                    transcripts = []
                    await session.send_realtime_input(
                        audio=types.Blob(data=b"\0\0", mime_type="audio/pcm;rate=16000")
                    )
                    async for event in session.receive():
                        if event.server_content and event.server_content.input_transcription:
                            transcripts.append(event.server_content.input_transcription.text)
                            break
                    assert transcripts == ["redirect-recognized"]
            finally:
                await client.aio.aclose()
                client.close()
                await options.httpx_async_client.aclose()
                options.httpx_client.close()
        assert len(recorded) == 2
        assert len(requests) == 2
        assert requests[-1].path == "/destination"
        assert requests[-1].headers["x-goog-api-key"] == "test-key"
        assert "setup" in messages[0]
        assert messages[1]["realtime_input"]["audio"]["data"] == "AAA="
