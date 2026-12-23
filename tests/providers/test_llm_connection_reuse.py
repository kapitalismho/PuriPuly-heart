from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from httpcore._async import http11

from puripuly_heart.providers.llm.deepseek import HttpxDeepSeekClient
from puripuly_heart.providers.llm.index_translate import IndexTranslateProvider
from puripuly_heart.providers.llm.openai import HttpxOpenAIClient
from puripuly_heart.providers.llm.openrouter import HttpxOpenRouterClient
from puripuly_heart.providers.llm.qwen_async import HttpxQwenClient
from tests.core.test_external_network import (
    isolated_network_environment as isolated_network_environment,
)


@asynccontextmanager
async def counting_server():
    writers = []

    async def serve(reader, writer):
        writers.append(writer)
        try:
            while True:
                await reader.readuntil(b"\r\n\r\n")
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                await writer.drain()
        except ConnectionError, asyncio.IncompleteReadError:
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    try:
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/", writers
    finally:
        server.close()
        server.close_clients()
        await server.wait_closed()


@pytest.mark.parametrize(
    "client_type, options",
    [
        (HttpxOpenRouterClient, {"api_key": "synthetic", "model": "synthetic"}),
        (HttpxOpenAIClient, {"api_key": "synthetic", "model": "synthetic"}),
        (HttpxDeepSeekClient, {"api_key": "synthetic", "model": "synthetic"}),
        (HttpxQwenClient, {"api_key": "synthetic", "model": "synthetic"}),
        (IndexTranslateProvider, {}),
    ],
)
async def test_sentence_after_a_pause_reuses_the_connection_until_the_server_closes_it(
    monkeypatch, client_type, options
):
    pause = 0.0
    monkeypatch.setattr(http11, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + pause))
    provider = client_type(**options)
    async with counting_server() as (url, writers):
        client = await provider._get_http_client()
        try:
            assert (await client.get(url)).text == "ok"
            pause = 40.0
            assert (await client.get(url)).text == "ok"
            assert len(writers) == 1

            writers[0].close()
            await writers[0].wait_closed()
            await asyncio.sleep(0.05)
            assert (await client.get(url)).text == "ok"
            assert len(writers) == 2
        finally:
            await provider.close()
