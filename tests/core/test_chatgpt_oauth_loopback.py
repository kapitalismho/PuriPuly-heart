from __future__ import annotations

import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import pytest

from puripuly_heart.core.chatgpt import loopback as loopback_module
from puripuly_heart.core.chatgpt.loopback import (
    CHATGPT_OAUTH_LOOPBACK_PATH,
    ChatGptOAuthCallback,
    ChatGptOAuthLoopbackClosedError,
    ChatGptOAuthLoopbackListener,
    bind_chatgpt_loopback,
)


def _free_loopback_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _callback_url(listener: object, **params: str) -> str:
    return f"{listener.redirect_uri}?{urllib.parse.urlencode(params)}"


def _get_response(url: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=2.0) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


def _wait_for_listener_threads(port: int, timeout_s: float = 2.0) -> list[str]:
    prefix = f"chatgpt-oauth-loopback-{port}"
    deadline = time.monotonic() + timeout_s
    while True:
        alive = [
            thread.name
            for thread in threading.enumerate()
            if thread.name.startswith(prefix) and thread.is_alive()
        ]
        if not alive or time.monotonic() >= deadline:
            return alive
        time.sleep(0.01)


def test_bind_chatgpt_loopback_uses_loopback_redirect_uri(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = _free_loopback_port()
    monkeypatch.setattr(loopback_module, "CHATGPT_OAUTH_LOOPBACK_PORTS", (port,))
    listener = bind_chatgpt_loopback()
    try:
        assert listener.port == port
        assert listener.redirect_uri == (f"http://127.0.0.1:{port}{CHATGPT_OAUTH_LOOPBACK_PATH}")
    finally:
        listener.close()
    assert _wait_for_listener_threads(port) == []


def test_rejects_stale_and_conflicting_callbacks_without_closing_listener() -> None:
    listener = ChatGptOAuthLoopbackListener(0)
    port = listener.port
    try:
        assert _get_response(_callback_url(listener, code="stale", state="current"))[0] == 400
        listener.expect_state("current")
        assert _get_response(_callback_url(listener, code="stale", state="stale"))[0] == 400
        assert (
            _get_response(_callback_url(listener, error="access_denied", state="stale"))[0] == 400
        )
        assert (
            _get_response(
                _callback_url(
                    listener,
                    code="code-1",
                    state="current",
                    error="access_denied",
                )
            )[0]
            == 400
        )
        assert _get_response(f"{listener.redirect_uri}?state=current")[0] == 400
        assert (
            _get_response(f"{listener.redirect_uri}?code=code-1&state=current&state=stale")[0]
            == 400
        )
        assert _get_response(f"http://127.0.0.1:{port}/wrong?code=code-1&state=current")[0] == 404
        with pytest.raises(TimeoutError):
            listener.wait(timeout=0.01)

        status, body = _get_response(
            _callback_url(
                listener,
                code="code-1",
                state="current",
                client_id="client-1",
                scope="openid",
            )
        )

        assert status == 200
        assert "Authentication received" in body
        assert listener.wait(timeout=2.0) == ChatGptOAuthCallback(
            state="current",
            code="code-1",
            client_id="client-1",
            scope="openid",
            error=None,
        )
    finally:
        listener.close()
    assert _wait_for_listener_threads(port) == []


def test_error_only_callback_returns_204_and_completes_with_error() -> None:
    listener = ChatGptOAuthLoopbackListener(0, locale="en")
    port = listener.port
    try:
        listener.expect_state("state-2")
        status, body = _get_response(
            _callback_url(listener, error="access_denied", state="state-2")
        )

        assert status == 204
        assert body == ""
        assert "Authentication received" not in body
        result = listener.wait(timeout=2.0)
        assert result.state == "state-2"
        assert result.code is None
        assert result.error == "access_denied"
    finally:
        listener.close()
    assert _wait_for_listener_threads(port) == []


def test_close_unblocks_wait_and_stops_listener_thread() -> None:
    listener = ChatGptOAuthLoopbackListener(0)
    port = listener.port
    started = threading.Event()
    outcome: dict[str, BaseException | object] = {}

    def wait_for_callback() -> None:
        started.set()
        try:
            outcome["result"] = listener.wait(timeout=10.0)
        except BaseException as exc:  # noqa: BLE001 - test captures thread outcome
            outcome["error"] = exc

    thread = threading.Thread(target=wait_for_callback)
    thread.start()
    assert started.wait(timeout=1.0)

    listener.close()
    thread.join(timeout=2.0)

    assert thread.is_alive() is False
    assert isinstance(outcome.get("error"), ChatGptOAuthLoopbackClosedError)
    assert _wait_for_listener_threads(port) == []


def test_expect_state_rejects_invalid_and_conflicting_registration() -> None:
    listener = ChatGptOAuthLoopbackListener(0)
    port = listener.port
    try:
        with pytest.raises(ValueError):
            listener.expect_state("")
        listener.expect_state("current")
        listener.expect_state("current")
        with pytest.raises(ValueError):
            listener.expect_state("other")
    finally:
        listener.close()
    with pytest.raises(ChatGptOAuthLoopbackClosedError):
        listener.expect_state("after-close")
    assert _wait_for_listener_threads(port) == []
