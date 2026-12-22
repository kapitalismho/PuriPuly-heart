from __future__ import annotations

import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def callback_url(redirect_uri: str, **params: str) -> str:
    return f"{redirect_uri}?{urllib.parse.urlencode(params)}"


def http_get(url: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=5.0) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


def wait_for_listener_threads(port: int, timeout_s: float = 2.0) -> list[str]:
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
