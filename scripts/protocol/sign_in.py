"""Sign in with every account service, without a real account and without reaching the internet.

python scripts/protocol/sign_in.py                    every service, with this repository's core
python scripts/protocol/sign_in.py discord chatgpt    some of them
python scripts/protocol/sign_in.py --core "a command" another core
python scripts/protocol/sign_in.py --record           write down what the windows are shown now

The core is started unchanged and calls the addresses it always calls. HTTPS_PROXY and
SSL_CERT_FILE lead them here, and an address nobody plays is refused. Key issuance is this
repository's own broker on the Workers runtime; Discord, OpenRouter and OpenAI are played by this
file. A pass does not establish that the companies' real pages and servers still behave this way.
Two of the scenarios kill the core while a key is on its way to it.
What a window is shown until its core is closed is compared with protocol/recordings/sign_ins, in
the form that replay.py describes for "window"; "differs" means the same as there.

Needs the Workers packages once: pnpm install --frozen-lockfile
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hashlib
import hmac
import http.server
import json
import os
import re
import shlex
import ssl
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

from client import CoreClient, LaunchedCore
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.x509.oid import NameOID
from replay import (
    KILLED_SECONDS,
    QUIET_SECONDS,
    RECORDINGS,
    ROOT,
    SETTINGS,
    Window,
    difference,
    ended,
    free_port,
    isolated_environment,
    own_differences,
    pretty,
    processes,
)
from stand_in_cloud import workers
from websockets.asyncio.server import serve

BROKER = "puripuly-broker.salee.sarl"
OPENAI = "api.openai.com"
COMPANIES = ("discord.com", "openrouter.ai", "auth.openai.com", OPENAI)
HOMEPAGE = (ROOT / "services/homepage/public/index.html").read_text(encoding="utf-8")
DISCORD_EPOCH_MS = 1420070400000
QQ_SECRET = "stand-in-qq-secret"
ANSWER_SECONDS = 0.3
REMAINING_ATTEMPTS = 4
LINE = "오늘 저녁에 같이 놀래?"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
CHINA = {
    "translation.selection": "deepseek_v4_flash_41",
    "translation.connection": "managed_china",
}
CREDENTIAL_WORDS = re.compile(r"stand-in-(?:key|token|refresh|discord-token)-[0-9a-f]+")


def expect(condition: object, what: str) -> None:
    if not condition:
        raise AssertionError(what)


def encoded(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def challenge(verifier: str) -> str:
    return encoded(hashlib.sha256(verifier.encode("ascii")).digest())


def secret(kind: str) -> str:
    return f"stand-in-{kind}-{os.urandom(12).hex()}"


def discord_user(age_days: int, *, verified: bool = True) -> dict[str, Any]:
    created = int(time.time() * 1000) - age_days * 86_400_000
    return {
        "id": str((created - DISCORD_EPOCH_MS) << 22 | int.from_bytes(os.urandom(2))),
        "username": "stand-in",
        "email": "stand-in@example.test",
        "verified": verified,
    }


class Companies:
    """Discord, OpenRouter and OpenAI, as far as signing in and translating needs them."""

    def __init__(self) -> None:
        self.grants: dict[str, dict[str, str]] = {}
        self.discord_user = discord_user(400)
        self.discord_tokens: dict[str, dict[str, Any]] = {}
        self.keys: dict[str, dict[str, Any]] = {}
        self.refresh_tokens: set[str] = set()
        self.access_tokens: set[str] = set()
        self.token_seconds = 3600
        self.scopes: str | None = None
        self.refuses_next_code = False
        self.used: list[str] = []
        self._signing = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        companies = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: object) -> None:
                pass

            def handle(self) -> None:
                with contextlib.suppress(ConnectionError):
                    super().handle()

            def respond(self) -> None:
                body = self.rfile.read(int(self.headers.get("content-length", 0))).decode("utf-8")
                asked = urlsplit(self.path)
                host = self.headers.get("x-stand-in-host") or self.headers["host"]
                try:
                    status, value = companies.answer(
                        host.removesuffix(":443"),
                        f"{self.command} {asked.path}",
                        {name: values[0] for name, values in parse_qs(asked.query).items()},
                        body,
                        self.headers.get("authorization", "").removeprefix("Bearer "),
                    )
                except KeyError, ValueError:
                    status, value = 400, {"error": "invalid_request"}
                data = json.dumps(value).encode("utf-8")
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PATCH = do_DELETE = respond

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port: int = self._server.server_port
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def consent(self, url: str, *, decline: bool = False) -> str:
        """What the browser is sent back to once the person has answered the company's page."""
        page = urlsplit(url)
        asked = {name: values[0] for name, values in parse_qs(page.query).items()}
        openrouter = page.netloc == "openrouter.ai"
        expect(page.scheme == "https", "the sign-in page is not https")
        expect(
            f"{page.netloc}{page.path}"
            in (
                "discord.com/oauth2/authorize",
                "openrouter.ai/auth",
                "auth.openai.com/api/accounts/authorize",
            ),
            f"unknown sign-in page {page.netloc}{page.path}",
        )
        expect(asked["code_challenge_method"] == "S256", "the sign-in is not protected by PKCE")
        back = asked["callback_url" if openrouter else "redirect_uri"]
        if decline:
            return f"{back}?{urlencode({'error': 'access_denied', 'state': asked['state']})}"
        code = os.urandom(16).hex()
        self.grants[code] = {**asked, "back": back}
        answer = {"code": code, "state": asked["state"]}
        if page.netloc == "auth.openai.com":
            answer.update(client_id="stand-in-client", scope=self.scopes or asked["scope"])
        if openrouter:
            forwarded = re.search(r'location\.replace\("([^"]+)" \+ location\.search\)', HOMEPAGE)
            expect(forwarded, "the homepage no longer forwards the OpenRouter code to the app")
            back = forwarded[1]
        return f"{back}?{urlencode(answer)}"

    def _grant(self, code: str, verifier: str, back: str | None) -> dict[str, str]:
        grant = self.grants.pop(code)
        if grant["code_challenge"] != challenge(verifier) or back not in (None, grant["back"]):
            raise ValueError("this code belongs to another sign-in")
        return grant

    def answer(
        self, host: str, route: str, query: Mapping[str, str], body: str, bearer: str
    ) -> tuple[int, object]:
        if host == "discord.com":
            return self._discord(route, body, bearer)
        if host == "openrouter.ai":
            return self._openrouter(route, query, body, bearer)
        if host == "auth.openai.com":
            return self._chatgpt(route, body)
        return 404, {"error": "not_found"}

    def _discord(self, route: str, body: str, bearer: str) -> tuple[int, object]:
        if route == "POST /api/oauth2/token":
            form = {name: values[0] for name, values in parse_qs(body).items()}
            self._grant(form["code"], form["code_verifier"], form["redirect_uri"])
            if form["client_secret"] != "stand-in-discord-secret":
                return 401, {"error": "invalid_client"}
            token = secret("discord-token")
            self.discord_tokens[token] = self.discord_user
            return 200, {"access_token": token, "token_type": "Bearer", "expires_in": 600}
        if route == "GET /api/users/@me":
            return 200, self.discord_tokens[bearer]
        return (204, None) if route.startswith("POST /api/webhooks/") else (404, {})

    def _openrouter(
        self, route: str, query: Mapping[str, str], body: str, bearer: str
    ) -> tuple[int, object]:
        def shown(key: Mapping[str, Any]) -> dict[str, Any]:
            return {name: key[name] for name in ("hash", "name", "limit", "disabled")}

        if route == "POST /api/v1/auth/keys":
            asked = json.loads(body)
            self._grant(asked["code"], asked["code_verifier"], None)
            return 200, {"key": self._new_key("sign-in", 5.0), "user_id": "stand-in"}
        if route.startswith(("GET /api/v1/key", "POST /api/v1/chat/")) and bearer in self.keys:
            key = self.keys[bearer]
            if key["disabled"]:
                return 401, {"error": {"message": "disabled"}}
            if route == "GET /api/v1/key":
                return 200, {
                    "data": {
                        "label": key["name"],
                        "limit": key["limit"],
                        "usage": 0.0,
                        "limit_remaining": key["limit"],
                        "is_free_tier": False,
                    }
                }
            if route == "POST /api/v1/chat/completions":
                self.used.append(bearer)
                time.sleep(ANSWER_SECONDS)
                return 200, {
                    "id": "stand-in",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Through OpenRouter."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
        if bearer != "stand-in-management-key":
            return 401, {"error": {"message": "unauthorized"}}
        if route == "POST /api/v1/keys":
            asked = json.loads(body)
            value = self._new_key(asked["name"], asked["limit"])
            return 201, {"key": value, "data": shown(self.keys[value])}
        if route == "GET /api/v1/keys":
            offset = int(query.get("offset", 0))
            return 200, {"data": [shown(key) for key in list(self.keys.values())[offset:]]}
        if route == "POST /api/v1/guardrails/stand-in-guardrail/assignments/keys":
            return 200, {"assigned_count": len(json.loads(body)["key_hashes"])}
        method, _, tail = route.partition(" /api/v1/keys/")
        value = next((value for value, key in self.keys.items() if key["hash"] == tail), None)
        if value is None:
            return 404, {"error": {"message": "not found"}}
        if method == "PATCH":
            self.keys[value].update(json.loads(body))
        elif method == "DELETE":
            self.keys.pop(value)
            return 200, {"deleted": True}
        return 200, {"data": shown(self.keys[value])}

    def _new_key(self, name: str, limit: float) -> str:
        value = secret("key")
        self.keys[value] = {
            "hash": hashlib.sha256(value.encode("ascii")).hexdigest(),
            "name": name,
            "limit": limit,
            "disabled": False,
        }
        return value

    def _chatgpt(self, route: str, body: str) -> tuple[int, object]:
        form = {name: values[0] for name, values in parse_qs(body).items()}
        if route == "GET /.well-known/jwks.json":
            numbers = self._signing.public_key().public_numbers()
            return 200, {
                "keys": [
                    {
                        "kid": "stand-in",
                        "kty": "RSA",
                        "alg": "RS256",
                        "n": encoded(numbers.n.to_bytes(256)),
                        "e": encoded(numbers.e.to_bytes(3)),
                    }
                ]
            }
        if route == "POST /api/accounts/oauth/revoke":
            self.refresh_tokens.discard(form["token"])
            return 200, {}
        if route != "POST /api/accounts/oauth/token":
            return 404, {}
        issued: dict[str, Any] = {}
        if form["grant_type"] == "authorization_code":
            grant = self._grant(form["code"], form["code_verifier"], form["redirect_uri"])
            if self.refuses_next_code:
                self.refuses_next_code = False
                return 400, {"error": "invalid_grant"}
            issued["id_token"] = self._identity(form["client_id"], grant["nonce"])
        elif form["refresh_token"] in self.refresh_tokens:
            self.refresh_tokens.remove(form["refresh_token"])
        else:
            return 400, {"error": "invalid_grant"}
        access, refresh = secret("token"), secret("refresh")
        self.access_tokens.add(access)
        self.refresh_tokens.add(refresh)
        return 200, {
            **issued,
            "access_token": access,
            "refresh_token": refresh,
            "expires_in": self.token_seconds,
            "scope": self.scopes or f"openid email offline_access {PLAN_SCOPE}",
            "token_type": "Bearer",
        }

    def _identity(self, client_id: str, nonce: str) -> str:
        claims = {
            "iss": "https://auth.openai.com",
            "aud": client_id,
            "sub": "stand-in",
            "email": "stand-in@example.test",
            "nonce": nonce,
            "exp": int(time.time()) + 600,
        }
        signed = ".".join(
            encoded(json.dumps(part).encode("utf-8"))
            for part in ({"alg": "RS256", "kid": "stand-in"}, claims)
        )
        signature = self._signing.sign(signed.encode("ascii"), padding.PKCS1v15(), hashes.SHA256())
        return f"{signed}.{encoded(signature)}"

    async def respond_live(self, socket: Any) -> None:
        bearer = socket.request.headers.get("Authorization", "").removeprefix("Bearer ")
        async for _request in socket:
            if bearer not in self.access_tokens:
                await socket.send(json.dumps({"type": "error", "status": 401, "error": {}}))
                continue
            self.used.append(bearer)
            await asyncio.sleep(ANSWER_SECONDS)
            for event in (
                {"type": "response.output_text.delta", "delta": "Through ChatGPT."},
                {"type": "response.completed", "response": {"id": "stand-in"}},
            ):
                await socket.send(json.dumps(event))


def certificates(directory: Path) -> tuple[Path, ssl.SSLContext]:
    def name(text: str) -> x509.Name:
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, text)])

    now = datetime.now(UTC)
    root_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def certificate(subject: str, public: rsa.RSAPublicKey) -> x509.CertificateBuilder:
        return (
            x509.CertificateBuilder()
            .subject_name(name(subject))
            .issuer_name(name("Stand-in authority"))
            .public_key(public)
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(days=1))
            .not_valid_after(now + timedelta(days=2))
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(root_key.public_key()), False
            )
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(public), False)
        )

    usage = dict.fromkeys(
        (
            "digital_signature",
            "content_commitment",
            "key_encipherment",
            "data_encipherment",
            "key_agreement",
            "encipher_only",
            "decipher_only",
        ),
        False,
    )
    root = (
        certificate("Stand-in authority", root_key.public_key())
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), True)
        .add_extension(x509.KeyUsage(**usage, key_cert_sign=True, crl_sign=True), True)
        .sign(root_key, hashes.SHA256())
    )
    leaf = (
        certificate("Stand-in", key.public_key())
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName(host) for host in (*COMPANIES, BROKER)]),
            False,
        )
        .sign(root_key, hashes.SHA256())
    )
    pem = serialization.Encoding.PEM
    authority, chain = directory / "authority.pem", directory / "server.pem"
    authority.write_bytes(root.public_bytes(pem))
    chain.write_bytes(
        leaf.public_bytes(pem)
        + key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(chain)
    return authority, context


class Road:
    """The proxy every outgoing connection of the core takes. It ends TLS and leads inside."""

    def __init__(self, inside: Mapping[str, int], live: int, context: ssl.SSLContext) -> None:
        self._inside = inside
        self._live = live
        self._context = context
        self.refused: set[str] = set()
        self.lose_answer_to: str | None = None
        self.lost = 0
        self.keep_waiting = False
        self.waiting = asyncio.Event()
        self.url = ""

    async def __aenter__(self) -> Road:
        self._server = await asyncio.start_server(self._connection, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self._server.close()

    async def _connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(OSError, asyncio.IncompleteReadError):
            method, target, _ = (await reader.readuntil(b"\r\n\r\n")).split(None, 2)
            host = target.decode("ascii").removesuffix(":443")
            if method != b"CONNECT" or host not in self._inside:
                self.refused.add(host)
                writer.write(b"HTTP/1.1 403 Forbidden\r\ncontent-length: 0\r\n\r\n")
                await writer.drain()
            else:
                writer.write(b"HTTP/1.1 200 OK\r\n\r\n")
                await writer.drain()
                await writer.start_tls(self._context)
                await self._carry(host, reader, writer)
        writer.close()

    async def _carry(
        self, host: str, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        live = b"\r\nupgrade: websocket" in head.lower()
        inner_reader, inner_writer = await asyncio.open_connection(
            "127.0.0.1", self._live if live else self._inside[host]
        )
        losing = False

        async def forward() -> None:
            nonlocal losing
            data = head
            while data:
                lost = self.lose_answer_to
                if lost is not None and lost.encode("ascii") in data.split(b"\r\n", 1)[0]:
                    losing = True
                inner_writer.write(data)
                await inner_writer.drain()
                data = await reader.read(65536)
            inner_writer.close()

        async def back() -> None:
            while data := await inner_reader.read(65536):
                if losing:
                    self.lose_answer_to = None
                    self.lost += 1
                    if self.keep_waiting:
                        self.waiting.set()
                        continue
                    return
                writer.write(data)
                await writer.drain()

        tasks = [asyncio.create_task(forward()), asyncio.create_task(back())]
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        inner_writer.close()


class World:
    def __init__(self, core: list[str], directory: Path) -> None:
        self._core = core
        self._directory = directory
        self._profiles = 0
        self.companies = Companies()
        self.road: Road
        self._authority: Path
        self.shown: list[dict[str, Any]] = []
        self.windows: list[dict[str, Any]] = []

    @asynccontextmanager
    async def running(self) -> AsyncIterator[World]:
        try:
            async with workers(self.companies.port) as self.workers:
                inside = {
                    **dict.fromkeys(COMPANIES, self.companies.port),
                    BROKER: self.workers.broker,
                }
                self._authority, context = certificates(self._directory)
                async with serve(self.companies.respond_live, "127.0.0.1", 0) as live:
                    port = next(iter(live.sockets)).getsockname()[1]
                    async with Road(inside, port, context) as self.road:
                        yield self
        finally:
            self.companies.close()

    def profile(self) -> Path:
        self._profiles += 1
        directory = self._directory / f"computer-{self._profiles}"
        directory.mkdir()
        settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
        port = free_port()
        settings["intent"]["osc"].update(
            connection_mode="manual", port=port, send_port=port, receive_port=free_port()
        )
        (directory / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        isolated_environment(directory / "home")
        return directory

    @asynccontextmanager
    async def app(self, profile: Path, *, killed: bool = False) -> AsyncIterator[CoreClient]:
        home = profile / "home"
        environment = {
            name: value
            for name, value in os.environ.items()
            if not name.upper().endswith(("_API_KEY", "_PROXY"))
        }
        environment.update(
            USERPROFILE=str(home),
            HOME=str(home),
            APPDATA=str(home / "AppData/Roaming"),
            LOCALAPPDATA=str(home / "AppData/Local"),
            PURIPULY_HEART_SECRETS_PASSPHRASE="stand-in",
            PYTHONUTF8="1",
            HTTPS_PROXY=self.road.url,
            HTTP_PROXY=self.road.url,
            NO_PROXY="127.0.0.1,localhost",
            SSL_CERT_FILE=str(self._authority),
        )
        config = str(profile / "settings.json")
        command = [*self._core, "--config", config, "run-headless", "--attended"]
        async with LaunchedCore(command, env=environment) as launched:
            self.launched = launched
            window = Window()
            client = CoreClient(
                launched.report,
                name="sign-in",
                attend=True,
                feeds=("conversation",),
                shown=window.show,
            )
            async with client:
                try:
                    yield client
                    if not killed:
                        await remaining(client)
                        await quiet(client)
                        self.windows.append(window.outcome())
                finally:
                    self.shown.extend(client.messages)

    async def killed(self, profile: Path, at: str) -> None:
        """The core dies while the broker's answer to its sign-in is on the way."""
        self.road.waiting.clear()
        self.road.lose_answer_to, self.road.keep_waiting = at, True
        async with self.app(profile, killed=True) as app:
            _, finished = await app.start(
                "accounts.sign_in", provider="discord", open_browser=False, enable_translation=True
            )
            state = await app.wait(
                lambda state: (state["accounts"]["sign_in"] or {}).get("authorization_url")
            )
            url = self.companies.consent(state["accounts"]["sign_in"]["authorization_url"])
            page = asyncio.create_task(self.browse(url))
            await asyncio.wait_for(self.road.waiting.wait(), 60)
            family = processes(self.launched.process.pid)
            self.launched.process.kill()
            expect(not await ended(family, KILLED_SECONDS), "a killed core left a process behind")
            await asyncio.gather(page, finished, return_exceptions=True)
        self.road.keep_waiting = False

    async def browse(self, url: str) -> None:
        def open_page() -> None:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                url, timeout=20
            ) as page:
                page.read()

        await asyncio.to_thread(open_page)

    async def sign_in(
        self, app: CoreClient, provider: str, *, decline: bool = False, **arguments: Any
    ) -> tuple[str, str | None]:
        identifier, finished = await app.start(
            "accounts.sign_in", provider=provider, open_browser=False, **arguments
        )
        page = asyncio.ensure_future(
            app.wait(lambda state: (state["accounts"]["sign_in"] or {}).get("authorization_url"))
        )
        await asyncio.wait({page, finished}, return_when=asyncio.FIRST_COMPLETED)
        if not finished.done():
            url = page.result()["accounts"]["sign_in"]["authorization_url"]
            again = self.companies.refuses_next_code
            with contextlib.suppress(urllib.error.HTTPError):
                await self.browse(self.companies.consent(url, decline=decline))
            if again:
                await self.next_page(app, url)
        page.cancel()
        return outcome(await asyncio.wait_for(finished, 60))

    async def next_page(self, app: CoreClient, first: str) -> None:
        shown = await app.wait(
            lambda state: (
                (url := (state["accounts"]["sign_in"] or {}).get("authorization_url"))
                and url != first
                and url
            )
        )
        url = shown["accounts"]["sign_in"]["authorization_url"]
        await self.browse(self.companies.consent(url))

    async def translated(self, app: CoreClient) -> str:
        if not app.sections["dashboard"]["translation"]["on"]:
            told(outcome(await app.command("translation.set", enabled=True)), "applied", None)
        before = len(app.items("conversation"))
        status, text = outcome(await app.command("text.submit", text=LINE))
        expect(status == "applied", f"the text was not accepted: {status} {text}")
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            for entry in app.items("conversation")[before:]:
                expect(not entry["failed"], "the translation failed")
                if entry["translations"]:
                    return str(entry["translations"][0]["text"])
            await asyncio.sleep(0.05)
        raise AssertionError("the translation never arrived")

    def nothing_leaked(self) -> None:
        words = set(CREDENTIAL_WORDS.findall(json.dumps(self.shown)))
        for path in self._directory.rglob("*"):
            if path.is_file() and path.suffix != ".pem":
                words.update(CREDENTIAL_WORDS.findall(path.read_text("utf-8", errors="replace")))
        expect(not words, f"{len(words)} credentials reached a client or a readable file")


async def remaining(client: CoreClient) -> None:
    """The share that is left may come late, and a second question at the same time is dropped."""
    for _ in range(REMAINING_ATTEMPTS):
        managed = client.sections["accounts"]["managed"]
        if not managed["credential_present"] or managed["remaining_percent"] is not None:
            return
        await client.command("accounts.refresh")
        await quiet(client)


async def quiet(client: CoreClient) -> None:
    since, seen = time.monotonic(), client.version
    while time.monotonic() - since < QUIET_SECONDS:
        await asyncio.sleep(0.05)
        if client.version != seen:
            since, seen = time.monotonic(), client.version


def outcome(answer: Mapping[str, Any]) -> tuple[str, str | None]:
    if answer["type"] == "refused":
        return "refused", answer["error"]["code"]
    operation = answer["operation"]
    return operation["status"], operation["message"]["id"] if operation["message"] else None


def told(result: tuple[str, str | None], status: str, message: str | None) -> None:
    expect(result == (status, message), f"expected {status} {message}, got {result[0]} {result[1]}")


async def discord_refused(world: World) -> None:
    companies = world.companies
    async with world.app(world.profile()) as app:
        told(
            await world.sign_in(app, "discord", decline=True),
            "failed",
            "discord_auth.error.retry",
        )
        for user, message in (
            (discord_user(400, verified=False), "discord_auth.error.email_unverified"),
            (discord_user(3), "discord_auth.error.account_too_new"),
        ):
            companies.discord_user = user
            told(await world.sign_in(app, "discord"), "failed", message)
        expect(not companies.keys, "a refused account was given a key")

        _, waiting = await app.start("accounts.sign_in", provider="discord", open_browser=False)
        await app.wait(lambda state: (state["accounts"]["sign_in"] or {}).get("authorization_url"))
        told(outcome(await app.command("accounts.cancel_sign_in")), "applied", None)
        told(outcome(await waiting), "cancelled", None)
        expect(app.sections["accounts"]["sign_in"] is None, "a cancelled sign-in is still shown")


async def discord(world: World) -> None:
    companies = world.companies
    computer = world.profile()
    async with world.app(computer) as app:
        told(
            await world.sign_in(app, "discord", enable_translation=True),
            "applied",
            "discord_auth.success",
        )
        managed = app.sections["accounts"]["managed"]
        expect(managed["provider"] == "discord" and managed["credential_present"], str(managed))
        expect(await world.translated(app) == "Through OpenRouter.", "wrong translation")
        expect(companies.used == list(companies.keys), "the issued key did not translate")
    async with world.app(computer) as app:
        expect(app.sections["accounts"]["managed"]["credential_present"], "forgotten on restart")
        expect(await world.translated(app) == "Through OpenRouter.", "wrong after restart")
    companies.discord_user = discord_user(400)
    async with world.app(world.profile()) as app:
        told(
            await world.sign_in(app, "discord"),
            "failed",
            "discord_auth.error.hardware_duplicate",
        )
    expect(len(companies.keys) == 1, "one computer was given more than one key")


async def discord_interrupted(world: World) -> None:
    async with world.app(world.profile()) as app:
        world.road.lose_answer_to = "/managed-key-delivery/ack"
        told(
            await world.sign_in(app, "discord", enable_translation=True),
            "action_required",
            "discord_auth.error.retry",
        )
        expect(world.road.lost == 1, "the broker's answer was not lost")
        told(
            outcome(
                await app.command(
                    "accounts.sign_in",
                    provider="discord",
                    open_browser=False,
                    enable_translation=True,
                )
            ),
            "applied",
            "discord_auth.success",
        )
        expect(await world.translated(app) == "Through OpenRouter.", "wrong translation")
    expect(len(world.companies.keys) == 1, "trying again issued a second key")


async def discord_killed(world: World) -> None:
    """Killed before the key arrives, the core waits until it lapses; the old key is then gone."""
    keys = world.companies.keys
    computer = world.profile()
    await world.killed(computer, "/discord/issue")
    expect(len(keys) == 1, "no key had been issued")
    lost = set(keys)
    async with world.app(computer) as app:
        _, finished = await app.start(
            "accounts.sign_in", provider="discord", open_browser=False, enable_translation=True
        )
        done, _ = await asyncio.wait({finished}, timeout=8)
        expect(not done and set(keys) == lost, "a key was issued while the first was on its way")
        await world.workers.lapse()
        told(outcome(await asyncio.wait_for(finished, 60)), "applied", "discord_auth.success")
        expect(await world.translated(app) == "Through OpenRouter.", "wrong translation")
    expect(len(keys) == 1 and lost.isdisjoint(keys), "the key that never arrived still exists")


async def discord_killed_late(world: World) -> None:
    computer = world.profile()
    await world.killed(computer, "/managed-key-delivery/ack")
    expect(len(world.companies.keys) == 1, "no key had been issued")
    async with world.app(computer) as app:
        told(
            await world.sign_in(app, "discord", enable_translation=True),
            "applied",
            "discord_auth.success",
        )
        expect(await world.translated(app) == "Through OpenRouter.", "wrong translation")
    expect(len(world.companies.keys) == 1, "trying again issued a second key")


async def qq(world: World) -> None:
    number = "10001"
    credential = hmac.new(QQ_SECRET.encode(), number.encode(), hashlib.sha256).hexdigest()
    async with world.app(world.profile()) as app:
        await app.change(**CHINA)
        told(
            await world.sign_in(app, "qq", qq_identity=number, credential="0" * 64),
            "rejected",
            "qq_auth.error.credential_mismatch",
        )
        told(
            await world.sign_in(
                app, "qq", qq_identity=number, credential=credential, enable_translation=True
            ),
            "applied",
            "qq_auth.success",
        )
        expect(app.sections["accounts"]["managed"]["credential_present"], "no key was kept")
        expect(await world.translated(app) == "Through OpenRouter.", "wrong translation")
    async with world.app(world.profile()) as app:
        await app.change(**CHINA)
        told(
            await world.sign_in(app, "qq", qq_identity=number, credential=credential),
            "rejected",
            "qq_auth.error.lifetime_used",
        )
    expect(len(world.companies.keys) == 1, "one person was given more than one key")


async def openrouter(world: World) -> None:
    computer = world.profile()
    async with world.app(computer) as app:
        told(await world.sign_in(app, "openrouter"), "applied", "openrouter.pkce.connected")
        saved = {entry["id"]: entry for entry in app.sections["credentials"]["entries"]}
        expect(saved["openrouter_api_key"]["present"], "the key was not kept")
        await app.change(**{"translation.connection": "openrouter"})
        expect(await world.translated(app) == "Through OpenRouter.", "wrong translation")
    async with world.app(computer) as app:
        expect(await world.translated(app) == "Through OpenRouter.", "wrong after restart")


def asks_for_chatgpt(app: CoreClient) -> bool:
    return "availability.chatgpt_sign_in" in json.dumps(app.sections, ensure_ascii=False)


async def chatgpt(world: World) -> None:
    companies = world.companies
    computer = world.profile()
    async with world.app(computer) as app:
        told(
            await world.sign_in(app, "chatgpt", decline=True),
            "rejected",
            "chatgpt_auth.error.access_denied",
        )
        companies.scopes = "openid email offline_access"
        told(
            await world.sign_in(app, "chatgpt"),
            "rejected",
            "chatgpt_auth.error.plan_not_enabled",
        )
        companies.scopes = None
        companies.refresh_tokens.clear()
        companies.token_seconds = 1
        companies.refuses_next_code = True
        expect(asks_for_chatgpt(app), "the sign-in is not asked for")
        told(
            await world.sign_in(app, "chatgpt", select_translation=True, enable_translation=True),
            "applied",
            "chatgpt_auth.success",
        )
        expect(not asks_for_chatgpt(app), "the sign-in is still asked for")
        account = app.sections["accounts"]["chatgpt"]
        expect(account["email"] == "stand-in@example.test", "the account is not shown")
        companies.token_seconds = 3600
        expired = set(companies.access_tokens)
        expect(await world.translated(app) == "Through ChatGPT.", "wrong translation")
        expect(expired.isdisjoint(companies.used), "an expired sign-in was not renewed")
    async with world.app(computer) as app:
        expect(app.sections["accounts"]["chatgpt"]["signed_in"], "forgotten on restart")
        expect(await world.translated(app) == "Through ChatGPT.", "wrong after restart")
        told(
            outcome(await app.command("accounts.sign_out", provider="chatgpt")),
            "applied",
            "chatgpt_auth.signed_out",
        )
        expect(not app.sections["accounts"]["chatgpt"]["signed_in"], "still signed in")
        expect(not companies.refresh_tokens, "signing out left the account connected")

        companies.token_seconds = 1
        told(
            await world.sign_in(app, "chatgpt", select_translation=True, enable_translation=True),
            "applied",
            "chatgpt_auth.success",
        )
        companies.refresh_tokens.clear()
        companies.access_tokens.clear()
        await app.command("text.submit", text=LINE)
        await app.wait(lambda state: state["accounts"]["chatgpt"]["sign_in_required"], timeout=20)


SERVICES: dict[str, Callable[[World], Awaitable[None]]] = {
    "discord": discord,
    "discord-refused": discord_refused,
    "discord-interrupted": discord_interrupted,
    "discord-killed": discord_killed,
    "discord-killed-late": discord_killed_late,
    "qq": qq,
    "openrouter": openrouter,
    "chatgpt": chatgpt,
}


async def check(name: str, core: list[str], *, record: bool) -> bool:
    kept = RECORDINGS / f"sign_ins/{name}.json"
    with tempfile.TemporaryDirectory(prefix="sign-in-", ignore_cleanup_errors=True) as directory:
        world = World(core, Path(directory))
        try:
            async with world.running():
                await SERVICES[name](world)
                world.nothing_leaked()
        except (AssertionError, TimeoutError) as exc:
            print(f"fails  {name}: {str(exc) or type(exc).__name__}")
            return False
        refused = ", ".join(sorted(world.road.refused))
    recording = json.loads(kept.read_text(encoding="utf-8")) if kept.exists() else {}
    own = own_differences(recording, core) or recording
    if record:
        own["windows"] = world.windows
        kept.write_text(pretty(recording), encoding="utf-8", newline="\n")
    elif (expected := own["windows"]) != world.windows:
        print(f"fails  {name}: a window was shown something else")
        difference(expected, world.windows)
        return False
    print(f"works  {name}" + (f" (refused: {refused})" if refused else ""))
    return True


async def check_all(names: list[str], core: list[str], *, record: bool) -> bool:
    return all([await check(name, core, record=record) for name in names or SERVICES])


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", metavar="name", help=", ".join(SERVICES))
    parser.add_argument("--core", help="command that starts the core under test")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if unknown := set(args.names) - set(SERVICES):
        parser.error(f"unknown service {', '.join(sorted(unknown))}")
    core = (
        [part.strip('"') for part in shlex.split(args.core, posix=os.name != "nt")]
        if args.core
        else [sys.executable, "-m", "puripuly_heart.main"]
    )
    return 0 if asyncio.run(check_all(args.names, core, record=args.record)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
