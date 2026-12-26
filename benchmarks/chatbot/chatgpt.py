"""The ChatGPT sign-in of the simulated user and the judge, apart from the one of the app.

The sign-in lives only in the credential store of the system, under its own service name. An access
token is kept in memory. The ID token comes straight from the issuer over TLS in exchange for the
code, so its claims are checked and its signature is not (OpenID Connect Core 3.1.3.7).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import http.server
import json
import secrets
import threading
import time
import uuid
import webbrowser
from contextlib import suppress
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import keyring

SERVICE = "puripuly-heart-agent-simulator"
REFRESH_TOKEN = "chatgpt_refresh_token"
CLIENT_ID = "chatgpt_client_id"
HOST_ID = "chatgpt_host_id"
ACCOUNT = "chatgpt_account"
ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
UNREGISTERED = "dynamic_agent_client"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = f"openid profile email offline_access resource.invoke {PLAN_SCOPE}"
PORTS = (1455, 1456, 1457, 0)
CALLBACK = "/auth/callback"
SIGN_IN_SECONDS = 600
RENEW_BEFORE_SECONDS = 300
CLOCK_ERROR_SECONDS = 120
SIGN_IN_AGAIN = {
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
    "invalid_client",
}
OAUTH_ERRORS = SIGN_IN_AGAIN | {
    "access_denied",
    "invalid_request",
    "invalid_scope",
    "unauthorized_client",
    "server_error",
    "temporarily_unavailable",
}


class AuthError(RuntimeError):
    def __init__(self, code: str, *, status: int | None = None, sign_in_again: bool = False):
        super().__init__(code)
        self.code = code
        self.status = status
        self.sign_in_again = sign_in_again


def _keep(operation, name: str, *value: str) -> str | None:
    try:
        return operation(SERVICE, name, *value)
    except Exception:
        raise AuthError("keyring_unavailable") from None


def _read(name: str) -> str | None:
    return _keep(keyring.get_password, name) or None


def _write(name: str, value: str) -> None:
    _keep(keyring.set_password, name, value)


def _forget(name: str) -> None:
    if _read(name):
        _keep(keyring.delete_password, name)


def _base64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


class _Server(http.server.ThreadingHTTPServer):
    allow_reuse_address = False


class _Callback:
    """Waits on this computer for the browser to come back from the sign-in page."""

    def __init__(self) -> None:
        self.state = secrets.token_urlsafe(32)
        self._answered = threading.Event()
        self._answer: dict[str, str] = {}
        for port in PORTS:
            with suppress(OSError):
                self._server = _Server(("127.0.0.1", port), self._handler())
                break
        else:
            raise AuthError("loopback_unavailable")
        self.url = f"http://127.0.0.1:{self._server.server_port}{CALLBACK}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def _handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        callback = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                pass

            def do_GET(self) -> None:
                asked = urlsplit(self.path)
                answer = {name: values[0] for name, values in parse_qs(asked.query).items()}
                if asked.path != CALLBACK or answer.get("state") != callback.state:
                    self.send_error(400)
                    return
                body = b"You can close this window and return to the benchmark."
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                callback._answer = answer
                callback._answered.set()

        return Handler

    def wait(self) -> dict[str, str]:
        if not self._answered.wait(SIGN_IN_SECONDS):
            raise AuthError("timeout")
        return self._answer

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class ChatGpt:
    def __init__(self) -> None:
        self._http = httpx.AsyncClient(timeout=20)
        self._renewing = asyncio.Lock()
        self._access = ""
        self._expires = 0.0

    @staticmethod
    def registered() -> bool:
        return bool(_read(CLIENT_ID))

    @staticmethod
    def signed_in() -> bool:
        return bool(_read(REFRESH_TOKEN) and _read(CLIENT_ID))

    async def close(self) -> None:
        await self._http.aclose()

    async def sign_in(self) -> None:
        client = _read(CLIENT_ID)
        host = _read(HOST_ID)
        if host is None:
            host = f"urn:uuid:{uuid.uuid4()}"
            _write(HOST_ID, host)
        email = json.loads(_read(ACCOUNT) or "{}").get("email")
        client, grant, nonce = await self._authorize(client, host, email)
        try:
            answer = await self._tokens(client, grant)
        except AuthError as error:
            if error.code != "invalid_grant":
                raise
            client, grant, nonce = await self._authorize(client, host, email)
            answer = await self._tokens(client, grant)
        claims = _claims(answer.get("id_token"), client, nonce)
        if not answer.get("refresh_token"):
            raise AuthError("token_response_invalid")
        self._accept(answer)
        _write(CLIENT_ID, client)
        _write(REFRESH_TOKEN, answer["refresh_token"])
        _write(ACCOUNT, json.dumps({"subject": claims["sub"], "email": claims.get("email")}))

    async def _authorize(
        self, client: str | None, host: str, email: str | None
    ) -> tuple[str, dict[str, str], str]:
        callback = _Callback()
        nonce, verifier = secrets.token_urlsafe(32), secrets.token_urlsafe(64)
        asked = {
            "client_id": client or UNREGISTERED,
            "ext_agent_host_id": host,
            "response_type": "code",
            "redirect_uri": callback.url,
            "scope": SCOPES,
            "resource": RESOURCE,
            "state": callback.state,
            "nonce": nonce,
            "code_challenge_method": "S256",
            "code_challenge": _base64url(hashlib.sha256(verifier.encode()).digest()),
        }
        if client is None:
            asked["agent_name_hint"] = "PuriPuly Heart"
        elif email:
            asked["login_hint"] = email
        try:
            webbrowser.open(f"{ISSUER}/api/accounts/authorize?{urlencode(asked)}")
            answer = await asyncio.to_thread(callback.wait)
        finally:
            callback.close()
        if "code" not in answer:
            denied = answer.get("error") == "access_denied"
            raise AuthError("access_denied" if denied else "authorization_failed")
        returned = answer.get("client_id")
        if client is None and returned in (None, UNREGISTERED):
            raise AuthError("registration_incomplete")
        if client is not None and returned not in (None, client):
            raise AuthError("client_mismatch")
        grant = {
            "grant_type": "authorization_code",
            "code": answer["code"],
            "code_verifier": verifier,
            "redirect_uri": callback.url,
        }
        return client or returned, grant, nonce

    async def _tokens(self, client: str, grant: dict[str, str]) -> dict:
        try:
            response = await self._http.post(
                f"{ISSUER}/api/accounts/oauth/token",
                data={**grant, "client_id": client, "resource": RESOURCE},
            )
        except httpx.HTTPError:
            raise AuthError("network_error") from None
        try:
            answer = response.json()
        except ValueError:
            answer = {}
        if response.status_code == 200:
            if not answer.get("access_token"):
                raise AuthError("token_response_invalid", status=200)
            return answer
        error = answer.get("error")
        if isinstance(error, dict):
            error = error.get("code") or error.get("type")
        code = error if error in OAUTH_ERRORS else "authorization_failed"
        raise AuthError(code, status=response.status_code)

    def _accept(self, answer: dict) -> None:
        if PLAN_SCOPE not in answer.get("scope", "").split():
            raise AuthError("plan_scope_missing", sign_in_again=True)
        self._access = answer["access_token"]
        self._expires = time.time() + answer.get("expires_in", 3600)

    async def access_token(self) -> str:
        async with self._renewing:
            if self._expires - RENEW_BEFORE_SECONDS <= time.time():
                await self._renew()
            return self._access

    async def _renew(self) -> None:
        client, saved = _read(CLIENT_ID), _read(REFRESH_TOKEN)
        if not client or not saved:
            raise AuthError("signed_out", sign_in_again=True)
        grant = {"grant_type": "refresh_token", "refresh_token": saved}
        try:
            answer = await self._tokens(client, grant)
        except AuthError as error:
            if error.code in SIGN_IN_AGAIN:
                _forget(REFRESH_TOKEN)
                raise AuthError(error.code, status=error.status, sign_in_again=True) from None
            renewal = {
                "network_error": "refresh_network_error",
                "authorization_failed": "refresh_failed",
            }
            raise AuthError(renewal.get(error.code, error.code), status=error.status) from None
        if answer.get("refresh_token", saved) != saved:
            _write(REFRESH_TOKEN, answer["refresh_token"])
        self._accept(answer)


def _claims(token: str | None, client: str, nonce: str) -> dict:
    try:
        payload = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        audience = claims["aud"]
        valid = (
            claims["iss"] == ISSUER
            and client in (audience if isinstance(audience, list) else [audience])
            and claims["nonce"] == nonce
            and claims["exp"] + CLOCK_ERROR_SECONDS > time.time()
            and claims["sub"]
        )
    except AttributeError, IndexError, KeyError, TypeError, ValueError:
        valid = False
    if not valid:
        raise AuthError("invalid_id_token")
    return claims
