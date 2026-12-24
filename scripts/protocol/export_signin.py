from __future__ import annotations

import asyncio
import base64
import json
import random
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from puripuly_heart.core import network_clients
from puripuly_heart.core.chatgpt import oauth
from puripuly_heart.core.chatgpt.session import ChatGptSession
from puripuly_heart.core.discord.oauth_callback_page import render_oauth_callback_completion_page
from puripuly_heart.core.openrouter.authentication import OpenRouterAuthenticationError
from puripuly_heart.core.openrouter.openrouter_pkce import (
    OPENROUTER_PKCE_RELAY_URL,
    OpenRouterPKCEClient,
)
from puripuly_heart.core.storage.secrets import InMemorySecretStore

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "protocol/values/signin"
LOCALES = ROOT / "src/puripuly_heart/data/i18n"
CLIENT = "app_client"
HOST = "urn:uuid:00000000-0000-4000-8000-000000000001"
NONCE = "nonce"
FAR = 4_102_444_800
LONG_AGO = 1_577_836_800


def words(length: int) -> str:
    return f"random-{length}_" + "x" * length


def server(status: int, body: str, seen: list[dict[str, Any]] | None = None) -> httpx.AsyncClient:
    def answer(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(
                {
                    "method": request.method,
                    "url": str(request.url),
                    "type": request.headers["content-type"],
                    "body": request.content.decode(),
                }
            )
        return httpx.Response(status, content=body.encode())

    return httpx.AsyncClient(transport=httpx.MockTransport(answer))


def asked(call: Callable[[httpx.AsyncClient], Awaitable[object]]) -> dict[str, Any]:
    seen: list[dict[str, Any]] = []
    granted = json.dumps({"access_token": "a", "refresh_token": "r"})

    async def ask() -> None:
        async with server(200, granted, seen) as http:
            await call(http)

    asyncio.run(ask())
    return seen[0]


def exchange(http: httpx.AsyncClient) -> Awaitable[Any]:
    return oauth.exchange_authorization_code(
        http,
        client_id=CLIENT,
        code="a/code+with &signs=",
        code_verifier=words(64),
        redirect_uri="http://127.0.0.1:1455/auth/callback",
    )


def refresh(http: httpx.AsyncClient) -> Awaitable[Any]:
    return oauth.refresh_access_token(http, client_id=CLIENT, refresh_token="old/refresh+")


def revoke(http: httpx.AsyncClient) -> Awaitable[Any]:
    return oauth.revoke_refresh_token(http, client_id=CLIENT, refresh_token="old/refresh+")


def authorizations() -> list[dict[str, Any]]:
    cases = []
    for client, hint in [(None, None), (CLIENT, None), (CLIENT, "some.one+tag@example.com")]:
        with patch.object(oauth.secrets, "token_urlsafe", words):
            request = oauth.build_authorization_request(
                redirect_uri="http://127.0.0.1:1455/auth/callback",
                host_id=HOST,
                client_id=client,
                login_hint=hint,
            )
        cases.append(
            {
                "client_id": client,
                "login_hint": hint,
                "state": request.state,
                "nonce": request.nonce,
                "verifier": request.code_verifier,
                "url": request.url,
            }
        )
    return cases


GRANTED = {
    "access_token": "access",
    "refresh_token": "refresh",
    "expires_in": 7200,
    "scope": f"openid {oauth.CHATGPT_PLAN_SCOPE}",
    "id_token": "id",
}


def without(*names: str) -> dict[str, Any]:
    return {name: value for name, value in GRANTED.items() if name not in names}


ERRORS = [
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
    "invalid_client",
    "access_denied",
    "invalid_request",
    "invalid_scope",
    "unauthorized_client",
    "server_error",
    "temporarily_unavailable",
    "something_new",
]
TOKEN_ANSWERS: list[tuple[int, object]] = [
    (200, GRANTED),
    (201, GRANTED),
    (200, without("refresh_token")),
    (200, without("access_token")),
    (200, GRANTED | {"access_token": ""}),
    (200, GRANTED | {"refresh_token": ""}),
    (200, without("expires_in")),
    (200, GRANTED | {"expires_in": 0}),
    (200, GRANTED | {"expires_in": 1.5}),
    (200, GRANTED | {"expires_in": "60"}),
    (200, GRANTED | {"scope": "openid"}),
    (200, GRANTED | {"scope": ["chatgpt.tokens.use.direct"]}),
    (200, GRANTED | {"scope": f"{oauth.CHATGPT_PLAN_SCOPE}.more"}),
    (200, without("id_token")),
    (200, []),
    (200, "not JSON"),
    (400, "not JSON"),
    (400, {}),
    (400, {"error": None}),
    (400, {"error": {"code": "invalid_grant", "type": "server_error"}}),
    (401, {"error": {"code": "", "type": "token_expired"}}),
    (401, {"error": {"code": "something_new", "type": "token_expired"}}),
    (503, {"error": {"message": "private"}}),
    *[(400, {"error": code}) for code in ERRORS],
]


def token_answers(
    call: Callable[[httpx.AsyncClient], Awaitable[Any]], previous: str | None
) -> list[dict[str, Any]]:
    async def ask(status: int, body: str) -> dict[str, Any]:
        async with server(status, body) as http:
            try:
                payload = await call(http)
                tokens = oauth.token_set_from_response(
                    payload, previous_refresh_token=previous, now=0.0
                )
            except oauth.ChatGptAuthError as error:
                return {
                    "failure": error.code,
                    "status": error.status_code,
                    "ends_session": isinstance(error, oauth.ChatGptReauthRequired),
                }
        return {
            "access": tokens.access_token,
            "refresh": tokens.refresh_token,
            "lives": tokens.expires_at,
            "plan": tokens.plan_usage_granted,
            "id_token": tokens.id_token,
        }

    cases = []
    for status, answer in TOKEN_ANSWERS:
        body = answer if isinstance(answer, str) else json.dumps(answer)
        cases.append({"status": status, "body": body, "result": asyncio.run(ask(status, body))})
    return cases


def prime(dice: random.Random) -> int:
    def likely(number: int) -> bool:
        return all(pow(base, number - 1, number) == 1 for base in (2, 3, 5, 7, 11, 13))

    while True:
        number = dice.getrandbits(1024) | (0b11 << 1022) | 1
        if likely(number) and (number - 1) % 65537:
            return number


def rsa_key(seed: int) -> rsa.RSAPrivateKey:
    dice = random.Random(seed)
    p, q = prime(dice), prime(dice)
    d = pow(65537, -1, (p - 1) * (q - 1))
    public = rsa.RSAPublicNumbers(65537, p * q)
    return rsa.RSAPrivateNumbers(
        p, q, d, d % (p - 1), d % (q - 1), rsa.rsa_crt_iqmp(p, q), public
    ).private_key()


def encoded(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def published(key: rsa.RSAPrivateKey, kid: str) -> dict[str, str]:
    numbers = key.public_key().public_numbers()
    return {
        "kty": "RSA",
        "kid": kid,
        "n": encoded(numbers.n.to_bytes(256, "big")),
        "e": encoded(numbers.e.to_bytes(3, "big")),
    }


def id_tokens() -> dict[str, Any]:
    ours, stranger = rsa_key(1), rsa_key(2)
    keys = [published(stranger, "other"), published(ours, "ours"), {"kid": "broken"}]
    claims = {
        "iss": oauth.CHATGPT_ISSUER,
        "aud": CLIENT,
        "sub": "user",
        "nonce": NONCE,
        "exp": FAR,
        "email": "some.one@example.com",
    }

    def token(
        change: dict[str, Any] | None = None,
        *,
        header: dict[str, Any] | None = None,
        key: rsa.RSAPrivateKey = ours,
        missing: str | None = None,
    ) -> str:
        head = {"alg": "RS256", "typ": "JWT", "kid": "ours"} | (header or {})
        body = {name: value for name, value in (claims | (change or {})).items() if name != missing}
        signed = ".".join(encoded(json.dumps(part).encode()) for part in (head, body))
        signature = key.sign(signed.encode(), padding.PKCS1v15(), hashes.SHA256())
        return f"{signed}.{encoded(signature)}"

    good = token()
    head, _, signature = good.split(".")
    changed = encoded(json.dumps(claims | {"sub": "somebody else"}).encode())
    tokens = {
        "good": good,
        "several audiences": token({"aud": ["other", CLIENT]}),
        "without an address": token(missing="email"),
        "an address that is no text": token({"email": 3}),
        "of another issuer": token({"iss": "https://auth.example.com"}),
        "for another client": token({"aud": "other"}),
        "without an audience": token(missing="aud"),
        "for another sign-in": token({"nonce": "old"}),
        "without a nonce": token(missing="nonce"),
        "expired": token({"exp": LONG_AGO}),
        "without an end": token(missing="exp"),
        "without a subject": token(missing="sub"),
        "with an empty subject": token({"sub": ""}),
        "with a changed subject": f"{head}.{changed}.{signature}",
        "signed by a stranger": token(key=stranger),
        "with an unknown key": token(header={"kid": "new"}),
        "with a broken key": token(header={"kid": "broken"}),
        "with the key of a stranger": token(header={"kid": "other"}),
        "unsigned": token(header={"alg": "none"}).rsplit(".", 1)[0] + ".",
        "by another method": token(header={"alg": "HS256"}),
        "cut": good.rsplit(".", 1)[0],
        "nonsense": "a.b.c",
    }

    async def verify(value: str) -> dict[str, Any]:
        async with server(200, json.dumps({"keys": keys})) as http:
            try:
                identity = await oauth.ChatGptIdTokenVerifier(http).verify(
                    value, client_id=CLIENT, nonce=NONCE
                )
            except oauth.ChatGptAuthError as error:
                return {"failure": error.code}
        return {"subject": identity.subject, "email": identity.email}

    return {
        "keys": keys,
        "tokens": [
            {"name": name, "token": value, "result": asyncio.run(verify(value))}
            for name, value in tokens.items()
        ],
    }


def stored() -> list[dict[str, Any]]:
    cases = []
    for email in ("some.one@example.com", '여우 "fox"@example.com', None):
        store = InMemorySecretStore()
        session = ChatGptSession(secret_store=lambda store=store: store)
        session.store_sign_in(
            client_id=CLIENT,
            tokens=oauth.token_set_from_response(GRANTED),
            identity=oauth.ChatGptIdentity(subject="user", email=email),
        )
        names = ("chatgpt_refresh_token", "chatgpt_client_id", "chatgpt_account")
        cases.append(
            {
                "subject": "user",
                "email": email,
                "secrets": {name: store.get(name) for name in names},
                "shown": session.status().email,
            }
        )
    return cases


def chatgpt() -> dict[str, Any]:
    return {
        "authorizations": authorizations(),
        "asked": [
            {"what": name} | asked(call)
            for name, call in (("exchange", exchange), ("refresh", refresh), ("revoke", revoke))
        ],
        "exchanges": token_answers(exchange, None),
        "refreshes": token_answers(refresh, "old/refresh+"),
        "stored": stored(),
    }


def openrouter() -> dict[str, Any]:
    client = OpenRouterPKCEClient(
        callback_origin="http://localhost:3000", relay_callback_url=OPENROUTER_PKCE_RELAY_URL
    )
    with patch("secrets.token_urlsafe", words):
        session = client.build_session()

    def ask(status: int, body: str, seen: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        with patch.object(
            network_clients, "external_async_client", lambda **_: server(status, body, seen)
        ):
            try:
                result = asyncio.run(
                    client.exchange_code(
                        code="a code",
                        code_verifier=session.code_verifier,
                        code_challenge_method="S256",
                    )
                )
            except OpenRouterAuthenticationError as error:
                return {
                    "reason": error.reason,
                    "stage": error.stage,
                    "status": error.status_code,
                    "message": error.message_key,
                }
        return {"key": result.api_key}

    seen: list[dict[str, Any]] = []
    ask(200, '{"key": "k"}', seen)
    bodies = ['{"key": " a key "}', '{"key": " "}', '{"key": 3}', "{}", "[]", "nonsense"]
    answers = [(200, body) for body in bodies] + [
        (status, '{"key": "k"}')
        for status in (201, 302, 400, 401, 403, 404, 408, 429, 500, 503, 504)
    ]
    return {
        "authorization": {
            "verifier": session.code_verifier,
            "state": session.state,
            "url": session.authorization_url,
        },
        "asked": seen,
        "answers": [
            {"status": status, "body": body, "result": ask(status, body)}
            for status, body in answers
        ],
    }


def pages() -> dict[str, str]:
    locales = sorted(path.stem for path in LOCALES.glob("*.json"))
    return {
        locale: render_oauth_callback_completion_page(locale=locale).decode()
        for locale in [*locales, "ko-KR", "xx"]
    }


def write(name: str, value: dict[str, Any]) -> None:
    def lines(value: object) -> str:
        if isinstance(value, list):
            items = ",\n".join(json.dumps(item, ensure_ascii=False) for item in value)
            return f"[\n{items}\n]"
        return json.dumps(value, ensure_ascii=False)

    text = ",\n".join(f"{json.dumps(key)}: {lines(item)}" for key, item in value.items())
    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / f"{name}.json").write_text("{\n" + text + "\n}\n", encoding="utf-8", newline="\n")


def main() -> None:
    write("pages", pages())
    write("chatgpt", chatgpt())
    write("id_tokens", id_tokens())
    write("openrouter", openrouter())


if __name__ == "__main__":
    main()
