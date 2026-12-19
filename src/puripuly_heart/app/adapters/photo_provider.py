from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from puripuly_heart.app.adapters.photo_access import PhotoManagedCredentialOwner, photo_token_error
from puripuly_heart.app.ports.agent_chat import AgentTokenPort, AgentTransportError
from puripuly_heart.app.ports.settings_secrets import SettingsSecretStorePort
from puripuly_heart.config.photo_server import (
    PHOTO_COORDINATES,
    photo_endpoint,
    validate_photo_extra_body,
)
from puripuly_heart.config.service_endpoints import DEFAULT_PHOTO_RELAY_ENDPOINT
from puripuly_heart.config.settings_vnext.schema import PhotoIntent
from puripuly_heart.core import network_clients
from puripuly_heart.core.chatgpt.session import ChatGptSession
from puripuly_heart.core.external_network import NetworkConfigurationError
from puripuly_heart.core.first_party_http import response_evidence
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.photo.coordinates import (
    calibrated_coordinates,
    calibration_request,
    inferred_coordinates,
)
from puripuly_heart.core.photo.lifecycle import PhotoRoute
from puripuly_heart.core.photo.parsing import PhotoBlockParser, PhotoParseError
from puripuly_heart.core.photo.protocol import GEMINI_PHOTO_FALLBACK_MODEL, PhotoProviderError
from puripuly_heart.core.photo.quota import HeliumQuota
from puripuly_heart.providers.photo import (
    OpenAIPhotoConnection,
    OpenRouterPhotoConnection,
    RelayPhotoConnection,
    first_party_photo_http_error,
    make_photo_connection,
    report_first_party_photo_transport_failure,
)
from puripuly_heart.providers.photo_custom import CustomPhotoConnection, PhotoChatClient


def photo_route_kind(route: PhotoRoute | None) -> str | None:
    if route is None:
        return None
    if route.identity == "luna":
        return "chatgpt"
    if route.identity.startswith("google-"):
        return "gemini"
    if route.identity.startswith("openai-"):
        return "openai"
    if route.identity.startswith("custom-"):
        return "custom"
    if route.identity in ("managed-luna", "benchmark-managed-openrouter-luna"):
        return "managed"
    return None


_CALIBRATION_TIMEOUT = 300.0


@dataclass(slots=True)
class _CustomServer:
    identity: str
    client: PhotoChatClient
    coordinates: str | None
    calibration_revision: int = 0


@dataclass(slots=True)
class PhotoProviderAdapter:
    session: ChatGptSession
    secret_store: Callable[[], SettingsSecretStorePort]
    token_owner: AgentTokenPort | None = None
    relay_endpoint: str = DEFAULT_PHOTO_RELAY_ENDPOINT
    allow_loopback_http: bool = False
    benchmark_route: str | None = None
    broker_base_url: Callable[[], str] = lambda: ""
    installation_id: Callable[[], Awaitable[str]] | None = None
    selected_route: Callable[[], str] = lambda: "managed"
    photo_settings: Callable[[], PhotoIntent] = PhotoIntent
    calibration_path: Path | None = None
    helium: HeliumQuota = field(default_factory=HeliumQuota)
    _custom: _CustomServer | None = field(default=None, init=False, repr=False)
    _comparison_access: PhotoManagedCredentialOwner | None = field(default=None, init=False)
    _http: httpx.AsyncClient | None = field(default=None, init=False)
    _allowance_seen: tuple[int, int, date] | None = field(default=None, init=False)

    async def resolve_route(self) -> PhotoRoute | None:
        route = self.benchmark_route or self.selected_route()
        if route == "custom":
            settings = self.photo_settings()
            try:
                key = await run_owned_thread_call(lambda: self.secret_store().get("photo_api_key"))
            except Exception:
                return None
            if settings != self.photo_settings() or self.selected_route() != "custom":
                return None
            return self._custom_route(settings, (key or "").strip())
        if route == "chatgpt":
            return await run_owned_thread_call(self._chatgpt_route)
        if route == "gemini":
            return await run_owned_thread_call(self._gemini_route)
        if route == "managed":
            if self.token_owner is None:
                return None
            return PhotoRoute("managed-luna", self._managed)
        if route == "managed-openrouter":
            if self.token_owner is None or self.installation_id is None:
                return None
            if self._comparison_access is None:
                self._comparison_access = PhotoManagedCredentialOwner(
                    self.token_owner,
                    self.installation_id,
                    self.broker_base_url,
                    self.secret_store,
                    self._client,
                    allow_loopback_http=self.allow_loopback_http,
                )
            return PhotoRoute("benchmark-managed-openrouter-luna", self._managed_openrouter)
        if route in ("openai", "openai-api"):
            return await run_owned_thread_call(self._openai_route)
        if route != "personal":
            raise ValueError("unsupported photo access")
        return await run_owned_thread_call(self._observe_route)

    def _custom_route(self, settings: PhotoIntent, key: str) -> PhotoRoute | None:
        model = settings.model.strip()
        mode = settings.coordinates
        if (
            not model
            or mode not in PHOTO_COORDINATES
            or (key and not (key.isascii() and key.isprintable()))
        ):
            return None
        try:
            endpoint = photo_endpoint(settings.base_url)
            validate_photo_extra_body(settings.extra_body)
        except ValueError:
            return None
        digest = hashlib.sha256(
            json.dumps(
                [settings.base_url, settings.model, key, mode, settings.extra_body], sort_keys=True
            ).encode()
        ).hexdigest()
        identity = "custom-" + digest
        server = self._custom
        if server is None or server.identity != identity:
            coordinates = inferred_coordinates(model) if mode == "auto" else mode
            if coordinates is None and self.calibration_path is not None:
                with contextlib.suppress(OSError, ValueError):
                    saved = json.loads(self.calibration_path.read_text(encoding="utf-8"))
                    if (
                        isinstance(saved, dict)
                        and saved.get("identity") == identity
                        and saved.get("coordinates") in PHOTO_COORDINATES[1:]
                    ):
                        coordinates = saved["coordinates"]
            server = _CustomServer(
                identity, PhotoChatClient(endpoint, model, key, settings.extra_body), coordinates
            )
            self._custom = server
        return PhotoRoute(
            identity,
            lambda _: CustomPhotoConnection(server.client, lambda: self._coordinates(server)),
        )

    @property
    def custom_coordinates(self) -> str | None:
        return self._custom.coordinates if self._custom is not None else None

    async def _coordinates(self, server: _CustomServer, *, force: bool = False) -> str:
        if not force and server.coordinates is not None:
            return server.coordinates
        revision = server.calibration_revision
        jpeg, prompt = calibration_request()
        parser = PhotoBlockParser(custom=True)
        try:
            async with asyncio.timeout(_CALIBRATION_TIMEOUT):
                async with contextlib.aclosing(server.client.stream(jpeg, prompt)) as stream:
                    async for text in stream:
                        parser.feed(text)
                result = calibrated_coordinates(parser.finish())
                current = await self.resolve_route()
        except TimeoutError:
            raise PhotoProviderError("photo_timeout", retryable=False) from None
        except PhotoParseError:
            raise PhotoProviderError("photo_coordinates_uncertain", retryable=False) from None
        if current is None or current.identity != server.identity or server is not self._custom:
            raise PhotoProviderError("photo_route_changed", retryable=False)
        if revision != server.calibration_revision:
            if server.coordinates != result:
                raise PhotoProviderError("photo_coordinates_uncertain", retryable=False)
            return result
        server.calibration_revision += 1
        server.coordinates = result
        if self.calibration_path is not None:
            with contextlib.suppress(OSError):
                self.calibration_path.write_text(
                    json.dumps({"identity": server.identity, "coordinates": result}),
                    encoding="utf-8",
                )
        return result

    async def test_coordinates(self) -> str:
        route = await self.resolve_route()
        settings = self.photo_settings()
        if (
            photo_route_kind(route) != "custom"
            or self._custom is None
            or settings.coordinates != "auto"
            or inferred_coordinates(settings.model) is not None
        ):
            raise ValueError("photo calibration unavailable")
        try:
            return await self._coordinates(self._custom, force=True)
        except PhotoProviderError, OSError:
            raise ValueError("photo calibration failed") from None

    async def allowance(self) -> tuple[int, int] | None:
        endpoint = urlsplit(self.relay_endpoint)
        if (
            self.token_owner is None
            or not endpoint.hostname
            or endpoint.path != "/v1/photo"
            or endpoint.query
            or endpoint.fragment
            or not (
                endpoint.scheme == "https"
                or self.allow_loopback_http
                and endpoint.scheme == "http"
                and endpoint.hostname in {"127.0.0.1", "::1"}
            )
        ):
            return None
        try:
            token = await self.token_owner.get_token()
            async with network_clients.external_async_client(
                timeout=httpx.Timeout(20), follow_redirects=False
            ) as client:
                response = await client.post(
                    self.relay_endpoint + "/allowance",
                    json={},
                    headers={
                        "Authorization": f"Bearer {token}",
                        "User-Agent": network_clients.first_party_user_agent(),
                    },
                )
            if response.status_code != 200 or "response_shape" in response_evidence(
                response, body=response.content
            ):
                error = first_party_photo_http_error(
                    response, operation="photo_relay_allowance", body=response.content
                )
                if error.code == "photo_authentication_failed":
                    self.token_owner.invalidate(token)
                return None
            body = response.json()
        except AgentTransportError as error:
            photo_token_error(error)
            return None
        except (httpx.RequestError, OSError) as error:
            report_first_party_photo_transport_failure(error, operation="photo_relay_allowance")
            return None
        except Exception:
            return None
        if not isinstance(body, dict):
            return None
        remaining = body.get("remaining")
        allowance = body.get("allowance")
        if (
            type(remaining) is not int
            or type(allowance) is not int
            or allowance < 1
            or not 0 <= remaining <= allowance
        ):
            return None
        self._allowance_seen = (remaining, allowance, datetime.now(timezone.utc).date())
        return remaining, allowance

    def cached_allowance(self) -> tuple[int, int] | None:
        seen = self._allowance_seen
        if seen is None or seen[2] != datetime.now(timezone.utc).date():
            return None
        return seen[0], seen[1]

    async def _managed_exhausted(self) -> bool:
        cached = self.cached_allowance()
        if cached is not None and cached[0] == 0:
            return True
        try:
            async with asyncio.timeout(2):
                current = await self.allowance()
        except TimeoutError:
            return False
        return current is not None and current[0] == 0

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = network_clients.external_async_client(
                timeout=httpx.Timeout(240, connect=20),
                follow_redirects=False,
                limits=httpx.Limits(
                    max_connections=1, max_keepalive_connections=1, keepalive_expiry=30
                ),
            )
        return self._http

    async def _token(self) -> str:
        if self.token_owner is None:
            raise PhotoProviderError("photo_authentication_failed", retryable=False)
        try:
            return await self.token_owner.get_token()
        except AgentTransportError as error:
            raise photo_token_error(error) from None

    def _managed(self, model: str | None):
        if model not in (None, "gpt-6-luna"):
            raise PhotoProviderError("photo_request_rejected", retryable=False)
        try:
            client = self._client()
        except NetworkConfigurationError as error:
            report_first_party_photo_transport_failure(error, operation="photo_relay")
            raise PhotoProviderError("photo_transport_failed", retryable=False) from None
        return RelayPhotoConnection(
            self.relay_endpoint,
            self._token,
            client=client,
            allow_loopback_http=self.allow_loopback_http,
            invalidate=self.token_owner.invalidate if self.token_owner is not None else None,
        )

    def _managed_openrouter(self, model: str | None):
        if model not in (None, "openai/gpt-6-luna") or self._comparison_access is None:
            raise PhotoProviderError("photo_request_rejected", retryable=False)
        return OpenRouterPhotoConnection(
            self._comparison_access.get_credential, client=self._client()
        )

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    def _observe_route(self) -> PhotoRoute | None:
        return self._chatgpt_route() or self._gemini_route()

    def _chatgpt_route(self) -> PhotoRoute | None:
        if self.session.status().signed_in is not True:
            return None
        return PhotoRoute(
            "luna",
            lambda model: make_photo_connection(
                route="luna", chatgpt_session=self.session, model=model
            ),
        )

    def _openai_route(self) -> PhotoRoute | None:
        try:
            key = self.secret_store().get("openai_api_key")
        except Exception:
            return None
        if not key:
            return None

        def connect(model: str | None):
            if model not in (None, "gpt-6-luna"):
                raise PhotoProviderError("photo_request_rejected", retryable=False)
            return OpenAIPhotoConnection(key, client=self._client())

        return PhotoRoute("openai-" + hashlib.sha256(key.encode()).hexdigest(), connect)

    def _gemini_route(self) -> PhotoRoute | None:
        try:
            key = self.secret_store().get("gemini_api_key")
        except Exception:
            return None
        if not key:
            return None
        managed = self.photo_settings().gemini_fallback == "managed"
        fallback = "gpt-6-luna" if managed else GEMINI_PHOTO_FALLBACK_MODEL

        def connect(model: str | None):
            if managed and model == fallback:
                return self._managed(model)
            return make_photo_connection(route="google", gemini_api_key=key, model=model)

        return PhotoRoute(
            f"google-{fallback}-" + hashlib.sha256(key.encode()).hexdigest(),
            connect,
            helium=self.helium,
            fallback_model=fallback,
            managed_exhausted=self._managed_exhausted if managed else None,
        )
