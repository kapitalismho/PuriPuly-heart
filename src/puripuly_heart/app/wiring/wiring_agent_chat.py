from __future__ import annotations

import os
from pathlib import Path

from puripuly_heart import __version__
from puripuly_heart.app.adapters.agent_relay_auth import AgentRelayTokenOwner
from puripuly_heart.app.adapters.agent_relay_transport import AgentRelayTransport
from puripuly_heart.app.ports.managed_identity_state import ManagedIdentityStatePort
from puripuly_heart.app.services.canonical_settings_persistence import SettingsOwner
from puripuly_heart.app.wiring.wiring_installation_broker import agent_broker_url
from puripuly_heart.app.wiring.wiring_managed_auth_factory import (
    managed_identity_state_port_from_vnext,
)
from puripuly_heart.app.wiring.wiring_secrets_factory import create_secret_store
from puripuly_heart.config.service_endpoints import DEFAULT_AGENT_RELAY_ENDPOINT
from puripuly_heart.core.installation_auth import (
    InstallationAuth,
    RotationRequest,
    managed_broker_base_url,
)
from puripuly_heart.core.managed_identity import ManagedIdentityBundle
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.storage.secrets import SecretStore
from puripuly_heart.runtime_layout import current_runtime_layout


def compose_relay_token_owner(
    *, settings: SettingsOwner, config_path: Path, installation_auth: InstallationAuth | None = None
) -> AgentRelayTokenOwner:
    source = current_runtime_layout().host_kind == "source"
    owner = installation_auth or InstallationAuth()

    def broker_url() -> str:
        return agent_broker_url(settings.require_canonical())

    def local_state() -> tuple[ManagedIdentityStatePort, SecretStore, str]:
        current = settings.require_canonical()
        state = managed_identity_state_port_from_vnext(settings, current)
        secrets = create_secret_store(current.intent.secrets, config_path=config_path)
        return state, secrets, current.intent.translation.openrouter_broker_base_url

    async def identity(origin: str, rotate: RotationRequest) -> ManagedIdentityBundle:
        state, secrets, configured_url = await run_owned_thread_call(local_state)
        configured_origin = managed_broker_base_url(configured_url, allow_loopback_http=source)
        return await owner.prepare(
            state, secrets, configured_origin, rotate if configured_origin == origin else None
        )

    async def installation_id() -> str:
        state, secrets, _ = await run_owned_thread_call(local_state)
        return (await owner.local_bundle(state, secrets)).installation_id

    return AgentRelayTokenOwner(
        broker_url, identity, installation_id, app_version=__version__, allow_loopback_http=source
    )


def compose_agent_transport(
    *,
    settings: SettingsOwner,
    config_path: Path,
    token_owner: AgentRelayTokenOwner | None = None,
) -> AgentRelayTransport | None:
    endpoint = os.environ.get("PURIPULY_AGENT_RELAY_URL", DEFAULT_AGENT_RELAY_ENDPOINT)
    if not endpoint:
        return None
    token_owner = token_owner or compose_relay_token_owner(
        settings=settings, config_path=config_path
    )
    return AgentRelayTransport(
        endpoint, token_owner, allow_loopback_http=current_runtime_layout().host_kind == "source"
    )
