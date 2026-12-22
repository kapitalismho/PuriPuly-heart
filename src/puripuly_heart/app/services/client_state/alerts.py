from __future__ import annotations

from collections.abc import Mapping
from itertools import count

from puripuly_heart.app.message_catalog import known_message
from puripuly_heart.app.ports.client_messages import Message, message
from puripuly_heart.app.services.client_state.store import StateStore
from puripuly_heart.core.diagnostic_validation import (
    DIAGNOSTIC_SINK_DASHBOARD,
    redact_user_message_ref_for_sink,
)
from puripuly_heart.core.messages import UserErrorReport, UserMessageRef
from puripuly_heart.core.openrouter.managed_openrouter_release import (
    ManagedOpenRouterUserFacingError,
)

MAX_ALERTS = 20


def error_alert(payload: object) -> tuple[Message, str | None]:
    """Turn a reported failure into a message, keeping only values safe to show."""
    if isinstance(payload, ManagedOpenRouterUserFacingError) and known_message(payload.message_key):
        return Message(payload.message_key, dict(payload.message_kwargs)), None
    diagnostic_id = (
        payload.diagnostics.diagnostic_id if isinstance(payload, UserErrorReport) else None
    )
    reference = payload.message if isinstance(payload, UserErrorReport) else payload
    if not isinstance(reference, UserMessageRef) or not known_message(reference.key):
        return message("error.unknown"), diagnostic_id
    values: dict[str, object] = {
        name: value
        for name, value in redact_user_message_ref_for_sink(
            reference, DIAGNOSTIC_SINK_DASHBOARD
        ).params.items()
        if isinstance(value, str | int | float | bool)
    }
    category = values.get("category")
    if isinstance(category, str) and known_message(f"error.category.{category}"):
        values["category"] = message(f"error.category.{category}")
    return Message(reference.key, values), diagnostic_id


class AlertLog:
    """What the app has to tell the person, kept until someone dismisses it."""

    def __init__(self, store: StateStore) -> None:
        self._store = store
        self._numbers = count(1)
        self._alerts: dict[str, Mapping[str, object]] = {}
        store.set("alerts", [])

    def add(self, content: Message, *, tone: str, diagnostic_id: str | None = None) -> None:
        encoded = content.to_json()
        for identifier, alert in tuple(self._alerts.items()):
            if alert["message"] == encoded and alert["tone"] == tone:
                self._alerts.pop(identifier)
        identifier = str(next(self._numbers))
        self._alerts[identifier] = {
            "id": identifier,
            "message": encoded,
            "tone": tone,
            "diagnostic_id": diagnostic_id,
        }
        while len(self._alerts) > MAX_ALERTS:
            self._alerts.pop(next(iter(self._alerts)))
        self._publish()

    def dismiss(self, identifier: str) -> None:
        if self._alerts.pop(identifier, None) is not None:
            self._publish()

    def _publish(self) -> None:
        self._store.set("alerts", list(self._alerts.values()))


__all__ = ["AlertLog", "error_alert"]
