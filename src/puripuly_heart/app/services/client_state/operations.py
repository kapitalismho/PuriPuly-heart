from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from puripuly_heart.app.services.client_state.commands import Call, Outcome
from puripuly_heart.app.services.client_state.store import StateStore

RETAINED = 64
CAPACITY = 256
SECRET_RESULTS = frozenset({"credentials.reveal"})


class Recipient(Protocol):
    def post(self, message: dict[str, Any]) -> None: ...


@dataclass(slots=True)
class Operation:
    call: Call
    command: str
    signature: str
    task: asyncio.Task[None] | None = None
    outcome: Outcome | None = None
    progress_percent: int | None = None
    recipients: list[Recipient] = field(default_factory=list)


def _signature(command: str, arguments: Mapping[str, object], revision: int | None) -> str:
    encoded = json.dumps([command, arguments, revision], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class Operations:
    def __init__(self, store: StateStore) -> None:
        self._store = store
        self._entries: dict[str, Operation] = {}
        store.replace_items("operations", {})

    @property
    def active(self) -> tuple[Operation, ...]:
        return tuple(entry for entry in self._entries.values() if entry.outcome is None)

    @property
    def full(self) -> bool:
        return len(self.active) >= CAPACITY

    def running(self, *commands: str) -> bool:
        return any(entry.command in commands for entry in self.active)

    def get(self, identifier: str) -> Operation | None:
        return self._entries.get(identifier)

    def matches(
        self,
        operation: Operation,
        command: str,
        arguments: Mapping[str, object],
        revision: int | None,
    ) -> bool:
        return operation.signature == _signature(command, arguments, revision)

    def join(self, operation: Operation, recipient: Recipient) -> None:
        if operation.outcome is not None:
            recipient.post(self._finished(operation))
        elif recipient not in operation.recipients:
            operation.recipients.append(recipient)

    def begin(
        self,
        command: str,
        call: Call,
        recipient: Recipient,
        start: Callable[[Operation], asyncio.Task[None]],
    ) -> Operation:
        operation = Operation(
            call,
            command,
            _signature(command, call.arguments, call.revision),
            recipients=[recipient],
        )
        self._entries[call.id] = operation
        self._publish(operation)
        operation.task = start(operation)
        return operation

    def progress(self, operation: Operation, percent: int | None) -> None:
        if operation.outcome is None:
            operation.progress_percent = percent
            self._publish(operation)

    def finish(self, operation: Operation, outcome: Outcome) -> None:
        operation.outcome = outcome
        operation.call.arguments = {}
        self._publish(operation)
        message = self._finished(operation)
        for recipient in operation.recipients:
            recipient.post(message)
        operation.recipients.clear()
        if operation.command in SECRET_RESULTS:
            operation.outcome = replace(outcome, result=None)
        settled = [key for key, entry in self._entries.items() if entry.outcome is not None]
        for key in settled[:-RETAINED]:
            self._entries.pop(key)
            self._store.drop_item("operations", key)

    def _publish(self, operation: Operation) -> None:
        self._store.put_item("operations", operation.call.id, self._describe(operation))

    @staticmethod
    def _describe(operation: Operation) -> dict[str, object]:
        outcome = operation.outcome
        return {
            "id": operation.call.id,
            "command": operation.command,
            "status": outcome.status if outcome is not None else "running",
            "progress_percent": operation.progress_percent if outcome is None else None,
            "code": outcome.code if outcome is not None else None,
            "message": (
                outcome.message.to_json()
                if outcome is not None and outcome.message is not None
                else None
            ),
            "field": outcome.field if outcome is not None else None,
            "needs": (
                outcome.needs.to_json()
                if outcome is not None and outcome.needs is not None
                else None
            ),
            "diagnostic_id": outcome.diagnostic_id if outcome is not None else None,
        }

    def _finished(self, operation: Operation) -> dict[str, Any]:
        result = operation.outcome.result
        return {
            "type": "finished",
            "id": operation.call.id,
            "operation": self._describe(operation),
            "result": dict(result) if result is not None else None,
        }


__all__ = ["Operation", "Operations", "Recipient"]
