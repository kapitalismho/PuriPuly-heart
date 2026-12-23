from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar

from puripuly_heart.app.services.client_state.settings_fields import (
    SettingsProjection,
    project_settings,
)
from puripuly_heart.app.services.client_state.store import StateStore
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext

CORE = ""
origin: ContextVar[str] = ContextVar("client_state_origin", default=CORE)


class SettingsLedger:
    def __init__(
        self,
        store: StateStore,
        *,
        settings: Callable[[], AppSettingsVNext],
        loopback_target: Callable[[], str],
    ) -> None:
        self._store = store
        self._settings = settings
        self._loopback_target = loopback_target
        self._projection: SettingsProjection | None = None
        self._source: tuple[AppSettingsVNext, str] | None = None
        self._pending: set[str] = set()
        self._changed_at: dict[str, int] = {}
        self.revision = 1

    def touched(self) -> None:
        self._pending.add(origin.get())
        self._source = None

    def refresh(self) -> None:
        source = (self._settings(), self._loopback_target())
        if self._source is not None:
            settings, target = self._source
            unannounced = settings is not source[0] and settings != source[0]
            if unannounced or target == source[1]:
                return
        projection = project_settings(source[0], loopback_target=source[1])
        authors, self._pending = self._pending or {CORE}, set()
        self._source = source
        if projection == self._projection:
            return
        if self._projection is not None:
            self.revision += 1
            self._changed_at.update(dict.fromkeys(authors, self.revision))
        self._projection = projection
        self._store.set(
            "settings",
            {
                "revision": self.revision,
                "values": projection.values,
                "withheld": list(projection.withheld),
            },
        )

    def changed_elsewhere(self, base: int | None, session: str) -> bool:
        self.refresh()
        if base is None or base > self.revision:
            return True
        return any(
            revision > base for author, revision in self._changed_at.items() if author != session
        )


__all__ = ["SettingsLedger", "origin"]
