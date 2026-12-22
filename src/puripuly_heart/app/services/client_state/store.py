from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

CONVERSATION_FEED = "conversation"
CHAT_FEED = "chat"
LEVEL_FEEDS = ("levels.self", "levels.peer")
FEEDS = (CONVERSATION_FEED, CHAT_FEED, *LEVEL_FEEDS)
_PRIVATE = {
    "live": CONVERSATION_FEED,
    "conversation": CONVERSATION_FEED,
    "chat": CHAT_FEED,
    "chat_messages": CHAT_FEED,
}


@dataclass(slots=True)
class _Section:
    value: object
    version: int


@dataclass(slots=True)
class _Collection:
    items: dict[str, tuple[int, object]] = field(default_factory=dict)
    version: int = 0


class StateStore:
    """The complete client-visible state, versioned so each client can be sent what changed."""

    def __init__(self) -> None:
        self.version = 0
        self._sections: dict[str, _Section] = {}
        self._collections: dict[str, _Collection] = {}
        self._observers: list[Callable[[], None]] = []

    def observe(self, callback: Callable[[], None]) -> Callable[[], None]:
        self._observers.append(callback)
        return lambda: self._observers.remove(callback)

    def section(self, name: str) -> object | None:
        entry = self._sections.get(name)
        return entry.value if entry is not None else None

    def items(self, name: str) -> dict[str, object]:
        collection = self._collections.get(name)
        return {key: item for key, (_, item) in collection.items.items()} if collection else {}

    def set(self, name: str, value: object) -> bool:
        current = self._sections.get(name)
        if current is not None and current.value == value:
            return False
        self.version += 1
        self._sections[name] = _Section(value, self.version)
        self._notify()
        return True

    def replace_items(self, name: str, items: Mapping[str, object]) -> bool:
        collection = self._collections.setdefault(name, _Collection())
        updated: dict[str, tuple[int, object]] = {}
        changed = list(items) != list(collection.items)
        version = self.version + 1
        for key, value in items.items():
            known = collection.items.get(key)
            if known is not None and known[1] == value:
                updated[key] = known
            else:
                updated[key] = (version, value)
                changed = True
        if not changed:
            return False
        self.version = version
        collection.items = updated
        collection.version = version
        self._notify()
        return True

    def put_item(self, name: str, key: str, value: object) -> bool:
        collection = self._collections.setdefault(name, _Collection())
        known = collection.items.get(key)
        if known is not None and known[1] == value:
            return False
        self.version += 1
        collection.items[key] = (self.version, value)
        collection.version = self.version
        self._notify()
        return True

    def drop_item(self, name: str, key: str) -> None:
        collection = self._collections.get(name)
        if collection is None or collection.items.pop(key, None) is None:
            return
        self.version += 1
        collection.version = self.version
        self._notify()

    def _notify(self) -> None:
        for callback in tuple(self._observers):
            callback()


class StateView:
    """What one client already holds."""

    def __init__(self, store: StateStore, feeds: frozenset[str]) -> None:
        self._store = store
        self.feeds = feeds
        self._version = 0
        self._sections: dict[str, int] = {}
        self._collections: dict[str, dict[str, int]] = {}
        self._full = True

    def watch(self, feeds: frozenset[str]) -> None:
        for name, feed in _PRIVATE.items():
            if feed not in feeds:
                self._sections.pop(name, None)
                self._collections.pop(name, None)
        self.feeds = feeds

    def reset(self) -> None:
        self._sections.clear()
        self._collections.clear()
        self._full = True

    def _allowed(self, name: str) -> bool:
        feed = _PRIVATE.get(name)
        return feed is None or feed in self.feeds

    def take(self) -> dict[str, object] | None:
        store = self._store
        sections = {}
        for name, entry in store._sections.items():
            if self._allowed(name) and self._sections.get(name) != entry.version:
                sections[name] = entry.value
                self._sections[name] = entry.version
        collections = {}
        for name, collection in store._collections.items():
            if not self._allowed(name):
                continue
            known = self._collections.get(name)
            reset = known is None
            known = known or {}
            put = [
                value
                for key, (version, value) in collection.items.items()
                if known.get(key) != version
            ]
            drop = [key for key in known if key not in collection.items]
            order = list(collection.items)
            held = [key for key in known if key in collection.items]
            held.extend(key for key in order if key not in known)
            if put or drop or reset or held != order:
                collections[name] = {
                    "reset": reset,
                    "drop": drop,
                    "put": put,
                    "order": None if held == order else order,
                }
                self._collections[name] = {
                    key: version for key, (version, _) in collection.items.items()
                }
        if not sections and not collections and not self._full:
            return None
        message = {
            "type": "state",
            "version": store.version,
            "previous": None if self._full else self._version,
            "sections": sections,
            "collections": collections,
        }
        self._version = store.version
        self._full = False
        return message


__all__ = ["CHAT_FEED", "CONVERSATION_FEED", "FEEDS", "LEVEL_FEEDS", "StateStore", "StateView"]
