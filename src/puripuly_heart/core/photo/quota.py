from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from puripuly_heart.core.owned_thread import run_owned_thread_call

from .protocol import GEMINI_PHOTO_DAILY_LIMIT


def pacific_today() -> date:
    return datetime.now(ZoneInfo("America/Los_Angeles")).date()


class HeliumQuota:
    def __init__(self, path: Path | None = None, *, today: Callable[[], date] = pacific_today):
        self._path = path
        self.today = today
        self._day = today()
        self._used = 0
        self._lock = asyncio.Lock()
        if path is not None:
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
            except ValueError, OSError:
                return
            if isinstance(saved, dict) and saved.get("day") == self._day.isoformat():
                used = saved.get("used")
                if type(used) is int and 0 <= used <= GEMINI_PHOTO_DAILY_LIMIT:
                    self._used = used

    @property
    def remaining(self) -> int:
        return GEMINI_PHOTO_DAILY_LIMIT - (self._used if self._day == self.today() else 0)

    async def record(self, day: date, *, exhausted: bool = False) -> None:
        async with self._lock:
            if day != self.today():
                return
            if day != self._day:
                self._day = day
                self._used = 0
            if self._used == GEMINI_PHOTO_DAILY_LIMIT:
                return
            self._used = GEMINI_PHOTO_DAILY_LIMIT if exhausted else self._used + 1
            if self._path is not None:
                try:
                    await run_owned_thread_call(self._save)
                except OSError:
                    logging.getLogger(__name__).warning("photo_quota_save_failed")

    def _save(self) -> None:
        assert self._path is not None
        temp = self._path.with_suffix(".tmp")
        temp.write_text(
            json.dumps({"day": self._day.isoformat(), "used": self._used}), encoding="utf-8"
        )
        temp.replace(self._path)
