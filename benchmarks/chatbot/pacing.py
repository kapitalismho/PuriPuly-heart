from __future__ import annotations

import asyncio
import json
from asyncio import sleep
from collections import deque
from contextlib import asynccontextmanager
from heapq import nlargest
from time import monotonic

from puripuly_heart.app.ports.agent_chat import AgentTransportError
from puripuly_heart.app.services.agent_chat.modules import MODULES
from puripuly_heart.app.services.agent_chat.routing import classification_input

WINDOW_SECONDS = 60.1
GOOGLE_INTERVAL_SECONDS = 10.1
OPENROUTER_INTERVAL_SECONDS = 3.1
GOOGLE_TPM = 50_000
FRAMING_RESERVE = 1_024


def _json_bytes(value: object) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


async def wait_until(deadline: float) -> float:
    start = monotonic()
    if start >= deadline:
        return 0.0
    await sleep(deadline - start)
    return monotonic() - start


class MeasurementStopped(AgentTransportError):
    """Let the app finish its turn without dispatching another provider call."""


class MuseCampaignPacing:
    def __init__(self, classifier: dict) -> None:
        self.static_bound = _json_bytes({key: classifier[key] for key in ("model", "questions")})
        self.google_ready = self.muse_ready = monotonic() + WINDOW_SECONDS
        self._google_idle = asyncio.Event()
        self._google_idle.set()
        self._muse_lock = asyncio.Lock()
        self._receipts: deque[tuple[float, int]] = deque()
        self.stop_reason: str | None = None

    def stop(self, code: str) -> None:
        self.stop_reason = code
        raise MeasurementStopped(code)

    def _ensure_running(self) -> None:
        if self.stop_reason:
            raise MeasurementStopped(self.stop_reason)

    def _recent_tokens(self) -> int:
        now = monotonic()
        while self._receipts and self._receipts[0][0] <= now:
            self._receipts.popleft()
        return sum(tokens for _, tokens in self._receipts)

    def _reserve(self, items: list[dict]) -> int:
        return self.static_bound + FRAMING_RESERVE + len(items[0]["content"].encode("utf-8"))

    async def before_speak(self, text, messages) -> float:
        start = monotonic()
        await self._google_idle.wait()
        self._ensure_running()
        # The owner trims its active memory inside send(). Bound it outside its clock using
        # real message sizes; the actual production-serialized state is checked at dispatch.
        history = nlargest(
            4,
            (m for m in messages if m.role in ("user", "assistant")),
            key=lambda m: _json_bytes({"role": m.role, "content": m.text[:600]}),
        )
        preview = classification_input(
            text,
            recent_messages=history,
            active_task="\0" * 240,
            last_puri_action="\0" * 240,
            previous_modules=MODULES,
        )
        reserve = min(GOOGLE_TPM, self._reserve(preview))
        await wait_until(self.google_ready)
        while self._recent_tokens() + reserve > GOOGLE_TPM:
            await wait_until(self._receipts[0][0])
        return monotonic() - start

    def start_google(self, items: list[dict]) -> int:
        self._ensure_running()
        reserve = self._reserve(items)
        if reserve + self._recent_tokens() > GOOGLE_TPM:
            self.stop("classifier_input_exceeds_pacing_budget")
        self._google_idle.clear()
        return reserve

    def finish_google(self, reserve: int, response: dict | None) -> None:
        now = monotonic()
        usage = (response or {}).get("usage")
        tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
        known = type(tokens) is int and tokens > 0
        self.google_ready = now + GOOGLE_INTERVAL_SECONDS
        self._receipts.append((now + WINDOW_SECONDS, tokens if known else GOOGLE_TPM))
        self._google_idle.set()
        if known:
            if tokens > reserve:
                self.stop("classifier_usage_exceeded_reservation")
            # For these unchanged questions, total_input_tokens includes the fixed portion
            # plus this call's variable state. The total alone bounds the fixed portion.
            self.static_bound = min(self.static_bound, tokens)

    @asynccontextmanager
    async def muse(self):
        start = monotonic()
        async with self._muse_lock:
            self._ensure_running()
            await wait_until(self.muse_ready)
            self._ensure_running()
            try:
                yield monotonic() - start
            finally:
                self.muse_ready = monotonic() + OPENROUTER_INTERVAL_SECONDS
