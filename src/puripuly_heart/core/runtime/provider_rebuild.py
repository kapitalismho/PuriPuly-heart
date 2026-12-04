from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from dataclasses import field as dataclass_field

ProviderFactory = Callable[[], object | Awaitable[object | None] | None]
ProviderReplacer = Callable[[object | None], Awaitable[object | None] | Awaitable[None]]


@dataclass(frozen=True, slots=True)
class ProviderRebuildOutcome:
    provider: object | None
    error: Exception | None = None


@dataclass(frozen=True, slots=True)
class ProviderRuntimeRebuildService:
    _llm_rebuild_lock: asyncio.Lock = dataclass_field(
        default_factory=asyncio.Lock,
        compare=False,
        repr=False,
    )

    async def rebuild_llm_provider(
        self,
        *,
        replace_provider: ProviderReplacer,
        create_provider: ProviderFactory,
    ) -> ProviderRebuildOutcome:
        async with self._llm_rebuild_lock:
            outcome = await self._create_provider(create_provider)
            await replace_provider(outcome.provider)
            return outcome

    async def _create_provider(self, create_provider: ProviderFactory) -> ProviderRebuildOutcome:
        try:
            result = create_provider()
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:
            return ProviderRebuildOutcome(provider=None, error=exc)
        return ProviderRebuildOutcome(provider=result, error=None)


__all__ = [
    "ProviderRebuildOutcome",
    "ProviderRuntimeRebuildService",
]
