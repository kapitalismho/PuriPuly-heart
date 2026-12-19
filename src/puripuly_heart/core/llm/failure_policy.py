from __future__ import annotations

import asyncio

import httpx

_RETRYABLE_STATUS_CODES = frozenset({408, 425, 429})


def is_retryable_provider_error(error: BaseException) -> bool:
    if isinstance(error, asyncio.CancelledError):
        return False
    from puripuly_heart.core.error_messages import provider_http_status

    status_code = provider_http_status(error)
    if status_code is not None:
        return status_code in _RETRYABLE_STATUS_CODES or 500 <= status_code <= 599
    if isinstance(
        error,
        (
            httpx.TimeoutException,
            httpx.TransportError,
            TimeoutError,
            ConnectionError,
            OSError,
        ),
    ):
        return True
    return True


__all__ = ["is_retryable_provider_error"]
