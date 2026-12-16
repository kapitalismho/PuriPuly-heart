from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from puripuly_heart.core.llm.failure_policy import is_retryable_provider_error
from puripuly_heart.providers.llm.error_details import LLMResponseError
from puripuly_heart.providers.llm.openrouter import OpenRouterResponseError


class _ManagedDiagnosticsError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__("managed")
        self.diagnostics = SimpleNamespace(
            failure_diagnostics=SimpleNamespace(status_code=status)
        )


@pytest.mark.parametrize("status", [400, 401, 402, 403, 413])
def test_nonretryable_http_statuses_do_not_retry(status: int) -> None:
    assert not is_retryable_provider_error(OpenRouterResponseError(status))


@pytest.mark.parametrize("status", [408, 425, 429, 500, 502, 503])
def test_retryable_http_statuses_retry(status: int) -> None:
    assert is_retryable_provider_error(OpenRouterResponseError(status))


@pytest.mark.parametrize(
    ("status", "expected"),
    [(401, False), (403, False), (413, False), (429, True), (503, True)],
)
def test_managed_nested_diagnostics_status_is_classified(status: int, expected: bool) -> None:
    assert is_retryable_provider_error(_ManagedDiagnosticsError(status)) is expected


@pytest.mark.parametrize(
    ("status", "expected"),
    [(403, False), (429, True), (503, True)],
)
def test_httpx_status_error_is_classified(status: int, expected: bool) -> None:
    request = httpx.Request("POST", "https://example.invalid")
    response = httpx.Response(status, request=request)
    error = httpx.HTTPStatusError("http", request=request, response=response)
    assert is_retryable_provider_error(error) is expected


def test_network_and_malformed_errors_are_retryable() -> None:
    assert is_retryable_provider_error(TimeoutError("timed out"))
    assert is_retryable_provider_error(ConnectionError("connection lost"))
    assert is_retryable_provider_error(LLMResponseError("malformed", provider="openrouter"))


def test_cancelled_error_is_not_retryable() -> None:
    assert not is_retryable_provider_error(asyncio.CancelledError())
