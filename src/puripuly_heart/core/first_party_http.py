from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING

from puripuly_heart.core.network_diagnostics import TRANSPORT_ENUM_FIELDS

if TYPE_CHECKING:
    import httpx

_CF_RAY = re.compile(r"[0-9a-fA-F]{16}(?:-[A-Z]{3})?")
_HTML_START = re.compile(rb"(?:<!doctype\s+html\b|<(?:html|head|body|title)(?=[\s>/]))", re.I)


def is_cf_ray(value: object) -> bool:
    return type(value) is str and _CF_RAY.fullmatch(value) is not None


def response_media_type(response: httpx.Response) -> str:
    return response.headers.get("content-type", "").partition(";")[0].strip().lower()


def response_evidence(response: httpx.Response, *, body: bytes | bytearray = b"") -> dict[str, str]:
    fields = {}
    ray = response.headers.get("cf-ray", "")
    if is_cf_ray(ray):
        fields["cf_ray"] = ray
    if response.headers.get("cf-mitigated", "").strip().lower() == "challenge":
        fields["response_shape"] = "edge_challenge"
    elif response_media_type(response) in {"text/html", "application/xhtml+xml"} or (
        _HTML_START.match(body[:512].removeprefix(b"\xef\xbb\xbf").lstrip())
    ):
        fields["response_shape"] = "html"
    return fields


def first_party_response_fields(response: httpx.Response) -> dict[str, str]:
    connection = response.extensions.get("connection_diagnostics", {})
    fields = {
        key: value
        for key in ("transport", "tls_source", "tls_backend", "proxy_source")
        if type(value := connection.get(key)) is str and value in TRANSPORT_ENUM_FIELDS[key]
    }
    fields.update(response_evidence(response))
    return fields


def broker_rate_limit_ms(response: httpx.Response, error: Mapping[str, object]) -> int:
    milliseconds = error.get("retry_after_ms")
    if (
        error.get("code") == "rate_limited"
        and error.get("class") == "retryable"
        and type(milliseconds) in (int, float)
        and 0 < milliseconds <= 86_400_000
    ):
        return int(max(1000, milliseconds))
    header = response.headers.get("retry-after", "")
    if len(header) <= 5 and header.isascii() and header.isdecimal() and 0 < int(header) <= 86_400:
        return int(header) * 1000
    return 30_000
