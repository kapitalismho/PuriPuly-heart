from __future__ import annotations

import ipaddress
import json
import re
from urllib.parse import urlsplit

from puripuly_heart.config.settings_vnext.preset_projection import contains_private_provider_options

PHOTO_COORDINATES = ("auto", "normalized_xyxy", "normalized_yxyx", "pixel_xyxy")
_RESERVED = {
    "model",
    "messages",
    "stream",
    "streamoptions",
    "n",
    "tools",
    "toolchoice",
    "functions",
    "functioncall",
    "input",
    "image",
    "images",
    "imageurl",
    "modalities",
    "extrabody",
    "extraquery",
    "baseurl",
    "proxy",
    "maxtokens",
    "maxcompletiontokens",
    "store",
    "websearchoptions",
}


def photo_endpoint(value: str) -> str:
    value = value.strip().rstrip("/")
    parts = urlsplit(value)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.port == 0
        or parts.netloc.endswith(":")
        or parts.username is not None
        or "%" in parts.netloc
        or re.search(r"[\s\x00-\x1f\x7f\\?#]", value)
        or ("[" in parts.netloc and not re.fullmatch(r"\[[^\]]+\](?::\d+)?", parts.netloc))
    ):
        raise ValueError("invalid photo server URL")
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+){3}", parts.hostname):
        ipaddress.IPv4Address(parts.hostname)
    if parts.path.endswith("/chat/completions"):
        return value
    if not parts.path:
        value += "/v1"
    return value + "/chat/completions"


def validate_photo_extra_body(body: dict[str, object]) -> None:
    if not isinstance(body, dict):
        raise ValueError("expected a JSON object")

    if contains_private_provider_options(body):
        raise ValueError("unsafe photo server option")

    def visit(value: object, *, schema: bool = False) -> None:
        if isinstance(value, dict):
            for name, item in value.items():
                key = re.sub(r"[^a-z0-9]", "", name.lower())
                if (not schema and key in _RESERVED) or "header" in key or key.endswith("auth"):
                    raise ValueError("unsafe photo server option")
                visit(item, schema=schema or (value is body and name == "response_format"))
        elif isinstance(value, list):
            for item in value:
                visit(item, schema=schema)

    visit(body)
    json.dumps(body, allow_nan=False)


def parse_photo_extra_body(text: str) -> dict[str, object]:
    body = json.loads(text.strip() or "{}")
    validate_photo_extra_body(body)
    return body
