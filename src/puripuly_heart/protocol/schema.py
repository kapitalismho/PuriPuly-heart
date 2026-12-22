from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "data" / "protocol" / "client.schema.json"
_TYPES: dict[str, type | tuple[type, ...]] = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "integer": int,
    "number": (int, float),
    "null": type(None),
}
_PREFIX = "#/$defs/"


class SchemaError(ValueError):
    """A message does not match the protocol. Never carries the offending value."""

    def __init__(self, path: str, rule: str) -> None:
        self.path = path or "$"
        self.rule = rule
        super().__init__(f"{self.path}: {rule}")


@lru_cache(maxsize=1)
def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def protocol_version() -> int:
    return load_schema()["x-protocol"]


def definition(name: str) -> dict:
    return load_schema()["$defs"][name]


def command_arguments() -> dict[str, str]:
    return {
        name: item["$ref"].removeprefix(_PREFIX)
        for name, item in definition("CommandArguments")["properties"].items()
    }


def validate(name: str, value: object) -> None:
    _check(definition(name), value, "")


def _matches(expected: str, value: object) -> bool:
    if isinstance(value, bool):
        return expected == "boolean"
    return isinstance(value, _TYPES[expected])


def _check(schema: Mapping[str, object], value: object, path: str) -> None:
    if "$ref" in schema:
        _check(definition(str(schema["$ref"]).removeprefix(_PREFIX)), value, path)
        return
    for part in schema.get("allOf", ()):
        _check(part, value, path)
    options = schema.get("oneOf") or schema.get("anyOf")
    if options is not None:
        _check_options(options, value, path)
    if "const" in schema and (value != schema["const"] or type(value) is not type(schema["const"])):
        raise SchemaError(path, "unexpected value")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaError(path, "unsupported value")
    expected = schema.get("type")
    if expected is not None:
        names = expected if isinstance(expected, list) else [expected]
        if not any(_matches(name, value) for name in names):
            raise SchemaError(path, "expected " + " or ".join(names))
    if isinstance(value, dict):
        _check_object(schema, value, path)
    elif isinstance(value, list):
        _check_array(schema, value, path)
    elif isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            raise SchemaError(path, "too short")
        if len(value) > schema.get("maxLength", len(value)):
            raise SchemaError(path, "too long")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if value < schema.get("minimum", value) or value > schema.get("maximum", value):
            raise SchemaError(path, "out of range")


def _check_options(options: list, value: object, path: str) -> None:
    failure: SchemaError | None = None
    for option in options:
        resolved = option
        while "$ref" in resolved:
            resolved = definition(str(resolved["$ref"]).removeprefix(_PREFIX))
        kind = resolved.get("properties", {}).get("type", {}).get("const")
        if kind is not None and (not isinstance(value, dict) or value.get("type") != kind):
            continue
        try:
            _check(option, value, path)
        except SchemaError as exc:
            if kind is not None:
                raise
            failure = failure or exc
        else:
            return
    raise failure or SchemaError(path, "no matching form")


def _check_object(schema: Mapping[str, object], value: dict, path: str) -> None:
    properties = schema.get("properties", {})
    for name in schema.get("required", ()):
        if name not in value:
            raise SchemaError(path, f"missing {name}")
    extra = schema.get("additionalProperties", True)
    for name, item in value.items():
        child = f"{path}.{name}" if path else str(name)
        if name in properties:
            _check(properties[name], item, child)
        elif extra is False:
            raise SchemaError(path, "unknown field")
        elif isinstance(extra, dict):
            _check(extra, item, child)


def _check_array(schema: Mapping[str, object], value: list, path: str) -> None:
    if len(value) < schema.get("minItems", 0):
        raise SchemaError(path, "too few items")
    if len(value) > schema.get("maxItems", len(value)):
        raise SchemaError(path, "too many items")
    if schema.get("uniqueItems") and len({json.dumps(item) for item in value}) != len(value):
        raise SchemaError(path, "repeated item")
    items = schema.get("items")
    if items is not None:
        for index, item in enumerate(value):
            _check(items, item, f"{path}[{index}]")


__all__ = [
    "SCHEMA_PATH",
    "SchemaError",
    "command_arguments",
    "definition",
    "load_schema",
    "protocol_version",
    "validate",
]
