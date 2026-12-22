from __future__ import annotations

import json
import logging
from typing import Any

from puripuly_heart.app.ports.client_messages import Message
from puripuly_heart.core.diagnostics import emit_failure, exception_diagnostics
from puripuly_heart.core.language import get_language_info
from puripuly_heart.core.messages import ErrorDiagnostics, UserMessageRef
from puripuly_heart.runtime_layout import current_runtime_layout

logger = logging.getLogger(__name__)

_I18N_DIR = "data/i18n"
_DEFAULT_LOCALE = "en"
_FALLBACK_LOCALE = "en"
_LOCALE_DISPLAY_ORDER = ("en", "ko", "zh-CN", "ja", "ru")
_LOCALE_DISPLAY_RANK = {code: index for index, code in enumerate(_LOCALE_DISPLAY_ORDER)}

_current_locale = _DEFAULT_LOCALE
_bundles: dict[str, dict[str, str]] = {}
_locale_cache: tuple[str, ...] | None = None
_failures: dict[str, ErrorDiagnostics] = {}


def localization_diagnostics() -> tuple[ErrorDiagnostics, ...]:
    return tuple(_failures.values())


def _record_failure(operation: str, error: Exception) -> None:
    diagnostics = exception_diagnostics(
        error,
        component="ui_i18n",
        operation=operation,
        code=(
            "localization_format_failed"
            if operation == "message_format"
            else "localization_resource_failed"
        ),
        category="invalid_response" if operation == "message_format" else "lifecycle",
    )
    _failures[operation] = diagnostics
    emit_failure(logger, diagnostics, severity="warning", disposition="degraded", stage=operation)


def _locale_display_sort_key(locale_code: str) -> tuple[int, str]:
    return (
        _LOCALE_DISPLAY_RANK.get(locale_code, len(_LOCALE_DISPLAY_ORDER)),
        locale_code.casefold(),
    )


def _load_bundle(locale: str) -> dict[str, str]:
    if locale in _bundles:
        return _bundles[locale]

    data: dict[str, str] = {}
    try:
        bundle_path = current_runtime_layout().package_resource(_I18N_DIR, f"{locale}.json")
        raw = json.loads(bundle_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("invalid_localization_bundle")
        data = {
            key: value
            for key, value in raw.items()
            if isinstance(key, str) and isinstance(value, str)
        }
    except Exception as exc:
        _record_failure("bundle_load", exc)

    _bundles[locale] = data
    return data


def available_locales() -> tuple[str, ...]:
    global _locale_cache
    if _locale_cache is not None:
        return _locale_cache

    locales: list[str] = []
    try:
        base = current_runtime_layout().package_resource(_I18N_DIR)
        for entry in base.iterdir():
            if not entry.is_file():
                continue
            name = entry.name
            if name.endswith(".json"):
                locales.append(name[:-5])
    except Exception as exc:
        _record_failure("locale_discovery", exc)
        locales = []

    if not locales:
        locales = [_DEFAULT_LOCALE]

    locales = sorted(locales, key=_locale_display_sort_key)

    _locale_cache = tuple(locales)
    return _locale_cache


def resolve_locale(locale: str | None) -> str:
    if not locale:
        return _DEFAULT_LOCALE
    candidates = available_locales()
    if locale in candidates:
        return locale
    base = locale.split("-")[0]
    if base in candidates:
        return base
    return _DEFAULT_LOCALE


def set_locale(locale: str | None) -> str:
    global _current_locale
    _current_locale = resolve_locale(locale)
    _load_bundle(_current_locale)
    _load_bundle(_FALLBACK_LOCALE)
    return _current_locale


def get_locale() -> str:
    return _current_locale


def t(key: str, *, default: str | None = None, **params: Any) -> str:
    value = _load_bundle(_current_locale).get(key)
    if value is None:
        value = _load_bundle(_FALLBACK_LOCALE).get(key)
    if value is None:
        value = default if default is not None else key
    if params:
        try:
            return value.format(**params)
        except Exception as exc:
            _record_failure("message_format", exc)
    return value


def t_for_locale(
    locale: str | None,
    key: str,
    *,
    default: str | None = None,
    **params: Any,
) -> str:
    resolved_locale = resolve_locale(locale)
    value = _load_bundle(resolved_locale).get(key)
    if value is None:
        value = _load_bundle(_FALLBACK_LOCALE).get(key)
    if value is None:
        value = default if default is not None else key
    if params:
        try:
            return value.format(**params)
        except Exception as exc:
            _record_failure("message_format", exc)
    return value


def localize_user_message_ref(message: UserMessageRef) -> str:
    params = dict(message.params)
    category = params.get("category")
    if isinstance(category, str) and category:
        params["category"] = t(f"error.category.{category}", default=category)
    return t(message.key, **params)


def localize_message(message: Message) -> str:
    return t(
        message.id,
        **{
            name: localize_message(value) if isinstance(value, Message) else value
            for name, value in message.values.items()
        },
    )


def language_name(code: str) -> str:
    info = get_language_info(code)
    if not info:
        return code
    return t(f"language.{info.code}", default=info.name)


def locale_label(locale_code: str) -> str:
    return t(f"locale.{locale_code}", default=locale_code)


def provider_label(provider_code: str) -> str:
    return t(f"provider.{provider_code}", default=provider_code)


_SOURCE_KEY_MAP = {
    "You": "source.you",
    "Mic": "source.mic",
    "Clipboard": "source.clipboard",
}


def source_label(source: str | None) -> str:
    if not source:
        return ""
    return t(_SOURCE_KEY_MAP.get(source, ""), default=source)
