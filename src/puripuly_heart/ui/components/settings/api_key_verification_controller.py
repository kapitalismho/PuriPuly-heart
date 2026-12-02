"""UI-independent coordination state machine for API key blur/save/verify."""

from __future__ import annotations

import hashlib
import inspect
import logging
from collections.abc import Awaitable
from typing import Callable

from puripuly_heart.app.ports.provider_verifier import ProviderCredentialVerificationOutcome
from puripuly_heart.core.diagnostics import emit_failure, exception_diagnostics
from puripuly_heart.core.error_messages import (
    openrouter_auth_failure_report,
    provider_failure_report,
)
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.openrouter.authentication import OpenRouterAuthenticationError

SaveHandler = Callable[[str, str], object]
VerifyHandler = Callable[
    [str, str],
    ProviderCredentialVerificationOutcome | Awaitable[ProviderCredentialVerificationOutcome],
]
StatusHandler = Callable[[str], None]
MessageHandler = Callable[[str, str], None]
CompletionHandler = Callable[[str, bool, str | None, ErrorDiagnostics | None], None]

logger = logging.getLogger(__name__)


class ApiKeyVerificationController:
    """Owns the blur -> save -> verify flow for one API key field.

    The controller is UI-independent: it reports status transitions through
    ``on_status`` and user messages through ``on_message``. The field widget
    binds those to Flet icons and snackbars.
    """

    def __init__(
        self,
        *,
        secret_key: str,
        provider: str,
        on_verify: VerifyHandler,
        on_save: SaveHandler | None = None,
        on_status: StatusHandler | None = None,
        capture_result_handler: Callable[[], StatusHandler] | None = None,
        on_message: MessageHandler | None = None,
        on_complete: CompletionHandler | None = None,
        show_status: bool = True,
    ) -> None:
        self._secret_key = secret_key
        self._provider = provider
        self._on_verify = on_verify
        self._on_save = on_save
        self._on_status = on_status
        self._capture_result_handler = capture_result_handler
        self._on_message = on_message
        self._on_complete = on_complete
        self._show_status = show_status

        self._value_dirty = False
        self._last_verified_hash = ""
        self._is_verifying = False
        self._pending: tuple[str, str, bool, StatusHandler | None] | None = None
        self._current_status = "idle"
        self._value_getter: Callable[[], str] = lambda: ""

    @staticmethod
    def key_hash(key: str) -> str:
        if not key:
            return ""
        return hashlib.sha256(key.encode()).hexdigest()

    @property
    def last_verified_hash(self) -> str:
        return self._last_verified_hash

    @last_verified_hash.setter
    def last_verified_hash(self, value: str) -> None:
        self._last_verified_hash = value

    def force_status(self, status: str) -> None:
        """Set status without verification (used for projection refresh)."""
        self._set_status(status)

    @property
    def status(self) -> str:
        return self._current_status

    @property
    def has_pending(self) -> bool:
        return self._pending is not None

    def notify_edit(self) -> None:
        """Mark the current field value dirty after a user edit."""
        self._value_dirty = True

    def replace_value(self) -> None:
        """Reset dirty tracking after the field value is replaced programmatically."""
        self._value_dirty = False

    def bind_completion(self, callback: CompletionHandler | None) -> None:
        self._on_complete = callback

    def handle_blur(self, key: str) -> None:
        """Coordinate save and verification for the blurred value."""
        needs_save = self._value_dirty
        if needs_save:
            self._value_dirty = False
        elif not self._show_status:
            return

        if not self._show_status:
            if needs_save and self._on_save:
                self._on_save(self._secret_key, key)
            return
        if self._on_verify is None:
            return

        key_hash = self.key_hash(key)
        if not needs_save and key_hash == self._last_verified_hash:
            return

        self._pending = (key, key_hash, needs_save, self._result_handler())

    def run_pending(self) -> Awaitable[None] | None:
        """Start draining pending blur requests; returns the drain coroutine.

        The caller is responsible for scheduling the returned awaitable (for
        example via ``page.run_task``). When a drain is already active, the
        pending request is queued and ``None`` is returned.
        """
        if self._is_verifying:
            return None
        self._is_verifying = True

        async def drain() -> None:
            try:
                await self._drain()
            finally:
                self._is_verifying = False

        return drain()

    async def verify_direct(self, key: str) -> None:
        """Verify one key directly, bypassing blur save/skip gating."""
        key_hash = self.key_hash(key)
        await self._verify(key, key_hash, self._result_handler())

    async def _drain(self) -> None:
        while self._pending is not None:
            key, key_hash, needs_save, on_result = self._pending
            self._pending = None
            if not key_hash and not needs_save:
                return

            if needs_save and self._on_save:
                try:
                    save_result = self._on_save(self._secret_key, key)
                    if inspect.isawaitable(save_result):
                        save_result = await save_result
                except Exception as exc:
                    if self.current_value() == key:
                        self._save_failed(on_result, exc)
                    continue
                if self.current_value() != key:
                    continue
                if save_result is False:
                    self._save_failed(on_result)
                    continue
            if not key:
                self._set_status("idle")
                self._last_verified_hash = ""
                continue
            await self._verify(key, key_hash, on_result)

    async def _verify(self, key: str, key_hash: str, on_result: StatusHandler | None) -> None:
        self._set_status("verifying")
        try:
            result = self._on_verify(self._provider, key)
            if inspect.isawaitable(result):
                result = await result
            success = result.status == "verified"
        except Exception as exc:
            if self.current_value() != key:
                return
            self._set_result("error", on_result)
            self._last_verified_hash = ""
            report = (
                openrouter_auth_failure_report(exc, stage="key_verification")
                if self._provider == "openrouter"
                else provider_failure_report(
                    exc, provider=self._provider, operation="key_verification"
                )
            )
            emit_failure(logger, report.diagnostics, stage="key_verification")
            self._emit_message(
                "snackbar.verification_error",
                message=self._failure_message(
                    ProviderCredentialVerificationOutcome(
                        status="error", provider=self._provider, diagnostics=report.diagnostics
                    )
                ),
            )
            self._emit_completion(
                False,
                code=(
                    report.diagnostics.code
                    if isinstance(exc, OpenRouterAuthenticationError)
                    else "verification_failed"
                ),
                diagnostics=report.diagnostics,
            )
            return

        if self.current_value() != key:
            return

        if success:
            self._set_result("success", on_result)
            self._last_verified_hash = key_hash
            self._emit_message("snackbar.verification_ok")
        else:
            self._set_result("error", on_result)
            self._last_verified_hash = ""
            self._emit_message(
                "snackbar.verification_failed",
                message=self._failure_message(result),
            )
        self._emit_completion(success, diagnostics=result.diagnostics)

    def current_value(self) -> str:
        return self._value_getter()

    def set_value_getter(self, getter: Callable[[], str]) -> None:
        self._value_getter = getter

    def _save_failed(self, on_result: StatusHandler | None, error: Exception | None = None) -> None:
        self._value_dirty = True
        self._set_result("error", on_result)
        self._last_verified_hash = ""
        diagnostics = exception_diagnostics(
            error if error is not None else RuntimeError("secret_save_rejected"),
            component="api_key_verification",
            operation="secret_save",
            code="verification_save_failed",
            category="transaction",
        )
        emit_failure(logger, diagnostics, stage="secret_save")
        self._emit_completion(False, code="verification_failed", diagnostics=diagnostics)

    def _emit_completion(
        self,
        success: bool,
        *,
        code: str | None = None,
        diagnostics: ErrorDiagnostics | None = None,
    ) -> None:
        if success:
            code = None
        elif code is None:
            code = diagnostics.code if diagnostics is not None else "verification_failed"
        if self._on_complete:
            self._on_complete(self._provider, success, code, diagnostics)

    def _set_status(self, status: str) -> None:
        self._current_status = status
        if self._show_status and self._on_status:
            self._on_status(status)

    def _result_handler(self) -> StatusHandler | None:
        if self._show_status and self._capture_result_handler:
            return self._capture_result_handler()
        return None

    def _set_result(self, status: str, on_result: StatusHandler | None) -> None:
        self._set_status(status)
        if on_result:
            on_result(status)

    def _emit_message(self, message_key: str, *, message: str = "") -> None:
        if self._on_message:
            self._on_message(message_key, message)

    def _failure_message(self, result: ProviderCredentialVerificationOutcome) -> str:
        diagnostics = result.diagnostics
        if diagnostics is None:
            return (
                "error.openrouter_auth.credential_rejected"
                if self._provider == "openrouter"
                else "error.api_key_invalid"
            )
        if diagnostics.component == "provider.openrouter.auth":
            reason = (diagnostics.code or "").removeprefix("openrouter.auth.")
            try:
                return OpenRouterAuthenticationError(
                    stage="key_verification", reason=reason
                ).message_key
            except KeyError, ValueError:
                return "error.openrouter_auth.unknown"
        report = provider_failure_report(
            diagnostics, provider=self._provider, operation="key_verification"
        )
        if report.message.key.startswith("error."):
            return report.message.key
        return {
            "auth": "error.api_key_invalid",
            "timeout": "error.network_timeout",
            "network": "error.network_error",
        }.get(diagnostics.category, "error.unknown")
