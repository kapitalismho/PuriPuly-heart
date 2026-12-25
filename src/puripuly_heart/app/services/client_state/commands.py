from __future__ import annotations

import asyncio
import inspect
import webbrowser
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from puripuly_heart.app.message_catalog import known_message
from puripuly_heart.app.ports.client_messages import Message, Need, UnavailableReason, message
from puripuly_heart.app.ports.provider_verifier import ProviderCredentialVerificationOutcome
from puripuly_heart.app.services.agent_chat.provider_setup import (
    ACCOUNT_SETUP_ACTIONS,
    PROVIDER_SETUPS,
    official_link_destination,
)
from puripuly_heart.app.services.agent_chat.secure_entry import AgentSecureEntryController
from puripuly_heart.app.services.api_key_verification import verification_failure_message
from puripuly_heart.app.services.client_state.sections import (
    VERIFIED_PROVIDERS,
    Verification,
    model_failure,
)
from puripuly_heart.app.services.client_state.settings_fields import (
    FieldRejected,
    SettingsPlan,
    plan_settings,
)
from puripuly_heart.app.services.local_asr.local_asr_selection import LOCAL_CPU_AUTO_PROVIDER
from puripuly_heart.config.prompts import get_translation_prompt_template
from puripuly_heart.config.settings_vnext.preset_projection import (
    materialize_preset,
    snapshot_preset,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import TranslationModel
from puripuly_heart.core.language import get_stt_compatibility_warning
from puripuly_heart.core.storage.secrets import forget_observed_secrets
from puripuly_heart.core.stt.custom import bump_custom_stt_secret_generation

if TYPE_CHECKING:
    from puripuly_heart.app.services.client_state.service import ClientService

_CHATGPT_FAILURES = {
    "access_denied": "chatgpt_auth.error.access_denied",
    "plan_scope_missing": "chatgpt_auth.error.plan_not_enabled",
    "timeout": "chatgpt_auth.error.timeout",
    "loopback_unavailable": "chatgpt_auth.error.loopback_unavailable",
    "invalid_grant": "chatgpt_auth.error.invalid_grant",
}
_ACTION_NEEDS = {
    "accept_peer_translation_terms": Need("consent", "peer_translation"),
    "set_gemini_api_key": Need("credential", "gemini_api_key"),
    "retry_gemini_credential_read": Need("credential", "gemini_api_key"),
    "select_available_capture_target": Need("setting", "audio.loopback_target"),
    "select_available_audio_devices": Need("setting", "audio.input_device"),
    "qq": Need("account", "qq"),
    "discord": Need("account", "discord"),
}
_NOT_APPLIED = frozenset({"failed", "rejected", "action_required", "interrupted"})


@dataclass(frozen=True, slots=True)
class Outcome:
    status: str = "applied"
    code: str | None = None
    message: Message | None = None
    needs: Need | None = None
    field: str | None = None
    diagnostic_id: str | None = None
    result: Mapping[str, Any] | None = None


@dataclass(slots=True)
class Call:
    id: str
    session: str
    arguments: dict[str, Any]
    revision: int | None
    control_id: str | None = None
    submissions: int = 0


Handler = Callable[[Call], Awaitable[Outcome]]


def outcome_from_receipt(receipt: Mapping[str, Any], *, prefix: str | None = None) -> Outcome:
    status = receipt["status"]
    error = receipt.get("error") or {}
    code = error.get("code") or receipt.get("reason") or receipt.get("action")
    problems = error.get("problems") or ()
    if status in ("applied", "noop", "cancelled") or (status == "degraded" and not problems):
        return Outcome(status, code=code, diagnostic_id=receipt.get("diagnostic_id"))
    text = None
    needs = _ACTION_NEEDS.get(receipt.get("action") or "")
    if needs is not None:
        return Outcome(status, code=code, needs=needs)
    if prefix is not None and known_message(f"{prefix}.{code}"):
        text = message(f"{prefix}.{code}")
    if text is None:
        text = message(
            {"persistence_failed": "operation.save_failed"}.get(status, "operation.failed")
            if code != "revision_conflict"
            else "operation.changed_elsewhere"
        )
    if problems:
        text = Message.from_json(problems[0]["message"])
        first = next((item["needs"] for item in problems if item["needs"]), None)
        needs = Need(first["kind"], first["id"]) if first is not None else needs
    return Outcome(
        status,
        code=code,
        message=text,
        needs=needs,
        diagnostic_id=receipt.get("diagnostic_id"),
    )


class ClientCommands:
    def __init__(self, service: ClientService) -> None:
        self._service = service
        self._application = service.application
        self._control = service.control
        self._opened: dict[str, object] = {}
        self._sign_in_call: Call | None = None
        self._replacing: dict[str, Verification] = {}
        self._placing: set[str] = set()
        self._dictation_lock = asyncio.Lock()
        self.handlers: dict[str, Handler] = {
            "app.stop": self._control_command("app.stop"),
            "capture.set": self._capture,
            "translation.set": self._translation,
            "overlay.set": self._control_command("overlay.set"),
            "overlay.lock": self._control_command("overlay.lock"),
            "overlay.position.reset": self._control_command("overlay.position.reset"),
            "overlay.calibrate": self._calibrate,
            "text.submit": self._control_command("text.submit"),
            "typing.set": self._typing,
            "settings.apply": self._settings_apply,
            "settings.preview": self._settings_preview,
            "languages.swap": self._languages_swap,
            "prompt.reset": self._prompt_reset,
            "recognition.use_local": self._use_local,
            "presets.apply": self._preset_apply,
            "presets.save": self._preset_save,
            "presets.activate": self._preset_activate,
            "presets.clear": self._preset_clear,
            "presets.rename": self._preset_rename,
            "models.download": self._model("models.download"),
            "models.import": self._model("models.import"),
            "models.delete": self._model("models.delete"),
            "models.cancel": self._model_cancel,
            "models.refresh": self._models_refresh,
            "gemma.cancel": self._control_command("gemma.cancel"),
            "gpu.discover": self._control_command("gpu.discover"),
            "gpu.act": self._gpu_act,
            "credentials.set": self._credential_set,
            "credentials.clear": self._credential_clear,
            "credentials.verify": self._credential_verify,
            "credentials.reveal": self._credential_reveal,
            "accounts.sign_in": self._sign_in,
            "accounts.cancel_sign_in": self._cancel_sign_in,
            "accounts.sign_out": self._sign_out,
            "accounts.refresh": self._accounts_refresh,
            "extensions.reload": self._extensions_reload,
            "photo.test_coordinates": self._photo_test,
            "photo.refresh": self._photo_refresh,
            "audio.retry": self._control_command("audio.retry"),
            "audio.refresh_devices": self._refresh_devices,
            "osc.retry": self._control_command("osc.discovery.retry"),
            "direct_link.start": self._link_start,
            "direct_link.stop": self._link_action(lambda sharing: sharing.stop()),
            "direct_link.leave": self._link_action(lambda sharing: sharing.leave()),
            "direct_link.invite": self._link_invite,
            "direct_link.join": self._link_join,
            "chat.prepare": self._chat_prepare,
            "chat.send": self._chat_send,
            "chat.cancel": self._chat_cancel,
            "chat.reset": self._chat_reset,
            "chat.confirm": self._chat_confirm,
            "chat.dismiss": self._chat_dismiss,
            "chat.enter_key": self._chat_enter_key,
            "chat.send_report": self._chat_send_report,
            "chat.open_setup": self._chat_open_setup,
            "chat.dictation.start": self._dictation_start,
            "chat.dictation.stop": self._dictation_stop,
            "launch.dismiss": self._launch_dismiss,
            "alerts.dismiss": self._alert_dismiss,
        }
        self._bind_chat()

    async def _run(
        self,
        call: Call,
        command: str,
        arguments: dict[str, Any],
        *,
        work: Callable[[], Awaitable[object]] | None = None,
        is_current: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        call.submissions += 1
        accepted = await self._control.submit(
            command,
            arguments,
            request_id=call.id if call.submissions == 1 else f"{call.id[:120]}:{call.submissions}",
            work=work,
            is_current=is_current,
        )
        call.control_id = accepted["operation_id"]
        receipt = await self._control.wait(call.control_id)
        call.control_id = None
        return receipt

    def _control_command(self, command: str, *, prefix: str | None = None) -> Handler:
        async def run(call: Call) -> Outcome:
            return outcome_from_receipt(
                await self._run(call, command, call.arguments), prefix=prefix
            )

        return run

    async def _capture(self, call: Call) -> Outcome:
        arguments = call.arguments
        field = f"recognition.{arguments['channel']}"
        if arguments["channel"] == "self":
            self._service.tried_talk = arguments["enabled"]
        if arguments["enabled"] and (rejected := self._key_rejected(field)) is not None:
            return rejected
        receipt = await self._run(call, "capture.set", arguments)
        outcome = outcome_from_receipt(receipt)
        if outcome.status not in _NOT_APPLIED and outcome.status != "degraded":
            return outcome
        return self._explained(outcome, self._service.blocked_by(field))

    def _key_rejected(self, field: str) -> Outcome | None:
        for reason in self._service.blocked_by(field):
            if reason.needs is not None and self._service.rejected(reason.needs.id):
                return Outcome(
                    "action_required",
                    code="credential_rejected",
                    message=reason.message,
                    needs=reason.needs,
                )
        return None

    @staticmethod
    def _explained(outcome: Outcome, reasons: tuple[UnavailableReason, ...]) -> Outcome:
        if outcome.needs is not None or not reasons:
            return outcome
        return Outcome(
            "action_required",
            code=outcome.code,
            message=reasons[0].message,
            needs=next((item.needs for item in reasons if item.needs is not None), None),
            diagnostic_id=outcome.diagnostic_id,
        )

    async def _calibrate(self, call: Call) -> Outcome:
        outcome = outcome_from_receipt(await self._run(call, "overlay.calibrate", call.arguments))
        if call.arguments["action"] in ("begin", "change"):
            self._placing.add(call.session)
            if not self._service.attached(call.session):
                self.end_placement(call.session)
        else:
            self._placing.clear()
        return outcome

    def end_placement(self, session: str) -> None:
        if session in self._placing:
            self._placing.remove(session)
            if not self._placing:
                self._application.cancel_overlay_calibration()

    async def _translation(self, call: Call) -> Outcome:
        application = self._application
        if call.arguments["enabled"]:
            forget_observed_secrets()
            if application.chatgpt_sign_in_required():
                return Outcome(
                    "action_required",
                    code="sign_in_required",
                    message=message("availability.chatgpt_sign_in"),
                    needs=Need("account", "chatgpt"),
                )
            action = application.dashboard_managed_auth_action()
            if action == "in_progress":
                return Outcome(
                    "action_required",
                    code="sign_in_in_progress",
                    message=message("dashboard.managed_auth_pending"),
                )
            if action == "prompt":
                kind = application.dashboard_managed_auth_prompt_kind()
                return Outcome(
                    "action_required",
                    code="sign_in_required",
                    message=message(
                        "availability.managed_account_missing",
                        scope=message("availability.scope.translation"),
                    ),
                    needs=Need("account", "qq" if kind == "qq" else "discord"),
                )
            if (rejected := self._key_rejected("translation.selection")) is not None:
                return rejected
        return outcome_from_receipt(await self._run(call, "translation.set", call.arguments))

    async def _typing(self, call: Call) -> Outcome:
        self._application.set_manual_input_activity(call.arguments["active"])
        return Outcome()

    def _plan(
        self, changes: Mapping[str, object], *, base: AppSettingsVNext | None = None, **options: Any
    ) -> SettingsPlan:
        settings = self._control.settings
        plan = plan_settings(
            base if base is not None else settings.require_committed(),
            changes,
            materialize_translation=settings.materialize_translation,
            with_telemetry=settings.with_telemetry_enabled,
            connected=self._service.connected(),
            **options,
        )
        self._service.reject_unlisted(plan, changes)
        return plan

    async def _apply_changes(
        self, call: Call, changes: Mapping[str, object], *, check: bool = True, **options: Any
    ) -> Outcome:
        application = self._application
        rejected: FieldRejected | None = None
        unsuited: Message | None = None

        async def work() -> object:
            nonlocal rejected, unsuited
            try:
                plan = self._plan(changes, **options)
            except FieldRejected as exc:
                rejected = exc
                return {"status": "rejected", "error": {"code": "invalid_value"}}
            unsuited = self._unsuited_language(plan.candidate)
            result: object = {"status": "noop"}
            if plan.changed:
                result = (
                    await application.apply_providers(plan.candidate)
                    if plan.provider_only
                    else await application.apply_settings(
                        plan.candidate, provider_requested=plan.provider_changed
                    )
                )
            target = plan.loopback_target
            if target is not None and target != application.current_loopback_capture_option_value():
                result = await application.apply_loopback_capture_option(target)
            return result

        receipt = await self._run(
            call,
            "settings.apply",
            {"fields": sorted(changes), **{key: str(value) for key, value in options.items()}},
            work=work,
            is_current=(
                (lambda: not self._service.changed_elsewhere(call.revision, call.session))
                if check
                else None
            ),
        )
        if rejected is not None:
            return Outcome(
                "rejected", code="invalid_value", message=rejected.reason, field=rejected.field
            )
        outcome = outcome_from_receipt(receipt)
        if outcome.status in ("applied", "degraded", "noop"):
            self._after_settings(changes)
        if outcome.status in ("applied", "degraded") and unsuited is not None:
            return replace(outcome, status="degraded", message=unsuited)
        return outcome

    def _unsuited_language(self, candidate: AppSettingsVNext) -> Message | None:
        source = candidate.intent.languages.source_language
        current = self._control.settings.require_committed().intent.languages.source_language
        if source == current:
            return None
        warning = get_stt_compatibility_warning(source, candidate.intent.stt.provider)
        if warning is None:
            return None
        return message(warning.key, language=message(f"language.{warning.language_code}"))

    def _after_settings(self, changes: Mapping[str, object]) -> None:
        if changes.keys() & {
            "recognition.self",
            "recognition.peer",
            "translation.selection",
            "stt.gpu_device_id",
            "translation.gpu_device_id",
        }:
            self._service.spawn(
                self._service.discover_gpus_if_needed(), "client-state-gpu-discovery"
            )
        host = changes.get("translation.qwen.api_host")
        if host is not None:
            region = self._control.settings.require_committed().intent.translation.qwen.region
            key = f"alibaba_api_key_{region}"
            if self._service.saved_secret(key):
                self._service.set_verification(key, Verification("verifying"))
                self._service.spawn(self._verify_saved(key), "client-state-qwen-verification")

    async def _settings_apply(self, call: Call) -> Outcome:
        return await self._apply_changes(call, call.arguments["changes"])

    async def _languages_swap(self, call: Call) -> Outcome:
        return await self._apply_changes(call, {}, swap=call.arguments["channel"])

    async def _prompt_reset(self, call: Call) -> Outcome:
        return await self._apply_changes(call, {"prompt.text": get_translation_prompt_template()})

    async def _use_local(self, call: Call) -> Outcome:
        channel = call.arguments["channel"]
        return await self._apply_changes(
            call, {f"recognition.{channel}": LOCAL_CPU_AUTO_PROVIDER}, check=False
        )

    def _preview_base(self, slot: int | None) -> AppSettingsVNext:
        current = self._control.settings.require_committed()
        if slot is not None:
            configuration = current.intent.presets.slot(slot).configuration
            if configuration is not None:
                return materialize_preset(current, configuration)
        return current

    async def _settings_preview(self, call: Call) -> Outcome:
        try:
            plan = self._plan(
                call.arguments["changes"], base=self._preview_base(call.arguments.get("slot"))
            )
        except FieldRejected as exc:
            return Outcome("rejected", code="invalid_value", message=exc.reason, field=exc.field)
        return Outcome(result=await self._service.preview(plan.candidate))

    async def _preset_apply(self, call: Call) -> Outcome:
        arguments = {
            "selector": call.arguments["slot"],
            "slot_revision": call.arguments["slot_revision"],
        }
        return outcome_from_receipt(
            await self._run(call, "presets.apply", arguments), prefix="presets.error"
        )

    async def _preset_save(self, call: Call) -> Outcome:
        arguments: dict[str, Any] = {
            "slot": call.arguments["slot"],
            "slot_revision": call.arguments["slot_revision"],
        }
        if "changes" in call.arguments:
            try:
                plan = self._plan(
                    call.arguments["changes"],
                    base=self._preview_base(call.arguments.get("base")),
                    swap=call.arguments.get("swap"),
                )
            except FieldRejected as exc:
                return Outcome(
                    "rejected", code="invalid_value", message=exc.reason, field=exc.field
                )
            arguments["configuration"] = snapshot_preset(plan.candidate)
        return outcome_from_receipt(
            await self._run(call, "presets.save", arguments), prefix="presets.error"
        )

    async def _preset_activate(self, call: Call) -> Outcome:
        return outcome_from_receipt(
            await self._control.activate_preset(call.arguments["slot"]), prefix="presets.error"
        )

    async def _preset_clear(self, call: Call) -> Outcome:
        return outcome_from_receipt(
            await self._control.clear_preset(
                call.arguments["slot"], call.arguments["slot_revision"]
            ),
            prefix="presets.error",
        )

    async def _preset_rename(self, call: Call) -> Outcome:
        return outcome_from_receipt(
            await self._run(call, "presets.rename", call.arguments), prefix="presets.error"
        )

    def _model(self, command: str) -> Handler:
        async def run(call: Call) -> Outcome:
            arguments = {"model_id": call.arguments["model"]}
            for name in ("source", "directory"):
                if name in call.arguments:
                    arguments[name] = call.arguments[name]
            outcome = outcome_from_receipt(await self._run(call, command, arguments))
            if outcome.status != "failed":
                return outcome
            return Outcome(
                "failed",
                code=outcome.code,
                message=model_failure(outcome.code),
                diagnostic_id=outcome.diagnostic_id,
            )

        return run

    async def _model_cancel(self, call: Call) -> Outcome:
        model = call.arguments["model"]
        if model not in self._service.transfers():
            outcome = await self._model("models.cancel")(call)
        else:
            recognition = self._control.provisioning()
            command, arguments = "gemma.cancel", {}
            for backend in ("cpu", "gpu"):
                activity = recognition.snapshot.activity_for(backend) if recognition else None
                if activity is not None and activity.model_id == model:
                    command, arguments = "models.cancel", {"backend": backend}
            outcome = outcome_from_receipt(await self._run(call, command, arguments))
        return replace(outcome, status="applied") if outcome.status == "cancelled" else outcome

    async def _models_refresh(self, call: Call) -> Outcome:
        await self._application.refresh_model_assets()
        return Outcome()

    async def _gpu_act(self, call: Call) -> Outcome:
        result = self._application.handle_gpu_notice_action(call.arguments["action"])
        if inspect.isawaitable(result):
            await result
        return Outcome()

    async def _save_secret(self, call: Call, key: str, value: str) -> Outcome:
        command = "secrets.set" if value else "secrets.delete"
        arguments = {"name": key, "value": value} if value else {"name": key}
        outcome = outcome_from_receipt(await self._run(call, command, arguments))
        if outcome.status in _NOT_APPLIED or outcome.status == "persistence_failed":
            return outcome
        if key == "local_llm_api_key" and self._application.local_llm_selected():
            await self._application.apply_providers(force_rebuild_llm=True)
        elif key == "custom_stt_api_key":
            bump_custom_stt_secret_generation()
            await self._application.apply_providers(persist_settings=False, refresh_ui=False)
        self._service.credentials_changed()
        return outcome

    async def _credential_set(self, call: Call) -> Outcome:
        key, value = call.arguments["credential"], call.arguments["value"].strip()
        if not self._service.known_credential(key):
            return Outcome("rejected", code="unknown_credential", message=_failed())
        if not value:
            return Outcome("rejected", code="empty_credential", message=_failed())
        provider = VERIFIED_PROVIDERS.get(key)
        self._replacing.pop(key, None)
        if provider is not None and (kept := self._kept_secret(key, value)) is not None:
            return await self._replace(call, key, provider, value, kept)
        self._service.verifications.pop(key, None)
        saved = await self._save_secret(call, key, value)
        if saved.status in _NOT_APPLIED or saved.status == "persistence_failed":
            return _save_failed(saved)
        if provider is None:
            return saved
        return await self._verify(key, provider, value)

    def _kept_secret(self, key: str, value: str) -> str | None:
        saved = self._service.saved_secret(key)
        return saved if saved and saved != value else None

    async def _replace(self, call: Call, key: str, provider: str, value: str, kept: str) -> Outcome:
        service = self._service
        before = service.verifications.get(key)
        checking = self._replacing[key] = Verification("verifying")
        service.set_verification(key, checking)

        def settle(state: Verification | None) -> None:
            if self._replacing.get(key) is checking:
                del self._replacing[key]
            if service.verifications.get(key) is checking:
                service.set_verification(key, state)

        restored = before if before is not None and before.state == "failed" else None
        try:
            outcome = await self._application.verify_api_key(provider, value)
            if self._replacing.get(key) is not checking or not service.is_current_secret(key, kept):
                settle(None)
                return Outcome("cancelled", code="replaced")
            if outcome.status != "verified":
                self._tell_chat(provider, outcome)
                settle(restored)
                return _verification_failed("failed", outcome, provider)
            saved = await self._save_secret(call, key, value)
            if saved.status in _NOT_APPLIED or saved.status == "persistence_failed":
                settle(restored)
                return _save_failed(saved)
            if service.is_current_secret(key, value):
                self._application.persist_api_key_verification(provider, value, True)
        except BaseException:
            settle(restored)
            raise
        self._tell_chat(provider, outcome)
        settle(None)
        return Outcome()

    def _tell_chat(self, provider: str, outcome: ProviderCredentialVerificationOutcome) -> None:
        owner = self._service.chat.owner
        if owner is not None:
            verified = outcome.status == "verified"
            owner.key_verification_completed(
                provider,
                verified,
                None if verified else outcome.error_text or "verification_failed",
                outcome.diagnostics,
            )

    async def _verify(self, key: str, provider: str, value: str) -> Outcome:
        service = self._service
        service.set_verification(key, Verification("verifying"))
        try:
            outcome = await self._application.verify_api_key(provider, value)
        except BaseException:
            service.set_verification(key, None)
            raise
        if not service.is_current_secret(key, value):
            service.set_verification(key, None)
            return Outcome("cancelled", code="replaced")
        verified = outcome.status == "verified"
        self._application.persist_api_key_verification(provider, value, verified)
        self._tell_chat(provider, outcome)
        if verified:
            service.set_verification(key, None)
            return Outcome()
        failed = _verification_failed("degraded", outcome, provider)
        service.set_verification(key, Verification("failed", failed.message))
        return failed

    async def _verify_saved(self, key: str) -> Outcome:
        provider = VERIFIED_PROVIDERS.get(key)
        value = self._service.saved_secret(key)
        if provider is None or not value:
            return Outcome("rejected", code="credential_missing", message=_failed())
        return await self._verify(key, provider, value)

    async def _credential_verify(self, call: Call) -> Outcome:
        return await self._verify_saved(call.arguments["credential"])

    async def _credential_reveal(self, call: Call) -> Outcome:
        key = call.arguments["credential"]
        if not self._service.known_credential(key):
            return Outcome("rejected", code="unknown_credential", message=_failed())
        value = await asyncio.to_thread(self._service.saved_secret, key)
        if not value:
            return Outcome("rejected", code="credential_missing", message=_failed())
        return Outcome(result={"value": value})

    async def _credential_clear(self, call: Call) -> Outcome:
        key = call.arguments["credential"]
        if not self._service.known_credential(key):
            return Outcome("rejected", code="unknown_credential", message=_failed())
        self._replacing.pop(key, None)
        outcome = await self._save_secret(call, key, "")
        if outcome.status not in _NOT_APPLIED:
            self._service.set_verification(key, None)
            provider = VERIFIED_PROVIDERS.get(key)
            if provider is not None:
                self._application.clear_provider_verification(provider)
        return outcome

    async def _sign_in(self, call: Call) -> Outcome:
        arguments = call.arguments
        provider = arguments["provider"]
        service = self._service
        if self._sign_in_call is not None:
            sign_in = service.sign_in
            if sign_in is not None and sign_in["provider"] == provider:
                if (url := sign_in["authorization_url"]) is not None and arguments.get(
                    "open_browser", True
                ):
                    webbrowser.open(url)
                return Outcome("noop", code="in_progress")
            return Outcome(
                "rejected",
                code="in_progress",
                message=message("dashboard.managed_auth_pending"),
            )
        forget_observed_secrets()
        login: dict[str, Any] = {"provider": provider}
        if provider == "qq":
            identity = str(arguments.get("qq_identity") or "").strip()
            credential = str(arguments.get("credential") or "").strip()
            if not identity or not credential:
                return Outcome(
                    "rejected", code="invalid_input", message=message("qq_auth.error.invalid_input")
                )
            login.update(qq_identity=identity, credential=credential)
        else:
            login["open_browser"] = arguments.get("open_browser", True)
            if provider == "openrouter":
                login["key_only"] = True
            if (
                provider == "chatgpt"
                and arguments.get("select_translation")
                and self._application.chatgpt_account_snapshot().signed_in
            ):
                return await self._signed_in(call)
        self._sign_in_call = call
        service.set_sign_in({"provider": provider, "phase": "starting", "authorization_url": None})
        try:
            call.submissions += 1
            accepted = await self._control.submit("auth.login", login, request_id=call.id)
            call.control_id = accepted["operation_id"]
            receipt = await self._control.wait(call.control_id)
            text = self._control.operation_message(call.control_id)
        finally:
            call.control_id = None
            self._sign_in_call = None
            service.set_sign_in(None)
        if receipt["status"] not in ("applied", "degraded"):
            return self._sign_in_failure(provider, receipt, text)
        service.credentials_changed()
        if provider == "openrouter":
            service.verifications.pop("openrouter_api_key", None)
            self._application.refresh_settings_after_openrouter_pkce_success()
            return Outcome(message=message("openrouter.pkce.connected"))
        return await self._signed_in(call)

    async def _signed_in(self, call: Call) -> Outcome:
        arguments = call.arguments
        provider = arguments["provider"]
        if provider == "chatgpt" and arguments.get("select_translation"):
            if not await self._application.select_chatgpt_translation():
                return Outcome("degraded", code="select_failed", message=_failed())
        if not arguments.get("enable_translation"):
            return Outcome(message=message(f"{provider}_auth.success"))
        enabled = await self._run(call, "translation.set", {"enabled": True})
        if enabled["status"] in ("applied", "noop"):
            return Outcome(message=message(f"{provider}_auth.success"))
        return Outcome(
            "degraded",
            code="translation_start_failed",
            message=(
                message(f"{provider}_auth.error.translation_start_failed")
                if provider != "chatgpt"
                else message("operation.saved_not_running")
            ),
        )

    def _sign_in_failure(
        self, provider: str, receipt: Mapping[str, Any], text: Message | None
    ) -> Outcome:
        status = receipt["status"]
        if status == "cancelled":
            return Outcome("cancelled")
        reason = receipt.get("reason")
        if provider == "chatgpt":
            if reason == "cancelled":
                return Outcome("cancelled")
            text = message(_CHATGPT_FAILURES.get(str(reason), "chatgpt_auth.error.retry"))
        elif provider == "discord":
            resumable = self._application.managed_auth_last_failure_kind() == "idle_resumable"
            identifier = self._application.managed_auth_last_message_key()
            text = message(
                identifier
                if identifier is not None and known_message(identifier)
                else (
                    "discord_auth.error.recovery_pending"
                    if resumable
                    else "discord_auth.error.retry"
                )
            )
        elif provider == "qq":
            text = text or message("qq_auth.error.retry")
        elif provider == "openrouter":
            text = message("openrouter.pkce.failed")
        return Outcome(
            status,
            code=str(reason) if reason is not None else None,
            message=text or _failed(),
            diagnostic_id=receipt.get("diagnostic_id"),
        )

    async def _cancel_sign_in(self, call: Call) -> Outcome:
        active = self._sign_in_call
        if active is None:
            return Outcome("noop")
        if active.arguments["provider"] == "chatgpt":
            self._application.cancel_chatgpt_sign_in()
        elif active.control_id is not None:
            await self._control.abandon(active.control_id)
        return Outcome()

    async def _sign_out(self, call: Call) -> Outcome:
        provider = call.arguments["provider"]
        receipt = await self._run(call, "auth.logout", {"provider": provider})
        self._service.credentials_changed()
        if provider == "chatgpt" and receipt["status"] == "applied":
            if receipt.get("remote_revoked"):
                return Outcome(message=message("chatgpt_auth.signed_out"))
            return Outcome("degraded", message=message("chatgpt_auth.signed_out_local_only"))
        return outcome_from_receipt(receipt)

    async def _accounts_refresh(self, call: Call) -> Outcome:
        await self._application.refresh_managed_account_usage()
        return Outcome()

    def _extension_in_use(self) -> str | None:
        translation = self._control.settings.require_committed().intent.translation
        registry = self._application.http_extension_registry()
        if translation.model != TranslationModel.CUSTOM_HTTP or registry is None:
            return None
        loaded = registry.snapshot.get(translation.http_extension_id or "")
        return loaded.fingerprint if loaded is not None else None

    async def _extensions_reload(self, call: Call) -> Outcome:
        registry = self._application.http_extension_registry()
        if registry is None:
            return Outcome("rejected", code="unavailable", message=_failed())
        used = self._extension_in_use()
        await asyncio.to_thread(registry.reload)
        self._service.credentials_changed()
        if self._extension_in_use() == used:
            return Outcome()
        return outcome_from_receipt(
            await self._run(
                call, "settings.apply", {"fields": []}, work=self._application.apply_providers
            )
        )

    async def _photo_test(self, call: Call) -> Outcome:
        outcome = outcome_from_receipt(await self._run(call, "photo.test_coordinates", {}))
        if outcome.status != "failed":
            await self._service.refresh_photo()
            return outcome
        return Outcome("failed", code=outcome.code, message=message("settings.photo.test_failed"))

    async def _photo_refresh(self, call: Call) -> Outcome:
        await self._service.refresh_photo()
        return Outcome()

    async def _refresh_devices(self, call: Call) -> Outcome:
        await self._service.refresh_devices()
        return Outcome()

    async def _link_start(self, call: Call) -> Outcome:
        sharing = self._application.peer_sharing()
        if sharing is None or not sharing.presentation().available:
            return Outcome("rejected", code="unavailable", message=message("direct_link.error"))
        if not sharing.notice_accepted:
            if not call.arguments.get("accept_notice"):
                return Outcome(
                    "action_required",
                    code="consent_required",
                    needs=Need("consent", "direct_link"),
                )
            await sharing.accept_notice()
        return await self._link(lambda: sharing.start())

    async def _link(self, action: Callable[[], Awaitable[object]]) -> Outcome:
        try:
            result = await action()
        except Exception as exc:
            return Outcome(
                "failed",
                code="direct_link_failed",
                message=message("direct_link.error"),
                diagnostic_id=self._service.retain_failure("client_command", exc),
            )
        return Outcome(result={"value": result} if result is not None else None)

    def _link_action(self, action: Callable[[Any], Awaitable[object]]) -> Handler:
        async def run(call: Call) -> Outcome:
            sharing = self._application.peer_sharing()
            if sharing is None:
                return Outcome("rejected", code="unavailable", message=message("direct_link.error"))
            return await self._link(lambda: action(sharing))

        return run

    async def _link_invite(self, call: Call) -> Outcome:
        outcome = await self._link_action(lambda sharing: sharing.invite())(call)
        if outcome.result is None:
            return outcome
        return Outcome(
            message=message("direct_link.invite.copied"),
            result={"invitation": outcome.result["value"]},
        )

    async def _link_join(self, call: Call) -> Outcome:
        outcome = await self._link_action(
            lambda sharing: sharing.join(call.arguments["invitation"])
        )(call)
        if outcome.result is not None and outcome.result["value"] is False:
            return Outcome(
                "rejected",
                code="invalid_invitation",
                message=message("direct_link.invite.invalid"),
            )
        return Outcome(outcome.status, code=outcome.code, message=outcome.message)

    def _bind_chat(self) -> None:
        owner = self._service.chat.owner
        if owner is None:
            return
        owner.bind_verification_providers(frozenset(PROVIDER_SETUPS))
        owner.bind_navigation(self._navigate)
        owner.bind_setup_actions(self._activate_setup)
        owner.bind_secure_entry(
            AgentSecureEntryController(
                save=self._save_from_chat,
                verify=self._verify_from_chat,
                persist_verification=self._persist_from_chat,
            )
        )

    async def _save_from_chat(self, key: str, value: str) -> bool:
        return self._kept_secret(key, value) is not None or await self._store_from_chat(key, value)

    async def _verify_from_chat(
        self, provider: str, value: str
    ) -> ProviderCredentialVerificationOutcome:
        key = PROVIDER_SETUPS[provider].secret_key.value
        outcome = await self._application.verify_api_key(provider, value)
        if (
            outcome.status == "verified"
            and self._kept_secret(key, value) is not None
            and not await self._store_from_chat(key, value)
        ):
            raise RuntimeError("secret_save_rejected")
        return outcome

    def _persist_from_chat(self, provider: str, value: str, verified: bool) -> None:
        if self._service.is_current_secret(PROVIDER_SETUPS[provider].secret_key.value, value):
            self._application.persist_api_key_verification(provider, value, verified)

    async def _store_from_chat(self, key: str, value: str) -> bool:
        saved = await self._application.persist_provider_secret_change(key, value)
        self._service.verifications.pop(key, None)
        self._service.credentials_changed()
        return saved

    def _navigate(self, section: str, provider: str | None) -> dict[str, bool]:
        opened = self._service.navigate(section, provider)
        return {
            "opened": opened,
            "field_visible": opened and provider in PROVIDER_SETUPS,
            "completion_observable": opened and provider in PROVIDER_SETUPS,
            "verification_available": opened and provider in PROVIDER_SETUPS,
        }

    def _activate_setup(self, action_id: str) -> dict[str, str]:
        destination = official_link_destination(action_id)
        if destination is not None:
            self._opened = {"url": destination}
            return {"status": "opened"}
        action = ACCOUNT_SETUP_ACTIONS.get(action_id)
        if action is None or action.kind != "account_setup":
            return {"status": "unavailable"}
        self._opened = {"sign_in": action.provider}
        return {"status": "opened"}

    async def _chat_prepare(self, call: Call) -> Outcome:
        if self._service.chat.owner is not None:
            self._service.chat.owner.warm()
        return Outcome()

    async def _chat_send(self, call: Call) -> Outcome:
        owner = self._service.chat.owner
        if owner is None:
            return _chat_unavailable()
        result = await owner.send(
            call.arguments["text"], diagnostic_id=call.arguments.get("diagnostic_id")
        )
        status = {
            "completed": "applied",
            "rejected": "rejected",
            "unavailable": "rejected",
            "cancelled": "cancelled",
            "interrupted": "cancelled",
        }.get(result.status, "failed")
        if result.status == "unavailable":
            return _chat_unavailable()
        return Outcome(
            status,
            code=None if status == "applied" else result.status,
            diagnostic_id=(
                result.diagnostics.diagnostic_id if result.diagnostics is not None else None
            ),
        )

    async def _chat_cancel(self, call: Call) -> Outcome:
        if self._service.chat.owner is not None:
            self._service.chat.owner.cancel()
        return Outcome()

    async def _chat_reset(self, call: Call) -> Outcome:
        if self._service.chat.owner is not None:
            self._service.chat.owner.new_conversation()
        return Outcome()

    async def _chat_confirm(self, call: Call) -> Outcome:
        chat = self._service.chat
        if chat.owner is None:
            return _chat_unavailable()
        result = await chat.owner.confirm(call.arguments["card"], True)
        if result.get("status") in ("applied", "degraded"):
            chat.applied(result.get("changes"))
            chat.refresh()
        return _chat_outcome(result)

    async def _chat_dismiss(self, call: Call) -> Outcome:
        chat = self._service.chat
        owner = chat.owner
        identifier = call.arguments["card"]
        section = self._service.store.section("chat")
        card = next((item for item in section["cards"] if item["id"] == identifier), None)
        if owner is None or card is None:
            return Outcome("rejected", code="stale_card")
        if card["kind"] == "change":
            await owner.confirm(identifier, False)
        elif card["kind"] == "key_entry":
            owner.cancel_secure_entry(identifier)
        elif card["kind"] == "report" and card["status"] == "offered":
            owner.reject_report(identifier)
        chat.dismiss(identifier)
        return Outcome()

    async def _chat_enter_key(self, call: Call) -> Outcome:
        chat = self._service.chat
        if chat.owner is None:
            return _chat_unavailable()
        identifier = call.arguments["card"]
        chat.owner.mark_secure_entry_displayed(identifier)
        result = await chat.owner.submit_secure_entry(identifier, call.arguments["value"])
        status = result.get("status")
        if status == "verified":
            chat.failed_keys.discard(identifier)
            chat.refresh()
            return Outcome()
        if status == "failed":
            chat.failed_keys.add(identifier)
            chat.refresh()
            request = next(
                (
                    item
                    for item in chat.owner.snapshot.secure_entry_requests
                    if item.id == identifier
                ),
                None,
            )
            code = request.code if request is not None and request.code else ""
            return Outcome(
                "failed",
                code="verification_failed",
                message=message(code if known_message(code) else "error.api_key_invalid"),
            )
        return _chat_outcome(result)

    async def _chat_send_report(self, call: Call) -> Outcome:
        owner = self._service.chat.owner
        if owner is None:
            return _chat_unavailable()
        result = await owner.send_report(call.arguments["card"])
        if result.get("status") == "failed":
            return Outcome("failed", message=message("agent_chat.report.failed"))
        return _chat_outcome(result)

    async def _chat_open_setup(self, call: Call) -> Outcome:
        owner = self._service.chat.owner
        if owner is None:
            return _chat_unavailable()
        self._opened = {}
        owner.mark_setup_action_displayed(call.arguments["action"])
        result = owner.activate_setup_action(call.arguments["action"])
        outcome = _chat_outcome(result)
        if result.get("status") != "opened":
            return outcome
        return Outcome(result={"url": None, "sign_in": None, **self._opened})

    async def _dictation_start(self, call: Call) -> Outcome:
        chat = self._service.chat
        if chat.owner is None:
            return _chat_unavailable()
        async with self._dictation_lock:
            if chat.dictation.active:
                return Outcome("noop")
            channel = self._control.capture_channels(details=False)["self"]
            off = not channel["desired_active"]
            chat.dictation.start(
                call.arguments.get("base", ""),
                owner=call.session,
                talk_was_off=off,
                on_limit=lambda: self._service.spawn(self.end_dictation(), "chat-dictation-limit"),
            )
            if not off:
                return Outcome()
            outcome = await self._capture(
                _derived(call, {"channel": "self", "enabled": True}, "talk")
            )
            if outcome.status in ("applied", "noop"):
                return Outcome()
        await self.end_dictation()
        return outcome

    async def end_dictation(self) -> str:
        dictation = self._service.chat.dictation
        if not dictation.active:
            return ""
        restore = dictation.talk_was_off
        text = dictation.stop()
        if restore:
            await self._application.set_stt_enabled(False)
        return text

    async def _dictation_stop(self, call: Call) -> Outcome:
        if not self._service.chat.dictation.active:
            return Outcome("noop")
        text = await self.end_dictation()
        if call.arguments.get("send") and text.strip():
            sent = await self._chat_send(_derived(call, {"text": text}, "send"))
            return Outcome(
                sent.status,
                code=sent.code,
                message=sent.message,
                diagnostic_id=sent.diagnostic_id,
                result={"text": text},
            )
        return Outcome(result={"text": text})

    async def _launch_dismiss(self, call: Call) -> Outcome:
        item = call.arguments["item"]
        if item == "star_prompt" and call.arguments.get("opened"):
            await self._application.persist_github_star_prompt_clicked()
        self._service.dismiss_launch(item)
        return Outcome()

    async def _alert_dismiss(self, call: Call) -> Outcome:
        self._service.alerts.dismiss(call.arguments["alert"])
        return Outcome()


def _derived(call: Call, arguments: dict[str, Any], suffix: str) -> Call:
    return Call(f"{call.id[:110]}:{suffix}", call.session, arguments, call.revision)


def _failed() -> Message:
    return message("operation.failed")


def _save_failed(saved: Outcome) -> Outcome:
    return Outcome(
        saved.status,
        code=saved.code,
        message=message("operation.save_failed"),
        diagnostic_id=saved.diagnostic_id,
    )


def _verification_failed(
    status: str, outcome: ProviderCredentialVerificationOutcome, provider: str
) -> Outcome:
    return Outcome(
        status,
        code="verification_failed",
        message=message(verification_failure_message(outcome, provider)),
        diagnostic_id=(
            outcome.diagnostics.diagnostic_id if outcome.diagnostics is not None else None
        ),
    )


def _chat_unavailable() -> Outcome:
    return Outcome("rejected", code="unavailable", message=message("agent_chat.unavailable"))


def _chat_outcome(result: Mapping[str, Any]) -> Outcome:
    status = result.get("status")
    if status in ("applied", "degraded", "cancelled", "failed", "rejected", "noop"):
        return Outcome(
            status,
            code=result.get("code"),
            message=None if status in ("applied", "cancelled", "noop") else _failed(),
        )
    if status in ("declined", "sent", "sending", "opened", "verified", "displayed"):
        return Outcome()
    return Outcome("rejected", code=result.get("code"), message=_failed())


__all__ = ["Call", "ClientCommands", "Outcome", "outcome_from_receipt"]
