from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine, Iterable, Mapping
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

from puripuly_heart import __version__
from puripuly_heart.app.dashboard_notices import NoticeOrder
from puripuly_heart.app.message_catalog import known_message
from puripuly_heart.app.ports.client_messages import Message, UnavailableReason, message
from puripuly_heart.app.ports.peer_sharing import PeerSharingSpeech, unavailable_presentation
from puripuly_heart.app.ports.settings_view import PhotoStatusSnapshot
from puripuly_heart.app.services.application_audio_devices import enumerate_audio_devices
from puripuly_heart.app.services.application_control import (
    effective_secret_presence,
    photo_availability,
    secret_keys,
)
from puripuly_heart.app.services.audio_levels import LevelReading
from puripuly_heart.app.services.client_state.alerts import AlertLog
from puripuly_heart.app.services.client_state.chat import ChatProjection
from puripuly_heart.app.services.client_state.choices import (
    Availability,
    ChoiceEvidence,
    Devices,
    availability_scopes,
    build_choices,
)
from puripuly_heart.app.services.client_state.commands import Call, ClientCommands, Outcome
from puripuly_heart.app.services.client_state.conversation import (
    ConversationProjection,
    LiveSpeech,
)
from puripuly_heart.app.services.client_state.ledger import SettingsLedger, origin
from puripuly_heart.app.services.client_state.operations import Operation, Operations
from puripuly_heart.app.services.client_state.sections import (
    Verification,
    accounts_section,
    captions_section,
    consent_section,
    credentials_section,
    dashboard_section,
    direct_link_section,
    extensions_section,
    models_section,
    notices_section,
    osc_section,
    photo_section,
    presets_section,
    unproven_credentials,
    voice_control_section,
)
from puripuly_heart.app.services.client_state.settings_fields import (
    FieldRejected,
    SettingsPlan,
    plan_settings,
    project_settings,
    recognition_choice,
    translation_choice,
)
from puripuly_heart.app.services.client_state.store import (
    CHAT_FEED,
    CONVERSATION_FEED,
    LEVEL_FEEDS,
    StateStore,
)
from puripuly_heart.app.services.client_state.text import as_message, part
from puripuly_heart.app.services.model_assets import MODEL_ASSETS_ORIGIN
from puripuly_heart.app.services.preset_presentation import PresetPresentation
from puripuly_heart.app.services.telemetry_reporting import TelemetryReportingOwner
from puripuly_heart.app.services.voice_feedback import voice_result
from puripuly_heart.config.provider_values import LOCAL_GPU_PROVIDERS
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import (
    TranslationConnection,
    TranslationModel,
    provider_llm_for_translation,
)
from puripuly_heart.core.conversation_history import ConversationHistory
from puripuly_heart.core.diagnostics import emit_failure, exception_diagnostics
from puripuly_heart.core.http_extensions import http_extension_secret_key
from puripuly_heart.core.runtime_logging import main_log_directory
from puripuly_heart.core.updater import UpdateCheckError
from puripuly_heart.protocol.schema import SchemaError, command_arguments, validate

if TYPE_CHECKING:
    from puripuly_heart.app.ports.chatgpt_account import ChatGptAccountSnapshot
    from puripuly_heart.app.services.application_control import ApplicationControlOwner
    from puripuly_heart.app.services.ui_application import UiApplicationBoundary

logger = logging.getLogger(__name__)

SETTLE_INTERVAL = 0.05
POLL_INTERVAL = 1.0
FIRST_STATE_TIMEOUT = 10.0
FIRST_CLIENT_TIMEOUT = 30.0
UNATTENDED_GRACE = 3.0
UNATTENDED_SHUTDOWN = 30.0
STAR_PROMPT_DELAY = 2.5
LISTENING_TIMEOUT = 20.0
_REVISION_COMMANDS = frozenset({"settings.apply", "languages.swap", "prompt.reset"})
_OBSERVED_TOPICS = (
    "operation",
    "settings",
    "capture",
    "voice_input",
    "auth",
    "error",
    "session_state_changed",
)
_CAPTURE_CHANNELS = {"levels.self": "self", "levels.peer": "peer"}


class Client(Protocol):
    id: str
    attends: bool

    @property
    def feeds(self) -> frozenset[str]: ...

    def post(self, message: dict[str, Any]) -> None: ...

    def post_levels(self, channel: str, sample: dict[str, Any]) -> None: ...


class ClientPresentation(Protocol):
    store: StateStore
    alerts: AlertLog
    live: LiveSpeech
    history: ConversationHistory
    projections: dict[str, object]

    def connect(self, changed: Callable[[str], None]) -> None: ...

    def observe_mic_finals(self, observer: Callable[[Any], None]) -> None: ...

    def available_locales(self) -> tuple[str, ...]: ...


def signed_in_accounts(
    chatgpt: ChatGptAccountSnapshot, managed: Mapping[str, object]
) -> frozenset[str]:
    signed_in = {"chatgpt": chatgpt.signed_in, "managed": managed["credential_present"]}
    return frozenset(account for account, present in signed_in.items() if present)


class ClientService:
    def __init__(
        self,
        application: UiApplicationBoundary,
        control: ApplicationControlOwner,
        presentation: ClientPresentation,
        *,
        instance_id: str,
        attended: bool = False,
    ) -> None:
        self.application = application
        self.control = control
        self.store = presentation.store
        self.alerts = presentation.alerts
        self.verifications: dict[str, Verification] = {}
        self.sign_in: dict[str, object] | None = None
        self._signing_in = False
        self.tried_talk = False
        self._presentation = presentation
        self._instance_id = instance_id
        self._attended = attended
        self._clients: list[Client] = []
        self.chat = ChatProjection(
            self.store,
            application.agent_chat(),
            presentation.history,
            watched=lambda: any(CHAT_FEED in client.feeds for client in self._clients),
        )
        self._tasks: set[asyncio.Task[object]] = set()
        self._operations = Operations(self.store)
        self._ledger = SettingsLedger(
            self.store,
            settings=control.settings.require_committed,
            loopback_target=lambda: str(application.current_loopback_capture_option_value()),
        )
        self._conversation = ConversationProjection(self.store, presentation.history)
        self._conversation_changed = True
        self._notices = NoticeOrder()
        self._presets: PresetPresentation | None = None
        self._devices = Devices()
        self._credentials: dict[str, bool] = {}
        self._stored: frozenset[str] = frozenset()
        self._unproven: frozenset[str] = frozenset()
        self._credentials_readable = False
        self._availability = Availability()
        self._blocked = Availability()
        self._checked = False
        self._photo_status: PhotoStatusSnapshot | None = None
        self._evidence_key: object = None
        self._shown_choices: object = None
        self._voice_turn: tuple[str, int, int] | None = None
        self._voice_phase = "idle"
        self._voice_outcome: (
            tuple[str, Mapping[str, object], Mapping[str, object] | None] | None
        ) = None
        self._voice_timer: asyncio.TimerHandle | None = None
        self._transferring = False
        self._navigation = 0
        self._launch: dict[str, object] = {
            "founder_letter": False,
            "update": None,
            "star_prompt": False,
        }
        self._attended_before = False
        self._unattended: asyncio.Task[object] | None = None
        self._dirty = asyncio.Event()
        self._evidence_due = asyncio.Event()
        self._evidence_ready = asyncio.Event()
        self._credential_changes = 0
        self._closing = False
        self._stuck = False
        self._commands = ClientCommands(self)
        self.store.set("navigation", {"sequence": 0, "section": None, "provider": None})

    def start(self) -> None:
        presentation = self._presentation
        presentation.observe_mic_finals(self.chat.dictation.on_final)
        presentation.connect(self._presented)
        presentation.history.observe_records(self._conversation_moved)
        for topic in _OBSERVED_TOPICS:
            self.control.events.observe(topic, self._observed)
        self.control.preset_presentation.observe(self._presets_changed)
        sharing = self.application.peer_sharing()
        if sharing is not None:
            sharing.observe(lambda _presentation: self.changed())
            sharing.observe_speech(self._link_speech)
        self._evidence_due.set()
        self.spawn(self._keep_current(), "client-state")
        self.spawn(self._keep_evidence(), "client-state-evidence")
        if self._attended:
            self._unattended = self.spawn(self._stop_without_client(), "client-state-first-client")
            self.spawn(self._after_launch(), "client-state-after-launch")

    async def close(self) -> None:
        self._closing = True
        if self._voice_timer is not None:
            self._voice_timer.cancel()
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def spawn(self, work: Coroutine[Any, Any, object], name: str) -> asyncio.Task[object]:
        task = asyncio.get_running_loop().create_task(work, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._settled)
        return task

    def _settled(self, task: asyncio.Task[object]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (failure := task.exception()) is not None:
            self.retain_failure("client_state", failure)

    def retain_failure(self, operation: str, exception: BaseException) -> str:
        diagnostics = exception_diagnostics(
            exception,
            component="client.state",
            operation=operation,
            code="client_state_failed",
        )
        emit_failure(logger, diagnostics)
        return diagnostics.diagnostic_id

    async def prepare(self) -> None:
        await self._credentials_current()
        self.flush()

    async def _credentials_current(self) -> None:
        try:
            await asyncio.wait_for(self._evidence_ready.wait(), FIRST_STATE_TIMEOUT)
        except TimeoutError:
            logger.warning("[Lifecycle] client_state_late")

    def attach(self, client: Client) -> None:
        self._clients.append(client)
        if client.attends:
            self._attended_before = True
            if self._unattended is not None:
                self._unattended.cancel()
                self._unattended = None
        self.feeds_changed(client)
        self.flush()

    def attached(self, session: str) -> bool:
        return any(client.id == session for client in self._clients)

    def detach(self, client: Client, *, farewell: bool) -> None:
        self._clients.remove(client)
        self.feeds_changed(client)
        dictation = self.chat.dictation
        if dictation.active and dictation.owner == client.id:
            self.spawn(self._commands.end_dictation(), "client-state-dictation")
        self._commands.end_placement(client.id)
        if self._closing or not client.attends or any(item.attends for item in self._clients):
            self.changed()
            return
        self._unattended = self.spawn(
            self._stop_unattended(farewell=farewell), "client-state-unattended"
        )

    async def _stop_without_client(self) -> None:
        await asyncio.sleep(FIRST_CLIENT_TIMEOUT)
        logger.warning("[Lifecycle] client_absent")
        await self._stop_application()

    async def _stop_unattended(self, *, farewell: bool) -> None:
        if farewell and self._attended:
            await self._stop_application()
            return
        if not farewell:
            await asyncio.sleep(UNATTENDED_GRACE)
        await self._attempt("client_state", self._stop_listening)
        if self._attended:
            await asyncio.sleep(UNATTENDED_SHUTDOWN)
            await self._stop_application()

    async def _stop_listening(self) -> None:
        starting = self.control.starting_toggles()
        running = [
            channel
            for channel, state in self.control.capture_channels(details=False).items()
            if state["desired_active"] or state["effective_active"] or channel in starting
        ]
        if not running:
            return
        logger.warning("[Lifecycle] client_lost")
        for channel in running:
            await self.control.submit(
                "capture.set",
                {"channel": channel, "enabled": False},
                request_id=uuid4().hex,
            )
        self.alerts.add(message("operation.window_closed"), tone="info")

    async def _stop_application(self) -> None:
        await self.control.submit("app.stop", {}, request_id=uuid4().hex)

    def feeds_changed(self, _client: Client) -> None:
        meters = self.application.audio_levels()
        if meters is not None:
            meters.watch(
                {
                    channel: self._level_sink(feed, channel)
                    for feed, channel in _CAPTURE_CHANNELS.items()
                    if any(feed in client.feeds for client in self._clients)
                }
            )
        if any(CONVERSATION_FEED in client.feeds for client in self._clients):
            self.changed()
        self.chat.refresh()

    def _level_sink(self, feed: str, channel: str) -> Callable[[LevelReading], None]:
        def publish(reading: LevelReading) -> None:
            failure = None
            if reading.failure is not None:
                identifier = f"audio_test.error.{reading.failure}"
                failure = message(
                    identifier if known_message(identifier) else "audio_test.error.generic"
                ).to_json()
            elif reading.fallback:
                failure = message("audio_test.device.default_fallback").to_json()
            sample = {
                "level": reading.level,
                "probability": reading.probability,
                "threshold": reading.threshold,
                "speech": reading.speech,
                "failure": failure,
            }
            for client in self._clients:
                if feed in client.feeds:
                    client.post_levels(channel, sample)

        return publish

    def submit(self, client: Client, command: dict[str, Any]) -> None:
        identifier = command["id"]
        refusal = self._refusal(command)
        if refusal is not None:
            client.post(refusal)
            return
        name = command["name"]
        call = Call(identifier, client.id, command["arguments"], command.get("revision"))
        client.post({"type": "accepted", "id": identifier})
        known = self._operations.get(identifier)
        if known is not None:
            self._operations.join(known, client)
            return
        self._operations.begin(
            name,
            call,
            client,
            lambda operation: self.spawn(self._execute(operation), f"client-command:{name}"),
        )

    def _refusal(self, command: dict[str, Any]) -> dict[str, Any] | None:
        identifier, name = command["id"], command["name"]
        definition = command_arguments().get(name)
        if definition is None:
            return _refused(identifier, "unknown_command", detail=name[:64])
        if self._closing:
            return _refused(identifier, "stopping")
        arguments, revision = command["arguments"], command.get("revision")
        try:
            validate(definition, arguments)
        except SchemaError as exc:
            return _refused(identifier, "invalid_arguments", detail=str(exc))
        if name in _REVISION_COMMANDS and revision is None:
            return _refused(identifier, "revision_required")
        known = self._operations.get(identifier)
        if known is not None:
            matches = self._operations.matches(known, name, arguments, revision)
            return None if matches else _refused(identifier, "id_reused")
        return _refused(identifier, "busy") if self._operations.full else None

    async def _execute(self, operation: Operation) -> None:
        call = operation.call
        origin.set(call.session)
        try:
            outcome = await self._commands.handlers[operation.command](call)
            await self._credentials_current()
        except asyncio.CancelledError:
            self._operations.finish(operation, Outcome("cancelled"))
            raise
        except Exception as exc:
            outcome = Outcome(
                "failed",
                code="internal_error",
                message=message("operation.failed"),
                diagnostic_id=self.retain_failure("client_command", exc),
            )
        self._refresh()
        self._operations.finish(operation, outcome)

    def cancel(self, client: Client, identifier: str) -> dict[str, Any]:
        operation = self._operations.get(identifier)
        if operation is None or operation.outcome is not None:
            return _refused(identifier, "not_running")
        work = self._cancellation(operation)
        if work is None:
            return _refused(identifier, "not_cancellable")
        self.spawn(work, "client-command-cancel")
        return {"type": "accepted", "id": identifier}

    def _cancellation(self, operation: Operation) -> Coroutine[Any, Any, object] | None:
        name = operation.command
        if name in ("models.download", "models.import"):
            return self.application.cancel_model_asset(operation.call.arguments["model"])
        handler = {
            "chat.send": "chat.cancel",
            "accounts.sign_in": "accounts.cancel_sign_in",
        }.get(name)
        if handler is None:
            return None
        return self._commands.handlers[handler](
            Call(f"{operation.call.id[:110]}:cancel", operation.call.session, {}, None)
        )

    def changed_elsewhere(self, base: int | None, session: str) -> bool:
        return self._ledger.changed_elsewhere(base, session)

    def blocked_by(self, field: str) -> tuple[UnavailableReason, ...]:
        settings = self.control.settings.require_committed()
        if field == "translation.selection":
            return self._blocked.translation.get(translation_choice(settings), ())
        channel = field.removeprefix("recognition.")
        return self._blocked.recognition.get((channel, recognition_choice(settings, channel)), ())

    def rejected(self, key: str) -> bool:
        verification = self.verifications.get(key)
        return verification is not None and verification.state == "failed"

    def set_sign_in(self, value: dict[str, object] | None) -> None:
        self._signing_in = self._signing_in or value is not None
        self.sign_in = value
        self.changed()

    def set_verification(self, key: str, state: Verification | None) -> None:
        if state is None:
            self.verifications.pop(key, None)
        else:
            self.verifications[key] = state
        if state is None or state.state == "failed":
            self.credentials_changed()
        self.changed()

    def known_credential(self, key: str) -> bool:
        return key in secret_keys(self.application)

    def saved_secret(self, key: str) -> str | None:
        loaded = self.application.settings_secrets().load_values((key,))
        return loaded.snapshot.get(key) if loaded.snapshot is not None else None

    def is_current_secret(self, key: str, value: str) -> bool:
        return self.saved_secret(key) == value

    def credentials_changed(self) -> None:
        self._credential_changes += 1
        self._evidence_ready.clear()
        self._evidence_due.set()

    def navigate(self, section: str, provider: str | None) -> bool:
        if not any(client.attends and CHAT_FEED in client.feeds for client in self._clients):
            return False
        self._navigation += 1
        self.store.set(
            "navigation",
            {"sequence": self._navigation, "section": section, "provider": provider},
        )
        return True

    def dismiss_launch(self, item: str) -> None:
        self._launch[item] = None if item == "update" else False
        self.changed()

    async def refresh_photo(self) -> None:
        self._photo_status = await self.application.photo_status(refresh=True)
        self.changed()

    async def refresh_devices(self) -> None:
        canonical = self.control.settings.require_committed()
        found = await asyncio.to_thread(enumerate_audio_devices, canonical)
        loopback = await asyncio.to_thread(self.application.list_loopback_capture_options)
        self._devices = Devices(
            host_apis=tuple(found["host_apis"]),
            microphones=tuple(
                (device["name"], device["host_api"]) for device in found["microphones"]
            ),
            loopback=tuple(loopback),
        )
        self._publish_choices()

    async def discover_gpus_if_needed(self) -> None:
        settings = self.control.settings.require_committed()
        chosen = {
            recognition_choice(settings, "self"),
            recognition_choice(settings, "peer"),
            translation_choice(settings),
        }
        if chosen & (LOCAL_GPU_PROVIDERS | {"managed_gemma_gpu"}):
            await self.application.ensure_gpu_device_discovery()

    def reject_unlisted(self, plan: SettingsPlan, changed: Iterable[str]) -> None:
        current = str(self.application.current_loopback_capture_option_value())
        held = project_settings(
            self.control.settings.require_committed(), loopback_target=current
        ).values
        values = project_settings(
            plan.candidate, loopback_target=plan.loopback_target or current
        ).values
        rules = build_choices(self._evidence(plan.candidate), self._availability)["fields"]
        for field in changed:
            options = rules[field].get("options")
            if options is None:
                continue
            listed = {option["value"]: option for option in options}
            value = values[field]
            if isinstance(value, Mapping):
                value = value["mode"]
            for item in value if isinstance(value, list) else [value]:
                option = listed.get(item)
                if (option is None or not option["selectable"]) and values[field] != held[field]:
                    reason = option.get("reason") if option is not None else None
                    raise FieldRejected(
                        field,
                        (
                            Message.from_json(reason)
                            if reason is not None
                            else message("settings.rejected.choice")
                        ),
                    )

    async def preview(self, candidate: AppSettingsVNext) -> dict[str, object]:
        evidence = self._evidence(candidate)
        projection = project_settings(
            candidate,
            loopback_target=str(self.application.current_loopback_capture_option_value()),
        )
        return {
            "values": projection.values,
            "choices": {
                **build_choices(evidence, await self._inspect(evidence)),
                "checked": True,
            },
        }

    def changed(self) -> None:
        self._dirty.set()

    def _presented(self, key: str) -> None:
        if key == "founder_letter":
            self._launch["founder_letter"] = True
        self.changed()

    def _conversation_moved(self) -> None:
        self._conversation_changed = True
        self.changed()

    def _observed(self, event: dict) -> None:
        topic = event["topic"]
        if topic == "settings":
            self._ledger.touched()
            self._evidence_due.set()
        elif topic == "auth" and self.sign_in is not None:
            phase = event.get("phase")
            if phase in ("authorization_required", "callback_received", "recovery_started"):
                self.sign_in = {
                    **self.sign_in,
                    "phase": phase,
                    **(
                        {"authorization_url": event["authorization_url"]}
                        if "authorization_url" in event
                        else {}
                    ),
                }
        elif topic == "voice_input":
            self._voice_event(event)
        self.changed()

    def _presets_changed(self, presentation: PresetPresentation) -> None:
        self._presets = presentation
        self.changed()

    def _link_speech(self, speech: PeerSharingSpeech) -> None:
        self._presentation.live.show_link_speech(
            speech.number, turn=speech.turn, kind=speech.kind, text=speech.text
        )

    def _voice_event(self, event: dict) -> None:
        session = event.get("session")
        if not isinstance(session, str):
            return
        turn = (session, int(event.get("epoch") or 0), int(event.get("turn") or 0))
        newest = self._voice_turn
        if newest is not None and newest[0] == session and turn[1:] < newest[1:]:
            return
        self._voice_turn = turn
        kind = event.get("kind")
        if kind == "capture_ready":
            self._set_voice_phase("listening")
            self._voice_timer = asyncio.get_running_loop().call_later(
                LISTENING_TIMEOUT, self._voice_idle
            )
            return
        if kind == "capture_ended":
            if self._voice_phase == "listening":
                self._voice_phase = "heard"
                self.changed()
            return
        terminal = kind == "execution" and event.get("terminal")
        if not (
            terminal
            or kind in ("cancelled", "failed")
            or (kind == "decision" and event.get("status") != "accepted")
        ):
            return
        receipt = self.application.latest_voice_receipt() if terminal else None
        self._voice_idle()
        if voice_result(event, receipt, as_message) is None:
            return
        identity = f"{turn[0]}:{turn[1]}:{turn[2]}"
        self._voice_outcome = (identity, dict(event), receipt)
        heard = self.application.voice_transcript(*turn)
        self._presentation.live.show_voice_command(
            {"id": identity, "text": heard} if heard else None
        )

    def _set_voice_phase(self, phase: str) -> None:
        if self._voice_timer is not None:
            self._voice_timer.cancel()
            self._voice_timer = None
        self._voice_phase = phase
        self.changed()

    def _voice_idle(self) -> None:
        self._set_voice_phase("idle")

    async def _keep_current(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            try:
                await asyncio.wait_for(self._dirty.wait(), POLL_INTERVAL)
                await asyncio.sleep(SETTLE_INTERVAL)
            except TimeoutError:
                pass
            if not self._clients:
                self._dirty.clear()
                continue
            started = loop.time()
            self._refresh()
            await asyncio.sleep(min(1.0, (loop.time() - started) * 2))

    def _refresh(self) -> None:
        try:
            self.flush()
        except Exception as exc:
            if not self._stuck:
                self._stuck = True
                self.retain_failure("client_state", exc)
        else:
            self._stuck = False

    def flush(self) -> None:
        self._dirty.clear()
        self._ledger.refresh()
        application, projections = self.application, self._presentation.projections
        settings = self.control.settings.require_committed()
        sharing = application.peer_sharing()
        presentation = sharing.presentation() if sharing is not None else None
        output = application.output_status()
        store = self.store
        store.set(
            "app",
            {
                "phase": "ready",
                "core_version": __version__,
                "instance_id": self._instance_id,
                "attended": self._attended,
                "log_directory": str(main_log_directory()),
            },
        )
        store.set(
            "dashboard",
            dashboard_section(
                application,
                projections,
                channels=self.control.capture_channels(details=False),
                starting=self.control.starting_toggles(),
                settings=settings,
                availability=self._blocked,
                translation_ready=self.control.translation_control_state()[2],
                sharing=presentation,
                tried_talk=self.tried_talk,
            ),
        )
        store.set("notices", notices_section(application, projections, self._notices))
        if self._presets is not None:
            store.set("presets", presets_section(self._presets, settings))
        transfers = self.transfers()
        if self._transferring and not transfers:
            self.spawn(self._transfers_ended(), "client-state-models")
        self._transferring = bool(transfers)
        store.set("models", models_section(application, transfers))
        registry = application.http_extension_registry()
        if registry is not None:
            store.set("extensions", extensions_section(registry))
        chatgpt = application.chatgpt_account_snapshot()
        managed = application.managed_account_snapshot()
        store.set(
            "accounts",
            accounts_section(
                application,
                projections,
                self.sign_in,
                chatgpt=chatgpt,
                managed=managed,
                managed_china=settings.intent.translation.connection
                == TranslationConnection.MANAGED_CHINA.value,
            ),
        )
        store.set(
            "credentials",
            credentials_section(
                settings,
                readable=self._credentials_readable,
                present=self._credentials,
                stored=self._stored,
                extension_labels=self._extension_labels(),
                verifications=self.verifications,
            ),
        )
        store.set(
            "photo",
            photo_section(
                settings,
                self._photo_status,
                availability=photo_availability(
                    settings.intent.photo, self._photo_status or PhotoStatusSnapshot(None)
                ),
                testing=self._operations.running("photo.test_coordinates"),
            ),
        )
        calibration = self.control.calibration()
        store.set(
            "captions",
            captions_section(
                application,
                output=output["overlay"],
                draft=calibration.draft if calibration is not None else None,
            ),
        )
        store.set("osc", osc_section(output["osc"]))
        voice = self.control.voice_input.status()
        if not voice["enabled"] and self._voice_outcome is not None:
            self._voice_outcome = None
            self._presentation.live.show_voice_command(None)
        store.set(
            "voice_control",
            voice_control_section(
                voice,
                phase=self._voice_phase,
                outcome=self._voice_outcome,
                localize=as_message,
                part=part,
            ),
        )
        store.set(
            "direct_link",
            direct_link_section(
                presentation or unavailable_presentation(),
                notice_accepted=sharing is not None and sharing.notice_accepted,
            ),
        )
        if presentation is not None:
            self._presentation.live.retain_link_people(
                frozenset(person.number for person in presentation.participants)
            )
        store.set(
            "consent",
            consent_section(
                application,
                settings,
                direct_link=sharing is not None and sharing.notice_accepted,
            ),
        )
        store.set(
            "launch",
            {
                "first_run": bool(projections.get("launch_input_hint_first_launch")),
                **self._launch,
            },
        )
        self._show_download_progress()
        if self._conversation_changed and any(
            CONVERSATION_FEED in client.feeds for client in self._clients
        ):
            self._conversation_changed = False
            self._conversation.refresh()
        meters = application.audio_levels()
        if meters is not None and any(set(LEVEL_FEEDS) & client.feeds for client in self._clients):
            meters.refresh()
        accounts = signed_in_accounts(chatgpt, managed)
        self._publish_choices(accounts)
        self._watch_evidence(accounts)

    def transfers(self) -> dict[str, int | None]:
        found: dict[str, int | None] = {}
        recognition = self.control.provisioning()
        if recognition is not None:
            for backend in ("cpu", "gpu"):
                activity = recognition.snapshot.activity_for(backend)
                if activity is not None and activity.origin != MODEL_ASSETS_ORIGIN:
                    found[activity.model_id] = activity.progress_percent
        translation = self.control.gemma()
        if translation is not None:
            snapshot = translation.snapshot
            if snapshot.state == "downloading" and snapshot.model_id is not None:
                found[snapshot.model_id] = snapshot.progress_percent
        return found

    async def _transfers_ended(self) -> None:
        await self.application.refresh_model_assets()
        await self._refresh_availability()
        for channel in ("self", "peer"):
            waiting = channel in self.control.starting_toggles()
            missing = any(
                reason.needs is not None and reason.needs.kind == "model"
                for reason in self.blocked_by(f"recognition.{channel}")
            )
            if waiting and missing and not self.transfers():
                await self.control.submit(
                    "capture.set",
                    {"channel": channel, "enabled": False},
                    request_id=f"client-state-{uuid4().hex}",
                )

    def _show_download_progress(self) -> None:
        percents = {
            entry.model_id: entry.progress_percent
            for entry in self.application.model_asset_entries()
        }
        for operation in self._operations.active:
            if operation.command in ("models.download", "models.import"):
                self._operations.progress(
                    operation, percents.get(operation.call.arguments["model"])
                )

    def _extension_labels(self) -> dict[str, str]:
        registry = self.application.http_extension_registry()
        if registry is None:
            return {}
        return {
            http_extension_secret_key(loaded.definition.id, secret.id): (
                f"{loaded.definition.name}: {secret.label}"
            )
            for loaded in registry.snapshot.extensions
            for secret in loaded.definition.secrets
        }

    def _watch_evidence(self, accounts: frozenset[str]) -> None:
        registry = self.application.http_extension_registry()
        key = (
            tuple(
                (entry.model_id, entry.status) for entry in self.application.model_asset_entries()
            ),
            accounts,
            registry.snapshot if registry is not None else None,
        )
        if key != self._evidence_key:
            self._evidence_key = key
            self._evidence_due.set()

    def _accounts(self) -> frozenset[str]:
        return signed_in_accounts(
            self.application.chatgpt_account_snapshot(),
            self.application.managed_account_snapshot(),
        )

    def _usable_credentials(self) -> dict[str, bool]:
        return {
            key: present and not self.rejected(key) for key, present in self._credentials.items()
        }

    def connected(self) -> Callable[[TranslationModel, TranslationConnection], bool]:
        accounts = self._accounts()
        credentials = self._usable_credentials()

        def check(model: TranslationModel, connection: TranslationConnection) -> bool:
            if connection in (TranslationConnection.MANAGED, TranslationConnection.MANAGED_CHINA):
                return "managed" in accounts
            if connection == TranslationConnection.CHATGPT:
                return "chatgpt" in accounts
            provider = provider_llm_for_translation(model.value, connection.value)
            return credentials.get(f"{provider}_api_key", False)

        return check

    def _evidence(
        self, settings: AppSettingsVNext, accounts: frozenset[str] | None = None
    ) -> ChoiceEvidence:
        projections = self._presentation.projections
        gpu = self.control.gpu()
        registry = self.application.http_extension_registry()
        devices = self._devices
        return ChoiceEvidence(
            settings=settings,
            locales=self._presentation.available_locales(),
            devices=Devices(
                host_apis=devices.host_apis,
                microphones=devices.microphones,
                loopback=devices.loopback,
                recognition_gpus=(
                    gpu.device_options if gpu is not None and gpu.discovered else None
                ),
                translation_gpus=(
                    tuple(projections["llm_gpu_devices"])
                    if "llm_gpu_devices" in projections
                    else None
                ),
            ),
            credentials=self._usable_credentials(),
            accounts=self._accounts() if accounts is None else accounts,
            extensions=(
                tuple(
                    (
                        loaded.definition.id,
                        loaded.definition.name,
                        loaded.definition.description,
                    )
                    for loaded in registry.snapshot.extensions
                )
                if registry is not None
                else ()
            ),
            installed_models=frozenset(
                entry.model_id
                for entry in self.application.model_asset_entries()
                if entry.status == "installed"
            ),
        )

    async def _inspect(self, evidence: ChoiceEvidence) -> Availability:
        settings = self.control.settings
        connected = self.connected()
        scopes, collect = availability_scopes(
            evidence,
            lambda changes: plan_settings(
                evidence.settings,
                changes,
                materialize_translation=settings.materialize_translation,
                with_telemetry=settings.with_telemetry_enabled,
                connected=connected,
            ).candidate,
        )
        return collect(
            await self.control.preset_readiness.inspect_scopes(scopes, doubted=self._unproven)
        )

    def _publish_choices(self, accounts: frozenset[str] | None = None) -> None:
        evidence = self._evidence(self.control.settings.require_committed(), accounts)
        source = (evidence, self._availability, self._checked)
        if source == self._shown_choices:
            return
        self._shown_choices = source
        self.store.set(
            "choices",
            {**build_choices(evidence, self._availability), "checked": self._checked},
        )

    async def _keep_evidence(self) -> None:
        await asyncio.gather(
            self._attempt("client_evidence", self.refresh_devices),
            self._attempt("client_evidence", self.application.refresh_model_assets),
        )
        while True:
            await self._evidence_due.wait()
            await asyncio.sleep(SETTLE_INTERVAL)
            self._evidence_due.clear()
            changes = self._credential_changes
            await self._attempt("client_evidence", self._refresh_credentials)
            await self._attempt("client_evidence", self._refresh_photo_locally)
            await self._attempt("client_evidence", self._refresh_availability)
            if changes == self._credential_changes:
                self._evidence_ready.set()
            self.changed()

    async def _attempt(
        self, operation: str, work: Callable[[], Coroutine[Any, Any, object]]
    ) -> None:
        try:
            await work()
        except Exception as exc:
            self.retain_failure(operation, exc)

    async def _refresh_credentials(self) -> None:
        keys = secret_keys(self.application)
        loaded = await asyncio.to_thread(
            self.application.settings_secrets().load_values, (*keys, "alibaba_api_key")
        )
        self._credentials_readable = loaded.snapshot is not None and loaded.diagnostics is None
        self._credentials = (
            effective_secret_presence(keys, loaded.snapshot) if loaded.snapshot is not None else {}
        )
        self._stored = frozenset(
            key for key in keys if loaded.snapshot is not None and loaded.snapshot.get(key)
        )
        self._unproven = unproven_credentials(
            self.control.settings.require_committed(), self._stored
        )

    async def _refresh_photo_locally(self) -> None:
        self._photo_status = await self.application.photo_status(refresh=False)

    async def _refresh_availability(self) -> None:
        settings = self.control.settings.require_committed()
        availability = await self._inspect(self._evidence(settings))
        if self.control.settings.require_committed() is settings:
            self._availability = availability
            self._blocked = availability.trusting(
                frozenset(key for key in self._unproven if not self.rejected(key))
            )
            self._checked = True
        else:
            self._evidence_due.set()

    async def _after_launch(self) -> None:
        application = self.application
        TelemetryReportingOwner(
            application,
            run_background=lambda work: self.spawn(work(), "client-state-telemetry"),
            queue_settings_mutation=lambda work: self.spawn(work(), "client-state-telemetry"),
            is_shutting_down=lambda: self._closing,
        ).schedule_app_active_day_report()
        await asyncio.gather(
            self._attempt("client_launch", application.prepare_runtime_after_launch),
            self._announce(),
        )

    async def _announce(self) -> None:
        exhausted = False

        async def usage() -> None:
            nonlocal exhausted
            exhausted = await self.application.refresh_openrouter_usage_after_launch()

        async def update() -> None:
            try:
                info = await self.application.check_for_update()
            except UpdateCheckError:
                return
            if info is not None:
                self._launch["update"] = {
                    "version": info.version,
                    "url": info.download_url,
                    "notes": info.release_notes,
                }
                self.changed()

        await asyncio.gather(
            self._attempt("client_launch", usage), self._attempt("client_launch", update)
        )
        if exhausted:
            return

        async def star() -> None:
            await self.application.start_github_star_prompt(self._offer_star)

        await self._attempt("client_launch", star)

    async def _offer_star(self, generation: int) -> bool:
        application = self.application

        def quiet() -> bool:
            return (
                self._launch["update"] is None
                and not self._launch["founder_letter"]
                and not self.alerts.failed
                and not self._signing_in
            )

        def wanted() -> bool:
            return (
                quiet()
                and application.should_show_github_star_prompt()
                and application.is_current_github_star_prompt_generation(generation)
            )

        if not await application.persist_github_star_prompt_eligible_launch() or not wanted():
            return False
        await asyncio.sleep(STAR_PROMPT_DELAY)
        if not wanted() or not await application.persist_github_star_prompt_opened(
            should_open=quiet
        ):
            return False
        self._launch["star_prompt"] = True
        self.changed()
        return True


def _refused(identifier: str, code: str, *, detail: str | None = None) -> dict[str, Any]:
    return {"type": "refused", "id": identifier, "error": {"code": code, "detail": detail}}


__all__ = ["ClientPresentation", "ClientService"]
