from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from puripuly_heart.app.dashboard_notices import (
    GPU_ACTION_KEYS,
    NoticeInputs,
    NoticeOrder,
    capture_notices,
    overlay_failure_notice,
)
from puripuly_heart.app.direct_link_presentation import PASSING_MESSAGES, direct_link_group
from puripuly_heart.app.message_catalog import known_message
from puripuly_heart.app.overlay_peer_contract import (
    build_overlay_peer_consumer_contract_from_state,
    capture_presentation_from_contract,
)
from puripuly_heart.app.ports.client_messages import Message, Need, UnavailableReason, message
from puripuly_heart.app.ports.peer_sharing import PeerSharingPresentation
from puripuly_heart.app.ports.settings_view import PhotoStatusSnapshot
from puripuly_heart.app.services.agent_chat.provider_setup import PROVIDER_SETUPS
from puripuly_heart.app.services.client_state.choices import Availability
from puripuly_heart.app.services.client_state.settings_fields import (
    language_values,
    recognition_choice,
    translation_choice,
)
from puripuly_heart.app.services.client_state.text import optional
from puripuly_heart.app.services.local_asr.local_asr_selection import LOCAL_CPU_PROVIDERS
from puripuly_heart.app.services.preset_presentation import PresetPresentation
from puripuly_heart.app.services.settings.settings_application import (
    general_settings_snapshot,
    provider_settings_snapshot,
)
from puripuly_heart.app.services.voice_feedback import voice_result
from puripuly_heart.app.settings_catalog import DESKTOP_OVERLAY_REOPEN_FAILURE_REASONS
from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.config.provider_values import LOCAL_GPU_PROVIDERS
from puripuly_heart.config.resolved import OVERLAY_TARGET_DESKTOP
from puripuly_heart.config.settings_vnext.preset_projection import materialize_preset
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.photo.coordinates import inferred_coordinates

if TYPE_CHECKING:
    from puripuly_heart.app.ports.chatgpt_account import ChatGptAccountSnapshot
    from puripuly_heart.app.services.ui_application import UiApplicationBoundary
    from puripuly_heart.core.http_extensions import HttpExtensionRegistry
    from puripuly_heart.protocol.messages import (
        AccountsState,
        CaptionsState,
        ConsentState,
        CredentialsState,
        DashboardState,
        DirectLinkState,
        ExtensionsState,
        ModelsState,
        Notice,
        OscState,
        PhotoState,
        PresetsState,
        PresetValues,
        Tile,
        VoiceControlState,
    )

_CREDENTIAL_LABELS = {
    "openrouter_api_key": "settings.openrouter_api_key",
    "openai_api_key": "settings.openai_api_key",
    "deepseek_api_key": "settings.deepseek_api_key",
    "deepgram_api_key": "settings.deepgram_api_key",
    "gemini_api_key": "settings.gemini_api_key",
    "elevenlabs_scribe_api_key": "settings.elevenlabs_scribe_api_key",
    "soniox_api_key": "settings.soniox_api_key",
    "alibaba_api_key_beijing": "settings.alibaba_api_key_beijing",
    "alibaba_api_key_singapore": "settings.alibaba_api_key_singapore",
    "local_llm_api_key": "settings.local_llm.api_key",
    "custom_stt_api_key": "settings.custom_stt.api_key",
    "photo_api_key": "settings.local_llm.api_key",
}
VERIFIED_PROVIDERS = {
    setup.secret_key.value: provider for provider, setup in PROVIDER_SETUPS.items()
}
_LOCAL_RECOGNITION = LOCAL_CPU_PROVIDERS | {str(item) for item in LOCAL_GPU_PROVIDERS}


@dataclass(frozen=True, slots=True)
class Verification:
    state: str
    message: Message | None = None


def _tile(
    state: str,
    *,
    on: bool,
    reasons: tuple[UnavailableReason, ...] = (),
    code: str | None = None,
    detail: Message | None = None,
    needs: Need | None = None,
) -> Tile:
    if reasons and detail is None:
        detail = reasons[0].message
    if reasons and needs is None:
        needs = next((reason.needs for reason in reasons if reason.needs is not None), None)
    return {
        "on": on,
        "state": state,
        "code": code,
        "message": optional(detail),
        "needs": needs.to_json() if needs is not None else None,
    }


def dashboard_section(
    application: UiApplicationBoundary,
    projections: Mapping[str, object],
    *,
    channels: Mapping[str, Mapping[str, object]],
    starting: frozenset[str],
    settings: AppSettingsVNext,
    availability: Availability,
    translation_ready: bool,
    sharing: PeerSharingPresentation | None,
    tried_talk: bool,
) -> DashboardState:
    state = application.state()
    overlay_state = application.overlay_peer_presentation_state()
    contract = (
        build_overlay_peer_consumer_contract_from_state(overlay_state)
        if overlay_state is not None
        else None
    )
    capture = capture_presentation_from_contract(contract)
    own, peer = recognition_choice(settings, "self"), recognition_choice(settings, "peer")
    talk = channels["self"]
    talk_failure = talk["failure_reason"] if tried_talk or talk["desired_active"] else None
    talk_blocked = availability.recognition.get(("self", own), ())
    talk_status = projections.get("capture_status")
    if talk["effective_active"]:
        talk_state = "on"
    elif "self" in starting:
        talk_state = "starting"
    elif talk_failure is not None:
        talk_state = "warning"
    elif talk["desired_active"]:
        talk_state = "starting"
    else:
        talk_state = "off"
    peer_blocked = availability.recognition.get(("peer", peer), ())
    listen_state = (
        "warning"
        if capture.peer.warning
        else (
            "starting"
            if capture.peer.starting or ("peer" in starting and not capture.peer.enabled)
            else "on" if capture.peer.enabled else "off"
        )
    )
    captions_state = (
        "warning"
        if capture.overlay.warning
        else "starting" if capture.overlay.starting else "on" if capture.overlay.enabled else "off"
    )
    translating = state.translation_enabled
    translation_blocked = availability.translation.get(translation_choice(settings), ())
    translation_state = "starting" if "translation" in starting else "off"
    if translating:
        translation_state = (
            "starting"
            if projections.get("translation_starting")
            else (
                "warning"
                if projections.get("translation_needs_key") or not translation_ready
                else "on"
            )
        )
    captions_failure = overlay_failure_notice(contract)
    accepted = state.peer_translation_eula_accepted is True
    return {
        "talk": {
            **_tile(
                talk_state,
                on=bool(talk["desired_active"]) or "self" in starting,
                reasons=talk_blocked,
                code=(
                    str(talk_failure)
                    if talk_failure is not None
                    else "stopping" if talk_status == "stopping" else None
                ),
                detail=(
                    message("display.failed")
                    if talk_status == "failed" and not talk_blocked
                    else None
                ),
            ),
            "local_alternative": bool(talk_blocked) and own not in _LOCAL_RECOGNITION,
            "retry": False,
        },
        "listen": {
            **_tile(
                listen_state,
                on=(contract is not None and contract.peer.intent_enabled) or "peer" in starting,
                reasons=peer_blocked,
                code=contract.peer.warning_reason if contract is not None else None,
                detail=capture.process_capture_warning,
                needs=None if accepted else Need("consent", "peer_translation"),
            ),
            "local_alternative": bool(peer_blocked) and peer not in _LOCAL_RECOGNITION,
            "retry": capture.process_capture_warning_active,
        },
        "translation": _tile(
            translation_state,
            on=translating or "translation" in starting,
            reasons=translation_blocked,
        ),
        "captions": _tile(
            captions_state,
            on=contract.overlay.intent_enabled if contract is not None else False,
            code=contract.overlay.failure_reason if contract is not None else None,
            detail=captions_failure.message if captions_failure is not None else None,
        ),
        "direct_link_active": sharing is not None and sharing.receive_route == "direct",
    }


def notices_section(
    application: UiApplicationBoundary, projections: Mapping[str, object], order: NoticeOrder
) -> list[Notice]:
    local = projections.get("local_stt") or {}
    gpu = projections.get("gpu") or {}
    overlay_state = application.overlay_peer_presentation_state()
    notices = capture_notices(
        NoticeInputs(
            managed_auth_pending=bool(projections.get("managed_auth_pending")),
            local_asr_status=local.get("status"),
            local_asr_percent=local.get("percent"),
            local_asr_model_id=local.get("model_id"),
            gpu=gpu.get("notice"),
            managed_gemma=projections.get("managed_gemma"),
            overlay_fallback=bool(projections.get("overlay_fallback")),
            vrchat_osc=bool(projections.get("vrchat_osc")),
            overlay_peer=(
                build_overlay_peer_consumer_contract_from_state(overlay_state)
                if overlay_state is not None
                else None
            ),
        )
    )
    return [
        {
            "id": source,
            "message": notices[source].message.to_json(),
            "tone": notices[source].tone or "info",
            "progress_percent": notices[source].progress_percent,
            "working": notices[source].working,
            "action": (
                {
                    "id": notices[source].action,
                    "label": (
                        message(GPU_ACTION_KEYS[notices[source].action]).to_json()
                        if notices[source].action in GPU_ACTION_KEYS
                        else None
                    ),
                }
                if notices[source].action is not None
                else (
                    {"id": "cancel", "label": message("model_assets.action.cancel").to_json()}
                    if source == "managed_gemma" and notices[source].working
                    else None
                )
            ),
        }
        for source in order.arrange(notices)
    ]


def preset_values(settings: AppSettingsVNext) -> PresetValues:
    return {
        **{f"languages.{name}": code for name, code in language_values(settings).items()},
        "recognition.self": recognition_choice(settings, "self"),
        "recognition.peer": recognition_choice(settings, "peer"),
        "translation.selection": translation_choice(settings),
    }


def presets_section(presentation: PresetPresentation, settings: AppSettingsVNext) -> PresetsState:
    slots = []
    active = settings.intent.presets.active_slot
    for slot in settings.intent.presets.slots:
        shown = presentation.slot(slot.slot)
        checked = shown is not None and shown.slot_revision == slot.revision
        slots.append(
            {
                "slot": slot.slot,
                "alias": slot.alias,
                "revision": slot.revision,
                "state": (
                    shown.state
                    if checked
                    else "checking" if slot.configuration is not None else "empty"
                ),
                "active": slot.slot == active,
                "reasons": [reason.to_json() for reason in shown.reasons] if checked else [],
                "needs": (shown.needs.to_json() if checked and shown.needs is not None else None),
                "values": (
                    preset_values(materialize_preset(settings, slot.configuration))
                    if slot.configuration is not None
                    else None
                ),
            }
        )
    return {"active_slot": active, "slots": slots}


def models_section(
    application: UiApplicationBoundary, transfers: Mapping[str, int | None]
) -> ModelsState:
    entries = application.model_asset_entries()
    busy = bool(transfers) or any(
        entry.status in ("downloading", "importing", "deleting") for entry in entries
    )
    return {
        "busy": busy,
        "blocked": message("model_assets.error.task_busy").to_json() if busy else None,
        "entries": [
            {
                "id": entry.model_id,
                "name": entry.name,
                "description": (
                    message(entry.description_key).to_json()
                    if known_message(entry.description_key)
                    else None
                ),
                "purpose": entry.purpose,
                "size_bytes": entry.size_bytes,
                "status": "downloading" if entry.model_id in transfers else entry.status,
                "progress_percent": transfers.get(entry.model_id, entry.progress_percent),
                "failure": optional(model_failure(entry.failure_code)),
                "required_files": list(entry.required_files),
                "can_download": not busy,
                "can_import": not busy and entry.importable,
                "can_delete": not busy and entry.status in ("installed", "invalid"),
                "can_cancel": entry.model_id in transfers
                or entry.status in ("downloading", "importing"),
            }
            for entry in entries
        ],
    }


def model_failure(code: str | None) -> Message | None:
    if code is None:
        return None
    identifier = f"model_assets.error.{code}"
    return message(
        identifier if known_message(identifier) else "model_assets.error.download_failed"
    )


def unproven_credentials(settings: AppSettingsVNext, stored: Collection[str]) -> frozenset[str]:
    verified = provider_settings_snapshot(settings).verified
    return frozenset(
        identifier
        for identifier, provider in VERIFIED_PROVIDERS.items()
        if identifier in stored and not getattr(verified, provider, False)
    )


def credentials_section(
    settings: AppSettingsVNext,
    *,
    readable: bool,
    present: Mapping[str, bool],
    stored: Collection[str],
    extension_labels: Mapping[str, str],
    verifications: Mapping[str, Verification],
) -> CredentialsState:
    verified = provider_settings_snapshot(settings).verified
    entries = []
    for identifier in (*_CREDENTIAL_LABELS, *extension_labels):
        provider = VERIFIED_PROVIDERS.get(identifier)
        known = bool(present.get(identifier))
        state = verifications.get(identifier) if known else None
        if state is None:
            state = Verification(
                "verified"
                if known and provider is not None and getattr(verified, provider, False)
                else "unverified"
            )
        entries.append(
            {
                "id": identifier,
                "provider": provider,
                "label": (
                    message(_CREDENTIAL_LABELS[identifier]).to_json()
                    if identifier in _CREDENTIAL_LABELS
                    else None
                ),
                "name": extension_labels.get(identifier),
                "present": known,
                "verifiable": provider is not None and (not known or identifier in stored),
                "verification": state.state,
                "message": optional(state.message),
                "links": (
                    [
                        {"kind": link.kind.value, "url": link.url}
                        for link in PROVIDER_SETUPS[provider].links
                    ]
                    if provider is not None
                    else []
                ),
            }
        )
    return {"readable": readable, "entries": entries}


def extensions_section(registry: HttpExtensionRegistry) -> ExtensionsState:
    errors = registry.snapshot.errors
    return {
        "directory": str(registry.directory),
        "message": (
            message("settings.http_extension.reload_errors", count=len(errors)).to_json()
            if errors
            else None
        ),
        "problems": [
            {
                "file": error.source_path.name,
                "detail": error.message.removeprefix(f"{error.source_path}: "),
            }
            for error in errors
        ],
    }


def accounts_section(
    application: UiApplicationBoundary,
    projections: Mapping[str, object],
    sign_in: Mapping[str, object] | None,
    *,
    chatgpt: ChatGptAccountSnapshot,
    managed: Mapping[str, object],
    managed_china: bool,
) -> AccountsState:
    card = projections.get("managed_key") or {}
    signing = sign_in["provider"] if sign_in is not None else None
    return {
        "chatgpt": {
            "signed_in": chatgpt.signed_in,
            "email": chatgpt.email,
            "in_progress": chatgpt.in_progress,
            "sign_in_required": application.chatgpt_sign_in_required(snapshot=chatgpt),
        },
        "managed": {
            "provider": managed["provider"],
            "available": managed["available"],
            "selected": managed["selected"],
            "credential_present": bool(managed["credential_present"]),
            "in_progress": managed["in_progress"],
            "trial": managed["trial"],
            "remaining_visible": bool(card.get("visible")),
            "remaining_percent": card.get("remaining_percent"),
            "sign_in_with": "qq" if managed_china else "discord",
        },
        "openrouter": {"in_progress": signing == "openrouter"},
        "sign_in": dict(sign_in) if sign_in is not None else None,
    }


def photo_section(
    settings: AppSettingsVNext,
    status: PhotoStatusSnapshot | None,
    *,
    availability: Mapping[str, object],
    testing: bool,
) -> PhotoState:
    general = general_settings_snapshot(settings)
    return {
        "route": general.photo_route,
        "available": availability.get("availability"),
        "remaining": status.remaining if status is not None else None,
        "allowance": status.allowance if status is not None else None,
        "helium_remaining": status.helium_remaining if status is not None else None,
        "coordinates": status.coordinates if status is not None else None,
        "can_test_coordinates": general.photo_route == "custom"
        and general.photo_coordinates == "auto"
        and inferred_coordinates(general.photo_model) is None
        and not testing,
        "testing": testing,
    }


def captions_section(
    application: UiApplicationBoundary,
    *,
    output: Mapping[str, object],
    draft: OverlayCalibration | None,
) -> CaptionsState:
    state = application.state()
    contract_state = application.overlay_peer_presentation_state()
    failed = contract_state is not None and contract_state.overlay_state == "failed"
    desktop = output["configured_target"] == OVERLAY_TARGET_DESKTOP
    reason = output["failure_reason"] if failed else None
    recovery = None
    if failed and desktop:
        kind = "reopen" if reason in DESKTOP_OVERLAY_REOPEN_FAILURE_REASONS else "retry"
        recovery = {
            "id": kind,
            "message": message(f"settings.overlay.desktop.recovery.message.{kind}").to_json(),
            "label": message(f"settings.overlay.desktop.recovery.action.{kind}").to_json(),
        }
    return {
        "target": output["configured_target"],
        "effective_target": output["effective_target"],
        "lifecycle": output["lifecycle"],
        "running": output["runtime_active"],
        "visible": output["presentation_ready"],
        "failure_code": reason,
        "recovery": recovery,
        "locked": state.desktop_overlay_captions_locked,
        "can_lock": desktop and bool(output["runtime_active"]),
        "calibration": (
            {
                "anchor": draft.anchor,
                "distance": draft.distance,
                "offset_x": draft.offset_x,
                "offset_y": draft.offset_y,
                "text_scale": draft.text_scale,
            }
            if draft is not None
            else None
        ),
    }


def voice_control_section(
    status: Mapping[str, object],
    *,
    phase: str,
    outcome: tuple[str, Mapping[str, object], Mapping[str, object] | None] | None,
    localize: Callable[..., object],
    part: Callable[[object], object],
) -> VoiceControlState:
    ready = (
        not status.get("enabled")
        or not status.get("available")
        or bool(status.get("capture_available"))
    )
    result = voice_result(*outcome[1:], localize) if outcome is not None else None
    return {
        "enabled": bool(status.get("enabled")),
        "available": bool(status.get("available")),
        "ready": bool(status.get("ready")),
        "problem": (None if ready else message("settings.voice.availability.microphone").to_json()),
        "phase": phase,
        "result": (
            {
                "id": outcome[0],
                "lines": [
                    {
                        "text": part(line.text),
                        "kind": line.kind,
                        "reason": part(line.reason) if line.reason is not None else None,
                    }
                    for line in result.lines
                ],
                "note": part(result.note) if result.note is not None else None,
            }
            if result is not None
            else None
        ),
    }


def direct_link_section(
    presentation: PeerSharingPresentation, *, notice_accepted: bool
) -> DirectLinkState:
    group = direct_link_group(presentation)
    return {
        "available": presentation.available,
        "active": presentation.active,
        "mode": presentation.mode,
        "receive_route": presentation.receive_route,
        "outgoing_ready": presentation.outgoing_ready,
        "notice_accepted": notice_accepted,
        "people": [
            {
                "number": person.number,
                "name": person.name,
                "link": person.link,
                "palette_index": person.palette_index,
                "note": optional(person.note),
            }
            for person in group.people
        ],
        "can_invite": group.can_invite,
        "can_leave": group.can_leave,
        "message": optional(group.say),
        "passing": group.say is not None and group.say.id in PASSING_MESSAGES,
        "blocked": optional(group.blocked),
    }


def osc_section(output: Mapping[str, object]) -> OscState:
    return {
        "mode": output["configured_mode"],
        "availability": output["local_availability"],
        "effective_mode": output["effective_mode"],
        "send_port": output["effective_send_port"],
        "receive_port": output["effective_receive_port"],
        "discovered": output["discovered_remote_present"],
    }


def consent_section(
    application: UiApplicationBoundary, settings: AppSettingsVNext, *, direct_link: bool
) -> ConsentState:
    return {
        "peer_translation": application.state().peer_translation_eula_accepted,
        "direct_link": direct_link,
        "voice_guide_seen": settings.intent.voice_input.guide_seen,
        "telemetry": general_settings_snapshot(settings).telemetry_enabled,
    }


__all__ = [
    "VERIFIED_PROVIDERS",
    "Verification",
    "accounts_section",
    "captions_section",
    "consent_section",
    "credentials_section",
    "dashboard_section",
    "direct_link_section",
    "extensions_section",
    "model_failure",
    "models_section",
    "notices_section",
    "osc_section",
    "photo_section",
    "preset_values",
    "presets_section",
    "unproven_credentials",
    "voice_control_section",
]
