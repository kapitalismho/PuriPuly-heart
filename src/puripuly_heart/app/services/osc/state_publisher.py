from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from puripuly_heart.app.ports.osc_control import (
    ASR_ID_BY_PROVIDER,
    LANGUAGE_ID_BY_CODE,
    OSC_PARAMETER_ADDRESS_PREFIX,
    SECONDARY_LANGUAGE_ID_BY_CODE,
    OscControlCodecError,
    OscSenderPort,
    translation_model_id_for_selection,
    validate_control_value,
)
from puripuly_heart.config.runtime_resolution import effective_secondary_source_language
from puripuly_heart.config.settings_vnext.preset_projection import preset_matches
from puripuly_heart.config.voice_routing import self_secondary_source_language_codes


@dataclass(frozen=True, slots=True)
class OscCanonicalState:
    self_capture: bool = False
    peer_capture: bool = False
    translation: bool = False
    captions: bool = False
    peer_source_auto: bool = False
    mute_sync: bool = False
    chatbox_source: bool = False
    self_source_language: str = "ko"
    self_secondary_source_language: str = ""
    self_target_language: str = "en"
    self_secondary_target_language: str = ""
    peer_source_language: str = "en"
    peer_target_language: str = "ko"
    self_asr: str = "local_cpu_auto"
    peer_asr: str = "local_cpu_auto"
    translation_model: str = "gemma4_26b_31b"
    translation_connection: str = "managed"
    active_preset: int = 0


@dataclass(frozen=True, slots=True)
class OscPublishedValue:
    parameter: str
    value: bool | int

    @property
    def address(self) -> str:
        return f"{OSC_PARAMETER_ADDRESS_PREFIX}{self.parameter}"


class OscStatePublicationError(RuntimeError):
    """A failed local send with the successful prefix retained in the cache."""

    def __init__(
        self,
        *,
        requested: int,
        completed: int,
        parameter: str,
        completed_parameters: tuple[str, ...],
        pending_parameters: tuple[str, ...],
    ) -> None:
        super().__init__("OSC state local send failed")
        self.requested = requested
        self.completed = completed
        self.parameter = parameter
        self.completed_parameters = completed_parameters
        self.pending_parameters = pending_parameters


class OscStatePublisher:
    def __init__(
        self,
        sender: OscSenderPort,
        *,
        state_provider: Callable[[], OscCanonicalState] | None = None,
        sent_value_sink: Callable[[OscPublishedValue], None] | None = None,
    ) -> None:
        self._sender = sender
        self._state_provider = state_provider
        self._sent_value_sink = sent_value_sink
        self._last_published: dict[str, bool | int] = {}
        self._started = False

    @property
    def last_published(self) -> Mapping[str, bool | int]:
        return dict(self._last_published)

    def is_echo(self, parameter: str, value: bool | int) -> bool:
        published = self._last_published.get(parameter)
        return published is not None and self.values_equal(parameter, value, published)

    @classmethod
    def value_for_state(
        cls,
        state: OscCanonicalState,
        parameter: str,
    ) -> bool | int:
        return cls.values_for_state(state)[parameter]

    @staticmethod
    def values_equal(
        parameter: str,
        first: object,
        second: object,
    ) -> bool:
        try:
            return validate_control_value(parameter, first) == validate_control_value(
                parameter,
                second,
            )
        except OscControlCodecError:
            return False

    def start(self, state: OscCanonicalState | None = None) -> tuple[OscPublishedValue, ...]:
        self._started = True
        return self.publish_full(state or self._require_state())

    def publish_full(self, state: OscCanonicalState) -> tuple[OscPublishedValue, ...]:
        values = self.values_for_state(state)
        published = tuple(OscPublishedValue(name, value) for name, value in values.items())
        self._send_batch(published)
        return published

    def publish_delta(self, state: OscCanonicalState) -> tuple[OscPublishedValue, ...]:
        values = self.values_for_state(state)
        changed = tuple(
            OscPublishedValue(name, value)
            for name, value in values.items()
            if self._last_published.get(name) != value
        )
        self._send_batch(changed)
        return changed

    def publish_state(
        self,
        state: OscCanonicalState,
        *,
        full: bool = False,
    ) -> tuple[OscPublishedValue, ...]:
        return self.publish_full(state) if full or not self._started else self.publish_delta(state)

    def publish_values(
        self, values: tuple[OscPublishedValue, ...]
    ) -> tuple[OscPublishedValue, ...]:
        self._send_batch(values)
        return values

    def on_avatar_change(self, state: OscCanonicalState) -> tuple[OscPublishedValue, ...]:
        return self.publish_full(state)

    def on_discovery(self, state: OscCanonicalState) -> tuple[OscPublishedValue, ...]:
        return self.publish_full(state)

    def close(self) -> None:
        self._started = False

    def _send(self, item: OscPublishedValue) -> None:
        self._sender.send_message(item.address, item.value)
        self._last_published[item.parameter] = item.value
        if self._sent_value_sink is not None:
            self._sent_value_sink(item)

    def _send_batch(self, items: tuple[OscPublishedValue, ...]) -> None:
        for completed, item in enumerate(items):
            try:
                self._send(item)
            except Exception as exc:
                raise OscStatePublicationError(
                    requested=len(items),
                    completed=completed,
                    parameter=item.parameter,
                    completed_parameters=tuple(value.parameter for value in items[:completed]),
                    pending_parameters=tuple(value.parameter for value in items[completed:]),
                ) from exc

    def _require_state(self) -> OscCanonicalState:
        if self._state_provider is None:
            raise RuntimeError("OSC state publisher requires a state")
        return self._state_provider()

    @staticmethod
    def values_for_state(state: OscCanonicalState) -> dict[str, bool | int]:
        return {
            "PuriPuly_Talk": bool(state.self_capture),
            "PuriPuly_Listen": bool(state.peer_capture),
            "PuriPuly_Trans": bool(state.translation),
            "PuriPuly_Captions": bool(state.captions),
            "PuriPuly_PeerAuto": bool(state.peer_source_auto),
            "PuriPuly_MuteSync": bool(state.mute_sync),
            "PuriPuly_ChatboxSource": bool(state.chatbox_source),
            "PuriPuly_SelfSrcLang": LANGUAGE_ID_BY_CODE[state.self_source_language],
            "PuriPuly_SelfDstLang": LANGUAGE_ID_BY_CODE[state.self_target_language],
            "PuriPuly_SelfDstLang2": SECONDARY_LANGUAGE_ID_BY_CODE[
                state.self_secondary_target_language
            ],
            "PuriPuly_PeerSrcLang": LANGUAGE_ID_BY_CODE[state.peer_source_language],
            "PuriPuly_PeerDstLang": LANGUAGE_ID_BY_CODE[state.peer_target_language],
            "PuriPuly_SelfASR": ASR_ID_BY_PROVIDER[state.self_asr],
            "PuriPuly_PeerASR": ASR_ID_BY_PROVIDER[state.peer_asr],
            "PuriPuly_Translator": translation_model_id_for_selection(
                state.translation_model,
                state.translation_connection,
            ),
            "PuriPuly_SelfSrcLang2": SECONDARY_LANGUAGE_ID_BY_CODE[
                state.self_secondary_source_language
            ],
            "PuriPuly_Preset": int(state.active_preset),
        }


def active_preset_slot(settings: Any) -> int:
    presets = settings.intent.presets
    slot_number = presets.active_slot
    if slot_number is None:
        return 0
    slot = next((entry for entry in presets.slots if entry.slot == slot_number), None)
    if slot is None or not isinstance(slot.configuration, Mapping):
        return 0
    return slot_number if preset_matches(settings, slot.configuration) else 0


def state_from_settings(
    settings: Any,
    *,
    self_capture: bool = False,
    peer_capture: bool = False,
    translation: bool = False,
    captions: bool = False,
) -> OscCanonicalState:
    intent = settings.intent
    languages = intent.languages
    translation_intent = intent.translation
    return OscCanonicalState(
        self_capture=self_capture,
        peer_capture=peer_capture,
        translation=translation,
        captions=captions,
        peer_source_auto=languages.peer_source_mode == "auto",
        mute_sync=bool(intent.osc.vrc_mic_intercept),
        chatbox_source=bool(intent.osc.chatbox_include_source),
        self_source_language=languages.source_language,
        self_secondary_source_language=effective_secondary_source_language(
            languages.source_language,
            languages.secondary_source_language,
            self_secondary_source_language_codes(settings),
        ),
        self_target_language=languages.target_language,
        self_secondary_target_language=languages.secondary_target_language,
        peer_source_language=languages.effective_peer_source,
        peer_target_language=languages.effective_peer_target,
        self_asr=_osc_asr_provider(intent.stt.provider, intent.stt.custom.mode),
        peer_asr=_osc_asr_provider(intent.peer_stt.provider, intent.stt.custom.mode),
        translation_model=translation_intent.model,
        translation_connection=translation_intent.connection,
        active_preset=active_preset_slot(settings),
    )


def _osc_asr_provider(provider: object, custom_mode: object) -> str:
    value = str(getattr(provider, "value", provider))
    if value != "custom":
        return value
    if str(custom_mode) == "realtime":
        return "custom_realtime"
    return "custom_offline"


__all__ = [
    "OscCanonicalState",
    "OscPublishedValue",
    "OscStatePublisher",
    "active_preset_slot",
    "state_from_settings",
]
