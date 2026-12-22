from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from puripuly_heart.app.ports.client_messages import Message
from puripuly_heart.app.ports.peer_capture_target import (
    LoopbackDeviceInventoryPort,
    PeerCaptureTargetRuntimeEffectsPort,
    ProcessCaptureInventoryPort,
)
from puripuly_heart.app.ports.settings_view import GeneralSettingsSnapshot
from puripuly_heart.app.ports.ui_models import OptionItem
from puripuly_heart.app.services.canonical_settings_persistence import SettingsOwner
from puripuly_heart.app.services.settings.settings_application import (
    general_settings_snapshot,
)
from puripuly_heart.config.capture_target_resolution import (
    resolve_desktop_audio_capture_target,
)
from puripuly_heart.config.resolved import ResolvedDesktopAudioCaptureTarget
from puripuly_heart.config.settings_vnext.schema import (
    CaptureTargetIntent,
    ProcessCaptureTargetIntent,
)
from puripuly_heart.core.messages import TransactionResult

from .peer_capture_target import PeerCaptureTargetResolutionService

Localizer = Callable[[str], str]
SettingsPresentationSink = Callable[[GeneralSettingsSnapshot], None]
WarningReset = Callable[[], None]


class PeerCaptureTargetUnavailable(ValueError):
    pass


@dataclass(slots=True)
class PeerCaptureTargetApplicationOwner:
    settings: SettingsOwner
    localize: Localizer
    processes: ProcessCaptureInventoryPort
    devices: LoopbackDeviceInventoryPort
    runtime_effects: PeerCaptureTargetRuntimeEffectsPort
    settings_presentation_sink: SettingsPresentationSink
    warning_reset: WarningReset
    stop_audio_test: Callable[[], Awaitable[None]]
    transaction_result_sink: Callable[[TransactionResult], None] | None = None
    _target_resolution: PeerCaptureTargetResolutionService = field(
        init=False,
        default_factory=PeerCaptureTargetResolutionService,
        repr=False,
    )

    def summary(self) -> str:
        target = self._resolve_target()
        if target is None:
            return self.localize("settings.default_option")
        if target.kind == "named_output_device":
            return target.device_name or self.localize("settings.default_option")
        if target.kind == "process":
            return self._process_option_label(
                self._process_target_from_resolved(target),
                "",
            )
        return self.localize("settings.default_option")

    def options(self) -> list[OptionItem]:
        return [*self.process_options(), *self.device_options()]

    def process_options(self) -> list[OptionItem]:
        section = self.localize("settings.desktop_audio.section.process")
        options: list[OptionItem] = []
        seen_values: set[str] = set()
        for candidate in self.processes.candidates():
            value = self.encode_process_option(candidate.target)
            seen_values.add(value)
            options.append(
                OptionItem(
                    value=value,
                    label=self._process_option_label(candidate.target, candidate.name),
                    disabled=not candidate.enabled,
                    section=section,
                    message=self._process_message(candidate.target),
                    count=self._process_count(candidate.name),
                )
            )
        current_value = self.current_value()
        if current_value.startswith("process:") and current_value not in seen_values:
            process = self.decode_option(current_value).process
            if process is not None:
                options.insert(
                    0,
                    OptionItem(
                        value=current_value,
                        label=self._process_option_label(process, ""),
                        section=section,
                        message=self._process_message(process),
                    ),
                )
        options.sort(key=lambda option: option.disabled)
        return options

    def device_options(self) -> list[OptionItem]:
        section = self.localize("settings.desktop_audio.section.device")
        return [
            OptionItem(
                value="device:",
                label=self.localize("settings.default_option"),
                section=section,
                message=Message("settings.default_option"),
            ),
            *[
                OptionItem(
                    value=f"device:{device}",
                    label=device,
                    section=section,
                )
                for device in self.devices.names()
            ],
        ]

    def current_value(self) -> str:
        target = self._resolve_target()
        if target is None:
            return "device:"
        if target.kind == "process":
            return self.encode_process_option(self._process_target_from_resolved(target))
        if target.kind == "named_output_device":
            return f"device:{target.device_name or ''}"
        return "device:"

    def _resolve_target(self) -> ResolvedDesktopAudioCaptureTarget | None:
        canonical = self.settings.canonical
        if canonical is None:
            return None
        return resolve_desktop_audio_capture_target(canonical.intent.desktop_audio.capture_target)

    async def apply(self, value: str) -> None:
        if self.settings.canonical is None:
            return
        options = await asyncio.to_thread(self.options)
        current = self.settings.canonical
        if not any(option.value == value and not option.disabled for option in options):
            raise PeerCaptureTargetUnavailable("capture target is not available")
        if value != self.current_value():
            await self.stop_audio_test()
        apply_capture_target = getattr(self.settings, "apply_capture_target", None)
        try:
            if apply_capture_target is not None:
                next_settings = apply_capture_target(self.decode_option(value))
            else:
                next_settings = self.settings.update_capture_target(
                    current,
                    self.decode_option(value),
                )
        except Exception:
            self._publish_result("settings_commit_failed")
            raise
        self._publish_result("settings_commit_success_runtime_degraded")
        self.settings.canonical = next_settings
        self.settings.authoritative = True
        self.settings.remember_projection(next_settings)
        self.warning_reset()
        if await self.runtime_effects.apply_capture_target(next_settings):
            self._publish_result("settings_commit_success_runtime_applied")
        general = general_settings_snapshot(next_settings)
        with contextlib.suppress(Exception):
            self.settings_presentation_sink(general)

    def _publish_result(self, status: str) -> None:
        if self.transaction_result_sink is not None:
            self.transaction_result_sink(TransactionResult(status, None, None))

    @staticmethod
    def encode_process_option(target: ProcessCaptureTargetIntent) -> str:
        if target.kind == "discord":
            return f"process:discord:{target.discord_channel}"
        if target.kind == "vrchat":
            return f"process:vrchat:{target.executable_identity}"
        return f"process:generic:{target.executable_identity}"

    @staticmethod
    def decode_option(value: str) -> CaptureTargetIntent:
        if value.startswith("process:"):
            payload = value[len("process:") :]
            kind, _, rest = payload.partition(":")
            if kind == "discord":
                return CaptureTargetIntent.process_target(ProcessCaptureTargetIntent.discord(rest))
            if kind == "vrchat":
                return CaptureTargetIntent.process_target(ProcessCaptureTargetIntent.vrchat(rest))
            return CaptureTargetIntent.process_target(
                ProcessCaptureTargetIntent.generic_executable(rest)
            )
        device_name = value[len("device:") :] if value.startswith("device:") else value
        if device_name:
            return CaptureTargetIntent.named_output_device(device_name)
        return CaptureTargetIntent.default_output_device()

    @staticmethod
    def _process_target_from_resolved(
        target: ResolvedDesktopAudioCaptureTarget,
    ) -> ProcessCaptureTargetIntent:
        if target.process_kind == "discord":
            return ProcessCaptureTargetIntent.discord(target.discord_channel or "")
        if target.process_kind == "vrchat":
            return ProcessCaptureTargetIntent.vrchat(target.executable_identity or "")
        return ProcessCaptureTargetIntent.generic_executable(target.executable_identity or "")

    @staticmethod
    def _process_message(target: ProcessCaptureTargetIntent) -> Message | None:
        if target.kind == "vrchat":
            return Message("settings.desktop_audio.process.vrchat")
        if target.kind == "discord":
            channel = target.discord_channel
            return Message(
                "settings.desktop_audio.process.discord_"
                + (channel if channel in {"ptb", "canary"} else "stable")
            )
        return None

    @staticmethod
    def _process_count(name: str) -> int | None:
        _base, separator, count = name.rpartition(" (")
        count = count.removesuffix(")") if separator and count.endswith(")") else ""
        return int(count) if count.isdigit() else None

    def _process_option_label(
        self,
        target: ProcessCaptureTargetIntent,
        fallback_name: str,
    ) -> str:
        known = self._process_message(target)
        if known is not None:
            base = self.localize(known.id)
        elif fallback_name:
            return fallback_name
        else:
            path = target.executable_identity or ""
            basename = path.rsplit("\\", 1)[-1]
            if basename.lower().endswith(".exe"):
                basename = basename[:-4]
            base = basename or self.localize("settings.default_option")
        count = self._process_count(fallback_name) if known is not None else None
        return base if count is None else f"{base} ({count})"


__all__ = ["PeerCaptureTargetApplicationOwner", "PeerCaptureTargetUnavailable"]
