from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID

from puripuly_heart.core.clock import Clock, SystemClock
from puripuly_heart.core.orchestrator.channel_runtime import ChannelRuntime, ContextEntry
from puripuly_heart.core.orchestrator.configuration import (
    TranslationRuntimeConfig,
    TranslationRuntimeConfigSnapshotPort,
    TranslationRuntimeConfigurationOwner,
)

ContextMode = Literal["integrated"]

_CONTEXT_JSON_ENCODER = json.JSONEncoder(ensure_ascii=False)
_CONTEXT_ESCAPES = {
    code: f"\\u{code:04x}" for code in (*map(ord, "<>&\u2028\u2029"), *range(0x7F, 0xA0))
}


def _default_config_snapshot_port() -> TranslationRuntimeConfigSnapshotPort:
    return TranslationRuntimeConfigurationOwner().snapshot


@dataclass(slots=True)
class ContextResolver:
    clock: Clock = SystemClock()
    config_snapshot: TranslationRuntimeConfigSnapshotPort = field(
        default_factory=_default_config_snapshot_port,
        repr=False,
    )

    def _configuration(
        self,
        configuration: TranslationRuntimeConfig | None = None,
    ) -> TranslationRuntimeConfig:
        if configuration is not None:
            return configuration
        return self.config_snapshot().value

    def get_entries(
        self,
        *,
        runtime: ChannelRuntime,
        source_language: str,
        configuration: TranslationRuntimeConfig | None = None,
    ) -> list[ContextEntry]:
        configuration = self._configuration(configuration)
        return runtime.get_valid_context(
            now=self.clock.now(),
            source_language=source_language,
            time_window_s=configuration.context_time_window_s,
            max_entries=configuration.context_max_entries,
        )

    def snapshot_integrated(
        self,
        *,
        runtime: ChannelRuntime,
        other_runtime: ChannelRuntime,
        source_language: str,
        other_source_language: str,
        configuration: TranslationRuntimeConfig,
        exclude_utterance_ids: frozenset[UUID] = frozenset(),
    ) -> tuple[ContextEntry, ...]:
        now = self.clock.now()
        time_window_s = configuration.integrated_context_time_window_s
        max_entries = configuration.integrated_context_max_entries
        combined = runtime.get_valid_context(
            now=now,
            source_language=source_language,
            time_window_s=time_window_s,
            max_entries=0,
            exclude_utterance_ids=exclude_utterance_ids,
        )
        combined.extend(
            other_runtime.get_valid_context(
                now=now,
                source_language=other_source_language,
                time_window_s=time_window_s,
                max_entries=0,
            )
        )
        combined.sort(key=lambda entry: entry.timestamp)
        start = max(0, len(combined) - max_entries) if max_entries > 0 else 0
        return tuple(combined[start:] if start else combined)

    @staticmethod
    def render(
        entries: tuple[ContextEntry, ...], target_language: str, *, shared_speakers: bool = False
    ) -> str:
        return "\n".join(
            _format_context_line(entry, target_language, shared_speakers) for entry in entries
        )


def _escape_context_text(text: str) -> str:
    return _CONTEXT_JSON_ENCODER.encode(text).translate(_CONTEXT_ESCAPES)


def _format_context_line(entry: ContextEntry, target_language: str, shared_speakers: bool) -> str:
    label: str = entry.channel
    if shared_speakers and label == "peer":
        prefix, space, ordinal = entry.origin.partition(" ")
        if prefix == "peer" and space and ordinal.isdecimal():
            label = entry.origin
    source = f"- [{label}] {_escape_context_text(entry.text)}"
    target = entry.translation_for(target_language)
    return source if target is None else f"{source} => {_escape_context_text(target)}"
