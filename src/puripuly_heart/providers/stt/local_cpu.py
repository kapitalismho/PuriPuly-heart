from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from puripuly_heart.core.asr_worker import ASRWorkerProcessFactoryPort
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_NANO_MODEL_ID,
    FUN_ASR_NANO_MODEL_ID,
    GIGAAM_MODEL_ID,
    KANARIA_JAPANESE_MODEL_ID,
    LocalSTTAssetManifest,
    default_local_stt_model_root,
    load_local_stt_asset_manifest,
)
from puripuly_heart.core.local_asr.local_stt_catalog import (
    LOCAL_CPU_DIRECT_PROVIDER_BY_MODEL,
    LocalCPUAutoUnavailableError,
    LocalSTTUnsupportedLanguageError,
    canonical_local_stt_language_code,
    inspect_required_cpu_model_installs,
    local_cpu_model_supports_language,
    resolve_cpu_auto_model,
)
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.runtime.local_asr_transition import LocalASRSessionOptions
from puripuly_heart.core.stt.backend import (
    LEGACY_STT_SESSION_PROJECTION,
    STTBackend,
    STTBackendSession,
    STTSessionProjection,
)
from puripuly_heart.providers.stt.local_session import (
    LOCAL_ASR_PENDING_TTL_S,
    LocalOfflineSTTBackend,
)

LocalCPUBackendFactory = Callable[..., STTBackend]


def local_cpu_backend_type(model_id: str) -> type[STTBackend]:
    if model_id in {
        COHERE_NANO_MODEL_ID,
        GIGAAM_MODEL_ID,
        FUN_ASR_NANO_MODEL_ID,
    }:
        from puripuly_heart.providers.stt.local_cpp import LocalCppSTTBackend

        return LocalCppSTTBackend
    if model_id == KANARIA_JAPANESE_MODEL_ID:
        from puripuly_heart.providers.stt.local_kanaria import LocalKanariaJapaneseSTTBackend

        return LocalKanariaJapaneseSTTBackend
    raise ValueError(f"Unsupported local CPU model: {model_id}")


def create_local_cpu_backend(
    model_id: str,
    *,
    model_root: Path | None = None,
    source_language: str,
    sample_rate_hz: int,
    stream_label: str | None,
    process_factory: ASRWorkerProcessFactoryPort | None = None,
    pending_ttl_s: float = LOCAL_ASR_PENDING_TTL_S,
    decode_clock: Callable[[], float] = time.perf_counter,
    queue_clock: Callable[[], float] = time.monotonic,
    attempt_log_sink: Callable[[str, int], None] | None = None,
    hotwords: tuple[str, ...] = (),
) -> STTBackend:
    backend_type = local_cpu_backend_type(model_id)
    if not local_cpu_model_supports_language(model_id, source_language):
        raise LocalSTTUnsupportedLanguageError(
            f"{model_id} does not support source language: {source_language}"
        )
    manifest = load_local_stt_asset_manifest(model_id)
    resolved_root = model_root or default_local_stt_model_root()
    common = {
        "model_dir": resolved_root / manifest.install_dirname,
        "sample_rate_hz": sample_rate_hz,
        "stream_label": stream_label,
        "pending_ttl_s": pending_ttl_s,
        "decode_clock": decode_clock,
        "queue_clock": queue_clock,
        "attempt_log_sink": attempt_log_sink,
    }
    if model_id != KANARIA_JAPANESE_MODEL_ID:
        return backend_type(
            **common,
            model_id=model_id,
            provider_id=LOCAL_CPU_DIRECT_PROVIDER_BY_MODEL[model_id],
            language_hint=(
                None
                if model_id == GIGAAM_MODEL_ID
                else canonical_local_stt_language_code(source_language)
            ),
            process_factory=process_factory,
        )
    return backend_type(**common, hotwords=hotwords)


@dataclass(slots=True)
class LocalCPUAutoSTTBackend(STTBackend):
    source_language: str
    sample_rate_hz: int = 16000
    stream_label: str | None = None
    model_root: Path | None = None
    process_factory: ASRWorkerProcessFactoryPort | None = field(default=None, repr=False)
    pending_ttl_s: float = LOCAL_ASR_PENDING_TTL_S
    decode_clock: Callable[[], float] = field(default_factory=lambda: time.perf_counter)
    queue_clock: Callable[[], float] = field(default_factory=lambda: time.monotonic)
    attempt_log_sink: Callable[[str, int], None] | None = field(default=None, repr=False)
    hotwords: tuple[str, ...] = ()
    manifests: Mapping[str, LocalSTTAssetManifest] | None = None
    backend_factory: LocalCPUBackendFactory = create_local_cpu_backend
    _delegate: STTBackend | None = field(init=False, default=None, repr=False)
    _load_lock: asyncio.Lock = field(init=False, repr=False)
    _closed: bool = field(init=False, default=False, repr=False)
    _close_started: bool = field(init=False, default=False, repr=False)
    _close_complete: asyncio.Event = field(init=False, repr=False)
    _resolved_model_id: str | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.sample_rate_hz != 16000:
            raise ValueError("sample_rate_hz must be 16000")
        if self.pending_ttl_s <= 0:
            raise ValueError("pending_ttl_s must be > 0")
        self._load_lock = asyncio.Lock()
        self._close_complete = asyncio.Event()

    @property
    def resolved_model_id(self) -> str | None:
        return self._resolved_model_id

    @property
    def is_loaded(self) -> bool:
        return bool(self._delegate is not None and getattr(self._delegate, "is_loaded", False))

    async def open_session(
        self,
        *,
        projection: STTSessionProjection = LEGACY_STT_SESSION_PROJECTION,
    ) -> STTBackendSession:
        if self._closed:
            raise RuntimeError("CPU Auto backend is closed")
        async with self._load_lock:
            delegate = await self._ensure_delegate_locked()
            session = await delegate.open_session(projection=projection)
            if self._closed:
                await session.close()
                raise RuntimeError("CPU Auto backend is closed")
            return session

    async def open_isolated_session(self, *, projection: STTSessionProjection) -> STTBackendSession:
        async with self._load_lock:
            delegate = await self._ensure_delegate_locked()
            if not isinstance(delegate, LocalOfflineSTTBackend):
                raise TypeError("isolated CPU recognition requires the configured offline backend")
            return await delegate.open_isolated_session(projection=projection)

    async def reconfigure_session_options(self, options: LocalASRSessionOptions) -> None:
        async with self._load_lock:
            self.source_language = options.source_language
            delegate = self._delegate
            if delegate is None:
                return
            reconfigure = getattr(delegate, "reconfigure_session_options", None)
            if callable(reconfigure):
                result = reconfigure(options)
                if inspect.isawaitable(result):
                    await result

    async def close(self) -> None:
        if self._close_started:
            await asyncio.shield(self._close_complete.wait())
            return
        self._close_started = True
        self._closed = True
        cleanup_cancelled = False
        try:
            while True:
                try:
                    async with self._load_lock:
                        delegate = self._delegate
                        if delegate is not None:
                            await delegate.close()
                        self._delegate = None
                        self._resolved_model_id = None
                    break
                except asyncio.CancelledError:
                    current_task = asyncio.current_task()
                    if current_task is None or not current_task.cancelling():
                        raise
                    cleanup_cancelled = True
        finally:
            self._close_complete.set()
        if cleanup_cancelled:
            raise asyncio.CancelledError

    async def _ensure_delegate_locked(self) -> STTBackend:
        if self._closed:
            raise RuntimeError("CPU Auto backend is closed")
        if self._delegate is not None:
            return self._delegate
        model_id = resolve_cpu_auto_model(self.source_language)
        snapshot = await run_owned_thread_call(
            partial(
                inspect_required_cpu_model_installs,
                self.model_root,
                manifests=self.manifests,
                verify_checksums=False,
            )
        )
        if self._closed:
            raise RuntimeError("CPU Auto backend is closed")
        if not snapshot.cpu_auto_available:
            raise LocalCPUAutoUnavailableError(snapshot)
        await run_owned_thread_call(partial(local_cpu_backend_type, model_id))
        if self._closed:
            raise RuntimeError("CPU Auto backend is closed")
        delegate = self.backend_factory(
            model_id,
            model_root=self.model_root,
            source_language=self.source_language,
            sample_rate_hz=self.sample_rate_hz,
            stream_label=self.stream_label,
            process_factory=self.process_factory,
            pending_ttl_s=self.pending_ttl_s,
            decode_clock=self.decode_clock,
            queue_clock=self.queue_clock,
            attempt_log_sink=self.attempt_log_sink,
            hotwords=self.hotwords,
        )
        self._resolved_model_id = model_id
        self._delegate = delegate
        return delegate
