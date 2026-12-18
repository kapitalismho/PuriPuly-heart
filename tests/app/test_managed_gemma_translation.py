from __future__ import annotations

import asyncio
import hashlib
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from puripuly_heart.app.ports.managed_gemma_translation import (
    ManagedGemmaTranslationSelection,
)
from puripuly_heart.app.services.managed_gemma_translation import (
    ManagedGemmaTranslationOwner,
)
from puripuly_heart.app.wiring.wiring_managed_gemma import (
    managed_gemma_selection,
    managed_gemma_selection_for_demand,
)
from puripuly_heart.app.wiring.wiring_provider_runtime import (
    project_translation_runtime_settings_from_vnext,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import (
    GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
    TranslationConnection,
    TranslationModel,
)
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.diagnostics import serialize_diagnostics
from puripuly_heart.core.lifecycle import LifecycleDiagnosticsUnavailableError
from puripuly_heart.core.local_asr.local_stt_download_port import (
    HuggingFaceDownloadProgress,
    LocalSTTDownloadPortError,
)
from puripuly_heart.core.local_translation import assets, provisioning
from puripuly_heart.core.local_translation.provisioning import (
    GemmaProvisioningCancelled,
    GemmaProvisioningUpdate,
)
from puripuly_heart.core.local_translation.runtime import (
    ManagedGemmaReadiness,
    ManagedGemmaRuntimeError,
    ManagedGemmaRuntimeMissingError,
    ManagedGemmaRuntimeVersionError,
)
from puripuly_heart.core.orchestrator.channel_runtime import ChannelRuntime
from puripuly_heart.core.orchestrator.configuration import (
    TranslationRuntimeConfig,
    TranslationRuntimeConfigurationOwner,
)
from puripuly_heart.core.orchestrator.context import ContextResolver
from puripuly_heart.core.orchestrator.translation_diagnostics import (
    TranslationLatencyDiagnosticsOwner,
)
from puripuly_heart.core.orchestrator.translation_request import TranslationRequestOwner
from puripuly_heart.core.runtime.provider_handle import ProviderRuntimeHandle


def _managed_settings() -> AppSettingsVNext:
    settings = AppSettingsVNext()
    return replace(
        settings,
        intent=replace(
            settings.intent,
            translation=replace(
                settings.intent.translation,
                model=TranslationModel.MANAGED_GEMMA.value,
                connection=TranslationConnection.CPU.value,
            ),
        ),
    )


def _selection(backend: str = "cpu") -> ManagedGemmaTranslationSelection:
    return ManagedGemmaTranslationSelection(
        backend=backend,
        source_language="ko",
        target_language="en",
        system_prompt="translate {source_language} to {target_language}",
        locale="en",
    )


class _RecordingPresentation:
    @staticmethod
    def chatbox_is_eligible(channel: str) -> bool:
        return channel == "self"

    async def publish_ui(self, _message: object) -> None:
        return None


def _prepared_peer_final_prompt(
    settings: AppSettingsVNext,
    *,
    detected_language: str | None,
) -> tuple[str, str, str]:
    runtime_settings = project_translation_runtime_settings_from_vnext(settings)
    config = TranslationRuntimeConfig(
        source_language=runtime_settings.source_language,
        target_language=runtime_settings.target_language,
        self_target_languages=runtime_settings.self_target_languages,
        peer_source_language=runtime_settings.peer_source_language,
        peer_target_language=runtime_settings.peer_target_language,
        peer_source_mode=runtime_settings.peer_source_mode,
        system_prompt=runtime_settings.system_prompt,
        translation_enabled=True,
        peer_translation_enabled=True,
    )
    configuration = TranslationRuntimeConfigurationOwner(config)
    clock = FakeClock(100.0)
    owner = TranslationRequestOwner(
        config_snapshot=configuration.snapshot,
        self_runtime=ChannelRuntime(channel="self"),
        peer_runtime=ChannelRuntime(channel="peer"),
        context_resolver=ContextResolver(clock=clock, config_snapshot=configuration.snapshot),
        provider_runtime=ProviderRuntimeHandle(name="llm", provider=None),
        diagnostics=TranslationLatencyDiagnosticsOwner(
            clock=clock,
            config_snapshot=configuration.snapshot,
        ),
        presentation=_RecordingPresentation(),
        clock=clock,
    )
    prepared = owner.prepare(
        "hello",
        channel="peer",
        detected_language=detected_language,
        peer_request_kind="final",
    )
    return prepared.source_language, prepared.target_language, prepared.system_prompt


def _readiness(backend: str) -> ManagedGemmaReadiness:
    effective = "vulkan" if backend == "gpu" else "cpu"
    return ManagedGemmaReadiness(
        requested_backend=backend,
        effective_backend=effective,
        source_language="ko",
        target_language="en",
        prefix_identity=f"prefix-{backend}",
    )


class RecordingRuntime:
    def __init__(self, prepare: Callable[..., Any]) -> None:
        self._prepare = prepare
        self.calls: list[dict[str, object]] = []
        self.release_count = 0
        self.close_count = 0

    async def prepare(self, **kwargs: object) -> ManagedGemmaReadiness:
        self.calls.append(kwargs)
        result = self._prepare(**kwargs)
        if asyncio.iscoroutine(result):
            return await result
        return result

    async def release(self) -> None:
        self.release_count += 1

    async def close(self) -> None:
        self.close_count += 1


@pytest.mark.asyncio
async def test_prepare_reports_progress_and_gates_activation_on_runtime_readiness() -> None:
    ready = asyncio.Event()
    progress_emitted = asyncio.Event()
    statuses = []

    async def prepare(**kwargs: object) -> ManagedGemmaReadiness:
        callback = kwargs["provision_kwargs"]["on_status"]
        callback(GemmaProvisioningUpdate("downloading", 25, 100, 25))
        progress_emitted.set()
        await ready.wait()
        callback(GemmaProvisioningUpdate("ready", 100, 100, 100))
        return _readiness("gpu")

    runtime = RecordingRuntime(prepare)
    owner = ManagedGemmaTranslationOwner(runtime=runtime, status_sink=statuses.append)

    task = asyncio.create_task(owner.prepare(_selection("gpu")))
    await progress_emitted.wait()

    assert task.done() is False
    assert [snapshot.state for snapshot in statuses] == ["checking", "downloading"]
    assert statuses[-1].progress_percent == 25

    ready.set()
    activation = await task

    assert activation.backend == "gpu"
    assert activation.readiness.effective_backend == "vulkan"
    assert [snapshot.state for snapshot in statuses] == [
        "checking",
        "downloading",
        "preparing",
        "ready",
    ]


@pytest.mark.asyncio
async def test_cancel_interrupts_prepare_and_exposes_retryable_cancelled_state() -> None:
    started = asyncio.Event()

    async def prepare(**_kwargs: object) -> ManagedGemmaReadiness:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    runtime = RecordingRuntime(prepare)
    owner = ManagedGemmaTranslationOwner(runtime=runtime)
    task = asyncio.create_task(owner.prepare(_selection()))
    await started.wait()

    assert owner.cancel() is True
    with pytest.raises(GemmaProvisioningCancelled):
        await task

    assert owner.snapshot.state == "cancelled"
    assert owner.cancel() is False


@pytest.mark.asyncio
async def test_failed_prepare_can_be_retried_and_activated() -> None:
    attempts = 0

    def prepare(**kwargs: object) -> ManagedGemmaReadiness:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("download failed")
        return _readiness(str(kwargs["backend"]))

    runtime = RecordingRuntime(prepare)
    owner = ManagedGemmaTranslationOwner(runtime=runtime)

    with pytest.raises(RuntimeError, match="download failed"):
        await owner.prepare(_selection())
    assert owner.snapshot.state == "failed"

    activation = await owner.prepare(_selection())

    assert activation.backend == "cpu"
    assert owner.snapshot.state == "ready"
    assert attempts == 2


@pytest.mark.asyncio
async def test_failed_prepare_exposes_bounded_download_diagnostics() -> None:
    def prepare(**_kwargs: object) -> ManagedGemmaReadiness:
        download_failure = LocalSTTDownloadPortError(
            "sensitive worker detail",
            failure_code="download_failed",
            cause_type="RuntimeError",
            worker_exit_code=1,
            status_code=503,
        )
        raise RuntimeError("provisioning wrapper") from download_failure

    owner = ManagedGemmaTranslationOwner(runtime=RecordingRuntime(prepare))

    with pytest.raises(RuntimeError, match="provisioning wrapper") as caught:
        await owner.prepare(_selection())

    diagnostics = owner.snapshot.failure_diagnostics
    assert diagnostics is caught.value.failure_diagnostics
    assert diagnostics.fields["asset_failure_code"] == "download_failed"
    assert diagnostics.fields["cause_class_1"] == "RuntimeError"
    assert diagnostics.fields["exit_code"] == 1
    assert diagnostics.status_code == 503
    assert "sensitive worker detail" not in repr(owner.snapshot)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "phase", "code"),
    [
        (ManagedGemmaRuntimeMissingError("server is missing"), "runtime_files", "runtime_missing"),
        (
            ManagedGemmaRuntimeVersionError("incompatible"),
            "runtime_version",
            "runtime_incompatible",
        ),
        (ManagedGemmaRuntimeError("exited during startup"), "runtime", "runtime_failed"),
    ],
)
async def test_runtime_file_failures_are_distinguished_from_native_load_failures(
    failure: ManagedGemmaRuntimeError, phase: str, code: str
) -> None:
    def prepare(**_kwargs: object) -> ManagedGemmaReadiness:
        raise failure

    owner = ManagedGemmaTranslationOwner(runtime=RecordingRuntime(prepare))

    with pytest.raises(ManagedGemmaRuntimeError):
        await owner.prepare(_selection("gpu"))

    assert owner.snapshot.state == "failed"
    assert owner.snapshot.failure_diagnostics.operation == phase
    assert owner.snapshot.failure_diagnostics.code == "model_assets." + code


@pytest.mark.asyncio
async def test_combined_cancellation_and_cleanup_failure_is_terminal_and_bounded() -> None:
    def prepare(**_kwargs: object) -> ManagedGemmaReadiness:
        raise BaseExceptionGroup(
            "combined failure",
            [
                asyncio.CancelledError(),
                PermissionError(5, "sensitive staging path"),
            ],
        )

    statuses = []
    owner = ManagedGemmaTranslationOwner(
        runtime=RecordingRuntime(prepare),
        status_sink=statuses.append,
    )

    with pytest.raises(BaseExceptionGroup) as caught:
        await owner.prepare(_selection())

    assert any(
        isinstance(exception, asyncio.CancelledError) for exception in caught.value.exceptions
    )
    assert any(isinstance(exception, PermissionError) for exception in caught.value.exceptions)
    assert owner.snapshot.state == "failed"
    diagnostics = owner.snapshot.failure_diagnostics
    assert diagnostics.operation == "gemma_install"
    assert [value.fields["exception_class"] for value in diagnostics.causes] == [
        "unclassified",
        "PermissionError",
    ]
    assert all(snapshot.state != "ready" for snapshot in statuses)
    assert "sensitive staging path" not in repr(owner.snapshot)


@pytest.mark.asyncio
async def test_failed_prepare_diagnostic_does_not_prevent_terminal_runtime_close() -> None:
    diagnostics = []

    def prepare(**_kwargs: object) -> ManagedGemmaReadiness:
        raise RuntimeError("download failed")

    runtime = RecordingRuntime(prepare)
    owner = ManagedGemmaTranslationOwner(
        runtime=runtime,
        lifecycle_diagnostic_sink=diagnostics.append,
    )

    with pytest.raises(RuntimeError, match="download failed"):
        await owner.prepare(_selection())

    await owner.close()

    assert runtime.close_count == 1
    assert len(diagnostics) == 1
    assert diagnostics[0].fields["exception_class"] == "RuntimeError"


@pytest.mark.asyncio
async def test_lifecycle_diagnostic_sink_failure_still_closes_runtime() -> None:
    def prepare(**_kwargs: object) -> ManagedGemmaReadiness:
        raise RuntimeError("download failed")

    def fail_diagnostic(_event: object) -> None:
        raise RuntimeError("diagnostic sink failed")

    runtime = RecordingRuntime(prepare)
    owner = ManagedGemmaTranslationOwner(
        runtime=runtime,
        lifecycle_diagnostic_sink=fail_diagnostic,
    )

    with pytest.raises(RuntimeError, match="download failed"):
        await owner.prepare(_selection())
    with pytest.raises(LifecycleDiagnosticsUnavailableError) as caught:
        await owner.close()
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert str(caught.value.__cause__) == "diagnostic sink failed"
    assert caught.value.failure_diagnostics.causes

    assert runtime.close_count == 1


@pytest.mark.asyncio
async def test_retired_activation_cannot_release_newer_shared_runtime() -> None:
    runtime = RecordingRuntime(lambda **kwargs: _readiness(str(kwargs["backend"])))
    owner = ManagedGemmaTranslationOwner(runtime=runtime)

    first = await owner.prepare(_selection("cpu"))
    second = await owner.prepare(_selection("gpu"))

    await first.release()
    assert runtime.release_count == 0

    await second.release()
    assert runtime.release_count == 1
    assert owner.snapshot.state == "idle"


@pytest.mark.asyncio
async def test_linger_deactivate_keeps_runtime_until_timer_elapses() -> None:
    runtime = RecordingRuntime(lambda **kwargs: _readiness(str(kwargs["backend"])))
    owner = ManagedGemmaTranslationOwner(runtime=runtime, idle_linger_s=0.05)
    await owner.prepare(_selection())

    await owner.deactivate(linger=True)

    assert runtime.release_count == 0
    assert owner.snapshot.state == "idle"
    await asyncio.sleep(0.12)
    assert runtime.release_count == 1


@pytest.mark.asyncio
async def test_deactivate_during_preparation_releases_runtime_without_idle_linger() -> None:
    started = asyncio.Event()

    async def prepare(**_kwargs: object) -> ManagedGemmaReadiness:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    runtime = RecordingRuntime(prepare)
    owner = ManagedGemmaTranslationOwner(runtime=runtime, idle_linger_s=60.0)
    preparation = asyncio.create_task(owner.prepare(_selection()))
    await started.wait()

    await asyncio.wait_for(owner.deactivate(linger=True), timeout=1.0)

    with pytest.raises(GemmaProvisioningCancelled):
        await preparation
    assert runtime.release_count == 1
    assert owner.active_model_id is None
    assert owner.snapshot.state == "idle"
    await owner.close()


@pytest.mark.asyncio
async def test_prepare_during_linger_cancels_shutdown_and_reuses_runtime() -> None:
    runtime = RecordingRuntime(lambda **kwargs: _readiness(str(kwargs["backend"])))
    owner = ManagedGemmaTranslationOwner(runtime=runtime, idle_linger_s=0.2)
    await owner.prepare(_selection())
    await owner.deactivate(linger=True)

    await owner.prepare(_selection())

    assert runtime.release_count == 0
    assert owner.snapshot.state == "ready"
    await asyncio.sleep(0.25)
    assert runtime.release_count == 0


@pytest.mark.asyncio
async def test_immediate_deactivate_and_close_skip_linger() -> None:
    runtime = RecordingRuntime(lambda **kwargs: _readiness(str(kwargs["backend"])))
    owner = ManagedGemmaTranslationOwner(runtime=runtime, idle_linger_s=1.0)
    await owner.prepare(_selection())

    await owner.deactivate()
    assert runtime.release_count == 1

    await owner.prepare(_selection())
    await owner.deactivate(linger=True)
    await owner.close()

    assert runtime.release_count == 1
    assert runtime.close_count == 1
    assert owner.snapshot.state == "closed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("locale", "source_language", "expected_source"),
    [
        ("zh-CN", "ko", "modelscope"),
        ("en", "zh-CN", "huggingface"),
    ],
)
async def test_preparation_download_source_comes_from_ui_locale_not_translation_language(
    tmp_path, monkeypatch, locale, source_language, expected_source
) -> None:
    contents = {
        assets.GEMMA_MODEL_FILENAME: b"target-model",
        assets.GEMMA_DRAFT_FILENAME: b"draft-model",
    }
    monkeypatch.setattr(
        assets,
        "GEMMA_ASSETS",
        tuple(
            assets.GemmaAsset(name, len(content), hashlib.sha256(content).hexdigest())
            for name, content in contents.items()
        ),
    )
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            ui=replace(settings.intent.ui, locale=locale),
            languages=replace(
                settings.intent.languages,
                source_language=source_language,
                target_language="en",
            ),
            translation=replace(
                settings.intent.translation,
                model=TranslationModel.MANAGED_GEMMA.value,
                connection=TranslationConnection.CPU.value,
            ),
        ),
    )
    selected_sources = []

    class Downloader:
        async def download(self, request, *, cancel_event, on_progress):
            if expected_source != "huggingface":
                raise AssertionError("Chinese UI must select ModelScope")
            selected_sources.append("huggingface")
            destination = request.local_dir / request.remote_path
            destination.write_bytes(contents[request.remote_path])
            return destination

    def serve(request):
        if expected_source != "modelscope":
            raise AssertionError("Chinese translation language must not select ModelScope")
        selected_sources.append("modelscope")
        return httpx.Response(200, content=contents[request.url.params["FilePath"]])

    monkeypatch.setattr(
        provisioning.network_clients,
        "external_client",
        lambda **kwargs: httpx.Client(transport=httpx.MockTransport(serve), **kwargs),
    )
    install_dir = tmp_path / "gemma"

    async def prepare(**kwargs):
        await provisioning.ensure_gemma_installed(
            install_dir=install_dir,
            **kwargs["provision_kwargs"],
        )
        return _readiness(str(kwargs["backend"]))

    owner = ManagedGemmaTranslationOwner(
        runtime=RecordingRuntime(prepare),
        downloader=Downloader(),
    )
    try:
        activation = await owner.prepare(managed_gemma_selection(settings))

        assert activation.backend == "cpu"
        assert owner.snapshot.state == "ready"
        assert {name: (install_dir / name).read_bytes() for name in contents} == contents
        assert selected_sources == [expected_source] * len(contents)
        assert assets.validate_gemma_install(install_dir).revision == assets.GEMMA_REVISION
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_modelscope_http_failure_preserves_download_status_metadata(
    tmp_path, monkeypatch
) -> None:
    class FailedDownloader:
        async def download(self, request, *, cancel_event, on_progress):
            failed = httpx.Request("GET", "https://example.invalid/model.gguf")
            raise LocalSTTDownloadPortError("primary download unavailable", status_code=503) from (
                httpx.HTTPStatusError(
                    "unavailable", request=failed, response=httpx.Response(503, request=failed)
                )
            )

    monkeypatch.setattr(
        provisioning.network_clients,
        "external_client",
        lambda **kwargs: httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(503)),
            **kwargs,
        ),
    )

    async def prepare(**kwargs):
        await provisioning.ensure_gemma_installed(
            install_dir=tmp_path / "gemma",
            **kwargs["provision_kwargs"],
        )

    owner = ManagedGemmaTranslationOwner(
        runtime=RecordingRuntime(prepare),
        downloader=FailedDownloader(),
    )
    try:
        with pytest.raises(provisioning.GemmaProvisioningError):
            await owner.prepare(_selection())

        assert owner.snapshot.state == "failed"
        diagnostics = owner.snapshot.failure_diagnostics
        assert diagnostics.operation == "download"
        assert diagnostics.status_code is None
        assert [value.status_code for value in diagnostics.causes] == [503, 503, 503]
        assert [value.fields["source_kind"] for value in diagnostics.causes] == [
            "huggingface",
            "modelscope",
            "huggingface_mirror",
        ]
        assert "primary download unavailable" not in str(serialize_diagnostics(diagnostics))
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_26b_selection_installs_only_its_verified_target_and_reuses_it(
    tmp_path, monkeypatch
) -> None:
    contents = b"synthetic-26b-target"
    real_spec = assets.resolve_gemma_spec(assets.GEMMA_26B_MODEL_ID)
    spec = replace(
        real_spec,
        assets=(
            assets.GemmaAsset(
                real_spec.model_filename,
                len(contents),
                hashlib.sha256(contents).hexdigest(),
            ),
        ),
    )
    monkeypatch.setattr(assets, "gemma_26b_spec", lambda: spec)
    downloads = []

    class Downloader:
        async def download(self, request, *, cancel_event, on_progress):
            downloads.append(request.remote_path)
            destination = request.local_dir / request.remote_path
            destination.write_bytes(contents)
            on_progress(HuggingFaceDownloadProgress(len(contents), len(contents)))
            return destination

    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            translation=replace(
                settings.intent.translation, model="managed_gemma_26b", connection="gpu"
            ),
        ),
    )
    selection = managed_gemma_selection(settings)
    install_dir = tmp_path / spec.install_dirname

    async def prepare(**kwargs):
        await provisioning.ensure_gemma_installed(
            install_dir=install_dir,
            **kwargs["provision_kwargs"],
        )
        return _readiness(str(kwargs["backend"]))

    statuses = []
    owner = ManagedGemmaTranslationOwner(
        runtime=RecordingRuntime(prepare),
        downloader=Downloader(),
        status_sink=statuses.append,
    )
    try:
        activation = await owner.prepare(selection)
        assert activation.readiness.effective_backend == "vulkan"
        assert owner.snapshot.model_id == assets.GEMMA_26B_MODEL_ID
        assert install_dir.joinpath(spec.model_filename).read_bytes() == contents
        assert assets.validate_gemma_install(install_dir, spec=spec).model_id == spec.model_id
        assert not tmp_path.joinpath(assets.GEMMA_MODEL_ID).exists()
        assert downloads == [spec.model_filename]
        assert any(snapshot.state == "downloading" for snapshot in statuses)
        await owner.prepare(selection)
        assert downloads == [spec.model_filename]
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_old_model_release_cannot_overtake_new_model_preparation() -> None:
    release_started = asyncio.Event()
    release_finish = asyncio.Event()

    class Runtime(RecordingRuntime):
        async def release(self):
            release_started.set()
            await release_finish.wait()
            await super().release()

    runtime = Runtime(lambda **kwargs: _readiness(str(kwargs["backend"])))
    owner = ManagedGemmaTranslationOwner(runtime=runtime)
    first = await owner.prepare(_selection("cpu"))
    releasing = asyncio.create_task(first.release())
    await release_started.wait()
    second = asyncio.create_task(
        owner.prepare(replace(_selection("gpu"), model_id=assets.GEMMA_26B_MODEL_ID))
    )
    await asyncio.sleep(0)
    assert len(runtime.calls) == 1
    release_finish.set()
    await releasing
    await second
    assert runtime.calls[-1]["spec"].model_id == assets.GEMMA_26B_MODEL_ID
    assert owner.snapshot.state == "ready"
    assert owner.snapshot.model_id == assets.GEMMA_26B_MODEL_ID
    await first.release()
    assert runtime.release_count == 1
    await owner.close()


@pytest.mark.parametrize(
    ("prompt_override", "expected_prompt"),
    [
        (None, None),
        (
            "${inputChannel}|${sourceName}|${targetName}",
            "peer|English|Korean",
        ),
    ],
)
def test_peer_selection_matches_actual_peer_final_request_identity(
    prompt_override: str | None,
    expected_prompt: str | None,
) -> None:
    settings = _managed_settings()
    if prompt_override is not None:
        settings = replace(
            settings,
            intent=replace(
                settings.intent,
                prompts=replace(settings.intent.prompts, system_prompt_override=prompt_override),
            ),
        )
    selection = managed_gemma_selection_for_demand(
        settings,
        translation_enabled=True,
        peer_translation_requested=True,
        self_capture_active=False,
    )
    source_language, target_language, system_prompt = _prepared_peer_final_prompt(
        settings,
        detected_language="en",
    )

    assert (selection.source_language, selection.target_language) == (
        source_language,
        target_language,
    )
    assert selection.system_prompt == system_prompt
    if expected_prompt is not None:
        assert selection.system_prompt == expected_prompt
    assert selection != managed_gemma_selection(settings)


def test_peer_selection_uses_effective_peer_language_fallbacks() -> None:
    settings = _managed_settings()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            languages=replace(
                settings.intent.languages,
                peer_source_language="",
                peer_target_language="",
            ),
        ),
    )
    selection = managed_gemma_selection_for_demand(
        settings,
        translation_enabled=True,
        peer_translation_requested=True,
        self_capture_active=False,
    )
    source_language, target_language, system_prompt = _prepared_peer_final_prompt(
        settings,
        detected_language=None,
    )

    assert (selection.source_language, selection.target_language) == (
        source_language,
        target_language,
    )
    assert selection.system_prompt == system_prompt


@pytest.mark.parametrize(
    ("translation_enabled", "peer_translation_requested", "self_capture_active"),
    [
        (False, True, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_selection_preserves_self_when_demand_is_not_listen_only(
    translation_enabled: bool,
    peer_translation_requested: bool,
    self_capture_active: bool,
) -> None:
    settings = _managed_settings()

    selection = managed_gemma_selection_for_demand(
        settings,
        translation_enabled=translation_enabled,
        peer_translation_requested=peer_translation_requested,
        self_capture_active=self_capture_active,
    )

    assert selection == managed_gemma_selection(settings)


def test_selection_preserves_self_when_peer_direction_is_not_manual() -> None:
    settings = _managed_settings()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            languages=replace(settings.intent.languages, peer_source_mode="auto"),
        ),
    )

    selection = managed_gemma_selection_for_demand(
        settings,
        translation_enabled=True,
        peer_translation_requested=True,
        self_capture_active=False,
    )

    assert selection == managed_gemma_selection(settings)


def test_selection_preserves_self_when_peer_uses_direct_voice() -> None:
    settings = _managed_settings()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            translation=replace(
                settings.intent.translation,
                peer_voice_route=GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
            ),
        ),
    )

    selection = managed_gemma_selection_for_demand(
        settings,
        translation_enabled=True,
        peer_translation_requested=True,
        self_capture_active=False,
    )

    assert selection == managed_gemma_selection(settings)


def test_selection_preserves_self_when_self_direct_voice_capture_is_active() -> None:
    settings = _managed_settings()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            translation=replace(
                settings.intent.translation,
                self_voice_route=GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
            ),
        ),
    )

    selection = managed_gemma_selection_for_demand(
        settings,
        translation_enabled=True,
        peer_translation_requested=True,
        self_capture_active=True,
    )

    assert selection == managed_gemma_selection(settings)


def test_26b_application_selection_rejects_cpu_without_substitution() -> None:
    with pytest.raises(ValueError, match="requires the GPU backend"):
        replace(_selection("cpu"), model_id=assets.GEMMA_26B_MODEL_ID)


@pytest.mark.asyncio
async def test_26b_selection_forwards_locale_without_a_persisted_source() -> None:
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            ui=replace(settings.intent.ui, locale="zh-CN"),
            translation=replace(
                settings.intent.translation,
                model="managed_gemma_26b",
                connection="gpu",
            ),
        ),
    )
    selection = managed_gemma_selection(settings)
    runtime = RecordingRuntime(lambda **kwargs: _readiness(str(kwargs["backend"])))
    owner = ManagedGemmaTranslationOwner(runtime=runtime)
    try:
        await owner.prepare(selection)

        assert selection.model_id == assets.GEMMA_26B_MODEL_ID
        assert "source" not in runtime.calls[0]["provision_kwargs"]
        assert runtime.calls[0]["provision_kwargs"]["locale"] == "zh-CN"
        assert runtime.calls[0]["spec"] == assets.gemma_26b_spec()
        assert runtime.calls[0]["backend"] == "gpu"
    finally:
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", [assets.GEMMA_MODEL_ID, assets.GEMMA_26B_MODEL_ID])
async def test_asset_import_uses_requested_profile_and_reuses_only_verified_install(
    tmp_path, monkeypatch, model_id
) -> None:
    pinned = assets.resolve_gemma_spec(model_id)
    contents = {
        asset.filename: f"imported-{index}".encode() for index, asset in enumerate(pinned.assets)
    }
    spec = replace(
        pinned,
        assets=tuple(
            assets.GemmaAsset(name, len(data), hashlib.sha256(data).hexdigest())
            for name, data in contents.items()
        ),
    )
    monkeypatch.setattr(
        assets,
        "gemma_26b_spec" if model_id == assets.GEMMA_26B_MODEL_ID else "e4b_gemma_spec",
        lambda: spec,
    )
    monkeypatch.setattr(assets, "default_models_dir", lambda: tmp_path / "models")
    files = tuple(tmp_path / name for name in contents)
    for path in files:
        path.write_bytes(contents[path.name])

    class UnexpectedDownloader:
        async def download(self, *args, **kwargs):
            raise AssertionError("Local imports must not use a network downloader")

    owner = ManagedGemmaTranslationOwner(
        runtime=RecordingRuntime(lambda **kwargs: _readiness(str(kwargs["backend"]))),
        downloader=UnexpectedDownloader(),
    )
    try:
        installed = await owner.install_assets(source="local", model_id=model_id, files=files)
        reused = await owner.install_assets(source="local", model_id=model_id)

        assert installed == reused == assets.InstalledGemmaManifest.expected(spec)
        install_dir = tmp_path / "models" / spec.install_dirname
        assert assets.validate_gemma_install(install_dir, spec=spec) == installed
        assert {path.name for path in install_dir.iterdir()} == {
            *contents,
            assets.GEMMA_INSTALLED_MANIFEST_FILENAME,
        }
        install_dir.joinpath(spec.model_filename).write_bytes(
            b"x" * len(contents[spec.model_filename])
        )
        with pytest.raises(provisioning.GemmaProvisioningError) as caught:
            await owner.install_assets(source="local", model_id=model_id)
        assert caught.value.failure_code == "missing_file"
    finally:
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancellation", ["once", "repeated", "close"])
async def test_cancelled_local_import_retains_reader_and_lease_until_settled(
    tmp_path, monkeypatch, cancellation
) -> None:
    content = b"synthetic-model"
    pinned = assets.gemma_26b_spec()
    spec = replace(
        pinned,
        assets=(
            assets.GemmaAsset(
                pinned.model_filename, len(content), hashlib.sha256(content).hexdigest()
            ),
        ),
    )
    monkeypatch.setattr(assets, "gemma_26b_spec", lambda: spec)
    model_root = tmp_path / "models"
    monkeypatch.setattr(assets, "default_models_dir", lambda: model_root)
    source = tmp_path / spec.model_filename
    source.write_bytes(content)
    loop = asyncio.get_running_loop()
    read_started = asyncio.Event()
    release_read = threading.Event()
    readers = []
    real_open = Path.open

    class GatedReader:
        def __init__(self, reader):
            self.reader = reader

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self.reader.__exit__(*args)

        def read(self, size):
            loop.call_soon_threadsafe(read_started.set)
            if not release_read.wait(timeout=10):
                raise TimeoutError("Import reader was not released")
            return self.reader.read(size)

    def gated_open(path, mode="r", *args, **kwargs):
        reader = real_open(path, mode, *args, **kwargs)
        if path == source and mode == "rb":
            readers.append(reader)
            return GatedReader(reader)
        return reader

    monkeypatch.setattr(Path, "open", gated_open)
    runtime = RecordingRuntime(lambda **kwargs: _readiness(str(kwargs["backend"])))
    owner = ManagedGemmaTranslationOwner(runtime=runtime)
    baseline_tasks = asyncio.all_tasks()
    statuses = []
    operation = asyncio.create_task(
        owner.install_assets(
            source="local", model_id=spec.model_id, files=(source,), on_status=statuses.append
        )
    )
    closing = None
    try:
        await asyncio.wait_for(read_started.wait(), timeout=3)
        assert owner.cancel_assets(spec.model_id)
        await asyncio.sleep(0)
        if cancellation == "repeated":
            assert owner.cancel_assets(spec.model_id)
            await asyncio.sleep(0)
            assert owner.cancel_assets(spec.model_id)
        elif cancellation == "close":
            closing = asyncio.create_task(owner.close())
        watched = (operation,) if closing is None else (operation, closing)
        done, _ = await asyncio.wait(watched, timeout=0.05)
        assert not done
        assert len(readers) == 1 and not readers[0].closed
        lease = provisioning.LocalSTTProvisioningLease.acquire(model_root=model_root, wait=False)
        if lease is not None:
            lease.close()
        assert lease is None
        assert runtime.close_count == 0
        assert owner.snapshot.state != "closed"
        if closing is None:
            with pytest.raises(provisioning.GemmaProvisioningError) as caught:
                await owner.install_assets(source="local", model_id=spec.model_id, files=(source,))
            assert caught.value.failure_code == "task_busy"

        release_read.set()
        with pytest.raises(GemmaProvisioningCancelled):
            await asyncio.wait_for(operation, timeout=3)
        if closing is not None:
            await asyncio.wait_for(closing, timeout=3)
            assert owner.snapshot.state == "closed"
            assert runtime.close_count == 1
        assert all(reader.closed for reader in readers)
        assert not assets.default_gemma_install_dir(spec).exists()
        assert not tuple(model_root.glob("*.staging-*"))
        assert all(status.state != "ready" for status in statuses)
        assert not owner.cancel_assets(spec.model_id)
        lease = provisioning.LocalSTTProvisioningLease.acquire(model_root=model_root, wait=False)
        assert lease is not None
        lease.close()
    finally:
        release_read.set()
        await asyncio.wait_for(
            asyncio.gather(
                operation, *((closing,) if closing is not None else ()), return_exceptions=True
            ),
            timeout=3,
        )
        await owner.close()

    statuses.clear()
    fresh_owner = ManagedGemmaTranslationOwner(runtime=RecordingRuntime(lambda **_kwargs: None))
    try:
        installed = await fresh_owner.install_assets(
            source="local", model_id=spec.model_id, files=(source,), on_status=statuses.append
        )
        assert installed == assets.InstalledGemmaManifest.expected(spec)
        assert (
            assets.validate_gemma_install(assets.default_gemma_install_dir(spec), spec=spec)
            == installed
        )
        assert statuses[-1].state == "ready"
        assert all(reader.closed for reader in readers)
    finally:
        await fresh_owner.close()
    await asyncio.sleep(0)
    assert not (asyncio.all_tasks() - baseline_tasks)


def test_model_manager_catalog_includes_current_translation_profiles() -> None:
    from puripuly_heart.app.services.model_assets_catalog import model_asset_choices

    choices = {
        choice.model_id: choice
        for choice in model_asset_choices()
        if choice.purpose == "translation"
    }
    specs = (assets.e4b_gemma_spec(), assets.gemma_26b_spec())
    assert set(choices) == {spec.model_id for spec in specs}
    for spec in specs:
        assert choices[spec.model_id].size_bytes == sum(asset.size_bytes for asset in spec.assets)
        assert choices[spec.model_id].importable is True
        assert choices[spec.model_id].required_files == tuple(
            asset.filename for asset in spec.assets
        )


@pytest.mark.asyncio
async def test_delete_assets_removes_an_idle_install_but_not_the_loaded_model(
    tmp_path, monkeypatch
) -> None:
    from puripuly_heart.core.model_install_removal import ModelInstallInUseError

    monkeypatch.setattr(assets, "default_models_dir", lambda: tmp_path / "models")
    selection = _selection()
    install_dir = assets.default_gemma_install_dir(assets.resolve_gemma_spec(selection.model_id))
    install_dir.mkdir(parents=True)
    (install_dir / "weights.gguf").write_bytes(b"x")
    runtime = RecordingRuntime(lambda **kwargs: _readiness(str(kwargs["backend"])))
    owner = ManagedGemmaTranslationOwner(runtime=runtime)
    try:
        await owner.prepare(selection)
        assert owner.active_model_id == selection.model_id

        with pytest.raises(ModelInstallInUseError):
            await owner.delete_assets(selection.model_id)
        assert install_dir.exists()

        await owner.deactivate()
        await owner.delete_assets(selection.model_id)

        assert not install_dir.exists()
        assert owner.install_state(selection.model_id).status == "missing"
    finally:
        await owner.close()
