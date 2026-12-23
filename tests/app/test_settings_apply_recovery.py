import asyncio
from contextlib import suppress
from dataclasses import replace
from types import SimpleNamespace

import pytest

from puripuly_heart.app.adapters.ui_runtime import UiSettingsRuntimeAdapter
from puripuly_heart.app.ports.ui_presentation import SettingsRenderResult
from puripuly_heart.app.services.canonical_settings_persistence import compose_settings_owner
from puripuly_heart.app.services.settings.settings_application import SettingsApplicationOwner
from puripuly_heart.app.services.settings.settings_projection import SettingsProjectionOwner
from puripuly_heart.app.services.settings.settings_transaction_result import (
    SettingsTransactionResultOwner,
)
from puripuly_heart.config.settings_vnext.facade import load_vnext_settings
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.messages import TransactionResult
from tests.app.test_settings_application_owner import FakeRuntimeEffects
from tests.helpers.settings_rendezvous import settings_rendezvous
from tests.helpers.ui_application import compose_test_ui_application_boundary


def with_locale(settings, locale):
    return replace(
        settings, intent=replace(settings.intent, ui=replace(settings.intent.ui, locale=locale))
    )


async def attempt(app, settings):
    with app._settings_results.capture() as scope:
        with suppress(Exception):
            await app.apply_settings(settings)
        return scope.current


async def test_result_is_scoped_to_the_attempt_not_the_last_global_failure():
    results = SettingsTransactionResultOwner()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def apply_settings(_settings, **_kwargs):
        results.set(TransactionResult("settings_commit_failed", None, None))
        entered.set()
        await release.wait()
        return False

    app = compose_test_ui_application_boundary(
        SimpleNamespace(settings=AppSettingsVNext(), apply_settings=apply_settings)
    )
    app._settings_results = results
    async with settings_rendezvous(
        attempt(app, with_locale(AppSettingsVNext(), "ja")),
        entered,
        release,
        context="attempt-scoped settings result",
    ) as task:
        results.set(TransactionResult("settings_commit_success_runtime_degraded", None, None))
        release.set()
        result = await task
    assert result.status == "settings_commit_failed"


def persistent_application(tmp_path, effects):
    settings = compose_settings_owner(tmp_path / "settings.json")
    settings.persistence.persist(settings.path, AppSettingsVNext())
    settings.start()
    settings.set_peer_translation_enabled(True)
    projection = SettingsProjectionOwner(
        presentation=SimpleNamespace(render_settings=lambda **_kwargs: SettingsRenderResult(True)),
        current_settings=lambda: settings.canonical,
    )
    projection.remember_all(settings.canonical)
    owner = SettingsApplicationOwner(
        settings=settings,
        projection=projection,
        runtime_effects=effects,
        sync_ui=lambda: None,
        mutation_service_provider=lambda: None,
        consume_superseded_settings=lambda _: False,
        active_local_asr_change=lambda *_: False,
    )
    app = compose_test_ui_application_boundary(SimpleNamespace(settings=settings.canonical))
    app._settings_results = owner.results
    app._settings = UiSettingsRuntimeAdapter(
        settings=settings,
        projection=projection,
        application=owner,
    )
    return app, settings


async def test_runtime_failure_keeps_the_saved_change(tmp_path):
    effects = FakeRuntimeEffects([], RuntimeError("controlled runtime failure"))
    app, settings = persistent_application(tmp_path, effects)
    result = await attempt(app, with_locale(settings.require_committed(), "ja"))
    assert result.status == "settings_commit_success_runtime_degraded"
    assert load_vnext_settings(settings.path).settings.intent.ui.locale == "ja"
    assert settings.require_committed().intent.ui.locale == "ja"
    assert settings.peer_translation_enabled() is True


async def test_unsaved_edit_requires_explicit_resubmission_and_survives_reload(
    tmp_path, monkeypatch
):
    app, settings = persistent_application(tmp_path, FakeRuntimeEffects([]))
    original = settings.path.read_bytes()
    persist = settings.persistence.persist
    available = False

    def controlled_persist(*args, **kwargs):
        if not available:
            raise OSError("controlled storage failure")
        return persist(*args, **kwargs)

    monkeypatch.setattr(settings.persistence, "persist", controlled_persist)
    result = await attempt(app, with_locale(settings.require_committed(), "ja"))
    assert result.status == "settings_commit_failed"
    assert settings.path.read_bytes() == original
    assert settings.require_committed().intent.ui.locale != "ja"
    assert settings.peer_translation_enabled() is True
    available = True
    result = await attempt(app, with_locale(settings.require_committed(), "ja"))
    assert result.status == "settings_commit_success_runtime_applied"
    assert load_vnext_settings(settings.path).settings.intent.ui.locale == "ja"
    assert settings.peer_translation_enabled() is True


@pytest.mark.parametrize("active", [False, True])
async def test_transient_local_asr_failure_preserves_requested_change_after_compensation(
    tmp_path, active
):
    from puripuly_heart.app.language_selection import LanguageSelectionChange
    from puripuly_heart.app.services.settings.settings_application import (
        materialize_language_selection,
    )
    from puripuly_heart.composition.application_runtime import compose_application_runtime
    from puripuly_heart.composition.client_presentation import ClientPresentation

    composed = compose_application_runtime(
        presentation=ClientPresentation(),
        config_path=tmp_path / "composition.json",
    )
    predicate = composed._settings.application.active_local_asr_change
    closure = dict(
        zip(predicate.__code__.co_freevars, (cell.cell_contents for cell in predicate.__closure__))
    )
    closure["pipeline"].self_capture = SimpleNamespace(
        snapshot=SimpleNamespace(desired_active=active)
    )

    class TransientFailure(FakeRuntimeEffects):
        async def apply_after_persist(self, transition, **kwargs):
            self.events.append("runtime")
            if self.events.count("runtime") == 1:
                raise RuntimeError("controlled capture apply failure")

    app, settings = persistent_application(tmp_path / "settings", TransientFailure([]))
    app._settings.application.active_local_asr_change = predicate
    original = settings.require_committed()
    language = original.intent.languages
    intent = LanguageSelectionChange(
        source_code="ja",
        target_code=language.target_language,
        secondary_target_code=language.secondary_target_language,
        peer_source_code=language.peer_source_language,
        peer_target_code=language.peer_target_language,
        peer_source_mode=language.peer_source_mode,
        secondary_source_code=language.secondary_source_language,
        recent_source_codes=(),
        recent_target_codes=(),
    )
    assert predicate(original, materialize_language_selection(original, intent)) is active
    first = await attempt(app, materialize_language_selection(original, intent))
    assert first.status == "settings_commit_success_runtime_degraded"
    assert load_vnext_settings(settings.path).settings.intent.languages.source_language == (
        original.intent.languages.source_language if active else "ja"
    )
    second = await attempt(
        app, materialize_language_selection(settings.require_committed(), intent)
    )
    assert second.status == "settings_commit_success_runtime_applied"
    assert load_vnext_settings(settings.path).settings.intent.languages.source_language == "ja"
    assert settings.peer_translation_enabled()


async def test_local_asr_compensation_reverts_language_but_keeps_gpu_preference(tmp_path):
    app, settings = persistent_application(tmp_path, FakeRuntimeEffects([]))
    base = settings.require_committed()
    changed = replace(
        base,
        intent=replace(
            base.intent,
            languages=replace(base.intent.languages, source_language="ja"),
            stt=replace(base.intent.stt, gpu_device_id="selected-device"),
        ),
    )
    committed = settings.commit_delta(base, changed)
    await app._settings.application.compensate_failed_local_asr_settings_apply(
        base_settings=base, committed_settings=committed
    )
    for snapshot in (settings.require_committed(), load_vnext_settings(settings.path).settings):
        assert snapshot.intent.languages == base.intent.languages
        assert snapshot.intent.stt.gpu_device_id == "selected-device"


async def test_failed_compensation_keeps_saved_intent_for_runtime_retry(tmp_path, monkeypatch):
    app, settings = persistent_application(
        tmp_path, FakeRuntimeEffects([], RuntimeError("controlled runtime failure"))
    )
    app._settings.application.active_local_asr_change = lambda *_: True
    original_commit = type(settings).commit_delta_async

    async def fail_rollback(owner, base, next_settings):
        if next_settings.intent.desktop_audio.output_device == "":
            raise OSError("controlled rollback storage failure")
        return await original_commit(owner, base, next_settings)

    monkeypatch.setattr(type(settings), "commit_delta_async", fail_rollback)
    current = settings.require_committed()
    result = await attempt(
        app,
        replace(
            current,
            intent=replace(
                current.intent,
                desktop_audio=replace(
                    current.intent.desktop_audio, output_device="Synthetic output"
                ),
            ),
        ),
    )
    assert result.status == "settings_commit_success_runtime_degraded"
    assert (
        load_vnext_settings(settings.path).settings.intent.desktop_audio.output_device
        == "Synthetic output"
    )
