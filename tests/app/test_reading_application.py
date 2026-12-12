from __future__ import annotations

import asyncio
import hashlib
import shutil
from dataclasses import replace

import pytest

from puripuly_heart.app.services import model_assets
from puripuly_heart.app.services.model_assets import ModelAssetsApplication, ModelAssetsError
from puripuly_heart.app.services.reading_application import ReadingApplicationOwner
from puripuly_heart.composition import application_runtime
from puripuly_heart.composition.application_runtime import compose_application_runtime
from puripuly_heart.composition.headless_application import HeadlessApplicationPresentation
from puripuly_heart.config.settings_vnext.facade import save_vnext_settings
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.readings import ReadingService, provisioning
from puripuly_heart.core.readings.assets import READING_DICTIONARY_ID, DictionaryArchive
from puripuly_heart.domain.readings import ReadingContext
from tests.helpers.reading_dictionary import compile_reading_dictionary


def _isolated_application(tmp_path, monkeypatch):
    for variable in ("LOCALAPPDATA", "APPDATA", "USERPROFILE", "HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(variable, str(tmp_path / variable))
    path = tmp_path / "settings.json"
    assert save_vnext_settings(path, AppSettingsVNext()).ok
    return compose_application_runtime(
        presentation=HeadlessApplicationPresentation(), config_path=path
    )


@pytest.mark.asyncio
async def test_bound_application_keeps_committed_dictionary_demand_until_shutdown(
    tmp_path, monkeypatch
):
    started = asyncio.Event()
    stopped = asyncio.Event()
    attempts = 0

    async def slow_install(self):
        nonlocal attempts
        attempts += 1
        started.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    monkeypatch.setattr(ModelAssetsApplication, "ensure_reading_dictionary", slow_install)
    app = _isolated_application(tmp_path, monkeypatch)
    control = app.control()
    settings = control.settings
    try:
        initial = settings.start().settings
        control.bind_instance("isolated-reading")
        first_revision = (await control.query("settings.current", {}))["revision"]
        readings = replace(initial.intent.readings, japanese_furigana=True)
        settings.canonical = replace(initial, intent=replace(initial.intent, readings=readings))
        assert settings.save_current()
        await asyncio.wait_for(started.wait(), 1)
        committed = await control.query("settings.current", {})
        assert committed["settings"]["intent"]["readings"]["japanese_furigana"]
        assert committed["revision"] == first_revision + 1
        revisions = [
            event["revision"] for event in control.events.history if event["topic"] == "settings"
        ]
        assert revisions == [committed["revision"]]
        with pytest.raises(ModelAssetsError) as in_use:
            await app.delete_model_asset(READING_DICTIONARY_ID)
        assert in_use.value.failure_code == "model_in_use"
        assert settings.save_current()
        assert (await control.query("settings.current", {}))["revision"] == committed["revision"]
    finally:
        await app.stop()
    assert attempts == 1
    assert stopped.is_set()


@pytest.mark.asyncio
async def test_reenable_while_superseded_dictionary_job_retires(tmp_path, monkeypatch):
    service = ReadingService()
    assets = ModelAssetsApplication(
        provisioning=lambda: None, gemma=lambda: None, locale=lambda: None, model_root=tmp_path
    )
    started = asyncio.Event()

    async def install(self):
        started.set()

    monkeypatch.setattr(ModelAssetsApplication, "ensure_reading_dictionary", install)
    owner = ReadingApplicationOwner(service, assets, refresh_consumers=lambda: None)
    off = AppSettingsVNext().intent.readings
    on = replace(off, japanese_furigana=True)
    try:
        owner.apply(on)
        owner.apply(off)
        asyncio.get_running_loop().call_soon(owner.apply, on)
        await asyncio.wait_for(started.wait(), 1)
    finally:
        owner.freeze()
        await owner.drain_assets()
        await service.aclose()


def _stage_compiled_dictionary(tmp_path, monkeypatch, kana):
    compiled = compile_reading_dictionary(tmp_path / kana, today_kana=kana)
    files = ("mecabrc", "dicrc", "char.bin", "sys.dic", "unk.dic", "matrix.bin")

    def pin(name):
        path = compiled / name
        with path.open("rb") as stream:
            return name, path.stat().st_size, hashlib.file_digest(stream, "sha256").hexdigest()

    spec = DictionaryArchive(
        "https://dictionary.invalid/",
        0,
        "",
        "",
        tuple(map(pin, files)),
    )

    def stage(directory, _spec, _cancel):
        for name in files:
            shutil.copyfile(compiled / name, directory / name)

    monkeypatch.setattr(model_assets, "UNIDIC_LITE", spec)
    monkeypatch.setattr(provisioning, "_download", lambda *_: None)
    monkeypatch.setattr(provisioning, "_unpack", stage)


@pytest.mark.asyncio
async def test_initialized_manager_dictionary_recovers_and_reopens_replacement_without_toggle(
    tmp_path, monkeypatch
):
    _stage_compiled_dictionary(tmp_path, monkeypatch, "キョウ")
    service = ReadingService()
    monkeypatch.setattr(application_runtime, "ReadingService", lambda: service)
    app = _isolated_application(tmp_path, monkeypatch)
    assets = app._provider.model_assets
    ja, ko = ReadingContext(target_language="ja"), ReadingContext(target_language="ko")

    async def read_word(text, context):
        result = asyncio.get_running_loop().create_future()
        assert service.subscribe(text, context, result.set_result) is not None
        return await asyncio.wait_for(result, 2)

    try:
        settings = app.control().settings
        initial = settings.start().settings
        enabled = replace(initial.intent.readings, japanese_furigana=True, korean_romanization=True)
        settings.canonical = replace(initial, intent=replace(initial.intent, readings=enabled))
        assert settings.save_current()
        await assets.ensure_reading_dictionary()
        assert (await read_word("今日", ja)).spans[0].reading == "きょう"
        korean = await read_word("같이", ko)
        assert korean.spans[0].reading == "gachi"
        retire = assets.reading_dictionary_will_change
        assert retire is not None

        async def cancel_before_promotion():
            await retire()
            assert assets.verified_reading_dictionary_dir() is None
            assert service.lookup("今日", ja) is None
            base = await read_word("今日", ja)
            assert base.text == "今日" and not any(span.reading for span in base.spans)
            assert service.lookup("같이", ko) is korean
            assert await app.cancel_model_asset(READING_DICTIONARY_ID)

        assets.reading_dictionary_will_change = cancel_before_promotion
        with pytest.raises(ModelAssetsError) as cancelled:
            await app.download_model_asset(READING_DICTIONARY_ID)
        assert cancelled.value.failure_code == "cancelled"
        assert assets.entry(READING_DICTIONARY_ID).status == "installed"
        assert (await read_word("今日", ja)).spans[0].reading == "きょう"

        # A different compiled pronunciation distinguishes reopening from serving the old mapping.
        _stage_compiled_dictionary(tmp_path, monkeypatch, "コンニチ")
        assets.reading_dictionary_will_change = retire
        assert (await app.download_model_asset(READING_DICTIONARY_ID)).status == "installed"
        assert (await read_word("今日", ja)).spans[0].reading == "こんにち"
        assert service.lookup("같이", ko) is korean
        assert settings.canonical.intent.readings == enabled
    finally:
        await app.stop()
