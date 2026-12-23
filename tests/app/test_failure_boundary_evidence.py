from __future__ import annotations

import errno
import json
from types import SimpleNamespace

import pytest


def test_localization_recovery_retains_resource_and_format_failures_without_params(
    monkeypatch, tmp_path
):
    from puripuly_heart.core import i18n

    (tmp_path / "en.json").write_text(json.dumps({"greeting": "Hello {name}"}), encoding="utf-8")
    (tmp_path / "ja.json").write_text("invalid private bundle content", encoding="utf-8")
    monkeypatch.setattr(i18n, "_bundles", {})
    monkeypatch.setattr(i18n, "_failures", {})
    monkeypatch.setattr(i18n, "_locale_cache", None)
    monkeypatch.setattr(i18n, "_current_locale", "ja")
    monkeypatch.setattr(
        i18n,
        "current_runtime_layout",
        lambda: SimpleNamespace(
            package_resource=lambda directory, *parts: tmp_path.joinpath(*parts)
        ),
    )
    assert i18n.t("greeting", name="Synthetic") == "Hello Synthetic"
    assert i18n.t("greeting", secret="private format value") == "Hello {name}"
    assert i18n.t_for_locale("ja", "greeting", secret="private format value") == "Hello {name}"
    failures = i18n.localization_diagnostics()
    assert [item.code for item in failures] == [
        "localization_resource_failed",
        "localization_format_failed",
    ]
    assert failures[1].fields["exception_class"] == "KeyError"
    assert "private" not in repr(failures)
    assert i18n.available_locales() == ("en", "ja")


def test_launcher_preserves_original_when_logging_close_fails(monkeypatch, tmp_path):
    from puripuly_heart import main
    from puripuly_heart.cli import host

    original = PermissionError(errno.EACCES, "private startup path")

    async def launch(*args, **kwargs):
        raise original

    def close(**kwargs):
        raise OSError(errno.EIO, "private sink path")

    monkeypatch.setattr(
        main, "configure_main_logging", lambda **kwargs: SimpleNamespace(close=close)
    )
    monkeypatch.setattr(host, "run_headless", launch)
    with pytest.raises(PermissionError) as caught:
        main.main(["--config", str(tmp_path / "settings.json"), "run-headless"])
    assert caught.value is original
    diagnostics = original.failure_diagnostics
    assert diagnostics.fields["errno"] == errno.EACCES
    assert diagnostics.causes[-1].code == "core_launcher_failed"
    assert diagnostics.causes[-1].fields["errno"] == errno.EIO
    assert "private" not in repr(diagnostics)
