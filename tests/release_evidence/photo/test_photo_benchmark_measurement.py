from __future__ import annotations

import base64
import hashlib
import json
import time
from pathlib import Path

import pytest
from PIL import Image

from benchmarks.photo.__main__ import main as cli_main
from benchmarks.photo.__main__ import parser as cli_parser
from benchmarks.photo.capture import Ledger, capture_round
from benchmarks.photo.common import (
    estimate_cost,
    ledger_budget,
    normalize_pricing,
    percentile_or_none,
    prepare_capture_photo,
    prepared_jpeg_sha256,
    sha256_file,
    sum_tokens,
    usage_tokens,
    working_size,
    write_json,
)
from benchmarks.photo.parse import parse_round
from benchmarks.photo.select import select_round
from puripuly_heart.core.photo.protocol import (
    PhotoRequestSent,
    PhotoStreamCompleted,
    PhotoTextDelta,
)


def _synthetic_pricing() -> dict:
    return {
        "date": "2026-12-19",
        "currency": "USD",
        "models": {
            "gemini-helium": {
                "input_per_million": 2.0,
                "cached_input_per_million": 0.25,
                "output_per_million": 4.0,
            },
            "gpt-6-luna": {
                "input_per_million": 0.2,
                "cached_input_per_million": 0.02,
                "cache_write_per_million": 0.25,
                "output_per_million": 0.4,
            },
        },
    }


def _write_photo(path: Path, size: tuple[int, int] = (32, 18), color=(10, 20, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def _selected_case(case_id: str, source: Path, width: int = 32, height: int = 18) -> dict:
    return {
        "id": case_id,
        "set": "core",
        "type": "poster-event",
        "source_language": "ja",
        "target_language": "ko",
        "orientation": "landscape" if width >= height else "portrait",
        "width": width,
        "height": height,
        "sha256": sha256_file(source),
        "path": str(source),
        "working_size": working_size(width, height),
        "focus": None,
    }


def _write_round(
    round_dir: Path,
    *,
    cases: list[dict],
    study: dict,
) -> None:
    round_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        round_dir / "selection.json",
        {
            "manifest_version": 1,
            "selected": cases,
            "counts": {
                "total": len(cases),
                "by_set": {"core": len(cases)},
                "by_type": {"poster-event": len(cases)},
                "by_target_language": {"ko": len(cases)},
            },
        },
    )
    write_json(round_dir / "study.json", study)


def _ledger_entries(round_dir: Path, keys: list[tuple[str, str]]) -> None:
    ledger = Ledger(round_dir / "capture" / "ledger.jsonl", len(keys))
    for arm, case in keys:
        request_id = ledger.reserve(arm, case)
        ledger.finish(request_id, arm, case, status="completed")


def _raw(
    arm: str,
    case: str,
    *,
    deltas: list[dict] | None = None,
    usage: dict | None = None,
    status: str = "completed",
    error_code: str | None = None,
    sent_t: float = 1000.0,
    finished_t: float = 1004.0,
    digest: str | None = "a" * 64,
    provider: str = "gemini",
    requested_model: str = "gemini-helium",
) -> dict:
    raw = {
        "arm": arm,
        "case": case,
        "provider": provider,
        "requested_model": requested_model,
        "target_language": "ko",
        "google": provider == "gemini",
        "coordinates": None,
        "sent_t": sent_t,
        "finished_t": finished_t,
        "status": status,
        "error_code": error_code,
        "usage": usage if usage is not None else {},
        "model": requested_model,
        "deltas": deltas if deltas is not None else [],
    }
    if digest is not None:
        raw["send_jpeg_sha256"] = digest
        raw["send_size"] = [1280, 720]
    return raw


def test_usage_tokens_and_cost_cover_thinking_cache_and_cache_writes():
    pricing = _synthetic_pricing()
    gemini_usage = {
        "promptTokenCount": 1000,
        "cachedContentTokenCount": 200,
        "candidatesTokenCount": 100,
        "thoughtsTokenCount": 50,
        "totalTokenCount": 1150,
    }
    tokens = usage_tokens(gemini_usage, "gemini")
    assert tokens == {
        "input_tokens": 1000,
        "output_tokens": 100,
        "thinking_tokens": 50,
        "cached_tokens": 200,
        "cache_write_tokens": 0,
        "total_tokens": 1150,
    }
    cost, status = estimate_cost(
        gemini_usage, provider="gemini", model="gemini-helium", pricing=pricing
    )
    assert status == "ok"
    assert cost == pytest.approx((800 * 2.0 + 200 * 0.25 + 150 * 4.0) / 1_000_000)

    openai_usage = {
        "input_tokens": 1000,
        "output_tokens": 100,
        "total_tokens": 1100,
        "input_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 100},
        "output_tokens_details": {"reasoning_tokens": 30},
    }
    tokens = usage_tokens(openai_usage, "openai")
    assert tokens == {
        "input_tokens": 1000,
        "output_tokens": 100,
        "thinking_tokens": 30,
        "cached_tokens": 200,
        "cache_write_tokens": 100,
        "total_tokens": 1100,
    }
    cost, status = estimate_cost(
        openai_usage, provider="openai", model="gpt-6-luna", pricing=pricing
    )
    assert status == "ok"
    assert cost == pytest.approx((700 * 0.2 + 200 * 0.02 + 100 * 0.25 + 100 * 0.4) / 1_000_000)

    missing_cache_rate = {
        "date": "2026-12-19",
        "currency": "USD",
        "models": {"gemini-helium": {"input_per_million": 2.0, "output_per_million": 4.0}},
    }
    assert estimate_cost(
        {
            "promptTokenCount": 100,
            "cachedContentTokenCount": 10,
            "candidatesTokenCount": 5,
        },
        provider="gemini",
        model="gemini-helium",
        pricing=missing_cache_rate,
    ) == (None, "rate_missing")
    cache_write_usage = {
        "input_tokens": 100,
        "output_tokens": 10,
        "input_tokens_details": {"cache_write_tokens": 20},
    }
    cost, status = estimate_cost(
        cache_write_usage, provider="openai", model="gpt-6-luna", pricing=missing_cache_rate
    )
    assert status == "rate_missing"
    assert cost is None
    no_optional_rates = {
        "date": "2026-12-19",
        "currency": "USD",
        "models": {"gpt-6-luna": {"input_per_million": 1.0, "output_per_million": 2.0}},
    }
    cost, status = estimate_cost(
        {"input_tokens": 100, "output_tokens": 10},
        provider="openai",
        model="gpt-6-luna",
        pricing=no_optional_rates,
    )
    assert status == "ok"
    assert cost == pytest.approx((100 * 1.0 + 10 * 2.0) / 1_000_000)

    assert usage_tokens({}, "gemini") == {key: None for key in usage_tokens({}).keys()}
    assert estimate_cost({}, provider="gemini", model="gemini-helium", pricing=pricing) == (
        None,
        "usage_missing",
    )
    invalid_usage = {
        "input_tokens": 10,
        "output_tokens": 5,
        "input_tokens_details": {"cached_tokens": 20},
    }
    assert estimate_cost(invalid_usage, provider="openai", model="gpt-6-luna", pricing=pricing) == (
        None,
        "usage_invalid",
    )
    assert estimate_cost(
        {
            "promptTokenCount": 100,
            "candidatesTokenCount": 5,
            "thoughtsTokenCount": 10,
        },
        provider="gemini",
        model="gemini-helium",
        pricing=None,
    ) == (None, "rate_missing")
    assert usage_tokens(
        {"promptTokenCount": 100, "candidatesTokenCount": 5, "thoughtsTokenCount": -1},
        "gemini",
    ) == {key: None for key in usage_tokens({}).keys()}

    summed = sum_tokens(
        [
            usage_tokens(openai_usage, "openai"),
            usage_tokens(gemini_usage, "gemini"),
            usage_tokens({}, "gemini"),
        ]
    )
    assert summed["cases"] == 2
    assert summed["missing_cases"] == 1
    assert summed["input_tokens"] == 2000
    assert summed["output_tokens"] == 200
    assert summed["thinking_tokens"] == 80
    assert summed["cached_tokens"] == 400
    assert summed["cache_write_tokens"] == 100
    assert summed["total_tokens"] == 2250


def test_select_freezes_pricing_and_gemini_options(tmp_path):
    source = tmp_path / "data" / "C001.png"
    _write_photo(source)
    manifest = tmp_path / "data" / "manifest.json"
    write_json(
        manifest,
        {
            "version": 1,
            "photos": [
                {
                    "id": "C001",
                    "file": "C001.png",
                    "set": "core",
                    "type": "poster-event",
                    "source_language": "ja",
                    "target_language": "ko",
                    "width": 32,
                    "height": 18,
                    "sha256": sha256_file(source),
                }
            ],
        },
    )
    study = {
        "manifest": str(manifest),
        "selection": {"sets": ["core"]},
        "pricing": _synthetic_pricing(),
        "arms": {
            "helium-low": {
                "provider": "gemini",
                "model": "gemini-helium",
                "thinking_level": "low",
                "media_resolution": "MEDIA_RESOLUTION_ULTRA_HIGH",
                "prompt": {"layout": True, "font": False},
            },
            "luna": {"provider": "openai", "model": "gpt-6-luna"},
        },
        "variants": {"v": {"renderer": "dummy.exe", "blocks": "helium-low"}},
        "baseline": "v",
    }
    round_dir = tmp_path / "round"
    summary = select_round(round_dir, manifest_path=manifest, study=study, study_base=tmp_path)
    assert summary["total"] == 1
    frozen = json.loads((round_dir / "study.json").read_text(encoding="utf-8"))
    assert frozen["pricing"]["date"] == "2026-12-19"
    assert frozen["pricing"]["currency"] == "USD"
    assert frozen["pricing"]["models"]["gemini-helium"]["cached_input_per_million"] == 0.25
    assert frozen["arms"]["helium-low"]["thinking_level"] == "low"
    assert frozen["arms"]["helium-low"]["media_resolution"] == "MEDIA_RESOLUTION_ULTRA_HIGH"
    assert frozen["arms"]["helium-low"]["prompt"] == {"layout": True, "font": False}
    assert frozen["arms"]["luna"]["provider"] == "openai"
    selection_summary = json.loads(
        (round_dir / "selection-summary.json").read_text(encoding="utf-8")
    )
    assert selection_summary == {
        "total": 1,
        "by_set": {"core": 1},
        "by_type": {"poster-event": 1},
        "by_target_language": {"ko": 1},
    }

    bad_arms = [
        {"provider": "gemini", "prompt": {"profile": "typo"}},
        {"provider": "openai", "prompt": {"profile": "design", "layout": False}},
        {"provider": "luna", "prompt": {"profile": "focus"}},
        {"provider": "openai", "prompt": {"profile": "contour"}},
        {"provider": "gemini", "thinking_level": "high"},
        {"provider": "gemini", "thinking_level": "minimal", "media_resolution": "high"},
        {"provider": "openai", "model": "gpt-6-luna", "thinking_level": "minimal"},
        {"provider": "openai", "model": "gpt-6-luna", "media_resolution": "MEDIA_RESOLUTION_HIGH"},
    ]
    for index, arm in enumerate(bad_arms):
        target = tmp_path / f"bad-arm-{index}"
        with pytest.raises(ValueError):
            select_round(
                target,
                manifest_path=manifest,
                study={"manifest": str(manifest), "arms": {"arm": arm}},
                study_base=tmp_path,
            )
        assert not target.exists()

    bad_pricings = [
        {"models": {"gemini-helium": {"input_per_million": 1, "output_per_million": 1}}},
        {
            "date": "2026-12-19",
            "currency": "EUR",
            "models": {"gemini-helium": {"input_per_million": 1, "output_per_million": 1}},
        },
        {
            "date": "not-a-date",
            "models": {"gemini-helium": {"input_per_million": 1, "output_per_million": 1}},
        },
        {
            "date": "2026-12-19",
            "models": {"gemini-helium": {"input_per_million": -1, "output_per_million": 1}},
        },
        {
            "date": "2026-12-19",
            "models": {"gemini-helium": {"input_per_million": 1}},
        },
        {
            "date": "2026-12-19",
            "models": {"gemini-helium": {"input_per_million": 1, "output_per_million": 1, "x": 2}},
        },
    ]
    for index, pricing in enumerate(bad_pricings):
        target = tmp_path / f"bad-pricing-{index}"
        with pytest.raises(ValueError):
            select_round(
                target,
                manifest_path=manifest,
                study={
                    "manifest": str(manifest),
                    "pricing": pricing,
                    "arms": {"arm": {"provider": "gemini"}},
                },
                study_base=tmp_path,
            )
        assert not target.exists()

    assert normalize_pricing(None) is None


class _FakeStore:
    def __init__(self, **values: str) -> None:
        self.values = values

    def get(self, key: str) -> str | None:
        return self.values.get(key)


class _FakeGoogleConnection:
    instances: list["_FakeGoogleConnection"] = []
    images: list[str] = []

    def __init__(
        self,
        api_key: str,
        *,
        model: str,
        layout: bool = True,
        font: bool = True,
        thinking_level: str | None = None,
        media_resolution: str | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.google = True
        self.connect_ms = 1.0
        self.layout = layout
        self.font = font
        self.thinking_level = thinking_level
        self.media_resolution = media_resolution
        type(self).instances.append(self)

    async def preopen(self) -> None:
        return None

    async def stream(self, image, target_language):
        type(self).images.append(image.jpeg_base64)
        yield PhotoRequestSent(time.monotonic(), None)
        yield PhotoTextDelta(
            '{"blocks":[{"box_2d":[100,100,400,400],"source":"Hello","translation":"안녕"}]}'
        )
        yield PhotoStreamCompleted(
            {
                "promptTokenCount": 1000,
                "candidatesTokenCount": 100,
                "thoughtsTokenCount": 50,
            },
            self.model,
        )

    async def close(self) -> None:
        return None


def _reset_fake() -> None:
    _FakeGoogleConnection.instances = []
    _FakeGoogleConnection.images = []


def _capture_study(*arm_names: str) -> dict:
    options = {
        "helium-minimal": ("minimal", "MEDIA_RESOLUTION_ULTRA_HIGH"),
        "helium-low": ("low", "MEDIA_RESOLUTION_ULTRA_HIGH"),
        "helium-medium": ("medium", "MEDIA_RESOLUTION_HIGH"),
    }
    arms = {}
    for name in arm_names:
        thinking_level, media_resolution = options[name]
        arms[name] = {
            "provider": "gemini",
            "model": "gemini-helium",
            "thinking_level": thinking_level,
            "media_resolution": media_resolution,
            "prompt": {"layout": True, "font": True},
        }
    return {
        "pricing": _synthetic_pricing(),
        "arms": arms,
        "variants": {"v": {"renderer": "dummy.exe", "blocks": next(iter(arms))}},
        "baseline": "v",
    }


def _prepare_capture_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, arm_names: tuple[str, ...]
):
    source = tmp_path / name / "C001.png"
    _write_photo(source)
    round_dir = tmp_path / name / "round"
    _write_round(
        round_dir,
        cases=[_selected_case("C001", source)],
        study=_capture_study(*arm_names),
    )
    store = _FakeStore(gemini_api_key="store-key", openai_api_key="store-openai-key")
    monkeypatch.setattr("benchmarks.photo.capture._app_access", lambda: (store, object()))
    _reset_fake()
    monkeypatch.setattr("benchmarks.photo.capture.GooglePhotoConnection", _FakeGoogleConnection)
    return round_dir, source


def test_capture_uses_env_key_validates_options_and_shares_jpeg(tmp_path, monkeypatch):
    round_dir, source = _prepare_capture_round(
        tmp_path,
        monkeypatch,
        "capture",
        ("helium-minimal", "helium-low", "helium-medium"),
    )
    monkeypatch.setenv("TEST_PAID_GEMINI_KEY", "env-gemini-key")
    summary = capture_round(
        round_dir,
        max_requests=2,
        arms=["helium-minimal", "helium-low"],
        gemini_key_env="TEST_PAID_GEMINI_KEY",
    )
    assert summary["requests_sent"] == 2
    assert summary["completed"] == 2
    assert summary["failed"] == 0
    assert summary["ledger_requests"] == 2
    assert summary["max_requests"] == 2
    budget = summary["budget"]
    assert budget["requests"] == 2
    assert budget["unknown_requests"] == 0
    assert budget["estimated_spend_usd"] == pytest.approx(2 * 2600 / 1_000_000)
    assert budget["pricing_date"] == "2026-12-19"
    assert budget["max_requests"] == 2
    assert budget["remaining_requests"] == 0
    assert budget["within_budget"] is True
    assert set(budget["by_arm"]) == {"helium-minimal", "helium-low"}

    assert len(_FakeGoogleConnection.instances) == 2
    instances = _FakeGoogleConnection.instances
    assert [instance.api_key for instance in instances] == [
        "env-gemini-key",
        "env-gemini-key",
    ]
    assert [instance.thinking_level for instance in instances] == ["minimal", "low"]
    assert [instance.media_resolution for instance in instances] == [
        "MEDIA_RESOLUTION_ULTRA_HIGH",
        "MEDIA_RESOLUTION_ULTRA_HIGH",
    ]
    assert all(instance.model == "gemini-helium" for instance in instances)
    expected_jpeg = prepare_capture_photo(source, 32, 18)
    expected_digest = prepared_jpeg_sha256(expected_jpeg)
    assert _FakeGoogleConnection.images == [
        expected_jpeg.jpeg_base64,
        expected_jpeg.jpeg_base64,
    ]
    raws = []
    for arm in ("helium-minimal", "helium-low"):
        raw_path = round_dir / "capture" / "arms" / arm / "C001.json"
        text = raw_path.read_text(encoding="utf-8")
        assert "env-gemini-key" not in text
        assert "store-key" not in text
        raw = json.loads(text)
        assert raw["send_jpeg_sha256"] == expected_digest
        assert raw["send_size"] == [1280, 720]
        raws.append(raw)
    assert (
        hashlib.sha256(base64.b64decode(expected_jpeg.jpeg_base64, validate=True)).hexdigest()
        == expected_digest
    )
    assert raws[0]["send_jpeg_sha256"] == raws[1]["send_jpeg_sha256"]

    first_raw_path = round_dir / "capture" / "arms" / "helium-minimal" / "C001.json"
    tampered = json.loads(first_raw_path.read_text(encoding="utf-8"))
    tampered["send_jpeg_sha256"] = "0" * 64
    write_json(first_raw_path, tampered)
    with pytest.raises(ValueError, match="send JPEG digest changed"):
        capture_round(
            round_dir,
            max_requests=3,
            arms=["helium-medium"],
            gemini_key_env="TEST_PAID_GEMINI_KEY",
        )
    assert Ledger(round_dir / "capture" / "ledger.jsonl", 3).count() == 2
    assert not (round_dir / "capture" / "arms" / "helium-medium" / "C001.json").exists()


def test_capture_rejects_invalid_options_and_missing_env_before_spending(tmp_path, monkeypatch):
    source = tmp_path / "invalid" / "C001.png"
    _write_photo(source)
    store = _FakeStore(gemini_api_key="store-key")
    monkeypatch.setattr("benchmarks.photo.capture._app_access", lambda: (store, object()))
    _reset_fake()
    monkeypatch.setattr("benchmarks.photo.capture.GooglePhotoConnection", _FakeGoogleConnection)
    monkeypatch.delenv("MISSING_PAID_GEMINI_KEY", raising=False)
    monkeypatch.setenv("EMPTY_PAID_GEMINI_KEY", "   ")

    invalid_studies = [
        (
            "bad-thinking",
            {"arms": {"arm": {"provider": "gemini", "thinking_level": "high"}}},
        ),
        (
            "bad-media",
            {
                "arms": {
                    "arm": {
                        "provider": "gemini",
                        "media_resolution": "MEDIA_RESOLUTION_ULTRA_HIGH ",
                    }
                }
            },
        ),
    ]
    for name, study in invalid_studies:
        round_dir = tmp_path / name
        _write_round(
            round_dir,
            cases=[_selected_case("C001", source)],
            study=study,
        )
        with pytest.raises(ValueError):
            capture_round(round_dir, max_requests=1)
        assert not (round_dir / "capture" / "ledger.jsonl").exists()
        assert _FakeGoogleConnection.instances == []

    for name, env_name in (
        ("missing-env", "MISSING_PAID_GEMINI_KEY"),
        ("empty-env", "EMPTY_PAID_GEMINI_KEY"),
        ("bad-env-name", " "),
    ):
        round_dir = tmp_path / name
        _write_round(
            round_dir,
            cases=[_selected_case("C001", source)],
            study=_capture_study("helium-minimal"),
        )
        with pytest.raises(ValueError):
            capture_round(round_dir, max_requests=1, gemini_key_env=env_name)
        assert not (round_dir / "capture" / "ledger.jsonl").exists()
        assert _FakeGoogleConnection.instances == []

    openai_round = tmp_path / "openai-missing-env"
    _write_round(
        openai_round,
        cases=[_selected_case("C001", source)],
        study={"arms": {"luna": {"provider": "openai", "model": "gpt-6-luna"}}},
    )
    with pytest.raises(ValueError):
        capture_round(openai_round, max_requests=1, openai_key_env="MISSING_PAID_OPENAI_KEY")
    assert not (openai_round / "capture" / "ledger.jsonl").exists()


def test_capture_uses_openai_env_key(tmp_path, monkeypatch):
    source = tmp_path / "openai" / "C001.png"
    _write_photo(source)
    round_dir = tmp_path / "openai" / "round"
    _write_round(
        round_dir,
        cases=[_selected_case("C001", source)],
        study={
            "pricing": _synthetic_pricing(),
            "arms": {
                "luna": {
                    "provider": "openai",
                    "model": "gpt-6-luna",
                    "prompt": {"layout": True, "font": True},
                }
            },
        },
    )
    store = _FakeStore(openai_api_key="store-openai-key")
    monkeypatch.setattr("benchmarks.photo.capture._app_access", lambda: (store, object()))
    monkeypatch.setenv("TEST_PAID_OPENAI_KEY", "env-openai-key")

    class FakeOpenAIConnection:
        instances: list["FakeOpenAIConnection"] = []

        def __init__(self, api_key, *, layout=True, font=True):
            self.api_key = api_key
            self.model = "gpt-6-luna"
            self.google = False
            self.connect_ms = 1.0
            type(self).instances.append(self)

        async def preopen(self):
            return None

        async def stream(self, image, target_language):
            yield PhotoRequestSent(time.monotonic(), None)
            yield PhotoTextDelta('{"blocks":[]}')
            yield PhotoStreamCompleted(
                {
                    "input_tokens": 1000,
                    "output_tokens": 100,
                    "input_tokens_details": {
                        "cached_tokens": 200,
                        "cache_write_tokens": 100,
                    },
                    "output_tokens_details": {"reasoning_tokens": 30},
                },
                self.model,
            )

        async def close(self):
            return None

    monkeypatch.setattr("benchmarks.photo.capture.OpenAIPhotoConnection", FakeOpenAIConnection)
    summary = capture_round(round_dir, max_requests=1, openai_key_env="TEST_PAID_OPENAI_KEY")
    assert summary["completed"] == 1
    assert FakeOpenAIConnection.instances[0].api_key == "env-openai-key"
    raw_path = round_dir / "capture" / "arms" / "luna" / "C001.json"
    raw_text = raw_path.read_text(encoding="utf-8")
    assert "env-openai-key" not in raw_text
    assert "store-openai-key" not in raw_text
    assert summary["budget"]["unknown_requests"] == 0
    assert summary["budget"]["estimated_spend_usd"] == pytest.approx(
        (700 * 0.2 + 200 * 0.02 + 100 * 0.25 + 100 * 0.4) / 1_000_000
    )


def test_capture_cli_key_env_options(monkeypatch, capsys):
    args = cli_parser().parse_args(
        [
            "capture",
            "--round",
            "round",
            "--max-requests",
            "2",
            "--gemini-key-env",
            "GEMINI_KEY",
            "--openai-key-env",
            "OPENAI_KEY",
        ]
    )
    assert args.gemini_key_env == "GEMINI_KEY"
    assert args.openai_key_env == "OPENAI_KEY"
    recorded = {}

    def fake_capture(round_dir, **kwargs):
        recorded.update(kwargs)
        return {
            "failed": 0,
            "cancelled_requests": 0,
            "cancelled": False,
        }

    monkeypatch.setattr("benchmarks.photo.__main__.capture_round", fake_capture)
    assert (
        cli_main(
            [
                "capture",
                "--round",
                "round",
                "--max-requests",
                "2",
                "--gemini-key-env",
                "GEMINI_KEY",
                "--openai-key-env",
                "OPENAI_KEY",
            ]
        )
        == 0
    )
    assert recorded == {
        "max_requests": 2,
        "arms": None,
        "case_ids": None,
        "gemini_key_env": "GEMINI_KEY",
        "openai_key_env": "OPENAI_KEY",
    }


def test_parse_reports_first_valid_block_p90_costs_and_ledger_unknowns(tmp_path):
    source1 = tmp_path / "data" / "C001.png"
    source2 = tmp_path / "data" / "C002.png"
    source1.parent.mkdir(parents=True, exist_ok=True)
    source1.write_bytes(b"synthetic-source-1")
    source2.write_bytes(b"synthetic-source-2")
    round_dir = tmp_path / "round"
    _write_round(
        round_dir,
        cases=[
            _selected_case("C001", source1),
            _selected_case("C002", source2),
        ],
        study={
            "pricing": _synthetic_pricing(),
            "arms": {
                "arm": {
                    "provider": "gemini",
                    "model": "gemini-helium",
                    "thinking_level": "medium",
                    "media_resolution": "MEDIA_RESOLUTION_ULTRA_HIGH",
                }
            },
        },
    )
    first_block = '{"blocks":[{"box_2d":[100,100,400,400],"source":"Hello","translation":""},'
    second_block = '{"box_2d":[200,200,600,600],"source":"World","translation":"월드"}]}'
    valid_usage = {
        "promptTokenCount": 1000,
        "cachedContentTokenCount": 200,
        "candidatesTokenCount": 100,
        "thoughtsTokenCount": 50,
        "totalTokenCount": 1150,
    }
    write_json(
        round_dir / "capture" / "arms" / "arm" / "C001.json",
        _raw(
            "arm",
            "C001",
            sent_t=1000.0,
            finished_t=1004.0,
            usage=valid_usage,
            deltas=[
                {"t": 1001.0, "text": first_block},
                {"t": 1003.0, "text": second_block},
            ],
        ),
    )
    write_json(
        round_dir / "capture" / "arms" / "arm" / "C002.json",
        _raw(
            "arm",
            "C002",
            status="failed",
            error_code="photo_stream_incomplete",
            sent_t=2000.0,
            finished_t=2002.0,
            usage={},
            deltas=[],
        ),
    )
    _ledger_entries(round_dir, [("arm", "C001"), ("arm", "C002")])
    write_json(
        round_dir / "capture" / "summary.json",
        {
            "requests_sent": 2,
            "cancelled": False,
            "completed": 1,
            "failed": 1,
            "cancelled_requests": 0,
            "ledger_requests": 2,
            "max_requests": 2,
        },
    )

    parsed = parse_round(round_dir)
    assert parsed["ledger"]["unchanged"] is True
    assert parsed["image_consistency"] == {
        "cases": 2,
        "verified": 2,
        "unverified": 0,
        "mismatched": 0,
    }
    assert parsed["pricing"]["date"] == "2026-12-19"
    assert parsed["budget"]["requests"] == 2
    assert parsed["budget"]["known_spend_usd"] == pytest.approx(2250 / 1_000_000)
    assert parsed["budget"]["unknown_requests"] == 1
    assert parsed["budget"]["estimated_spend_usd"] is None
    assert parsed["budget"]["max_requests"] == 2
    assert parsed["budget"]["remaining_requests"] == 0
    assert parsed["budget"]["within_budget"] is True
    assert parsed["budget"]["by_arm"]["arm"] == {
        "requests": 2,
        "known_spend_usd": pytest.approx(2250 / 1_000_000),
        "unknown_requests": 1,
        "estimated_spend_usd": None,
    }
    arm = parsed["arms"]["arm"]
    assert arm["cases_total"] == 2
    assert arm["sent_cases"] == 2
    assert arm["parse_valid"] == 1
    assert arm["parse_invalid"] == 1
    assert arm["status"] == {"completed": 1, "failed": 1}
    assert arm["tokens"]["input_tokens"] == 1000
    assert arm["tokens"]["output_tokens"] == 100
    assert arm["tokens"]["thinking_tokens"] == 50
    assert arm["tokens"]["cached_tokens"] == 200
    assert arm["tokens"]["cache_write_tokens"] == 0
    assert arm["tokens"]["total_tokens"] == 1150
    assert arm["tokens"]["cases"] == 1
    assert arm["tokens"]["missing_cases"] == 1
    assert arm["cost"]["cases_total"] == 2
    assert arm["cost"]["cases_known"] == 1
    assert arm["cost"]["cases_unknown"] == 1
    assert arm["cost"]["known_usd"] == pytest.approx(2250 / 1_000_000)
    assert arm["cost"]["usd"] is None
    assert arm["cost"]["usd_per_photo"] is None
    assert arm["cost"]["known_usd_per_photo"] == pytest.approx(2250 / 1_000_000)
    assert arm["cost"]["pricing_date"] == "2026-12-19"
    assert arm["cost"]["status"] == {"ok": 1, "usage_missing": 1}
    timing = arm["timing_ms"]
    assert timing["first_delta_p50"] == pytest.approx(1000.0)
    assert timing["first_delta_p90"] == pytest.approx(1000.0)
    assert timing["time_to_first_block_p50"] == pytest.approx(3000.0)
    assert timing["time_to_first_block_p90"] == pytest.approx(3000.0)
    assert timing["terminal_p50"] == pytest.approx(3000.0)
    assert timing["terminal_p90"] == pytest.approx(3800.0)
    assert timing["time_to_first_block_median"] == pytest.approx(3000.0)

    results = json.loads((round_dir / "parse" / "results.json").read_text(encoding="utf-8"))
    first_case = results["arms"]["arm"]["cases"]["C001"]
    failed_case = results["arms"]["arm"]["cases"]["C002"]
    assert first_case["first_delta_ms"] == pytest.approx(1000.0)
    assert first_case["time_to_first_block_ms"] == pytest.approx(3000.0)
    assert first_case["terminal_ms"] == pytest.approx(4000.0)
    assert first_case["cost_usd"] == pytest.approx(2250 / 1_000_000)
    assert first_case["cost_status"] == "ok"
    assert first_case["parse_valid"] is True
    assert failed_case["parse_valid"] is False
    assert failed_case["time_to_first_block_ms"] is None
    assert failed_case["terminal_ms"] == pytest.approx(2000.0)
    assert failed_case["cost_usd"] is None
    assert failed_case["cost_status"] == "usage_missing"

    assert percentile_or_none([None, 5, 1, 3], 0.9) == pytest.approx(4.6)


def test_parse_rejects_mismatched_send_images_and_supports_historical_rounds(tmp_path):
    source = tmp_path / "data" / "C001.png"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"synthetic-source")
    case = _selected_case("C001", source)

    mismatch_dir = tmp_path / "mismatch"
    _write_round(
        mismatch_dir,
        cases=[case],
        study={
            "arms": {
                "one": {"provider": "gemini"},
                "two": {"provider": "gemini"},
            }
        },
    )
    for arm, digest in (("one", "a" * 64), ("two", "b" * 64)):
        write_json(
            mismatch_dir / "capture" / "arms" / arm / "C001.json",
            _raw(
                arm,
                "C001",
                digest=digest,
                deltas=[
                    {
                        "t": 1001.0,
                        "text": '{"blocks":[{"box_2d":[100,100,400,400],'
                        '"source":"Hello","translation":"안녕"}]}',
                    }
                ],
            ),
        )
    _ledger_entries(mismatch_dir, [("one", "C001"), ("two", "C001")])
    with pytest.raises(ValueError, match="send image mismatch"):
        parse_round(mismatch_dir)
    assert not (mismatch_dir / "parse").exists()

    legacy_dir = tmp_path / "legacy"
    _write_round(
        legacy_dir,
        cases=[case],
        study={"arms": {"arm": {"provider": "gemini", "prompt": {"layout": True}}}},
    )
    legacy_raw = _raw(
        "arm",
        "C001",
        digest=None,
        requested_model="gemini-3.5-flash-lite",
        usage={"promptTokenCount": 10, "candidatesTokenCount": 20},
        deltas=[
            {
                "t": 1002.0,
                "text": '{"blocks":[{"box_2d":[100,100,400,400],'
                '"source":"Hello","translation":"안녕"}]}',
            }
        ],
    )
    write_json(legacy_dir / "capture" / "arms" / "arm" / "C001.json", legacy_raw)
    _ledger_entries(legacy_dir, [("arm", "C001")])
    parsed = parse_round(legacy_dir)
    assert parsed["image_consistency"] == {
        "cases": 1,
        "verified": 0,
        "unverified": 1,
        "mismatched": 0,
    }
    assert parsed["pricing"] is None
    assert parsed["budget"]["unknown_requests"] == 1
    assert parsed["budget"]["estimated_spend_usd"] is None
    arm = parsed["arms"]["arm"]
    assert arm["parse_valid"] == 1
    assert arm["tokens"]["input_tokens"] == 10
    assert arm["tokens"]["output_tokens"] == 20
    assert arm["tokens"]["thinking_tokens"] == 0
    assert arm["tokens"]["total_tokens"] == 30
    assert arm["cost"]["usd"] is None
    assert arm["cost"]["status"] == {"rate_missing": 1}
    assert arm["timing_ms"]["terminal_p90"] == pytest.approx(4000.0)
    assert parsed["ledger"]["unchanged"] is True


def test_ledger_budget_counts_missing_and_unpriced_starts(tmp_path):
    round_dir = tmp_path / "round"
    round_dir.mkdir()
    study = {"pricing": _synthetic_pricing()}
    write_json(
        round_dir / "capture" / "arms" / "one" / "C001.json",
        _raw(
            "one",
            "C001",
            usage={
                "promptTokenCount": 1000,
                "cachedContentTokenCount": 200,
                "candidatesTokenCount": 100,
                "thoughtsTokenCount": 50,
            },
        ),
    )
    write_json(
        round_dir / "capture" / "arms" / "two" / "C001.json",
        _raw("two", "C001", status="failed", usage={}),
    )
    _ledger_entries(
        round_dir,
        [("one", "C001"), ("one", "C002"), ("two", "C001")],
    )
    budget = ledger_budget(round_dir, study, max_requests=5)
    assert budget["requests"] == 3
    assert budget["known_spend_usd"] == pytest.approx(2250 / 1_000_000)
    assert budget["unknown_requests"] == 2
    assert budget["estimated_spend_usd"] is None
    assert budget["pricing_date"] == "2026-12-19"
    assert budget["max_requests"] == 5
    assert budget["remaining_requests"] == 2
    assert budget["within_budget"] is True
    assert budget["by_arm"]["one"]["requests"] == 2
    assert budget["by_arm"]["one"]["unknown_requests"] == 1
    assert budget["by_arm"]["one"]["estimated_spend_usd"] is None
    assert budget["by_arm"]["one"]["known_spend_usd"] == pytest.approx(2250 / 1_000_000)
    assert budget["by_arm"]["two"]["unknown_requests"] == 1
    assert budget["by_arm"]["two"]["estimated_spend_usd"] is None
    assert budget["by_arm"]["two"]["known_spend_usd"] == 0.0
