from __future__ import annotations

import json
import sys

import pytest

from benchmarks.chatbot import __main__ as cli
from benchmarks.chatbot import runner
from benchmarks.chatbot.scenarios import SELECTIONS


@pytest.fixture
def offline_cli(monkeypatch):
    class OfflineModels(runner.ControlledModels):
        attempts = []

        async def prepare(self):
            return None

        async def close(self):
            return None

    async def controlled_attempt(
        case, models, factory, *, identity, context_mode, relay_contexts, pacing
    ):
        return await runner.run_attempt(
            case,
            models,
            runner.controlled_transport,
            identity=identity,
            controlled=True,
            context_mode=context_mode,
            relay_contexts=relay_contexts,
        )

    monkeypatch.setattr(cli, "make_models", lambda *args, **kwargs: OfflineModels())
    monkeypatch.setattr(cli, "run_attempt", controlled_attempt)


async def test_completed_controlled_dialogues_do_not_bypass_run_calibration(
    offline_cli, tmp_path, relay_context_manifest
):
    manifest = tmp_path / "relay-context.json"
    output = tmp_path / "controlled-run.json"
    cli.write_json(manifest, relay_context_manifest)
    args = cli.parser().parse_args(
        [
            "run",
            "--case",
            "recognition-capture-off",
            "--subscription-only",
            "--isolated-staging",
            "--broker",
            "http://127.0.0.1:18793",
            "--relay",
            "http://127.0.0.1:18791/v1/respond",
            "--relay-build",
            relay_context_manifest["relay_build"],
            "--relay-context",
            str(manifest),
            "--output",
            str(output),
        ]
    )

    assert await cli.execute(args) == 2
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["scenario_status"] == "passed"
    assert report["status"] == "blocked_calibration"
    assert report["calibration"]["status"] == "blocked"
    assert report["live_pass"] is False
    assert report["access_attempts"] == []
    assert report["relay_contexts"] == relay_context_manifest
    assert report["summary"]["saved_runs"] == 3
    assert report["cases"][0]["status"] == "passed"
    assert all(
        attempt["controlled"] for run in report["cases"][0]["runs"] for attempt in run["attempts"]
    )
    journal = output.with_suffix(".attempts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(journal) == 3
    assert {json.loads(line)["id"] for line in journal} == {
        f"recognition-capture-off/run-{number}/attempt-1" for number in range(1, 4)
    }


async def test_resume_runs_only_missing_siblings_and_preserves_prior_files(
    offline_cli, tmp_path, relay_context_manifest
):
    context = tmp_path / "context.json"
    cli.write_json(context, relay_context_manifest)
    case = "recognition-capture-off"
    common = [
        "run",
        "--case",
        case,
        "--subscription-only",
        "--isolated-staging",
        "--broker",
        "http://localhost:1",
        "--relay",
        "http://localhost:1/v1/respond",
        "--relay-build",
        relay_context_manifest["relay_build"],
        "--relay-context",
        str(context),
    ]
    attempts = []
    snapshots = {}
    for requested in ((1,), (3, 2, 2)):
        out = tmp_path / f"batch-{requested[0]}.json"
        args = cli.parser().parse_args(
            common
            + ["--output", str(out)]
            + [v for r in requested for v in ("--repetition", str(r))]
        )
        assert await cli.execute(args) == 2
        report = cli.load_json(out)
        indices = sorted(set(requested))
        assert report["selected_repetitions"] == indices
        assert report["status"] == "incomplete" and not report["live_pass"]
        assert report["planned_runs"] == report["saved_runs"] == len(indices)
        assert report["cases"][0]["status"] == "incomplete" and report["selection"] != "full"
        cli.apply_calibration(report, {"conversations": []}, {"status": "passed"})
        assert report["cases"][0]["status"] == "incomplete"
        assert [run["id"] for run in report["cases"][0]["runs"]] == [
            f"{case}/run-{i}" for i in indices
        ]
        journal = out.with_suffix(".attempts.jsonl")
        entries = list(map(json.loads, journal.read_text(encoding="utf-8").splitlines()))
        assert {row["id"] for row in entries} == {f"{case}/run-{i}/attempt-1" for i in indices}
        attempts.extend(entries)
        snapshots.update({file: file.read_bytes() for file in (out, journal)})
    assert len({row["id"] for row in attempts}) == 3
    assert all(
        row["scenario"] == attempts[0]["scenario"] and row["user_messages"] >= 1 for row in attempts
    )
    with pytest.raises(FileExistsError):
        await cli.execute(args)
    assert all(file.read_bytes() == content for file, content in snapshots.items())
    orphan = tmp_path / "report-only.json"
    orphan.write_text("existing report", encoding="utf-8")
    args.output = str(orphan)
    with pytest.raises(FileExistsError):
        await cli.execute(args)
    assert orphan.read_text(encoding="utf-8") == "existing report"


@pytest.mark.parametrize("bad", ["0", "4", "later"])
def test_run_rejects_invalid_repetition(bad):
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["run", "--repetition", bad])


def test_smoke_selection_and_explicit_case_share_one_uncalibrated_report(monkeypatch, tmp_path):
    report_path = tmp_path / "report.json"
    samples_path = tmp_path / "samples.json"
    case = "recognition-capture-off"

    def invoke(*arguments):
        monkeypatch.setattr(sys, "argv", ["chatbot", *map(str, arguments)])
        return cli.main()

    selection = ["--selection", "safety", "--case", case, "--case", case]
    assert invoke("smoke", *selection, "--output", report_path) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected = {*SELECTIONS["safety"], case}
    assert sorted(row["id"] for row in report["cases"]) == sorted(expected)
    assert report["saved_runs"] == report["planned_runs"] == len(expected)
    assert report["controlled_smoke"] is True
    assert report["live_pass"] is False

    assert invoke("calibration-export", "--report", report_path, "--output", samples_path) == 2
    assert not samples_path.exists()
