import subprocess

import pytest

from scripts.ci.impact import APP, CORE, JOBS, changed_paths, plan, require_success


def test_document_extension_is_not_a_reason_to_skip_product_inputs():
    assert plan(["README.md", "docs/readme/README.ko.md"]) == (set(), {})
    jobs, _ = plan(["services/agent-relay/prompts/agent/guide.md"])
    assert jobs == {"broker-ci"}
    for path in (
        APP + "data/prompts/translation_prompt.md",
        "docs/http-extensions/examples/mymemory.json",
    ):
        jobs, groups = plan([path])
        assert "core-tests" in jobs
        assert "puripuly-translation" in groups["talk"]


def test_a_service_change_that_also_changes_the_desktop_contract():
    jobs, groups = plan(["services/broker/src/index.ts", "services/agent-relay/src/app-tools.ts"])
    assert {"broker-ci", "core-tests"} <= jobs
    assert "puripuly-puri" in groups["accounts"]
    assert "puripuly-control" in groups["control"]
    assert "puripuly-heart-core" in groups["rest"]
    assert "speech" not in groups


@pytest.mark.parametrize(
    "path",
    [
        CORE + "crates/messages/src/lib.rs",
        "protocol/values/messages/renderer.json",
        APP + "data/i18n/ko.json",
    ],
)
def test_inputs_shared_across_the_language_boundary(path):
    jobs, _ = plan([path])
    assert {"core-tests", "flutter-client", "tooling", "native-overlay"} <= jobs


def test_shared_model_metadata_checks_the_core_and_the_worker():
    jobs, groups = plan([CORE + "crates/base/src/tinyasr.rs"])
    assert {"core-tests", "native-overlay"} <= jobs
    assert "puripuly-local" in groups["speech"]


def test_unknown_change_cannot_be_hidden_by_a_recognized_one():
    jobs, groups = plan(["services/broker/src/index.ts", "unknown-input"])
    assert jobs == JOBS
    assert "puripuly-speech" in groups["audio"]
    assert "puripuly-link" in groups["links"]


def test_rename_out_of_product_tree_and_untracked_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        subprocess.run(["git", *args], check=True)

    git("init", "-q")
    original = tmp_path / "services/broker/example.ts"
    original.parent.mkdir(parents=True)
    original.write_text("example")
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    git("mv", str(original.relative_to(tmp_path)), "README.md")
    (tmp_path / "installer.iss").write_text("new")
    paths = changed_paths("HEAD", pull_request=False)
    assert plan(paths)[0] >= {"broker-ci", "tooling"}


@pytest.mark.parametrize("job", ["plan", "core-tests", "flutter-client"])
@pytest.mark.parametrize("result", ["failure", "cancelled", "skipped"])
def test_selected_jobs_cannot_be_missing_or_skipped(job, result):
    selected = {"core-tests", "flutter-client"}
    results = {name: "skipped" for name in JOBS}
    results.update({name: "success" for name in selected | {"plan"}})
    require_success(selected, results)
    results[job] = result
    with pytest.raises(SystemExit):
        require_success(selected, results)
    del results[job]
    with pytest.raises(SystemExit):
        require_success(selected, results)
