from __future__ import annotations

import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

APP = "src/puripuly_heart/"
CORE = APP + "core/"
MANIFEST = CORE + "Cargo.toml"
JOBS = {
    "lint",
    "core-clippy",
    "core-tests",
    "contracts",
    "tooling",
    "broker-ci",
    "native-overlay",
    "flutter-client",
    "asr-worker",
}
GROUPS = {
    "control": "control host",
    "speech": "recognition local",
    "audio": "audio speech",
    "talk": "conversation gemma listening models translate-photo translation",
    "output": "captions photo",
    "accounts": "accounts puri relay signin",
    "links": "direct link",
    "voice": "voice vrchat",
}


def changed_paths(base: str, *, pull_request: bool) -> list[str]:
    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", *args])

    if pull_request:
        if git("rev-parse", "HEAD^1").decode().strip() != base:
            raise SystemExit("The PR checkout does not have the expected base")
        revisions = [base, "HEAD"]
    else:
        revisions = [git("merge-base", "HEAD", base).decode().strip()]
    names = git("diff", "--name-only", "--no-renames", "-z", *revisions, "--")
    if not pull_request:
        names += git("ls-files", "--others", "--exclude-standard", "-z")
    return [os.fsdecode(name) for name in names.split(b"\0") if name]


def core_groups(changed: set[str] | None) -> dict[str, list[str]]:
    command = ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]
    packages = json.loads(subprocess.check_output([*command, "--manifest-path", MANIFEST]))[
        "packages"
    ]
    by_dir = {Path(p["manifest_path"]).parent.name: p["name"] for p in packages}
    selected = set(by_dir.values())
    if changed is not None and changed <= by_dir.keys():
        consumers = defaultdict(set)
        for package in packages:
            for dep in package["dependencies"]:
                consumers[dep["name"]].add(package["name"])
        selected = {by_dir[d] for d in changed}
        pending = list(selected)
        while pending:
            for name in consumers[pending.pop()] - selected:
                selected.add(name)
                pending.append(name)
    groups = {}
    for key, suffixes in GROUPS.items():
        members = selected.intersection("puripuly-" + s for s in suffixes.split())
        if members:
            groups[key] = sorted(members)
            selected -= members
    if selected:
        groups["rest"] = sorted(selected)
    return groups


def plan(paths: list[str] | None) -> tuple[set[str], dict[str, list[str]]]:
    jobs: set[str] = set()
    crates: set[str] = set()
    all_core = False
    if paths is None:
        return JOBS.copy(), core_groups(None)
    for path in paths:
        if path in {
            "README.md",
            "PRIVACY.md",
            "AGENTS.md",
            "CODE_SIGNING.md",
            "docs/architecture.md",
            "docs/cli.md",
            "docs/verification.md",
            "docs/vrchat-osc.md",
            ".github/CONTRIBUTING.md",
            ".github/pull_request_template.md",
        } or (path.startswith("docs/readme/") and path.endswith(".md")):
            continue
        if path.endswith(("Cargo.toml", "Cargo.lock")) or path.startswith(
            (".github/workflows/", ".github/actions/", "scripts/ci/", "tests/scripts/test_ci_")
        ):
            return JOBS.copy(), core_groups(None)
        if path.startswith("services/"):
            jobs.add("broker-ci")
            if path.startswith(
                ("services/agent-relay/src/", "services/agent-relay/tests/app-requests/")
            ):
                crates.add("puri")
        elif path.startswith(CORE + "crates/"):
            crate = path.removeprefix(CORE + "crates/").split("/")[0]
            crates.add(crate)
            if crate == "messages":
                jobs.update(("flutter-client", "native-overlay", "tooling"))
            if crate == "models":
                jobs.add("tooling")
            if path == CORE + "crates/base/src/tinyasr.rs":
                jobs.add("native-overlay")
            if path.endswith(".qnt"):
                jobs.add("contracts")
        elif path.startswith(APP + "client/"):
            jobs.add("flutter-client")
            if path.endswith(("/lib/core/protocol.dart", "/lib/captions/renderer.dart")):
                jobs.add("tooling")
                crates.add("messages")
        elif path.startswith(
            (
                APP + "overlay/",
                APP + "voice_input/",
                APP + "transducer_asr_worker/",
            )
        ):
            jobs.add("native-overlay")
        elif path.startswith(APP + "asr_worker/"):
            jobs.update(("asr-worker", "tooling"))
        elif path.startswith("native/p2p/"):
            jobs.add("tooling")
            crates.add("link")
        elif path.startswith(("protocol/", APP + "data/", "docs/http-extensions/examples/")):
            all_core = True
            jobs.update(("tooling", "flutter-client", "native-overlay"))
        elif path.startswith(("scripts/protocol/", "native/windows_host/")):
            return JOBS.copy(), core_groups(None)
        elif (
            path.startswith(("benchmarks/", "scripts/release/", "tests/", "installer/"))
            or path == "installer.iss"
        ):
            jobs.update(("lint", "tooling"))
        else:
            return JOBS.copy(), core_groups(None)
    if all_core or crates:
        jobs.update(("lint", "core-clippy", "core-tests"))
        return jobs, core_groups(None if all_core else crates)
    return jobs, {}


def require_success(jobs: set[str], results: dict[str, str]) -> None:
    if jobs - JOBS or results.keys() != JOBS | {"plan"}:
        raise SystemExit("The plan and the gate disagree about the available jobs")
    for name, result in results.items():
        expected = "success" if name == "plan" or name in jobs else "skipped"
        if result != expected:
            raise SystemExit(f"{name}: expected {expected}, got {result}")
