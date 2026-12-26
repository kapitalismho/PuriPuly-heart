from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.ci.impact import APP, JOBS, MANIFEST, changed_paths, plan, require_success


def run(program: str, *args: str, cwd: str = ".") -> None:
    print(f"[{cwd}]", program, *args, flush=True)
    subprocess.run([shutil.which(program) or program, *args], cwd=cwd, check=True)


def check(job: str, packages: list[str]) -> None:
    match job:
        case "lint":
            run("uv", "run", "--locked", "ruff", "check", ".")
            run("uv", "run", "--locked", "black", "--check", ".")
            run("cargo", "fmt", "--all", "--check", "--manifest-path", MANIFEST)
        case "core-clippy":
            run(
                "cargo",
                "clippy",
                "--locked",
                "--workspace",
                "--all-targets",
                "--manifest-path",
                MANIFEST,
                "--",
                "-D",
                "warnings",
            )
        case "core-tests":
            if not packages:
                raise SystemExit("Missing Core test packages")
            run("pwsh", "-File", "scripts/ci/stage-onnxruntime.ps1")
            os.environ["PURIPULY_REQUIRE_QUINT"] = "1"
            selected = [arg for package in packages for arg in ("-p", package)]
            run(
                "cargo",
                "test",
                "--locked",
                "--profile",
                "ci",
                "--manifest-path",
                MANIFEST,
                "--no-fail-fast",
                *selected,
            )
            if "puripuly-link" in packages:
                run("npm", "ci", "--ignore-scripts", cwd="native/p2p")
                run("npm", "test", cwd="native/p2p")
                os.environ["PURIPULY_NODE"] = shutil.which("node") or "node"
                run(
                    "cargo",
                    "test",
                    "--locked",
                    "--profile",
                    "ci",
                    "--manifest-path",
                    MANIFEST,
                    "-p",
                    "puripuly-link",
                    "--test",
                    "real",
                    "--",
                    "--ignored",
                    "--exact",
                    "two_node_helpers_share",
                    "the_node_helper_shares_with_ours",
                    "ours_shares_with_the_node_helper",
                )
        case "contracts":
            run(sys.executable, "scripts/ci/check-models.py", "core")
        case "tooling":
            run("uv", "run", "--locked", "pytest", "-ra", "--junitxml=tooling-results.xml")
            run("uv", "run", "--locked", "python", "-m", "scripts.release.rust_licenses", "--check")
        case "broker-ci":
            run(sys.executable, "scripts/ci/check-models.py", "services")
            run("pnpm", "install", "--frozen-lockfile")
            run("pnpm", "typecheck")
            run(
                "pnpm",
                "exec",
                "vitest",
                "run",
                "services/broker/tests",
                "--exclude",
                "services/broker/tests/deploy-smoke/**",
            )
            run("pnpm", "--filter", "@puripuly-heart/agent-relay", "test")
            os.environ.update(
                WRANGLER_SEND_METRICS="false", CLOUDFLARE_LOAD_DEV_VARS_FROM_DOT_ENV="false"
            )
            for service in ("agent-relay", "homepage"):
                with tempfile.TemporaryDirectory() as out:
                    run(
                        "pnpm",
                        "--filter",
                        f"@puripuly-heart/{service}",
                        "exec",
                        "wrangler",
                        "deploy",
                        "--dry-run",
                        "--config",
                        "wrangler.jsonc",
                        "--outdir",
                        out,
                    )
                    if service == "agent-relay" and not (Path(out) / "index.js").stat().st_size:
                        raise SystemExit("Empty relay bundle")
        case "native-overlay":
            os.environ["CMAKE_POLICY_VERSION_MINIMUM"] = "3.5"
            for folder, target in (
                ("overlay", "ovt"),
                ("voice_input", "vit"),
                ("overlay/probes/passive_input", "pit"),
                ("kanaria_asr_worker", "kat"),
            ):
                root = Path(os.environ.get("RUNNER_TEMP", "build"))
                run(
                    "cargo",
                    "test",
                    "--locked",
                    "--manifest-path",
                    f"{APP}{folder}/Cargo.toml",
                    "--target-dir",
                    str(root / target),
                )
        case "flutter-client":
            client = APP + "client"
            flutter = shutil.which("flutter") or str(
                Path(client, ".fvm/flutter_sdk/bin/flutter.bat").resolve()
            )
            run(flutter, "pub", "get", "--enforce-lockfile", cwd=client)
            run(flutter, "analyze", "--no-pub", cwd=client)
            run(flutter, "test", "--no-pub", cwd=client)
            run(flutter, "build", "windows", "--release", "--no-pub", cwd=client)
        case "asr-worker":
            target = Path(os.environ.get("RUNNER_TEMP", "build")) / "asr-test"
            run(
                "pwsh",
                "-File",
                "scripts/ci/build-asr-worker-release.ps1",
                "-TargetDir",
                str(target),
                "-Test",
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check the affected parts of the Windows app and services."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--base", help="compare the working tree to the common ancestor with this ref"
    )
    mode.add_argument("--full", action="store_true", help="check every area")
    mode.add_argument("--github", action="store_true", help="plan a GitHub Actions run")
    mode.add_argument("--gate", action="store_true", help="require the planned GitHub results")
    mode.add_argument("--job", choices=sorted(JOBS), help="run a single job")
    parser.add_argument(
        "--list", action="store_true", help="show the selection without running checks"
    )
    args = parser.parse_args()
    if args.gate:
        needs = json.loads(os.environ["NEEDS"])
        jobs = set(json.loads(needs["plan"]["outputs"]["jobs"]))
        require_success(jobs, {key: value["result"] for key, value in needs.items()})
        return
    if args.job:
        check(args.job, os.environ.get("CORE_PACKAGES", "").split())
        return
    base = os.environ.get("PR_BASE") if args.github else args.base
    paths = changed_paths(base, pull_request=args.github) if base else None
    jobs, groups = plan(paths)
    print("Checks:", ", ".join(sorted(jobs)) or "documentation only", flush=True)
    for group, packages in groups.items():
        print(f"{group}: {' '.join(packages)}", flush=True)
    if args.github:
        if not jobs:
            run("git", "diff", "--check", "HEAD^1", "HEAD")
        matrix = [{"part": key, "packages": " ".join(value)} for key, value in groups.items()]
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print(f"jobs={json.dumps(sorted(jobs))}", file=output)
            print(f"core={json.dumps(matrix)}", file=output)
    elif not args.list:
        if not jobs:
            run("git", "diff", "--check", "--merge-base", base)
        packages = [p for group in groups.values() for p in group]
        for job in sorted(jobs):
            check(job, packages)


if __name__ == "__main__":
    main()
