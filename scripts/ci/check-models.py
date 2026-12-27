from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = 1000
DECLARED = ""


class Run(NamedTuple):
    spec: str
    module: str
    invariant: str
    step: str
    max_steps: int
    init: str = "init"


CORE_RUNS = (
    Run("accounts/spec/trial.qnt", "trial", "safe", "step", 45),
    Run("accounts/spec/trial.qnt", "trial", "safe", "secondIssueStep", 40),
    Run("audio/spec/microphone.qnt", "real", "safe", "step", 40),
    Run("audio/spec/microphone.qnt", "real", "safe", "talkingStep", 40),
    Run("audio/spec/microphone.qnt", "real", "safe", "returningStep", 60),
    Run("audio/spec/outputs.qnt", "real", "safe", "step", 40),
    Run("captions/spec/captions.qnt", "real", "safe", "step", 30),
    Run("captions/spec/captions.qnt", "real", "safe", "busyStep", 30),
    Run("captions/spec/supervision.qnt", "real", "safe", "step", 30),
    Run("captions/spec/supervision.qnt", "real", "safe", "brokenStep", 40),
    Run("control/spec/commands.qnt", "commands", "safe", "step", 30),
    Run("control/spec/commands.qnt", "commands", "safe", "crowdedStep", 30),
    Run("control/spec/commands.qnt", "commands", "safe", "keyStep", 30),
    Run("control/spec/replaced.qnt", "replaced", "safe", "step", 40),
    Run("conversation/spec/conversation.qnt", "conversation", "safe", "step", 30),
    Run("conversation/spec/conversation.qnt", "conversation", "safe", "busyStep", 30),
    Run("conversation/spec/peer.qnt", "peer", "safe", "step", 30),
    Run("conversation/spec/peer.qnt", "peer", "safe", "busyStep", 30),
    Run("conversation/spec/peer.qnt", "peer", "safe", "changingStep", 30),
    Run("direct/spec/direct.qnt", "real", "safe", "step", 40),
    Run("direct/spec/direct.qnt", "real", "safe", "busyStep", 60),
    Run("direct/spec/direct.qnt", "real", "safe", "goodbyeStep", 60),
    Run("direct/spec/direct.qnt", "real", "safe", "mutingStep", 60),
    Run("gemma/spec/gemma.qnt", "real", "safe", "step", 40),
    Run("gemma/spec/gemma.qnt", "real", "safe", "busyStep", 60),
    Run("host/spec/ownership.qnt", "four", "rules", "step", 40),
    Run("host/spec/ownership.qnt", "four", "rules", "windowsStep", 40, "alreadyShared"),
    Run("host/spec/ownership.qnt", "four", "rules", "quietStep", 40, "alreadyShared"),
    Run("link/spec/carrier.qnt", "real", DECLARED, "step", 40),
    Run("link/spec/carrier.qnt", "real", DECLARED, "calmStep", 40),
    Run("link/spec/carrier.qnt", "real", DECLARED, "failingStep", 40),
    Run("listening/spec/listening.qnt", "talk", "safe", "step", 30),
    Run("listening/spec/listening.qnt", "listen", "safe", "step", 30),
    Run("listening/spec/listening.qnt", "listen", "safe", "luckyStep", 30),
    Run("local/spec/desk.qnt", "real", "safe", "step", 30),
    Run("local/spec/desk.qnt", "real", "safe", "busyStep", 40),
    Run("models/spec/installs.qnt", "installs", "safe", "step", 40),
    Run("models/spec/installs.qnt", "installs", "safe", "downloadStep", 40),
    Run("photo/spec/photo.qnt", "real", "safe", "step", 40),
    Run("photo/spec/photo.qnt", "real", "safe", "busyStep", 40),
    Run("photo/spec/photo.qnt", "real", "safe", "calmStep", 40),
    Run("puri/spec/changes.qnt", "changes", "holds", "step", 30),
    Run("puri/spec/changes.qnt", "changes", "holds", "changeStep", 40),
    Run("puri/spec/keys.qnt", "keys", "holds", "step", 40),
    Run("recognition/spec/recognition.qnt", "recognition", "safe", "step", 40),
    Run("recognition/spec/recognition.qnt", "recognition", "safe", "roughStep", 40),
    Run("services/spec/qwen.qnt", "real", "safe", "step", 40),
    Run("services/spec/qwen.qnt", "real", "safe", "busyStep", 40),
    Run("services/spec/soniox.qnt", "real", "safe", "step", 60),
    Run("signin/spec/session.qnt", "session", "safe", "step", 40),
    Run("speech/spec/cut.qnt", "cut", DECLARED, "step", 40),
    Run("speech/spec/cut.qnt", "cut", DECLARED, "pausingStep", 60),
    Run("translation/spec/race.qnt", "real", "safe", "step", 40),
    Run("voice/spec/voice.qnt", "real", "safe", "step", 50),
    Run("voice/spec/voice.qnt", "real", "safe", "busyStep", 50),
    Run("voice/spec/voice.qnt", "real", "safe", "calmStep", 50),
    Run("vrchat/spec/chatbox.qnt", "chatbox", "safe", "step", 30),
    Run("vrchat/spec/chatbox.qnt", "chatbox", "safe", "busyStep", 30),
    Run("vrchat/spec/controls.qnt", "real", DECLARED, "step", 40),
    Run("vrchat/spec/controls.qnt", "real", DECLARED, "calmStep", 40),
)
SERVICE_RUNS = (
    Run("broker/spec/issuance.qnt", "issuance", "safe", "step", 40),
    Run("broker/spec/issuance.qnt", "issuance", "safe", "crowdedStep", 40),
    Run("broker/spec/issuance.qnt", "issuance", "safe", "troubledStep", 50),
    Run("broker/spec/issuance.qnt", "issuance", "safe", "slowStep", 50),
    Run("broker/spec/issuance.qnt", "issuance", "safe", "offeredStep", 40),
    Run("broker/spec/issuance.qnt", "issuance", "safe", "nightStep", 40),
    Run("broker/spec/issuance.qnt", "issuance", "safe", "lostStep", 80),
    Run("agent-relay/spec/admission.qnt", "admission", "safe", "step", 60),
    Run("agent-relay/spec/admission.qnt", "admission", "safe", "busyStep", 60),
)
AREAS = {
    "core": ("src/puripuly_heart/core/crates", CORE_RUNS),
    "services": ("services", SERVICE_RUNS),
}


def problem(run: Run, code: int, output: str) -> str | None:
    if code != 0:
        return f"Quint exited with {code}"
    checked = re.search(r"^Checked invariants: (.+)$", output, re.MULTILINE)
    if checked is None or (run.invariant and checked[1] != run.invariant):
        return f"Quint did not report checking {run.invariant or 'the declared invariants'}"
    longest = re.search(r"^Trace length statistics: max=(\d+)", output, re.MULTILINE)
    if longest is None:
        return "Quint did not report trace lengths"
    if int(longest[1]) < 2:
        return "no trace took a step"
    return None


def check(quint: str, folder: str, run: Run) -> bool:
    command = [quint, "run", str(ROOT / folder / run.spec), "--main", run.module]
    command += ["--init", run.init, "--step", run.step]
    command += ["--max-samples", str(SAMPLES), "--max-steps", str(run.max_steps)]
    if run.invariant:
        command += ["--invariant", run.invariant]
    started = time.monotonic()
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    seconds = time.monotonic() - started
    failure = problem(run, result.returncode, result.stdout)
    title = f"{run.spec} {run.module} {run.init}/{run.step}"
    if failure is None:
        print(f"ok   {title} ({seconds:.1f}s)", flush=True)
    else:
        details = f"{subprocess.list2cmdline(command)}\n{result.stdout}"
        print(f"FAIL {title}: {failure}\n{details}", flush=True)
    return failure is None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Check the invariants of the Quint models.")
    parser.add_argument("area", nargs="?", choices=AREAS, help="check only this area's models")
    area = parser.parse_args().area
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.qnt"],
        cwd=ROOT,
        encoding="utf-8",
    )
    found = {name for name in names.split("\0") if name and (ROOT / name).exists()}
    listed = {f"{folder}/{run.spec}" for folder, runs in AREAS.values() for run in runs}
    if found != listed:
        raise SystemExit(
            f"AREAS must cover every model. Not covered: {sorted(found - listed)}. "
            f"Not found: {sorted(listed - found)}."
        )
    quint = shutil.which("quint.cmd" if os.name == "nt" else "quint")
    if quint is None:
        raise SystemExit("Quint is not on PATH")

    selected = [AREAS[area]] if area else AREAS.values()
    checks = [(folder, run) for folder, runs in selected for run in runs]
    models = len({(folder, run.spec) for folder, run in checks})
    first, *others = checks
    passed = [check(quint, *first)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        passed += pool.map(lambda other: check(quint, *other), others)
    print(f"{sum(passed)} of {len(checks)} sampled runs of {models} models found no violation")
    if not all(passed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
