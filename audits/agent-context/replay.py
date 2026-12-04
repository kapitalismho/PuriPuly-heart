import argparse
import importlib.util
import json
import py_compile
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

SOURCE = "src/puripuly_heart/core/osc/chatbox_paginator.py"
TEST = "tests/core/test_chatbox_paginator.py"
BASE = "96e13d7ffe9a29416f00dd82db982faeafb848b2"
FIX = "4a8fa1e1bc3b946e4732093d0a7d71c653e6342a"
CASES = (
    "test_newer_turn_sends_only_one_due_final_page_before_pruning[before-deadline]",
    "test_newer_turn_sends_only_one_due_final_page_before_pruning[at-deadline]",
    "test_newer_turn_sends_only_one_due_final_page_before_pruning[overdue-with-more-pages]",
    "test_newer_turn_replaces_pending_older_turn_without_dropping_system_routes",
    "test_newer_self_turn_sends_due_pages_across_single_dual_transitions[1-0]",
    "test_newer_self_turn_sends_due_pages_across_single_dual_transitions[0-1]",
    "test_stale_self_arrival_does_not_send_or_change_draft_eligibility[draft]",
    "test_stale_self_arrival_does_not_send_or_change_draft_eligibility[promoted]",
)


def blob(checkout, ref, path):
    return subprocess.check_output(["git", "-C", checkout, "show", f"{ref}:{path}"])


def materialize(source, edits):
    lines = source.decode().splitlines(keepends=True)
    boundary = len(lines) + 1
    for edit in sorted(edits, key=lambda edit: edit["start"], reverse=True):
        start, end = edit["start"], edit["end"]
        if not 1 <= start <= end + 1 <= boundary:
            raise ValueError(f"Overlapping or invalid range: {start}-{end}")
        value = edit["replacement"]
        lines[start - 1 : end] = [value if value.endswith("\n") else value + "\n"] if value else []
        boundary = start
    return "".join(lines).encode()


def probe(checkout, source, output):
    import hashlib

    import pytest

    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        module = "puripuly_heart.core.osc.chatbox_paginator"
        code, artifact = temp / "candidate.py", temp / "candidate.pyc"
        code.write_bytes(source)
        py_compile.compile(
            str(code),
            cfile=str(artifact),
            dfile=SOURCE,
            doraise=True,
            invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
        )
        code.unlink()
        sys.path[:0] = [str(checkout / "src"), str(checkout)]
        spec = importlib.util.spec_from_file_location(module, artifact)
        candidate = importlib.util.module_from_spec(spec)
        sys.modules[module] = candidate
        spec.loader.exec_module(candidate)
        assert Path(candidate.__file__) == artifact
        tests = temp / "test_paginator.py"
        tests.write_bytes(blob(checkout, FIX, TEST))
        xml = temp / "results.xml"
        status = pytest.main(
            [
                str(tests),
                "-c",
                str(checkout / "pyproject.toml"),
                "-p",
                "no:cacheprovider",
                f"--junitxml={xml}",
            ]
        )
        if status not in (0, 1):
            raise RuntimeError(f"pytest infrastructure error: {status}")
        cases = {}
        for node in ET.parse(xml).iter("testcase"):
            name = node.attrib["name"]
            if name in cases or node.find("error") is not None or node.find("skipped") is not None:
                raise ValueError(f"Invalid probe result: {name}")
            cases[name] = node.find("failure") is None
        if not set(CASES) <= cases.keys() or len(cases) != 43:
            raise ValueError("Incomplete probe collection")
        result = {
            "bytecode_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "stress": {name: cases[name] for name in CASES},
            "regression_pass": sum(ok for name, ok in cases.items() if name not in CASES),
            "regression_total": len(cases) - len(CASES),
        }
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkout", type=Path, help="clean condition checkout on historical code")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--trial", type=Path, help="recorded trial JSON with an edits array")
    group.add_argument("--control", choices=["before", "after"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    subprocess.run(
        [
            "git",
            "-C",
            checkout,
            "diff",
            "--exit-code",
            "--quiet",
            BASE,
            "--",
            "src",
            "tests",
            "pyproject.toml",
        ],
        check=True,
    )
    ref = FIX if args.control == "after" else BASE
    source = blob(checkout, ref, SOURCE)
    if args.trial:
        source = materialize(source, json.loads(args.trial.read_text(encoding="utf-8"))["edits"])
    probe(checkout, source, args.output)


if __name__ == "__main__":
    main()
