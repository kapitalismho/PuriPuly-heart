from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/ci/check-models.py"
spec = importlib.util.spec_from_file_location("check_models", SCRIPT)
check_models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_models)

CHECKED = "[ok] No violation found (25ms at 2000 traces/second).\nChecked invariants: {}\n"
LENGTHS = "Trace length statistics: max={0}, min={0}, average={0}.00\n"


@pytest.mark.parametrize(
    ("invariant", "code", "output", "passes"),
    [
        ("safe", 0, CHECKED.format("safe") + LENGTHS.format(41), True),
        ("", 0, CHECKED.format("neverTooLong, neverHeldForever") + LENGTHS.format(2), True),
        ("safe", 1, CHECKED.format("safe") + LENGTHS.format(41), False),
        ("safe", 0, CHECKED.format("other") + LENGTHS.format(41), False),
        ("", 0, "[ok] No violation found.\n" + LENGTHS.format(41), False),
        ("safe", 0, CHECKED.format("safe") + LENGTHS.format(1), False),
        ("safe", 0, CHECKED.format("safe"), False),
    ],
)
def test_only_a_run_that_checked_transitions_passes(
    invariant: str, code: int, output: str, passes: bool
) -> None:
    run = check_models.Run("some/spec/model.qnt", "model", invariant, "step", 40)

    assert (check_models.problem(run, code, output) is None) == passes
