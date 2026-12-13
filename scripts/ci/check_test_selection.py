from __future__ import annotations

import ast
import os
import re
import shlex
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = Path(".github/workflows/pr-ci.yml")
INTENTIONAL_EXCLUSIONS = {
    "tests/integration": (
        "Mixed live-provider, credential, model-download, and other opt-in integration prerequisites; "
        "not authorized for ordinary offline PR execution."
    ),
}
MATRIX_ARGS = "${{ matrix.pytest-args }}"


class SelectionError(ValueError):
    pass


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, (str, bool)) or key in mapping:
                raise SelectionError(f"Unsupported or duplicate workflow key: {key!r}")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


@dataclass(frozen=True)
class SelectionReport:
    selected: frozenset[str]
    excluded: frozenset[str]


def _mapping(value: object, label: str) -> dict:
    if not isinstance(value, dict) or not value:
        raise SelectionError(f"Missing or invalid {label}")
    return value


def _pytest_commands(workflow: object) -> list[str]:
    jobs = _mapping(_mapping(workflow, "workflow").get("jobs"), "workflow jobs")
    commands = []
    for job_name, job in jobs.items():
        job = _mapping(job, f"job {job_name}")
        steps = job.get("steps")
        if not isinstance(steps, list) or not steps:
            raise SelectionError(f"Missing steps for {job_name}")
        for step in steps:
            if not isinstance(step, dict):
                raise SelectionError(f"Invalid step in {job_name}")
            command = step.get("run", "")
            if not isinstance(command, str):
                raise SelectionError(f"Invalid run source in {job_name}")
            if not re.search(r"\bpytest\b", command):
                continue
            if MATRIX_ARGS not in command:
                commands.append(command)
                continue
            strategy = _mapping(job.get("strategy"), f"strategy for {job_name}")
            matrix = _mapping(strategy.get("matrix"), f"matrix for {job_name}")
            if set(matrix) != {"include"}:
                raise SelectionError(
                    f"Only explicit matrix include selections are supported: {job_name}"
                )
            rows = matrix["include"]
            if not isinstance(rows, list) or not rows:
                raise SelectionError(f"Empty matrix selections: {job_name}")
            for row in rows:
                args = _mapping(row, f"matrix row for {job_name}").get("pytest-args")
                if not isinstance(args, str) or not args.strip():
                    raise SelectionError(f"Missing pytest-args in {job_name}")
                commands.append(command.replace(MATRIX_ARGS, args))
    if not commands:
        raise SelectionError("Workflow declares no pytest selections")
    return commands


def _shard(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", value)
    if match is None or int(match[1]) > int(match[2]):
        raise SelectionError(f"Unsupported pytest shard: {value}")
    return int(match[1]), int(match[2])


def _targets(command: str) -> tuple[list[str], tuple[int, int] | None]:
    command = command.strip()
    if "${{" in command or any(char in command for char in "\n\r;&|`<>"):
        raise SelectionError(f"Unsupported pytest command source: {command!r}")
    try:
        tokens = shlex.split(command)
    except ValueError as error:
        raise SelectionError(f"Cannot parse pytest command: {error}") from error
    if tokens[:4] != ["uv", "run", "--locked", "pytest"]:
        raise SelectionError(f"Expected direct uv run --locked pytest selection: {command!r}")
    targets = []
    shard = None
    for token in tokens[4:]:
        if token in {
            "-ra",
            "--numprocesses=2",
            "--dist=loadfile",
            "--max-worker-restart=0",
            "--capture=fd",
        } or token.startswith("--junitxml="):
            continue
        if token.startswith("--shard=") and shard is None:
            shard = _shard(token.removeprefix("--shard="))
            continue
        if token.startswith("-"):
            raise SelectionError(f"Unsupported pytest selection option: {token}")
        targets.append(token)
    if not targets:
        raise SelectionError("Empty pytest selection")
    if shard is not None and any("::" in target for target in targets):
        raise SelectionError(f"Sharded pytest selections must name files or directories: {command}")
    return targets, shard


def _selected_targets(commands: list[str]) -> list[str]:
    targets = []
    shards: dict[tuple[str, ...], set[tuple[int, int]]] = {}
    for command in commands:
        command_targets, shard = _targets(command)
        if shard is None:
            targets.extend(command_targets)
        else:
            shards.setdefault(tuple(command_targets), set()).add(shard)
    for selection, declared in shards.items():
        count = max(total for _index, total in declared)
        if declared != {(index, count) for index in range(1, count + 1)}:
            raise SelectionError(
                f"Incomplete pytest shard partition for {' '.join(selection)}: {sorted(declared)}"
            )
        targets.extend(selection)
    return targets


def _discover(root: Path, node_targets: set[str]) -> dict[str, ast.Module | None]:
    protected = root / "tests"
    if not protected.is_dir():
        raise SelectionError(f"Missing protected test root: {protected}")
    sources = {}

    def fail(error: OSError) -> None:
        raise error

    for directory, children, filenames in os.walk(protected, onerror=fail):
        for child in children:
            if (Path(directory) / child).is_symlink():
                raise SelectionError(
                    f"Symlinked test directory is unsupported: {directory}/{child}"
                )
        for name in filenames:
            if not (name.startswith("test_") or name.endswith("_test.py")) or not name.endswith(
                ".py"
            ):
                continue
            path = Path(directory) / name
            if path.is_symlink():
                raise SelectionError(f"Symlinked test source is unsupported: {path}")
            with tokenize.open(path) as source:
                tree = ast.parse(source.read(), filename=str(path))
            relative = path.relative_to(root).as_posix()
            sources[relative] = tree if relative in node_targets else None
            del tree
    if not sources:
        raise SelectionError("Protected test root is unexpectedly empty")
    return sources


def _target_files(root: Path, target: str, sources: dict[str, ast.Module | None]) -> set[str]:
    filename, *nodes = target.split("::")
    path = PurePosixPath(filename)
    if (
        not filename
        or path.is_absolute()
        or path.parts[0] != "tests"
        or ".." in path.parts
        or "\\" in filename
        or any(char in filename for char in "*?[]")
    ):
        raise SelectionError(f"Unsupported test target: {target}")
    actual = root / filename
    if actual.is_dir() and not nodes:
        prefix = path.as_posix() + "/"
        matches = {name for name in sources if name.startswith(prefix)}
    elif actual.is_file() and filename in sources:
        matches = {filename}
    else:
        raise SelectionError(f"Missing or invalid declared test target: {target}")
    if not matches:
        raise SelectionError(f"Declared test target is unexpectedly empty: {target}")
    if nodes:
        tree = sources[filename]
        assert tree is not None
        body = tree.body
        for node_name in nodes:
            matches_node = [
                node
                for node in body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and node.name == node_name
            ]
            if len(matches_node) != 1:
                raise SelectionError(f"Missing or unsupported declared test node: {target}")
            body = matches_node[0].body
        return set()
    return matches


def check_selection(root: Path = REPO_ROOT) -> SelectionReport:
    try:
        with (root / WORKFLOW).open(encoding="utf-8") as stream:
            workflow = yaml.load(stream, Loader=_UniqueKeyLoader)
        targets: list[str] = []
        command_error: SelectionError | None = None
        try:
            targets = _selected_targets(_pytest_commands(workflow))
        except SelectionError as error:
            command_error = error
        node_targets = {
            target.split("::", 1)[0]
            for target in (*targets, *INTENTIONAL_EXCLUSIONS)
            if "::" in target
        }
        sources = _discover(root, node_targets)
        selected = set()
        for target in targets:
            selected.update(_target_files(root, target, sources))
        if command_error is not None:
            raise command_error
        excluded = set()
        for directory, reason in INTENTIONAL_EXCLUSIONS.items():
            if not reason.strip():
                raise SelectionError(f"Missing exclusion rationale: {directory}")
            excluded.update(_target_files(root, directory, sources))
        if overlap := selected & excluded:
            raise SelectionError(
                f"Intentional integration exclusion was selected: {sorted(overlap)}"
            )
        if omitted := sources.keys() - selected - excluded:
            raise SelectionError(f"Offline test files absent from PR selections: {sorted(omitted)}")
        return SelectionReport(frozenset(selected), frozenset(excluded))
    except (OSError, UnicodeError, SyntaxError, yaml.YAMLError) as error:
        raise SelectionError(f"Cannot inspect workflow/test source: {error}") from error


def main() -> int:
    try:
        report = check_selection()
    except SelectionError as error:
        print(f"Test selection check failed: {error}", file=sys.stderr)
        return 1
    print(f"PR test selection covers {len(report.selected)} offline files")
    for directory, reason in INTENTIONAL_EXCLUSIONS.items():
        print(f"Excluded {directory}: {reason}")
    print(f"Intentionally excluded files: {len(report.excluded)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
