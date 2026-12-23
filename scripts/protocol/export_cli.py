from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import socketserver
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from puripuly_heart.cli import main as cli  # noqa: E402
from puripuly_heart.core import control_instance  # noqa: E402

TARGET = ROOT / "protocol" / "values" / "cli"
INSTANCE = "11111111-2222-3333-4444-555555555555"
OPERATION = "operation-1"
FILES = {
    "object.json": '{"changes": {"telemetry.enabled": false}}',
    "secret.json": '{"api_key": "from a file is allowed"}',
    "list.json": "[1]",
    "broken.json": "{",
    "text.txt": "첫 줄\r\nsecond\rthird\n",
    "large.txt": "x" * 70_000,
}


def result(**value: Any) -> dict[str, Any]:
    return {"result": value}


def receipt(status: str, terminal: bool, **extra: Any) -> dict[str, Any]:
    return result(
        instance_id=INSTANCE, operation_id=OPERATION, status=status, terminal=terminal, **extra
    )


def error(code: str, message: str = "From the host") -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


CLOSE = {"then": "close"}
SILENCE = {"then": "silence"}
APPLIED = receipt("applied", True)
ACCEPTED = receipt("accepted", False)
STATUS = result(host_pid="{pid}", self_enabled=False, nested={"list": [1, "둘", None]}, half=0.5)


def case(line: str | list[str], *replies: dict[str, Any], **options: Any) -> dict[str, Any]:
    args = line.split() if isinstance(line, str) else line
    return {"args": args, "replies": list(replies), **options}


USAGE = [
    "",
    "--help",
    "-h",
    "--he",
    "bogus",
    "app",
    "app --help",
    "app bogus",
    "app start --help",
    "app start --background --foreground",
    "app restart --foreground --background",
    "app status extra",
    "app status --bogus",
    "app stop --no-wait=yes",
    "app status --config",
    "app status --timeout",
    "app status --timeout abc",
    "app status --timeout 0",
    "app status --timeout -1",
    "app status --timeout 3600.5",
    "app status --timeout nan",
    "app status --timeout inf",
    "app status --config=x",
    "app status --config --json",
    "--json",
    "--wait --help",
    "--timeout 0 --help",
    "--timeout abc --help",
    "query",
    "query --help",
    "query settings.current --arguments",
    "query settings.current --arguments {} --file x",
    "command name --expected-revision 1.5",
    "command name --expected-revision abc",
    "command name --request-id",
    "operation wait",
    "operation wait a b",
    "events",
    "events follow --channel both",
    "events follow --include",
    "events follow --after x",
    "logs follow --level trace",
    "logs follow --level WARNING",
    "secrets set",
    "secrets presence extra",
    "secrets verify name --no-wait",
    "capture set self",
    "capture set other on",
    "capture set self ON",
    "capture set bogus --help",
    "capture set --help",
    "voice-input interpret",
    "voice-input set on --hand both",
    "voice_input status",
    "translation set maybe",
    "asr set --channel self",
    "asr set --provider x",
    "asr set --channel all --provider x",
    "audio devices",
    "audio devices list extra",
    "audio target",
    "audio target set",
    "presets save 4",
    "presets save one",
    "presets rename 1",
    "presets apply",
    "models retry --backend cpu",
    "models download",
    "models download --model-id a --source ftp",
    "models import --model-id a",
    "models presence",
    "overlay calibrate",
    "overlay calibrate stop",
    "overlay calibrate change --field opacity --value 1",
    "osc discovery",
    "auth login",
    "auth login github",
    "auth logout qq --stdin",
    "help",
    "app help",
]

QUERIES = [
    "capabilities",
    "query settings.current",
    'query photo.status --arguments {"refresh":true}',
    "query q --file {dir}/object.json",
    "app status",
    "app discover",
    "capture status",
    "capture terms",
    "voice-input status",
    "asr status",
    "settings current",
    "settings choices",
    "secrets presence",
    "auth status",
    "models status",
    "gpu status",
    "overlay status",
    "osc status",
    "audio devices list",
    "audio processes list",
    "audio target status",
    "presets inspect",
    "presets inspect --include-configuration",
    "presets inspect --incl",
]

SUBMISSIONS = [
    "command app.example",
    'command app.example --arguments {"b":1,"a":[1.5,true,null]}',
    "command app.example --file {dir}/secret.json --expected-revision 7 --request-id mine",
    "command app.example --expected-revision 1_000 --expected-revision +5",
    "settings apply --file {dir}/object.json --expected-revision 3",
    'settings apply --arguments {"changes":{"a":1}}',
    "presets save 1",
    "presets save 3 --expected-revision -4",
    "presets rename 2 alias",
    "presets rename 2 -- --alias",
    "presets apply night --slot-revision 5 --expected-revision 6",
    "presets apply --slot-revision 0 2",
    "capture set self on",
    "capture set peer off",
    "capture set peer on --accept-peer-terms",
    "voice-input set on --hand right",
    "voice-input set off",
    "translation set on",
    "asr set --channel both --provider x",
    "secrets delete name",
    "audio target set value",
    "audio target set -5",
    "audio retry",
    "audio test on",
    "audio diagnose",
    "models install",
    "models install --backend cpu --model-id a --model-id b",
    "models prepare",
    "models prepare --backend gpu --verify-checksums",
    "models cancel",
    "models cancel --model-id a --model-id b",
    "models retry",
    "models download --model-id a",
    "models download --model a --source hf-mirror",
    "models import --model-id a --dir {dir}",
    "models delete --model-id a",
    "gemma prepare",
    "gemma cancel",
    "gpu discover",
    "overlay set on",
    "overlay lock off",
    "overlay size large",
    "overlay reset-position",
    "overlay calibrate begin",
    "overlay calibrate change --field offset_x --value -0.25",
    "overlay calibrate change --field distance --value 5",
    "overlay calibrate change --field anchor --value left",
    "osc discovery retry",
    "auth logout chatgpt",
]

INVALID = [
    "command secrets.set",
    "command secrets.verify",
    "command auth.login",
    "command text.submit",
    "capture set self on --accept-peer-terms",
    "capture set peer off --accept-peer-terms",
    "overlay calibrate change --field offset_x",
    "overlay calibrate change --field offset_x --value nan",
    "overlay calibrate change --field offset_x --value left",
    "overlay calibrate begin --value 1",
    "query voice_input.interpret",
    "query q --arguments [1]",
    "query q --arguments {",
    'query q --arguments {"a":[{"user_API_KEY":1}]}',
    "query q --file {dir}/missing.json",
    "query q --file {dir}/list.json",
    "query q --file {dir}/broken.json",
    'command app.stop --arguments {"now":true}',
    "command app.stop --expected-revision 1",
    "text submit",
    "text submit --stdin --file {dir}/text.txt",
    "secrets set name",
    "secrets verify name",
    "auth login qq",
]


def cases() -> list[dict[str, Any]]:
    login = "auth login discord --timeout 5"
    challenge = {"operation_id": OPERATION, "authorization_url": "https://example.invalid/a"}
    return [
        *(case(line) for line in USAGE),
        *(case(line, STATUS) for line in QUERIES),
        *(case(line, APPLIED) for line in SUBMISSIONS),
        *(case(line) for line in INVALID),
        case("app list"),
        case("app status", instance=False),
        case("app stop", instance=False),
        case("app restart --background", instance=False),
        case("app start --background"),
        case("query voice_input.interpret", instance=False),
        case("query q --file {dir}/missing.json", instance=False),
        case("--json query q --wait", STATUS),
        case("query q --timeout 4 --json", STATUS),
        case("translation set on --no-wait", ACCEPTED),
        case("translation set on --no-wait", receipt("action_required", False)),
        case("translation set on --no-wait", receipt("unknown", False)),
        case("translation set on --no-wait", receipt("failed", True)),
        case("translation set on", ACCEPTED, APPLIED),
        case("translation set on", ACCEPTED, receipt("degraded", True)),
        case("translation set on", ACCEPTED, receipt("running", False)),
        case("translation set on", ACCEPTED, CLOSE),
        case("translation set on", ACCEPTED, error("unknown_or_expired_operation")),
        case("translation set on", ACCEPTED, result(status="applied")),
        case("translation set on", CLOSE),
        case("translation set on --timeout 0.3", SILENCE),
        case("translation set on", error("invalid_arguments")),
        case("translation set on", error("shutting_down")),
        case("translation set on", result(status="applied")),
        case("translation set on", result(status="accepted", terminal=False)),
        case("translation set on", {"instance_id": "another", **APPLIED}),
        case("translation set on", {"request_id": "another", **APPLIED}),
        case("translation set on", {"protocol": 2, **APPLIED}),
        case("translation set on", {"result": [1]}),
        case("translation set on", {"raw": "not json\n"}),
        case("translation set on", {"raw": '{"cut'}),
        case("app status", CLOSE),
        case("app status --timeout 0.3", SILENCE),
        *(
            case("operation wait operation-1", receipt(status, terminal))
            for status, terminal in (
                ("running", False),
                ("action_required", False),
                ("action_required", True),
                ("applied", True),
                ("noop", True),
                ("degraded", True),
                ("partial", True),
                ("rejected", True),
                ("persistence_failed", True),
                ("failed", True),
                ("cancelled", True),
                ("interrupted", True),
                ("accepted", True),
                ("unknown", True),
            )
        ),
        case("operation status operation-1", receipt("running", False)),
        case("operation status operation-1", receipt("cancelled", True)),
        case("operation cancel operation-1", receipt("running", False, cancellation="requested")),
        case("operation cancel operation-1", receipt("running", False, cancellation="unsupported")),
        case("operation wait gone", error("unknown_or_expired_operation")),
        case("text submit --file {dir}/text.txt", APPLIED),
        case("text submit --file {dir}/large.txt"),
        case("text submit --stdin", APPLIED, stdin="한 줄\r\nnext\rlast\r\n"),
        case("secrets set name --stdin", APPLIED, stdin="  key with space \r\nsecond\n"),
        case("secrets set name --stdin --no-wait", ACCEPTED, stdin="key"),
        case("secrets verify name --stdin", receipt("failed", True), stdin="key\n"),
        case("secrets set name --stdin", APPLIED, stdin=""),
        case("voice-input interpret --stdin", result(status="accepted"), stdin="turn on\r\n"),
        case("voice-input interpret --stdin", result(status="unavailable"), stdin="turn on\n\n"),
        case("voice-input interpret --stdin", result(status="cancelled"), stdin="가" * 600),
        case(
            "auth login qq --stdin",
            APPLIED,
            stdin='{"credential": "b", "qq_identity": "a"}',
        ),
        case("auth login qq --stdin", stdin='{"qq_identity": "a"}'),
        case("auth login qq --stdin", stdin='{"qq_identity": "a", "credential": ""}'),
        case("auth login discord --stdin", APPLIED, stdin="{}"),
        case("auth login discord --stdin", stdin='{"credential": "a"}'),
        case("auth login discord --stdin", stdin='{"other": "a"}'),
        case("auth login discord --stdin", stdin="[]"),
        case("auth login chatgpt --open-browser --no-wait", ACCEPTED),
        case(login, ACCEPTED, receipt("running", False), result(challenge=challenge)),
        case(
            login,
            ACCEPTED,
            receipt("running", False),
            result(challenge={**challenge, "operation_id": "older"}),
            receipt("running", False),
            result(challenge=None),
            APPLIED,
        ),
        case(login, ACCEPTED, receipt("running", False), CLOSE),
        case("app stop --no-wait", STATUS, ACCEPTED),
        case("app stop --timeout 0.3", STATUS, ACCEPTED),
        case("app stop", STATUS, receipt("rejected", True)),
        case("app stop", STATUS, receipt("failed", False)),
        case("app stop", STATUS, CLOSE),
        case("app stop", STATUS, error("unauthorized")),
        case("app stop", STATUS, result(status="accepted")),
        case("app stop", result(status="ready")),
        case("app restart --background --timeout 0.3", STATUS, ACCEPTED),
        case("command app.stop --no-wait --request-id mine", STATUS, ACCEPTED),
        case(
            "events follow",
            {"events": [{"topic": "operation", "sequence": 1}, {"topic": "gap"}], **CLOSE},
        ),
        case(
            "events follow --topic a --topic b --channel peer --include-transcripts"
            " --include-translations --after 5 --instance-id old",
            {"events": [], "error": error("malformed_request")["error"]},
        ),
        case("events follow", {"events": [], "instance_id": "another", "result": {}}),
        case(
            "logs follow",
            {
                "events": [
                    {"topic": "logs", "level": "info", "n": 1},
                    {"topic": "logs", "level": "ERROR", "n": 2},
                    {"topic": "logs", "n": 3},
                    {"topic": "gap", "n": 4},
                ],
                **CLOSE,
            },
        ),
        case(
            "logs follow --level debug --after 0",
            {"events": [{"topic": "logs", "level": "debug"}], **CLOSE},
        ),
    ]


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = False
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.replies: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.done = threading.Event()


class Handler(socketserver.StreamRequestHandler):
    server: Server

    def handle(self) -> None:
        line = self.rfile.readline()
        if not line:
            return
        request = json.loads(line)
        self.server.requests.append(
            {"method": request["method"], "arguments": request["arguments"]}
        )
        reply = dict(self.server.replies.pop(0))
        if "raw" in reply:
            self.wfile.write(reply["raw"].encode())
            return
        envelope = {
            "protocol": reply.pop("protocol", 1),
            "instance_id": reply.pop("instance_id", INSTANCE),
            "request_id": reply.pop("request_id", request["request_id"]),
        }
        then = reply.pop("then", None)
        bodies = [{"event": event} for event in reply.pop("events", [])]
        bodies += [{name: value} for name, value in reply.items()]
        for body in bodies:
            self.wfile.write(json.dumps({**envelope, **body}).encode() + b"\n")
        if then == "silence":
            self.server.done.wait(5)


def substitute(value: Any, places: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        return {name: substitute(item, places) for name, item in value.items()}
    if isinstance(value, list):
        return [substitute(item, places) for item in value]
    if isinstance(value, str):
        for name, replacement in places.items():
            if value == name:
                return replacement
            value = value.replace(name, str(replacement))
    return value


def observe(item: dict[str, Any], server: Server, directory: str) -> dict[str, Any]:
    record = SimpleNamespace(port=server.server_address[1], token="t" * 40, instance_id=INSTANCE)
    known = item.get("instance", True)
    control_instance.discover = lambda _path: record if known else None
    control_instance.discover_instances = lambda: [
        {"settings_path": "c:\\설정\\settings.json", "instance_id": INSTANCE}
    ]
    places = {"{dir}": directory, "{pid}": os.getpid()}
    server.replies = substitute(item["replies"], places)
    server.requests = []
    server.done.clear()
    stdout, stderr = io.StringIO(), io.StringIO()
    stdin = sys.stdin
    sys.stdin = io.TextIOWrapper(io.BytesIO(item.get("stdin", "").encode()), encoding="utf-8")
    help_or_usage = False
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = cli.main(
                    ["--config", f"{directory}\\settings.json", *substitute(item["args"], places)]
                )
            except SystemExit as exit_:
                code, help_or_usage = exit_.code, True
    finally:
        sys.stdin = stdin
        server.done.set()
    assert not server.replies, item
    seen: dict[str, Any] = {"exit": code}
    if help_or_usage:
        assert bool(stdout.getvalue()) != bool(stderr.getvalue()), item
        seen["shows"] = "help" if stdout.getvalue() else "usage"
        return {**item, **seen}

    def neutral(text: str) -> str:
        text = re.sub(r"\b[0-9a-f]{32}\b", "{request}", text)
        text = text.replace(f'"host_pid": {os.getpid()}', '"host_pid": "{pid}"')
        return re.sub(r'"port": \d+, ', "", text)

    seen["requests"] = json.loads(
        neutral(json.dumps(substitute(server.requests, {directory: "{dir}"})))
    )
    seen["stdout"] = neutral(stdout.getvalue()).splitlines()
    seen["stderr"] = neutral(stderr.getvalue()).splitlines()
    return {**item, **seen}


def syntax(parser: argparse.ArgumentParser, path: str, about: str | None, target: dict) -> None:
    arguments = []
    exclusive = {
        action.dest
        for group in parser._mutually_exclusive_groups
        for action in group._group_actions
    }
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        if isinstance(action, argparse._SubParsersAction):
            abouts = {choice.dest: choice.help for choice in action._choices_actions}
            for name, child in action.choices.items():
                syntax(child, f"{path} {name}", abouts.get(name), target)
            continue
        default = action.default
        flag = isinstance(action, argparse._StoreTrueAction)
        arguments.append(
            {
                "name": action.option_strings[0] if action.option_strings else action.dest,
                "value": not flag,
                "required": action.required,
                "repeats": isinstance(action, argparse._AppendAction),
                "exclusive": action.dest in exclusive,
                "choices": [str(choice) for choice in action.choices or ()],
                "default": None if flag or default in (None, []) else str(default),
                "help": action.help,
            }
        )
    target[path] = {
        "about": about,
        "arguments": sorted(arguments, key=lambda item: item["name"]),
        "positionals": [item["name"] for item in arguments if not item["name"].startswith("--")],
    }


def write(name: str, value: Any) -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=1) + "\n"
    (TARGET / name).write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    parsers: dict[str, Any] = {}
    parser = cli.build_parser()
    syntax(parser, "puripuly", parser.description, parsers)
    write("syntax.json", parsers)
    server = Server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as name:
        directory = os.path.realpath(name)
        for file, text in FILES.items():
            Path(directory, file).write_bytes(text.encode())
        observed = [observe(item, server, directory) for item in cases()]
    server.shutdown()
    write("commands.json", {"files": FILES, "instance_id": INSTANCE, "cases": observed})
    print(f"{len(parsers)} parsers, {len(observed)} command lines")


if __name__ == "__main__":
    main()
