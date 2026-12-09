from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import math
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from puripuly_heart.cli.transport import ControlTransportError, follow, request

EXIT_CODES = {
    "applied": 0,
    "noop": 0,
    "partial": 4,
    "degraded": 4,
    "rejected": 4,
    "persistence_failed": 4,
    "failed": 4,
    "action_required": 5,
    "cancelled": 6,
    "interrupted": 6,
}


def _parse_arguments(args: argparse.Namespace) -> dict[str, Any]:
    inline = getattr(args, "arguments", None)
    text = args.file.read_text(encoding="utf-8") if getattr(args, "file", None) else inline
    if text is None:
        return {}
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Arguments must be a JSON object")
    if inline is not None and _contains_protected_content(parsed):
        raise ValueError(
            "Secrets and conversation content must not appear in process arguments; use hidden input, stdin, or a protected file"
        )
    return parsed


def _contains_protected_content(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            any(
                term in key.casefold()
                for term in (
                    "secret",
                    "password",
                    "api_key",
                    "credential",
                    "token",
                    "transcript",
                    "translation_text",
                    "text",
                    "prompt",
                    "vocabulary",
                    "referral",
                    "identity",
                )
            )
            or _contains_protected_content(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_protected_content(item) for item in value)
    return False


def _auth_input(args: argparse.Namespace) -> dict[str, Any]:
    if args.stdin:
        fields = json.loads(sys.stdin.read())
        if not isinstance(fields, dict) or fields.keys() - {
            "qq_identity",
            "credential",
        }:
            raise ValueError(
                "Authorization stdin must be a JSON object of supported protected fields"
            )
    else:
        fields = {}
        if args.provider == "qq":
            if not sys.stdin.isatty():
                raise ValueError("QQ login requires --stdin or a hidden interactive prompt")
            fields = {
                "qq_identity": getpass.getpass("QQ identity: "),
                "credential": getpass.getpass("QQ credential: "),
            }
    if args.provider == "qq":
        if not all(
            isinstance(fields.get(key), str) and fields[key]
            for key in ("qq_identity", "credential")
        ):
            raise ValueError("QQ login requires nonempty qq_identity and credential")
    elif fields:
        raise ValueError("Only QQ login accepts protected account input")
    return fields


def _instance(path: Path) -> Any:
    from puripuly_heart.core.control_instance import discover

    record = discover(path)
    if record is None:
        raise ControlTransportError(
            "instance_not_found", "No application host for these settings; start one explicitly"
        )
    return record


def _emit(value: dict[str, Any]) -> None:
    print(json.dumps({"output_version": 1, **value}, ensure_ascii=False, allow_nan=False))


async def _submit(record: Any, name: str, values: dict[str, Any], args: argparse.Namespace) -> int:
    request_id = getattr(args, "request_id", None) or secrets.token_hex(16)
    try:
        receipt = await request(
            record,
            "submit",
            {
                "name": name,
                "values": values,
                "request_id": request_id,
                "expected_revision": getattr(args, "expected_revision", None),
            },
            timeout=args.timeout,
        )
    except ControlTransportError as exc:
        if exc.code in ("unknown_execution", "instance_unavailable", "connection_lost"):
            _emit(
                {
                    "status": "unknown_execution",
                    "instance_id": record.instance_id,
                    "request_id": request_id,
                    "message": "Submission may have been accepted; do not replay without checking host state",
                }
            )
            return 7
        raise
    if type(receipt.get("terminal")) is not bool:
        raise ControlTransportError(
            "malformed_response", "Operation receipt omitted terminal state"
        )
    if getattr(args, "no_wait", False) or receipt["terminal"]:
        _emit(receipt)
        return _status_code(receipt, waiting=not getattr(args, "no_wait", False))
    operation_id = receipt.get("operation_id")
    if not isinstance(operation_id, str):
        raise ControlTransportError(
            "malformed_response", "Accepted operation omitted its operation ID"
        )
    try:
        if name == "auth.login" and values["provider"] in ("discord", "openrouter", "chatgpt"):
            deadline = time.monotonic() + args.timeout
            while True:
                remaining = deadline - time.monotonic()
                result = await request(
                    record,
                    "wait",
                    {"operation_id": operation_id, "timeout": max(0, min(0.25, remaining))},
                    timeout=max(0.1, min(0.25, remaining) + 2),
                )
                if result.get("terminal") is True or remaining <= 0:
                    break
                auth = await request(
                    record,
                    "query",
                    {"name": "auth.status", "values": {}},
                    timeout=max(0.1, deadline - time.monotonic()),
                )
                challenge = auth.get("challenge")
                if isinstance(challenge, dict) and challenge.get("operation_id") == operation_id:
                    _emit(
                        {
                            "status": "action_required",
                            "operation_status": result["status"],
                            "terminal": False,
                            "instance_id": record.instance_id,
                            "operation_id": operation_id,
                            "authorization_url": challenge["authorization_url"],
                            "message": "Authorize externally, then inspect or wait for operation completion",
                        }
                    )
                    return EXIT_CODES["action_required"]
        else:
            result = await request(
                record,
                "wait",
                {"operation_id": operation_id, "timeout": args.timeout},
                timeout=args.timeout + 2,
            )
    except ControlTransportError as exc:
        if exc.code in ("unknown_execution", "instance_unavailable", "connection_lost"):
            _emit(
                {
                    "status": "unknown_execution",
                    "instance_id": record.instance_id,
                    "operation_id": operation_id,
                    "message": "Operation may still be running; inspect its ID before deciding what to do",
                }
            )
            return 7
        raise
    if type(result.get("terminal")) is not bool:
        raise ControlTransportError("malformed_response", "Operation result omitted terminal state")
    if not result["terminal"]:
        _emit(
            {
                "status": "unknown_execution",
                "instance_id": record.instance_id,
                "operation_id": operation_id,
                "receipt": result,
                "message": "Operation remains in progress; inspect its ID",
            }
        )
        return 7
    _emit(result)
    return _status_code(result, waiting=True)


def _status_code(result: dict[str, Any], *, waiting: bool) -> int:
    status = result.get("status")
    terminal = result.get("terminal")
    if type(terminal) is not bool:
        raise ControlTransportError("malformed_response", "Operation result omitted terminal state")
    if not terminal:
        if status == "action_required":
            return EXIT_CODES[status]
        return 0 if not waiting and status in ("accepted", "running", "pending") else 7
    if status in EXIT_CODES:
        return EXIT_CODES[status]
    raise ControlTransportError("malformed_response", "Terminal operation has invalid status")


async def _start_background(path: Path, timeout: float) -> int:
    from puripuly_heart.core.control_instance import discover
    from puripuly_heart.runtime_layout import current_runtime_layout

    if discover(path) is not None:
        raise ControlTransportError(
            "instance_already_running", "Application host already owns these settings"
        )
    layout = current_runtime_layout()
    fd, filename = tempfile.mkstemp(prefix="puripuly-ready-", suffix=".json")
    os.close(fd)
    ready = Path(filename)
    ready.unlink()
    service_args = ["run-headless", "--config", str(path), "--ready-file", str(ready)]
    module = "product_bootstrap" if layout.host_kind == "native" else "puripuly_heart.main"
    argv = [str(layout.python_executable), "-m", module, *service_args]
    options: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if layout.host_kind == "native":
        options["env"] = layout.python_child_environment()
    if sys.platform == "win32":
        options["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    try:
        process = subprocess.Popen(argv, **options)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if ready.exists():
                status = json.loads(ready.read_text(encoding="utf-8"))
                if status.get("state") != "ready":
                    raise ControlTransportError(
                        "startup_failed",
                        f"Application failed to start ({status.get('reason', 'unknown')})",
                    )
                record = discover(path)
                if record is None or record.instance_id != status.get("instance_id"):
                    raise ControlTransportError(
                        "startup_failed", "Host readiness did not match secure discovery"
                    )
                _emit({"status": "ready", "instance_id": record.instance_id, "pid": process.pid})
                return 0
            if process.poll() is not None:
                raise ControlTransportError(
                    "startup_failed",
                    f"Application exited during startup (exit {process.returncode})",
                )
            await asyncio.sleep(0.05)
        raise ControlTransportError(
            "startup_unknown",
            "Startup did not complete before timeout; check app status before retrying",
        )
    finally:
        ready.unlink(missing_ok=True)


async def _stop(record: Any, args: argparse.Namespace) -> int:
    import psutil

    status = await request(
        record, "query", {"name": "app.status", "values": {}}, timeout=args.timeout
    )
    host_pid = status.get("host_pid")
    if type(host_pid) is not int or host_pid <= 0:
        raise ControlTransportError(
            "malformed_response", "Host status omitted its process identity"
        )
    try:
        host_created = psutil.Process(host_pid).create_time()
    except psutil.NoSuchProcess:
        raise ControlTransportError(
            "instance_unavailable", "Control host exited before shutdown could be requested"
        ) from None
    request_id = getattr(args, "request_id", None) or secrets.token_hex(16)
    try:
        result = await request(
            record,
            "submit",
            {"name": "app.stop", "values": {}, "request_id": request_id},
            timeout=args.timeout,
        )
    except ControlTransportError as exc:
        if exc.code in ("unknown_execution", "instance_unavailable", "connection_lost"):
            _emit(
                {
                    "status": "unknown_execution",
                    "instance_id": record.instance_id,
                    "request_id": request_id,
                    "message": "Shutdown request may have been accepted; inspect host status before retrying",
                }
            )
            return 7
        raise
    if type(result.get("terminal")) is not bool:
        raise ControlTransportError("malformed_response", "Shutdown receipt omitted terminal state")
    if result.get("status") not in ("accepted", "running", "applied"):
        _emit(result)
        return _status_code(result, waiting=True)
    if getattr(args, "no_wait", False):
        _emit(result)
        return _status_code(result, waiting=False)
    from puripuly_heart.core.control_instance import discover

    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        next_record = discover(args.config)
        try:
            process = psutil.Process(host_pid)
            running = process.create_time() == host_created and process.is_running()
        except psutil.NoSuchProcess:
            running = False
        if not running and (next_record is None or next_record.instance_id != record.instance_id):
            _emit(
                {
                    "status": "stopped",
                    "terminal": True,
                    "instance_id": record.instance_id,
                    "operation_id": result["operation_id"],
                    "cleanup_outcome": "unobserved",
                }
            )
            return 0
        await asyncio.sleep(0.05)
    _emit(
        {
            "status": "unknown_execution",
            "instance_id": record.instance_id,
            "operation_id": result["operation_id"],
            "message": "Shutdown requested, but host process termination was not observed",
        }
    )
    return 7


async def _run(args: argparse.Namespace) -> int:
    if args.domain == "app":
        if args.action == "list":
            from puripuly_heart.core.control_instance import discover_instances

            _emit({"instances": discover_instances()})
            return 0
        if args.action == "start":
            if args.background:
                return await _start_background(args.config, args.timeout)
            from puripuly_heart.cli.host import run_headless

            await run_headless(args.config)
            return 0
        if args.action == "restart":
            stopped = await _stop(_instance(args.config), args)
            if stopped != 0:
                return stopped
            if args.background:
                return await _start_background(args.config, args.timeout)
            from puripuly_heart.cli.host import run_headless

            await run_headless(args.config)
            return 0
        if args.action == "stop":
            return await _stop(_instance(args.config), args)
        record = _instance(args.config)
        result = await request(
            record, "query", {"name": "app.status", "values": {}}, timeout=args.timeout
        )
        _emit({"instance_id": record.instance_id, "port": record.port, **result})
        return 0
    if args.domain == "command" and args.name in (
        "secrets.set",
        "secrets.verify",
        "auth.login",
        "text.submit",
    ):
        raise ValueError("Protected input requires the dedicated secrets, auth, or text command")
    if (
        args.domain == "capture"
        and args.action == "set"
        and args.accept_peer_terms
        and (args.channel != "peer" or args.state != "on")
    ):
        raise ValueError("--accept-peer-terms requires capture set peer on")
    if args.domain == "overlay" and args.action == "calibrate":
        if args.step == "change":
            if args.field is None or args.value is None:
                raise ValueError("Overlay calibration change requires --field and --value")
            if args.field != "anchor":
                args.value = float(args.value)
                if not math.isfinite(args.value):
                    raise ValueError("Overlay calibration requires a finite numeric value")
        elif args.field is not None or args.value is not None:
            raise ValueError("Calibration fields apply only to the change step")
    record = _instance(args.config)
    if args.domain == "capabilities":
        _emit(await request(record, "capabilities", timeout=args.timeout))
        return 0
    if args.domain == "voice-input" and args.action == "interpret":
        from puripuly_heart.core.voice_input.decision import MAX_TRANSCRIPT

        transcript = sys.stdin.read(MAX_TRANSCRIPT + 3).removesuffix("\n").removesuffix("\r")
        result = await request(
            record,
            "query",
            {"name": "voice_input.interpret", "values": {"transcript": transcript}},
            timeout=args.timeout,
        )
        _emit(result)
        return 0 if result["status"] == "accepted" else EXIT_CODES.get(result["status"], 4)
    if args.domain == "query":
        if args.name == "voice_input.interpret":
            raise ValueError("Use voice-input interpret --stdin for a private transcript")
        _emit(
            await request(
                record,
                "query",
                {"name": args.name, "values": _parse_arguments(args)},
                timeout=args.timeout,
            )
        )
        return 0
    if args.domain == "presets" and args.action == "inspect":
        _emit(
            await request(
                record,
                "query",
                {
                    "name": "presets.inspect",
                    "values": {"include_configuration": args.include_configuration},
                },
                timeout=args.timeout,
            )
        )
        return 0
    query_name = {
        ("capture", "status"): "capture.channels",
        ("voice-input", "status"): "voice_input.status",
        ("asr", "status"): "providers.status",
        ("settings", "current"): "settings.current",
        ("settings", "choices"): "settings.choices",
        ("secrets", "presence"): "secrets.presence",
        ("auth", "status"): "auth.status",
        ("models", "status"): "models.status",
        ("gpu", "status"): "gpu.status",
        ("overlay", "status"): "overlay.status",
        ("osc", "status"): "osc.status",
        ("capture", "terms"): "consent.peer_translation",
        ("audio", "devices"): "audio.devices",
        ("audio", "processes"): "audio.processes",
        ("audio", "target"): "audio.target",
    }.get((args.domain, getattr(args, "action", None)))
    if query_name and not (
        args.domain == "audio" and args.action == "target" and args.verb == "set"
    ):
        _emit(
            await request(record, "query", {"name": query_name, "values": {}}, timeout=args.timeout)
        )
        return 0
    if args.domain in (
        "command",
        "settings",
        "presets",
        "capture",
        "voice-input",
        "translation",
        "asr",
        "secrets",
        "text",
        "audio",
        "models",
        "gemma",
        "gpu",
        "overlay",
        "osc",
        "auth",
    ):
        if args.domain == "command":
            name, values = args.name, _parse_arguments(args)
            if name == "app.stop":
                if values:
                    raise ValueError("app.stop takes no arguments")
                if args.expected_revision is not None:
                    raise ValueError("app.stop does not use a settings revision")
                return await _stop(record, args)
        elif args.domain == "settings":
            name, values = "settings.apply", _parse_arguments(args)
        elif args.domain == "presets":
            name = f"presets.{args.action}"
            if args.action == "apply":
                values = {"selector": args.selector}
                if args.slot_revision is not None:
                    values["slot_revision"] = args.slot_revision
            else:
                values = {"slot": args.slot}
                if args.action == "rename":
                    values["alias"] = args.alias
        elif args.domain == "capture":
            name, values = "capture.set", {"channel": args.channel, "enabled": args.state == "on"}
            if args.accept_peer_terms:
                values["accept_terms"] = True
        elif args.domain == "voice-input":
            name, values = "voice_input.set", {"enabled": args.state == "on"}
            if args.hand is not None:
                values["hand"] = args.hand
        elif args.domain == "translation":
            name, values = "translation.set", {"enabled": args.state == "on"}
        elif args.domain == "asr":
            name, values = "provider.apply", {"channel": args.channel, "provider": args.provider}
        elif args.domain == "secrets":
            name, values = f"secrets.{args.action}", {"name": args.name}
            if args.action in ("set", "verify"):
                if not args.stdin and not sys.stdin.isatty():
                    raise ValueError(
                        "Use --stdin for noninteractive credential input; refusing an unhidden prompt"
                    )
                values["value"] = (
                    sys.stdin.readline().rstrip("\r\n")
                    if args.stdin
                    else getpass.getpass("Credential: ")
                )
        elif args.domain == "text":
            name = "text.submit"
            if bool(args.stdin) == bool(args.file):
                raise ValueError("Specify exactly one of --stdin or --file for manual text")
            values = {
                "text": sys.stdin.read() if args.stdin else args.file.read_text(encoding="utf-8")
            }
        elif args.domain == "audio":
            if args.action == "target":
                name, values = "audio.target.set", {"value": args.value}
            elif args.action == "test":
                name, values = "audio.test", {"enabled": args.state == "on"}
            elif args.action == "diagnose":
                name, values = "audio.diagnose", {}
            else:
                name, values = "audio.retry", {}
        elif args.domain == "models" and args.action in ("download", "import", "delete"):
            name, values = f"models.{args.action}", {"model_id": args.model_id}
            if args.action == "download":
                values["source"] = args.source
            if args.action == "import":
                values["directory"] = str(args.dir.resolve())
        elif args.domain == "models":
            name, values = f"models.{args.action}", {"backend": args.backend}
            if args.action == "install" and args.model_id:
                values["model_ids"] = args.model_id
            if args.action == "cancel" and args.model_id:
                values["model_id"] = args.model_id
            if args.action == "prepare":
                values["verify_checksums"] = args.verify_checksums
        elif args.domain == "gemma":
            name, values = f"gemma.{args.action}", {}
        elif args.domain == "gpu":
            name, values = "gpu.discover", {}
        elif args.domain == "osc":
            name, values = "osc.discovery.retry", {}
        elif args.domain == "overlay":
            name = {
                "reset-position": "overlay.position.reset",
                "calibrate": "overlay.calibrate",
            }.get(args.action, f"overlay.{args.action}")
            if args.action in ("set", "lock"):
                values = {"enabled" if args.action == "set" else "locked": args.state == "on"}
            elif args.action == "size":
                values = {"preset": args.preset}
            elif args.action == "calibrate":
                values = {"action": args.step}
                if args.step == "change":
                    values.update(field=args.field, value=args.value)
            else:
                values = {}
        else:
            name, values = f"auth.{args.action}", {"provider": args.provider}
            if args.action == "login":
                values.update(_auth_input(args))
                values["open_browser"] = args.open_browser
        return await _submit(record, name, values, args)
    if args.domain == "operation":
        method = {"status": "operation", "wait": "wait", "cancel": "cancel"}[args.action]
        values = {"operation_id": args.operation_id}
        if method == "wait":
            values["timeout"] = args.timeout
        result = await request(record, method, values, timeout=args.timeout + 2)
        _emit(result)
        if method == "cancel" and result.get("cancellation") == "unsupported":
            return 4
        return _status_code(result, waiting=method == "wait")
    if args.domain in ("events", "logs"):
        values = (
            {
                "topics": args.topic
                or ["operation", "settings", "session_state_changed", "error", "gap"],
                "channel": args.channel,
                "include_transcripts": args.include_transcripts,
                "include_translations": args.include_translations,
                "after": args.after,
                "cursor_instance_id": args.instance_id,
            }
            if args.domain == "events"
            else {"topics": ["logs"], "after": args.after, "cursor_instance_id": args.instance_id}
        )
        levels = {"debug": 10, "info": 20, "warning": 30, "error": 40}
        async for event in follow(record, values):
            if (
                args.domain == "logs"
                and event.get("topic") == "logs"
                and levels.get(str(event.get("level", "")).lower(), 0) < levels[args.level]
            ):
                continue
            _emit(event)
        return 0
    raise ValueError("Unknown control action")


def execute(args: argparse.Namespace) -> int:
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        return 130
    except (ControlTransportError, ValueError, OSError, json.JSONDecodeError) as exc:
        code = exc.code if isinstance(exc, ControlTransportError) else "invalid_input"
        message = (
            str(exc)
            if isinstance(exc, ControlTransportError)
            else (
                "Local input or control resource could not be accessed"
                if isinstance(exc, OSError)
                else "Invalid local input or arguments"
            )
        )
        print(
            json.dumps(
                {"output_version": 1, "error": {"code": code, "message": message}},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 7 if code in ("unknown_execution", "startup_unknown") else 3
