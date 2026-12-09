from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="puripuly", description="Local application control (JSON output protocol v1)"
    )
    parser.add_argument(
        "--config", type=Path, help="Settings file identity (default: user settings)"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30,
        help="Client wait timeout in seconds; timeout never retries mutations",
    )
    sub = parser.add_subparsers(dest="domain", required=True)
    app = sub.add_parser("app", help="List, start, discover, stop, and restart hosts")
    app_sub = app.add_subparsers(dest="action", required=True)
    for name in ("start", "restart"):
        p = app_sub.add_parser(name)
        mode = p.add_mutually_exclusive_group()
        mode.add_argument(
            "--background", action="store_true", help="Run independently of the launching terminal"
        )
        mode.add_argument("--foreground", action="store_true", help="Run until stopped or Ctrl+C")
    for name in ("list", "status", "discover"):
        app_sub.add_parser(name)
    app_sub.add_parser("stop").add_argument(
        "--no-wait",
        action="store_true",
        help="Return accepted shutdown receipt without observing host termination",
    )
    sub.add_parser(
        "capabilities", help="Discover available queries, commands, arguments, and choices"
    )
    query = sub.add_parser("query", help="Run a named, side-effect-free application query")
    query.add_argument("name", help="Name from capabilities, e.g. settings.current")
    _json_arguments(query)
    command = sub.add_parser("command", help="Submit a named application command")
    command.add_argument("name", help="Name from capabilities, e.g. provider.apply")
    _json_arguments(command)
    command.add_argument("--expected-revision", type=int)
    command.add_argument(
        "--no-wait", action="store_true", help="Return accepted operation ID immediately"
    )
    command.add_argument(
        "--request-id", help="Stable caller id for deduplication after uncertain delivery"
    )
    operation = sub.add_parser("operation", help="Inspect, wait for, or cancel an operation")
    op_sub = operation.add_subparsers(dest="action", required=True)
    for name in ("status", "wait", "cancel"):
        op_sub.add_parser(name).add_argument("operation_id")
    events = sub.add_parser("events", help="Follow independent bounded application events")
    event_sub = events.add_subparsers(dest="action", required=True)
    follow_parser = event_sub.add_parser("follow")
    follow_parser.add_argument(
        "--topic", action="append", default=[], help="Subscribed topic, repeatable"
    )
    follow_parser.add_argument("--channel", choices=("self", "peer"))
    follow_parser.add_argument(
        "--include-transcripts", action="store_true", help="Explicitly request recognition content"
    )
    follow_parser.add_argument(
        "--include-translations", action="store_true", help="Explicitly request translated content"
    )
    follow_parser.add_argument(
        "--after", type=int, help="Resume after a received nonnegative sequence number"
    )
    follow_parser.add_argument("--instance-id", help="Originating host identity for replay cursor")
    logs = sub.add_parser("logs", help="Follow bounded, content-redacted application logs")
    logs_sub = logs.add_subparsers(dest="action", required=True)
    log_follow = logs_sub.add_parser("follow")
    log_follow.add_argument(
        "--level", choices=("debug", "info", "warning", "error"), default="warning"
    )
    log_follow.add_argument("--after", type=int, help="Replay after an event sequence")
    log_follow.add_argument("--instance-id", help="Originating host identity for replay cursor")
    secret = sub.add_parser("secrets", help="Set a secret without exposing it in process arguments")
    secret_sub = secret.add_subparsers(dest="action", required=True)
    secret_set = secret_sub.add_parser("set")
    secret_set.add_argument("name", help="Secret identifier from capabilities")
    secret_set.add_argument(
        "--stdin",
        action="store_true",
        help="Read secret from standard input instead of a hidden prompt",
    )
    secret_set.add_argument("--no-wait", action="store_true")
    secret_sub.add_parser("delete").add_argument("name")
    secret_sub.add_parser("presence")
    secret_verify = secret_sub.add_parser("verify")
    secret_verify.add_argument("name")
    secret_verify.add_argument(
        "--stdin",
        action="store_true",
        help="Read credential to verify from standard input instead of a hidden prompt",
    )
    capture = sub.add_parser("capture", help="Control self or peer capture")
    cap_sub = capture.add_subparsers(dest="action", required=True)
    cap_set = cap_sub.add_parser("set")
    cap_set.add_argument("channel", choices=("self", "peer"))
    cap_set.add_argument("state", choices=("on", "off"))
    cap_set.add_argument("--no-wait", action="store_true")
    cap_set.add_argument(
        "--accept-peer-terms",
        action="store_true",
        help="Explicitly accept the terms shown by capture terms and enable peer capture",
    )
    cap_sub.add_parser("terms", help="Read peer-translation terms and current consent")
    voice_input = sub.add_parser("voice-input", help="Control runtime-only SteamVR gesture input")
    voice_sub = voice_input.add_subparsers(dest="action", required=True)
    voice_sub.add_parser("status")
    interpret = voice_sub.add_parser(
        "interpret", help="Classify a finalized command without applying it"
    )
    interpret.add_argument(
        "--stdin", action="store_true", required=True, help="Read private transcript from stdin"
    )
    voice_set = voice_sub.add_parser("set")
    voice_set.add_argument("state", choices=("on", "off"))
    voice_set.add_argument("--hand", choices=("left", "right"), help="Selected hand (default left)")
    voice_set.add_argument("--no-wait", action="store_true")
    translation_set = (
        sub.add_parser("translation", help="Control translation")
        .add_subparsers(dest="action", required=True)
        .add_parser("set")
    )
    translation_set.add_argument("state", choices=("on", "off"))
    translation_set.add_argument("--no-wait", action="store_true")
    asr = sub.add_parser("asr", help="Inspect and change selected ASR providers")
    asr_sub = asr.add_subparsers(dest="action", required=True)
    asr_sub.add_parser("status")
    asr_set = asr_sub.add_parser("set")
    asr_set.add_argument("--channel", choices=("self", "peer", "both"), required=True)
    asr_set.add_argument("--provider", required=True)
    asr_set.add_argument("--no-wait", action="store_true")
    cap_sub.add_parser("status")
    audio = sub.add_parser(
        "audio", help="Discover audio devices, set the loopback target, and test audio"
    )
    audio_sub = audio.add_subparsers(dest="action", required=True)
    audio_sub.add_parser("devices").add_subparsers(dest="verb", required=True).add_parser("list")
    audio_sub.add_parser("processes").add_subparsers(dest="verb", required=True).add_parser("list")
    audio_target = audio_sub.add_parser("target").add_subparsers(dest="verb", required=True)
    audio_target.add_parser("status")
    audio_target_set = audio_target.add_parser("set")
    audio_target_set.add_argument("value")
    audio_target_set.add_argument("--no-wait", action="store_true")
    audio_sub.add_parser("retry").add_argument("--no-wait", action="store_true")
    audio_test = audio_sub.add_parser("test")
    audio_test.add_argument("state", choices=("on", "off"))
    audio_test.add_argument("--no-wait", action="store_true")
    audio_sub.add_parser("diagnose").add_argument("--no-wait", action="store_true")
    settings = sub.add_parser("settings", help="Inspect choices and apply typed settings changes")
    settings_sub = settings.add_subparsers(dest="action", required=True)
    for name in ("current", "choices"):
        settings_sub.add_parser(name)
    apply = settings_sub.add_parser("apply")
    _json_arguments(apply)
    apply.add_argument("--expected-revision", type=int)
    apply.add_argument("--no-wait", action="store_true")
    presets = sub.add_parser("presets", help="Inspect, save, rename, and apply full presets")
    presets_sub = presets.add_subparsers(dest="action", required=True)
    presets_sub.add_parser("inspect").add_argument(
        "--include-configuration", action="store_true", help="Include local provider options"
    )
    for name in ("save", "rename", "apply"):
        preset = presets_sub.add_parser(name)
        preset.add_argument("--expected-revision", type=int)
        preset.add_argument("--no-wait", action="store_true")
        if name == "apply":
            preset.add_argument("selector", metavar="SLOT_OR_ALIAS")
            preset.add_argument("--slot-revision", type=int)
        else:
            preset.add_argument("slot", type=int, choices=(1, 2, 3))
            if name == "rename":
                preset.add_argument("alias")
    text = sub.add_parser("text", help="Submit manual text through the normal pipeline")
    text_sub = text.add_subparsers(dest="action", required=True)
    submit = text_sub.add_parser("submit")
    submit.add_argument("--stdin", action="store_true", help="Read content from standard input")
    submit.add_argument("--file", type=Path, help="Read UTF-8 content from a file")
    submit.add_argument("--no-wait", action="store_true")
    models = sub.add_parser(
        "models",
        help="Inspect, download, import, delete, install, retry or cancel local models",
    )
    models_sub = models.add_subparsers(dest="action", required=True)
    models_sub.add_parser("status")
    for action in ("install", "prepare", "cancel", "retry"):
        model_action = models_sub.add_parser(action)
        model_action.add_argument(
            "--backend",
            choices=("gpu",) if action == "retry" else ("cpu", "gpu"),
            default="cpu" if action == "prepare" else "gpu",
        )
        model_action.add_argument("--no-wait", action="store_true")
        if action == "install":
            model_action.add_argument("--model-id", action="append", default=[])
        if action == "cancel":
            model_action.add_argument("--model-id")
        if action == "prepare":
            model_action.add_argument("--verify-checksums", action="store_true")
    for action in ("download", "import", "delete"):
        asset_action = models_sub.add_parser(action)
        asset_action.add_argument("--model-id", required=True)
        asset_action.add_argument("--no-wait", action="store_true")
        if action == "download":
            asset_action.add_argument(
                "--source",
                choices=("auto", "huggingface", "modelscope", "hf-mirror"),
                default="auto",
            )
        if action == "import":
            asset_action.add_argument("--dir", type=Path, required=True)
    gemma = sub.add_parser("gemma", help="Prepare or cancel managed Gemma assets")
    gemma_sub = gemma.add_subparsers(dest="action", required=True)
    for action in ("prepare", "cancel"):
        gemma_sub.add_parser(action).add_argument("--no-wait", action="store_true")
    gpu = sub.add_parser("gpu", help="Inspect and discover GPU devices")
    gpu_sub = gpu.add_subparsers(dest="action", required=True)
    gpu_sub.add_parser("status")
    gpu_sub.add_parser("discover").add_argument("--no-wait", action="store_true")
    overlay = sub.add_parser("overlay", help="Inspect and control overlay output")
    overlay_sub = overlay.add_subparsers(dest="action", required=True)
    overlay_sub.add_parser("status")
    for action in ("set", "lock"):
        overlay_set = overlay_sub.add_parser(action)
        overlay_set.add_argument("state", choices=("on", "off"))
        overlay_set.add_argument("--no-wait", action="store_true")
    overlay_size = overlay_sub.add_parser("size")
    overlay_size.add_argument("preset")
    overlay_size.add_argument("--no-wait", action="store_true")
    overlay_sub.add_parser("reset-position").add_argument("--no-wait", action="store_true")
    calibrate = overlay_sub.add_parser("calibrate")
    calibrate.add_argument("step", choices=("begin", "change", "apply", "cancel"))
    calibrate.add_argument(
        "--field",
        choices=("anchor", "offset_x", "offset_y", "distance", "text_scale", "background_alpha"),
    )
    calibrate.add_argument("--value", help="Anchor name or finite numeric calibration value")
    calibrate.add_argument("--no-wait", action="store_true")
    osc = sub.add_parser(
        "osc", help="Inspect OSC output or run bounded automatic discovery recovery"
    )
    osc_sub = osc.add_subparsers(dest="action", required=True)
    osc_sub.add_parser("status")
    osc_discovery = osc_sub.add_parser("discovery")
    osc_discovery_sub = osc_discovery.add_subparsers(dest="step", required=True)
    osc_discovery_sub.add_parser("retry").add_argument("--no-wait", action="store_true")
    auth = sub.add_parser("auth", help="Inspect, authorize and remove account login")
    auth_sub = auth.add_subparsers(dest="action", required=True)
    auth_sub.add_parser("status")
    auth_login = auth_sub.add_parser("login")
    auth_login.add_argument("provider", choices=("qq", "discord", "openrouter", "chatgpt"))
    auth_login.add_argument(
        "--stdin", action="store_true", help="Read protected JSON fields from stdin"
    )
    auth_login.add_argument(
        "--open-browser", action="store_true", help="Explicitly open the authorization URL"
    )
    auth_login.add_argument("--no-wait", action="store_true")
    auth_logout = auth_sub.add_parser("logout")
    auth_logout.add_argument("provider", choices=("qq", "discord", "openrouter", "chatgpt"))
    auth_logout.add_argument("--no-wait", action="store_true")
    return parser


def _json_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--arguments", help="Typed JSON object (never use for secrets or conversation content)"
    )
    group.add_argument("--file", type=Path, help="UTF-8 file containing typed JSON object")


def _normalize_options(argv: list[str]) -> list[str]:
    global_options: list[str] = []
    remainder: list[str] = []
    index = 0
    while index < len(argv):
        option = argv[index]
        if option in ("--json", "--wait"):
            index += 1
            continue
        if option in ("--config", "--timeout"):
            if index + 1 >= len(argv):
                remainder.append(option)
                index += 1
                continue
            global_options.extend((option, argv[index + 1]))
            index += 2
            continue
        remainder.append(option)
        index += 1
    return global_options + remainder


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(_normalize_options(sys.argv[1:] if argv is None else argv))
    if args.config is None:
        from puripuly_heart.config.paths import default_settings_path

        args.config = default_settings_path()
    if not 0 < args.timeout <= 3600:
        parser.error("--timeout must be between 0 and 3600 seconds")

    from puripuly_heart.cli.commands import execute

    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
