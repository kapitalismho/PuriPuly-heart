from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .capture import capture_round
from .parse import parse_round
from .render import render_round
from .replay import replay_round
from .review import blind_summary, review_round, review_summary_round
from .select import parse_focus, select_round


def _print(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(
        description="Reusable local photo translation benchmark. Rounds are private local directories."
    )
    commands = command.add_subparsers(dest="command", required=True)

    select = commands.add_parser("select", help="Select photos and verify manifest hashes")
    select.add_argument("--round", type=Path, required=True)
    select.add_argument("--manifest", type=Path)
    select.add_argument("--study", type=Path)
    select.add_argument("--set", action="append", dest="sets")
    select.add_argument("--id", action="append", dest="ids")
    select.add_argument("--type", action="append", dest="types")
    select.add_argument("--target-language", action="append", dest="target_languages")
    select.add_argument("--limit", type=int)
    select.add_argument("--focus", action="append", default=[])

    capture = commands.add_parser("capture", help="Capture provider responses once within a budget")
    capture.add_argument("--round", type=Path, required=True)
    capture.add_argument("--max-requests", type=int, required=True)
    capture.add_argument("--arm", action="append", dest="arms")
    capture.add_argument("--case", action="append", dest="cases")
    capture.add_argument(
        "--gemini-key-env",
        metavar="NAME",
        help="Environment variable holding the paid Gemini API key (never the key itself)",
    )
    capture.add_argument(
        "--openai-key-env",
        metavar="NAME",
        help="Environment variable holding the paid OpenAI API key (never the key itself)",
    )

    parse = commands.add_parser("parse", help="Replay saved streams through PhotoBlockParser")
    parse.add_argument("--round", type=Path, required=True)

    render = commands.add_parser("render", help="Render offline variants and compare results")
    render.add_argument("--round", type=Path, required=True)
    render.add_argument("--workers", type=int, default=1)
    render.add_argument("--baseline")
    render.add_argument("--variant", action="append", dest="variants")
    render.add_argument("--timing", type=int, default=0)
    render.add_argument("--blind", action="store_true")

    review = commands.add_parser("review", help="Generate the non-blind paired review page")
    review.add_argument("--round", type=Path, required=True)
    review.add_argument("--baseline")
    review.add_argument("--candidate")
    review.add_argument("--judgments", type=Path)

    review_summary = commands.add_parser(
        "review-summary", help="Summarize a saved non-blind review JSON"
    )
    review_summary.add_argument("--round", type=Path, required=True)
    review_summary.add_argument("--judgments", type=Path, required=True)
    review_summary.add_argument("--output", type=Path)

    blind = commands.add_parser(
        "blind-summary", help="Summarize an exported blind ballot with answer.js and results.json"
    )
    blind.add_argument("export", type=Path)
    blind.add_argument("--round", type=Path)
    blind.add_argument("--answer", type=Path)
    blind.add_argument("--results", type=Path)
    blind.add_argument("--output", type=Path)

    replay = commands.add_parser("replay", help="Replay cached responses through the app owner")
    replay.add_argument("--round", type=Path, required=True)
    replay.add_argument("--variant")
    replay.add_argument("--case", action="append", dest="cases")
    replay.add_argument("--count", type=int, default=3)
    return command


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "select":
            study_path = args.study.resolve() if args.study else None
            study = json.loads(study_path.read_text(encoding="utf-8")) if study_path else None
            base = study_path.parent if study_path else Path.cwd()
            manifest = args.manifest
            if manifest is None:
                if not study or not study.get("manifest"):
                    raise ValueError("select requires --manifest or study.manifest")
                manifest = Path(study["manifest"])
                if not manifest.is_absolute():
                    manifest = base / manifest
            focus = {}
            for text in args.focus:
                case_id, bounds = parse_focus(text)
                focus[case_id] = bounds
            result = select_round(
                args.round,
                manifest_path=manifest,
                study=study,
                study_base=base,
                sets=args.sets,
                ids=args.ids,
                types=args.types,
                target_languages=args.target_languages,
                limit=args.limit,
                focus=focus or None,
            )
            _print(result)
            return 0
        if args.command == "capture":
            result = capture_round(
                args.round,
                max_requests=args.max_requests,
                arms=args.arms,
                case_ids=args.cases,
                gemini_key_env=args.gemini_key_env,
                openai_key_env=args.openai_key_env,
            )
            _print(result)
            return (
                0
                if result["failed"] == 0
                and result["cancelled_requests"] == 0
                and not result["cancelled"]
                else 1
            )
        if args.command == "parse":
            _print(parse_round(args.round))
            return 0
        if args.command == "render":
            _print(
                render_round(
                    args.round,
                    workers=args.workers,
                    baseline=args.baseline,
                    timing=args.timing,
                    blind=args.blind,
                    variants=args.variants,
                )
            )
            return 0
        if args.command == "review":
            _print(
                review_round(
                    args.round,
                    baseline=args.baseline,
                    candidate=args.candidate,
                    judgments_file=args.judgments,
                )
            )
            return 0
        if args.command == "review-summary":
            _print(review_summary_round(args.round, args.judgments, output_path=args.output))
            return 0
        if args.command == "blind-summary":
            _print(
                blind_summary(
                    args.export,
                    round_dir=args.round,
                    answer_path=args.answer,
                    results_path=args.results,
                    output_path=args.output,
                )
            )
            return 0
        if args.command == "replay":
            _print(
                replay_round(
                    args.round,
                    variant=args.variant,
                    cases=args.cases,
                    count=args.count,
                )
            )
            return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
