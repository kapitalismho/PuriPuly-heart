from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from puripuly_heart.core.photo.image import PhotoImageError
from puripuly_heart.core.photo.parsing import (
    BboxReady,
    BlockComplete,
    PhotoBlockParser,
    PhotoParseError,
    SourceReady,
)

from .common import (
    capture_summary_max_requests,
    estimate_cost,
    ledger_budget,
    ledger_guard,
    load_round_study,
    load_selection,
    median_or_none,
    new_stage_dir,
    normalize_pricing,
    percentile_or_none,
    prepared_for_geometry,
    pricing_date,
    read_json,
    sum_tokens,
    usage_tokens,
    write_json,
)


def _hint_counts(blocks: list[dict]) -> dict:
    layout = Counter(block.get("layout") or "none" for block in blocks)
    font = Counter(block.get("font") or "none" for block in blocks)
    return {
        "layout": dict(sorted(layout.items())),
        "font": dict(sorted(font.items())),
    }


def _merge_hint_counts(target: dict, source: dict) -> None:
    for field in ("layout", "font"):
        bucket = target.setdefault(field, Counter())
        bucket.update(source.get(field, {}))


def _cost_summary(case_results: dict[str, dict], pricing: dict | None) -> dict:
    costs = [row.get("cost_usd") for row in case_results.values()]
    known = [
        cost for cost in costs if type(cost) in (int, float) and math.isfinite(cost) and cost >= 0
    ]
    total = len(costs)
    unknown = total - len(known)
    known_usd = sum(known)
    status = Counter(row.get("cost_status") or "unknown" for row in case_results.values())
    return {
        "currency": "USD",
        "pricing_date": pricing_date(pricing),
        "cases_total": total,
        "cases_known": len(known),
        "cases_unknown": unknown,
        "known_usd": known_usd,
        "usd": None if unknown or total == 0 else known_usd,
        "known_usd_per_photo": (known_usd / len(known)) if known else None,
        "usd_per_photo": ((known_usd / total) if unknown == 0 and total else None),
        "status": dict(sorted(status.items())),
    }


def analyze_arm_case(
    raw: dict, case: dict, pricing: dict | None = None, *, contour: bool = False
) -> tuple[dict, list[dict]]:
    google = bool(raw.get("google"))
    coordinates = raw.get("coordinates")
    parser = PhotoBlockParser(google=google, custom=coordinates is not None, contour=contour)
    prepared = prepared_for_geometry(Path(case["path"]), case["width"], case["height"])
    sent_t = raw.get("sent_t")
    events: list[dict] = []
    completed_blocks: list[dict] = []
    wire_blocks: list[dict] = []
    excluded: dict[int, str] = {}
    preparations: dict[int, dict] = {}
    first_block_ms = None
    first_delta_ms = None
    parsed_error = None
    for delta in raw.get("deltas", []):
        receive_t = delta["t"]
        if first_delta_ms is None and isinstance(sent_t, (int, float)):
            first_delta_ms = (receive_t - sent_t) * 1000.0
        at_ms = (receive_t - sent_t) * 1000.0 if isinstance(sent_t, (int, float)) else None
        try:
            parsed_events = parser.feed(delta.get("text", ""))
        except PhotoParseError as exc:
            parsed_error = str(exc)
            break
        for event in parsed_events:
            entry = {"kind": event.kind, "index": event.index, "at_ms": at_ms}
            if isinstance(event, BboxReady):
                entry["bbox"] = list(event.bbox)
                if event.contour:
                    entry["contour"] = event.contour
                if event.index not in excluded:
                    try:
                        mapped = prepared.map_box(
                            event.bbox, google=google, coordinates=coordinates
                        )
                    except PhotoImageError as error:
                        excluded[event.index] = error.code
                        mapped = None
                    if mapped is not None:
                        preparations[event.index] = {
                            "bbox": [float(value) for value in mapped.bbox],
                            "source": None,
                        }
            elif isinstance(event, SourceReady):
                entry["bbox"] = list(event.bbox)
                entry["source"] = event.source
                entry["source_line_count"] = event.source_line_count
                if event.index not in excluded:
                    if not event.source.strip():
                        excluded[event.index] = "photo_source_empty"
                    elif event.index not in preparations:
                        excluded[event.index] = "photo_box_invalid"
                    else:
                        preparations[event.index]["source"] = event.source
            elif isinstance(event, BlockComplete):
                entry["bbox"] = list(event.bbox)
                entry["layout"] = event.layout
                entry["font"] = event.font
                block = {
                    "bbox": list(event.bbox),
                    "source": event.source,
                    "translation": event.translation,
                    "layout": event.layout,
                    "font": event.font,
                }
                completed_blocks.append(block)
                if event.index not in excluded:
                    if not event.translation.strip():
                        excluded[event.index] = "photo_translation_empty"
                    elif event.index not in preparations:
                        excluded[event.index] = "photo_box_invalid"
                    else:
                        preparation = preparations[event.index]
                        wire = {
                            "block_id": event.index,
                            "bbox": preparation["bbox"],
                            "source": event.source,
                            "translation": event.translation,
                        }
                        if event.layout:
                            wire["layout"] = event.layout
                        if event.font:
                            wire["font"] = event.font
                        wire_blocks.append(wire)
                        if first_block_ms is None and at_ms is not None:
                            first_block_ms = at_ms
            events.append(entry)
    finish_error = parsed_error
    response_block_count = None
    if finish_error is None:
        try:
            finished = parser.finish()
            response_block_count = len(finished)
        except PhotoParseError as exc:
            finish_error = str(exc)
    if finish_error is not None:
        wire_blocks = []
    finished_t = raw.get("finished_t")
    terminal_ms = (
        (finished_t - sent_t) * 1000.0
        if isinstance(finished_t, (int, float)) and isinstance(sent_t, (int, float))
        else None
    )
    provider = raw.get("provider") if isinstance(raw.get("provider"), str) else None
    requested_model = raw.get("requested_model")
    if not isinstance(requested_model, str):
        requested_model = raw.get("model") if isinstance(raw.get("model"), str) else None
    tokens = usage_tokens(raw.get("usage"), provider)
    cost_usd, cost_status = estimate_cost(
        raw.get("usage"),
        provider=provider,
        model=requested_model,
        pricing=pricing,
    )
    result = {
        "arm": raw.get("arm"),
        "case": case["id"],
        "provider": provider,
        "status": raw.get("status"),
        "error_code": raw.get("error_code"),
        "sent": isinstance(sent_t, (int, float)),
        "parse_valid": finish_error is None,
        "parse_error": finish_error,
        "response_block_count": response_block_count,
        "completed_block_events": len(completed_blocks),
        "blocks": wire_blocks,
        "excluded": [
            {"index": index, "reason": reason} for index, reason in sorted(excluded.items())
        ],
        "hints": _hint_counts(completed_blocks),
        "events": events,
        "send_jpeg_sha256": raw.get("send_jpeg_sha256"),
        "first_delta_ms": first_delta_ms,
        "time_to_first_block_ms": first_block_ms,
        "terminal_ms": terminal_ms,
        "tokens": tokens,
        "cost_usd": cost_usd,
        "cost_status": cost_status,
        "usage": raw.get("usage", {}),
        "model": raw.get("model"),
        "requested_model": raw.get("requested_model"),
    }
    return result, wire_blocks


def parse_round(round_dir: Path) -> dict:
    round_dir = Path(round_dir)
    selection = load_selection(round_dir)
    study = load_round_study(round_dir)
    arms = list((study.get("arms") or {}).keys())
    if not arms:
        raise ValueError("study has no capture arms")
    cases = selection["selected"]
    try:
        pricing = normalize_pricing(study.get("pricing"))
    except ValueError:
        pricing = None
    raw_rows: dict[tuple[str, str], dict] = {}
    for arm in arms:
        for case in cases:
            raw_path = round_dir / "capture" / "arms" / arm / f"{case['id']}.json"
            if not raw_path.is_file():
                raise FileNotFoundError(
                    f"captured response missing for arm {arm} case {case['id']}: {raw_path}"
                )
            raw_rows[(arm, case["id"])] = read_json(raw_path)
    image_consistency = {
        "cases": len(cases),
        "verified": 0,
        "unverified": 0,
        "mismatched": 0,
    }
    for case in cases:
        digests = []
        for arm in arms:
            digest = raw_rows[(arm, case["id"])].get("send_jpeg_sha256")
            if isinstance(digest, str) and digest:
                digests.append(digest)
        if len(set(digests)) > 1:
            image_consistency["mismatched"] += 1
        elif len(digests) == len(arms):
            image_consistency["verified"] += 1
        else:
            image_consistency["unverified"] += 1
    if image_consistency["mismatched"]:
        raise ValueError(
            f"send image mismatch across arms in {image_consistency['mismatched']} case(s)"
        )
    max_requests = capture_summary_max_requests(round_dir)
    with ledger_guard(round_dir) as ledger_info:
        blocks_by_arm: dict[str, dict[str, list[dict]]] = {}
        arm_results: dict[str, dict] = {}
        for arm in arms:
            arm_cases: dict[str, dict] = {}
            blocks_map: dict[str, list[dict]] = {}
            hint_totals: dict = {}
            excluded_totals: Counter = Counter()
            token_rows = []
            first_block_values = []
            first_delta_values = []
            terminal_values = []
            valid_count = 0
            sent_count = 0
            status_counts: Counter = Counter()
            for case in cases:
                raw = raw_rows[(arm, case["id"])]
                result, wire_blocks = analyze_arm_case(
                    raw,
                    case,
                    pricing,
                    contour=study["arms"][arm].get("prompt", {}).get("profile") == "contour",
                )
                arm_cases[case["id"]] = result
                blocks_map[case["id"]] = wire_blocks
                _merge_hint_counts(hint_totals, result["hints"])
                for item in result["excluded"]:
                    excluded_totals[item["reason"]] += 1
                token_rows.append(result["tokens"])
                first_block_values.append(result["time_to_first_block_ms"])
                first_delta_values.append(result["first_delta_ms"])
                terminal_values.append(result["terminal_ms"])
                valid_count += int(result["parse_valid"])
                sent_count += int(result["sent"])
                status_counts[result["status"] or "unknown"] += 1
            blocks_by_arm[arm] = blocks_map
            arm_results[arm] = {
                "cases_total": len(cases),
                "sent_cases": sent_count,
                "parse_valid": valid_count,
                "parse_invalid": len(cases) - valid_count,
                "status": dict(sorted(status_counts.items())),
                "blocks_total": sum(len(blocks_map[case["id"]]) for case in cases),
                "excluded": dict(sorted(excluded_totals.items())),
                "hints": {
                    field: dict(sorted(values.items())) for field, values in hint_totals.items()
                },
                "tokens": sum_tokens(token_rows),
                "cost": _cost_summary(arm_cases, pricing),
                "timing_ms": {
                    "time_to_first_block_p50": percentile_or_none(first_block_values, 0.5),
                    "time_to_first_block_p90": percentile_or_none(first_block_values, 0.9),
                    "time_to_first_block_median": median_or_none(first_block_values),
                    "first_delta_p50": percentile_or_none(first_delta_values, 0.5),
                    "first_delta_p90": percentile_or_none(first_delta_values, 0.9),
                    "first_delta_median": median_or_none(first_delta_values),
                    "terminal_p50": percentile_or_none(terminal_values, 0.5),
                    "terminal_p90": percentile_or_none(terminal_values, 0.9),
                    "terminal_median": median_or_none(terminal_values),
                },
                "cases": arm_cases,
            }
        budget = ledger_budget(round_dir, study, max_requests=max_requests)
    parse_dir = new_stage_dir(round_dir, "parse", replace=True)
    (parse_dir / "blocks").mkdir()
    for arm, blocks_map in blocks_by_arm.items():
        write_json(parse_dir / "blocks" / f"{arm}.json", blocks_map)
    results = {
        "ledger": ledger_info,
        "budget": budget,
        "pricing": pricing,
        "image_consistency": image_consistency,
        "arms": arm_results,
    }
    write_json(parse_dir / "results.json", results)
    return {
        "ledger": ledger_info,
        "budget": budget,
        "pricing": pricing,
        "image_consistency": image_consistency,
        "arms": {
            arm: {key: value for key, value in row.items() if key != "cases"}
            for arm, row in arm_results.items()
        },
    }
