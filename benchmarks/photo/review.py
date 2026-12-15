from __future__ import annotations

import contextlib
import json
from pathlib import Path

from .common import (
    ledger_guard,
    new_stage_dir,
    read_json,
    write_json,
)

VERDICTS = (None, "+", "0", "-")


def _composite_changed(row: dict, baseline: str, candidate: str) -> bool:
    left = row["results"][baseline]["composite"]
    right = row["results"][candidate]["composite"]
    return (left["width"], left["height"], left["sha256"]) != (
        right["width"],
        right["height"],
        right["sha256"],
    )


def _slot_for(row: dict, variant: str) -> int:
    for slot, members in enumerate(row["groups"]):
        if variant in members:
            return slot
    raise ValueError(f"variant {variant} missing from case {row['id']} groups")


def _validate_judgments(data, *, run: str, baseline: str, candidate: str, case_ids: set[str]):
    if not isinstance(data, dict):
        raise ValueError("review judgments must be a JSON object")
    if data.get("run") != run:
        raise ValueError("review judgments run does not match study run")
    if data.get("baseline") != baseline or data.get("candidate") != candidate:
        raise ValueError("review judgments variants do not match this pair")
    cases = data.get("cases")
    if not isinstance(cases, list):
        raise ValueError("review judgments cases must be a list")
    votes: dict[str, dict] = {}
    for entry in cases:
        if not isinstance(entry, dict):
            raise ValueError("review judgment entry must be an object")
        case_id = entry.get("id")
        if not isinstance(case_id, str) or case_id not in case_ids:
            raise ValueError(f"review judgment has unknown case id: {case_id!r}")
        if case_id in votes:
            raise ValueError(f"duplicate review judgment for {case_id}")
        verdict = entry.get("verdict")
        note = entry.get("note", "")
        if verdict not in VERDICTS or not isinstance(note, str):
            raise ValueError(f"invalid review judgment for {case_id}")
        votes[case_id] = {"verdict": verdict, "note": note}
    return votes


def _bump(bucket: dict, verdict: str | None) -> None:
    bucket["total"] += 1
    if verdict is None:
        bucket["unreviewed"] += 1
        return
    bucket["reviewed"] += 1
    key = {"+": "improved", "0": "equal", "-": "regressed"}[verdict]
    bucket[key] += 1


def _new_bucket() -> dict:
    return {
        "total": 0,
        "reviewed": 0,
        "unreviewed": 0,
        "improved": 0,
        "equal": 0,
        "regressed": 0,
    }


def _summary_counts(
    results: dict,
    votes: dict[str, dict],
    *,
    baseline: str,
    candidate: str,
) -> dict:
    overall = _new_bucket()
    by_set: dict[str, dict] = {}
    by_type: dict[str, dict] = {}
    by_language: dict[str, dict] = {}
    changed_count = 0
    for row in results["cases"]:
        if not _composite_changed(row, baseline, candidate):
            continue
        changed_count += 1
        verdict = votes.get(row["id"], {"verdict": None}).get("verdict")
        _bump(overall, verdict)
        _bump(by_set.setdefault(row["set"], _new_bucket()), verdict)
        _bump(by_type.setdefault(row["type"], _new_bucket()), verdict)
        _bump(by_language.setdefault(row["target_language"], _new_bucket()), verdict)
    return {
        "run": results["run"],
        "baseline": baseline,
        "candidate": candidate,
        "cases_total": len(results["cases"]),
        "changed_cases": changed_count,
        "unchanged_cases": len(results["cases"]) - changed_count,
        **overall,
        "by_set": dict(sorted(by_set.items())),
        "by_type": dict(sorted(by_type.items())),
        "by_target_language": dict(sorted(by_language.items())),
    }


def review_round(
    round_dir: Path,
    *,
    baseline: str | None = None,
    candidate: str | None = None,
    judgments_file: Path | None = None,
) -> dict:
    round_dir = Path(round_dir)
    results_path = round_dir / "render" / "results.json"
    if not results_path.is_file():
        raise FileNotFoundError(f"render results missing: {results_path}")
    with ledger_guard(round_dir) as ledger_info:
        results = read_json(results_path)
        variants = results["variants"]
        baseline_name = baseline or results["baseline"]
        if baseline_name not in variants:
            raise ValueError(f"baseline variant not found: {baseline_name}")
        others = [name for name in variants if name != baseline_name]
        if candidate is None:
            if len(others) != 1:
                raise ValueError(
                    "choose --candidate when more than one non-baseline variant exists"
                )
            candidate_name = others[0]
        else:
            candidate_name = candidate
        if candidate_name not in variants or candidate_name == baseline_name:
            raise ValueError(f"invalid candidate variant: {candidate_name}")
        case_ids = {row["id"] for row in results["cases"]}
        initial_votes = None
        if judgments_file is not None:
            judgments = read_json(Path(judgments_file))
            initial_votes = _validate_judgments(
                judgments,
                run=results["run"],
                baseline=baseline_name,
                candidate=candidate_name,
                case_ids=case_ids,
            )
        review_dir = new_stage_dir(round_dir, "review", replace=True)
        changed = []
        unchanged_count = 0
        for row in results["cases"]:
            if not _composite_changed(row, baseline_name, candidate_name):
                unchanged_count += 1
                continue
            baseline_slot = _slot_for(row, baseline_name)
            candidate_slot = _slot_for(row, candidate_name)
            render_case_dir = round_dir / "render" / str(row["index"])
            original_path = render_case_dir / "original.png"
            baseline_path = render_case_dir / f"{baseline_slot}.png"
            candidate_path = render_case_dir / f"{candidate_slot}.png"
            for path in (original_path, baseline_path, candidate_path):
                if not path.is_file():
                    raise FileNotFoundError(f"render artifact missing: {path}")
            base_rel = f"../render/{row['index']}"
            crop_data = None
            focus = row.get("focus")
            if focus:
                crop_dir = review_dir / "crops" / row["id"]
                crop_dir.mkdir(parents=True, exist_ok=True)
                crop_paths = {}
                from PIL import Image

                for label, source in (
                    ("original", original_path),
                    ("baseline", baseline_path),
                    ("candidate", candidate_path),
                ):
                    target = crop_dir / f"{label}.png"
                    with Image.open(source) as image:
                        image.convert("RGB").crop(tuple(focus)).save(target)
                    crop_paths[label] = f"crops/{row['id']}/{label}.png"
                crop_data = crop_paths
            changed.append(
                {
                    "id": row["id"],
                    "set": row["set"],
                    "type": row["type"],
                    "source_language": row["source_language"],
                    "target_language": row["target_language"],
                    "original": f"{base_rel}/original.png",
                    "baseline": f"{base_rel}/{baseline_slot}.png",
                    "candidate": f"{base_rel}/{candidate_slot}.png",
                    "crop": crop_data,
                }
            )
        embedded_judgments = None
        if initial_votes is not None:
            embedded_judgments = {
                "run": results["run"],
                "baseline": baseline_name,
                "candidate": candidate_name,
                "cases": [
                    {
                        "id": item["id"],
                        "verdict": initial_votes.get(item["id"], {}).get("verdict"),
                        "note": initial_votes.get(item["id"], {}).get("note", ""),
                    }
                    for item in changed
                ],
            }
        page_data = {
            "run": results["run"],
            "baseline": baseline_name,
            "candidate": candidate_name,
            "changed_count": len(changed),
            "unchanged_count": unchanged_count,
            "cases": changed,
        }
        template = (Path(__file__).with_name("paired_review.html")).read_text(encoding="utf-8")
        data_json = json.dumps(page_data, ensure_ascii=False).replace("</", "<\\/")
        judgments_json = json.dumps(embedded_judgments, ensure_ascii=False).replace("</", "<\\/")
        html = template.replace("__REVIEW_DATA__", data_json).replace(
            "__JUDGMENTS_DATA__", judgments_json
        )
        (review_dir / "index.html").write_text(html, encoding="utf-8")
    return {
        "page": str(review_dir / "index.html"),
        "run": results["run"],
        "baseline": baseline_name,
        "candidate": candidate_name,
        "changed_cases": len(changed),
        "unchanged_cases": unchanged_count,
        "unreviewed": sum(
            1
            for item in changed
            if embedded_judgments is None
            or initial_votes.get(item["id"], {}).get("verdict") is None
        ),
        "ledger": ledger_info,
    }


def review_summary_round(
    round_dir: Path,
    judgments_path: Path,
    *,
    output_path: Path | None = None,
) -> dict:
    round_dir = Path(round_dir)
    results_path = round_dir / "render" / "results.json"
    if not results_path.is_file():
        raise FileNotFoundError(f"render results missing: {results_path}")
    if output_path is not None and Path(output_path).exists():
        raise FileExistsError(f"summary output already exists: {output_path}")
    with ledger_guard(round_dir) as ledger_info:
        results = read_json(results_path)
        judgments = read_json(Path(judgments_path))
        if not isinstance(judgments, dict):
            raise ValueError("review judgments must be a JSON object")
        baseline = judgments.get("baseline")
        candidate = judgments.get("candidate")
        if (
            baseline not in results["variants"]
            or candidate not in results["variants"]
            or baseline == candidate
        ):
            raise ValueError("review judgments variants are not valid for these results")
        case_ids = {row["id"] for row in results["cases"]}
        votes = _validate_judgments(
            judgments,
            run=results["run"],
            baseline=baseline,
            candidate=candidate,
            case_ids=case_ids,
        )
        summary = _summary_counts(results, votes, baseline=baseline, candidate=candidate)
    summary["ledger"] = ledger_info
    if output_path is not None:
        output_path = Path(output_path)
        if output_path.exists():
            raise FileExistsError(f"summary output already exists: {output_path}")
        write_json(output_path, summary)
    return summary


def _read_answer_js(path: Path) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"answer.js is invalid: {path}")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("answer.js must contain an object")
    return data


def blind_summary(
    export_path: Path,
    *,
    round_dir: Path | None = None,
    answer_path: Path | None = None,
    results_path: Path | None = None,
    output_path: Path | None = None,
) -> dict:
    if round_dir is not None:
        round_dir = Path(round_dir)
        answer_path = Path(answer_path) if answer_path else round_dir / "render" / "answer.js"
        results_path = Path(results_path) if results_path else round_dir / "render" / "results.json"
    if answer_path is None or results_path is None:
        raise ValueError("supply --round or both --answer and --results")
    if not Path(answer_path).is_file():
        raise FileNotFoundError(f"answer.js missing: {answer_path}")
    if not Path(results_path).is_file():
        raise FileNotFoundError(f"render results missing: {results_path}")
    guard = ledger_guard(round_dir) if round_dir is not None else contextlib.nullcontext({})
    with guard as ledger_info:
        results = read_json(Path(results_path))
        answer = _read_answer_js(Path(answer_path))
        export = read_json(Path(export_path))
        if not isinstance(export, dict):
            raise ValueError("blind export must be a JSON object")
        if export.get("run") != results.get("run"):
            raise ValueError("blind export run does not match render results")
        variants = answer.get("variants")
        groups = answer.get("groups")
        cases = results.get("cases")
        if (
            not isinstance(variants, list)
            or not isinstance(groups, list)
            or not isinstance(cases, list)
        ):
            raise ValueError("blind answer or results shape is invalid")
        if "variants" in results and variants != results["variants"]:
            raise ValueError("answer.js variants do not match render results")
        if len(groups) != len(cases):
            raise ValueError("answer.js groups do not match render cases")
        if cases and "groups" in cases[0] and groups != [row["groups"] for row in results["cases"]]:
            raise ValueError("answer.js groups do not match render results groups")
        votes = export.get("votes")
        if not isinstance(votes, list) or len(votes) != len(cases):
            raise ValueError("blind export votes do not match render cases")
        first_place = {name: 0 for name in variants}
        sole_first_place = {name: 0 for name in variants}
        no_difference = 0
        all_poor = 0
        unreviewed = 0
        per_case = []
        for index, (vote, case) in enumerate(zip(votes, cases, strict=True)):
            if not isinstance(vote, dict):
                raise ValueError(f"invalid blind vote for case {case['id']}")
            pick = vote.get("pick")
            note = vote.get("note", "")
            if not isinstance(note, str):
                raise ValueError(f"invalid blind note for case {case['id']}")
            winners: list[str] = []
            if pick == "equal":
                verdict = "no_difference"
                no_difference += 1
            elif pick == "reject":
                verdict = "all_poor"
                all_poor += 1
            elif (
                isinstance(pick, list)
                and all(type(slot) is int and 0 <= slot < len(groups[index]) for slot in pick)
                and len(set(pick)) == len(pick)
            ):
                if not pick:
                    verdict = "unreviewed"
                    unreviewed += 1
                else:
                    verdict = "first_place"
                    winners = sorted(
                        {member for slot in pick for member in groups[index][slot]},
                        key=variants.index,
                    )
                    for name in winners:
                        first_place[name] += 1
                    if len(winners) == 1:
                        sole_first_place[winners[0]] += 1
            else:
                raise ValueError(f"invalid blind pick for case {case['id']}")
            per_case.append(
                {
                    "index": index,
                    "id": case["id"],
                    "verdict": verdict,
                    "pick": pick,
                    "variants": winners,
                    "note": note,
                }
            )
        summary = {
            "run": results["run"],
            "variants": variants,
            "first_place": first_place,
            "sole_first_place": sole_first_place,
            "no_difference": no_difference,
            "all_poor": all_poor,
            "unreviewed": unreviewed,
            "cases": per_case,
        }
    if round_dir is not None:
        summary["ledger"] = ledger_info
    if output_path is not None:
        output_path = Path(output_path)
        if output_path.exists():
            raise FileExistsError(f"blind summary output already exists: {output_path}")
        write_json(output_path, summary)
    return summary
