from __future__ import annotations

from collections import Counter
from pathlib import Path

from puripuly_heart.core.photo.prompt import PHOTO_PROMPT_PROFILES

from .common import (
    normalize_pricing,
    read_json,
    resolve_study_path,
    safe_arm_name,
    safe_case_id,
    sha256_file,
    validate_google_arm_options,
    working_size,
    write_json,
)

PROVIDERS = ("gemini", "openai", "luna", "custom")


def prompt_options(name: str, arm: dict) -> dict:
    prompt = arm.get("prompt", {})
    if not isinstance(prompt, dict):
        raise ValueError(f"arm {name!r} prompt must be an object")
    options = {key: prompt.get(key, True) for key in ("layout", "font")}
    for field, value in options.items():
        if type(value) is not bool:
            raise ValueError(f"arm {name!r} prompt {field} must be a boolean")
    profile = prompt.get("profile", "current")
    if profile != "current":
        if (
            profile not in PHOTO_PROMPT_PROFILES
            or arm.get("provider") not in ("gemini", "openai")
            or (profile == "contour" and arm["provider"] != "gemini")
            or not all(options.values())
        ):
            raise ValueError(f"arm {name!r} unsupported prompt profile or layout")
        options["profile"] = profile
    return options


def normalize_study(study: dict, base_dir: Path) -> dict:
    if not isinstance(study, dict):
        raise ValueError("study file must contain a JSON object")
    result: dict = {}
    common = study.get("common", {})
    if common is not None:
        if not isinstance(common, dict):
            raise ValueError("study common must be an object")
        normalized_common = dict(common)
        for field in ("model_path", "runtime_path"):
            if normalized_common.get(field):
                normalized_common[field] = resolve_study_path(base_dir, normalized_common[field])
        result["common"] = normalized_common
    arms = study.get("arms", {})
    if arms is not None:
        if not isinstance(arms, dict):
            raise ValueError("study arms must be an object")
        normalized_arms = {}
        for name, arm in arms.items():
            safe_arm_name(name)
            if not isinstance(arm, dict):
                raise ValueError(f"arm {name!r} must be an object")
            provider = arm.get("provider")
            if provider not in PROVIDERS:
                raise ValueError(f"arm {name!r} has unsupported provider: {provider!r}")
            validate_google_arm_options(name, provider, arm)
            normalized = dict(arm)
            normalized["prompt"] = prompt_options(name, arm)
            if provider == "custom":
                coordinates = arm.get("coordinates")
                model = str(arm.get("model", "")).strip()
                if coordinates in (None, "auto") and model:
                    from puripuly_heart.core.photo.coordinates import inferred_coordinates

                    inferred = inferred_coordinates(model)
                    if inferred is None:
                        raise ValueError(
                            f"arm {name!r} custom provider requires explicit coordinates"
                        )
                    normalized["coordinates"] = inferred
                elif coordinates not in (
                    None,
                    "auto",
                    "normalized_xyxy",
                    "normalized_yxyx",
                    "pixel_xyxy",
                ):
                    raise ValueError(
                        f"arm {name!r} custom coordinates are invalid: {coordinates!r}"
                    )
            normalized_arms[name] = normalized
        result["arms"] = normalized_arms
    variants = study.get("variants", {})
    if variants is not None:
        if not isinstance(variants, dict):
            raise ValueError("study variants must be an object")
        normalized_variants = {}
        for name, variant in variants.items():
            safe_arm_name(name)
            if not isinstance(variant, dict):
                raise ValueError(f"variant {name!r} must be an object")
            renderer = variant.get("renderer")
            if not isinstance(renderer, str) or not renderer:
                raise ValueError(f"variant {name!r} requires a renderer path")
            normalized = dict(variant)
            normalized["renderer"] = resolve_study_path(base_dir, renderer)
            for field in ("model_path", "runtime_path"):
                if variant.get(field):
                    normalized[field] = resolve_study_path(base_dir, variant[field])
            env = variant.get("env", {})
            if not isinstance(env, dict):
                raise ValueError(f"variant {name!r} env must be an object")
            normalized_env = {}
            for key, value in env.items():
                if not isinstance(key, str) or not isinstance(value, str):
                    raise ValueError(f"variant {name!r} env values must be strings")
                if key == "PURIPULY_PHOTO_FONT_DIR":
                    value = resolve_study_path(base_dir, value)
                normalized_env[key] = value
            normalized["env"] = normalized_env
            normalized_variants[name] = normalized
        result["variants"] = normalized_variants
    if "selection" in study:
        selection = study["selection"]
        if selection is not None:
            if not isinstance(selection, dict):
                raise ValueError("study selection must be an object")
            result["selection"] = dict(selection)
    if "baseline" in study:
        baseline = study["baseline"]
        if result.get("variants") and baseline not in result["variants"]:
            raise ValueError(f"baseline variant not found: {baseline!r}")
        result["baseline"] = baseline
    if "pricing" in study:
        result["pricing"] = normalize_pricing(study["pricing"])
    for field in ("review", "replay"):
        if field in study:
            if not isinstance(study[field], dict):
                raise ValueError(f"study {field} must be an object")
            result[field] = study[field]
    return result


def parse_focus(text: str) -> tuple[str, list[int]]:
    if "=" not in text:
        raise ValueError("focus must use ID=x0,y0,x1,y1")
    case_id, raw = text.split("=", 1)
    parts = raw.split(",")
    if len(parts) != 4:
        raise ValueError("focus must use ID=x0,y0,x1,y1")
    try:
        values = [int(part.strip()) for part in parts]
    except ValueError:
        raise ValueError("focus coordinates must be integers") from None
    return case_id.strip(), values


def _counts(photos: list[dict]) -> dict:
    return {
        "total": len(photos),
        "by_set": dict(sorted(Counter(item["set"] for item in photos).items())),
        "by_type": dict(sorted(Counter(item["type"] for item in photos).items())),
        "by_target_language": dict(
            sorted(Counter(item["target_language"] for item in photos).items())
        ),
    }


def select_round(
    round_dir: Path,
    *,
    manifest_path: Path,
    study: dict | None = None,
    study_base: Path | None = None,
    sets: list[str] | None = None,
    ids: list[str] | None = None,
    types: list[str] | None = None,
    target_languages: list[str] | None = None,
    limit: int | None = None,
    focus: dict[str, list[int]] | None = None,
) -> dict:
    round_dir = Path(round_dir)
    if round_dir.exists():
        raise FileExistsError(f"round directory already exists: {round_dir}")
    study = study or {}
    base = Path(study_base or Path.cwd())
    normalized_study = normalize_study(study, base)
    selection_config = study.get("selection", {})
    if not isinstance(selection_config, dict):
        raise ValueError("study selection must be an object")
    filters = {
        "sets": sets if sets is not None else selection_config.get("sets"),
        "ids": ids if ids is not None else selection_config.get("ids"),
        "types": types if types is not None else selection_config.get("types"),
        "target_languages": (
            target_languages
            if target_languages is not None
            else selection_config.get("target_languages")
        ),
        "limit": limit if limit is not None else selection_config.get("limit"),
    }
    resolved_focus: dict[str, list[int]] = {}
    configured_focus = selection_config.get("focus", {})
    if configured_focus is not None:
        if not isinstance(configured_focus, dict):
            raise ValueError("study selection focus must be an object")
        for case_id, value in configured_focus.items():
            if (
                not isinstance(value, list)
                or len(value) != 4
                or any(type(item) is not int for item in value)
            ):
                raise ValueError(f"focus for {case_id} must contain four integers")
            resolved_focus[str(case_id)] = list(value)
    if focus:
        resolved_focus.update(focus)
    manifest_path = Path(manifest_path)
    manifest = read_json(manifest_path)
    photos = manifest.get("photos")
    if not isinstance(photos, list) or not photos:
        raise ValueError("manifest has no photos")
    manifest_ids = {photo.get("id") for photo in photos}
    if filters["ids"]:
        missing_ids = [case_id for case_id in filters["ids"] if case_id not in manifest_ids]
        if missing_ids:
            raise ValueError(f"unknown photo ids: {', '.join(missing_ids)}")
    selected = []
    for photo in photos:
        if filters["sets"] and photo.get("set") not in filters["sets"]:
            continue
        if filters["ids"] and photo.get("id") not in filters["ids"]:
            continue
        if filters["types"] and photo.get("type") not in filters["types"]:
            continue
        if (
            filters["target_languages"]
            and photo.get("target_language") not in filters["target_languages"]
        ):
            continue
        selected.append(photo)
    if not selected:
        raise ValueError("selection matched no photos")
    selected_limit = filters["limit"]
    if selected_limit is not None:
        if type(selected_limit) is not int or selected_limit < 1:
            raise ValueError("selection limit must be a positive integer")
        selected = selected[:selected_limit]
    manifest_root = manifest_path.resolve().parent
    selected_ids = {photo["id"] for photo in selected}
    unknown_focus = sorted(set(resolved_focus) - selected_ids)
    if unknown_focus:
        raise ValueError(f"focus references unselected photos: {', '.join(unknown_focus)}")
    rows = []
    for photo in selected:
        case_id = safe_case_id(photo["id"])
        for field in (
            "set",
            "type",
            "source_language",
            "target_language",
            "width",
            "height",
            "sha256",
            "file",
        ):
            if field not in photo:
                raise ValueError(f"photo {case_id} manifest entry missing {field}")
        if photo.get("id") != case_id:
            raise ValueError(f"invalid photo id in manifest: {photo.get('id')!r}")
        source_path = (manifest_root / photo["file"]).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"selected photo missing: {case_id}")
        measured = sha256_file(source_path)
        if measured != photo["sha256"]:
            raise ValueError(f"selected photo hash mismatch: {case_id}")
        width, height = photo["width"], photo["height"]
        if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
            raise ValueError(f"photo {case_id} dimensions are invalid")
        if not isinstance(photo["file"], str) or not photo["file"]:
            raise ValueError(f"photo {case_id} file is invalid")
        size = working_size(width, height)
        crop = resolved_focus.get(case_id)
        if crop is not None:
            x0, y0, x1, y1 = crop
            if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
                raise ValueError(
                    f"focus for {case_id} is outside working image {size[0]}x{size[1]}"
                )
        row = {
            "id": case_id,
            "set": photo["set"],
            "type": photo["type"],
            "source_language": photo["source_language"],
            "target_language": photo["target_language"],
            "orientation": photo.get("orientation"),
            "width": width,
            "height": height,
            "sha256": measured,
            "path": str(source_path),
            "working_size": size,
            "focus": crop,
        }
        for optional in ("issue646_case", "note"):
            if optional in photo:
                row[optional] = photo[optional]
        rows.append(row)
    summary = _counts(rows)
    round_dir.mkdir(parents=True)
    write_json(
        round_dir / "selection.json",
        {
            "manifest_version": manifest.get("version"),
            "selected": rows,
            "counts": summary,
        },
    )
    write_json(round_dir / "study.json", normalized_study)
    write_json(round_dir / "selection-summary.json", summary)
    return summary
