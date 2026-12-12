"""Compare exact decoded trial pixels and bind offline observations to live admission."""

from __future__ import annotations

import hashlib
import re
from functools import cache
from itertools import product
from pathlib import Path

if __package__:
    from . import vr_caption_context_stock as stock
else:
    import vr_caption_context_stock as stock

EXPECTED = {
    "static": {"held", "idle", "clear", "clear-idle"},
    "placement": {
        "first-self",
        "join",
        "top-expired",
        "lower-revised",
        "push-rest",
        "bottom-expired",
        "clear",
        "first-peer",
        "insertion-rest",
        "peer-retained",
        "fill-above",
        "peer-rest",
        "idle",
    },
    "reuse": {"pair", "second-rest", "idle"},
    "interrupt": {
        "pair",
        "survivor-rest",
        "older-rest",
        "coalesced-replacement",
        "clear",
        "clear-idle",
        "fresh",
        "idle",
    },
    "divider": {"pair", "rest", "overlap-rest", "forward-hold", "reverse-hold", "idle"},
    "large": {"pair", "second-rest", "idle"},
    "ink-exception": {"pair", "exception", "exception-hold", "recover-rest", "idle"},
    "readings": {
        "cue-direction",
        "cue-late",
        "cue-priority",
        "cue-removal",
        "reference-pair",
        "pending-pair",
        "guide-rest",
        "promotion-rest",
        "overflow",
        "overflow-hold",
        "clear",
        "idle",
    },
}
METHOD = "decoded-rgba8-context-stock-v3"
SUPPLEMENTAL = {"revision": {"first", "rest", "idle"}}


def decoder():
    try:
        from PIL import Image, ImageChops
    except ImportError as exc:
        raise ValueError(
            "--rehearsal requires Pillow (repository lock: 13.0.0). Install it in the rehearsal environment or provide an isolated --target via PYTHONPATH; nothing was installed by the probe."
        ) from exc
    return Image, ImageChops


def png_digest(path):
    with path.open("rb") as fp:
        header = fp.read(26)
        if header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" or header[24:] != b"\x08\x06":
            raise ValueError(f"not a native RGBA8 PNG: {path.name}")
        fp.seek(0)
        return hashlib.file_digest(fp, "sha256").hexdigest()


def stock_rgba_digest(path, size, raw_digest):
    from PIL import Image, ImageMath

    width, height = size
    source, decoded = hashlib.sha256(), hashlib.sha256()
    with path.open("rb") as stream:
        for start in range(0, height, 64):
            rows = min(64, height - start)
            block = stream.read(4 * width * rows)
            source.update(block)
            with Image.frombytes("RGBA", (width, rows), block, "raw", "BGRA") as image:
                r, g, b, alpha = image.split()
                half = alpha.point(lambda a: a // 2)
                divisor = alpha.point(lambda a: max(1, a))
                zero = alpha.point(lambda a: 0 if a else 255)

                def convert(band):
                    c = ImageMath.lambda_eval(
                        lambda v: (v["c"] * 255 + v["half"]) / v["a"], c=band, half=half, a=divisor
                    ).convert("L")
                    c.paste(0, mask=zero)
                    return c

                with Image.merge("RGBA", (convert(r), convert(g), convert(b), alpha)) as rgba:
                    decoded.update(rgba.tobytes())
        if stream.read(1) or source.hexdigest() != raw_digest:
            raise ValueError("independent submitted BGRA changed since verification")
    return decoded.hexdigest()


def measure(paths, size, codec, expected):
    image, chops = codec
    with image.open(paths[0], formats=["PNG"]) as a, image.open(paths[1], formats=["PNG"]) as b:
        if any(i.mode != "RGBA" or list(i.size) != size or i.n_frames != 1 for i in (a, b)):
            raise ValueError(f"PNG dimensions or format differ from the viewport: {paths[0].name}")
        with chops.difference(a, b) as diff:
            box = diff.getbbox(alpha_only=False)
        matches = (
            None
            if expected is None
            else all(
                hashlib.sha256(i.tobytes()).hexdigest() == h
                for i, h in zip((a, b), expected, strict=True)
            )
        )
        return {
            "cross_variant_equal": box is None,
            "different_pixel_bounds": list(box) if box else None,
            "each_variant_matches_context_stock": matches,
        }


def rest_names(case, off, scroll):
    steps = off.get("input_steps")
    if not isinstance(steps, list) or steps != scroll.get("input_steps"):
        raise ValueError(f"{case}: off and scroll inputs differ or are missing")
    names = [s.get("name") if isinstance(s, dict) else None for s in steps]
    if not all(isinstance(n, str) and re.fullmatch(r"[a-z0-9-]+", n) for n in names) or len(
        names
    ) != len(set(names)):
        raise ValueError(f"{case}: invalid milestone names")
    rests = set(names)
    for report in (off, scroll):
        marks = report.get("milestones")
        if (
            not isinstance(marks, list)
            or [m.get("name") if isinstance(m, dict) else None for m in marks] != names
        ):
            raise ValueError(f"{case}: did not capture every scheduled milestone")
        for m in marks:
            name = m["name"]
            if "phase_origin_ms" not in m or "shift_px" not in m or "published_shift_px" not in m:
                raise ValueError(f"{case}/{name}: missing motion state")
            if m["phase_origin_ms"] is None and (
                m["published_shift_px"] != 0 or m["shift_px"] != 0
            ):
                raise ValueError(
                    f"{case}/{name}: idle reported without a successfully submitted zero pixel pose"
                )
            if m["phase_origin_ms"] is not None or m["shift_px"] != 0:
                if report is off:
                    raise ValueError(f"{case}/{name}: off control reports motion")
                rests.discard(name)
            elif (
                not isinstance(m.get("validation"), dict)
                or m["validation"].get("png") != name + ".png"
            ):
                raise ValueError(f"{case}/{name}: missing resting viewport capture")
    if case == "ink-exception" and any(
        a["ink_policy"] != b["ink_policy"]
        for a, b in zip(off["milestones"], scroll["milestones"], strict=True)
    ):
        raise ValueError(
            "ink-exception: canonical references must use the same measured ink policy"
        )
    missing = (EXPECTED[case] if case in EXPECTED else SUPPLEMENTAL[case]) - rests
    if missing:
        raise ValueError(f"{case}: missing required rest milestones {sorted(missing)}")
    return [n for n in names if n in rests]


def compare(
    root,
    artifacts,
    *,
    codec=None,
    previous=None,
    context=None,
    supplemental=False,
    artifact_root=None,
):
    artifact_root = (
        Path(__file__).resolve().parent.parent if artifact_root is None else artifact_root
    )
    result = {
        "method": METHOD,
        "status": "failed",
        "frames": [],
        "context_stock": (
            {k: v for k, v in context.items() if k != "references"} if context else None
        ),
    }
    expected_pixels = cache(stock_rgba_digest)
    if codec is None and (
        not isinstance(previous, dict)
        or previous.get("method") != METHOD
        or previous.get("status") != "passed"
    ):
        result["failure"] = "a successful decoded rest comparison from the rehearsal is required"
        return result
    try:
        if context:
            result["capture_producer"] = stock.capture_producer(artifacts)
        for case in (*EXPECTED, *(SUPPLEMENTAL if supplemental else ())):
            sides = [artifacts.get((case, variant)) for variant in ("off", "scroll")]
            if not all(sides):
                raise ValueError(f"{case}: missing off/scroll pair")
            for (off_dir, off), (scroll_dir, scroll) in product(*sides):
                view = off["geometry"]["viewport"]
                if scroll["geometry"]["viewport"] != view:
                    raise ValueError(f"{case}: off and scroll viewport dimensions differ")
                rest = rest_names(case, off, scroll)
                refs = None
                if case == "readings":
                    if not context or context["schema"] != stock.SCHEMA:
                        raise ValueError("audited same-mode stock required for readings")
                    refs = [
                        stock.bindings(r, mode, context)
                        for r, mode in zip((off, scroll), stock.MODES, strict=True)
                    ]
                    if "guide-ready" in rest:
                        raise ValueError("guide-ready is a moving SCROLL publication, not a rest")
                for name in (
                    s["name"]
                    for s in off["input_steps"]
                    if s["name"] in rest or (refs and s["name"] in stock.GENERATIONS)
                ):
                    a, b = (p / (name + ".png") for p in (off_dir, scroll_dir))
                    frame = {
                        "case": case,
                        "milestone": name,
                        "rest": name in rest,
                        "viewport": view,
                        "off": a.relative_to(root).as_posix(),
                        "scroll": b.relative_to(root).as_posix(),
                        "off_sha256": png_digest(a),
                        "scroll_sha256": png_digest(b),
                    }
                    covered = refs is not None and name in stock.GENERATIONS
                    if covered:
                        frame["stock_references"] = {
                            mode: {
                                "generation": stock.GENERATIONS[name],
                                "publication": side[name]["publication"],
                                "submitted_bgra_sha256": side[name]["submitted_bgra_sha256"],
                            }
                            for mode, side in zip(stock.MODES, refs, strict=True)
                        }
                    if codec is not None:
                        expected = (
                            None
                            if not covered
                            else [
                                expected_pixels(
                                    artifact_root / stock.raw_path(context, mode, name),
                                    tuple(view),
                                    ref["submitted_bgra_sha256"],
                                )
                                for mode, ref in frame["stock_references"].items()
                            ]
                        )
                        measured = measure((a, b), view, codec, expected)
                    else:
                        old = previous["frames"][len(result["frames"])]
                        measured = {
                            k: old[k]
                            for k in (
                                "cross_variant_equal",
                                "different_pixel_bounds",
                                "each_variant_matches_context_stock",
                            )
                        }
                        box = measured["different_pixel_bounds"]
                        if (
                            measured["cross_variant_equal"] is not (box is None)
                            or (
                                box is not None
                                and not (
                                    len(box) == 4
                                    and 0 <= box[0] < box[2] <= view[0]
                                    and 0 <= box[1] < box[3] <= view[1]
                                )
                            )
                            or measured["each_variant_matches_context_stock"]
                            is not (True if covered else None)
                        ):
                            raise ValueError("invalid retained decoded frame comparison")
                    frame.update(measured)
                    result["frames"].append(frame)
        mismatches = [
            f"{f['case']}/{f['milestone']}"
            for f in result["frames"]
            if not (
                f["each_variant_matches_context_stock"]
                if "stock_references" in f
                else f["cross_variant_equal"]
            )
        ]
        if mismatches:
            raise ValueError(f"decoded RGBA pixels differ: {', '.join(mismatches)}")
        if previous is not None and (
            result["frames"] != previous.get("frames")
            or result["context_stock"] != previous.get("context_stock")
            or result.get("capture_producer") != previous.get("capture_producer")
        ):
            raise ValueError(
                "rest evidence changed since decoded comparison; run a fresh offline rehearsal"
            )
        result["status"] = "passed"
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        result["failure"] = str(exc)
    return result
