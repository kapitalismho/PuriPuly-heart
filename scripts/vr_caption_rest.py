"""Compare decoded off/scroll rest pixels offline; bind admission to those exact artifacts."""

from __future__ import annotations

import hashlib
import re
from itertools import product

EXPECTED = {
    "static": {"held", "idle", "clear", "clear-idle"},
    "placement": {"center-self", "lone-peer", "upper-insertion", "peer-no-move", "idle"},
    "reuse": {"pair", "second-rest", "idle"},
    "interrupt": {"pair", "coalesced-replacement", "clear", "clear-idle", "fresh", "idle"},
    "divider": {"pair", "rest", "overlap-rest", "forward-hold", "reverse-hold", "idle"},
    "large": {"pair", "second-rest", "idle"},
    "ink-exception": {"pair", "exception", "exception-hold", "recover-rest", "idle"},
    "readings": {
        "cue-direction",
        "cue-late",
        "cue-priority",
        "cue-removal",
        "reference-pair",
        "lone-pending",
        "half-rest",
        "retarget-rest",
        "overflow",
        "overflow-hold",
        "clear",
        "idle",
    },
}
METHOD = "decoded-rgba8-exact-v1"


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


def difference_box(off, scroll, size, codec):
    image, chops = codec
    with image.open(off, formats=["PNG"]) as a, image.open(scroll, formats=["PNG"]) as b:
        if any(i.mode != "RGBA" or list(i.size) != size or i.n_frames != 1 for i in (a, b)):
            raise ValueError(
                f"PNG dimensions or format do not match the reported viewport: {off.name}"
            )
        with chops.difference(a, b) as diff:
            bounds = diff.getbbox(alpha_only=False)
            return list(bounds) if bounds else None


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
    missing = EXPECTED[case] - rests
    if missing:
        raise ValueError(f"{case}: missing required rest milestones {sorted(missing)}")
    return [n for n in names if n in rests]


def compare(root, artifacts, *, codec=None, previous=None):
    result = {"method": METHOD, "status": "failed", "frames": []}
    if codec is None and (
        not isinstance(previous, dict)
        or previous.get("method") != METHOD
        or previous.get("status") != "passed"
    ):
        result["failure"] = "a successful decoded rest comparison from the rehearsal is required"
        return result
    try:
        for case in EXPECTED:
            sides = [artifacts.get((case, variant)) for variant in ("off", "scroll")]
            if not all(sides):
                raise ValueError(f"{case}: missing off/scroll pair")
            for (off_dir, off), (scroll_dir, scroll) in product(*sides):
                view = off["geometry"]["viewport"]
                if scroll["geometry"]["viewport"] != view:
                    raise ValueError(f"{case}: off and scroll viewport dimensions differ")
                for name in rest_names(case, off, scroll):
                    a, b = (p / (name + ".png") for p in (off_dir, scroll_dir))
                    frame = {
                        "case": case,
                        "milestone": name,
                        "viewport": view,
                        "off": a.relative_to(root).as_posix(),
                        "scroll": b.relative_to(root).as_posix(),
                        "off_sha256": png_digest(a),
                        "scroll_sha256": png_digest(b),
                    }
                    if codec is not None:
                        box = difference_box(a, b, view, codec)
                        if box:
                            frame["different_pixel_bounds"] = box
                    result["frames"].append(frame)
        mismatches = [
            f"{f['case']}/{f['milestone']}"
            for f in result["frames"]
            if "different_pixel_bounds" in f
        ]
        if mismatches:
            raise ValueError(f"decoded RGBA pixels differ: {', '.join(mismatches)}")
        if previous is not None and result["frames"] != previous.get("frames"):
            raise ValueError(
                "rest evidence changed since decoded comparison; run a fresh offline rehearsal"
            )
        result["status"] = "passed"
    except (OSError, ValueError, KeyError) as exc:
        result["failure"] = str(exc)
    return result
