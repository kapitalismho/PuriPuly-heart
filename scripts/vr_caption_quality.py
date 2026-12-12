"""Bind native-only GPU and stock-renderer witnesses to the exact prepared candidate."""

from __future__ import annotations

import math
import re
from pathlib import PurePosixPath

GROUPS = {"same_source_fronts", "stale_front", "active_self", "stock_content", "reading_content"}
READING_FIXTURES = {
    "both-fit",
    "primary-pending",
    "primary-ready",
    "secondary-school",
    "primary-school-promoted",
    "primary-zh",
    "secondary-zh",
    "crlf-secondary",
    "double-cr",
    "pressure-primary-only",
    "pressure-secondary-only",
    "pressure-priority",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value):
    return type(value) is int and value > 0


def structural(s, *, nonempty, exact=False):
    """An edge change is not a lost glyph. Flat fills, component loss and displacement are not waived."""
    keys = (
        "compared_bytes",
        "ink",
        "changed_pixels",
        "max_channel_delta",
        "lost_nonzero",
        "gained_nonzero",
        "lost_opaque",
        "gained_opaque",
        "flat_channel_changes",
        "unmatched_components",
        "displaced_components",
    )
    require(
        all(type(s[k]) is int and s[k] >= 0 for k in keys), "missing structural source measurements"
    )
    pixels, tail = divmod(s["compared_bytes"], 4)
    require(
        not tail
        and (not nonempty or s["ink"] > 0)
        and s["ink"] <= pixels
        and s["changed_pixels"] <= pixels
        and s["max_channel_delta"] <= 255
        and bool(s["max_channel_delta"]) == bool(s["changed_pixels"])
        and max(s[k] for k in ("lost_nonzero", "gained_nonzero", "lost_opaque", "gained_opaque"))
        <= s["changed_pixels"]
        and s["flat_channel_changes"] == s["unmatched_components"] == s["displaced_components"] == 0
        and (not exact or s["changed_pixels"] == 0),
        "empty, missing, displaced or unexplained source ink",
    )


def independent_stock(measurement, *, exact=False):
    # Unlike two semantic re-rasters, this comparison has a separate reference renderer:
    # an edge may gain coverage or lose opacity, but observed stock ink must not disappear.
    structural(measurement, nonempty=True, exact=exact)
    require(measurement["lost_nonzero"] == 0, "missing independently observed stock ink")


def frame(f, size):
    require(
        positive(f["frame_id"])
        and positive(f["source_generation"])
        and f["unexplained_channels"] == 0
        and type(f["output_index"]) is int
        and f["output_index"] in (0, 1)
        and math.isfinite(f["expected_shift_px"])
        and math.isclose(f["sampled_shift_px"], f["expected_shift_px"], rel_tol=1e-8, abs_tol=1e-5)
        and 0 < f["visible_ink"] * 4 <= f["compared_bytes"] <= size,
        "invalid measured pixel frame",
    )


def guide_tokens(rows):
    result = {"primary": [], "secondary": []}
    for g in rows["guides"]:
        tokens = g["text"].split()
        require(tokens and g["role"] in result, "empty guide line or unbound role")
        result[g["role"]].extend(tokens)
    return result


def guide_pixels(paths, width, box):
    counts = [0, 0, 0, 0]
    left, top, right, bottom = box
    with (
        paths["stock"].open("rb") as stock,
        paths["source"].open("rb") as source,
        paths["without_guides"].open("rb") as plain,
    ):
        for y in range(top, bottom):
            at = 4 * (y * width + left)
            for stream in (stock, source, plain):
                stream.seek(at)
            refs, actual, bases = (
                stream.read(4 * (right - left))[3::4] for stream in (stock, source, plain)
            )
            for s, c, b in zip(refs, actual, bases, strict=True):
                counts[0] += bool(s)
                counts[1] += bool(b)
                counts[2] += bool(s) and not b
                counts[3] += bool(s) and not c
    return tuple(counts)


def reading_pair(m, paths):
    pair = m["display_pair"]
    name, ids = {
        "both-fit": ("reference-pair", ["R:both", "R:zh"]),
        "pressure-priority": ("overflow", ["R:pressure", "R:cue"]),
    }[m["fixture"]]
    w, h = m["width"], m["height"]
    end, start = pair["divider_safe_rows"]
    oracle = pair["source_oracle"]
    x0, y0, x1, y1 = pair["fixed_divider_bbox"]
    require(
        pair["case_landmark"] == name
        and pair["turn_ids"] == ids
        and [b["id"] for b in pair["layout"]["blocks"]] == ids
        and 0 < end < start < h
        and 0 <= x0 < x1 <= w
        and 0 <= y0 < y1 <= h
        and y0 < start
        and end < y1
        and positive(pair["source_generation"])
        and oracle["source_generation"] == pair["source_generation"]
        and oracle["unexplained_channels"] == 0
        and oracle["expected_shift_px"] == 0
        and oracle["compared_bytes"] == (w * h - (x1 - x0) * (y1 - y0)) * 4,
        "displayed pair not tied to canonical divider, source, or both visible occupants",
    )
    table = bytes([0] + [1] * 255)
    for half, key, a, b in (("upper", "stock", 0, end), ("lower", "partner_stock", start, h)):
        comparison = pair[half]
        independent_stock(comparison)
        require(
            comparison["compared_bytes"] == (b - a) * w * 4,
            "stock reading half viewport incomplete",
        )
        visible = 0
        with paths[key].open("rb") as ref, paths["pair"].open("rb") as actual:
            ref.seek(a * w * 4)
            actual.seek(a * w * 4)
            for y in range(a, b, 32):
                size = min(b - y, 32) * w * 4
                support = ref.read(size)[3::4].translate(table)
                actual_support = actual.read(size)[3::4].translate(table)
                visible += sum(support)
                require(
                    not (
                        int.from_bytes(support, "little")
                        & ~int.from_bytes(actual_support, "little")
                    ),
                    "registered displayed pair lost independently measured guide or caption ink",
                )
        require(visible > 0, "displayed role has no independent stock ink")


def omission_difference(stock, suppressed, guide, width, height, already_lost):
    left, top, right, bottom = guide
    require(
        0 <= left < right <= width and 0 <= top < bottom <= height,
        "guide outside omission viewport",
    )
    bounds = [width, height, 0, 0]
    lost = 0
    stock.seek(0)
    for y in range(height):
        before = stock.read(width * 4)
        after = suppressed.read(width * 4)
        if before == after:
            continue
        require(
            top <= y < bottom
            and before[: 4 * left] == after[: 4 * left]
            and before[4 * right :] == after[4 * right :],
            "suppressing a guide changed ink outside its registered row",
        )
        for x in range(left, right):
            p = 4 * x
            if before[p : p + 4] != after[p : p + 4]:
                bounds[0] = min(bounds[0], x)
                bounds[1] = min(bounds[1], y)
                bounds[2] = max(bounds[2], x + 1)
                bounds[3] = max(bounds[3], y + 1)
                require(
                    before[p + 3] or not after[p + 3], "registered word suppression added new ink"
                )
                if before[p + 3] and not after[p + 3]:
                    i = (y - top) * (right - left) + x - left
                    require(
                        not already_lost[i], "suppressing two words removed the same exclusive ink"
                    )
                    already_lost[i] = 1
                    lost += 1
    return bounds, lost


def reading_word_witnesses(m, paths):
    words = m["unit_removals"]
    if m["scale"] != 1 or m["fixture"] not in ("both-fit", "secondary-school"):
        require(words == [], "unbound individual reading witness")
        return
    source = m["input"].get("secondary_reading_text") or m["input"]["secondary"]
    requested = [u for u in m["input"]["secondary_readings"] if u.get("reading")]
    require(requested and len(requested) == len(words), "missing individual guide evidence")
    require(
        [u["reading"] for u in requested] == m["expected"]["guide_tokens"]["secondary"],
        "omission controls did not exercise every displayed secondary word",
    )
    guides = [g["bbox"] for g in m["guide_witnesses"] if g["role"] == "secondary"]
    require(len(guides) == 1, "multiword omission requires the registered secondary guide row")
    left, top, right, bottom = guides[0]
    require(
        0 <= left < right <= m["width"] and 0 <= top < bottom <= m["height"],
        "invalid registered guide extent",
    )
    already_lost = bytearray((right - left) * (bottom - top))
    with paths["stock"].open("rb") as pixels, paths["source"].open("rb") as output:
        for unit, word in zip(requested, words, strict=True):
            x, y = word["witness"]
            key = f"omit_secondary_{unit['start']}_{unit['end']}"
            byte_start = len(source[: unit["start"]].encode("utf-8"))
            require(
                word["role"] == "secondary"
                and word["reading"] == unit["reading"]
                and (word["start"], word["end"]) == (unit["start"], unit["end"])
                and source[unit["start"] : unit["end"]] == word["base"] == unit["text"]
                and word["source_bytes"]
                == [byte_start, byte_start + len(unit["text"].encode("utf-8"))]
                and word["raw_key"] == key
                and word["guide_bbox"] == guides[0]
                and word["mutation_rejected"] == [unit["reading"]]
                and left <= x < right
                and top <= y < bottom
                and positive(word["changed_ink"])
                and word["with"][3] > 0
                and word["without"][3] == 0,
                "missing or detached individual guide rendering",
            )
            with paths[key].open("rb") as suppressed:
                bounds, lost = omission_difference(
                    pixels, suppressed, guides[0], m["width"], m["height"], already_lost
                )
                require(
                    bounds == word["changed_bbox"] and lost == word["changed_ink"],
                    "measured omission does not match the registered independent raw",
                )
                for other in words:
                    ox, oy = other["witness"]
                    offset = 4 * (oy * m["width"] + ox)
                    suppressed.seek(offset)
                    remaining = suppressed.read(4)
                    if other is not word:
                        require(
                            len(remaining) == 4 and remaining[3] > 0,
                            "neighboring word supplied the omitted word's ink witness",
                        )
                        continue
                    pixels.seek(offset)
                    output.seek(offset)
                    require(
                        pixels.read(4) == bytes(word["with"])
                        and remaining == bytes(word["without"])
                        and output.read(4)[3] > 0,
                        "target word ink missing from registered stock, omission, or actual source",
                    )


def reading_measurement(m, raws, paths):
    w, h = m["width"], m["height"]
    block = m["layout"]
    rows = block["rows"]
    expected = m["expected"]
    fonts = m["fonts"]
    pair = m["fixture"] in ("both-fit", "pressure-priority")
    roles = {"stock", "source", "without_guides"} | ({"pair", "partner_stock"} if pair else set())
    roles.update(w["raw_key"] for w in m["unit_removals"])
    require(
        set(raws) == roles and all(size == 4 * w * h for _, size in raws.values()),
        "missing registered reading reference, received column or unguided companion",
    )
    if pair:
        reading_pair(m, paths)
    reading_word_witnesses(m, paths)
    independent_stock(m["stock"])
    require(
        0 < m["stock"]["compared_bytes"] <= 4 * w * h
        and positive(m["source_generation"])
        and 0 < m["region_height_px"] <= h
        and math.isclose(block["logical_top"] * 0.75, m["expected_anchor"], abs_tol=0.001),
        "unbound reading viewport, region or canonical anchor",
    )
    ordinary, secondary, preset = (
        fonts[k] for k in ("ordinary_primary", "ordinary_secondary", "preset_main")
    )
    require(
        all(math.isfinite(f) and f > 0 for f in (ordinary, secondary, preset)),
        "missing independent font fit controls",
    )
    main = min(ordinary, 0.9 * preset)
    primary = rows["primary"]
    sub = rows["secondary"]
    require(
        0 < len(primary) <= 2
        and [r["text"] for r in primary] == expected["primary_lines"]
        and (sub["text"] if sub else "") == (expected["secondary_text"] or "")
        and all(math.isclose(r["font"], main, abs_tol=0.001) for r in primary)
        and (not sub or math.isclose(sub["font"], secondary, abs_tol=0.001)),
        "reading fit dropped base text or changed stock base sizes",
    )
    tokens = guide_tokens(rows)
    require(
        tokens == expected["guide_tokens"],
        "rendered guides differ from independent role/unit reference",
    )
    roles = {k for k, t in tokens.items() if t}
    fixture = m["fixture"]
    prescribed = {
        "primary-pending": set(),
        "both-fit": {"primary", "secondary"},
        "primary-ready": {"primary"},
        "secondary-school": {"secondary"},
        "primary-school-promoted": {"primary"},
        "secondary-zh": {"secondary"},
        "primary-zh": {"primary"},
        "crlf-secondary": {"secondary"},
        "double-cr": {"primary"},
        "pressure-primary-only": {"primary"},
        "pressure-secondary-only": {"secondary"},
        "pressure-priority": {"secondary"},
    }
    if fixture in prescribed:
        require(roles == prescribed[fixture], f"{fixture}: reading role priority not demonstrated")
    for guide, e in zip(rows["guides"], m["guide_witnesses"], strict=True):
        role = guide["role"]
        guide_font = ordinary * 22 / 41 if role == "primary" else secondary * 18 / 25
        require(
            math.isclose(guide["font"], guide_font, abs_tol=0.001)
            and (e["role"], e["text"]) == (role, guide["text"]),
            "guide shrunk below its independent size or belongs to the wrong row",
        )
        left, t, r, b = guide["ink_bounds"]
        box = e["bbox"]
        require(
            box
            == [
                math.floor(left * 0.75),
                math.floor(t * 0.75),
                math.ceil(r * 0.75),
                math.ceil(b * 0.75),
            ]
            and 0 <= box[0] < box[2] <= w
            and 0 <= box[1] < box[3] <= h,
            "unbound or clipped reading ink region",
        )
        independent_stock(e["comparison"])
        require(
            e["comparison"]["compared_bytes"] == (box[3] - box[1]) * w * 4
            and e["guide_only_ink"] > 0
            and guide_pixels(paths, w, box)
            == (e["ink"], e["without_guides_ink"], e["guide_only_ink"], 0),
            "actual independent guide ink missing, unexplained or also present without guides",
        )


def measured(kind, m, raws, *, paths=None):
    """Read substantive test measurements, not merely a passing process exit."""
    size = 4 * m["width"] * m["height"] if "width" in m and "height" in m else None
    if kind == "stale_front":
        size = m["front_bytes"]
        require(
            0 < m["source_before"] < m["source_rejected"] < m["source_after"]
            and positive(size)
            and {m["front_index"], m["pending_index"]} == {0, 1}
            and m["rejected_source_pending"] is False
            and m["rejected_pose_pending"] is False
            and m["latest_pending"] is True,
            "stale or overwritten submitted front",
        )
        roles = {"front_before", "front_unpublished", "front_superseded"}
        require(
            raws.keys() == roles
            and len(set(raws.values())) == 1
            and next(iter(raws.values()))[1] == size,
            "actual front bytes changed on unpublished/superseded work",
        )
        return
    require(positive(m["width"]) and positive(m["height"]), "missing native raw dimensions")
    if kind == "same_source_fronts":
        a, b = m["frames"]
        for f in (a, b):
            frame(f, size)
        require(
            positive(m["generation"])
            and a["source_generation"] == b["source_generation"] == m["generation"]
            and a["frame_id"] != b["frame_id"]
            and a["output_index"] != b["output_index"]
            and a["expected_shift_px"] == b["expected_shift_px"]
            and not float(a["expected_shift_px"]).is_integer()
            and m["changed_pixels"] == 0
            and raws.keys() == {"a", "b"}
            and raws["a"] == raws["b"]
            and raws["a"][1] == size,
            "same source and fractional pose did not produce identical actual viewport bytes",
        )
        for name in ("wrong_row", "stale_source", "equal_neighbor"):
            ctrl = m["negative_controls"][name]
            require(
                ctrl["rejected"] is True
                and isinstance(ctrl["error"], str)
                and ctrl["error"].strip(),
                f"missing measured negative control: {name}",
            )
    elif kind == "active_self":
        require(
            m["variant"] == "ActiveSelf"
            and isinstance(m["primary_lines"], list)
            and len(m["primary_lines"]) > 1
            and all(m["primary_lines"])
            and m["secondary_text"]
            and all(
                positive(m[k])
                for k in (
                    "full_primary_ink",
                    "full_secondary_ink",
                    "moving_primary_ink",
                    "moving_secondary_ink",
                )
            ),
            "ActiveSelf primary or secondary ink was not compared",
        )
        structural(m["source"], nonempty=True)
        for role in ("primary", "secondary"):
            for stock in ("stock_before", "stock"):
                independent_stock(m[stock][role])
                require(
                    positive(m[stock]["moving_" + role + "_ink"]), f"missing {stock} moving {role}"
                )
            require(
                m["stock"][role]["ink"] == m["full_" + role + "_ink"]
                and m["stock"]["moving_" + role + "_ink"] == m["moving_" + role + "_ink"],
                f"unbound active {role} measurement",
            )
        require(
            m["matched_rest_bytes"] == size
            and m["attribution"]["unexplained_channels"] == 0
            and m["attribution"]["equal_neighbor_channels"] > 0
            and m["attribution"]["source"] == m["source"]
            and set(raws)
            == {
                "source_before",
                "source_after",
                "output_before",
                "output_after",
                "stock",
                "stock_before",
                "settled",
            },
            "missing independent active text, source-neighbor or settled viewport witness",
        )
        a, b = m["frames"]
        require(
            all(
                raws[k][1] == size
                for k in ("output_before", "output_after", "stock_before", "stock", "settled")
            )
            and all(raws[k][1] % (4 * m["width"]) == 0 for k in ("source_before", "source_after")),
            "active text witness raw dimensions do not match the measured viewport/source",
        )
        for f in (a, b):
            frame(f, size)
        require(
            all(not float(f["expected_shift_px"]).is_integer() for f in (a, b))
            and a["output_index"] != b["output_index"]
            and a["frame_id"] != b["frame_id"]
            and a["source_generation"] != b["source_generation"]
            and [a["source_generation"], b["source_generation"]]
            == [m["attribution"][k + "_generation"] for k in ("old", "new")]
            and [a["frame_id"], b["frame_id"]]
            == [m["attribution"][k + "_frame_id"] for k in ("old", "new")],
            "active primary/secondary not witnessed during fractional movement",
        )
    elif kind == "reading_content":
        reading_measurement(m, raws, paths)
    else:
        independent_stock(m["comparison"], exact=m["exact_required"])
        require(
            type(m["exact_required"]) is bool
            and set(raws) == {"reference", "candidate"}
            and m["comparison"]["compared_bytes"]
            <= raws["candidate"][1]
            == raws["reference"][1]
            == size
            and (not m["exact_required"] or raws["candidate"] == raws["reference"]),
            "independent stock reference not present or direct comparison differs",
        )
        if m["fixture"].startswith("exception-upper-"):
            require(
                m["exact_required"],
                "direct exceptional scene must match independent stock pixels exactly",
            )


def passed_tests(text):
    """Read serial Rust libtest records; --nocapture may put an observation before its outcome."""
    passed = set()
    run = set()
    pending = None
    for line in text.splitlines():
        if line.startswith("test result:"):
            footer = re.fullmatch(
                r"test result: ok\. ([1-9]\d*) passed; 0 failed; 0 ignored;.*", line
            )
            require(
                footer and pending is None and len(run) == int(footer[1]),
                "native run is incomplete, ignored a test or reported a failure",
            )
            passed.update(run)
            run.clear()
            continue
        if line.startswith("running "):
            require(pending is None and not run, "native run has no passing footer")
            continue
        if header := re.fullmatch(r"test ([a-zA-Z0-9_:]+) \.\.\.(?: (.*))?", line):
            require(pending is None and header[1] not in run, "unresolved or duplicate native test")
            pending, line = header[1], header[2] or ""
        if line == "FAILED" or line == "ignored" or line.startswith("ignored,"):
            raise ValueError("native witness failed or was ignored")
        if line == "ok":
            require(pending is not None, "unbound native test outcome")
            run.add(pending)
            pending = None
    require(passed and not run and pending is None, "missing complete passing native test run")
    return passed


def bound_files(stage, sha256):
    stage = stage.resolve()
    hashed = {}

    def path(name):
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_./-]+", name):
            raise ValueError("unsafe evidence path")
        p = PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts or p.as_posix() != name:
            raise ValueError("unsafe evidence path")
        resolved = (stage / name).resolve(strict=True)
        require(
            resolved.is_relative_to(stage) and resolved.is_file(),
            "evidence escapes its root or is not a file",
        )
        return resolved

    def checked(name, digest):
        p = path(name)
        if p not in hashed:
            hashed[p] = sha256(p)
        require(digest == hashed[p], f"evidence hash mismatch: {name}")
        return p

    return path, checked


def verify(stage, trial_sha, source_sha, load, sha256):
    path, checked = bound_files(stage, sha256)
    executed_by_log = {}

    try:
        file = path("checks/quality-proof.json")
        manifest = load(file)
        require(
            manifest["schema"] == "basic-scroll-quality-evidence-v1"
            and manifest["status"] == "passed"
            and re.fullmatch(r"[0-9a-f]{40}", manifest["source_pin"]) is not None
            and manifest["source_manifest_sha256"] == source_sha
            and manifest["trial_exe_sha256"] == trial_sha
            and manifest["oracles"].keys() == GROUPS,
            "stale or incomplete native quality proof",
        )
        checked("PuriPulyHeartOverlay.exe", manifest["production_exe_sha256"])
        for kind in sorted(GROUPS):
            record = manifest["oracles"][kind]
            expected = f"checks/quality/{kind}.json"
            runner = (
                "viewport-lib-tests.exe" if kind == "stale_front" else "viewport-trial-tests.exe"
            )
            require(
                record["runner"] == "checks/runners/" + runner and record["artifact"] == expected,
                "wrong native proof runner/artifact",
            )
            checked(record["runner"], record["runner_sha256"])
            oracle = load(checked(expected, record["sha256"]))
            cases = record["cases"]
            require(
                oracle["schema"] == "basic-scroll-native-oracle-v1"
                and oracle["id"] == kind
                and oracle["status"] == "passed"
                and isinstance(cases, list)
                and cases
                and cases == oracle["cases"]
                and all(isinstance(c, str) and c.strip() for c in cases)
                and oracle["raw_logs"]
                and oracle["observations"],
                f"{kind}: missing executed native witnesses",
            )
            executed = set()
            for log in oracle["raw_logs"]:
                p = checked(log["path"], log["sha256"])
                if p not in executed_by_log:
                    executed_by_log[p] = passed_tests(p.read_text(encoding="utf-8"))
                executed.update(executed_by_log[p])
            require(set(cases) <= executed, f"{kind}: named native test was not executed")
            covered = set()
            for obs in oracle["observations"]:
                ident = (obs["fixture"], obs["scale"])
                require(
                    obs["case"] in cases
                    and isinstance(ident[0], str)
                    and ident[0]
                    and ident not in covered,
                    f"{kind}: missing/duplicate native fixture or test",
                )
                covered.add(ident)
                ref = obs["measurement"]
                mp = checked(ref["path"], ref["sha256"])
                m = load(mp)
                require(
                    m["kind"] == kind
                    and m["case"] == obs["case"]
                    and (m["fixture"], m["scale"]) == ident,
                    f"{kind}: measurement identity mismatch",
                )
                by_name = {}
                for ref in obs["raw"]:
                    raw = checked(ref["path"], ref["sha256"])
                    require(
                        raw.parent == mp.parent
                        and raw.name not in by_name
                        and raw.stat().st_size > 0,
                        "unbound/empty native raw file",
                    )
                    by_name[raw.name] = (ref["sha256"], raw.stat().st_size)
                names = m["raw"]
                require(
                    isinstance(names, dict)
                    and names
                    and set(names.values()) == by_name.keys()
                    and len(names) == len(by_name),
                    "missing/aliased native raw roles",
                )
                measured(
                    kind,
                    m,
                    {k: by_name[v] for k, v in names.items()},
                    paths=(
                        {k: mp.parent / v for k, v in names.items()}
                        if kind == "reading_content"
                        else None
                    ),
                )
            if kind == "active_self":
                require(
                    all(
                        any(
                            fixture == "wrapped-active-secondary"
                            and math.isclose(scale, target, rel_tol=0, abs_tol=1e-6)
                            for fixture, scale in covered
                        )
                        for target in (1, 1.2)
                    ),
                    "missing normal/large active text witness",
                )
            elif kind == "reading_content":
                require(
                    READING_FIXTURES <= {f for f, s in covered if s == 1}
                    and any(
                        f == "secondary-school" and math.isclose(s, 1.2, abs_tol=1e-6)
                        for f, s in covered
                    ),
                    "missing stock reading fit, role, projection or priority control",
                )
            elif kind == "stock_content":
                fixtures = {fixture for fixture, scale in covered if scale == 1}
                needed = {
                    *(f"descender-{i}" for i in range(4)),
                    *(f"stock-{i}" for i in range(6)),
                    *(
                        f"exception-upper-{a}-secondary-{b}"
                        for a in ("true", "false")
                        for b in ("true", "false")
                    ),
                    *(
                        f"fresh-companion-after-clear-{a}-{b}"
                        for a in ("true", "false")
                        for b in ("true", "false")
                    ),
                    "recovery-unoccluded",
                }
                require(
                    needed <= fixtures,
                    "missing fitting/exception/recovery stock witness",
                )
            else:
                required = (
                    "divider-fractional"
                    if kind == "same_source_fronts"
                    else "same-geometry-cancel-and-replace"
                )
                require((required, 1) in covered, f"{kind}: missing required controlled fixture")
        return sha256(file)
    except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"invalid staged native quality evidence: {exc}") from exc
