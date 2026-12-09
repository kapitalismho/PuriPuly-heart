"""Bind native-only GPU and stock-renderer witnesses to the exact prepared candidate."""

from __future__ import annotations

import math
import re
from pathlib import PurePosixPath

GROUPS = {"same_source_fronts", "stale_front", "active_self", "stock_content"}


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


def measured(kind, m, raws):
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


def verify(stage, trial_sha, source_sha, load, sha256):
    stage = stage.resolve()
    hashed = {}
    executed_by_log = {}

    def path(name):
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_./-]+", name):
            raise ValueError("unsafe native proof path")
        p = PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts or p.as_posix() != name:
            raise ValueError("unsafe native proof path")
        resolved = (stage / name).resolve(strict=True)
        require(
            resolved.is_relative_to(stage) and resolved.is_file(),
            "native proof escapes the stage or is not a file",
        )
        return resolved

    def checked(name, digest):
        p = path(name)
        if p not in hashed:
            hashed[p] = sha256(p)
        require(digest == hashed[p], f"native proof hash mismatch: {name}")
        return p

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
                measured(kind, m, {k: by_name[v] for k, v in names.items()})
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
