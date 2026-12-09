"""Technical admission evidence for moving captions (never wearer evidence)."""

from __future__ import annotations

import math
import re

if __package__:
    from . import vr_caption_rest as rest
else:
    import vr_caption_rest as rest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def work(report, marks):
    """One preparation/ready/publication per semantic input; crop ticks do not incur that work."""
    trace = report["publication_trace"]
    live = report["mode"] == "live"
    scroll = report["variant"] == "scroll"
    preparations = [e for e in trace if e["event_kind"] == "preparation"]
    publications = [e for e in trace if e["event_kind"] == "publication"]
    generations = []
    inputs = report["input_steps"]
    require(len(inputs) == len(marks), "missing scheduled milestone")
    for step, m in zip(inputs, marks, strict=True):
        require(step["name"] == m["name"], "scheduled landmark mismatch")
        if step["input"] is not None:
            require(step["input"] == m["slots"], "published slots differ from semantic input")
            generations.append(m["published_generation"])
        n = len(generations)
        c = m["counts"]
        require(
            n > 0
            and m["published_generation"] == generations[-1]
            and c["semantic_renders"] == c["readiness_checks"] == n
            and c["controlled_publications"] == (0 if live else n)
            and c["openvr_submits"] == (n if live else 0)
            and (c["readbacks"] == 0 if live else c["readbacks"] >= n)
            and (live or c["openvr_bounds_calls"] == 0),
            f"{m['name']}: unbounded or missing producer work",
        )
    bounds_work = sum(
        e["event_kind"] in ("bounds_tick", "seam_wrap", "empty_viewport_alias") for e in trace
    )
    for index, (prep, pub) in enumerate(zip(preparations, publications, strict=True)):
        initial = scroll and index == 0
        requested = initial or (scroll and prep["prior_requested_row"] != pub["requested_row"])
        require(
            pub["publication_succeeded"] == prep["prepared_generation"]
            and pub["initial_bounds"] is initial
            and pub["bounds_requested"] is requested,
            "publication did not account for initial or changed bounds",
        )
        if pub.get("old_crop_alignment") is not None:
            require(
                report["case"] == "ink-exception"
                and scroll
                and any(
                    m["name"] == "exception"
                    and m["published_generation"] == pub["publication_succeeded"]
                    for m in marks
                ),
                "old crop may align only on the exceptional semantic cut",
            )
        bounds_work += requested
    require(
        [p["publication_succeeded"] for p in publications]
        == generations
        == sorted(set(generations))
        and report["counters"] == marks[-1]["counts"]
        and marks[-1]["counts"]["bounds_requests"] == bounds_work
        and (bounds_work > 0 if scroll else bounds_work == 0)
        and marks[-1]["counts"]["bounds_requests"] == marks[-2]["counts"]["bounds_requests"],
        "publication, motion or idle counters disagree",
    )


def rendered_text(mark, expected):
    blocks = mark["layout"]["blocks"]
    require(len(blocks) == len(expected), "missing rendered caption blocks")
    for slot, block in zip(expected, blocks, strict=True):
        require(
            block["id"] == slot["id"]
            and (block["secondary_line"] or "") == slot["secondary"]
            and "".join("".join(block["primary_lines"]).split()) == "".join(slot["main"].split()),
            "rendered caption does not contain the scheduled text",
        )


# All native timestamps share one monotonic epoch. Convert to ns for comparisons of
# the same instant expressed through different floating-point millisecond sums.
def ns(ms):
    require(type(ms) in (int, float) and math.isfinite(ms) and ms >= 0, "invalid live clock")
    return round(ms * 1_000_000)


def live_clock(report, marks):
    trace = report["publication_trace"]
    pubs = {e["publication_succeeded"]: e for e in trace if e["event_kind"] == "publication"}
    anchors = {}
    for step in report["input_steps"]:
        name, at = step["name"], ns(step["ms"])
        m = marks[name]
        anchor = step["after_publication"]
        base, tick, generation = anchors[anchor] if anchor is not None else (0, 0, 0)
        due = base + at - tick
        observed = ns(m["ms"])
        require(
            ns(m["scheduled_ms"]) == at
            and m["anchor_generation"] == generation
            and ns(m["due_ms"]) == due <= observed,
            f"{name}: observation not scheduled from its successful anchor publication",
        )
        if step["input"] is not None:
            gen = m["published_generation"]
            pub = pubs[gen]
            returned = ns(pub["ms"])
            require(
                due <= ns(pub["input_ms"]) <= returned <= observed,
                f"{name}: invalid input/publication/observation order",
            )
            anchors[name] = returned, at, gen

    idle = marks["idle"]
    require(
        idle["phase_origin_ms"] is None and idle["next_due_ms"] is None and idle["shift_px"] == 0,
        "idle still has pending live motion",
    )
    intervals = {
        "revision": (("half-up", "rest"),),
        "divider": (
            ("push", "rest"),
            ("seam-forward", "forward-hold"),
            ("seam-reverse", "reverse-hold"),
        ),
        "ink-exception": (("recover-start", "recover-rest"),),
    }
    for start_name, rest_name in intervals[report["case"]]:
        start, rest_mark = marks[start_name], marks[rest_name]
        origin, _, gen = anchors[start_name]
        deadline = origin + ns(report["duration_ms"])
        require(
            ns(start["phase_origin_ms"]) == origin
            and ns(pubs[gen]["phase_origin_ms"]) == origin
            and rest_mark["anchor_generation"] == gen
            and ns(rest_mark["due_ms"]) >= deadline
            and rest_mark["phase_origin_ms"] is None
            and rest_mark["next_due_ms"] is None
            and rest_mark["shift_px"] == 0,
            f"{rest_name}: not at rest on the publication-relative clock",
        )
        last_gen = rest_mark["published_generation"]
        for m in marks.values():
            if gen <= m["published_generation"] <= last_gen and m["phase_origin_ms"] is not None:
                require(
                    ns(m["phase_origin_ms"]) == origin and m["next_due_ms"] is not None,
                    f"{rest_name}: observed motion restarted or lost its timer",
                )
        terminal = None
        for index, e in enumerate(trace):
            event_gen = e.get("publication_succeeded", e.get("published_generation"))
            if event_gen is None or not gen <= event_gen <= last_gen:
                continue
            sample = ns(e["ms"])
            phase_end = e.get("terminal_deadline_ms")
            if sample < deadline:
                require(
                    phase_end is None
                    and (e["event_kind"] != "publication" or ns(e["phase_origin_ms"]) == origin),
                    f"{rest_name}: motion restarted or terminated early",
                )
            else:
                if terminal is not None and e["event_kind"] == "publication":
                    require(
                        e["phase_origin_ms"] is None
                        and phase_end is None
                        and e["phase_shift"] == 0,
                        f"{rest_name}: semantic update restarted completed motion",
                    )
                    continue
                require(
                    terminal is None
                    and phase_end is not None
                    and ns(phase_end) == deadline
                    and e["phase_shift"] == 0,
                    f"{rest_name}: first serviced sample did not settle on original deadline",
                )
                if e["event_kind"] == "settled_without_bounds" or (
                    e["event_kind"] == "publication" and not e["bounds_requested"]
                ):
                    # A previous successful request may already be at the final row. The
                    # timer must still retire, but there must not be a fictitious API call.
                    prior = next(
                        (
                            trace[i]
                            for i in range(index - 1, -1, -1)
                            if trace[i].get("requested_at_ms") is not None
                        ),
                        None,
                    )
                    require(
                        e["requested_at_ms"] is None
                        and prior is not None
                        and prior["requested_row"] == e["requested_row"]
                        and ns(prior["requested_at_ms"]) <= sample,
                        f"{rest_name}: no successful prior request at the coalesced terminal row",
                    )
                    terminal = sample
                else:
                    terminal = ns(e["requested_at_ms"])
                    require(sample <= terminal, f"{rest_name}: invalid terminal request order")
        require(
            terminal is not None and terminal <= ns(rest_mark["ms"]),
            f"{rest_name}: observed rest before its terminal request returned",
        )


def revision(by_name, trace, duration, offline):
    start, mid, update, settled = (by_name[n] for n in ("half-up", "mid-scroll", "updated", "rest"))
    before, after = mid["slots"], update["slots"]
    require(
        len(before) == len(after) == 2
        and [s["id"] for s in before] == [s["id"] for s in after]
        and before[0]["secondary"] == ""
        and after[0]["secondary"]
        and before[1]["main"] != after[1]["main"],
        "same-turn revision must fill secondary and change the other primary",
    )
    for m in (mid, update, settled, by_name["idle"]):
        rendered_text(m, before if m is mid else after)
    if offline:
        require(
            start["shift_px"] > mid["shift_px"] > update["shift_px"] > 0
            and start["phase_origin_ms"] == mid["phase_origin_ms"] == update["phase_origin_ms"]
            and math.isclose(settled["ms"], start["phase_origin_ms"] + duration)
            and settled["shift_px"] == 0
            and settled["phase_origin_ms"] is None,
            "revision restarted, snapped or missed its original motion deadline",
        )
        i = next(
            i
            for i, e in enumerate(trace)
            if e.get("prepared_generation") == update["published_generation"]
        )
        prev, prep, pub = trace[i - 1 : i + 2]
        require(
            prev.get("published_generation") == mid["published_generation"]
            and prev["phase_shift"] == prep["phase_shift"] == update["shift_px"]
            and prev["requested_row"] == prep["prior_requested_row"]
            and math.isclose(prev["requested_row"], pub["requested_row"], abs_tol=1e-6)
            and pub["publication_succeeded"] == update["published_generation"],
            "revision did not publish at the preceding requested pose",
        )


def divider(by_name, trace, geometry, offline):
    period, height = geometry["period_rows"], geometry["viewport"][1]
    require(0 < height < period < geometry["submitted_texture"][1], "invalid circular strip period")
    require(
        by_name["push"]["shift_px"] > by_name["mid-push"]["shift_px"] > 0
        and by_name["rest"]["shift_px"] == 0,
        "fixed divider not exercised during text motion",
    )
    bbox = None
    for m in by_name.values():
        require(len(m["slots"]) == 2, "divider fixture lost a paired caption")
        if offline:
            box = m["validation"]["fixed_divider_bbox"]
            x0, y0, x1, y1 = box
            require(
                0 <= x0 < x1 <= geometry["viewport"][0]
                and x1 - x0 >= 980
                and 0 <= y0 < y1 <= height
                and y1 - y0 <= 12
                and abs(y0 - height / 2) <= 10
                and (bbox is None or box == bbox),
                "fixed divider missing or moved relative to viewport",
            )
            bbox = box
    for direction, name in (("increasing", "seam-forward"), ("decreasing", "seam-reverse")):
        m = by_name[name]
        gen = m["published_generation"]
        slot = 0 if direction == "increasing" else 1
        require(m["slots"][slot]["id"] == "D:1", "seam fixture did not retain intended survivor")
        for prev, e in zip(trace, trace[1:]):
            if e["event_kind"] != "seam_wrap" or e.get("published_generation") != gen:
                continue
            before, after = e["before_row"], e["requested_row"]
            advance = (before - after) if direction == "increasing" else (after - before)
            before_shift, shift = e["before_shift_px"], e["phase_shift"]
            # With ink in view (no empty-viewport alias), phase change equals modular travel.
            travel = (
                (after - before + period)
                if direction == "increasing"
                else (after - before - period)
            )
            require(
                prev.get("published_generation", prev.get("publication_succeeded")) == gen
                and prev["requested_row"] == before
                and prev.get("phase_shift", m["shift_px"]) == before_shift
                and e["period_rows"] == period
                and 0 <= min(before, after) <= max(before, after) < period
                and advance > period / 2
                and e["direction"] == direction
                and e["survivor_id"] == "D:1"
                and 0 <= e["survivor_anchor_px"] < height
                and math.isclose(travel, before_shift - shift, abs_tol=1e-6)
                and e["ms"] >= prev["ms"]
                and (not offline or min(e["before_survivor_ink"], e["after_survivor_ink"]) > 0),
                f"{name}: not a visible survivor crossing the actual circular seam",
            )
            break
        else:
            raise ValueError(f"{name}: missing actual {direction} bounds wrap")
    return bbox


def old_alignment(report, mark):
    trace = report["publication_trace"]
    gen = mark["published_generation"]
    index = next(i for i, e in enumerate(trace) if e.get("publication_succeeded") == gen)
    prep, pub = trace[index - 1 : index + 1]
    cut = pub["old_crop_alignment"]
    before, after, delta = (cut[k] for k in ("before_row", "aligned_row", "delta_rows"))
    period = report["geometry"]["period_rows"]
    require(
        period > 0
        and 0 <= min(before, after) <= max(before, after) < period
        and prep["prepared_generation"] == gen
        and prep["prior_requested_row"] == before
        and trace[index - 2]["requested_row"] == before
        and trace[index - 2].get("published_generation") is not None
        and pub["ms"] >= prep["ms"]
        and pub["bounds_requested"] is True
        and pub["requested_row"] == after
        and after == round(after)
        and 0 < abs(delta) <= 0.5 + 1e-8
        and math.isclose(math.remainder(after - before, period), delta, abs_tol=1e-8)
        and cut == mark["survivor"]["old_crop_alignment"],
        "exceptional publication did not align the old crop to its nearest logical row",
    )
    if report["mode"] == "offline":
        require(
            cut["before_png"] == f"alignment-{gen}-before.png"
            and cut["aligned_png"] == f"alignment-{gen}-nearest.png"
            and 0 < cut["changed_pixels"] <= math.prod(report["geometry"]["viewport"]),
            "missing changed old-crop alignment captures",
        )
    return cut


def alignment_pixels(directory, cut, view, codec):
    """Count pixels which differ in any RGBA channel; do not expect the old frames to match."""
    image, chops = codec
    with (
        image.open(directory / cut["before_png"], formats=["PNG"]) as before,
        image.open(directory / cut["aligned_png"], formats=["PNG"]) as aligned,
    ):
        require(
            all(i.mode == "RGBA" and list(i.size) == view for i in (before, aligned)),
            "invalid old-crop alignment view",
        )
        with chops.difference(before, aligned) as diff:
            r, g, b, a = diff.split()
            with (
                r,
                g,
                b,
                a,
                chops.lighter(r, g) as rg,
                chops.lighter(b, a) as ba,
                chops.lighter(rg, ba) as mask,
            ):
                require(
                    math.prod(view) - mask.histogram()[0] == cut["changed_pixels"],
                    "decoded changed pixel count differs from the old-crop alignment report",
                )


def ink_exception(report, by_name):
    moving, exception, held, start, mid, settled, idle = (
        by_name[k]
        for k in (
            "moving",
            "exception",
            "exception-hold",
            "recover-start",
            "recover-mid",
            "recover-rest",
            "idle",
        )
    )
    require(
        [s["name"] for s in report["input_steps"] if s["input"] is not None]
        == ["pair", "moving", "exception", "recover-start"],
        "recovery must be the very next fitting input, without an intervening reset",
    )
    for name, mark in by_name.items():
        policy = mark["ink_policy"]
        required, capacity = policy["required_rows"], policy["capacity_rows"]
        oversized = name in ("exception", "exception-hold")
        require(
            type(required) is int
            and type(capacity) is int
            and min(required, capacity) > 0
            and (required > capacity) == oversized
            and policy["canonical_exception"] is oversized
            and policy["direct_turns"] == int(oversized),
            f"{name}: measured ink does not account for this case's single oversized turn",
        )
        rendered_text(mark, mark["slots"])
    before, current, recovered = (m["slots"] for m in (moving, exception, start))
    require(
        len(before) == len(current) == len(recovered) == 2
        and [s["id"] for s in before] == [s["id"] for s in current]
        and "A" + "\u0301" * 128 in current[1]["main"]
        and held["slots"] == current
        and recovered[1] == current[0]
        and mid["slots"] == settled["slots"] == idle["slots"] == recovered,
        "exceptional text or fitting survivor identity was dropped or replaced",
    )
    require(
        all(m["phase_origin_ms"] is None and m["shift_px"] == 0 for m in (exception, held, idle))
        and exception["counts"]["bounds_requests"] == held["counts"]["bounds_requests"],
        "exceptional scene did not immediately hold canonical placement",
    )
    if report["variant"] == "off":
        require(
            all(m["phase_origin_ms"] is None and m["shift_px"] == 0 for m in by_name.values()),
            "canonical off reference moved",
        )
    else:
        pitch = report["geometry"]["pitch_px"]
        require(
            moving["shift_px"] > 0 and start["shift_px"] == -pitch,
            "eligible fitting input did not immediately start normal signed motion",
        )
        if report["mode"] == "offline":
            survivor = start["survivor"]
            width, height = report["geometry"]["viewport"]
            size = survivor["compared_bytes"]
            require(
                exception["survivor"]["canonical_cut"] is True
                and survivor["id"] == current[0]["id"]
                and 0 < survivor["ink"] * 4 <= size <= width * height * 4
                and size % (width * 4) == 0
                and math.isfinite(survivor["same_pose_rows"]),
                "recovery did not compare the visible fitting survivor from the canonical cut",
            )
            ticks = [
                e
                for e in report["publication_trace"]
                if e.get("published_generation") == moving["published_generation"]
                and e["ms"] <= exception["ms"]
            ]
            require(
                ticks and 0 < ticks[-1]["phase_shift"] < pitch,
                "exception was not entered from an in-flight arrangement",
            )
            require(
                -pitch < mid["shift_px"] < 0
                and start["phase_origin_ms"] == mid["phase_origin_ms"]
                and math.isclose(settled["ms"], start["phase_origin_ms"] + report["duration_ms"])
                and settled["phase_origin_ms"] is None
                and settled["shift_px"] == 0,
                "first fitting recovery did not progress and settle at its original 220 ms deadline",
            )
        return old_alignment(report, exception)


def inspect(report, directory, *, codec=None, previous=None):
    """Decode only during rehearsal. Live admission revalidates producer rows and bound PNGs."""
    case = report["case"]
    if case not in ("revision", "divider", "ink-exception"):
        return None
    offline = report["mode"] == "offline"
    try:
        marks = report["milestones"]
        names = [m["name"] for m in marks]
        require(
            names
            and len(set(names)) == len(names)
            and all(re.fullmatch(r"[a-z0-9-]+", n) for n in names),
            "missing or duplicate landmarks",
        )
        by_name = dict(zip(names, marks, strict=True))
        cut = None
        require(
            report["cleanup_error"] is None and report["error"] is None,
            "native cleanup or case error",
        )
        work(report, marks)
        geometry = report["geometry"]
        trace = report["publication_trace"]
        if not offline and report["variant"] == "scroll":
            live_clock(report, by_name)
        box = None
        if case == "revision":
            revision(by_name, trace, report["duration_ms"], offline)
        elif case == "divider":
            box = divider(by_name, trace, geometry, offline)
        else:
            cut = ink_exception(report, by_name)
        if not offline:
            return None
        view = geometry["viewport"]
        captures = {}
        for m in marks:
            name = m["name"] + ".png"
            v = m["validation"]
            require(
                v["png"] == name
                and v["exact_crop_bytes"] == math.prod(view) * 4
                and v["visible_ink"] > 0,
                f"{name}: missing visible full viewport",
            )
            captures[name] = rest.png_digest(directory / name)
            if codec is not None:
                with codec[0].open(directory / name, formats=["PNG"]) as image:
                    require(
                        list(image.size) == view and image.mode == "RGBA", "invalid case viewport"
                    )
                    with image.getchannel("A") as alpha:
                        require(
                            sum(alpha.histogram()[1:]) == v["visible_ink"],
                            f"{name}: crop ink differs",
                        )
        if cut is not None:
            for name in (cut["before_png"], cut["aligned_png"]):
                captures[name] = rest.png_digest(directory / name)
            if codec is not None:
                alignment_pixels(directory, cut, view, codec)
        if box is not None:
            name = "fixed-divider.png"
            captures[name] = rest.png_digest(directory / name)
            if codec is not None:
                with codec[0].open(directory / name, formats=["PNG"]) as fixed:
                    require(
                        list(fixed.size) == view and fixed.getbbox() == tuple(box),
                        "fixed divider capture disagrees with reported position",
                    )
        if codec is None:
            require(captures == previous, "prepared case captures changed or were not verified")
        return captures
    except (KeyError, IndexError, TypeError, ValueError, StopIteration, OSError) as exc:
        raise ValueError(f"{case}: incomplete technical evidence: {exc}") from exc
