"""Technical admission evidence for moving captions (never wearer evidence)."""

from __future__ import annotations

import math
import re

if __package__:
    from . import vr_caption_quality as quality
    from . import vr_caption_rest as rest
else:
    import vr_caption_quality as quality
    import vr_caption_rest as rest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def composed_frames(trace, *, initial_front=None):
    """A successful return can only credit the concrete frame that finished rendering."""
    keys = ("frame_id", "source_generation", "output_index", "sampled_shift_px", "pose_sample_ms")
    successes = []
    pending = ready = discarded = None
    prepared = None
    draws = 0
    last_id = initial_front if initial_front is not None else 0
    for event in trace:
        kind = event["event_kind"]
        if kind == "semantic_prepare":
            prior = successes[-1][0] if successes else None
            require(
                pending is None
                and prepared is None
                and discarded is None
                and event["prior_frame_id"] == (prior["frame_id"] if prior else initial_front)
                and (prior is None or ns(prior["ms"]) <= ns(event["ms"])),
                "semantic source preparation did not retain the last submitted frame",
            )
            prepared = event
            continue
        if kind not in (
            "composition",
            "ready",
            "discarded_overdue",
            "publication",
            "pose_publication",
        ):
            continue
        if kind == "discarded_overdue":
            require(
                ready is not None
                and discarded is None
                and event["frame_id"] == ready["frame_id"]
                and ns(event["ms"]) >= ns(ready["ms"]),
                "discard is not bound to a ready unpublished frame",
            )
            discarded = ready, event
            pending = ready = None
            continue
        identity = tuple(event[k] for k in keys)
        if kind == "composition":
            require(
                pending is None and type(event["frame_id"]) is int and event["frame_id"] > last_id,
                "duplicate or overwritten in-flight frame",
            )
            if prepared:
                require(
                    event["source_generation"] == prepared["prepared_generation"]
                    and ns(prepared["ms"]) <= ns(event["ms"]),
                    "composed output uses a different source than the completed preparation",
                )
            if discarded:
                prior, cut = discarded
                require(
                    event["source_generation"] == prior["source_generation"]
                    and event["output_index"] == prior["output_index"]
                    and event["sampled_shift_px"] == 0
                    and ns(event["pose_sample_ms"]) >= ns(cut["ms"]),
                    "overdue frame was not redrawn in the same back buffer at the canonical pose",
                )
            pending = (identity, ns(event["ms"]))
            last_id = event["frame_id"]
            draws += 1
        elif kind == "ready":
            require(
                pending is not None
                and ready is None
                and identity == pending[0]
                and ns(event["pose_sample_ms"]) <= pending[1] <= ns(event["ms"]),
                "readiness did not confirm the composed pixel frame",
            )
            ready = event
        else:
            require(
                ready is not None and identity == pending[0] and ns(ready["ms"]) <= ns(event["ms"]),
                "texture submission does not match a GPU-ready composed frame",
            )
            require(
                (kind == "publication") == (prepared is not None),
                "semantic publication without exactly one preparation, or rerasterized pose tick",
            )
            if discarded:
                require(
                    ns(discarded[0]["pose_sample_ms"])
                    < ns(event["terminal_deadline_ms"])
                    <= ns(discarded[1]["ms"]),
                    "overdue redraw not bound to its original deadline",
                )
            successes.append((event, draws))
            pending = ready = discarded = None
            prepared = None
    require(
        pending is None and discarded is None and prepared is None,
        "unsettled prepared frame after final observation",
    )
    return successes


def successful_fronts(report, marks):
    """Match each observed front to its last successful texture submission, not a target pose."""
    trace = report["publication_trace"]
    initial = report.get("cue", {}).get("pool")
    frames = composed_frames(trace, initial_front=initial["frame_id"] if initial else None)
    publications = [e for e, _ in frames]
    if initial:
        require(
            publications
            and publications[0]["output_index"] != initial["output_index"]
            and publications[0]["source_generation"] > initial["source_generation"],
            "first case publication did not replace the retained title in the alternate output",
        )
    live = report["mode"] == "live"
    scroll = report["variant"] == "scroll"
    generation = None
    last = None
    consumed = semantic = poses = 0
    fronts = {}
    previous_observation = 0
    for step, mark in zip(report["input_steps"], marks, strict=True):
        name, counts = mark["name"], mark["counts"]
        observed = ns(mark["ms"])
        require(
            previous_observation <= observed,
            f"{name}: observation predates the preceding milestone",
        )
        previous_observation = observed
        require(step["name"] == name, "scheduled landmark mismatch")
        before = semantic
        total = counts["openvr_submits" if live else "controlled_publications"]
        require(
            type(total) is int and consumed <= total <= len(publications),
            f"{name}: inconsistent successful publication count",
        )
        while consumed < total:
            e = publications[consumed]
            stamp = ns(e["ms"])
            shift = e["sampled_shift_px"]
            index = e["output_index"]
            require(
                type(shift) in (int, float)
                and math.isfinite(shift)
                and e["phase_shift"] == shift
                and type(index) is int
                and index in (0, 1)
                and ns(e["pose_sample_ms"]) <= stamp <= ns(mark["ms"])
                and (last is None or ns(last["ms"]) <= stamp)
                and (last is None or index != last["output_index"]),
                f"{name}: invalid sampled pose, output buffer or submission clock",
            )
            if e["event_kind"] == "publication":
                semantic += 1
                new = e["publication_succeeded"]
                require(
                    type(new) is int and (generation is None or new > generation),
                    f"{name}: stale semantic publication",
                )
                generation = new
            else:
                poses += 1
                require(
                    scroll and last is not None and last["phase_origin_ms"] is not None,
                    f"{name}: texture tick without active motion",
                )
            require(
                generation is not None
                and e["source_generation"] == e["publication_succeeded"] == generation,
                f"{name}: successful texture contains a stale source generation",
            )
            if not scroll:
                require(
                    shift == 0 and e["phase_origin_ms"] is None, f"{name}: moving off reference"
                )
            last = e
            consumed += 1
        updated = step["input"] is not None
        require(
            last is not None
            and ns(last["ms"]) <= observed
            and (consumed == len(publications) or observed <= ns(publications[consumed]["ms"]))
            and semantic == before + int(updated)
            and (not updated or step["input"] == mark["slots"])
            and mark["published_generation"] == generation
            and mark["published_shift_px"] == last["sampled_shift_px"]
            and mark["output_index"] == last["output_index"]
            and mark["published_frame_id"] == last["frame_id"]
            and ns(mark["published_pose_sample_ms"]) == ns(last["pose_sample_ms"]),
            f"{name}: milestone does not describe the last successfully submitted pixels",
        )
        require(
            counts["semantic_renders"] == counts["readiness_checks"] == semantic
            and counts["pose_publications"] == poses
            and counts["pose_draws"]
            == counts["pose_readiness_checks"]
            == frames[consumed - 1][1] - semantic
            and counts["pose_draws"] >= poses
            and counts["controlled_publications" if live else "openvr_submits"] == 0
            and counts["openvr_bounds_calls"] == 0
            and (counts["readbacks"] == 0 if live else counts["readbacks"] > 0),
            f"{name}: rendering, readiness and successful submissions disagree",
        )
        require(
            mark["phase_origin_ms"] == last["phase_origin_ms"],
            f"{name}: observed phase disagrees with successful publication",
        )
        if mark["phase_origin_ms"] is None:
            require(
                mark["published_shift_px"] == 0 and mark["next_due_ms"] is None,
                f"{name}: logical rest but nonterminal pixels or pending timer",
            )
        else:
            require(
                ns(mark["next_due_ms"]) <= ns(mark["phase_origin_ms"]) + ns(report["duration_ms"]),
                f"{name}: active movement lost its original deadline",
            )
        fronts[name] = last
    require(
        consumed == len(publications) and report["counters"] == marks[-1]["counts"],
        "unreported work after final observation",
    )
    return publications, fronts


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


def publication_clock(report, marks, publications):
    """Scheduled points are relative to successful semantic returns, not nominal issue times."""
    pubs = {e["publication_succeeded"]: e for e in publications if e["event_kind"] == "publication"}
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


def remaining(fraction):
    """Independent cubic inversion. X is elapsed time; Y is distance already traveled."""
    if fraction <= 0:
        return 1.0
    if fraction >= 1:
        return 0.0

    def bezier(t, a, b):
        return 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t * t * b + t**3

    lo, hi = 0.0, 1.0
    for _ in range(40):
        t = (lo + hi) / 2
        if bezier(t, 0.215, 0.355) < fraction:
            lo = t
        else:
            hi = t
    return 1.0 - bezier((lo + hi) / 2, 0.61, 1.0)


def reading_units(slot, role):
    source = slot.get(role + "_reading_text") or slot["main" if role == "primary" else "secondary"]
    spans = slot.get(role + "_readings")
    if spans is None:
        return ()
    require(isinstance(spans, list) and spans, "empty serialized reading annotation")
    offset = 0
    units = []
    for s in spans:
        base = s["text"]
        require(
            isinstance(base, str)
            and base
            and s["start"] == offset
            and s["end"] == offset + len(base)
            and source.startswith(base, offset),
            f"{role}: reading unit detached from its caption source",
        )
        offset += len(base)
        if s.get("reading") is not None:
            require(
                isinstance(s["reading"], str)
                and s["reading"].strip()
                and (s["language"], s["scheme"])
                in {("ko", "rr"), ("ja", "furigana"), ("zh", "pinyin")},
                f"{role}: missing reading text, language or scheme",
            )
            units.append((base, s["reading"], s["language"], s["scheme"]))
    require(offset == len(source) and units, f"{role}: incomplete source-aligned annotation")
    return tuple(units)


def reading_region(geometry, rank):
    viewport = geometry["viewport"][1]
    scale = geometry["raster_scale"]
    require(scale == 0.75, "unexpected reading probe raster scale")
    center = (
        2 * geometry["top_px"] + geometry["pitch_px"] + geometry["ordinary_block_height_px"]
    ) / (2 * scale)
    divider = math.floor(center - 6 + 0.5)
    end, start = math.floor(divider * scale), math.ceil((divider + 12) * scale)
    h = min(end, viewport - start)
    require(0 < h and end < start < viewport, "reading viewport has no protected fixed slot")
    if rank == 0:
        top = (end - h) // 2
    else:
        top = start + (viewport - start - h) // 2
    return top, h


def reading_sequence(report, marks):
    pending, push, ready, revised, settled, promoted, expiry = (
        marks[name]
        for name in (
            "pending-pair",
            "full-up",
            "guide-ready",
            "text-revision",
            "guide-rest",
            "promoted",
            "partner-expired",
        )
    )
    prior, lower_pending = pending["slots"]
    before, school = push["slots"]
    annotated, same_school = ready["slots"]
    translated, still_school = revised["slots"]
    promoted_school, chinese = promoted["slots"]
    require(
        prior == marks["reference-pair"]["slots"][1]
        and lower_pending == before
        and not before["peer"]
        and before.get("primary_reading_eligible") is True
        and not reading_units(before, "primary")
        and len(pending["layout"]["blocks"][1]["primary_lines"]) == 2,
        "pending reading must show the two-row Self base before conversion",
    )
    require(
        before["id"] == annotated["id"] == translated["id"]
        and school == same_school == still_school
        and before["main"] == annotated["main"] == translated["main"]
        and before["secondary"] == annotated["secondary"]
        and translated["secondary"] != annotated["secondary"]
        and settled["slots"] == revised["slots"],
        "guide completion revised an unrelated caption, base text or identity",
    )
    korean = reading_units(annotated, "primary")
    japanese = reading_units(school, "secondary")
    mandarin = reading_units(chinese, "secondary")
    require(
        {u[1] for u in korean} >= {"gachi", "hakgyo"}
        and all(u[2] == "ko" for u in korean)
        and reading_units(translated, "primary") == korean
        and not reading_units(annotated, "secondary")
        and japanese
        and all(u[2] == "ja" for u in japanese)
        and not reading_units(school, "primary")
        and promoted_school["id"] == school["id"]
        and reading_units(promoted_school, "primary") == japanese
        and not reading_units(promoted_school, "secondary")
        and mandarin
        and all(u[2] == "zh" for u in mandarin)
        and not reading_units(chinese, "primary"),
        "missing or misassigned Korean, Japanese promoted, or Chinese secondary reading units",
    )
    require(
        expiry["slots"] == [promoted_school]
        and marks["promotion-rest"]["slots"] == expiry["slots"]
        and not marks["clear"]["slots"]
        and not marks["idle"]["slots"],
        "expired reading or base remains present",
    )
    first_pair = marks["reference-pair"]["slots"]
    full, lower = marks["overflow"]["slots"]
    require(
        len(first_pair) == 2
        and all(reading_units(first_pair[0], role) for role in ("primary", "secondary"))
        and all(reading_units(full, role) for role in ("primary", "secondary"))
        and reading_units(lower, "primary") == mandarin
        and marks["overflow-hold"]["slots"] == [full, lower],
        "missing both-fit, pressure-priority or one-sided promoted Pinyin scene",
    )
    removal = marks["cue-removal"]["slots"]
    require(
        removal == [full, dict(lower, secondary=READING_CUES["cue-removal"][0][2])],
        "removal instruction changed the pressure turn, guide or unrelated caption",
    )
    for name, m in marks.items():
        for i, (slot, block) in enumerate(zip(m["slots"], m["layout"]["blocks"], strict=True)):
            rows = block["rows"]
            wanted = {
                role: [word for u in reading_units(slot, role) for word in u[1].split()]
                for role in ("primary", "secondary")
            }
            if name in ("overflow", "overflow-hold", "cue-removal") and i == 0:
                wanted["primary"] = []
            require(
                quality.guide_tokens(rows) == wanted,
                "visible guides did not match the surviving role and source units",
            )
            base = slot.get("primary_reading_text") or slot["main"]
            sub = slot.get("secondary_reading_text") or slot["secondary"]
            primary = rows["primary"]
            secondary = rows["secondary"]
            require(
                0 < len(primary) <= 2
                and [row["text"] for row in primary] == block["primary_lines"]
                and "".join("".join(block["primary_lines"]).split()) == "".join(base.split())
                and (secondary["text"] if secondary else "")
                == (block["secondary_line"] or "")
                == sub
                and not block["truncated_primary"]
                and not block["truncated_secondary"],
                "missing base text or exceeded two-primary/one-secondary reading budget",
            )
            if name in ("cue-direction", "cue-late", "cue-priority"):
                require(
                    not wanted["primary"] and not wanted["secondary"] and len(m["slots"]) == 1,
                    "instruction must occupy a separate ordinary caption before measurement",
                )
                continue
            top, height = reading_region(report["geometry"], i)
            scale = report["geometry"]["raster_scale"]
            require(
                math.isclose(block["logical_top"] * scale, top, abs_tol=0.001)
                and math.isclose(block["logical_bottom"] * scale, top + height, abs_tol=0.001),
                "reading changed the fixed slot bounds",
            )
            for row in (*primary, *([secondary] if secondary else []), *rows["guides"]):
                left, t, r, b = row["ink_bounds"]
                require(
                    0 <= left * scale <= r * scale <= report["geometry"]["viewport"][0]
                    and top <= math.floor(t * scale) <= math.ceil(b * scale) <= top + height,
                    "shaped base or guide is outside its protected reading slot",
                )
    for start, end in (
        ("reference-pair", "cue-late"),
        ("guide-rest", "promoted"),
        ("promotion-rest", "cue-priority"),
        ("overflow", "cue-removal"),
        ("clear", "idle"),
    ):
        require(
            marks[end]["scheduled_ms"] - marks[start]["scheduled_ms"] >= 1000,
            "reading condition is scheduled too briefly for observation",
        )
    for name, following in (
        ("cue-direction", "reference-pair"),
        ("cue-late", "pending-pair"),
        ("cue-priority", "overflow"),
        ("cue-removal", "clear"),
    ):
        require(
            marks[following]["scheduled_ms"] - marks[name]["scheduled_ms"] >= 2500,
            "instruction not held before its intended reading comparison",
        )
    if report["variant"] == "scroll" and report["mode"] == "offline":
        require(
            push["published_shift_px"]
            > ready["published_shift_px"]
            > revised["published_shift_px"]
            > 0
            and push["phase_origin_ms"] == ready["phase_origin_ms"] == revised["phase_origin_ms"]
            and settled["anchor_generation"] == push["published_generation"]
            and ns(settled["due_ms"]) == ns(push["phase_origin_ms"]) + ns(report["duration_ms"])
            and settled["published_shift_px"] == marks["promotion-rest"]["published_shift_px"] == 0,
            "guide callback or same-turn text revision restarted the original motion clock",
        )


def has_divider(case, mark):
    return case == "divider" or (case == "readings" and len(mark["slots"]) == 2)


def handoff_evidence(report, previous, current, prior_frame, publication, key, old_y, new_y):
    """Different semantic sources may rasterize glyph edges differently; they may not move ink."""
    old_i = next(i for i, t in enumerate(previous["slots"]) if (t["id"], t["peer"]) == key)
    new_i = next(i for i, t in enumerate(current["slots"]) if (t["id"], t["peer"]) == key)
    old, new = previous["slots"][old_i], current["slots"][new_i]
    if old != new and dict(old, lower_slot=False) != dict(new, lower_slot=False):
        return False  # The glyphs themselves were changed by the semantic revision.
    prior, shift = prior_frame["sampled_shift_px"], publication["sampled_shift_px"]
    handoff = current["survivor"]
    require(
        handoff["id"] == key[0]
        and handoff["prior_frame_id"] == prior_frame["frame_id"]
        and handoff["old_anchor"] == old_y
        and handoff["new_anchor"] == new_y
        and handoff["prior_shift_px"] == prior
        and handoff["canonical_cut"] is False
        and math.isclose(handoff["prior_pose_rows"], old_y + prior, rel_tol=0, abs_tol=1e-7)
        and math.isclose(handoff["prepared_pose_rows"], old_y + prior, rel_tol=0, abs_tol=1e-7),
        "survivor comparison is not bound to the prior submitted frame",
    )
    if old_y == new_y and prior != shift:
        top, bottom = previous["ink_policy"]["turn_ink"][old_i]
        other = previous["ink_policy"]["turn_ink"][1 - old_i]
        overlap = max(0, min(other[1], bottom) - max(other[0], top)) if other else 0
        source = handoff["continuing_source"]
        stride = report["geometry"]["viewport"][0] * 4
        require(
            current["ink_policy"]["turn_ink"][new_i] == [top, bottom]
            and source["full_turn_rows"] == bottom - top
            and source["compared_bytes"] == (bottom - top - overlap) * stride
            and handoff["old_generation"] == prior_frame["source_generation"]
            and handoff["new_generation"] == publication["source_generation"]
            and handoff["new_frame_id"] == publication["frame_id"]
            and same_pose(handoff["published_shift_px"], shift),
            "continuing survivor comparison used a stale column or pose",
        )
        quality.structural(source, nonempty=True)
        return False
    require(
        math.isclose(handoff["same_pose_rows"], old_y + prior, rel_tol=0, abs_tol=1e-7)
        and math.isclose(handoff["same_pose_rows"], new_y + shift, rel_tol=0, abs_tol=1e-7),
        "same-pose comparison is not bound to the previous submitted survivor and current layout",
    )
    width, height = report["geometry"]["viewport"]

    def rows(mark, i, dy):
        ink = mark["ink_policy"]["turn_ink"][i]
        return (
            range(max(0, math.floor(ink[0] + dy)), min(height, math.ceil(ink[1] + dy)))
            if ink
            else range(0)
        )

    old_other = rows(previous, 1 - old_i, prior)
    new_other = rows(current, 1 - new_i, shift)
    with_rule = has_divider(report["case"], previous) or has_divider(report["case"], current)
    count = sum(
        y not in old_other and y not in new_other and (not with_rule or abs(y - height // 2) >= 10)
        for y in rows(previous, old_i, prior)
    )
    ink = handoff["ink"]
    attribution = handoff["attribution"]
    compared = handoff["compared_bytes"]
    equal, unequal = (
        attribution[k] for k in ("equal_neighbor_channels", "unequal_neighbor_channels")
    )
    changed = handoff["changed_pixels"]
    require(
        handoff["compared_bytes"] == count * width * 4
        and type(ink) is int
        and 0 <= ink <= count * width
        and type(changed) is int
        and 0 <= changed <= count * width
        and 0 <= handoff["max_channel_delta"] <= 255
        and (handoff["max_channel_delta"] != 0) == (changed != 0) == (handoff["bounds"] is not None)
        and attribution["old_generation"] == prior_frame["source_generation"]
        and attribution["new_generation"] == publication["source_generation"]
        and attribution["old_frame_id"] == prior_frame["frame_id"]
        and attribution["new_frame_id"] == publication["frame_id"]
        and all(type(x) is int and x >= 0 for x in (equal, unequal))
        and equal + unequal == compared
        and changed <= unequal
        and attribution["unexplained_channels"] == 0
        and handoff["visible_handoff"]
        == ("verified_source_neighbors" if ink else "no_unoccluded_visible_ink"),
        f"{current['name']}: same-pose difference is missing its source-neighbor attribution",
    )
    if previous["ink_policy"]["canonical_exception"]:
        # No disjoint full rows in the tall-accent recovery fixture. The separately
        # bound stock/recovery witness checks its isolated visible pixels.
        require(
            current["name"] == "recover-start"
            and count == ink == 0
            and attribution["source"] is None,
            "unexplained or nonempty canonical-exception recovery ROI",
        )
    else:
        quality.structural(attribution["source"], nonempty=True)
    return ink > 0


def same_pose(actual, expected):
    # Interpolation clocks can round to ns; the canonical target itself is exactly zero.
    return (
        actual == 0 if expected == 0 else math.isclose(actual, expected, abs_tol=1e-5, rel_tol=1e-8)
    )


def compact_proof(report, proof):
    size = math.prod(report["geometry"]["submitted_texture"]) * 4
    require(
        proof["compact_compared_bytes"] == size
        and type(proof["compact_mismatched_channels"]) is int
        and proof["compact_mismatched_channels"] == 0,
        "incomplete or inexact compact output comparison",
    )


def compact_capture(directory, validation, report, codec, viewport=None):
    name = validation["png"].removesuffix(".png") + ".compact.png"
    require(validation["submitted_png"] == name, "compact capture bound to wrong frame")
    file = directory / name
    if codec:
        try:
            import numpy as np
        except ImportError as exc:
            raise ValueError("--rehearsal requires NumPy for submitted pixel checks") from exc

        with codec[0].open(file, formats=["PNG"]) as output:
            require(
                list(output.size) == report["geometry"]["submitted_texture"]
                and output.mode == "RGBA"
                and output.n_frames == 1
                and viewport.size == (output.width * 2, output.height * 2),
                f"{name}: invalid compact dimensions or format",
            )
            with viewport.convert("RGBa") as src, output.convert("RGBa") as dst:
                pixels = np.asarray(src)
                actual = np.asarray(dst)
                for start in range(0, output.height, 32):
                    rows = pixels[2 * start : 2 * (start + 32)]
                    sums = np.add(rows[::2, ::2], rows[::2, 1::2], dtype=np.uint16)
                    sums += rows[1::2, ::2]
                    sums += rows[1::2, 1::2]
                    sums += 2
                    sums //= 4
                    require(
                        np.array_equal(sums, actual[start : start + 32]),
                        f"{name}: submitted pixels differ from the premultiplied box reference",
                    )
    return {name: rest.png_digest(file)}


def source_oracle(report, mark, event, expected):
    proof = event["source_oracle"]
    compact_proof(report, proof)
    size = math.prod(report["geometry"]["viewport"]) * 4
    if mark["ink_policy"]["canonical_exception"]:
        size = 0  # Direct canonical rendering is checked by matched rests and the independent stock witness.
    elif has_divider(report["case"], mark):
        x0, y0, x1, y1 = mark["validation"]["fixed_divider_bbox"]
        size -= (x1 - x0) * (y1 - y0) * 4
    require(
        proof["source_generation"] == event["source_generation"]
        and proof["frame_id"] == event["frame_id"]
        and proof["output_index"] == event["output_index"]
        and ns(proof["pose_sample_ms"]) == ns(event["pose_sample_ms"])
        and same_pose(proof["expected_shift_px"], expected)
        and proof["compared_bytes"] == size
        and proof["unexplained_channels"] == 0,
        f"{mark['name']}: source/output pixel comparison is missing, stale or used the wrong independent pose",
    )


def motion_clock(report, marks, publications, *, verify_pixels=False):
    """Check submitted pixel poses against prior successful fronts and the original clock."""
    active = None
    distance = prior_shift = 0.0
    previous = {}
    previous_lower = None
    old_mark = prior_frame = None
    visible_handoffs = 0
    starts = {
        m["published_generation"]: m
        for m, s in zip(marks, report["input_steps"], strict=True)
        if s["input"] is not None
    }
    duration = ns(report["duration_ms"])
    for e in publications:
        shift = e["sampled_shift_px"]
        terminal = e["terminal_deadline_ms"]
        sample = ns(e["pose_sample_ms"])
        origin = e["phase_origin_ms"]
        origin = None if origin is None else ns(origin)
        delta = 0
        cut = False
        if e["event_kind"] == "publication":
            mark = starts[e["source_generation"]]
            slots = mark["slots"]
            blocks = mark["layout"]["blocks"]
            require(len(slots) == len(blocks) <= 2, "submitted source layout lost a visible turn")
            positions = {}
            lower = None
            geometry = report["geometry"]
            for i, (slot, block) in enumerate(zip(slots, blocks, strict=True)):
                key = slot["id"], slot["peer"]
                retained = len(slots) == 1 and key == previous_lower
                rank = 1 if retained else i
                require(
                    block["id"] == key[0]
                    and key not in positions
                    and slot.get("lower_slot", False) is retained,
                    "wrong turn order or retained lower slot",
                )
                if rank:
                    lower = key
                canonical = geometry["top_px"] + rank * geometry["pitch_px"]
                if report["case"] == "readings" and any(
                    slot.get(role + "_reading_eligible") or slot.get(role + "_readings")
                    for role in ("primary", "secondary")
                ):
                    canonical, _ = reading_region(geometry, rank)
                require(
                    math.isclose(
                        block["logical_top"] * geometry["raster_scale"], canonical, abs_tol=0.001
                    ),
                    "source slot is not at its canonical placement",
                )
                positions[key] = canonical
            previous_lower = lower
            survivor = next((k for k in positions if k in previous), None)
            policy = mark["ink_policy"]
            require(
                policy["canonical_exception"] is (policy["required_rows"] > policy["capacity_rows"])
                and (not policy["canonical_exception"] or report["case"] == "ink-exception"),
                "canonical cut without measured overflow",
            )
            cut = (
                survivor is None
                or mark["ink_policy"]["canonical_exception"]
                or report["variant"] == "off"
            )
            if not cut:
                delta = previous[survivor] - positions[survivor]
                if verify_pixels and (delta or (len(previous) == 2 and len(positions) == 1)):
                    visible_handoffs += handoff_evidence(
                        report,
                        old_mark,
                        mark,
                        prior_frame,
                        e,
                        survivor,
                        previous[survivor],
                        positions[survivor],
                    )
            old_mark = mark
            previous = positions
        if cut:
            expected = 0
            active = None
        elif delta:
            # A new arrangement starts from actual pixels, not an unsubmitted projected pose.
            expected = distance = prior_shift + delta
            active = ns(e["ms"]) if distance else None
        elif active is not None:
            elapsed = sample - active
            require(elapsed >= 0, "sample predates original publication")
            expected = distance * remaining(elapsed / duration)
            if elapsed >= duration:
                require(
                    terminal is not None and ns(terminal) == active + duration and shift == 0,
                    "terminal texture not delivered on the original publication deadline",
                )
                active = None
            else:
                require(terminal is None, "premature terminal publication")
        else:
            expected = 0
        require(
            origin == active and same_pose(shift, expected),
            "submitted pixels restarted, snapped, or used a stale pose instead of the sampled curve",
        )
        if verify_pixels:
            source_oracle(report, old_mark, e, expected)
        prior_shift = shift
        prior_frame = e
    require(active is None, "motion still active after the final submission")
    if verify_pixels and report["variant"] == "scroll" and report["case"] != "static":
        require(visible_handoffs > 0, "no eligible handoff compared actual visible survivor ink")


def revision(by_name, *, compare_moving_samples):
    start, mid, update, settled = (by_name[n] for n in ("full-up", "mid-scroll", "updated", "rest"))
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
    if compare_moving_samples:
        require(
            start["published_shift_px"]
            > mid["published_shift_px"]
            > update["published_shift_px"]
            > 0
            and start["phase_origin_ms"] == mid["phase_origin_ms"] == update["phase_origin_ms"]
            and settled["phase_origin_ms"] is None
            and settled["published_shift_px"] == 0,
            "revision restarted, snapped or missed its original motion deadline",
        )
    require(
        settled["published_generation"] == update["published_generation"],
        "rest reached using a different semantic generation than the revised caption",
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
            and policy["canonical_exception"] is oversized,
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
        all(
            m["phase_origin_ms"] is None and m["published_shift_px"] == 0
            for m in (exception, held, idle)
        )
        and exception["output_index"] == held["output_index"]
        and exception["published_pose_sample_ms"] == held["published_pose_sample_ms"],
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
            moving["published_shift_px"] > 0 and start["published_shift_px"] == -pitch,
            "eligible fitting input did not immediately start normal signed motion",
        )
        if report["mode"] == "offline":
            require(
                any(
                    e["event_kind"] == "pose_publication"
                    and e["source_generation"] == moving["published_generation"]
                    and 0 < e["sampled_shift_px"] < pitch
                    for e in report["publication_trace"]
                )
                and -pitch < mid["published_shift_px"] < 0
                and start["phase_origin_ms"] == mid["phase_origin_ms"]
                and settled["phase_origin_ms"] is None
                and settled["published_shift_px"] == 0,
                "exception was not entered in flight or first fitting input failed to resume normal motion",
            )


READING_CUES = {
    "cue-direction": [
        ("I:direction", "primary", "Reading direction"),
        ("I:direction", "secondary", "Top: both rows have guides. Bottom: translation only."),
    ],
    "cue-late": [
        ("I:late", "primary", "Late guides"),
        ("I:late", "secondary", "Watch the Korean main gain guides as it moves up."),
    ],
    "cue-priority": [
        ("I:priority", "primary", "Reading priority"),
        ("I:priority", "secondary", "With limited space, the translation keeps its guide."),
    ],
    "cue-removal": [("R:cue", "secondary", "Next: both captions and their guides disappear.")],
}
VARIANT_LABELS = {"scroll": "SCROLL | Basic scroll 220 ms", "off": "OFF | no motion"}


def label_proof(mark, expected, report, *, alpha=None):
    layout = {b["id"]: b for b in mark["layout"]["blocks"]}
    labels = mark["labels"]
    require(
        [(label["block_id"], label["role"], label["text"]) for label in labels] == expected,
        "missing, reordered or incorrect wearer-facing instruction",
    )
    scale = report["geometry"]["raster_scale"]
    width, height = report["geometry"]["viewport"]
    prior = 0
    for ident, label in zip(expected, labels, strict=True):
        block, role, text = ident
        b = layout[block]
        row = b["rows"][role]
        require(
            b["primary_lines"] == [text] if role == "primary" else b["secondary_line"] == text,
            "wearer instruction not present in the corresponding submitted layout",
        )
        if role == "primary":
            require(len(row) == 1, "instruction cannot be clipped or split between primary rows")
            row = row[0]
        left, top, right, bottom = row["ink_bounds"]
        box = label["bbox"]
        require(
            row["text"] == text
            and row["role"] == role
            and box
            == [
                math.floor(left * scale),
                math.floor(top * scale),
                math.ceil(right * scale),
                math.ceil(bottom * scale),
            ]
            and 0 <= box[0] < box[2] <= width
            and prior <= box[1] < box[3] <= height,
            "instruction region does not belong to its shaped role or overlaps another label",
        )
        prior = box[3]
        if report["mode"] == "live":
            require(label["ink"] is None, "live cue must not be credited with a readback")
        else:
            require(
                quality.positive(label["ink"])
                and label["ink"] <= (box[2] - box[0]) * (box[3] - box[1]),
                "missing actual ink for a required wearer-facing label",
            )
            if alpha is not None:
                with alpha.crop(tuple(box)) as pixels:
                    require(
                        sum(pixels.histogram()[1:]) == label["ink"],
                        "submitted PNG is missing its role-specific label",
                    )


def cue_proof(cue, report, directory, codec):
    case = report["case"]
    variant = VARIANT_LABELS[report["variant"]]
    require(
        cue["case_label"] == case
        and cue["variant_label"] == variant
        and cue["live_hold_ms"] >= 2000
        and len(cue["layout"]["blocks"]) == 1,
        "case, variant or wearer title hold differs",
    )
    expected = [("cue", "primary", case), ("cue", "secondary", variant)]
    label_proof(cue, expected, report)
    (frame,) = composed_frames(cue["publication_trace"])
    submitted, draws = frame
    pool = cue["pool"]
    require(
        draws == 1
        and submitted["event_kind"] == "publication"
        and submitted["sampled_shift_px"] == 0
        and all(pool[k] == submitted[k] for k in ("frame_id", "source_generation", "output_index")),
        "title is not bound to the successful semantic submission",
    )
    if report["mode"] == "live":
        return {}
    v = cue["validation"]
    view = report["geometry"]["viewport"]
    proof = submitted["source_oracle"]
    compact_proof(report, proof)
    require(
        v["png"] == "cue.png"
        and v["source_oracle"] == proof
        and v["visible_ink"] >= sum(label["ink"] for label in cue["labels"])
        and proof["expected_shift_px"] == 0
        and proof["unexplained_channels"] == 0
        and ns(proof["pose_sample_ms"]) == ns(submitted["pose_sample_ms"])
        and proof["compared_bytes"] == math.prod(view) * 4
        and all(proof[k] == pool[k] for k in ("frame_id", "source_generation", "output_index")),
        "title PNG is not the registered canonical viewport",
    )
    file = directory / "cue.png"
    captures = {"cue.png": rest.png_digest(file)}
    if codec:
        with codec[0].open(file, formats=["PNG"]) as png:
            require(
                list(png.size) == view and png.mode == "RGBA" and png.n_frames == 1,
                "invalid submitted cue PNG",
            )
            with png.getchannel("A") as alpha:
                label_proof(cue, expected, report, alpha=alpha)
                require(
                    sum(alpha.histogram()[1:]) == v["visible_ink"],
                    "title readback does not match composed PNG",
                )
            captures.update(compact_capture(directory, v, report, codec, png))
    else:
        captures.update(compact_capture(directory, v, report, None))
    return captures


def inspect(report, directory, *, codec=None, previous=None):
    """Decode only during rehearsal. Live admission revalidates producer rows and bound PNGs."""
    case = report["case"]
    if case not in (
        "static",
        "placement",
        "reuse",
        "revision",
        "interrupt",
        "divider",
        "large",
        "ink-exception",
        "readings",
    ):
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
        captures = cue_proof(report["cue"], report, directory, codec)
        require(
            report["cleanup_error"] is None and report["error"] is None,
            "native cleanup or case error",
        )
        publications, fronts = successful_fronts(report, marks)
        motion_clock(report, marks, publications, verify_pixels=offline)
        publication_clock(report, by_name, publications)
        if case == "readings":
            reading_sequence(report, by_name)
            for name, expected in READING_CUES.items():
                require(
                    by_name[name]["published_shift_px"] == 0
                    and by_name[name]["phase_origin_ms"] is None,
                    "wearer instruction not on its resting viewport",
                )
                label_proof(by_name[name], expected, report)
        if case == "placement":
            first = by_name["first-self"]["slots"]
            joined = by_name["join"]["slots"]
            lower = by_name["top-expired"]["slots"]
            revised = by_name["lower-revised"]["slots"]
            peer = by_name["first-peer"]["slots"]
            require(
                len(first) == len(lower) == len(revised) == len(peer) == 1
                and len(joined) == 2
                and not first[0]["peer"]
                and joined[:1] == first
                and lower == [dict(joined[1], lower_slot=True)]
                and revised[0]["id"] == lower[0]["id"]
                and revised[0]["secondary"] != lower[0]["secondary"]
                and by_name["full-up"]["slots"][0] == by_name["bottom-expired"]["slots"][0]
                and by_name["bottom-expired"]["slots"]
                == [dict(joined[1], secondary=revised[0]["secondary"])]
                and not by_name["clear"]["slots"]
                and peer[0]["peer"]
                and by_name["upper-insertion"]["slots"][1:] == peer
                and by_name["peer-retained"]["slots"] == [dict(peer[0], lower_slot=True)]
                and by_name["fill-above"]["slots"][1:] == peer
                and by_name["peer-push"]["slots"][:1] == peer
                and by_name["peer-push"]["slots"][1:] == by_name["peer-retarget"]["slots"][:1],
                "placement omitted an arrival, revision, expiry or slot handoff",
            )
        if case in ("readings", "interrupt") and offline and report["variant"] == "scroll":
            start, end = (
                ("promoted", "promotion-rest")
                if case == "readings"
                else ("full-up", "survivor-rest")
            )
            launch, expiry, settled = (by_name[k] for k in (start, "partner-expired", end))
            require(
                expiry["slots"] == launch["slots"][:1] == settled["slots"]
                and launch["published_shift_px"] > expiry["published_shift_px"] > 0
                and expiry["phase_origin_ms"] == launch["phase_origin_ms"]
                and settled["anchor_generation"] == launch["published_generation"]
                and ns(settled["due_ms"])
                == ns(launch["phase_origin_ms"]) + ns(report["duration_ms"])
                and settled["published_generation"] == expiry["published_generation"]
                and settled["published_shift_px"] == 0,
                "expiry reversed, restarted or interrupted the original push",
            )
        if case == "revision":
            revision(by_name, compare_moving_samples=offline and report["variant"] == "scroll")
        if case == "ink-exception":
            ink_exception(report, by_name)
        if case == "divider" and report["variant"] == "scroll":
            for name, sign in (("forward", 1), ("reverse", -1)):
                gen = by_name[name]["published_generation"]
                require(
                    len(by_name[name]["slots"]) == 2
                    and any(
                        e["event_kind"] == "pose_publication"
                        and e["source_generation"] == gen
                        and sign * e["sampled_shift_px"] > 0
                        and not float(e["sampled_shift_px"]).is_integer()
                        for e in publications
                    ),
                    f"{name}: no signed fractional movement through the fixed rule",
                )
        if case == "interrupt":
            replace = by_name["coalesced-replacement"]
            require(
                not (
                    {s["id"] for s in by_name["re-entry"]["slots"]}
                    & {s["id"] for s in replace["slots"]}
                )
                and replace["phase_origin_ms"] is None
                and replace["published_shift_px"] == 0
                and fronts["coalesced-replacement"]["event_kind"] == "publication"
                and not by_name["clear"]["slots"]
                and not by_name["clear-idle"]["slots"]
                and by_name["fresh"]["slots"],
                "ordinary all-new replacement or clearing did not immediately publish the latest scene",
            )
        if not offline:
            return None
        view = report["geometry"]["viewport"]
        fixed = None
        require("cue" not in by_name, "instruction title cannot be overwritten by case snapshots")
        for m in marks:
            name = m["name"] + ".png"
            v = m["validation"]
            require(
                v["source_oracle"] == fronts[m["name"]]["source_oracle"],
                f"{name}: viewport readback not bound to the successful frame's pixel comparison",
            )
            canonical = (
                v["source_oracle"]["expected_shift_px"] == 0
                and not has_divider(case, m)
                and not m["ink_policy"]["canonical_exception"]
            )
            require(
                v["canonical_compared_bytes"] == (math.prod(view) * 4 if canonical else None),
                f"{name}: missing or invalid independent canonical source/output comparison",
            )
            require(
                v["png"] == name
                and v["output_bytes"] == math.prod(view) * 4
                and type(v["visible_ink"]) is int
                and (
                    v["visible_ink"] == 0
                    if not m["slots"]
                    or (
                        case == "interrupt"
                        and report["variant"] == "scroll"
                        and m["name"] == "empty-viewport"
                    )
                    else v["visible_ink"]
                    >= (0 if case == "interrupt" and m["name"] == "next-fast" else 1)
                ),
                f"{name}: missing or incorrect composed viewport readback",
            )
            captures[name] = rest.png_digest(directory / name)
            rule = has_divider(case, m)
            if rule:
                box = v["fixed_divider_bbox"]
                core = v["divider_core"]
                x0, y0, x1, y1 = box
                a, b, c, d = core["rect"]
                require(
                    0 <= x0 <= a < c <= x1 <= view[0]
                    and 0 <= y0 <= b < d <= y1 <= view[1]
                    and x1 - x0 >= 980
                    and y1 - y0 <= 12
                    and abs(y0 - view[1] / 2) <= 10
                    and core["rgba"] == [230, 230, 230, 255]
                    and (fixed is None or fixed == (box, core)),
                    "fixed divider position, extent or color changed",
                )
                fixed = box, core
            elif case == "readings":
                require(
                    v["fixed_divider_bbox"] is None and v["divider_core"] is None,
                    f"{name}: unexpected divider on an empty or one-turn reading scene",
                )
            if codec is not None:
                with codec[0].open(directory / name, formats=["PNG"]) as image:
                    require(
                        list(image.size) == view and image.mode == "RGBA", "invalid case viewport"
                    )
                    if rule:
                        with image.crop(tuple(fixed[1]["rect"])) as pixels:
                            expected = tuple((v, v) for v in fixed[1]["rgba"])
                            require(
                                pixels.getextrema() == expected,
                                f"{name}: the divider is absent from the composed viewport",
                            )
                    with image.getchannel("A") as alpha:
                        if case == "readings" and m["name"] in READING_CUES:
                            label_proof(m, READING_CUES[m["name"]], report, alpha=alpha)
                        require(
                            sum(alpha.histogram()[1:]) == v["visible_ink"],
                            f"{name}: composed frame ink differs",
                        )
                    captures.update(compact_capture(directory, v, report, codec, image))
            else:
                captures.update(compact_capture(directory, v, report, None))
        if codec is None:
            require(captures == previous, "prepared case captures changed or were not verified")
        return captures
    except (KeyError, IndexError, TypeError, ValueError, StopIteration, OSError) as exc:
        raise ValueError(f"{case}: incomplete technical evidence: {exc}") from exc
