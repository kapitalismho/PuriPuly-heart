"""Synthetic clocks and small RGBA surfaces. These are validator tests, not GPU/headset results."""

import json
from copy import deepcopy

import pytest

pytest.importorskip("PIL")
from PIL import Image, ImageDraw

from scripts import vr_caption_case_evidence as evidence
from scripts import vr_caption_trial as trial


def turn(key, main=None, secondary=""):
    return dict(id=key, peer=False, main=main or key, secondary=secondary)


A, B, C, D = map(turn, "ABCD")
ACCENT = turn("C", "A" + "\u0301" * 128)


def structural_sample():
    return dict(
        compared_bytes=3072 * 3 * 4,
        ink=18,
        changed_pixels=0,
        max_channel_delta=0,
        lost_nonzero=0,
        gained_nonzero=0,
        lost_opaque=0,
        gained_opaque=0,
        flat_channel_changes=0,
        unmatched_components=0,
        displaced_components=0,
    )


def cubic(t):
    # Parameterized reference points, independent of the validator's inverse-time solver.
    s = 1 - t
    x = 3 * s * s * t * 0.215 + 3 * s * t * t * 0.355 + t**3
    y = 3 * s * s * t * 0.61 + 3 * s * t * t + t**3
    return 220 * x, 1 - y


def submitted_title(path, case, variant, live):
    label = evidence.VARIANT_LABELS[variant]
    block = dict(id="cue", primary_lines=[case], secondary_line=label, rows={})
    labels = []
    for role, text, y in (("primary", case, 2), ("secondary", label, 8)):
        box = [5, y, 12, y + 2]
        row = dict(role=role, text=text, ink_bounds=box)
        block["rows"][role] = [row] if role == "primary" else row
        labels.append(
            dict(block_id="cue", role=role, text=text, bbox=box, ink=None if live else 14)
        )
    ident = dict(
        frame_id=1, source_generation=1, output_index=1, sampled_shift_px=0, pose_sample_ms=0
    )
    trace = [
        dict(event_kind="semantic_prepare", prior_frame_id=None, prepared_generation=1, ms=0),
        *(dict(event_kind=kind, ms=0, **ident) for kind in ("composition", "ready", "publication")),
    ]
    proof = dict(
        frame_id=1,
        source_generation=1,
        output_index=1,
        expected_shift_px=0,
        pose_sample_ms=0,
        compared_bytes=3072 * 64 * 4,
        compact_compared_bytes=1536 * 32 * 4,
        compact_mismatched_channels=0,
        unexplained_channels=0,
    )
    trace[-1]["source_oracle"] = proof
    if not live:
        with Image.new("RGBA", (3072, 64)) as png:
            for item in labels:
                png.paste((255, 255, 255, 255), tuple(item["bbox"]))
            png.save(path / "cue.png")
            png.resize((1536, 32), Image.Resampling.BOX).save(path / "cue.compact.png")
    return dict(
        case_label=case,
        variant_label=label,
        live_hold_ms=2000,
        layout={"blocks": [block]},
        publication_trace=trace,
        pool=dict(frame_id=1, source_generation=1, output_index=1, texture_id="b"),
        labels=labels,
        validation=dict(
            png="cue.png", submitted_png="cue.compact.png", visible_ink=28, source_oracle=proof
        ),
    )


class Receipt:
    def __init__(self, path, case, *, live=False, latency=0, off=False):
        self.path = path
        self.path.mkdir(exist_ok=True)
        self.case, self.live, self.latency = case, live, latency
        self.gen = 1
        self.draws = self.sem = self.poses = 0
        self.index = 1
        self.front = self.anchor = None
        self.anchors, self.slots = {}, []
        self.trace, self.steps, self.marks = [], [], []
        self.variant = "off" if off else "scroll"
        self.report = dict(
            case=case,
            variant=self.variant,
            mode="live" if live else "offline",
            **trial.MOTION,
            status="passed",
            cleanup_complete=True,
            physical_observed=False,
            cleanup_error=None,
            error=None,
            geometry=dict(
                viewport=[3072, 64],
                submitted_texture=[1536, 32],
                full_uv=[0, 0, 1, 1],
                pitch_px=20,
                top_px=10,
                raster_scale=1,
            ),
            publication_trace=self.trace,
            input_steps=self.steps,
            milestones=self.marks,
            cue=submitted_title(path, case, self.variant, live),
        )

    def mark(
        self,
        name,
        at,
        *,
        slots=None,
        shift=None,
        start=False,
        terminal=False,
        anchor=None,
        delay=None,
        extra_ms=0,
    ):
        anchor = anchor or self.anchor
        origin, nominal, anchor_gen = self.anchors.get(anchor, (0, 0, 0))
        due = origin + at - nominal
        semantic = slots is not None
        old_front = self.front
        if semantic:
            self.slots = slots = deepcopy(slots)
            self.sem += 1
            self.gen += 1
            self.trace.append(
                dict(
                    event_kind="semantic_prepare",
                    prepared_generation=self.gen,
                    prior_frame_id=self.front["frame_id"] if self.front else 1,
                    ms=due,
                )
            )
        self.steps.append(dict(name=name, ms=at, after_publication=anchor, input=slots))
        if shift is not None:
            sample = due + extra_ms
            old_origin = self.front["phase_origin_ms"] if self.front else None
            self.index ^= 1

            def compose(sample, shift, wait):
                self.draws += 1
                ident = dict(
                    frame_id=self.draws + 1,
                    source_generation=self.gen,
                    output_index=self.index,
                    pose_sample_ms=sample,
                    sampled_shift_px=shift,
                )
                self.trace.extend(
                    [
                        dict(event_kind="composition", ms=sample, **ident),
                        dict(event_kind="ready", ms=sample + wait, **ident),
                    ]
                )
                return ident

            frame = compose(sample, shift, delay or 0)
            if delay is not None:
                self.trace.append(
                    dict(event_kind="discarded_overdue", ms=sample + delay, frame_id=self.draws + 1)
                )
                sample += delay
                shift, terminal = 0, True
                frame = compose(sample, shift, 0)
            published = sample + self.latency
            self.front = dict(
                **frame,
                event_kind="publication" if semantic else "pose_publication",
                publication_succeeded=self.gen,
                input_ms=due,
                ms=published,
                phase_shift=shift,
                phase_origin_ms=published if start else old_origin if shift else None,
                terminal_deadline_ms=old_origin + 220 if terminal else None,
            )
            if not self.live:
                bytes_compared = 3072 * 64 * 4
                if name in ("exception", "exception-hold"):
                    bytes_compared = 0
                elif self.case == "divider":
                    bytes_compared -= 1200 * 3 * 4
                self.front["source_oracle"] = dict(
                    frame_id=self.draws + 1,
                    source_generation=self.gen,
                    output_index=self.index,
                    pose_sample_ms=sample,
                    expected_shift_px=shift,
                    compared_bytes=bytes_compared,
                    compact_compared_bytes=1536 * 32 * 4,
                    compact_mismatched_channels=0,
                    unexplained_channels=0,
                )
            self.trace.append(self.front)
            self.poses += not semantic
        f = self.front
        observed = max(due, f["ms"])
        if semantic:
            self.anchor = name
            self.anchors[name] = (f["ms"], at, self.gen)
        n = self.sem + self.poses
        counts = dict(
            semantic_renders=self.sem,
            readiness_checks=self.sem,
            pose_publications=self.poses,
            pose_draws=self.draws - self.sem,
            pose_readiness_checks=self.draws - self.sem,
            openvr_bounds_calls=0,
            openvr_submits=n if self.live else 0,
            controlled_publications=0 if self.live else n,
            readbacks=0 if self.live else len(self.marks) + 1,
        )
        blocks = [
            dict(
                id=s["id"],
                primary_lines=[s["main"]],
                secondary_line=s["secondary"],
                logical_top=10 + 20 * (1 if s.get("lower_slot") else i),
            )
            for i, s in enumerate(self.slots)
        ]
        oversized = name in ("exception", "exception-hold")
        m = dict(
            name=name,
            ms=observed,
            scheduled_ms=at,
            due_ms=due,
            anchor_generation=anchor_gen,
            counts=counts,
            slots=self.slots,
            layout={"blocks": blocks},
            published_generation=self.gen,
            published_frame_id=f["frame_id"],
            output_index=self.index,
            published_pose_sample_ms=f["pose_sample_ms"],
            published_shift_px=f["sampled_shift_px"],
            shift_px=f["phase_shift"],
            phase_origin_ms=f["phase_origin_ms"],
            next_due_ms=None if f["phase_origin_ms"] is None else observed + 5,
            ink_policy=dict(
                required_rows=101 if oversized else 60,
                capacity_rows=100,
                canonical_exception=oversized,
                turn_ink=(
                    [
                        (
                            [0, 101]
                            if oversized and i == 1
                            else [b["logical_top"], b["logical_top"] + 3]
                        )
                        for i, b in enumerate(blocks)
                    ]
                    + [None, None]
                )[:2],
            ),
        )
        if not self.live:
            # The synthetic glyphs occupy six columns and three whole rows. Forward crosses
            # the masked divider band; the tall second turn covers the recovery survivor rows.
            eligible = {
                "full-up": (30, 10, 3),
                "forward": (30, 10, 0),
                "reverse": (10, 30, 3),
                "moving": (30, 10, 3),
                "recover-start": (10, 30, 0),
            }
            if self.variant == "scroll" and name in eligible:
                old_y, new_y, n = eligible[name]
                y = old_y + old_front["sampled_shift_px"]
                m["survivor"] = dict(
                    id="B",
                    prior_frame_id=old_front["frame_id"],
                    prior_shift_px=old_front["sampled_shift_px"],
                    old_anchor=old_y,
                    new_anchor=new_y,
                    canonical_cut=False,
                    prior_pose_rows=y,
                    prepared_pose_rows=y,
                    same_pose_rows=y,
                    compared_bytes=n * 3072 * 4,
                    ink=n * 6,
                    changed_pixels=0,
                    max_channel_delta=0,
                    bounds=None,
                    visible_handoff=(
                        "verified_source_neighbors" if n else "no_unoccluded_visible_ink"
                    ),
                    attribution=dict(
                        old_generation=old_front["source_generation"],
                        new_generation=self.gen,
                        old_frame_id=old_front["frame_id"],
                        new_frame_id=f["frame_id"],
                        equal_neighbor_channels=n * 3072 * 4,
                        unequal_neighbor_channels=0,
                        unexplained_channels=0,
                        source=None if name == "recover-start" else structural_sample(),
                    ),
                )
            with Image.new("RGBA", (3072, 64)) as im:
                draw = ImageDraw.Draw(im)
                for block in blocks:
                    y = round(block["logical_top"] + f["sampled_shift_px"])
                    draw.rectangle((15, y, 20, y + 2), fill=(255, 255, 255, 255))
                if self.case == "divider":
                    draw.rectangle((900, 30, 2099, 32), fill=(230, 230, 230, 255))
                with im.getchannel("A") as alpha:
                    ink = sum(alpha.histogram()[1:])
                im.save(self.path / (name + ".png"))
                im.resize((1536, 32), Image.Resampling.BOX).save(
                    self.path / (name + ".compact.png")
                )
            size = 3072 * 64 * 4
            m["validation"] = dict(
                output_bytes=size,
                visible_ink=ink,
                png=name + ".png",
                submitted_png=name + ".compact.png",
                source_oracle=deepcopy(f["source_oracle"]),
                canonical_compared_bytes=(
                    size
                    if not oversized and self.case != "divider" and f["phase_origin_ms"] is None
                    else None
                ),
                fixed_divider_bbox=[900, 30, 2100, 33],
                divider_core=dict(rect=[915, 30, 1200, 33], rgba=[230, 230, 230, 255]),
            )
        self.marks.append(m)
        self.report["counters"] = counts.copy()
        return m

    def inspect(self):
        return evidence.inspect(
            self.report, self.path, codec=None if self.live else trial.rest.decoder()
        )


def revision(path, *, live=False, latency=0, delay=None):
    r = Receipt(path, "revision", live=live, latency=latency)
    r.mark("first", 0, slots=[A, B], shift=0)
    r.mark("full-up", 1000, slots=[B, C], shift=20, start=True)
    x, y = cubic(0.25)
    r.mark("mid-scroll", 1000 + x, shift=20 * y)
    # A real presentation may submit additional poses between scheduled observations.
    x, y = cubic(0.4)
    r.mark("in-between", 1000 + x, shift=20 * y)
    r.steps.pop()
    r.marks.pop()
    if not live:
        (path / "in-between.png").unlink()
        (path / "in-between.compact.png").unlink()
    x, y = cubic(0.55)
    r.mark(
        "updated",
        1000 + x,
        slots=[turn("B", secondary="fill"), turn("C", "changed")],
        shift=20 * y,
        delay=delay,
    )
    r.mark(
        "rest",
        1220,
        anchor="full-up",
        shift=0 if delay is None else None,
        terminal=delay is None,
        extra_ms=3 if live else 0,
    )
    r.mark("idle", 2000)
    return r


def divider(path):
    r = Receipt(path, "divider")
    r.mark("pair", 0, slots=[A, B], shift=0)
    for name, at, slots, dist in [("forward", 300, [B, C], 20), ("reverse", 800, [D, B], -20)]:
        r.mark(name, at, slots=slots, shift=dist, start=True)
        x, y = cubic(0.5)
        r.mark(name + "-mid", at + x, shift=dist * y)
        r.mark(name + "-hold", at + 220, shift=0, terminal=True)
    r.mark("idle", 1600)
    return r


def exceptional(path, off=False):
    r = Receipt(path, "ink-exception", off=off)
    r.mark("pair", 0, slots=[D, B], shift=0)
    r.mark("moving", 500, slots=[B, C], shift=0 if off else 20, start=not off)
    x, y = cubic(0.25)
    r.mark("progress", 500 + x, shift=None if off else 20 * y)
    r.mark("exception", 600, slots=[B, ACCENT], shift=0)
    r.mark("exception-hold", 1000)
    r.mark("recover-start", 1300, slots=[D, B], shift=0 if off else -20, start=not off)
    x, y = cubic(0.5)
    r.mark("recover-mid", 1300 + x, shift=None if off else -20 * y)
    r.mark("recover-rest", 1520, shift=None if off else 0, terminal=not off)
    r.mark("idle", 2000)
    return r


@pytest.mark.parametrize("fixture", [revision, divider, exceptional])
def test_complete_cases_require_the_same_captures_at_admission(tmp_path, fixture):
    r = fixture(tmp_path)
    hashes = r.inspect()
    assert set(hashes) == {
        name + suffix
        for name in ["cue", *(m["name"] for m in r.marks)]
        for suffix in (".png", ".compact.png")
    }
    evidence.inspect(r.report, r.path, previous=hashes)
    next(r.path.glob("*.png")).unlink()
    with pytest.raises(ValueError):
        evidence.inspect(r.report, r.path, previous=hashes)


@pytest.mark.parametrize(
    "fault",
    [
        "no-ready",
        "missing-semantic-prep",
        "wrong-prior-frame",
        "wrong-source",
        "old-buffer",
        "old-sample",
        "no-composed-target",
        "wrong-front",
        "stale-frame",
        "stale-observation",
        "readiness-before-composition",
        "wrong-receipt",
        "coherent-wrong-target",
        "logical-only",
        "idle-work",
        "missing-counters",
        "missing-landmarks",
        "missing-trace",
        "cleanup-error",
        "missing-canonical-readback",
        "wrong-slot-target",
        "wrong-visible-cue",
        "missing-variant-pixels",
        "wrong-cue-hash",
        "missing-rendered-update",
        "unfilled-secondary",
    ],
)
def test_plausible_passing_report_cannot_substitute_for_actual_submitted_pixels(tmp_path, fault):
    r = revision(tmp_path)
    composition, ready, pub = r.trace[-3:]
    rest, idle = r.marks[-2:]
    if fault == "no-ready":
        r.trace.remove(ready)
    elif fault == "stale-observation":
        old = r.marks[2]
        next_pose = next(
            e
            for e in r.trace
            if e["event_kind"] == "pose_publication" and e["frame_id"] > old["published_frame_id"]
        )
        old["ms"] = next_pose["ms"] + 1
    elif fault == "readiness-before-composition":
        composition["ms"] = ready["ms"] + 1
    elif fault == "missing-semantic-prep":
        r.trace.remove(r.trace[0])
    elif fault == "wrong-prior-frame":
        next(
            e
            for e in r.trace
            if e["event_kind"] == "semantic_prepare" and e["prepared_generation"] == 3
        )["prior_frame_id"] = 1
    elif fault == "wrong-source":
        pub["source_generation"] -= 1
    elif fault == "old-buffer":
        ready["output_index"] ^= 1
    elif fault == "old-sample":
        pub["pose_sample_ms"] -= 1
    elif fault == "no-composed-target":
        del composition["sampled_shift_px"]
    elif fault == "wrong-front":
        rest["published_shift_px"] = 3
    elif fault == "stale-frame":
        rest["published_frame_id"] -= 1
    elif fault == "wrong-receipt":
        ready["sampled_shift_px"] = pub["sampled_shift_px"] = 3
    elif fault == "coherent-wrong-target":
        for e in (composition, ready, pub):
            e["sampled_shift_px"] = 0.25
        pub["phase_shift"] = 0.25
        for m in (rest, idle):
            m["published_shift_px"] = m["shift_px"] = 0.25
    elif fault == "logical-only":
        r.trace[-1]["event_kind"] = "settled_without_publication"
    elif fault == "idle-work":
        idle["counts"]["pose_draws"] += 1
        r.report["counters"] = idle["counts"].copy()
    elif fault == "missing-counters":
        del r.report["counters"]
    elif fault == "missing-landmarks":
        del r.report["milestones"]
    elif fault == "missing-trace":
        del r.report["publication_trace"]
    elif fault == "cleanup-error":
        r.report["cleanup_error"] = "still bound"
    elif fault == "missing-canonical-readback":
        rest["validation"]["canonical_compared_bytes"] = None
    elif fault == "wrong-slot-target":
        r.marks[3]["layout"]["blocks"][0]["logical_top"] += 4
    elif fault == "wrong-visible-cue":
        r.report["cue"]["layout"]["blocks"][0]["secondary_line"] = "OFF"
    elif fault in ("missing-variant-pixels", "wrong-cue-hash"):
        prior = r.inspect() if fault == "wrong-cue-hash" else None
        cue_path = r.path / "cue.png"
        with Image.open(cue_path) as original:
            changed = original.copy()
        with changed:
            changed.paste((0, 0, 0, 0), (5, 8, 12, 10))
            changed.save(cue_path)
        if prior is not None:
            with pytest.raises(ValueError):
                evidence.inspect(r.report, r.path, previous=prior)
            return
    elif fault == "missing-rendered-update":
        r.marks[3]["layout"]["blocks"][1]["primary_lines"] = ["stale"]
    else:
        r.marks[3]["slots"][0]["secondary"] = ""
    with pytest.raises(ValueError):
        r.inspect()


@pytest.mark.parametrize("latency", [5, 13.107, 17])
def test_live_observation_needs_anchor_deadline_and_returned_zero_texture(tmp_path, latency):
    r = revision(tmp_path, live=True, latency=latency)
    assert r.inspect() is None
    start, rest = r.marks[1], r.marks[-2]
    assert rest["due_ms"] == pytest.approx(start["ms"] + 220)
    settled_at = rest["ms"]
    rest["ms"] = rest["due_ms"]
    with pytest.raises(ValueError):
        r.inspect()
    rest["ms"] = settled_at
    rest["due_ms"] = rest["scheduled_ms"]
    with pytest.raises(ValueError, match="successful anchor"):
        r.inspect()


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "discard-published",
        "no-redraw-ready",
        "wrong-deadline",
        "discarded-wrong-frame",
        "stale-retimed-pose",
        "wrong-gen",
        "rest-before-unchanged-front-return",
        "late-pending-timer",
    ],
)
def test_late_revision_discards_overdue_frame_and_publishes_real_zero_before_idle(tmp_path, fault):
    r = revision(tmp_path, live=True, latency=17, delay=145)
    old, old_ready, discard, new, new_ready, pub = r.trace[-6:]
    assert (
        pub["ms"] >= old_ready["ms"] > pub["terminal_deadline_ms"] and pub["sampled_shift_px"] == 0
    )
    if fault is None:
        assert r.inspect() is None
        return
    if fault == "discard-published":
        pub["frame_id"] = old["frame_id"]
    elif fault == "no-redraw-ready":
        r.trace.remove(new_ready)
    elif fault == "wrong-deadline":
        pub["terminal_deadline_ms"] += 1
    elif fault == "discarded-wrong-frame":
        discard["frame_id"] = new["frame_id"]
    elif fault == "stale-retimed-pose":
        for e in (new, new_ready, pub):
            e["pose_sample_ms"] = old["pose_sample_ms"]
        for m in r.marks[-3:]:
            m["published_pose_sample_ms"] = old["pose_sample_ms"]
    elif fault == "wrong-gen":
        for e in (new, new_ready, pub):
            e["source_generation"] -= 1
    elif fault == "rest-before-unchanged-front-return":
        r.marks[-2]["ms"] = pub["ms"] - 1
    else:
        r.marks[-1]["next_due_ms"] = r.marks[-1]["ms"] + 10
    with pytest.raises(ValueError):
        r.inspect()


@pytest.mark.parametrize("fault", ["not-sampled", "restarted", "early-rest"])
def test_same_turn_revision_keeps_original_easing_clock(tmp_path, fault):
    r = revision(tmp_path)
    updated = r.marks[3]
    triple = [e for e in r.trace if e.get("frame_id") == updated["published_frame_id"]]
    pub = triple[-1]
    if fault == "not-sampled":
        for e in triple:
            e["sampled_shift_px"] = r.marks[2]["published_shift_px"]
        updated["shift_px"] = updated["published_shift_px"] = pub["phase_shift"] = triple[0][
            "sampled_shift_px"
        ]
    elif fault == "restarted":
        updated["phase_origin_ms"] = pub["phase_origin_ms"] = pub["ms"]
    else:
        pub["terminal_deadline_ms"] = r.marks[1]["ms"] + 220
    with pytest.raises(ValueError):
        r.inspect()


@pytest.mark.parametrize(
    "fault", ["missing-bbox", "core-in-margin", "invisible-on-moving-frame", "missing-direction"]
)
def test_divider_evidence_is_stationary_ink_in_the_actual_moving_frame(tmp_path, fault):
    r = divider(tmp_path)
    m = r.marks[2]
    v = m["validation"]
    if fault == "missing-bbox":
        del v["fixed_divider_bbox"]
    elif fault == "core-in-margin":
        v["divider_core"]["rect"] = [0, 0, 4, 1]
    elif fault == "invisible-on-moving-frame":
        path = tmp_path / v["png"]
        with Image.open(path) as image:
            pixels = image.copy()
        with pixels:
            with pixels.crop((900, 30, 2100, 33)) as rule:
                pixels.paste((0, 0, 0, 0), (900, 30, 2100, 33))
                pixels.paste(rule, (900, 34))
            pixels.save(path)
    else:
        r.marks[4]["name"] = r.steps[4]["name"] = "repeated-forward"
    with pytest.raises(ValueError):
        r.inspect()


@pytest.mark.parametrize("off", [False, True])
def test_measured_exception_preserves_caption_and_requires_immediate_recovery(tmp_path, off):
    r = exceptional(tmp_path, off)
    r.inspect()
    mark = r.marks[3]
    old = mark["slots"][1]["main"]
    mark["slots"][1]["main"] = old[:1]
    mark["layout"]["blocks"][1]["primary_lines"] = [old[:1]]
    with pytest.raises(ValueError):
        r.inspect()


def test_missing_ink_overflow_cannot_disable_an_ordinary_revision(tmp_path):
    r = exceptional(tmp_path)
    r.marks[3]["ink_policy"]["required_rows"] = 80
    with pytest.raises(ValueError, match="overflow"):
        r.inspect()


@pytest.mark.parametrize("fault", ["lost-lower", "centered", "stale-after-clear"])
def test_off_control_requires_the_actual_survivor_slot_and_resets_on_clear(tmp_path, fault):
    r = Receipt(tmp_path, "placement", live=True, off=True)
    peer = dict(C, peer=True)
    revised = dict(B, secondary="ready")
    for name, slots in (
        ("first-self", [A]),
        ("join", [A, B]),
        ("top-expired", [dict(B, lower_slot=True)]),
        ("lower-revised", [dict(revised, lower_slot=True)]),
        ("full-up", [revised, peer]),
        ("bottom-expired", [revised]),
        ("clear", []),
        ("first-peer", [peer]),
        ("upper-insertion", [A, peer]),
        ("peer-retained", [dict(peer, lower_slot=True)]),
        ("fill-above", [B, peer]),
        ("peer-push", [peer, D]),
        ("peer-retarget", [D, A]),
    ):
        r.mark(name, len(r.marks) * 500, slots=slots, shift=0)
    r.mark("idle", 7500)
    r.inspect()
    marks = {m["name"]: m for m in r.marks}
    if fault == "lost-lower":
        target = marks["top-expired"]
        target["slots"][0].pop("lower_slot")
        target["layout"]["blocks"][0]["logical_top"] = 10
    elif fault == "centered":
        marks["first-self"]["layout"]["blocks"][0]["logical_top"] = 20
    else:
        target = marks["first-peer"]
        target["slots"][0]["lower_slot"] = True
        target["layout"]["blocks"][0]["logical_top"] = 30
    with pytest.raises(ValueError, match="slot"):
        r.inspect()


@pytest.mark.parametrize("fault", ["wrong-frame", "missing-ink", "shortened-source"])
def test_expiry_during_a_push_needs_registered_survivor_ink_and_original_clock(tmp_path, fault):
    r = Receipt(tmp_path, "reuse")
    r.mark("pair", 0, slots=[A, B], shift=0)
    start = r.mark("full-up", 500, slots=[B, C], shift=20, start=True)
    x, y = cubic(0.5)
    expiry = r.mark("partner-expired", 500 + x, slots=[B], shift=20 * y)
    witness = expiry["survivor"] = dict(
        id="B",
        prior_frame_id=start["published_frame_id"],
        prior_shift_px=20,
        old_anchor=10,
        new_anchor=10,
        canonical_cut=False,
        prior_pose_rows=30,
        prepared_pose_rows=30,
        old_generation=start["published_generation"],
        new_generation=expiry["published_generation"],
        new_frame_id=expiry["published_frame_id"],
        published_shift_px=20 * y,
        continuing_source=dict(structural_sample(), full_turn_rows=3),
    )
    r.mark("rest", 720, shift=0, terminal=True, anchor="full-up")
    r.mark("idle", 1100)
    r.inspect()
    if fault == "wrong-frame":
        witness["new_frame_id"] -= 1
    elif fault == "missing-ink":
        witness["continuing_source"]["ink"] = 0
    else:
        witness["continuing_source"]["compared_bytes"] -= 3072 * 4
    with pytest.raises(ValueError):
        r.inspect()


def test_retarget_uses_last_successful_pixel_pose_not_a_new_elapsed_estimate(tmp_path):
    r = Receipt(tmp_path, "reuse", live=True, latency=5)
    r.mark("pair", 0, slots=[A, B], shift=0)
    r.mark("full-up", 500, slots=[B, C], shift=20, start=True)
    x, y = cubic(0.25)
    r.mark("mid-scroll", 500 + x, shift=20 * y)
    r.mark("retarget", 620, slots=[C, D], shift=20 + 20 * y, start=True)
    r.mark("second-rest", 840, shift=0, terminal=True)
    r.mark("idle", 1600)
    r.inspect()
    ret = r.marks[3]
    triple = [e for e in r.trace if e.get("frame_id") == ret["published_frame_id"]]
    wrong = 20 + 20 * cubic(0.55)[1]
    for e in triple:
        e["sampled_shift_px"] = wrong
    ret["published_shift_px"] = ret["shift_px"] = triple[-1]["phase_shift"] = wrong
    with pytest.raises(ValueError, match="stale pose"):
        r.inspect()


@pytest.mark.parametrize(
    "fault",
    [
        "unattributed-output",
        "missing-source",
        "flat-fill",
        "lost-component",
        "displaced",
        "no-visible-claim",
        "shortened-region",
        "wrong-frame",
        "missing-comparison",
    ],
)
def test_matched_rest_cannot_waive_a_different_or_missing_survivor_comparison(tmp_path, fault):
    r = revision(tmp_path)
    h = r.marks[1]["survivor"]
    attribution = h["attribution"]
    if fault == "unattributed-output":
        h.update(changed_pixels=1, max_channel_delta=1, bounds=[15, 20, 16, 21])
        attribution["unexplained_channels"] = 1
    elif fault == "missing-source":
        attribution["source"] = None
    elif fault in ("flat-fill", "lost-component", "displaced"):
        key = {
            "flat-fill": "flat_channel_changes",
            "lost-component": "unmatched_components",
            "displaced": "displaced_components",
        }[fault]
        attribution["source"][key] = 1
    elif fault == "no-visible-claim":
        h.update(ink=0, visible_handoff="no_unoccluded_visible_ink")
    elif fault == "shortened-region":
        h["compared_bytes"] -= 4 * 3072
    elif fault == "wrong-frame":
        h["prior_frame_id"] = r.marks[1]["published_frame_id"]
    else:
        del r.marks[1]["survivor"]
    with pytest.raises(ValueError):
        r.inspect()


def test_edge_change_at_new_semantic_source_is_not_a_color_threshold(tmp_path):
    r = revision(tmp_path)
    h = r.marks[1]["survivor"]
    h.update(changed_pixels=1, max_channel_delta=16, bounds=[15, 20, 16, 21])
    a = h["attribution"]
    a["equal_neighbor_channels"] -= 1
    a["unequal_neighbor_channels"] = 1
    a["source"].update(changed_pixels=1, max_channel_delta=16, gained_nonzero=1)
    assert r.inspect()
    a["unequal_neighbor_channels"] = 0
    a["equal_neighbor_channels"] += 1
    with pytest.raises(ValueError, match="attribution"):
        r.inspect()


@pytest.mark.parametrize(
    "fault",
    [
        "wrong-row",
        "stale-source",
        "blank-oracle",
        "unexplained",
        "wrong-front-capture",
        "no-oracle",
    ],
)
def test_pose_clock_and_matching_tags_do_not_replace_actual_pixel_comparison(tmp_path, fault):
    r = revision(tmp_path)
    event = r.trace[-1]
    proof = event["source_oracle"]
    if fault == "wrong-row":
        proof["expected_shift_px"] = 1
    elif fault == "stale-source":
        proof["source_generation"] -= 1
    elif fault == "blank-oracle":
        proof["compared_bytes"] = 0
    elif fault == "unexplained":
        proof["unexplained_channels"] = 1
    elif fault == "wrong-front-capture":
        r.marks[-1]["validation"]["source_oracle"]["frame_id"] -= 1
    else:
        del event["source_oracle"]
    if fault not in ("wrong-front-capture", "no-oracle"):
        for mark in r.marks[-2:]:
            mark["validation"]["source_oracle"] = deepcopy(proof)
    with pytest.raises(ValueError):
        r.inspect()


@pytest.mark.parametrize("fault", ["blank-corner", "missing-sample", "inexact-sample"])
def test_compact_output_covers_entire_moving_frame_and_between_landmarks(tmp_path, fault):
    r = revision(tmp_path)
    if fault == "blank-corner":
        path = tmp_path / "mid-scroll.compact.png"
        with Image.open(path) as image:
            image.putpixel((1535, 31), (0, 0, 0, 1))
            image.save(path)
    else:
        hidden = [e for e in r.trace if e["event_kind"] == "pose_publication"][1]
        if fault == "missing-sample":
            hidden["source_oracle"]["compact_compared_bytes"] -= 4
        else:
            hidden["source_oracle"]["compact_mismatched_channels"] = 1
    with pytest.raises(ValueError, match="compact"):
        r.inspect()


def image_ledger(width, height, column):
    rows = [
        dict(name=name, id=id, width=w, height=h, bytes=4 * w * h)
        for name, id, w, h in (
            ("primary", "p", width, height),
            ("alternate", "q", width, height),
            ("column", "c", width, column),
            ("submitted_front", "a", width // 2, height // 2),
            ("offline_readback", "s", width, column),
            ("compact_primary", "a", width // 2, height // 2),
            ("compact_alternate", "b", width // 2, height // 2),
        )
    ]
    total = 4 * width * (2 * height + 2 * column) + 2 * width * height
    cue = [
        dict(
            i,
            id={"primary": "q", "compact_primary": "b", "submitted_front": "b"}.get(
                i["name"], i["id"]
            ),
        )
        for i in rows
        if i["name"] not in ("alternate", "compact_alternate")
    ]
    return dict(
        offline_readback_bytes=4 * width * column,
        steady_image_bytes=total,
        peak_owned_image_bytes=total,
        snapshots=[
            dict(stage="cue_front", images=cue, unique_image_bytes=total - 5 * width * height),
            dict(stage="first_case_submit", images=deepcopy(rows), unique_image_bytes=total),
            dict(stage="after_submit", images=rows, unique_image_bytes=total),
        ],
    )


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "alias-double-count",
        "oversized-output",
        "unowned-front",
        "hidden-staging",
        "separate-cue",
        "unreplaced-cue",
        "lost-cue-at-handoff",
        "foreign-cue-output",
        "separate-column",
    ],
)
def test_resource_summary_counts_unique_output_images_not_live_vram(fault):
    ledger = image_ledger(10, 10, 11)
    rows = ledger["snapshots"][-1]["images"]
    report = dict(
        case="static",
        mode="offline",
        geometry=dict(viewport=[10, 10], submitted_texture=[5, 5], ink_capacity_rows=11),
        allocations=ledger,
        cue={"pool": {"texture_id": "b"}},
    )
    if fault is None:
        assert trial.resource_summary(report)["steady_producer_image_bytes"] == 1440
        return
    if fault == "alias-double-count":
        ledger["snapshots"][-1]["unique_image_bytes"] += 400
    elif fault == "oversized-output":
        rows[0]["height"] += 1
    elif fault == "unowned-front":
        rows[3]["id"] = "unknown"
    elif fault == "separate-cue":
        report["cue"]["pool"]["texture_id"] = "separate"
    elif fault == "unreplaced-cue":
        ledger["snapshots"][1]["images"][3]["id"] = "b"
    elif fault == "lost-cue-at-handoff":
        del ledger["snapshots"][1]["images"][1]
    elif fault == "foreign-cue-output":
        ledger["snapshots"][0]["images"].append(dict(rows[1], id="separate"))
    elif fault == "separate-column":
        ledger["snapshots"][0]["images"][1]["id"] = "separate"
    else:
        rows[4]["id"] = "a"
    with pytest.raises(ValueError, match="producer allocation evidence"):
        trial.resource_summary(report)


@pytest.mark.parametrize("fault", ["old-generation", "not-canonical", "missing-milestones"])
def test_prepared_report_and_matching_hash_cannot_credit_the_wrong_final_texture(tmp_path, fault):
    case = {"case": "revision", "variant": "scroll", "number": 1}
    attempt = {
        **case,
        "attempt": 1,
        "status": "completed",
        "process_reaped": True,
        "native_cleanup_confirmed": True,
        "wearer": trial.UNOBSERVED,
        "exit_code": 0,
    }
    run = trial.attempt_dir(tmp_path, attempt)
    run.mkdir()
    r = revision(run / "native")
    r.report["geometry"]["ink_capacity_rows"] = 100
    r.report["allocations"] = image_ledger(3072, 64, 100)
    attempt["case_captures_sha256"] = r.inspect()
    attempt["producer_allocations"] = trial.resource_summary(r.report)
    event = {"case": "revision", "variant": "scroll", "mode": "offline"}
    with (run / "events.jsonl").open("w", encoding="utf-8") as f:
        for detail in (
            {"event": "case_started"},
            {"event": "milestone", "name": "cue_complete"},
            {
                "event": "case_complete",
                "status": "passed",
                "physical_observed": False,
                "cleanup_complete": True,
            },
        ):
            print(json.dumps({**event, **detail}), file=f)

    def admit():
        p = r.path / "report.json"
        trial.save(p, r.report)
        attempt["native_report_sha256"] = trial.sha256(p)
        trial.checked_artifact(tmp_path, attempt, case, 1)

    admit()
    terminal = r.trace[-1]
    if fault == "missing-milestones":
        del r.report["milestones"]
    elif fault == "old-generation":
        for e in r.trace[-3:]:
            e["source_generation"] -= 1
        terminal["publication_succeeded"] -= 1
        for m in r.marks[-2:]:
            m["published_generation"] -= 1
    else:
        for e in r.trace[-3:]:
            e["sampled_shift_px"] = 100
        terminal["phase_shift"] = 100
        for m in r.marks[-2:]:
            m["published_shift_px"] = m["shift_px"] = 100
    with pytest.raises(ValueError):
        admit()


def reading_scene():
    def role(text, parts, language):
        i = 0
        units = []
        for base, guide in parts:
            unit = dict(start=i, end=i + len(base), text=base)
            if guide:
                unit.update(
                    reading=guide,
                    language=language,
                    scheme={"ko": "rr", "ja": "furigana", "zh": "pinyin"}[language],
                )
            units.append(unit)
            i += len(base)
        return text, units

    ko = role("같이\n학교", [("같이", "gachi"), ("\n", None), ("학교", "hakgyo")], "ko")
    ja = role("学校", [("学校", "がっこう")], "ja")
    zh = role("北京", [("北京", "běi jīng")], "zh")

    def slot(key, main, sub, peer=False):
        s = dict(id=key, peer=peer)
        for r, k, v in (("primary", "main", main), ("secondary", "secondary", sub)):
            if isinstance(v, tuple):
                s[k], s[r + "_readings"] = v
                s[r + "_reading_eligible"] = True
            else:
                s[k] = v
        return s

    ko_ready = slot("k", ko, "first")
    pending = dict(ko_ready, primary_readings=None)
    revised = dict(ko_ready, secondary="new")
    school = slot("s", "gate", ja, True)
    promoted = slot("s", ja, "gate", True)
    family = slot("z", "family", zh)
    ref = slot("both", ko, zh)
    pressure = slot("pressure", ja, zh, True)
    cue = slot("R:cue", zh, "limit")

    def card(name):
        a, b = evidence.READING_CUES[name]
        return [slot(a[0], a[2], b[2])]

    playlist = [
        ("cue-direction", 0, card("cue-direction")),
        ("reference-pair", 3000, [ref, family]),
        ("cue-late", 5800, card("cue-late")),
        ("pending-pair", 8800, [family, pending]),
        ("full-up", 10500, [pending, school]),
        ("guide-ready", 10570, [ko_ready, school]),
        ("text-revision", 10630, [revised, school]),
        ("guide-rest", 10720, [revised, school]),
        ("promoted", 13600, [promoted, family]),
        ("partner-expired", 13696, [promoted]),
        ("promotion-rest", 13820, [promoted]),
        ("cue-priority", 16800, card("cue-priority")),
        ("overflow", 19800, [pressure, cue]),
        ("overflow-hold", 22700, [pressure, cue]),
        (
            "cue-removal",
            23300,
            [pressure, dict(cue, secondary=evidence.READING_CUES["cue-removal"][0][2])],
        ),
        ("clear", 26300, []),
        ("idle", 27800, []),
    ]
    marks = {}
    for name, ms, slots in playlist:
        blocks = []
        for i, s in enumerate(slots):
            top = 0 if i == 0 else 45

            def row(text, y, role):
                return {
                    "text": text,
                    "role": role,
                    "ink_bounds": [0, (top + y) / 0.75, 4, (top + y + 1) / 0.75],
                }

            primary = [row(x, j * 4, "primary") for j, x in enumerate(s["main"].splitlines())]
            guides = [
                row(u["reading"], 10 + j, r)
                for r in ("primary", "secondary")
                for j, u in enumerate(s.get(r + "_readings") or [])
                if u.get("reading") and not (s["id"] == "pressure" and r == "primary")
            ]
            blocks.append(
                dict(
                    primary_lines=s["main"].splitlines(),
                    secondary_line=s["secondary"],
                    truncated_primary=False,
                    truncated_secondary=False,
                    logical_top=top / 0.75,
                    logical_bottom=(top + 35) / 0.75,
                    rows=dict(
                        primary=primary,
                        secondary=row(s["secondary"], 8, "secondary"),
                        guides=guides,
                    ),
                )
            )
        marks[name] = dict(scheduled_ms=ms, slots=slots, layout={"blocks": blocks})
    return (
        dict(
            variant="off",
            mode="offline",
            geometry={
                "viewport": [3072, 80],
                "raster_scale": 0.75,
                "top_px": 10,
                "pitch_px": 36,
                "ordinary_block_height_px": 24,
            },
        ),
        marks,
    )


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "lost-guide",
        "swapped-role",
        "competition",
        "outside-panel",
        "short-dwell",
        "late-slot-change",
    ],
)
def test_reading_sequence_checks_rendered_guide_priority_geometry_and_dwell(fault):
    report, marks = reading_scene()
    if fault == "lost-guide":
        marks["guide-ready"]["layout"]["blocks"][0]["rows"]["guides"].pop()
    if fault == "swapped-role":
        marks["promoted"]["layout"]["blocks"][0]["rows"]["guides"][0]["role"] = "secondary"
    if fault == "competition":
        marks["overflow"]["layout"]["blocks"][0]["rows"]["guides"].append(
            dict(role="primary", text="がっこう", ink_bounds=[0, 0, 1, 1])
        )
    if fault == "outside-panel":
        marks["reference-pair"]["layout"]["blocks"][0]["rows"]["guides"][0]["ink_bounds"][3] = (
            79 / 0.75
        )
    if fault == "short-dwell":
        marks["clear"]["scheduled_ms"] = marks["overflow"]["scheduled_ms"] + 60
    if fault == "late-slot-change":
        marks["guide-ready"]["layout"]["blocks"][0]["logical_top"] += 1
    if fault is None:
        evidence.reading_sequence(report, marks)
    else:
        with pytest.raises(ValueError):
            evidence.reading_sequence(report, marks)


def test_missing_instruction_paint_cannot_use_intact_heading_or_metadata():
    expected = evidence.READING_CUES["cue-direction"]
    block_id = expected[0][0]
    mark = dict(
        layout={
            "blocks": [
                dict(
                    id=block_id,
                    rows={},
                    primary_lines=[expected[0][2]],
                    secondary_line=expected[1][2],
                )
            ]
        },
        labels=[],
    )
    report = dict(mode="offline", geometry=dict(raster_scale=1, viewport=[64, 24]))
    with Image.new("L", (64, 24)) as alpha:
        for i, (_, role, text) in enumerate(expected):
            box = [1, 2 + 10 * i, 33, 4 + 10 * i]
            row = dict(text=text, role=role, ink_bounds=box)
            mark["layout"]["blocks"][0]["rows"][role] = [row] if role == "primary" else row
            mark["labels"].append(dict(block_id=block_id, role=role, text=text, bbox=box, ink=64))
            alpha.paste(255, box)
        evidence.label_proof(mark, expected, report, alpha=alpha)
        alpha.paste(0, mark["labels"][1]["bbox"])
        with pytest.raises(ValueError, match="role-specific label"):
            evidence.label_proof(mark, expected, report, alpha=alpha)
