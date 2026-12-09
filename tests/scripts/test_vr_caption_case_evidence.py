import json
from copy import deepcopy

import pytest
from PIL import Image

from scripts import vr_caption_trial as trial


@pytest.fixture
def case_artifact(tmp_path):
    """A small producer crop and actual on-disk event/report bundle at the admission boundary."""

    def build(case, variant="scroll"):
        scroll = variant == "scroll"
        attempt = {
            "number": 1,
            "attempt": 1,
            "case": case,
            "variant": variant,
            "status": "completed",
            "wearer": trial.UNOBSERVED,
            "process_reaped": True,
            "native_cleanup_confirmed": True,
            "exit_code": 0,
        }
        identity = {"case": case, "variant": variant, "mode": "offline"}
        terminal = {"status": "passed", "cleanup_complete": True, "physical_observed": False}
        run = trial.attempt_dir(tmp_path, attempt)
        path = run / "native"
        path.mkdir(parents=True)
        d = {"id": "D:1", "main": "arrival", "secondary": ""}
        b = {"id": "B:1", "main": "first", "secondary": ""}
        c = {"id": "C:1", "main": "second", "secondary": ""}
        if case == "revision":
            specs = [
                ("half-up", 0, [b, c], 10, 0),
                ("mid-scroll", 60, None, 6, 4),
                ("updated", 90, [dict(b, secondary="fill"), dict(c, main="revised")], 4, 6),
                ("rest", 220, None, 0, 10),
                ("idle", 600, None, 0, 10),
            ]
        elif case == "ink-exception":
            specs = [
                ("pair", 0, [d, b], 0, 0),
                ("moving", 500, [b, c], 20, 0),
                ("exception", 600, [b, dict(c, main="A" + "\u0301" * 128)], 0, 0),
                ("exception-hold", 1000, None, 0, 0),
                ("recover-start", 1300, [d, b], -20, 0),
                ("recover-mid", 1410, None, -3, 63),
                ("recover-rest", 1520, None, 0, 60),
                ("idle", 2000, None, 0, 60),
            ]
        else:
            specs = [
                ("pair", 0, [b, c], 0, 0),
                ("push", 400, [c, d], 20, 0),
                ("mid-push", 480, None, 5, 15),
                ("rest", 620, None, 0, 20),
                ("seam-forward", 900, [d, b], 20, 160),
                ("forward-rest", 1120, None, 0, 16),
                ("seam-reverse", 1300, [b, d], -20, 16),
                ("reverse-rest", 1520, None, 0, 160),
                ("idle", 2400, None, 0, 160),
            ]
        box = [1000, 39, 2072, 42]
        if case == "divider":
            with Image.new("RGBA", (3072, 80)) as fixed:
                fixed.paste((80, 90, 100, 255), tuple(box))
                fixed.save(path / "fixed-divider.png")
        steps, marks, trace = [], [], []
        n = bounds = 0
        for name, ms, update, shift, row in specs:
            if not scroll:
                shift = row = 0
            if scroll and name in ("updated", "exception"):
                trace.append(
                    dict(
                        event_kind="bounds_tick",
                        published_generation=n,
                        requested_row=163.75 if name == "exception" else row,
                        phase_shift=5 if name == "exception" else shift,
                        ms=ms - 2,
                    )
                )
                bounds += 1
            if update:
                n += 1
                prior = trace[-1]["requested_row"] if trace else 0
                request = scroll and (n == 1 or row != prior)
                bounds += request
                slots = update
                trace.extend(
                    [
                        dict(
                            event_kind="preparation",
                            prepared_generation=n,
                            prior_requested_row=prior,
                            requested_row=row,
                            phase_shift=shift,
                            ms=ms,
                        ),
                        dict(
                            event_kind="publication",
                            publication_succeeded=n,
                            initial_bounds=scroll and n == 1,
                            bounds_requested=request,
                            requested_row=row,
                            ms=ms,
                        ),
                    ]
                )
            elif scroll and name not in ("exception-hold", "idle"):
                bounds += 1
                trace.append(
                    dict(
                        event_kind="bounds_tick",
                        published_generation=n,
                        requested_row=row,
                        phase_shift=shift,
                        ms=ms,
                    )
                )
            steps.append(dict(name=name, input=update, ms=ms))
            with Image.new("RGBA", (3072, 80)) as crop:
                crop.putpixel((16, 25 + shift), (70, 40, 255, 200))
                crop.save(path / (name + ".png"))
            marks.append(
                {
                    "name": name,
                    "ms": ms,
                    "shift_px": shift,
                    "phase_origin_ms": 0 if shift else None,
                    "counts": {
                        "semantic_renders": n,
                        "readiness_checks": n,
                        "controlled_publications": n,
                        "openvr_submits": 0,
                        "openvr_bounds_calls": 0,
                        "bounds_requests": bounds,
                        "readbacks": len(marks) + 1,
                    },
                    "published_generation": n,
                    "slots": slots,
                    "layout": {
                        "blocks": [
                            dict(
                                id=s["id"],
                                primary_lines=[s["main"]],
                                secondary_line=s["secondary"] or None,
                            )
                            for s in slots
                        ]
                    },
                    "validation": {
                        "exact_crop_bytes": 3072 * 80 * 4,
                        "visible_ink": 1,
                        "png": name + ".png",
                        "fixed_divider_bbox": box if case == "divider" else None,
                    },
                }
            )
            if case == "ink-exception":
                oversized = name in ("exception", "exception-hold")
                marks[-1]["ink_policy"] = {
                    "required_rows": 95 if oversized else 55,
                    "capacity_rows": 80,
                    "canonical_exception": oversized,
                    "direct_turns": int(oversized),
                }
                if name == "exception":
                    marks[-1]["survivor"] = {"canonical_cut": True}
                    if scroll:
                        cut = {
                            "before_row": prior,
                            "aligned_row": row,
                            "delta_rows": 0.25,
                            "before_png": f"alignment-{n}-before.png",
                            "aligned_png": f"alignment-{n}-nearest.png",
                            "changed_pixels": 1,
                        }
                        with Image.new("RGBA", (3072, 80)) as old:
                            old.putpixel((18, 29), (134, 2, 209, 255))
                            old.save(path / cut["before_png"])
                            old.putpixel((18, 29), (135, 2, 209, 255))
                            old.save(path / cut["aligned_png"])
                        trace[-1]["old_crop_alignment"] = marks[-1]["survivor"][
                            "old_crop_alignment"
                        ] = cut
                if name == "recover-start" and scroll:
                    marks[-1]["survivor"] = {
                        "id": b["id"],
                        "compared_bytes": 3072 * 4,
                        "ink": 1,
                        "same_pose_rows": 5,
                    }
                if shift:
                    marks[-1]["phase_origin_ms"] = 1300 if name.startswith("recover-") else 500
            if name in ("seam-forward", "seam-reverse"):
                forward = name == "seam-forward"
                trace.append(
                    dict(
                        event_kind="seam_wrap",
                        published_generation=n,
                        requested_row=2 if forward else 162,
                        before_row=row,
                        period_rows=164,
                        before_shift_px=shift,
                        phase_shift=14 if forward else -2,
                        ms=ms + 20,
                        direction="increasing" if forward else "decreasing",
                        survivor_id="D:1",
                        survivor_anchor_px=10 if forward else 30,
                        before_survivor_ink=1,
                        after_survivor_ink=1,
                    )
                )
                bounds += 1
        report = {
            **identity,
            **trial.MOTION,
            **terminal,
            "error": None,
            "cleanup_error": None,
            "geometry": {
                "period_rows": 164,
                "pitch_px": 20,
                "viewport": [3072, 80],
                "submitted_texture": [3072, 244 if scroll else 80],
            },
            "input_steps": steps,
            "milestones": marks,
            "counters": deepcopy(marks[-1]["counts"]),
            "publication_trace": trace,
        }
        with (run / "events.jsonl").open("w", encoding="utf-8") as stream:
            for event in (
                {"event": "case_started"},
                {"event": "milestone", "name": "cue_complete"},
                {"event": "case_complete", **terminal},
            ):
                stream.write(json.dumps({**identity, **event}) + "\n")
        trial.save(path / "report.json", report)
        attempt["native_report_sha256"] = trial.sha256(path / "report.json")
        attempt["case_captures_sha256"] = trial.case_evidence.inspect(
            report, path, codec=trial.rest.decoder()
        )
        trial.checked_artifact(tmp_path, attempt, attempt, 1)
        return report, path, attempt

    return build


@pytest.mark.parametrize("case", ["revision", "divider"])
@pytest.mark.parametrize(
    "missing", ["milestones", "publication_trace", "counters", "cleanup", "viewport-capture"]
)
def test_completed_unpaired_case_needs_its_own_evidence(case_artifact, case, missing):
    report, path, attempt = case_artifact(case)
    if missing == "viewport-capture":
        (path / ("updated.png" if case == "revision" else "mid-push.png")).unlink()
    elif missing == "cleanup":
        report["cleanup_error"] = "owned resources not released"
    else:
        del report[missing]
    trial.save(path / "report.json", report)
    with pytest.raises(ValueError, match=case):
        trial.checked_artifact(path.parent.parent, attempt, attempt, 1)


@pytest.mark.parametrize(
    "fault",
    ["phase-restarted", "missing-fill", "stale-primary", "publication-jump", "extra-semantic-work"],
)
def test_revision_must_publish_latest_text_without_restarting_or_redrawing_ticks(
    case_artifact, fault
):
    report, path, attempt = case_artifact("revision")
    updated = next(m for m in report["milestones"] if m["name"] == "updated")
    if fault == "phase-restarted":
        updated["phase_origin_ms"] = updated["ms"]
    elif fault == "missing-fill":
        updated["layout"]["blocks"][0]["secondary_line"] = None
    elif fault == "stale-primary":
        updated["layout"]["blocks"][1]["primary_lines"] = ["second"]
    elif fault == "publication-jump":
        pub = next(
            e
            for e in report["publication_trace"]
            if e.get("publication_succeeded") == updated["published_generation"]
        )
        pub["requested_row"] += 10
        pub["bounds_requested"] = True
        for m in report["milestones"]:
            m["counts"]["bounds_requests"] += m["ms"] >= updated["ms"]
        report["counters"]["bounds_requests"] += 1
    else:
        report["milestones"][-1]["counts"]["semantic_renders"] += 1
        report["counters"]["semantic_renders"] += 1
    trial.save(path / "report.json", report)
    with pytest.raises(
        ValueError, match="preceding requested pose" if fault == "publication-jump" else "revision"
    ):
        trial.checked_artifact(path.parent.parent, attempt, attempt, 1)


@pytest.mark.parametrize("publication", [0, 1], ids=["omitted-first-bounds", "redundant-bounds"])
def test_semantic_publication_must_account_for_only_initial_or_changed_bounds(
    case_artifact, publication
):
    report, path, attempt = case_artifact("revision")
    events = [e for e in report["publication_trace"] if e["event_kind"] == "publication"]
    events[publication]["bounds_requested"] = publication != 0
    trial.save(path / "report.json", report)
    with pytest.raises(ValueError, match="initial or changed bounds"):
        trial.checked_artifact(path.parent.parent, attempt, attempt, 1)


@pytest.mark.parametrize(
    "fault",
    [
        "no-rule-png",
        "rule-capture-moved",
        "moving-rule",
        "missing-reverse",
        "empty-alias",
        "ink-before",
        "ink-after",
        "wrong-period",
        "false-before-row",
        "same-side",
    ],
)
def test_divider_needs_stationary_rule_and_two_visible_wraps(case_artifact, fault):
    report, path, attempt = case_artifact("divider")
    trace = report["publication_trace"]
    wrap = next(e for e in trace if e.get("direction") == "decreasing")
    if fault == "no-rule-png":
        (path / "fixed-divider.png").unlink()
    elif fault == "rule-capture-moved":
        with Image.open(path / "fixed-divider.png") as image:
            image.save(path / "saved.png")
        with Image.open(path / "saved.png") as image:
            image.paste((0, 0, 0, 0), (1000, 39, 2072, 40))
            image.save(path / "fixed-divider.png")
        with pytest.raises(ValueError, match="position"):
            trial.case_evidence.inspect(report, path, codec=trial.rest.decoder())
    elif fault == "moving-rule":
        report["milestones"][2]["validation"]["fixed_divider_bbox"] = [1000, 38, 2072, 41]
    elif fault == "missing-reverse":
        trace.remove(wrap)
    elif fault == "empty-alias":
        wrap["event_kind"] = "empty_viewport_alias"
    elif fault.startswith("ink-"):
        wrap[f"{fault[4:]}_survivor_ink"] = 0
    elif fault == "wrong-period":
        wrap["period_rows"] = 140
    elif fault == "false-before-row":
        wrap["before_row"] += 3
    else:
        wrap["requested_row"] = wrap["before_row"] + 2
    trial.save(path / "report.json", report)
    with pytest.raises(ValueError, match="divider"):
        trial.checked_artifact(path.parent.parent, attempt, attempt, 1)


@pytest.mark.parametrize(
    "fault",
    [
        "policy",
        "would-fit",
        "lost-accents",
        "animated-exception",
        "missed-recovery",
        "no-recovery-ink",
        "restarted-deadline",
        "no-fallback-capture",
        "over-half-row",
        "wrong-old-pixel-count",
        "no-alignment-capture",
        "ordinary-alignment",
    ],
)
def test_exception_needs_real_overflow_preserved_text_and_first_fitting_recovery(
    case_artifact, fault
):
    report, path, attempt = case_artifact("ink-exception")
    marks = {m["name"]: m for m in report["milestones"]}
    exceptional = marks["exception"]
    if fault == "policy":
        del exceptional["ink_policy"]
    elif fault == "would-fit":
        exceptional["ink_policy"]["required_rows"] = exceptional["ink_policy"]["capacity_rows"]
    elif fault == "lost-accents":
        exceptional["layout"]["blocks"][1]["primary_lines"] = ["A"]
    elif fault == "animated-exception":
        exceptional.update(shift_px=5, phase_origin_ms=exceptional["ms"])
    elif fault == "missed-recovery":
        marks["recover-start"]["shift_px"] = 0
    elif fault == "no-recovery-ink":
        marks["recover-start"]["survivor"]["ink"] = 0
    elif fault == "restarted-deadline":
        marks["recover-mid"]["phase_origin_ms"] = marks["recover-mid"]["ms"]
    elif fault == "over-half-row":
        cut = exceptional["survivor"]["old_crop_alignment"]
        cut.update(before_row=163.4, delta_rows=0.6)
        prep = next(
            e
            for e in report["publication_trace"]
            if e.get("prepared_generation") == exceptional["published_generation"]
        )
        prep["prior_requested_row"] = cut["before_row"]
        next(
            e
            for e in report["publication_trace"]
            if e.get("published_generation") and e["ms"] == exceptional["ms"] - 2
        )["requested_row"] = cut["before_row"]
        with pytest.raises(ValueError, match="nearest logical row"):
            trial.case_evidence.inspect(report, path, codec=trial.rest.decoder())
    elif fault == "wrong-old-pixel-count":
        exceptional["survivor"]["old_crop_alignment"]["changed_pixels"] = 2
        with pytest.raises(ValueError, match="decoded changed pixel count"):
            trial.case_evidence.inspect(report, path, codec=trial.rest.decoder())
    elif fault == "no-alignment-capture":
        (path / exceptional["survivor"]["old_crop_alignment"]["before_png"]).unlink()
    elif fault == "ordinary-alignment":
        generation = marks["recover-start"]["published_generation"]
        pub = next(
            e for e in report["publication_trace"] if e.get("publication_succeeded") == generation
        )
        pub["old_crop_alignment"] = exceptional["survivor"]["old_crop_alignment"]
        with pytest.raises(ValueError, match="only on the exceptional"):
            trial.case_evidence.inspect(report, path, codec=trial.rest.decoder())
    else:
        (path / "exception.png").unlink()
    trial.save(path / "report.json", report)
    with pytest.raises(ValueError, match="ink-exception"):
        trial.checked_artifact(path.parent.parent, attempt, attempt, 1)


def test_exception_reference_compares_only_canonical_poses_but_never_omits_the_static_fallback(
    case_artifact, tmp_path, monkeypatch
):
    artifacts = {}
    for variant in ("off", "scroll"):
        report, path, _ = case_artifact("ink-exception", variant)
        artifacts[("ink-exception", variant)] = [(path, report)]
    expected = {"pair", "exception", "exception-hold", "recover-rest", "idle"}
    monkeypatch.setattr(trial.rest, "EXPECTED", {"ink-exception": expected})
    codec = trial.rest.decoder()
    good = trial.rest.compare(tmp_path, artifacts, codec=codec)
    assert good["status"] == "passed" and {f["milestone"] for f in good["frames"]} == expected
    # Moving frames were purposefully different; now remove a visible pixel from the held fallback.
    capture = path / "exception-hold.png"
    with Image.open(capture) as src:
        altered = src.copy()
    with altered:
        altered.putpixel((16, 25), (0, 0, 0, 0))
        altered.save(capture)
    bad = trial.rest.compare(tmp_path, artifacts, codec=codec)
    assert bad["status"] == "failed" and "ink-exception/exception-hold" in bad["failure"]


def delayed_live_trace(case, latency, *, revision_latency=5, wake_lag=3):
    """Controlled publisher, frame wakeup and API-return clocks; no OpenVR or wall sleeps."""
    intervals = {
        "revision": [("half-up", "rest")],
        "divider": [
            ("push", "rest"),
            ("seam-forward", "forward-hold"),
            ("seam-reverse", "reverse-hold"),
        ],
        "ink-exception": [("recover-start", "recover-rest")],
    }[case]
    steps, trace, marks = [], [], {}
    generation = 0
    nominal = 100
    input_time = nominal
    previous = None

    def mark(name, at, anchor, due, observed, origin, shift, semantic=False):
        steps.append(
            {"name": name, "ms": at, "after_publication": anchor, "input": [] if semantic else None}
        )
        marks[name] = {
            "scheduled_ms": at,
            "ms": observed,
            "due_ms": due,
            "anchor_generation": marks[anchor]["published_generation"] if anchor else 0,
            "published_generation": generation,
            "phase_origin_ms": origin,
            "next_due_ms": observed + 10 if origin is not None else None,
            "shift_px": shift,
        }

    for start, rest in intervals:
        generation += 1
        published = input_time + latency
        deadline = published + 220
        trace.append(
            {
                "event_kind": "publication",
                "publication_succeeded": generation,
                "ms": published,
                "input_ms": input_time,
                "phase_origin_ms": published,
                "phase_shift": 100,
            }
        )
        mark(start, nominal, previous, input_time, published, published, 100, True)
        if case == "revision":
            generation += 1
            update_in = published + 90
            update_out = update_in + revision_latency
            expired = update_out >= deadline
            trace.append(
                {
                    "event_kind": "publication",
                    "publication_succeeded": generation,
                    "ms": update_out,
                    "input_ms": update_in,
                    "phase_origin_ms": None if expired else published,
                    "phase_shift": 0 if expired else 17,
                    "terminal_deadline_ms": deadline if expired else None,
                    "bounds_requested": True,
                    "requested_at_ms": update_out + 1,
                }
            )
            mark(
                "updated",
                nominal + 90,
                start,
                update_in,
                update_out + 1,
                None if expired else published,
                0 if expired else 17,
                True,
            )
        if case == "revision" and expired:
            return_time = update_out + 1
        else:
            # A wakeup is not necessarily at the target instant; a request is not complete at wakeup.
            returned = deadline + wake_lag + 1
            trace.append(
                {
                    "event_kind": "bounds_tick",
                    "published_generation": generation,
                    "ms": deadline + wake_lag,
                    "phase_shift": 0,
                    "terminal_deadline_ms": deadline,
                    "requested_at_ms": returned,
                }
            )
            return_time = returned
        mark(rest, nominal + 220, start, deadline, return_time, None, 0)
        previous = start
        nominal += 500
        input_time = published + 500
    mark("idle", nominal, previous, input_time, input_time + 1, None, 0)
    return {
        "case": case,
        "duration_ms": 220,
        "input_steps": steps,
        "publication_trace": trace,
    }, marks


@pytest.mark.parametrize(
    "case,rest", [("revision", "rest"), ("divider", "rest"), ("ink-exception", "recover-rest")]
)
@pytest.mark.parametrize("latency", [5, 13.107, 17])
def test_live_rest_requires_publication_clock_and_completed_final_bounds(case, rest, latency):
    report, marks = delayed_live_trace(case, latency)
    clock = trial.case_evidence.live_clock
    clock(report, marks)
    true_due = marks[rest]["due_ms"]
    assert true_due - marks[rest]["scheduled_ms"] == pytest.approx(latency)
    # Old scheduler: a nominally "settled" receipt taken before the real deadline.
    marks[rest]["ms"] = marks[rest]["due_ms"] = marks[rest]["scheduled_ms"]
    with pytest.raises(ValueError, match="successful anchor"):
        clock(report, marks)
    # Not sufficient to correct the nominal timestamp: the final API call must have returned.
    marks[rest]["ms"] = marks[rest]["due_ms"] = true_due
    with pytest.raises(ValueError, match="before its terminal request returned"):
        clock(report, marks)


@pytest.mark.parametrize("fault", ["restart", "unfinished", "second-tick", "idle-timer"])
def test_live_revision_and_idle_cannot_hide_a_restart_or_an_unsettled_request(fault):
    report, marks = delayed_live_trace("revision", 17)
    update, finish = report["publication_trace"][-2:]
    if fault == "restart":
        update["phase_origin_ms"] = marks["updated"]["phase_origin_ms"] = update["ms"]
    elif fault == "unfinished":
        finish["phase_shift"] = 0.2
    elif fault == "second-tick":
        report["publication_trace"].append(dict(finish, ms=finish["ms"] + 8))
    else:
        marks["idle"]["next_due_ms"] = marks["idle"]["ms"] + 10
    with pytest.raises(ValueError, match="restart|settle|pending"):
        trial.case_evidence.live_clock(report, marks)


def test_late_semantic_publication_can_itself_deliver_terminal_request_without_a_new_tick():
    report, marks = delayed_live_trace("revision", 17, revision_latency=150)
    publish = report["publication_trace"][-1]
    assert publish["ms"] > publish["terminal_deadline_ms"]
    trial.case_evidence.live_clock(report, marks)
    publish["terminal_deadline_ms"] = publish["ms"] + 220
    with pytest.raises(ValueError, match="original deadline"):
        trial.case_evidence.live_clock(report, marks)


@pytest.mark.parametrize("semantic", [False, True], ids=["settlement-tick", "late-revision"])
def test_no_bounds_at_settlement_needs_a_prior_successful_request_at_the_same_row(semantic):
    report, marks = delayed_live_trace("revision", 13, revision_latency=150 if semantic else 5)
    trace = report["publication_trace"]
    final = trace[-1]
    if not semantic:
        final["event_kind"] = "settled_without_bounds"
    final.update(requested_at_ms=None, bounds_requested=False, requested_row=24.0)
    # The last useful update wrote the terminal row. Retirement does not write it again.
    at = final["terminal_deadline_ms"] - 0.001
    if semantic:
        final["input_ms"] = at
    trace.insert(
        -1,
        {
            "event_kind": "bounds_tick",
            "published_generation": trace[-2]["publication_succeeded"],
            "ms": at,
            "requested_at_ms": at,
            "requested_row": 24.0,
            "phase_shift": 0.0,
        },
    )
    trial.case_evidence.live_clock(report, marks)
    trace[-2]["requested_row"] = 23.0
    with pytest.raises(ValueError, match="no successful prior request"):
        trial.case_evidence.live_clock(report, marks)
