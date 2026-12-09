"""Small independent files exercise stage admission; even internally matching hashes are not enough."""

import hashlib

import pytest

from scripts import vr_caption_trial as trial


def bundle(root, fault):
    prod = root / "PuriPulyHeartOverlay.exe"
    prod.write_bytes(b"production fixture")
    exe = root / "caption_motion_trial.exe"
    exe.write_bytes(b"trial fixture")
    src = "0" * 64
    manifest = dict(
        schema="basic-scroll-quality-evidence-v1",
        status="passed",
        source_pin="1" * 40,
        source_manifest_sha256=src,
        trial_exe_sha256=trial.sha256(exe),
        production_exe_sha256=trial.sha256(prod),
        oracles={},
    )

    def checksum(p):
        return {"path": p.relative_to(root).as_posix(), "sha256": trial.sha256(p)}

    def stock():
        return dict(
            compared_bytes=32,
            ink=5,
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

    def frame(n, generation=2):
        return dict(
            frame_id=n,
            source_generation=generation,
            unexplained_channels=0,
            output_index=n % 2,
            expected_shift_px=0.25,
            sampled_shift_px=0.25,
            compared_bytes=32,
            visible_ink=5,
        )

    raw_bytes = bytes((50, 50, 50, 255)) * 8
    for kind in sorted(trial.quality.GROUPS):
        cases = [f"check::{kind}"]
        rawroot = root / "checks/quality/raw" / kind
        rawroot.mkdir(parents=True)
        log = rawroot / "result.log"
        executed = cases[0] if fault != "not-executed" else "unrelated::test"
        footer = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
        record = f'test {executed} ... {{"fixture":"captured"}}\n{{"pixels":8}}\nok\n'
        unrelated = "test unrelated::fresh_run ... ok\n"
        if fault in (
            "ignored-witness",
            "failed-witness",
            "unresolved-witness",
            "duplicate-witness",
        ):
            outcome = {
                "ignored-witness": "ignored",
                "failed-witness": "FAILED",
                "unresolved-witness": '{"pending":true}',
                "duplicate-witness": "ignored",
            }[fault]
            # Retain every original hash-bound image and measurement. A different test passed.
            older = record + footer if fault == "duplicate-witness" else ""
            record = older + f"test {executed} ... {outcome}\n" + unrelated
        log.write_text(record + footer)
        oracle = dict(
            schema="basic-scroll-native-oracle-v1",
            id=kind,
            status="passed",
            cases=cases,
            raw_logs=[checksum(log)],
            observations=[],
        )
        if kind == "same_source_fronts":
            targets = [("divider-fractional", 1)]
        elif kind == "stale_front":
            targets = [("same-geometry-cancel-and-replace", 1)]
        elif kind == "active_self":
            targets = [
                ("wrapped-active-secondary", s)
                for s in (1, 1.2000000476837158)
                if s == 1 or fault != "missing-large"
            ]
        elif kind == "reading_content":
            targets = [(name, 1) for name in sorted(trial.quality.READING_FIXTURES)]
            if fault != "missing-large-reading":
                targets.append(("secondary-school", 1.2))
        else:
            fixtures = [
                *(f"stock-{i}" for i in range(6)),
                *(f"descender-{i}" for i in range(4)),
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
            ]
            targets = [
                (f, 1)
                for f in fixtures
                if f != "recovery-unoccluded" or fault != "missing-recovery"
            ]
        for fixture, scale in targets:
            folder = rawroot / (fixture + "-" + str(scale))
            folder.mkdir()
            m = dict(kind=kind, case=cases[0], fixture=fixture, scale=scale, width=4, height=2)
            if kind == "stale_front":
                roles = ["front_before", "front_unpublished", "front_superseded"]
                m.update(
                    front_bytes=32,
                    source_before=1,
                    source_rejected=2,
                    source_after=3,
                    front_index=0,
                    pending_index=1,
                    rejected_source_pending=False,
                    rejected_pose_pending=False,
                    latest_pending=True,
                )
            elif kind == "same_source_fronts":
                roles = ["a", "b"]
                m.update(
                    generation=2,
                    frames=[frame(1), frame(2)],
                    changed_pixels=0,
                    negative_controls={
                        k: dict(rejected=True, error="actual GPU pixels differed")
                        for k in ("wrong_row", "stale_source", "equal_neighbor")
                    },
                )
                if fault == "unexercised-negative":
                    m["negative_controls"]["wrong_row"]["rejected"] = False
            elif kind == "active_self":
                roles = [
                    "source_before",
                    "source_after",
                    "output_before",
                    "output_after",
                    "stock",
                    "stock_before",
                    "settled",
                ]
                m.update(
                    variant="ActiveSelf",
                    primary_lines=["wrapped", "primary"],
                    secondary_text="secondary",
                    full_primary_ink=5,
                    full_secondary_ink=5,
                    moving_primary_ink=3,
                    moving_secondary_ink=2,
                    source=stock(),
                    stock={
                        "primary": stock(),
                        "secondary": stock(),
                        "moving_primary_ink": 3,
                        "moving_secondary_ink": 2,
                    },
                    stock_before={
                        "primary": stock(),
                        "secondary": stock(),
                        "moving_primary_ink": 3,
                        "moving_secondary_ink": 2,
                    },
                    matched_rest_bytes=32,
                    frames=[frame(1, 1), frame(2, 2)],
                    attribution={
                        "old_generation": 1,
                        "new_generation": 2,
                        "old_frame_id": 1,
                        "new_frame_id": 2,
                        "source": stock(),
                        "equal_neighbor_channels": 32,
                        "unexplained_channels": 0,
                    },
                )
                if fault == "secondary-empty":
                    m["stock"]["secondary"]["ink"] = 0
                if fault == "stock-role-lost":
                    m["stock_before"]["secondary"].update(
                        changed_pixels=1, max_channel_delta=1, lost_nonzero=1
                    )
                if fault == "before-role-missing":
                    del m["stock_before"]["secondary"]
            elif kind == "reading_content":
                roles = ["stock", "source", "without_guides"]
                expected_roles = {
                    "both-fit": ["primary", "secondary"],
                    "primary-pending": [],
                    "primary-ready": ["primary"],
                    "secondary-school": ["secondary"],
                    "primary-school-promoted": ["primary"],
                    "secondary-zh": ["secondary"],
                    "primary-zh": ["primary"],
                    "crlf-secondary": ["secondary"],
                    "double-cr": ["primary"],
                    "pressure-primary-only": ["primary"],
                    "pressure-secondary-only": ["secondary"],
                    "pressure-priority": ["secondary"],
                }[fixture]
                tokens = {k: [k] if k in expected_roles else [] for k in ("primary", "secondary")}
                rows = {
                    "primary": [{"text": "base", "font": 36.9}],
                    "secondary": {"text": "translation", "font": 25},
                    "guides": [],
                }
                witnesses = []
                for index, role in enumerate(expected_roles):
                    box = [index, 0, index + 1, 1]
                    rows["guides"].append(
                        {
                            "role": role,
                            "text": role,
                            "font": 22 if role == "primary" else 18,
                            "ink_bounds": [v / 0.75 for v in box],
                        }
                    )
                    witnesses.append(
                        {
                            "role": role,
                            "text": role,
                            "bbox": box,
                            "ink": 1,
                            "without_guides_ink": 0,
                            "guide_only_ink": 1,
                            "comparison": dict(stock(), compared_bytes=16, ink=4),
                        }
                    )
                m.update(
                    source_generation=1,
                    expected_anchor=0,
                    region_height_px=2,
                    expected={
                        "guide_tokens": tokens,
                        "primary_lines": ["base"],
                        "secondary_text": "translation",
                    },
                    fonts={"ordinary_primary": 41, "ordinary_secondary": 25, "preset_main": 41},
                    layout={"logical_top": 0, "rows": rows},
                    guide_witnesses=witnesses,
                    stock=stock(),
                )
                m["unit_removals"] = []
                if scale == 1 and fixture in ("both-fit", "secondary-school"):
                    units = [
                        dict(start=i, end=i + 1, text=b, reading=r)
                        for i, (b, r) in enumerate([("東", "とう"), ("京", "きょう")])
                    ]
                    m["input"] = {"secondary": "東京", "secondary_readings": units}
                    tokens["secondary"] = [u["reading"] for u in units]
                    box = [1, 0, 3, 1]
                    rows["guides"][-1].update(
                        text="とう きょう", ink_bounds=[v / 0.75 for v in box]
                    )
                    witnesses[-1].update(text="とう きょう", bbox=box, ink=2, guide_only_ink=2)
                    for i, unit in enumerate(units):
                        key = f"omit_secondary_{i}_{i+1}"
                        roles.append(key)
                        x = i + 1
                        m["unit_removals"].append(
                            dict(
                                role="secondary",
                                base=unit["text"],
                                reading=unit["reading"],
                                start=i,
                                end=i + 1,
                                source_bytes=[3 * i, 3 * i + 3],
                                changed_ink=1,
                                witness=[x, 0],
                                raw_key=key,
                                guide_bbox=box,
                                changed_bbox=[x, 0, x + 1, 1],
                                mutation_rejected=[unit["reading"]],
                                **{"with": [50, 50, 50, 255], "without": [0, 0, 0, 0]},
                            )
                        )
                    if fault == "neighbor-credit":
                        m["unit_removals"][0].update(witness=[2, 0], changed_bbox=[2, 0, 3, 1])
                    if fault == "scalar-as-byte-span":
                        m["unit_removals"][1]["source_bytes"] = [1, 2]
                    if fault == "missing-single-word":
                        m["unit_removals"].clear()
                if fixture in ("both-fit", "pressure-priority"):
                    m["height"] = 4
                    roles += ["pair", "partner_stock"]
                    label, ids = (
                        ("reference-pair", ["R:both", "R:zh"])
                        if fixture == "both-fit"
                        else ("overflow", ["R:pressure", "R:cue"])
                    )
                    m["display_pair"] = dict(
                        case_landmark=label,
                        turn_ids=ids,
                        source_generation=2,
                        divider_safe_rows=[1, 3],
                        fixed_divider_bbox=[0, 1, 4, 3],
                        source_oracle=dict(
                            source_generation=2,
                            expected_shift_px=0,
                            compared_bytes=32,
                            unexplained_channels=0,
                        ),
                        upper=dict(stock(), compared_bytes=16, ink=4),
                        lower=dict(stock(), compared_bytes=16, ink=4),
                        layout={"blocks": [{"id": ident} for ident in ids]},
                    )
                if fixture == "pressure-priority" and fault == "shrunk-guide":
                    rows["guides"][0]["font"] -= 1
                if fixture == "secondary-school" and fault == "detached-guide":
                    rows["guides"][0]["text"] = "unrelated"
            else:
                roles = ["reference", "candidate"]
                m.update(comparison=stock(), exact_required=fixture.startswith("exception-upper-"))
                if fault == "direct-no-reference" and fixture.startswith("exception-upper-"):
                    m["exact_required"] = False
            m["raw"] = {k: k + ".bgra" for k in roles}
            refs = []
            for k, file in m["raw"].items():
                p = folder / file
                differs = (
                    fault == "changed-front"
                    and k == "front_unpublished"
                    or fault == "different-buffer-pixels"
                    and k == "b"
                    or fault == "different-exception-pixels"
                    and k == "candidate"
                    and fixture.startswith("exception-upper-")
                    or k == "without_guides"
                    and fault != "no-guide-only-ink"
                    or kind == "reading_content"
                    and k == "source"
                    and fault == "erased-guide"
                    or k == "pair"
                    and fault == "hidden-paired-cue"
                )
                size = 4 * m["width"] * m["height"]
                raw = bytearray(size) if differs else bytearray((raw_bytes * 2)[:size])
                if k.startswith("omit_secondary_"):
                    x = 1 + int(k.split("_")[2])
                    if fault == "neighbor-credit" and x == 1:
                        x = 2
                    raw[4 * x : 4 * x + 4] = bytes(4)
                elif (
                    k == "source"
                    and m.get("unit_removals")
                    and fault == "missing-target-with-neighbor"
                ):
                    raw[4:8] = bytes(4)
                p.write_bytes(raw)
                refs.append(checksum(p))
                if fault == "changed-after-hashing" and k == "front_unpublished":
                    p.write_bytes(bytes(32))
            mp = folder / "measurement.json"
            if fault == "borrowed-test":
                m["case"] = "another::test"
            trial.save(mp, m)
            obs = dict(
                fixture=fixture, scale=scale, case=cases[0], measurement=checksum(mp), raw=refs
            )
            if fault == "traversal" and kind == "active_self":
                obs["raw"][0]["path"] = "../" + refs[0]["path"]
            if fault == "empty-evidence" and kind == "same_source_fronts":
                obs = {}
            oracle["observations"].append(obs)
        op = root / f"checks/quality/{kind}.json"
        trial.save(op, oracle)
        rp = root / (
            "checks/runners/viewport-lib-tests.exe"
            if kind == "stale_front"
            else "checks/runners/viewport-trial-tests.exe"
        )
        rp.parent.mkdir(exist_ok=True)
        rp.write_bytes(rp.name.encode())
        manifest["oracles"][kind] = dict(
            artifact=checksum(op)["path"],
            sha256=trial.sha256(op),
            cases=cases,
            runner=checksum(rp)["path"],
            runner_sha256=trial.sha256(rp),
        )
    if fault == "wrong-product":
        prod.write_bytes(b"other product")
    out = root / "checks/quality-proof.json"
    trial.save(out, manifest)
    return exe, src, out


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing-large",
        "missing-recovery",
        "unexercised-negative",
        "ignored-witness",
        "failed-witness",
        "unresolved-witness",
        "duplicate-witness",
        "stock-role-lost",
        "secondary-empty",
        "direct-no-reference",
        "before-role-missing",
        "different-buffer-pixels",
        "different-exception-pixels",
        "changed-front",
        "changed-after-hashing",
        "empty-evidence",
        "traversal",
        "borrowed-test",
        "not-executed",
        "wrong-product",
        "erased-guide",
        "detached-guide",
        "no-guide-only-ink",
        "shrunk-guide",
        "missing-large-reading",
        "hidden-paired-cue",
        "missing-single-word",
        "neighbor-credit",
        "missing-target-with-neighbor",
        "scalar-as-byte-span",
    ],
)
def test_admission_binds_actual_runner_raws_and_all_native_witnesses(tmp_path, fault):
    exe, src, receipt = bundle(tmp_path, fault)
    if fault is None:
        assert trial.quality.verify(
            tmp_path, trial.sha256(exe), src, trial.load, trial.sha256
        ) == trial.sha256(receipt)
        return
    with pytest.raises(ValueError):
        trial.quality.verify(tmp_path, trial.sha256(exe), src, trial.load, trial.sha256)


@pytest.mark.parametrize("kind", ["active_self", "stock_content"])
def test_independent_stock_consumers_reject_moved_connected_stroke_but_allow_antialiased_edges(
    tmp_path, kind
):
    width, height = 12, 11

    def glyph(bar):
        return [
            (
                255
                if (
                    x == 2
                    and 1 <= y <= 9
                    or y in (1, 9)
                    and 2 <= x <= 9
                    or y == bar
                    and 3 <= x <= 8
                )
                else 0
            )
            for y in range(height)
            for x in range(width)
        ]

    reference = glyph(4)

    def compare(candidate):
        pairs = list(zip(reference, candidate, strict=True))
        changed = [i for i, (r, c) in enumerate(pairs) if r != c]

        def flat(alpha, i):
            x, y = i % width, i // width
            return all(
                alpha[y1 * width + x1] == alpha[i]
                for y1 in range(max(0, y - 1), min(height, y + 2))
                for x1 in range(max(0, x - 1), min(width, x + 2))
            )

        return dict(
            compared_bytes=len(pairs) * 4,
            ink=sum(bool(r or c) for r, c in pairs),
            changed_pixels=len(changed),
            max_channel_delta=max(abs(r - c) for r, c in pairs),
            lost_nonzero=sum(r != 0 and c == 0 for r, c in pairs),
            gained_nonzero=sum(r == 0 and c != 0 for r, c in pairs),
            lost_opaque=sum(r == 255 and c != 255 for r, c in pairs),
            gained_opaque=sum(r != 255 and c == 255 for r, c in pairs),
            flat_channel_changes=sum(flat(reference, i) or flat(candidate, i) for i in changed),
            unmatched_components=0,
            displaced_components=0,
        )  # one connected E, same exact extent

    # Exercise each actual measurement consumer. Use the same connected glyph and physical
    # grid in each, not just the shared structural helper.
    bundle(tmp_path, None)
    oracle = trial.load(tmp_path / f"checks/quality/{kind}.json")
    fixture = "wrapped-active-secondary" if kind == "active_self" else "stock-0"
    obs = next(o for o in oracle["observations"] if o["fixture"] == fixture)
    m = trial.load(tmp_path / obs["measurement"]["path"])
    m.update(width=width, height=height)
    if kind == "active_self":
        m["matched_rest_bytes"] = width * height * 4

    def check(candidate, diagnostic):
        if kind == "active_self":
            m["stock_before"]["secondary"] = diagnostic
        else:
            m["comparison"] = diagnostic

        def bgra(alpha):
            pixels = b"".join(bytes([v]) * 4 for v in alpha)
            return hashlib.sha256(pixels).hexdigest(), len(pixels)

        stock_image, rendered_image = bgra(reference), bgra(candidate)
        raws = {
            k: (stock_image if k in {"reference", "stock_before", "stock"} else rendered_image)
            for k in m["raw"]
        }
        trial.quality.measured(kind, m, raws)

    moved = compare(glyph(5))
    assert (
        moved["lost_nonzero"],
        moved["gained_nonzero"],
        moved["changed_pixels"],
        moved["flat_channel_changes"],
    ) == (6, 6, 12, 0)
    with pytest.raises(ValueError, match="missing independently observed stock ink"):
        check(glyph(5), moved)
    aa = reference.copy()
    aa[4 * width + 8] = 254
    aa[4 * width + 9] = 1
    diagnostic = compare(aa)
    check(aa, diagnostic)
    assert (
        diagnostic["lost_nonzero"] == 0
        and diagnostic["gained_nonzero"] == diagnostic["lost_opaque"] == 1
    )


@pytest.mark.parametrize("fault", [None, "shared-exclusive", "new-coverage"])
def test_touching_guide_outlines_may_change_but_exclusive_ink_is_registered(tmp_path, fault):
    def pixels(values):
        return b"".join(bytes((v, v, v, a)) for v, a in values)

    stock = pixels([(60, 255), (70, 255), (80, 255), (0, 0)])
    first = pixels([(0, 0), (25, 180), (80, 255), (0, 0)])
    second = pixels([(60, 255), (35, 190), (0, 0), (0, 0)])
    if fault == "shared-exclusive":
        second = bytes(4) + second[4:]
    if fault == "new-coverage":
        second = second[:-4] + bytes((10, 10, 10, 100))
    for name, data in (("stock", stock), ("first", first), ("second", second)):
        (tmp_path / name).write_bytes(data)
    lost = bytearray(4)
    with (
        (tmp_path / "stock").open("rb") as reference,
        (tmp_path / "first").open("rb") as a,
        (tmp_path / "second").open("rb") as b,
    ):

        def omission(file):
            return trial.quality.omission_difference(reference, file, [0, 0, 4, 1], 4, 1, lost)

        assert omission(a) == ([0, 0, 2, 1], 1)
        if fault is None:
            assert omission(b) == ([1, 0, 3, 1], 1)
        else:
            with pytest.raises(ValueError):
                omission(b)
