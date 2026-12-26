use super::*;
use std::{fs, sync::Arc};
use tokio::sync::Notify;

pub(super) fn barrier(gpu: &Gpu, delay: u64, cancel: Option<ReadinessCancellation>) {
    let enqueued = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    gpu.renderer
        .set_windows_readiness_enqueue_barrier_for_test(enqueued.clone(), release.clone());
    tokio::spawn(async move {
        enqueued.notified().await;
        tokio::time::advance(Duration::from_millis(delay)).await;
        if let Some(stop) = cancel {
            stop.cancel();
        }
        release.notify_one();
    });
}
fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-6, "{a} != {b}");
}
fn num(v: &Value, key: &str) -> f64 {
    v[key].as_f64().unwrap()
}

#[tokio::test(start_paused = true)]
async fn live_clock_observes_successful_publications_and_terminal_pixels() -> Result<()> {
    let keep = std::env::var_os("PURIPULY_TRIAL_CLOCK_EVIDENCE");
    let root = keep.as_ref().map_or_else(
        || std::env::temp_dir().join(format!("caption-clock-{}", std::process::id())),
        PathBuf::from,
    );
    for (id, delay, start, rest, submit_delay) in [
        ("revision", 5, "full-up", "rest", 0),
        ("revision", 17, "full-up", "rest", 0),
        ("readings", 17, "full-up", "guide-rest", 0),
        ("revision", 17, "full-up", "rest", 6),
        ("revision", 145, "full-up", "rest", 0),
        ("placement", 17, "full-up", "push-rest", 0),
        ("divider", 17, "push", "rest", 0),
        ("ink-exception", 17, "recover-start", "recover-rest", 0),
        ("reuse", 17, "retarget", "second-rest", 0),
        ("interrupt", 17, "empty-viewport", "re-entry", 0),
    ] {
        let opt = Options {
            id: id.into(),
            variant: "scroll".into(),
            out: root.join(if submit_delay == 0 {
                format!("{id}-{delay}")
            } else {
                format!("{id}-{delay}-submit-{submit_delay}")
            }),
            live: true,
        };
        fs::create_dir_all(&opt.out)?;
        let mut sink = None;
        let mut run = Run::new(
            &opt,
            Gpu::new(None, 1., true, true)?,
            &mut sink,
            Duration::from_secs_f64(1. / 90.),
            ReadinessCancellation::default(),
        );
        let mut logical = run.epoch;
        let script = steps(id);
        for step in &script {
            if step.input.is_some() {
                run.semantic_delay = Some(delay);
            }
            if step.name == rest && submit_delay != 0 {
                run.last_pose_submit_delay = Some(Duration::from_millis(submit_delay));
            }
            run.step(step, &mut logical).await?;
        }
        let mark = |name| run.milestones.iter().find(|m| m["name"] == name).unwrap();
        let origin = num(mark(start), "phase_origin_ms");
        let target = mark(rest);
        assert_eq!(
            target["anchor_generation"],
            mark(start)["published_generation"]
        );
        if id == "interrupt" {
            near(num(target, "due_ms"), origin + 90.);
            assert!(target["next_due_ms"].is_number());
            assert!(
                mark("clear")["next_due_ms"].is_null() && mark("fresh")["next_due_ms"].is_null()
            );
        } else {
            near(num(target, "due_ms"), origin + DURATION as f64);
            assert!(num(target, "ms") >= num(target, "due_ms"));
            assert_eq!(target["published_shift_px"], 0.);
            assert!(target["next_due_ms"].is_null() && target["phase_origin_ms"].is_null());
            let terminal = run
                .trace
                .iter()
                .find(|e| {
                    e["terminal_deadline_ms"]
                        .as_f64()
                        .is_some_and(|v| (v - origin - DURATION as f64).abs() < 1e-6)
                })
                .unwrap();
            assert!(num(terminal, "pose_sample_ms") >= num(terminal, "terminal_deadline_ms"));
            assert_eq!(terminal["frame_id"], target["published_frame_id"]);
            assert_eq!(terminal["sampled_shift_px"], 0.);
            if id == "revision" {
                let update = mark("updated");
                assert_eq!(
                    target["validation"]["canonical_compared_bytes"],
                    u64::from(WIDTH) * u64::from(run.gpu.geometry.height) * 4
                );
                if delay == 145 {
                    assert!(update["phase_origin_ms"].is_null());
                    assert_eq!(terminal["event_kind"], "publication");
                    assert_eq!(
                        terminal["publication_succeeded"],
                        update["published_generation"]
                    );
                    let discarded = run
                        .trace
                        .iter()
                        .find(|e| {
                            e["event_kind"] == "discarded_overdue"
                                && e["source_generation"] == update["published_generation"]
                        })
                        .unwrap();
                    assert!(num(discarded, "sampled_shift_px") > 0.);
                    assert_eq!(discarded["output_index"], terminal["output_index"]);
                    assert_ne!(discarded["frame_id"], terminal["frame_id"]);
                } else {
                    near(num(update, "phase_origin_ms"), origin);
                    assert!(num(update, "published_shift_px") > 0.);
                    assert_eq!(terminal["event_kind"], "pose_publication");
                    if submit_delay != 0 {
                        let sequence = run
                            .trace
                            .windows(5)
                            .find(|events| {
                                events[4]["event_kind"] == "pose_publication"
                                    && events[4]["frame_id"] == target["published_frame_id"]
                            })
                            .unwrap();
                        let [ready, late, draw, final_ready, returned] = sequence else {
                            unreachable!()
                        };
                        assert_eq!(ready["event_kind"], "ready");
                        assert_eq!(late["event_kind"], "pose_publication");
                        assert_eq!(draw["event_kind"], "composition");
                        assert_eq!(final_ready["event_kind"], "ready");
                        assert_eq!(ready["frame_id"], late["frame_id"]);
                        assert_eq!(draw["frame_id"], returned["frame_id"]);
                        assert_eq!(final_ready["frame_id"], returned["frame_id"]);
                        assert_ne!(late["output_index"], returned["output_index"]);
                        assert_ne!(late["frame_id"], returned["frame_id"]);
                        assert_eq!(late["source_generation"], update["published_generation"]);
                        assert_eq!(returned["source_generation"], late["source_generation"]);
                        assert!(num(late, "sampled_shift_px") > 0.);
                        near(num(late, "ms") - num(ready, "ms"), submit_delay as f64);
                        assert!(
                            num(ready, "ms") < num(target, "due_ms")
                                && num(late, "ms") > num(target, "due_ms")
                        );
                        assert!(num(draw, "pose_sample_ms") >= num(late, "ms"));
                        assert!(num(returned, "ms") >= num(final_ready, "ms"));
                        assert_eq!(
                            returned["source_oracle"],
                            target["validation"]["source_oracle"]
                        );
                        assert_eq!(returned["source_oracle"]["expected_shift_px"], 0.);
                        assert!(run.last_pose_submit_delay.is_none());
                    }
                }
            }
        }
        if id == "readings" {
            let ready = mark("guide-ready");
            let revision = mark("text-revision");
            for update in [ready, revision] {
                near(num(update, "phase_origin_ms"), origin);
                assert!(num(update, "ms") < origin + DURATION as f64);
                assert!(num(update, "published_shift_px") > 0.);
                let before = &mark(start)["layout"]["blocks"][0];
                let after = &update["layout"]["blocks"][0];
                for key in ["logical_top", "logical_bottom", "primary_lines"] {
                    assert_eq!(after[key], before[key]);
                }
                for (old, new) in before["rows"]["primary"].as_array().unwrap().iter().zip(after["rows"]["primary"].as_array().unwrap()) {
                    assert_eq!(old["y"], new["y"]);
                    assert_eq!(old["font"], new["font"]);
                }
            }
            assert_eq!(target["published_generation"], revision["published_generation"]);
            assert_eq!(target["validation"]["source_oracle"]["expected_shift_px"], 0.);
            assert_eq!(target["validation"]["source_oracle"]["source_generation"], target["published_generation"]);
            assert!(target["validation"]["source_oracle"]["compared_bytes"].as_u64().unwrap() > 0);
            assert_ne!(ready["published_generation"], mark(start)["published_generation"]);
            assert_ne!(revision["published_generation"], ready["published_generation"]);
            assert_ne!(revision["layout"]["blocks"][0]["secondary_line"], ready["layout"]["blocks"][0]["secondary_line"]);
            assert_eq!(mark(start)["survivor"]["visible_handoff"], "verified_source_neighbors");
        }
        if id == "placement" {
            let g = run.gpu.geometry;
            for (name, slot) in [
                ("first-self", 0),
                ("join", 0),
                ("top-expired", 1),
                ("lower-revised", 1),
                ("bottom-expired", 0),
                ("first-peer", 0),
                ("peer-retained", 1),
                ("fill-above", 0),
            ] {
                let m = mark(name);
                assert_eq!(m["published_shift_px"], 0.);
                assert!(m["next_due_ms"].is_null());
                let y = num(&m["layout"]["blocks"][0], "logical_top") * 0.75;
                assert_eq!(y.round() as i32, g.top + slot * g.pitch);
            }
            for name in ["top-expired", "bottom-expired", "peer-retained", "full-up", "peer-push"] {
                assert_eq!(mark(name)["survivor"]["visible_handoff"], "verified_source_neighbors");
            }
            assert_eq!(num(mark("upper-insertion"), "published_shift_px"), -f64::from(g.pitch));
            assert_eq!(num(mark("full-up"), "published_shift_px"), f64::from(g.pitch));
            let retarget = mark("peer-retarget");
            let prior = num(&retarget["survivor"], "prior_shift_px");
            assert!(prior > 0. && prior < f64::from(g.pitch));
            near(num(retarget, "published_shift_px"), prior + f64::from(g.pitch));
            assert_eq!(retarget["survivor"]["visible_handoff"], "verified_source_neighbors");
            assert_eq!(mark("peer-rest")["published_shift_px"], 0.);
            assert_eq!(mark("clear")["validation"]["visible_ink"], 0);
        }
        if matches!(id, "interrupt" | "readings") {
            let (launch, end) = if id == "readings" {
                (mark("promoted"), mark("promotion-rest"))
            } else {
                (mark("full-up"), mark("survivor-rest"))
            };
            let expiry = mark("partner-expired");
            let start = num(launch, "phase_origin_ms");
            near(num(expiry, "phase_origin_ms"), start);
            near(num(end, "due_ms"), start + DURATION as f64);
            assert!(num(expiry, "published_shift_px") > 0.);
            assert!(num(expiry, "published_shift_px") < num(launch, "published_shift_px"));
            assert!(num(&expiry["survivor"]["continuing_source"], "ink") > 0.);
            assert_eq!(end["published_shift_px"], 0.);
            assert!(end["next_due_ms"].is_null());
            assert_eq!(end["published_generation"], expiry["published_generation"]);
        }
        let n = run.milestones.len();
        for key in [
            "semantic_renders",
            "pose_draws",
            "pose_publications",
            "controlled_publications",
        ] {
            assert_eq!(
                run.milestones[n - 1]["counts"][key],
                run.milestones[n - 2]["counts"][key]
            );
        }
        for e in run
            .trace
            .iter()
            .filter(|e| e["event_kind"] == "publication")
        {
            assert!(num(e, "ms") + 1e-6 >= num(e, "input_ms") + delay as f64);
        }
        if keep.is_some() {
            fs::write(
                opt.out.join("clock.json"),
                serde_json::to_vec_pretty(
                    &json!({"boundary":"paused Tokio live scheduling; real D3D11 returned pixels, controlled submit, no OpenVR","presentation_contract":PRESENTATION,"pixel_proof_contract":PIXEL_PROOF,"readings_contract":reading_cases::CONTRACT,"case":id,"variant":"scroll","delay_ms":delay,"submit_delay_ms":submit_delay,"input_steps":script,"milestones":run.milestones,"publication_trace":run.trace,"counters":run.gpu.counts}),
                )?,
            )?;
        }
    }
    if keep.is_none() {
        fs::remove_dir_all(root)?;
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn cancellation_keeps_successful_front_pixels_and_phase() -> Result<()> {
    let out = std::env::var_os("PURIPULY_TRIAL_DIFF_EVIDENCE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!("viewport-cancel-{}", std::process::id()))
        });
    let opt = Options {
        id: "revision".into(),
        variant: "scroll".into(),
        out,
        live: true,
    };
    let mut sink = None;
    let mut run = Run::new(
        &opt,
        Gpu::new(None, 1., true, true)?,
        &mut sink,
        Duration::from_secs_f64(1. / 90.),
        ReadinessCancellation::default(),
    );
    let script = steps("revision");
    for step in &script[..2] {
        run.input(step.input.as_ref().unwrap(), Instant::now())
            .await?;
    }
    let front = &run.front.as_ref().unwrap().frame;
    let bytes = run.gpu.pixels(front)?;
    let id = front.pose_serial();
    let pose = run.scene.clone();
    let count = run.gpu.counts.controlled_publications;
    barrier(&run.gpu, 17, Some(run.stop.clone()));
    assert!(run.input(&[], Instant::now()).await.is_err());
    assert!(run.stop.is_cancelled());
    assert_eq!(run.scene, pose);
    assert_eq!(run.gpu.counts.controlled_publications, count);
    let retained = &run.front.as_ref().unwrap().frame;
    assert_eq!(retained.pose_serial(), id);
    difference::exact(&bytes, &run.gpu.pixels(retained)?, "canceled-clear", |_| {
        true
    })?;
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn input_at_late_submit_return_replaces_nonterminal_front_without_observing_old_rest(
) -> Result<()> {
    let opt = Options {
        id: "revision".into(),
        variant: "scroll".into(),
        out: PathBuf::new(),
        live: true,
    };
    let mut sink = None;
    let mut run = Run::new(
        &opt,
        Gpu::new(None, 1., true, false)?,
        &mut sink,
        Duration::from_secs_f64(1. / 90.),
        ReadinessCancellation::default(),
    );
    let mut logical = run.epoch;
    for mut step in steps("revision") {
        if step.name == "rest" {
            step.input = Some(vec![]);
            run.last_pose_submit_delay = Some(Duration::from_millis(6));
            run.step(&step, &mut logical).await?;
            let clear = run.milestones.last().unwrap();
            let mut submitted = run
                .trace
                .iter()
                .rev()
                .filter(|e| e["publication_succeeded"].is_number());
            let replaced = submitted.next().unwrap();
            let prior = submitted.next().unwrap();
            assert_eq!(replaced["frame_id"], clear["published_frame_id"]);
            assert_eq!(replaced["sampled_shift_px"], 0.);
            assert_ne!(replaced["source_generation"], prior["source_generation"]);
            assert!(num(prior, "sampled_shift_px") > 0. && num(prior, "ms") > num(clear, "due_ms"));
            assert!(run.last_pose_submit_delay.is_none());
            return Ok(());
        }
        if step.input.is_some() {
            run.semantic_delay = Some(17);
        }
        run.step(&step, &mut logical).await?;
    }
    Err("missing revision deadline landmark".into())
}
