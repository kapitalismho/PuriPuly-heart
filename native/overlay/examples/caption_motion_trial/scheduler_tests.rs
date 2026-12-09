use super::*;
use std::{fs, sync::Arc};
use tokio::sync::Notify;

fn barrier(run: &Run<'_>, delay: u64, cancel: Option<ReadinessCancellation>) {
    let enqueued = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    run.gpu.renderer.set_windows_readiness_enqueue_barrier_for_test(enqueued.clone(), release.clone());
    tokio::spawn(async move {
        enqueued.notified().await;
        tokio::time::advance(Duration::from_millis(delay)).await;
        if let Some(stop) = cancel { stop.cancel(); }
        release.notify_one();
    });
}

fn near(a: f64, b: f64) { assert!((a - b).abs() < 1e-6, "{a} != {b}"); }
fn num(v: &Value, key: &str) -> f64 { v[key].as_f64().unwrap() }

#[tokio::test(start_paused = true)]
async fn live_clock_observes_successful_publications_and_terminal_requests() -> Result<()> {
    let keep = std::env::var_os("PURIPULY_TRIAL_CLOCK_EVIDENCE");
    let root = keep.as_ref().map_or_else(|| std::env::temp_dir().join(format!("caption-clock-{}", std::process::id())), PathBuf::from);
    for (id, delay, start, rest) in [
        ("revision", 5, "half-up", "rest"), ("revision", 17, "half-up", "rest"),
        ("revision", 145, "half-up", "rest"), ("divider", 17, "push", "rest"),
        ("ink-exception", 17, "recover-start", "recover-rest"), ("reuse", 17, "retarget", "second-rest"),
        ("interrupt", 17, "empty-viewport", "re-entry"),
    ] {
        let opt = Options { id: id.into(), variant: "scroll".into(), out:root.join(format!("{id}-{delay}")), live:true };
        fs::create_dir_all(&opt.out)?;
        let mut sink = None;
        let gpu = Gpu::new(None, 1., true, true)?;
        let mut run = Run::new(&opt, gpu, &mut sink, Duration::from_secs_f64(1./90.), ReadinessCancellation::default());
        let mut logical = run.epoch;
        let script = steps(id);
        for step in &script {
            if step.input.is_some() { barrier(&run, delay, None); }
            run.step(step, &mut logical).await?;
        }
        let milestone = |name| run.milestones.iter().find(|m| m["name"] == name).unwrap();
        let origin = num(milestone(start), "phase_origin_ms");
        let target = milestone(rest);
        assert_eq!(target["anchor_generation"], milestone(start)["published_generation"]);
        if id == "interrupt" {
            near(num(target, "due_ms"), origin + 90.);
            assert!(target["next_due_ms"].is_number());
            let clear = milestone("clear");
            assert!(clear["next_due_ms"].is_null() && milestone("fresh")["next_due_ms"].is_null());
            assert!(run.trace.iter().filter(|e| e["ms"].as_f64().unwrap() > num(clear,"ms")).all(|e|e["terminal_deadline_ms"].is_null()));
        } else {
            near(num(target, "due_ms"), origin + DURATION as f64);
            assert!(num(target, "ms") >= num(target, "due_ms"));
            assert_eq!(target["shift_px"], 0.);
            assert!(target["next_due_ms"].is_null() && target["phase_origin_ms"].is_null());
            let terminal = run.trace.iter().find(|e| e["terminal_deadline_ms"].as_f64().is_some_and(|d|(d-origin-DURATION as f64).abs()<1e-6)).unwrap();
            assert!(num(terminal,"requested_at_ms") >= num(terminal,"terminal_deadline_ms"));
            assert!(num(terminal,"requested_at_ms") <= num(target,"ms"));
            if id == "revision" {
                let updated = milestone("updated");
                if delay == 145 {
                    assert!(updated["phase_origin_ms"].is_null());
                    assert_eq!(terminal["event_kind"], "publication");
                    assert_eq!(terminal["publication_succeeded"], updated["published_generation"]);
                } else {
                    near(num(updated,"phase_origin_ms"), origin);
                    assert!(num(updated,"shift_px") > 0.);
                    assert_eq!(terminal["event_kind"], "bounds_tick");
                }
            }
        }
        assert_eq!(run.milestones.last().unwrap()["counts"]["bounds_requests"],run.milestones[run.milestones.len()-2]["counts"]["bounds_requests"]);
        for e in run.trace.iter().filter(|e| e["event_kind"]=="publication") {
            assert!(num(e,"ms") + 1e-6 >= num(e,"input_ms") + delay as f64);
        }
        if keep.is_some() {
            let report=json!({"boundary":"paused Tokio live scheduling branch; real D3D11 readiness and GPU crops; controlled publication; no OpenVR","case":id,"variant":"scroll","delay_ms":delay,"input_steps":script,"milestones":run.milestones,"publication_trace":run.trace,"counters":run.gpu.counts});
            fs::write(opt.out.join("clock.json"),serde_json::to_vec_pretty(&report)?)?;
        }
    }
    if keep.is_none() { fs::remove_dir_all(root)?; }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn live_clock_retirement_requires_no_redundant_bounds_and_cancel_cannot_anchor() -> Result<()> {
    let opt = Options { id:"revision".into(), variant:"scroll".into(), out:PathBuf::new(), live:true };
    let mut sink = None;
    let mut run = Run::new(&opt, Gpu::new(None,1.,true,false)?, &mut sink, Duration::from_secs_f64(1./90.), ReadinessCancellation::default());
    let script=steps("revision");
    for step in &script[..2] { run.input(step.input.as_ref().unwrap(),Instant::now()).await?; }
    let end=run.scene.started.unwrap()+Duration::from_millis(DURATION);
    tokio::time::advance(end-Instant::now()-Duration::from_nanos(1)).await;
    run.tick(Instant::now())?;
    let prior=run.scene.requested_row;
    let count=run.gpu.counts.bounds_requests;
    tokio::time::advance(Duration::from_nanos(1)).await;
    run.tick(Instant::now())?;
    let terminal=run.trace.last().unwrap();
    assert_eq!(terminal["event_kind"],"settled_without_bounds");
    assert_eq!(terminal["requested_row"],prior);
    assert!(terminal["requested_at_ms"].is_null());
    assert!(run.scene.next_due.is_none());
    assert_eq!(run.gpu.counts.bounds_requests,count);
    let generation=run.published;
    barrier(&run,17,Some(run.stop.clone()));
    let mut logical=run.epoch;
    let result=run.step(&script[0],&mut logical).await;
    assert!(result.is_err() && run.stop.is_cancelled());
    assert!(run.publications.is_empty());
    assert_eq!(run.published,generation);
    assert_eq!(run.gpu.counts.bounds_requests,count);
    Ok(())
}
