use super::{
    conversation,
    costs::Costs,
    graphics,
    model::*,
    tracks::{Tracks, Variant},
    Gpu, Live, Options, OverlayFrameSubmitter, ReadinessCancellation, Result,
};
use puripuly_heart_overlay::basic_scroll::MAX_MOTION_HZ;
use serde_json::{json, Value};
use std::time::Duration;
use tokio::time::Instant;

pub const CONTRACT: &str = "turn-comparison-v1";

pub async fn play(
    opt: &Options,
    gpu: &mut Gpu,
    live: &mut Option<Live>,
    stop: &ReadinessCancellation,
    report: &mut Value,
) -> Result<()> {
    let variant = match opt.variant.as_str() {
        "off" => Variant::Off,
        "scroll" => Variant::Basic,
        _ if opt.registering() => Variant::Off,
        _ => Variant::Smooth,
    };
    let mut tracks = Tracks::new(variant, gpu.geometry);
    let costs = opt
        .measuring()
        .then(|| Costs::new(&gpu.renderer))
        .transpose()?;
    let refresh = live.as_ref().map_or(90., |v| v.hz);
    let hz = if opt.smooth() {
        refresh.min(MAX_MOTION_HZ)
    } else {
        refresh
    };
    let period = 1000. / f64::from(hz);
    let steps = if opt.conversation() {
        conversation::steps(&opt.id)
    } else {
        comparison_steps()
    };
    report["input_steps"] = json!(steps);
    report["sample_hz"] = json!(hz);
    report["producer"]["source"] = json!("CaptionRenderer, comparison tracks, D3D11");
    report["frames"] = json!([]);
    let frames = report["frames"].as_array_mut().unwrap();
    let epoch = Instant::now();
    let clock = |logical| {
        if opt.live {
            epoch.elapsed().as_secs_f64() * 1000.
        } else {
            logical
        }
    };
    let mut due = 0.;
    let mut origin = 0.;
    let mut last_count = 0;
    let mut discarded = Vec::new();
    let mut mismatches = 0usize;
    let mut independent = (gpu.capturing() && opt.smooth())
        .then(|| Gpu::new(None, gpu.scale, true, true))
        .transpose()?;
    let mut independent_differences = 0usize;
    for (index, step) in steps.iter().enumerate() {
        let Some(turns) = &step.input else {
            if opt.live {
                wait_until(epoch, due, stop).await?;
            }
            if tracks.deadline().is_some() || frames.len() != last_count {
                return Err("animation continued during final hold".into());
            }
            opt.event("milestone", json!({"name":step.name,"ms":clock(due)}))?;
            break;
        };
        let mut semantic = true;
        let mut source = None;
        let mut reference_source = None;
        let mut column = None;
        let mut next_input = due;
        let mut tick = due;
        loop {
            if opt.live {
                wait_until(epoch, tick, stop).await?;
            }
            if stop.is_cancelled() {
                return Err("stop requested".into());
            }
            let start = clock(tick);
            if !semantic && start >= next_input {
                break;
            }
            if let Some(timer) = &costs {
                timer.begin();
            }
            if semantic {
                let blocks = graphics::blocks(turns, gpu.geometry);
                let rule = if opt.conversation() {
                    conversation::divider(turns)
                } else {
                    turns.len() == 2 && (index == 0 || turns.iter().any(|t| t.readings.is_some()))
                };
                let prepared = gpu.prepare(blocks, rule)?;
                if let Some(reference) = &mut independent {
                    reference_source =
                        Some(reference.prepare(graphics::blocks(turns, reference.geometry), rule)?);
                }
                tracks.change(
                    turns,
                    [prepared.turn_ink(0), prepared.turn_ink(1)],
                    prepared.canonical_exception(),
                );
                if opt.registering() {
                    tracks.register(step.name)?;
                }
                if let Some(deadlines) = step.expires_ms.filter(|_| !prepared.canonical_exception())
                {
                    tracks.set_expirations(deadlines.map(|t| t.map(|ms| origin + ms as f64)));
                }
                source = Some(prepared);
            }
            let src = source.as_ref().unwrap();
            let sample = clock(tick);
            let pose = tracks.sample(sample);
            let frame = gpu.renderer.compose_turns(src, pose.shifts, pose.alpha)?;
            if let Some(timer) = &costs {
                timer.end();
            }
            if !semantic {
                gpu.counts.pose_draws += 1;
            }
            gpu.ready(semantic, stop).await?;
            let cost = costs.as_ref().map(Costs::finish).transpose()?;
            let ready = clock(tick);
            if !gpu.renderer.scroll_frame_is_pending(&frame) {
                return Err("comparison frame superseded before publication".into());
            }
            if !semantic {
                let superseded = ready >= next_input;
                if superseded || tracks.deadline().is_some_and(|t| sample < t && t <= ready) {
                    discarded.push(json!({"step":step.name,"sample_ms":sample,"ready_ms":ready,
                        "superseded":superseded,"cost":cost}));
                    if superseded {
                        break;
                    }
                    tick = ready;
                    continue;
                }
            }
            let submit = clock(tick);
            if let Some(v) = live.as_mut() {
                v.text.submit_frame(&frame)?;
                gpu.counts.openvr_submits += 1;
            } else {
                gpu.counts.controlled_publications += 1;
            }
            let at = clock(tick);
            gpu.renderer.commit_scroll_frame(&frame);
            tracks.accept(pose, at);
            let end = tracks.deadline();
            if let Some(v) = live.as_mut() {
                gpu.renderer.flush_submitted_frame();
                if semantic {
                    v.text.set_overlay_visible(!turns.is_empty())?;
                    if index == 0 {
                        v.check_geometry(gpu)?;
                    }
                }
            }
            if semantic {
                if index == 0 {
                    origin = at;
                }
                next_input = if opt.conversation() {
                    origin + steps[index + 1].ms as f64
                } else {
                    at + (steps[index + 1].ms - step.ms) as f64
                };
                opt.event("milestone", json!({"name":step.name,"ms":at}))?;
            } else {
                gpu.counts.pose_publications += 1;
            }
            let settled = end.is_none() && !tracks.expiring(sample);
            if settled && (pose.shifts != [0.; 2] || pose.alpha != [1.; 2]) {
                return Err(format!("{} settled at a noncanonical pose", step.name).into());
            }
            let mut item = json!({"step":step.name,"semantic":semantic,"sample_ms":sample,"published_ms":at,
                "shift_px":pose.shifts,"alpha":pose.alpha,"deadline_ms":end,"cost":cost,
                "submit_us":opt.live.then_some((at-submit)*1000.),
                "generation":src.generation(),"ink":[src.turn_ink(0),src.turn_ink(1)]});
            if gpu.capturing() {
                if semantic {
                    column = Some(gpu.capture_column(src)?);
                }
                let pixels = gpu.pixels(&frame)?;
                if semantic {
                    let layout = &frame.layout().visible_blocks;
                    let previous = steps[..index]
                        .last()
                        .and_then(|s| s.input.as_deref())
                        .unwrap_or_default();
                    super::oracle::check_layout(gpu.geometry, gpu.scale, previous, turns, layout)?;
                    let reading_step = match step.name {
                        "guide-push" => Some("full-up"),
                        "guide-ready" => Some("guide-ready"),
                        "revision" => Some("text-revision"),
                        "promotion" => Some("promoted"),
                        _ => None,
                    };
                    if let Some(name) = reading_step {
                        super::reading_expect::milestone(name, turns, layout)?;
                    }
                    if (step.name == "furigana" && layout[1].reading_lines.is_empty())
                        || (step.name == "reply" && !layout[1].reading_lines.is_empty())
                    {
                        return Err(format!(
                            "{}: unexpected visible turns or reading state",
                            step.name
                        )
                        .into());
                    }
                    item["layout"] = graphics::layout(&frame);
                }
                let (validation, comparison) = gpu.validate_turns(
                    &frame,
                    column.as_ref().unwrap(),
                    pose.shifts,
                    pose.alpha,
                    &pixels,
                )?;
                if comparison.differing_channels != 0 {
                    mismatches += comparison.differing_channels;
                    item["compact_difference"] = json!(comparison);
                }
                if let Some(reference) = &mut independent {
                    let original = reference.renderer.compose_turns(
                        reference_source.as_ref().unwrap(),
                        pose.shifts,
                        pose.alpha,
                    )?;
                    reference.ready(semantic, stop).await?;
                    reference.renderer.commit_scroll_frame(&original);
                    let full = reference.pixels(&original)?;
                    let delta = gpu.compare_output(&frame, &full, None)?;
                    independent_differences += delta.differing_channels;
                    item["independent"] = json!(delta);
                }
                item["ink_pixels"] = validation["visible_ink"].clone();
                item["max_difference"] = validation["max_filter_difference"].clone();
                item["compact_bytes"] =
                    validation["source_oracle"]["compact_compared_bytes"].clone();
                if turns.is_empty() && pixels.iter().any(|&b| b != 0) {
                    return Err("comparison clear retained pixels".into());
                }
                if settled {
                    let path = opt.out.join(format!("{}.png", step.name));
                    graphics::save_pixels(
                        &path,
                        &pixels,
                        WIDTH,
                        gpu.geometry.height,
                        graphics::STRIDE,
                    )?;
                }
            }
            if index == 0 || frames.len() == 1 || step.name == "fresh" {
                gpu.ledger(Some(&frame), step.name)?;
            }
            frames.push(item);
            if step.name == "fresh" && semantic {
                last_count = frames.len();
            }
            let previous = if semantic { at } else { sample };
            let Some(next) = tracks.next_tick(previous, period) else {
                break;
            };
            tick = next;
            if tick >= next_input {
                break;
            }
            semantic = false;
        }
        due = next_input;
    }
    report["discarded"] = Value::Array(discarded);
    if gpu.capturing() {
        report["compact_mismatched_channels"] = json!(mismatches);
        if independent.is_some() {
            report["independent_mismatched_channels"] = json!(independent_differences);
            report["matches_original"] = json!(independent_differences == 0);
        }
        if mismatches != 0 {
            return Err(format!(
                "{mismatches} compact channels differ from the full composition reference"
            )
            .into());
        }
        if independent_differences != 0 {
            return Err(format!(
                "{independent_differences} channels differ from the independent renderer"
            )
            .into());
        }
    }
    Ok(())
}

pub(super) async fn wait_until(
    epoch: Instant,
    due: f64,
    stop: &ReadinessCancellation,
) -> Result<()> {
    let target = epoch + Duration::from_secs_f64(due / 1000.);
    while Instant::now() < target {
        if stop.is_cancelled() {
            return Err("stop requested".into());
        }
        tokio::time::sleep_until(target.min(Instant::now() + Duration::from_millis(25))).await;
    }
    Ok(())
}
