#[cfg(all(test, windows))]
mod exceptional_tests;
#[cfg(windows)]
mod graphics;
#[cfg(windows)]
mod live;
mod model;
#[cfg(all(test, windows))]
mod reference_tests;
#[cfg(all(test, windows))]
mod scroll_graphics_tests;
#[cfg(all(test, windows))]
mod scheduler_tests;
use model::*;
use serde_json::{json, Value};
use std::{
    io::{BufRead, Write},
    path::PathBuf,
    time::Duration,
};
use tokio::time::Instant;
#[cfg(windows)]
use {
    graphics::Gpu,
    live::Live,
    puripuly_heart_overlay::{
        basic_scroll::ScrollScene, OverlayFrameSubmitter, ReadinessCancellation,
    },
};
type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;
struct Options {
    id: String,
    variant: String,
    out: PathBuf,
    live: bool,
}
impl Options {
    fn parse(args: Vec<String>) -> Result<Self> {
        let (mut id, mut variant, mut out, mut live) = (None, None, None, false);
        let mut it = args.into_iter();
        while let Some(key) = it.next() {
            let dest = match key.as_str() {
                "--case" => &mut id,
                "--variant" => &mut variant,
                "--output" => &mut out,
                "--live" if !live => {
                    live = true;
                    continue;
                }
                _ => return Err(format!("unknown or duplicate option {key}").into()),
            };
            if dest.is_some() {
                return Err(format!("duplicate {key}").into());
            }
            *dest = Some(
                it.next()
                    .filter(|v| !v.is_empty() && !v.starts_with("--"))
                    .ok_or("missing option value")?,
            );
        }
        Ok(Self {
            id: id
                .filter(|s| CASES.iter().any(|c| c.0 == s))
                .ok_or("unknown/missing case")?,
            variant: variant
                .filter(|s| s == "off" || s == "scroll")
                .ok_or("unsupported variant; use production probe for slide")?,
            out: out.ok_or("missing --output")?.into(),
            live,
        })
    }
    fn mode(&self) -> &str {
        if self.live {
            "live"
        } else {
            "offline"
        }
    }
    fn event(&self, event: &str, mut v: Value) -> Result<()> {
        v["event"] = json!(event);
        v["case"] = json!(self.id);
        v["variant"] = json!(self.variant);
        v["mode"] = json!(self.mode());
        let mut out = std::io::stdout().lock();
        writeln!(out, "{v}")?;
        out.flush()?;
        Ok(())
    }
}
#[cfg(windows)]
#[derive(Clone, Copy)]
struct Publication {
    name: &'static str,
    generation: u32,
    nominal_ms: u64,
    at: Instant,
}
#[cfg(windows)]
struct Run<'a> {
    opt: &'a Options,
    gpu: Gpu,
    live: &'a mut Option<Live>,
    scene: ScrollScene,
    turns: Vec<Turn>,
    period: Duration,
    stop: ReadinessCancellation,
    prepared: u32,
    published: u32,
    trace: Vec<Value>,
    milestones: Vec<Value>,
    cue: Value,
    held_cue: Option<windows::Win32::Graphics::Direct3D11::ID3D11Texture2D>,
    fixed_pixels: Option<Vec<u8>>,
    moving_survivor: Option<(&'static str, i32)>,
    publications: Vec<Publication>,
    epoch: Instant,
}
#[cfg(windows)]
impl Run<'_> {
    fn new<'a>(
        opt: &'a Options,
        gpu: Gpu,
        live: &'a mut Option<Live>,
        period: Duration,
        stop: ReadinessCancellation,
    ) -> Run<'a> {
        Run {
            opt,
            gpu,
            live,
            period,
            stop,
            scene: Default::default(),
            turns: vec![],
            prepared: 0,
            published: 0,
            trace: vec![],
            milestones: vec![],
            cue: Value::Null,
            fixed_pixels: None,
            moving_survivor: None,
            held_cue: None,
            publications: Vec::new(),
            epoch: Instant::now(),
        }
    }
    fn clock(&self, logical: Instant) -> Instant {
        if self.opt.live {
            Instant::now()
        } else {
            logical
        }
    }
    fn ms(&self, at: Instant) -> f64 {
        (at - self.epoch).as_secs_f64() * 1000.
    }
    async fn input(&mut self, turns: &[Turn], now: Instant) -> Result<(Instant, Value)> {
        let g = self.gpu.geometry;
        let blocks = graphics::blocks(turns, g);
        let mut next = self.scene.prepare(&blocks, g, self.gpu.scroll);
        let survivor = turns.iter().enumerate().find_map(|(i, turn)| {
            let old = self
                .turns
                .iter()
                .position(|t| t.id == turn.id && t.peer == turn.peer)?;
            let from = g.anchor(self.turns.len(), old, turn.peer).1;
            let to = g.anchor(turns.len(), i, turn.peer).1;
            (from != to || self.moving_survivor == Some((turn.id, from))).then_some((turn.id, to))
        });
        let mut old = None;
        if !self.opt.live && self.gpu.scroll && self.published > 0 {
            if let Some((old_index, t)) = self
                .turns
                .iter()
                .enumerate()
                .find(|(_, t)| turns.contains(t))
            {
                let new_index = turns.iter().position(|x| x == t).unwrap();
                let (_, old_y) = g.anchor(self.turns.len(), old_index, t.peer);
                let (_, new_y) = g.anchor(turns.len(), new_index, t.peer);
                let pose = f64::from(old_y) + self.scene.shift;
                let (top, bottom) = self
                    .gpu
                    .frame
                    .turn_ink(old_index)
                    .ok_or("missing survivor ink")?;
                if bottom - top <= g.ink_rows() as i32 {
                    let pixels = if self.gpu.frame.canonical_exception() {
                        self.gpu.integer_turn_view(old_index, 0)?
                    } else {
                        self.gpu.crop(&self.scene)?
                    };
                    old = Some((
                        pixels,
                        pose,
                        t.id,
                        f64::from(top) + self.scene.shift,
                        f64::from(bottom) + self.scene.shift,
                        new_y,
                    ));
                }
            }
        }
        let previous_atlas =
            if !self.opt.live && self.gpu.scroll && self.scene.requested_row.fract() != 0. {
                self.gpu.frame.d3d11_texture().cloned()
            } else {
                None
            };
        self.prepared += 1;
        self.gpu
            .prepare(
                blocks,
                &mut next,
                self.opt.id == "divider" && turns.len() == 2,
                &self.stop,
            )
            .await?;
        if self.stop.is_cancelled() {
            return Err("stop requested".into());
        }
        self.trace.push(json!({"event_kind":"preparation","ms":self.ms(now),"prepared_generation":self.prepared,"texture_buffer":next.buffer,"prior_requested_row":self.scene.requested_row,"band_origin":next.origin,"requested_row":next.requested_row,"phase_shift":next.shift}));
        let alignment = next.align_old_crop(&mut self.scene, |_, row| -> Result<()> {
            if let Some(l) = self.live.as_mut() {
                l.bounds(&mut self.gpu, row)?;
            }
            Ok(())
        })?;
        let aligned_at = alignment.map(|_| self.clock(now));
        if let Some(l) = self.live.as_mut() {
            l.submit(&mut self.gpu)?;
        } else {
            self.gpu.counts.controlled_publications += 1;
        }
        let published_at = self.clock(now);
        let prior_origin = next.started;
        next.published(published_at, self.period);
        let initial_bounds = self.gpu.scroll && self.published == 0;
        let bounds_requested = self.gpu.scroll
            && (initial_bounds || alignment.is_some() || self.scene.requested_row != next.requested_row);
        if bounds_requested && alignment.is_none() {
            if let Some(l) = self.live.as_mut() {
                l.bounds(&mut self.gpu, next.requested_row)?;
            }
        }
        let requested_at = bounds_requested.then(|| self.ms(aligned_at.unwrap_or_else(||self.clock(now))));
        if let Some(l) = self.live.as_mut() {
            l.text.set_overlay_visible(!turns.is_empty())?;
        }
        self.held_cue = None;
        if bounds_requested {
            self.gpu.counts.bounds_requests += 1;
        }
        self.scene = next;
        self.moving_survivor = survivor;
        self.published = self.prepared;
        self.turns = turns.to_vec();
        let old_crop_alignment = if let Some(a) = alignment {
            let mut record = json!({"before_row":a.before_row,"aligned_row":a.aligned_row,"delta_rows":a.delta_rows,"before_png":null,"aligned_png":null,"changed_pixels":null});
            if !self.opt.live {
                self.gpu.record_alignment(
                    &self.opt.out,
                    self.prepared,
                    previous_atlas.as_ref().ok_or("missing prior atlas")?,
                    a,
                    &mut record,
                )?;
            }
            record
        } else {
            Value::Null
        };
        let terminal = prior_origin.filter(|_| self.scene.started.is_none()).map(|t| self.ms(t + Duration::from_millis(DURATION)));
        self.trace.push(json!({"event_kind":"publication","input_ms":self.ms(now),"ms":self.ms(published_at),"phase_origin_ms":self.scene.started.map(|t|self.ms(t)),"terminal_deadline_ms":terminal,"requested_at_ms":requested_at,"publication_succeeded":self.published,"texture_buffer":self.scene.buffer,"requested_row":self.scene.requested_row,"phase_shift":self.scene.shift,"initial_bounds":initial_bounds,"bounds_requested":bounds_requested,"old_crop_alignment":old_crop_alignment}));
        if self.gpu.frame.canonical_exception() {
            return Ok((published_at, json!({"canonical_cut":true,"old_crop_alignment":old_crop_alignment})));
        }
        if let Some((old, pose, id, top, bottom, new_y)) = old {
            let new_pose = f64::from(new_y) + self.scene.shift;
            if (pose - new_pose).abs() > 0.000001 {
                return Err(format!("survivor {id} jumps: {pose} -> {new_pose}").into());
            }
            let current = self.gpu.crop(&self.scene)?;
            let row = WIDTH as usize * 4;
            let y0 = top.floor().clamp(0., f64::from(g.height)) as usize;
            let y1 = bottom.ceil().clamp(0., f64::from(g.height)) as usize;
            let window = y0 * row..y1.max(y0) * row;
            let before = &old[window.clone()];
            let after = &current[window];
            if before != after {
                graphics::save_pixels(&self.opt.out.join("continuity-before.png"), &old, g.height)?;
                graphics::save_pixels(
                    &self.opt.out.join("continuity-after.png"),
                    &current,
                    g.height,
                )?;
                let evidence = before
                    .chunks_exact(4)
                    .zip(after.chunks_exact(4))
                    .enumerate()
                    .filter(|(_, (a, b))| a != b)
                    .take(10)
                    .map(|(i, (a, b))| (i % WIDTH as usize, i / WIDTH as usize + y0, a, b))
                    .collect::<Vec<_>>();
                return Err(format!(
                    "surviving {id} glyph crop changed at pose {pose}, sample {evidence:?}"
                )
                .into());
            }
            return Ok((published_at, json!({"id":id,"same_pose_rows":pose,"compared_bytes":before.len(),"ink":before.chunks_exact(4).filter(|p|p[3]!=0).count()})));
        }
        Ok((published_at, Value::Null))
    }
    fn survivor_ink(&mut self, row: f64, shift: f64, id: &str) -> Result<Option<usize>> {
        if self.opt.live {
            return Ok(None);
        }
        let g = self.gpu.geometry;
        let index = self
            .turns
            .iter()
            .position(|t| t.id == id)
            .ok_or("missing surviving turn")?;
        let (top, bottom) = self
            .gpu
            .frame
            .turn_ink(index)
            .ok_or("missing surviving ink bounds")?;
        let start = (f64::from(top) + shift)
            .floor()
            .clamp(0., f64::from(g.height)) as usize;
        let end = (f64::from(bottom) + shift)
            .ceil()
            .clamp(0., f64::from(g.height)) as usize;
        let stride = WIDTH as usize * 4;
        let pixels = self.gpu.crop_at(row, shift)?;
        let ink = pixels[start * stride..end.max(start) * stride]
            .chunks_exact(4)
            .filter(|p| p[3] != 0)
            .count();
        Ok(Some(ink))
    }

    fn tick(&mut self, now: Instant) -> Result<()> {
        if self.scene.next_due.is_some_and(|t| t <= now) {
            let before_row = self.scene.requested_row;
            let before_shift = self.scene.shift;
            let origin = self.scene.started;
            if let Some(y) = self.scene.sample(now, self.period) {
                if let Some(l) = self.live.as_mut() {
                    l.bounds(&mut self.gpu, y)?;
                }
                let requested_at_ms = self.ms(self.clock(now));
                self.gpu.counts.bounds_requests += 1;
                let g = self.gpu.geometry;
                let period = g.period() as f64;
                let shift = self.scene.shift;
                let alias = self.scene.empty_alias(before_shift) || self.scene.empty_alias(shift);
                let wrap = !alias && (y - before_row).abs() > period / 2.;
                let mut event = json!({
                    "event_kind": if wrap {"seam_wrap"} else if alias {"empty_viewport_alias"} else {"bounds_tick"},
                    "ms":self.ms(now),"requested_at_ms":requested_at_ms,"terminal_deadline_ms":origin.filter(|_|self.scene.started.is_none()).map(|t|self.ms(t+Duration::from_millis(DURATION))),"before_row":before_row, "requested_row":y,
                    "before_shift_px":before_shift, "phase_shift":shift, "published_generation":self.published,
                    "period_rows":g.period()
                });
                if wrap {
                    let (id, anchor) = self
                        .moving_survivor
                        .ok_or("seam crossed without a surviving turn")?;
                    event["direction"] = json!(if y < before_row {
                        "increasing"
                    } else {
                        "decreasing"
                    });
                    event["survivor_id"] = json!(id);
                    event["survivor_anchor_px"] = json!(anchor);
                    event["before_survivor_ink"] =
                        json!(self.survivor_ink(before_row, before_shift, id)?);
                    event["after_survivor_ink"] = json!(self.survivor_ink(y, shift, id)?);
                }
                self.trace.push(event);
            } else if let Some(start) = origin.filter(|_| self.scene.started.is_none()) {
                self.trace.push(json!({
                    "event_kind":"settled_without_bounds","published_generation":self.published,
                    "ms":self.ms(now),"terminal_deadline_ms":self.ms(start+Duration::from_millis(DURATION)),
                    "phase_shift":self.scene.shift,"requested_row":self.scene.requested_row,"requested_at_ms":null
                }));
            }
        }
        Ok(())
    }
    fn observe(&mut self, name: &str) -> Result<Value> {
        let g = self.gpu.geometry;
        let expects_rule = self.gpu.scroll && self.opt.id == "divider" && self.turns.len() == 2;
        if self.gpu.frame.divider_texture().is_some() != expects_rule {
            return Err("independent divider does not match the current scene".into());
        }
        if let Some(l) = self.live.as_mut() {
            l.check_geometry(&self.gpu, self.scene.requested_row)?;
            return Ok(json!({"boundary":"OpenVR geometry/request only"}));
        }
        let pixels = self.gpu.crop(&self.scene)?;
        let ink = pixels.chunks_exact(4).filter(|p| p[3] != 0).count();
        if self.turns.is_empty() && ink != 0 {
            return Err("clear retained caption pixels".into());
        }
        if !self.turns.is_empty() && self.scene.shift == 0. && ink == 0 {
            return Err("rest crop missing caption".into());
        }
        let mut divider_box = None;
        if let Some(fixed) = self.gpu.divider()? {
            let mut b = [WIDTH, g.height, 0, 0];
            for (i, p) in fixed.chunks_exact(4).enumerate() {
                if p[3] != 0 {
                    let x = i as u32 % WIDTH;
                    let y = i as u32 / WIDTH;
                    b = [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)];
                }
            }
            if b[2].saturating_sub(b[0]) < 980
                || b[3].saturating_sub(b[1]) > 12
                || b[1].abs_diff(g.height / 2) > 10
            {
                return Err(format!("wrong fixed divider bounds {b:?}").into());
            }
            if let Some(prior) = &self.fixed_pixels {
                if prior != &fixed {
                    return Err("moving divider pixels".into());
                }
            } else {
                graphics::save_pixels(&self.opt.out.join("fixed-divider.png"), &fixed, g.height)?;
                self.fixed_pixels = Some(fixed);
            }
            divider_box = Some(b);
        }
        graphics::save_pixels(&self.opt.out.join(format!("{name}.png")), &pixels, g.height)?;
        Ok(
            json!({"boundary":"D3D11 canonical source and both integer neighbors of the requested viewport, not compositor filtering","exact_crop_bytes":pixels.len(),"visible_ink":ink,"fixed_divider_bbox":divider_box,"png":format!("{name}.png")}),
        )
    }
    async fn play_cue(&mut self) -> Result<()> {
        let id = CASES.iter().find(|c| c.0 == self.opt.id).unwrap().0;
        let label = if self.opt.variant == "scroll" {
            "SCROLL | Basic scroll 220 ms"
        } else {
            "OFF | no motion"
        };
        let cue = Turn {
            id: "cue",
            main: id,
            secondary: label,
            languages: ["en", "en"],
            peer: false,
        };
        self.input(&[cue], self.epoch).await?;
        let obs = self.observe("cue")?;
        self.cue = json!({"producer":"independent direct cue renderer","case_label":id,"variant_label":label,"live_hold_ms":2000,"validation":obs,"layout":self.gpu.layout(),"publication_trace":std::mem::take(&mut self.trace),"counters":self.gpu.counts,"allocations":self.gpu.allocations});
        if self.opt.live {
            let deadline = Instant::now() + Duration::from_secs(2);
            while Instant::now() < deadline {
                if self.stop.is_cancelled() {
                    return Err("stop requested".into());
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
        self.opt.event(
            "milestone",
            json!({"name":"cue_complete","outside_case_timing":true}),
        )?;
        Ok(())
    }
    async fn step(&mut self, step: &Step, logical: &mut Instant) -> Result<()> {
        let anchor = match step.after_publication {
            Some(name) => *self.publications.iter().rev().find(|p| p.name == name)
                .ok_or("missing successful schedule anchor")?,
            None => Publication { name: "", generation: 0, nominal_ms: 0, at: self.epoch },
        };
        let offset = step.ms.checked_sub(anchor.nominal_ms).ok_or("invalid schedule offset")?;
        let due = anchor.at + Duration::from_millis(offset);
        let arrival = loop {
            if self.stop.is_cancelled() {
                return Err("stop requested".into());
            }
            let now = self.clock(*logical);
            self.tick(now)?;
            if now >= due {
                break now;
            }
            let next = self.scene.next_due.map_or(due, |t| t.min(due));
            if self.opt.live {
                tokio::time::sleep_until(next.min(now + Duration::from_millis(25))).await;
            } else {
                *logical = next;
            }
        };
        let pose = if let Some(turns) = &step.input {
            let (at, pose) = self.input(turns, arrival).await?;
            self.publications.push(Publication { name: step.name, generation: self.published, nominal_ms: step.ms, at });
            pose
        } else {
            if offset >= DURATION && (self.scene.next_due.is_some() || self.scene.shift != 0.) {
                return Err(format!("{} did not settle by its publication-relative deadline", step.name).into());
            }
            Value::Null
        };
        let obs = self.observe(step.name)?;
        let elapsed = self.ms(self.clock(arrival));
        let frame = &self.gpu.frame;
        let ink_policy = json!({"required_rows":frame.required_ink_rows(),"capacity_rows":self.gpu.geometry.ink_rows(),"canonical_exception":frame.canonical_exception(),"direct_turns":frame.canonical_turns()});
        self.milestones.push(json!({"name":step.name,"ms":elapsed,"scheduled_ms":step.ms,"due_ms":self.ms(due),"anchor_generation":anchor.generation,"next_due_ms":self.scene.next_due.map(|t|self.ms(t)),"shift_px":self.scene.shift,"phase_origin_ms":self.scene.started.map(|t|self.ms(t)),"slots":self.turns,"requested_y":self.scene.requested_row,"layout":self.gpu.layout(),"published_generation":self.published,"survivor":pose,"ink_policy":ink_policy,"validation":obs,"counts":self.gpu.counts}));
        self.opt.event("milestone",json!({"name":step.name,"ms":elapsed,"shift_px":self.scene.shift,"requested_y":self.scene.requested_row}))?;
        Ok(())
    }
    async fn play(&mut self, steps: &[Step]) -> Result<()> {
        let id = self.opt.id.as_str();
        self.epoch = Instant::now();
        let mut clock = self.epoch;
        for step in steps {
            self.step(step, &mut clock).await?;
        }
        if self.gpu.scroll && id == "divider" {
            for (step, direction) in [
                ("seam-forward", "increasing"),
                ("seam-reverse", "decreasing"),
            ] {
                let generation = self
                    .milestones
                    .iter()
                    .find(|m| m["name"] == step)
                    .and_then(|m| m["published_generation"].as_u64())
                    .ok_or("missing seam generation")?;
                let visible_wrap = self.trace.iter().any(|e| {
                    e["event_kind"] == "seam_wrap"
                        && e["published_generation"] == generation
                        && e["direction"] == direction
                        && e["survivor_id"] == "D:1"
                        && e["phase_shift"].as_f64().is_some_and(|s| s != 0.)
                        && (self.opt.live
                            || ["before_survivor_ink", "after_survivor_ink"]
                                .iter()
                                .all(|k| e[*k].as_u64().unwrap_or(0) > 0))
                });
                if !visible_wrap {
                    return Err(format!("no in-motion {direction} seam sample in {step}").into());
                }
            }
        }
        if self.scene.next_due.is_some() {
            return Err("unfinished scroll at end of case".into());
        }
        Ok(())
    }
}
#[cfg(windows)]
async fn execute(opt: &Options) -> Result<bool> {
    let steps = steps(&opt.id);
    let scale = if opt.id == "large" { 1.2 } else { 1. };
    std::fs::create_dir_all(&opt.out)?;
    if std::fs::read_dir(&opt.out)?.next().is_some() {
        return Err("output directory must be empty".into());
    }
    let stop = ReadinessCancellation::default();
    let cancel = stop.clone();
    std::thread::spawn(move || {
        for s in std::io::stdin().lock().lines().map_while(|r| r.ok()) {
            if serde_json::from_str::<Value>(&s).ok() == Some(json!({"command":"stop"})) {
                cancel.cancel();
                break;
            }
        }
    });
    opt.event(
        "case_started",
        json!({"motion_contract":CONTRACT,"duration_ms":DURATION}),
    )?;
    let mut report = json!({"schema_version":1,"motion_contract":CONTRACT,"duration_ms":DURATION,"case":opt.id,"variant":opt.variant,"mode":opt.mode(),"curve":[0.215,0.61,0.355,1.0],"input_steps":steps,"physical_observed":false,"evidence_limitations":describe()["evidence_limitations"],"executed_binary":std::env::current_exe()?.file_name().unwrap_or_default().to_string_lossy()});
    let mut live = None;
    let outcome:Result<()>=async{
        if stop.is_cancelled(){return Err("stop requested".into());}if opt.live{live=Some(Live::new(scale)?);}
        let period=Duration::from_secs_f64(1./live.as_ref().map_or(90.,|l|f64::from(l.hz)));
        let adapter=live.as_ref().map(|l|l.text.output_adapter());
        let held_cue={
            let mut cue=Run::new(opt,Gpu::new(adapter.as_ref(),scale,false,!opt.live)?,&mut live,period,stop.clone());
            let result=cue.play_cue().await;
            report["cue"]=std::mem::take(&mut cue.cue);
            result?;
            opt.live.then(||cue.gpu.frame.d3d11_texture().unwrap().clone())
        };
        let gpu=Gpu::new(adapter.as_ref(),scale,opt.variant=="scroll",!opt.live)?;
        let g=gpu.geometry;let rows=if gpu.scroll{g.atlas_rows()}else{g.height};
        report["geometry"]=json!({"viewport":[WIDTH,g.height],"submitted_texture":[WIDTH,rows],"period_rows":g.period(),"physical_uv_guard_rows":if gpu.scroll{1}else{0},"ink_capacity_rows":g.ink_rows(),"pitch_px":g.pitch,"calibration":scale,"raster_scale":0.75,"expected_world_width_m":1.0667*scale,"expected_world_height_m":1.0667*scale*g.height as f32/WIDTH as f32,"fixed_backing":"all UI presets <=1.2; larger custom geometry can resize only on recalibration"});
        report["producer"]=json!({"backend":gpu.renderer.presentation_backend(),"adapter":gpu.renderer.adapter_identity(),"source":"production CaptionRenderer, shared ScrollScene, ordinary D3D11"});
        let mut run=Run::new(opt,gpu,&mut live,period,stop.clone());
        run.held_cue=held_cue;
        if run.held_cue.is_some() { run.gpu.account_retained_cue(); }
        let result=run.play(&steps).await;report["allocations"]=run.gpu.allocations;report["counters"]=json!(run.gpu.counts);report["milestones"]=json!(run.milestones);report["publication_trace"]=json!(run.trace);result
    }.await;
    let cleanup = live.as_mut().map_or(Ok(()), Live::cleanup);
    if let Some(l) = live {
        report["runtime"] = l.metadata;
    }
    let status = if stop.is_cancelled() {
        "aborted"
    } else if outcome.is_ok() && cleanup.is_ok() {
        "passed"
    } else {
        "failed"
    };
    report["status"] = json!(status);
    report["cleanup_complete"] = json!(cleanup.is_ok());
    report["error"] = json!(outcome.err().map(|e| e.to_string()));
    report["cleanup_error"] = json!(cleanup.err().map(|e| e.to_string()));
    std::fs::write(
        opt.out.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    opt.event("case_complete",json!({"status":status,"cleanup_complete":report["cleanup_complete"],"physical_observed":false,"error":report["error"]}))?;
    Ok(status == "passed")
}
fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args == ["--describe"] {
        println!("{}", describe());
        return;
    }
    let result = Options::parse(args).and_then(|opt| {
        #[cfg(windows)]
        {
            tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()?
                .block_on(execute(&opt))
        }
        #[cfg(not(windows))]
        {
            let _ = opt;
            Err("D3D11 trial requires Windows".into())
        }
    });
    match result {
        Ok(true) => (),
        Ok(false) => std::process::exit(1),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2)
        }
    }
}
