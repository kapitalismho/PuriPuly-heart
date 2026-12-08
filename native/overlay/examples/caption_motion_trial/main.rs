#[cfg(windows)]
mod graphics;
#[cfg(windows)]
mod live;
mod model;
#[cfg(all(test, windows))]
mod reference_tests;
#[cfg(all(test, windows))]
mod scroll_graphics_tests;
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
    puripuly_heart_overlay::{basic_scroll::ScrollScene, ReadinessCancellation},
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
    fixed_pixels: Option<Vec<u8>>,
    epoch: Instant,
}
#[cfg(windows)]
impl Run<'_> {
    async fn input(&mut self, turns: &[Turn], now: Instant) -> Result<Value> {
        let g = self.gpu.geometry;
        let blocks = graphics::blocks(turns, g);
        let next = self.scene.prepare(&blocks, g, self.gpu.scroll);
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
                let new_pose = f64::from(new_y) + next.shift;
                if (pose - new_pose).abs() > 0.000001 {
                    return Err(format!("survivor {} jumps: {pose} -> {new_pose}", t.id).into());
                }
                old = Some((self.gpu.crop(&self.scene)?, pose, t.id));
            }
        }
        self.prepared += 1;
        self.trace.push(json!({"ms":(now-self.epoch).as_millis(),"prepared_generation":self.prepared,"prior_requested_row":self.scene.requested_row,"band_origin":next.origin,"requested_row":next.requested_row,"phase_shift":next.shift}));
        self.gpu
            .prepare(
                blocks,
                &next,
                self.opt.id == "divider" && turns.len() == 2,
                &self.stop,
            )
            .await?;
        if let Some(l) = self.live.as_mut() {
            l.submit(&mut self.gpu, !turns.is_empty(), next.requested_row)?;
        } else {
            self.gpu.counts.controlled_publications += 1;
        }
        if self.gpu.scroll
            && (self.published == 0 || self.scene.requested_row != next.requested_row)
        {
            self.gpu.counts.bounds_requests += 1;
        }
        self.scene = next;
        self.scene.published(
            if self.opt.live { Instant::now() } else { now },
            self.period,
        );
        self.published = self.prepared;
        self.turns = turns.to_vec();
        self.trace.push(json!({"ms":(now-self.epoch).as_millis(),"publication_succeeded":self.published,"requested_row":self.scene.requested_row}));
        if let Some((old, pose, id)) = old {
            let current = self.gpu.crop(&self.scene)?;
            let row = WIDTH as usize * 4;
            let y0 = (pose + 4.).ceil().clamp(0., f64::from(g.height)) as usize;
            let y1 = (pose + f64::from(g.pitch) - 32.)
                .floor()
                .clamp(0., f64::from(g.height)) as usize;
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
            return Ok(
                json!({"id":id,"same_pose_rows":pose,"compared_bytes":before.len(),"ink":before.chunks_exact(4).filter(|p|p[3]!=0).count()}),
            );
        }
        Ok(Value::Null)
    }
    fn tick(&mut self, now: Instant) -> Result<()> {
        if self.scene.next_due.is_some_and(|t| t <= now) {
            if let Some(y) = self.scene.sample(now, self.period) {
                if let Some(l) = self.live.as_mut() {
                    l.bounds(&mut self.gpu, y)?;
                }
                self.gpu.counts.bounds_requests += 1;
                self.trace.push(json!({"ms":(now-self.epoch).as_secs_f64()*1000.,"requested_row":y,"phase_shift":self.scene.shift,"published_generation":self.published}));
            }
        }
        Ok(())
    }
    fn observe(&mut self, name: &str) -> Result<Value> {
        let g = self.gpu.geometry;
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
    async fn play(&mut self, steps: &[Step]) -> Result<()> {
        let id = CASES.iter().find(|c| c.0 == self.opt.id).unwrap().0;
        let label = if self.gpu.scroll {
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
        self.cue = json!({"case_label":id,"variant_label":label,"live_hold_ms":2000,"validation":obs,"layout":self.gpu.layout(),"publication_trace":std::mem::take(&mut self.trace),"counters":self.gpu.counts});
        if self.opt.live {
            let deadline = Instant::now() + Duration::from_secs(2);
            while Instant::now() < deadline {
                if self.stop.is_cancelled() {
                    return Err("stop requested".into());
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
        self.scene.cancel_motion();
        self.turns.clear();
        self.gpu.counts = Default::default();
        self.opt.event(
            "milestone",
            json!({"name":"cue_complete","outside_case_timing":true}),
        )?;
        self.epoch = Instant::now();
        let mut clock = self.epoch;
        for step in steps {
            let due = self.epoch + Duration::from_millis(step.ms);
            loop {
                if self.stop.is_cancelled() {
                    return Err("stop requested".into());
                }
                if self.opt.live {
                    clock = Instant::now();
                }
                self.tick(clock)?;
                if clock >= due {
                    break;
                }
                let next = self.scene.next_due.map_or(due, |t| t.min(due));
                if self.opt.live {
                    tokio::time::sleep_until(next.min(clock + Duration::from_millis(25))).await;
                } else {
                    clock = next;
                }
            }
            let pose = if let Some(turns) = &step.input {
                self.input(turns, clock).await?
            } else {
                Value::Null
            };
            let obs = self.observe(step.name)?;
            let elapsed = (clock - self.epoch).as_secs_f64() * 1000.;
            self.milestones.push(json!({"name":step.name,"ms":elapsed,"shift_px":self.scene.shift,"phase_origin_ms":self.scene.started.map(|t|(t-self.epoch).as_secs_f64()*1000.),"slots":self.turns,"requested_y":self.scene.requested_row,"layout":self.gpu.layout(),"published_generation":self.published,"survivor":pose,"validation":obs,"counts":self.gpu.counts}));
            self.opt.event("milestone",json!({"name":step.name,"ms":elapsed,"shift_px":self.scene.shift,"requested_y":self.scene.requested_row}))?;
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
        let gpu=Gpu::new(live.as_ref().map(|l|l.text.output_adapter()).as_ref(),scale,opt.variant=="scroll",!opt.live)?;
        let g=gpu.geometry;let rows=if gpu.scroll{g.atlas_rows()}else{g.height};
        report["geometry"]=json!({"viewport":[WIDTH,g.height],"submitted_texture":[WIDTH,rows],"pitch_px":g.pitch,"calibration":scale,"raster_scale":0.75,"expected_world_width_m":1.0667*scale,"expected_world_height_m":1.0667*scale*g.height as f32/WIDTH as f32,"fixed_backing":"all UI presets <=1.2; larger custom geometry can resize only on recalibration"});
        report["producer"]=json!({"backend":gpu.renderer.presentation_backend(),"adapter":gpu.renderer.adapter_identity(),"source":"production CaptionRenderer, shared ScrollScene, ordinary D3D11"});
        let period=Duration::from_secs_f64(1./live.as_ref().map_or(90.,|l|f64::from(l.hz)));
        let mut run=Run{opt,gpu,live:&mut live,scene:ScrollScene::default(),turns:vec![],period,stop:stop.clone(),prepared:0,published:0,trace:vec![],milestones:vec![],cue:Value::Null,fixed_pixels:None,epoch:Instant::now()};
        let result=run.play(&steps).await;report["cue"]=run.cue;report["allocations"]=run.gpu.allocations;report["counters"]=json!(run.gpu.counts);report["milestones"]=json!(run.milestones);report["publication_trace"]=json!(run.trace);result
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
