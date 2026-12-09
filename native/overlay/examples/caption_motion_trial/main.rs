#[cfg(windows)]
mod content;
#[cfg(windows)]
mod difference;
#[cfg(all(test, windows))]
mod exceptional_tests;
#[cfg(windows)]
mod graphics;
#[cfg(windows)]
mod live;
mod model;
mod reading_cases;
#[cfg(windows)]
mod reading_expect;
#[cfg(all(test, windows))]
mod reading_tests;
#[cfg(windows)]
mod oracle;
#[cfg(all(test, windows))]
mod quality_tests;
#[cfg(windows)]
mod run;
#[cfg(windows)]
use run::Run;
#[cfg(all(test, windows))]
mod reference_tests;
#[cfg(all(test, windows))]
mod scheduler_tests;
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
        json!({"motion_contract":CONTRACT,"presentation_contract":PRESENTATION,"duration_ms":DURATION}),
    )?;
    let mut report = json!({"schema_version":1,"motion_contract":CONTRACT,"presentation_contract":PRESENTATION,"duration_ms":DURATION,"case":opt.id,"variant":opt.variant,"mode":opt.mode(),"curve":[0.215,0.61,0.355,1.0],"input_steps":steps,"physical_observed":false,"evidence_limitations":describe()["evidence_limitations"],"executed_binary":std::env::current_exe()?.file_name().unwrap_or_default().to_string_lossy()});
    report["pixel_proof_contract"] = json!(PIXEL_PROOF);
    report["readings_contract"] = json!(reading_cases::CONTRACT);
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
            opt.live.then(||cue.front.as_ref().unwrap().frame.d3d11_texture().unwrap().clone())
        };
        let gpu=Gpu::new(adapter.as_ref(),scale,opt.variant=="scroll",!opt.live)?;
        let g=gpu.geometry;
        report["geometry"]=json!({"viewport":[WIDTH,g.height],"submitted_texture":[WIDTH,g.height],"full_uv":[0,0,1,1],"ink_capacity_rows":g.ink_rows(),"pitch_px":g.pitch,"top_px":g.top,"calibration":scale,"raster_scale":0.75,"expected_world_width_m":1.0667*scale,"expected_world_height_m":1.0667*scale*g.height as f32/WIDTH as f32});
        report["geometry"]["ordinary_block_height_px"] = json!(oracle::ordinary_block_height(scale));
        report["producer"]=json!({"backend":gpu.renderer.presentation_backend(),"adapter":gpu.renderer.adapter_identity(),"source":"production CaptionRenderer, shared ScrollScene, ordinary D3D11"});
        let mut run=Run::new(opt,gpu,&mut live,period,stop.clone());
        run.held_cue=held_cue;
        if run.held_cue.is_some() { run.gpu.ledger(None,run.held_cue.as_ref(),"initial_with_held_cue")?; }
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
