#[cfg(windows)]
mod compact_oracle;
#[cfg(windows)]
mod comparison;
#[cfg(windows)]
mod content;
#[cfg(windows)]
mod conversation;
#[cfg(windows)]
mod costs;
#[cfg(windows)]
mod difference;
#[cfg(all(test, windows))]
mod exceptional_tests;
#[cfg(windows)]
mod graphics;
#[cfg(windows)]
mod live;
mod model;
#[cfg(windows)]
mod oracle;
#[cfg(all(test, windows))]
mod quality_tests;
mod reading_cases;
#[cfg(windows)]
mod reading_expect;
#[cfg(all(test, windows))]
mod reading_tests;
#[cfg(windows)]
mod run;
#[cfg(windows)]
mod tracks;
#[cfg(windows)]
use run::Run;
#[cfg(all(test, windows))]
mod reference_tests;
#[cfg(all(test, windows))]
mod scheduler_tests;
#[cfg(all(test, windows))]
mod scroll_graphics_tests;
use model::*;
use puripuly_heart_overlay::basic_scroll::CaptionOutput;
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
        let id = id.ok_or("missing case")?;
        let variant = variant.ok_or("missing variant")?;
        let opt = Self {
            id,
            variant,
            out: out.ok_or("missing --output")?.into(),
            live,
        };
        let supported = match opt.variant.as_str() {
            "off" | "scroll" => opt.comparison() || CASES.iter().any(|c| c.0 == opt.id),
            "smooth-bounded" | "smooth-wide-max" => opt.comparison(),
            _ => false,
        };
        if !supported
            || (live && opt.id == "costs")
            || (opt.registering() && (!live || !opt.smooth()))
        {
            return Err("unknown case or unsupported variant".into());
        }
        Ok(opt)
    }
    fn smooth(&self) -> bool {
        matches!(self.variant.as_str(), "smooth-bounded" | "smooth-wide-max")
    }
    fn output(&self) -> CaptionOutput {
        match self.variant.as_str() {
            "smooth-wide-max" => CaptionOutput::WideMax,
            _ => CaptionOutput::Half,
        }
    }
    fn registering(&self) -> bool {
        matches!(
            self.id.as_str(),
            "register" | "register-large" | "optics" | "optics-large"
        )
    }
    fn conversation(&self) -> bool {
        self.registering()
            || self.id == "density-costs"
            || matches!(
                self.id.strip_suffix("-costs").unwrap_or(&self.id),
                "conversation" | "daily" | "stress"
            )
    }
    fn comparison(&self) -> bool {
        self.conversation() || matches!(self.id.as_str(), "compare" | "compare-large" | "costs")
    }
    fn measuring(&self) -> bool {
        self.id == "costs" || self.id.ends_with("-costs")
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
    let compare = opt.comparison();
    let scale = if opt.id == "large" || opt.id.ends_with("-large") {
        1.2
    } else {
        1.
    };
    let mut report = if compare {
        json!({"motion_contract":comparison::CONTRACT,"presentation_contract":PRESENTATION})
    } else {
        json!({"motion_contract":CONTRACT,"presentation_contract":PRESENTATION,"duration_ms":DURATION})
    };
    report["presentation_contract"] = json!(match opt.variant.as_str() {
        "smooth-bounded" => "bounded-intermediate-v1",
        "smooth-wide-max" => "bounded-wide-max-v1",
        _ => PRESENTATION,
    });
    if opt.registering() {
        report["motion_contract"] = json!("fixed-registration-poses-v1");
    }
    opt.event("case_started", report.clone())?;
    report["schema_version"] = json!(1);
    report["case"] = json!(opt.id);
    report["variant"] = json!(opt.variant);
    report["mode"] = json!(opt.mode());
    report["physical_observed"] = json!(false);
    report["evidence_limitations"] = if compare {
        json!([
            "Synthetic comparison, not a qualified wearer session or application workload.",
            "Source pixels and timestamps do not establish physical presentation."
        ])
    } else {
        describe()["evidence_limitations"].take()
    };
    report["executed_binary"] = json!(std::env::current_exe()?
        .file_name()
        .unwrap_or_default()
        .to_string_lossy());
    if !opt.measuring() && (!opt.live || !compare) {
        report["pixel_proof_contract"] = json!(if opt.output() == CaptionOutput::WideMax {
            "viewport-and-output-area-oracle-v1"
        } else {
            PIXEL_PROOF
        });
    }
    report["readings_contract"] = json!(reading_cases::CONTRACT);
    let mut live = None;
    let outcome:Result<()>=async{
        if stop.is_cancelled(){return Err("stop requested".into());}
        if opt.live {
            live = Some(Live::new(scale, opt.output())?);
        }
        let period=Duration::from_secs_f64(1./live.as_ref().map_or(90.,|l|f64::from(l.hz)));
        let adapter=live.as_ref().map(|l|l.text.output_adapter());
        let mut gpu=Gpu::for_trial(adapter.as_ref(),scale,opt)?;
        let g=gpu.geometry;
        report["geometry"]=json!({"viewport":[WIDTH,g.height],"submitted_texture":gpu.output.size(g.height),"full_uv":[0,0,1,1],"ink_capacity_rows":g.ink_rows(),"pitch_px":g.pitch,"top_px":g.top,"calibration":scale,"raster_scale":0.75,"expected_world_width_m":1.0667*scale,"expected_world_height_m":1.0667*scale*g.height as f32/WIDTH as f32});
        if compare {
            report["geometry"]["texel_aspect"] = json!(gpu.output.texel_aspect());
        }
        report["geometry"]["ordinary_block_height_px"] = json!(oracle::ordinary_block_height(scale));
        report["producer"]=json!({"backend":gpu.renderer.presentation_backend(),"adapter":gpu.renderer.adapter_identity(),"source":"production CaptionRenderer, shared ScrollScene, ordinary D3D11"});
        if compare {
            let result = comparison::play(opt, &mut gpu, &mut live, &stop, &mut report).await;
            report["allocations"] = gpu.allocations;
            report["counters"] = json!(gpu.counts);
            return result;
        }
        let steps = steps(&opt.id);
        report["curve"] = json!([0.215,0.61,0.355,1.0]);
        report["input_steps"] = json!(steps);
        let mut run=Run::new(opt,gpu,&mut live,period,stop.clone());
        let cue = run.play_cue().await;
        report["cue"] = std::mem::take(&mut run.cue);
        cue?;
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
