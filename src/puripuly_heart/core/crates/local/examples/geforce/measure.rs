use super::{Report, nvidia::Meter, window::Window};
use puripuly_local::gpu;
use puripuly_models::{Catalog, ModelsHandle, Package, Setup, Status};
use puripuly_network::HttpClients;
use serde_json::{Value, json};
use std::io::{self, Cursor};
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdout};
use tokio::time::timeout;

struct Worker {
    process: Child,
    lines: Lines<BufReader<ChildStdout>>,
}

impl Worker {
    fn start(root: &Path, cuda: Option<&Path>) -> io::Result<Self> {
        let folder = root.join("worker");
        let mut process =
            puripuly_local::speech_command(&folder.join("PuriPulyHeartASRWorker.exe"), cuda)
                .stderr(Stdio::null())
                .spawn()?;
        let lines = BufReader::new(process.stdout.take().unwrap()).lines();
        Ok(Self { process, lines })
    }

    async fn request(&mut self, order: Value, sound: &[f32]) -> io::Result<Value> {
        let input = self.process.stdin.as_mut().unwrap();
        let mut line = serde_json::to_vec(&order)?;
        line.push(b'\n');
        input.write_all(&line).await?;
        input.write_all(bytemuck::cast_slice(sound)).await?;
        loop {
            let reply = self
                .lines
                .next_line()
                .await?
                .ok_or(io::ErrorKind::UnexpectedEof)?;
            let value: Value = serde_json::from_str(&reply)?;
            if value.get("loading").is_none() {
                return Ok(value);
            }
        }
    }

    async fn close(mut self) -> io::Result<()> {
        drop(self.process.stdin.take());
        if !timeout(Duration::from_secs(5), self.process.wait())
            .await??
            .success()
        {
            return Err(io::Error::other("worker_exit"));
        }
        Ok(())
    }
}

fn clip(bytes: &[u8]) -> Vec<f32> {
    let mut reader = hound::WavReader::new(Cursor::new(bytes)).unwrap();
    reader
        .samples::<i16>()
        .map(|s| f32::from(s.unwrap()) / 32768.0)
        .collect()
}

async fn obtain(
    models: &ModelsHandle,
    package: Package,
    window: &Window,
    report: &Report,
) -> io::Result<puripuly_models::Installed> {
    let mut progress = models.watch();
    let label = match package {
        Package::QwenGpu => "Qwen3-ASR",
        Package::SpeechCuda => "Qwen3-ASR · CUDA",
        Package::LlamaCuda => "llama.cpp · CUDA",
        _ => unreachable!(),
    };
    window.show(label);
    report.event(json!({"download":label}))?;
    let get = models.obtain(package);
    tokio::pin!(get);
    loop {
        tokio::select! {
            ready = &mut get => return ready.map_err(|e| io::Error::other(e.code)),
            changed = progress.changed() => {
                changed.map_err(io::Error::other)?;
                if let Status::Downloading { percent } = progress.borrow().of(package).status {
                    window.show(&format!("{label}    {percent}%"));
                }
            }
        }
    }
}

struct Test<'a> {
    root: &'a Path,
    report: &'a Report,
    device: &'a str,
    model: &'a Path,
    clips: [Vec<f32>; 2],
}

impl Test<'_> {
    async fn block(&self, index: usize, cuda: Option<&Path>) -> io::Result<bool> {
        let report = self.report;
        let requested = if cuda.is_some() { "cuda" } else { "vulkan" };
        let start = report.ms();
        report.event(json!({"block":index,"requested":requested}))?;
        let mut worker = Worker::start(self.root, cuda)?;
        let ready = timeout(
            Duration::from_secs(300),
            worker.request(
                json!({"load":{
                    "model":self.model,"backend":requested,"device":self.device,"threads":2
                }}),
                &[],
            ),
        )
        .await??;
        let loaded = &ready["loaded"];
        let backend = loaded["backend"].as_str().unwrap_or_default();
        let matched = backend.to_ascii_lowercase().starts_with(requested)
            && loaded["device"]["device_id"] == self.device;
        report.event(json!({"block":index,"backend":backend,"matched":matched,"start_ms":start,
            "load_s":loaded["model_load_seconds"],"warmup_s":loaded["warmup_seconds"],"failure":ready["failed"]}))?;
        let mut ok = matched;
        if matched {
            for id in 0..8 {
                let n = (id + index / 2) % 2;
                let sound = &self.clips[n];
                let start = report.ms();
                let reply = timeout(
                    Duration::from_secs(30),
                    worker.request(
                        json!({"recognize":{
                            "id":id,"channel":"peer","language":"en","samples":sound.len()
                        }}),
                        sound,
                    ),
                )
                .await??;
                let heard = &reply["recognized"];
                let chars = heard["text"].as_str().map(|text| text.chars().count());
                ok &= chars.is_some_and(|count| count > 0);
                report.event(json!({"block":index,"trial":id,"clip":n,"start_ms":start,
                    "audio_s":sound.len() as f64/16000.0,"decode_s":heard["decode_seconds"],
                    "chars":chars,"failure":reply["failed"]}))?;
            }
        }
        worker.close().await?;
        Ok(ok)
    }
}

pub async fn run(
    root: &Path,
    data: &Path,
    window: &Window,
    report: &Report,
    chinese: bool,
) -> io::Result<&'static str> {
    let mut catalog = Catalog::default();
    catalog.items.retain(|p, _| super::PACKAGES.contains(p));
    let (models, _releases) = puripuly_models::start(Setup {
        clients: HttpClients::new(),
        data: data.to_owned(),
        locale: if chinese { "zh-CN" } else { "ko" }.to_owned(),
        catalog,
    });
    let mut tick = tokio::time::interval(Duration::from_millis(40));
    let result = {
        let work = compare(root, &models, window, report);
        tokio::pin!(work);
        loop {
            tokio::select! {
                done = &mut work => break done.map(|ok| if ok { "complete" } else { "incomplete" }),
                _ = tick.tick() => if let Some(stop) = window.pump() { break Ok(stop); }
            }
        }
    };
    window.show(if chinese {
        "正在清理…"
    } else {
        "정리 중…"
    });
    let close = models.close();
    tokio::pin!(close);
    loop {
        tokio::select! {
            _ = &mut close => return result,
            _ = tick.tick() => { let _ = window.pump(); }
        }
    }
}

fn select_gpu(
    devices: &[Value],
    driver_version: impl Fn(&str) -> Option<String>,
) -> Option<(&Value, Option<String>, bool, bool)> {
    devices
        .iter()
        .rev()
        .filter(|gpu| gpu["device_type"] == "gpu")
        .map(|gpu| {
            let name = gpu["description"].as_str().unwrap();
            let driver = driver_version(name);
            let unique = devices.iter().filter(|d| d["description"] == name).count() == 1;
            let speech = unique && gpu::supports_cuda(name, || driver.clone());
            let llama = unique && puripuly_gemma::supports_cuda(name, || driver.clone());
            (gpu, driver, speech, llama)
        })
        .max_by_key(|(gpu, _, speech, llama)| {
            let geforce = gpu["description"]
                .as_str()
                .unwrap()
                .starts_with("NVIDIA GeForce");
            (*speech, *llama, geforce)
        })
}

async fn compare(
    root: &Path,
    models: &ModelsHandle,
    window: &Window,
    report: &Report,
) -> io::Result<bool> {
    window.show("GPU …");
    let mut probe = Worker::start(root, None)?;
    let found = timeout(
        Duration::from_secs(60),
        probe.request(json!({"look":{}}), &[]),
    )
    .await??;
    probe.close().await?;
    let devices = found["gpus"]
        .as_array()
        .ok_or_else(|| io::Error::other("discovery_failed"))?;
    let (target, driver, eligible, llama_eligible) =
        select_gpu(devices, gpu::driver_version).ok_or_else(|| io::Error::other("no_gpu"))?;
    let name = target["description"].as_str().unwrap();
    let device = target["device_id"].as_str().unwrap();
    let meter = Meter::open(name);
    report.event(json!({"gpu":name,"driver":driver,"cuda_eligible":eligible,
        "llama_cuda_eligible":llama_eligible,
        "nvidia_driver":meter.as_ref().and_then(|m|m.driver.as_ref()),"nvml":meter.is_some(),
        "total_bytes":target["memory_total_bytes"]}))?;
    let model = obtain(models, Package::QwenGpu, window, report).await?;
    let cuda = if eligible {
        match obtain(models, Package::SpeechCuda, window, report).await {
            Ok(installed) => Some(installed.folder),
            Err(error) => {
                report.failure(&error, None)?;
                None
            }
        }
    } else {
        None
    };
    let test = Test {
        root,
        report,
        model: &model.files[0],
        device,
        clips: [
            clip(include_bytes!(
                "../../../../../../../protocol/recordings/sound/en-hello.wav"
            )),
            clip(include_bytes!(
                "../../../../../../../protocol/recordings/sound/en-long.wav"
            )),
        ],
    };
    let measure = async {
        let mut ok = cuda.is_some();
        let blocks = if ok { 8 } else { 1 };
        let mut unavailable = [false; 2];
        for i in 0..blocks {
            let route = if matches!(i % 4, 0 | 3) {
                cuda.as_deref()
            } else {
                None
            };
            let unavailable = &mut unavailable[usize::from(route.is_some())];
            if *unavailable {
                continue;
            }
            window.show(&format!(
                "{}    {} / {blocks}",
                if route.is_some() { "CUDA" } else { "Vulkan" },
                i + 1
            ));
            match test.block(i, route).await {
                Ok(complete) => ok &= complete,
                Err(error) => {
                    report.failure(&error, Some(i))?;
                    *unavailable = true;
                    ok = false;
                }
            }
        }
        Ok::<_, io::Error>(ok)
    };
    tokio::pin!(measure);
    let mut interval = tokio::time::interval(Duration::from_millis(100));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let complete = loop {
        tokio::select! {
            result = &mut measure => break result?,
            _ = interval.tick() => report.event(json!({"sample":meter.as_ref().map(Meter::sample)}))?,
        }
    };
    report.event(json!({"asr_complete":complete}))?;
    if !llama_eligible {
        report.event(json!({"llama_cuda":"skipped","reason":"ineligible_device_or_driver"}))?;
        return Ok(complete);
    }
    let loaded = llama(models, window, report, name).await?;
    Ok(complete && loaded)
}

async fn llama(
    models: &ModelsHandle,
    window: &Window,
    report: &Report,
    name: &str,
) -> io::Result<bool> {
    let installed = match obtain(models, Package::LlamaCuda, window, report).await {
        Ok(installed) => installed,
        Err(error) => {
            report.event(json!({"llama_cuda":"download_failed"}))?;
            report.failure(&error, None)?;
            return Ok(false);
        }
    };
    window.show("llama.cpp · CUDA …");
    let start = report.ms();
    report.event(json!({"llama_cuda":"probing","package":Package::LlamaCuda.id()}))?;
    match puripuly_gemma::probe_cuda(&installed.folder, name).await {
        Ok(probe) => {
            let status = match (&probe.matched, probe.cuda_devices) {
                (Some(_), _) => "device_found",
                (None, 0) => "no_cuda_devices",
                (None, _) => "no_unique_match",
            };
            report.event(json!({"llama_cuda":status,"device":probe.matched,
                "cuda_devices":probe.cuda_devices,"start_ms":start}))?;
            Ok(probe.matched.is_some())
        }
        Err(error) => {
            report.event(
                json!({"llama_cuda":"probe_failed","failure":error.failure(),"start_ms":start}),
            )?;
            Ok(false)
        }
    }
}

#[test]
fn prefer_a_card_that_can_run_both_runtimes() {
    let card =
        |model: &str| json!({"device_type":"gpu","description":format!("NVIDIA GeForce {model}")});
    let devices = [card("GTX 1080"), card("RTX 2080"), card("RTX 4070")];
    let driver = |_: &str| Some("32.0.16.2101".to_owned());
    let (target, _, speech, llama) = select_gpu(&devices, driver).unwrap();
    assert_eq!(target, &devices[2]);
    assert!(speech && llama);
    let (_, _, speech, llama) = select_gpu(&devices, |_| Some("32.0.15.7657".to_owned())).unwrap();
    assert!(speech && !llama);
}
