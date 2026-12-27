use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use puripuly_audio::microphone::{
    Choice, Microphone, Purpose, Setup, Stage, Way, from_environment,
};
use puripuly_base::Clock;
use puripuly_base::speech::{Arrival, BLOCK, Interruption, RATE, SoundSource};
use wasapi::{DeviceEnumerator, Direction, SampleType, StreamMode, WasapiError, WaveFormat};

const USAGE: &str = "microphone list
microphone formats
microphone open [--api <saved host api>] [--device <saved name>] [--way wasapi|converted|mme]
                [--seconds <n>] [--write <file.wav>] [--stop-after-ms <n>]";

struct Print;

impl log::Log for Print {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }

    fn log(&self, record: &log::Record) {
        if record.target().starts_with("puripuly") {
            println!("{:5} {}", record.level(), record.args());
        }
    }

    fn flush(&self) {}
}

#[derive(Default)]
struct Options {
    api: String,
    device: String,
    way: Option<Way>,
    seconds: Option<f64>,
    write: Option<PathBuf>,
    stop_after_ms: Option<u64>,
}

fn options(mut words: impl Iterator<Item = String>) -> Result<Options> {
    let mut options = Options::default();
    while let Some(name) = words.next() {
        let value = words.next().context(USAGE)?;
        match name.as_str() {
            "--api" => options.api = value,
            "--device" => options.device = value,
            "--way" => options.way = Some(Way::parse(&value).context(USAGE)?),
            "--seconds" => options.seconds = Some(value.parse()?),
            "--write" => options.write = Some(value.into()),
            "--stop-after-ms" => options.stop_after_ms = Some(value.parse()?),
            _ => bail!(USAGE),
        }
    }
    Ok(options)
}

#[tokio::main]
async fn main() -> Result<()> {
    log::set_logger(&Print).map_err(|error| anyhow::anyhow!("{error}"))?;
    log::set_max_level(log::LevelFilter::Info);
    let mut words = std::env::args().skip(1);
    match words.next().as_deref() {
        Some("list") => list(),
        Some("formats") => formats(),
        Some("open") => open(options(words)?).await,
        _ => bail!(USAGE),
    }
}

fn list() -> Result<()> {
    let asked = Instant::now();
    let listing = from_environment()
        .list()
        .map_err(|code| anyhow::anyhow!("no list: {code:#010x}"))?;
    let took = asked.elapsed();
    for endpoint in &listing.endpoints {
        let default = listing.default.as_ref() == Some(&endpoint.id);
        println!(
            "{}{}",
            endpoint.id,
            if default { "  (default)" } else { "" }
        );
        println!("  WASAPI       {}  {:?}", endpoint.name, endpoint.own);
        println!("  parts        {} | {}", endpoint.label, endpoint.adapter);
        for (label, legacy) in [
            ("MME        ", &listing.mme),
            ("DirectSound", &listing.directsound),
        ] {
            for device in legacy {
                if device.id.as_ref() == Some(&endpoint.id) {
                    println!("  {label}  {}", device.name);
                }
            }
        }
    }
    for legacy in listing.mme.iter().chain(&listing.directsound) {
        if legacy.id.is_none() {
            println!("follows the default: {}", legacy.name);
        }
    }
    println!("took {} ms", took.as_millis());
    Ok(())
}

fn formats() -> Result<()> {
    puripuly_audio::devices::ready();
    let devices = DeviceEnumerator::new()?.get_device_collection(Direction::Capture)?;
    for device in &devices {
        let device = device?;
        println!("{}", device.get_friendlyname()?);
        let own = device.get_iaudioclient()?.get_mixformat()?;
        let (rate, channels) = (own.get_samplespersec() as usize, own.get_nchannels());
        let float =
            |rate, channels| WaveFormat::new(32, 32, SampleType::Float, rate, channels, None);
        for (asked, format, autoconvert) in [
            (format!("own format {rate}/{channels}"), own.clone(), false),
            ("16000/1".into(), float(16_000, 1), false),
            (format!("{rate}/1"), float(rate, 1), false),
            (format!("{rate}/2"), float(rate, 2), false),
            ("44100/1".into(), float(44_100, 1), false),
            ("16000/1 converted".into(), float(16_000, 1), true),
        ] {
            let mode = StreamMode::PollingShared {
                autoconvert,
                buffer_duration_hns: 2_000_000,
            };
            let answer = device.get_iaudioclient()?.initialize_client(
                &format,
                Direction::Capture,
                mode,
                None,
            );
            match answer {
                Ok(()) => println!("  {asked}: accepted"),
                Err(WasapiError::Windows(error)) => {
                    println!("  {asked}: refused with {:#010x}", error.code().0);
                }
                Err(error) => println!("  {asked}: {error}"),
            }
        }
    }
    Ok(())
}

async fn open(options: Options) -> Result<()> {
    let mut choice = Choice::saved(&options.api, &options.device);
    if let Some(way) = options.way {
        choice = choice.only(way).without_fallback();
    }
    let clock = Clock::default();
    let microphone = Microphone::start(Setup {
        choice,
        clock,
        microphones: from_environment(),
    });
    let mut states = microphone.watch();
    tokio::spawn(async move {
        while states.changed().await.is_ok() {
            let state = states.borrow_and_update().clone();
            println!(
                "{:6} ms  {:?} device={:?} way={} fallback={} only_zeros={}",
                clock.now().0,
                state.stage,
                state.device.as_ref().map(|device| &*device.name),
                state.way.map_or("none", Way::as_str),
                state.fallback,
                state.only_zeros,
            );
        }
    });
    if let Some(after) = options.stop_after_ms {
        let opening = microphone.open(Purpose::Talk);
        if tokio::time::timeout(Duration::from_millis(after), opening)
            .await
            .is_err()
        {
            println!("{:6} ms  stopped while starting", clock.now().0);
        }
        tokio::time::sleep(Duration::from_secs_f64(options.seconds.unwrap_or(3.0))).await;
        microphone.close().await;
        return Ok(());
    }
    let mut listener = match microphone.open(Purpose::Talk).await {
        Ok(listener) => listener,
        Err(failure) => bail!("{}", serde_json::to_string_pretty(&*failure)?),
    };
    let seconds = options.seconds.unwrap_or(5.0);
    let write = options.write;
    tokio::task::spawn_blocking(move || -> Result<()> {
        let mut heard = Heard::new(write)?;
        let until = Instant::now() + Duration::from_secs_f64(seconds);
        let mut said = Instant::now();
        while Instant::now() < until {
            match listener.next(Duration::from_millis(100)) {
                Arrival::Sound(piece) => heard.sound(piece.at.0, &piece.samples)?,
                Arrival::Interrupted(interruption) => {
                    if !matches!(interruption, Interruption::Lost { .. }) {
                        heard.level = Level::default();
                    }
                    println!("{:6} ms  {interruption:?}", clock.now().0);
                }
                Arrival::Nothing => {}
                Arrival::Ended(failure) => bail!("ended: {failure:?}"),
            }
            if said.elapsed() >= Duration::from_secs(1) {
                said = Instant::now();
                println!("{:6} ms  level {:.4}", clock.now().0, heard.level.last);
            }
        }
        heard.finish()
    })
    .await??;
    if microphone.state().stage == Stage::Open {
        println!("{:6} ms  closing", clock.now().0);
    }
    microphone.close().await;
    println!("{:6} ms  closed", clock.now().0);
    Ok(())
}

#[derive(Default)]
struct Level {
    measured: usize,
    peak: f32,
    last: f32,
}

impl Level {
    fn sample(&mut self, amplitude: f32) {
        self.peak = self.peak.max(amplitude);
        self.measured += 1;
        if self.measured == BLOCK {
            self.last = self.peak.min(1.0);
            self.measured = 0;
            self.peak = 0.0;
        }
    }
}

struct Heard {
    file: Option<hound::WavWriter<std::io::BufWriter<std::fs::File>>>,
    next: u64,
    lost: u64,
    samples: u64,
    peak: f32,
    squares: f64,
    level: Level,
}

#[test]
fn level_is_the_peak_of_the_last_complete_block() {
    let mut heard = Heard::new(None).unwrap();
    heard.sound(0, &[-1.2; BLOCK]).unwrap();
    heard.sound(BLOCK as u64, &[0.25; BLOCK - 1]).unwrap();
    assert_eq!(heard.level.last, 1.0);
    heard.sound((2 * BLOCK - 1) as u64, &[-0.5, 0.8]).unwrap();
    assert_eq!(heard.level.last, 0.5);
}

impl Heard {
    fn new(path: Option<PathBuf>) -> Result<Self> {
        let form = hound::WavSpec {
            channels: 1,
            sample_rate: RATE as u32,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        Ok(Self {
            file: path
                .map(|path| hound::WavWriter::create(path, form))
                .transpose()?,
            next: 0,
            lost: 0,
            samples: 0,
            peak: 0.0,
            squares: 0.0,
            level: Level::default(),
        })
    }

    fn sound(&mut self, at: u64, samples: &[f32]) -> Result<()> {
        anyhow::ensure!(
            at >= self.next,
            "sound went back from {} to {at}",
            self.next
        );
        let missing = at - self.next;
        if let Some(file) = &mut self.file {
            for _ in 0..missing {
                file.write_sample(0.0_f32)?;
            }
        }
        self.lost += missing;
        self.next = at + samples.len() as u64;
        self.samples += samples.len() as u64;
        for sample in samples {
            let amplitude = sample.abs();
            self.peak = self.peak.max(amplitude);
            self.level.sample(amplitude);
            self.squares += f64::from(*sample).powi(2);
            if let Some(file) = &mut self.file {
                file.write_sample(*sample)?;
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<()> {
        println!(
            "samples={} seconds={:.3} missing={} peak={:.5} rms={:.6}",
            self.samples,
            self.samples as f64 / RATE as f64,
            self.lost,
            self.peak,
            (self.squares / self.samples.max(1) as f64).sqrt(),
        );
        if let Some(file) = self.file {
            file.finalize()?;
        }
        Ok(())
    }
}
