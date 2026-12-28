use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use puripuly_base::speech::{
    BLOCK, Block, Boundary, Position, RATE, Recognizer, SegmentId, SourceLanguage,
};
use puripuly_base::{Channel, Clock};
use puripuly_local::{Files, Local, Model, Packages, Programs, Waiting};
use puripuly_recognition::{News, Order, Service, Session};
use serde_json::json;
use tokio::time::{sleep, timeout};

const PATIENCE: Duration = Duration::from_secs(400);

struct Folder(PathBuf);

impl Packages for Folder {
    fn installed(&self, model: Model) -> Waiting<'_, Option<Files>> {
        Box::pin(async move {
            let folder = std::fs::canonicalize(self.0.join(model.id())).ok()?;
            let model = std::fs::read_dir(&folder)
                .ok()?
                .filter_map(|entry| Some(entry.ok()?.path()))
                .find(|path| {
                    path.extension()
                        .is_some_and(|kind| kind == "gguf" || kind == "txt" || kind == "gz")
                })?;
            Some(Files { folder, model })
        })
    }

    fn damaged(&self, _: Model) {}

    fn fetch_cuda(&self) -> Waiting<'static, Option<PathBuf>> {
        Box::pin(async { None })
    }

    fn stop_fetching(&self) {}
}

struct Log;

impl log::Log for Log {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }

    fn log(&self, record: &log::Record) {
        if record.level() <= log::Level::Info {
            eprintln!("{} {}", record.level(), record.args());
        }
    }

    fn flush(&self) {}
}

struct Talk {
    service: Arc<dyn Service>,
    session: Session,
    channel: Channel,
    clock: Clock,
    segments: u64,
    at: u64,
}

impl Talk {
    async fn open(local: &Local, plan: &Plan, channel: Channel, clock: Clock) -> Result<Self> {
        let service = local.service(&plan.provider, "auto", plan.words.clone());
        let recognizer = Arc::new(Recognizer {
            provider: plan.provider.as_str().into(),
            revision: 1,
            source: SourceLanguage::Fixed(plan.language.as_str().into()),
        });
        let mut talk = Self {
            session: service.open(channel, recognizer, clock),
            service,
            channel,
            clock,
            segments: 0,
            at: 0,
        };
        match talk.news().await? {
            News::Ready(_) => Ok(talk),
            other => bail!("not ready: {other:?}"),
        }
    }

    async fn news(&mut self) -> Result<News> {
        timeout(PATIENCE, self.session.news.recv())
            .await?
            .context("the session ended")
    }

    fn segment(&self) -> SegmentId {
        SegmentId {
            channel: self.channel,
            number: self.segments,
        }
    }

    fn speak(&mut self, sound: &[f32]) -> Result<()> {
        self.segments += 1;
        self.session.orders.send(Order::Begin {
            segment: self.segment(),
            from: Position(self.at),
            ends_after_ms: 400,
        })?;
        self.hear(sound, true)
    }

    fn hear(&mut self, sound: &[f32], voiced: bool) -> Result<()> {
        for samples in sound.chunks(BLOCK) {
            self.session.orders.send(Order::Sound {
                segment: Some(self.segment()),
                block: Block {
                    at: Position(self.at),
                    heard: self.clock.now(),
                    samples: samples.into(),
                    likeness: if voiced { 1.0 } else { 0.0 },
                    voiced,
                },
            })?;
            self.at += samples.len() as u64;
        }
        Ok(())
    }

    fn end(&mut self, silence_ms: u64) -> Result<()> {
        self.session.orders.send(Order::End {
            segment: self.segment(),
            boundary: Boundary::Silence,
            silence_ms,
            length_ms: 0,
            expires: self.clock.now().after(12_000),
        })?;
        Ok(())
    }

    fn say(&mut self, sound: &[f32]) -> Result<()> {
        self.speak(sound)?;
        self.end(0)
    }

    async fn closed(&mut self) -> Result<String> {
        loop {
            match self.news().await? {
                News::Closed { outcome, .. } => {
                    return Ok(match outcome {
                        puripuly_base::speech::Outcome::Final(transcript) => {
                            transcript.text.to_string()
                        }
                        puripuly_base::speech::Outcome::Failed(failure) => {
                            format!("<failed {}>", failure.code)
                        }
                        other => format!("<{other:?}>"),
                    });
                }
                News::Guess { .. } | News::Sent { .. } => {}
                other => bail!("unexpected {other:?}"),
            }
        }
    }

    async fn stop(mut self) -> Result<Duration> {
        let started = Instant::now();
        self.session.orders.send(Order::Close)?;
        while !matches!(self.news().await?, News::Released) {}
        self.service.left(self.channel, false);
        Ok(started.elapsed())
    }
}

struct Plan {
    provider: String,
    language: String,
    words: Vec<Arc<str>>,
}

fn tell(line: serde_json::Value) {
    println!("{line}");
    let _ = std::io::stdout().flush();
}

#[tokio::main]
async fn main() -> Result<()> {
    log::set_logger(&Log).ok();
    log::set_max_level(log::LevelFilter::Info);
    let mut arguments = std::env::args().skip(1);
    let mut next = |name: &str| arguments.next().with_context(|| format!("missing {name}"));
    let scenario = next("scenario")?;
    let models = PathBuf::from(next("models folder")?);
    let programs = Programs {
        speech: next("speech worker")?.into(),
        kanaria: next("kanaria worker")?.into(),
        tinyasr: Programs::from_environment().tinyasr,
    };
    let plan = Plan {
        provider: next("provider")?,
        language: next("language")?,
        words: next("words")?
            .split(',')
            .filter(|word| !word.is_empty())
            .map(Arc::from)
            .collect(),
    };
    let sounds = arguments
        .map(|path| {
            let mut reader = hound::WavReader::open(&path)?;
            anyhow::ensure!(
                reader.spec().sample_rate as usize == RATE && reader.spec().channels == 1
            );
            let samples: Result<Vec<f32>, _> = reader
                .samples::<i16>()
                .map(|sample| sample.map(|sample| f32::from(sample) / 32768.0))
                .collect();
            Ok((path, samples?))
        })
        .collect::<Result<Vec<_>>>()?;

    let clock = Clock::default();
    let local = puripuly_local::start(Arc::new(Folder(models)), programs, clock);
    let started = Instant::now();
    let mut own = Talk::open(&local, &plan, Channel::Own, clock).await?;
    tell(json!({"ready_s": started.elapsed().as_secs_f64()}));
    match scenario.as_str() {
        "texts" => {
            for (path, sound) in &sounds {
                let started = Instant::now();
                own.say(sound)?;
                let text = own.closed().await?;
                tell(json!({
                    "file": path,
                    "text": text,
                    "seconds": started.elapsed().as_secs_f64(),
                    "audio_s": sound.len() as f64 / RATE as f64,
                }));
            }
        }
        "early" => {
            own.session.orders.send(Order::Wanted { early: true })?;
            for (path, sound) in &sounds {
                let started = Instant::now();
                own.speak(sound)?;
                let mut guessed = None;
                for _ in 0..13 {
                    sleep(Duration::from_millis(32)).await;
                    own.hear(&[0.0; BLOCK], false)?;
                    while let Ok(News::Guess { transcript, .. }) = own.session.news.try_recv() {
                        guessed =
                            Some((started.elapsed().as_secs_f64(), transcript.text.to_string()));
                    }
                }
                let ended = Instant::now();
                own.end(13 * 32)?;
                let text = own.closed().await?;
                tell(json!({
                    "file": path,
                    "guess": guessed,
                    "text": text,
                    "after_end_s": ended.elapsed().as_secs_f64(),
                }));
            }
        }
        "faults" => {
            let long: Vec<f32> = sounds
                .iter()
                .flat_map(|(_, sound)| sound.iter().copied())
                .take(RATE * 60)
                .collect();
            for _ in 0..3 {
                own.say(&long)?;
                own.say(&sounds[0].1)?;
                tell(json!({"decoding": true}));
                let first = own.closed().await?;
                let second = own.closed().await;
                tell(
                    json!({"first": first, "second": second.map_err(|error| error.to_string()).ok()}),
                );
                if let Ok(Ok(News::Lost(refusal))) =
                    timeout(Duration::from_millis(300), own.news()).await
                {
                    tell(json!({"lost": refusal.failure.code, "again": refusal.again}));
                    return Ok(());
                }
            }
        }
        "stops" => {
            let mut peer = Talk::open(&local, &plan, Channel::Peer, clock).await?;
            let long: Vec<f32> = sounds
                .iter()
                .flat_map(|(_, sound)| sound.iter().copied())
                .take(RATE * 60)
                .collect();
            own.say(&long)?;
            peer.say(&sounds[0].1)?;
            sleep(Duration::from_millis(150)).await;
            let released = own.stop().await?;
            let text = peer.closed().await?;
            tell(json!({"own_released_s": released.as_secs_f64(), "peer": text}));
            peer.say(&long)?;
            sleep(Duration::from_millis(150)).await;
            tell(json!({"peer_released_s": peer.stop().await?.as_secs_f64()}));
            let mut status = local.gpu();
            let started = Instant::now();
            status
                .wait_for(|status| status.stage == puripuly_local::Stage::Empty)
                .await?;
            tell(
                json!({"unloaded_s": started.elapsed().as_secs_f64(), "gpus": format!("{:?}", local.gpu().borrow().gpus)}),
            );
            return Ok(());
        }
        other => bail!("unknown scenario {other}"),
    }
    tell(json!({"released_s": own.stop().await?.as_secs_f64()}));
    Ok(())
}
