use std::io::BufRead;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use puripuly_base::speech::{Block, Heard, Position, Recognizer, SourceLanguage};
use puripuly_base::voice::Voiced;
use puripuly_base::{Channel, Clock};
use puripuly_direct::{Languages, Setup, translate};
use puripuly_network::{HttpClients, Secret};
use puripuly_recognition::{News, Order, Service};
use puripuly_services::GeminiTranscribe;
use puripuly_settings::GEMINI_TRANSCRIBE_MODEL;
use tokio::sync::mpsc::unbounded_channel;
use tokio::time::{Instant, sleep_until};

const USAGE: &str =
    "gemini <16 kHz mono WAV> <self|peer> <source> <target,...>, key on standard input";
const BLOCK: usize = 512;
const SILENCE: usize = 5 * 16_000;

#[tokio::main]
async fn main() -> Result<()> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [path, channel, source, targets] = &arguments[..] else {
        bail!(USAGE);
    };
    let channel = match &**channel {
        "self" => Channel::Own,
        "peer" => Channel::Peer,
        _ => bail!(USAGE),
    };
    let targets = targets.split(',').map(Arc::from).collect();
    let sound = read(path)?;
    let mut key = String::new();
    std::io::stdin().lock().read_line(&mut key)?;
    let key = key.trim();
    let http = HttpClients::new();

    println!("== Gemini Transcribe");
    transcribe(&http, Secret::new(key), channel, source, &sound).await;
    println!("== Gemini Live Translate");
    let languages = Languages {
        source: (**source).into(),
        targets,
    };
    speak(http, Secret::new(key), channel, languages, &sound).await;
    Ok(())
}

fn read(path: &str) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path).context("the WAV file cannot be opened")?;
    let spec = reader.spec();
    ensure!(
        (spec.sample_rate, spec.channels) == (16_000, 1),
        "16 kHz mono is needed, this is {} Hz with {} channels",
        spec.sample_rate,
        spec.channels
    );
    let mut sound = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples().collect::<Result<Vec<f32>, _>>()?,
        hound::SampleFormat::Int => {
            let most = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            let samples = reader.samples::<i32>();
            samples
                .map(|sample| sample.map(|sample| sample as f32 / most))
                .collect::<Result<_, _>>()?
        }
    };
    sound.resize((sound.len() + SILENCE).next_multiple_of(BLOCK), 0.0);
    Ok(sound)
}

async fn blocks(sound: &[f32], mut say: impl FnMut(Block)) {
    let clock = Clock::default();
    let began = Instant::now();
    let mut quiet = 16;
    for (number, samples) in sound.chunks(BLOCK).enumerate() {
        sleep_until(began + Duration::from_millis(number as u64 * 32)).await;
        let power = samples.iter().map(|sample| sample * sample).sum::<f32>() / BLOCK as f32;
        quiet = if power.sqrt() > 0.01 { 0 } else { quiet + 1 };
        say(Block {
            at: Position((number * BLOCK) as u64),
            heard: clock.now(),
            samples: samples.into(),
            likeness: 0.0,
            voiced: quiet < 16,
        });
    }
}

async fn transcribe(
    http: &HttpClients,
    key: Secret,
    channel: Channel,
    source: &str,
    sound: &[f32],
) {
    let service = GeminiTranscribe::new(http, key, GEMINI_TRANSCRIBE_MODEL, Vec::new());
    let recognizer = Arc::new(Recognizer {
        provider: service.provider().into(),
        revision: 1,
        source: SourceLanguage::Fixed(source.into()),
    });
    let clock = Clock::default();
    let mut session = service.open(channel, recognizer, clock);
    let began = Instant::now();
    let tell = |news: &News| {
        if !matches!(news, News::Sent { .. }) {
            println!("{:6.2} s  {news:?}", began.elapsed().as_secs_f64());
        }
    };
    let first = session.news.recv().await;
    first.iter().for_each(tell);
    if !matches!(first, Some(News::Ready(_))) {
        return;
    }
    let orders = session.orders.clone();
    let speaking = async {
        blocks(sound, |block| {
            let _ = orders.send(Order::Sound {
                segment: None,
                block,
            });
        })
        .await;
        let _ = orders.send(Order::Finish);
    };
    let listening = async {
        while let Some(news) = session.news.recv().await {
            tell(&news);
            if news == News::Released {
                break;
            }
        }
    };
    tokio::join!(speaking, listening);
}

async fn speak(
    http: HttpClients,
    key: Secret,
    channel: Channel,
    languages: Languages,
    sound: &[f32],
) {
    let (ear, heard) = unbounded_channel();
    let setup = Setup {
        channel,
        languages,
        http,
        key,
        clock: Clock::default(),
        address: None,
    };
    let (direct, mut voiced) = translate(setup, heard);
    let began = Instant::now();
    let speaking = async {
        blocks(sound, |block| {
            let segment = None;
            let _ = ear.send(Heard::Sound { segment, block });
        })
        .await;
        for trouble in direct.troubles().borrow().iter() {
            println!("trouble: {trouble:?}");
        }
        direct.stop().await;
    };
    let listening = async {
        while let Some(voiced) = voiced.recv().await {
            let seconds = began.elapsed().as_secs_f64();
            match voiced {
                Voiced::Began { voice, .. } => println!("{seconds:6.2} s  {voice:?} began"),
                Voiced::Text {
                    voice,
                    source,
                    translations,
                    ..
                } => println!("{seconds:6.2} s  {voice:?} {source:?} -> {translations:?}"),
                Voiced::Ended { voice, end, .. } => {
                    println!("{seconds:6.2} s  {voice:?} ended: {end:?}");
                }
            }
        }
    };
    tokio::join!(speaking, listening);
}
