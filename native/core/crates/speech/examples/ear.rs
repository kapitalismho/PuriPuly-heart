use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result};
use log::{LevelFilter, Log, Metadata, Record};
use puripuly_base::speech::{Arrival, Heard, Piece, Position, SoundSource};
use puripuly_base::{Channel, Clock, Time};
use puripuly_speech::{
    Mute, Numbers, Runtime, Settings, Setup, Silero, SmartTurn, Timeline, listen,
};

const PIECE: usize = 160;

struct Played {
    clock: Clock,
    began: Time,
    sound: Vec<f32>,
    at: usize,
}

impl SoundSource for Played {
    fn next(&mut self, within: Duration) -> Arrival {
        if self.at >= self.sound.len() {
            return Arrival::Ended(None);
        }
        let end = (self.at + PIECE).min(self.sound.len());
        let heard = self.began.after(end as u64 / 16);
        let early = heard.since(self.clock.now());
        if early > within.as_millis() as u64 {
            thread::sleep(within);
            return Arrival::Nothing;
        }
        thread::sleep(Duration::from_millis(early));
        let samples = self.sound[self.at..end].to_vec();
        let at = Position(self.at as u64);
        self.at = end;
        Arrival::Sound(Piece { at, heard, samples })
    }
}

struct Printed;

impl Log for Printed {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &Record<'_>) {
        if record.target().starts_with("puripuly") {
            println!("{}", record.args());
        }
    }

    fn flush(&self) {}
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let _ = log::set_logger(&Printed);
    log::set_max_level(LevelFilter::Info);
    let mut arguments = std::env::args().skip(1);
    let wav = PathBuf::from(arguments.next().context("ear <wav> self|peer [seconds]")?);
    let peer = arguments.next().as_deref() == Some("peer");
    let seconds: usize = arguments.next().map_or(Ok(20), |count| count.parse())?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..");
    let data = root.join("src/puripuly_heart/data");
    let runtime =
        Runtime::load(&root.join(".venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"))?;
    let clip: Vec<f32> = hound::WavReader::open(wav)?
        .samples::<i16>()
        .map(|sample| Ok(f32::from(sample?) / 32768.0))
        .collect::<Result<_>>()?;
    let sound = clip.into_iter().cycle().take(seconds * 16_000).collect();
    let clock = Clock::default();
    let (channel, settings) = if peer {
        (Channel::Peer, Settings::PEER)
    } else {
        (Channel::Own, Settings::OWN)
    };
    let silero = Silero::load(&runtime, &data.join("vad/silero_vad.onnx"), channel)?;
    let smart_turn = peer.then(|| {
        let model = data.join("models/smart-turn-v3.2-cpu.onnx");
        SmartTurn::new(runtime.clone(), model, clock)
    });
    let (ear, mut heard) = listen(Setup {
        channel,
        source: Box::new(Played {
            clock,
            began: clock.now(),
            sound,
            at: 0,
        }),
        settings,
        mute: Mute::Open,
        silero,
        smart_turn,
        numbers: Numbers::default(),
        timeline: Timeline::default(),
        clock,
    })?;
    let mut late = Vec::new();
    while let Some(event) = heard.recv().await {
        match event {
            Heard::Sound { block, .. } => late.push(clock.now().since(block.heard)),
            Heard::Began {
                segment,
                from,
                onset,
                ..
            } => println!(
                "{} began {} from {} ms, onset {onset}",
                clock.now().0,
                segment.number,
                from.0 / 16
            ),
            Heard::Ended {
                segment,
                boundary,
                silence_ms,
                unfinished,
                at,
            } => println!(
                "{} ended {} {boundary:?} after {silence_ms} ms, unfinished {unfinished}",
                at.0, segment.number
            ),
            Heard::Interrupted(interruption) => println!("{interruption:?}"),
        }
    }
    ear.stop().await;
    late.sort_unstable();
    println!(
        "{} blocks, late by {} ms (median), {} ms (worst)",
        late.len(),
        late[late.len() / 2],
        late[late.len() - 1]
    );
    Ok(())
}
