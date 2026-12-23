use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use puripuly_base::Channel;
use puripuly_base::speech::RATE;
use puripuly_speech::{Cutting, Replay, Runtime, Settings, Silero, SmartTurnModel, segments};

fn read(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let format = reader.spec();
    if format.sample_rate as usize != RATE || format.channels != 1 || format.bits_per_sample != 16 {
        bail!("16 kHz, one channel, 16 bits expected");
    }
    reader
        .samples::<i16>()
        .map(|sample| Ok(f32::from(sample?) / 32768.0))
        .collect()
}

fn main() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let usage = "segments <wav> self|peer|peer-cloud|peer-plain [repeats]";
    let wav = PathBuf::from(arguments.next().context(usage)?);
    let kind = arguments.next().context(usage)?;
    let repeats: usize = arguments.next().map_or(Ok(1), |count| count.parse())?;
    let peer = |cloud, smart_turn| {
        let cutting = Cutting::ForDelivery { cloud, smart_turn };
        (
            Channel::Peer,
            Settings {
                cutting,
                ..Settings::PEER
            },
        )
    };
    let (channel, settings) = match kind.as_str() {
        "self" => (Channel::Own, Settings::OWN),
        "peer" => peer(false, true),
        "peer-cloud" => peer(true, true),
        "peer-plain" => peer(false, false),
        _ => bail!(usage),
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..");
    let data = root.join("src/puripuly_heart/data");
    let library = std::env::var_os("PURIPULY_ONNXRUNTIME").map_or_else(
        || root.join(".venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"),
        PathBuf::from,
    );
    let runtime = Runtime::load(&library)?;
    let silero = Silero::load(&runtime, &data.join("vad/silero_vad.onnx"), channel)?;
    let smart_turn = match channel {
        Channel::Own => None,
        Channel::Peer => Some(SmartTurnModel::load(
            &runtime,
            &data.join("models/smart-turn-v3.2-cpu.onnx"),
        )?),
    };
    let sound = read(&wav)?.repeat(repeats);
    let mut replay = Replay::new(channel, settings, silero, smart_turn);
    let began = Instant::now();
    let heard = replay.play(&sound)?;
    let took = began.elapsed();
    let seconds = |samples: u64| samples as f64 / RATE as f64;
    for segment in segments(heard) {
        println!(
            "{:>3} {:>8.3} {:>8.3} {:?} silence={}ms onset={} unfinished={}",
            segment.id.number,
            seconds(segment.from.0),
            seconds(segment.to.0),
            segment.boundary,
            segment.silence_ms,
            segment.onset,
            segment.unfinished,
        );
    }
    let length = seconds(sound.len() as u64);
    eprintln!(
        "{length:.1} s of sound in {:.3} s, {:.0} times real time",
        took.as_secs_f64(),
        length / took.as_secs_f64()
    );
    Ok(())
}
