use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use hound::{SampleFormat, WavReader};
use puripuly_audio::{Converter, Format};
use puripuly_base::speech::{Arrival, Piece, Position, RATE, SoundSource};
use puripuly_base::{Clock, Failure, Time};

use crate::defect;

const PIECE: usize = RATE / 100;

pub fn read(path: &Path) -> Result<Vec<f32>, Failure> {
    let unreadable = |error: &dyn std::fmt::Display| defect("recognize.sound_unreadable", error);
    let mut wave = WavReader::open(path).map_err(|error| unreadable(&error))?;
    let form = wave.spec();
    let sound: Result<Vec<f32>, hound::Error> = match form.sample_format {
        SampleFormat::Float => wave.samples::<f32>().collect(),
        SampleFormat::Int => {
            let share = 1.0 / (1_u64 << (form.bits_per_sample - 1)) as f32;
            wave.samples::<i32>()
                .map(|sample| Ok(sample? as f32 * share))
                .collect()
        }
    };
    let sound = sound.map_err(|error| unreadable(&error))?;
    if form.sample_rate as usize == RATE && form.channels == 1 {
        return Ok(sound);
    }
    let mut converter = Converter::new(Format {
        rate: form.sample_rate,
        channels: form.channels,
    });
    let converted = converter.convert(&sound, Time::ZERO);
    let rest = converter.finish(Time::ZERO);
    let pieces = converted.into_iter().chain(rest);
    Ok(pieces.flat_map(|piece| piece.samples).collect())
}

pub struct Spoken {
    pub sound: Arc<[f32]>,
    pub at: usize,
    pub began: Time,
    pub clock: Clock,
}

impl SoundSource for Spoken {
    fn next(&mut self, within: Duration) -> Arrival {
        if self.at >= self.sound.len() {
            return Arrival::Ended(None);
        }
        let end = (self.at + PIECE).min(self.sound.len());
        let heard = self.began.after((end * 1_000 / RATE) as u64);
        let early = Duration::from_millis(heard.since(self.clock.now()));
        if early > within {
            thread::sleep(within);
            return Arrival::Nothing;
        }
        thread::sleep(early);
        let at = Position(self.at as u64);
        let samples = self.sound[self.at..end].to_vec();
        self.at = end;
        Arrival::Sound(Piece { at, heard, samples })
    }
}
