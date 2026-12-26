use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Sender, channel};
use std::thread;

use hound::{WavReader, WavWriter};
use windows::Win32::Media::Audio::{PlaySoundW, SND_ASYNC, SND_FLAGS, SND_MEMORY, SND_NODEFAULT};
use windows::core::PCWSTR;

pub struct Sounds {
    wanted: Sender<(&'static str, i64)>,
}

impl Sounds {
    pub fn start(folder: PathBuf) -> Self {
        let (wanted, asked) = channel();
        thread::spawn(move || {
            let mut loaded = HashMap::new();
            for (name, volume) in asked {
                let sound = match loaded.entry((name, volume)) {
                    Entry::Occupied(known) => known.into_mut(),
                    Entry::Vacant(new) => {
                        match at_volume(&folder.join(format!("{name}.wav")), volume) {
                            Ok(sound) => new.insert(sound),
                            Err(error) => {
                                log::warn!("the sound {name} cannot be played: {error}");
                                continue;
                            }
                        }
                    }
                };
                play(PCWSTR(sound.as_ptr().cast()));
            }
            play(PCWSTR::null());
        });
        Self { wanted }
    }

    pub fn play(&self, name: &'static str, volume: i64) {
        let _ = self.wanted.send((name, volume));
    }
}

fn play(sound: PCWSTR) {
    let how = if sound.is_null() {
        SND_FLAGS(0)
    } else {
        SND_MEMORY | SND_ASYNC | SND_NODEFAULT
    };
    let _ = unsafe { PlaySoundW(sound, None, how) };
}

fn at_volume(path: &Path, volume: i64) -> Result<Vec<u8>, hound::Error> {
    let mut recorded = WavReader::open(path)?;
    let share = volume as f64 / 100.0;
    let mut scaled = Cursor::new(Vec::new());
    let mut written = WavWriter::new(&mut scaled, recorded.spec())?;
    for sample in recorded.samples::<i16>() {
        written.write_sample((f64::from(sample?) * share).round_ties_even() as i16)?;
    }
    written.finalize()?;
    Ok(scaled.into_inner())
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    fn checksum(bytes: &[u8]) -> u32 {
        !bytes.iter().fold(!0, |known, byte| {
            (0..8).fold(known ^ u32::from(*byte), |known, _| {
                (known >> 1) ^ (0xEDB8_8320 * (known & 1))
            })
        })
    }

    #[test]
    fn a_sound_is_as_loud_as_in_python() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../..");
        let values = std::fs::read(format!("{root}/protocol/values/voice/sounds.json")).unwrap();
        let cases: Vec<(String, i64, u32)> =
            serde_json::from_value(serde_json::from_slice::<Value>(&values).unwrap()).unwrap();
        assert!(!cases.is_empty());
        for (name, volume, expected) in cases {
            let sounds = "src/puripuly_heart/data/voice_input/sounds";
            let path = format!("{root}/{sounds}/{name}.wav");
            let sound = at_volume(Path::new(&path), volume).unwrap();
            assert_eq!(checksum(&sound), expected, "{name} at {volume}");
        }
    }
}
