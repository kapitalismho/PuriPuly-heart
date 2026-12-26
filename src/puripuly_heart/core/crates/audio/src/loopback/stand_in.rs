use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use puripuly_base::{Clock, Time};
use wasapi::WasapiError;

use super::machine::{Output, Outputs};
use super::source::Backend;
use super::stream::{Feed, Taken};
use crate::Format;
use crate::playback::{BLOCKS_PER_SECOND, NotUnderstood, Origins, Recording, Span, rules};
use crate::program::Gone;

pub const STAND_IN: &str = "PURIPULY_STAND_IN_LOOPBACK";
pub const STAND_IN_SCRIPT: &str = "PURIPULY_STAND_IN_LOOPBACK_SCRIPT";

const MAIN: &str = "stand-in";
const OTHER: &str = "stand-in-other";
const OTHER_NAME: &str = "other";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum What {
    Absent,
    OtherAbsent,
    Silent,
    Ended,
}

struct Played {
    recording: Recording,
    rules: Vec<(Span, What)>,
    origins: Origins,
}

#[derive(Clone)]
pub(crate) struct StandIn {
    played: Arc<Played>,
    clock: Clock,
    present: [bool; 2],
}

struct Playing {
    played: Arc<Played>,
    absent: What,
    first: Instant,
    began: Instant,
    block: u32,
    clock: Clock,
}

impl StandIn {
    pub fn chosen(clock: Clock) -> Option<Self> {
        static FIRST: OnceLock<StandIn> = OnceLock::new();
        let path = std::env::var_os(STAND_IN)?;
        let first = FIRST.get_or_init(|| {
            let script = std::env::var(STAND_IN_SCRIPT).unwrap_or_default();
            let recording = Recording::read((!path.is_empty()).then(|| path.into())).mono();
            Self::new(recording, &script, clock)
        });
        Some(Self {
            played: first.played.clone(),
            present: first.played.present(),
            clock,
        })
    }

    pub fn new(recording: Recording, script: &str, clock: Clock) -> Self {
        let played = Arc::new(Played::new(recording, script, clock));
        Self {
            present: played.present(),
            played,
            clock,
        }
    }

    pub fn program(&self) -> Option<Box<dyn Feed>> {
        self.played.present()[0].then(|| self.play(What::Absent))
    }

    pub fn gone(&self) -> Option<Gone> {
        self.played
            .in_force(What::Ended, Instant::now())
            .then_some(Gone::Exited)
    }

    fn play(&self, absent: What) -> Box<dyn Feed> {
        Box::new(Playing {
            first: self.played.origins.opened(),
            played: self.played.clone(),
            absent,
            began: Instant::now(),
            block: 0,
            clock: self.clock,
        })
    }
}

impl Played {
    fn new(recording: Recording, script: &str, clock: Clock) -> Self {
        Self {
            recording,
            rules: read(script)
                .unwrap_or_else(|NotUnderstood| panic!("not a stand-in script: {script:?}")),
            origins: Origins::new(clock.instant(Time::ZERO)),
        }
    }

    fn in_force(&self, what: What, now: Instant) -> bool {
        self.rules
            .iter()
            .any(|(span, rule)| *rule == what && self.origins.in_force(span, now))
    }

    fn present(&self) -> [bool; 2] {
        let now = Instant::now();
        let has_other = self
            .rules
            .iter()
            .any(|(_, rule)| *rule == What::OtherAbsent);
        [
            !self.in_force(What::Absent, now),
            has_other && !self.in_force(What::OtherAbsent, now),
        ]
    }
}

fn read(script: &str) -> Result<Vec<(Span, What)>, NotUnderstood> {
    rules(script)?
        .into_iter()
        .map(|(span, words)| {
            let what = match words.as_slice() {
                ["absent"] => What::Absent,
                ["other", "absent"] => What::OtherAbsent,
                ["silent"] => What::Silent,
                ["ended"] => What::Ended,
                _ => return Err(NotUnderstood),
            };
            Ok((span, what))
        })
        .collect()
}

impl Backend for StandIn {
    fn changed(&mut self) -> bool {
        let present = self.played.present();
        std::mem::replace(&mut self.present, present) != present
    }

    fn look(&self) -> Result<Outputs, WasapiError> {
        let names = [(MAIN, &*self.played.recording.name), (OTHER, OTHER_NAME)];
        let present: Vec<Output> = names
            .into_iter()
            .zip(self.played.present())
            .filter(|(_, present)| *present)
            .map(|((id, name), _)| Output {
                id: id.into(),
                name: name.to_owned(),
            })
            .collect();
        Ok(Outputs {
            default: present.first().map(|output| output.id.clone()),
            present,
        })
    }

    fn open(&self, output: &Output) -> Result<Box<dyn Feed>, WasapiError> {
        Ok(self.play(if &*output.id.0 == MAIN {
            What::Absent
        } else {
            What::OtherAbsent
        }))
    }
}

impl Feed for Playing {
    fn format(&self) -> Format {
        Format {
            rate: self.played.recording.rate,
            channels: 1,
        }
    }

    fn take(&mut self, sound: &mut Vec<f32>) -> Result<Option<Taken>, WasapiError> {
        sound.clear();
        let now = Instant::now();
        if self.played.in_force(self.absent, now) {
            return Err(WasapiError::DeviceNotFound(
                self.played.recording.name.to_string(),
            ));
        }
        let size = (self.played.recording.rate / BLOCKS_PER_SECOND) as usize;
        loop {
            let ready = self.began + Duration::from_secs(1) / BLOCKS_PER_SECOND * (self.block + 1);
            if ready > now {
                return Ok(None);
            }
            self.block += 1;
            if self.played.in_force(What::Silent, ready) {
                continue;
            }
            let whole = &self.played.recording.sound;
            let played = ready.duration_since(self.first).as_secs_f64();
            let end = (played * f64::from(BLOCKS_PER_SECOND)).round() as usize * size;
            let from = end.saturating_sub(size).min(whole.len());
            sound.extend_from_slice(&whole[from..end.min(whole.len())]);
            sound.resize(size, 0.0);
            let late = now.duration_since(ready).as_millis() as u64;
            return Ok(Some(Taken {
                lost: None,
                heard: Time(self.clock.now().0.saturating_sub(late)),
            }));
        }
    }
}
