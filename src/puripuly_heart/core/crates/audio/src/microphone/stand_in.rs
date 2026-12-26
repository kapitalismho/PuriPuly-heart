use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::choice::Way;
use super::listing::{Endpoint, Found, Legacy, Listing, cut};
use super::opener::{Ending, Step};
use super::system::{Microphones, Stream};
use crate::playback::{BLOCKS_PER_SECOND, NotUnderstood, Origins, Recording, Span, rules};
use crate::{DeviceId, Format, Loss};

const LOOK_AGAIN: Duration = Duration::from_millis(20);
const UNSUPPORTED_FORMAT: u32 = 0x8889_0008;
const DEVICE_INVALIDATED: u32 = 0x8889_0004;
const DEVICE_IN_USE: u32 = 0x8889_000a;
const MME_BAD_FORMAT: u32 = 32;
const MME_NO_DRIVER: u32 = 6;
const MME_ALLOCATED: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Main,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum What {
    Absent,
    Refuse,
    Stuck,
    Silent,
    Zeros,
    Taken,
    Hang,
    Linger,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Rule {
    span: Span,
    device: Part,
    what: What,
    way: Option<Way>,
}

fn rule((span, words): (Span, Vec<&str>)) -> Result<Rule, NotUnderstood> {
    let (device, words) = match &words[..] {
        ["other", words @ ..] => (Part::Other, words),
        words => (Part::Main, words),
    };
    let (what, way) = match words {
        [what] => (*what, None),
        [what, way] if *what != "absent" => (*what, Some(Way::parse(way).ok_or(NotUnderstood)?)),
        _ => return Err(NotUnderstood),
    };
    let what = match what {
        "absent" => What::Absent,
        "refuse" => What::Refuse,
        "stuck" => What::Stuck,
        "silent" => What::Silent,
        "zeros" => What::Zeros,
        "taken" => What::Taken,
        "hang" => What::Hang,
        "linger" => What::Linger,
        _ => return Err(NotUnderstood),
    };
    Ok(Rule {
        span,
        device,
        what,
        way,
    })
}

fn script(text: &str) -> Result<Vec<Rule>, NotUnderstood> {
    rules(text)?.into_iter().map(rule).collect()
}

pub struct StandIn {
    played: Arc<Played>,
}

struct Played {
    recording: Recording,
    rules: Vec<Rule>,
    origins: Origins,
    cut_off: Mutex<Option<Instant>>,
}

struct Playing {
    played: Arc<Played>,
    device: Part,
    way: Way,
    began: Option<Instant>,
    block: u64,
    missed: u64,
    sound: Vec<f32>,
}

struct Watched(Arc<AtomicBool>);

impl StandIn {
    pub fn new(recording: Option<PathBuf>, text: &str) -> Self {
        let rules =
            script(text).unwrap_or_else(|NotUnderstood| panic!("not a stand-in script: {text:?}"));
        Self {
            played: Arc::new(Played {
                recording: Recording::read(recording),
                rules,
                origins: Origins::new(Instant::now()),
                cut_off: Mutex::new(None),
            }),
        }
    }
}

impl Played {
    fn in_force(&self, device: Part, what: What, way: Way, now: Instant) -> bool {
        self.rules.iter().any(|rule| {
            rule.device == device
                && rule.what == what
                && rule.way.is_none_or(|chosen| chosen == way)
                && self.origins.in_force(&rule.span, now)
        })
    }

    fn present(&self, device: Part) -> bool {
        let known = device == Part::Main || self.rules.iter().any(|rule| rule.device == device);
        known && !self.in_force(device, What::Absent, Way::Wasapi, Instant::now())
    }

    fn size(&self) -> usize {
        (self.recording.rate / BLOCKS_PER_SECOND) as usize * self.recording.channels
    }

    fn format(&self) -> Format {
        Format {
            rate: self.recording.rate,
            channels: self.recording.channels as u16,
        }
    }

    fn wait_out(&self, device: Part, what: What, way: Way) {
        while self.in_force(device, what, way, Instant::now()) {
            std::thread::sleep(LOOK_AGAIN);
        }
    }

    fn cut_off(&self) -> std::sync::MutexGuard<'_, Option<Instant>> {
        self.cut_off.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn named(device: Part, name: &Arc<str>) -> (DeviceId, Arc<str>) {
    match device {
        Part::Main => ("stand-in".into(), name.clone()),
        Part::Other => ("stand-in-other".into(), "other".into()),
    }
}

impl Microphones for StandIn {
    fn list(&self) -> Result<Listing, u32> {
        let endpoints: Vec<Endpoint> = [Part::Main, Part::Other]
            .into_iter()
            .filter(|device| self.played.present(*device))
            .map(|device| {
                let (id, name) = named(device, &self.played.recording.name);
                Endpoint {
                    id,
                    name,
                    label: "".into(),
                    adapter: "".into(),
                    own: Some(self.played.format()),
                }
            })
            .collect();
        let legacy = |cuts: bool| {
            endpoints
                .iter()
                .map(|endpoint| Legacy {
                    name: if cuts {
                        cut(&endpoint.name).into()
                    } else {
                        endpoint.name.clone()
                    },
                    id: Some(endpoint.id.clone()),
                })
                .collect()
        };
        Ok(Listing {
            default: endpoints.first().map(|endpoint| endpoint.id.clone()),
            mme: legacy(true),
            directsound: legacy(false),
            endpoints,
        })
    }

    fn open(&self, device: &Found, way: Way) -> Result<Box<dyn Stream>, Ending> {
        let played = &self.played;
        played.origins.opened();
        let device = if &*device.id.0 == "stand-in" {
            Part::Main
        } else {
            Part::Other
        };
        played.wait_out(device, What::Stuck, way);
        if !played.present(device) {
            return Err(Ending {
                step: Step::Find,
                code: gone(way),
            });
        }
        if played.in_force(device, What::Refuse, way, Instant::now()) {
            return Err(Ending {
                step: Step::Open,
                code: if way == Way::Mme {
                    MME_BAD_FORMAT
                } else {
                    UNSUPPORTED_FORMAT
                },
            });
        }
        if played.in_force(device, What::Taken, way, Instant::now()) {
            return Err(Ending {
                step: Step::Open,
                code: if way == Way::Mme {
                    MME_ALLOCATED
                } else {
                    DEVICE_IN_USE
                },
            });
        }
        Ok(Box::new(Playing {
            played: played.clone(),
            device,
            way,
            began: None,
            block: 0,
            missed: 0,
            sound: Vec::new(),
        }))
    }

    fn watch(&self, changed: Box<dyn Fn() + Send + Sync>) -> Result<Box<dyn Send>, u32> {
        let ended = Arc::new(AtomicBool::new(false));
        let played = self.played.clone();
        let watched = Watched(ended.clone());
        if played.rules.iter().all(|rule| rule.what != What::Absent) {
            return Ok(Box::new(watched));
        }
        let there = move || [Part::Main, Part::Other].map(|device| played.present(device));
        let mut before = there();
        std::thread::spawn(move || {
            while !ended.load(Ordering::Relaxed) {
                std::thread::sleep(LOOK_AGAIN);
                let now = there();
                if now != before {
                    before = now;
                    changed();
                }
            }
        });
        Ok(Box::new(watched))
    }
}

fn gone(way: Way) -> u32 {
    if way == Way::Mme {
        MME_NO_DRIVER
    } else {
        DEVICE_INVALIDATED
    }
}

impl Drop for Watched {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

impl Playing {
    fn due(&self, began: Instant, block: u64) -> Instant {
        began + Duration::from_secs(1) / BLOCKS_PER_SECOND * block as u32
    }
}

impl Stream for Playing {
    fn format(&self) -> Format {
        self.played.format()
    }

    fn start(&mut self) -> Result<(), Ending> {
        let now = Instant::now();
        let began = self.played.cut_off().take().unwrap_or(now);
        self.began = Some(began);
        while self.due(began, self.block) < now {
            self.block += 1;
        }
        Ok(())
    }

    fn read(&mut self, take: &mut dyn FnMut(Option<Loss>, &[f32])) -> Result<(), Ending> {
        if !self.played.present(self.device) {
            if self.way == Way::Mme {
                return Ok(());
            }
            return Err(Ending {
                step: Step::Read,
                code: gone(self.way),
            });
        }
        if self
            .played
            .in_force(self.device, What::Taken, self.way, Instant::now())
        {
            return Err(Ending {
                step: Step::Read,
                code: DEVICE_INVALIDATED,
            });
        }
        if self
            .played
            .in_force(self.device, What::Hang, self.way, Instant::now())
        {
            *self.played.cut_off() = self.began;
            self.played.wait_out(self.device, What::Hang, self.way);
            self.began = self.played.cut_off().take_if(|at| Some(*at) == self.began);
        }
        let Some(began) = self.began else {
            return Ok(());
        };
        let size = self.played.size();
        loop {
            let due = self.due(began, self.block);
            if due > Instant::now() {
                return Ok(());
            }
            let from = self.block as usize * size;
            self.block += 1;
            if self
                .played
                .in_force(self.device, What::Silent, self.way, due)
            {
                self.missed += (size / self.played.recording.channels) as u64;
                continue;
            }
            self.sound.clear();
            if !self
                .played
                .in_force(self.device, What::Zeros, self.way, due)
            {
                let sound = &self.played.recording.sound;
                let (from, to) = (from.min(sound.len()), (from + size).min(sound.len()));
                self.sound.extend_from_slice(&sound[from..to]);
            }
            self.sound.resize(size, 0.0);
            let lost = std::mem::take(&mut self.missed);
            take((lost > 0).then_some(Loss::Counted(lost)), &self.sound);
        }
    }
}

impl Drop for Playing {
    fn drop(&mut self) {
        let taken = self
            .played
            .in_force(self.device, What::Taken, self.way, Instant::now());
        if (self.device == Part::Other || !self.played.present(self.device) || taken)
            && let Some(began) = self.began
        {
            *self.played.cut_off() = Some(began);
        }
        self.played.wait_out(self.device, What::Linger, self.way);
    }
}
