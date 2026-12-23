use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use puripuly_base::{Clock, Time};
use tokio::sync::mpsc::UnboundedSender;

use super::audience::Entrance;
use super::choice::Way;
use super::listing::Found;
use super::mixer::{Mixer, SILENT};
use super::opener::{Call, Ending, Event, Step};
use super::system::{Microphones, Stream};
use crate::{Converter, Format, devices};

const POLL: Duration = Duration::from_millis(10);
const ONLY_ZEROS_MS: u64 = 3_000;
const NOTHING_HEARD: u64 = u64::MAX;

const CLOSED: Ending = Ending {
    step: Step::Closed,
    code: 0,
};

pub(super) struct News {
    pub number: u64,
    pub call: Call,
    pub event: Event,
}

pub(super) struct Reading {
    pub number: u64,
    stop: Arc<AtomicBool>,
    heard_until: Arc<AtomicU64>,
}

#[derive(Clone)]
pub(super) struct Caller {
    pub microphones: Arc<dyn Microphones>,
    pub clock: Clock,
    pub news: UnboundedSender<News>,
}

struct Reader {
    entrance: Entrance,
    clock: Clock,
    news: UnboundedSender<News>,
    number: u64,
    call: Call,
    stop: Arc<AtomicBool>,
    heard_until: Arc<AtomicU64>,
}

struct Progress {
    mixer: Mixer,
    converter: Option<Converter>,
    first: Option<Time>,
    last: Time,
    zeros: bool,
    told_zeros: bool,
}

fn spawn(name: String, work: impl FnOnce() + Send + 'static) -> Result<(), Ending> {
    std::thread::Builder::new()
        .name(name)
        .spawn(work)
        .map(drop)
        .map_err(|error| Ending {
            step: Step::Open,
            code: error.raw_os_error().unwrap_or_default() as u32,
        })
}

impl Caller {
    pub fn read(&self, number: u64, device: Found, way: Way, entrance: Entrance) -> Reading {
        let call = Call::new(&device, way);
        let stop = Arc::new(AtomicBool::new(false));
        let heard_until = Arc::new(AtomicU64::new(NOTHING_HEARD));
        let reader = Reader {
            entrance,
            clock: self.clock,
            news: self.news.clone(),
            number,
            call: call.clone(),
            stop: stop.clone(),
            heard_until: heard_until.clone(),
        };
        let microphones = self.microphones.clone();
        let spawned = spawn(format!("microphone-{}", way.as_str()), move || {
            let _boost = devices::boost();
            let ending = reader.read(&*microphones, &device, way);
            reader.tell(Event::Ended(ending));
        });
        if let Err(ending) = spawned {
            let _ = self.news.send(News {
                number,
                call,
                event: Event::Ended(ending),
            });
        }
        Reading {
            number,
            stop,
            heard_until,
        }
    }

    pub fn probe(&self, number: u64, device: Found, way: Way) {
        let call = Call::new(&device, way);
        let answer = move |call: Call, works| News {
            number,
            call: call.clone(),
            event: Event::Returned { call, works },
        };
        let (microphones, news) = (self.microphones.clone(), self.news.clone());
        let probed = call.clone();
        let spawned = spawn(format!("microphone-probe-{}", way.as_str()), move || {
            let works = microphones.open(&device, way).is_ok();
            let _ = news.send(answer(probed, works));
        });
        if spawned.is_err() {
            let _ = self.news.send(answer(call, false));
        }
    }
}

impl Reading {
    pub fn close(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    pub fn heard_until(&self) -> Option<Time> {
        let at = self.heard_until.load(Ordering::Relaxed);
        (at != NOTHING_HEARD).then_some(Time(at))
    }
}

impl Reader {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    fn tell(&self, event: Event) {
        let _ = self.news.send(News {
            number: self.number,
            call: self.call.clone(),
            event,
        });
    }

    fn read(&self, microphones: &dyn Microphones, device: &Found, way: Way) -> Ending {
        let mut stream = match microphones.open(device, way) {
            Ok(stream) => stream,
            Err(ending) => return ending,
        };
        if self.stopped() {
            return CLOSED;
        }
        let ending = self.pass_on(&mut *stream);
        if ending != CLOSED {
            self.tell(Event::Broke(ending));
        }
        ending
    }

    fn pass_on(&self, stream: &mut dyn Stream) -> Ending {
        if let Err(ending) = stream.start() {
            return ending;
        }
        let format = stream.format();
        self.tell(Event::Opened(format));
        let mut progress = Progress {
            mixer: Mixer::new(format),
            converter: None,
            first: None,
            last: self.clock.now(),
            zeros: true,
            told_zeros: false,
        };
        let ending = loop {
            if self.stopped() {
                return CLOSED;
            }
            let now = self.clock.now();
            let read = stream.read(&mut |lost, sound| {
                let frames = (sound.len() / usize::from(format.channels)) as u64;
                let converter = progress.converter.get_or_insert_with(|| {
                    let length = frames * 1_000 / u64::from(format.rate);
                    let first_sample = Time(now.0.saturating_sub(length));
                    Converter::new(Format {
                        rate: format.rate,
                        channels: 1,
                    })
                    .starting(self.entrance.resumes_at(first_sample))
                });
                if let Some(loss) = lost {
                    self.entrance.interrupted(converter.lost(loss));
                }
                if frames == 0 {
                    return;
                }
                progress.last = now;
                self.heard_until.store(now.0, Ordering::Relaxed);
                let mixed = progress.mixer.mix(sound);
                progress.zeros =
                    progress.zeros && mixed.iter().all(|sample| sample.abs() <= SILENT);
                if let Some(piece) = converter.convert(mixed, now) {
                    self.entrance.sound(piece);
                }
            });
            if let Err(ending) = read {
                break ending;
            }
            self.report(&mut progress, now);
            std::thread::sleep(POLL);
        };
        if let Some(rest) = progress
            .converter
            .and_then(|converter| converter.finish(progress.last))
        {
            self.entrance.sound(rest);
        }
        ending
    }

    fn report(&self, progress: &mut Progress, now: Time) {
        if progress.converter.is_none() {
            return;
        }
        let first = *progress.first.get_or_insert_with(|| {
            self.tell(Event::Sound);
            now
        });
        let only_zeros =
            progress.zeros && (progress.told_zeros || now.since(first) >= ONLY_ZEROS_MS);
        if only_zeros != progress.told_zeros {
            progress.told_zeros = only_zeros;
            self.tell(Event::OnlyZeros(only_zeros));
        }
    }
}
