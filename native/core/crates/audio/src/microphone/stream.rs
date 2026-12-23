use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use puripuly_base::speech::Interruption;
use puripuly_base::{Clock, Time};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use super::audience::Audience;
use super::choice::Way;
use super::listing::Found;
use super::opener::{Ending, Event, Step};
use super::system::Microphones;
use crate::{Converter, devices};

const POLL: Duration = Duration::from_millis(10);
const STALLED_MS: u64 = 3_000;
const ONLY_ZEROS_MS: u64 = 3_000;
const MOST_MIXED: u16 = 2;
const SILENT: f32 = 1.0 / 32_768.0;

pub(super) struct Reading {
    news: UnboundedReceiver<Event>,
    stop: Arc<AtomicBool>,
}

impl Reading {
    pub fn start(
        microphones: Arc<dyn Microphones>,
        device: Found,
        way: Way,
        audience: Audience,
        clock: Clock,
    ) -> Self {
        let (sender, news) = unbounded_channel();
        let stop = Arc::new(AtomicBool::new(false));
        let reader = Reader {
            audience,
            clock,
            news: sender.clone(),
            stop: stop.clone(),
        };
        let spawned = std::thread::Builder::new()
            .name(format!("microphone-{}", way.as_str()))
            .spawn(move || {
                let _boost = devices::boost();
                let ending = reader.read(&*microphones, &device, way);
                reader.audience.silence();
                let _ = reader.news.send(Event::Ended(ending));
            });
        if let Err(error) = spawned {
            let _ = sender.send(Event::Ended(Ending {
                step: Step::Open,
                code: error.raw_os_error().unwrap_or_default() as u32,
            }));
        }
        Self { news, stop }
    }

    pub async fn news(&mut self) -> Event {
        self.news.recv().await.unwrap_or(Event::Ended(CLOSED))
    }

    pub fn close(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl Drop for Reading {
    fn drop(&mut self) {
        self.close();
    }
}

const CLOSED: Ending = Ending {
    step: Step::Closed,
    code: 0,
};

struct Reader {
    audience: Audience,
    clock: Clock,
    news: UnboundedSender<Event>,
    stop: Arc<AtomicBool>,
}

struct Progress {
    converter: Option<Converter>,
    first: Option<Time>,
    last: Time,
    zeros: bool,
    told_zeros: bool,
}

impl Reader {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    fn tell(&self, event: Event) {
        let _ = self.news.send(event);
    }

    fn read(&self, microphones: &dyn Microphones, device: &Found, way: Way) -> Ending {
        let mut stream = match microphones.open(device, way) {
            Ok(stream) => stream,
            Err(ending) => return ending,
        };
        if self.stopped() {
            return CLOSED;
        }
        if let Err(ending) = stream.start() {
            return ending;
        }
        let format = stream.format();
        self.tell(Event::Opened(format));
        let mut progress = Progress {
            converter: None,
            first: None,
            last: self.clock.now(),
            zeros: true,
            told_zeros: false,
        };
        let ending = loop {
            if self.stopped() {
                break CLOSED;
            }
            let now = self.clock.now();
            let read = stream.read(&mut |lost, sound| {
                let frames = (sound.len() / usize::from(format.channels)) as u64;
                let converter = progress.converter.get_or_insert_with(|| {
                    let length = frames * 1_000 / u64::from(format.rate);
                    let first_sample = Time(now.0.saturating_sub(length));
                    Converter::mixing(format, MOST_MIXED)
                        .starting(self.audience.resumes_at(first_sample))
                });
                if let Some(loss) = lost {
                    self.audience.interrupted(converter.lost(loss));
                }
                if frames == 0 {
                    return;
                }
                progress.last = now;
                progress.zeros =
                    progress.zeros && sound.iter().all(|sample| sample.abs() <= SILENT);
                if let Some(piece) = converter.convert(sound, now) {
                    self.audience.sound(piece);
                }
            });
            if let Err(ending) = read {
                break ending;
            }
            self.report(&mut progress, now);
            if progress.first.is_some() && now.since(progress.last) >= STALLED_MS {
                break Ending {
                    step: Step::Stalled,
                    code: 0,
                };
            }
            std::thread::sleep(POLL);
        };
        drop(stream);
        if let Some(rest) = progress
            .converter
            .and_then(|converter| converter.finish(progress.last))
        {
            self.audience.sound(rest);
        }
        self.audience
            .interrupted(Interruption::Lost { samples: None });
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
