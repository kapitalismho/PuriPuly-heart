use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use puripuly_audio::microphone::{
    Choice, Ending, Endpoint, Found, Listing, Microphone, Microphones, Purpose, Setup, Stage, Step,
    Stream, Way,
};
use puripuly_audio::{Format, Listener, Loss};
use puripuly_base::Clock;
use puripuly_base::speech::{Arrival, Interruption, SoundSource};

const ENDING: Ending = Ending {
    step: Step::Read,
    code: 1,
};
const LOST: Interruption = Interruption::Lost { samples: None };

#[derive(Clone, Copy, Debug)]
struct Play {
    value: f32,
    channel: usize,
    channels: u16,
    refuses: bool,
    breaks: Option<u64>,
    hangs: Option<u64>,
    hangs_for: u64,
    stalls: Option<u64>,
    closes_in: u64,
}

const STEADY: Play = Play {
    value: 0.25,
    channel: 0,
    channels: 1,
    refuses: false,
    breaks: None,
    hangs: None,
    hangs_for: 20_000,
    stalls: None,
    closes_in: 0,
};
const REFUSING: Play = Play {
    refuses: true,
    ..STEADY
};

struct Fake {
    plays: Mutex<VecDeque<Play>>,
    ways: Mutex<Vec<Way>>,
    present: Mutex<Vec<&'static str>>,
    changed: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
    open: Arc<AtomicUsize>,
}

struct Playing {
    play: Play,
    open: Arc<AtomicUsize>,
    began: Instant,
    given: u64,
}

impl Fake {
    fn new(plays: &[Play]) -> Arc<Self> {
        Arc::new(Self {
            plays: Mutex::new(plays.iter().copied().collect()),
            ways: Mutex::default(),
            present: Mutex::new(vec!["one"]),
            changed: Mutex::default(),
            open: Arc::default(),
        })
    }

    fn opened(&self) -> Vec<Way> {
        self.ways.lock().unwrap().clone()
    }

    fn has(&self, present: &[&'static str]) {
        *self.present.lock().unwrap() = present.to_vec();
        if let Some(changed) = &*self.changed.lock().unwrap() {
            changed();
        }
    }
}

impl Microphones for Fake {
    fn list(&self) -> Result<Listing, u32> {
        let present = self.present.lock().unwrap();
        let endpoint = |name: &&str| Endpoint {
            id: (*name).into(),
            name: (*name).into(),
            label: "".into(),
            adapter: "".into(),
            own: None,
        };
        Ok(Listing {
            endpoints: present.iter().map(endpoint).collect(),
            default: present.last().map(|name| (*name).into()),
            ..Listing::default()
        })
    }

    fn open(&self, _: &Found, way: Way) -> Result<Box<dyn Stream>, Ending> {
        self.ways.lock().unwrap().push(way);
        let mut plays = self.plays.lock().unwrap();
        let play = if plays.len() > 1 {
            plays.pop_front().unwrap()
        } else {
            plays[0]
        };
        if play.refuses {
            return Err(ENDING);
        }
        self.open.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(Playing {
            play,
            open: self.open.clone(),
            began: Instant::now(),
            given: 0,
        }))
    }

    fn watch(&self, changed: Box<dyn Fn() + Send + Sync>) -> Result<Box<dyn Send>, u32> {
        *self.changed.lock().unwrap() = Some(changed);
        Ok(Box::new(()))
    }
}

impl Stream for Playing {
    fn format(&self) -> Format {
        Format {
            rate: 16_000,
            channels: self.play.channels,
        }
    }

    fn start(&mut self) -> Result<(), Ending> {
        self.began = Instant::now();
        Ok(())
    }

    fn read(&mut self, take: &mut dyn FnMut(Option<Loss>, &[f32])) -> Result<(), Ending> {
        let elapsed = self.began.elapsed().as_millis() as u64;
        let over = |at: Option<u64>| at.is_some_and(|at| elapsed >= at);
        if over(self.play.breaks) {
            return Err(ENDING);
        }
        if over(self.play.hangs) {
            std::thread::sleep(Duration::from_millis(self.play.hangs_for));
            self.play.hangs = None;
        }
        let channels = usize::from(self.play.channels);
        let mut sound = vec![0.0; 160 * channels];
        for frame in sound.chunks_exact_mut(channels) {
            frame[self.play.channel] = self.play.value;
        }
        while elapsed >= self.given * 10 && !over(self.play.stalls) {
            self.given += 1;
            take(None, &sound);
        }
        Ok(())
    }
}

impl Drop for Playing {
    fn drop(&mut self) {
        std::thread::sleep(Duration::from_millis(self.play.closes_in));
        self.open.fetch_sub(1, Ordering::SeqCst);
    }
}

fn started(fake: &Arc<Fake>) -> Microphone {
    Microphone::start(Setup {
        choice: Choice::saved("Windows WASAPI", ""),
        clock: Clock::default(),
        microphones: fake.clone(),
    })
}

#[derive(Default)]
struct Told {
    order: Vec<Result<i32, Interruption>>,
    missing_ms: u64,
    next: Option<u64>,
}

impl Told {
    fn during(listener: &mut Listener, milliseconds: u64) -> Self {
        let mut told = Self::default();
        let until = Instant::now() + Duration::from_millis(milliseconds);
        while Instant::now() < until {
            match listener.next(Duration::from_millis(5)) {
                Arrival::Sound(piece) => {
                    let next = told.next.unwrap_or(piece.at.0);
                    assert!(piece.at.0 >= next, "sound went back");
                    told.missing_ms += (piece.at.0 - next) / 16;
                    told.next = Some(piece.at.0 + piece.samples.len() as u64);
                    let heard = Ok((piece.samples[0] * 100.0) as i32);
                    if told.order.last() != Some(&heard) {
                        told.order.push(heard);
                    }
                }
                Arrival::Interrupted(interruption) => told.order.push(Err(interruption)),
                Arrival::Nothing => {}
                Arrival::Ended(failure) => panic!("ended {failure:?}"),
            }
        }
        told
    }
}

fn hear(listener: &mut Listener, during: Duration) -> (usize, Vec<Interruption>, Vec<u64>) {
    let until = Instant::now() + during;
    let (mut sounds, mut interruptions, mut jumps) = (0, Vec::new(), Vec::new());
    let mut next = None;
    while Instant::now() < until {
        match listener.next(Duration::from_millis(5)) {
            Arrival::Sound(piece) => {
                sounds += 1;
                if next.is_some_and(|next| next != piece.at.0) {
                    jumps.push(piece.at.0 - next.unwrap());
                }
                next = Some(piece.at.0 + piece.samples.len() as u64);
            }
            Arrival::Interrupted(interruption) => interruptions.push(interruption),
            Arrival::Nothing => {}
            Arrival::Ended(failure) => panic!("ended {failure:?}"),
        }
    }
    (sounds, interruptions, jumps)
}

#[tokio::test(flavor = "multi_thread")]
async fn talk_and_a_voice_command_share_one_open_microphone() {
    let windows = Fake::new(&[STEADY]);
    let microphone = started(&windows);
    let short = Duration::from_millis(200);
    let mut talk = microphone.open(Purpose::Talk).await.unwrap();
    let (sounds, interruptions, _) = hear(&mut talk, short);
    assert!(sounds > 5 && interruptions.is_empty());

    let asked = Instant::now();
    let hold = microphone.hold();
    let mut command = microphone.open(Purpose::Command).await.unwrap();
    assert!(matches!(
        command.next(Duration::from_secs(1)),
        Arrival::Sound(_)
    ));
    assert!(asked.elapsed() < Duration::from_secs(1));
    let (_, interruptions, _) = hear(&mut talk, short);
    assert_eq!(interruptions, [Interruption::HandedOver]);
    assert_eq!(hear(&mut talk, short).0, 0);
    assert!(hear(&mut command, short).0 > 5);

    drop(command);
    assert_eq!(hear(&mut talk, short), (0, Vec::new(), Vec::new()));
    let mut late = microphone.open(Purpose::Talk).await.unwrap();
    assert_eq!(hear(&mut late, short).0, 0);
    drop((late, hold));
    let (sounds, interruptions, _) = hear(&mut talk, short);
    assert!(sounds > 5 && interruptions.is_empty());

    microphone.choose(Choice::saved("Windows WASAPI", ""));
    assert!(hear(&mut talk, short).1.is_empty());
    assert_eq!(windows.opened().len(), 1);

    microphone.choose(Choice::saved("MME", ""));
    let (sounds, interruptions, jumps) = hear(&mut talk, short);
    assert!(sounds > 5 && jumps.iter().sum::<u64>() < 16_000);
    assert_eq!(interruptions, [Interruption::Lost { samples: None }]);
    assert_eq!(windows.opened().len(), 2);

    drop(talk);
    microphone.close().await;
    assert_eq!(windows.open.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_slow_close_leaves_one_gap_and_nothing_else() {
    let slow = Play {
        breaks: Some(300),
        closes_in: 1_800,
        ..STEADY
    };
    let fake = Fake::new(&[
        slow,
        Play {
            value: 0.5,
            ..STEADY
        },
    ]);
    let mut talk = started(&fake).open(Purpose::Talk).await.unwrap();
    let told = Told::during(&mut talk, 2_800);
    assert_eq!(told.order, [Ok(25), Err(LOST), Ok(50)]);
    assert!(
        (780..1_100).contains(&told.missing_ms),
        "{} ms",
        told.missing_ms
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_hanging_read_is_left_and_its_way_not_called_again() {
    let hanging = Play {
        hangs: Some(300),
        ..STEADY
    };
    let breaking = Play {
        value: 0.5,
        breaks: Some(200),
        ..STEADY
    };
    let fake = Fake::new(&[hanging, breaking, REFUSING, STEADY]);
    let microphone = started(&fake);
    let mut talk = microphone.open(Purpose::Talk).await.unwrap();
    let told = Told::during(&mut talk, 3_000);
    assert_eq!(told.order, [Ok(25)]);
    let told = Told::during(&mut talk, 4_500);
    assert_eq!(told.order, [Err(LOST), Ok(50), Err(LOST), Ok(25)]);
    assert_eq!(
        fake.opened(),
        [Way::Wasapi, Way::Converted, Way::Mme, Way::Converted]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_read_that_returns_late_is_not_heard() {
    let late = Play {
        hangs: Some(300),
        hangs_for: 4_400,
        ..STEADY
    };
    let fake = Fake::new(&[
        late,
        Play {
            value: 0.5,
            ..STEADY
        },
    ]);
    let mut talk = started(&fake).open(Purpose::Talk).await.unwrap();
    let told = Told::during(&mut talk, 5_500);
    assert_eq!(told.order, [Ok(25), Err(LOST), Ok(50)]);
    assert_eq!(fake.opened(), [Way::Wasapi, Way::Converted]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stream_that_falls_silent_is_opened_again() {
    let stalling = Play {
        stalls: Some(300),
        ..STEADY
    };
    let fake = Fake::new(&[
        stalling,
        Play {
            value: 0.5,
            ..STEADY
        },
    ]);
    let mut talk = started(&fake).open(Purpose::Talk).await.unwrap();
    let told = Told::during(&mut talk, 3_800);
    assert_eq!(told.order, [Ok(25), Err(LOST), Ok(50)]);
    assert!(
        (2_900..3_400).contains(&told.missing_ms),
        "{} ms",
        told.missing_ms
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn only_zeros_are_told_as_the_ear_hears_them() {
    let third_of_eight = Play {
        channel: 2,
        channels: 8,
        ..STEADY
    };
    for (play, only_zeros, heard) in [
        (
            Play {
                value: 0.0,
                ..STEADY
            },
            true,
            0,
        ),
        (third_of_eight, false, 25),
    ] {
        let microphone = started(&Fake::new(&[play]));
        let mut talk = microphone.open(Purpose::Talk).await.unwrap();
        assert!(!microphone.state().only_zeros);
        let told = Told::during(&mut talk, 3_300);
        assert_eq!(told.order, [Ok(heard)]);
        assert_eq!(microphone.state().only_zeros, only_zeros);
        assert_eq!(microphone.state().stage, Stage::Open);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_voice_command_is_answered_while_talk_waits_for_a_lost_microphone() {
    let mut plays = vec![Play {
        breaks: Some(300),
        ..STEADY
    }];
    plays.extend([REFUSING; 6]);
    plays.push(STEADY);
    let microphone = started(&Fake::new(&plays));
    let mut talk = microphone.open(Purpose::Talk).await.unwrap();
    Told::during(&mut talk, 600);
    assert_eq!(microphone.state().stage, Stage::Lost);
    let asked = Instant::now();
    let failure = microphone.open(Purpose::Command).await.err().unwrap();
    assert!(asked.elapsed() < Duration::from_millis(2_500));
    assert_eq!(failure.causes.len(), 3);
    let told = Told::during(&mut talk, 2_500);
    assert_eq!(told.order.last(), Some(&Ok(25)));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refused_microphone_is_asked_beside_the_other_one_and_returned_to() {
    let other = Play {
        value: 0.5,
        ..STEADY
    };
    let fake = Fake::new(&[REFUSING, REFUSING, REFUSING, other, REFUSING, STEADY]);
    fake.has(&["one", "windows"]);
    let microphone = Microphone::start(Setup {
        choice: Choice::saved("Windows WASAPI", "one"),
        clock: Clock::default(),
        microphones: fake.clone(),
    });
    let mut talk = microphone.open(Purpose::Talk).await.unwrap();
    assert!(microphone.state().fallback);
    let told = Told::during(&mut talk, 3_000);
    assert_eq!(told.order, [Ok(50), Err(LOST), Ok(25)]);
    assert!(!microphone.state().fallback);
    let (all, again) = (
        [Way::Wasapi, Way::Converted, Way::Mme],
        [Way::Wasapi, Way::Wasapi, Way::Converted, Way::Converted],
    );
    assert_eq!(fake.opened(), [&all[..], &again[..]].concat());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_call_from_before_the_replugging_says_nothing_about_the_new_one() {
    let hung_before = Play {
        hangs: Some(300),
        hangs_for: 11_000,
        ..STEADY
    };
    let hangs_after = Play {
        hangs: Some(2_300),
        ..STEADY
    };
    let breaks = Play {
        breaks: Some(1_500),
        ..STEADY
    };
    let fake = Fake::new(&[hung_before, STEADY, hangs_after, breaks, STEADY]);
    let microphone = started(&fake);
    let mut talk = microphone.open(Purpose::Talk).await.unwrap();
    Told::during(&mut talk, 4_400);
    fake.has(&[]);
    Told::during(&mut talk, 300);
    fake.has(&["one"]);
    Told::during(&mut talk, 8_300);
    assert_eq!(
        fake.opened(),
        [
            Way::Wasapi,
            Way::Converted,
            Way::Wasapi,
            Way::Converted,
            Way::Mme
        ]
    );
}
