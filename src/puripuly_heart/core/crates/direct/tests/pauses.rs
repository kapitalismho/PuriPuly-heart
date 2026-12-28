use std::sync::Arc;

use puripuly_base::voice::Voiced;
use puripuly_base::{Channel, Time};
use puripuly_direct::Languages;
use puripuly_direct::machine::{Effect, Event, LaneId, Machine, Sound};
use puripuly_services::LiveNews as LaneNews;

struct Talk {
    now: Time,
    machine: Machine,
    open: Option<LaneId>,
    opened: usize,
    closed: Vec<Time>,
    silence: Vec<Time>,
    heard: Vec<(LaneId, f32)>,
    failures: usize,
    turns: usize,
}

impl Talk {
    fn new() -> Self {
        let languages = Languages {
            source: "ko".into(),
            targets: ["en".into()].into(),
        };
        let mut talk = Self {
            now: Time::ZERO,
            machine: Machine::new(Channel::Own, languages),
            open: None,
            opened: 0,
            closed: Vec::new(),
            silence: Vec::new(),
            heard: Vec::new(),
            failures: 0,
            turns: 0,
        };
        talk.speaks();
        talk
    }

    fn speaks(&mut self) {
        for _ in 0..20 {
            self.sound(0.5);
        }
    }

    fn sound(&mut self, level: f32) {
        self.happens(Event::Sound {
            samples: Arc::from(vec![level; 512]),
            voiced: level > 0.1,
        });
        self.pass(32);
    }

    fn translates(&mut self) {
        self.news(LaneNews::Translation("Good.".into()));
    }

    fn news(&mut self, news: LaneNews) {
        let lane = self.open.expect("no session is open");
        self.happens(Event::Lane { lane, news });
    }

    fn pass(&mut self, milliseconds: u64) {
        let until = self.now.after(milliseconds);
        while let Some(wake) = self.machine.next_wake().filter(|wake| *wake <= until) {
            self.now = wake;
            self.happens(Event::Tick);
        }
        self.now = until;
    }

    fn happens(&mut self, event: Event) {
        for effect in self.machine.on_event(self.now, event) {
            match effect {
                Effect::Open { lane, .. } => {
                    self.open = Some(lane);
                    self.opened += 1;
                    self.news(LaneNews::Ready);
                }
                Effect::Send { lane, sound } => {
                    match sound {
                        Sound::Silence(_) => self.silence.push(self.now),
                        Sound::Heard(pieces) => {
                            self.heard
                                .extend(pieces.iter().map(|piece| (lane, piece[0])));
                        }
                    }
                    self.news(LaneNews::Sent);
                }
                Effect::Close { .. } => {
                    self.closed.push(self.now);
                    self.news(LaneNews::Released(None));
                }
                Effect::Failed { .. } => self.failures += 1,
                Effect::Voiced(Voiced::Ended { .. }) => self.turns += 1,
                Effect::Voiced(_) | Effect::Working { .. } => {}
            }
        }
    }
}

#[test]
fn a_session_at_rest_is_closed_before_the_server_does_it() {
    let mut talk = Talk::new();
    talk.happens(Event::Paused);
    talk.translates();
    talk.pass(10_000);
    let last = *talk.silence.last().unwrap();
    talk.pass(120_000);
    assert_eq!(talk.closed, [last.after(100_000)]);
    talk.speaks();
    assert_eq!((talk.opened, talk.failures), (2, 0));
}

#[test]
fn a_session_that_must_go_waits_for_its_translation_and_leaves_no_gap() {
    let mut talk = Talk::new();
    talk.news(LaneNews::MustGo);
    for _ in 0..30 {
        talk.sound(0.01);
    }
    assert!(talk.closed.is_empty(), "a translation was awaited");
    talk.translates();
    let old = talk.open;
    let mut number = 1.0;
    while talk.closed.is_empty() {
        number += 1.0;
        assert!(number < 200.0, "the session never left");
        talk.happens(Event::Sound {
            samples: Arc::from(vec![number; 512]),
            voiced: false,
        });
        talk.pass(32);
    }
    assert_eq!((talk.turns, talk.failures, talk.opened), (1, 0, 1));
    let onset = number + 5.0;
    while number < onset + 10.0 {
        number += 1.0;
        talk.happens(Event::Sound {
            samples: Arc::from(vec![number; 512]),
            voiced: number > onset,
        });
        talk.pass(32);
    }
    assert_eq!((talk.opened, talk.failures), (2, 0));
    let new: Vec<_> = talk
        .heard
        .iter()
        .filter(|(lane, _)| Some(*lane) != old)
        .map(|(_, piece)| *piece)
        .collect();
    let first = onset - 14.0;
    let expected: Vec<_> = (0..25).map(|step| first + step as f32).collect();
    assert_eq!(new, expected, "sound was lost or doubled at the change");
    let twice = talk
        .heard
        .iter()
        .filter(|(lane, piece)| Some(*lane) == old && *piece >= first);
    assert_eq!(twice.count(), 0);
}

#[test]
fn a_session_that_must_go_and_has_nothing_to_say_leaves_at_once() {
    let mut talk = Talk::new();
    talk.translates();
    for _ in 0..200 {
        talk.sound(0.01);
    }
    assert!(talk.closed.is_empty());
    talk.news(LaneNews::MustGo);
    assert_eq!((talk.closed.len(), talk.failures), (1, 0));
}

#[test]
fn a_close_at_rest_is_no_failure() {
    let mut talk = Talk::new();
    talk.happens(Event::Paused);
    talk.translates();
    talk.pass(20_000);
    talk.news(LaneNews::Released(None));
    assert_eq!((talk.failures, talk.turns), (0, 1));
    talk.speaks();
    assert_eq!((talk.opened, talk.failures), (2, 0));
}

#[test]
fn a_close_before_the_translation_is_a_failure_even_when_muted() {
    let mut talk = Talk::new();
    talk.happens(Event::Paused);
    talk.pass(3_500);
    assert_eq!(talk.silence.len(), 30);
    talk.news(LaneNews::Released(None));
    assert_eq!(talk.failures, 1);
}

#[test]
fn a_close_while_the_microphone_is_open_is_a_failure() {
    let mut talk = Talk::new();
    talk.translates();
    for _ in 0..600 {
        talk.sound(0.01);
    }
    talk.news(LaneNews::Released(None));
    assert_eq!((talk.failures, talk.closed.len()), (1, 0));
}

#[test]
fn a_muted_microphone_does_not_hold_the_silence_back() {
    for blocks in [0, 13, 25, 38] {
        let mut talk = Talk::new();
        let muted = talk.now;
        talk.happens(Event::Paused);
        for _ in 0..blocks {
            talk.sound(0.0);
        }
        talk.pass(1_000);
        let silence: Vec<_> = talk.silence.iter().map(|at| at.since(muted)).collect();
        assert_eq!(silence[..8], [100, 200, 300, 400, 500, 600, 700, 800]);
    }
}
