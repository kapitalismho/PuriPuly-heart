use std::sync::Arc;

use puripuly_base::voice::Voiced;
use puripuly_base::{Channel, Time};
use puripuly_direct::Languages;
use puripuly_direct::machine::{Effect, Event, LaneId, LaneNews, Machine, Sound};

struct Talk {
    now: Time,
    machine: Machine,
    open: Option<LaneId>,
    opened: usize,
    closed: Vec<Time>,
    silence: Vec<Time>,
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
                Effect::Send { sound, .. } => {
                    if matches!(sound, Sound::Silence(_)) {
                        self.silence.push(self.now);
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
