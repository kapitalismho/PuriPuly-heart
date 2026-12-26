use std::collections::BTreeSet;

use puripuly_base::Time;
use puripuly_messages::VoicePhase;
use puripuly_settings::Hand;
use puripuly_voice::machine::{Effect, Event, Machine, Microphone};
use puripuly_voice::wire::{Frame, Kind, Lack, Undone};
use puripuly_voice::{Control, Decision, Done, Goal, Receipt, Said, Turn, Verdict, Wanted};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;
use uuid::Uuid;

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Told {
    stage: String,
    ready: bool,
    away: bool,
    phase: String,
    result: usize,
    launches: u64,
    sounds: u64,
    taps: u64,
    shows: u64,
    clears: u64,
    recognitions: u64,
    questions: u64,
    runs: u64,
    stops: u64,
}

struct Hands {
    now: Time,
    machine: Machine,
    turns: Vec<Turn>,
    session: Uuid,
    began: Time,
    seq: u64,
    epoch: u64,
    turn: u64,
    away: bool,
    listened: usize,
    launches: u64,
    sounds: u64,
    taps: u64,
    shows: u64,
    clears: u64,
    recognitions: u64,
    questions: u64,
    runs: u64,
    stops: u64,
}

impl State<Hands> for Told {
    fn from_driver(hands: &Hands) -> Result<Self> {
        let status = hands.machine.status();
        let result = status.result.map_or(0, |result| {
            let mut turns = hands.turns.iter();
            let place = turns.position(|turn| turn.to_string() == result.outcome.id);
            place.unwrap() + 1
        });
        Ok(Self {
            stage: status.state.to_owned(),
            ready: status.ready,
            away: hands.away,
            phase: match status.phase {
                VoicePhase::Idle => "idle",
                VoicePhase::Listening => "listening",
                VoicePhase::Heard => "heard",
            }
            .to_owned(),
            result,
            launches: hands.launches,
            sounds: hands.sounds,
            taps: hands.taps,
            shows: hands.shows,
            clears: hands.clears,
            recognitions: hands.recognitions,
            questions: hands.questions,
            runs: hands.runs,
            stops: hands.stops,
        })
    }
}

impl Hands {
    fn new() -> Self {
        let mut hands = Self {
            now: Time(1_000),
            machine: Machine::new(Uuid::nil()),
            turns: Vec::new(),
            session: Uuid::nil(),
            began: Time(0),
            seq: 0,
            epoch: 0,
            turn: 0,
            away: false,
            listened: 0,
            launches: 0,
            sounds: 0,
            taps: 0,
            shows: 0,
            clears: 0,
            recognitions: 0,
            questions: 0,
            runs: 0,
            stops: 0,
        };
        hands.send(Event::Wanted(Some(Hand::Left)));
        hands
    }

    fn send(&mut self, event: Event) {
        for effect in self.machine.on_event(self.now, event) {
            match effect {
                Effect::Launch(session, _) => {
                    self.session = session;
                    (self.seq, self.epoch, self.turn) = (0, 0, 0);
                    self.launches += 1;
                }
                Effect::TakeMicrophone => {
                    assert!(!self.away);
                    self.away = true;
                }
                Effect::GiveBackMicrophone => self.away = false,
                Effect::Record(turn) => {
                    assert_eq!(self.turns.last(), Some(&turn));
                    self.listened = self.turns.len();
                }
                Effect::Sound(_) => self.sounds += 1,
                Effect::Pulse(_) => self.taps += 1,
                Effect::Write(Some(_)) => self.shows += 1,
                Effect::Write(None) => self.clears += 1,
                Effect::Recognize(_) => self.recognitions += 1,
                Effect::Decide(..) => self.questions += 1,
                Effect::Run(_) => self.runs += 1,
                Effect::Stop(..) => self.stops += 1,
                _ => {}
            }
        }
    }

    fn frame(&mut self, kind: Kind) {
        self.seq += 1;
        self.send(Event::Input(Ok(Frame {
            seq: self.seq,
            ms: self.now.0 - self.began.0,
            epoch: self.epoch,
            turn: self.turn,
            kind,
        })));
    }

    fn free(&mut self) {
        let state = self.machine.status().state;
        if matches!(state, "started" | "waiting" | "lost") {
            self.epoch += 1;
            self.turn = 0;
        }
        self.frame(Kind::Rearmed);
    }

    fn reach(&mut self) {
        self.turn += 1;
        self.turns.push(Turn {
            session: self.session,
            epoch: self.epoch,
            number: self.turn,
        });
        self.frame(Kind::Candidate);
    }

    fn lose(&mut self, kind: Kind) {
        let (epoch, turn) = (self.epoch, std::mem::replace(&mut self.turn, 0));
        if matches!(kind, Kind::Waiting(_)) {
            self.epoch = 0;
        }
        self.frame(kind);
        (self.epoch, self.turn) = (epoch, turn);
    }

    fn press_again(&mut self) {
        self.turn += 1;
        self.frame(Kind::Candidate);
    }

    fn microphone(&mut self, id: usize, news: Microphone) {
        self.send(Event::Microphone(self.turns[id - 1], news));
    }

    fn recognized(&mut self, id: usize, clear: bool) {
        let result = clear
            .then(|| Said("captions on".into()))
            .ok_or("recognition_failed".into());
        self.send(Event::Recognized(self.turns[id - 1], result));
    }

    fn decided(&mut self, id: usize, accepted: bool) {
        let verdict = if accepted {
            Verdict::Accepted(Wanted {
                goals: vec![Goal::Switch(Control::Captions, true)],
                omissions: Vec::new(),
            })
        } else {
            Verdict::Rejected("no_intent".into())
        };
        let decision = Decision {
            verdict,
            route: Some("local"),
        };
        self.send(Event::Decided(self.turns[id - 1], decision));
    }

    fn carried_out(&mut self, id: usize, well: bool) {
        let receipt = Receipt {
            status: if well { Done::Applied } else { Done::Failed },
            reason: None,
            goals: Vec::new(),
        };
        self.send(Event::CarriedOut(self.turns[id - 1], receipt));
    }

    fn pass(&mut self, milliseconds: u64) {
        let until = self.now.after(milliseconds);
        let mut handled = BTreeSet::new();
        while let Some(at) = self.machine.next_wake().filter(|at| *at <= until) {
            assert!(handled.insert(at), "time stands still at {at:?}");
            self.now = at.max(self.now);
            self.send(Event::Tick);
        }
        self.now = until;
        self.send(Event::Tick);
    }
}

fn hand(name: &str) -> Option<Hand> {
    match name {
        "left" => Some(Hand::Left),
        "right" => Some(Hand::Right),
        _ => None,
    }
}

fn undone(reason: &str) -> Undone {
    match reason {
        "outside" => Undone::Outside,
        "brush" => Undone::Brush,
        _ => Undone::Limit,
    }
}

impl Driver for Hands {
    type State = Told;

    fn config() -> Config {
        Config {
            state: &["real::voice::c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init => *self = Hands::new(),
            programStarts => {
                self.began = self.now;
                let clock_ms = i64::try_from(self.now.0)?;
                self.frame(Kind::Started { clock_ms });
            },
            programEnds => self.send(Event::ProgramEnded("child_exited")),
            handIsFree => self.free(),
            controllerIsMissing => self.lose(Kind::Waiting(Lack::Runtime)),
            handReaches => self.reach(),
            buttonStillDown => self.press_again(),
            gestureIsMeant => self.frame(Kind::Admitted),
            handLetsGo => self.frame(Kind::Released),
            gestureEnds(reason: String) => self.frame(Kind::Cancelled(undone(&reason))),
            controllerIsLost => self.lose(Kind::Lost(Lack::Tracking)),
            microphoneOpens(id: usize) => self.microphone(id, Microphone::Open),
            microphoneEnds(reason: String) => {
                let news = match reason.as_str() {
                    "microphone_failed" => Microphone::Failed,
                    _ => Microphone::Interrupted,
                };
                self.microphone(self.listened, news);
            },
            soundComes(time: usize) => self.microphone(self.listened, Microphone::Sound(time * 16)),
            speechIsRecognized(id: usize, clear: bool) => self.recognized(id, clear),
            meaningIsDecided(id: usize, accepted: bool) => self.decided(id, accepted),
            commandIsCarriedOut(id: usize, well: bool) => self.carried_out(id, well),
            settingChanges(hand: String) => self.send(Event::Wanted(self::hand(&hand))),
            startsAgain => self.send(Event::StartAgain),
            microphoneIsReserved(reserved: bool) => self.send(Event::MicrophoneReserved(reserved)),
            appCloses => self.send(Event::Close),
            timePasses(milliseconds: u64) => self.pass(milliseconds),
        })
    }
}

#[quint_run(
    spec = "spec/voice.qnt",
    main = "real",
    max_samples = 500,
    max_steps = 50
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn commands_follow_the_spec() -> impl Driver {
    Hands::new()
}

#[quint_run(
    spec = "spec/voice.qnt",
    main = "real",
    step = "busyStep",
    max_samples = 500,
    max_steps = 50
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn commands_follow_the_spec_when_they_come_one_after_another() -> impl Driver {
    Hands::new()
}

#[quint_run(
    spec = "spec/voice.qnt",
    main = "real",
    step = "calmStep",
    max_samples = 500,
    max_steps = 50
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn finished_commands_follow_the_spec() -> impl Driver {
    Hands::new()
}
