use std::collections::HashSet;
use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use puripuly_base::voice::{VoiceEnd, VoiceId, Voiced};
use puripuly_base::{Channel, Time};
use puripuly_direct::Languages;
use puripuly_direct::machine::{Effect, Event, LaneId, LaneNews, Machine};

const LONGEST_MS: u64 = 30_000;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Input {
    Speak,
    Hush,
    Mute,
    MutedZeros,
    Stop,
    Ready(usize),
    Written(usize),
    Source(usize),
    Translation(usize),
    Break(usize),
    Gone(usize),
    Wait(u64),
}

#[derive(Clone, Debug, Default)]
struct Connection {
    live: Option<LaneId>,
    closing: Option<LaneId>,
    open: bool,
    writing: bool,
    spoken: bool,
    source: usize,
    translation: usize,
    failed: bool,
}

#[derive(Clone, Debug, Default)]
struct Turn {
    voice: Option<VoiceId>,
    lines: Vec<String>,
}

#[derive(Clone, Debug)]
struct Talk {
    now: Time,
    machine: Machine,
    connections: Vec<Connection>,
    turn: Turn,
    finished: Vec<Vec<String>>,
    stopped: bool,
}

impl Talk {
    fn new(channel: Channel, targets: usize) -> Self {
        let languages = Languages {
            source: "en".into(),
            targets: ["fr", "de"][..targets]
                .iter()
                .map(|code| (*code).into())
                .collect(),
        };
        Self {
            now: Time::ZERO,
            machine: Machine::new(channel, languages),
            connections: vec![Connection::default(); targets],
            turn: Turn::default(),
            finished: Vec::new(),
            stopped: false,
        }
    }

    fn next(&self, input: Input) -> Option<Self> {
        let mut talk = self.clone();
        for connection in &mut talk.connections {
            connection.failed = false;
        }
        let news = |lane, news| Event::Lane { lane, news };
        let event = match input {
            Input::Speak | Input::Hush | Input::MutedZeros if self.stopped => return None,
            Input::Speak => Event::Sound {
                samples: Arc::from([0.5]),
                voiced: true,
            },
            Input::Hush | Input::MutedZeros => Event::Sound {
                samples: Arc::from([if input == Input::Hush { 0.01 } else { 0.0 }]),
                voiced: false,
            },
            Input::Mute => Event::Paused,
            Input::Stop => {
                talk.stopped = true;
                Event::Stop
            }
            Input::Ready(index) => {
                let connection = &mut talk.connections[index];
                let lane = connection.live.filter(|_| !connection.open)?;
                connection.open = true;
                news(lane, LaneNews::Ready)
            }
            Input::Written(index) => {
                let connection = &mut talk.connections[index];
                if !std::mem::take(&mut connection.writing) {
                    return None;
                }
                news(connection.live?, LaneNews::Sent)
            }
            Input::Source(index) => {
                let connection = &mut talk.connections[index];
                if connection.source == 4 || !connection.spoken {
                    return None;
                }
                connection.source += 1;
                let text = format!("s{}. ", connection.source);
                news(
                    connection.live?,
                    LaneNews::Source {
                        text,
                        language: None,
                    },
                )
            }
            Input::Translation(index) => {
                let connection = &mut talk.connections[index];
                if connection.translation == 4 || !connection.spoken {
                    return None;
                }
                connection.translation += 1;
                let text = format!("t{index}{}. ", connection.translation);
                news(connection.live?, LaneNews::Translation(text))
            }
            Input::Break(index) => {
                let connection = &mut talk.connections[index];
                let lane = connection.live.take()?;
                news(lane, LaneNews::Released(None))
            }
            Input::Gone(index) => {
                let lane = talk.connections[index].closing.take()?;
                news(lane, LaneNews::Released(None))
            }
            Input::Wait(milliseconds) => {
                talk.pass(milliseconds);
                talk.check();
                return Some(talk);
            }
        };
        talk.happens(event);
        for (index, connection) in talk.connections.iter().enumerate() {
            let named = matches!(input, Input::Break(broken) if broken == index);
            let rested = named && self.turn.voice.is_none() && !connection.failed;
            assert!(
                rested || connection.failed == named,
                "{input:?} failed target {index}"
            );
        }
        if matches!(input, Input::Speak) {
            let hears = |connection: &Connection| !connection.open || connection.writing;
            assert!(
                talk.connections
                    .iter()
                    .all(|connection| connection.live.is_none() || hears(connection)),
                "speech did not reach every open session"
            );
        }
        talk.check();
        Some(talk)
    }

    fn pass(&mut self, milliseconds: u64) {
        let mut wakes = 0;
        let until = self.now.after(milliseconds);
        while let Some(wake) = self.machine.next_wake().filter(|wake| *wake <= until) {
            wakes += 1;
            assert!(wakes < 2_000, "time stands still at {wake:?}: {self:#?}");
            self.now = wake;
            self.happens(Event::Tick);
        }
        self.now = until;
    }

    fn happens(&mut self, event: Event) {
        let quiet = self.stopped && event != Event::Stop;
        for effect in self.machine.on_event(self.now, event) {
            assert!(!quiet, "{effect:?} after the stop");
            self.carry_out(effect);
        }
    }

    fn of(&mut self, lane: LaneId) -> (usize, &mut Connection) {
        self.connections
            .iter_mut()
            .enumerate()
            .find(|(_, connection)| connection.live == Some(lane))
            .expect("only live sessions are spoken to")
    }

    fn carry_out(&mut self, effect: Effect) {
        match effect {
            Effect::Open { lane, target } => {
                let connection = &mut self.connections[usize::from(&*target == "de")];
                assert!(
                    connection.live.is_none() && connection.closing.is_none(),
                    "two sessions of {target}"
                );
                *connection = Connection {
                    live: Some(lane),
                    source: connection.source,
                    translation: connection.translation,
                    ..Connection::default()
                };
            }
            Effect::Send { lane, .. } => {
                let (_, connection) = self.of(lane);
                assert!(connection.open && !connection.writing);
                connection.writing = true;
                connection.spoken = true;
            }
            Effect::Close { lane } => {
                let (_, connection) = self.of(lane);
                connection.closing = connection.live.take();
                connection.writing = false;
            }
            Effect::Failed { target, .. } => {
                self.connections[usize::from(&*target == "de")].failed = true;
            }
            Effect::Working { .. } => {}
            Effect::Voiced(Voiced::Began { voice, .. }) => {
                assert!(self.turn.voice.is_none(), "two turns at once");
                self.turn = Turn {
                    voice: Some(voice),
                    lines: Vec::new(),
                };
            }
            Effect::Voiced(Voiced::Text {
                voice,
                source,
                translations,
                ..
            }) => {
                assert_eq!(self.turn.voice, Some(voice));
                let lines: Vec<_> = std::iter::once(&source)
                    .chain(translations.iter())
                    .map(|line| line.to_string())
                    .collect();
                for (before, line) in self.turn.lines.iter().zip(&lines) {
                    assert!(line.starts_with(&**before), "{before} became {line}");
                }
                self.turn.lines = lines;
            }
            Effect::Voiced(Voiced::Ended { voice, end, .. }) => {
                let turn = std::mem::take(&mut self.turn);
                assert_eq!(turn.voice, Some(voice));
                assert_eq!(turn.lines.is_empty(), end == VoiceEnd::Nothing);
                assert_eq!(
                    end == VoiceEnd::Stopped,
                    self.stopped && !turn.lines.is_empty()
                );
                self.finished.push(turn.lines);
            }
        }
    }

    fn check(&self) {
        for connection in &self.connections {
            assert!(!self.stopped || connection.live.is_none());
        }
        assert!(!self.stopped || self.turn.voice.is_none());
        assert_eq!(
            self.machine.is_over(),
            self.stopped
                && self
                    .connections
                    .iter()
                    .all(|connection| connection.closing.is_none())
        );
        let turns: Vec<_> = self.finished.iter().chain([&self.turn.lines]).collect();
        for line in 0..=self.connections.len() {
            let said: Vec<_> = turns
                .iter()
                .filter_map(|lines| lines.get(line))
                .flat_map(|text| text.split(' '))
                .filter(|word| !word.is_empty())
                .collect();
            let mut distinct = said.clone();
            distinct.dedup();
            assert_eq!(said, distinct, "said twice");
        }
    }

    fn settles(&self) {
        let mut talk = self.clone();
        talk.pass(LONGEST_MS);
        assert!(talk.turn.voice.is_none(), "a turn never ends: {talk:#?}");
    }

    fn key(&self) -> u64 {
        let mut print = Fingerprint {
            now: self.now.0 as i64,
            hasher: DefaultHasher::new(),
            time: false,
        };
        write!(
            print,
            "{:?}",
            (&self.machine, &self.connections, &self.turn)
        )
        .unwrap();
        print.hasher.finish()
    }
}

struct Fingerprint {
    now: i64,
    hasher: DefaultHasher,
    time: bool,
}

impl Write for Fingerprint {
    fn write_str(&mut self, piece: &str) -> std::fmt::Result {
        match piece.parse::<i64>() {
            Ok(number) if self.time => (number - self.now)
                .max(-(LONGEST_MS as i64))
                .hash(&mut self.hasher),
            _ => piece.hash(&mut self.hasher),
        }
        if piece.starts_with(char::is_alphabetic) {
            self.time = piece == "Time";
        }
        Ok(())
    }
}

fn explore(first: Talk, depth: usize, waits: &[u64]) {
    let targets = first.connections.len();
    let mut inputs = vec![
        Input::Speak,
        Input::Hush,
        Input::Mute,
        Input::MutedZeros,
        Input::Stop,
    ];
    inputs.extend(waits.iter().map(|wait| Input::Wait(*wait)));
    for index in 0..targets {
        inputs.extend([
            Input::Ready(index),
            Input::Written(index),
            Input::Source(index),
            Input::Translation(index),
            Input::Break(index),
            Input::Gone(index),
        ]);
    }
    let mut known = HashSet::new();
    let mut states = vec![first];
    for _ in 0..depth {
        let following: Vec<_> = states
            .iter()
            .flat_map(|talk| inputs.iter().filter_map(|input| talk.next(*input)))
            .filter(|talk| known.insert(talk.key()))
            .collect();
        states = following;
    }
    for talk in &states {
        talk.settles();
    }
    println!("{targets} targets: {} states", known.len());
}

fn talking(channel: Channel, targets: usize) -> Talk {
    let mut talk = Talk::new(channel, targets).next(Input::Speak).unwrap();
    for index in 0..targets {
        for input in [
            Input::Ready(index),
            Input::Written(index),
            Input::Source(index),
        ] {
            talk = talk.next(input).unwrap();
        }
    }
    talk
}

#[test]
fn one_target_holds_in_every_order() {
    let waits = [700, 3_000, 9_000];
    explore(Talk::new(Channel::Own, 1), 7, &waits);
    explore(talking(Channel::Own, 1), 6, &waits);
}

#[test]
fn two_targets_hold_in_every_order() {
    let waits = [1_500, 5_000];
    explore(Talk::new(Channel::Peer, 2), 6, &waits);
    explore(talking(Channel::Peer, 2), 5, &waits);
}
