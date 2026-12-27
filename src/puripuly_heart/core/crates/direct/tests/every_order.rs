use std::collections::HashSet;
use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use puripuly_base::voice::{VoiceEnd, VoiceId, Voiced};
use puripuly_base::{Channel, Time};
use puripuly_direct::Languages;
use puripuly_direct::machine::{Effect, Event, LaneId, Machine, Sound};
use puripuly_services::LiveNews as LaneNews;

const LONGEST_MS: u64 = 30_000;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Input {
    Prepare,
    Speak,
    Hush,
    Mute,
    MutedZeros,
    Stop,
    Ready(usize),
    Written(usize),
    Source(usize),
    Translation(usize),
    MustGo(usize),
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
    must_go: bool,
    awaited: bool,
    left: bool,
    last: Option<f32>,
    owed: Option<Vec<f32>>,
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
    pieces: f32,
    spoke: Option<Time>,
}

impl Connection {
    fn hears(&mut self, pieces: &[Arc<[f32]>], newest: f32) {
        for piece in pieces {
            let number = piece[0];
            assert!(
                number == 0.0 || self.last.is_none_or(|last| number > last),
                "sound was sent twice"
            );
            if number > 0.0 {
                self.last = Some(number);
            }
            match &mut self.owed {
                Some(owed) => {
                    if owed.first() == Some(&number) {
                        owed.remove(0);
                        self.awaited = true;
                    }
                    assert!(
                        owed.first().is_none_or(|next| *next > number),
                        "speech was skipped"
                    );
                }
                None if number == newest => self.owed = Some(Vec::new()),
                None => {}
            }
        }
    }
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
            connections: vec![
                Connection {
                    owed: Some(Vec::new()),
                    ..Connection::default()
                };
                targets
            ],
            turn: Turn::default(),
            finished: Vec::new(),
            stopped: false,
            pieces: 1.0,
            spoke: None,
        }
    }

    fn next(&self, input: Input) -> Option<Self> {
        let mut talk = self.clone();
        for connection in &mut talk.connections {
            connection.failed = false;
            connection.left = false;
        }
        let news = |lane, news| Event::Lane { lane, news };
        let event = match input {
            Input::Prepare | Input::Speak | Input::Hush | Input::MutedZeros if self.stopped => {
                return None;
            }
            Input::Prepare => Event::Prepare,
            Input::Speak => {
                talk.pieces += 1.0;
                talk.spoke = Some(talk.now);
                for owed in talk.connections.iter_mut().filter_map(|c| c.owed.as_mut()) {
                    owed.push(talk.pieces);
                }
                Event::Sound {
                    samples: Arc::from([talk.pieces]),
                    voiced: true,
                }
            }
            Input::Hush => {
                talk.pieces += 1.0;
                Event::Sound {
                    samples: Arc::from([talk.pieces]),
                    voiced: false,
                }
            }
            Input::MutedZeros => Event::Sound {
                samples: Arc::from([0.0]),
                voiced: false,
            },
            Input::Mute => {
                for connection in &mut talk.connections {
                    connection.owed = None;
                }
                Event::Paused
            }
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
            Input::MustGo(index) => {
                let connection = &mut talk.connections[index];
                let lane = connection
                    .live
                    .filter(|_| connection.open && !connection.must_go)?;
                connection.must_go = true;
                news(lane, LaneNews::MustGo)
            }
            Input::Break(index) => {
                let connection = &mut talk.connections[index];
                let lane = connection.live.take()?;
                connection.owed = None;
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
        if matches!(input, Input::Hush | Input::MutedZeros) {
            assert!(
                talk.lanes() <= self.lanes(),
                "a session was opened without speech"
            );
        }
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

    fn lanes(&self) -> usize {
        self.connections
            .iter()
            .filter(|connection| connection.live.is_some())
            .count()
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
        if self.stopped {
            return;
        }
        let speaking = self.spoke.is_some_and(|at| self.now.since(at) <= 500);
        for connection in &mut self.connections {
            connection.awaited &= self.turn.voice.is_some();
            let unsent = connection.owed.as_ref().is_none_or(|owed| !owed.is_empty());
            if std::mem::take(&mut connection.left) {
                let known = connection.owed.is_some();
                assert!(!speaking, "left while somebody spoke");
                assert!(!connection.awaited, "left before the translation");
                assert!(!known || !unsent, "speech was lost with the old session");
            }
            let idle = !speaking && !unsent && !connection.writing && self.turn.voice.is_none();
            assert!(
                !(idle && connection.must_go && connection.live.is_some()),
                "a session that must go stayed"
            );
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
                    last: connection.last,
                    owed: connection.owed.take(),
                    ..Connection::default()
                };
            }
            Effect::Send { lane, sound } => {
                let newest = self.pieces;
                let (_, connection) = self.of(lane);
                assert!(connection.open && !connection.writing);
                connection.writing = true;
                connection.spoken = true;
                if let Sound::Heard(pieces) = sound {
                    connection.hears(&pieces, newest);
                }
            }
            Effect::Close { lane } => {
                let (_, connection) = self.of(lane);
                connection.closing = connection.live.take();
                connection.writing = false;
                connection.left = connection.must_go && connection.spoken;
            }
            Effect::Failed { target, .. } => {
                let connection = &mut self.connections[usize::from(&*target == "de")];
                connection.failed = true;
                connection.left = false;
                connection.owed = None;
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
                for connection in &mut self.connections {
                    connection.awaited = false;
                }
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
            pieces: self.pieces,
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
    pieces: f32,
    hasher: DefaultHasher,
    time: bool,
}

impl Write for Fingerprint {
    fn write_str(&mut self, piece: &str) -> std::fmt::Result {
        match piece.parse::<i64>() {
            Ok(number) if self.time => (number - self.now)
                .max(-(LONGEST_MS as i64))
                .hash(&mut self.hasher),
            Ok(_) => piece.hash(&mut self.hasher),
            Err(_) => match piece.parse::<f32>() {
                Ok(number) if number > 0.0 => {
                    ((self.pieces - number) as i64).hash(&mut self.hasher);
                }
                _ => piece.hash(&mut self.hasher),
            },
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
        Input::Prepare,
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
            Input::MustGo(index),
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
