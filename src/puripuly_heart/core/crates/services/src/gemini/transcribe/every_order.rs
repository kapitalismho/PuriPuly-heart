use std::collections::HashSet;

use puripuly_base::speech::{Block, Boundary, Interruption, Position, SegmentId};
use puripuly_base::{Channel, Time};
use puripuly_network::{Closed, Frame, SocketError};
use puripuly_recognition::{News, Order, Speech};
use serde_json::{Value, json};

use super::{Preview, Stage, Stream};
use crate::session::{Effect, Event, Machine};
use crate::wire::WireEvent;

const LIMIT: usize = 200_000;

#[derive(Clone, Copy, Debug)]
enum Input {
    Speak(f32),
    Pause(u64),
    Mute,
    Finish,
    Close,
    Written,
    Guess,
    Final,
    GoAway,
    Break,
    Wait(u64),
}

#[derive(Clone)]
struct Call {
    now: Time,
    stream: Stream,
    at: u64,
    reported: u64,
    writing: usize,
    unended: bool,
    talking: bool,
    owed: usize,
    said: Time,
    unit: Option<u64>,
    units: u64,
    frozen: bool,
    goodbye: bool,
    lost: bool,
    hung_up: bool,
}

impl Call {
    fn new(channel: Channel) -> Self {
        let mut call = Self {
            now: Time::ZERO,
            stream: Stream::new(Time::ZERO, channel, Value::Null),
            at: 0,
            reported: 0,
            writing: 0,
            unended: false,
            talking: false,
            owed: 0,
            said: Time::ZERO,
            unit: None,
            units: 0,
            frozen: false,
            goodbye: false,
            lost: false,
            hung_up: false,
        };
        call.happens(Event::Wire(WireEvent::Opened));
        call = call.next(Input::Written).unwrap();
        call.hears(json!({ "setupComplete": {} }));
        call
    }

    fn next(&self, input: Input) -> Option<Self> {
        let waiting = self.writing > 2 || self.at - self.reported > 2_048;
        if waiting && !matches!(input, Input::Written) {
            return None;
        }
        if self.lost && !matches!(input, Input::Wait(_)) {
            return None;
        }
        let mut call = self.clone();
        match input {
            Input::Speak(level) => {
                if call.owed > 1 {
                    return None;
                }
                if level > 0.0 {
                    call.talking = true;
                    call.said = call.now;
                }
                let block = Block {
                    at: Position(call.at),
                    heard: call.now,
                    samples: [level; 512].into(),
                    likeness: level,
                    voiced: level > 0.0,
                };
                call.at += 512;
                call.happens(Event::Order(Order::Sound {
                    segment: None,
                    block,
                }));
            }
            Input::Pause(silence_ms) => call.happens(Event::Order(Order::End {
                segment: SegmentId {
                    channel: Channel::Peer,
                    number: 0,
                },
                boundary: Boundary::Silence,
                silence_ms,
                length_ms: 1_000,
                expires: Time(u64::MAX),
            })),
            Input::Mute => {
                call.happens(Event::Order(Order::Interrupted(Interruption::Muted)));
            }
            Input::Finish => {
                let heard = call.stream.hears();
                let recent = call.now < call.said.after(10_000);
                let awaited = call.unit.is_some() || (call.talking || call.owed > 0) && recent;
                call.happens(Event::Order(Order::Finish));
                assert!(!heard || call.hung_up != awaited, "the stop waits wrongly");
            }
            Input::Close => call.happens(Event::Order(Order::Close)),
            Input::Written => {
                call.writing = call.writing.checked_sub(1)?;
                call.happens(Event::Wire(WireEvent::Said));
            }
            Input::Guess => call.hears(said("interimInputTranscription")),
            Input::Final => {
                call.owed = call.owed.saturating_sub(1);
                call.hears(said("inputTranscription"));
                assert!(call.hung_up || call.unit.is_none(), "a final was lost");
            }
            Input::GoAway => {
                call.goodbye = true;
                call.hears(json!({ "goAway": { "timeLeft": "5s" } }));
            }
            Input::Break => {
                let expected = !call.goodbye && !call.hung_up && call.stream.hears();
                call.happens(Event::Wire(WireEvent::Lost {
                    writing: false,
                    error: SocketError::Closed(Closed {
                        code: None,
                        reason: String::new(),
                    }),
                }));
                assert_eq!(call.lost, expected);
                call.lost = true;
            }
            Input::Wait(milliseconds) => {
                let until = call.now.after(milliseconds);
                while let Some(wake) = call.stream.wake().filter(|wake| *wake <= until) {
                    assert!(wake > call.now || call.now == self.now, "time stands still");
                    call.now = wake;
                    call.happens(Event::Tick);
                    assert!(call.stream.wake().is_none_or(|next| next > wake));
                }
                call.now = until;
            }
        }
        assert!(
            call.hung_up || call.stream.wake().is_some(),
            "nothing ends the call"
        );
        if call.writing == 0 && call.stream.hears() {
            assert_eq!(call.reported, call.at, "sound was not reported");
        }
        Some(call)
    }

    fn hears(&mut self, message: Value) {
        self.happens(Event::Wire(WireEvent::Heard(Frame::Text(
            message.to_string(),
        ))));
    }

    fn happens(&mut self, event: Event) {
        for effect in self.stream.on_event(self.now, event) {
            assert!(!self.hung_up && !self.lost, "{effect:?} after the end");
            match effect {
                Effect::Say(Frame::Text(text)) => {
                    self.writing += 1;
                    if text.contains("audioStreamEnd") {
                        assert!(std::mem::take(&mut self.unended), "an end without sound");
                        self.owed += usize::from(std::mem::take(&mut self.talking));
                    } else if text != "null" {
                        self.unended = true;
                    }
                }
                Effect::Hang(_) => self.hung_up = true,
                Effect::News(News::Lost(_)) => {
                    self.lost = true;
                    self.hung_up = true;
                    return;
                }
                Effect::News(news) => self.told(news),
                Effect::Note(_) => {}
                other => panic!("{other:?}"),
            }
        }
    }

    fn told(&mut self, news: News) {
        match news {
            News::Sent { up_to, .. } => {
                assert!(up_to.0 >= self.reported && up_to.0 <= self.at);
                self.reported = up_to.0;
            }
            News::Guess { speech, .. } => {
                self.speaks_of(speech);
                assert!(!self.frozen, "a frozen preview grew");
            }
            News::Frozen { unit } => {
                assert_eq!(self.unit, Some(unit));
                assert!(!std::mem::replace(&mut self.frozen, true));
            }
            News::Closed { speech, .. } => {
                self.speaks_of(speech);
                self.unit = None;
                self.frozen = false;
            }
            News::Ready(_) | News::Retiring => {}
            other => panic!("{other:?}"),
        }
    }

    fn speaks_of(&mut self, speech: Speech) {
        let Speech::Unit(number) = speech else {
            panic!("{speech:?}");
        };
        if self.unit.is_none() {
            assert_eq!(number, self.units, "units are numbered in order");
            self.units += 1;
        }
        assert_eq!(*self.unit.get_or_insert(number), number);
    }

    fn key(&self) -> impl Eq + std::hash::Hash + use<> {
        let left = |time: Time| time.0.saturating_sub(self.now.0);
        let stage = match self.stream.stage {
            Stage::Opening { until } => (0, left(until)),
            Stage::Open { until } => (1, left(until).min(10_000)),
            Stage::LastWords { until } => (2, left(until)),
            Stage::Leaving => (3, 0),
        };
        let preview = self.stream.unit.map(|unit| match unit.preview {
            Preview::Growing => (0, 0),
            Preview::EndsAt(end) => (1, left(end)),
            Preview::Frozen(_) => (2, 0),
        });
        let mine = (
            self.stream.unended,
            self.stream.muted,
            self.stream.told_to_go,
        );
        let recent = self
            .said
            .after(10_000)
            .since(self.now.min(self.said.after(10_000)));
        let owed = (self.talking, self.owed, recent);
        let waiting = (self.at - self.reported, self.writing, self.unended, owed);
        (
            stage,
            preview,
            mine,
            waiting,
            self.lost,
            self.hung_up,
            self.goodbye,
        )
    }
}

fn said(kind: &str) -> Value {
    json!({ "serverContent": { kind: { "text": "word" } } })
}

fn explore(channel: Channel) {
    let inputs = [
        Input::Speak(0.5),
        Input::Speak(0.0),
        Input::Pause(200),
        Input::Pause(600),
        Input::Mute,
        Input::Finish,
        Input::Close,
        Input::Written,
        Input::Guess,
        Input::Final,
        Input::GoAway,
        Input::Break,
        Input::Wait(1_000),
        Input::Wait(2_000),
        Input::Wait(600_000),
    ];
    let mut known = HashSet::new();
    let mut states = vec![Call::new(channel)];
    while !states.is_empty() {
        states = states
            .iter()
            .flat_map(|call| inputs.iter().filter_map(|input| call.next(*input)))
            .filter(|call| known.insert(call.key()))
            .collect();
        assert!(known.len() < LIMIT, "not every order was tried");
    }
    println!("{channel:?}: {} states", known.len());
}

#[test]
fn a_stream_of_self_holds_in_every_order() {
    explore(Channel::Own);
}

#[test]
fn a_stream_of_peer_holds_in_every_order() {
    explore(Channel::Peer);
}
