use std::collections::HashSet;
use std::hash::{DefaultHasher, Hash, Hasher};

use puripuly_base::speech::{Boundary, SegmentId, Transcript};
use puripuly_base::{Failure, Time};
use puripuly_network::{Closed, Frame, SocketError, TransportError};
use puripuly_recognition::Speech;
use quint_connect::{Config, Driver, State, Step, quint_run, switch};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;

use super::machine::{CONNECTIONS, REUSE_MS, START_MS, run_task};
use super::*;
use crate::samples;
use crate::stand_in::{Caller, StandIn, Talk, notices_silence};

const SPOKEN: &[f32] = &[0.0; 512];

fn wishes(channel: Channel) -> Wishes {
    Wishes {
        channel,
        detects: false,
        hints: Vec::new(),
        hotwords: Vec::new(),
    }
}

fn order(event: crate::session::Event) -> Event {
    match event {
        crate::session::Event::Order(order) => Event::Order(order),
        other => panic!("{other:?} is not an order"),
    }
}

fn begin(number: u64) -> Event {
    order(samples::begin(number))
}

fn sound(number: u64, at: u64, samples: &[f32]) -> Event {
    order(samples::sound(number, at, samples))
}

fn end(number: u64) -> Event {
    order(samples::end(number, Boundary::Silence, 1_000))
}

fn heard(line: LineId, message: &Value) -> Event {
    Event::Wire(line, WireEvent::Heard(Frame::Text(message.to_string())))
}

fn says(line: LineId, event: &str, task: &str) -> Event {
    heard(line, &json!({"header": {"event": event, "task_id": task}}))
}

struct Room {
    machine: Machine,
    now: Time,
    line: LineId,
}

impl Room {
    fn new(channel: Channel) -> Self {
        Self::with(wishes(channel))
    }

    fn with(wishes: Wishes) -> Self {
        let mut machine = Machine::new(wishes, &"0".repeat(32));
        let Effect::Connect(line) = machine.begin() else {
            panic!("no connection was opened");
        };
        Self {
            machine,
            now: Time::ZERO,
            line,
        }
    }

    fn event(&mut self, event: Event) -> Vec<Effect> {
        self.machine.on_event(self.now, event)
    }

    fn asked(&mut self, number: u64) -> String {
        self.event(Event::Wire(self.line, WireEvent::Opened));
        self.event(begin(number));
        let effects = self.event(sound(number, 0, SPOKEN));
        let [Effect::Say(_, Frame::Text(hello))] = &effects[..] else {
            panic!("{effects:?}");
        };
        task_of(hello)
    }
}

fn task_of(frame: &str) -> String {
    let message: Value = serde_json::from_str(frame).unwrap();
    message["header"]["task_id"].as_str().unwrap().to_owned()
}

fn news(effects: Vec<Effect>) -> Vec<News> {
    let news = effects.into_iter().filter_map(|effect| match effect {
        Effect::News(news) => Some(news),
        _ => None,
    });
    news.collect()
}

fn lost(effects: Vec<Effect>) -> Refusal {
    let lost = news(effects).into_iter().find_map(|news| match news {
        News::Lost(refusal) => Some(refusal),
        _ => None,
    });
    lost.expect("the session was not lost")
}

#[test]
fn the_first_message_is_that_of_python() {
    for case in samples::values("qwen/openings.json") {
        let channel = samples::channel(&case);
        let source = samples::spoken(&case);
        let host = match (case["host"].as_str(), case["region"].as_str()) {
            (Some(host), _) => host,
            (None, Some("singapore")) => "dashscope-intl.aliyuncs.com",
            _ => "dashscope.aliyuncs.com",
        };
        let service = Qwen::new(
            HttpClients::new(),
            host,
            Secret::new("synthetic-key"),
            samples::terms(&case),
        );
        let Ok((line, url)) = service.line() else {
            panic!("the address is right");
        };
        assert_eq!(url.as_str(), case["address"]);
        assert_eq!(
            line.headers[AUTHORIZATION],
            *case["headers"]["Authorization"].as_str().unwrap()
        );
        let wishes = service.wishes(channel, &service.hotwords, &source);
        let Frame::Text(hello) = run_task(&wishes, "task") else {
            panic!("the first message is text");
        };
        let hello: Value = serde_json::from_str(&hello).unwrap();
        assert_eq!(hello, case["message"], "{case}");
    }
}

#[test]
fn answers_become_the_text_python_makes_of_them() {
    for (number, case) in samples::values("qwen/texts.json").iter().enumerate() {
        let mut room = Room::new(samples::channel(case));
        let task = room.asked(1);
        room.event(says(room.line, "task-started", &task));
        for (place, step) in case["steps"].as_array().unwrap().iter().enumerate() {
            let place = format!("case {number} step {place}: {step}");
            if step == "end" {
                room.event(end(1));
                continue;
            }
            let mut message = step["message"].clone();
            message["header"]["task_id"] = json!(task);
            let told = news(room.event(heard(room.line, &message)));
            let mut expected = step["heard"].as_array().unwrap().iter();
            for news in &told {
                match news {
                    News::Guess {
                        transcript,
                        settled,
                        ..
                    } => {
                        let expected = expected.next().expect(&place);
                        assert_eq!(expected["guess"], *transcript.text, "{place}");
                        let stable = *settled == transcript.text.len();
                        assert_eq!(stable, expected["stable"], "{place}");
                    }
                    News::Closed { outcome, .. } => {
                        let expected = expected.next().expect(&place);
                        let (names, text) = match outcome {
                            Outcome::Final(transcript) => (["final"; 2], &*transcript.text),
                            Outcome::Partial(transcript, _) => {
                                (["degraded", "failed"], &*transcript.text)
                            }
                            Outcome::Failed(_) => (["failed"; 2], ""),
                            Outcome::Empty => (["empty"; 2], ""),
                            other => panic!("{other:?}"),
                        };
                        let name = expected["outcome"].as_str().unwrap();
                        assert!(names.contains(&name), "{names:?} {place}");
                        assert_eq!(text, expected["text"], "{place}");
                    }
                    News::Retiring | News::Lost(_) => {}
                    other => panic!("{other:?}: {place}"),
                }
            }
            let left: Vec<_> = expected.filter(|told| told["keeps"] != true).collect();
            assert!(left.is_empty(), "{left:?} {place}");
        }
    }
}

#[test]
fn a_heard_language_is_told_of_its_sentence() {
    type Said = &'static [(&'static str, Option<&'static str>)];
    type Runs = &'static [(&'static str, &'static str)];
    let cases: [(bool, Said, Runs); 10] = [
        (
            true,
            &[("Hello.", Some("en")), ("How are you?", Some(" EN "))],
            &[("Hello. How are you?", "en")],
        ),
        (
            true,
            &[("Hello.", Some("en")), ("반가워요.", Some("ko"))],
            &[("Hello.", "en"), ("반가워요.", "ko")],
        ),
        (true, &[("你好。", Some("zh"))], &[("你好。", "zh")]),
        (true, &[("Okay, wow.", Some("fil"))], &[]),
        (true, &[("Hello.", Some("unknown"))], &[]),
        (true, &[("Hello.", Some(""))], &[]),
        (true, &[("Hello.", None)], &[]),
        (
            true,
            &[("Hello.", Some("en")), ("Hm.", None)],
            &[("Hello.", "en")],
        ),
        (
            true,
            &[("Hm.", None), ("Hello.", Some("en"))],
            &[(" Hello.", "en")],
        ),
        (false, &[("Hello.", Some("ko"))], &[]),
    ];
    for (detects, said, expected) in cases {
        let mut room = Room::with(Wishes {
            detects,
            ..wishes(Channel::Peer)
        });
        let task = room.asked(1);
        room.event(says(room.line, "task-started", &task));
        for (number, (text, language)) in said.iter().enumerate() {
            let message = json!({
                "header": {"event": "result-generated", "task_id": task},
                "payload": {"output": {"sentence": {
                    "sentence_id": number + 1,
                    "sentence_end": true,
                    "text": text,
                    "language": language,
                }}},
            });
            room.event(heard(room.line, &message));
        }
        room.event(end(1));
        let told = news(room.event(says(room.line, "task-finished", &task)));
        let [
            News::Closed {
                outcome: Outcome::Final(transcript),
                ..
            },
        ] = &told[..]
        else {
            panic!("{told:?}");
        };
        let runs = transcript.languages.iter();
        let runs: Vec<_> = runs
            .map(|run| (&transcript.text[run.text.clone()], &*run.language))
            .collect();
        assert_eq!(runs, expected, "{said:?}");
    }
}

#[test]
fn only_live_text_gets_its_swapped_marks_and_spaces_back() {
    let mut room = Room::new(Channel::Peer);
    let task = room.asked(1);
    room.event(says(room.line, "task-started", &task));
    for (said, ended, expected) in [
        ("Yeah ,sounds good .Next", false, "Yeah, sounds good. Next"),
        ("Take .5 mg of .com", false, "Take .5 mg of .com"),
        ("I use .NET.", true, "I use .NET."),
    ] {
        let message = json!({
            "header": {"event": "result-generated", "task_id": task},
            "payload": {"output": {"sentence": {
                "sentence_id": 1,
                "sentence_end": ended,
                "text": said,
            }}},
        });
        let told = news(room.event(heard(room.line, &message)));
        let [News::Guess { transcript, .. }] = &told[..] else {
            panic!("{told:?}");
        };
        assert_eq!(&*transcript.text, expected);
    }
}

#[test]
fn failures_are_judged_as_python_judges_them() {
    for case in samples::values("qwen/failures.json") {
        let mut room = Room::new(Channel::Peer);
        let refusal = if let Some(code) = case["native"].as_str() {
            let task = room.asked(1);
            let failed = json!({
                "header": {"event": "task-failed", "task_id": task, "error_code": code},
            });
            let early = lost(room.event(heard(room.line, &failed)));
            let mut late = Room::new(Channel::Peer);
            late.asked(1);
            late.event(says(late.line, "task-started", &task));
            assert!(lost(late.event(heard(late.line, &failed))).again, "{case}");
            early
        } else {
            let error = if let Some(status) = case["status"].as_u64() {
                SocketError::Refused {
                    status: status as u16,
                    body: String::new(),
                }
            } else if case["transport"] == "timeout" {
                SocketError::Transport(TransportError::Timeout)
            } else if case["transport"] == "network" {
                SocketError::Transport(TransportError::Network)
            } else {
                SocketError::Closed(Closed {
                    code: case["close"].as_u64().map(|code| code as u16),
                    reason: String::new(),
                })
            };
            lost(room.event(Event::Wire(room.line, WireEvent::Refused(error))))
        };
        assert_eq!(refusal.again, case["again"], "{case}");
        assert_eq!(refusal.failure.code, case["code"], "{case}");
        assert_eq!(refusal.rest, Some(Duration::from_secs(30)));
        for (name, value) in case["fields"].as_object().unwrap() {
            assert_eq!(&refusal.failure.fields[name], value, "{case}");
        }
    }
}

#[test]
fn an_outage_behind_a_proxy_is_passing() {
    let error = SocketError::Transport(TransportError::Proxy);
    let mut room = Room::new(Channel::Own);
    let refusal = lost(room.event(Event::Wire(room.line, WireEvent::Refused(error))));
    assert!(refusal.again);
    assert_eq!(refusal.failure.fields["qwen_failure_kind"], "proxy");
}

#[test]
fn a_connection_older_than_the_reuse_time_is_replaced() {
    for (idle, reused) in [(REUSE_MS - 1, true), (REUSE_MS, false)] {
        let mut room = Room::new(Channel::Peer);
        let task = room.asked(1);
        room.event(says(room.line, "task-started", &task));
        room.event(end(1));
        room.event(says(room.line, "task-finished", &task));
        room.now = Time(idle);
        room.event(begin(2));
        let effects = room.event(sound(2, 512, SPOKEN));
        let said = |effect: &Effect| matches!(effect, Effect::Say(line, _) if *line == room.line);
        let fresh = |effect: &Effect| matches!(effect, Effect::Connect(_));
        assert_eq!(effects.iter().any(said), reused, "{effects:?}");
        assert_eq!(effects.iter().any(fresh), !reused, "{effects:?}");
    }
}

#[derive(Clone, Debug)]
struct Asked {
    id: String,
    segment: Option<usize>,
    started: bool,
    finishing: bool,
    text: String,
}

#[derive(Clone, Debug)]
struct Net {
    line: LineId,
    open: bool,
    closing: bool,
    hung_up: bool,
    rested: Time,
    task: Option<Asked>,
}

#[derive(Clone, Debug, Default)]
struct Spoken {
    given: u64,
    received: u64,
    told_sent: bool,
    ended: bool,
    closed: bool,
}

#[derive(Clone, Debug)]
struct World {
    now: Time,
    machine: Machine,
    nets: Vec<Net>,
    spoken: Vec<Spoken>,
    ready: bool,
    retiring: bool,
    lost: bool,
    ordered_away: bool,
    dropped: bool,
    over: bool,
}

#[derive(Clone, Copy, Debug)]
enum Input {
    Begin,
    Sound,
    End,
    Finish,
    Close,
    Opens(usize),
    Refuses(usize),
    Starts(usize),
    Sentence(usize),
    Finishes(usize),
    Fails(usize),
    Drops(usize),
    Gone(usize),
    ToNextWake,
}

impl World {
    fn new() -> Self {
        let mut machine = Machine::new(wishes(Channel::Peer), &"0".repeat(32));
        let begun = machine.begin();
        let mut world = Self {
            now: Time::ZERO,
            machine,
            nets: Vec::new(),
            spoken: Vec::new(),
            ready: false,
            retiring: false,
            lost: false,
            ordered_away: false,
            dropped: false,
            over: false,
        };
        world.take(vec![begun]);
        world
    }

    fn unclosed(&self) -> usize {
        self.spoken.iter().filter(|spoken| !spoken.closed).count()
    }

    fn inputs(&self) -> Vec<Input> {
        let mut inputs = Vec::new();
        if self.over {
            return inputs;
        }
        let speaking = self.spoken.last().filter(|spoken| !spoken.ended);
        if self.ready && !self.retiring && !self.lost && !self.ordered_away {
            if speaking.is_none() && self.spoken.len() < 3 && self.unclosed() < CONNECTIONS {
                inputs.push(Input::Begin);
            }
            inputs.push(Input::Finish);
        }
        if let Some(spoken) = speaking
            && !self.ordered_away
        {
            if spoken.given < 2 {
                inputs.push(Input::Sound);
            }
            inputs.push(Input::End);
        }
        if !self.dropped {
            inputs.push(Input::Close);
        }
        for (at, net) in self.nets.iter().enumerate() {
            if net.closing {
                inputs.push(Input::Gone(at));
            }
            if !net.open {
                if !net.closing {
                    inputs.extend([Input::Opens(at), Input::Refuses(at)]);
                }
                continue;
            }
            inputs.push(Input::Drops(at));
            if let Some(task) = &net.task {
                if !task.started {
                    inputs.push(Input::Starts(at));
                } else if task.text.len() < 2 {
                    inputs.push(Input::Sentence(at));
                }
                if task.finishing {
                    inputs.push(Input::Finishes(at));
                }
                inputs.push(Input::Fails(at));
            }
        }
        if self.machine.next_wake().is_some() {
            inputs.push(Input::ToNextWake);
        }
        inputs
    }

    fn after(&self, input: Input) -> Self {
        let mut world = self.clone();
        let from_wire = |at: usize, event| Event::Wire(self.nets[at].line, event);
        let task = |at: usize| self.nets[at].task.clone().unwrap();
        let speaking = self.spoken.len() as u64;
        let event = match input {
            Input::Begin => {
                world.spoken.push(Spoken::default());
                begin(speaking + 1)
            }
            Input::Sound => {
                let given = &mut world.spoken.last_mut().unwrap().given;
                *given += 1;
                sound(speaking, *given, &[speaking as f32 / 10.0])
            }
            Input::End => {
                world.spoken.last_mut().unwrap().ended = true;
                end(speaking)
            }
            Input::Finish => {
                world.ordered_away = true;
                for spoken in &mut world.spoken {
                    spoken.ended = true;
                }
                Event::Order(Order::Finish)
            }
            Input::Close => {
                world.ordered_away = true;
                world.dropped = true;
                Event::Order(Order::Close)
            }
            Input::Opens(at) => {
                world.nets[at].open = true;
                world.nets[at].rested = self.now;
                from_wire(at, WireEvent::Opened)
            }
            Input::Refuses(at) => {
                world.nets[at].closing = true;
                let error = SocketError::Transport(TransportError::Network);
                from_wire(at, WireEvent::Refused(error))
            }
            Input::Starts(at) => {
                world.nets[at].task.as_mut().unwrap().started = true;
                says(self.nets[at].line, "task-started", &task(at).id)
            }
            Input::Sentence(at) => {
                let text = &mut world.nets[at].task.as_mut().unwrap().text;
                text.push('가');
                let sentence = json!({"sentence_id": 1, "text": "가", "sentence_end": true});
                let message = json!({
                    "header": {"event": "result-generated", "task_id": task(at).id},
                    "payload": {"output": {"sentence": sentence}},
                });
                heard(self.nets[at].line, &message)
            }
            Input::Finishes(at) => {
                world.nets[at].task = None;
                world.nets[at].rested = self.now;
                says(self.nets[at].line, "task-finished", &task(at).id)
            }
            Input::Fails(at) => {
                world.nets[at].task = None;
                says(self.nets[at].line, "task-failed", &task(at).id)
            }
            Input::Drops(at) => {
                world.nets[at].open = false;
                world.nets[at].closing = true;
                let error = SocketError::Transport(TransportError::Network);
                let writing = false;
                from_wire(at, WireEvent::Lost { writing, error })
            }
            Input::Gone(at) => {
                world.nets.remove(at);
                from_wire(at, WireEvent::Gone)
            }
            Input::ToNextWake => {
                world.now = self.machine.next_wake().unwrap().max(self.now);
                Event::Tick
            }
        };
        let effects = world.machine.on_event(world.now, event);
        if let Input::Finishes(at) = input
            && !self.nets[at].closing
            && !self.dropped
        {
            let task = task(at);
            let segment = task.segment.unwrap() as u64;
            let transcript = Transcript {
                text: task.text.as_str().into(),
                ..Transcript::default()
            };
            let outcome = match task.text.as_str() {
                "" => Outcome::Empty,
                _ => Outcome::Final(transcript),
            };
            let closed = News::Closed {
                speech: Speech::Segment(samples::segment(segment)),
                outcome,
                joined: Vec::new(),
            };
            assert!(effects.contains(&Effect::News(closed)), "{effects:?}");
        }
        world.take(effects);
        world
    }

    fn net(&mut self, line: LineId) -> &mut Net {
        let net = self.nets.iter_mut().find(|net| net.line == line);
        net.expect("a gone connection was used")
    }

    fn spoken(&mut self, segment: SegmentId) -> &mut Spoken {
        &mut self.spoken[segment.number as usize - 1]
    }

    fn take(&mut self, effects: Vec<Effect>) {
        for effect in effects {
            assert!(!self.over, "{effect:?} after the end");
            match effect {
                Effect::Connect(line) => {
                    let rested = self.now;
                    self.nets.push(Net {
                        line,
                        open: false,
                        closing: false,
                        hung_up: false,
                        rested,
                        task: None,
                    });
                    let used = self.nets.iter().filter(|net| !net.closing).count();
                    assert!(used <= CONNECTIONS, "{used} connections");
                }
                Effect::Say(line, Frame::Text(frame)) => self.asks(line, &frame),
                Effect::Say(line, Frame::Binary(sound)) => {
                    let level = i16::from_le_bytes([sound[0], sound[1]]);
                    let segment = (f32::from(level) / 3_276.0).round() as usize;
                    let task = self.net(line).task.as_mut().expect("sound without a task");
                    assert!(task.started && !task.finishing, "{task:?}");
                    assert_eq!(*task.segment.get_or_insert(segment), segment);
                    self.spoken[segment - 1].received += 1;
                }
                Effect::Close(line) => {
                    let net = self.net(line);
                    assert!(!net.hung_up, "closed twice");
                    net.hung_up = true;
                    net.closing = true;
                }
                Effect::News(news) => self.told(news),
                Effect::End => {
                    assert!(self.nets.is_empty(), "left behind {:?}", self.nets);
                    self.over = true;
                }
            }
        }
        if self.over && !self.dropped {
            for spoken in &self.spoken {
                assert!(spoken.closed || self.lost && !spoken.told_sent, "{self:?}");
            }
        }
    }

    fn asks(&mut self, line: LineId, frame: &str) {
        let now = self.now;
        let net = self.net(line);
        assert!(net.open && !net.closing, "{net:?}");
        if frame.contains("run-task") {
            assert!(net.task.is_none(), "a second task on one connection");
            assert!(now.since(net.rested) < REUSE_MS, "an old connection");
            net.task = Some(Asked {
                id: task_of(frame),
                segment: None,
                started: false,
                finishing: false,
                text: String::new(),
            });
            return;
        }
        let task = net.task.as_mut().expect("nothing to finish");
        assert!(task.id == task_of(frame) && !task.finishing);
        task.finishing = true;
        let segment = task.segment.unwrap();
        let spoken = &self.spoken[segment - 1];
        assert_eq!(spoken.received, spoken.given, "sound was left out");
    }

    fn told(&mut self, news: News) {
        assert!(!self.lost, "{news:?} after the loss");
        match news {
            News::Ready(_) => self.ready = true,
            News::Sent { segment, .. } => self.spoken(segment.unwrap()).told_sent = true,
            News::Closed {
                speech: Speech::Segment(segment),
                ..
            } => {
                let spoken = self.spoken(segment);
                assert!(!spoken.closed, "closed twice");
                spoken.closed = true;
            }
            News::Retiring => self.retiring = true,
            News::Lost(_) => {
                self.lost = true;
                let sent = |spoken: &Spoken| spoken.told_sent && !spoken.closed;
                assert!(!self.spoken.iter().any(sent), "lost with a segment open");
            }
            _ => {}
        }
    }
}

#[test]
fn no_order_of_events_breaks_the_two_connections() {
    let mut known = HashSet::new();
    let mut ahead = std::collections::VecDeque::from([World::new()]);
    let mut ended = 0;
    while let Some(world) = ahead.pop_front() {
        ended += usize::from(world.over);
        let inputs = world.inputs();
        assert!(world.over || !inputs.is_empty(), "stuck {world:?}");
        for input in inputs {
            let next = world.after(input);
            let mut hasher = DefaultHasher::new();
            for part in format!("{next:?}").split("Failure { id: ") {
                part.split_once(", component")
                    .unwrap_or(("", part))
                    .1
                    .hash(&mut hasher);
            }
            if known.len() < 60_000 && known.insert(hasher.finish()) {
                ahead.push_back(next);
            }
        }
    }
    assert!(ended > 1_000, "{ended}");
}

#[test]
fn a_task_that_does_not_start_in_time_gives_the_segment_back() {
    let mut room = Room::new(Channel::Own);
    room.asked(1);
    assert_eq!(room.machine.next_wake(), Some(Time(START_MS)));
    room.now = Time(START_MS);
    let told = news(room.event(Event::Tick));
    let [News::Retiring, News::Lost(refusal)] = &told[..] else {
        panic!("{told:?}");
    };
    assert!(refusal.again && refusal.rest.is_none());
    assert_eq!(cause(&refusal.failure), "provider_not_ready");
}

fn cause(failure: &Failure) -> &str {
    failure.fields["recognition_cause"].as_str().unwrap()
}

fn service(server: &StandIn) -> Qwen {
    let address = format!("ws://127.0.0.1:{}/inference", server.port);
    Qwen::at(HttpClients::new(), address, Secret::new("key"), Vec::new())
}

#[tokio::test]
async fn a_line_does_not_ping_as_in_python() {
    let server = StandIn::new().await;
    let Ok((line, _)) = service(&server).line() else {
        panic!("the address is right");
    };
    assert_eq!(notices_silence(&line).await, None);
}

async fn starts_task(caller: &mut Caller) -> Value {
    let hello = caller.read().await;
    assert_eq!(hello["header"]["action"], "run-task");
    let task = hello["header"]["task_id"].clone();
    caller
        .tell(json!({"header": {"event": "task-started", "task_id": task}}))
        .await;
    task
}

async fn says_one_sentence(caller: &mut Caller, task: &Value, text: &str) {
    let sentence = json!({"sentence_id": 1, "text": text, "sentence_end": true});
    let message = json!({
        "header": {"event": "result-generated", "task_id": task},
        "payload": {"output": {"sentence": sentence}},
    });
    caller.tell(message).await;
}

async fn finishes_task(caller: &mut Caller, task: &Value) {
    let goodbye = caller.read().await;
    assert_eq!(goodbye["header"]["action"], "finish-task");
    caller
        .tell(json!({"header": {"event": "task-finished", "task_id": task}}))
        .await;
}

async fn is_told(talk: &mut Talk, number: u64, text: &str) {
    let guess = talk.news().await;
    assert!(matches!(guess, News::Guess { .. }), "{guess:?}");
    let News::Closed {
        speech: Speech::Segment(segment),
        outcome: Outcome::Final(transcript),
        ..
    } = talk.news().await
    else {
        panic!("the segment was not closed with its text");
    };
    assert_eq!(segment, samples::segment(number));
    assert_eq!(&*transcript.text, text);
}

#[tokio::test]
async fn one_connection_serves_segment_after_segment_and_a_second_overlaps() {
    let server = StandIn::new().await;
    let mut talk = Talk::open(&service(&server), Channel::Peer);
    let mut first = server.answer().await;
    assert_eq!(first.asked.headers()["authorization"], "Bearer key");
    talk.is_ready().await;
    for number in [1, 2] {
        talk.begin(number);
        talk.sound(number);
        let task = starts_task(&mut first).await;
        assert_eq!(first.heard().await.len(), 1_024);
        assert!(matches!(talk.news().await, News::Sent { .. }));
        talk.end(number);
        says_one_sentence(&mut first, &task, "said").await;
        finishes_task(&mut first, &task).await;
        is_told(&mut talk, number, "said").await;
    }
    talk.begin(3);
    talk.sound(3);
    let early = starts_task(&mut first).await;
    assert!(matches!(first.heard().await, Message::Binary(_)));
    talk.end(3);
    talk.begin(4);
    talk.sound(4);
    let mut second = server.answer().await;
    let late = starts_task(&mut second).await;
    assert!(matches!(second.heard().await, Message::Binary(_)));
    talk.order(Order::Finish);
    for news in [talk.news().await, talk.news().await] {
        assert!(matches!(news, News::Sent { .. }), "{news:?}");
    }
    says_one_sentence(&mut second, &late, "fourth").await;
    finishes_task(&mut second, &late).await;
    is_told(&mut talk, 4, "fourth").await;
    says_one_sentence(&mut first, &early, "third").await;
    finishes_task(&mut first, &early).await;
    is_told(&mut talk, 3, "third").await;
    first.is_left().await;
    talk.is_quiet().await;
    second.is_left().await;
    assert_eq!(talk.news().await, News::Released);
}

#[tokio::test]
async fn a_refused_key_is_told_and_not_tried_again() {
    let server = StandIn::new().await;
    let mut talk = Talk::open(&service(&server), Channel::Peer);
    server.reply("401 Unauthorized", "{}").await;
    let News::Lost(refusal) = talk.news().await else {
        panic!("the refusal was not told");
    };
    assert_eq!(refusal.failure.code, "stt.auth");
    assert_eq!(refusal.failure.status, Some(401));
    assert!(!refusal.again);
    assert_eq!(talk.news().await, News::Released);
    server.nobody_calls().await;
}

#[tokio::test]
async fn a_cut_connection_keeps_what_was_said() {
    let server = StandIn::new().await;
    let mut talk = Talk::open(&service(&server), Channel::Own);
    let mut caller = server.answer().await;
    talk.is_ready().await;
    talk.begin(1);
    talk.sound(1);
    let task = starts_task(&mut caller).await;
    assert!(matches!(caller.heard().await, Message::Binary(_)));
    assert!(matches!(talk.news().await, News::Sent { .. }));
    says_one_sentence(&mut caller, &task, "half").await;
    assert!(matches!(talk.news().await, News::Guess { .. }));
    caller.cut();
    let News::Closed {
        outcome: Outcome::Partial(transcript, failure),
        ..
    } = talk.news().await
    else {
        panic!("the segment was not closed");
    };
    assert_eq!(&*transcript.text, "half");
    assert_eq!(failure.code, "stt.network");
    assert_eq!(talk.news().await, News::Retiring);
    let News::Lost(refusal) = talk.news().await else {
        panic!("the loss was not told");
    };
    assert!(refusal.again && refusal.rest.is_none());
    assert_eq!(talk.news().await, News::Released);
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
struct Ordered {
    what: String,
    line: u64,
    segment: u64,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Told {
    orders: Vec<Ordered>,
}

struct Pool {
    now: Time,
    machine: Machine,
    lines: Vec<(LineId, String)>,
    live: Vec<usize>,
    begun: u64,
    orders: Vec<Ordered>,
}

impl State<Pool> for Told {
    fn from_driver(pool: &Pool) -> quint_connect::Result<Self> {
        let orders = pool.orders.clone();
        Ok(Self { orders })
    }
}

impl Pool {
    fn new() -> Self {
        let mut machine = Machine::new(wishes(Channel::Peer), &"0".repeat(32));
        let begun = machine.begin();
        let mut pool = Self {
            now: Time::ZERO,
            machine,
            lines: Vec::new(),
            live: Vec::new(),
            begun: 0,
            orders: Vec::new(),
        };
        pool.take(vec![begun]);
        pool.orders.clear();
        pool
    }

    fn event(&mut self, event: Event) {
        self.orders.clear();
        let effects = self.machine.on_event(self.now, event);
        self.take(effects);
    }

    fn place(&self, line: LineId) -> u64 {
        let place = self.lines.iter().position(|(known, _)| *known == line);
        place.map_or(0, |place| place as u64 + 1)
    }

    fn take(&mut self, effects: Vec<Effect>) {
        for effect in effects {
            let (what, line, segment) = match effect {
                Effect::Connect(line) => {
                    self.live.push(self.lines.len());
                    self.lines.push((line, String::new()));
                    ("dial", self.place(line), 0)
                }
                Effect::Close(line) => ("hang up", self.place(line), 0),
                Effect::Say(line, Frame::Text(frame)) => {
                    let place = self.place(line);
                    if frame.contains("run-task") {
                        self.lines[place as usize - 1].1 = task_of(&frame);
                        ("ask", place, 0)
                    } else {
                        ("finish", place, 0)
                    }
                }
                Effect::Say(_, Frame::Binary(_)) | Effect::News(News::Sent { .. }) => continue,
                Effect::News(News::Ready(_)) => ("ready", 0, 0),
                Effect::News(News::Guess {
                    speech: Speech::Segment(segment),
                    ..
                }) => ("guess", 0, segment.number),
                Effect::News(News::Closed {
                    speech: Speech::Segment(segment),
                    outcome,
                    ..
                }) => {
                    let what = match outcome {
                        Outcome::Final(_) => "final",
                        Outcome::Partial(..) => "partial",
                        Outcome::Failed(_) => "failed",
                        _ => "empty",
                    };
                    (what, 0, segment.number)
                }
                Effect::News(News::Retiring) => ("retiring", 0, 0),
                Effect::News(News::Lost(_)) => ("lost", 0, 0),
                Effect::End => ("end", 0, 0),
                other => panic!("{other:?} is not in the spec"),
            };
            let what = what.to_owned();
            self.orders.push(Ordered {
                what,
                line,
                segment,
            });
        }
    }

    fn line(&self, at: usize) -> LineId {
        self.lines[self.live[at]].0
    }

    fn answers(&mut self, at: usize, event: &str, payload: &Value) {
        let (line, task) = &self.lines[self.live[at]];
        let message = json!({"header": {"event": event, "task_id": task}, "payload": payload});
        self.event(heard(*line, &message));
    }
}

impl Driver for Pool {
    type State = Told;

    fn config() -> Config {
        Config {
            state: &["real::qwen::c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> quint_connect::Result {
        let error = || SocketError::Transport(TransportError::Network);
        switch!(step {
            init => *self = Self::new(),
            segmentBegins => {
                self.begun += 1;
                self.event(begin(self.begun));
            },
            soundComes => self.event(sound(self.begun, 0, SPOKEN)),
            segmentEnds => self.event(end(self.begun)),
            userLeaves => self.event(Event::Order(Order::Finish)),
            sessionIsDropped => self.event(Event::Order(Order::Close)),
            connectionOpens(at: usize) => {
                self.event(Event::Wire(self.line(at), WireEvent::Opened));
            },
            connectionBreaks(at: usize) => {
                let lost = WireEvent::Lost { writing: false, error: error() };
                self.event(Event::Wire(self.line(at), lost));
            },
            connectionIsGone(at: usize) => {
                self.event(Event::Wire(self.line(at), WireEvent::Gone));
                self.live.remove(at);
            },
            taskStarts(at: usize) => self.answers(at, "task-started", &Value::Null),
            sentenceComes(at: usize) => {
                let sentence = json!({"sentence_id": 1, "text": "said", "sentence_end": true});
                self.answers(at, "result-generated", &json!({"output": {"sentence": sentence}}));
            },
            taskFinishes(at: usize) => self.answers(at, "task-finished", &Value::Null),
            taskFails(at: usize) => self.answers(at, "task-failed", &Value::Null),
            timePasses(seconds: u64) => {
                self.now = self.now.after(seconds * 1_000);
                self.event(Event::Tick);
            },
        })
    }
}

#[quint_run(
    spec = "spec/qwen.qnt",
    main = "real",
    max_samples = 400,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn the_two_connections_follow_the_spec() -> impl Driver {
    Pool::new()
}

#[quint_run(
    spec = "spec/qwen.qnt",
    main = "real",
    step = "busyStep",
    max_samples = 400,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn the_two_connections_follow_the_spec_when_nothing_breaks() -> impl Driver {
    Pool::new()
}
