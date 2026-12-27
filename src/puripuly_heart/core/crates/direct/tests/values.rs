use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;

use puripuly_base::voice::{VoiceEnd, VoiceId, Voiced};
use puripuly_base::{Channel, Time};
use puripuly_direct::machine::{Effect, Event, LaneId, Languages, Machine, Sound};
use puripuly_services::LiveNews as LaneNews;
use serde::Deserialize;
use serde_json::{Value, json};

const PIECE: usize = 2_048;

#[derive(Deserialize)]
struct Run {
    channel: String,
    source: String,
    targets: Vec<String>,
    until: u64,
    events: Vec<(u64, String, Vec<Value>)>,
    told: Vec<(u64, String, String)>,
}

#[derive(Default)]
struct Server {
    lane: Option<LaneId>,
    holds_opening: bool,
    holds_writing: bool,
    opening: bool,
    writing: bool,
}

struct World {
    now: u64,
    machine: Machine,
    servers: BTreeMap<String, Server>,
    texts: BTreeMap<VoiceId, Value>,
    open: Vec<VoiceId>,
    told: Vec<(u64, String, String)>,
}

fn said(sound: &Sound) -> String {
    match sound {
        Sound::Silence(samples) => format!("silence {samples}"),
        Sound::Heard(pieces) => pieces
            .iter()
            .map(|piece| piece[0].to_string())
            .collect::<Vec<_>>()
            .join(" "),
    }
}

impl World {
    fn tell(&mut self, stream: &str, what: String) {
        self.told.push((self.now, stream.to_owned(), what));
    }

    fn target_of(&self, lane: LaneId) -> Option<String> {
        self.servers
            .iter()
            .find(|(_, server)| server.lane == Some(lane))
            .map(|(target, _)| target.clone())
    }

    fn send(&mut self, event: Event) {
        let mut events = VecDeque::from([event]);
        while let Some(event) = events.pop_front() {
            for effect in self.machine.on_event(Time(self.now), event) {
                self.carry_out(effect, &mut events);
            }
        }
    }

    fn carry_out(&mut self, effect: Effect, events: &mut VecDeque<Event>) {
        let answer = |lane, news| Event::Lane { lane, news };
        match effect {
            Effect::Open { lane, target } => {
                self.tell(&target, "open".into());
                let server = self.servers.get_mut(&*target).unwrap();
                server.lane = Some(lane);
                server.writing = false;
                server.opening = server.holds_opening;
                if !server.opening {
                    events.push_back(answer(lane, LaneNews::Ready));
                }
            }
            Effect::Send { lane, sound } => {
                let target = self.target_of(lane).unwrap();
                self.tell(&target, format!("send {}", said(&sound)));
                let server = self.servers.get_mut(&target).unwrap();
                server.writing = server.holds_writing;
                if !server.writing {
                    events.push_back(answer(lane, LaneNews::Sent));
                }
            }
            Effect::Close { lane } => {
                let target = self.target_of(lane).unwrap();
                self.tell(&target, "close".into());
                self.servers.get_mut(&target).unwrap().lane = None;
                events.push_front(answer(lane, LaneNews::Released(None)));
            }
            Effect::Failed { target, reason, .. } => {
                self.tell("failures", format!("{target} {}", reason.as_str()));
            }
            Effect::Working { target } => self.tell("failures", format!("{target} works")),
            Effect::Voiced(voiced) => self.voiced(voiced),
        }
    }

    fn voiced(&mut self, voiced: Voiced) {
        match voiced {
            Voiced::Began {
                voice, continues, ..
            } => {
                self.open.push(voice);
                let after = continues.map_or(String::new(), |VoiceId(id)| format!(" after {id}"));
                self.tell("voices", format!("began {}{after}", voice.0));
            }
            Voiced::Text {
                voice,
                source,
                translations,
                ..
            } => {
                let mut text = vec![source];
                text.extend(translations.iter().cloned());
                let text = json!(text);
                self.tell("voices", format!("text {} {}", voice.0, spaced(&text)));
                self.texts.insert(voice, text);
            }
            Voiced::Ended { voice, end, .. } => {
                assert_eq!(self.open.pop(), Some(voice));
                assert!(self.open.is_empty());
                match (end, self.texts.remove(&voice)) {
                    (VoiceEnd::Complete, Some(text)) => {
                        self.tell("voices", format!("final {} {}", voice.0, spaced(&text)));
                    }
                    (VoiceEnd::Nothing, None) => {}
                    other => panic!("{other:?}"),
                }
            }
        }
    }

    fn pass_time(&mut self, until: u64) {
        while let Some(Time(wake)) = self.machine.next_wake().filter(|wake| wake.0 <= until) {
            self.now = wake;
            self.send(Event::Tick);
        }
        self.now = until;
    }

    fn happens(&mut self, kind: &str, rest: &[Value]) {
        let text = |index: usize| rest[index].as_str().unwrap().to_owned();
        match kind {
            "sound" => {
                let number = rest[0].as_u64().unwrap() as f32;
                self.send(Event::Sound {
                    samples: vec![number; PIECE].into(),
                    voiced: rest[1].as_bool().unwrap(),
                });
            }
            "prepare" => self.send(Event::Prepare),
            "pause" => self.send(Event::Paused),
            _ => self.server_does(kind, &text(0), rest),
        }
    }

    fn server_does(&mut self, kind: &str, target: &str, rest: &[Value]) {
        let server = self.servers.get_mut(target).unwrap();
        let lane = server.lane;
        let news = match kind {
            "hold opening" => {
                server.holds_opening = true;
                return;
            }
            "hold writing" => {
                server.holds_writing = true;
                return;
            }
            "open" => {
                server.holds_opening = false;
                std::mem::take(&mut server.opening).then_some(LaneNews::Ready)
            }
            "write" => {
                server.holds_writing = false;
                std::mem::take(&mut server.writing).then_some(LaneNews::Sent)
            }
            "source" => Some(LaneNews::Source {
                text: rest[1].as_str().unwrap().to_owned(),
                language: rest[2].as_str().map(str::to_owned),
            }),
            "translation" => Some(LaneNews::Translation(rest[1].as_str().unwrap().to_owned())),
            "error" => {
                server.lane = None;
                self.tell(target, "close".into());
                Some(LaneNews::Released(None))
            }
            other => panic!("{other}"),
        };
        if let (Some(lane), Some(news)) = (lane, news) {
            self.send(Event::Lane { lane, news });
        }
    }
}

fn spaced(text: &Value) -> String {
    let texts: Vec<_> = text
        .as_array()
        .unwrap()
        .iter()
        .map(Value::to_string)
        .collect();
    format!("[{}]", texts.join(", "))
}

#[test]
fn direct_voice_does_what_python_does() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values/direct/runs.jsonl");
    let runs = std::fs::read_to_string(path).unwrap();
    for (number, run) in runs.lines().enumerate() {
        let run: Value = serde_json::from_str(run).unwrap();
        let run = read(run);
        let channel = if run.channel == "self" {
            Channel::Own
        } else {
            Channel::Peer
        };
        let targets: Arc<[Arc<str>]> = run.targets.iter().map(|target| (**target).into()).collect();
        let languages = Languages {
            source: (*run.source).into(),
            targets,
        };
        let mut world = World {
            now: 0,
            machine: Machine::new(channel, languages),
            servers: run
                .targets
                .iter()
                .map(|target| (target.clone(), Server::default()))
                .collect(),
            texts: BTreeMap::new(),
            open: Vec::new(),
            told: Vec::new(),
        };
        for (at, kind, rest) in &run.events {
            world.pass_time(*at);
            world.happens(kind, rest);
        }
        world.pass_time(run.until);
        world
            .told
            .sort_by(|left, right| (left.0, &left.1).cmp(&(right.0, &right.1)));
        let differs = world
            .told
            .iter()
            .zip(&run.told)
            .position(|(rust, python)| rust != python)
            .unwrap_or(world.told.len().min(run.told.len()));
        let around = differs.saturating_sub(4);
        assert!(
            world.told == run.told,
            "run {number}\nrust {:#?}\npython {:#?}",
            world.told.iter().skip(around).take(7).collect::<Vec<_>>(),
            run.told.iter().skip(around).take(7).collect::<Vec<_>>(),
        );
        world.send(Event::Stop);
        assert!(world.machine.is_over() && world.open.is_empty());
    }
}

fn read(mut run: Value) -> Run {
    for event in run["events"].as_array_mut().unwrap() {
        let event = event.as_array_mut().unwrap();
        let rest = event.split_off(2);
        event.push(rest.into());
    }
    serde_json::from_value(run).unwrap()
}
