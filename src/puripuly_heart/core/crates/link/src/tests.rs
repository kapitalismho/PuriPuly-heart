mod every_order;
mod explore;
mod own_speech;
mod spec_replay;

use std::sync::Arc;

use data_encoding::HEXLOWER;
use puripuly_base::{Room, Time};
use serde_json::{Value, json};

use crate::contains_invitation;
use crate::invitation::Group;
use crate::machine::Listening;
use crate::people::People;
use crate::session::{Say, Session};
use crate::status::{Presence, Route, Status};
use crate::wire::{
    Field, Frame, Key, LONGEST_FRAME, Original, Sealed, Secret, Token, Unit, bytes, derive, digest,
    packed, proof, proves,
};

macro_rules! exported {
    ($name:literal) => {
        serde_json::from_str::<Value>(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../../protocol/values/link/",
            $name
        )))
        .expect("the exported values are JSON")
    };
}

fn text(value: &Value) -> &str {
    value.as_str().expect("the value is a text")
}

fn list(value: &Value) -> &[Value] {
    value.as_array().expect("the value is a list")
}

fn number(value: &Value) -> u64 {
    value.as_u64().expect("the value is a number")
}

fn flag(value: &Value) -> bool {
    value.as_bool().expect("the value is yes or no")
}

fn hex<const LENGTH: usize>(value: &Value) -> [u8; LENGTH] {
    bytes(text(value)).expect("the value is hexadecimal")
}

#[test]
fn fields_are_packed_and_proven_as_in_python() {
    let secret: Secret = std::array::from_fn(|index| index as u8);
    let binding: [u8; 64] = std::array::from_fn(|index| index as u8);
    for case in list(&exported!("wire.json")["packed"]) {
        let lists: Vec<Vec<&str>> = list(&case["fields"])
            .iter()
            .map(|field| field.as_array().into_iter().flatten().map(text).collect())
            .collect();
        let fields: Vec<Field> = list(&case["fields"])
            .iter()
            .zip(&lists)
            .map(|(field, list)| field.as_str().map_or(Field::List(list), Field::Text))
            .collect();
        assert_eq!(packed(&fields), text(&case["packed"]));
        assert_eq!(digest(&fields), hex(&case["digest"]));
        assert_eq!(derive(&secret, &fields), hex(&case["derived"]));
        let mut mac: Secret = hex(&case["proof"]);
        assert_eq!(proof(&secret, &binding, &fields), mac);
        assert!(proves(&mac, &secret, &binding, &fields));
        mac[31] ^= 1;
        assert!(!proves(&mac, &secret, &binding, &fields));
    }
}

fn unit_fields(unit: &Unit) -> Value {
    json!({
        "id": &*unit.id,
        "text": &*unit.text,
        "gap": unit.sealed.and_then(|sealed| sealed.gap_ms).map(|gap| gap as f64 / 1000.0),
        "seal": unit.sealed.map(|sealed| if sealed.at_pause { "decay" } else { "silence" }),
        "delay": unit.delay_ms as f64 / 1000.0,
        "estimated": unit.sealed.is_none(),
    })
}

fn same(ours: &Value, theirs: &Value) -> bool {
    match (ours, theirs) {
        (Value::Number(ours), Value::Number(theirs)) => {
            let (ours, theirs) = (ours.as_f64(), theirs.as_f64());
            ours.zip(theirs)
                .is_some_and(|(ours, theirs)| (ours - theirs).abs() < 0.000_6)
        }
        (Value::Array(ours), Value::Array(theirs)) => {
            ours.len() == theirs.len() && ours.iter().zip(theirs).all(|(a, b)| same(a, b))
        }
        (Value::Object(ours), Value::Object(theirs)) => {
            ours.len() == theirs.len()
                && ours
                    .iter()
                    .all(|(name, a)| theirs.get(name).is_some_and(|b| same(a, b)))
        }
        _ => ours == theirs,
    }
}

#[test]
fn an_original_is_read_as_in_python() {
    for case in list(&exported!("wire.json")["units"]) {
        let mut frame = case["frame"].clone();
        for (name, value) in [
            ("type", json!("original")),
            ("session", json!("scope")),
            ("sender", json!("usr_a")),
            ("run", json!("00".repeat(16))),
            ("generation", json!(1)),
        ] {
            frame[name] = value;
        }
        let read = Frame::read(frame.to_string().as_bytes());
        let Some(Frame::Original(Original { unit, .. })) = read else {
            panic!("{frame} is an original");
        };
        let ours = unit.as_ref().map_or(Value::Null, unit_fields);
        assert!(same(&ours, &case["unit"]), "{frame}: {ours}");
    }
}

fn group(value: &Value) -> Group {
    Group {
        secret: hex(&value[0]),
        session: Token(hex(&value[1])),
        until_ms: number(&value[2]),
    }
}

#[test]
fn invitations_are_written_and_read_as_in_python() {
    let exported = exported!("invitations.json");
    assert_eq!(group(&exported["group"]).write(), text(&exported["code"]));
    for case in list(&exported["texts"]) {
        let theirs = case["group"].as_array().map(|_| {
            let mut group = group(&case["group"]);
            group.until_ms *= 1_000;
            group
        });
        let written = text(&case["text"]);
        assert!(Group::read(written) == theirs, "{written}");
        assert_eq!(
            contains_invitation(written),
            flag(&case["contains"]),
            "{written}"
        );
    }
}

struct Replay {
    session: Session,
    people: People,
    now: Time,
    wall_ms: u64,
}

impl Replay {
    fn obey(&mut self, step: &[Value]) -> Option<Group> {
        let (now, wall_ms) = (self.now, self.wall_ms + self.now.0);
        let session = &mut self.session;
        let key = |value: &Value| Key(hex(value));
        match text(&step[0]) {
            "start" => session.start(now),
            "stop" => session.stop(now),
            "room" => {
                let room = step[1].as_array().map(|room| {
                    let members = list(&room[1]).iter().map(text);
                    Arc::new(Room {
                        instance: text(&room[0]).into(),
                        members: members.clone().map(Arc::from).collect(),
                        own: room[2].as_str().map(Arc::from),
                        eligible: flag(&room[3]),
                        names: members
                            .map(|name| (name.into(), format!("name of {name}").into()))
                            .collect(),
                    })
                });
                session.observe(now, room, flag(&step[2]));
            }
            "identified" => session.identified(now, key(&step[1])),
            "invite" => return Some(session.invite(now, wall_ms)),
            "join" => {
                session.join(now, wall_ms, group(&json!(step[1..])));
            }
            "connected" => session.connected(now, key(&step[1]), hex(&step[2])),
            "disconnected" => session.disconnected(now, key(&step[1])),
            "ready" => session.set_ready(now, flag(&step[1])),
            "receiving" => session.set_receiving(now, flag(&step[1])),
            "receive" => {
                let frame = Frame::read(step[2].to_string().as_bytes());
                session.receive(now, key(&step[1]), frame);
            }
            "tick" => session.tick(now),
            "publish" => {
                let milliseconds = |value: &Value| Some((value.as_f64()? * 1_000.0) as u64);
                let unit = Unit {
                    id: text(&step[1]).into(),
                    text: text(&step[2]).into(),
                    delay_ms: milliseconds(&step[5]).expect("the delay is a number"),
                    sealed: step[4].as_str().map(|seal| Sealed {
                        gap_ms: milliseconds(&step[3]),
                        at_pause: seal == "decay",
                    }),
                };
                if let Some(scope) = session.scope() {
                    session.publish(now, scope, unit);
                }
            }
            other => panic!("{other} is not a step"),
        }
        None
    }

    fn says(&mut self) -> Vec<Value> {
        let name = self.session.scope_name();
        let say = |say| match say {
            Say::Topic(topic) => json!(["topic", topic.map(|topic| HEXLOWER.encode(&topic))]),
            Say::Scope { scope, .. } => json!(["scope", scope.map(|_| name.clone())]),
            Say::Route { room, direct } => json!(["route", room.0, direct]),
            Say::Send(key, frame) => {
                let frame: Value = serde_json::from_slice(&frame.write()).expect("a frame is JSON");
                json!(["send", key.to_string(), frame])
            }
            Say::Original(received) => json!([
                "original",
                &*received.sender,
                received.run.to_string(),
                received.generation,
                unit_fields(&received.unit),
            ]),
            Say::Revoke(key) => json!(["revoke", key.to_string()]),
        };
        self.session.take().into_iter().map(say).collect()
    }

    fn shows(&mut self, theirs: &Value) -> Value {
        let (now, session) = (self.now, &self.session);
        let wishes = &theirs["listening"];
        let listening = Listening {
            wanted: flag(&wishes["wanted"]),
            running: flag(&wishes["running"]),
            failed: flag(&wishes["failed"]),
            full: flag(&wishes["full"]),
            busy: false,
        };
        let failed = flag(&theirs["network_failed"]);
        let status = self.people.follow(now, session, &listening, failed);
        let Status {
            active,
            manual,
            route,
            participants,
            fallback_reason,
            ..
        } = status;
        let people: Vec<Value> = participants
            .iter()
            .map(|person| {
                let presence = match person.presence {
                    Presence::Absent => "absent",
                    Presence::Preparing => "preparing",
                    Presence::Connected => "connected",
                };
                json!([
                    person.number,
                    person.name.as_deref(),
                    presence,
                    person.color
                ])
            })
            .collect();
        let mut senders = json!({});
        let mut palette = json!({});
        for claim in session.verified(now) {
            if let Some(number) = self.people.number(&claim.member) {
                senders[&*claim.member] = json!(number);
                palette[&*claim.member] = json!(self.people.color(&claim.member));
            }
        }
        let retains: Vec<&Value> = list(&theirs["links"])
            .iter()
            .filter(|key| session.retains(now, Key(hex(key))))
            .collect();
        let mut shows = json!({
            "ready": session.ready(now),
            "settled": session.settled(now),
            "publishes": session.can_publish(now),
            "links": theirs["links"],
            "retains": retains,
            "listening": wishes,
            "network_failed": failed,
            "mode": match (active, manual) {
                (false, _) => "off",
                (true, false) => "auto",
                (true, true) => "manual",
            },
            "route": match route {
                Route::Off => "off",
                Route::Waiting => "waiting",
                Route::Connecting => "connecting",
                Route::Direct => "direct",
                Route::GameAudio => "game_audio",
            },
            "reason": fallback_reason,
            "people": people,
            "senders": senders,
            "palette": null,
            "reserved": null,
        });
        if !theirs["palette"].is_null() {
            shows["palette"] = palette;
            shows["reserved"] = json!(self.people.reserved());
        }
        shows
    }
}

#[test]
fn one_among_others_does_what_python_does() {
    for (index, sequence) in list(&exported!("sessions.json")).iter().enumerate() {
        let mut replay = Replay {
            session: Session::new(hex(&sequence["seed"])),
            people: People::default(),
            now: Time::ZERO,
            wall_ms: number(&sequence["wall"]),
        };
        let mut shown = json!({});
        for (at, step) in list(&sequence["steps"]).iter().enumerate() {
            let place = format!("sequence {index}, step {at}: {}", step["do"]);
            replay.now = Time(number(&step["at"]));
            let made = replay.obey(list(&step["do"]));
            if let Some(made) = made {
                assert!(made == group(&step["group"]), "{place}");
            }
            let says = json!(replay.says());
            assert!(
                same(&says, &step["says"]),
                "{place}\n{says}\n{}",
                step["says"]
            );
            for (name, value) in step["shows"].as_object().into_iter().flatten() {
                shown[name] = value.clone();
            }
            let shows = replay.shows(&shown);
            assert!(same(&shows, &shown), "{place}\n{shows}\n{shown}");
        }
    }
}

#[test]
fn a_retired_invitation_cannot_replace_an_active_group() {
    let mut session = Session::new([1; 32]);
    let old = session.invite(Time::ZERO, 0);
    session.stop(Time(1));
    let current = session.invite(Time(2), 2);
    assert!(!session.join(Time(3), 3, old));
    assert_eq!(session.invitation(), Some(current));
    assert!(session.enabled());
}

#[test]
fn the_invitation_allows_a_first_guest_but_does_not_extend_a_departure() {
    let mut guest = Session::new([3; 32]);
    let group = guest.invite(Time::ZERO, 0);
    guest.tick(Time(601_000));
    assert_eq!(guest.invitation(), Some(group));
    let mut two = Two::new();
    let group = two.ada.invite(two.now, two.now.0);
    assert!(two.bob.join(two.now, two.now.0, group));
    two.settle();
    two.ada.disconnected(two.now, Key([2; 32]));
    two.ada.tick(two.now.after(599_999));
    assert!(two.ada.manual());
    two.ada.tick(two.now.after(600_000));
    assert!(!two.ada.manual());
}
struct Two {
    ada: Session,
    bob: Session,
    now: Time,
    heard: Vec<(Arc<str>, Unit)>,
    sent: Vec<Original>,
}

impl Two {
    fn new() -> Self {
        let mut two = Self {
            ada: Session::new([1; 32]),
            bob: Session::new([2; 32]),
            now: Time::ZERO,
            heard: Vec::new(),
            sent: Vec::new(),
        };
        two.begin("usr_ada");
        two.begin("usr_bob");
        two.bob.connected(two.now, Key([1; 32]), [3; 64]);
        two.ada.connected(two.now, Key([2; 32]), [3; 64]);
        two.settle();
        assert!(two.ada.direct() && two.bob.direct());
        two
    }

    fn begin(&mut self, name: &str) {
        let now = self.now;
        let (session, own) = match name {
            "usr_ada" => (&mut self.ada, Key([1; 32])),
            _ => (&mut self.bob, Key([2; 32])),
        };
        session.start(now);
        session.identified(now, own);
        let room = Room {
            instance: "wrld_one".into(),
            members: ["usr_ada", "usr_bob"].map(Arc::from).into(),
            own: Some(name.into()),
            eligible: true,
            names: Default::default(),
        };
        session.observe(now, Some(Arc::new(room)), true);
        session.set_ready(now, true);
        session.set_receiving(now, true);
    }

    fn settle(&mut self) {
        for _ in 0..8 {
            self.flow();
            self.now = self.now.after(500);
            self.ada.tick(self.now);
            self.bob.tick(self.now);
        }
        self.flow();
    }

    fn flow(&mut self) {
        loop {
            let says = [self.ada.take(), self.bob.take()];
            if says.iter().all(Vec::is_empty) {
                return;
            }
            let [ada, bob] = says;
            for (says, from, to) in [(ada, 1, &mut self.bob), (bob, 2, &mut self.ada)] {
                for say in says {
                    match say {
                        Say::Send(_, frame) => {
                            to.receive(self.now, Key([from; 32]), Frame::read(&frame.write()));
                            if let Frame::Original(original) = frame {
                                self.sent.push(original);
                            }
                        }
                        Say::Original(received) => {
                            self.heard.push((received.sender, received.unit))
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn says(&mut self, name: &str, id: &str, text: &str) {
        let session = match name {
            "usr_ada" => &mut self.ada,
            _ => &mut self.bob,
        };
        let unit = Unit {
            id: id.into(),
            text: text.into(),
            delay_ms: 0,
            sealed: None,
        };
        let scope = session.scope().expect("a room is shared");
        session.publish(self.now, scope, unit);
        self.flow();
    }

    fn hears(&self) -> Option<(&str, &str)> {
        let (sender, unit) = self.heard.last()?;
        Some((sender, &unit.id))
    }
}

#[test]
fn a_sentence_too_long_for_the_wire_is_left_to_the_game_until_the_next_start() {
    for more in ["x", "가"] {
        let mut two = Two::new();
        two.says("usr_ada", "1", "x");
        let length = |two: &Two| {
            let original = two.sent.last().expect("something was sent").clone();
            Frame::Original(original).write().len()
        };
        let room = LONGEST_FRAME - length(&two) + 1;
        let longest = "한".repeat(room / 3) + &"x".repeat(room % 3);
        two.says("usr_ada", "2", &longest);
        assert_eq!(length(&two), LONGEST_FRAME);
        assert_eq!(two.hears(), Some(("usr_ada", "2")));
        assert!(
            two.heard
                .last()
                .is_some_and(|(_, unit)| *unit.text == *longest)
        );

        two.says("usr_ada", "3", &(longest + more));
        two.ada.set_ready(two.now, true);
        two.settle();
        assert_eq!(two.hears(), Some(("usr_ada", "2")));
        assert!(!two.ada.ready(two.now) && !two.bob.direct());
        two.says("usr_bob", "4", "x");
        assert_eq!(two.hears(), Some(("usr_bob", "4")));

        two.ada.stop(two.now);
        two.begin("usr_ada");
        two.settle();
        two.says("usr_ada", "5", "x");
        assert_eq!(two.hears(), Some(("usr_ada", "5")));
        assert!(two.bob.direct());
    }
}

#[test]
fn an_unreadable_sentence_ends_sharing_unless_it_is_an_old_one() {
    let mut two = Two::new();
    two.says("usr_ada", "1", "x");
    let current = two.sent.last().expect("something was sent").clone();
    let unreadable = |generation| {
        Some(Frame::Original(Original {
            unit: None,
            generation,
            ..current.clone()
        }))
    };
    let from = Key([1; 32]);
    two.bob
        .receive(two.now, from, unreadable(current.generation - 1));
    assert!(two.bob.direct());
    two.bob
        .receive(two.now, from, unreadable(current.generation));
    assert!(!two.bob.direct());
    two.flow();
    assert!(!two.ada.can_publish(two.now));
    assert_eq!(two.heard.len(), 1);
}
