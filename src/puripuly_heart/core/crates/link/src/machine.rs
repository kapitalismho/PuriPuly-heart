use std::collections::VecDeque;
use std::sync::Arc;

use puripuly_base::speech::{Original, Recognized};
use puripuly_base::{Room, Time};

use crate::carrier::{self, Carrier, Do, Heard};
use crate::invitation::Group;
use crate::people::People;
use crate::session::{Received, RoomNumber, Say, Session};
use crate::speech::Speaking;
use crate::status::Status;
use crate::wire::{Frame, Secret, is_space};

const REMEMBERED: usize = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Listening {
    pub wanted: bool,
    pub running: bool,
    pub failed: bool,
    pub full: bool,
    pub busy: bool,
}

#[derive(Clone, PartialEq)]
pub enum Event {
    Start,
    Stop,
    Invite {
        wall_ms: u64,
    },
    Join {
        wall_ms: u64,
        group: Group,
    },
    Room {
        room: Option<Arc<Room>>,
        vrchat_running: bool,
    },
    Talk(Option<Arc<str>>),
    Listening(Listening),
    Recognized(Box<Recognized>),
    Translated {
        originals: Vec<u64>,
        text: Arc<str>,
    },
    Carrier(carrier::Event),
    Tick,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Effect {
    Carry(Do),
    Report(Report),
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Report {
    FollowRoom(bool),
    FreshSince(Option<Time>),
    ShareSegments(bool),
    Reserved(Vec<u8>),
    RoomLeft(Time),
    Direct(bool),
    Original(Arc<Original>),
    Speech(Speech),
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Speech {
    pub number: u32,
    pub original: u64,
    pub translated: bool,
    pub text: Arc<str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Stage {
    Off,
    On,
    Stopping,
}

#[derive(Clone, Default, PartialEq, Eq, Hash)]
struct Told {
    follow_room: bool,
    fresh_since: Option<Time>,
    share_segments: bool,
    reserved: Vec<u8>,
    direct: bool,
    room: Option<RoomNumber>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Machine {
    stage: Stage,
    session: Session,
    speaking: Speaking,
    carrier: Carrier,
    people: People,
    listening: Listening,
    ready: bool,
    speakers: Vec<Arc<str>>,
    originals: u64,
    remembered: VecDeque<(u64, Arc<str>)>,
    told: Told,
    status: Status,
    effects: Vec<Effect>,
}

impl Listening {
    pub fn available(&self) -> bool {
        self.running && !self.full
    }
}

impl Machine {
    pub fn new(seed: Secret) -> Self {
        Self {
            stage: Stage::Off,
            session: Session::new(seed),
            speaking: Speaking::default(),
            carrier: Carrier::new(),
            people: People::default(),
            listening: Listening::default(),
            ready: false,
            speakers: Vec::new(),
            originals: 0,
            remembered: VecDeque::new(),
            told: Told::default(),
            status: Status::default(),
            effects: Vec::new(),
        }
    }

    pub fn status(&self) -> &Status {
        &self.status
    }

    pub fn on(&self) -> bool {
        self.stage != Stage::Off
    }

    pub fn stopping(&self) -> bool {
        self.stage == Stage::Stopping
    }

    pub fn invitation(&self) -> Option<Group> {
        self.session.invitation()
    }

    pub fn next_wake(&self) -> Option<Time> {
        if self.stage == Stage::Off {
            return None;
        }
        [self.session.next_wake(), self.carrier.next_wake()]
            .into_iter()
            .flatten()
            .min()
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        match event {
            Event::Start => {
                self.turn_on(now);
                self.session.start(now);
            }
            Event::Stop => self.stop(now),
            Event::Invite { wall_ms } => {
                self.turn_on(now);
                self.session.invite(now, wall_ms);
            }
            Event::Join { wall_ms, group } => {
                if self.session.join(now, wall_ms, group) {
                    self.turn_on(now);
                }
            }
            Event::Room {
                room,
                vrchat_running,
            } => {
                if self.stage != Stage::Off {
                    self.session.observe(now, room, vrchat_running);
                }
            }
            Event::Talk(provider) => self.speaking.set_talk(now, provider),
            Event::Listening(listening) => self.listening = listening,
            Event::Recognized(recognized) => {
                let unit = self.speaking.recognized(now, &recognized);
                self.settle(now);
                if let (Some(unit), Some(scope), true) = (unit, self.speaking.scope(), self.ready) {
                    self.session.publish(now, scope, unit);
                }
            }
            Event::Translated { originals, text } => self.translated(&originals, text),
            Event::Carrier(event) => self.carrier.on_event(now, event),
            Event::Tick => {
                self.session.tick(now);
                self.carrier.tick(now);
            }
        }
        self.settle(now);
        if self.stage == Stage::Stopping && self.carrier.off() && !self.listening.busy {
            self.stage = Stage::Off;
            self.session.observe(now, None, true);
            self.session.take();
        }
        self.tell(now);
        std::mem::take(&mut self.effects)
    }

    fn turn_on(&mut self, now: Time) {
        self.stage = Stage::On;
        self.carrier.start(now);
        self.session.set_receiving(now, self.listening.available());
    }

    fn stop(&mut self, now: Time) {
        if self.stage == Stage::On {
            self.stage = Stage::Stopping;
            self.session.stop(now);
            self.settle(now);
            self.carrier.stop(now);
        }
    }

    fn settle(&mut self, now: Time) {
        if self.stage != Stage::Off {
            self.session.set_receiving(now, self.listening.available());
        }
        let mut says = VecDeque::from(self.session.take());
        loop {
            if let Some(say) = says.pop_front() {
                self.obey(now, say);
            } else if let Some(heard) = self.carrier.next_heard() {
                self.heard(now, heard);
            } else if self.ready != self.speaking.ready() {
                self.ready = !self.ready;
                self.session.set_ready(now, self.ready);
            } else {
                break;
            }
            says.extend(self.session.take());
        }
        let links: Vec<_> = self.carrier.links().collect();
        for key in links {
            let retained = self.session.retains(now, key);
            self.carrier.retain(key, retained);
        }
    }

    fn heard(&mut self, now: Time, heard: Heard) {
        match heard {
            Heard::Identified(key) => self.session.identified(now, key),
            Heard::Connected(key, handshake) => self.session.connected(now, key, *handshake),
            Heard::Disconnected(key) => self.session.disconnected(now, key),
            Heard::Frame(key, body) => self.session.receive(now, key, Frame::read(&body)),
        }
    }

    fn obey(&mut self, now: Time, say: Say) {
        match say {
            Say::Scope { scope, same_room } => {
                self.carrier.cut_off(now, same_room);
                self.ready = false;
                self.speaking.set_scope(now, scope);
            }
            Say::Revoke(key) => self.carrier.revoke(now, key),
            Say::Topic(topic) => self.carrier.set_topic(now, topic),
            Say::Route { room, direct } => self.route(now, room, direct),
            Say::Send(key, frame) => {
                let sensitive = frame.sensitive();
                self.carrier.send(now, key, frame.write(), sensitive);
            }
            Say::Original(received) => self.original(now, received),
        }
    }

    fn route(&mut self, now: Time, room: RoomNumber, direct: bool) {
        if self
            .told
            .room
            .replace(room)
            .is_some_and(|known| known != room)
        {
            self.speakers.clear();
            self.report(Report::RoomLeft(now));
        }
        if self.told.direct != direct {
            self.told.direct = direct;
            self.report(Report::Direct(direct));
        }
    }

    fn original(&mut self, now: Time, received: Received) {
        self.follow(now);
        let Received {
            sender,
            run,
            generation,
            unit,
        } = received;
        self.originals += 1;
        let id = self.originals;
        let speaker = match self.speakers.iter().position(|known| *known == sender) {
            Some(index) => index,
            None => {
                self.speakers.push(sender.clone());
                self.speakers.len() - 1
            }
        };
        let text = unit.text.trim_matches(is_space);
        let text: Arc<str> = if text.len() == unit.text.len() {
            unit.text.clone()
        } else {
            text.into()
        };
        if let Some(number) = self.people.number(&sender) {
            self.report(Report::Speech(Speech {
                number,
                original: id,
                translated: false,
                text,
            }));
        }
        let color = self.people.color(&sender);
        if self.remembered.len() == REMEMBERED {
            self.remembered.pop_front();
        }
        self.remembered.push_back((id, sender));
        self.report(Report::Original(Arc::new(Original {
            id,
            speaker: speaker as u32 + 1,
            color,
            run: format!("{run}.{generation}").into(),
            text: unit.text,
            spoken_to: Time(now.0.saturating_sub(unit.delay_ms)),
            gap_ms: unit.sealed.and_then(|sealed| sealed.gap_ms),
            at_pause: unit.sealed.is_some_and(|sealed| sealed.at_pause),
            estimated: unit.sealed.is_none(),
        })));
    }

    fn translated(&mut self, originals: &[u64], text: Arc<str>) {
        let mut sender = None;
        self.remembered.retain(|(id, said)| {
            let known = originals.contains(id);
            if known {
                sender = Some((*id, said.clone()));
            }
            !known
        });
        if let Some((original, sender)) = sender
            && let Some(number) = self.people.number(&sender)
        {
            self.report(Report::Speech(Speech {
                number,
                original,
                translated: true,
                text,
            }));
        }
    }

    fn follow(&mut self, now: Time) {
        let failed = self.carrier.gave_up();
        self.status = self
            .people
            .follow(now, &self.session, &self.listening, failed);
        let reserved = self.people.reserved();
        if self.told.reserved != reserved {
            self.told.reserved.clone_from(&reserved);
            self.report(Report::Reserved(reserved));
        }
    }

    fn tell(&mut self, now: Time) {
        self.follow(now);
        let on = self.on();
        if self.told.follow_room != on {
            self.told.follow_room = on;
            self.report(Report::FollowRoom(on));
        }
        let fresh_since = self.speaking.since();
        if self.told.fresh_since != fresh_since {
            self.told.fresh_since = fresh_since;
            self.report(Report::FreshSince(fresh_since));
        }
        let share_segments = self.ready && self.session.can_publish(now);
        if self.told.share_segments != share_segments {
            self.told.share_segments = share_segments;
            self.report(Report::ShareSegments(share_segments));
        }
        let carried = self.carrier.take();
        self.effects.extend(carried.into_iter().map(Effect::Carry));
    }

    fn report(&mut self, report: Report) {
        self.effects.push(Effect::Report(report));
    }
}
