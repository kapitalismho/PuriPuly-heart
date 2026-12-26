use std::collections::BTreeMap;
use std::sync::Arc;

use puripuly_base::{Room, Time};

use crate::machine::Listening;
use crate::room::{MOST_MEMBERS, known, present};
use crate::session::{MOST_OTHERS, Session, Verified};
use crate::status::{Participant, Presence, Route, Status};

const COLORS: [u8; 3] = [1, 2, 3];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Person {
    number: u32,
    color: Option<u8>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct People {
    people: BTreeMap<Arc<str>, Person>,
    senders: Vec<(Arc<str>, Person)>,
}

impl People {
    pub fn color(&self, sender: &str) -> Option<u8> {
        self.sender(sender)?.color
    }

    pub fn number(&self, sender: &str) -> Option<u32> {
        Some(self.sender(sender)?.number)
    }

    fn sender(&self, sender: &str) -> Option<&Person> {
        let mut senders = self.senders.iter();
        senders
            .find(|(member, _)| **member == *sender)
            .map(|(_, person)| person)
    }

    pub fn reserved(&self) -> Vec<u8> {
        let mut colors: Vec<u8> = self
            .people
            .values()
            .filter_map(|person| person.color)
            .collect();
        colors.sort_unstable();
        colors
    }

    fn identify(&mut self, present: &[Arc<str>], claims: &BTreeMap<Arc<str>, Verified>) {
        self.people.retain(|identity, _| present.contains(identity));
        for identity in present {
            if !self.people.contains_key(identity) {
                let taken = |number: &u32| self.people.values().any(|one| one.number == *number);
                let number = (1..).find(|number| !taken(number)).unwrap_or(1);
                let person = Person {
                    number,
                    color: None,
                };
                self.people.insert(identity.clone(), person);
            }
        }
        for identity in present
            .iter()
            .filter(|identity| claims.contains_key(*identity))
        {
            let taken = |color: &u8| {
                let mut others = self.people.values();
                others.any(|other| other.color == Some(*color))
            };
            let free = COLORS.into_iter().find(|color| !taken(color));
            if let Some(person) = self.people.get_mut(identity) {
                person.color = person.color.or(free);
            }
        }
        self.senders = self
            .people
            .iter()
            .filter_map(|(identity, person)| Some((claims.get(identity)?.member.clone(), *person)))
            .collect();
    }

    pub fn follow(
        &mut self,
        now: Time,
        session: &Session,
        listening: &Listening,
        network_failed: bool,
    ) -> Status {
        if !session.enabled() {
            self.identify(&[], &BTreeMap::new());
            return Status::default();
        }
        let participants = self.participants(now, session);
        let (route, fallback_reason) = route(now, session, listening, network_failed);
        Status {
            active: true,
            manual: session.manual(),
            route,
            outgoing_ready: session.ready(now),
            participants,
            fallback_reason,
        }
    }

    fn participants(&mut self, now: Time, session: &Session) -> Vec<Participant> {
        let manual = session.manual();
        let named = |claim: &Verified| -> Arc<str> {
            if manual {
                claim.key.to_string().into()
            } else {
                claim.member.clone()
            }
        };
        let claims: BTreeMap<Arc<str>, Verified> = session
            .verified(now)
            .map(|claim| (named(&claim), claim))
            .collect();
        let room = session.room();
        let present: Vec<Arc<str>> = match room.and_then(|room| Some((room, present(room)?))) {
            _ if manual => session
                .invited_members()
                .map(|key| key.to_string().into())
                .collect(),
            Some((room, own)) => {
                let others = room.members.iter().filter(|member| *member != own);
                others.cloned().collect()
            }
            None => Vec::new(),
        };
        if present.len() > MOST_OTHERS {
            self.people.retain(|identity, _| present.contains(identity));
            self.senders.clear();
            return Vec::new();
        }
        self.identify(&present, &claims);
        let mut participants: Vec<Participant> = self
            .people
            .iter()
            .map(|(identity, person)| {
                let claim = claims.get(identity);
                let member = claim.map_or(identity, |claim| &claim.member);
                Participant {
                    number: person.number,
                    name: room.and_then(|room| room.names.get(member)).cloned(),
                    presence: presence(claim),
                    color: person.color,
                }
            })
            .collect();
        participants.sort_by_key(|participant| participant.number);
        participants
    }
}

fn presence(claim: Option<&Verified>) -> Presence {
    match claim {
        None => Presence::Absent,
        Some(claim) if claim.answered && !claim.live => Presence::Absent,
        Some(claim) if claim.answered && !claim.ready => Presence::Preparing,
        Some(_) => Presence::Connected,
    }
}

type Shown = (Route, Option<&'static str>);

const WAITING: Shown = (Route::Waiting, None);
const CONNECTING: Shown = (Route::Connecting, None);

fn game_audio(reason: &'static str) -> Shown {
    (Route::GameAudio, Some(reason))
}

fn route(now: Time, session: &Session, listening: &Listening, network_failed: bool) -> Shown {
    if session.direct() && listening.available() {
        return (Route::Direct, None);
    }
    if network_failed {
        return (Route::Off, Some("network_unavailable"));
    }
    let shown = if session.manual() {
        manual_route(now, session, listening)
    } else {
        auto_route(now, session, listening)
    };
    if listening.running {
        return shown;
    }
    if listening.wanted && !listening.failed {
        return CONNECTING;
    }
    let of_the_room = |reason: &&str| {
        matches!(
            *reason,
            "fifth_participant" | "room_ineligible" | "roster_unknown"
        )
    };
    let reason = shown.1.filter(of_the_room).unwrap_or(if listening.failed {
        "listen_unavailable"
    } else {
        "listen_off"
    });
    (Route::Off, Some(reason))
}

fn problem(room: &Room) -> Option<&'static str> {
    if room.members.len() > MOST_MEMBERS {
        Some("fifth_participant")
    } else if !room.eligible {
        Some("room_ineligible")
    } else if known(room).is_none() {
        Some("roster_unknown")
    } else {
        None
    }
}

fn others(room: &Room) -> Vec<Arc<str>> {
    let own = room.own.as_ref();
    let others = room.members.iter().filter(|member| Some(*member) != own);
    others.cloned().collect()
}

fn auto_route(now: Time, session: &Session, listening: &Listening) -> Shown {
    let Some(room) = session.room().filter(|room| !room.members.is_empty()) else {
        return WAITING;
    };
    if let Some(problem) = problem(room) {
        return game_audio(problem);
    }
    if room.members.len() < 2 || !session.has_authority() {
        return WAITING;
    }
    judged(now, session, listening, &others(room))
}

fn manual_route(now: Time, session: &Session, listening: &Listening) -> Shown {
    let peers: Vec<Arc<str>> = session
        .invited_members()
        .map(|key| key.to_string().into())
        .collect();
    if peers.len() > MOST_OTHERS {
        return game_audio("fifth_participant");
    }
    if !session.in_vrchat() {
        return if peers.is_empty() || !session.has_authority() {
            WAITING
        } else {
            judged(now, session, listening, &peers)
        };
    }
    let room = session.room();
    if session.has_authority() {
        return match room.filter(|room| room.own.is_some()) {
            Some(room) => judged(now, session, listening, &others(room)),
            None => WAITING,
        };
    }
    let Some(room) = room.filter(|room| room.members.len() >= 2) else {
        return (Route::Waiting, Some("not_together"));
    };
    if let Some(problem) = problem(room) {
        return game_audio(problem);
    }
    if room.members.len() != peers.len() + 1 {
        return game_audio("roster_mismatch");
    }
    WAITING
}

fn judged(now: Time, session: &Session, listening: &Listening, expected: &[Arc<str>]) -> Shown {
    let claims: Vec<Verified> = session.verified(now).collect();
    if claims.len() < expected.len() {
        return if claims.is_empty() {
            WAITING
        } else {
            CONNECTING
        };
    }
    let all_there = expected
        .iter()
        .all(|member| claims.iter().any(|claim| claim.member == *member));
    if claims.len() != expected.len() || !all_there {
        return game_audio("roster_mismatch");
    }
    if !session.settled(now) {
        return CONNECTING;
    }
    if !claims.iter().all(|claim| claim.ready) {
        return game_audio("peer_not_ready");
    }
    if !claims.iter().all(|claim| claim.live) {
        return if claims.iter().any(|claim| claim.answered) {
            game_audio("heartbeat_timeout")
        } else {
            CONNECTING
        };
    }
    if listening.full {
        return game_audio("receiver_saturated");
    }
    CONNECTING
}
