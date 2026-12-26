use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use puripuly_base::{Room, Time};

use crate::dice::Dice;
use crate::invitation::Group;
use crate::room::shared;
use crate::wire::{
    Field, Frame, Handshake, Hello, Key, Original, Register, Says, Secret, Token, Unit, derive,
    digest, proof, proves,
};

const BEAT_MS: u64 = 500;
const LOST_AFTER_MS: u64 = 1_500;
const SETTLE_MS: u64 = 1_000;
const LONGEST_INVITATION_MS: u64 = 24 * 60 * 60 * 1_000;
const INVITATION_MS: u64 = 30 * 60 * 1_000;
const ALONE_MS: u64 = 10 * 60 * 1_000;
const ABSENT_MS: u64 = 60 * 1_000;
pub const MOST_OTHERS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RoomNumber(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScopeNumber(pub u64);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Received {
    pub sender: Arc<str>,
    pub run: Token,
    pub generation: u64,
    pub unit: Unit,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Say {
    Topic(Option<Secret>),
    Scope {
        scope: Option<ScopeNumber>,
        same_room: bool,
    },
    Route {
        room: RoomNumber,
        direct: bool,
    },
    Send(Key, Frame),
    Original(Received),
    Revoke(Key),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Verified {
    pub key: Key,
    pub member: Arc<str>,
    pub ready: bool,
    pub live: bool,
    pub answered: bool,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Authority {
    proof_key: Secret,
    instance: Arc<str>,
    own: Arc<str>,
    members: BTreeSet<Arc<str>>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Claim {
    member: Arc<str>,
    run: Token,
    scope: Arc<str>,
    says: Says,
    generation: u64,
    beat_for: u64,
    answered: u64,
    last_beat: Option<Time>,
    told: u64,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Link {
    key: Key,
    binding: Handshake,
    enrolled: bool,
    nonce: Option<Token>,
    remote_nonce: Option<Token>,
    proven: bool,
    claim: Option<Claim>,
}

#[derive(Clone, Default, PartialEq, Eq, Hash)]
struct View {
    room: u64,
    scope: u64,
    ready: bool,
    settled: bool,
    wants: bool,
    claims: Vec<Viewed>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Viewed {
    key: Key,
    member: Arc<str>,
    scope: Arc<str>,
    run: Token,
    ready: bool,
    live: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Invited {
    group: Group,
    open_until: Time,
    company_at: Option<Time>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Session {
    dice: Dice,
    run: Token,
    enabled: bool,
    room: Option<Arc<Room>>,
    vrchat: bool,
    rooms: u64,
    scopes: u64,
    generation: u64,
    direct: bool,
    topic: Option<Secret>,
    authority: Option<Authority>,
    own_key: Option<Key>,
    invited: Option<Invited>,
    retired: BTreeSet<Token>,
    members: BTreeMap<Key, Token>,
    lost: BTreeMap<Key, Time>,
    ready: bool,
    receiving: bool,
    unsendable: bool,
    settled_at: Time,
    links: Vec<Link>,
    next_beat: Time,
    view: View,
    seen: BTreeSet<(Arc<str>, Token, Arc<str>)>,
    sent: BTreeSet<Arc<str>>,
    targets: Vec<Key>,
    authorized: BTreeSet<Key>,
    says: Vec<Say>,
}

impl Claim {
    fn live(&self, now: Time) -> bool {
        self.last_beat
            .is_some_and(|last| now.since(last) < LOST_AFTER_MS)
    }

    fn reached(&self, now: Time) -> bool {
        self.beat_for == self.generation && self.live(now)
    }
}

impl Link {
    fn forget_proof(&mut self) {
        self.claim = None;
        self.proven = false;
        self.nonce = None;
        self.remote_nonce = None;
    }
}

impl Session {
    pub fn new(seed: Secret) -> Self {
        let mut dice = Dice::new(seed);
        let run = dice.token();
        Self {
            dice,
            run,
            enabled: false,
            room: None,
            vrchat: true,
            rooms: 0,
            scopes: 0,
            generation: 1,
            direct: false,
            topic: None,
            authority: None,
            own_key: None,
            invited: None,
            retired: BTreeSet::new(),
            members: BTreeMap::new(),
            lost: BTreeMap::new(),
            ready: false,
            receiving: true,
            unsendable: false,
            settled_at: Time::ZERO,
            links: Vec::new(),
            next_beat: Time::ZERO,
            view: View::default(),
            seen: BTreeSet::new(),
            sent: BTreeSet::new(),
            targets: Vec::new(),
            authorized: BTreeSet::new(),
            says: Vec::new(),
        }
    }

    pub fn take(&mut self) -> Vec<Say> {
        std::mem::take(&mut self.says)
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn manual(&self) -> bool {
        self.invited.is_some()
    }

    pub fn invitation(&self) -> Option<Group> {
        self.invited.map(|invited| invited.group)
    }

    #[cfg(test)]
    pub fn scope(&self) -> Option<ScopeNumber> {
        self.authority.as_ref().map(|_| ScopeNumber(self.scopes))
    }

    pub fn room(&self) -> Option<&Arc<Room>> {
        self.room.as_ref()
    }

    pub fn in_vrchat(&self) -> bool {
        self.vrchat
    }

    pub fn direct(&self) -> bool {
        self.direct
    }

    pub fn has_authority(&self) -> bool {
        self.authority.is_some()
    }

    pub fn invited_members(&self) -> impl Iterator<Item = Key> {
        self.members.keys().copied()
    }

    pub fn ready(&self, now: Time) -> bool {
        self.ready && !self.expired(now)
    }

    pub fn can_publish(&self, now: Time) -> bool {
        !self.expired(now) && self.destinations(now).next().is_some()
    }

    pub fn settled(&self, now: Time) -> bool {
        self.authority
            .as_ref()
            .is_some_and(|authority| now >= self.settled_at && !self.has_double(authority))
    }

    fn has_double(&self, authority: &Authority) -> bool {
        self.claims()
            .any(|(_, claim)| claim.member == authority.own)
    }

    pub fn verified(&self, now: Time) -> impl Iterator<Item = Verified> {
        self.claims().map(move |(key, claim)| Verified {
            key,
            member: claim.member.clone(),
            ready: claim.says.ready,
            live: claim.live(now),
            answered: claim.answered > 0,
        })
    }

    pub fn retains(&self, now: Time, key: Key) -> bool {
        self.topic.is_some()
            && !self.expired(now)
            && self.link(key).is_some_and(|link| {
                link.claim.is_some()
                    || self.invited.is_some() && link.enrolled && self.members.contains_key(&key)
            })
    }

    pub fn next_wake(&self) -> Option<Time> {
        let expires = self
            .invited
            .filter(|_| !self.company())
            .map(|invited| self.expires_at(&invited));
        let settles = self
            .authority
            .as_ref()
            .filter(|authority| !self.view.settled && !self.has_double(authority))
            .map(|_| self.settled_at);
        let beats = self
            .claims()
            .any(|(_, claim)| claim.generation > 0)
            .then_some(self.next_beat);
        let forgets = self.lost.values().map(|lost| lost.after(ABSENT_MS));
        let falters = self
            .claims()
            .zip(&self.view.claims)
            .filter(|(_, viewed)| viewed.live)
            .filter_map(|((_, claim), _)| claim.last_beat)
            .map(|last| last.after(LOST_AFTER_MS));
        [expires, settles, beats]
            .into_iter()
            .flatten()
            .chain(forgets)
            .chain(falters)
            .min()
    }

    fn claims(&self) -> impl Iterator<Item = (Key, &Claim)> {
        self.links
            .iter()
            .filter_map(|link| Some((link.key, link.claim.as_ref()?)))
    }

    fn link(&self, key: Key) -> Option<&Link> {
        self.links.iter().find(|link| link.key == key)
    }

    fn link_mut(&mut self, key: Key) -> Option<&mut Link> {
        self.links.iter_mut().find(|link| link.key == key)
    }

    fn send(&mut self, key: Key, frame: Frame) {
        self.says.push(Say::Send(key, frame));
    }

    fn reject(&mut self, key: Key) {
        if let Some(link) = self.link_mut(key).filter(|link| link.proven) {
            link.forget_proof();
            self.send(key, Frame::Withdraw { left: false });
        }
    }

    fn company(&self) -> bool {
        self.links
            .iter()
            .any(|link| self.members.contains_key(&link.key))
    }

    fn expires_at(&self, invited: &Invited) -> Time {
        invited
            .company_at
            .map_or(invited.open_until, |last| last.after(ALONE_MS))
    }

    fn expired(&self, now: Time) -> bool {
        self.invited
            .is_some_and(|invited| !self.company() && now >= self.expires_at(&invited))
    }

    fn move_room(&mut self) {
        self.rooms += 1;
        self.seen.clear();
    }

    fn retire_invitation(&mut self) {
        if let Some(invited) = self.invited.take() {
            self.retired.insert(invited.group.session);
        }
        self.members.clear();
        self.lost.clear();
    }

    fn expire(&mut self, now: Time) {
        if self.company() {
            if let Some(invited) = &mut self.invited {
                invited.company_at = Some(now);
            }
        } else if self.expired(now) {
            self.begin_auto(now);
        }
    }

    fn forget_absent(&mut self, now: Time) {
        let before = self.lost.len();
        let members = &mut self.members;
        self.lost.retain(|key, lost| {
            let absent = now.since(*lost) >= ABSENT_MS;
            if absent {
                members.remove(key);
            }
            !absent
        });
        if self.lost.len() < before {
            self.reset(now);
        }
    }

    fn configuration(&self) -> (Option<Secret>, Option<Authority>) {
        if !self.enabled {
            return (None, None);
        }
        let (instance, own, members) = if self.vrchat || self.invited.is_none() {
            let room = self.room.as_ref();
            let Some((room, own)) = room.and_then(|room| Some((room, shared(room)?))) else {
                return (None, None);
            };
            (
                room.instance.clone(),
                Some(own.clone()),
                room.members.clone(),
            )
        } else {
            let own: Option<Arc<str>> = self.own_key.map(|key| key.to_string().into());
            let others = self.members.keys().map(|key| key.to_string().into());
            let members = own.iter().cloned().chain(others).collect();
            (Arc::default(), own, members)
        };
        let roster: Vec<&str> = members.iter().map(|member| &**member).collect();
        let authority = |proof_key, own| Authority {
            proof_key,
            instance: instance.clone(),
            own,
            members: members.clone(),
        };
        let Some(invited) = &self.invited else {
            let topic = digest(&[
                Field::Text("topic"),
                Field::Text(&instance),
                Field::List(&roster),
            ]);
            let proof_key = digest(&[Field::Text("roster proof"), Field::List(&roster)]);
            return (Some(topic), own.map(|own| authority(proof_key, own)));
        };
        let session = invited.group.session.to_string();
        let topic = derive(
            &invited.group.secret,
            &[Field::Text("manual topic"), Field::Text(&session)],
        );
        let (Some(own), Some(own_key)) = (own, self.own_key) else {
            return (Some(topic), None);
        };
        if !(1..=MOST_OTHERS).contains(&self.members.len())
            || self.members.len() + 1 != members.len()
        {
            return (Some(topic), None);
        }
        let keys: BTreeSet<Key> = self.members.keys().copied().chain([own_key]).collect();
        let keys: Vec<String> = keys.iter().map(Key::to_string).collect();
        let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
        let proof_key = derive(
            &invited.group.secret,
            &[
                Field::Text("group proof"),
                Field::Text(&session),
                Field::List(&keys),
                Field::List(&roster),
            ],
        );
        (Some(topic), Some(authority(proof_key, own)))
    }

    fn reset(&mut self, now: Time) {
        let (topic, authority) = self.configuration();
        let had_authority = self.authority.is_some();
        let before = std::mem::replace(&mut self.topic, topic);
        self.authority = authority;
        self.scopes += 1;
        self.ready = false;
        self.unsendable = false;
        self.sent.clear();
        self.authorized.clear();
        self.settled_at = now.after(SETTLE_MS);
        let scope = self.authority.is_some().then_some(ScopeNumber(self.scopes));
        let same_room = self.enabled && self.view.room == self.rooms;
        self.says.push(Say::Scope { scope, same_room });
        let moved = before != self.topic;
        let left = moved && before.is_some();
        let keys: Vec<Key> = self.links.iter().map(|link| link.key).collect();
        if had_authority || left {
            for key in &keys {
                self.send(*key, Frame::Withdraw { left });
            }
        }
        if moved {
            self.says.push(Say::Topic(self.topic));
        }
        for key in keys {
            if moved {
                if let Some(link) = self.link_mut(key) {
                    link.enrolled = false;
                }
                self.register(key);
            }
            self.begin_proof(key);
        }
        self.refresh(now);
    }

    fn begin_auto(&mut self, now: Time) {
        if self.invited.is_some() && !self.vrchat {
            self.move_room();
        }
        self.retire_invitation();
        self.enabled = true;
        self.reset(now);
    }

    pub fn start(&mut self, now: Time) {
        if !self.enabled || self.invited.is_some() {
            self.begin_auto(now);
        }
    }

    pub fn stop(&mut self, now: Time) {
        if self.enabled {
            self.retire_invitation();
            self.enabled = false;
            self.reset(now);
        }
    }

    pub fn observe(&mut self, now: Time, room: Option<Arc<Room>>, vrchat_running: bool) {
        let vrchat = vrchat_running || room.is_some();
        if room == self.room && vrchat == self.vrchat {
            return;
        }
        let instance = |room: &Option<Arc<Room>>| room.as_ref().map(|room| room.instance.clone());
        if vrchat != self.vrchat || instance(&room) != instance(&self.room) {
            self.move_room();
        }
        self.room = room;
        self.vrchat = vrchat;
        if self.expired(now) {
            self.expire(now);
        } else if self.enabled {
            self.reset(now);
        } else {
            self.refresh(now);
        }
    }

    pub fn identified(&mut self, now: Time, key: Key) {
        if self.own_key == Some(key) {
            return;
        }
        self.own_key = Some(key);
        if self.expired(now) {
            self.expire(now);
        } else if self.invited.is_some() {
            self.members.remove(&key);
            self.reset(now);
            let keys: Vec<Key> = self.links.iter().map(|link| link.key).collect();
            for key in keys {
                self.register(key);
            }
        }
    }

    pub fn invite(&mut self, now: Time, wall_ms: u64) -> Group {
        let until_ms = wall_ms + INVITATION_MS;
        if !self.expired(now)
            && let Some(invited) = &mut self.invited
        {
            invited.group.until_ms = until_ms;
            invited.open_until = invited.open_until.max(now.after(INVITATION_MS));
            return invited.group;
        }
        let group = Group {
            secret: self.dice.secret(),
            session: self.dice.token(),
            until_ms,
        };
        self.join(now, wall_ms, group);
        group
    }

    pub fn join(&mut self, now: Time, wall_ms: u64, group: Group) -> bool {
        let lasts = group.until_ms.saturating_sub(wall_ms);
        if !(1..=LONGEST_INVITATION_MS).contains(&lasts) || self.retired.contains(&group.session) {
            return false;
        }
        let expired = self.expired(now);
        if let Some(invited) = &mut self.invited
            && invited.group.session == group.session
        {
            if invited.group.secret != group.secret || expired {
                return false;
            }
            if group.until_ms > invited.group.until_ms {
                invited.group = group;
                invited.open_until = invited.open_until.max(now.after(lasts));
            }
            return true;
        }
        self.move_room();
        self.retire_invitation();
        self.invited = Some(Invited {
            group,
            open_until: now.after(lasts),
            company_at: None,
        });
        self.enabled = true;
        self.reset(now);
        true
    }

    fn register(&mut self, key: Key) {
        let (Some(invited), Some(own), Some(link)) = (self.invited, self.own_key, self.link(key))
        else {
            return;
        };
        if self.topic.is_none() {
            return;
        }
        let mac = proof(
            &invited.group.secret,
            &link.binding,
            &[
                Field::Text("register"),
                Field::Text(&invited.group.session.to_string()),
                Field::Text(&own.to_string()),
                Field::Text(&self.run.to_string()),
            ],
        );
        let run = self.run;
        self.send(key, Frame::Register(Some(Register { run, mac })));
    }

    fn enroll(&mut self, now: Time, key: Key, register: Option<Register>) {
        let Some(link) = self.link(key) else {
            return;
        };
        let admitted = register.filter(|register| {
            self.topic.is_some()
                && self.own_key != Some(key)
                && self.invited.is_some_and(|invited| {
                    let fields = [
                        Field::Text("register"),
                        Field::Text(&invited.group.session.to_string()),
                        Field::Text(&key.to_string()),
                        Field::Text(&register.run.to_string()),
                    ];
                    proves(&register.mac, &invited.group.secret, &link.binding, &fields)
                })
        });
        let answers = admitted.is_some() && !link.enrolled;
        if let Some(link) = self.link_mut(key) {
            link.enrolled = admitted.is_some();
        }
        let Some(Register { run, .. }) = admitted else {
            return self.reject(key);
        };
        if answers {
            self.register(key);
        }
        match self.members.get(&key) {
            None if self.members.len() > MOST_OTHERS => {}
            None => {
                self.members.insert(key, run);
                self.reset(now);
            }
            Some(known) if *known != run => {
                self.members.insert(key, run);
                self.begin_proof(key);
            }
            Some(_) => {}
        }
    }

    fn admits(&self, key: Key) -> bool {
        self.authority.is_some() && (self.invited.is_none() || self.members.contains_key(&key))
    }

    fn begin_proof(&mut self, key: Key) {
        let nonce = self.admits(key).then(|| self.dice.token());
        if let Some(link) = self.link_mut(key) {
            link.forget_proof();
            link.nonce = nonce;
        }
        if nonce.is_some() {
            self.send(key, Frame::Challenge(nonce));
        }
    }

    fn challenged(&mut self, key: Key, nonce: Token) {
        if !self.admits(key) {
            return;
        }
        let link = self.links.iter_mut().find(|link| link.key == key);
        let (Some(authority), Some(link)) = (&self.authority, link) else {
            return;
        };
        if Some(nonce) == link.nonce || Some(nonce) == link.remote_nonce {
            return;
        }
        link.claim = None;
        link.proven = false;
        link.remote_nonce = Some(nonce);
        let own = *link.nonce.get_or_insert_with(|| self.dice.token());
        let mac = proof(
            &authority.proof_key,
            &link.binding,
            &[
                Field::Text("membership"),
                Field::Text(&authority.instance),
                Field::Text(&own.to_string()),
                Field::Text(&nonce.to_string()),
            ],
        );
        self.send(key, Frame::Challenge(Some(own)));
        self.send(key, Frame::Proof(Some(mac)));
    }

    fn proved(&mut self, key: Key, mac: Option<Secret>) {
        let (Some(authority), Some(link)) = (&self.authority, self.link(key)) else {
            return;
        };
        let (Some(own), Some(remote)) = (link.nonce, link.remote_nonce) else {
            return;
        };
        let (own, remote) = (own.to_string(), remote.to_string());
        let holds = mac.is_some_and(|mac| {
            let fields = [
                Field::Text("membership"),
                Field::Text(&authority.instance),
                Field::Text(&remote),
                Field::Text(&own),
            ];
            proves(&mac, &authority.proof_key, &link.binding, &fields)
        });
        if !holds {
            return self.reject(key);
        }
        if link.proven {
            return;
        }
        let scope: Arc<str> = self.scope_name().into();
        let mac = proof(
            &authority.proof_key,
            &link.binding,
            &[
                Field::Text("hello"),
                Field::Text(&authority.own),
                Field::Text(&authority.instance),
                Field::Text(&self.run.to_string()),
                Field::Text(&scope),
                Field::Text(&own),
                Field::Text(&remote),
            ],
        );
        let hello = Hello {
            member: authority.own.clone(),
            instance: authority.instance.clone(),
            run: self.run,
            scope,
            mac,
        };
        if let Some(link) = self.link_mut(key) {
            link.proven = true;
        }
        self.send(key, Frame::Hello(Some(hello)));
    }

    pub fn scope_name(&self) -> String {
        format!("{}:s{}", self.run, self.scopes)
    }

    fn claimed(&mut self, key: Key, hello: Option<Hello>) {
        let hello = hello.filter(|hello| self.believes(key, hello));
        let Some(hello) = hello else {
            return self.reject(key);
        };
        let Some(link) = self.link_mut(key) else {
            return;
        };
        let known = link.claim.as_ref().is_some_and(|claim| {
            claim.member == hello.member && claim.run == hello.run && claim.scope == hello.scope
        });
        if !known {
            link.claim = Some(Claim {
                member: hello.member,
                run: hello.run,
                scope: hello.scope,
                says: Says {
                    ready: false,
                    wants: false,
                },
                generation: 0,
                beat_for: 0,
                answered: 0,
                last_beat: None,
                told: 0,
            });
        }
    }

    fn believes(&self, key: Key, hello: &Hello) -> bool {
        let (Some(authority), Some(link)) = (&self.authority, self.link(key)) else {
            return false;
        };
        let (true, Some(own), Some(remote)) = (link.proven, link.nonce, link.remote_nonce) else {
            return false;
        };
        hello.instance == authority.instance
            && authority.members.contains(&hello.member)
            && hello.run != self.run
            && (self.invited.is_none() || self.members.get(&key) == Some(&hello.run))
            && (self.vrchat || *hello.member == *key.to_string())
            && proves(
                &hello.mac,
                &authority.proof_key,
                &link.binding,
                &[
                    Field::Text("hello"),
                    Field::Text(&hello.member),
                    Field::Text(&hello.instance),
                    Field::Text(&hello.run.to_string()),
                    Field::Text(&hello.scope),
                    Field::Text(&remote.to_string()),
                    Field::Text(&own.to_string()),
                ],
            )
    }

    pub fn connected(&mut self, now: Time, key: Key, binding: Handshake) {
        self.expire(now);
        self.authorized.remove(&key);
        self.lost.remove(&key);
        let link = Link {
            key,
            binding,
            enrolled: false,
            nonce: None,
            remote_nonce: None,
            proven: false,
            claim: None,
        };
        match self.link_mut(key) {
            Some(known) => *known = link,
            None => self.links.push(link),
        }
        self.register(key);
        self.begin_proof(key);
        self.refresh(now);
    }

    pub fn disconnected(&mut self, now: Time, key: Key) {
        if self.company()
            && let Some(invited) = &mut self.invited
        {
            invited.company_at = Some(now);
        }
        self.links.retain(|link| link.key != key);
        self.authorized.remove(&key);
        if self.members.contains_key(&key) {
            self.lost.insert(key, now);
        }
        self.expire(now);
        self.refresh(now);
    }

    pub fn set_ready(&mut self, now: Time, ready: bool) {
        let scope = self.scopes;
        self.expire(now);
        self.ready = ready && self.authority.is_some() && scope == self.scopes && !self.unsendable;
        self.refresh(now);
    }

    pub fn set_receiving(&mut self, now: Time, receiving: bool) {
        if self.receiving != receiving {
            self.receiving = receiving;
            self.expire(now);
            self.refresh(now);
        }
    }

    fn refresh(&mut self, now: Time) {
        let claims: Vec<Viewed> = self
            .claims()
            .map(|(key, claim)| Viewed {
                key,
                member: claim.member.clone(),
                scope: claim.scope.clone(),
                run: claim.run,
                ready: claim.says.ready,
                live: claim.live(now),
            })
            .collect();
        let settled = self.settled(now);
        let wants = settled
            && self.receiving
            && self.authority.as_ref().is_some_and(|authority| {
                let found: BTreeSet<&Arc<str>> = claims.iter().map(|claim| &claim.member).collect();
                claims.len() + 1 == authority.members.len()
                    && found.len() == claims.len()
                    && found
                        .iter()
                        .all(|member| authority.members.contains(*member))
                    && claims.iter().all(|claim| claim.ready && claim.live)
            });
        let view = View {
            room: self.rooms,
            scope: self.scopes,
            ready: self.ready,
            settled,
            wants,
            claims,
        };
        let changed = view != self.view;
        if changed {
            self.view = view;
            self.generation += 1;
        }
        let generation = self.generation;
        let direct = wants && self.claims().all(|(_, claim)| claim.answered == generation);
        let alone = |claim: &Claim| {
            let same = |viewed: &&Viewed| viewed.member == claim.member;
            self.view.claims.iter().filter(same).count() == 1
        };
        let ready = settled && self.ready;
        let reached: Vec<(Key, bool)> = self
            .claims()
            .filter(|(_, claim)| ready && alone(claim) && claim.live(now))
            .map(|(key, claim)| (key, claim.says.wants))
            .collect();
        self.targets = reached
            .iter()
            .filter(|(_, wants)| *wants)
            .map(|(key, _)| *key)
            .collect();
        let beaten: Vec<Key> = self.destinations(now).collect();
        self.authorized.extend(beaten);
        let revoked: Vec<Key> = self
            .authorized
            .iter()
            .filter(|key| !self.targets.contains(key))
            .copied()
            .collect();
        for key in revoked {
            self.authorized.remove(&key);
            self.says.push(Say::Revoke(key));
        }
        if changed || direct != self.direct {
            self.direct = direct;
            self.says.push(Say::Route {
                room: RoomNumber(self.rooms),
                direct,
            });
        }
        let mut told = Vec::new();
        for link in &mut self.links {
            if let Some(claim) = &mut link.claim
                && claim.told != generation
            {
                claim.told = generation;
                let ready = reached.iter().any(|(key, _)| *key == link.key);
                told.push((link.key, Says { ready, wants }));
            }
        }
        for (key, says) in told {
            let says = Some(says);
            self.send(key, Frame::State { generation, says });
        }
    }

    fn destinations(&self, now: Time) -> impl Iterator<Item = Key> {
        self.claims()
            .filter(move |(key, claim)| self.targets.contains(key) && claim.reached(now))
            .map(|(key, _)| key)
    }

    pub fn receive(&mut self, now: Time, key: Key, frame: Option<Frame>) {
        self.expire(now);
        self.refresh(now);
        let Some(frame) = frame.filter(|_| self.link(key).is_some()) else {
            return;
        };
        match frame {
            Frame::OtherVersion => self.reject(key),
            Frame::Register(register) => self.enroll(now, key, register),
            Frame::Challenge(Some(nonce)) => self.challenged(key, nonce),
            Frame::Challenge(None) => {}
            Frame::Proof(mac) => self.proved(key, mac),
            Frame::Hello(hello) => self.claimed(key, hello),
            Frame::Withdraw { left } => self.withdrawn(now, key, left),
            Frame::State { generation, says } => {
                let claim = self.link_mut(key).and_then(|link| link.claim.as_mut());
                if let Some(claim) = claim.filter(|claim| generation > claim.generation) {
                    match says {
                        Some(says) => {
                            claim.says = says;
                            claim.generation = generation;
                        }
                        None => self.reject(key),
                    }
                }
            }
            Frame::Heartbeat { generation } => {
                let newest = self.generation;
                let claim = self.link_mut(key).and_then(|link| link.claim.as_mut());
                if let Some(claim) =
                    claim.filter(|claim| (claim.answered..=newest).contains(&generation))
                {
                    claim.last_beat = Some(now);
                    claim.answered = generation;
                }
            }
            Frame::Original(original) => self.told(key, original),
        }
        self.refresh(now);
    }

    fn withdrawn(&mut self, now: Time, key: Key, left: bool) {
        if let Some(link) = self.link_mut(key) {
            link.forget_proof();
            link.enrolled &= !left;
        }
        if left && self.members.remove(&key).is_some() {
            self.reset(now);
        }
    }

    fn told(&mut self, key: Key, original: Original) {
        let Some(claim) = self.link(key).and_then(|link| link.claim.as_ref()) else {
            return;
        };
        if !self.direct
            || original.generation != self.generation
            || original.scope != claim.scope
            || original.sender != claim.member
            || original.run != claim.run
        {
            return;
        }
        let Some(unit) = original.unit else {
            return self.reject(key);
        };
        let identity = (original.sender.clone(), original.run, unit.id.clone());
        if self.seen.insert(identity) {
            self.says.push(Say::Original(Received {
                sender: original.sender,
                run: original.run,
                generation: original.generation,
                unit,
            }));
        }
    }

    pub fn tick(&mut self, now: Time) {
        self.expire(now);
        self.forget_absent(now);
        self.refresh(now);
        if now < self.next_beat {
            return;
        }
        self.next_beat = now.after(BEAT_MS);
        let mut beats = Vec::new();
        for link in &mut self.links {
            if let Some(claim) = &mut link.claim
                && claim.generation > 0
            {
                claim.beat_for = claim.generation;
                beats.push((link.key, claim.generation));
            }
        }
        for (key, generation) in beats {
            self.send(key, Frame::Heartbeat { generation });
        }
        let reached: Vec<Key> = self.destinations(now).collect();
        self.authorized.extend(reached);
    }

    pub fn publish(&mut self, now: Time, scope: ScopeNumber, unit: Unit) {
        self.expire(now);
        self.refresh(now);
        let Some(authority) = self
            .authority
            .as_ref()
            .filter(|_| self.ready && scope.0 == self.scopes && !self.sent.contains(&unit.id))
        else {
            return;
        };
        let original = |generation| {
            Frame::Original(Original {
                scope: self.scope_name().into(),
                sender: authority.own.clone(),
                run: self.run,
                generation,
                unit: Some(unit.clone()),
            })
        };
        let targets: Vec<(Key, u64)> = self
            .claims()
            .filter(|(key, claim)| self.targets.contains(key) && claim.reached(now))
            .map(|(key, claim)| (key, claim.generation))
            .collect();
        let largest = targets.iter().map(|(_, generation)| *generation).max();
        let longest = original(largest.unwrap_or(1)).write().len();
        if !unit.valid() || longest > crate::wire::LONGEST_FRAME {
            self.unsendable = true;
            self.ready = false;
            return self.refresh(now);
        }
        let frames: Vec<(Key, Frame)> = targets
            .into_iter()
            .map(|(key, generation)| (key, original(generation)))
            .collect();
        self.sent.insert(unit.id);
        for (key, frame) in frames {
            self.send(key, frame);
        }
    }
}
