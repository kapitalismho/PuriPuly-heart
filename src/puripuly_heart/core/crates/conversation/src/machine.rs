use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use puripuly_base::speech::{Original, Recognized, SegmentId, SpeakerChange, SpeechId};
use puripuly_base::voice::Voiced;
use puripuly_base::{
    Channel, ContextEntry, Failure, Origin, Piece, Seen, Text, Time, Turn, TurnId,
};

use crate::context::Context;
use crate::direct::Voices;
use crate::own::Own;
use crate::peer::Peer;
use crate::speech::Gathering;
use crate::text::trimmed;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ticket(u64);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TypedLine {
    pub(crate) text: Arc<str>,
    pub(crate) origin: Origin,
}

impl TypedLine {
    pub fn new(text: &str) -> Option<Self> {
        Self::of(Origin::Typed, text)
    }

    pub fn copied(text: &str) -> Option<Self> {
        Self::of(Origin::Copied, text)
    }

    fn of(origin: Origin, text: &str) -> Option<Self> {
        let text = trimmed(text);
        (!text.is_empty()).then(|| Self {
            text: text.into(),
            origin,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Languages {
    pub source: Arc<str>,
    pub detected: bool,
    pub targets: Vec<Arc<str>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    pub own: Languages,
    pub peer: Languages,
    pub peer_speakers: bool,
    pub translating: bool,
    pub concurrency: usize,
    pub prompt: Option<Arc<str>>,
    pub captions: bool,
    pub caption_scale_percent: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Service {
    pub insists: bool,
    pub slots: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Limits {
    pub running: usize,
    pub waiting: usize,
    pub pieces: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            running: 2,
            waiting: 8,
            pieces: 32,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Typed(TypedLine),
    Composing(bool),
    Recognized(Recognized),
    Original(Arc<Original>),
    Direct(bool),
    RoomLeft,
    Reserved(Vec<u8>),
    Voiced(Channel, Voiced),
    Seen {
        piece: TurnId,
        seen: Seen,
    },
    Answered {
        ticket: Ticket,
        result: Result<Arc<str>, Failure>,
    },
    Configured(Arc<Settings>),
    ServiceReplaced(Option<Service>),
    Stopped(Channel),
    Cleared,
    Tick,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Final,
    Preview,
    Repair,
    Continuation,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Neighbours {
    pub parts: Arc<[Text]>,
    pub index: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Request {
    pub ticket: Ticket,
    pub turn: TurnId,
    pub channel: Channel,
    pub kind: Kind,
    pub early: bool,
    pub source: Text,
    pub target: Arc<str>,
    pub context: Arc<[ContextEntry]>,
    pub speaker: Option<Arc<str>>,
    pub prompt: Option<Arc<str>>,
    pub neighbours: Neighbours,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Originals {
    pub busy: bool,
    pub full: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TypingReason {
    Composing,
    Submitted(TurnId),
    Speaking,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Refusal {
    Overloaded,
    NothingToTranslate(TurnId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GiveUp {
    Overloaded,
    WaitedTooLong,
    NoAnswer,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    Admitted(TurnId),
    Refused(Refusal),
    Translate(Request),
    StopTranslation(Ticket),
    Turn(Arc<Turn>),
    Withdrawn(TurnId),
    Piece(Arc<Piece>),
    PieceFrozen {
        piece: TurnId,
        may_return: bool,
    },
    PieceGone(TurnId),
    PiecesStopped,
    Typing(TypingReason, bool),
    Holding(Vec<SegmentId>),
    EarlyUseful(Channel, bool),
    OriginalsTranslated(Vec<u64>, Arc<str>),
    Originals(Originals),
    Failed {
        channel: Channel,
        turn: TurnId,
        failure: Failure,
    },
    GaveUp {
        channel: Channel,
        turn: TurnId,
        reason: GiveUp,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Common {
    pub settings: Arc<Settings>,
    pub service: Option<Service>,
    pub context: Context,
    turns: u64,
    tickets: u64,
}

pub struct Shared<'a> {
    common: &'a mut Common,
    effects: Vec<Effect>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Conversation {
    common: Common,
    own: Own,
    peer: Peer,
    voices: Voices,
    holding: Vec<SegmentId>,
    early: [bool; 2],
}

impl Settings {
    pub fn asks_like(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
            || self.own == other.own
                && self.peer == other.peer
                && self.translating == other.translating
                && self.prompt == other.prompt
    }
}

impl Refusal {
    pub fn code(self) -> &'static str {
        match self {
            Self::Overloaded => "translation_overload",
            Self::NothingToTranslate(_) => "text_not_admitted",
        }
    }
}

impl GiveUp {
    pub fn code(self) -> &'static str {
        match self {
            Self::Overloaded => "translation_overload",
            Self::WaitedTooLong => "translation_timeout",
            Self::NoAnswer => "translation.child_timeout",
        }
    }
}

impl Deref for Shared<'_> {
    type Target = Common;

    fn deref(&self) -> &Common {
        self.common
    }
}

impl DerefMut for Shared<'_> {
    fn deref_mut(&mut self) -> &mut Common {
        self.common
    }
}

impl Shared<'_> {
    pub fn tell(&mut self, effect: Effect) {
        self.effects.push(effect);
    }
}

impl Common {
    pub fn next_turn(&mut self) -> TurnId {
        self.turns += 1;
        TurnId(self.turns)
    }

    pub fn next_ticket(&mut self) -> Ticket {
        self.tickets += 1;
        Ticket(self.tickets)
    }

    pub fn translating(&self) -> bool {
        self.settings.translating && self.service.is_some()
    }

    pub fn has_room(&self, running: usize) -> bool {
        let slots = self.service.and_then(|service| service.slots);
        let most = self.settings.concurrency.min(slots.unwrap_or(usize::MAX));
        self.translating() && running < most
    }
}

impl Conversation {
    pub fn new(settings: Arc<Settings>, limits: Limits) -> Self {
        Self {
            common: Common {
                settings,
                service: None,
                context: Context::default(),
                turns: 0,
                tickets: 0,
            },
            own: Own::new(limits),
            peer: Peer::new(limits),
            voices: Voices::default(),
            holding: Vec::new(),
            early: [false; 2],
        }
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let Self {
            common,
            own,
            peer,
            voices,
            holding,
            early,
        } = self;
        let mut shared = Shared {
            common,
            effects: Vec::new(),
        };
        let shared = &mut shared;
        own.end_overdue(now, shared);
        peer.end_overdue(now, shared);
        match event {
            Event::Typed(line) => own.typed(now, shared, line),
            Event::Composing(active) => own.composing(now, shared, active),
            Event::Recognized(recognized) => match channel(&recognized) {
                Channel::Own => own.recognized(now, shared, recognized),
                Channel::Peer => peer.recognized(now, shared, recognized),
            },
            Event::Original(original) => peer.original(now, shared, &original),
            Event::Direct(direct) => peer.route(direct),
            Event::RoomLeft => peer.leave_room(now, shared),
            Event::Reserved(colors) => peer.colors.reserve(colors),
            Event::Voiced(channel, voiced) => voices.voiced(shared, channel, voiced),
            Event::Seen { piece, seen } => peer.seen(shared, piece, seen),
            Event::Answered { ticket, result } => {
                let mut result = Some(result);
                own.answered(shared, ticket, &mut result);
                if let Some(result) = result {
                    peer.answered(shared, ticket, result);
                }
            }
            Event::Configured(settings) => configured(shared, own, peer, settings),
            Event::ServiceReplaced(service) => {
                shared.service = service;
                own.service_replaced(shared);
                peer.service_replaced(shared);
            }
            Event::Stopped(Channel::Own) => {
                own.speech = Gathering::default();
                own.cancel(shared, false);
                voices.stopped(shared, |channel| channel == Channel::Own);
            }
            Event::Stopped(Channel::Peer) => {
                peer.cancel(shared);
                voices.stopped(shared, |channel| channel == Channel::Peer);
                shared.context.clear_peer();
            }
            Event::Cleared => {
                shared.context.clear();
                own.stop_composing(shared);
                own.speech = Gathering::default();
                own.cancel(shared, true);
                peer.cancel(shared);
                voices.stopped(shared, |_| true);
            }
            Event::Tick => {}
        }
        own.advance(now, shared);
        peer.advance(now, shared);
        let holds = own.holding();
        if holds != *holding {
            holding.clone_from(&holds);
            shared.tell(Effect::Holding(holds));
        }
        peer.tell_originals(shared);
        let running = own.running() + peer.running();
        let useful = [
            (Channel::Own, own.wants_early(shared, running)),
            (Channel::Peer, peer.wants_early(shared, running)),
        ];
        for (told, (channel, now)) in early.iter_mut().zip(useful) {
            if std::mem::replace(told, now) != now {
                shared.tell(Effect::EarlyUseful(channel, now));
            }
        }
        std::mem::take(&mut shared.effects)
    }

    pub fn next_wake(&self) -> Option<Time> {
        self.own.wakes().chain(self.peer.wakes()).min()
    }
}

fn configured(shared: &mut Shared, own: &mut Own, peer: &mut Peer, settings: Arc<Settings>) {
    let before = std::mem::replace(&mut shared.settings, settings);
    let after = shared.settings.clone();
    if before.translating != after.translating {
        shared.context.clear();
        peer.forget_translations(|_| true);
    }
    let languages = |settings: &Languages| (settings.source.clone(), settings.targets.clone());
    let changed = languages(&before.own) != languages(&after.own);
    if changed || before.own.detected != after.own.detected {
        own.speech.start_over();
        own.cancel(shared, changed);
    }
    if before.peer != after.peer {
        peer.start_over(shared);
    }
}

fn channel(recognized: &Recognized) -> Channel {
    let speech = match recognized {
        Recognized::Serving { channel, .. } | Recognized::Interrupted { channel, .. } => {
            return *channel;
        }
        Recognized::Began { segment, .. } | Recognized::Ended { segment, .. } => {
            return segment.channel;
        }
        Recognized::Guess { speech, .. }
        | Recognized::Frozen { speech, .. }
        | Recognized::Closed { speech, .. }
        | Recognized::Speakers(SpeakerChange::Revised { speech, .. }) => speech,
        Recognized::Speakers(SpeakerChange::Merged { .. }) => return Channel::Peer,
    };
    match speech {
        SpeechId::Segment(segment) => segment.channel,
        SpeechId::Unit { channel, .. } => *channel,
    }
}
