use std::collections::{BTreeMap, VecDeque};
use std::num::NonZeroUsize;
use std::sync::Arc;

use puripuly_base::{Channel, Origin, TargetState, Time, Turn, TurnId, TurnPhase};

use crate::format::{DEFAULT_SOURCE_FORMAT, Retention, compose, retention, stack};
use crate::wrap::{is_blank, length, pages, slices, trim};

pub const PAGE_INTERVAL_MS: u64 = 3_000;
const MAX_LINES: usize = 9;
const SPEECH_WAIT_MS: u64 = 12_000;
const INPUT_TYPING_MS: u64 = 3_000;
const SUBMITTED_TYPING_MS: u64 = 10_000;
const TURNS_REMEMBERED: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChatboxSettings {
    pub address: String,
    pub send: bool,
    pub clear: bool,
    pub max_chars: NonZeroUsize,
    pub include_source: bool,
    pub source_format: String,
    pub notices: bool,
}

impl Default for ChatboxSettings {
    fn default() -> Self {
        Self {
            address: "/chatbox/input".to_owned(),
            send: true,
            clear: false,
            max_chars: NonZeroUsize::new(144).unwrap_or(NonZeroUsize::MIN),
            include_source: false,
            source_format: DEFAULT_SOURCE_FORMAT.to_owned(),
            notices: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OwnTurn(Arc<Turn>);

impl OwnTurn {
    pub fn new(turn: Arc<Turn>) -> Option<Self> {
        (turn.channel == Channel::Own).then_some(Self(turn))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TypingReason {
    Input,
    Submitted(TurnId),
    Speech,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Turn(OwnTurn),
    Withdrawn(TurnId),
    Settings(Arc<ChatboxSettings>),
    Disclosed(Arc<str>),
    Announced(Arc<str>),
    Typing(TypingReason, bool),
    TypingCleared,
    Sent(bool),
    TypingSent(bool),
    Tick,
    Closed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    Send(Arc<str>),
    Typing(bool),
    Shown(TurnId),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Offer {
    settings: Arc<ChatboxSettings>,
    held: Option<Message>,
    text: Option<Arc<str>>,
    spoken: bool,
    closed: bool,
    done: bool,
    through: bool,
    failed: bool,
}

impl Offer {
    fn new(settings: Arc<ChatboxSettings>, turn: &Turn) -> Self {
        Self {
            settings,
            held: None,
            text: None,
            spoken: !turn.typed(),
            closed: false,
            done: false,
            through: false,
            failed: false,
        }
    }

    fn settled(&self) -> bool {
        self.done && self.through && self.held.is_none()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Coverage {
    source: Arc<str>,
    targets: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Message {
    turn: Option<TurnId>,
    coverage: Option<Coverage>,
    supersedes: Option<TurnId>,
    finished: bool,
    text: Arc<str>,
    sliced: bool,
    retention: Option<Retention>,
    expires: Option<Time>,
    shown: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Recent {
    turn: Option<TurnId>,
    retention: Retention,
    at: Time,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Active {
    message: Message,
    pages: VecDeque<(usize, Arc<str>)>,
    count: usize,
    recent: Vec<Recent>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct SentPages {
    turn: Option<TurnId>,
    coverage: Option<Coverage>,
    pages: Vec<Option<Arc<str>>>,
    last: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum InFlight {
    Page,
    Announcement,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Chatbox {
    settings: Arc<ChatboxSettings>,
    offers: BTreeMap<TurnId, Offer>,
    latest: Option<TurnId>,
    active: Option<Active>,
    overtaking: Option<Message>,
    waiting: VecDeque<Message>,
    next_page: Time,
    sent: SentPages,
    recent: Vec<Recent>,
    in_flight: Option<InFlight>,
    typing: BTreeMap<TypingReason, Option<Time>>,
    typing_shown: bool,
    typing_in_flight: bool,
    closed: bool,
}

impl Chatbox {
    pub fn settings(&self) -> &ChatboxSettings {
        &self.settings
    }

    pub fn new(settings: Arc<ChatboxSettings>) -> Self {
        Self {
            settings,
            offers: BTreeMap::new(),
            latest: None,
            active: None,
            overtaking: None,
            waiting: VecDeque::new(),
            next_page: Time::ZERO,
            sent: SentPages::default(),
            recent: Vec::new(),
            in_flight: None,
            typing: BTreeMap::new(),
            typing_shown: false,
            typing_in_flight: false,
            closed: false,
        }
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        if self.closed {
            return effects;
        }
        match event {
            Event::Turn(OwnTurn(turn)) if turn.phase == TurnPhase::Cancelled => {
                self.withdraw(now, turn.id, &mut effects);
            }
            Event::Turn(OwnTurn(turn)) => self.turn(&turn),
            Event::Withdrawn(turn) => self.withdraw(now, turn, &mut effects),
            Event::Settings(settings) => self.settings = settings,
            Event::Disclosed(text) if self.settings.notices => {
                self.place(now, Message::notice(text), None, &mut effects);
            }
            Event::Announced(text) if self.settings.notices && !is_blank(&text) => {
                self.in_flight = Some(InFlight::Announcement);
                effects.push(Effect::Send(trim(&text).into()));
            }
            Event::Disclosed(_) | Event::Announced(_) => {}
            Event::Typing(reason, on) => self.type_for(now, reason, on, &mut effects),
            Event::TypingCleared => self.stop_typing(&mut effects),
            Event::Sent(delivered) => self.sent(now, delivered, &mut effects),
            Event::TypingSent(delivered) => {
                self.typing_in_flight = false;
                if delivered {
                    self.typing_shown = !self.typing.is_empty();
                }
            }
            Event::Tick => self.tick(now, &mut effects),
            Event::Closed => {
                self.stop_typing(&mut effects);
                self.active = None;
                self.waiting.clear();
                self.offers.clear();
                self.closed = true;
            }
        }
        self.release(now, &mut effects);
        effects
    }

    pub fn next_wake(&self) -> Option<Time> {
        self.active
            .is_some()
            .then_some(self.next_page)
            .into_iter()
            .chain(self.typing.values().copied().flatten())
            .min()
    }

    fn turn(&mut self, turn: &Turn) {
        while self.offers.len() >= TURNS_REMEMBERED {
            self.offers.pop_first();
        }
        let offer = self
            .offers
            .entry(turn.id)
            .or_insert_with(|| Offer::new(Arc::clone(&self.settings), turn));
        if offer.settled() {
            return;
        }
        offer.closed |= turn.phase != TurnPhase::Open;
        offer.done = turn.settled();
        let message = Message::of(turn, &offer.settings);
        match message {
            None => {
                offer.held = None;
                offer.through |= offer.done;
            }
            Some(message) if offer.failed || offer.text.as_ref() != Some(&message.text) => {
                offer.held = Some(message);
            }
            Some(message) => {
                offer.held = None;
                if message.finished {
                    self.finish(turn.id);
                }
            }
        }
    }

    fn release(&mut self, now: Time, effects: &mut Vec<Effect>) {
        while self.in_flight.is_none()
            && !self.typing_in_flight
            && let Some(turn) = self.next_to_offer()
            && let Some(offer) = self.offers.get_mut(&turn)
            && let Some(mut message) = offer.held.take()
        {
            message.expires = offer.spoken.then(|| now.after(SPEECH_WAIT_MS));
            offer.text = Some(Arc::clone(&message.text));
            offer.through &= !offer.spoken;
            offer.through |= message.supersedes.is_none();
            offer.failed = false;
            self.offer(now, message, effects);
            self.type_for(now, TypingReason::Speech, false, effects);
        }
    }

    fn next_to_offer(&self) -> Option<TurnId> {
        let unsettled = self.offers.iter().filter(|(_, offer)| !offer.settled());
        for (turn, offer) in unsettled {
            let held = offer.held.is_some();
            if offer.closed || held && Some(*turn) >= self.latest {
                return held.then_some(*turn);
            }
        }
        None
    }

    fn through(&mut self, turn: Option<TurnId>) {
        if let Some(offer) = turn.and_then(|turn| self.offers.get_mut(&turn)) {
            offer.through = true;
        }
    }

    fn take_back(&mut self, message: Message) {
        if message.turn == self.latest {
            return;
        }
        if let Some(offer) = message.turn.and_then(|turn| self.offers.get_mut(&turn))
            && !offer.through
        {
            offer.text = None;
            offer.held.get_or_insert(message);
        }
    }

    fn finish(&mut self, turn: TurnId) {
        self.active
            .iter_mut()
            .map(|active| &mut active.message)
            .chain(&mut self.waiting)
            .filter(|message| message.turn == Some(turn))
            .for_each(|message| message.finished = true);
    }

    fn offer(&mut self, now: Time, message: Message, effects: &mut Vec<Effect>) {
        let Some(turn) = message.supersedes else {
            self.place(now, message, None, effects);
            return;
        };
        self.latest = Some(turn);
        let position = self
            .waiting
            .iter()
            .position(|waiting| waiting.supersedes.is_some());
        if let Some(position) = position
            && let Some(overtaken) = self.waiting.remove(position)
        {
            self.take_back(overtaken);
        }
        if let Some(active) = self
            .active
            .take_if(|active| active.message.supersedes.is_some())
        {
            if active.message.supersedes != Some(turn)
                && active.message.finished
                && now >= self.next_page
            {
                self.active = Some(active);
                self.overtaking = Some(message);
                self.send_page(effects);
                return;
            }
            self.take_back(active.message);
        }
        self.place(now, message, position, effects);
    }

    fn place(
        &mut self,
        now: Time,
        message: Message,
        position: Option<usize>,
        effects: &mut Vec<Effect>,
    ) {
        if self.active.is_some() {
            self.waiting
                .insert(position.unwrap_or(self.waiting.len()), message);
            return;
        }
        self.start(now, message, effects);
        self.drain(now, effects);
    }

    fn drain(&mut self, now: Time, effects: &mut Vec<Effect>) {
        while self.active.is_none()
            && let Some(message) = self.waiting.pop_front()
        {
            if message.expires.is_none_or(|expires| now <= expires) {
                self.start(now, message, effects);
            } else {
                self.through(message.turn);
            }
        }
    }

    fn start(&mut self, now: Time, message: Message, effects: &mut Vec<Effect>) {
        let text = trim(&message.text);
        if text.is_empty() {
            self.sent = SentPages::default();
            self.through(message.turn);
            return;
        }
        let width = self.settings.max_chars.get();
        let own = if message.sliced && text.contains('\n') && length(text) > width {
            slices(text, width)
        } else {
            pages(text, width)
        };
        let (parts, recent) = self.stack_recent(now, &message, own);
        if message.supersedes.is_none() || message.supersedes != self.sent.turn {
            self.sent = SentPages {
                turn: message.supersedes,
                ..SentPages::default()
            };
        }
        if self.sent.coverage != message.coverage {
            self.sent.pages.clear();
            self.sent.coverage.clone_from(&message.coverage);
        }
        let count = parts.len();
        let last = parts
            .last()
            .map(|page| (count - 1, Arc::<str>::from(page.as_str())));
        let mut pages: VecDeque<(usize, Arc<str>)> = parts
            .into_iter()
            .enumerate()
            .filter(|(index, page)| {
                self.sent.pages.get(*index).and_then(Option::as_deref) != Some(page.as_str())
            })
            .map(|(index, page)| (index, page.into()))
            .collect();
        if pages.is_empty() && self.sent.last.is_some_and(|shown| shown >= count) {
            pages.extend(last);
        }
        let Some((first, _)) = pages.front() else {
            self.sent.pages.truncate(count);
            self.through(message.turn);
            return;
        };
        let at_once = *first == 0 || *first < self.sent.pages.len() || now >= self.next_page;
        self.active = Some(Active {
            message,
            pages,
            count,
            recent,
        });
        if at_once {
            self.send_page(effects);
        }
    }

    fn stack_recent(
        &self,
        now: Time,
        message: &Message,
        own: Vec<String>,
    ) -> (Vec<String>, Vec<Recent>) {
        let Some(retention) = &message.retention else {
            return (own, Vec::new());
        };
        let current = Recent {
            turn: message.turn,
            retention: retention.clone(),
            at: now,
        };
        let Some(previous) = self
            .recent
            .iter()
            .rfind(|recent| recent.turn != message.turn)
            .filter(|previous| now.since(previous.at) <= retention.seconds * 1_000)
        else {
            return (own, vec![current]);
        };
        let recent = vec![previous.clone(), current];
        if let [body] = own.as_slice() {
            let stacked = stack(retention, body, &previous.retention);
            if length(&stacked) <= self.settings.max_chars.get()
                && stacked.matches('\n').count() < MAX_LINES
            {
                return (vec![stacked], recent);
            }
        }
        (own, recent)
    }

    fn send_page(&mut self, effects: &mut Vec<Effect>) {
        if let Some((_, page)) = self.active.as_ref().and_then(|active| active.pages.front()) {
            self.in_flight = Some(InFlight::Page);
            effects.push(Effect::Send(Arc::clone(page)));
        }
    }

    fn sent(&mut self, now: Time, delivered: bool, effects: &mut Vec<Effect>) {
        match self.in_flight.take() {
            Some(InFlight::Page) => self.page_sent(now, delivered, effects),
            Some(InFlight::Announcement) if delivered => self.recent.clear(),
            Some(InFlight::Announcement) | None => {}
        }
    }

    fn page_sent(&mut self, now: Time, delivered: bool, effects: &mut Vec<Effect>) {
        self.next_page = now.after(PAGE_INTERVAL_MS);
        let turn = self.active.as_ref().and_then(|active| active.message.turn);
        self.through(turn);
        if !delivered && let Some(offer) = turn.and_then(|turn| self.offers.get_mut(&turn)) {
            offer.failed = offer.spoken;
        }
        if let Some(active) = &mut self.active
            && let Some((index, page)) = active.pages.pop_front()
        {
            if delivered {
                self.recent.clone_from(&active.recent);
                if !std::mem::replace(&mut active.message.shown, true) {
                    effects.extend(active.message.turn.map(Effect::Shown));
                }
            }
            if active.message.supersedes.is_some() {
                if index == self.sent.pages.len() {
                    self.sent.pages.push(delivered.then_some(page));
                } else if delivered {
                    self.sent.pages[index] = Some(page);
                }
                if delivered {
                    self.sent.last = Some(index);
                    self.sent.pages.truncate(active.count);
                }
            }
            if active.pages.is_empty() {
                self.active = None;
            }
        }
        if let Some(message) = self.overtaking.take() {
            self.active = None;
            self.start(now, message, effects);
        }
        self.drain(now, effects);
    }

    fn withdraw(&mut self, now: Time, turn: TurnId, effects: &mut Vec<Effect>) {
        self.offers.remove(&turn);
        self.waiting.retain(|message| message.turn != Some(turn));
        if self
            .active
            .take_if(|active| active.message.turn == Some(turn))
            .is_some()
        {
            self.sent = SentPages::default();
            self.drain(now, effects);
        }
    }

    fn tick(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let reasons = self.typing.len();
        self.typing
            .retain(|_, until| until.is_none_or(|until| now < until));
        if self.typing.len() < reasons {
            self.show_typing(true, effects);
        }
        if now >= self.next_page {
            self.send_page(effects);
        }
    }

    fn type_for(&mut self, now: Time, reason: TypingReason, on: bool, effects: &mut Vec<Effect>) {
        let was_typing = !self.typing.is_empty();
        if on {
            let until = match reason {
                TypingReason::Input => Some(now.after(INPUT_TYPING_MS)),
                TypingReason::Submitted(_) => Some(now.after(SUBMITTED_TYPING_MS)),
                TypingReason::Speech => None,
            };
            self.typing.insert(reason, until);
        } else {
            self.typing.remove(&reason);
        }
        self.show_typing(was_typing, effects);
    }

    fn stop_typing(&mut self, effects: &mut Vec<Effect>) {
        self.typing.clear();
        self.show_typing(self.typing_shown, effects);
    }

    fn show_typing(&mut self, was_typing: bool, effects: &mut Vec<Effect>) {
        let typing = !self.typing.is_empty();
        if typing != was_typing || typing != self.typing_shown {
            self.typing_in_flight = true;
            effects.push(Effect::Typing(typing));
        }
    }
}

impl Message {
    fn notice(text: Arc<str>) -> Self {
        Self {
            turn: None,
            coverage: None,
            supersedes: None,
            finished: true,
            text,
            sliced: false,
            retention: None,
            expires: None,
            shown: false,
        }
    }

    fn of(turn: &Turn, settings: &ChatboxSettings) -> Option<Self> {
        let source = &turn.source.text;
        let single = turn.targets.len() < 2;
        let ready: Vec<&Arc<str>> = turn
            .targets
            .iter()
            .filter_map(|target| match &target.state {
                TargetState::Ready(text) if !is_blank(text) => Some(text),
                _ => None,
            })
            .collect();
        let translation: Option<Arc<str>> = match ready.as_slice() {
            [] => None,
            [text] if single => Some(Arc::clone(text)),
            texts => {
                let lines: Vec<&str> = texts.iter().map(|text| trim(text)).collect();
                Some(lines.join("\n").into())
            }
        };
        let untranslated = turn.settled()
            && turn.targets.iter().all(|target| match &target.state {
                TargetState::SourceOnly => true,
                TargetState::Failed | TargetState::Ready(_) => single,
                TargetState::Pending | TargetState::Cancelled | TargetState::Expired => false,
            });
        let templated = settings.include_source && single && translation.is_some();
        let text = match &translation {
            Some(translation) if templated => {
                compose(&settings.source_format, source, translation).into()
            }
            Some(translation) => Arc::clone(translation),
            None if untranslated => Arc::clone(source),
            None => return None,
        };
        let coverage = (turn.origin == Origin::Spoken).then(|| Coverage {
            source: Arc::clone(source),
            targets: turn
                .targets
                .iter()
                .enumerate()
                .filter(|(_, target)| is_shown(&target.state))
                .map(|(index, _)| index)
                .collect(),
        });
        let keeps_order = translation.is_some() || !single || !turn.typed();
        Some(Self {
            turn: Some(turn.id),
            coverage,
            supersedes: keeps_order.then_some(turn.id),
            finished: turn.typed() || turn.settled(),
            text,
            sliced: !turn.typed() || !single && translation.is_some(),
            retention: settings
                .include_source
                .then(|| {
                    retention(
                        &settings.source_format,
                        source,
                        translation.as_ref(),
                        templated,
                    )
                })
                .flatten(),
            expires: None,
            shown: false,
        })
    }
}

fn is_shown(state: &TargetState) -> bool {
    matches!(state, TargetState::Ready(text) if !is_blank(text))
}
