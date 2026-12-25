use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use puripuly_base::speech::LanguageRun;
use puripuly_base::{Channel, Origin, Piece, TargetState, Text, Time, Turn, TurnId, TurnPhase};
use puripuly_messages::renderer::SpeakerStyle;

use crate::fragments::reading_ms;
use crate::piece::{Shown, Slot, View};
use crate::sentence;
use crate::speakers::{self, Painter};
use crate::status::{Content, Guide, GuideRequest, Line, TextScale};
use crate::words::Said;
pub use crate::words::Words;

pub const VISIBLE: usize = 2;
pub const LINGER_MS: u64 = 8_000;
pub const LATE_TRANSLATION_MS: u64 = 5_000;
pub const PEER_WAIT_MS: u64 = 1_000;
pub const UPPER_MS: u64 = 2_000;
const REMEMBERED: usize = 4_096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId {
    pub turn: TurnId,
    pub part: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Block {
    pub id: BlockId,
    pub channel: Channel,
    pub order: u64,
    pub appearance: u64,
    pub live: bool,
    pub early: bool,
    pub primary: Words,
    pub secondary: Words,
    pub secondary_enabled: bool,
    pub primary_is_source: bool,
    pub style: Option<SpeakerStyle>,
    pub expires: Option<Time>,
}

impl Block {
    pub fn looks_like(&self, other: &Self) -> bool {
        let language = |words: Option<&Words>| words.map(|words| words.language.clone());
        self.reads_like(other)
            && self.primary.language == other.primary.language
            && language(self.shown_secondary()) == language(other.shown_secondary())
            && (self.style == other.style || !self.early)
    }

    fn reads_like(&self, other: &Self) -> bool {
        let text = |words: Option<&Words>| words.map(|words| words.text.clone());
        self.id == other.id
            && self.live == other.live
            && self.primary.text == other.primary.text
            && text(self.shown_secondary()) == text(other.shown_secondary())
    }

    fn shown_secondary(&self) -> Option<&Words> {
        (self.secondary_enabled && !self.secondary.text.is_empty()).then_some(&self.secondary)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Picture {
    pub blocks: Vec<Block>,
    pub lower_slot: bool,
    pub speaker_divider: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum StageEvent {
    Turn(Arc<Turn>),
    Withdrawn(TurnId),
    Piece(Arc<Piece>),
    PieceFrozen { piece: TurnId, may_return: bool },
    PieceGone(TurnId),
    PiecesStopped,
    Content(Content),
    TextScale(TextScale),
    Guide(GuideRequest, Guide),
    GuidesChanged,
    Tick,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum StageEffect {
    Read(GuideRequest),
    Over(TurnId),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Caption {
    id: TurnId,
    channel: Channel,
    order: u64,
    source: Text,
    heard: Arc<[LanguageRun]>,
    translation: Option<Text>,
    closed: bool,
    ended: Option<Time>,
    kind: Kind,
    slots: Vec<Slot>,
    guides: BTreeMap<Line, (GuideRequest, Guide)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Kind {
    Typed {
        awaited: bool,
    },
    Spoken {
        awaited: bool,
        staged: bool,
    },
    Voice {
        hidden: bool,
        staged: bool,
        told: bool,
    },
    Piece(Box<Shown>),
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct Gone {
    through: Option<TurnId>,
    beyond: BTreeSet<TurnId>,
}

impl Gone {
    fn contains(&self, id: TurnId) -> bool {
        self.through >= Some(id) || self.beyond.contains(&id)
    }

    fn insert(&mut self, id: TurnId) {
        if self.contains(id) {
            return;
        }
        self.beyond.insert(id);
        if self.beyond.len() > REMEMBERED {
            self.through = self.beyond.pop_first();
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Stage {
    content: Content,
    scale: TextScale,
    captions: Vec<Caption>,
    live: Option<TurnId>,
    last_own: Option<TurnId>,
    newest_line: Option<TurnId>,
    voices: BTreeMap<Channel, (TurnId, TurnId)>,
    gone: Gone,
    returning: BTreeSet<TurnId>,
    retired: BTreeMap<Channel, u64>,
    orders: u64,
    last_appearance: u64,
    last_arrival: Option<Time>,
    painter: Painter,
    picture: Picture,
    effects: Vec<StageEffect>,
}

impl Stage {
    pub fn new(content: Content, scale: TextScale) -> Self {
        Self {
            content,
            scale,
            captions: Vec::new(),
            live: None,
            last_own: None,
            newest_line: None,
            voices: BTreeMap::new(),
            gone: Gone::default(),
            returning: BTreeSet::new(),
            retired: BTreeMap::new(),
            orders: 0,
            last_appearance: 0,
            last_arrival: None,
            painter: Painter::default(),
            picture: Picture::default(),
            effects: Vec::new(),
        }
    }

    pub fn picture(&self) -> &Picture {
        &self.picture
    }

    pub fn shown_whole(&self) -> impl Iterator<Item = (TurnId, &Arc<str>)> {
        self.captions.iter().filter_map(|caption| {
            let shown = caption.piece()?;
            let visible = self.picture.blocks.iter().filter(|block| {
                block.id.turn == caption.id && block.channel == Channel::Peer && !block.early
            });
            (!shown.from_source
                && shown.complete(visible.map(|block| block.id.part), &caption.slots))
            .then_some((caption.id, shown.piece.translation.as_ref()?))
        })
    }

    pub fn frontiers(&self) -> impl Iterator<Item = (Channel, u64)> {
        self.retired.iter().filter_map(|(channel, retired)| {
            let earliest = self
                .captions
                .iter()
                .filter(|caption| caption.channel == *channel)
                .map(|caption| caption.order - 1)
                .min();
            let through = earliest.map_or(*retired, |earliest| earliest.min(*retired));
            (through > 0).then_some((*channel, through))
        })
    }

    pub fn next_wake(&self) -> Option<Time> {
        self.captions
            .iter()
            .flat_map(|caption| {
                caption
                    .slots
                    .iter()
                    .filter_map(|slot| caption.deadline(slot, self.live))
            })
            .chain(self.admission().map(|(_, at)| at))
            .min()
    }

    pub fn clear(&mut self) -> Vec<StageEffect> {
        for caption in std::mem::take(&mut self.captions) {
            self.retire(&caption);
            match &caption.kind {
                Kind::Typed { .. } => self.gone.insert(caption.id),
                Kind::Spoken { .. } | Kind::Voice { .. } => {}
                Kind::Piece(shown) => {
                    self.effects.push(StageEffect::Over(caption.id));
                    self.gone.insert(caption.id);
                    if shown.piece.preview {
                        self.returning.insert(caption.id);
                    }
                }
            }
        }
        self.live = None;
        self.last_own = None;
        self.last_appearance = 0;
        self.last_arrival = None;
        self.painter = Painter::default();
        self.picture = Picture::default();
        std::mem::take(&mut self.effects)
    }

    pub fn skip(&mut self, turn: &Turn) {
        if turn.typed() {
            self.gone.insert(turn.id);
        }
    }

    pub fn on_event(&mut self, now: Time, event: StageEvent) -> Vec<StageEffect> {
        self.expire(now);
        let admits = match event {
            StageEvent::Turn(turn) => self.turn(now, &turn),
            StageEvent::Withdrawn(id) => {
                self.remove(id);
                self.gone.insert(id);
                false
            }
            StageEvent::Piece(piece) => self.piece(now, piece),
            StageEvent::PieceFrozen { piece, may_return } => {
                if let Some(shown) = self.caption_mut(piece).and_then(Caption::piece_mut) {
                    shown.frozen = Some(may_return);
                }
                false
            }
            StageEvent::PieceGone(id) => {
                self.remove(id);
                self.gone.insert(id);
                self.returning.remove(&id);
                false
            }
            StageEvent::PiecesStopped => {
                for caption in &mut self.captions {
                    if let Some(shown) = caption.piece_mut() {
                        shown.stopped = true;
                    }
                }
                false
            }
            StageEvent::Content(content) => {
                let turned = content.translating != self.content.translating;
                self.content = content;
                if turned {
                    self.lay_out_again(now, |_| true);
                }
                !turned
            }
            StageEvent::TextScale(scale) => {
                self.scale = scale;
                self.lay_out_again(now, Shown::cut);
                true
            }
            StageEvent::Guide(request, guide) => {
                if let Some((asked, answer)) = self
                    .caption_mut(request.turn)
                    .and_then(|caption| caption.guides.get_mut(&request.line))
                    && *asked == request
                {
                    *answer = guide;
                }
                false
            }
            StageEvent::GuidesChanged => {
                for caption in &mut self.captions {
                    caption.guides.clear();
                }
                false
            }
            StageEvent::Tick => true,
        };
        self.arrange(now, admits);
        loop {
            let due = self.admission().is_some_and(|(_, at)| at <= now);
            if !due && self.fits_beside_translations().is_none() {
                break;
            }
            self.arrange(now, due);
        }
        std::mem::take(&mut self.effects)
    }

    fn caption(&self, id: TurnId) -> Option<&Caption> {
        self.captions.iter().find(|caption| caption.id == id)
    }

    fn caption_mut(&mut self, id: TurnId) -> Option<&mut Caption> {
        self.captions.iter_mut().find(|caption| caption.id == id)
    }

    fn slot(&self, id: BlockId) -> Option<&Slot> {
        self.caption(id.turn)?
            .slots
            .iter()
            .find(|slot| slot.part == id.part)
    }

    fn slot_mut(&mut self, id: BlockId) -> Option<&mut Slot> {
        self.caption_mut(id.turn)?
            .slots
            .iter_mut()
            .find(|slot| slot.part == id.part)
    }

    fn on_screen(&self) -> impl Iterator<Item = &Block> {
        self.picture
            .blocks
            .iter()
            .filter(|block| self.slot(block.id).is_some())
    }

    fn retire(&mut self, caption: &Caption) {
        let retired = self.retired.entry(caption.channel).or_default();
        *retired = caption.order.max(*retired);
    }

    fn remove(&mut self, id: TurnId) -> Option<Caption> {
        let index = self.captions.iter().position(|caption| caption.id == id)?;
        let caption = self.captions.remove(index);
        self.retire(&caption);
        self.gone.insert(id);
        if self.live == Some(id) {
            self.live = None;
        }
        Some(caption)
    }

    fn depart(&mut self, id: TurnId) {
        if let Some(caption) = self.remove(id)
            && caption.piece().is_some()
        {
            self.effects.push(StageEffect::Over(id));
        }
    }

    fn leave(&mut self, id: BlockId, expired: bool) {
        let Some(caption) = self.caption_mut(id.turn) else {
            return;
        };
        let Kind::Piece(shown) = &mut caption.kind else {
            self.remove(id.turn);
            return;
        };
        shown.pushed_out |= !expired;
        let waiting_counts = !(expired && shown.frozen == Some(true));
        caption.slots.retain(|slot| {
            if slot.part == id.part {
                shown.leave(slot);
            }
            slot.part != id.part
        });
        let more = |slot: &Slot| !slot.dormant && (!slot.waits || waiting_counts);
        if !caption.slots.iter().any(more) {
            let returns = expired && shown.frozen == Some(true) && !shown.pushed_out;
            self.depart(id.turn);
            if returns {
                self.returning.insert(id.turn);
            }
        }
    }

    fn expire(&mut self, now: Time) {
        let over: Vec<_> = self
            .captions
            .iter()
            .flat_map(|caption| {
                caption
                    .slots
                    .iter()
                    .filter(|slot| {
                        caption
                            .deadline(slot, self.live)
                            .is_some_and(|deadline| deadline <= now)
                    })
                    .map(|slot| caption.block_id(slot))
            })
            .collect();
        for id in over {
            if !self.hide(id.turn) {
                self.leave(id, true);
            }
        }
    }

    fn hide(&mut self, id: TurnId) -> bool {
        let Some(caption) = self.caption_mut(id).filter(|caption| !caption.closed) else {
            return false;
        };
        let Kind::Voice { hidden, .. } = &mut caption.kind else {
            return false;
        };
        *hidden = true;
        for slot in &mut caption.slots {
            slot.changed = None;
        }
        true
    }

    fn turn(&mut self, now: Time, turn: &Turn) -> bool {
        if turn.origin == Origin::Direct {
            self.voice(now, turn);
        } else if turn.channel == Channel::Own {
            self.newest_line = self.newest_line.max(Some(turn.id));
            if let Some((place, voice)) = self.voices.get(&Channel::Own).copied()
                && place < turn.id
                && self.caption(voice).is_some_and(Caption::open_voice)
            {
                self.remove(voice);
            }
            if turn.typed() {
                self.typed(now, turn);
            } else {
                self.spoken(now, turn);
            }
        }
        turn.channel == Channel::Peer
    }

    fn typed(&mut self, now: Time, turn: &Turn) {
        if self.gone.contains(turn.id)
            || turn.phase == TurnPhase::Open
            || turn.source.text.trim().is_empty()
        {
            return;
        }
        let target = turn.targets.first();
        let kind = Kind::Typed {
            awaited: target.is_some_and(|target| target.state != TargetState::SourceOnly),
        };
        let settled = turn.settled();
        let caption = self.entry(now, turn, kind.clone());
        caption.kind = kind;
        caption.source = turn.source.clone();
        caption.heard = turn.heard.clone();
        caption.translation = translated(turn);
        caption.closed = true;
        if settled {
            caption.ended.get_or_insert(now);
        }
    }

    fn spoken(&mut self, now: Time, turn: &Turn) {
        if self.gone.contains(turn.id) {
            return;
        }
        if matches!(turn.phase, TurnPhase::Cancelled | TurnPhase::Expired) {
            self.remove(turn.id);
            self.gone.insert(turn.id);
            return;
        }
        let translation = translated(turn);
        let closed = turn.phase != TurnPhase::Open;
        let settled = turn.settled();
        let fits = closed || translation.is_some() && sentence::complete(&turn.source.text);
        let retained = self.last_own.is_some_and(|last| turn.id < last);
        if self.caption(turn.id).is_none() && (!fits || retained) {
            return;
        }
        if fits && !retained {
            self.last_own = Some(turn.id);
        }
        let pending = !settled
            && turn
                .targets
                .first()
                .is_some_and(|target| target.state == TargetState::Pending);
        let caption = self.entry(
            now,
            turn,
            Kind::Spoken {
                awaited: true,
                staged: false,
            },
        );
        let was_closed = caption.closed;
        if fits && (translation.is_some() || caption.translation.is_none() || settled) {
            if !was_closed {
                caption.source = turn.source.clone();
                caption.heard = turn.heard.clone();
            }
            caption.translation = translation;
            caption.closed = closed;
        } else if caption.source.text == turn.source.text {
            caption.closed = closed;
        }
        if caption.closed && !was_closed {
            for slot in &mut caption.slots {
                slot.changed = Some(now);
            }
        }
        let expected = caption.translation.is_some() || pending;
        if let Kind::Spoken { awaited, .. } = &mut caption.kind {
            *awaited = expected;
        }
        self.present(now, turn.id, retained, settled);
    }

    fn voice(&mut self, now: Time, turn: &Turn) {
        let peer = turn.channel == Channel::Peer;
        let place = (turn.place, turn.id);
        let overtaken = self
            .voices
            .get(&turn.channel)
            .is_some_and(|newest| place < *newest)
            || !peer && self.newest_line.is_some_and(|line| turn.place < line);
        if self.gone.contains(turn.id) || overtaken {
            return;
        }
        let words = |text: &Arc<str>, language: &Arc<str>| {
            let text = sentence::latest(text);
            (!text.is_empty()).then(|| Text {
                text: text.into(),
                language: language.clone(),
            })
        };
        let source = words(&turn.source.text, &turn.source.language);
        let translation = turn.targets.first().and_then(|target| match &target.state {
            TargetState::Ready(text) => words(text, &target.language),
            _ => None,
        });
        if source.is_none() && translation.is_none() {
            return;
        }
        self.voices.insert(turn.channel, place);
        let earlier: Vec<_> = self
            .captions
            .iter()
            .filter(|caption| {
                caption.channel == turn.channel && caption.id != turn.id && caption.open_voice()
            })
            .map(|caption| caption.id)
            .collect();
        for id in earlier {
            self.remove(id);
        }

        let settled = turn.settled();
        let content = self.content;
        let order = self.orders + 2;
        let known = self.caption(turn.id).is_some();
        let caption = self.entry(
            now,
            turn,
            Kind::Voice {
                hidden: false,
                staged: false,
                told: false,
            },
        );
        let said = |text: Option<&Text>| text.map(|text| text.text.clone());
        let source_changed =
            said(source.as_ref()) != Some(caption.source.text.clone()).filter(|t| !t.is_empty());
        let changed = said(translation.as_ref()) != said(caption.translation.as_ref())
            || if peer {
                content.show_peer_original && source.is_some() && source_changed
            } else {
                source_changed
            };
        if source.is_some() || !peer || !known {
            caption.source = source.unwrap_or(Text {
                text: "".into(),
                language: turn.source.language.clone(),
            });
        }
        caption.heard = Arc::default();
        caption.translation = translation;
        caption.closed = settled;
        if settled {
            caption.ended.get_or_insert(now);
            if !peer {
                for slot in &mut caption.slots {
                    slot.changed = Some(now);
                }
            }
        }
        let tells = caption.says_something(content);
        if let Kind::Voice { hidden, told, .. } = &mut caption.kind
            && (*hidden && changed || !*told)
        {
            for slot in &mut caption.slots {
                slot.order = order;
                if *hidden {
                    slot.changed = Some(now);
                }
            }
            *hidden = false;
            *told |= tells;
            self.orders = order;
        }
        if !peer {
            self.last_own = Some(turn.id);
            self.present(now, turn.id, false, settled);
        }
    }

    fn entry(&mut self, now: Time, turn: &Turn, kind: Kind) -> &mut Caption {
        let index = self
            .captions
            .iter()
            .position(|caption| caption.id == turn.id)
            .unwrap_or_else(|| {
                self.orders += 1;
                let mut slot = Slot::new(0, self.orders);
                slot.changed = (turn.channel == Channel::Own).then_some(now);
                self.captions.push(Caption {
                    id: turn.id,
                    channel: turn.channel,
                    order: self.orders,
                    source: Text {
                        text: "".into(),
                        language: turn.source.language.clone(),
                    },
                    heard: Arc::default(),
                    translation: None,
                    closed: false,
                    ended: None,
                    kind,
                    slots: vec![slot],
                    guides: BTreeMap::new(),
                });
                self.captions.len() - 1
            });
        &mut self.captions[index]
    }

    fn present(&mut self, now: Time, id: TurnId, retained: bool, settled: bool) {
        let Some(caption) = self.caption(id) else {
            return;
        };
        let translated = caption.translation.is_some();
        let order = caption.order;
        let mut stays_back = caption.staged() && retained;
        if translated {
            let staged: Vec<_> = self
                .captions
                .iter()
                .filter(|caption| caption.staged() && caption.id != id && caption.order < order)
                .map(|caption| caption.id)
                .collect();
            for id in staged {
                self.remove(id);
            }
            stays_back = false;
        } else {
            stays_back |= self.would_displace_translation(id, !settled);
        }
        if let Some(caption) = self.caption_mut(id) {
            caption.stage(stays_back);
            if settled {
                caption.ended.get_or_insert(now);
            }
        }
        if !retained && !stays_back {
            self.live = Some(id);
        }
        if settled && self.live == Some(id) {
            self.live = None;
        }
    }

    fn would_displace_translation(&self, id: TurnId, live: bool) -> bool {
        if !self.content.show_translation
            || self.picture.blocks.iter().any(|block| block.id.turn == id)
        {
            return false;
        }
        let chosen = self.choose(live.then_some(id), Some(id));
        self.on_screen().any(|block| {
            block.channel == Channel::Own
                && block.id.turn != id
                && block.shown_secondary().is_some()
                && self
                    .caption(block.id.turn)
                    .is_some_and(|caption| !caption.staged())
                && !chosen.contains(&block.id)
        })
    }

    fn piece(&mut self, now: Time, piece: Arc<Piece>) -> bool {
        let id = piece.id;
        let known = self.caption(id).is_some();
        let returns = !piece.preview && self.returning.contains(&id);
        let refused = !known && self.gone.contains(id) && !returns
            || piece
                .needs
                .iter()
                .any(|needed| self.gone.contains(*needed) && self.caption(*needed).is_none());
        if refused {
            if !known {
                self.gone.insert(id);
                self.effects.push(StageEffect::Over(id));
            }
            return false;
        }
        self.returning.remove(&id);
        let view = self.view(now);
        let publishes = self.content.show_peer_original || !self.content.translating;
        let screen: Vec<_> = self.picture.blocks.iter().map(|block| block.id).collect();
        let mut orders = self.orders;
        if !known {
            orders += 1;
            let mut caption = Caption::of(&piece, now, orders);
            if piece.as_original
                && let Kind::Piece(shown) = &mut caption.kind
            {
                shown.hold(&mut caption.slots, orders, publishes.then_some(now));
            } else {
                orders -= 1;
            }
            self.captions.push(caption);
        }
        let Some(caption) = self.caption_mut(id) else {
            return false;
        };
        let Kind::Piece(shown) = &mut caption.kind else {
            return false;
        };
        let before = std::mem::replace(&mut shown.piece, piece.clone());
        shown.paint.revise(&before.voice, &piece.voice);
        let reworded = !known || !same_words(&before, &piece);
        let mut stays = true;
        if reworded {
            shown.frozen = None;
            if known || !piece.as_original {
                stays = shown.lay_out(&mut caption.slots, &mut orders, known, view, |part| {
                    screen.contains(&BlockId { turn: id, part })
                });
            }
            caption.source = piece.source.clone();
            caption.heard = piece.heard.clone();
            caption.translation = piece.translation.clone().map(|text| Text {
                text,
                language: piece.target.clone(),
            });
            caption.closed = !piece.preview;
        }
        self.orders = orders;
        if !stays {
            self.depart(id);
        }
        for absorbed in piece.absorbs.iter().filter(|absorbed| **absorbed != id) {
            self.remove(*absorbed);
            self.gone.insert(*absorbed);
            self.returning.remove(absorbed);
        }
        reworded
    }

    fn view(&self, now: Time) -> View {
        View {
            now,
            translating: self.content.translating,
            scale: self.scale,
        }
    }

    fn lay_out_again(&mut self, now: Time, which: impl Fn(&Shown) -> bool) {
        let view = self.view(now);
        let screen: Vec<_> = self.picture.blocks.iter().map(|block| block.id).collect();
        let mut empty = Vec::new();
        for caption in &mut self.captions {
            let turn = caption.id;
            let Kind::Piece(shown) = &mut caption.kind else {
                continue;
            };
            if !which(shown) {
                continue;
            }
            let stays = shown.lay_out(&mut caption.slots, &mut self.orders, false, view, |part| {
                screen.contains(&BlockId { turn, part })
            });
            if !stays {
                empty.push(turn);
            }
        }
        for id in empty {
            self.depart(id);
        }
    }

    fn drop_stopped(&mut self) {
        let mut empty = Vec::new();
        for caption in &mut self.captions {
            let Kind::Piece(shown) = &mut caption.kind else {
                continue;
            };
            if !shown.stopped {
                continue;
            }
            caption.slots.retain(|slot| {
                let stays = !slot.waits && !slot.dormant;
                if !stays {
                    shown.leave(slot);
                }
                stays
            });
            if caption.slots.is_empty() {
                empty.push(caption.id);
            }
        }
        for id in empty {
            self.depart(id);
        }
    }

    fn fits_beside_translations(&self) -> Option<(TurnId, bool)> {
        let staged = self.captions.iter().filter(|caption| caption.staged());
        let newest = staged.max_by_key(|caption| caption.order)?;
        let open = newest.ended.is_none();
        (!self.would_displace_translation(newest.id, open)).then_some((newest.id, open))
    }

    fn bring_forward(&mut self) {
        let Some((id, open)) = self.fits_beside_translations() else {
            return;
        };
        let older: Vec<_> = self
            .captions
            .iter()
            .filter(|caption| caption.staged() && caption.id != id)
            .map(|caption| caption.id)
            .collect();
        for id in older {
            self.remove(id);
        }
        if let Some(caption) = self.caption_mut(id) {
            caption.stage(false);
        }
        if open {
            self.live = Some(id);
        }
    }

    fn admission(&self) -> Option<(BlockId, Time)> {
        let (id, slot) = self
            .captions
            .iter()
            .filter(|caption| caption.piece().is_some_and(|shown| shown.frozen.is_none()))
            .flat_map(|caption| {
                caption
                    .slots
                    .iter()
                    .map(|slot| (caption.block_id(slot), slot))
            })
            .filter(|(_, slot)| slot.waits && !slot.dormant)
            .min_by_key(|(_, slot)| slot.order)?;
        let latest = slot.since?.after(PEER_WAIT_MS);
        if self.on_screen().nth(1).is_none() {
            return Some((id, Time::ZERO));
        }
        let upper = self
            .on_screen()
            .find(|block| Some(block.id.turn) != self.live)?;
        let free = if self.content.translating {
            self.slot(upper.id)?.protected
        } else {
            self.last_arrival.map(|at| at.after(PEER_WAIT_MS))
        };
        Some((id, free.map_or(Time::ZERO, |free| free.min(latest))))
    }

    fn choose(&self, live: Option<TurnId>, trial: Option<TurnId>) -> Vec<BlockId> {
        let mut settled = Vec::new();
        let mut protected = Vec::new();
        for caption in &self.captions {
            for slot in &caption.slots {
                if !caption.selectable(slot, self.content, trial)
                    || trial.is_some() && slot.part > 0
                {
                    continue;
                }
                let id = caption.block_id(slot);
                if live == Some(caption.id) && caption.lines(slot, self.content).is_some() {
                    protected.push(id);
                } else {
                    settled.push((slot.order, id));
                }
            }
        }
        settled.sort_unstable();
        let rest = settled
            .len()
            .saturating_sub(VISIBLE.saturating_sub(protected.len()));
        settled
            .into_iter()
            .skip(rest)
            .map(|(_, id)| id)
            .chain(protected)
            .collect()
    }

    fn arrange(&mut self, now: Time, admits: bool) {
        self.drop_stopped();
        self.expire(now);
        self.bring_forward();
        if admits
            && let Some((id, at)) = self.admission()
            && at <= now
            && let Some(slot) = self.slot_mut(id)
        {
            slot.waits = false;
        }

        let chosen = self.choose(self.live, None);
        let displaced: Vec<_> = self
            .captions
            .iter()
            .flat_map(|caption| {
                caption
                    .slots
                    .iter()
                    .filter(|slot| caption.selectable(slot, self.content, None))
                    .map(|slot| caption.block_id(slot))
            })
            .filter(|id| !chosen.contains(id))
            .collect();
        for id in displaced {
            if !self.hide(id.turn) {
                self.leave(id, false);
            }
        }

        let mut blocks: Vec<_> = chosen
            .into_iter()
            .filter_map(|id| self.draw(now, id))
            .collect();
        blocks.sort_by_key(|block| block.appearance);
        self.time_blocks(now, &mut blocks);
        self.color(&mut blocks);
        if blocks
            .iter()
            .any(|block| !self.picture.blocks.iter().any(|old| old.id == block.id))
        {
            self.last_arrival = Some(now);
        }
        let same_place =
            |old: &Block, new: &Block| old.id == new.id && old.appearance == new.appearance;
        self.picture.lower_slot = match (self.picture.blocks.as_slice(), blocks.as_slice()) {
            ([_, lower], [only]) => same_place(lower, only),
            ([old], [only]) => self.picture.lower_slot && same_place(old, only),
            _ => false,
        };
        self.picture.blocks = blocks;
    }

    fn draw(&mut self, now: Time, id: BlockId) -> Option<Block> {
        let content = self.content;
        let live = self.live == Some(id.turn);
        let next = self.last_appearance + 1;
        let caption = self.caption_mut(id.turn)?;
        let slot = caption.slots.iter().position(|slot| slot.part == id.part)?;
        let lines = caption.lines(&caption.slots[slot], content)?;
        let appearance = *caption.slots[slot].appearance.get_or_insert(next);
        if let Kind::Voice { told, .. } = &mut caption.kind {
            *told = true;
        }
        let requests = caption.ask(&lines);
        let block = caption.block(id, content, live, appearance, lines, now);
        self.last_appearance = self.last_appearance.max(appearance);
        self.effects
            .extend(requests.into_iter().map(StageEffect::Read));
        Some(block)
    }

    fn time_blocks(&mut self, now: Time, blocks: &mut [Block]) {
        let upper_peer = |blocks: &[Block]| {
            let peer = |block: &&Block| block.channel == Channel::Peer;
            (blocks.len() > 1)
                .then(|| blocks.iter().find(peer).map(|block| block.id))
                .flatten()
        };
        let upper_before = upper_peer(&self.picture.blocks);
        let upper = upper_peer(blocks);
        let translating = self.content.translating;
        let live = self.live;
        for block in blocks {
            let before = self.picture.blocks.iter().find(|old| old.id == block.id);
            let new = before.is_none();
            let same = before.is_some_and(|before| before.reads_like(block));
            let Some(caption) = self.caption_mut(block.id.turn) else {
                continue;
            };
            if !same && let Kind::Piece(shown) = &mut caption.kind {
                shown.last_visible = Some(now);
            }
            let Some(index) = caption
                .slots
                .iter()
                .position(|slot| slot.part == block.id.part)
            else {
                continue;
            };
            let slot = &mut caption.slots[index];
            if !same {
                slot.changed = Some(now);
            }
            if new {
                slot.upper = None;
            }
            if upper == Some(block.id) && translating {
                if upper_before != upper {
                    slot.upper = None;
                }
                let since = *slot.upper.get_or_insert(now);
                let read = slot
                    .changed
                    .unwrap_or(now)
                    .after(reading_ms(&block.primary.text));
                slot.protected = Some(read.max(since.after(UPPER_MS)));
            } else {
                slot.upper = None;
                slot.protected = None;
            }
            block.expires = caption.deadline(&caption.slots[index], live);
        }
    }

    fn color(&mut self, blocks: &mut [Block]) {
        let mut shown: Vec<_> = self
            .captions
            .iter_mut()
            .filter(|caption| blocks.iter().any(|block| block.id.turn == caption.id))
            .filter_map(|caption| {
                let shown = caption.piece_mut()?;
                Some((shown.piece.place, &shown.piece.voice, &mut shown.paint))
            })
            .collect();
        self.painter.paint(&mut shown);
        for block in blocks.iter_mut() {
            block.style = match self.caption(block.id.turn).map(|caption| &caption.kind) {
                Some(Kind::Piece(shown)) => shown.paint.style,
                _ if block.channel == Channel::Peer => Some(SpeakerStyle::Gold),
                _ => None,
            };
        }
        self.picture.speaker_divider = match blocks {
            [upper, lower] => {
                let look = |block: &Block| {
                    let shown = self.caption(block.id.turn)?.piece()?;
                    Some((&shown.piece.voice, &shown.paint))
                };
                match (look(upper), look(lower)) {
                    (Some(upper), Some(lower)) => speakers::divided(upper, lower),
                    _ => false,
                }
            }
            _ => false,
        };
    }
}

struct Lines {
    primary: Option<Said>,
    secondary: Option<Said>,
    primary_is_source: bool,
}

impl Caption {
    fn of(piece: &Arc<Piece>, now: Time, order: u64) -> Self {
        Self {
            id: piece.id,
            channel: Channel::Peer,
            order,
            source: piece.source.clone(),
            heard: piece.heard.clone(),
            translation: None,
            closed: !piece.preview,
            ended: None,
            kind: Kind::Piece(Box::new(Shown::new(piece.clone(), now))),
            slots: Vec::new(),
            guides: BTreeMap::new(),
        }
    }

    fn block_id(&self, slot: &Slot) -> BlockId {
        BlockId {
            turn: self.id,
            part: slot.part,
        }
    }

    fn piece(&self) -> Option<&Shown> {
        match &self.kind {
            Kind::Piece(shown) => Some(shown),
            _ => None,
        }
    }

    fn piece_mut(&mut self) -> Option<&mut Shown> {
        match &mut self.kind {
            Kind::Piece(shown) => Some(shown),
            _ => None,
        }
    }

    fn open_voice(&self) -> bool {
        matches!(self.kind, Kind::Voice { .. }) && !self.closed
    }

    fn staged(&self) -> bool {
        matches!(
            self.kind,
            Kind::Spoken { staged: true, .. } | Kind::Voice { staged: true, .. }
        )
    }

    fn stage(&mut self, back: bool) {
        if let Kind::Spoken { staged, .. } | Kind::Voice { staged, .. } = &mut self.kind {
            *staged = back;
        }
    }

    fn says_something(&self, content: Content) -> bool {
        self.channel == Channel::Own
            || self.translation.is_some()
            || content.show_peer_original
                && (self.closed || !content.translating)
                && !self.source.text.is_empty()
    }

    fn deadline(&self, slot: &Slot, live: Option<TurnId>) -> Option<Time> {
        let ended = self.ended.map(|at| at.after(LATE_TRANSLATION_MS));
        let lingers = slot.changed.map(|at| at.after(LINGER_MS));
        match &self.kind {
            Kind::Voice { hidden: true, .. } => self.ended,
            Kind::Spoken { .. } if !self.closed && live == Some(self.id) => None,
            Kind::Piece(shown) if slot.dormant => Some(
                slot.changed
                    .or(shown.last_visible)
                    .map_or(shown.since.after(LATE_TRANSLATION_MS), |at| {
                        at.after(LINGER_MS)
                    }),
            ),
            Kind::Piece(_) if slot.waits => None,
            Kind::Piece(shown) => lingers.or(Some(shown.since.after(LATE_TRANSLATION_MS))),
            _ if self.staged() => lingers.map(|at| at.after(LATE_TRANSLATION_MS)),
            _ => lingers.or(ended),
        }
    }

    fn selectable(&self, slot: &Slot, content: Content, trial: Option<TurnId>) -> bool {
        match &self.kind {
            Kind::Typed { .. } => true,
            Kind::Spoken { staged, .. } => !staged || trial == Some(self.id),
            Kind::Voice { hidden, staged, .. } => {
                !hidden && (!staged || trial == Some(self.id)) && self.says_something(content)
            }
            Kind::Piece(shown) => {
                !slot.waits
                    && !slot.dormant
                    && (!content.translating
                        || !shown.piece.as_original
                        || content.show_peer_original)
            }
        }
    }

    fn lines(&self, slot: &Slot, content: Content) -> Option<Lines> {
        let source = || Said::all(Line::Source, &self.source, &self.heard, self.closed);
        let translation = || {
            let text = self.translation.as_ref()?;
            Said::all(Line::Translation, text, &Arc::default(), self.closed)
        };
        let shown = match &self.kind {
            Kind::Typed { .. } | Kind::Spoken { .. } => {
                return Some(Lines {
                    primary: Some(source()?),
                    secondary: translation().filter(|_| content.show_translation),
                    primary_is_source: false,
                });
            }
            Kind::Voice { .. } if self.channel == Channel::Own => {
                let translation = translation().filter(|_| content.show_translation);
                return Some(match source() {
                    Some(source) => Lines {
                        primary: Some(source),
                        secondary: translation.map(Said::on_one_line),
                        primary_is_source: false,
                    },
                    None => Lines {
                        primary: Some(Said {
                            settled: false,
                            ..translation?
                        }),
                        secondary: None,
                        primary_is_source: false,
                    },
                });
            }
            Kind::Voice { .. } => {
                return Some(Lines {
                    primary: translation(),
                    secondary: source().filter(|_| content.show_peer_original),
                    primary_is_source: false,
                });
            }
            Kind::Piece(shown) => shown,
        };
        let fragment = shown.fragment(slot)?;
        if !shown.from_source {
            let text = self.translation.as_ref()?;
            return Some(Lines {
                primary: Some(Said::part(
                    Line::Translation,
                    text,
                    &Arc::default(),
                    self.closed,
                    fragment,
                )),
                secondary: source().filter(|_| content.show_peer_original && shown.first(slot)),
                primary_is_source: false,
            });
        }
        let original = Said::part(
            Line::Source,
            &self.source,
            &self.heard,
            self.closed,
            fragment,
        );
        Some(if content.translating && shown.piece.as_original {
            Lines {
                primary: None,
                secondary: Some(original),
                primary_is_source: false,
            }
        } else {
            Lines {
                primary: Some(original),
                secondary: None,
                primary_is_source: true,
            }
        })
    }

    fn ask(&mut self, lines: &Lines) -> Vec<GuideRequest> {
        let mut requests = Vec::new();
        for said in [&lines.primary, &lines.secondary].into_iter().flatten() {
            if !said.settled {
                continue;
            }
            let request = GuideRequest {
                turn: self.id,
                channel: self.channel,
                line: said.line,
                text: said.whole.text.clone(),
                language: said.whole.language.clone(),
                heard: said.heard.clone(),
            };
            if self
                .guides
                .get(&said.line)
                .is_none_or(|(asked, _)| *asked != request)
            {
                self.guides
                    .insert(said.line, (request.clone(), Guide::None));
                requests.push(request);
            }
        }
        requests
    }

    fn block(
        &self,
        id: BlockId,
        content: Content,
        live: bool,
        appearance: u64,
        lines: Lines,
        now: Time,
    ) -> Block {
        let words = |said: Said| {
            let guide = match self.guides.get(&said.line) {
                Some((asked, guide)) if said.settled && asked.text == said.whole.text => guide,
                _ => &Guide::None,
            };
            said.words(guide)
        };
        let primary = lines.primary.map_or_else(Words::none, words);
        let secondary = lines.secondary.map(words);
        let awaited = match &self.kind {
            Kind::Typed { awaited } | Kind::Spoken { awaited, .. } => *awaited,
            Kind::Voice { .. } | Kind::Piece(_) => true,
        };
        let secondary_enabled = match self.channel {
            Channel::Own if secondary.is_none() => {
                content.show_translation && (awaited || primary.guide == Guide::None)
            }
            _ => secondary.is_some(),
        };
        Block {
            id,
            channel: self.channel,
            order: self.order,
            appearance,
            live,
            early: self.channel == Channel::Peer && !self.closed,
            primary,
            secondary: secondary.unwrap_or_else(Words::none),
            secondary_enabled,
            primary_is_source: lines.primary_is_source,
            style: None,
            expires: Some(now),
        }
    }
}

fn translated(turn: &Turn) -> Option<Text> {
    let target = turn.targets.first()?;
    match &target.state {
        TargetState::Ready(text) if !text.trim().is_empty() => Some(Text {
            text: text.clone(),
            language: target.language.clone(),
        }),
        _ => None,
    }
}

fn same_words(one: &Piece, other: &Piece) -> bool {
    one.source == other.source
        && one.heard == other.heard
        && one.target == other.target
        && one.translation == other.translation
        && one.preview == other.preview
        && one.as_original == other.as_original
}
