use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use puripuly_base::{Channel, TargetState, Time, Turn, TurnId, TurnPhase};

use crate::status::{Content, Guide, GuideRequest, Line};

pub const VISIBLE: usize = 2;
pub const LINGER_MS: u64 = 8_000;
pub const LATE_TRANSLATION_MS: u64 = 5_000;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Block {
    pub turn: TurnId,
    pub channel: Channel,
    pub appearance: u64,
    pub live: bool,
    pub primary: Words,
    pub secondary: Words,
    pub secondary_enabled: bool,
    pub primary_is_source: bool,
    pub expires: Time,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Words {
    pub text: Arc<str>,
    pub language: Arc<str>,
    pub guide: Guide,
}

impl Block {
    pub fn looks_like(&self, other: &Self) -> bool {
        let language = |words: Option<&Words>| words.map(|words| words.language.clone());
        self.reads_like(other)
            && self.primary.language == other.primary.language
            && language(self.shown_secondary()) == language(other.shown_secondary())
    }

    fn reads_like(&self, other: &Self) -> bool {
        let text = |words: Option<&Words>| words.map(|words| words.text.clone());
        self.turn == other.turn
            && self.live == other.live
            && self.primary.text == other.primary.text
            && text(self.shown_secondary()) == text(other.shown_secondary())
    }

    fn shown_secondary(&self) -> Option<&Words> {
        (self.secondary_enabled && !self.secondary.text.is_empty()).then_some(&self.secondary)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Caption {
    turn: Arc<Turn>,
    appearance: Option<u64>,
    changed: Option<Time>,
    settled: Option<Time>,
    guides: BTreeMap<Line, (GuideRequest, Guide)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct Retired {
    through: Option<TurnId>,
    beyond: BTreeSet<TurnId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Picture {
    pub blocks: Vec<Block>,
    pub lower_slot: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum StageEvent {
    Turn(Arc<Turn>),
    Withdrawn(TurnId),
    Content(Content),
    Guide(GuideRequest, Guide),
    GuidesChanged,
    Tick,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Stage {
    content: Content,
    captions: BTreeMap<TurnId, Caption>,
    retired: BTreeMap<Channel, Retired>,
    last_appearance: u64,
    picture: Picture,
}

impl Stage {
    pub fn new(content: Content) -> Self {
        Self {
            content,
            captions: BTreeMap::new(),
            retired: BTreeMap::from([
                (Channel::Own, Retired::default()),
                (Channel::Peer, Retired::default()),
            ]),
            last_appearance: 0,
            picture: Picture::default(),
        }
    }

    pub fn picture(&self) -> &Picture {
        &self.picture
    }

    pub fn frontiers(&self) -> impl Iterator<Item = (Channel, TurnId)> {
        self.retired
            .iter()
            .filter_map(|(channel, retired)| Some((*channel, retired.through?)))
    }

    pub fn next_wake(&self) -> Option<Time> {
        self.captions.values().filter_map(Caption::deadline).min()
    }

    pub fn clear(&mut self) {
        let turns: Vec<_> = self
            .captions
            .values()
            .map(|caption| caption.turn.clone())
            .collect();
        for turn in turns {
            self.skip(&turn);
        }
        self.captions.clear();
        self.last_appearance = 0;
        self.picture = Picture::default();
    }

    pub fn skip(&mut self, turn: &Turn) {
        let retired = self.retired.entry(turn.channel).or_default();
        retired.through = retired.through.max(Some(turn.id));
        retired.beyond.clear();
    }

    pub fn on_event(&mut self, now: Time, event: StageEvent) -> Vec<GuideRequest> {
        self.expire(now);
        match event {
            StageEvent::Turn(turn) => self.follow(now, turn),
            StageEvent::Withdrawn(id) => self.retire(id),
            StageEvent::Content(content) => self.content = content,
            StageEvent::Guide(request, guide) => {
                if let Some((asked, answer)) = self
                    .captions
                    .get_mut(&request.turn)
                    .and_then(|caption| caption.guides.get_mut(&request.line))
                    && *asked == request
                {
                    *answer = guide;
                }
            }
            StageEvent::GuidesChanged => {
                for caption in self.captions.values_mut() {
                    caption.guides.clear();
                }
            }
            StageEvent::Tick => {}
        }
        self.arrange(now)
    }

    fn follow(&mut self, now: Time, turn: Arc<Turn>) {
        let retired = &self.retired[&turn.channel];
        if retired.through >= Some(turn.id) || retired.beyond.contains(&turn.id) {
            return;
        }
        let caption = self.captions.entry(turn.id).or_insert_with(|| Caption {
            turn: turn.clone(),
            appearance: None,
            changed: None,
            settled: None,
            guides: BTreeMap::new(),
        });
        if turn.settled() {
            caption.settled.get_or_insert(now);
        }
        caption.turn = turn;
    }

    fn expire(&mut self, now: Time) {
        let over: Vec<_> = self
            .captions
            .iter()
            .filter(|(_, caption)| caption.deadline().is_some_and(|deadline| deadline <= now))
            .map(|(id, _)| *id)
            .collect();
        for id in over {
            self.retire(id);
        }
    }

    fn retire(&mut self, id: TurnId) {
        let Some(caption) = self.captions.remove(&id) else {
            return;
        };
        let channel = caption.turn.channel;
        let earliest = self
            .captions
            .values()
            .find(|caption| caption.turn.channel == channel)
            .map(|caption| caption.turn.id);
        let retired = self.retired.entry(channel).or_default();
        retired.beyond.insert(id);
        while let Some(first) = retired.beyond.first().copied()
            && earliest.is_none_or(|earliest| first < earliest)
        {
            retired.through = Some(first);
            retired.beyond.pop_first();
        }
    }

    fn arrange(&mut self, now: Time) -> Vec<GuideRequest> {
        let content = self.content;
        let mut showing = Vec::new();
        for (id, caption) in &mut self.captions {
            if caption.lines(content).is_some() {
                let appearance = caption.appearance.get_or_insert_with(|| {
                    self.last_appearance += 1;
                    self.last_appearance
                });
                showing.push((*appearance, *id));
            }
        }
        showing.sort_unstable();
        let extra = showing.len().saturating_sub(VISIBLE);
        for (_, id) in showing.drain(..extra) {
            self.retire(id);
        }

        let mut requests = Vec::new();
        let mut blocks = Vec::with_capacity(showing.len());
        for (appearance, id) in showing {
            let Some(caption) = self.captions.get_mut(&id) else {
                continue;
            };
            let Some(lines) = caption.lines(content) else {
                continue;
            };
            requests.extend(caption.ask(&lines));
            let before = self.picture.blocks.iter().find(|block| block.turn == id);
            blocks.push(caption.block(now, content, appearance, lines, before));
        }

        let before = &self.picture.blocks;
        let same_place =
            |old: &Block, new: &Block| old.turn == new.turn && old.appearance == new.appearance;
        self.picture.lower_slot = match (before.as_slice(), blocks.as_slice()) {
            ([_, lower], [only]) => same_place(lower, only),
            ([old], [only]) => self.picture.lower_slot && same_place(old, only),
            _ => false,
        };
        self.picture.blocks = blocks;
        requests
    }
}

struct Lines {
    primary: (Line, Arc<str>, Arc<str>),
    secondary: Option<(Line, Arc<str>, Arc<str>)>,
    primary_is_source: bool,
}

impl Caption {
    fn deadline(&self) -> Option<Time> {
        match (self.changed, self.settled) {
            (Some(changed), _) => Some(changed.after(LINGER_MS)),
            (None, Some(settled)) => Some(settled.after(LATE_TRANSLATION_MS)),
            (None, None) => None,
        }
    }

    fn lines(&self, content: Content) -> Option<Lines> {
        let turn = &self.turn;
        if turn.phase == TurnPhase::Open {
            return None;
        }
        let source = trimmed(&turn.source.text)
            .map(|text| (Line::Source, text, turn.source.language.clone()));
        let translation = turn.targets.first().and_then(|target| match &target.state {
            TargetState::Ready(text) => {
                trimmed(text).map(|text| (Line::Translation, text, target.language.clone()))
            }
            _ => None,
        });
        match turn.channel {
            Channel::Own => Some(Lines {
                primary: source?,
                secondary: translation.filter(|_| content.show_translation),
                primary_is_source: false,
            }),
            Channel::Peer if !content.translating => Some(Lines {
                primary: source?,
                secondary: None,
                primary_is_source: true,
            }),
            Channel::Peer => match translation {
                Some(primary) => Some(Lines {
                    primary,
                    secondary: source.filter(|_| content.show_peer_original),
                    primary_is_source: false,
                }),
                None if turn
                    .targets
                    .first()
                    .is_some_and(|target| target.state == TargetState::SourceOnly) =>
                {
                    Some(Lines {
                        primary: source?,
                        secondary: None,
                        primary_is_source: true,
                    })
                }
                None if turn.settled() && content.show_peer_original => {
                    let source = source?;
                    Some(Lines {
                        primary: (Line::Translation, "".into(), "".into()),
                        secondary: Some(source),
                        primary_is_source: false,
                    })
                }
                None => None,
            },
        }
    }

    fn ask(&mut self, lines: &Lines) -> Vec<GuideRequest> {
        let mut requests = Vec::new();
        for (line, text, language) in [Some(&lines.primary), lines.secondary.as_ref()]
            .into_iter()
            .flatten()
        {
            if text.is_empty() {
                continue;
            }
            let request = GuideRequest {
                turn: self.turn.id,
                channel: self.turn.channel,
                line: *line,
                text: text.clone(),
                language: language.clone(),
            };
            if self
                .guides
                .get(line)
                .is_none_or(|(asked, _)| *asked != request)
            {
                self.guides.insert(*line, (request.clone(), Guide::None));
                requests.push(request);
            }
        }
        requests
    }

    fn block(
        &mut self,
        now: Time,
        content: Content,
        appearance: u64,
        lines: Lines,
        before: Option<&Block>,
    ) -> Block {
        let guide = |line, text: &str| match self.guides.get(&line) {
            Some((asked, guide)) if *asked.text == *text => guide.clone(),
            _ => Guide::None,
        };
        let words = |(line, text, language): (Line, Arc<str>, Arc<str>)| Words {
            guide: guide(line, &text),
            text,
            language,
        };
        let primary = words(lines.primary);
        let secondary = lines.secondary.map(words);
        let awaited = self
            .turn
            .targets
            .first()
            .is_some_and(|target| target.state != TargetState::SourceOnly);
        let secondary_enabled = match self.turn.channel {
            Channel::Own if secondary.is_none() => {
                content.show_translation && (awaited || primary.guide == Guide::None)
            }
            _ => secondary.is_some(),
        };
        let mut block = Block {
            turn: self.turn.id,
            channel: self.turn.channel,
            appearance,
            live: self.turn.channel == Channel::Own && !self.turn.typed && !self.turn.settled(),
            primary,
            secondary: secondary.unwrap_or(Words {
                text: "".into(),
                language: "".into(),
                guide: Guide::None,
            }),
            secondary_enabled,
            primary_is_source: lines.primary_is_source,
            expires: now,
        };
        let changed = match (before, self.changed) {
            (Some(before), Some(changed)) if before.reads_like(&block) => changed,
            _ => now,
        };
        self.changed = Some(changed);
        block.expires = changed.after(LINGER_MS);
        block
    }
}

fn trimmed(text: &Arc<str>) -> Option<Arc<str>> {
    let inner = text.trim();
    match inner.len() {
        0 => None,
        length if length == text.len() => Some(text.clone()),
        _ => Some(inner.into()),
    }
}
