use std::sync::Arc;

use puripuly_base::{ContextEntry, Failure, TargetState, Text, Time, Turn, TurnId, TurnPhase};

use crate::context::Context;
use crate::line::{Goal, Line, Step, goals};

const ANSWER_MS: u64 = 60_000;
const COMPOSING_MS: u64 = 3_000;
const SUBMITTED_MS: u64 = 10_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ticket(u64);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TypedLine(Arc<str>);

impl TypedLine {
    pub fn new(text: &str) -> Option<Self> {
        let text = trimmed(text);
        (!text.is_empty()).then(|| Self(text.into()))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Languages {
    pub source: Arc<str>,
    pub targets: Vec<Arc<str>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Limits {
    pub running: usize,
    pub waiting: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            running: 2,
            waiting: 8,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Typed(TypedLine),
    Composing(bool),
    DraftRevised(String),
    DraftWithdrawn,
    DraftClosed,
    Answered {
        ticket: Ticket,
        result: Result<Arc<str>, Failure>,
    },
    LanguagesChanged(Languages),
    TranslationSwitched(bool),
    ServiceReplaced {
        available: bool,
    },
    Cleared,
    Tick,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Request {
    pub ticket: Ticket,
    pub turn: TurnId,
    pub source: Text,
    pub target: Arc<str>,
    pub context: Arc<[ContextEntry]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TypingReason {
    Composing,
    Submitted(TurnId),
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
    Typing(TypingReason, bool),
    Failed { turn: TurnId, failure: Failure },
    GaveUp { turn: TurnId, reason: GiveUp },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Conversation {
    limits: Limits,
    languages: Languages,
    enabled: bool,
    available: bool,
    context: Context,
    lines: Vec<Line>,
    composing: Option<Time>,
    turns: u64,
    tickets: u64,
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

impl Conversation {
    pub fn new(languages: Languages, limits: Limits) -> Self {
        Self {
            limits,
            languages,
            enabled: false,
            available: false,
            context: Context::default(),
            lines: Vec::new(),
            composing: None,
            turns: 0,
            tickets: 0,
        }
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        self.end_overdue(now, &mut effects);
        match event {
            Event::Typed(line) => self.typed(now, line.0, &mut effects),
            Event::Composing(true) => {
                if self.composing.replace(now.after(COMPOSING_MS)).is_none() {
                    effects.push(Effect::Typing(TypingReason::Composing, true));
                }
            }
            Event::Composing(false) => self.stop_composing(&mut effects),
            Event::DraftRevised(text) => self.draft_revised(now, trimmed(&text), &mut effects),
            Event::DraftWithdrawn => self.draft_withdrawn(&mut effects),
            Event::DraftClosed => self.draft_closed(now, &mut effects),
            Event::Answered { ticket, result } => self.answered(ticket, result, &mut effects),
            Event::LanguagesChanged(languages) => {
                if self.languages != languages {
                    self.languages = languages;
                    self.cancel_all(&mut effects);
                }
            }
            Event::TranslationSwitched(enabled) => {
                self.enabled = enabled;
                self.context.clear();
            }
            Event::ServiceReplaced { available } => self.service_replaced(available, &mut effects),
            Event::Cleared => {
                self.context.clear();
                self.stop_composing(&mut effects);
                self.cancel_all(&mut effects);
            }
            Event::Tick => {}
        }
        self.advance(now, &mut effects);
        effects
    }

    pub fn next_wake(&self) -> Option<Time> {
        let lines = self.lines.iter().flat_map(|line| {
            let answers = line.goals.iter().filter_map(|goal| match goal.step {
                Step::Asked { until, .. } => Some(until),
                _ => None,
            });
            answers.chain(line.deadline()).chain(line.typing)
        });
        lines.chain(self.composing).min()
    }

    fn translating(&self) -> bool {
        self.enabled && self.available
    }

    fn typed(&mut self, now: Time, text: Arc<str>, effects: &mut Vec<Effect>) {
        self.stop_composing(effects);
        let mut goals = goals(&text, &self.languages);
        let translating = self.translating();
        if !goals.is_empty() && translating && self.waiting() >= self.limits.waiting {
            effects.push(Effect::Refused(Refusal::Overloaded));
            return;
        }
        let id = self.next_turn();
        let source = Text {
            text,
            language: self.languages.source.clone(),
        };
        let mut context = Arc::default();
        let mut typing = None;
        if goals.is_empty() {
            effects.push(Effect::Refused(Refusal::NothingToTranslate(id)));
        } else {
            effects.push(Effect::Admitted(id));
            effects.push(Effect::Typing(TypingReason::Submitted(id), true));
            typing = Some(now.after(SUBMITTED_MS));
            if translating {
                context = self.context.recent(now, &source.language);
                self.context.remember(now, id, true, &source);
            } else {
                source_only(&mut goals);
            }
        }
        self.lines.push(Line {
            id,
            typed: true,
            source,
            context,
            started: now,
            closed: Some(now),
            ended: None,
            goals,
            shown: None,
            typing,
        });
    }

    fn draft_revised(&mut self, now: Time, text: &str, effects: &mut Vec<Effect>) {
        let goals = goals(text, &self.languages);
        if let Some(line) = self.lines.iter_mut().find(|line| line.closed.is_none()) {
            if *line.source.text != *text {
                stop(line, effects);
                line.source.text = text.into();
                line.goals = goals;
            }
        } else if !text.is_empty() {
            let id = self.next_turn();
            self.lines.push(Line {
                id,
                typed: false,
                source: Text {
                    text: text.into(),
                    language: self.languages.source.clone(),
                },
                context: Arc::default(),
                started: now,
                closed: None,
                ended: None,
                goals,
                shown: None,
                typing: None,
            });
        }
    }

    fn draft_withdrawn(&mut self, effects: &mut Vec<Effect>) {
        if let Some(index) = self.lines.iter().position(|line| line.closed.is_none()) {
            let line = self.lines.remove(index);
            stop(&line, effects);
            if line.shown.is_some() {
                effects.push(Effect::Withdrawn(line.id));
            }
        }
    }

    fn draft_closed(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let translating = self.translating();
        let Some(line) = self.lines.iter_mut().find(|line| line.closed.is_none()) else {
            return;
        };
        if line.source.text.is_empty() {
            return self.draft_withdrawn(effects);
        }
        line.closed = Some(now);
        for goal in &mut line.goals {
            if goal.step == Step::Missed {
                goal.step = Step::Unasked;
            }
        }
        if translating && !line.goals.is_empty() {
            line.context = self.context.recent(now, &line.source.language);
            self.context.remember(now, line.id, false, &line.source);
            for goal in &line.goals {
                if let Step::Done(TargetState::Ready(text)) = &goal.step {
                    self.context.translated(
                        line.id,
                        Text {
                            text: text.clone(),
                            language: goal.language.clone(),
                        },
                    );
                }
            }
        } else {
            source_only(&mut line.goals);
        }
    }

    fn answered(
        &mut self,
        ticket: Ticket,
        result: Result<Arc<str>, Failure>,
        effects: &mut Vec<Effect>,
    ) {
        for line in &mut self.lines {
            for goal in &mut line.goals {
                let Step::Asked {
                    ticket: asked,
                    early,
                    ..
                } = goal.step
                else {
                    continue;
                };
                if asked != ticket {
                    continue;
                }
                goal.step = match result {
                    Ok(text) => {
                        if line.closed.is_some() {
                            self.context.translated(
                                line.id,
                                Text {
                                    text: text.clone(),
                                    language: goal.language.clone(),
                                },
                            );
                        }
                        Step::Done(TargetState::Ready(text))
                    }
                    Err(_) if early => try_again(line.closed),
                    Err(failure) => {
                        effects.push(Effect::Failed {
                            turn: line.id,
                            failure,
                        });
                        Step::Done(TargetState::Failed)
                    }
                };
                return;
            }
        }
    }

    fn service_replaced(&mut self, available: bool, effects: &mut Vec<Effect>) {
        self.available = available;
        for line in &mut self.lines {
            stop(line, effects);
            for goal in &mut line.goals {
                goal.step = match goal.step {
                    Step::Asked { early: false, .. } => Step::Done(TargetState::Cancelled),
                    Step::Asked { .. } | Step::Missed => Step::Unasked,
                    _ => continue,
                };
            }
            if !available && line.closed.is_some() {
                source_only(&mut line.goals);
            }
        }
    }

    fn cancel_all(&mut self, effects: &mut Vec<Effect>) {
        for line in &mut self.lines {
            stop(line, effects);
            line.cancel();
        }
    }

    fn stop_composing(&mut self, effects: &mut Vec<Effect>) {
        if self.composing.take().is_some() {
            effects.push(Effect::Typing(TypingReason::Composing, false));
        }
    }

    fn end_overdue(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if self.composing.is_some_and(|until| until <= now) {
            self.stop_composing(effects);
        }
        for line in &mut self.lines {
            if line.typing.take_if(|until| *until <= now).is_some() {
                effects.push(Effect::Typing(TypingReason::Submitted(line.id), false));
            }
            for goal in &mut line.goals {
                if let Step::Asked {
                    ticket,
                    until,
                    early,
                } = goal.step
                    && until <= now
                {
                    effects.push(Effect::StopTranslation(ticket));
                    effects.push(Effect::GaveUp {
                        turn: line.id,
                        reason: GiveUp::NoAnswer,
                    });
                    goal.step = if early {
                        try_again(line.closed)
                    } else {
                        Step::Done(TargetState::Failed)
                    };
                }
            }
        }
    }

    fn advance(&mut self, now: Time, effects: &mut Vec<Effect>) {
        for line in &mut self.lines {
            if line.deadline().is_some_and(|until| until <= now) {
                line.source_only(TurnPhase::Expired);
                effects.push(Effect::GaveUp {
                    turn: line.id,
                    reason: GiveUp::WaitedTooLong,
                });
            }
        }
        self.ask(now, effects);
        self.make_room(effects);
        self.publish(effects);
    }

    fn ask(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let mut running = self
            .lines
            .iter()
            .filter(|line| line.closed.is_some() && line.asking())
            .count();
        for line in self.lines.iter_mut().filter(|line| line.closed.is_some()) {
            if line.waiting() {
                if running >= self.limits.running {
                    continue;
                }
                running += 1;
            }
            let wanted = line.goals.len();
            request(line, wanted, now, &mut self.tickets, effects);
        }
        if self.translating()
            && running <= self.limits.running
            && let Some(draft) = self.lines.iter_mut().find(|line| line.closed.is_none())
            && draft
                .goals
                .first()
                .is_some_and(|goal| goal.step == Step::Unasked)
        {
            draft.context = self.context.recent(now, &draft.source.language);
            request(draft, 1, now, &mut self.tickets, effects);
        }
    }

    fn make_room(&mut self, effects: &mut Vec<Effect>) {
        while self.waiting() > self.limits.waiting {
            let Some(line) = self
                .lines
                .iter_mut()
                .find(|line| !line.typed && line.waiting())
            else {
                return;
            };
            line.source_only(TurnPhase::Failed);
            effects.push(Effect::GaveUp {
                turn: line.id,
                reason: GiveUp::Overloaded,
            });
        }
    }

    fn publish(&mut self, effects: &mut Vec<Effect>) {
        let mut blocked = false;
        self.lines.retain_mut(|line| {
            let held = line.typed && blocked;
            if !line.source.text.is_empty()
                && let Some(turn) = line.show(held)
            {
                let settled = turn.settled();
                effects.push(Effect::Turn(turn));
                if settled && line.typing.take().is_some() {
                    effects.push(Effect::Typing(TypingReason::Submitted(line.id), false));
                }
            }
            let over = line.over();
            blocked |= line.typed && !over;
            held || !over
        });
    }

    fn waiting(&self) -> usize {
        self.lines.iter().filter(|line| line.waiting()).count()
    }

    fn next_turn(&mut self) -> TurnId {
        self.turns += 1;
        TurnId(self.turns)
    }
}

fn trimmed(text: &str) -> &str {
    text.trim_matches(|character: char| {
        character.is_whitespace() || ('\x1c'..='\x1f').contains(&character)
    })
}

fn try_again(closed: Option<Time>) -> Step {
    if closed.is_some() {
        Step::Unasked
    } else {
        Step::Missed
    }
}

fn source_only(goals: &mut [Goal]) {
    for goal in goals {
        if goal.step == Step::Unasked {
            goal.step = Step::Done(TargetState::SourceOnly);
        }
    }
}

fn stop(line: &Line, effects: &mut Vec<Effect>) {
    effects.extend(line.goals.iter().filter_map(|goal| match goal.step {
        Step::Asked { ticket, .. } => Some(Effect::StopTranslation(ticket)),
        _ => None,
    }));
}

fn request(
    line: &mut Line,
    wanted: usize,
    now: Time,
    tickets: &mut u64,
    effects: &mut Vec<Effect>,
) {
    let early = line.closed.is_none();
    for goal in line
        .goals
        .iter_mut()
        .take(wanted)
        .filter(|goal| goal.step == Step::Unasked)
    {
        *tickets += 1;
        let ticket = Ticket(*tickets);
        goal.step = Step::Asked {
            ticket,
            until: now.after(ANSWER_MS),
            early,
        };
        effects.push(Effect::Translate(Request {
            ticket,
            turn: line.id,
            source: line.source.clone(),
            target: goal.language.clone(),
            context: line.context.clone(),
        }));
    }
}
