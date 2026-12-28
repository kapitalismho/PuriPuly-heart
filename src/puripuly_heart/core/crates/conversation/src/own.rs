use std::sync::Arc;

use puripuly_base::speech::{LanguageRun, SegmentId, SourceLanguage};
use puripuly_base::{
    Channel, ContextEntry, Failure, Origin, TargetState, Text, Time, TurnId, TurnPhase,
};

use crate::context::{ENTRIES, Wanted, entries};
use crate::line::{Goal, Line, Lost, Step, goals};
use crate::machine::{
    Common, Effect, GiveUp, Kind, Limits, Neighbours, Refusal, Request, Shared, Ticket, TypedLine,
    TypingReason,
};
use crate::speech::Gathering;
use crate::text::{AUTO, says_the_same};

const ANSWER_MS: u64 = 60_000;
const COMPOSING_MS: u64 = 3_000;
const SUBMITTED_MS: u64 = 10_000;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Own {
    pub limits: Limits,
    pub lines: Vec<Line>,
    pub composing: Option<Time>,
    pub speech: Gathering,
    pub speaking: bool,
    pub discarded: bool,
}

impl Own {
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            lines: Vec::new(),
            composing: None,
            speech: Gathering::default(),
            speaking: false,
            discarded: false,
        }
    }

    pub fn wakes(&self) -> impl Iterator<Item = Time> {
        let lines = self.lines.iter().flat_map(|line| {
            let answers = line.goals.iter().filter_map(|goal| match goal.step {
                Step::Asked { until, .. } => Some(until),
                _ => None,
            });
            answers.chain(line.deadline()).chain(line.typing)
        });
        lines.chain(self.composing).chain(self.speech.wakes())
    }

    pub fn typed(&mut self, now: Time, shared: &mut Shared, line: TypedLine) {
        let TypedLine { text, origin } = line;
        self.stop_composing(shared);
        let mut goals = goals(&text, &shared.settings.own.targets);
        let translating = shared.translating();
        if !goals.is_empty() && translating && self.waiting() >= self.limits.waiting {
            shared.tell(Effect::Refused(Refusal::Overloaded));
            return;
        }
        let id = shared.next_turn();
        let source = Text {
            text,
            language: shared.settings.own.source.clone(),
        };
        let mut context = Arc::default();
        let mut typing = None;
        if goals.is_empty() {
            shared.tell(Effect::Refused(Refusal::NothingToTranslate(id)));
        } else {
            shared.tell(Effect::Admitted(id));
            shared.tell(Effect::Typing(TypingReason::Submitted(id), true));
            typing = Some(now.after(SUBMITTED_MS));
            if translating {
                context = shared.recent_for_own(now, &source.language);
                shared.context.remember(now, id, "manual", &source);
            } else {
                source_only(&mut goals);
            }
        }
        self.lines.push(Line {
            id,
            origin,
            hidden: false,
            asked_with: shared.settings.clone(),
            outdated: false,
            eager: true,
            spoken_in: source.language.clone(),
            source,
            heard: Arc::default(),
            context,
            started: now,
            closed: Some(now),
            admitted: false,
            ended: None,
            goals,
            shown: None,
            typing,
        });
    }

    pub fn open_line(&mut self) -> Option<&mut Line> {
        self.lines.iter_mut().find(|line| line.closed.is_none())
    }

    pub fn open(
        &mut self,
        now: Time,
        shared: &mut Shared,
        source: &SourceLanguage,
        hidden: bool,
    ) -> TurnId {
        let id = shared.next_turn();
        self.lines.push(Line {
            id,
            origin: Origin::Spoken,
            hidden,
            asked_with: shared.settings.clone(),
            outdated: false,
            eager: false,
            source: Text {
                text: "".into(),
                language: shared.settings.own.source.clone(),
            },
            spoken_in: match source {
                SourceLanguage::Fixed(_) => shared.settings.own.source.clone(),
                SourceLanguage::Detected { .. } => AUTO.into(),
            },
            heard: Arc::default(),
            context: Arc::default(),
            started: now,
            closed: None,
            admitted: false,
            ended: None,
            goals: Vec::new(),
            shown: None,
            typing: None,
        });
        id
    }

    pub fn revise(
        &mut self,
        shared: &mut Shared,
        text: String,
        heard: Arc<[LanguageRun]>,
        only_the_end: bool,
    ) {
        let Some(line) = self.lines.iter_mut().find(|line| line.closed.is_none()) else {
            return;
        };
        let goals = goals(&text, &shared.settings.own.targets);
        let kept = !line.outdated(shared)
            && line.goals.len() == goals.len()
            && says_the_same(&line.source.text, &text, only_the_end);
        if !kept {
            stop(line, shared);
            line.goals = goals;
            line.eager = false;
        }
        line.outdated = false;
        line.asked_with = shared.settings.clone();
        if *line.source.text != *text {
            for goal in &mut line.goals {
                goal.exact &= only_the_end;
                goal.unchanged = false;
                if matches!(goal.step, Step::Refused(_)) {
                    goal.step = Step::Missed;
                }
            }
            line.source.text = text.into();
        }
        line.heard = heard;
    }

    pub fn withdraw_open(&mut self, shared: &mut Shared) {
        if let Some(index) = self.lines.iter().position(|line| line.closed.is_none()) {
            let line = self.lines.remove(index);
            stop(&line, shared);
        }
    }

    pub fn close(&mut self, now: Time, shared: &mut Shared) {
        let translating = shared.translating();
        let Some(line) = self.lines.iter_mut().find(|line| line.closed.is_none()) else {
            return;
        };
        line.closed = Some(now);
        for goal in &mut line.goals {
            if goal.step == Step::Missed {
                goal.step = Step::Unasked;
            }
        }
        if !translating || line.goals.is_empty() {
            source_only(&mut line.goals);
            return;
        }
        line.context = shared.recent_for_own(now, &line.spoken_in);
        let source = Text {
            text: line.source.text.clone(),
            language: line.spoken_in.clone(),
        };
        shared.context.remember(now, line.id, "self", &source);
        for goal in &line.goals {
            if goal.exact
                && let Step::Done(TargetState::Ready(text)) = &goal.step
            {
                shared
                    .context
                    .translated(line.id, 0, translation(goal, text));
            }
        }
    }

    pub fn answered(
        &mut self,
        shared: &mut Shared,
        ticket: Ticket,
        result: &mut Option<Result<Arc<str>, Failure>>,
    ) {
        let insists = shared.service.is_some_and(|service| service.insists);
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
                let Some(result) = result.take() else {
                    return;
                };
                goal.missed = early && result.is_err();
                goal.step = match result {
                    Ok(text) => {
                        if line.closed.is_some() && goal.exact {
                            shared
                                .context
                                .translated(line.id, 0, translation(goal, &text));
                        }
                        Step::Done(TargetState::Ready(text))
                    }
                    Err(failure) if early && insists && goal.unchanged => {
                        Step::Refused(Lost(Arc::new(failure)))
                    }
                    Err(_) if early && line.closed.is_none() => Step::Missed,
                    Err(_) if early => Step::Unasked,
                    Err(failure) => {
                        shared.tell(Effect::Failed {
                            channel: Channel::Own,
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

    pub fn service_replaced(&mut self, shared: &mut Shared) {
        let available = shared.service.is_some();
        for line in &mut self.lines {
            stop(line, shared);
            line.outdated = line.closed.is_none();
            let typed = line.typed();
            for goal in &mut line.goals {
                goal.missed |= matches!(goal.step, Step::Asked { early: true, .. });
                goal.step = match goal.step {
                    Step::Asked { early: false, .. } if typed => Step::Done(TargetState::Cancelled),
                    Step::Asked { early: false, .. } => Step::Done(TargetState::Failed),
                    Step::Asked { .. } | Step::Refused(_) if line.closed.is_none() => Step::Missed,
                    Step::Asked { .. } | Step::Refused(_) => Step::Unasked,
                    _ => continue,
                };
            }
            if !available && line.closed.is_some() {
                source_only(&mut line.goals);
            }
        }
    }

    pub fn cancel(&mut self, shared: &mut Shared, typed_too: bool) {
        self.lines.retain_mut(|line| {
            if line.typed() && !typed_too {
                return true;
            }
            stop(line, shared);
            line.cancel();
            !line.hidden
        });
    }

    pub fn stop_composing(&mut self, shared: &mut Shared) {
        if self.composing.take().is_some() {
            shared.tell(Effect::Typing(TypingReason::Composing, false));
        }
    }

    pub fn composing(&mut self, now: Time, shared: &mut Shared, active: bool) {
        if !active {
            self.stop_composing(shared);
        } else if self.composing.replace(now.after(COMPOSING_MS)).is_none() {
            shared.tell(Effect::Typing(TypingReason::Composing, true));
        }
    }

    pub fn end_overdue(&mut self, now: Time, shared: &mut Shared) {
        if self.composing.is_some_and(|until| until <= now) {
            self.stop_composing(shared);
        }
        for line in &mut self.lines {
            if line.typing.take_if(|until| *until <= now).is_some() {
                shared.tell(Effect::Typing(TypingReason::Submitted(line.id), false));
            }
            for goal in &mut line.goals {
                let Step::Asked {
                    ticket,
                    until,
                    early,
                } = goal.step
                else {
                    continue;
                };
                if until > now {
                    continue;
                }
                shared.tell(Effect::StopTranslation(ticket));
                shared.tell(Effect::GaveUp {
                    channel: Channel::Own,
                    turn: line.id,
                    reason: GiveUp::NoAnswer,
                });
                goal.missed = early;
                goal.step = match (early, line.closed) {
                    (false, _) => Step::Done(TargetState::Failed),
                    (true, Some(_)) => Step::Unasked,
                    (true, None) => Step::Missed,
                };
            }
        }
        self.tick_speech(now, shared);
    }

    pub fn advance(&mut self, now: Time, shared: &mut Shared) {
        for line in &mut self.lines {
            if line.deadline().is_some_and(|until| until <= now) {
                line.source_only(TurnPhase::Expired);
                shared.tell(Effect::GaveUp {
                    channel: Channel::Own,
                    turn: line.id,
                    reason: GiveUp::WaitedTooLong,
                });
            }
        }
        self.discarded = false;
        self.ask(now, shared);
        self.make_room(shared);
        self.publish(shared);
        if self.speaking
            && !self.speech.awaits_words()
            && self.lines.iter().all(|line| line.typed())
        {
            self.speaking = false;
            shared.tell(Effect::Typing(TypingReason::Speaking, false));
        }
    }

    fn ask(&mut self, now: Time, shared: &mut Shared) {
        let mut running = self
            .lines
            .iter()
            .filter(|line| line.admitted && !line.over())
            .count();
        for line in self.lines.iter_mut().filter(|line| line.closed.is_some()) {
            if !line.admitted && !line.over() && running < self.limits.running {
                line.admitted = true;
                running += 1;
            }
            if line.admitted && !line.over() {
                refuse(line, shared);
                running -= usize::from(line.over());
                request(line, line.goals.len(), now, shared);
            }
        }
        self.ask_early(now, shared);
    }

    pub fn ask_early(&mut self, now: Time, shared: &mut Shared) {
        let closing = |line: &Line| line.closed.is_some() && !line.admitted && line.asking();
        if self.discarded || self.lines.iter().any(closing) {
            return;
        }
        let Some(draft) = self.lines.iter_mut().find(|line| line.closed.is_none()) else {
            return;
        };
        let wanted = if draft.eager { draft.goals.len() } else { 1 };
        let current = !draft.outdated(shared);
        let translating = draft.asked_with.translating && (shared.translating() || !current);
        if draft.outdated && shared.translating() {
            for goal in draft.goals.iter_mut().take(wanted) {
                if goal.step == Step::Unasked {
                    goal.missed = true;
                    goal.step = Step::Missed;
                }
            }
        } else if draft.outdated || !translating {
            source_only(draft.goals.iter_mut().take(wanted));
        }
        let mut goals = draft.goals.iter().take(wanted);
        if current && goals.any(|goal| goal.step == Step::Unasked) {
            draft.context = shared.recent_for_own(now, &draft.spoken_in);
            request(draft, wanted, now, shared);
        }
    }

    fn make_room(&mut self, shared: &mut Shared) {
        while self.waiting() > self.limits.waiting {
            let Some(line) = self
                .lines
                .iter_mut()
                .find(|line| !line.typed() && line.waiting())
            else {
                return;
            };
            line.source_only(TurnPhase::Failed);
            shared.tell(Effect::GaveUp {
                channel: Channel::Own,
                turn: line.id,
                reason: GiveUp::Overloaded,
            });
        }
    }

    fn publish(&mut self, shared: &mut Shared) {
        let mut blocked = false;
        self.lines.retain_mut(|line| {
            let held = line.typed() && blocked;
            if !line.hidden
                && let Some(turn) = line.show(held)
            {
                let settled = turn.settled();
                shared.tell(Effect::Turn(turn));
                if settled && line.typing.take().is_some() {
                    shared.tell(Effect::Typing(TypingReason::Submitted(line.id), false));
                }
            }
            let over = line.over();
            blocked |= line.typed() && !over;
            held || !over
        });
    }

    fn waiting(&self) -> usize {
        self.lines.iter().filter(|line| line.waiting()).count()
    }

    pub fn running(&self) -> usize {
        self.lines
            .iter()
            .flat_map(|line| &line.goals)
            .filter(|goal| matches!(goal.step, Step::Asked { .. }))
            .count()
    }

    pub fn wants_early(&self, shared: &Shared, running: usize) -> bool {
        !shared.settings.own.detected && !self.speech.is_open() && shared.has_room(running)
    }

    pub fn holding(&self) -> Vec<SegmentId> {
        self.speech.holding()
    }
}

fn translation(goal: &Goal, text: &Arc<str>) -> Text {
    Text {
        text: text.clone(),
        language: goal.language.clone(),
    }
}

fn source_only<'a>(goals: impl IntoIterator<Item = &'a mut Goal>) {
    for goal in goals {
        if goal.step == Step::Unasked {
            goal.step = Step::Done(TargetState::SourceOnly);
        }
    }
}

fn refuse(line: &mut Line, shared: &mut Shared) {
    for goal in &mut line.goals {
        if let Step::Refused(Lost(failure)) = &goal.step {
            shared.tell(Effect::Failed {
                channel: Channel::Own,
                turn: line.id,
                failure: Failure::clone(failure),
            });
            goal.step = Step::Done(TargetState::Failed);
        }
    }
}

fn stop(line: &Line, shared: &mut Shared) {
    for goal in &line.goals {
        if let Step::Asked { ticket, .. } = goal.step {
            shared.tell(Effect::StopTranslation(ticket));
        }
    }
}

fn request(line: &mut Line, wanted: usize, now: Time, shared: &mut Shared) {
    let early = line.closed.is_none();
    for goal in line
        .goals
        .iter_mut()
        .take(wanted)
        .filter(|goal| goal.step == Step::Unasked)
    {
        let ticket = shared.next_ticket();
        goal.exact = true;
        goal.unchanged = !line.hidden;
        goal.step = Step::Asked {
            ticket,
            until: now.after(ANSWER_MS),
            early,
        };
        shared.tell(Effect::Translate(Request {
            ticket,
            turn: line.id,
            channel: Channel::Own,
            kind: Kind::Final,
            early,
            source: Text {
                text: line.source.text.clone(),
                language: line.spoken_in.clone(),
            },
            target: goal.language.clone(),
            context: line.context.clone(),
            speaker: None,
            prompt: shared.settings.prompt.clone(),
            neighbours: Neighbours::default(),
        }));
    }
}

impl Common {
    fn recent_for_own(&self, now: Time, language: &str) -> Arc<[ContextEntry]> {
        entries(&self.context.recent(
            now,
            &Wanted {
                channel: Channel::Own,
                own: (language != AUTO).then_some(language),
                peer: (!self.settings.peer.detected).then_some(&*self.settings.peer.source),
                without: None,
                most: ENTRIES,
            },
        ))
    }
}
