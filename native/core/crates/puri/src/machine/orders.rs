use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, LazyLock};

use puripuly_base::Time;
use puripuly_messages::{Map, OperationStatus};
use puripuly_relay::{Problem, Prompt};
use puripuly_secrets::Secret;
use serde_json::{Value, json};

use super::{Answer, Asked, Effect, EntryState, Event, Job, Machine, Order, Reply, ReportState};
use crate::app::{Checked, Done};
use crate::context::Seen;
use crate::project::at;
use crate::tests::stand_in::{WORLD, known};

const AT: &str = "2026-08-01T00:00:00Z";
const REVISION: u64 = 41;
const MOST_REQUESTS: u32 = 15;
const PROVIDER: &str = "deepgram";

static LOOKED: LazyLock<Seen> = LazyLock::new(|| {
    let current = json!({
        "settings": { "intent": { "overlay": WORLD["settings.current"]["settings"]["intent"]["overlay"] } },
    });
    let answers = [("settings.current", map(current))];
    Seen {
        at: AT.into(),
        answers: BTreeMap::from(answers),
        ..Seen::default()
    }
});

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wish {
    Change,
    Switch,
    Key,
    KeyThenChange,
    Report,
}

#[derive(Clone, Debug)]
pub enum Kind {
    Ready,
    Look,
    Choices,
    Classify,
    Respond { tools: bool, told: bool },
    Submit { order: Order, taken: bool },
    Key,
    Report,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Works,
    Calls,
    Speaks,
    Taken,
    Fails,
    Overtaken,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    Send,
    Cancel,
    Reset,
    Confirm(usize),
    Dismiss(usize),
    EnterKey,
    DismissKey,
    KeyInSettings(bool),
    SendReport,
    Tick,
    Close,
    World(usize, End),
}

#[derive(Clone, Debug, Default)]
pub struct Left {
    pub sends: u8,
    pub stops: u8,
    pub confirms: u8,
    pub presses: u8,
    pub failures: u8,
    pub waits: u8,
    pub closes: u8,
}

pub const PLENTY: Left = Left {
    sends: u8::MAX,
    stops: u8::MAX,
    confirms: u8::MAX,
    presses: u8::MAX,
    failures: u8::MAX,
    waits: u8::MAX,
    closes: 0,
};

#[derive(Clone, Debug)]
struct Pressed {
    reply: Reply,
    job: Job,
    left_alone: bool,
}

#[derive(Clone)]
pub struct Room {
    pub machine: Machine,
    wish: Wish,
    now: Time,
    left: Left,
    pub replies: Reply,
    pub answered: BTreeMap<Reply, Done>,
    pub jobs: Vec<(Job, Kind)>,
    stopped: Vec<(Job, Kind)>,
    taken: BTreeMap<Job, String>,
    revision: u64,
    pub shown: Vec<String>,
    pressed: BTreeMap<String, Pressed>,
    pub saved: u8,
    epoch: Vec<String>,
    forgotten: Vec<String>,
    asked: u32,
    tried: bool,
    owed: bool,
    pub verified: usize,
}

fn map(given: Value) -> Map {
    given.as_object().unwrap().clone()
}

fn receipt(job: Job, request: &str, status: &str, revision: u64) -> Map {
    let mut receipt = map(json!({
        "request_id": request,
        "operation_id": format!("operation-{job}"),
        "status": status,
        "terminal": status == "applied",
    }));
    if status == "applied" {
        receipt.insert("revision".into(), revision.into());
        receipt.insert("saved".into(), true.into());
    }
    receipt
}

fn checked(works: bool) -> Checked {
    match works {
        true => Checked::Verified,
        false => Checked::Failed {
            message: None,
            failure: None,
        },
    }
}

impl Room {
    pub fn new(wish: Wish, left: Left) -> Self {
        let ids = Arc::new(|last: u64| format!("{last:032x}"));
        Self {
            machine: Machine::new(Arc::new(known), ids, true),
            wish,
            now: Time(1_000),
            left,
            replies: 0,
            answered: BTreeMap::new(),
            jobs: Vec::new(),
            stopped: Vec::new(),
            taken: BTreeMap::new(),
            revision: REVISION,
            shown: Vec::new(),
            pressed: BTreeMap::new(),
            saved: 0,
            epoch: Vec::new(),
            forgotten: Vec::new(),
            asked: 0,
            tried: false,
            owed: false,
            verified: 0,
        }
    }

    fn again(&self) -> Self {
        let mut again = self.clone();
        if let Some(prompt) = &mut again.machine.asking.prompt {
            let own = Prompt::new(prompt.id().to_owned());
            for _ in 0..self.asked {
                own.count();
            }
            *prompt = Arc::new(own);
        }
        again
    }

    fn wish(&self) -> Wish {
        match (self.wish, self.asked) {
            (Wish::KeyThenChange, 2) => Wish::Key,
            (Wish::KeyThenChange, _) => Wish::Change,
            (wish, _) => wish,
        }
    }

    fn moves(&self) -> Vec<Move> {
        let mut moves = Vec::new();
        if self.left.sends > 0 {
            moves.push(Move::Send);
        }
        if self.left.stops > 0 {
            moves.extend([Move::Cancel, Move::Reset]);
        }
        let cards = self.shown.len().saturating_sub(2)..self.shown.len();
        if self.left.confirms > 0 {
            moves.extend(cards.clone().map(Move::Confirm));
        }
        if self.left.presses > 0 {
            moves.extend(cards.map(Move::Dismiss));
            for entry in self.machine.entries.iter().filter(|entry| entry.shown()) {
                moves.push(Move::DismissKey);
                if entry.state == EntryState::Ready {
                    moves.push(Move::EnterKey);
                }
            }
            if matches!(self.wish, Wish::Key | Wish::KeyThenChange) {
                moves.extend([true, false].map(Move::KeyInSettings));
            }
            if !self.machine.offers.is_empty() {
                moves.push(Move::SendReport);
            }
        }
        if self.left.waits > 0 && self.machine.next_wake().is_some() {
            moves.push(Move::Tick);
        }
        if self.left.closes > 0 && self.left.sends == 0 {
            moves.push(Move::Close);
        }
        for (at, (_, kind)) in self.jobs.iter().enumerate() {
            let ends = match kind {
                Kind::Look | Kind::Choices => vec![End::Works],
                Kind::Respond { tools, told } => {
                    let mut ends = vec![End::Speaks, End::Fails];
                    if *tools {
                        ends.push(End::Calls);
                    }
                    if !told && !matches!(self.wish, Wish::Change | Wish::KeyThenChange) {
                        ends.push(End::Taken);
                    }
                    ends
                }
                Kind::Submit { taken: false, .. } => vec![End::Taken, End::Fails],
                Kind::Key => vec![End::Works, End::Fails, End::Overtaken],
                Kind::Ready | Kind::Classify | Kind::Submit { .. } | Kind::Report => {
                    vec![End::Works, End::Fails]
                }
            };
            let possible = |end: &End| *end != End::Fails || self.left.failures > 0;
            moves.extend(
                ends.into_iter()
                    .filter(possible)
                    .map(|end| Move::World(at, end)),
            );
        }
        moves
    }

    fn reply(&mut self) -> Reply {
        self.replies += 1;
        self.replies
    }

    fn call(&self) -> Value {
        let (name, arguments) = match self.wish() {
            Wish::Change => (
                "manage_proposal",
                json!({ "action": "settings", "changes": { "overlay.target": "desktop" } }),
            ),
            Wish::Switch => ("set_app", json!({ "target": "overlay", "enabled": true })),
            Wish::Key | Wish::KeyThenChange => (
                "open_app",
                json!({ "view": "provider_setup", "provider": PROVIDER }),
            ),
            Wish::Report => (
                "manage_proposal",
                json!({ "action": "report", "summary": "It does not hear me." }),
            ),
        };
        json!({
            "type": "function_call",
            "status": "completed",
            "call_id": format!("call_{}_{}", self.replies, self.asked),
            "name": name,
            "arguments": arguments.to_string(),
        })
    }

    fn ends(&mut self, job: Job, kind: &Kind, end: End) -> Event {
        let failure = || Problem::AuthenticationFailed.into();
        if end == End::Fails {
            self.left.failures = self.left.failures.saturating_sub(1);
        }
        match (kind, end) {
            (Kind::Ready, End::Fails) => Event::Ready(job, Err(failure())),
            (Kind::Ready, _) => Event::Ready(job, Ok(())),
            (Kind::Choices, _) => {
                let mut seen = LOOKED.clone();
                let choices = map(WORLD["settings.choices"].clone());
                seen.answers.insert("settings.choices", choices);
                Event::Found(job, Box::new(seen))
            }
            (Kind::Look, _) => {
                let mut seen = LOOKED.clone();
                let current = seen.answers.get_mut("settings.current").unwrap();
                current.insert("revision".into(), self.revision.into());
                Event::Found(job, Box::new(seen))
            }
            (Kind::Classify, End::Fails) => {
                Event::Classified(job, Err(Problem::Unreachable.into()))
            }
            (Kind::Classify, _) => {
                let answer = json!({ "answers": [
                    { "name": "route", "type": "choice", "choice": "work" },
                    { "name": "effort", "type": "choice", "choice": "low" },
                ] });
                Event::Classified(job, Ok(map(answer)))
            }
            (Kind::Respond { .. }, End::Fails) => Event::Answered(job, Err(failure())),
            (Kind::Respond { .. }, End::Taken) => Event::Told(job, "I look. ".into()),
            (Kind::Respond { .. }, End::Calls) => {
                let answer = json!({ "status": "completed", "output": [self.call()] });
                Event::Answered(job, Ok(map(answer)))
            }
            (Kind::Respond { .. }, _) => {
                let answer = json!({ "status": "completed", "output": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "So it is." }],
                }] });
                Event::Answered(job, Ok(map(answer)))
            }
            (Kind::Submit { order, .. }, End::Taken) => {
                self.taken.insert(job, order.request_id.clone());
                let receipt = receipt(job, &order.request_id, "accepted", self.revision);
                Event::Submitted(job, receipt)
            }
            (Kind::Submit { .. }, End::Fails) => Event::Finished(job, None, None),
            (Kind::Submit { order, .. }, _) => {
                let settings = order.then_settings;
                self.revision += u64::from(settings);
                self.saved += u8::from(settings);
                let receipt = receipt(job, &self.taken[&job], "applied", self.revision);
                let mut current = LOOKED.answers["settings.current"].clone();
                current.insert("revision".into(), self.revision.into());
                Event::Finished(job, Some(receipt), settings.then_some(current))
            }
            (Kind::Key, End::Overtaken) => Event::KeyEntered(job, Checked::Replaced),
            (Kind::Key, end) => Event::KeyEntered(job, checked(end == End::Works)),
            (Kind::Report, End::Fails) => {
                let failure = puripuly_base::Failure::new(
                    "test",
                    "test",
                    "test",
                    puripuly_base::FailureCategory::Unavailable,
                );
                Event::Reported(job, None, Err(Box::new(failure)))
            }
            (Kind::Report, _) => Event::Reported(job, None, Ok(())),
        }
    }

    pub fn go(&mut self, step: Move) -> Result<(), String> {
        let pressing = match step {
            Move::Confirm(at) => Some(self.shown[at].clone()),
            _ => None,
        };
        let card = self.machine.card.clone();
        let (heard, checking) = (self.heard(), self.checking());
        let turn = self.machine.busy().then_some(self.machine.generation);
        let event = match step {
            Move::Send => {
                self.left.sends -= 1;
                let text = format!("message {}", self.left.sends);
                self.epoch.push(text.clone());
                self.asked = 0;
                Event::Send {
                    reply: self.reply(),
                    text,
                    diagnostic_id: None,
                }
            }
            Move::Cancel => {
                self.left.stops -= 1;
                self.disturb();
                Event::Cancel
            }
            Move::Reset => {
                self.left.stops -= 1;
                self.disturb();
                self.forgotten.append(&mut self.epoch);
                self.forgotten.extend(self.shown.iter().cloned());
                Event::Reset
            }
            Move::Confirm(at) => {
                self.left.confirms -= 1;
                Event::Confirm(self.reply(), self.shown[at].clone())
            }
            Move::Dismiss(at) => {
                self.left.presses -= 1;
                Event::Dismiss(self.reply(), self.shown[at].clone())
            }
            Move::EnterKey => {
                self.left.presses -= 1;
                let entry = self.machine.entries.last().unwrap().id.clone();
                Event::EnterKey(self.reply(), entry, Secret::from("key".to_owned()))
            }
            Move::DismissKey => {
                self.left.presses -= 1;
                let mut entries = self.machine.entries.iter();
                let entry = entries.find(|entry| entry.shown()).unwrap().id.clone();
                Event::Dismiss(self.reply(), entry)
            }
            Move::KeyInSettings(works) => {
                self.left.presses -= 1;
                Event::KeyChecked(PROVIDER.into(), checked(works))
            }
            Move::SendReport => {
                self.left.presses -= 1;
                let offer = self.machine.offers.last().unwrap().id.clone();
                Event::SendReport(self.reply(), offer)
            }
            Move::Tick => {
                self.left.waits -= 1;
                self.now = self.machine.next_wake().unwrap();
                Event::Tick
            }
            Move::Close => {
                self.left = Left::default();
                self.disturb();
                Event::Close
            }
            Move::World(at, end) => {
                let (job, kind) = self.jobs[at].clone();
                let event = self.ends(job, &kind, end);
                match (&mut self.jobs[at].1, end) {
                    (Kind::Respond { told, .. }, End::Taken) => *told = true,
                    (Kind::Submit { taken, .. }, End::Taken) => *taken = true,
                    _ => {
                        self.jobs.remove(at);
                    }
                }
                event
            }
        };
        let finishes = match &event {
            Event::Finished(job, Some(_), Some(_)) => {
                let saved = self.pressed.iter().find(|(_, pressed)| pressed.job == *job);
                saved.map(|(id, pressed)| (id.clone(), pressed.clone()))
            }
            _ => None,
        };
        let counts = match (&event, step) {
            (Event::KeyEntered(job, checked), _) => {
                checking == Some(*job) && *checked == Checked::Verified
            }
            (_, Move::KeyInSettings(works)) => works && self.tried,
            _ => false,
        };
        if counts || matches!(step, Move::DismissKey) {
            self.tried = false;
        }
        let effects = self.machine.on_event(self.now, event);
        self.verified += usize::from(counts);
        if self.heard() != heard + usize::from(counts) {
            return Err(format!("Puri hears of a right key otherwise than {counts}"));
        }
        self.owes_a_card(step, counts, turn)?;
        let mut late = Vec::new();
        for effect in effects {
            self.carry(effect, &mut late, step, card.as_ref(), pressing.as_deref())?;
        }
        if let Some(card) = &self.machine.card
            && !self.shown.contains(&card.id)
        {
            self.shown.push(card.id.clone());
        }
        if let Some((id, pressed)) = finishes {
            let done = self.answered.get(&pressed.reply);
            if done.map(|done| done.status) != Some(OperationStatus::Applied) {
                return Err(format!("a saved change was answered with {done:?}"));
            }
            let told = |item: &Value| {
                let text = at(item, "content").as_str().unwrap_or_default();
                text.contains(&id) && text.contains("applied")
            };
            if pressed.left_alone && !self.machine.conversation.archive().iter().any(told) {
                return Err("Puri does not know that the change is saved".into());
            }
        }
        self.whole()?;
        self.ignores(&late)?;
        self.stopped.extend(late);
        let same = |kind: &Kind| {
            let kind = std::mem::discriminant(kind);
            move |(_, other): &&(Job, Kind)| std::mem::discriminant(other) == kind
        };
        let last = self.jobs.iter().filter_map(|(_, kind)| {
            let mut stopped = self.stopped.iter().rev();
            stopped.find(same(kind)).cloned()
        });
        self.ignores(&last.collect::<Vec<_>>())
    }

    fn owes_a_card(&mut self, step: Move, right: bool, turn: Option<u64>) -> Result<(), String> {
        let entries = &self.machine.entries;
        let ends = [
            Move::Send,
            Move::Cancel,
            Move::Reset,
            Move::Close,
            Move::DismissKey,
        ];
        let over = !self.machine.busy() || turn != Some(self.machine.generation);
        let failed = matches!(step, Move::World(_, End::Fails)) && turn.is_some() && over;
        if right || failed || ends.contains(&step) {
            self.owed = false;
        }
        let staged = |entry: &super::KeyEntry| entry.state == EntryState::Pending;
        self.owed |= self.machine.busy() && entries.iter().any(staged);
        let replied = matches!(step, Move::World(_, End::Speaks)) && !self.machine.busy();
        if replied && self.owed && !entries.iter().any(|entry| entry.shown()) {
            return Err("a key card is neither shown nor finished after the reply".into());
        }
        Ok(())
    }

    fn heard(&self) -> usize {
        let told = |item: &&Value| {
            let text = at(item, "content").as_str().unwrap_or_default();
            text.contains("key_verification") && text.contains("result=success")
        };
        self.machine
            .conversation
            .archive()
            .iter()
            .filter(told)
            .count()
    }

    pub fn checking(&self) -> Option<Job> {
        let mut entries = self.machine.entries.iter();
        entries.find_map(|entry| match entry.state {
            EntryState::Verifying(job) => Some(job),
            _ => None,
        })
    }

    fn disturb(&mut self) {
        self.tried = false;
        for pressed in self.pressed.values_mut() {
            pressed.left_alone = false;
        }
    }

    fn carry(
        &mut self,
        effect: Effect,
        late: &mut Vec<(Job, Kind)>,
        step: Move,
        card: Option<&super::Card>,
        pressing: Option<&str>,
    ) -> Result<(), String> {
        match effect {
            Effect::Prepare(job) => self.jobs.push((job, Kind::Ready)),
            Effect::Look(job, _) => self.jobs.push((job, Kind::Look)),
            Effect::Ask(job, _) => self.jobs.push((job, Kind::Choices)),
            Effect::Classify(job, prompt, _) => {
                self.count(&prompt)?;
                self.jobs.push((job, Kind::Classify));
            }
            Effect::Respond(job, asked) => {
                self.count(&asked.prompt)?;
                if self.asked == MOST_REQUESTS && asked.allow_tools {
                    return Err("the last request offers tools".into());
                }
                let last = 2 + u32::from(self.wish == Wish::KeyThenChange);
                let respond = Kind::Respond {
                    tools: asked.allow_tools && (2..=last).contains(&self.asked),
                    told: false,
                };
                self.jobs.push((job, respond));
                self.well_formed(&asked)?;
            }
            Effect::Stop(job) => {
                let Some(at) = self.jobs.iter().position(|(at, _)| *at == job) else {
                    return Err(format!("job {job} is stopped though it does not run"));
                };
                late.push(self.jobs.remove(at));
            }
            Effect::Quit => {
                let ends = |(_, kind): &mut (Job, Kind)| {
                    !matches!(kind, Kind::Submit { .. } | Kind::Key | Kind::Report)
                };
                late.extend(self.jobs.extract_if(.., ends));
            }
            Effect::Act(job, order) => {
                self.allowed(job, &order, step, card, pressing)?;
                let taken = false;
                self.jobs.push((job, Kind::Submit { order, taken }));
            }
            Effect::EnterKey(job, ..) => {
                if step != Move::EnterKey {
                    return Err("a key is entered though the user did not".into());
                }
                self.tried = true;
                self.jobs.push((job, Kind::Key));
            }
            Effect::Report(job, _) => {
                if step != Move::SendReport {
                    return Err("a report is sent though the user did not".into());
                }
                self.jobs.push((job, Kind::Report));
            }
            Effect::Answer(reply, answer) => {
                let done = match answer {
                    Answer::Done(done) | Answer::Dictated(done, _) => done,
                    Answer::Setup(_) => Done::applied(),
                };
                if self.answered.insert(reply, done).is_some() {
                    return Err(format!("reply {reply} is answered twice"));
                }
            }
            Effect::OpenSettings(job, ..) => return Err(format!("{job} opens the settings")),
            Effect::Talk(_) => return Err("nobody dictates".into()),
            Effect::Failed(..) | Effect::Note(_) => {}
        }
        Ok(())
    }

    fn count(&mut self, prompt: &Prompt) -> Result<(), String> {
        self.asked += 1;
        if !prompt.count() || self.asked > MOST_REQUESTS {
            return Err(format!("{} requests for one message", self.asked));
        }
        Ok(())
    }

    fn allowed(
        &mut self,
        job: Job,
        order: &Order,
        step: Move,
        card: Option<&super::Card>,
        pressing: Option<&str>,
    ) -> Result<(), String> {
        let Order {
            command,
            arguments,
            revision,
            ..
        } = order;
        if *command != "settings.apply" {
            let same = |(_, kind): &(Job, Kind)| matches!(kind, Kind::Submit { order, .. } if order.command == *command);
            return match self.jobs.iter().any(same) {
                true => Err("the same command runs twice at once".into()),
                false => Ok(()),
            };
        }
        let (Move::Confirm(_), Some(card), Some(id)) = (step, card, pressing) else {
            return Err(format!("{step:?} saves a change nobody confirmed"));
        };
        let same = card.id == id
            && arguments.get("changes") == Some(&card.draft.changes.clone().into())
            && *revision == Some(card.revision);
        if !same {
            return Err("another change than the confirmed one is saved".into());
        }
        let pressed = Pressed {
            reply: self.replies,
            job,
            left_alone: true,
        };
        match self.pressed.insert(id.to_owned(), pressed) {
            Some(_) => Err("one card saves twice".into()),
            None => Ok(()),
        }
    }

    fn well_formed(&self, asked: &Asked) -> Result<(), String> {
        let of = |kind: &str| -> Vec<&str> {
            let items = asked.input.iter();
            items
                .filter(|item| *at(item, "type") == kind)
                .filter_map(|item| at(item, "call_id").as_str())
                .collect()
        };
        let (mut calls, mut results) = (of("function_call"), of("function_call_output"));
        calls.sort_unstable();
        results.sort_unstable();
        if calls != results {
            return Err(format!("calls {calls:?} have the results {results:?}"));
        }
        let contains = |text: &String| {
            let mut told = asked.input.iter().map(|item| at(item, "content"));
            told.any(|content| content.as_str().is_some_and(|told| told.contains(text)))
        };
        if self.forgotten.iter().any(contains) {
            return Err("a forgotten message is told".into());
        }
        if !self.epoch.last().is_none_or(contains) {
            return Err("the message is missing in what the model reads".into());
        }
        Ok(())
    }

    fn whole(&self) -> Result<(), String> {
        let answers = self.jobs.iter().filter(|(_, kind)| {
            matches!(kind, Kind::Classify | Kind::Respond { .. } | Kind::Ready)
        });
        if answers.count() > 1 {
            return Err("two answers are worked on at once".into());
        }
        if self.jobs.is_empty() && !self.machine.closed {
            if self.machine.busy() {
                return Err("Puri waits for nothing".into());
            }
            if !self.machine.notices.is_empty() {
                return Err("a notice is left lying".into());
            }
        }
        if self.jobs.is_empty() && self.answered.len() as u64 != self.replies {
            return Err("an answer is owed though nothing runs".into());
        }
        let settled = |state: ReportState| state != ReportState::Pending;
        if !self.machine.busy() {
            let mut offers = self.machine.offers.iter();
            if !offers.all(|offer| settled(offer.state)) {
                return Err("a report is offered by nobody".into());
            }
        }
        Ok(())
    }

    fn ignores(&self, late: &[(Job, Kind)]) -> Result<(), String> {
        if late.is_empty() {
            return Ok(());
        }
        let shadow = self.print();
        for (job, kind) in late {
            let end = match kind {
                Kind::Respond { .. } => End::Speaks,
                _ => End::Works,
            };
            let mut other = self.clone();
            let event = other.ends(*job, kind, end);
            let effects = other.machine.on_event(self.now, event);
            if !effects.is_empty() || other.print() != shadow {
                return Err(format!("the late end of {kind:?} counts: {effects:?}"));
            }
        }
        Ok(())
    }

    fn print(&self) -> u64 {
        let machine = &self.machine;
        let mut hasher = DefaultHasher::new();
        let sorted = |mut all: Vec<String>| {
            all.sort();
            all
        };
        let confirming = machine.confirming.iter().map(|one| format!("{one:?}"));
        let entering = machine.entering.iter().map(|one| format!("{one:?}"));
        let acts = machine.acts.iter().map(|one| format!("{one:?}"));
        let conversation = (
            machine.conversation.said(),
            &machine.notices,
            &machine.quiet,
        );
        let cards = (
            &machine.card,
            &machine.queue,
            sorted(confirming.collect()),
            &machine.entries,
            &machine.offers,
            &machine.applied,
            &machine.dismissed,
        );
        let work = (
            &machine.turn,
            sorted(acts.collect()),
            sorted(entering.collect()),
            &machine.operations,
            &machine.live,
            &machine.watched,
            machine.exhausted,
            machine.closed,
        );
        let room = (
            &self.left,
            &self.jobs,
            &self.taken,
            &self.pressed,
            self.now,
            self.tried,
            self.owed,
        );
        machine.conversation.items().hash(&mut hasher);
        format!("{conversation:?} {cards:?} {work:?} {room:?}").hash(&mut hasher);
        hasher.finish()
    }
}

fn explore(wish: Wish, left: Left) -> u8 {
    let mut saved = 0;
    let mut seen = HashSet::new();
    let mut open = vec![(Room::new(wish, left), Vec::new())];
    while let Some((room, path)) = open.pop() {
        for step in room.moves() {
            let mut next = room.again();
            let mut path: Vec<Move> = path.clone();
            path.push(step);
            if let Err(problem) = next.go(step) {
                panic!("{wish:?}: {problem} after {path:?}");
            }
            saved = saved.max(next.saved);
            if seen.insert(next.print()) {
                open.push((next, path));
            }
        }
    }
    saved
}

#[test]
fn a_change_and_a_stop_in_every_order() {
    let left = Left {
        sends: 2,
        stops: 1,
        confirms: 1,
        ..Left::default()
    };
    assert_eq!(explore(Wish::Change, left), 1);
}

#[test]
fn two_changes_in_every_order() {
    let left = Left {
        sends: 2,
        confirms: 2,
        ..Left::default()
    };
    assert_eq!(explore(Wish::Change, left), 2);
}

#[test]
fn a_failing_change_in_every_order() {
    let left = Left {
        sends: 1,
        stops: 1,
        confirms: 1,
        presses: 1,
        failures: 1,
        waits: 2,
        closes: 1,
    };
    assert_eq!(explore(Wish::Change, left), 1);
}

#[test]
fn other_wishes_in_every_order() {
    for wish in [Wish::Switch, Wish::Key, Wish::Report] {
        let stopped = Left {
            sends: 2,
            stops: 1,
            presses: 1,
            waits: 1,
            ..Left::default()
        };
        let failing = Left {
            sends: 2,
            presses: 2,
            failures: 1,
            ..Left::default()
        };
        explore(wish, stopped);
        explore(wish, failing);
    }
}

#[test]
fn a_key_card_beside_a_change_in_every_order() {
    let left = Left {
        sends: 1,
        confirms: 1,
        presses: 3,
        failures: 1,
        ..Left::default()
    };
    assert_eq!(explore(Wish::KeyThenChange, left), 1);
}

fn ending(room: &mut Room, end: End) {
    let at = room.jobs.len() - 1;
    room.go(Move::World(at, end)).unwrap();
}

#[test]
fn a_question_is_sorted_within_five_seconds() {
    let mut room = Room::new(Wish::Change, PLENTY);
    room.go(Move::Send).unwrap();
    ending(&mut room, End::Works);
    assert_eq!(room.machine.next_wake(), Some(room.now.after(5_000)));
}

#[test]
fn one_message_costs_at_most_fifteen_requests() {
    let mut room = Room::new(Wish::Change, PLENTY);
    room.go(Move::Send).unwrap();
    ending(&mut room, End::Works);
    ending(&mut room, End::Works);
    while room.machine.busy() {
        while let Some((_, kind)) = room.jobs.last() {
            let end = match kind {
                Kind::Respond { .. } if room.machine.card.is_some() => End::Speaks,
                Kind::Respond { .. } => End::Calls,
                _ => End::Works,
            };
            ending(&mut room, end);
        }
        if room.machine.card.is_some() {
            room.go(Move::Confirm(room.shown.len() - 1)).unwrap();
            ending(&mut room, End::Taken);
            ending(&mut room, End::Works);
        }
    }
    let said = room.machine.conversation.said().last().unwrap();
    assert_eq!(room.asked, 15);
    assert_eq!(said.text, "«agent_chat.service_turn_exhausted»");
}
