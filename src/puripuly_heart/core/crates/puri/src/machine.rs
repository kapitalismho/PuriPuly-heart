use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use bytes::Bytes;
use puripuly_base::{Failure, Time, Turn as Heard};
use puripuly_messages::{Map, Message, OperationStatus, Phrase, SetupResult};
use puripuly_relay::{Effort, Problem, Prompt, RelayFailure, Route};
use puripuly_secrets::Secret;
use serde_json::{Value, json};

use crate::activity::Activity;
use crate::app::{Checked, Done};
use crate::context::{Known, Look, Modules, Seen, ordered};
use crate::conversation::{Conversation, Role};
use crate::dictation::Dictation;
use crate::fields::Words;
use crate::privacy;
use crate::project::{at, text};
use crate::proposal::{Card, Draft};
use crate::provider::Provider;
use crate::routing::Decision;
use crate::sentences::Sentences;
use crate::tools::{self, Action};

mod calls;
mod cards;
mod changes;
#[cfg(test)]
mod orders;
#[cfg(test)]
mod replay;
mod turn;

const IDLE_MS: u64 = 30 * 60 * 1000;
const LONGEST_PROMPT_MS: u64 = 24 * 60 * 60 * 1000;
pub(crate) const DECIDE_MS: u64 = 5_000;
const MOST_CALLS: usize = 10;
const MOST_CALLS_AT_ONCE: usize = 4;
const KEPT_OPERATIONS: usize = 100;
const TOLD_OPERATIONS: usize = 5;
const CANCEL: [&str; 6] = ["/cancel", "cancel", "stop", "취소", "그만", "중지"];
const COMPONENT: &str = "application_control";

pub(crate) type Reply = u64;
pub(crate) type Job = u64;
pub(crate) type Ids = Arc<dyn Fn(u64) -> String + Send + Sync>;

#[derive(Debug)]
pub(crate) enum Event {
    Send {
        reply: Reply,
        text: String,
        diagnostic_id: Option<String>,
    },
    Cancel,
    Reset,
    Confirm(Reply, String),
    Dismiss(Reply, String),
    EnterKey(Reply, String, Secret),
    SendReport(Reply, String),
    OpenSetup(Reply, String),
    KeyChecked(String, Checked),
    Dictate(Reply, String),
    EndDictation(Reply, bool),
    Talking(Done),
    Heard(Arc<Heard>),
    Following(bool),
    Activity(Map),
    OnScreen(bool),
    Ready(Job, Result<(), RelayFailure>),
    Found(Job, Box<Seen>),
    Classified(Job, Result<Map, RelayFailure>),
    Told(Job, String),
    Answered(Job, Result<Map, RelayFailure>),
    Opened(Job, bool),
    Submitted(Job, Map),
    Finished(Job, Option<Map>, Option<Map>),
    KeyEntered(Job, Checked),
    Reported(Job, Option<Made>, Result<(), Box<Failure>>),
    Tick,
    Close,
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
pub(crate) enum Effect {
    Prepare(Job),
    Look(Job, Look),
    Ask(Job, Vec<&'static str>),
    Classify(Job, Arc<Prompt>, Value),
    Respond(Job, Asked),
    OpenSettings(Job, String, Option<String>),
    Stop(Job),
    Quit,
    Act(Job, Order),
    EnterKey(Job, &'static str, Secret),
    Report(Job, Bundle),
    Talk(bool),
    Failed(Box<Failure>, bool),
    Answer(Reply, Answer),
    Note(Value),
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
pub(crate) struct Asked {
    pub prompt: Arc<Prompt>,
    pub input: Arc<Vec<Value>>,
    pub effort: Effort,
    pub route: Route,
    pub allow_tools: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Order {
    pub command: &'static str,
    pub arguments: Map,
    pub request_id: String,
    pub revision: Option<u64>,
    pub then_settings: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Made {
    pub bytes: Bytes,
    pub codes: Vec<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct Bundle {
    pub ticket: String,
    pub summary: String,
    pub archive: Arc<Vec<Value>>,
    pub made: Option<Made>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Answer {
    Done(Done),
    Setup(SetupResult),
    Dictated(Done, String),
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Scope {
    modules: Modules,
    message: Option<usize>,
    summary: Option<String>,
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
struct Notice {
    item: Value,
    index: usize,
    effort: Effort,
    scope: Scope,
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
enum Entry {
    Message,
    Error(String),
    Notice(Effort, Scope),
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
struct Turn {
    entry: Entry,
    text: String,
    waits: bool,
    message: Option<usize>,
    reply: Option<(Reply, Option<String>)>,
    question: Option<Value>,
    decision: Option<Decision>,
    seen: Option<Box<Seen>>,
    calls: usize,
    stage: Stage,
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
enum Stage {
    Preparing(Job),
    Deciding {
        look: Job,
        classify: Option<(Job, Time)>,
    },
    Answering(Job),
    Working(Work),
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
struct Call {
    id: String,
    name: String,
    resolved: Resolved,
}

#[derive(Clone, Debug)]
enum Resolved {
    Refused(Value),
    Run(&'static Action, Map),
}

#[derive(Debug, Default)]
#[cfg_attr(test, derive(Clone))]
struct Work {
    calls: Vec<Call>,
    at: usize,
    blocked: Option<&'static str>,
    running: Option<Running>,
    together: Vec<(Job, Look, Option<Box<Seen>>)>,
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
enum Running {
    Look(Job, Look),
    Query(Job, &'static str),
    Propose(Job, &'static Action, Map),
    Card(Job, &'static str, Map),
    Act(Job),
    Open(Job, Option<String>),
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
struct Act {
    request_id: String,
    tool: &'static str,
    purpose: Purpose,
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
enum Purpose {
    Command {
        signature: String,
    },
    Apply {
        card: Card,
        proposal: u64,
        reply: Reply,
    },
    CardCommand {
        card: Card,
        reply: Reply,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EntryState {
    Pending,
    Ready,
    Verifying(Job),
    Over,
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
pub(crate) struct KeyEntry {
    pub id: String,
    pub provider: &'static Provider,
    pub state: EntryState,
    pub failed: bool,
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
pub(crate) struct Link {
    pub id: String,
    action: String,
    pub provider: &'static str,
    pub kind: &'static str,
    pub shown: bool,
    pub entry: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReportState {
    Pending,
    Offered,
    Sending,
    Sent,
    Failed,
    Rejected,
    Cancelled,
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
pub(crate) struct Offer {
    pub id: String,
    summary: String,
    pub message: Option<usize>,
    pub state: ReportState,
    pub ticket: Option<String>,
    archive: Arc<Vec<Value>>,
    made: Option<Made>,
    pub displayed: bool,
    clicked: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Used {
    pub family: String,
    pub topic: Option<&'static str>,
    pub status: String,
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
pub(crate) struct Live {
    pub id: String,
    pub sentences: Sentences,
}

#[derive(Debug, Default)]
#[cfg_attr(test, derive(Clone))]
struct Asking {
    prompt: Option<Arc<Prompt>>,
    started: Time,
}

#[cfg_attr(test, derive(Clone))]
pub(crate) struct Machine {
    words: Arc<Words>,
    ids: Ids,
    named: u64,
    pub enabled: bool,
    pub closed: bool,
    jobs: u64,
    effects: Vec<Effect>,
    generation: u64,
    responses: u64,
    pub conversation: Conversation,
    turn: Option<Turn>,
    asking: Asking,
    active_at: Option<Time>,
    last_effort: Effort,
    exhausted: bool,
    scope: Scope,
    notices: VecDeque<Notice>,
    quiet: VecDeque<(usize, Value)>,
    known: Option<Known>,
    pub card: Option<Card>,
    card_scope: Option<(String, Scope)>,
    queue: VecDeque<Draft>,
    proposal: u64,
    confirming: HashMap<String, Scope>,
    acts: HashMap<Job, Act>,
    operations: Vec<(String, Map)>,
    changes: VecDeque<Value>,
    pub entries: Vec<KeyEntry>,
    entering: HashMap<Job, Reply>,
    watched: Option<(&'static str, Scope)>,
    navigated: HashMap<String, Value>,
    pub links: Vec<Link>,
    pub offers: Vec<Offer>,
    reporting: HashMap<Job, (Reply, String)>,
    activity: Activity,
    pub live: Option<Live>,
    pub used: Vec<Used>,
    pub working_on: Option<(String, Option<&'static str>)>,
    pub applied: Vec<Phrase>,
    pub dismissed: Vec<String>,
    pub dictation: Dictation,
    pub on_screen: bool,
}

impl Asking {
    fn left(&self) -> u32 {
        self.prompt.as_ref().map_or(0, |prompt| prompt.left())
    }
}

fn status(result: &Value) -> &str {
    at(result, "status").as_str().unwrap_or("failed")
}

fn seconds(now: Time) -> f64 {
    now.0 as f64 / 1000.0
}

fn unusable() -> RelayFailure {
    Problem::InvalidResponse.into()
}

fn outcome(result: &Value) -> Done {
    let status = match status(result) {
        "applied" => OperationStatus::Applied,
        "degraded" => OperationStatus::Degraded,
        "cancelled" => OperationStatus::Cancelled,
        "failed" => OperationStatus::Failed,
        "noop" => OperationStatus::Noop,
        "declined" => OperationStatus::Applied,
        _ => OperationStatus::Rejected,
    };
    let mut done = Done::new(status);
    done.code = at(result, "code").as_str().map(str::to_owned);
    let quiet = [
        OperationStatus::Applied,
        OperationStatus::Cancelled,
        OperationStatus::Noop,
    ];
    if quiet.contains(&status) {
        return done;
    }
    done.told("operation.failed")
}

fn rejected(code: &str) -> Done {
    Done::new(OperationStatus::Rejected)
        .code(code)
        .told("operation.failed")
}

pub(crate) fn unavailable() -> Done {
    Done::new(OperationStatus::Rejected)
        .code("unavailable")
        .told("agent_chat.unavailable")
}

fn no_card() -> Value {
    tools::rejected(
        "confirmation_unavailable",
        "This confirmation card is no longer active.",
    )
}

fn joined(scope: &Scope, modules: &[&'static str]) -> Modules {
    ordered(scope.modules.iter().chain(modules).copied())
}

impl Machine {
    pub fn new(words: Arc<Words>, ids: Ids, enabled: bool) -> Self {
        Self {
            words,
            ids,
            named: 0,
            enabled,
            closed: false,
            jobs: 0,
            effects: Vec::new(),
            generation: 0,
            responses: 0,
            conversation: Conversation::default(),
            turn: None,
            asking: Asking::default(),
            active_at: None,
            last_effort: Effort::High,
            exhausted: false,
            scope: Scope::default(),
            notices: VecDeque::new(),
            quiet: VecDeque::new(),
            known: None,
            card: None,
            card_scope: None,
            queue: VecDeque::new(),
            proposal: 0,
            confirming: HashMap::new(),
            acts: HashMap::new(),
            operations: Vec::new(),
            changes: VecDeque::new(),
            entries: Vec::new(),
            entering: HashMap::new(),
            watched: None,
            navigated: HashMap::new(),
            links: Vec::new(),
            offers: Vec::new(),
            reporting: HashMap::new(),
            activity: Activity::default(),
            live: None,
            used: Vec::new(),
            working_on: None,
            applied: Vec::new(),
            dismissed: Vec::new(),
            dictation: Dictation::default(),
            on_screen: false,
        }
    }

    pub fn words(&self) -> &Words {
        &*self.words
    }

    pub fn busy(&self) -> bool {
        self.turn.is_some()
    }

    pub fn next_wake(&self) -> Option<Time> {
        let deciding = match self.turn.as_ref().map(|turn| &turn.stage) {
            Some(Stage::Deciding {
                classify: Some((_, until)),
                ..
            }) => Some(*until),
            _ => None,
        };
        deciding.into_iter().chain(self.dictation.until()).min()
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        if self.closed {
            self.on_event_closed(event);
            return std::mem::take(&mut self.effects);
        }
        match event {
            Event::Send {
                reply,
                text,
                diagnostic_id,
            } => self.send(now, text, diagnostic_id, (reply, None)),
            Event::Cancel => self.cancel(),
            Event::Reset => self.reset(false),
            Event::Confirm(reply, card) => self.confirm(reply, &card),
            Event::Dismiss(reply, card) => self.dismiss(now, reply, &card),
            Event::EnterKey(reply, entry, secret) => self.enter_key(reply, entry, secret),
            Event::SendReport(reply, offer) => self.send_report(reply, offer),
            Event::OpenSetup(reply, link) => self.open_setup(reply, &link),
            Event::KeyChecked(provider, checked) => self.key_checked(now, &provider, &checked),
            Event::Dictate(reply, base) => {
                if !self.enabled {
                    self.answer(reply, unavailable());
                } else {
                    let effects = self.dictation.start(now, reply, &base);
                    self.effects.extend(effects);
                }
            }
            Event::EndDictation(reply, send) => match self.dictation.stop() {
                None => {
                    let done = Done::new(OperationStatus::Noop);
                    self.push(Effect::Answer(reply, Answer::Dictated(done, String::new())));
                }
                Some((text, effect)) => {
                    self.effects.extend(effect);
                    if send && !text.trim().is_empty() {
                        self.send(now, text.clone(), None, (reply, Some(text)));
                    } else {
                        self.push(Effect::Answer(
                            reply,
                            Answer::Dictated(Done::applied(), text),
                        ));
                    }
                }
            },
            Event::Talking(done) => {
                let effects = self.dictation.talking(done);
                self.effects.extend(effects);
            }
            Event::Heard(turn) => self.dictation.heard(&turn),
            Event::Following(on) => self.activity.following(on),
            Event::Activity(event) => self.activity.record(seconds(now), &event),
            Event::OnScreen(on) => self.on_screen = on,
            Event::Ready(job, ready) => self.ready(now, job, ready),
            Event::Found(job, seen) => self.found(job, seen),
            Event::Classified(job, answer) => self.classified(job, answer),
            Event::Told(job, more) => self.told(job, &more),
            Event::Answered(job, answer) => self.answered(job, answer),
            Event::Opened(job, opened) => self.opened(job, opened),
            Event::Submitted(job, receipt) => self.submitted(job, receipt),
            Event::Finished(job, receipt, current) => self.finished(now, job, receipt, current),
            Event::KeyEntered(job, checked) => self.key_entered(now, job, checked),
            Event::Reported(job, made, result) => self.reported(job, made, result),
            Event::Tick => self.tick(now),
            Event::Close => self.close(),
        }
        self.settle();
        std::mem::take(&mut self.effects)
    }

    fn on_event_closed(&mut self, event: Event) {
        let done = Answer::Done(unavailable());
        let (reply, answer) = match event {
            Event::Send { reply, .. }
            | Event::Confirm(reply, _)
            | Event::Dismiss(reply, _)
            | Event::EnterKey(reply, ..)
            | Event::SendReport(reply, _)
            | Event::OpenSetup(reply, _)
            | Event::Dictate(reply, _) => (reply, done),
            Event::EndDictation(reply, _) => {
                (reply, Answer::Dictated(unavailable(), String::new()))
            }
            Event::Finished(job, receipt, current) => {
                self.finished(Time::ZERO, job, receipt, current);
                return;
            }
            Event::KeyEntered(job, checked) => {
                self.key_entered(Time::ZERO, job, checked);
                return;
            }
            Event::Reported(job, made, result) => {
                self.reported(job, made, result);
                return;
            }
            Event::Talking(done) => {
                let effects = self.dictation.talking(done);
                self.effects.extend(effects);
                return;
            }
            _ => return,
        };
        self.push(Effect::Answer(reply, answer));
    }

    fn push(&mut self, effect: Effect) {
        self.effects.push(effect);
    }

    fn answer(&mut self, reply: Reply, done: Done) {
        self.push(Effect::Answer(reply, Answer::Done(done)));
    }

    fn job(&mut self) -> Job {
        self.jobs += 1;
        self.jobs
    }

    fn id(&mut self) -> String {
        self.named += 1;
        (self.ids)(self.named)
    }

    fn tick(&mut self, now: Time) {
        if self.dictation.until().is_some_and(|until| until <= now)
            && let Some((_, effect)) = self.dictation.stop()
        {
            self.effects.extend(effect);
        }
        let Some(turn) = &mut self.turn else { return };
        let Stage::Deciding { classify, .. } = &mut turn.stage else {
            return;
        };
        if let Some((job, _)) = classify.take_if(|(_, until)| *until <= now) {
            self.push(Effect::Stop(job));
            self.decided(Decision::fallback("classify_timeout"));
        }
    }

    fn close(&mut self) {
        self.interrupt();
        self.watched = None;
        self.confirming.clear();
        self.notices.clear();
        self.quiet.clear();
        self.drop_card();
        if let Some((_, effect)) = self.dictation.stop() {
            self.effects.extend(effect);
        }
        self.closed = true;
    }

    fn cancel(&mut self) {
        self.interrupt();
        self.watched = None;
        self.confirming.clear();
        self.scope = Scope::default();
        while let Some(notice) = self.notices.pop_front() {
            self.append_notice(notice);
        }
        self.drop_card();
        self.note("agent_chat.stopped");
    }

    fn note(&mut self, id: &str) {
        let message = Message::new(id);
        let text = crate::fields::written(self.words(), &message);
        let item = json!({ "role": "assistant", "content": text });
        self.conversation.display(Role::Notice, text, Some(message));
        self.conversation.append_recorded(item);
    }

    fn reset(&mut self, idle: bool) {
        self.interrupt();
        self.watched = None;
        self.confirming.clear();
        self.notices.clear();
        self.quiet.clear();
        self.drop_card();
        self.known = None;
        self.conversation.reset(idle);
        self.scope = Scope::default();
        self.asking = Asking::default();
        self.last_effort = Effort::High;
        self.active_at = None;
        self.used.clear();
    }

    fn send(
        &mut self,
        now: Time,
        text: String,
        diagnostic_id: Option<String>,
        reply: (Reply, Option<String>),
    ) {
        if !self.enabled {
            return self.told_turn(Some(reply), unavailable());
        }
        let trimmed = text.trim();
        let refused = Done::new(OperationStatus::Rejected).code("rejected");
        if trimmed.is_empty() {
            return self.told_turn(Some(reply), refused);
        }
        if CANCEL.contains(&trimmed.to_lowercase().as_str()) {
            self.cancel();
            let done = Done::new(OperationStatus::Cancelled).code("cancelled");
            return self.told_turn(Some(reply), done);
        }
        if privacy::has_key(&text) {
            self.note("agent_chat.key_blocked");
            return self.told_turn(Some(reply), refused);
        }
        self.exhausted = false;
        let idle = |at: Time| now.since(at) >= IDLE_MS;
        if self.turn.is_none() && self.active_at.is_some_and(idle) {
            self.reset(true);
        }
        self.interrupt();
        self.active_at = Some(now);
        let prompt = Prompt::new(self.id());
        self.asking = Asking {
            prompt: Some(Arc::new(prompt)),
            started: now,
        };
        let entry = match diagnostic_id {
            Some(id) => Entry::Error(id),
            None => Entry::Message,
        };
        self.begin(entry, text, Some(reply), None);
    }
}
