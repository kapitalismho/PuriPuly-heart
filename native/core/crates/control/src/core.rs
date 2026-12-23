use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use puripuly_base::{Channel, Clock, Failure, FailureCategory, TurnId};
use puripuly_captions as captions;
use puripuly_catalog::{Commit, Diagnostic, Event as Happened, EventLog, Outcome, Status};
use puripuly_conversation::History;
use puripuly_host::{Circumstances, Client, Disposition, Failures};
use puripuly_messages::renderer::Calibration;
use puripuly_messages::{Finished, LaunchState, Message, Verification};
use puripuly_readings::DictionaryState;
use puripuly_secrets::{Previous, Secret, SecretStore};
use puripuly_settings::Settings;
use puripuly_translation::ServiceConfig;
use puripuly_translation::extension::Extensions;
use puripuly_view::{
    AlertLog, Availability, Evidence, KeyCheck, LiveSpeech, ManagedKey, NoticeOrder, Stored,
    project_settings,
};
use puripuly_vrchat as vrchat;
use tokio::sync::{Notify, watch};

use crate::answer::Answer;
use crate::machines::{self, Machines};
use crate::operations::{Ended, Name, Operations, Refusal, Request, Submitted};
use crate::publish::Shown;
use crate::runtime::{Configuration, Configured, Part, Runtime};
use crate::schedule::{
    Author, Base, Effect, End, Event, KeyStore, Lane, OpId, Save, Schedule, SessionId, Submission,
    Verdict, Work,
};
use crate::service::{self, Account};
use crate::sound::Sound;
use crate::work::Managed;

const SETTLED_BY: Duration = Duration::from_secs(30);
const CLOSED_BY: Duration = Duration::from_secs(30);

pub(crate) type Shape = Box<dyn FnOnce(Answer) -> Answer + Send>;
pub(crate) type Edit = Box<dyn FnOnce(&Held<'_>) -> Edited + Send>;
pub(crate) type Tell<R> = Box<dyn FnOnce(Answer, &mut Core<R>) -> Answer + Send>;
pub(crate) type Now<R> = Box<dyn FnOnce(&mut Core<R>) -> Answer + Send>;
pub(crate) type Done = Result<Answer, Answer>;
type Waited = Pin<Box<dyn Future<Output = Vec<Failure>> + Send>>;
pub(crate) type Act<R> =
    Box<dyn FnOnce(Arc<Shared<R>>) -> Pin<Box<dyn Future<Output = Done> + Send>> + Send>;

pub(crate) struct Held<'a> {
    pub settings: &'a Settings,
    pub evidence: &'a Evidence,
    pub running: Option<&'a Settings>,
    pub placement: Option<Calibration>,
    pub on_desktop: bool,
    pub survey: Arc<Survey>,
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum Edited {
    Save(Box<Settings>, Shape),
    Answer(Answer),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Then {
    #[default]
    Nothing,
    Recentre,
    ApplyPlacement,
    KeepPutBack,
}

pub(crate) struct Plan<R> {
    pub lane: Lane,
    pub base: Base,
    pub key: Option<(String, Option<Secret>)>,
    pub edit: Option<Edit>,
    pub act: Option<Act<R>>,
    pub now: Option<Now<R>>,
    pub tell: Option<Tell<R>>,
    pub then: Then,
    pub about: Option<String>,
    pub quiet: bool,
    pub cancellable: bool,
}

struct Job<R> {
    key: Option<(String, Option<Secret>)>,
    edit: Option<Edit>,
    act: Option<Act<R>>,
    now: Option<Now<R>>,
    tell: Option<Tell<R>>,
    then: Then,
    previous: Option<Previous>,
    checking: Option<String>,
    shape: Option<Shape>,
    answer: Option<Answer>,
    failures: Vec<Failure>,
    taken_up: Option<Waited>,
    stop: watch::Sender<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Run,
    StoreKey,
    Save,
    RestoreKey,
    Activate,
    Verify,
}

struct Next {
    event: Event,
    settings: Option<Arc<Settings>>,
}

pub(crate) struct Survey {
    settings: Arc<Settings>,
    evidence: Arc<Evidence>,
    pub availability: Availability,
    pub blocked: Availability,
}

pub(crate) struct Core<R> {
    pub schedule: Schedule,
    pub operations: Operations,
    jobs: HashMap<OpId, Job<R>>,
    effects: VecDeque<Effect>,
    pub settings: Arc<Settings>,
    configured: Option<Arc<Settings>>,
    pub running: Option<Arc<Settings>>,
    pub translating: bool,
    service: Option<ServiceConfig>,
    pub evidence: Arc<Evidence>,
    pub extensions: Arc<Extensions>,
    pub captions: captions::Status,
    pub vrchat: vrchat::Status,
    pub osc_disabled: bool,
    pub dictionary: DictionaryState,
    pub sound: Sound,
    pub machines: Machines,
    replaced: Option<Replaced>,
    pub alerts: AlertLog,
    pub notices: NoticeOrder,
    pub launch: LaunchState,
    pub live: LiveSpeech,
    pub history: History,
    pub times: BTreeMap<TurnId, String>,
    pub moved: BTreeMap<TurnId, Channel>,
    pub redraw: bool,
    pub events: EventLog,
    pub sessions: Vec<(SessionId, Client)>,
    pub last_session: u64,
    pub placing: HashSet<SessionId>,
    pub replies: Vec<(SessionId, Finished)>,
    survey: Option<Arc<Survey>>,
    pub shown: Option<Shown>,
    pub avatar: Option<vrchat::AvatarState>,
    announced: u64,
}

struct Replaced {
    before: Arc<Settings>,
    after: Arc<Settings>,
}

pub(crate) struct Shared<R> {
    pub runtime: R,
    pub instance: String,
    pub attended: bool,
    pub log_directory: String,
    pub extensions_directory: PathBuf,
    pub clock: Clock,
    pub secrets: SecretStore,
    pub published: puripuly_host::State,
    pub failures: Failures,
    settings_path: PathBuf,
    tokio: tokio::runtime::Handle,
    core: Mutex<Core<R>>,
    pub changed: Notify,
    idle: watch::Sender<bool>,
    pub waits_for_test: watch::Sender<bool>,
    pub happened: watch::Sender<u64>,
    pub stop_asked: watch::Sender<bool>,
}

pub(crate) struct Begin {
    pub instance: String,
    pub attended: bool,
    pub first_run: bool,
    pub log_directory: String,
    pub settings_path: PathBuf,
    pub extensions_directory: PathBuf,
    pub settings: Settings,
    pub evidence: Evidence,
    pub extensions: Extensions,
    pub secrets: SecretStore,
    pub published: puripuly_host::State,
    pub failures: Failures,
}

impl<R> Plan<R> {
    fn new(lane: Lane) -> Self {
        Self {
            lane,
            base: Base::Any,
            key: None,
            edit: None,
            act: None,
            now: None,
            tell: None,
            then: Then::Nothing,
            about: None,
            quiet: false,
            cancellable: false,
        }
    }

    pub fn act<F>(lane: Lane, act: impl FnOnce(Arc<Shared<R>>) -> F + Send + 'static) -> Self
    where
        F: Future<Output = Done> + Send + 'static,
    {
        Self {
            act: Some(boxed(act)),
            ..Self::new(lane)
        }
    }

    pub fn now(now: impl FnOnce(&mut Core<R>) -> Answer + Send + 'static) -> Self {
        Self {
            now: Some(Box::new(now)),
            ..Self::new(Lane::Free)
        }
    }

    pub fn answer(answer: Answer) -> Self {
        Self::act(Lane::Free, move |_| std::future::ready(Ok(answer)))
    }

    pub fn change(edit: impl FnOnce(&Held<'_>) -> Edited + Send + 'static) -> Self {
        Self {
            edit: Some(Box::new(edit)),
            ..Self::new(Lane::Ordered)
        }
    }

    pub fn key(name: String, value: Option<Secret>) -> Self {
        Self {
            key: Some((name, value)),
            ..Self::new(Lane::Ordered)
        }
    }

    pub fn editing(mut self, edit: impl FnOnce(&Held<'_>) -> Edited + Send + 'static) -> Self {
        self.edit = Some(Box::new(edit));
        self
    }

    pub fn verifying<F>(mut self, act: impl FnOnce(Arc<Shared<R>>) -> F + Send + 'static) -> Self
    where
        F: Future<Output = Done> + Send + 'static,
    {
        self.act = Some(boxed(act));
        self
    }

    pub fn telling(
        mut self,
        tell: impl FnOnce(Answer, &mut Core<R>) -> Answer + Send + 'static,
    ) -> Self {
        self.tell = Some(Box::new(tell));
        self
    }

    pub fn on(mut self, lane: Lane) -> Self {
        self.lane = lane;
        self
    }

    pub fn based_on(mut self, base: Base) -> Self {
        self.base = base;
        self
    }

    pub fn then(mut self, then: Then) -> Self {
        self.then = then;
        self
    }

    pub fn about(mut self, subject: &str) -> Self {
        self.about = Some(subject.to_owned());
        self
    }

    pub fn quiet(mut self) -> Self {
        self.quiet = true;
        self
    }

    pub fn cancellable(mut self) -> Self {
        self.cancellable = true;
        self
    }

    fn work(&self) -> Work {
        if self.key.is_none() && self.edit.is_none() {
            return Work::Run;
        }
        Work::Change {
            key: self.key.is_some(),
            settings: self.edit.is_some(),
        }
    }
}

fn boxed<R, F>(act: impl FnOnce(Arc<Shared<R>>) -> F + Send + 'static) -> Act<R>
where
    F: Future<Output = Done> + Send + 'static,
{
    Box::new(move |shared| Box::pin(act(shared)))
}

impl Edited {
    pub fn save(settings: Settings) -> Self {
        Self::Save(Box::new(settings), Box::new(|answer| answer))
    }

    pub fn shaped(
        settings: Settings,
        shape: impl FnOnce(Answer) -> Answer + Send + 'static,
    ) -> Self {
        Self::Save(Box::new(settings), Box::new(shape))
    }
}

impl Step {
    fn broken(self, op: OpId) -> Event {
        match self {
            Self::StoreKey => Event::KeyStored {
                op,
                key: KeyStore::Failed,
            },
            Self::Save => Event::Saved {
                op,
                save: Save::Failed,
            },
            Self::RestoreKey => Event::KeyRestored { op, ok: false },
            Self::Run | Self::Activate | Self::Verify => Event::Ended {
                op,
                end: End::Failed,
            },
        }
    }
}

impl<R: Runtime> Core<R> {
    fn feed(&mut self, event: Event) {
        self.effects.extend(self.schedule.on_event(event));
    }

    pub fn submit(
        &mut self,
        name: Name,
        command: &str,
        input: &str,
        author: Author,
        plan: Plan<R>,
    ) -> Result<Submitted, Refusal> {
        let work = plan.work();
        let request = Request {
            name,
            command,
            subject: plan.about,
            quiet: plan.quiet,
            cancellable: plan.cancellable,
            input,
            revision: self.schedule.revision(),
        };
        let submitted = self.operations.submit(request)?;
        let Submitted::New(op) = submitted else {
            return Ok(submitted);
        };
        let submission = Submission {
            op,
            lane: plan.lane,
            base: plan.base,
            author,
            work,
        };
        let job = Job {
            key: plan.key,
            edit: plan.edit,
            act: plan.act,
            now: plan.now,
            tell: plan.tell,
            then: plan.then,
            previous: None,
            checking: None,
            shape: None,
            answer: None,
            failures: Vec::new(),
            taken_up: None,
            stop: watch::channel(false).0,
        };
        self.jobs.insert(op, job);
        self.feed(Event::Submitted(submission));
        Ok(submitted)
    }

    pub fn submit_own(&mut self, command: &str, plan: Plan<R>) -> Option<OpId> {
        match self.submit(Name::Core, command, "", Author::Core, plan) {
            Ok(Submitted::New(op) | Submitted::Known(op)) => Some(op),
            Err(_) => None,
        }
    }

    pub fn cancel(&mut self, op: OpId) {
        self.feed(Event::CancelAsked(op));
    }

    pub fn ready(&self) -> bool {
        self.service.is_some()
    }

    pub fn waits_for_gemma(&self) -> bool {
        matches!(
            &self.service,
            Some(ServiceConfig::Gemma(chosen)) if self.machines.gemma.serves.as_ref() != Some(chosen)
        )
    }

    pub fn evidence_mut(&mut self) -> &mut Evidence {
        Arc::make_mut(&mut self.evidence)
    }

    pub fn set_check(&mut self, name: &str, check: Option<KeyCheck>) {
        let checks = &mut self.evidence_mut().keys.checks;
        match check {
            Some(check) => {
                checks.insert(name.to_owned(), check);
            }
            None => {
                checks.remove(name);
            }
        }
    }

    pub fn survey(&mut self) -> Arc<Survey> {
        if let Some(survey) = &self.survey
            && Arc::ptr_eq(&survey.settings, &self.settings)
            && Arc::ptr_eq(&survey.evidence, &self.evidence)
        {
            return survey.clone();
        }
        let (settings, evidence) = (self.settings.clone(), self.evidence.clone());
        let availability = puripuly_view::inspect_availability(&settings, &settings, &evidence);
        let blocked = availability.clone().trusting(&settings, &evidence.keys);
        let survey = Arc::new(Survey {
            settings,
            evidence,
            availability,
            blocked,
        });
        self.survey = Some(survey.clone());
        survey
    }

    fn adopt(&mut self, settings: Arc<Settings>) {
        let account = Account::of(&settings.intent.translation.connection);
        let ready =
            account.is_some_and(|account| self.evidence.managed_key(account) == ManagedKey::Ready);
        if ready != self.evidence.accounts.managed {
            self.evidence_mut().accounts.managed = ready;
        }
        let target = &settings.intent.desktop_audio.capture_target;
        let moved = *target != self.settings.intent.desktop_audio.capture_target;
        self.settings = settings;
        if moved {
            self.list_loopback();
        }
    }

    pub fn held(&mut self) -> Held<'_> {
        let survey = self.survey();
        Held {
            settings: &self.settings,
            evidence: &self.evidence,
            running: self.running.as_deref(),
            placement: self.captions.draft.clone(),
            on_desktop: self.captions.effective == Some(captions::Target::Desktop),
            survey,
        }
    }
}

impl<R: Runtime> Shared<R> {
    pub fn new(begin: Begin, runtime: R) -> Arc<Self> {
        let launch = LaunchState {
            first_run: begin.first_run,
            founder_letter: false,
            update: None,
            star_prompt: false,
        };
        let schedule = Schedule::default();
        let mut core = Core {
            announced: schedule.revision(),
            schedule,
            operations: Operations::default(),
            jobs: HashMap::new(),
            effects: VecDeque::new(),
            settings: Arc::new(begin.settings),
            configured: None,
            running: None,
            translating: false,
            service: None,
            evidence: Arc::new(begin.evidence),
            extensions: Arc::new(begin.extensions),
            captions: captions::Status::default(),
            vrchat: vrchat::Status::default(),
            osc_disabled: false,
            dictionary: DictionaryState::default(),
            sound: Sound::default(),
            machines: Machines::default(),
            replaced: None,
            alerts: AlertLog::default(),
            notices: NoticeOrder::default(),
            launch,
            live: LiveSpeech::default(),
            history: History::default(),
            times: BTreeMap::new(),
            moved: BTreeMap::new(),
            redraw: false,
            events: EventLog::new(&begin.instance),
            sessions: Vec::new(),
            last_session: 0,
            placing: HashSet::new(),
            replies: Vec::new(),
            survey: None,
            shown: None,
            avatar: None,
        };
        core.list_loopback();
        Arc::new(Self {
            runtime,
            instance: begin.instance,
            attended: begin.attended,
            log_directory: begin.log_directory,
            extensions_directory: begin.extensions_directory,
            clock: Clock::default(),
            secrets: begin.secrets,
            published: begin.published,
            failures: begin.failures,
            settings_path: begin.settings_path,
            tokio: tokio::runtime::Handle::current(),
            core: Mutex::new(core),
            changed: Notify::new(),
            idle: watch::channel(true).0,
            waits_for_test: watch::channel(false).0,
            happened: watch::channel(0).0,
            stop_asked: watch::channel(false).0,
        })
    }

    fn lock(&self) -> MutexGuard<'_, Core<R>> {
        self.core
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn look<T>(&self, look: impl FnOnce(&mut Core<R>) -> T) -> T {
        look(&mut self.lock())
    }

    pub fn change<T>(self: &Arc<Self>, change: impl FnOnce(&mut Core<R>) -> T) -> T {
        let mut core = self.lock();
        let result = change(&mut core);
        while let Some(effect) = core.effects.pop_front() {
            self.carry_out(&mut core, effect);
        }
        let revision = core.schedule.revision();
        if revision != core.announced {
            core.announced = revision;
            core.events.publish(Happened::Settings { revision });
        }
        self.idle.send_if_modified(|idle| {
            let now = core.schedule.idle();
            std::mem::replace(idle, now) != now
        });
        self.waits_for_test.send_if_modified(|waits| {
            let now = core.sound.waits_for_test();
            std::mem::replace(waits, now) != now
        });
        let sequence = core.events.sequence();
        self.happened
            .send_if_modified(|seen| std::mem::replace(seen, sequence) != sequence);
        drop(core);
        self.changed.notify_one();
        result
    }

    pub fn spawn(&self, work: impl Future<Output = ()> + Send + 'static) {
        self.tokio.spawn(work);
    }

    fn carry_out(self: &Arc<Self>, core: &mut Core<R>, effect: Effect) {
        let (op, step) = match effect {
            Effect::Run(op) => {
                if let Some(now) = core.jobs.get_mut(&op).and_then(|job| job.now.take()) {
                    let answer = now(core);
                    if let Some(job) = core.jobs.get_mut(&op) {
                        job.answer = Some(answer);
                    }
                    let end = End::Completed;
                    core.feed(Event::Ended { op, end });
                    return;
                }
                (op, Step::Run)
            }
            Effect::StoreKey(op) => (op, Step::StoreKey),
            Effect::Save(op) => (op, Step::Save),
            Effect::RestoreKey(op) => (op, Step::RestoreKey),
            Effect::Activate(op) => (op, Step::Activate),
            Effect::Verify(op) => (op, Step::Verify),
            Effect::Stop(op) => {
                if let Some(job) = core.jobs.get(&op) {
                    job.stop.send_replace(true);
                }
                return;
            }
            Effect::Settle { op, verdict, saved } => {
                self.settle(core, op, verdict, saved);
                return;
            }
        };
        let shared = self.clone();
        self.tokio.spawn(async move {
            let work = shared.tokio.spawn(shared.clone().perform(op, step));
            let next = work.await.unwrap_or_else(|_| {
                log::error!("[Control] a step of a command ended unexpectedly");
                Next {
                    event: step.broken(op),
                    settings: None,
                }
            });
            shared.change(|core| {
                if let Some(settings) = next.settings {
                    core.adopt(settings);
                }
                core.feed(next.event);
            });
        });
    }

    async fn perform(self: Arc<Self>, op: OpId, step: Step) -> Next {
        let mut settings = None;
        let event = match step {
            Step::Run => self.act(op).await,
            Step::Verify => self.verify(op).await,
            Step::Activate => self.activate_for(op).await,
            Step::StoreKey => Event::KeyStored {
                op,
                key: self.store_key(op).await,
            },
            Step::RestoreKey => Event::KeyRestored {
                op,
                ok: self.restore_key(op).await,
            },
            Step::Save => {
                let (save, saved) = self.save(op).await;
                settings = saved;
                Event::Saved { op, save }
            }
        };
        Next { event, settings }
    }

    async fn until_stopped<T>(&self, op: OpId, work: impl Future<Output = T>) -> Option<T> {
        let mut stop = self.look(|core| Some(core.jobs.get(&op)?.stop.subscribe()))?;
        tokio::select! {
            biased;
            _ = stop.wait_for(|stop| *stop) => None,
            done = work => Some(done),
        }
    }

    async fn act(self: &Arc<Self>, op: OpId) -> Event {
        let act = self.look(|core| core.jobs.get_mut(&op)?.act.take());
        let Some(act) = act else {
            return Event::Ended {
                op,
                end: End::Failed,
            };
        };
        let end = match self.until_stopped(op, act(self.clone())).await {
            None => End::Stopped,
            Some(done) => {
                let end = if done.is_ok() {
                    End::Completed
                } else {
                    End::Failed
                };
                let (Ok(answer) | Err(answer)) = done;
                self.look(|core| {
                    if let Some(job) = core.jobs.get_mut(&op) {
                        job.answer = Some(answer);
                    }
                });
                end
            }
        };
        Event::Ended { op, end }
    }

    async fn verify(self: &Arc<Self>, op: OpId) -> Event {
        let (acts, taken_up) = self.look(|core| {
            core.jobs.get_mut(&op).map_or((false, None), |job| {
                (job.act.is_some(), job.taken_up.take())
            })
        });
        let act = async {
            if acts {
                self.act(op).await
            } else {
                let end = End::Completed;
                Event::Ended { op, end }
            }
        };
        let taken_up = async {
            match taken_up {
                Some(taken_up) => self.until_stopped(op, taken_up).await,
                None => Some(Vec::new()),
            }
        };
        let (acted, failures) = tokio::join!(act, taken_up);
        let Some(failures) = failures else {
            let end = End::Stopped;
            return Event::Ended { op, end };
        };
        let degraded = !failures.is_empty();
        self.look(|core| {
            if let Some(job) = core.jobs.get_mut(&op) {
                job.failures.extend(failures);
            }
        });
        match acted {
            Event::Ended {
                op,
                end: End::Completed,
            } if degraded => {
                let end = End::Degraded;
                Event::Ended { op, end }
            }
            acted => acted,
        }
    }

    async fn store_key(self: &Arc<Self>, op: OpId) -> KeyStore {
        let key = self.look(|core| core.jobs.get_mut(&op)?.key.take());
        let Some((name, value)) = key else {
            return KeyStore::Failed;
        };
        let same = self.secrets.get(&name).await.is_ok_and(|held| {
            held.as_ref().map(Secret::expose) == value.as_ref().map(Secret::expose)
        });
        let replaced = self.secrets.replace(&name, value).await;
        let (previous, failure) = match replaced {
            Ok(previous) => (Some(previous), None),
            Err(failure) => (None, Some(failure)),
        };
        let stored = previous.is_some();
        self.look(|core| {
            if let Some(job) = core.jobs.get_mut(&op) {
                job.previous = previous;
                job.failures.extend(failure);
                job.checking = Some(name.clone());
            }
        });
        self.refresh_key(&name).await;
        if !stored {
            return KeyStore::Failed;
        }
        self.change(|core| core.set_check(&name, None));
        if same {
            KeyStore::Unchanged
        } else {
            KeyStore::Changed
        }
    }

    async fn restore_key(self: &Arc<Self>, op: OpId) -> bool {
        let job = self.look(|core| {
            let job = core.jobs.get_mut(&op)?;
            Some((job.previous.take()?, job.checking.clone()?))
        });
        let Some((previous, name)) = job else {
            return false;
        };
        let restored = self.secrets.restore(previous).await;
        self.refresh_key(&name).await;
        match restored {
            Ok(()) => true,
            Err(failure) => {
                self.look(|core| {
                    if let Some(job) = core.jobs.get_mut(&op) {
                        job.failures.push(failure);
                    }
                });
                false
            }
        }
    }

    pub async fn refresh_key(self: &Arc<Self>, name: &str) {
        let found = self.secrets.presence([name.to_owned()]).await.remove(name);
        self.change(|core| {
            let stored = &mut core.evidence_mut().keys.stored;
            match found {
                Some(Ok(presence)) if presence.stored => {
                    stored.insert(name.to_owned(), Stored::Present);
                }
                Some(Err(_)) => {
                    stored.insert(name.to_owned(), Stored::Unreadable);
                }
                _ => {
                    stored.remove(name);
                }
            }
        });
    }

    async fn save(self: &Arc<Self>, op: OpId) -> (Save, Option<Arc<Settings>>) {
        let prepared = self.look(|core| {
            let edit = core.jobs.get_mut(&op)?.edit.take()?;
            let edited = edit(&core.held());
            let before = core.settings.clone();
            let job = core.jobs.get_mut(&op)?;
            match edited {
                Edited::Save(mut settings, shape) => {
                    keep_centre(&before, &mut settings);
                    job.shape = Some(shape);
                    Some((before, Arc::new(*settings)))
                }
                Edited::Answer(answer) => {
                    job.answer = Some(answer);
                    None
                }
            }
        });
        let Some((before, settings)) = prepared else {
            return (Save::Declined, None);
        };
        if *before == *settings {
            return (Save::Unchanged, None);
        }
        let (path, written) = (self.settings_path.clone(), settings.clone());
        let write = tokio::task::spawn_blocking(move || puripuly_settings::save(&path, &written));
        let failure = match write.await {
            Ok(Ok(())) => {
                let visible = project_settings(&before) != project_settings(&settings);
                self.look(|core| {
                    let job = core.jobs.get(&op);
                    if job.is_some_and(|job| job.then != Then::KeepPutBack) {
                        core.remember_replaced(&before, &settings);
                    }
                });
                return (Save::Done { visible }, Some(settings));
            }
            Ok(Err(error)) => error.failure(),
            Err(_) => internal("save"),
        };
        self.look(|core| {
            if let Some(job) = core.jobs.get_mut(&op) {
                job.failures.insert(0, failure);
            }
        });
        (Save::Failed, None)
    }

    async fn activate_for(self: &Arc<Self>, op: OpId) -> Event {
        let Some((then, renew, current)) = self.look(|core| {
            let job = core.jobs.get(&op)?;
            let renew = job
                .checking
                .as_ref()
                .is_some_and(|name| service::uses_key(&core.settings, &core.extensions, name));
            let current = core.running.as_ref().is_some_and(|running| {
                Arc::ptr_eq(running, &core.settings)
                    && job.checking.is_none()
                    && job.then == Then::Nothing
            });
            Some((job.then, renew, current))
        }) else {
            return Event::Ended {
                op,
                end: End::Failed,
            };
        };
        if current {
            let end = End::Completed;
            return Event::Ended { op, end };
        }
        let work = async {
            let configured = self.activate(renew).await;
            match then {
                Then::Nothing | Then::KeepPutBack => {}
                Then::Recentre => self.runtime.recentre_captions().await,
                Then::ApplyPlacement => {
                    let edit = captions::CalibrationEdit::Apply;
                    if let Ok(status) = self.runtime.calibrate(edit).await {
                        self.change(|core| {
                            core.captions = status;
                            core.placing.clear();
                        });
                    }
                }
            }
            configured
        };
        let end = match self.until_stopped(op, work).await {
            None => End::Stopped,
            Some(Configured { failures, taken_up }) => {
                let degraded = !failures.is_empty();
                self.look(|core| {
                    if let Some(job) = core.jobs.get_mut(&op) {
                        job.failures.extend(failures);
                        let switches = job.act.is_some() && job.checking.is_none();
                        job.taken_up = (!switches).then_some(taken_up);
                    }
                });
                if degraded {
                    End::Degraded
                } else {
                    End::Completed
                }
            }
        };
        Event::Ended { op, end }
    }

    pub async fn activate(self: &Arc<Self>, renew: bool) -> Configured {
        let (settings, before, translating) = self.look(|core| {
            (
                core.settings.clone(),
                core.configured.clone(),
                core.translating,
            )
        });
        let starts = before.is_none();
        if let Some(before) = &before {
            let target = |settings: &Settings| settings.intent.desktop_audio.capture_target.clone();
            if target(before) != target(&settings) {
                self.end_test(None);
            }
        }
        let gpus_moved = before
            .as_ref()
            .is_none_or(|before| machines::moves_gpus(before, &settings));
        let mut failures = Vec::new();
        if renew || before.is_none_or(|before| !service::same_service(&before, &settings)) {
            failures.extend(self.renew_service(&settings).await.err());
            if !starts && self.look(|core| !core.ready()) && failures.is_empty() {
                failures.push(service::untranslatable());
            }
        }
        let configuration = Configuration {
            settings: settings.clone(),
            translating,
        };
        let configured = self.runtime.configure(configuration).await;
        failures.extend(configured.failures);
        self.change(|core| {
            core.running = failures.is_empty().then(|| settings.clone());
            core.configured = Some(settings.clone());
        });
        if gpus_moved {
            self.look_for_gpus_if_needed(if starts { "startup" } else { "settings" });
        }
        let shared = self.clone();
        let taken_up = Box::pin(async move {
            let failures = configured.taken_up.await;
            if !failures.is_empty() {
                shared.change(|core| {
                    let latest = core.configured.as_ref();
                    if latest.is_some_and(|latest| Arc::ptr_eq(latest, &settings)) {
                        core.running = None;
                    }
                });
            }
            failures
        });
        Configured { failures, taken_up }
    }

    pub async fn renew_service(self: &Arc<Self>, settings: &Settings) -> Result<(), Failure> {
        let extensions = self.look(|core| core.extensions.clone());
        let resolved = service::resolve(settings, &self.secrets, &extensions).await;
        let (service, failure) = match resolved {
            Ok(service) => (Some(service), None),
            Err(service::Unusable::NotReady) => (None, None),
            Err(service::Unusable::Unreadable(failure)) => (None, Some(failure)),
        };
        if self.look(|core| core.service != service) {
            let used = self.runtime.use_service(service.clone()).await;
            self.change(|core| core.service = service.filter(|_| used.is_ok()));
            used?;
        }
        failure.map_or(Ok(()), Err)
    }

    fn settle(
        self: &Arc<Self>,
        core: &mut Core<R>,
        op: OpId,
        verdict: Verdict,
        saved: Option<u64>,
    ) {
        let Some(job) = core.jobs.remove(&op) else {
            return;
        };
        if let Some(name) = &job.checking
            && core
                .evidence
                .keys
                .checks
                .get(name)
                .is_some_and(|check| check.state == Verification::Verifying)
        {
            core.set_check(name, None);
        }
        let revision = core.schedule.revision();
        let Some(record) = core.operations.get(op) else {
            return;
        };
        let (id, quiet, command) = (record.id.clone(), record.quiet, record.command.clone());
        let request = match &record.name {
            Name::Client(id) | Name::Request(id) => Some(id.clone()),
            Name::Core => None,
        };
        let disposition = match verdict {
            Verdict::Degraded | Verdict::Applied => Disposition::Degraded,
            _ => Disposition::Failed,
        };
        let recorded: Vec<Diagnostic> = job
            .failures
            .iter()
            .map(|failure| {
                Diagnostic(self.failures.report_as(
                    failure,
                    &Circumstances {
                        disposition,
                        operation_id: Some(&id),
                        request_id: request.as_deref(),
                        ..Circumstances::default()
                    },
                ))
            })
            .collect();
        let committed = |commit: Commit<'_>| Answer::from(Outcome::committed(commit));
        let unsaved = || match recorded.first() {
            Some(failure) => committed(Commit::NotSaved(failure)),
            None => Outcome::new(Status::PersistenceFailed).into(),
        };
        let withdrawn = |status| match saved {
            Some(_) => Answer::from(Outcome::new(status)).with("saved", true),
            None => Outcome::new(status).into(),
        };
        let answer = match verdict {
            Verdict::Ran | Verdict::Declined | Verdict::Unverified => {
                job.answer.unwrap_or_else(|| self.broken(&command))
            }
            Verdict::Applied => committed(Commit::Applied),
            Verdict::Degraded => committed(Commit::Degraded(&recorded)),
            Verdict::Conflict => Outcome::revision_conflict(revision).into(),
            Verdict::KeyNotStored | Verdict::NotSaved { key_lost: false } => unsaved(),
            Verdict::NotSaved { key_lost: true } => unsaved().with("key_restored", false),
            Verdict::Cancelled => withdrawn(Status::Cancelled),
            Verdict::Interrupted if saved.is_some() => {
                Outcome::committed(Commit::Interrupted).into()
            }
            Verdict::Interrupted => withdrawn(Status::Interrupted),
        };
        let shaped = matches!(
            verdict,
            Verdict::Applied | Verdict::Degraded | Verdict::KeyNotStored | Verdict::NotSaved { .. }
        );
        let answer = match job.shape {
            Some(shape) if shaped => shape(answer),
            _ => answer,
        };
        let answer = match job.tell {
            Some(tell) => tell(answer, core),
            None => answer,
        };
        let applied = answer.outcome.status == Status::Applied && request.is_some();
        let answer = if applied && ["settings.apply", "provider.apply"].contains(&command.as_str())
        {
            self.observed(core, answer)
        } else {
            answer
        };
        let secret = answer.shown.result.is_some() && command == "credentials.reveal";
        let result = answer.shown.result.clone();
        if !quiet || saved.is_some() {
            let known = job.failures.first().map(|failure| failure.code.as_str());
            told(&command, &answer, known);
        }
        let Some(Ended {
            record,
            followers,
            waiters,
        }) = core.operations.finish(op, answer, revision)
        else {
            return;
        };
        for waiter in waiters {
            let _ = waiter.send(record.receipt(&self.instance));
        }
        if let Some(operation) = record.operation() {
            core.replies.extend(followers.into_iter().map(|session| {
                let finished = Finished {
                    id: operation.id.clone(),
                    operation: operation.clone(),
                    result: result.clone(),
                };
                (session, finished)
            }));
        }
        if !quiet && record.name != Name::Core {
            let receipt = record.receipt(&self.instance);
            core.events.publish(Happened::Operation {
                receipt: &receipt,
                revision,
            });
        }
        if secret {
            core.operations.forget_result(op);
        }
    }

    fn observed(&self, core: &Core<R>, answer: Answer) -> Answer {
        let captures =
            [Channel::Own, Channel::Peer].map(|channel| self.capture_status(core, channel));
        let [own, peer] = &captures;
        match puripuly_catalog::ineffective(&core.settings, (own, peer)) {
            Some(observation) => {
                let mut answer = answer.with("runtime_observation", observation);
                answer.outcome.status = Status::Degraded;
                answer
            }
            None => answer,
        }
    }

    fn broken(&self, command: &str) -> Answer {
        let recorded = Diagnostic(self.failures.report(&internal(command)));
        Answer::failed(&recorded, Message::new("operation.failed"))
    }

    pub async fn finished(&self, op: OpId) {
        if let Some(finished) = self.look(|core| core.operations.wait(op)) {
            let _ = finished.await;
        }
    }

    pub async fn close(self: &Arc<Self>) {
        self.change(|core| core.feed(Event::Frozen));
        let mut idle = self.idle.subscribe();
        if tokio::time::timeout(SETTLED_BY, idle.wait_for(|idle| *idle))
            .await
            .is_err()
        {
            self.failures.report(&late("drain"));
        }
        for part in Part::CLOSING_ORDER {
            match tokio::time::timeout(CLOSED_BY, self.runtime.close(part)).await {
                Ok(Ok(())) => {}
                Ok(Err(failure)) => {
                    self.failures.report(&failure);
                }
                Err(_) => {
                    self.failures.report(&late(part.as_str()));
                }
            }
        }
        self.publish();
    }
}

impl<R: Runtime> Core<R> {
    fn remember_replaced(&mut self, before: &Arc<Settings>, after: &Arc<Settings>) {
        let moved = [Channel::Own, Channel::Peer].into_iter().any(|channel| {
            self.sound.of(channel).wanted
                && machines::moves_local_recognition(before, after, channel)
        });
        if moved {
            self.replaced = Some(Replaced {
                before: before.clone(),
                after: after.clone(),
            });
        }
    }

    pub fn put_back_replaced(&mut self) {
        let Some(Replaced { before, after }) = self.replaced.take() else {
            return;
        };
        let plan = Plan::change(move |held| {
            let mut current = held.settings.to_json();
            put_back(&mut current, &after.to_json(), &before.to_json());
            let serde_json::Value::Object(current) = current else {
                unreachable!("settings are an object")
            };
            match Settings::from_json(&current) {
                Ok(settings) if settings != *held.settings => Edited::save(settings),
                _ => Edited::Answer(Answer::noop()),
            }
        })
        .then(Then::KeepPutBack);
        self.submit_own("settings.apply", plan);
    }
}

fn put_back(
    current: &mut serde_json::Value,
    after: &serde_json::Value,
    before: &serde_json::Value,
) {
    use serde_json::Value::Object;
    if let (Object(current), Object(after), Object(before)) = (&mut *current, after, before) {
        for (name, value) in current {
            if let (Some(after), Some(before)) = (after.get(name), before.get(name)) {
                put_back(value, after, before);
            }
        }
    } else if after != before && current == after {
        current.clone_from(before);
    }
}

fn told(command: &str, answer: &Answer, failure: Option<&str>) {
    let status = answer.outcome.status;
    let level = match status {
        Status::Applied | Status::Noop | Status::Cancelled | Status::Interrupted => {
            log::Level::Info
        }
        _ => log::Level::Warn,
    };
    let code = answer.shown.code.as_deref().or(failure);
    match code.filter(|_| status != Status::Applied) {
        Some(code) => log::log!(level, "[Control] {command} {} {code}", status.as_str()),
        None => log::log!(level, "[Control] {command} {}", status.as_str()),
    }
}

fn internal(operation: &str) -> Failure {
    Failure::new(
        "control",
        operation,
        "internal_error",
        FailureCategory::Internal,
    )
}

fn late(operation: &str) -> Failure {
    Failure::new(
        "control",
        operation,
        "shutdown_timeout",
        FailureCategory::Timeout,
    )
}

fn keep_centre(before: &Settings, after: &mut Settings) {
    let pixels = |settings: &Settings| {
        let size = settings.intent.overlay.desktop_flet.size_preset.as_str();
        captions::WindowSize::parse(size)
            .unwrap_or_default()
            .pixels()
    };
    let (old, new) = (pixels(before), pixels(after));
    let window = &mut after.intent.overlay.desktop_flet;
    if old == new || window.position != before.intent.overlay.desktop_flet.position {
        return;
    }
    let position = window
        .position
        .x
        .as_ref()
        .and_then(serde_json::Number::as_f64)
        .zip(
            window
                .position
                .y
                .as_ref()
                .and_then(serde_json::Number::as_f64),
        );
    if let Some((x, y)) = position {
        window.position.x = serde_json::Number::from_f64(x + (old.0 - new.0) / 2.0);
        window.position.y = serde_json::Number::from_f64(y + (old.1 - new.1) / 2.0);
    }
}
