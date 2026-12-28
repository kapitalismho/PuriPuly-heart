use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use puripuly_base::{Failure, paths};
use puripuly_network::HttpClients;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::{oneshot, watch};
use tokio::task::spawn_blocking;

use crate::catalog::{Catalog, Item, Package, Source};
use crate::machine::{
    Effect, End, Event, Found, Job, Machine, Partial, Refusal, Settled, Snapshot, Status,
};
use crate::place::{Lock, Place, clean};
use crate::problem::Problem;
use crate::work::{Stop, Work};

pub struct Setup {
    pub data: PathBuf,
    pub clients: HttpClients,
    pub locale: String,
    pub catalog: Catalog,
}

impl Setup {
    pub fn new(clients: HttpClients, locale: &str) -> Self {
        Self {
            data: paths::user_data(),
            clients,
            locale: locale.to_owned(),
            catalog: Catalog::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Installed {
    pub folder: PathBuf,
    pub files: Vec<PathBuf>,
}

#[derive(Debug)]
pub struct Release {
    pub package: Package,
    pub answer: oneshot::Sender<bool>,
}

type Places = Arc<BTreeMap<Package, Arc<Place>>>;
type Answer = Result<Result<(), Failure>, Refusal>;

enum Request {
    Ask(Event, oneshot::Sender<Answer>),
    Tell(Event),
    Locale(String),
    Close(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct ModelsHandle {
    requests: UnboundedSender<Request>,
    snapshot: watch::Receiver<Arc<Snapshot>>,
    places: Places,
}

pub fn start(setup: Setup) -> (ModelsHandle, UnboundedReceiver<Release>) {
    let places: Places = Arc::new(
        setup
            .catalog
            .items
            .iter()
            .map(|(package, item)| (*package, Arc::new(Place::new(&setup.data, *item))))
            .collect(),
    );
    let (requests, inbox) = mpsc::unbounded_channel();
    let (news, heard) = mpsc::unbounded_channel();
    let (releases, asked) = mpsc::unbounded_channel();
    let machine = Machine::new(places.keys().copied());
    let (snapshot, watching) = watch::channel(Arc::new(machine.snapshot()));
    let owner = Owner {
        machine,
        places: places.clone(),
        catalog: setup.catalog,
        clients: setup.clients,
        locale: setup.locale.into(),
        news,
        releases,
        snapshot,
        callers: BTreeMap::new(),
        refreshing: Vec::new(),
        running: BTreeMap::new(),
        closing: Vec::new(),
    };
    owner.look_around();
    tokio::spawn(owner.run(inbox, heard));
    let handle = ModelsHandle {
        requests,
        snapshot: watching,
        places,
    };
    (handle, asked)
}

impl ModelsHandle {
    pub fn watch(&self) -> watch::Receiver<Arc<Snapshot>> {
        self.snapshot.clone()
    }

    pub fn snapshot(&self) -> Arc<Snapshot> {
        self.snapshot.borrow().clone()
    }

    pub async fn installed(&self, package: Package) -> Option<Installed> {
        let place = self.places.get(&package)?.clone();
        let found = spawn_blocking(move || {
            (place.inspect() == Found::Whole).then(|| Installed {
                folder: place.installed(),
                files: place.files(),
            })
        });
        let found = found.await.ok().flatten();
        let status = self.snapshot.borrow().of(package).status;
        found.filter(|_| !matches!(status, Status::Invalid | Status::Deleting))
    }

    pub async fn obtain(&self, package: Package) -> Result<Installed, Failure> {
        if std::env::var_os("PURIPULY_TINY_ONLY").is_some() && !package.is_tinyasr() {
            return Err(Problem::NoSource.failure("download", package, None));
        }
        self.ask("download", package, Event::Obtain(package))
            .await?;
        let place = &self.places[&package];
        Ok(Installed {
            folder: place.installed(),
            files: place.files(),
        })
    }

    pub async fn download(&self, package: Package, source: Option<Source>) -> Result<(), Failure> {
        if std::env::var_os("PURIPULY_TINY_ONLY").is_some() && !package.is_tinyasr() {
            return Err(Problem::NoSource.failure("download", package, None));
        }
        if let (Some(source), Item::Model(model)) = (source, self.places[&package].item())
            && !model.offers(source)
        {
            return Err(Problem::NoSource.failure("download", package, None));
        }
        let event = Event::Work(package, Job::Fetch { source });
        self.ask("download", package, event).await
    }

    pub async fn import(&self, package: Package, folder: PathBuf) -> Result<(), Failure> {
        if !package.importable() {
            return Err(Problem::NoSource.failure("import", package, None));
        }
        let event = Event::Work(package, Job::Import { folder });
        self.ask("import", package, event).await
    }

    pub async fn delete(&self, package: Package) -> Result<(), Failure> {
        self.ask("remove", package, Event::Delete(package)).await
    }

    pub async fn cancel(&self, package: Package) -> bool {
        let answer = self.send(Event::Cancel(package)).await;
        !matches!(answer, None | Some(Err(_)))
    }

    pub fn pause(&self, package: Package) {
        let _ = self.requests.send(Request::Tell(Event::Pause(package)));
    }

    pub fn abandon(&self, package: Package) {
        let _ = self.requests.send(Request::Tell(Event::Abandon(package)));
    }

    pub fn damaged(&self, package: Package) {
        let _ = self.requests.send(Request::Tell(Event::Damaged(package)));
    }

    pub async fn refresh(&self) {
        let _ = self.send(Event::Refresh).await;
    }

    pub fn set_locale(&self, locale: &str) {
        let _ = self.requests.send(Request::Locale(locale.to_owned()));
    }

    pub async fn close(&self) {
        let (reply, answer) = oneshot::channel();
        if self.requests.send(Request::Close(reply)).is_ok() {
            let _ = answer.await;
        }
    }

    async fn send(&self, event: Event) -> Option<Answer> {
        let (reply, answer) = oneshot::channel();
        self.requests.send(Request::Ask(event, reply)).ok()?;
        answer.await.ok()
    }

    async fn ask(&self, operation: &str, package: Package, event: Event) -> Result<(), Failure> {
        match self.send(event).await {
            Some(Ok(result)) => result,
            Some(Err(_)) => Err(Problem::Busy.failure(operation, package, None)),
            None => Err(Problem::Stopped.failure(operation, package, None)),
        }
    }
}

struct Owner {
    machine: Machine,
    places: Places,
    catalog: Catalog,
    clients: HttpClients,
    locale: Arc<str>,
    news: UnboundedSender<Event>,
    releases: UnboundedSender<Release>,
    snapshot: watch::Sender<Arc<Snapshot>>,
    callers: BTreeMap<Package, Vec<oneshot::Sender<Answer>>>,
    refreshing: Vec<oneshot::Sender<Answer>>,
    running: BTreeMap<Package, Stop>,
    closing: Vec<oneshot::Sender<()>>,
}

impl Owner {
    async fn run(
        mut self,
        mut inbox: UnboundedReceiver<Request>,
        mut heard: UnboundedReceiver<Event>,
    ) {
        loop {
            tokio::select! {
                request = inbox.recv() => match request {
                    Some(Request::Ask(event, reply)) => self.ask(event, reply),
                    Some(Request::Tell(event)) => self.apply(event),
                    Some(Request::Locale(locale)) => self.locale = locale.into(),
                    Some(Request::Close(reply)) => {
                        self.closing.push(reply);
                        self.apply(Event::Close);
                    }
                    None if self.closing.is_empty() => {
                        self.apply(Event::Close);
                        self.closing.push(oneshot::channel().0);
                    }
                    None => while let Some(event) = heard.recv().await {
                        self.apply(event);
                        if self.machine.is_closed() {
                            break;
                        }
                    },
                },
                Some(event) = heard.recv() => self.apply(event),
            }
            if self.machine.is_closed() {
                for reply in self.closing {
                    let _ = reply.send(());
                }
                return;
            }
        }
    }

    fn look_around(&self) {
        let mut roots: BTreeMap<PathBuf, Vec<(Package, Arc<Place>)>> = BTreeMap::new();
        for (package, place) in self.places.iter() {
            roots
                .entry(place.root().to_owned())
                .or_default()
                .push((*package, place.clone()));
        }
        for (root, places) in roots {
            let news = self.news.clone();
            spawn_blocking(move || {
                let here: Vec<_> = places.iter().map(|(_, place)| &**place).collect();
                clean(&root, &here);
                for (package, place) in &places {
                    let _ = news.send(Event::Checked(*package, place.inspect()));
                }
            });
        }
    }

    fn ask(&mut self, event: Event, reply: oneshot::Sender<Answer>) {
        if let Err(refusal) = self.machine.accepts(&event) {
            let _ = reply.send(Err(refusal));
            return;
        }
        match &event {
            Event::Refresh => self.refreshing.push(reply),
            Event::Obtain(package) | Event::Work(package, _) | Event::Delete(package) => {
                self.callers.entry(*package).or_default().push(reply);
            }
            _ => {
                let _ = reply.send(Ok(Ok(())));
            }
        }
        self.apply(event);
    }

    fn apply(&mut self, event: Event) {
        if let Event::Ended(package, ..) = &event {
            self.running.remove(package);
        }
        for effect in self.machine.on_event(event) {
            self.carry_out(effect);
        }
        let now = self.machine.snapshot();
        self.snapshot.send_if_modified(|shown| {
            let changed = **shown != now;
            if changed {
                *shown = Arc::new(now);
            }
            changed
        });
        if !self.refreshing.is_empty() && !self.machine.checking() {
            for reply in self.refreshing.drain(..) {
                let _ = reply.send(Ok(Ok(())));
            }
        }
    }

    fn carry_out(&mut self, effect: Effect) {
        match effect {
            Effect::Check(package) => {
                self.on_disk(package, move |place| {
                    Event::Checked(package, place.inspect())
                });
            }
            Effect::Start(package, job) => self.begin(package, job),
            Effect::Stop(package, partial) => {
                if let Some(stop) = self.running.get(&package) {
                    stop.now(partial == Partial::Keep);
                }
            }
            Effect::AskRelease(package) => self.ask_release(package),
            Effect::Remove(package) => self.on_disk(package, move |place| {
                let result = match Lock::take(place.root()) {
                    Ok(Some(_lock)) => place.delete(),
                    Ok(None) => Err(Problem::Busy),
                    Err(problem) => Err(problem),
                };
                let result = result.map_err(|problem| problem.shared("remove", package));
                Event::Removed(package, place.inspect(), result)
            }),
            Effect::Settle(package, settled) => {
                let result = match settled {
                    Settled::Done => Ok(()),
                    Settled::Cancelled => Err(Problem::Stopped.failure("download", package, None)),
                    Settled::Failed(failure) => Err((*failure).clone()),
                };
                for caller in self.callers.remove(&package).unwrap_or_default() {
                    let _ = caller.send(Ok(result.clone()));
                }
            }
        }
    }

    fn on_disk(&self, package: Package, work: impl FnOnce(&Place) -> Event + Send + 'static) {
        let (place, news) = (self.places[&package].clone(), self.news.clone());
        spawn_blocking(move || {
            let _ = news.send(work(&place));
        });
    }

    fn begin(&mut self, package: Package, job: Job) {
        let stop = Stop::default();
        self.running.insert(package, stop.clone());
        let work = Work {
            package,
            place: self.places[&package].clone(),
            hubs: self.catalog.hubs.clone(),
            clients: self.clients.clone(),
            locale: self.locale.clone(),
            handle: tokio::runtime::Handle::current(),
            stop,
        };
        let news = self.news.clone();
        spawn_blocking(move || {
            let (found, result) = work.run(&job, &|step| {
                let _ = news.send(Event::Progress(package, step));
            });
            let operation = match job {
                Job::Fetch { .. } => "download",
                Job::Import { .. } => "import",
            };
            let end = match result {
                Ok(()) => End::Whole,
                Err(Problem::Stopped) => End::Stopped,
                Err(problem) => End::Failed(problem.shared(operation, package)),
            };
            let _ = news.send(Event::Ended(package, found, end));
        });
    }

    fn ask_release(&self, package: Package) {
        let (answer, released) = oneshot::channel();
        let asked = self.releases.send(Release { package, answer }).is_ok();
        let news = self.news.clone();
        tokio::spawn(async move {
            let free = !asked || released.await.unwrap_or(true);
            let answer = if free {
                Ok(())
            } else {
                Err(Problem::InUse.shared("remove", package))
            };
            let _ = news.send(Event::Released(package, answer));
        });
    }
}
