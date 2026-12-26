use std::cell::Cell;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use log::{info, warn};
use puripuly_network::HttpClients;
use tokio::runtime::Handle;
use tokio_util::sync::CancellationToken;

use crate::catalog::{Hubs, Item, Model, Package, Runtime, Source};
use crate::machine::{Found, Job, Step};
use crate::place::{Lock, Place, sweep, tree_sha256};
use crate::problem::Problem;
use crate::receipt;
use crate::transfer::{Patience, Transfer, Wanted, copy};
use crate::unpack::unpack;

const SPARE_BYTES: u64 = 64 << 20;
const LOCK_PAUSE: Duration = Duration::from_millis(50);

#[derive(Clone, Debug, Default)]
pub(crate) struct Stop {
    pub token: CancellationToken,
    forget: Arc<AtomicBool>,
}

impl Stop {
    pub fn now(&self, keep: bool) {
        if !keep {
            self.forget.store(true, Ordering::Release);
        }
        self.token.cancel();
    }
}

pub(crate) struct Work {
    pub package: Package,
    pub place: Arc<Place>,
    pub hubs: Hubs,
    pub clients: HttpClients,
    pub locale: Arc<str>,
    pub handle: Handle,
    pub stop: Stop,
}

impl Work {
    pub fn run(&self, job: &Job, step: &dyn Fn(Step)) -> (Found, Result<(), Problem>) {
        let result = self.install(job, step);
        let forget = match &result {
            Ok(()) => false,
            Err(Problem::Stopped) => self.stop.forget.load(Ordering::Acquire),
            Err(Problem::Full | Problem::Archive(_)) => true,
            Err(_) => matches!(job, Job::Import { .. }),
        };
        if forget && matches!(Lock::take(self.place.root()), Ok(Some(_))) {
            self.place.forget_staging();
        }
        (self.place.inspect(), result)
    }

    fn install(&self, job: &Job, step: &dyn Fn(Step)) -> Result<(), Problem> {
        if let (Job::Import { folder }, Item::Model(model)) = (job, self.place.item()) {
            offered(folder, model)?;
        }
        let _lock = self.lock()?;
        self.place.settle()?;
        if self.is_whole()? {
            return Ok(());
        }
        self.place.may_replace()?;
        match (self.place.item(), job) {
            (Item::Model(model), Job::Fetch { source }) => self.fetch(model, *source, step)?,
            (Item::Model(model), Job::Import { folder }) => self.import(model, folder, step)?,
            (Item::Runtime(runtime), _) => self.prepare(runtime, step)?,
        }
        self.place.settle()?;
        if matches!(self.place.item(), Item::Runtime(_)) {
            self.place.forget_staging();
        }
        Ok(())
    }

    fn lock(&self) -> Result<Lock, Problem> {
        loop {
            if let Some(lock) = Lock::take(self.place.root())? {
                return Ok(lock);
            }
            self.handle
                .block_on(
                    self.stop
                        .token
                        .run_until_cancelled(tokio::time::sleep(LOCK_PAUSE)),
                )
                .ok_or(Problem::Stopped)?;
        }
    }

    fn is_whole(&self) -> Result<bool, Problem> {
        if self.place.inspect() != Found::Whole {
            return Ok(false);
        }
        let Item::Model(model) = self.place.item() else {
            return Ok(true);
        };
        for file in Wanted::of(&self.place.installed(), model) {
            if !file.matches(&self.stop)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn fetch(
        &self,
        model: &Model,
        chosen: Option<Source>,
        step: &dyn Fn(Step),
    ) -> Result<(), Problem> {
        let staging = self.place.staging();
        let files = Wanted::of(&staging, model);
        self.make_room(&files)?;
        let progress = Progress::new(&files, step);
        let mut here = Vec::new();
        for (index, file) in files.iter().enumerate() {
            here.push(file.is_here(&self.stop)?);
            progress.hold(index, file.held());
        }

        let mut causes = Vec::new();
        let mut last = None;
        for (attempt, source) in model.sources(chosen, &self.locale).into_iter().enumerate() {
            let named = format!("model={} source={}", model.id, source.as_str());
            info!("[ModelDownload] source_attempt {named}");
            let mut transfer = self.transfer();
            let result: Result<(), Problem> =
                files.iter().enumerate().try_for_each(|(index, file)| {
                    if !here[index] {
                        let url = self.hubs.url(model, &model.files[index], source);
                        transfer.fetch(file, &url, &|held| progress.hold(index, held))?;
                        here[index] = true;
                    }
                    Ok(())
                });
            match result {
                Ok(()) => {
                    info!("[ModelDownload] source_completed {named}");
                    return Ok(receipt::write(&staging, model, source)?);
                }
                Err(problem) if problem.blames_source() => {
                    warn!("[ModelDownload] source_failed {named} cause={problem}");
                    causes.push(
                        problem
                            .failure("download", self.package, Some(source))
                            .with("source_kind", source.kind())
                            .with("source_attempt", attempt + 1),
                    );
                    last = Some((problem, source));
                }
                Err(problem) => return Err(problem),
            }
        }
        Err(match last {
            Some((problem, source)) => Problem::Everywhere {
                last: Box::new(problem),
                from: Some(source),
                causes,
            },
            None => Problem::NoSource,
        })
    }

    fn import(&self, model: &Model, folder: &Path, step: &dyn Fn(Step)) -> Result<(), Problem> {
        self.place.forget_staging();
        let staging = self.place.staging();
        let files = Wanted::of(&staging, model);
        self.make_room(&files)?;
        let progress = Progress::new(&files, step);
        for (index, file) in files.iter().enumerate() {
            let from = folder.join(model.files[index].path);
            copy(&from, file, &self.stop, &|held| progress.hold(index, held))?;
        }
        Ok(receipt::write(&staging, model, Source::HuggingFace)?)
    }

    fn prepare(&self, runtime: &Runtime, step: &dyn Fn(Step)) -> Result<(), Problem> {
        let staging = self.place.staging();
        let files: Vec<_> = runtime
            .archives
            .iter()
            .enumerate()
            .map(|(index, archive)| Wanted {
                path: staging.join(index.to_string()),
                bytes: archive.bytes,
                sha256: archive.sha256,
            })
            .collect();
        self.make_room(&files)?;
        let progress = Progress::new(&files, step);
        for (index, file) in files.iter().enumerate() {
            if !file.is_here(&self.stop)? {
                let url = runtime.archives[index].url;
                info!("[ModelDownload] runtime={} archive={index}", runtime.folder);
                self.transfer()
                    .fetch(file, url, &|held| progress.hold(index, held))?;
            }
            progress.hold(index, file.bytes);
        }
        step(Step::Preparing);
        let unpacking = staging.join("unpacking");
        sweep(&unpacking);
        fs::create_dir_all(&unpacking)?;
        for (archive, file) in runtime.archives.iter().zip(&files) {
            unpack(&file.path, archive.unpack, &unpacking, &self.stop)?;
        }
        if tree_sha256(&unpacking)? != runtime.tree_sha256 {
            return Err(Problem::Archive("unexpected contents".to_owned()));
        }
        Ok(fs::rename(unpacking, self.place.staged())?)
    }

    fn transfer(&self) -> Transfer<'_> {
        Transfer {
            clients: &self.clients,
            handle: &self.handle,
            stop: &self.stop,
            patience: Patience::default(),
        }
    }

    fn make_room(&self, files: &[Wanted]) -> Result<(), Problem> {
        let missing: u64 = files.iter().map(|file| file.bytes - file.held()).sum();
        if fs4::available_space(self.place.root())? < missing + SPARE_BYTES {
            return Err(Problem::Full);
        }
        Ok(())
    }
}

fn offered(folder: &Path, model: &Model) -> Result<(), Problem> {
    let found: Vec<(PathBuf, u64)> = model
        .files
        .iter()
        .map(|file| (folder.join(file.path), file.bytes))
        .collect();
    for ((path, _), file) in found.iter().zip(model.files) {
        if !path.is_file() {
            return Err(Problem::MissingFile(file.path));
        }
    }
    for (path, bytes) in found {
        if fs::metadata(path)?.len() != bytes {
            return Err(Problem::Size);
        }
    }
    Ok(())
}

struct Progress<'a> {
    held: Vec<Cell<u64>>,
    total: u64,
    shown: Cell<Option<u8>>,
    step: &'a dyn Fn(Step),
}

impl<'a> Progress<'a> {
    fn new(files: &[Wanted], step: &'a dyn Fn(Step)) -> Self {
        Self {
            held: files.iter().map(|_| Cell::new(0)).collect(),
            total: files.iter().map(|file| file.bytes).sum(),
            shown: Cell::new(None),
            step,
        }
    }

    fn hold(&self, index: usize, bytes: u64) {
        self.held[index].set(bytes);
        let held: u64 = self.held.iter().map(Cell::get).sum();
        let percent = (held * 100 / self.total.max(1)).min(99) as u8;
        if self.shown.replace(Some(percent)) != Some(percent) {
            (self.step)(Step::Percent(percent));
        }
    }
}
