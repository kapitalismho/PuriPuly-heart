use std::fs::{self, File, FileType};
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use log::{info, warn};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::catalog::{Asset, Item, Kind, Model, RETIRED, Retired, Runtime, Source};
use crate::machine::Found;
use crate::problem::Problem;
use crate::receipt;

const LOCK: &str = ".local-asr-provisioning.lock";
const TRANSFER: &str = ".hf-xet-transfer-";
const TRANSFER_NOTES: &str = ".hf-xet-";
const LEASE: &str = ".lease";
const RETIREMENT: &str = ".retirement-pending.json";
const FORGOTTEN: Duration = Duration::from_secs(7 * 24 * 60 * 60);
const SCANNED: Duration = Duration::from_secs(3);
const SCAN_PAUSE: Duration = Duration::from_millis(50);
const SHARING_VIOLATION: i32 = 32;

#[derive(Debug)]
pub(crate) struct Place {
    root: PathBuf,
    folder: &'static str,
    item: Item,
    read: Mutex<Option<(Vec<Stamp>, bool)>>,
}

type Stamp = (String, u64, SystemTime);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Seen {
    pub staged: bool,
    pub installed: bool,
    pub backup: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Move {
    SetAside,
    Adopt,
    DropBackup,
    Restore,
}

pub(crate) fn next_move(seen: Seen) -> Option<Move> {
    match seen {
        Seen {
            staged: true,
            installed: false,
            ..
        } => Some(Move::Adopt),
        Seen {
            staged: true,
            installed: true,
            backup: false,
        } => Some(Move::SetAside),
        Seen {
            installed: true,
            backup: true,
            ..
        } => Some(Move::DropBackup),
        Seen {
            staged: false,
            installed: false,
            backup: true,
        } => Some(Move::Restore),
        Seen {
            staged: false,
            backup: false,
            ..
        } => None,
    }
}

pub(crate) struct Lock(#[expect(dead_code, reason = "closing the file ends the lock")] File);

impl Lock {
    pub fn take(root: &Path) -> Result<Option<Self>, Problem> {
        refuse_links(root)?;
        fs::create_dir_all(root)?;
        let file = File::options()
            .read(true)
            .append(true)
            .create(true)
            .open(root.join(LOCK))?;
        match file.try_lock() {
            Ok(()) => {
                if file.metadata()?.len() == 0 {
                    io::Write::write_all(&mut &file, &[0])?;
                }
                Ok(Some(Self(file)))
            }
            Err(fs::TryLockError::WouldBlock) => Ok(None),
            Err(fs::TryLockError::Error(error)) => Err(error.into()),
        }
    }
}

impl Place {
    pub fn new(data: &Path, item: Item) -> Self {
        let (root, folder) = match item {
            Item::Model(model) => (data.join("models"), model.id),
            Item::Runtime(runtime) => (data.join(runtime.folder).join("cuda"), runtime.version),
        };
        Self {
            root: without_links(root),
            folder,
            item,
            read: Mutex::default(),
        }
    }

    pub fn item(&self) -> &Item {
        &self.item
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn installed(&self) -> PathBuf {
        self.root.join(self.folder)
    }

    pub fn staging(&self) -> PathBuf {
        match &self.item {
            Item::Model(model) => self.beside(&format!("staging-{}", token(model.files))),
            Item::Runtime(_) => self.root.join(".staging"),
        }
    }

    pub fn staged(&self) -> PathBuf {
        match &self.item {
            Item::Model(_) => self.staging(),
            Item::Runtime(_) => self.staging().join("whole"),
        }
    }

    pub fn backup(&self) -> PathBuf {
        self.beside("backup")
    }

    fn beside(&self, suffix: &str) -> PathBuf {
        self.root.join(format!("{}.{suffix}", self.folder))
    }

    pub fn files(&self) -> Vec<PathBuf> {
        let folder = self.installed();
        match &self.item {
            Item::Model(model) => model
                .files
                .iter()
                .map(|file| folder.join(file.path))
                .collect(),
            Item::Runtime(runtime) => vec![folder.join(runtime.entrypoint)],
        }
    }

    pub fn inspect(&self) -> Found {
        match &self.item {
            Item::Model(model) => inspect(&self.installed(), model),
            Item::Runtime(runtime) => self.inspect_runtime(runtime),
        }
    }

    fn inspect_runtime(&self, runtime: &Runtime) -> Found {
        let folder = self.installed();
        if !folder.is_dir() {
            return Found::Missing;
        }
        let mut read = self.read.lock().unwrap_or_else(PoisonError::into_inner);
        let Ok(stamps) = stamps(&folder) else {
            return Found::Invalid;
        };
        let known = read.as_ref().filter(|(before, _)| *before == stamps);
        let whole = match known {
            Some((_, whole)) => *whole,
            None => tree_sha256(&folder).is_ok_and(|tree| tree == runtime.tree_sha256),
        };
        *read = Some((stamps, whole));
        if whole { Found::Whole } else { Found::Invalid }
    }

    pub fn see(&self) -> Seen {
        let exists = |path: PathBuf| fs::symlink_metadata(path).is_ok();
        Seen {
            staged: match &self.item {
                Item::Model(model) => inspect(&self.staged(), model) == Found::Whole,
                Item::Runtime(_) => exists(self.staged()),
            },
            installed: exists(self.installed()),
            backup: exists(self.backup()),
        }
    }

    pub(crate) fn settle(&self) -> Result<(), Problem> {
        while let Some(step) = next_move(self.see()) {
            self.carry_out(step)?;
        }
        Ok(())
    }

    pub(crate) fn carry_out(&self, step: Move) -> Result<(), Problem> {
        let (installed, backup) = (self.installed(), self.backup());
        match step {
            Move::SetAside => {
                self.may_replace()?;
                fs::rename(installed, backup).map_err(in_use)
            }
            Move::Adopt => rename_new(&self.staged(), &installed),
            Move::DropBackup if self.holds_only_ours(&backup) => Ok(remove(&backup)?),
            Move::DropBackup => {
                let kept = self.beside(&format!("kept-{}", Uuid::new_v4().simple()));
                fs::rename(backup, kept).map_err(in_use)
            }
            Move::Restore => match fs::remove_dir(&backup) {
                Ok(()) => Ok(()),
                Err(_) => rename_new(&backup, &installed),
            },
        }
    }

    fn holds_only_ours(&self, folder: &Path) -> bool {
        let Item::Model(model) = &self.item else {
            return true;
        };
        let Kind::Speech { .. } = model.kind else {
            return true;
        };
        let names = model.files.iter().flat_map(|file| [file.path, file.remote]);
        let partial = names.clone().map(|name| format!("{name}.partial"));
        let notes = children(folder).map(|path| name(&path).into_owned());
        let known: Vec<_> = names
            .map(str::to_owned)
            .chain(partial)
            .chain([receipt::FILE.to_owned()])
            .chain(notes.filter(|name| name.starts_with(TRANSFER_NOTES)))
            .collect();
        only_known_files(folder, &known).is_ok()
    }

    pub(crate) fn may_replace(&self) -> Result<(), Problem> {
        let folder = self.installed();
        refuse_links(&folder)?;
        match &self.item {
            Item::Model(model) if matches!(model.kind, Kind::Speech { .. }) => {
                if fs::exists(&folder)? {
                    speech_folder_is_ours(&folder, model)?;
                }
                Ok(())
            }
            Item::Model(_) | Item::Runtime(_) => Ok(()),
        }
    }

    pub(crate) fn delete(&self) -> Result<(), Problem> {
        self.settle()?;
        self.may_replace()?;
        let doomed = self.beside(&format!("deleting-{}", Uuid::new_v4().simple()));
        match fs::rename(self.installed(), &doomed) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            result => {
                result.map_err(in_use)?;
                sweep(&doomed);
            }
        }
        sweep(&self.staging());
        Ok(())
    }

    pub(crate) fn forget_staging(&self) {
        sweep(&self.staging());
    }

    pub(crate) fn leftovers(&self) -> Vec<PathBuf> {
        let ours = self.staging();
        children(&self.root)
            .filter(|path| {
                let name = name(path);
                let Some(rest) = name
                    .strip_prefix(self.folder)
                    .and_then(|rest| rest.strip_prefix('.'))
                else {
                    return false;
                };
                let unused = if *path == ours {
                    forgotten(path)
                } else {
                    is_residue(rest)
                };
                unused && self.holds_only_ours(path)
            })
            .collect()
    }

    fn rescue(&self, leftovers: &mut Vec<PathBuf>) {
        let lost = matches!(
            self.see(),
            Seen {
                staged: false,
                installed: false,
                backup: false
            }
        );
        let backup = leftovers
            .iter()
            .position(|path| name(path).starts_with(&format!("{}.backup-", self.folder)));
        if let (true, Some(index)) = (lost, backup) {
            let found = leftovers.swap_remove(index);
            if let Err(error) = fs::rename(&found, self.backup()) {
                warn!("[ModelDownload] a set aside model stays aside: {error}");
            }
        }
    }
}

pub(crate) fn clean(root: &Path, places: &[&Place]) {
    let models = places
        .iter()
        .any(|place| matches!(place.item, Item::Model(_)));
    let leftovers = |place: &Place| place.leftovers();
    let retired = if models { retired(root) } else { Vec::new() };
    let transfers = transfers(root);
    let settled = places
        .iter()
        .all(|place| leftovers(place).is_empty() && next_move(place.see()).is_none());
    if settled && retired.is_empty() && transfers.is_empty() {
        return;
    }
    let _lock = match Lock::take(root) {
        Ok(Some(lock)) => lock,
        Ok(None) => return info!("[ModelDownload] cleanup waits: another program is at work"),
        Err(problem) => return warn!("[ModelDownload] cleanup is not possible: {problem}"),
    };
    for place in places {
        let mut found = leftovers(place);
        place.rescue(&mut found);
        for path in &found {
            sweep(path);
        }
        if let Err(problem) = place.settle() {
            warn!("[ModelDownload] {} stays as it is: {problem}", place.folder);
        }
    }
    for lease in transfers {
        let unused = File::options()
            .read(true)
            .write(true)
            .open(&lease)
            .is_ok_and(|file| file.try_lock().is_ok());
        if unused {
            sweep(&lease.with_extension(""));
            sweep(&lease);
        }
    }
    for path in &retired {
        info!("[ModelDownload] retired model={} removed", name(path));
        sweep(path);
    }
}

fn is_residue(rest: &str) -> bool {
    let token = |text: &str| {
        text.len() == 32
            && text
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    };
    let setup = |text: &str| {
        text.strip_prefix("is-").is_some_and(|text| {
            text.len() == 10
                && text
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'A'..=b'Z'))
        })
    };
    match rest.split_once('-') {
        Some(("staging", rest)) => token(rest) || setup(rest),
        Some(("deleting" | "backup", rest)) => token(rest),
        _ => false,
    }
}

fn forgotten(staging: &Path) -> bool {
    let touched = [staging.to_path_buf()]
        .into_iter()
        .chain(children(staging))
        .filter_map(|path| fs::metadata(path).ok()?.modified().ok())
        .max();
    touched
        .and_then(|touched| touched.elapsed().ok())
        .is_some_and(|age| age > FORGOTTEN)
}

fn transfers(root: &Path) -> Vec<PathBuf> {
    children(root)
        .filter(|path| {
            name(path)
                .strip_prefix(TRANSFER)
                .and_then(|rest| rest.strip_suffix(LEASE))
                .is_some_and(|token| is_residue(&format!("staging-{token}")))
        })
        .collect()
}

pub(crate) fn retired(root: &Path) -> Vec<PathBuf> {
    children(root)
        .filter(|path| {
            let name = name(path);
            RETIRED.iter().any(|model| {
                name.strip_prefix(model.id).is_some_and(|rest| {
                    if rest.is_empty() || rest == ".backup" {
                        return holds_retired(path, model);
                    }
                    let unused = rest.strip_prefix('.').is_some_and(|rest| {
                        is_residue(rest)
                            || rest
                                .strip_prefix("staging-")
                                .is_some_and(|source| Source::from_id(source).is_some())
                    });
                    unused && (model.engine.is_empty() || holds_retired(path, model))
                })
            })
        })
        .collect()
}

fn holds_retired(folder: &Path, model: &Retired) -> bool {
    let receipts = [receipt::FILE, RETIREMENT];
    let named = |engine: bool| {
        receipts.iter().any(|name| {
            fs::read(folder.join(name))
                .ok()
                .and_then(|bytes| {
                    let text = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes);
                    serde_json::from_slice::<serde_json::Value>(text).ok()
                })
                .is_some_and(|receipt| {
                    receipt["model_id"] == model.id
                        && (!engine
                            || receipt["manifest_version"] == 1
                                && receipt["engine"] == model.engine
                                && receipt["install_dirname"] == model.id)
                })
        })
    };
    if model.engine.is_empty() {
        return named(false)
            || model
                .files
                .iter()
                .any(|file| folder.join(file.path).is_file());
    }
    let files = model.files.iter().map(|file| file.path);
    let known: Vec<_> = files.chain(receipts).collect();
    only_known_files(folder, &known).is_ok()
        && (named(true) || model.files.iter().any(|file| is_file(folder, file, true)))
}

pub(crate) fn inspect(folder: &Path, model: &Model) -> Found {
    match receipt::read(folder) {
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            if folder.is_file() {
                Found::Invalid
            } else {
                Found::Missing
            }
        }
        Ok(Some(receipt))
            if receipt::names(&receipt, model)
                && model.files.iter().all(|file| is_file(folder, file, false)) =>
        {
            Found::Whole
        }
        Ok(_) | Err(_) => Found::Invalid,
    }
}

fn is_file(folder: &Path, asset: &Asset, read: bool) -> bool {
    let path = folder.join(asset.path);
    fs::metadata(&path).is_ok_and(|found| found.is_file() && found.len() == asset.bytes)
        && (!read || sha256(&path).is_ok_and(|digest| digest == asset.sha256))
}

fn speech_folder_is_ours(folder: &Path, model: &Model) -> Result<(), Problem> {
    let files = model.files.iter().map(|file| file.path);
    let known: Vec<_> = files.chain([receipt::FILE]).collect();
    only_known_files(folder, &known)?;
    let receipt = receipt::read(folder).ok().flatten();
    if let Some(receipt) = &receipt {
        if receipt::names_another(receipt, model) {
            return Err(Problem::Protected("the receipt names another model"));
        }
        if receipt::identifies(receipt, model) {
            return Ok(());
        }
    }
    if model.files.iter().all(|file| is_file(folder, file, true)) {
        Ok(())
    } else {
        Err(Problem::Protected("nothing shows that the folder is ours"))
    }
}

fn only_known_files(folder: &Path, known: &[impl AsRef<Path>]) -> Result<(), Problem> {
    visit(folder, &mut |path, kind| {
        let mut known = known.iter().map(AsRef::as_ref);
        let expected = if kind.is_dir() {
            known.any(|file| file.starts_with(path))
        } else {
            known.any(|file| file == path)
        };
        if kind.is_symlink() || !expected {
            return Err(Problem::Protected("the folder has files of its own"));
        }
        Ok(())
    })
}

fn visit(
    folder: &Path,
    each: &mut impl FnMut(&Path, FileType) -> Result<(), Problem>,
) -> Result<(), Problem> {
    let mut waiting = vec![PathBuf::new()];
    while let Some(inside) = waiting.pop() {
        for entry in fs::read_dir(folder.join(&inside))? {
            let entry = entry?;
            let (path, kind) = (inside.join(entry.file_name()), entry.file_type()?);
            each(&path, kind)?;
            if kind.is_dir() {
                waiting.push(path);
            }
        }
    }
    Ok(())
}

fn stamps(folder: &Path) -> Result<Vec<Stamp>, Problem> {
    let mut found = Vec::new();
    visit(folder, &mut |path, kind| {
        if kind.is_symlink() {
            return Err(Problem::Protected("a link"));
        }
        if !kind.is_dir() {
            let file = fs::metadata(folder.join(path))?;
            let parts: Vec<_> = path.iter().map(|part| part.to_string_lossy()).collect();
            found.push((parts.join("/"), file.len(), file.modified()?));
        }
        Ok(())
    })?;
    found.sort();
    Ok(found)
}

pub(crate) fn tree_sha256(folder: &Path) -> Result<String, Problem> {
    let mut tree = Sha256::new();
    for (path, ..) in stamps(folder)? {
        tree.update(format!("{}  {path}\n", sha256(&folder.join(&path))?));
    }
    Ok(hex(tree))
}

fn sha256(path: &Path) -> io::Result<String> {
    let mut digest = Sha256::new();
    let mut file = File::open(path)?;
    let mut piece = vec![0; 1 << 20];
    loop {
        match file.read(&mut piece)? {
            0 => return Ok(hex(digest)),
            count => digest.update(&piece[..count]),
        }
    }
}

pub(crate) fn hex(digest: Sha256) -> String {
    digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn token(files: &[Asset]) -> String {
    let mut digest = Sha256::new();
    for file in files {
        digest.update(file.sha256);
    }
    let mut token = hex(digest);
    token.truncate(32);
    token
}

pub(crate) fn refuse_links(path: &Path) -> Result<(), Problem> {
    let ancestors = path.ancestors().filter(|path| {
        path.components()
            .any(|part| matches!(part, Component::Normal(_)))
    });
    for folder in ancestors {
        match fs::symlink_metadata(folder) {
            Ok(found) if found.is_symlink() => {
                return Err(Problem::Protected("the path goes through a link"));
            }
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error.into()),
            _ => {}
        }
    }
    Ok(())
}

fn without_links(path: PathBuf) -> PathBuf {
    if refuse_links(&path).is_ok() {
        return path;
    }
    let real = path.ancestors().find_map(|folder| {
        let mut real = plain(fs::canonicalize(folder).ok()?);
        real.extend(path.strip_prefix(folder).ok()?.components());
        Some(real)
    });
    real.unwrap_or(path)
}

fn plain(path: PathBuf) -> PathBuf {
    let text = path.to_str().unwrap_or_default();
    if let Some(share) = text.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{share}").into()
    } else if let Some(local) = text.strip_prefix(r"\\?\") {
        local.into()
    } else {
        path
    }
}

fn rename_new(from: &Path, to: &Path) -> Result<(), Problem> {
    let started = Instant::now();
    loop {
        match fs::rename(from, to).map_err(in_use) {
            Err(Problem::InUse) if started.elapsed() < SCANNED => thread::sleep(SCAN_PAUSE),
            result => return result,
        }
    }
}

fn in_use(error: io::Error) -> Problem {
    if error.kind() == io::ErrorKind::PermissionDenied
        || error.raw_os_error() == Some(SHARING_VIOLATION)
    {
        Problem::InUse
    } else {
        error.into()
    }
}

fn remove(path: &Path) -> io::Result<()> {
    let result = match fs::symlink_metadata(path) {
        Ok(found) if found.is_dir() => fs::remove_dir_all(path),
        Ok(found) if found.is_symlink() => fs::remove_dir(path).or_else(|_| fs::remove_file(path)),
        Ok(_) => fs::remove_file(path),
        Err(error) => Err(error),
    };
    match result {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

pub(crate) fn sweep(path: &Path) {
    if let Err(error) = remove(path) {
        warn!("[ModelDownload] {} was left behind: {error}", name(path));
    }
}

fn children(folder: &Path) -> impl Iterator<Item = PathBuf> {
    fs::read_dir(folder)
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
}

fn name(path: &Path) -> std::borrow::Cow<'_, str> {
    path.file_name().unwrap_or_default().to_string_lossy()
}
