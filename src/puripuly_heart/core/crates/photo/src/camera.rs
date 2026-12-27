use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs::DirEntry;
use std::io;
use std::os::windows::ffi::OsStringExt;
use std::path::{Component, Path, PathBuf, Prefix};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, LazyLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use puripuly_base::Clock;
use regex::Regex;
use uuid::Uuid;
use windows::Win32::System::Com::CoTaskMemFree;
use windows::Win32::UI::Shell::{FOLDERID_Pictures, KF_FLAG_DEFAULT, SHGetKnownFolderPath};

use crate::file::{FileId, Found, look};
use crate::folder::{Change, Folder, Waker};
use crate::machine::{Capture, OFFERED_FOR};

const LOOKS_AGAIN_AFTER: Duration = Duration::from_millis(50);
const LOOKS_FOR: Duration = Duration::from_secs(10);

static GIVEN_BY_VRCHAT: LazyLock<Regex> = LazyLock::new(|| {
    let name =
        r"(?i)^VRChat_(?:\d+x\d+_)?\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d\.\d{3}(?:_[a-z0-9-]+)*\.png$";
    Regex::new(name).expect("the pattern is fixed")
});

pub(crate) struct Watcher {
    waker: Waker,
    told: Sender<Told>,
}

enum Told {
    Named(PathBuf),
    Stop,
}

struct Camera {
    root: PathBuf,
    began: SystemTime,
    seen: HashMap<OsString, Seen>,
    named: Vec<(PathBuf, Instant)>,
    clock: Clock,
}

#[derive(Clone, Copy)]
struct Seen {
    id: Option<FileId>,
    before: bool,
}

pub(crate) fn pictures() -> PathBuf {
    let known = unsafe {
        SHGetKnownFolderPath(&FOLDERID_Pictures, KF_FLAG_DEFAULT, None).map(|path| {
            let known = OsString::from_wide(path.as_wide());
            CoTaskMemFree(Some(path.0.cast()));
            PathBuf::from(known)
        })
    };
    known
        .unwrap_or_else(|_| std::env::home_dir().unwrap_or_default().join("Pictures"))
        .join("VRChat")
}

impl Watcher {
    pub(crate) fn start(
        root: PathBuf,
        clock: Clock,
        found: impl Fn(Capture) + Send + 'static,
        lost: impl FnOnce(io::Error) + Send + 'static,
    ) -> io::Result<Self> {
        let began = SystemTime::now();
        let waker = Waker::new()?;
        let woken = waker.clone();
        let (told, orders) = mpsc::channel();
        thread::Builder::new()
            .name("photo-folder".to_owned())
            .spawn(move || {
                let root = resolved(&root);
                let mut camera = Camera {
                    began,
                    seen: HashMap::new(),
                    named: Vec::new(),
                    clock,
                    root,
                };
                let watched = Folder::watch(&camera.root, woken).and_then(|mut folder| {
                    camera.remember();
                    camera.run(&mut folder, &orders, &found)
                });
                if let Err(error) = watched {
                    lost(error);
                }
            })?;
        Ok(Self { waker, told })
    }

    pub(crate) fn named(&self, path: PathBuf) {
        if is_a_photo_here(&path) {
            self.tell(Told::Named(path));
        }
    }

    fn tell(&self, told: Told) {
        let _ = self.told.send(told);
        self.waker.wake();
    }
}

impl Drop for Watcher {
    fn drop(&mut self) {
        self.tell(Told::Stop);
    }
}

impl Camera {
    fn remember(&mut self) {
        for (path, past) in listed_below(&self.root) {
            let found = (!past).then(|| look(&path));
            if let Ok(found) = found.transpose() {
                let id = found.map(|found| found.id);
                self.seen.insert(name(&path), Seen { id, before: true });
            }
        }
    }

    fn run(
        &mut self,
        folder: &mut Folder,
        orders: &Receiver<Told>,
        tell: &impl Fn(Capture),
    ) -> io::Result<()> {
        loop {
            let within = (!self.named.is_empty()).then_some(LOOKS_AGAIN_AFTER);
            let changes = folder.wait(within)?;
            for order in orders.try_iter() {
                match order {
                    Told::Named(path) => {
                        if !self.named.iter().any(|(known, _)| *known == path) {
                            self.named.push((path, Instant::now()));
                        }
                    }
                    Told::Stop => return Ok(()),
                }
            }
            if let Some(capture) = self.newest(changes) {
                tell(capture);
            }
        }
    }

    fn newest(&mut self, changes: Vec<Change>) -> Option<Capture> {
        let mut found = HashMap::new();
        let mut created = HashSet::new();
        let mut rescanned = false;
        for change in changes {
            match change {
                Change::Everything => {
                    rescanned = true;
                    found.extend(pictures_below(&self.root));
                }
                Change::Created(path) if self.root.starts_with(&path) => {
                    created.insert(path);
                    found.extend(pictures_below(&self.root));
                }
                Change::Created(path) | Change::Changed(path)
                    if is_picture(&path) && path.starts_with(&self.root) =>
                {
                    if let Ok(seen) = look(&path) {
                        found.insert(path, seen);
                    }
                }
                Change::Created(path) if path.starts_with(&self.root) => {
                    found.extend(pictures_below(&path));
                    created.insert(path);
                }
                Change::Created(_) | Change::Changed(_) => {}
            }
        }
        self.named.retain(|(path, since)| {
            if since.elapsed() > LOOKS_FOR {
                return false;
            }
            let path = resolved(path);
            match look(&path) {
                Ok(seen) => {
                    found.insert(path, seen);
                    false
                }
                Err(_) => true,
            }
        });
        let fresh = found.into_iter().filter(|(path, found)| {
            found.is_file && {
                let made_again = path.ancestors().any(|above| created.contains(above))
                    || rescanned && found.created >= self.began;
                self.is_new(path, found, made_again)
            }
        });
        let fresh: Vec<_> = fresh.collect();
        let (path, found) = fresh
            .into_iter()
            .max_by(|(path, one), (other_path, other)| {
                (one.created, one.modified, path).cmp(&(other.created, other.modified, other_path))
            })?;
        Some(self.capture(path, &found))
    }

    fn is_new(&mut self, path: &Path, found: &Found, made_again: bool) -> bool {
        let now = Seen {
            id: Some(found.id),
            before: false,
        };
        let known = self.seen.insert(name(path), now);
        match known {
            Some(known)
                if known
                    .id
                    .map_or(found.created < self.began, |id| id == found.id) =>
            {
                let again = known.before && made_again;
                if known.before && !again {
                    self.seen.insert(name(path), known);
                }
                again
            }
            _ => true,
        }
    }

    fn capture(&self, path: PathBuf, found: &Found) -> Capture {
        let wall = SystemTime::now();
        let shutter = found.created.min(wall);
        let age = wall.duration_since(shutter).unwrap_or_default();
        let age = u64::try_from(age.as_millis()).unwrap_or(u64::MAX);
        let shutter = shutter.duration_since(UNIX_EPOCH).unwrap_or_default();
        Capture {
            photo: Uuid::new_v4(),
            path: Arc::from(path),
            id: found.id,
            length: found.length,
            shutter_unix_ms: u64::try_from(shutter.as_millis()).unwrap_or_default(),
            offered_until: self.clock.now().after(OFFERED_FOR.saturating_sub(age)),
        }
    }
}

fn resolved(folder: &Path) -> PathBuf {
    let existing = folder.ancestors().find_map(|above| {
        let missing = folder.strip_prefix(above).ok()?;
        Some((dunce::canonicalize(above).ok()?, missing))
    });
    match existing {
        Some((above, missing)) => above.components().chain(missing.components()).collect(),
        None => folder.to_path_buf(),
    }
}

pub(crate) fn is_a_photo_here(path: &Path) -> bool {
    let on_a_drive = matches!(
        path.components().next(),
        Some(Component::Prefix(prefix)) if matches!(prefix.kind(), Prefix::Disk(_))
    );
    let name = path.file_name().and_then(OsStr::to_str);
    on_a_drive && path.is_absolute() && name.is_some_and(|name| GIVEN_BY_VRCHAT.is_match(name))
}

fn name(path: &Path) -> OsString {
    path.as_os_str().to_ascii_lowercase()
}

fn is_picture(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case(OsStr::new("png")))
}

fn is_past(entry: &DirEntry) -> bool {
    let created = entry.metadata().and_then(|about| about.created());
    created.is_ok_and(|created| {
        created
            .elapsed()
            .is_ok_and(|age| age >= Duration::from_millis(OFFERED_FOR))
    })
}

fn pictures_below(folder: &Path) -> Vec<(PathBuf, Found)> {
    let recent = listed_below(folder).into_iter().filter(|(_, past)| !past);
    recent
        .filter_map(|(path, _)| look(&path).ok().map(|found| (path, found)))
        .collect()
}

fn listed_below(folder: &Path) -> Vec<(PathBuf, bool)> {
    let mut listed = Vec::new();
    let mut folders = vec![folder.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            let path = entry.path();
            match entry.file_type() {
                Ok(kind) if kind.is_dir() => folders.push(path),
                Ok(_) if is_picture(&path) => listed.push((path, is_past(&entry))),
                _ => {}
            }
        }
    }
    listed
}

#[cfg(test)]
mod tests {
    use std::fs::{File, FileTimes};
    use std::os::windows::fs::FileTimesExt;

    use super::*;

    #[test]
    fn an_old_photo_is_new_only_when_another_took_its_place() {
        let folder = tempfile::tempdir().unwrap();
        let root = resolved(folder.path());
        let path = root.join("VRChat_old.png");
        let make = |created| {
            let times = FileTimes::new().set_created(created);
            File::create(&path).unwrap().set_times(times).unwrap();
        };
        let mut camera = Camera {
            root,
            began: SystemTime::now(),
            seen: HashMap::new(),
            named: Vec::new(),
            clock: Clock::default(),
        };
        make(camera.began - Duration::from_millis(2 * OFFERED_FOR));
        camera.remember();
        assert!(camera.seen.values().all(|seen| seen.id.is_none()));
        for change in [Change::Changed, Change::Created] {
            assert!(camera.newest(vec![change(path.clone())]).is_none());
        }
        std::fs::remove_file(&path).unwrap();
        make(camera.began);
        assert!(camera.newest(vec![Change::Created(path)]).is_some());
    }
}
