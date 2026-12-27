use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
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
use windows::Win32::Storage::FileSystem::{FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT};
use windows::Win32::System::Com::CoTaskMemFree;
use windows::Win32::UI::Shell::{FOLDERID_Pictures, KF_FLAG_DEFAULT, SHGetKnownFolderPath};

use crate::file::{FileId, Found, look};
use crate::folder::{Change, Folder, Waker, entries};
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
    id: FileId,
    during_start: bool,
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
        pictures_below(&self.root, self.began, |path, seen| {
            let mut key = path.into_os_string();
            key.make_ascii_lowercase();
            self.seen.insert(key, seen);
        });
    }

    fn rescan(&self, folder: &Path, found: &mut HashMap<PathBuf, Found>) {
        pictures_below(folder, self.began, |path, seen| {
            if let Some(known) = self.seen.get(&name(&path))
                && known.id == seen.id
                && !known.during_start
            {
                return;
            }
            if let Ok(photo) = look(&path) {
                found.insert(path, photo);
            }
        });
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
            let added = matches!(change, Change::Created(_));
            match change {
                Change::Everything => {
                    rescanned = true;
                    self.rescan(&self.root, &mut found);
                }
                Change::Created(path) if self.root.starts_with(&path) => {
                    created.insert(path);
                    self.rescan(&self.root, &mut found);
                }
                Change::Created(path) | Change::Changed(path)
                    if is_picture(&path) && path.starts_with(&self.root) =>
                {
                    if let Ok(seen) = look(&path) {
                        if added {
                            created.insert(path.clone());
                        }
                        found.insert(path, seen);
                    }
                }
                Change::Created(path) if path.starts_with(&self.root) => {
                    self.rescan(&path, &mut found);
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
                self.is_new(path, found.id, made_again)
            }
        });
        let (path, found) = fresh.max_by(|(path, one), (other_path, other)| {
            (one.created, one.modified, path).cmp(&(other.created, other.modified, other_path))
        })?;
        Some(self.capture(path, &found))
    }

    fn is_new(&mut self, path: &Path, id: FileId, made_again: bool) -> bool {
        let key = name(path);
        if let Some(known) = self.seen.get(&key)
            && known.id == id
            && !(known.during_start && made_again)
        {
            return false;
        }
        self.seen.insert(
            key,
            Seen {
                id,
                during_start: false,
            },
        );
        true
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

fn pictures_below(root: &Path, began: SystemTime, mut picture: impl FnMut(PathBuf, Seen)) {
    const NAME_SURROGATE: u32 = 0x2000_0000;
    const EPOCH_100NS: i64 = 116_444_736_000_000_000;
    let ticks = EPOCH_100NS
        + (began
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
            / 100) as i64;
    let inspect = |path: &Path| {
        let found = look(path).ok()?;
        Some(Seen {
            id: found.id,
            during_start: found.created >= began,
        })
    };
    let mut buffer = vec![0_u64; 8192];
    let mut folders = vec![root.to_path_buf()];
    while let Some(folder) = folders.pop() {
        let pending = folders.len();
        let indexed = entries(&folder, &mut buffer, |row, filename, id| {
            let filename = OsString::from_wide(filename);
            if filename == "." || filename == ".." {
                return;
            }
            let path = folder.join(filename);
            let link = row.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT.0 != 0
                && row.ReparsePointTag & NAME_SURROGATE != 0;
            if row.FileAttributes & FILE_ATTRIBUTE_DIRECTORY.0 != 0 {
                if !link {
                    folders.push(path);
                }
            } else if is_picture(&path) {
                let seen = if link || id.file == 0 {
                    let Some(seen) = inspect(&path) else { return };
                    seen
                } else {
                    Seen {
                        id,
                        during_start: row.CreationTime >= ticks,
                    }
                };
                picture(path, seen);
            }
        });
        if indexed.is_ok() {
            continue;
        }
        folders.truncate(pending);
        for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            let path = entry.path();
            match entry.file_type() {
                Ok(kind) if kind.is_dir() => folders.push(path),
                Ok(_) if is_picture(&path) => {
                    if let Some(seen) = inspect(&path) {
                        picture(path, seen);
                    }
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs::{File, FileTimes};
    use std::os::windows::fs::FileTimesExt;

    use super::*;

    #[test]
    fn directory_batches_preserve_file_identity_across_subfolders() {
        let folder = tempfile::tempdir().unwrap();
        let root = resolved(folder.path());
        let child = root.join("sub");
        std::fs::create_dir(&child).unwrap();
        let original = child.join("first.PNG");
        File::create(&original).unwrap();
        for i in 0..700 {
            std::fs::hard_link(&original, root.join(format!("VRChat_photo_{i:04}.png"))).unwrap();
        }
        let mut camera = Camera {
            root,
            began: SystemTime::now(),
            seen: HashMap::new(),
            named: Vec::new(),
            clock: Clock::default(),
        };
        camera.remember();
        let first = look(&original).unwrap();
        assert_eq!(camera.seen.len(), 701);
        assert!(camera.seen.values().all(|seen| seen.id == first.id));
        assert!(camera.newest(vec![Change::Everything]).is_none());
        std::fs::remove_file(&original).unwrap();
        File::create(&original).unwrap();
        let replacement = camera.newest(vec![Change::Everything]).unwrap();
        assert_eq!(replacement.id, look(&original).unwrap().id);
        assert_ne!(replacement.id, first.id);
        assert!(camera.newest(vec![Change::Everything]).is_none());
    }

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
        let old = File::options().write(true).open(&path).unwrap();
        old.set_times(FileTimes::new().set_created(camera.began))
            .unwrap();
        for change in [Change::Changed(path.clone()), Change::Everything] {
            assert!(camera.newest(vec![change]).is_none());
        }
        drop(old);
        std::fs::remove_file(&path).unwrap();
        make(camera.began);
        assert!(camera.newest(vec![Change::Created(path.clone())]).is_some());
        assert!(camera.newest(vec![Change::Changed(path.clone())]).is_none());

        camera.remember();
        assert!(camera.newest(vec![Change::Created(path.clone())]).is_some());
        assert!(camera.newest(vec![Change::Created(path)]).is_none());
    }
}
