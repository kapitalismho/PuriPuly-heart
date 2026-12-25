use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use puripuly_base::FileId;

const CHUNK_BYTES: usize = 65_536;
const ANCHOR_BYTES: usize = 64;
const LONGEST_LINE_BYTES: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spot {
    pub file: FileId,
    pub end: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Followed {
    Read,
    Replaced,
}

pub struct Tail {
    path: PathBuf,
    file: FileId,
    offset: u64,
    pending: Vec<u8>,
    anchor: Vec<u8>,
    modified: SystemTime,
    owned: bool,
}

impl Tail {
    pub fn open(
        path: &Path,
        from: u64,
        holds: impl Fn(&File) -> bool,
        each: impl FnMut(&str, Spot),
    ) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut tail = Self {
            path: path.to_owned(),
            file: FileId::of(&file)?,
            offset: from,
            pending: Vec::new(),
            anchor: Vec::new(),
            modified: SystemTime::UNIX_EPOCH,
            owned: holds(&file),
        };
        tail.read(&mut file, each)?;
        Ok(tail)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn owned(&self) -> bool {
        self.owned
    }

    pub fn follow(
        &mut self,
        holds: impl Fn(&File) -> bool,
        each: impl FnMut(&str, Spot),
    ) -> io::Result<Followed> {
        let mut file = File::open(&self.path)?;
        let owned = holds(&file);
        let newly_owned = owned && !std::mem::replace(&mut self.owned, owned);
        let metadata = file.metadata()?;
        let length = metadata.len();
        if newly_owned
            || FileId::of(&file)? != self.file
            || length < self.offset
            || !self.continues(&mut file)?
            || length == self.offset && metadata.modified()? != self.modified
        {
            return Ok(Followed::Replaced);
        }
        if length > self.offset {
            self.read(&mut file, each)?;
        }
        Ok(Followed::Read)
    }

    fn continues(&self, file: &mut File) -> io::Result<bool> {
        let mut before = [0; ANCHOR_BYTES];
        let before = &mut before[..self.anchor.len()];
        file.seek(SeekFrom::Start(self.offset - before.len() as u64))?;
        file.read_exact(before)?;
        Ok(before == self.anchor)
    }

    fn read(&mut self, file: &mut File, mut each: impl FnMut(&str, Spot)) -> io::Result<()> {
        file.seek(SeekFrom::Start(self.offset))?;
        let mut chunk = vec![0; CHUNK_BYTES];
        loop {
            let length = file.read(&mut chunk)?;
            if length == 0 {
                break;
            }
            let fresh = &chunk[..length];
            self.anchor
                .extend_from_slice(&fresh[length.saturating_sub(ANCHOR_BYTES)..]);
            let old = self.anchor.len().saturating_sub(ANCHOR_BYTES);
            self.anchor.drain(..old);
            for part in fresh.split_inclusive(|byte| *byte == b'\n') {
                self.offset += part.len() as u64;
                let Some(end) = part.strip_suffix(b"\n") else {
                    self.keep(part);
                    continue;
                };
                let spot = Spot {
                    file: self.file,
                    end: self.offset,
                };
                if self.pending.is_empty() {
                    each(&text(end), spot);
                } else {
                    self.keep(end);
                    each(&text(&self.pending), spot);
                    self.pending.clear();
                }
            }
        }
        self.modified = file.metadata()?.modified()?;
        Ok(())
    }

    fn keep(&mut self, part: &[u8]) {
        if self.pending.len() < LONGEST_LINE_BYTES {
            self.pending.extend_from_slice(part);
        }
    }
}

fn text(line: &[u8]) -> std::borrow::Cow<'_, str> {
    String::from_utf8_lossy(line.strip_suffix(b"\r").unwrap_or(line))
}

pub struct Shutter {
    seen: HashMap<PathBuf, Spot>,
}

impl Shutter {
    pub fn from_now(logs: Vec<PathBuf>) -> Self {
        let end = |path: &Path| {
            let file = File::open(path).ok()?;
            Some(Spot {
                file: FileId::of(&file).ok()?,
                end: file.metadata().ok()?.len(),
            })
        };
        Self {
            seen: logs
                .into_iter()
                .filter_map(|path| end(&path).map(|spot| (path, spot)))
                .collect(),
        }
    }

    pub fn restart(&mut self, path: &Path) {
        let goes_on = |seen: &Spot| {
            let file = File::open(path)?;
            Ok::<_, io::Error>(
                FileId::of(&file)? == seen.file && file.metadata()?.len() >= seen.end,
            )
        };
        if let Some(seen) = self.seen.get(path)
            && !goes_on(seen).unwrap_or(false)
        {
            self.seen.remove(path);
        }
    }

    pub fn is_new(&mut self, path: &Path, spot: Spot) -> bool {
        match self.seen.get_mut(path) {
            Some(seen) if seen.file == spot.file && seen.end >= spot.end => false,
            Some(seen) => {
                *seen = spot;
                true
            }
            None => {
                self.seen.insert(path.to_owned(), spot);
                true
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs::OpenOptions;
    use std::io::Write;

    use super::*;

    struct Log {
        path: PathBuf,
        tail: Tail,
        lines: Vec<String>,
    }

    impl Log {
        fn new(folder: &Path, text: &str) -> Self {
            let path = folder.join("output_log.txt");
            std::fs::write(&path, text).unwrap();
            let mut lines = Vec::new();
            let each = |line: &str, _: Spot| lines.push(line.to_owned());
            let tail = Tail::open(&path, 0, |_| false, each).unwrap();
            Self { path, tail, lines }
        }

        fn follow(&mut self) -> (Followed, Vec<String>) {
            let each = |line: &str, _: Spot| self.lines.push(line.to_owned());
            let followed = self.tail.follow(|_| false, each).unwrap();
            (followed, std::mem::take(&mut self.lines))
        }
    }

    #[test]
    fn only_a_longer_log_goes_on() {
        let folder = tempfile::tempdir().unwrap();
        let mut log = Log::new(folder.path(), "first\nsecond\nparti");
        assert_eq!(std::mem::take(&mut log.lines), ["first", "second"]);
        assert_eq!(log.follow(), (Followed::Read, vec![]));
        let mut file = OpenOptions::new().append(true).open(&log.path).unwrap();
        file.write_all("al 가\nthird\n".as_bytes()).unwrap();
        drop(file);
        let more = ["partial 가", "third"].map(str::to_owned).to_vec();
        assert_eq!(log.follow(), (Followed::Read, more));

        let long = "a".repeat(128) + "\n";
        let changed = format!("{}b{}\n", "a".repeat(96), "a".repeat(31));
        for (before, after, later) in [
            ("line1\nline2\n", "NEWa\nNEWb\nNEWc\n!\n", 0),
            ("first\nsecond\n", "other\n", 0),
            ("aaaa\n", "bbbb\n", 5),
            (&long, &changed, 0),
            ("same\n", "same\n", 5),
        ] {
            let mut log = Log::new(folder.path(), before);
            let written = std::fs::metadata(&log.path).unwrap().modified().unwrap();
            log.lines.clear();
            std::fs::write(&log.path, after).unwrap();
            let file = File::options().write(true).open(&log.path).unwrap();
            file.set_modified(written + std::time::Duration::from_secs(later))
                .unwrap();
            assert_eq!(log.follow(), (Followed::Replaced, vec![]), "{after}");
        }

        let mut log = Log::new(folder.path(), "aaaa\n");
        log.lines.clear();
        let next = folder.path().join("next");
        std::fs::write(&next, "aaaa\nbbbb\n").unwrap();
        std::fs::rename(&next, &log.path).unwrap();
        assert_eq!(log.follow(), (Followed::Replaced, vec![]));
    }
}
