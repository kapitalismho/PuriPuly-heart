use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Storage::FileSystem::{BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle};

const CHUNK_BYTES: usize = 65_536;
const ANCHOR_BYTES: usize = 64;
const LONGEST_LINE_BYTES: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileId {
    volume: u32,
    index: u64,
}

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

fn identity(file: &File) -> io::Result<FileId> {
    let mut found = BY_HANDLE_FILE_INFORMATION::default();
    unsafe { GetFileInformationByHandle(HANDLE(file.as_raw_handle()), &mut found) }?;
    Ok(FileId {
        volume: found.dwVolumeSerialNumber,
        index: u64::from(found.nFileIndexHigh) << 32 | u64::from(found.nFileIndexLow),
    })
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
            file: identity(&file)?,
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
            || identity(&file)? != self.file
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
                file: identity(&file).ok()?,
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

    pub fn start(&self, path: &Path) -> u64 {
        let start = || {
            let seen = self.seen.get(path)?;
            let file = File::open(path).ok()?;
            let same =
                identity(&file).ok()? == seen.file && file.metadata().ok()?.len() >= seen.end;
            same.then_some(seen.end)
        };
        start().unwrap_or(0)
    }

    pub fn restart(&mut self, path: &Path) {
        if self.start(path) == 0 {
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
