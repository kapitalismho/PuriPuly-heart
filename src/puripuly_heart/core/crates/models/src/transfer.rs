use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use puripuly_network::{HttpClients, proxy_for};
use reqwest::header::{ACCEPT_ENCODING, CONTENT_LENGTH, CONTENT_RANGE, LOCATION, RANGE};
use reqwest::{Response, StatusCode, Url};
use sha2::{Digest, Sha256};
use tokio::runtime::Handle;

use crate::catalog::{Asset, Model};
use crate::place::hex;
use crate::problem::Problem;
use crate::work::Stop;

const REDIRECTS: usize = 8;
const TRIES: u32 = 5;
const WORTH_ANOTHER_TRY: u64 = 1 << 20;
const PIECE: usize = 1 << 20;

pub(crate) struct Wanted {
    pub path: PathBuf,
    pub bytes: u64,
    pub sha256: &'static str,
}

impl Wanted {
    pub fn of(folder: &Path, model: &Model) -> Vec<Self> {
        let wanted = |file: &Asset| Self {
            path: folder.join(file.path),
            bytes: file.bytes,
            sha256: file.sha256,
        };
        model.files.iter().map(wanted).collect()
    }

    fn part(&self) -> PathBuf {
        let mut part = self.path.as_os_str().to_owned();
        part.push(".partial");
        part.into()
    }

    pub fn held(&self) -> u64 {
        [&self.path, &self.part()]
            .into_iter()
            .find_map(|path| Some(fs::metadata(path).ok()?.len()))
            .unwrap_or_default()
            .min(self.bytes)
    }

    pub fn matches(&self, stop: &Stop) -> Result<bool, Problem> {
        if !fs::metadata(&self.path).is_ok_and(|found| found.len() == self.bytes) {
            return Ok(false);
        }
        let mut digest = Sha256::new();
        pour(&mut File::open(&self.path)?, stop, |piece| {
            digest.update(piece);
            Ok(())
        })?;
        Ok(hex(digest) == self.sha256)
    }

    pub fn is_here(&self, stop: &Stop) -> Result<bool, Problem> {
        if self.matches(stop)? {
            return Ok(true);
        }
        match fs::remove_file(&self.path) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error.into()),
            _ => Ok(false),
        }
    }
}

struct Part<'a> {
    wanted: &'a Wanted,
    file: File,
    digest: Sha256,
    length: u64,
    continued: bool,
}

impl<'a> Part<'a> {
    fn open(wanted: &'a Wanted, stop: &Stop) -> Result<Self, Problem> {
        if let Some(folder) = wanted.path.parent() {
            fs::create_dir_all(folder)?;
        }
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(wanted.part())?;
        let mut part = Self {
            wanted,
            file,
            digest: Sha256::new(),
            length: 0,
            continued: false,
        };
        if part.file.metadata()?.len() > wanted.bytes {
            part.start_over()?;
        }
        let digest = &mut part.digest;
        part.length = pour(&mut part.file, stop, |piece| {
            digest.update(piece);
            Ok(())
        })?;
        part.continued = part.length > 0;
        Ok(part)
    }

    fn start_over(&mut self) -> Result<(), Problem> {
        self.file.set_len(0)?;
        self.file.seek(SeekFrom::Start(0))?;
        self.digest = Sha256::new();
        self.length = 0;
        self.continued = false;
        Ok(())
    }

    fn append(&mut self, piece: &[u8]) -> Result<(), Problem> {
        if self.length + piece.len() as u64 > self.wanted.bytes {
            self.start_over()?;
            return Err(Problem::Size);
        }
        self.file.write_all(piece)?;
        self.digest.update(piece);
        self.length += piece.len() as u64;
        Ok(())
    }

    fn whole(&self) -> bool {
        self.length == self.wanted.bytes
    }

    fn matches(&self) -> bool {
        hex(self.digest.clone()) == self.wanted.sha256
    }

    fn keep(self) -> Result<(), Problem> {
        self.file.sync_all()?;
        drop(self.file);
        Ok(fs::rename(self.wanted.part(), &self.wanted.path)?)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Begins {
    WhereWeStopped,
    AtTheStart,
}

fn judge(response: &Response, from: u64, bytes: u64) -> Result<Begins, Problem> {
    let header = |name| response.headers().get(name)?.to_str().ok();
    let (begins, left) = match response.status() {
        StatusCode::PARTIAL_CONTENT => {
            let expected = format!("bytes {from}-{}/{bytes}", bytes - 1);
            if header(CONTENT_RANGE) != Some(expected.as_str()) {
                return Err(Problem::Range);
            }
            (Begins::WhereWeStopped, bytes - from)
        }
        StatusCode::OK => (Begins::AtTheStart, bytes),
        status if status.is_client_error() || status.is_server_error() => {
            return Err(Problem::Status(status.as_u16()));
        }
        _ => return Err(Problem::Range),
    };
    match header(CONTENT_LENGTH).map(str::parse) {
        Some(length) if length != Ok(left) => Err(Problem::Size),
        _ => Ok(begins),
    }
}

#[derive(Default)]
pub(crate) struct Patience {
    failed: u32,
    heard: bool,
}

impl Patience {
    pub fn after(&mut self, problem: &Problem, gained: u64) -> Option<Duration> {
        self.heard |= gained > 0;
        if gained >= WORTH_ANOTHER_TRY {
            self.failed = 0;
        }
        let passes = match problem {
            Problem::Silent | Problem::Broken => true,
            Problem::Connect(_) => self.heard,
            Problem::Status(status) => {
                matches!(status, 408 | 429 | 500 | 502 | 503 | 504)
            }
            _ => false,
        };
        self.failed += 1;
        (passes && self.failed < TRIES).then(|| Duration::from_secs(1 << (self.failed - 1)))
    }
}

pub(crate) struct Transfer<'a> {
    pub clients: &'a HttpClients,
    pub handle: &'a Handle,
    pub stop: &'a Stop,
    pub patience: Patience,
}

impl Transfer<'_> {
    pub fn fetch(&mut self, wanted: &Wanted, url: &str, held: &dyn Fn(u64)) -> Result<(), Problem> {
        let mut part = Part::open(wanted, self.stop)?;
        held(part.length);
        loop {
            let before = part.length;
            let result = if part.whole() {
                Ok(())
            } else {
                self.attempt(&mut part, url, held)
            };
            match result {
                Ok(()) if part.matches() => return part.keep(),
                Ok(()) => {
                    let continued = part.continued;
                    part.start_over()?;
                    if !continued {
                        return Err(Problem::Checksum);
                    }
                    log::warn!("[ModelDownload] the continued file is damaged, starting over");
                }
                Err(problem) => {
                    let gained = part.length.saturating_sub(before);
                    let Some(pause) = self.patience.after(&problem, gained) else {
                        return Err(problem);
                    };
                    log::info!(
                        "[ModelDownload] interrupted at={} cause={problem} again_in_s={}",
                        part.length,
                        pause.as_secs()
                    );
                    self.wait(tokio::time::sleep(pause))?;
                }
            }
        }
    }

    fn attempt(&self, part: &mut Part, url: &str, held: &dyn Fn(u64)) -> Result<(), Problem> {
        let mut response = self.open(url, part.length)?;
        if judge(&response, part.length, part.wanted.bytes)? == Begins::AtTheStart {
            part.start_over()?;
        }
        while let Some(piece) = self
            .wait(response.chunk())?
            .map_err(|error| Problem::transport(&error, false))?
        {
            part.append(&piece)?;
            held(part.length);
        }
        if part.whole() {
            Ok(())
        } else {
            Err(Problem::Broken)
        }
    }

    fn open(&self, url: &str, from: u64) -> Result<Response, Problem> {
        let client = self.clients.outside()?;
        let mut url: Url = url.parse().map_err(|_| Problem::Redirects)?;
        for _ in 0..REDIRECTS {
            let proxied = proxy_for(&url)?.is_some();
            let request = client
                .get(url.clone())
                .header(RANGE, format!("bytes={from}-"))
                .header(ACCEPT_ENCODING, "identity");
            let response = self
                .wait(request.send())?
                .map_err(|error| Problem::transport(&error, proxied))?;
            if !response.status().is_redirection() {
                return Ok(response);
            }
            let next = response.headers().get(LOCATION);
            url = follow(&url, next.and_then(|location| location.to_str().ok()))?;
        }
        Err(Problem::Redirects)
    }

    fn wait<T>(&self, work: impl Future<Output = T>) -> Result<T, Problem> {
        self.handle
            .block_on(self.stop.token.run_until_cancelled(work))
            .ok_or(Problem::Stopped)
    }
}

fn follow(url: &Url, location: Option<&str>) -> Result<Url, Problem> {
    let next = location
        .and_then(|location| url.join(location).ok())
        .ok_or(Problem::Redirects)?;
    if url.scheme() == "https" && next.scheme() != "https" {
        return Err(Problem::Unprotected);
    }
    Ok(next)
}

pub(crate) fn copy(
    from: &Path,
    wanted: &Wanted,
    stop: &Stop,
    held: &dyn Fn(u64),
) -> Result<(), Problem> {
    let mut part = Part::open(wanted, stop)?;
    part.start_over()?;
    pour(&mut File::open(from)?, stop, |piece| {
        part.append(piece)?;
        held(part.length);
        Ok(())
    })?;
    if !part.whole() {
        Err(Problem::Size)
    } else if part.matches() {
        part.keep()
    } else {
        Err(Problem::Checksum)
    }
}

pub(crate) fn pour(
    from: &mut impl Read,
    stop: &Stop,
    mut take: impl FnMut(&[u8]) -> Result<(), Problem>,
) -> Result<u64, Problem> {
    let mut piece = vec![0; PIECE];
    let mut poured = 0;
    loop {
        if stop.token.is_cancelled() {
            return Err(Problem::Stopped);
        }
        let count = from.read(&mut piece)?;
        if count == 0 {
            return Ok(poured);
        }
        take(&piece[..count])?;
        poured += count as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use puripuly_network::TransportError;

    #[test]
    fn a_source_is_asked_again_only_while_that_can_help() {
        let refused = Problem::Connect(TransportError::Network);
        let seconds = |patience: &mut Patience, problem: &Problem, gained| {
            patience.after(problem, gained).map(|pause| pause.as_secs())
        };

        let mut unreachable = Patience::default();
        assert_eq!(seconds(&mut unreachable, &refused, 0), None);

        let mut dead = Patience::default();
        let waits: Vec<_> = (0..5)
            .map(|_| seconds(&mut dead, &Problem::Status(503), 0))
            .collect();
        assert_eq!(waits, [Some(1), Some(2), Some(4), Some(8), None]);

        let mut lost = Patience::default();
        assert_eq!(seconds(&mut lost, &Problem::Broken, 1), Some(1));
        assert_eq!(seconds(&mut lost, &refused, 0), Some(2));
        assert_eq!(seconds(&mut lost, &Problem::Broken, 1 << 20), Some(1));

        for problem in [
            Problem::Status(404),
            Problem::Checksum,
            Problem::Size,
            Problem::Range,
            Problem::Unprotected,
            Problem::Full,
        ] {
            assert_eq!(seconds(&mut Patience::default(), &problem, 1 << 20), None);
        }
    }
    #[test]
    fn a_redirect_never_leaves_protection() {
        let from: Url = "https://hub.example/a/resolve/1/file".parse().unwrap();
        let to = |location| follow(&from, Some(location)).map(String::from);
        assert_eq!(to("/b/file").unwrap(), "https://hub.example/b/file");
        assert_eq!(
            to("https://cdn.example/f").unwrap(),
            "https://cdn.example/f"
        );
        assert!(matches!(
            to("http://cdn.example/f"),
            Err(Problem::Unprotected)
        ));
        assert!(matches!(follow(&from, None), Err(Problem::Redirects)));
    }
}
