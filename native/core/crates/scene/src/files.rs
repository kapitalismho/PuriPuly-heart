use std::fs::{self, DirEntry};
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use chrono::{Local, NaiveDateTime, TimeZone};

const NAME_AHEAD_S: f64 = 120.0;
const NAME_BEFORE_START_S: f64 = 5.0;
const CREATED_AROUND_START_S: f64 = 120.0;
const MODIFIED_BEFORE_START_S: f64 = 1.0;
const LIVE_S: f64 = 30.0;
const CREATION_SKEW_S: f64 = 0.001;
const NAME_TIME: &str = "%Y-%m-%d_%H-%M-%S";

#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub path: PathBuf,
    pub written: f64,
    pub created: f64,
    pub modified: f64,
}

pub fn log_directory() -> PathBuf {
    std::env::var_os("USERPROFILE")
        .filter(|profile| !profile.is_empty())
        .map(PathBuf::from)
        .or_else(std::env::home_dir)
        .unwrap_or_default()
        .join("AppData")
        .join("LocalLow")
        .join("VRChat")
        .join("VRChat")
}

pub fn seconds(time: SystemTime) -> f64 {
    time.duration_since(UNIX_EPOCH)
        .map_or(0.0, |since| since.as_secs_f64())
}

pub fn written(name: &str) -> Option<f64> {
    let stamp = name.strip_prefix("output_log_")?.strip_suffix(".txt")?;
    let moment = NaiveDateTime::parse_from_str(stamp, NAME_TIME).ok()?;
    if moment.format(NAME_TIME).to_string() != stamp {
        return None;
    }
    let seconds = Local.from_local_datetime(&moment).earliest()?.timestamp();
    (seconds > 0).then_some(seconds as f64)
}

fn logs(directory: &Path) -> io::Result<Vec<DirEntry>> {
    let entries = match fs::read_dir(directory) {
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        entries => entries?,
    };
    entries
        .filter(|entry| {
            entry.as_ref().map_or(true, |entry| {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                name.starts_with("output_log_") && name.ends_with(".txt")
            })
        })
        .collect()
}

fn found<T>(outcome: io::Result<T>) -> io::Result<Option<T>> {
    match outcome {
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        outcome => outcome.map(Some),
    }
}

pub fn paths(directory: &Path) -> io::Result<Vec<PathBuf>> {
    Ok(logs(directory)?.iter().map(DirEntry::path).collect())
}

pub fn newest(directory: &Path) -> io::Result<Option<PathBuf>> {
    let mut newest = None;
    for path in paths(directory)? {
        if let Some(metadata) = found(fs::metadata(&path))? {
            newest = newest.max(Some((metadata.modified()?, path)));
        }
    }
    Ok(newest.map(|(_, path)| path))
}

pub fn candidates(directory: &Path, started: f64) -> io::Result<Vec<Candidate>> {
    let earliest = started.floor() - NAME_BEFORE_START_S;
    let mut candidates = Vec::new();
    for entry in logs(directory)? {
        let Some(written) =
            written(&entry.file_name().to_string_lossy()).filter(|written| *written >= earliest)
        else {
            continue;
        };
        let path = entry.path();
        if let Some(metadata) = found(fs::metadata(&path))? {
            candidates.push(Candidate {
                path,
                written,
                created: seconds(metadata.created()?),
                modified: seconds(metadata.modified()?),
            });
        }
    }
    Ok(candidates)
}

pub fn current(candidate: &Candidate, now: f64) -> bool {
    candidate.written <= now + NAME_AHEAD_S
}

pub fn select(candidates: &[Candidate], started: f64, now: f64) -> Option<&Candidate> {
    let second = started.floor();
    let beside =
        |candidate: &Candidate| (candidate.created - started).abs() <= CREATED_AROUND_START_S;
    let newest = |fits: &dyn Fn(&Candidate) -> bool| {
        candidates
            .iter()
            .filter(|candidate| {
                current(candidate, now)
                    && candidate.written >= second - NAME_BEFORE_START_S
                    && (candidate.written >= second || beside(candidate))
                    && !(candidate.written == second
                        && candidate.created < started - CREATION_SKEW_S)
                    && candidate.modified >= started - MODIFIED_BEFORE_START_S
                    && fits(candidate)
            })
            .max_by(|left, right| {
                left.written
                    .total_cmp(&right.written)
                    .then(left.modified.total_cmp(&right.modified))
                    .then_with(|| left.path.file_name().cmp(&right.path.file_name()))
            })
    };
    newest(&|candidate| candidate.modified >= now - LIVE_S).or_else(|| newest(&beside))
}

impl Candidate {
    pub fn newer_than(&self, other: &Self) -> bool {
        (self.written, self.created, self.modified) > (other.written, other.created, other.modified)
    }
}
