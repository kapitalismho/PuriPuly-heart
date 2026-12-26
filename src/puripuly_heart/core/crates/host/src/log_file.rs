use std::borrow::Cow;
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{self, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use log::Level;
use puripuly_base::Channel;
use serde_json::{Value, json};

use crate::redact;
use crate::wall::Stamp;

const FILE: &str = "puripuly_heart.log";
const OLDER_FILE: &str = "puripuly_heart.backup.log";
const SESSION: &str = "puripuly_heart.runtime.session";
const OWN: &str = "puripuly";
const LARGEST_FILE: u64 = 20 * 1024 * 1024;
const CAPACITY: usize = 2048;
const RESERVED: usize = 64;
const BATCH_AGE: Duration = Duration::from_secs(1);
const BATCH: usize = 128;
const STALLED: Duration = Duration::from_secs(2);
const LAST_FLUSH: Duration = Duration::from_secs(2);
const ROTATION_PAUSE: Duration = Duration::from_secs(60);

#[derive(Clone)]
pub struct Log {
    shared: Arc<Shared>,
}

struct Shared {
    file: PathBuf,
    queue: Mutex<Queue>,
    arrived: Condvar,
    drained: Condvar,
}

struct Queue {
    waiting: VecDeque<Entry>,
    writing: usize,
    closing: bool,
    flushing: bool,
    finished: bool,
    pending_since: Option<Instant>,
    progress: Instant,
    enqueued: u64,
    written: u64,
    dropped: u64,
    oversized: u64,
    failed: u64,
    write_failure: Option<String>,
    loss_failure: Option<String>,
}

struct Entry {
    at: Stamp,
    level: Level,
    name: Cow<'static, str>,
    text: String,
    console: Console,
    urgent: bool,
}

enum Console {
    Same,
    Summary(String),
    Hidden,
}

pub enum Spoken<'a> {
    Original {
        language: &'a str,
        text: Option<&'a str>,
    },
    Translation {
        language: &'a str,
        text: &'a str,
    },
}

pub struct ConversationLine<'a> {
    pub channel: Channel,
    pub origin: &'a str,
    pub spoken: Spoken<'a>,
    pub outcome: Option<&'a str>,
    pub cause: Option<&'a str>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Trouble {
    Write,
    Overflow,
}

fn os_error(panic: &str) -> Option<i32> {
    let (_, code) = panic
        .rsplit_once("Os { code: ")
        .or_else(|| panic.rsplit_once("(os error "))?;
    code.split([',', ')']).next()?.parse().ok()
}

impl Log {
    pub fn open(
        directory: &Path,
        trouble: impl Fn(Trouble, Option<i32>) -> String + Send + Sync + 'static,
    ) -> io::Result<Self> {
        std::fs::create_dir_all(directory)?;
        let log = Self {
            shared: Arc::new(Shared {
                file: directory.join(FILE),
                queue: Mutex::new(Queue {
                    waiting: VecDeque::new(),
                    writing: 0,
                    closing: false,
                    flushing: false,
                    finished: false,
                    pending_since: None,
                    progress: Instant::now(),
                    enqueued: 0,
                    written: 0,
                    dropped: 0,
                    oversized: 0,
                    failed: 0,
                    write_failure: None,
                    loss_failure: None,
                }),
                arrived: Condvar::new(),
                drained: Condvar::new(),
            }),
        };
        let (console, lines) = std::sync::mpsc::sync_channel::<String>(CAPACITY);
        std::thread::Builder::new()
            .name("log-console".to_owned())
            .spawn(move || {
                for line in lines {
                    let _ = io::stderr().write_all(line.as_bytes());
                }
            })?;
        let shared = log.shared.clone();
        std::thread::Builder::new()
            .name("log-file".to_owned())
            .spawn(move || shared.write_until_closed(&console, trouble))?;
        Ok(log)
    }

    pub(crate) fn install(&self) {
        if log::set_boxed_logger(Box::new(self.clone())).is_ok() {
            log::set_max_level(log::LevelFilter::Info);
            let log = self.clone();
            std::panic::set_hook(Box::new(move |panic| {
                let code = panic.payload_as_str().and_then(os_error);
                let code = code.map_or_else(|| "none".to_owned(), |code| code.to_string());
                match panic.location() {
                    Some(at) => log::error!(
                        "[Lifecycle] panicked at={}:{} os_error={code}",
                        at.file(),
                        at.line()
                    ),
                    None => log::error!("[Lifecycle] panicked os_error={code}"),
                }
                log.flush();
            }));
        }
    }

    pub fn path(&self) -> &Path {
        &self.shared.file
    }

    pub fn directory(&self) -> &Path {
        self.shared.file.parent().unwrap_or(Path::new(""))
    }

    pub fn conversation(&self, line: &ConversationLine<'_>) {
        let channel = match line.channel {
            Channel::Own => "Self",
            Channel::Peer => "Peer",
        };
        let origin = line.origin;
        let mut hidden = false;
        let mut quoted = |text: &str| {
            let safe = redact::conversation(text);
            hidden |= safe.changed;
            Value::from(safe.text).to_string()
        };
        let mut text = match line.spoken {
            Spoken::Translation { language, text } => format!(
                "[Conversation] {channel} · {origin} → {language} · Translation {}",
                quoted(text)
            ),
            Spoken::Original { language, text } => {
                let original = text
                    .map(|text| format!(" · Original {}", quoted(text)))
                    .unwrap_or_default();
                format!("[Conversation] {channel} · {origin} · Original ({language}){original}")
            }
        };
        for (label, value) in [("Outcome", line.outcome), ("Cause", line.cause)] {
            if let Some(value) = value {
                text.push_str(&format!(" · {label} {}", value.replace('_', " ")));
            }
        }
        if hidden {
            text.push_str(" · Content redacted");
        }
        self.session(Level::Info, text, Console::Same);
    }

    pub fn voice_command(&self, heard: Option<&str>, facts: &str) {
        let heard = Value::from(heard.map(|heard| redact::conversation(heard).text));
        let text = format!("[VoiceCommand] heard={heard} {facts}");
        self.session(Level::Info, text, Console::Same);
    }

    pub fn request_context<'a>(&self, turn: &str, texts: impl IntoIterator<Item = &'a str>) {
        let safe: Vec<_> = texts.into_iter().map(redact::conversation).collect();
        let mut line = format!("[Context] utterance_id={turn} context_count={}", safe.len());
        if !safe.is_empty() {
            let quoted: Vec<_> = safe
                .iter()
                .map(|safe| Value::from(safe.text.as_str()).to_string())
                .collect();
            line.push_str(&format!(" texts=[{}]", quoted.join(", ")));
        }
        if safe.iter().any(|safe| safe.changed) {
            line.push_str(" Content redacted");
        }
        self.session(Level::Info, line, Console::Hidden);
    }

    pub(crate) fn failure(&self, level: Level, record: &str, summary: String) {
        self.session(
            level,
            format!("[Failure] {record}"),
            Console::Summary(summary),
        );
    }

    fn session(&self, level: Level, text: String, console: Console) {
        self.shared.admit(Entry {
            at: Stamp::local(),
            level,
            name: Cow::Borrowed(SESSION),
            text,
            console,
            urgent: level <= Level::Warn,
        });
    }

    pub fn flush(&self) {
        let mut queue = self.shared.queue();
        let wanted = queue.enqueued;
        queue.flushing = queue.pending() > 0;
        self.shared.arrived.notify_all();
        let _ = self
            .shared
            .drained
            .wait_timeout_while(queue, LAST_FLUSH, |queue| {
                queue.enqueued - (queue.pending() as u64) < wanted && !queue.finished
            });
    }

    pub(crate) fn close(&self) {
        let mut queue = self.shared.queue();
        queue.closing = true;
        self.shared.arrived.notify_all();
        let _ = self
            .shared
            .drained
            .wait_timeout_while(queue, LAST_FLUSH, |queue| !queue.finished);
    }

    pub(crate) fn health(&self) -> Value {
        let queue = self.shared.queue();
        let pending = queue.pending();
        let progress = queue.progress.elapsed();
        let waiting = queue.pending_since.map(|since| since.elapsed());
        let availability = if queue.finished {
            "closed"
        } else if queue.closing {
            "closing"
        } else if queue.failed > 0 {
            "failed"
        } else if waiting.is_some_and(|waiting| waiting.min(progress) >= STALLED) {
            "stalled"
        } else if pending > 0 {
            "pending"
        } else {
            "active"
        };
        let persistence = if queue.failed > 0 || queue.dropped > 0 {
            "incomplete"
        } else if pending > 0 {
            "pending"
        } else {
            "written_not_durable"
        };
        json!({
            "availability": availability,
            "queue_capacity": CAPACITY,
            "queue_pending": pending,
            "enqueued_records": queue.enqueued,
            "written_records": queue.written,
            "delivery_failures": queue.failed,
            "dropped_records": queue.dropped,
            "oversized_rejected": queue.oversized,
            "writer_alive": !queue.finished,
            "shutdown_complete": queue.finished,
            "shutdown_attempt_complete": queue.finished,
            "cleanup_failures": 0,
            "last_progress_age_ms": progress.as_millis() as u64,
            "pending_episode_age_ms": waiting.map(|waiting| waiting.as_millis() as u64),
            "delivery_diagnostic_id": queue.write_failure,
            "loss_diagnostic_id": queue.loss_failure,
            "failure_notification_failures": 0,
            "persistence": persistence,
            "durable": false,
        })
    }
}

impl log::Log for Log {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= Level::Info
            && (metadata.target().starts_with(OWN) || metadata.level() <= Level::Warn)
    }

    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let message = record.args().to_string();
        let text = if record.target().starts_with(OWN) {
            redact::secrets(&message).replace(['\r', '\n'], " ")
        } else {
            format!(
                "[Logging] untrusted_record_redacted level={} logger={} message_len={}",
                level_name(record.level()),
                record.target(),
                message.chars().count()
            )
        };
        self.shared.admit(Entry {
            at: Stamp::local(),
            level: record.level(),
            name: Cow::Owned(record.target().to_owned()),
            text,
            console: Console::Same,
            urgent: record.level() <= Level::Warn,
        });
    }

    fn flush(&self) {
        Log::flush(self);
    }
}

fn level_name(level: Level) -> &'static str {
    match level {
        Level::Error => "ERROR",
        Level::Warn => "WARNING",
        Level::Info => "INFO",
        Level::Debug | Level::Trace => "DEBUG",
    }
}

impl Queue {
    fn pending(&self) -> usize {
        self.waiting.len() + self.writing
    }
}

impl Shared {
    fn queue(&self) -> MutexGuard<'_, Queue> {
        self.queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn admit(&self, entry: Entry) {
        let mut queue = self.queue();
        if queue.closing {
            queue.dropped += 1;
            return;
        }
        if entry.text.len() as u64 >= LARGEST_FILE {
            queue.oversized += 1;
            return;
        }
        let limit = if entry.urgent {
            CAPACITY
        } else {
            CAPACITY - RESERVED
        };
        if queue.waiting.len() >= limit {
            queue.dropped += 1;
            let ordinary = queue.waiting.iter().position(|waiting| !waiting.urgent);
            match ordinary.filter(|_| entry.urgent) {
                Some(index) => {
                    queue.waiting.remove(index);
                }
                None => return,
            }
        }
        if queue.pending() == 0 {
            queue.pending_since = Some(Instant::now());
        }
        let wake = entry.urgent || queue.waiting.is_empty() || queue.waiting.len() + 1 >= BATCH;
        queue.enqueued += 1;
        queue.waiting.push_back(entry);
        if wake {
            self.arrived.notify_all();
        }
    }

    fn next_batch(&self) -> Option<Vec<Entry>> {
        let queue = self.queue();
        let mut queue = self
            .arrived
            .wait_while(queue, |queue| queue.waiting.is_empty() && !queue.closing)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if queue.waiting.is_empty() {
            return None;
        }
        let deadline = Instant::now() + BATCH_AGE;
        while !queue.closing
            && !queue.flushing
            && queue.waiting.len() < BATCH
            && !queue.waiting.iter().any(|entry| entry.urgent)
        {
            let left = deadline.saturating_duration_since(Instant::now());
            let (held, timeout) = self
                .arrived
                .wait_timeout(queue, left)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            queue = held;
            if timeout.timed_out() {
                break;
            }
        }
        let batch: Vec<_> = queue.waiting.drain(..).collect();
        queue.writing = batch.len();
        queue.flushing = false;
        Some(batch)
    }

    fn write_until_closed(
        &self,
        console: &std::sync::mpsc::SyncSender<String>,
        trouble: impl Fn(Trouble, Option<i32>) -> String,
    ) {
        let mut rotation = Rotation {
            blocked_until: None,
        };
        while let Some(batch) = self.next_batch() {
            for entry in &batch {
                let text = match &entry.console {
                    Console::Same => &entry.text,
                    Console::Summary(summary) => summary,
                    Console::Hidden => continue,
                };
                let time = entry.at.time_of_day();
                let level = level_name(entry.level);
                let _ = console.try_send(format!("{time} [{level}] {}: {text}\n", entry.name));
            }
            let outcome = rotation.append(&self.file, &batch);
            let (report_write, report_loss) = {
                let mut queue = self.queue();
                let count = std::mem::take(&mut queue.writing) as u64;
                match outcome {
                    Ok(()) => {
                        queue.written += count;
                        queue.progress = Instant::now();
                    }
                    Err(_) => queue.failed += count,
                }
                queue.pending_since = (queue.pending() > 0).then(Instant::now);
                (
                    outcome.err().filter(|_| queue.write_failure.is_none()),
                    queue.dropped > 0 && !queue.closing && queue.loss_failure.is_none(),
                )
            };
            if let Some(error) = report_write {
                let id = trouble(Trouble::Write, error.raw_os_error());
                self.queue().write_failure = Some(id);
            }
            if report_loss {
                let id = trouble(Trouble::Overflow, None);
                self.queue().loss_failure = Some(id);
            }
            self.drained.notify_all();
        }
        self.queue().finished = true;
        self.drained.notify_all();
    }
}

struct Rotation {
    blocked_until: Option<Instant>,
}

impl Rotation {
    fn append(&mut self, path: &Path, batch: &[Entry]) -> io::Result<()> {
        let mut file = open(path)?;
        let mut size = file.seek(io::SeekFrom::End(0))?;
        let mut pending = String::new();
        for entry in batch {
            let start = pending.len();
            pending.push_str(&format!(
                "{} [{}] pid={} {}: {}\r\n",
                entry.at,
                level_name(entry.level),
                std::process::id(),
                entry.name,
                entry.text
            ));
            let total = size + pending.len() as u64;
            if total > LARGEST_FILE && size + start as u64 > 0 && self.may_rotate() {
                file.write_all(&pending.as_bytes()[..start])?;
                pending.drain(..start);
                drop(file);
                match std::fs::rename(path, path.with_file_name(OLDER_FILE)) {
                    Ok(()) => size = 0,
                    Err(_) => {
                        self.blocked_until = Some(Instant::now() + ROTATION_PAUSE);
                        size += start as u64;
                    }
                }
                file = open(path)?;
            }
        }
        file.write_all(pending.as_bytes())
    }

    fn may_rotate(&self) -> bool {
        self.blocked_until
            .is_none_or(|until| until <= Instant::now())
    }
}

fn open(path: &Path) -> io::Result<File> {
    OpenOptions::new().append(true).create(true).open(path)
}

#[cfg(test)]
mod tests {
    use std::os::windows::fs::OpenOptionsExt;

    use super::*;

    const SHARED_LIKE_PYTHON: u32 = 3;

    fn entry(text: &str) -> Entry {
        Entry {
            at: Stamp::local(),
            level: Level::Warn,
            name: Cow::Borrowed(SESSION),
            text: text.to_owned(),
            console: Console::Hidden,
            urgent: true,
        }
    }

    #[test]
    fn lines_look_like_those_of_the_python_core() {
        let folder = tempfile::tempdir().unwrap();
        let log = Log::open(folder.path(), |_, _| String::new()).unwrap();
        log.conversation(&ConversationLine {
            channel: Channel::Own,
            origin: "Manual",
            spoken: Spoken::Translation {
                language: "English",
                text: "say \"hi\" 안녕",
            },
            outcome: Some("expired"),
            cause: Some("provider_timeout"),
        });
        log.conversation(&ConversationLine {
            channel: Channel::Own,
            origin: "Manual",
            spoken: Spoken::Original {
                language: "Korean",
                text: Some("token=abc"),
            },
            outcome: None,
            cause: None,
        });
        log.request_context("7", ["a", "b"]);
        log.voice_command(Some("say \"hi\" token=abc"), "turn=1.2 result=applied");
        log.voice_command(None, "turn=1.3 result=cancelled reason=outside");
        log.close();
        let text = std::fs::read_to_string(log.path()).unwrap();
        let lines: Vec<_> = text.split_terminator("\r\n").collect();
        let expected = [
            "[Conversation] Self · Manual → English · Translation \"say \\\"hi\\\" 안녕\" · Outcome expired · Cause provider timeout",
            "[Conversation] Self · Manual · Original (Korean) · Original \"token=[redacted]\" · Content redacted",
            "[Context] utterance_id=7 context_count=2 texts=[\"a\", \"b\"]",
            "[VoiceCommand] heard=\"say \\\"hi\\\" token=[redacted]\" turn=1.2 result=applied",
            "[VoiceCommand] heard=null turn=1.3 result=cancelled reason=outside",
        ];
        assert_eq!(lines.len(), expected.len());
        let head = format!(" [INFO] pid={} {SESSION}: ", std::process::id());
        for (line, expected) in lines.iter().zip(expected) {
            let (stamp, rest) = line.split_at("2026-12-23 16:37:01.123".len());
            assert_eq!(rest, format!("{head}{expected}"));
            let shape: String = stamp
                .chars()
                .map(|it| if it.is_ascii_digit() { '0' } else { it })
                .collect();
            assert_eq!(shape, "0000-00-00 00:00:00.000");
        }
    }

    #[test]
    fn our_lines_lose_secrets_and_lines_of_others_lose_everything() {
        let folder = tempfile::tempdir().unwrap();
        let log = Log::open(folder.path(), |_, _| String::new()).unwrap();
        let ours = "puripuly_captions::owner";
        let lines = [
            (ours, "captions: off", "captions: off"),
            (ours, "api_key=abc-1 left", "api_key=[redacted] left"),
            (
                ours,
                "Authorization: Bearer abcdefgh-1",
                "Authorization=[redacted]",
            ),
            (ours, "refused sk-abcdefghijkl", "refused [redacted]"),
            (
                ours,
                "to wss://alice:super-secret@host/x",
                "to wss://[redacted]@host/x",
            ),
            (
                ours,
                r#"answer {"password":"hunter2"}"#,
                r#"answer {"password=[redacted]"}"#,
            ),
            (
                ours,
                "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----\nnext",
                "[redacted] next",
            ),
            (
                ours,
                r#"missing_executable {"detail":"C:\\Users\\Alice\\a.exe"}"#,
                r#"missing_executable {"detail":"[redacted]"}"#,
            ),
            (
                ours,
                r"C:\Users\Alice\node.exe is missing",
                "[redacted] is missing",
            ),
            (
                "reqwest::connect",
                "안녕 key",
                "[Logging] untrusted_record_redacted level=WARNING logger=reqwest::connect message_len=6",
            ),
        ];
        for (target, said, _) in lines {
            log::Log::log(
                &log,
                &log::Record::builder()
                    .level(Level::Warn)
                    .target(target)
                    .args(format_args!("{said}"))
                    .build(),
            );
        }
        log.close();
        let text = std::fs::read_to_string(log.path()).unwrap();
        for (line, (target, _, expected)) in text.lines().zip(lines) {
            let (_, written) = line.split_once(&format!("{target}: ")).unwrap();
            assert_eq!(written, expected);
        }
        assert_eq!(text.lines().count(), lines.len());
    }

    #[test]
    fn a_full_file_becomes_the_older_copy_unless_an_old_core_holds_it() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join(FILE);
        let older = folder.path().join(OLDER_FILE);
        let full = LARGEST_FILE - 10;
        File::create(&path).unwrap().set_len(full).unwrap();
        let python = OpenOptions::new()
            .append(true)
            .share_mode(SHARED_LIKE_PYTHON)
            .open(&path)
            .unwrap();
        let mut rotation = Rotation {
            blocked_until: None,
        };
        rotation
            .append(&path, &[entry("one"), entry("two")])
            .unwrap();
        assert!(!older.exists());
        assert!(std::fs::metadata(&path).unwrap().len() > LARGEST_FILE);
        drop(python);
        let mut rotation = Rotation {
            blocked_until: None,
        };
        rotation
            .append(&path, &[entry("three"), entry("four")])
            .unwrap();
        assert!(std::fs::metadata(&older).unwrap().len() > LARGEST_FILE);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("three\r\n") && text.ends_with("four\r\n") && !text.contains("two"));
    }

    #[test]
    fn a_panic_gives_the_error_of_windows_and_nothing_else() {
        let refused = io::Error::from_raw_os_error(1450);
        assert_eq!(os_error(&format!("poll: {refused:?}")), Some(1450));
        assert_eq!(os_error(&format!("thread: {refused}")), Some(1450));
        for said in [
            "안녕하세요 (os error",
            "Os { code: hello,",
            "(os error 안녕)",
            "",
        ] {
            assert_eq!(os_error(said), None);
        }
    }
}
