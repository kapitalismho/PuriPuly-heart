use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

type LogStream = Box<dyn Write + Send>;
const MAX_LOG_RECORD_BYTES: usize = 4 * 1024;
const QUEUE_CAPACITY: usize = 128;
const WRITER_SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(100);

struct LogRecord {
    stdout: bool,
    line: String,
}

pub struct OverlayLogger {
    sender: Option<SyncSender<LogRecord>>,
    dropped_records: Arc<AtomicU64>,
    writer_done: Option<Receiver<()>>,
}

impl OverlayLogger {
    pub fn open() -> Self {
        Self::from_streams(Box::new(io::stdout()), Box::new(io::stderr()))
    }

    pub async fn warn(&self, message: impl AsRef<str>) -> io::Result<()> {
        self.log_line("WARN", message.as_ref())
    }

    pub async fn error(&self, message: impl AsRef<str>) -> io::Result<()> {
        self.log_line("ERROR", message.as_ref())
    }

    pub fn dropped_records(&self) -> u64 {
        self.dropped_records.load(Ordering::Relaxed)
    }

    pub fn from_streams(stdout: LogStream, stderr: LogStream) -> Self {
        let (sender, records) = mpsc::sync_channel(QUEUE_CAPACITY);
        let dropped_records = Arc::new(AtomicU64::new(0));
        let (writer_done_sender, writer_done) = mpsc::sync_channel(1);
        let writer_dropped_records = dropped_records.clone();
        thread::spawn(move || {
            run_writer(stdout, stderr, records, writer_dropped_records);
            let _ = writer_done_sender.send(());
        });
        Self {
            sender: Some(sender),
            dropped_records,
            writer_done: Some(writer_done),
        }
    }

    fn log_line(&self, level: &str, message: &str) -> io::Result<()> {
        self.enqueue_diagnostic(level != "ERROR", level, message);
        Ok(())
    }

    fn enqueue_diagnostic(&self, stdout: bool, level: &str, message: &str) {
        let prefix_len = "[overlay][] ".len().saturating_add(level.len());
        if prefix_len.saturating_add(message.len()).saturating_add(1) > MAX_LOG_RECORD_BYTES {
            increment_saturating(&self.dropped_records);
            return;
        }
        let record = LogRecord {
            stdout,
            line: format!("[overlay][{level}] {message}"),
        };
        let Some(sender) = self.sender.as_ref() else {
            increment_saturating(&self.dropped_records);
            return;
        };
        if sender.try_send(record).is_err() {
            increment_saturating(&self.dropped_records);
        }
    }

    pub fn shutdown(mut self) -> io::Result<()> {
        self.close()
    }

    fn close(&mut self) -> io::Result<()> {
        self.sender.take();
        let Some(writer_done) = self.writer_done.take() else {
            return Ok(());
        };
        writer_done
            .recv_timeout(WRITER_SHUTDOWN_TIMEOUT)
            .map_err(|error| match error {
                RecvTimeoutError::Timeout => {
                    io::Error::new(io::ErrorKind::TimedOut, "overlay log writer is blocked")
                }
                RecvTimeoutError::Disconnected => io::Error::other("overlay log writer panicked"),
            })
    }
}

impl Drop for OverlayLogger {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

fn increment_saturating(counter: &AtomicU64) {
    let _ = counter.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
        Some(value.saturating_add(1))
    });
}

fn run_writer(
    mut stdout: LogStream,
    mut stderr: LogStream,
    records: Receiver<LogRecord>,
    dropped_records: Arc<AtomicU64>,
) {
    for record in records {
        let stream = if record.stdout {
            &mut stdout
        } else {
            &mut stderr
        };
        let result = stream
            .write_all(record.line.as_bytes())
            .and_then(|()| stream.write_all(b"\n"))
            .and_then(|()| stream.flush());
        if result.is_err() {
            increment_saturating(&dropped_records);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;
    use std::process::{Command, Stdio};
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    #[derive(Clone, Default)]
    struct RecordingSink {
        buffer: Arc<Mutex<Vec<u8>>>,
    }

    impl RecordingSink {
        fn new() -> Self {
            Self::default()
        }

        fn bytes(&self) -> Vec<u8> {
            self.buffer.lock().clone()
        }
    }

    impl Write for RecordingSink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.buffer.lock().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    async fn wait_for_bytes(sink: &RecordingSink, minimum: usize) {
        tokio::time::timeout(Duration::from_millis(100), async {
            while sink.bytes().len() < minimum {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn overlay_logger_suppresses_info_and_routes_warnings_and_errors() {
        let stdout = RecordingSink::new();
        let stderr = RecordingSink::new();
        let logger =
            OverlayLogger::from_streams(Box::new(stdout.clone()), Box::new(stderr.clone()));

        assert_eq!(logger.dropped_records(), 0);
        logger.warn("degraded").await.unwrap();
        logger.error("failed").await.unwrap();
        wait_for_bytes(&stdout, "[overlay][WARN] degraded\n".len()).await;
        wait_for_bytes(&stderr, "[overlay][ERROR] failed\n".len()).await;

        assert_eq!(
            String::from_utf8(stdout.bytes()).unwrap(),
            "[overlay][WARN] degraded\n"
        );
        assert_eq!(
            String::from_utf8(stderr.bytes()).unwrap(),
            "[overlay][ERROR] failed\n"
        );
    }

    struct GatedSink {
        released: Arc<AtomicBool>,
        written: RecordingSink,
    }

    impl Write for GatedSink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            while !self.released.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(1));
            }
            self.written.write(buf)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn diagnostic_hot_path_is_nonblocking_and_bounded_when_writer_stalls() {
        let released = Arc::new(AtomicBool::new(false));
        let written = RecordingSink::new();
        let logger = OverlayLogger::from_streams(
            Box::new(GatedSink {
                released: released.clone(),
                written: written.clone(),
            }),
            Box::new(GatedSink {
                released: released.clone(),
                written: RecordingSink::new(),
            }),
        );
        let lines = QUEUE_CAPACITY + 2;

        for index in 0..lines {
            tokio::time::timeout(
                Duration::from_millis(5),
                logger.warn(format!("diagnostic {index}")),
            )
            .await
            .unwrap()
            .unwrap();
        }
        let dropped = logger.dropped_records() as usize;
        assert!(dropped >= 1);

        released.store(true, Ordering::Release);
        logger.shutdown().unwrap();
        let written = String::from_utf8(written.bytes()).unwrap();
        assert_eq!(written.lines().count(), lines - dropped);
    }

    #[tokio::test]
    async fn dropped_record_counter_saturates() {
        let logger = OverlayLogger::from_streams(
            Box::new(RecordingSink::new()),
            Box::new(RecordingSink::new()),
        );
        logger.dropped_records.store(u64::MAX, Ordering::Relaxed);
        logger.warn("x".repeat(MAX_LOG_RECORD_BYTES)).await.unwrap();
        assert_eq!(logger.dropped_records(), u64::MAX);
        logger.shutdown().unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn real_stopped_stdout_and_stderr_pipes_do_not_own_process_shutdown() {
        if let Ok(stream) = std::env::var("PURIPULY_LOG_PIPE_CHILD") {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                let logger = OverlayLogger::open();
                let payload = "x".repeat(MAX_LOG_RECORD_BYTES - 32);
                for _ in 0..=QUEUE_CAPACITY {
                    if stream == "stdout" {
                        logger.warn(&payload).await.unwrap();
                    } else {
                        logger.error(&payload).await.unwrap();
                    }
                }
                let blocked = logger.shutdown().unwrap_err();
                std::process::exit(i32::from(blocked.kind() != io::ErrorKind::TimedOut));
            });
        }

        for stream in ["stdout", "stderr"] {
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "logging::tests::real_stopped_stdout_and_stderr_pipes_do_not_own_process_shutdown",
                    "--nocapture",
                ])
                .env("PURIPULY_LOG_PIPE_CHILD", stream)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                if let Some(status) = child.try_wait().unwrap() {
                    assert!(status.success(), "{stream} child failed: {status}");
                    break;
                }
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("{stream} child did not terminate with a stopped pipe");
                }
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
}
