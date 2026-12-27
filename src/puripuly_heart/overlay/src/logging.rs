use crossbeam_channel::{bounded, select_biased, Receiver, Sender, TrySendError};
use serde_json::Value;
use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self as std_mpsc, RecvTimeoutError};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

type LogStream = Box<dyn Write + Send>;
const MAX_LOG_RECORD_BYTES: usize = 4 * 1024;
const DIAGNOSTIC_QUEUE_CAPACITY: usize = 128;
const RELIABLE_QUEUE_CAPACITY: usize = 8;
const RELIABLE_ENQUEUE_TIMEOUT: Duration = Duration::from_millis(25);
const RELIABLE_COMPLETION_TIMEOUT: Duration = Duration::from_millis(50);
const WRITER_SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(100);

struct LogRecord {
    stdout: bool,
    line: String,
    completion: Option<oneshot::Sender<io::Result<()>>>,
}

pub struct OverlayLogger {
    diagnostic_sender: Option<Sender<LogRecord>>,
    reliable_sender: Option<Sender<LogRecord>>,
    dropped_records: Arc<AtomicU64>,
    reliable_delivery_failures: Arc<AtomicU64>,
    writer_done: Option<std_mpsc::Receiver<()>>,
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

    pub async fn emit_stderr_event(&self, payload: &Value) -> io::Result<()> {
        let result = self.write_reliable(false, format!("EVENT {payload}")).await;
        if result.is_err() {
            increment_saturating(&self.reliable_delivery_failures);
        }
        result
    }

    pub fn dropped_records(&self) -> u64 {
        self.dropped_records.load(Ordering::Relaxed)
    }
    pub fn reliable_delivery_failures(&self) -> u64 {
        self.reliable_delivery_failures.load(Ordering::Relaxed)
    }


    pub fn from_streams(stdout: LogStream, stderr: LogStream) -> Self {
        let (diagnostic_sender, diagnostic_receiver) = bounded(DIAGNOSTIC_QUEUE_CAPACITY);
        let (reliable_sender, reliable_receiver) = bounded(RELIABLE_QUEUE_CAPACITY);
        let dropped_records = Arc::new(AtomicU64::new(0));
        let (writer_done_sender, writer_done) = std_mpsc::sync_channel(1);
        let writer_dropped_records = dropped_records.clone();
        thread::spawn(move || {
            run_writer(
                stdout,
                stderr,
                diagnostic_receiver,
                reliable_receiver,
                writer_dropped_records,
            );
            let _ = writer_done_sender.send(());
        });
        Self {
            diagnostic_sender: Some(diagnostic_sender),
            reliable_sender: Some(reliable_sender),
            dropped_records,
            reliable_delivery_failures: Arc::new(AtomicU64::new(0)),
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
            completion: None,
        };
        let Some(sender) = self.diagnostic_sender.as_ref() else {
            increment_saturating(&self.dropped_records);
            return;
        };
        if sender.try_send(record).is_err() {
            increment_saturating(&self.dropped_records);
        }
    }

    async fn write_reliable(&self, stdout: bool, line: String) -> io::Result<()> {
        if line.len().saturating_add(1) > MAX_LOG_RECORD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "overlay control record exceeds 4 KiB",
            ));
        }
        let sender = self
            .reliable_sender
            .as_ref()
            .ok_or_else(|| io::Error::new(io::ErrorKind::BrokenPipe, "overlay writer stopped"))?;
        let (completion, receiver) = oneshot::channel();
        let mut record = Some(LogRecord {
            stdout,
            line,
            completion: Some(completion),
        });
        let deadline = Instant::now() + RELIABLE_ENQUEUE_TIMEOUT;
        loop {
            match sender.try_send(record.take().expect("reliable record present")) {
                Ok(()) => break,
                Err(TrySendError::Full(returned)) if Instant::now() < deadline => {
                    record = Some(returned);
                    tokio::task::yield_now().await;
                }
                Err(TrySendError::Full(_)) => {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "overlay control queue blocked",
                    ));
                }
                Err(TrySendError::Disconnected(_)) => {
                    return Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "overlay writer stopped",
                    ));
                }
            }
        }
        let completion_deadline = Instant::now() + RELIABLE_COMPLETION_TIMEOUT;
        let mut receiver = receiver;
        loop {
            match receiver.try_recv() {
                Ok(result) => return result,
                Err(oneshot::error::TryRecvError::Empty)
                    if Instant::now() < completion_deadline =>
                {
                    tokio::task::yield_now().await;
                }
                Err(oneshot::error::TryRecvError::Empty) => {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "overlay control write blocked",
                    ));
                }
                Err(oneshot::error::TryRecvError::Closed) => {
                    return Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "overlay writer stopped",
                    ));
                }
            }
        }
    }

    pub fn shutdown(mut self) -> io::Result<()> {
        self.close()
    }

    fn close(&mut self) -> io::Result<()> {
        self.reliable_sender.take();
        self.diagnostic_sender.take();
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
    diagnostics: Receiver<LogRecord>,
    reliable: Receiver<LogRecord>,
    dropped_records: Arc<AtomicU64>,
) {
    loop {
        let record = select_biased! {
            recv(reliable) -> record => record,
            recv(diagnostics) -> record => record,
        };
        let Ok(record) = record.or_else(|_| diagnostics.recv()) else {
            break;
        };
        let stream = if record.stdout {
            &mut stdout
        } else {
            &mut stderr
        };
        let result = stream
            .write_all(record.line.as_bytes())
            .and_then(|()| stream.write_all(b"\n"))
            .and_then(|()| stream.flush());
        if let Some(completion) = record.completion {
            let _ = completion.send(result);
        } else if result.is_err() {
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
    use std::time::Duration;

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

    #[tokio::test]
    async fn queued_control_records_precede_diagnostic_backlog() {
        let (diagnostic_tx, diagnostics) = bounded(DIAGNOSTIC_QUEUE_CAPACITY);
        let (control_tx, reliable) = bounded(RELIABLE_QUEUE_CAPACITY);
        let (completion, delivered) = oneshot::channel();
        diagnostic_tx
            .try_send(LogRecord {
                stdout: true,
                line: "diagnostic".into(),
                completion: Some(completion),
            })
            .unwrap();
        for index in 0..RELIABLE_QUEUE_CAPACITY {
            control_tx
                .try_send(LogRecord {
                    stdout: true,
                    line: index.to_string(),
                    completion: None,
                })
                .unwrap();
        }
        let sink = RecordingSink::new();
        let stdout = Box::new(sink.clone());
        let writer = thread::spawn(move || {
            run_writer(
                stdout,
                Box::new(io::sink()),
                diagnostics,
                reliable,
                Arc::default(),
            )
        });
        tokio::time::timeout(Duration::from_secs(2), delivered)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        drop((control_tx, diagnostic_tx));
        writer.join().unwrap();
        let mut expected: Vec<_> = (0..RELIABLE_QUEUE_CAPACITY).map(|i| i.to_string()).collect();
        expected.push("diagnostic".into());
        let output = String::from_utf8(sink.bytes()).unwrap();
        assert!(output.lines().eq(expected.iter().map(String::as_str)));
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
        let lines = DIAGNOSTIC_QUEUE_CAPACITY + 2;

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

        let event_result = logger
            .emit_stderr_event(&serde_json::json!({"type": "failed"}))
            .await;
        assert_eq!(event_result.unwrap_err().kind(), io::ErrorKind::TimedOut);
        assert_eq!(logger.reliable_delivery_failures(), 1);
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
                for _ in 0..=DIAGNOSTIC_QUEUE_CAPACITY {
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
