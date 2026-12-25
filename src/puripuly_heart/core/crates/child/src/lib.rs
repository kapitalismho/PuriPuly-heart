use std::io;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader};
use tokio::process::{ChildStdin, Command};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::oneshot;
use tokio::task::{JoinHandle, spawn_blocking};
use tokio::time::timeout;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
const KILL_CONFIRMATION: Duration = Duration::from_secs(2);
const LAST_WORDS: Duration = Duration::from_millis(500);

#[derive(Clone, Copy, Debug)]
pub struct Manner {
    pub name: &'static str,
    pub below_normal: bool,
    pub log: log::Level,
}

pub struct Launch {
    pub command: Command,
    pub first_line: Option<String>,
}

#[derive(Debug)]
pub enum News<E> {
    Said(String),
    Ended(End<E>),
}

#[derive(Debug)]
pub enum End<E> {
    NotFound(E),
    NotStarted(PathBuf, io::Error),
    Exited(Option<i32>),
    Unconfirmed,
}

pub struct Child<E> {
    lines: Option<UnboundedSender<String>>,
    kill: Option<oneshot::Sender<()>>,
    news: UnboundedReceiver<News<E>>,
}

impl<E: Send + 'static> Child<E> {
    pub fn start(
        manner: Manner,
        launch: impl FnOnce() -> Result<Launch, E> + Send + 'static,
    ) -> Self {
        let (lines, inbox) = mpsc::unbounded_channel();
        let (kill, killed) = oneshot::channel();
        let (outbox, news) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            tokio::select! {
                end = run(manner, launch, inbox, killed, &outbox) => {
                    let _ = outbox.send(News::Ended(end));
                }
                () = outbox.closed() => {}
            }
        });
        Self {
            lines: Some(lines),
            kill: Some(kill),
            news,
        }
    }

    pub fn tell(&self, line: String) {
        if let Some(lines) = &self.lines {
            let _ = lines.send(line);
        }
    }

    pub fn close(&mut self) {
        self.lines = None;
    }

    pub fn kill(&mut self) {
        self.close();
        if let Some(kill) = self.kill.take() {
            let _ = kill.send(());
        }
    }

    pub async fn next(&mut self) -> News<E> {
        self.news
            .recv()
            .await
            .unwrap_or(News::Ended(End::Exited(None)))
    }
}

async fn run<E: Send + 'static>(
    manner: Manner,
    launch: impl FnOnce() -> Result<Launch, E> + Send + 'static,
    lines: UnboundedReceiver<String>,
    mut kill: oneshot::Receiver<()>,
    news: &UnboundedSender<News<E>>,
) -> End<E> {
    let Launch {
        mut command,
        first_line,
    } = match spawn_blocking(launch).await {
        Ok(Ok(launch)) => launch,
        Ok(Err(missing)) => return End::NotFound(missing),
        Err(_) => return End::Exited(None),
    };
    if kill.try_recv().is_ok() {
        return End::Exited(None);
    }
    let priority = if manner.below_normal {
        BELOW_NORMAL_PRIORITY_CLASS
    } else {
        0
    };
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW | priority)
        .kill_on_drop(true);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            return End::NotStarted(command.as_std().get_program().into(), error);
        }
    };
    if let Some(stdin) = child.stdin.take() {
        tokio::spawn(write_lines(stdin, first_line, lines));
    }
    let listening = child.stdout.take().map(|stdout| {
        let news = news.clone();
        read_lines(stdout, move |line| {
            let _ = news.send(News::Said(line.to_owned()));
        })
    });
    if let Some(stderr) = child.stderr.take() {
        read_lines(stderr, move |line| {
            log::log!(manner.log, "{}: {line}", manner.name)
        });
    }
    let end = tokio::select! {
        status = child.wait() => End::Exited(status.ok().and_then(|status| status.code())),
        Ok(()) = &mut kill => {
            if let Err(error) = child.start_kill() {
                log::warn!("{} could not be ended: {error}", manner.name);
            }
            match timeout(KILL_CONFIRMATION, child.wait()).await {
                Ok(status) => End::Exited(status.ok().and_then(|status| status.code())),
                Err(_) => End::Unconfirmed,
            }
        }
    };
    if let Some(listening) = listening {
        let _ = timeout(LAST_WORDS, listening).await;
    }
    end
}

async fn write_lines(
    mut stdin: ChildStdin,
    mut first_line: Option<String>,
    mut lines: UnboundedReceiver<String>,
) {
    loop {
        let next = match first_line.take() {
            Some(line) => Some(line),
            None => lines.recv().await,
        };
        let Some(mut line) = next else { return };
        line.push('\n');
        if stdin.write_all(line.as_bytes()).await.is_err() || stdin.flush().await.is_err() {
            return;
        }
    }
}

fn read_lines(
    source: impl AsyncRead + Send + Unpin + 'static,
    mut each: impl FnMut(&str) + Send + 'static,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut source = BufReader::new(source);
        let mut line = Vec::new();
        while source
            .read_until(b'\n', &mut line)
            .await
            .is_ok_and(|length| length > 0)
        {
            each(String::from_utf8_lossy(&line).trim_end());
            line.clear();
        }
    })
}
