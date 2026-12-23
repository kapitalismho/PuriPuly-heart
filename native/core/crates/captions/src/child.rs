use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use puripuly_messages::renderer::{
    FromRenderer, RENDERER_CONTRACT, Scene, Start, Surface, ToRenderer,
};
use puripuly_messages::to_line;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader};
use tokio::process::{ChildStdin, Command};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::task::JoinHandle;
use tokio::time::{Instant, sleep_until, timeout};

use crate::machine::Exit;
use crate::program::{Programs, Unusable, steamvr_absent};
use crate::status::Cause;
use crate::wire;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
const STAND_IN: &str = "PURIPULY_STAND_IN_RENDERER";
const DESKTOP_ARGUMENT: &str = "run-desktop-overlay";
const NATIVE_EXPERIMENTS: [&str; 2] = [
    "PURIPULY_OVERLAY_QUIET_TAIL_PROFILE",
    "PURIPULY_OVERLAY_HANDOFF_EXPERIMENT",
];
const KILL_CONFIRMATION: Duration = Duration::from_secs(2);
const LAST_WORDS: Duration = Duration::from_millis(500);

#[derive(Clone, Debug)]
pub enum Renderers {
    Programs(Programs),
    StandIn(Vec<String>),
}

impl Renderers {
    pub fn from_environment() -> Self {
        match std::env::var(STAND_IN)
            .ok()
            .filter(|value| !value.is_empty())
        {
            Some(command) => Self::StandIn(serde_json::from_str(&command).unwrap_or_default()),
            None => Self::Programs(Programs::from_environment()),
        }
    }

    fn command(&self, desktop: bool) -> Result<(PathBuf, Vec<String>), Unusable> {
        match self {
            Self::StandIn(command) => match command.split_first() {
                Some((program, arguments)) => Ok((program.into(), arguments.to_vec())),
                None => Err(Unusable::new(
                    Cause::MissingExecutable,
                    format!("{STAND_IN} is not a JSON array with a program"),
                )),
            },
            Self::Programs(programs) if desktop => {
                Ok((programs.desktop()?, vec![DESKTOP_ARGUMENT.to_owned()]))
            }
            Self::Programs(_) if steamvr_absent() => Err(Unusable::new(
                Cause::SteamVrNotRunning,
                "vrserver.exe is not running",
            )),
            Self::Programs(programs) => Ok((programs.steamvr()?, Vec::new())),
        }
    }
}

#[derive(Debug)]
pub enum Order {
    Show(Scene),
    Tell(ToRenderer),
    Close,
    Kill,
}

#[derive(Debug)]
pub enum News {
    NotStarted(Unusable),
    Heard(FromRenderer),
    Exited(Exit),
}

pub struct Child {
    orders: UnboundedSender<Order>,
    news: UnboundedReceiver<News>,
}

impl Child {
    pub fn start(renderers: &Renderers, surface: Surface) -> Self {
        let (orders, inbox) = mpsc::unbounded_channel();
        let (outbox, news) = mpsc::unbounded_channel();
        tokio::spawn(run(renderers.clone(), surface, inbox, outbox));
        Self { orders, news }
    }

    pub fn order(&self, order: Order) {
        let _ = self.orders.send(order);
    }

    pub async fn news(&mut self) -> News {
        self.news
            .recv()
            .await
            .unwrap_or(News::Exited(Exit::Code(None)))
    }
}

async fn run(
    renderers: Renderers,
    surface: Surface,
    mut orders: UnboundedReceiver<Order>,
    news: UnboundedSender<News>,
) {
    let desktop = matches!(surface, Surface::Desktop { .. });
    let command = tokio::task::spawn_blocking(move || renderers.command(desktop))
        .await
        .unwrap_or_else(|error| Err(Unusable::new(Cause::Unknown, error.to_string())));
    let (program, arguments) = match command {
        Ok(command) => command,
        Err(unusable) => {
            let _ = news.send(News::NotStarted(unusable));
            return;
        }
    };

    let mut command = Command::new(&program);
    command
        .args(arguments)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if desktop {
        command.creation_flags(CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS);
    } else {
        command.creation_flags(CREATE_NO_WINDOW);
        for name in NATIVE_EXPERIMENTS {
            command.env_remove(name);
        }
    }
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            let detail = format!("{}: {error}", program.display());
            let _ = news.send(News::NotStarted(Unusable::new(Cause::SpawnFailed, detail)));
            return;
        }
    };
    let mut lines = child.stdin.take().map(|stdin| {
        let (lines, inbox) = mpsc::unbounded_channel();
        tokio::spawn(write_lines(stdin, inbox));
        lines
    });
    if let Some(lines) = &lines {
        let start = ToRenderer::Start(Start {
            contract: RENDERER_CONTRACT,
            surface,
        });
        let _ = lines.send(to_line(&start));
    }
    let listening = child.stdout.take().map(|stdout| {
        let news = news.clone();
        read_lines(stdout, move |line| {
            if let Ok(message) = serde_json::from_str(line) {
                let _ = news.send(News::Heard(message));
            }
        })
    });
    if let Some(stderr) = child.stderr.take() {
        read_lines(stderr, |line| {
            log::info!("caption renderer: {}", line.trim_end())
        });
    }

    let mut unkillable_at = None;
    let exit = loop {
        tokio::select! {
            order = orders.recv() => match order {
                Some(Order::Show(scene)) => {
                    let number = scene.number;
                    let (line, fits) = wire::scene_line(scene);
                    if !fits {
                        log::error!("caption scene {number} is too large to show");
                    }
                    if let Some(lines) = &lines {
                        let _ = lines.send(line);
                    }
                }
                Some(Order::Tell(message)) => {
                    if let Some(lines) = &lines {
                        let _ = lines.send(to_line(&message));
                    }
                }
                Some(Order::Close) => lines = None,
                Some(Order::Kill) => {
                    if let Err(error) = child.start_kill() {
                        log::warn!("caption renderer could not be ended: {error}");
                    }
                    unkillable_at = Some(Instant::now() + KILL_CONFIRMATION);
                }
                None => return,
            },
            status = child.wait() => break Exit::Code(status.ok().and_then(|status| status.code())),
            () = async { sleep_until(unkillable_at.unwrap_or_else(Instant::now)).await }, if unkillable_at.is_some() => {
                break Exit::Unconfirmed;
            }
        }
    };
    if let Some(listening) = listening {
        let _ = timeout(LAST_WORDS, listening).await;
    }
    log::info!("caption renderer ended: {exit:?}");
    let _ = news.send(News::Exited(exit));
}

async fn write_lines(mut stdin: ChildStdin, mut lines: UnboundedReceiver<String>) {
    while let Some(mut line) = lines.recv().await {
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
            each(&String::from_utf8_lossy(&line));
            line.clear();
        }
    })
}
