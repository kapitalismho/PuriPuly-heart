use std::path::PathBuf;

use puripuly_child::{End, Launch, Manner, News as Told};
use puripuly_messages::renderer::{
    FromRenderer, RENDERER_CONTRACT, Scene, Start, Surface, ToRenderer,
};
use puripuly_messages::to_line;
use tokio::process::Command;

use crate::machine::Exit;
use crate::program::{Programs, Unusable, steamvr_absent};
use crate::status::Cause;
use crate::wire;

const STAND_IN: &str = "PURIPULY_STAND_IN_RENDERER";
const DESKTOP_ARGUMENT: &str = "run-desktop-overlay";
const NATIVE_EXPERIMENTS: [&str; 2] = [
    "PURIPULY_OVERLAY_QUIET_TAIL_PROFILE",
    "PURIPULY_OVERLAY_HANDOFF_EXPERIMENT",
];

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
pub enum News {
    NotStarted(Unusable),
    Heard(FromRenderer),
    Exited(Exit),
}

pub struct Child(puripuly_child::Child<Unusable>);

impl Child {
    pub fn start(renderers: &Renderers, surface: Surface) -> Self {
        let renderers = renderers.clone();
        let desktop = matches!(surface, Surface::Desktop { .. });
        let manner = Manner {
            name: "caption renderer",
            below_normal: desktop,
            log: log::Level::Info,
        };
        Self(puripuly_child::Child::start(manner, move || {
            let (program, arguments) = renderers.command(desktop)?;
            let mut command = Command::new(program);
            command.args(arguments);
            if !desktop {
                for name in NATIVE_EXPERIMENTS {
                    command.env_remove(name);
                }
            }
            let start = ToRenderer::Start(Start {
                contract: RENDERER_CONTRACT,
                surface,
            });
            Ok(Launch {
                command,
                first_line: Some(to_line(&start)),
            })
        }))
    }

    pub fn show(&self, scene: Scene) {
        let number = scene.number;
        let (line, fits) = wire::scene_line(scene);
        if !fits {
            log::error!("caption scene {number} is too large to show");
        }
        self.0.tell(line);
    }

    pub fn tell(&self, message: &ToRenderer) {
        self.0.tell(to_line(message));
    }

    pub fn close(&mut self) {
        self.0.close();
    }

    pub fn kill(&mut self) {
        self.0.kill();
    }

    pub async fn news(&mut self) -> News {
        loop {
            let end = match self.0.next().await {
                Told::Said(line) => match serde_json::from_str(&line) {
                    Ok(message) => return News::Heard(message),
                    Err(_) => continue,
                },
                Told::Ended(end) => end,
            };
            let exit = match end {
                End::NotFound(unusable) => return News::NotStarted(unusable),
                End::NotStarted(program, error) => {
                    let detail = format!("{}: {error}", program.display());
                    return News::NotStarted(Unusable::new(Cause::SpawnFailed, detail));
                }
                End::Exited(code) => Exit::Code(code),
                End::Unconfirmed => Exit::Unconfirmed,
            };
            log::info!("caption renderer ended: {exit:?}");
            return News::Exited(exit);
        }
    }
}
