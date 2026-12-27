use std::path::PathBuf;

use puripuly_captions::{Programs, steamvr_absent};
use puripuly_child::Launch;
use puripuly_messages::photo::{PHOTO_CONTRACT, PhotoBackend, PhotoStart, ToPhoto};
use puripuly_messages::to_line;
use tokio::process::Command;

const STAND_IN: &str = "PURIPULY_STAND_IN_PHOTO";
const FONTS: &str = "PURIPULY_PHOTO_FONT_DIR";

#[derive(Clone, Debug)]
pub enum Program {
    Overlay(Programs),
    StandIn(Vec<String>),
}

#[derive(Clone, Debug)]
pub(crate) struct Start {
    pub program: Program,
    pub backend: PhotoBackend,
    pub runtime: PathBuf,
    pub calibration: PathBuf,
    pub fonts: PathBuf,
}

impl Program {
    pub fn from_environment() -> Self {
        let stand_in = std::env::var(STAND_IN).ok();
        match stand_in.filter(|command| !command.is_empty()) {
            Some(command) => Self::StandIn(serde_json::from_str(&command).unwrap_or_default()),
            None => Self::Overlay(Programs::from_environment()),
        }
    }
}

impl Start {
    pub(crate) fn launch(self) -> Result<Launch, String> {
        let (program, arguments) = match self.program {
            Program::Overlay(programs) => {
                if self.backend == PhotoBackend::Openvr && steamvr_absent() {
                    return Err("SteamVrNotRunning: vrserver.exe is not running".to_owned());
                }
                let program = programs
                    .steamvr()
                    .map_err(|unusable| format!("{:?}: {}", unusable.cause, unusable.detail))?;
                (program, vec!["--role".to_owned(), "photo".to_owned()])
            }
            Program::StandIn(mut command) => {
                if command.is_empty() {
                    return Err(format!("{STAND_IN} is not a JSON array with a program"));
                }
                (command.remove(0).into(), command)
            }
        };
        let model = program.with_file_name("assets").join("photo");
        let calibration = std::fs::read(self.calibration).ok();
        let start = ToPhoto::Start(PhotoStart {
            contract: PHOTO_CONTRACT,
            backend: self.backend,
            model: model.join("mbnv4_text_seg.onnx"),
            runtime: self.runtime,
            wrist_calibration: calibration
                .and_then(|calibration| serde_json::from_slice(&calibration).ok()),
            export_directory: None,
        });
        let mut command = Command::new(program);
        command.args(arguments).env(FONTS, self.fonts);
        Ok(Launch {
            command,
            first_line: Some(to_line(&start)),
        })
    }
}
