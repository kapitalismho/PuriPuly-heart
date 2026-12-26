use std::path::PathBuf;

use puripuly_base::paths;
use puripuly_child::Launch;
use puripuly_settings::Hand;
use tokio::process::Command;
use uuid::Uuid;

const STAND_IN: &str = "PURIPULY_STAND_IN_VOICE_INPUT";
const PROGRAM: &str = "PuriPulyHeartVoiceInput.exe";

#[derive(Clone, Debug)]
pub struct Program {
    pub command: Vec<String>,
    pub actions: PathBuf,
}

impl Program {
    pub fn from_environment() -> Self {
        let stand_in = std::env::var(STAND_IN).ok();
        let command = match stand_in.filter(|command| !command.is_empty()) {
            Some(command) => serde_json::from_str(&command).unwrap_or_default(),
            None => vec![find().to_string_lossy().into_owned()],
        };
        Self {
            command,
            actions: paths::shared_data()
                .join("voice_input")
                .join("actions.json"),
        }
    }

    pub(crate) fn launch(self, session: Uuid, hand: Hand) -> Result<Launch, &'static str> {
        if !self.actions.is_file() {
            return Err("actions_missing");
        }
        let (program, arguments) = self.command.split_first().ok_or("executable_missing")?;
        let mut command = Command::new(program);
        command
            .args(arguments)
            .args(["--session", &session.to_string(), "--hand", hand.as_str()])
            .arg("--actions")
            .arg(self.actions);
        Ok(Launch {
            command,
            first_line: None,
        })
    }
}

fn find() -> PathBuf {
    let directory = paths::executable_directory();
    let packaged = directory.join(PROGRAM);
    let staged = directory
        .ancestors()
        .map(|root| root.join("build").join("overlay").join(PROGRAM))
        .find(|path| path.is_file());
    match staged {
        Some(staged) if !packaged.is_file() => staged,
        _ => packaged,
    }
}
