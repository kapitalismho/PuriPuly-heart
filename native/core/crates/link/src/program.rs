use std::io::{Error, ErrorKind};
use std::path::PathBuf;

use puripuly_base::paths;
use tokio::process::Command;

const STAND_IN: &str = "PURIPULY_STAND_IN_LINK";
const KEPT: [&str; 2] = ["SYSTEMROOT", "WINDIR"];
const FOLDER: &str = "p2p";
const NODE: &str = "node.exe";
const HELPER: &str = "helper.cjs";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Program {
    Packaged(PathBuf),
    Other(Vec<String>),
}

impl Program {
    pub fn from_environment() -> Self {
        std::env::var(STAND_IN)
            .ok()
            .and_then(|command| serde_json::from_str(&command).ok())
            .filter(|command: &Vec<String>| !command.is_empty())
            .map_or_else(|| Self::Packaged(find()), Self::Other)
    }

    pub(crate) fn command(&self) -> std::io::Result<Command> {
        let mut command = match self {
            Self::Packaged(folder) => {
                let [node, helper] = [NODE, HELPER].map(|name| folder.join(name));
                if let Some(missing) = [&node, &helper].into_iter().find(|path| !path.is_file()) {
                    let missing = format!("{} is missing", missing.display());
                    return Err(Error::new(ErrorKind::NotFound, missing));
                }
                let mut command = Command::new(node);
                command
                    .arg("--no-global-search-paths")
                    .arg(helper)
                    .arg("--application");
                command
            }
            Self::Other(words) => {
                let mut command = Command::new(&words[0]);
                command.args(&words[1..]);
                command
            }
        };
        command.env_clear();
        for name in KEPT {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
        Ok(command)
    }
}

fn find() -> PathBuf {
    let directory = paths::executable_directory();
    let installed = directory.join(FOLDER);
    let checkout = directory
        .ancestors()
        .find(|path| path.join("native").join(FOLDER).is_dir());
    match checkout {
        Some(checkout) if !installed.is_dir() => checkout.join("build").join(FOLDER),
        _ => installed,
    }
}
