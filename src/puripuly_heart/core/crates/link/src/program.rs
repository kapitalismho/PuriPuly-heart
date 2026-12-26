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

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use super::*;

    #[tokio::test]
    async fn the_shipped_helper_inherits_nothing_that_could_steer_it() {
        let folder = tempfile::tempdir().unwrap();
        let program = Program::Packaged(folder.path().to_owned());
        assert_eq!(program.command().unwrap_err().kind(), ErrorKind::NotFound);
        for name in [NODE, HELPER] {
            std::fs::write(folder.path().join(name), "").unwrap();
        }
        let command = program.command().unwrap();
        let command = command.as_std();
        let helper = folder.path().join(HELPER);
        assert_eq!(command.get_program(), folder.path().join(NODE));
        assert_eq!(
            command.get_args().collect::<Vec<_>>(),
            [
                OsStr::new("--no-global-search-paths"),
                helper.as_os_str(),
                OsStr::new("--application")
            ]
        );
        let given: Vec<_> = command.get_envs().map(|(name, _)| name).collect();
        assert_eq!(given, ["SYSTEMROOT", "WINDIR"]);
        let shell = std::env::var("COMSPEC").unwrap();
        let words = [&shell, "/d", "/c", "set"].map(str::to_owned).to_vec();
        let told = Program::Other(words).command().unwrap().output().await;
        let told = String::from_utf8_lossy(&told.unwrap().stdout).to_uppercase();
        assert!(told.contains("SYSTEMROOT=") && !told.contains("USERPROFILE="));
    }
}
