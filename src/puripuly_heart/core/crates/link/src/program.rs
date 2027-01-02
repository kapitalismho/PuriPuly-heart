use tokio::process::Command;

const STAND_IN: &str = "PURIPULY_STAND_IN_LINK";
const KEPT: [&str; 2] = ["SYSTEMROOT", "WINDIR"];
pub const SUBCOMMAND: &str = "carry-direct-link";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Program {
    This,
    Other(Vec<String>),
}

impl Program {
    pub fn from_environment() -> Self {
        std::env::var(STAND_IN)
            .ok()
            .and_then(|command| serde_json::from_str(&command).ok())
            .filter(|command: &Vec<String>| !command.is_empty())
            .map_or(Self::This, Self::Other)
    }

    pub(crate) fn command(&self) -> std::io::Result<Command> {
        let mut command = match self {
            Self::This => {
                let mut command = Command::new(std::env::current_exe()?);
                command.arg(SUBCOMMAND);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn the_shipped_helper_inherits_nothing_that_could_steer_it() {
        let command = Program::This.command().unwrap();
        let command = command.as_std();
        assert_eq!(command.get_program(), std::env::current_exe().unwrap());
        let given: Vec<_> = command.get_envs().map(|(name, _)| name).collect();
        assert_eq!(given, ["SYSTEMROOT", "WINDIR"]);
        let shell = std::env::var("COMSPEC").unwrap();
        let words = [&shell, "/d", "/c", "set"].map(str::to_owned).to_vec();
        let told = Program::Other(words).command().unwrap().output().await;
        let told = String::from_utf8_lossy(&told.unwrap().stdout).to_uppercase();
        assert!(told.contains("SYSTEMROOT=") && !told.contains("USERPROFILE="));
    }
}
