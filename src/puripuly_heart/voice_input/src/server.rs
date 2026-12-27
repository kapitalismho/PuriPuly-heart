#[cfg(windows)]
#[path = "../../process_names.rs"]
mod names;

#[cfg(windows)]
pub fn may_run(program: &str) -> bool {
    !names::running(program).is_ok_and(|running| running.is_empty())
}

#[cfg(not(windows))]
pub fn may_run(_program: &str) -> bool { true }

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::{env, fs, process::{Command, Stdio}};

    #[test]
    fn the_program_is_noticed_for_as_long_as_it_runs() {
        const PROGRAM: &str = "puripuly-stand-in-server.exe";
        let folder = env::temp_dir().join(format!("puripuly-server-{}", std::process::id()));
        fs::create_dir(&folder).unwrap();
        let system = env::var("SystemRoot").unwrap();
        fs::copy(format!("{system}\\System32\\ping.exe"), folder.join(PROGRAM)).unwrap();
        assert!(!may_run(PROGRAM));
        let mut child = Command::new(folder.join(PROGRAM)).args(["-n", "30", "127.0.0.1"])
            .stdout(Stdio::null()).spawn().unwrap();
        let seen = [may_run(PROGRAM), may_run(PROGRAM)];
        child.kill().unwrap();
        child.wait().unwrap();
        let exited = may_run(PROGRAM);
        drop(child);
        let after = may_run(PROGRAM);
        fs::remove_dir_all(&folder).unwrap();
        assert_eq!((seen, exited, after), ([true; 2], false, false));
    }
}
