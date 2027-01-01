use std::fs::{File, read_to_string};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const START: Duration = Duration::from_secs(20);
const SHOWN: usize = 40;

pub async fn start(command: &mut Command, settings: &Path) -> (Child, String) {
    command.arg("run-headless").arg("--config").arg(settings);
    launch(command, settings).await
}

pub async fn launch(command: &mut Command, settings: &Path) -> (Child, String) {
    let folder = settings.parent().unwrap();
    let errors = folder.join("stderr.txt");
    for name in ["LOCALAPPDATA", "APPDATA", "USERPROFILE"] {
        command.env(name, folder);
    }
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(File::create(&errors).unwrap())
        .spawn()
        .unwrap();
    let began = Instant::now();
    loop {
        let found = puripuly_host::discover(settings).await;
        if let Ok(Some(found)) = found {
            return (child, found.pipe);
        }
        let ended = child.try_wait().unwrap();
        if ended.is_some() || began.elapsed() > START {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "the core never came within {:?}\nended by itself: {ended:?}\nlast answer: {found:?}\nstderr:\n{}\nlog:\n{}",
                began.elapsed(),
                end_of(&errors),
                end_of(&folder.join("puripuly-heart").join("puripuly_heart.log")),
            );
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn end_of(file: &Path) -> String {
    match read_to_string(file) {
        Ok(text) => {
            let lines: Vec<_> = text.lines().collect();
            lines[lines.len().saturating_sub(SHOWN)..].join("\n")
        }
        Err(error) => format!("{}: {error}", file.display()),
    }
}
