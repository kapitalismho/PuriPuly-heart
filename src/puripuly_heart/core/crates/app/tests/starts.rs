mod running;

use std::fs::OpenOptions;
use std::os::windows::fs::OpenOptionsExt;
use std::path::Path;
use std::process::{Child, Command};
use std::time::{Duration, Instant};

use puripuly_settings::{OscMode, Settings};

const SOON: Duration = Duration::from_secs(10);

async fn start_in_foreground(settings: &Path) -> Child {
    let mut command = Command::new(env!("CARGO_BIN_EXE_puripuly"));
    command.arg("--config").arg(settings).args(["app", "start"]);
    running::launch(&mut command, settings).await.0
}

async fn until_the_core_is_gone(settings: &Path) {
    let began = Instant::now();
    while let Ok(Some(_)) = puripuly_host::discover(settings).await {
        assert!(began.elapsed() < SOON, "the core stayed");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_core_waits_for_settings_another_program_is_reading() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("settings.json");
    let mut settings = Settings::default();
    settings.intent.osc.connection_mode = OscMode::Manual;
    settings.set_telemetry(false);
    puripuly_settings::save(&path, &settings).unwrap();
    let held = OpenOptions::new()
        .read(true)
        .share_mode(0)
        .open(&path)
        .unwrap();
    let release = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(500)).await;
        drop(held);
    });

    let mut command = Command::new(env!("CARGO_BIN_EXE_PuriPulyHeartCore"));
    let (mut core, _) = running::start(&mut command, &path).await;
    let was_held = release.is_finished();
    core.kill().unwrap();
    core.wait().unwrap();

    assert!(was_held);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_command_line_and_its_core_end_together() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("settings.json");
    let mut settings = Settings::default();
    settings.intent.osc.connection_mode = OscMode::Manual;
    settings.set_telemetry(false);
    puripuly_settings::save(&path, &settings).unwrap();

    let mut asked = start_in_foreground(&path).await;
    puripuly_host::ask_to_close(asked.id());
    let code = tokio::task::spawn_blocking(move || asked.wait().unwrap().code());
    let code = tokio::time::timeout(SOON, code).await.unwrap().unwrap();
    assert_eq!(code, Some(0));
    until_the_core_is_gone(&path).await;

    let mut killed = start_in_foreground(&path).await;
    killed.kill().unwrap();
    killed.wait().unwrap();
    until_the_core_is_gone(&path).await;
}
