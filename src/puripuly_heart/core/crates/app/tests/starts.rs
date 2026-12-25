mod running;

use std::fs::OpenOptions;
use std::os::windows::fs::OpenOptionsExt;
use std::process::Command;
use std::time::Duration;

use puripuly_settings::{OscMode, Settings};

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
