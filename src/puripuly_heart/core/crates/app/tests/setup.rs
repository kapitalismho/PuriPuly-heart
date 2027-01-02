use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use puripuly_settings::{OscMode, Settings};
use serde_json::{Value, json};

fn core(settings: &Path) -> Command {
    let folder = settings.parent().unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_PuriPulyHeartCore"));
    command.arg("--config").arg(settings);
    for name in ["LOCALAPPDATA", "APPDATA", "USERPROFILE"] {
        command.env(name, folder);
    }
    command
}

fn choose(settings: &Path, choice: &str) -> Output {
    let words = ["installer-telemetry-preference", choice];
    core(settings).args(words).output().unwrap()
}

fn document(settings: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(settings).unwrap()).unwrap()
}

fn stored(settings: &Path) -> Settings {
    puripuly_settings::load(settings).unwrap().settings
}

#[test]
fn the_choice_made_in_setup_is_stored() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("settings.json");

    assert_eq!(choose(&path, "disable").status.code(), Some(0));
    let first = stored(&path);
    assert!(!first.intent.telemetry.enabled);
    assert_eq!(first.state.telemetry.anonymous_id, None);
    assert!(!first.state.main_input_hint.first_launch_completed);

    let mut old = document(&path);
    old["settings_version"] = json!(24);
    old["intent"]["ui"]["locale"] = json!("ja");
    old["intent"]["telemetry"] = json!({ "consent": "decline" });
    std::fs::write(&path, old.to_string()).unwrap();
    assert_eq!(choose(&path, "enable").status.code(), Some(0));
    let enabled = stored(&path);
    let id = enabled.state.telemetry.anonymous_id.clone();
    assert!(enabled.intent.telemetry.enabled && id.is_some());
    assert_eq!(enabled.intent.ui.locale, "ja");

    assert_eq!(choose(&path, "enable").status.code(), Some(0));
    assert_eq!(stored(&path).state.telemetry.anonymous_id, id);
}

#[test]
fn a_damaged_file_does_not_stop_setup_and_keeps_an_opt_out() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("settings.json");
    for choice in ["enable", "disable"] {
        std::fs::write(&path, "{not-json").unwrap();
        assert_eq!(choose(&path, choice).status.code(), Some(0));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{not-json");
    }

    puripuly_settings::save(&path, &Settings::default()).unwrap();
    let mut refused = document(&path);
    refused["intent"]["ui"] = json!("damaged");
    std::fs::write(&path, refused.to_string()).unwrap();
    assert_eq!(choose(&path, "disable").status.code(), Some(0));
    refused["intent"]["telemetry"]["enabled"] = json!(false);
    assert_eq!(document(&path), refused);
    let reset = puripuly_settings::reset(&path).unwrap().settings;
    assert!(!reset.intent.telemetry.enabled);
}

#[test]
fn a_file_that_cannot_be_read_stops_setup() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("settings.json");
    std::fs::create_dir(&path).unwrap();
    let output = choose(&path, "disable");
    assert_eq!(output.status.code(), Some(23));
    assert_eq!(
        String::from_utf8(output.stderr).unwrap().trim_end(),
        "installer_telemetry_preference operation=disable status=failure failure_category=read_failed"
    );
}

#[test]
fn a_running_core_keeps_the_choice() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("settings.json");
    let ready = folder.path().join("ready.json");
    let mut settings = Settings::default();
    settings.intent.osc.connection_mode = OscMode::Manual;
    settings.set_telemetry(false);
    puripuly_settings::save(&path, &settings).unwrap();
    let mut running = core(&path)
        .arg("run-headless")
        .arg("--ready-file")
        .arg(&ready)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let began = Instant::now();
    while !ready.exists() && began.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(20));
    }

    let enabled = choose(&path, "enable").status.code();
    let id = stored(&path).state.telemetry.anonymous_id;
    let disabled = choose(&path, "disable").status.code();
    let stop = ["cli", "--config", path.to_str().unwrap(), "app", "stop"];
    let stopped = Command::new(env!("CARGO_BIN_EXE_PuriPulyHeartCore"))
        .args(stop)
        .output()
        .unwrap();
    if !stopped.status.success() {
        running.kill().unwrap();
    }
    running.wait().unwrap();

    assert_eq!((enabled, disabled), (Some(0), Some(0)));
    assert!(id.is_some());
    assert!(stopped.status.success());
    let last = stored(&path);
    assert!(!last.intent.telemetry.enabled);
    assert_eq!(last.state.telemetry.anonymous_id, None);
}
