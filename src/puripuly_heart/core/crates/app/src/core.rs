use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use puripuly_control::{Control, Notice, Opening};
use puripuly_host::{Failures, Host, HostConfig, Launch, Refusal};
use puripuly_messages::Map;
use puripuly_secrets::SecretStore;
use puripuly_settings::{Keep, Keeper, LoadError, Loaded, Settings};
use puripuly_translation::extension;
use tokio::sync::{mpsc, watch};
use windows::Win32::Foundation::{ERROR_LOCK_VIOLATION, ERROR_SHARING_VIOLATION};

use crate::parts::{Parts, Started};

const FAILED: i32 = 1;
const INTERRUPTED: i32 = 130;
const HELD: Duration = Duration::from_secs(3);
const LOOK_AGAIN: Duration = Duration::from_millis(50);

pub fn run(config: HostConfig, reset_damaged_settings: bool) -> i32 {
    let runtime = match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("{error}");
            return FAILED;
        }
    };
    let code = runtime.block_on(serve(config, reset_damaged_settings));
    runtime.shutdown_background();
    code
}

async fn serve(config: HostConfig, reset_damaged_settings: bool) -> i32 {
    let (retained, records) = mpsc::unbounded_channel();
    let config = HostConfig {
        retained_failures: Some(retained),
        ..config
    };
    let claim = match Host::claim(config).await {
        Ok(Launch::Owner(claim)) => claim,
        Ok(Launch::Relay(relay)) => {
            relay.run().await;
            return 0;
        }
        Ok(Launch::Refused(refusal)) => {
            eprintln!("{}", reason(refusal));
            return FAILED;
        }
        Err(error) => {
            eprintln!("{error}");
            return FAILED;
        }
    };
    let failures = claim.failures();
    let path = claim.settings().to_owned();
    let loading = tokio::task::spawn_blocking({
        let (path, failures) = (path.clone(), failures.clone());
        move || load(&path, reset_damaged_settings, &failures)
    });
    let (settings, first_run) = match loading.await.expect("a panic ends the process") {
        Ok(loaded) => loaded,
        Err(error) => {
            claim.fail(error.reason(), &error.failure()).await;
            return FAILED;
        }
    };
    let location = &settings.intent.secrets;
    let secrets = SecretStore::open(
        &path,
        location.backend.as_str(),
        &location.encrypted_file_path,
    );
    let (settings, settings_now) = watch::channel(Arc::new(settings));
    let (keeper, keeps) = Keeper::new();
    let Started {
        parts,
        notices,
        chat,
        launch,
    } = Parts::start(
        settings_now,
        &path,
        &secrets,
        &keeper,
        failures.clone(),
        claim.log(),
    );
    let extensions = extension::default_directory();
    let opening = Opening::of(&claim, settings, first_run, secrets, extensions);
    let attended = claim.attended();
    let control = Control::start(opening, parts).await;
    chat.start(control.clone());
    tokio::spawn(tell(control.clone(), notices, records, keeps));
    let host = match claim.serve(Arc::new(control.clone())).await {
        Ok(host) => host,
        Err(error) => {
            eprintln!("{error}");
            control.close().await;
            return FAILED;
        }
    };
    let mut launching = launch.begin(control.clone(), attended);
    let code = tokio::select! {
        () = control.stop_requested() => 0,
        Ok(()) = interrupted() => INTERRUPTED,
    };
    host.stop_accepting();
    launching.shutdown().await;
    control.close().await;
    host.finish().await;
    code
}

async fn interrupted() -> io::Result<()> {
    let mut closed = tokio::signal::windows::ctrl_close()?;
    tokio::select! {
        asked = tokio::signal::ctrl_c() => asked,
        _ = closed.recv() => Ok(()),
    }
}

fn reason(refusal: Refusal) -> &'static str {
    match refusal {
        Refusal::Busy => "An earlier core with these settings is still closing",
        Refusal::AlreadyRunning => "Application host already owns these settings",
        Refusal::Foreign => "Another program holds the name of this core",
    }
}

fn load(
    path: &Path,
    reset_damaged: bool,
    failures: &Failures,
) -> Result<(Settings, bool), LoadError> {
    let opened = match open(path) {
        Err(error) if reset_damaged && error.is_damaged() => puripuly_settings::reset(path),
        opened => opened,
    };
    let mut settings = opened?.settings;
    let first_run = !settings.state.main_input_hint.first_launch_completed;
    if first_run {
        settings.state.main_input_hint.first_launch_completed = true;
        if let Err(error) = puripuly_settings::save(path, &settings) {
            failures.report(&error.failure());
            settings.state.main_input_hint.first_launch_completed = false;
        }
    }
    Ok((settings, first_run))
}

fn open(path: &Path) -> Result<Loaded, LoadError> {
    let deadline = Instant::now() + HELD;
    loop {
        match puripuly_settings::open(path) {
            Err(LoadError::Unreadable(error)) if is_held(&error) && Instant::now() < deadline => {
                std::thread::sleep(LOOK_AGAIN);
            }
            answer => return answer,
        }
    }
}

fn is_held(error: &io::Error) -> bool {
    let held = [ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION];
    held.iter()
        .any(|code| error.raw_os_error() == Some(code.0 as i32))
}

async fn tell(
    control: Control<Parts>,
    mut notices: mpsc::UnboundedReceiver<Notice>,
    mut records: mpsc::UnboundedReceiver<Map>,
    mut keeps: mpsc::UnboundedReceiver<Keep>,
) {
    loop {
        tokio::select! {
            Some(notice) = notices.recv() => control.notice(notice),
            Some(record) = records.recv() => control.failure_recorded(record),
            Some(keep) = keeps.recv() => control.keep(keep),
            else => return,
        }
    }
}
