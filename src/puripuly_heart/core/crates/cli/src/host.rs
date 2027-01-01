use std::ffi::OsString;
use std::io;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use puripuly_messages::Map;
use puripuly_messages::request::Method;
use serde_json::Value;
use tokio::time::{Instant, sleep};
use uuid::Uuid;

use crate::commands::{object, status_code, terminal};
use crate::connection::Connection;
use crate::output::{Error, emit};
use crate::process::{self, Process};
use crate::{Environment, Instance};

const POLL: Duration = Duration::from_millis(50);
const FAILED: i32 = 1;

pub struct Stop {
    pub request_id: Option<String>,
    pub no_wait: bool,
}

pub async fn stop(
    environment: &impl Environment,
    connection: &impl Connection,
    settings: &Path,
    instance: &Instance,
    limit: Duration,
    options: Stop,
) -> Result<i32, Error> {
    let status = connection
        .request(
            Method::Query {
                name: "app.status".into(),
                values: Map::new(),
            },
            limit,
        )
        .await?;
    let process_id = status
        .get("host_pid")
        .and_then(Value::as_u64)
        .and_then(|id| u32::try_from(id).ok())
        .filter(|id| *id > 0)
        .ok_or_else(|| Error::malformed("Host status omitted its process identity"))?;
    let process = Process::open(process_id)?.ok_or_else(|| {
        Error::new(
            "instance_unavailable",
            "Control host exited before shutdown could be requested",
        )
    })?;
    let request_id = options
        .request_id
        .unwrap_or_else(|| Uuid::new_v4().simple().to_string());
    let submitted = Method::Submit {
        name: "app.stop".into(),
        values: Map::new(),
        request_id: request_id.clone(),
        expected_revision: None,
    };
    let receipt = match connection.request(submitted, limit).await {
        Ok(receipt) => receipt,
        Err(error) if error.leaves_execution_unknown() => {
            emit(object([
                ("status", "unknown_execution".into()),
                ("instance_id", instance.instance_id.as_str().into()),
                ("request_id", request_id.into()),
                (
                    "message",
                    "Shutdown request may have been accepted; inspect host status before retrying"
                        .into(),
                ),
            ]))?;
            return Ok(7);
        }
        Err(error) => return Err(error),
    };
    terminal(&receipt, "Shutdown receipt omitted terminal state")?;
    let accepted = matches!(
        receipt.get("status").and_then(Value::as_str),
        Some("accepted" | "running" | "applied")
    );
    if !accepted || options.no_wait {
        let code = status_code(&receipt, !accepted);
        emit(receipt)?;
        return code;
    }
    let operation_id = receipt
        .get("operation_id")
        .cloned()
        .ok_or_else(|| Error::malformed("Shutdown receipt omitted its operation ID"))?;

    let deadline = Instant::now() + limit;
    while Instant::now() < deadline {
        if process.has_exited()
            && environment
                .discover(settings)
                .await?
                .is_none_or(|next| next.instance_id != instance.instance_id)
        {
            emit(object([
                ("status", "stopped".into()),
                ("terminal", true.into()),
                ("instance_id", instance.instance_id.as_str().into()),
                ("operation_id", operation_id),
                ("cleanup_outcome", "unobserved".into()),
            ]))?;
            return Ok(0);
        }
        sleep(POLL).await;
    }
    emit(object([
        ("status", "unknown_execution".into()),
        ("instance_id", instance.instance_id.as_str().into()),
        ("operation_id", operation_id),
        (
            "message",
            "Shutdown requested, but host process termination was not observed".into(),
        ),
    ]))?;
    Ok(7)
}

pub fn run_in_foreground(environment: impl Environment, settings: &Path) -> Result<i32, Error> {
    environment.end_children_with_this_process()?;
    let mut core = Command::new(environment.core_program())
        .args(["run-headless", "--attach-console", "--config"])
        .arg(settings)
        .spawn()?;
    process::leave_console_events_to(core.id());
    let _requests = environment.pass_close_requests_to(core.id())?;
    Ok(core.wait()?.code().unwrap_or(FAILED))
}

pub async fn start_in_background(
    environment: &impl Environment,
    settings: &Path,
    limit: Duration,
) -> Result<i32, Error> {
    if environment.discover(settings).await?.is_some() {
        return Err(Error::new(
            "instance_already_running",
            "Application host already owns these settings",
        ));
    }
    let ready = ReadyFile(
        std::env::temp_dir().join(format!("puripuly-ready-{}.json", Uuid::new_v4().simple())),
    );
    let arguments: [OsString; 5] = [
        "run-headless".into(),
        "--config".into(),
        settings.into(),
        "--ready-file".into(),
        ready.0.as_os_str().into(),
    ];
    let process = Process::start_detached(&environment.core_program(), &arguments)?;
    let deadline = Instant::now() + limit;
    while Instant::now() < deadline {
        let exit = process.exit_code()?;
        if let Some(status) = ready.read()? {
            return started(environment, settings, &process, &status).await;
        }
        if let Some(code) = exit {
            return Err(Error::new(
                "startup_failed",
                format!("Application exited during startup (exit {code})"),
            ));
        }
        sleep(POLL).await;
    }
    Err(Error::new(
        "startup_unknown",
        "Startup did not complete before timeout; check app status before retrying",
    ))
}

async fn started(
    environment: &impl Environment,
    settings: &Path,
    process: &Process,
    status: &Map,
) -> Result<i32, Error> {
    let text = |name| status.get(name).and_then(Value::as_str);
    if text("state") != Some("ready") {
        let reason = text("reason").unwrap_or("unknown");
        return Err(Error::new(
            "startup_failed",
            format!("Application failed to start ({reason})"),
        ));
    }
    let instance = environment
        .discover(settings)
        .await?
        .filter(|instance| text("instance_id") == Some(&instance.instance_id))
        .ok_or_else(|| {
            Error::new(
                "startup_failed",
                "Host readiness did not match secure discovery",
            )
        })?;
    emit(object([
        ("status", "ready".into()),
        ("instance_id", instance.instance_id.into()),
        ("pid", process.id.into()),
    ]))?;
    Ok(0)
}

struct ReadyFile(std::path::PathBuf);

impl ReadyFile {
    fn read(&self) -> Result<Option<Map>, Error> {
        match std::fs::read(&self.0) {
            Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }
}

impl Drop for ReadyFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
