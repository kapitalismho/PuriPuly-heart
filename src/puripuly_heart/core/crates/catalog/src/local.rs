use std::collections::BTreeMap;

use puripuly_base::Channel;
use puripuly_settings::Settings;
use puripuly_view::{COHERE_GPU, ModelPurpose, ModelState, ModelStatus, QWEN_GPU, needed_model};
use serde_json::{Value, json};

use crate::arguments::Backend;
use crate::diagnostics::Diagnostic;
use crate::receipt::{Outcome, Status};

pub type ModelFailures = BTreeMap<&'static str, Diagnostic>;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuState {
    pub state: Option<&'static str>,
    pub phase: &'static str,
    pub devices: Vec<GpuFound>,
    pub looked: bool,
    pub look_failure: Option<&'static str>,
    pub origin: &'static str,
    pub pending: Vec<Channel>,
    pub active: Vec<Channel>,
    pub backend: Option<String>,
    pub device: Option<String>,
    pub model: Option<&'static str>,
    pub failure_code: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuFound {
    pub id: String,
    pub registry_index: i64,
    pub name: String,
    pub description: String,
    pub device_type: String,
    pub memory_total_bytes: i64,
    pub memory_free_bytes: i64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GemmaState {
    pub state: &'static str,
    pub backend: Option<&'static str>,
    pub percent: Option<u8>,
    pub failure: Option<Diagnostic>,
    pub model: Option<&'static str>,
    pub route: Option<&'static str>,
    pub device_id: Option<String>,
    pub device_name: Option<String>,
    pub reason: Option<&'static str>,
    pub fetches_cuda: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Installed {
    pub installed: Vec<&'static str>,
    pub failed: Vec<(&'static str, String)>,
    pub cancelled: bool,
    pub failures: Vec<Diagnostic>,
}

pub fn model_backend(id: &str) -> Backend {
    if [QWEN_GPU, COHERE_GPU].contains(&id) {
        Backend::Gpu
    } else {
        Backend::Cpu
    }
}

pub fn needed_models(
    settings: &Settings,
    channels: &[Channel],
    backend: Backend,
) -> Vec<&'static str> {
    let mut needed: Vec<_> = channels
        .iter()
        .filter_map(|channel| needed_model(settings, *channel))
        .filter(|id| model_backend(id) == backend)
        .collect();
    needed.dedup();
    needed
}

fn names(channels: &[Channel]) -> Vec<&'static str> {
    channels.iter().map(|channel| channel.as_str()).collect()
}

impl GpuFound {
    fn to_json(&self) -> Value {
        json!({
            "device_id": self.id,
            "registry_index": self.registry_index,
            "name": self.name,
            "description": self.description,
            "device_type": self.device_type,
            "memory_total_bytes": self.memory_total_bytes,
            "memory_free_bytes": self.memory_free_bytes,
        })
    }
}

impl GpuState {
    pub fn state_json(&self) -> Value {
        json!({
            "ui_state": self.state,
            "devices": self.devices.iter().map(GpuFound::to_json).collect::<Vec<_>>(),
            "discovery_attempted": self.looked,
            "discovery_failed": self.look_failure.is_some(),
            "discovery_failure_state": self.look_failure,
            "discovery_origin": self.origin,
            "pending_channels": names(&self.pending),
        })
    }

    pub(crate) fn runtime_json(&self) -> Value {
        json!({
            "phase": self.phase,
            "devices": self.devices.iter().map(GpuFound::to_json).collect::<Vec<_>>(),
            "active_channels": names(&self.active),
            "model_resident": self.model.is_some(),
            "failure_code": self.failure_code,
            "configured_model_id": self.model,
            "resolved_device_id": self.device,
            "effective_backend": self.backend,
        })
    }
}

impl GemmaState {
    pub fn to_json(&self) -> Value {
        json!({
            "state": self.state,
            "backend": self.backend,
            "progress_percent": self.percent,
            "failure_diagnostics": self.failure.as_ref().map(Diagnostic::to_json),
            "recovery_diagnostics": [],
            "secondary_diagnostics": [],
            "recovery_diagnostics_truncated": false,
            "secondary_diagnostics_truncated": false,
            "model_id": self.model,
            "effective_backend": self.route,
            "device_id": self.device_id,
            "device_name": self.device_name,
            "backend_reason": self.reason,
            "runtime_download": self.fetches_cuda.then_some("cuda"),
        })
    }
}

fn failure(model: &ModelState, failures: &ModelFailures) -> Option<Value> {
    failures.get(model.asset.id).map(Diagnostic::to_json)
}

fn recognition(models: &[ModelState]) -> impl Iterator<Item = &ModelState> {
    models
        .iter()
        .filter(|model| model.asset.purpose == ModelPurpose::Recognition)
}

fn integrity(model: &ModelState) -> &'static str {
    match model.status {
        ModelStatus::Unchecked => "not_requested",
        ModelStatus::Installed => "ready",
        ModelStatus::Invalid => "invalid",
        _ => "missing",
    }
}

fn operation(model: &ModelState) -> &'static str {
    match (model.status, model.failure.as_deref()) {
        (ModelStatus::Downloading | ModelStatus::Importing, _) => "downloading",
        (_, None) => "idle",
        (_, Some("cancelled")) => "cancelled",
        (_, Some(_)) => "download_failed",
    }
}

pub(crate) fn recognition_choices(models: &[ModelState]) -> Vec<Value> {
    recognition(models)
        .map(|model| {
            let status = match operation(model) {
                "idle" => integrity(model),
                operation => operation,
            };
            json!({
                "id": model.asset.id,
                "backend": model_backend(model.asset.id).as_str(),
                "status": status,
                "available": model.status == ModelStatus::Installed,
            })
        })
        .collect()
}

pub fn recognition_models(
    settings: &Settings,
    models: &[ModelState],
    failures: &ModelFailures,
) -> Value {
    let states: Vec<Value> = recognition(models)
        .map(|model| {
            json!({
                "model_id": model.asset.id,
                "backend": model_backend(model.asset.id).as_str(),
                "integrity": integrity(model),
                "operation": operation(model),
                "failure_diagnostics": failure(model, failures),
            })
        })
        .collect();
    let activities: Vec<Value> = recognition(models)
        .filter(|model| model.status == ModelStatus::Downloading)
        .map(|model| {
            json!({
                "backend": model_backend(model.asset.id).as_str(),
                "model_id": model.asset.id,
                "progress_percent": model.progress_percent,
            })
        })
        .collect();
    json!({
        "models": states,
        "required_cpu_model_ids":
            needed_models(settings, &[Channel::Own, Channel::Peer], Backend::Cpu),
        "gpu_model_id": QWEN_GPU,
        "activities": activities,
    })
}

pub fn model_asset(model: &ModelState, failures: &ModelFailures) -> Value {
    let asset = &model.asset;
    json!({
        "model_id": asset.id,
        "name": asset.name,
        "purpose": model.asset.purpose.as_str(),
        "size_bytes": asset.size_bytes,
        "status": model.status.as_str(),
        "progress_percent": model.progress_percent,
        "failure_code": model.failure,
        "importable": asset.importable,
        "required_files": asset.required_files,
        "failure_diagnostics": failure(model, failures),
        "recovery_diagnostics": [],
        "secondary_diagnostics": [],
    })
}

impl Outcome {
    pub fn installed(result: Installed, models: Value) -> Self {
        let status = if result.cancelled {
            Status::Cancelled
        } else if result.failed.is_empty() {
            Status::Applied
        } else {
            Status::Degraded
        };
        let (failed, codes): (Vec<_>, Vec<_>) = result.failed.into_iter().unzip();
        let (first, rest) = result
            .failures
            .split_first()
            .map_or((None, &[][..]), |(first, rest)| (Some(first), rest));
        Self::new(status)
            .with("models", models)
            .with("installed_model_ids", result.installed)
            .with("failed_model_ids", failed)
            .with("failure_codes", codes)
            .with("failure_diagnostics", json!(first.map(Diagnostic::to_json)))
            .with("recovery_diagnostics", json!([]))
            .with(
                "secondary_diagnostics",
                rest.iter().map(Diagnostic::to_json).collect::<Vec<_>>(),
            )
    }

    fn called_off(done: bool, without: &str) -> Self {
        if done {
            Self::new(Status::Cancelled).with("reason", Value::Null)
        } else {
            Self::new(Status::Rejected).with("reason", without)
        }
    }

    pub fn install_called_off(backend: Backend, done: bool) -> Self {
        Self::called_off(done, "no_active_install").with("backend", backend.as_str())
    }

    pub fn download_called_off(model: &str, done: bool) -> Self {
        Self::called_off(done, "no_active_download").with("model_id", model)
    }

    pub fn gemma_called_off(done: bool) -> Self {
        Self::called_off(done, "no_active_preparation")
    }

    pub fn gpus_looked_for(state: &GpuState) -> Self {
        let status = match state.look_failure {
            Some("unsupported") => Status::ActionRequired,
            Some(_) => Status::Failed,
            None if state.looked && state.devices.is_empty() => Status::ActionRequired,
            None => Status::Applied,
        };
        Self::new(status).with("gpu", state.state_json())
    }

    pub fn gpu_retried(state: &GpuState) -> Self {
        let status = if state.look_failure.is_some() {
            Status::Degraded
        } else {
            Status::Applied
        };
        Self::new(status).with("gpu", state.state_json())
    }
}
