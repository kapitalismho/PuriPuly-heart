use std::path::PathBuf;
use std::sync::Arc;

use puripuly_base::{Channel, Failure};
use puripuly_catalog::{
    Backend, CPU_MODELS, Diagnostic, GemmaState, GpuFound, GpuState, InvalidArguments, ModelSource,
    Outcome, Recognizer, Status, model_asset, model_backend, recognition_models,
};
use puripuly_gemma::{self as gemma, Stage as GemmaStage};
use puripuly_host::Failures;
use puripuly_listening::{Hearer, Phase, Waiting};
use puripuly_local::{self as local, Place, Stage};
use puripuly_messages::{AlertTone, Message};
use puripuly_models::{Package, Snapshot, Source, Status as Kept};
use puripuly_settings::{Connection, Settings, TranslationModel};
use puripuly_view::{
    GPU_PROVIDERS, GemmaFailure, GemmaNotice, Gpu, GpuNotice, GpuNoticeAction, GpuNoticeStatus,
    QWEN_GPU, RecognitionNotice, model_failure, required_models, required_models_for,
};
use serde_json::{Value, json};

use crate::answer::Answer;
use crate::core::{Core, Plan, Shared};
use crate::runtime::{ModelAction, Runtime};
use crate::schedule::Lane;
use crate::sound;

const CHANNELS: [Channel; 2] = [Channel::Own, Channel::Peer];
const GPU_MODELS: [Package; 2] = [Package::QwenGpu, Package::CohereGpu];
const MANUAL: &str = "manual_rediscovery";
const CANCELLED: &str = "cancelled";
const UNSUPPORTED: &str = "unsupported";

pub(crate) struct Machines {
    pub models: Arc<Snapshot>,
    pub gpu: local::Status,
    own: local::Status,
    peer: local::Status,
    pub gemma: Arc<gemma::Status>,
    looking: bool,
    looked: bool,
    look_failure: Option<&'static str>,
    origin: Option<&'static str>,
    told: Option<(&'static str, Option<u8>)>,
}

impl Default for Machines {
    fn default() -> Self {
        let idle = || local::Status {
            stage: Stage::Empty,
            model: None,
            gpus: None,
            backend: None,
            device: None,
            failure: None,
        };
        Self {
            models: Arc::default(),
            gpu: idle(),
            own: idle(),
            peer: idle(),
            gemma: Arc::default(),
            looking: false,
            looked: false,
            look_failure: None,
            origin: None,
            told: None,
        }
    }
}

impl Machines {
    pub fn lacks_gpu_model(&self, packages: &[Package]) -> bool {
        let lacks = |package: &Package| {
            let status = self.models.of(*package).status;
            GPU_MODELS.contains(package) && !matches!(status, Kept::Installed | Kept::Unchecked)
        };
        packages.iter().any(lacks)
    }
}

fn is_gpu(provider: &str) -> bool {
    GPU_PROVIDERS.contains(&provider)
}

fn provider(settings: &Settings, channel: Channel) -> Option<&str> {
    let provider = match channel {
        Channel::Own => &settings.intent.stt.provider,
        Channel::Peer => &settings.intent.peer_stt.provider,
    };
    (!settings.uses_direct_voice(channel)).then_some(provider.as_str())
}

fn chosen_gpu_models(settings: &Settings) -> Vec<&'static str> {
    gpu_models(settings, &CHANNELS)
}

fn gpu_models(settings: &Settings, channels: &[Channel]) -> Vec<&'static str> {
    let mut chosen: Vec<&'static str> = Vec::new();
    for channel in channels {
        let models = provider(settings, *channel)
            .filter(|provider| is_gpu(provider))
            .map_or(&[][..], required_models);
        for model in models {
            if !chosen.contains(model) {
                chosen.push(model);
            }
        }
    }
    chosen
}

fn needs_gpus(settings: &Settings) -> bool {
    let translation = &settings.intent.translation;
    !chosen_gpu_models(settings).is_empty()
        || translation.model == TranslationModel::ManagedGemma26b
        || (translation.model == TranslationModel::ManagedGemma
            && translation.connection == Connection::Gpu)
}

pub(crate) fn moves_gpus(before: &Settings, after: &Settings) -> bool {
    let of = |settings: &Settings| {
        let intent = &settings.intent;
        (
            chosen_gpu_models(settings),
            intent.translation.model.clone(),
            intent.translation.connection.clone(),
            intent.stt.gpu_device_id.clone(),
            intent.translation.gpu_device_id.clone(),
        )
    };
    needs_gpus(after) && of(before) != of(after)
}

fn percent(status: Kept) -> Option<u8> {
    match status {
        Kept::Downloading { percent } | Kept::Importing { percent } => Some(percent),
        _ => None,
    }
}

fn broke(snapshot: &Snapshot, package: Package) -> bool {
    let state = snapshot.of(package);
    state.status != Kept::Installed && state.failure.is_some_and(|why| why.code != CANCELLED)
}

impl Machines {
    pub fn moved(&mut self, channel: Channel, status: local::Status) {
        match channel {
            Channel::Own => self.own = status,
            Channel::Peer => self.peer = status,
        }
    }

    pub fn recognizer(&self, channel: Channel) -> Option<Recognizer> {
        let status = match channel {
            Channel::Own => &self.own,
            Channel::Peer => &self.peer,
        };
        matches!(status.stage, Stage::Ready(_)).then(|| Recognizer {
            model: status.model.map(local::Model::id),
            backend: status.backend.as_ref().map(ToString::to_string),
            device: status.device.as_ref().map(ToString::to_string),
        })
    }

    fn gpu_state(&self, settings: &Settings) -> (Option<&'static str>, Option<u8>) {
        let gpu_models = || GPU_MODELS.into_iter();
        let downloading = |package| match self.models.of(package).status {
            Kept::Downloading { percent } => Some(percent),
            _ => None,
        };
        if self.looking {
            return (Some("discovering"), None);
        }
        if let Some(percent) = downloading(Package::SpeechCuda) {
            return (Some("cuda_preparation"), Some(percent));
        }
        if let Some(percent) = gpu_models().find_map(downloading) {
            return (Some("installing"), Some(percent));
        }
        if gpu_models().any(|package| broke(&self.models, package)) {
            return (Some("install_failed"), None);
        }
        if let Some(why) = self.look_failure {
            return (Some(why), None);
        }
        if self.gpu.failure.is_some() {
            let device = &settings.intent.stt.gpu_device_id;
            let physical = local::gpu::physical(device);
            let gone = device != "auto"
                && self
                    .gpu
                    .gpus
                    .as_ref()
                    .is_some_and(|gpus| gpus.iter().all(|gpu| &*gpu.id != physical));
            let state = if gone {
                "unavailable_device"
            } else {
                "activation_failed"
            };
            return (Some(state), None);
        }
        let state = match self.gpu.stage {
            Stage::Ready(_) => "ready",
            Stage::Loading(_) | Stage::Fetching => "loading",
            _ if !self.looked => return (None, None),
            _ => {
                let shown = chosen_gpu_models(settings)
                    .first()
                    .map_or(QWEN_GPU, |id| id);
                let status = Package::from_id(shown).map(|package| self.models.of(package).status);
                match status {
                    Some(Kept::Installed) => "installed",
                    Some(Kept::Invalid) => "invalid",
                    _ => "not_installed",
                }
            }
        };
        (Some(state), None)
    }

    pub fn gpu_refusal(&self, settings: &Settings, wanted: &[Channel]) -> Option<&'static str> {
        let models = gpu_models(settings, wanted);
        if models.len() > 1 {
            return Some("model_change_requires_quiesce");
        }
        if models.is_empty() || !self.looked {
            return None;
        }
        let device = &settings.intent.stt.gpu_device_id;
        let found = self.gpu.gpus.as_deref().unwrap_or_default();
        let usable = if device == "auto" {
            !found.is_empty()
        } else {
            let physical = local::gpu::physical(device);
            found.iter().any(|gpu| &*gpu.id == physical)
        };
        (self.look_failure.is_some() || !usable).then_some("gpu_device_unavailable")
    }

    pub fn gpu_notice(&self, settings: &Settings) -> Option<GpuNotice> {
        let (state, percent) = self.gpu_state(settings);
        let percent = percent.unwrap_or_default();
        let (status, action) = match state? {
            "cuda_preparation" => (GpuNoticeStatus::CudaPreparation { percent }, None),
            "installing" => (GpuNoticeStatus::Installing { percent }, None),
            "install_failed" => (GpuNoticeStatus::InstallFailed, None),
            UNSUPPORTED if self.origin == Some(MANUAL) => (GpuNoticeStatus::Unsupported, None),
            "discovery_failed" => (
                GpuNoticeStatus::DiscoveryFailed,
                Some(GpuNoticeAction::Rediscover),
            ),
            "unavailable_device" => (GpuNoticeStatus::UnavailableDevice, None),
            "activation_failed" => (
                GpuNoticeStatus::ActivationFailed,
                Some(GpuNoticeAction::Restart),
            ),
            _ => return None,
        };
        Some(GpuNotice { status, action })
    }

    pub fn tell_gpu(&mut self, settings: &Settings) {
        let (state, percent) = self.gpu_state(settings);
        let Some(state) = state else { return };
        if self.told.replace((state, percent)) == Some((state, percent)) {
            return;
        }
        let origin = self.origin.unwrap_or("runtime");
        match percent {
            Some(percent) => {
                log::info!("[GPU ASR] state={state} origin={origin} progress_percent={percent}");
            }
            None => log::info!("[GPU ASR] state={state} origin={origin}"),
        }
    }

    pub fn gpu_answer(&self, settings: &Settings, sound: &sound::Sound) -> GpuState {
        let uses = |channel: &Channel| {
            provider(settings, *channel).is_some_and(is_gpu) && sound.of(*channel).wanted
        };
        let model = self.gpu.model.filter(|model| model.place() == Place::Gpu);
        let resident = matches!(self.gpu.stage, Stage::Ready(_));
        GpuState {
            state: self.gpu_state(settings).0,
            phase: match self.gpu.stage {
                _ if self.look_failure == Some(UNSUPPORTED) => UNSUPPORTED,
                _ if self.look_failure.is_some() || self.gpu.failure.is_some() => "failed",
                Stage::Empty if self.looked => "available",
                Stage::Empty => "inactive",
                Stage::Looking => "discovering",
                Stage::Fetching => "preparing",
                Stage::Loading(_) => "loading",
                Stage::Ready(_) => "ready",
                Stage::Stopping => "stopping",
            },
            devices: self
                .gpu
                .gpus
                .iter()
                .flat_map(|gpus| gpus.iter())
                .map(|gpu| GpuFound {
                    id: gpu.id.to_string(),
                    registry_index: gpu.registry_index,
                    name: gpu.name.to_string(),
                    description: gpu.description.to_string(),
                    device_type: gpu.device_type.to_string(),
                    memory_total_bytes: gpu.memory_total_bytes,
                    memory_free_bytes: gpu.memory_free_bytes,
                })
                .collect(),
            looked: self.looked,
            look_failure: self.look_failure,
            origin: self.origin.unwrap_or("settings"),
            pending: CHANNELS
                .into_iter()
                .filter(uses)
                .filter(|channel| sound.of(*channel).phase == Phase::Starting(Waiting::Model))
                .collect(),
            active: CHANNELS
                .into_iter()
                .filter(uses)
                .filter(|channel| sound.of(*channel).phase == Phase::On)
                .collect(),
            backend: self.gpu.backend.as_ref().map(ToString::to_string),
            device: self.gpu.device.as_ref().map(ToString::to_string),
            model: model.filter(|_| resident).map(local::Model::id),
            failure_code: self
                .gpu
                .failure
                .as_ref()
                .map(|trouble| trouble.code.to_string()),
        }
    }

    pub fn gemma_answer(&self, failures: &Failures) -> GemmaState {
        Self::gemma_state(&self.gemma, failures)
    }

    fn gemma_state(status: &gemma::Status, failures: &Failures) -> GemmaState {
        let selection = status.selection.as_ref();
        GemmaState {
            state: status.stage.as_str(),
            backend: selection.map(gemma::Selection::backend),
            percent: match status.stage {
                GemmaStage::Downloading { percent }
                | GemmaStage::DownloadingRuntime { percent } => Some(percent),
                _ => None,
            },
            failure: status
                .failure
                .as_ref()
                .map(|failure| Diagnostic(failures.report(failure))),
            model: selection.map(|selection| selection.model().package().id()),
            route: status.route.map(gemma::Route::as_str),
            device_id: status.device_id.as_ref().map(ToString::to_string),
            device_name: status.device_name.as_ref().map(ToString::to_string),
            reason: status.reason.map(gemma::Reason::as_str),
            fetches_cuda: matches!(status.stage, GemmaStage::DownloadingRuntime { .. }),
        }
    }

    pub fn gemma_notice(&self) -> Option<GemmaNotice> {
        let status = &self.gemma;
        Some(match status.stage {
            GemmaStage::Idle | GemmaStage::Ready => return None,
            GemmaStage::Checking => GemmaNotice::Checking,
            GemmaStage::Downloading { percent } => GemmaNotice::Downloading { percent },
            GemmaStage::DownloadingRuntime { percent } => {
                GemmaNotice::DownloadingRuntime { percent }
            }
            GemmaStage::Preparing => GemmaNotice::Preparing,
            GemmaStage::Cancelled => GemmaNotice::Cancelled,
            GemmaStage::Failed => {
                let selection = status.selection.as_ref();
                let only_gpu =
                    selection.is_some_and(|chosen| chosen.model() == gemma::Model::Moe26b);
                GemmaNotice::Failed(if status.blames_program_files {
                    GemmaFailure::RuntimeFiles
                } else if only_gpu {
                    GemmaFailure::GpuOnly
                } else {
                    GemmaFailure::Other
                })
            }
        })
    }

    pub fn model_failures(&self, failures: &Failures) -> puripuly_catalog::ModelFailures {
        Package::MODELS
            .into_iter()
            .filter_map(|package| {
                let failure = self.models.of(package).failure?;
                Some((package.id(), Diagnostic(failures.report(&failure))))
            })
            .collect()
    }
}

impl<R: Runtime> Core<R> {
    pub fn recognition_notice(&self) -> Option<RecognitionNotice> {
        let of = |channel| provider(&self.settings, channel).unwrap_or_default();
        let (own, peer) = (of(Channel::Own), of(Channel::Peer));
        let on_cpu = |name: &str| puripuly_view::is_local(name) && !is_gpu(name);
        let consented = self.settings.state.peer_translation.eula_accepted;
        let (talk, listen) = (&self.sound.talk, &self.sound.listen);
        let own_local = puripuly_view::is_local(own);
        let peer_local = puripuly_view::is_local(peer) && listen.wanted && consented;
        let loads = |phase: Phase| {
            matches!(
                phase,
                Phase::Starting(Waiting::Recognition | Waiting::Sound)
            )
        };
        if talk.wanted && own_local && loads(talk.phase) {
            return Some(RecognitionNotice::OwnLoading);
        }
        if peer_local && loads(listen.phase) {
            return Some(RecognitionNotice::PeerLoading);
        }
        if talk.phase == Phase::Failed && own_local {
            return Some(RecognitionNotice::StartFailed);
        }
        let mut needed: Vec<&'static str> = Vec::new();
        let mut include = |name: &str, language: &str| {
            for id in required_models_for(name, language) {
                if !needed.contains(&id) {
                    needed.push(id);
                }
            }
        };
        if own_local && on_cpu(own) {
            include(own, &self.settings.intent.languages.source_language);
        }
        if peer_local && on_cpu(peer) {
            include(peer, self.settings.intent.languages.effective_peer_source());
        }
        if needed.is_empty() {
            return None;
        }
        let states = || {
            needed.iter().filter_map(|id| {
                Some((
                    (*id).to_owned(),
                    self.machines.models.of(Package::from_id(id)?),
                ))
            })
        };
        let downloading = states().find_map(|(model, state)| {
            let percent = percent(state.status)?;
            Some(RecognitionNotice::Downloading {
                model,
                percent: Some(percent),
            })
        });
        let failed = || {
            states()
                .find(|(_, state)| {
                    state.status != Kept::Installed
                        && state
                            .failure
                            .as_ref()
                            .is_some_and(|failure| failure.code != CANCELLED)
                })
                .map(|(model, _)| RecognitionNotice::DownloadFailed { model })
        };
        let is = |status: Kept| {
            states()
                .find(|(_, state)| state.status == status)
                .map(|(model, _)| model)
        };
        downloading
            .or_else(failed)
            .or_else(|| is(Kept::Invalid).map(|model| RecognitionNotice::Invalid { model }))
            .or_else(|| is(Kept::Missing).map(|model| RecognitionNotice::Missing { model }))
    }

    pub fn models_moved(&mut self, snapshot: Arc<Snapshot>) {
        if Arc::ptr_eq(&self.machines.models, &snapshot) {
            return;
        }
        let before = std::mem::replace(&mut self.machines.models, snapshot.clone());
        for package in Package::MODELS {
            let (old, new) = (before.of(package), snapshot.of(package));
            if percent(old.status) != percent(new.status) {
                self.operations.progress(package.id(), percent(new.status));
            }
            let ended = matches!(old.status, Kept::Downloading { .. } | Kept::Preparing)
                && matches!(new.status, Kept::Missing | Kept::Invalid);
            if ended {
                let failed = new.failure.is_some_and(|known| known.code != CANCELLED);
                if self.give_up_waiting(package) && failed && !GPU_MODELS.contains(&package) {
                    let message = Message::new("local_stt.download_failed");
                    self.alerts.add(message, AlertTone::Error, None);
                }
            }
        }
        self.list_models();
        self.machines.tell_gpu(&self.settings);
    }

    fn give_up_waiting(&mut self, package: Package) -> bool {
        let mut waited = false;
        for channel in CHANNELS {
            let state = self.sound.of(channel);
            let waits = matches!(state.phase, Phase::Starting(Waiting::Model) | Phase::Failed);
            if state.wanted
                && waits
                && Hearer::new(&self.settings, channel)
                    .packages()
                    .contains(&package)
            {
                self.submit_own("capture.set", sound::stop_capture(channel));
                waited = true;
            }
        }
        waited
    }

    pub fn list_models(&mut self) {
        let models = crate::publish::models(&self.dictionary, &self.machines.models);
        if self.evidence.models != models {
            self.evidence_mut().models = models;
        }
    }

    pub fn gemma_moved(&mut self, failures: &Failures, status: Arc<gemma::Status>) {
        let before = std::mem::replace(&mut self.machines.gemma, status.clone());
        let told = |status: &gemma::Status| {
            (
                status.stage,
                status.route,
                status.reason,
                status.device_id.clone(),
                status.failure.as_ref().map(|failure| failure.id.clone()),
            )
        };
        if told(&before) == told(&status)
            || !matches!(
                status.stage,
                GemmaStage::Checking | GemmaStage::Ready | GemmaStage::Failed
            )
        {
            return;
        }
        if let Some(failure) = &status.failure {
            failures.report(failure);
        }
        let shown = match status.route {
            Some(gemma::Route::Vulkan) => "Vulkan",
            Some(gemma::Route::Cpu) => "CPU",
            _ => return,
        };
        if status.reason.is_some_and(gemma::Reason::is_fallback) {
            let message = Message::new("dashboard.managed_gemma_notice.fallback");
            self.alerts
                .add(message.with("backend", shown), AlertTone::Info, None);
        }
    }

    pub fn gpus_moved(&mut self, status: local::Status) {
        self.machines.gpu = status;
        self.list_gpus();
        self.machines.tell_gpu(&self.settings);
    }

    fn list_gpus(&mut self) {
        let found = self.machines.gpu.gpus.as_ref().map(|gpus| {
            gpus.iter()
                .map(|gpu| {
                    let described = gpu.description.trim();
                    Gpu {
                        id: gpu.id.to_string(),
                        name: if described.is_empty() {
                            gpu.name.to_string()
                        } else {
                            described.to_owned()
                        },
                        backend: gpu.name.to_string(),
                    }
                })
                .collect::<Vec<_>>()
        });
        if self.evidence.devices.recognition_gpus != found {
            self.evidence_mut().devices.recognition_gpus = found;
        }
    }
}

impl<R: Runtime> Shared<R> {
    pub fn look_for_gpus_if_needed(self: &Arc<Self>, origin: &'static str) {
        let needed = self.look(|core| {
            needs_gpus(&core.settings)
                && !core.machines.looking
                && (!core.machines.looked || core.machines.look_failure.is_some())
        });
        if needed {
            let shared = self.clone();
            self.spawn(async move { shared.look_for_gpus(origin).await });
        }
    }

    async fn list_translation_gpus(self: &Arc<Self>) {
        let adapters = self.runtime.gemma_adapters().await;
        self.change(|core| {
            let found = adapters
                .iter()
                .map(|adapter| Gpu {
                    id: adapter.id.to_string(),
                    name: adapter.name.to_string(),
                    backend: adapter.native_id.to_string(),
                })
                .collect();
            core.evidence_mut().devices.translation_gpus = Some(found);
        });
    }

    pub async fn look_for_gpus(self: &Arc<Self>, origin: &'static str) {
        self.change(|core| {
            core.machines.looking = true;
            core.machines.origin = Some(origin);
            core.machines.tell_gpu(&core.settings);
        });
        tokio::join!(self.runtime.look_for_gpus(), self.list_translation_gpus());
        self.change(|core| {
            let status = self.runtime.gpu_status();
            let machines = &mut core.machines;
            machines.looking = false;
            machines.looked = true;
            machines.look_failure = match &status.gpus {
                None => Some("discovery_failed"),
                Some(gpus) => gpus.is_empty().then_some(UNSUPPORTED),
            };
            core.gpus_moved(status);
        });
    }

    async fn restart_gpu(self: &Arc<Self>) {
        self.runtime.look_for_gpus().await;
        let again = self.change(|core| {
            core.machines.origin = Some("manual_retry");
            core.gpus_moved(self.runtime.gpu_status());
            let failed = |channel: &Channel| {
                let state = core.sound.of(*channel);
                state.wanted
                    && state.phase == Phase::Failed
                    && provider(&core.settings, *channel).is_some_and(is_gpu)
            };
            CHANNELS.into_iter().filter(failed).collect::<Vec<_>>()
        });
        for channel in again {
            self.order_capture(channel, true);
        }
    }

    fn asset(&self, id: &str) -> Value {
        self.look(|core| {
            let failures = core.machines.model_failures(&self.failures);
            core.evidence
                .models
                .iter()
                .find(|model| model.asset.id == id)
                .map_or(Value::Null, |model| model_asset(model, &failures))
        })
    }

    pub fn transferred(&self, id: &str, result: Result<(), Failure>) -> Answer {
        let asset = self.asset(id);
        match result {
            Ok(()) => Answer::applied().with("asset", asset),
            Err(failure) if failure.code == CANCELLED => Outcome::new(Status::Cancelled)
                .with("error", json!({ "code": CANCELLED }))
                .with("asset", asset)
                .into(),
            Err(failure) => {
                let recorded = Diagnostic(self.failures.report(&failure));
                Answer::failed(&recorded, model_failure(&failure.code)).with("asset", asset)
            }
        }
    }

    pub fn gemma_failed(&self, failure: &Failure) -> Answer {
        if failure.code.ends_with(CANCELLED) {
            return Outcome::new(Status::Cancelled).into();
        }
        if failure.code.ends_with("task_busy") {
            let busy = json!({ "code": "task_busy" });
            return Outcome::new(Status::Failed).with("error", busy).into();
        }
        let recorded = Diagnostic(self.failures.report(failure));
        Answer::failed(&recorded, Message::new("operation.failed"))
    }

    pub async fn refresh_models(self: &Arc<Self>) {
        self.runtime.check_models().await;
        self.change(|core| core.models_moved(self.runtime.model_snapshot()));
    }

    fn recognition_models(&self) -> Value {
        self.look(|core| {
            let failures = core.machines.model_failures(&self.failures);
            recognition_models(&core.evidence.models, &failures)
        })
    }
}

fn installable(package: Package, backend: Backend) -> bool {
    (!package.importable() || package.is_tinyasr()) && model_backend(package.id()) == backend
}

pub(crate) fn source(source: ModelSource) -> Option<Source> {
    match source {
        ModelSource::Auto => None,
        ModelSource::HuggingFace => Some(Source::HuggingFace),
        ModelSource::ModelScope => Some(Source::ModelScope),
        ModelSource::HfMirror => Some(Source::HfMirror),
    }
}

pub(crate) fn model<R: Runtime>(package: Package, action: ModelAction) -> Plan<R> {
    if matches!(action, ModelAction::Import(_)) && !package.importable() {
        return crate::work::refused_model("unsupported_source");
    }
    Plan::act(Lane::Free, move |shared: Arc<Shared<R>>| async move {
        let result = shared.runtime.model(package, action).await;
        Ok(shared.transferred(package.id(), result))
    })
    .about(package.id())
}

pub(crate) fn import<R: Runtime>(package: Package, folder: String) -> Plan<R> {
    model(package, ModelAction::Import(PathBuf::from(folder)))
}

pub(crate) fn cancel_model<R: Runtime>(package: Package) -> Plan<R> {
    Plan::act(Lane::Free, move |shared: Arc<Shared<R>>| async move {
        let done = shared.runtime.cancel_model(package).await;
        Ok(Outcome::download_called_off(package.id(), done).into())
    })
}

pub(crate) fn install<R: Runtime>(backend: Backend, ids: Vec<String>) -> Plan<R> {
    Plan::act(Lane::Free, move |shared: Arc<Shared<R>>| async move {
        let chosen: Vec<&'static str> = if !ids.is_empty() {
            let known = ids
                .iter()
                .map(|id| {
                    Package::MODELS
                        .into_iter()
                        .filter(|package| installable(*package, backend))
                        .map(Package::id)
                        .find(|known| known == id)
                })
                .collect::<Option<Vec<_>>>();
            let Some(known) = known else {
                return Ok(Outcome::from(InvalidArguments("unsupported model ids")).into());
            };
            known
        } else if backend == Backend::Cpu {
            CPU_MODELS.to_vec()
        } else {
            let chosen = shared.look(|core| chosen_gpu_models(&core.settings));
            if chosen.is_empty() {
                vec![QWEN_GPU]
            } else {
                chosen
            }
        };
        let mut result = puripuly_catalog::Installed::default();
        for package in chosen.into_iter().filter_map(Package::from_id) {
            let kept = shared.look(|core| core.machines.models.of(package).status);
            let done = if kept == Kept::Installed {
                Ok(())
            } else {
                let action = ModelAction::Download(None);
                shared.runtime.model(package, action).await
            };
            match done {
                Ok(()) => result.installed.push(package.id()),
                Err(failure) => {
                    result.failed.push((package.id(), failure.code.clone()));
                    if failure.code == CANCELLED {
                        result.cancelled = true;
                        break;
                    }
                    let recorded = Diagnostic(shared.failures.report(&failure));
                    result.failures.push(recorded);
                }
            }
        }
        Ok(Outcome::installed(result, shared.recognition_models()).into())
    })
}

pub(crate) fn cancel_install<R: Runtime>(backend: Backend) -> Plan<R> {
    Plan::act(Lane::Free, move |shared: Arc<Shared<R>>| async move {
        let running: Vec<Package> = shared.look(|core| {
            let models = &core.machines.models;
            Package::MODELS
                .into_iter()
                .filter(|package| {
                    matches!(models.of(*package).status, Kept::Downloading { .. })
                        && installable(*package, backend)
                })
                .collect()
        });
        let mut done = false;
        for package in running {
            done |= shared.runtime.cancel_model(package).await;
        }
        Ok(Outcome::install_called_off(backend, done).into())
    })
}

pub(crate) fn prepare<R: Runtime>() -> Plan<R> {
    Plan::act(Lane::Ordered, |shared: Arc<Shared<R>>| async move {
        shared.refresh_models().await;
        Ok(Answer::applied().with("models", shared.recognition_models()))
    })
}

pub(crate) fn retry_gpu<R: Runtime>() -> Plan<R> {
    Plan::act(Lane::Line, |shared: Arc<Shared<R>>| async move {
        shared.restart_gpu().await;
        let state = shared.look(|core| core.machines.gpu_answer(&core.settings, &core.sound));
        Ok(Outcome::gpu_retried(&state).into())
    })
}

pub(crate) fn discover_gpus<R: Runtime>() -> Plan<R> {
    Plan::act(Lane::Line, |shared: Arc<Shared<R>>| async move {
        let known = shared.look(|core| {
            core.machines.looked && core.machines.look_failure != Some("discovery_failed")
        });
        if known {
            shared.list_translation_gpus().await;
        } else {
            shared.look_for_gpus("settings").await;
        }
        let state = shared.look(|core| core.machines.gpu_answer(&core.settings, &core.sound));
        Ok(Outcome::gpus_looked_for(&state).into())
    })
}

pub(crate) fn act_on_gpu<R: Runtime>(action: puripuly_messages::GpuAction) -> Plan<R> {
    Plan::act(Lane::Free, move |shared: Arc<Shared<R>>| async move {
        match action {
            puripuly_messages::GpuAction::Rediscover => shared.look_for_gpus(MANUAL).await,
            puripuly_messages::GpuAction::Restart => {
                let failed = shared.look(|core| core.machines.gpu_state(&core.settings).0);
                if failed == Some("activation_failed") {
                    shared.restart_gpu().await;
                }
            }
        }
        Ok(Answer::applied())
    })
    .quiet()
}

pub(crate) fn prepare_gemma<R: Runtime>() -> Plan<R> {
    Plan::act(Lane::Free, |shared: Arc<Shared<R>>| async move {
        Ok(match shared.runtime.prepare_gemma(true).await {
            Ok(status) => {
                let state = Machines::gemma_state(&status, &shared.failures);
                Answer::applied().with("gemma", state.to_json())
            }
            Err(failure) => shared.gemma_failed(&failure),
        })
    })
    .cancellable()
}

pub(crate) fn cancel_gemma<R: Runtime>() -> Plan<R> {
    Plan::act(Lane::Free, |shared: Arc<Shared<R>>| async move {
        let done = shared.runtime.cancel_gemma().await;
        Ok(Outcome::gemma_called_off(done).into())
    })
}
