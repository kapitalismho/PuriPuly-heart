#[cfg(windows)]
use super::compositor::PhotoCompositor;
use super::worker::RunningImageWorker;
use puripuly_messages::photo::{FromPhoto, PreparedFiles, ToPhoto};
use serde_json::{json, Value};
use std::collections::{HashSet, VecDeque};
#[cfg(windows)]
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::pipe::PhotoPipe;
use super::image::{
    PhotoImageBoundary, PhotoImageOutput, PhotoImageResult, PhotoImageWorker, PhotoTexture,
};
use super::setup::{PhotoBackend, PhotoError, PhotoSetup};
use super::prepare::{PreparationCompletion, PreparationWorker, PrepareCompletion, SourceCompletion, SourceMetadataCompletion, SourceRequest};
use super::state::{PhotoState, SnapshotAdmission};
use super::interaction::{HapticCue, PhotoInteraction};
use super::interaction::compose;
#[cfg(windows)]
use super::icon::{self, IconState};
use crate::openvr::{
    OpenVrEventClass, OpenVrOverlay, OpenVrSession, OverlayFrameSubmitter, RuntimeStopReason,
};

const REST: Duration = Duration::from_millis(50);

pub fn surface_identity(surface: &str) -> String {
    format!("photo.p{}.{surface}", std::process::id())
}

pub struct PhotoOpenVrSurfaces {
    icon: Option<OpenVrOverlay>,
    photo: Option<OpenVrOverlay>,
    back: Option<OpenVrOverlay>,
    _session: OpenVrSession,
}

impl PhotoOpenVrSurfaces {
    pub fn new() -> Result<Self, PhotoError> {
        let session = OpenVrSession::attach().map_err(|_| PhotoError::OpenVr)?;
        Self::in_session(session)
    }

    pub(crate) fn in_session(session: OpenVrSession) -> Result<Self, PhotoError> {
        let icon = OpenVrOverlay::in_session(&session, &surface_identity("icon"))
            .map_err(|_| PhotoError::OpenVr)?;
        let photo = OpenVrOverlay::in_session(&session, &surface_identity("photo"))
            .map_err(|_| PhotoError::OpenVr)?;
        let back = OpenVrOverlay::in_session(&session, &surface_identity("back"))
            .map_err(|_| PhotoError::OpenVr)?;
        Ok(Self {
            icon: Some(icon),
            photo: Some(photo),
            back: Some(back),
            _session: session,
        })
    }

    pub fn close_icon(&mut self) {
        self.icon.take();
    }
    pub fn close_photo(&mut self) {
        self.photo.take();
        self.back.take();
    }
    pub fn icon(&mut self) -> Option<&mut OpenVrOverlay> {
        self.icon.as_mut()
    }
    pub fn photo(&mut self) -> Option<&mut OpenVrOverlay> {
        self.photo.as_mut()
    }

    fn surfaces(&mut self) -> impl Iterator<Item = &mut OpenVrOverlay> {
        [&mut self.icon, &mut self.photo, &mut self.back]
            .into_iter()
            .flatten()
    }

    fn asked_to_quit(&mut self) -> Result<bool, PhotoError> {
        for surface in self.surfaces() {
            for event in surface.poll_runtime_events(32) {
                match event.classify() {
                    OpenVrEventClass::Fatal => return Err(PhotoError::OpenVr),
                    OpenVrEventClass::StopRequested(reason) => {
                        if reason == RuntimeStopReason::RuntimeQuit {
                            surface.acknowledge_quit_exiting().map_err(|_| PhotoError::OpenVr)?;
                        }
                        return Ok(true);
                    }
                    OpenVrEventClass::Ignore | OpenVrEventClass::Reconfigure => {}
                }
            }
        }
        Ok(false)
    }
}

enum Backend {
    Probe,
    OpenVr(PhotoOpenVrSurfaces),
    Offscreen,
}

#[cfg(windows)]
struct PendingPhotoFrame {
    epoch: u64,
    started: Instant,
    block_count: usize,
    timing_blocks: usize,
}

pub struct PhotoRuntime {
    state: PhotoState,
    images: PhotoImageBoundary,
    backend: Backend,
    pulls: HashSet<String>,
    drawn_reported: bool,
    haptic_granted: bool,
    haptic_accepted: bool,
    texture: Option<PhotoTexture>,
    preparation: PreparationWorker,
    preparation_started: bool,
    source_request: Option<SourceRequest>,
    metadata_request: Option<SourceRequest>,
    source_dimensions: Option<[u32; 2]>,
    source_max_size: [u32; 2],
    live_drawn_block: Option<u64>,
    #[cfg(windows)]
    compositor: Option<PhotoCompositor>,
    #[cfg(windows)]
    export_dir: Option<std::path::PathBuf>,
    debug_controls: bool,
    pending_gpu_blocks: VecDeque<u64>,
    #[cfg(windows)]
    pending_frame: Option<PendingPhotoFrame>,
    #[cfg(windows)]
    frame_epoch: u64,
    #[cfg(windows)]
    texture_updated: bool,
    interaction: PhotoInteraction,
    pull_sequence: u64,
    #[cfg(windows)]
    icons: Option<[PhotoTexture; 3]>,
    icon_state: Option<usize>,
    wrist_reference_epoch: Option<u64>,
    input: Option<crate::openvr::LegacyVrInput>,
    #[cfg(windows)]
    card_material: Option<PhotoTexture>,
    card_submitted: bool,
    #[cfg(windows)]
    placeholder_submitted: bool,
}

impl PhotoRuntime {
    pub fn new(setup: &PhotoSetup) -> Result<(Self, PhotoImageWorker), PhotoError> {
        let mut backend = match setup.backend {
            PhotoBackend::Probe => Backend::Probe,
            PhotoBackend::Openvr => Backend::OpenVr(PhotoOpenVrSurfaces::new()?),
            PhotoBackend::Offscreen => Backend::Offscreen,
        };
        #[cfg(windows)]
        let compositor = match &mut backend {
            Backend::Probe => None,
            Backend::OpenVr(surfaces) => Some(PhotoCompositor::new(Some(
                &surfaces.photo().ok_or(PhotoError::OpenVr)?.output_adapter(),
            ))?),
            Backend::Offscreen => Some(PhotoCompositor::new(None)?),
        };
        #[cfg(not(windows))]
        if !matches!(backend, Backend::Probe) {
            return Err(PhotoError::Graphics);
        }
        #[cfg(windows)]
        let icons = if let Some(compositor) = &compositor {
            let textures = [IconState::Idle, IconState::Grab, IconState::Unavailable]
                .map(|state| compositor.icon_texture(&icon::pixels(state), icon::ICON_SIZE));
            let [idle, grab, unavailable] = textures;
            Some([idle?, grab?, unavailable?])
        } else {
            None
        };
        #[cfg(windows)]
        let card_material = compositor.as_ref().map(|compositor|
            compositor.icon_texture(&[205, 205, 200, 255], 1)
        ).transpose()?;
        let (images, worker) = PhotoImageBoundary::channel();
        Ok((
            Self {
                state: PhotoState::default(),
                images,
                backend,
                pulls: HashSet::new(),
                drawn_reported: false,
                live_drawn_block: None,
                haptic_granted: false,
                haptic_accepted: false,
                texture: None,
                preparation: PreparationWorker::new().map_err(|_| PhotoError::Protocol)?,
                preparation_started: false,
                source_request: None,
                metadata_request: None,
                source_dimensions: None,
                source_max_size: setup.image.max_size,
                #[cfg(windows)]
                compositor,
                debug_controls: setup.image.debug_controls,
                #[cfg(windows)]
                export_dir: setup.image.export_dir.clone(),
                pending_gpu_blocks: VecDeque::new(),
                #[cfg(windows)]
                pending_frame: None,
                #[cfg(windows)]
                frame_epoch: 0,
                #[cfg(windows)]
                texture_updated: false,
                interaction: PhotoInteraction::new(setup.interaction.clone()),
                pull_sequence: 0,
                #[cfg(windows)]
                icons,
                icon_state: None,
                wrist_reference_epoch: None,
                input: None,
                #[cfg(windows)]
                card_material,
                card_submitted: false,
                #[cfg(windows)]
                placeholder_submitted: false,
            },
            worker,
        ))
    }

    pub fn state(&self) -> &PhotoState {
        &self.state
    }

    pub fn take_haptic_grant(&mut self) -> bool {
        std::mem::take(&mut self.haptic_granted)
    }

    pub async fn run(
        mut self,
        setup: &PhotoSetup,
        worker: PhotoImageWorker,
        mut pipe: PhotoPipe,
    ) -> Result<(), PhotoError> {
        #[cfg(windows)]
        if let Some(compositor) = &mut self.compositor {
            compositor.warm_up().await?;
        }
        let first = tokio::time::timeout(Duration::from_secs(10), pipe.first())
            .await
            .map_err(|_| PhotoError::Pipe)??;
        self.receive(first, &mut pipe).await?;
        pipe.send(&FromPhoto::Ready)?;
        println!(
            "{}",
            json!({
                "type": "photo_ready", "role": "photo", "pid": std::process::id(), "backend": setup.backend,
            })
        );
        let worker = if matches!(self.backend, Backend::Probe) {
            None
        } else {
            Some(RunningImageWorker::start(worker, setup.image.clone())?)
        };
        let mut outcome = self.run_events(&mut pipe).await;
        self.preparation.shutdown().await;
        while let Some(completion) = self.preparation.try_result() {
            let PreparationCompletion::Prepared(completion) = completion else { continue };
            if let Err(error) = self.prepared(completion, &mut pipe).await {
                if outcome.is_ok() {
                    outcome = Err(error);
                }
            }
        }
        self.images.close();
        if let Some(worker) = worker {
            worker.shutdown().await;
        }
        if let Backend::OpenVr(surfaces) = &mut self.backend {
            surfaces.close_icon();
            surfaces.close_photo();
        }
        self.texture = None;
        outcome?;
        drop(self);
        pipe.send(&FromPhoto::ShutdownComplete)?;
        println!(
            "{}",
            json!({
                "type": "photo_shutdown_complete", "role": "photo", "pid": std::process::id(),
            })
        );
        Ok(())
    }

    async fn run_events(&mut self, pipe: &mut PhotoPipe) -> Result<(), PhotoError> {
        let mut tick = tokio::time::interval(Duration::from_millis(20));
        let mut gpu_tick = tokio::time::interval(Duration::from_millis(2));
        gpu_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                incoming = pipe.next() => {
                    let Some(incoming) = incoming? else { break };
                    let resting = !self.active(Instant::now());
                    self.receive(incoming, pipe).await?;
                    if resting && self.active(Instant::now()) { tick.reset_immediately(); }
                }
                Some(result) = self.images.next_result() => {
                    self.image_result(result, pipe).await?;
                }
                Some(completion) = self.preparation.next_result() => {
                    match completion {
                        PreparationCompletion::Prepared(completion) => self.prepared(completion, pipe).await?,
                        PreparationCompletion::Source(completion) => self.preview_source(completion, pipe).await?,
                        PreparationCompletion::Metadata(completion) => self.source_metadata(completion, pipe).await?,
                    }
                }
                _ = gpu_tick.tick(), if self.gpu_pending() => {
                    self.complete_gpu(pipe).await?;
                    self.render_frame(pipe).await?;
                }
                _ = tick.tick() => {
                    if let Backend::OpenVr(surfaces) = &mut self.backend {
                        if surfaces.asked_to_quit()? { break; }
                    }
                    let active = self.interaction_tick(pipe).await?;
                    self.render_frame(pipe).await?;
                    if !active { tick.reset_after(REST); }
                }
            }
        }
        Ok(())
    }

    fn active(&self, now: Instant) -> bool {
        self.state.photo().is_some_and(|photo| self.interaction.active(photo, now))
    }

    fn gpu_pending(&self) -> bool {
        #[cfg(windows)]
        if let Some(compositor) = &self.compositor {
            return compositor.has_pending_completion();
        }
        false
    }

    async fn complete_gpu(&mut self, pipe: &mut PhotoPipe) -> Result<(), PhotoError> {
        #[cfg(windows)]
        {
            let Some(compositor) = &mut self.compositor else { return Ok(()) };
            if !compositor.poll_completion(Instant::now())? {
                return Ok(());
            }
            let Some(pending) = self.pending_frame.take() else { return Ok(()) };
            if pending.epoch != self.frame_epoch {
                return Ok(());
            }
            let Some(texture) = compositor.completed_texture() else { return Ok(()) };
            self.texture = Some(texture);
            self.texture_updated = true;
            if let Some(photo) = self.state.photo() {
                debug_stage(self.debug_controls, || json!({
                    "type":"photo_image_stage", "photo_id":photo.photo_id, "attempt_id":photo.attempt_id,
                    "stage":"composed", "elapsed_ms":pending.started.elapsed().as_secs_f64() * 1000.0,
                    "block_count":pending.block_count, "original_uploads":compositor.original_uploads,
                    "gpu_ms":compositor.frame_gpu_ms, "gpu_timing_valid":compositor.frame_gpu_ms.is_some(),
                    "submitted":matches!(self.backend, Backend::OpenVr(_)),
                }));
                for _ in 0..pending.timing_blocks {
                    let block_id = self.pending_gpu_blocks.pop_front().ok_or(PhotoError::Graphics)?;
                    if let Some(gpu_ms) = compositor.frame_gpu_ms {
                        pipe.send_timing(&photo.photo_id, photo.attempt_id, block_id, "compose_gpu", gpu_ms)?;
                    }
                }
            }
        }
        Ok(())
    }

    async fn receive(
        &mut self,
        incoming: ToPhoto,
        pipe: &mut PhotoPipe,
    ) -> Result<(), PhotoError> {
        match incoming {
            ToPhoto::Snapshot { revision, photo } => {
                let prior = self
                    .state
                    .photo()
                    .filter(|photo| photo.phase != super::state::PhotoPhase::Expired)
                    .map(|photo| (photo.photo_id.clone(), photo.attempt_id));
                if self.state.apply(revision, photo)? == SnapshotAdmission::Stale {
                    return Ok(());
                }
                let current = self
                    .state
                    .photo()
                    .filter(|photo| photo.phase != super::state::PhotoPhase::Expired)
                    .map(|photo| (photo.photo_id.clone(), photo.attempt_id));
                if prior != current {
                    if !prior.as_ref().zip(current.as_ref()).is_some_and(|(old, new)| old.0 == new.0) {
                        self.texture = None;
                        #[cfg(windows)]
                        {
                            self.texture_updated = false;
                            self.placeholder_submitted = false;
                        }
                    }
                    self.pulls.clear();
                    self.preparation.cancel_prepare();
                    self.preparation_started = false;
                    if prior.as_ref().map(|key| &key.0) != current.as_ref().map(|key| &key.0) {
                        self.preparation.cancel_source();
                        self.source_request = None;
                        self.preparation.cancel_metadata();
                        self.metadata_request = None;
                        self.source_dimensions = None;
                    }
                    #[cfg(windows)]
                    if let Some(compositor) = &mut self.compositor {
                        if prior.as_ref().map(|key| &key.0) == current.as_ref().map(|key| &key.0) {
                            compositor.clear_attempt();
                        } else {
                            compositor.clear_photo();
                        }
                    }
                    self.reset_feedback(prior.is_none());
                }
                self.interaction
                    .snapshot(self.state.photo(), Instant::now(), unix_ms());
                if self.source_dimensions.is_none() {
                    if let Some(image) = self.state.photo().and_then(|photo| photo.image.as_ref()) {
                        self.source_dimensions = Some([image.width, image.height]);
                        self.interaction.photo_pixels = [image.width, image.height];
                    }
                }
                self.enqueue_source_metadata();
                let snapshot = self.state.snapshot().ok_or(PhotoError::Protocol)?;
                self.images.publish(snapshot);
                let photo = snapshot.photo.as_deref();
                if let Backend::OpenVr(surfaces) = &mut self.backend {
                    if current.is_none() {
                        for surface in surfaces.surfaces() {
                            surface
                                .set_overlay_visible(false)
                                .map_err(|_| PhotoError::OpenVr)?;
                        }
                    }
                }
                pipe.send(&FromPhoto::StateReceived {
                    photo_id: photo.map(|photo| photo.photo_id.clone()),
                    attempt_id: photo.map_or(0, |photo| photo.attempt_id),
                    revision: snapshot.revision,
                    block_count: photo.map_or(0, |photo| photo.blocks.len()),
                })?;
                self.render_frame(pipe).await?;
            }
            ToPhoto::Prepare(request) => {
                let current = self.state.photo().is_some_and(|photo| {
                    photo.photo_id == request.photo_id
                        && photo.attempt_id == request.attempt_id
                        && photo.attempt_id > 0
                        && photo.phase == super::state::PhotoPhase::Preparing
                        && photo.path == request.source_path
                        && photo.expected_file_id == request.expected_file_id
                });
                let photo_id = request.photo_id.clone();
                let attempt_id = request.attempt_id;
                let started = if !current {
                    Err("preparation_not_current")
                } else if self.preparation_started {
                    Err("preparation_already_started")
                } else {
                    self.preparation_started = true;
                    self.preparation.start(request)
                };
                if let Err(code) = started {
                    pipe.send(&prepare_failed(photo_id, attempt_id, code))?;
                }
            }
            ToPhoto::ProbePull { photo_id, event_id } => {
                if !matches!(self.backend, Backend::Probe) && !self.debug_controls {
                    return Err(PhotoError::Protocol);
                }
                if event_id.is_empty() || event_id.len() > 256 {
                    return Err(PhotoError::Protocol);
                }
                if self
                    .state
                    .photo()
                    .is_some_and(|photo| photo.photo_id == photo_id && photo.can_pull())
                    && self.pulls.insert(event_id.clone())
                {
                    pipe.send(&FromPhoto::Pull { photo_id, event_id })?;
                }
            }
            ToPhoto::ProbeHide { photo_id } => {
                if !matches!(self.backend, Backend::Probe) && !self.debug_controls {
                    return Err(PhotoError::Protocol);
                }
                if self
                    .state
                    .photo()
                    .is_some_and(|photo| photo.photo_id == photo_id && photo.visible)
                {
                    pipe.send(&FromPhoto::Hidden { photo_id })?;
                }
            }
            ToPhoto::Haptic {
                photo_id,
                attempt_id,
                block_id,
            } => {
                self.grant_haptic(&photo_id, attempt_id, block_id);
                if self.take_haptic_grant() {
                    self.haptic(HapticCue::FirstBlock);
                }
            }
            ToPhoto::DebugExport { photo_id, label } => {
                if !self.debug_controls
                    || label.is_empty()
                    || label.len() > 64
                    || !label
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
                {
                    return Err(PhotoError::Protocol);
                }
                if self
                    .state
                    .photo()
                    .is_some_and(|photo| photo.photo_id == photo_id)
                {
                    #[cfg(windows)]
                    {
                        if self.export_dir.is_none() {
                            return Ok(());
                        }
                        if let Some(compositor) = &mut self.compositor {
                            if compositor.has_pending_completion() {
                                compositor.wait_for_completion().await?;
                            }
                        }
                        self.complete_gpu(pipe).await?;
                    }
                    #[cfg(windows)]
                    if let (Some(compositor), Some(directory)) =
                        (&mut self.compositor, &self.export_dir)
                    {
                        std::fs::create_dir_all(directory).map_err(|_| PhotoError::Image)?;
                        compositor.render(Instant::now(), false)?;
                        compositor.wait_for_completion().await?;
                        compositor.save(&directory.join(format!("{label}.png")))?;
                        std::fs::write(
                            directory.join(format!("{label}-interaction.json")),
                            serde_json::to_vec_pretty(&json!({
                                "interaction": self.interaction.config,
                                "frame": self.interaction.frame,
                            })).map_err(|_| PhotoError::Image)?,
                        ).map_err(|_| PhotoError::Image)?;
                        std::fs::write(
                            directory.join(format!("{label}.json")),
                            serde_json::to_vec_pretty(&compositor.metadata())
                                .map_err(|_| PhotoError::Image)?,
                        )
                        .map_err(|_| PhotoError::Image)?;
                        self.texture = compositor.completed_texture();
                        self.texture_updated = self.texture.is_some();
                    }
                }
            }
            ToPhoto::Start(_) => return Err(PhotoError::Protocol),
        }
        Ok(())
    }

    fn reset_feedback(&mut self, recovering: bool) {
        self.haptic_granted = false;
        self.haptic_accepted = false;
        self.live_drawn_block = None;
        self.pending_gpu_blocks.clear();
        #[cfg(windows)]
        {
            self.frame_epoch += 1;
        }
        self.drawn_reported = self.state.photo().is_some_and(|photo| {
            photo.first_block_drawn || (recovering && !photo.blocks.is_empty())
        });
    }

    fn grant_haptic(&mut self, photo_id: &str, attempt_id: u64, block_id: u64) {
        if !self.haptic_accepted
            && self.live_drawn_block == Some(block_id)
            && self.state.photo().is_some_and(|photo| {
                photo.photo_id == photo_id
                    && photo.attempt_id == attempt_id
                    && photo.blocks.iter().any(|block| block.block_id == block_id)
            })
        {
            self.haptic_granted = true;
            self.haptic_accepted = true;
        }
    }

    fn enqueue_source_metadata(&mut self) {
        let Some(photo) = self.state.photo().filter(|photo| {
            photo.image.is_none() && photo.can_pull() && self.interaction.active(photo, Instant::now())
        }) else {
            return;
        };
        if self.metadata_request.is_some() {
            return;
        }
        let request = SourceRequest {
            photo_id: photo.photo_id.clone(),
            source_path: photo.path.clone(),
            expected_file_id: photo.expected_file_id.clone(),
            max_size: self.source_max_size,
        };
        match self.preparation.start_metadata(request.clone()) {
            Ok(()) => self.metadata_request = Some(request),
            Err(code) => eprintln!("{}", json!({"type":"photo_image_failed","stage":"source_metadata","code":code})),
        }
    }

    async fn source_metadata(&mut self, completion: SourceMetadataCompletion, pipe: &mut PhotoPipe) -> Result<(), PhotoError> {
        if self.metadata_request.as_ref() != Some(&completion.request)
            || !self.state.photo().is_some_and(|photo| {
                photo.photo_id == completion.request.photo_id
                    && photo.path == completion.request.source_path
                    && photo.expected_file_id == completion.request.expected_file_id
                    && self.interaction.active(photo, Instant::now())
            })
        {
            return Ok(());
        }
        match completion.result {
            Ok(dimensions) => {
                self.preparation.cancel_metadata();
                self.source_dimensions = Some(dimensions);
                self.interaction.photo_pixels = dimensions;
                if self.input.is_some() {
                    self.interaction_input(self.input, Instant::now(), pipe).await?;
                }
                self.render_frame(pipe).await?;
            }
            Err(code) if code != "preparation_cancelled" => {
                eprintln!("{}", json!({"type":"photo_image_failed","stage":"source_metadata","code":code}));
            }
            Err(_) => {}
        }
        Ok(())
    }

    fn enqueue_preview_source(&mut self) {
        let Some(photo) = self.state.photo().filter(|photo| {
            photo.image.is_none() && photo.can_pull() && self.interaction.active(photo, Instant::now())
        }) else {
            return;
        };
        if self.source_request.is_some() {
            return;
        }
        let request = SourceRequest {
            photo_id: photo.photo_id.clone(),
            source_path: photo.path.clone(),
            expected_file_id: photo.expected_file_id.clone(),
            max_size: self.source_max_size,
        };
        match self.preparation.start_source(request.clone()) {
            Ok(()) => self.source_request = Some(request),
            Err(code) => eprintln!("{}", json!({"type":"photo_image_failed","stage":"local_source","code":code})),
        }
    }

    async fn preview_source(&mut self, completion: SourceCompletion, pipe: &mut PhotoPipe) -> Result<(), PhotoError> {
        if self.source_request.as_ref() != Some(&completion.request)
            || !self.state.photo().is_some_and(|photo| {
                photo.photo_id == completion.request.photo_id
                    && photo.path == completion.request.source_path
                    && photo.expected_file_id == completion.request.expected_file_id
                    && self.interaction.active(photo, Instant::now())
                    && photo.image.as_ref().is_none_or(|image| image.path == completion.request.source_path)
            })
        {
            return Ok(());
        }
        match completion.result {
            Ok(source) => {
                let photo = self.state.photo().ok_or(PhotoError::Protocol)?;
                #[cfg(windows)]
                if let Some(compositor) = &mut self.compositor {
                    compositor.set_original(
                        source.working.as_ref().ok_or(PhotoError::Image)?.clone(),
                        &completion.request.source_path,
                    )?;
                }
                self.images.retain_original(
                    completion.request.photo_id,
                    photo.attempt_id,
                    completion.request.source_path,
                    source.original.clone(),
                    source.working.clone(),
                );
                self.source_dimensions = Some([source.original.width(), source.original.height()]);
                self.interaction.photo_pixels = self.source_dimensions.unwrap();
                if self.input.is_some() {
                    self.interaction_input(self.input, Instant::now(), pipe).await?;
                }
                debug_stage(self.debug_controls, || json!({
                    "type":"photo_image_stage", "stage":"display_source_ready", "local_preview":true,
                    "before_authorization":self.state.photo().is_some_and(|photo| photo.attempt_id == 0),
                }));
                self.render_frame(pipe).await?;
            }
            Err(code) => {
                self.source_request = None;
                if code != "preparation_cancelled" {
                    eprintln!("{}", json!({"type":"photo_image_failed","stage":"local_source","code":code}));
                }
                self.render_frame(pipe).await?;
            }
        }
        Ok(())
    }

    async fn prepared(
        &mut self,
        completion: PrepareCompletion,
        pipe: &mut PhotoPipe,
    ) -> Result<(), PhotoError> {
        let request = completion.request;
        if !self.state.photo().is_some_and(|photo| {
            photo.photo_id == request.photo_id
                && photo.attempt_id == request.attempt_id
                && photo.phase == super::state::PhotoPhase::Preparing
                && photo.path == request.source_path
                && photo.expected_file_id == request.expected_file_id
        }) {
            drop(completion.result);
            let failed = prepare_failed(request.photo_id, request.attempt_id, "preparation_cancelled");
            return pipe.send(&failed);
        }
        match completion.result {
            Ok(mut prepared) => {
                pipe.send(&FromPhoto::Prepared(PreparedFiles {
                    photo_id: request.photo_id.clone(),
                    attempt_id: request.attempt_id,
                    source_path: prepared.source_path.clone(),
                    jpeg_path: prepared.jpeg_path.clone(),
                    width: prepared.original.width(),
                    height: prepared.original.height(),
                    scale: prepared.scale,
                    offset_x: prepared.offset_x,
                    offset_y: prepared.offset_y,
                    preparation_ms: prepared.preparation_ms,
                    decode_ms: prepared.decode_ms,
                    resize_ms: prepared.resize_ms,
                    jpeg_ms: prepared.jpeg_ms,
                }))?;
                let prepared_source = prepared.source_path.to_string_lossy().into_owned();
                #[cfg(windows)]
                if prepared.working.is_some() {
                    if let Some(compositor) = &mut self.compositor {
                        compositor.accept_prepared_source(&request.source_path, &prepared_source);
                    }
                }
                self.images.retain_original(
                    request.photo_id,
                    request.attempt_id,
                    prepared_source,
                    prepared.original.clone(),
                    prepared.working.clone(),
                );
                prepared.hand_off();
            }
            Err(code) => {
                pipe.send(&prepare_failed(request.photo_id, request.attempt_id, code))?
            }
        }
        Ok(())
    }

    async fn image_result(
        &mut self,
        result: PhotoImageResult,
        pipe: &mut PhotoPipe,
    ) -> Result<(), PhotoError> {
        let Some(snapshot) = self.state.snapshot() else {
            return Ok(());
        };
        if !self.images.accept(&result, snapshot) {
            return Ok(());
        }
        match result.output {
            PhotoImageOutput::Timing {
                block_id,
                stage,
                elapsed_ms,
            } => {
                #[cfg(windows)]
                if let Some(compositor) = &mut self.compositor {
                    compositor.record_timing(block_id, stage, elapsed_ms);
                }
                let photo = snapshot.photo.as_deref().ok_or(PhotoError::Protocol)?;
                pipe
                    .send_timing(
                        &photo.photo_id,
                        photo.attempt_id,
                        block_id,
                        stage,
                        elapsed_ms,
                    )?;
                return Ok(());
            }
            PhotoImageOutput::FontReady { font } => {
                #[cfg(windows)]
                if let Some(compositor) = &mut self.compositor {
                    compositor.set_font(font);
                }
            }
            PhotoImageOutput::Candidate {
                block_id,
                rect,
                elapsed_ms,
            } => {
                debug_stage(self.debug_controls, || json!({
                    "type": "photo_image_stage", "stage": "bbox_candidate", "block_id": block_id,
                    "elapsed_ms": elapsed_ms, "candidate_width": rect.width, "candidate_height": rect.height,
                }));
                return Ok(());
            }
            PhotoImageOutput::Prepared {
                block_id,
                stage,
                elapsed_ms,
            } => {
                debug_stage(self.debug_controls, || json!({
                    "type": "photo_image_stage", "photo_id": snapshot.photo.as_ref().map(|photo| &photo.photo_id),
                    "attempt_id": snapshot.photo.as_ref().map(|photo| photo.attempt_id),
                    "block_id": block_id, "stage": format!("{stage:?}"), "elapsed_ms": elapsed_ms,
                }));
                return Ok(());
            }
            PhotoImageOutput::Original { working, recovered } => {
                #[cfg(windows)]
                if let Some(compositor) = &mut self.compositor {
                    let source_key = &snapshot.photo.as_deref()
                        .and_then(|photo| photo.image.as_ref())
                        .ok_or(PhotoError::Protocol)?.path;
                    compositor.set_original(working, source_key)?;
                }
                debug_stage(
                    self.debug_controls,
                    || json!({"type": "photo_image_stage", "stage": "display_source_ready", "recovered": recovered})
                );
            }
            #[cfg(windows)]
            PhotoImageOutput::Block {
                block_id,
                region,
                typeset,
                typeset_ms,
            } =>
            {
                #[cfg(windows)]
                if let Some(compositor) = &mut self.compositor {
                    let translated = region.is_some();
                    let has_patch = region.as_ref().is_some_and(|region| region.erase.is_some());
                    let roi_ms = compositor.add_block(
                        block_id,
                        region,
                        typeset,
                        typeset_ms,
                        Instant::now(),
                    )?;
                    if translated {
                        self.pending_gpu_blocks.push_back(block_id);
                    }
                    if has_patch {
                        let photo = snapshot.photo.as_deref().ok_or(PhotoError::Protocol)?;
                        pipe
                            .send_timing(
                                &photo.photo_id,
                                photo.attempt_id,
                                block_id,
                                "roi_upload",
                                roi_ms,
                            )?;
                    }
                }
            }
            #[cfg(not(windows))]
            PhotoImageOutput::Block { .. } => return Err(PhotoError::Graphics),
            PhotoImageOutput::Failed { code } => {
                eprintln!("{}", json!({"type": "photo_image_failed", "code": code}));
                return Err(PhotoError::Image);
            }
        }
        self.render_frame(pipe).await?;
        Ok(())
    }

    fn haptic(&mut self, cue: HapticCue) {
        if let Backend::OpenVr(surfaces) = &self.backend {
            surfaces._session.pulse(cue.hand());
        }
    }

    async fn interaction_tick(&mut self, pipe: &mut PhotoPipe) -> Result<bool, PhotoError> {
        let active = self.active(Instant::now());
        if !active {
            self.preparation.cancel_source();
            self.source_request = None;
            self.preparation.cancel_metadata();
            self.metadata_request = None;
        }
        let Backend::OpenVr(surfaces) = &self.backend else {
            return Ok(active);
        };
        let input = if active { surfaces._session.legacy_input() } else { None };
        if let Some(input) = input {
            if self.wrist_reference_epoch != Some(input.reference_epoch) {
                if let Some(calibration) = &self.interaction.config.wrist_calibration {
                    if !surfaces._session.wrist_reference_matches(&calibration.reference) {
                        println!("{}", json!({"type":"photo_runtime_error","code":"wrist_calibration_reference_mismatch"}));
                        return Err(PhotoError::OpenVr);
                    }
                }
                self.wrist_reference_epoch = Some(input.reference_epoch);
            }
        }
        self.interaction_input(input, Instant::now(), pipe).await?;
        Ok(active)
    }

    async fn interaction_input(
        &mut self,
        input: Option<crate::openvr::LegacyVrInput>,
        now: Instant,
        pipe: &mut PhotoPipe,
    ) -> Result<(), PhotoError> {
        self.input = input;
        if let Some(dimensions) = self.source_dimensions {
            self.interaction.photo_pixels = dimensions;
        } else {
            #[cfg(windows)]
            if let Some(pixels) = self.compositor.as_ref().and_then(|compositor| compositor.dimensions()) {
                self.interaction.photo_pixels = pixels;
            }
        }
        let frame = self.interaction.step(self.state.photo(), input, now);
        let records: Vec<_> = self.state.photo().map(|photo| {
            self.interaction.notes.iter().filter_map(|note| {
                let Value::Object(measured) = json!(note) else { return None };
                Some(FromPhoto::Interaction {
                    photo_id: photo.photo_id.clone(),
                    attempt_id: photo.attempt_id,
                    measured,
                })
            }).collect()
        }).unwrap_or_default();
        for record in records {
            pipe.send(&record)?;
        }
        if frame.grab {
            self.enqueue_preview_source();
        }
        if frame.pull {
            self.haptic(HapticCue::Pull);
            self.pull_sequence += 1;
            if let Some(photo) = self.state.photo() {
                pipe.send(&FromPhoto::Pull {
                    photo_id: photo.photo_id.clone(),
                    event_id: format!("native-{}", self.pull_sequence),
                })?;
            }
        }
        if frame.hidden {
            if let Some(photo) = self.state.photo() {
                pipe.send(&FromPhoto::Hidden { photo_id: photo.photo_id.clone() })?;
            }
        }
        Ok(())
    }
    fn take_draw_report(
        &mut self,
        drawn: bool,
        block_id: Option<u64>,
    ) -> Option<(String, u64, u64)> {
        let photo = self.state.photo()?;
        if !drawn || self.drawn_reported || photo.first_block_drawn {
            return None;
        }
        let block_id = block_id?;
        self.drawn_reported = true;
        self.live_drawn_block = Some(block_id);
        Some((photo.photo_id.clone(), photo.attempt_id, block_id))
    }

    async fn render_frame(&mut self, pipe: &mut PhotoPipe) -> Result<(), PhotoError> {
        #[cfg(windows)]
        {
            let now = Instant::now();
            let updated = self.texture_updated;
            let Some(compositor) = &mut self.compositor else {
                return Ok(());
            };
            if !updated && !compositor.has_pending_completion() && compositor.needs_frame(now) {
                if compositor.render(now, false)? {
                    self.pending_frame = Some(PendingPhotoFrame {
                        epoch: self.frame_epoch,
                        started: now,
                        block_count: compositor.block_count(),
                        timing_blocks: self.pending_gpu_blocks.len(),
                    });
                }
            }
            let photo = self.state.photo();
            let mut drawn = false;
            if let Backend::OpenVr(surfaces) = &mut self.backend {
                let frame = &self.interaction.frame;
                let active = photo.is_some_and(|photo| self.interaction.active(photo, now));
                let icon = surfaces.icon().ok_or(PhotoError::OpenVr)?;
                if let Some(placement) = frame.icon.filter(|_| active) {
                    let state =
                        if photo.is_some_and(|p| !p.can_pull()) {
                            2
                        } else if frame.glow {
                            1
                        } else {
                            0
                        };
                    if self.icon_state != Some(state) {
                        compositor.submit_texture(
                            icon,
                            &self.icons.as_ref().ok_or(PhotoError::Graphics)?[state],
                        )?;
                        self.icon_state = Some(state);
                    }
                    icon.set_tracked_presentation(
                        placement.device,
                        placement.transform,
                        placement.width,
                        placement.alpha,
                    )
                    .map_err(|_| PhotoError::OpenVr)?;
                    icon.set_overlay_visible(true)
                        .map_err(|_| PhotoError::OpenVr)?;
                } else {
                    icon.set_overlay_visible(false)
                        .map_err(|_| PhotoError::OpenVr)?;
                }
                let surface = surfaces.photo.as_mut().ok_or(PhotoError::OpenVr)?;
                if updated {
                    if let Some(texture) = &self.texture {
                        compositor.submit_texture(surface, texture)?;
                        compositor.mark_presented(texture);
                        self.placeholder_submitted = false;
                    }
                    self.texture_updated = false;
                }
                let card_available = self.texture.is_some() || photo.is_some_and(|photo| {
                    photo.can_pull() && (self.source_request.is_some() || photo.image.is_some())
                });
                if let (Some(placement), Some(input), Some(pixels)) = (
                    frame.photo.filter(|_| active && card_available),
                    self.input,
                    self.source_dimensions.or_else(|| compositor.dimensions()),
                )
                {
                    let device = (!frame.photo_world).then_some(placement.device);
                    let holder = if placement.device == input.right_index { input.right } else { input.left };
                    let world = if frame.photo_world { placement.transform } else { compose(holder, placement.transform) };
                    let front_visible = super::card::front_facing(world, input.head);
                    let [full_width, height] = super::card::card_size(self.interaction.config.photo_width_m, pixels);
                    let (texel_aspect, bounds) = if self.texture.is_some() {
                        let [width, rows] = compositor.dimensions().ok_or(PhotoError::Graphics)?;
                        (full_width * rows as f32 / (height * width as f32), [0.0, 0.0, frame.photo_extent, 1.0])
                    } else {
                        if !self.placeholder_submitted {
                            compositor.submit_texture(surface, self.card_material.as_ref().ok_or(PhotoError::Graphics)?)?;
                            self.placeholder_submitted = true;
                        }
                        (placement.width / height, [0.0, 0.0, 1.0, 1.0])
                    };
                    surface.set_card_presentation(device, placement.transform, placement.width, placement.alpha, texel_aspect, bounds)
                        .map_err(|_| PhotoError::OpenVr)?;
                    surface.set_overlay_visible(front_visible).map_err(|_| PhotoError::OpenVr)?;
                    let back = surfaces.back.as_mut().ok_or(PhotoError::OpenVr)?;
                    if !self.card_submitted {
                        compositor.submit_texture(back, self.card_material.as_ref().ok_or(PhotoError::Graphics)?)?;
                        self.card_submitted = true;
                    }
                    back.set_card_presentation(device, super::card::back(placement.transform), placement.width, placement.alpha, placement.width / height, [0.0, 0.0, 1.0, 1.0])
                        .map_err(|_| PhotoError::OpenVr)?;
                    back.set_overlay_visible(!front_visible).map_err(|_| PhotoError::OpenVr)?;
                    drawn = self.texture.is_some() && front_visible && placement.alpha > 0.0;
                } else {
                    surface.set_overlay_visible(false).map_err(|_| PhotoError::OpenVr)?;
                    if let Some(back) = &mut surfaces.back {
                        back.set_overlay_visible(false).map_err(|_| PhotoError::OpenVr)?;
                    }
                }
            }
            if !matches!(self.backend, Backend::OpenVr(_)) {
                self.texture_updated = false;
            }
            let Some(photo) = photo else {
                return Ok(());
            };
            use super::state::PhotoPhase;
            if self.pending_gpu_blocks.is_empty()
                && matches!(photo.phase, PhotoPhase::Completed | PhotoPhase::CompletedCorrected | PhotoPhase::Partial | PhotoPhase::NoText)
            {
                compositor.release_drawn_parts(photo.blocks.len());
            }
            let visible_block = if drawn && !self.drawn_reported && !photo.first_block_drawn {
                compositor.first_drawn_block_in([0.0, 0.0, self.interaction.frame.photo_extent, 1.0])
            } else {
                None
            };
            if let Some((photo_id, attempt_id, block_id)) =
                self.take_draw_report(drawn, visible_block)
            {
                pipe.send(&FromPhoto::FirstBlockDrawn { photo_id, attempt_id, block_id })?;
            }
        }
        Ok(())
    }
}

fn debug_stage(debugs: bool, stage: impl FnOnce() -> Value) {
    if debugs {
        println!("{}", stage());
    }
}

fn prepare_failed(photo_id: String, attempt_id: u64, code: &str) -> FromPhoto {
    FromPhoto::PrepareFailed { photo_id, attempt_id, code: code.to_owned() }
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u64::MAX as u128) as u64
}

pub async fn run_cli(args: &[String]) -> i32 {
    #[cfg(windows)]
    if args.len() == 5 && args[1] == "--role" && args[2] == "photo" && args[3] == "--offline" {
        return match super::offline::run(Path::new(&args[4])).await {
            Ok(()) => 0,
            Err(error) => {
                eprintln!(
                    "{}",
                    json!({"type": "photo_runtime_error", "code": error.code()})
                );
                1
            }
        };
    }
    if args.len() != 3 || args[2] != "photo" {
        eprintln!("usage: PuriPulyHeartOverlay --role photo [--offline <job.json>]");
        return 2;
    }
    match run_over_pipe().await {
        Ok(()) => 0,
        Err(error) => {
            eprintln!(
                "{}",
                json!({"type": "photo_runtime_error", "role": "photo", "code": error.code(), "pid": std::process::id()})
            );
            1
        }
    }
}

async fn run_over_pipe() -> Result<(), PhotoError> {
    let (input, output) = crate::pipe::claim_stdio().map_err(|_| PhotoError::Pipe)?;
    let mut pipe = PhotoPipe::new(input, output);
    let Some(start) = pipe.start().await? else {
        return Ok(());
    };
    let setup = PhotoSetup::try_from(start)?;
    let (runtime, image_worker) = PhotoRuntime::new(&setup)?;
    runtime.run(&setup, image_worker, pipe).await
}

#[cfg(test)]
#[path = "runtime_tests.rs"]
mod tests;
