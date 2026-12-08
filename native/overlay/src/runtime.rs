use std::collections::VecDeque;
use std::future::Future;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use futures_util::FutureExt;
use serde_json::json;
use thiserror::Error;
use tokio::io::{self, AsyncWriteExt};
use tokio::sync::mpsc;
use tokio::time::{sleep_until, Instant};

use crate::basic_scroll::{Geometry, ScrollScene};
use crate::bridge::{BridgeClient, BridgeError, BridgeIncoming, OverlayBridgeEvent};
use crate::frame_cycle::{FrameCycleResult as FrameCycleOutcome, FrameProgress};
use crate::logging::OverlayLogger;
use crate::manifest::{
    load_manifest, resolve_handoff_experiment_from_env, resolve_quiet_tail_profile_from_env,
    validate_manifest, HandoffExperiment, OverlayManifest, QuietTailProfile,
    EXPECTED_CONTRACT_VERSION,
};
use crate::openvr::{
    perform_startup_preflight, OpenVrEventClass, OpenVrOverlay, OpenVrRuntimeEvent,
    OpenVrStartupPreflightError, OverlayFrameSubmitter, RuntimeStopReason, SpatialReanchorOutcome,
    SteamVrSceneApp,
};
use crate::presentation::{
    HandoffMode, PresentationBackend, PresentationCause, PresentationCauseChannel,
    PresentationCauseKind, PresentationCauses, PresentationCorrelation, PresentationDiagnostics,
    PresentationOutcome, PresentationStage, ReadinessCancellation, ReadinessOutcome,
};
use crate::renderer::{
    has_drawable_caption_text, CaptionBlock, CaptionBlockVariant, CaptionChannel,
    CaptionLayoutResult, CaptionPresentation, CaptionRenderer, FontSource, RenderDiagnostics,
    RenderedFrame, SpeakerStyle,
};
use crate::retry_episode::{
    FreshRetryChannel, FreshRetryPolicy as NativeFreshRetryPolicy,
    FreshSchedule as NativeFreshSchedule, RetryEpisodes, RetryIntent,
    RETRY_AUDIT_CAPACITY as NATIVE_FRESH_AUDIT_CAPACITY,
};
use crate::runtime_diagnostics::{project_owner_status, NativeFailure, OwnerStatusInput};
use crate::spatial_policy::{SpatialDiagnostic, SpatialReanchorPolicy};
use crate::state::{
    NativeQuietTailEpisode, NativeQuietTailPhase, OverlayPresentationBlockVariant,
    OverlayPresentationSnapshot, OverlaySlot, OverlayState,
};

mod caption_motion_trace;
mod caption_slide;
use caption_slide::CaptionSlide;

const EMPTY_OVERLAY_HIDE_DELAY: Duration = Duration::from_millis(500);
const GPU_READINESS_OWNER_TIMEOUT: Duration = Duration::from_millis(50);
const MAX_IGNORED_MESSAGES_BEFORE_READINESS_POLL: usize = 8;
const MAX_OPENVR_EVENTS_PER_TURN: usize = 8;
const OPENVR_EVENT_POLL_INTERVAL: Duration = Duration::from_millis(50);

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum StartupError {
    #[error("manifest invalid: {0}")]
    Manifest(String),
    #[error("contract mismatch: {0}")]
    ContractMismatch(String),
    #[error("bridge auth failed: {0}")]
    BridgeAuth(String),
    #[error("SteamVR/OpenVR runtime is not installed")]
    SteamVrNotInstalled,
    #[error("SteamVR is not running")]
    SteamVrNotRunning,
    #[error("VR headset not found")]
    HmdNotFound,
    #[error("openvr init failed: {0}")]
    OpenVrInit(NativeFailure),
    #[error("renderer init failed: {0}")]
    RendererInit(NativeFailure),
    #[error("GPU readiness timed out")]
    ReadinessTimedOut,
    #[error("GPU readiness was cancelled")]
    ReadinessCancelled,
    #[error("GPU readiness query failed")]
    ReadinessFailed,
    #[error("GPU readiness native failure: {0}")]
    ReadinessNative(NativeFailure),
    #[error("runtime bridge failed: {0}")]
    RuntimeBridge(String),
    #[error("runtime render failed: {0}")]
    RuntimeRender(NativeFailure),
    #[error("runtime OpenVR failed: {0}")]
    RuntimeOpenVr(NativeFailure),
    #[error("runtime disconnected before ready")]
    RuntimeDisconnected,
    #[error("runtime stopped before ready")]
    RuntimeStopped,
    #[error("GPU readiness made no progress")]
    ReadinessStalled,
    #[error("startup failed: {0}")]
    Other(String),
}

impl StartupError {
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::ContractMismatch(_) => 10,
            Self::BridgeAuth(_) => 12,
            Self::SteamVrNotInstalled
            | Self::SteamVrNotRunning
            | Self::HmdNotFound
            | Self::OpenVrInit(_) => 20,
            Self::RendererInit(_)
            | Self::ReadinessTimedOut
            | Self::ReadinessCancelled
            | Self::ReadinessFailed
            | Self::ReadinessNative(_)
            | Self::ReadinessStalled
            | Self::RuntimeRender(_)
            | Self::RuntimeOpenVr(_) => 21,
            Self::Manifest(_)
            | Self::Other(_)
            | Self::RuntimeBridge(_)
            | Self::RuntimeDisconnected
            | Self::RuntimeStopped => 1,
        }
    }

    pub fn failure_reason(&self) -> &'static str {
        self.reason()
    }

    pub fn native_failure(&self) -> Option<NativeFailure> {
        match self {
            Self::OpenVrInit(failure) | Self::RendererInit(failure)
            | Self::RuntimeRender(failure) | Self::RuntimeOpenVr(failure)
            | Self::ReadinessNative(failure) => Some(*failure),
            _ => None,
        }
    }

    fn reason(&self) -> &'static str {
        match self {
            Self::Manifest(_) => "manifest_invalid",
            Self::ContractMismatch(_) => "contract_mismatch",
            Self::BridgeAuth(_) => "bridge_auth_failed",
            Self::SteamVrNotInstalled => "steamvr_not_installed",
            Self::SteamVrNotRunning => "steamvr_not_running",
            Self::HmdNotFound => "hmd_not_found",
            Self::OpenVrInit(_) => "openvr_init_failed",
            Self::RendererInit(_) => "renderer_init_failed",
            Self::ReadinessTimedOut => "gpu_readiness_late",
            Self::ReadinessCancelled => "gpu_readiness_cancelled",
            Self::ReadinessFailed => "gpu_query_failed",
            Self::ReadinessNative(_) => "gpu_query_failed",
            Self::ReadinessStalled => "gpu_stalled",
            Self::RuntimeBridge(_) => "bridge_failed",
            Self::RuntimeRender(_) => "render_failed",
            Self::RuntimeOpenVr(_) => "openvr_failed",
            Self::RuntimeDisconnected => "runtime_disconnected",
            Self::RuntimeStopped => "stopped",
            Self::Other(_) => "unknown",
        }
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum RuntimeFailure {
    #[error("runtime disconnected")]
    RuntimeDisconnected,
    #[error("runtime stopped")]
    Stopped,
    #[error("runtime bridge error: {0}")]
    Bridge(String),
    #[error("renderer draw failed: {0}")]
    Render(NativeFailure),
    #[error("openvr submit failed: {0}")]
    OpenVr(NativeFailure),
    #[error("GPU readiness timed out")]
    ReadinessTimedOut,
    #[error("GPU readiness cancelled")]
    ReadinessCancelled,
    #[error("GPU readiness failed")]
    ReadinessFailed,
    #[error("GPU readiness native failure: {0}")]
    ReadinessNative(NativeFailure),
    #[error("GPU readiness made no progress")]
    ReadinessStalled,
}

impl RuntimeFailure {
    pub fn failure_reason(&self) -> &'static str {
        self.reason()
    }

    pub fn native_failure(&self) -> Option<NativeFailure> {
        match self {
            Self::Render(failure) | Self::OpenVr(failure) | Self::ReadinessNative(failure) => Some(*failure),
            _ => None,
        }
    }

    fn reason(&self) -> &'static str {
        match self {
            Self::RuntimeDisconnected => "runtime_disconnected",
            Self::Stopped => "stopped",
            Self::ReadinessTimedOut => "gpu_readiness_late",
            Self::ReadinessCancelled => "gpu_readiness_cancelled",
            Self::ReadinessFailed => "gpu_query_failed",
            Self::ReadinessStalled => "gpu_stalled",
            Self::ReadinessNative(_) => "gpu_query_failed",
            Self::Bridge(_) => "bridge_failed",
            Self::Render(_) => "render_failed",
            Self::OpenVr(_) => "openvr_failed",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ReadinessStatusContext {
    due_started_at: Option<Instant>,
    recovering: bool,
}

impl ReadinessStatusContext {
    fn due_elapsed_ms(self) -> u64 {
        self.due_started_at
            .map(|started| {
                Instant::now()
                    .saturating_duration_since(started)
                    .as_millis() as u64
            })
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RendererDegradationSummary {
    style_resolution_fallback_lines: u32,
    heuristic_layout_fallbacks: u32,
}

impl RendererDegradationSummary {
    fn from_diagnostics(diagnostics: &RenderDiagnostics) -> Option<Self> {
        let style_resolution_fallback_lines = diagnostics
            .style_bucket_source_counts
            .iter()
            .filter(|count| count.source == FontSource::SystemFallbackSentinel)
            .map(|count| count.count)
            .sum();
        let summary = Self {
            style_resolution_fallback_lines,
            heuristic_layout_fallbacks: diagnostics.heuristic_layout_fallback_count,
        };
        (summary.style_resolution_fallback_lines > 0 || summary.heuristic_layout_fallbacks > 0)
            .then_some(summary)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PresentationRuntime {
    ready: bool,
    first_texture_submitted: bool,
    overlay_visible: bool,
    runtime_visibility_observed: Option<bool>,
    steamvr_scene_app: Option<SteamVrSceneApp>,
    steamvr_version: Option<String>,
    visibility_request_pending: Option<bool>,
    last_submitted_had_self: bool,
    stopped: bool,
    state: OverlayState,
    redraw_requested: bool,
    hide_deadline: Option<Instant>,
    presentation_diagnostics: PresentationDiagnostics,
    pending_logical_revision_acceptance: bool,
    last_logical_caption_identity: LogicalCaptionIdentity,
    last_presentation_correlation: Option<PresentationCorrelation>,
    last_presentation_backend: Option<PresentationBackend>,
    pending_presentation_causes: PresentationCauses,
    spatial_lock: SpatialReanchorPolicy,
    pending_spatial_diagnostics: Vec<SpatialDiagnostic>,
    handoff_experiment: HandoffExperiment,
    retained_frame: Option<RetainedFrame>,
    spatial_pose_unavailable: bool,
    readiness_status_context: ReadinessStatusContext,
    last_renderer_degradation: Option<RendererDegradationSummary>,
    diagnostic_dropped: u64,
    reliable_delivery_failures: u64,
    caption_slide: Option<CaptionSlide>,
    scroll: Option<ScrollScene>,
    scroll_cadence: Duration,
}

#[derive(Debug, Clone)]
struct RetainedFrame {
    frame: Arc<RenderedFrame>,
    scene_generation: u64,
    render_generation: u64,
    blocks: Vec<CaptionBlock>,
    presentation: CaptionPresentation,
    backend: PresentationBackend,
    openvr_adapter_identity: crate::presentation::AdapterIdentity,
    renderer_adapter_identity: crate::presentation::AdapterIdentity,
    content_identity: u64,
}

impl PartialEq for RetainedFrame {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.frame, &other.frame)
            && self.scene_generation == other.scene_generation
            && self.render_generation == other.render_generation
            && self.blocks == other.blocks
            && self.presentation == other.presentation
            && self.backend == other.backend
            && self.openvr_adapter_identity == other.openvr_adapter_identity
            && self.renderer_adapter_identity == other.renderer_adapter_identity
            && self.content_identity == other.content_identity
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotApplyOutcome {
    Applied {
        incoming_revision: u64,
        current_revision: u64,
        visual_changed: bool,
        redraw_requested: bool,
    },
    Ignored {
        incoming_revision: u64,
        current_revision: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct LogicalCaptionIdentity(Vec<LogicalCaptionBlockIdentity>, bool);

#[derive(Debug, Clone, PartialEq, Eq)]
struct LogicalCaptionBlockIdentity {
    slot_index: usize,
    channel: String,
    block_variant: OverlayPresentationBlockVariant,
    primary_text: String,
    secondary_text: String,
    secondary_enabled: bool,
    primary_language: Option<String>,
    secondary_language: Option<String>,
    speaker_style: Option<String>,
}

pub type OverlayRuntime = PresentationRuntime;

impl PresentationRuntime {
    fn configure_retry_profile(&mut self, retry_profile: &'static str) {
        self.presentation_diagnostics
            .configure_retry_profile(retry_profile);
    }

    fn configure_handoff_experiment(&mut self, experiment: HandoffExperiment) {
        self.handoff_experiment = experiment;
    }
    pub fn new(snapshot: OverlayPresentationSnapshot) -> Self {
        let (spatial_lock, spatial_result) =
            SpatialReanchorPolicy::from_initial_snapshot(&snapshot);
        let mut runtime = Self {
            ready: false,
            first_texture_submitted: false,
            overlay_visible: false,
            runtime_visibility_observed: None,
            steamvr_scene_app: None,
            steamvr_version: None,
            visibility_request_pending: None,
            last_submitted_had_self: false,
            stopped: false,
            state: OverlayState::default(),
            redraw_requested: false,
            hide_deadline: None,
            presentation_diagnostics: PresentationDiagnostics::new(),
            pending_logical_revision_acceptance: true,
            last_logical_caption_identity: LogicalCaptionIdentity::default(),
            last_presentation_correlation: None,
            last_presentation_backend: None,
            pending_presentation_causes: {
                let mut causes = PresentationCauses::default();
                causes.insert(PresentationCause {
                    kind: PresentationCauseKind::Startup,
                    channel: None,
                    trigger_generation: None,
                });
                causes
            },
            spatial_lock,
            pending_spatial_diagnostics: spatial_result.diagnostics,
            spatial_pose_unavailable: false,
            handoff_experiment: HandoffExperiment::Off,
            retained_frame: None,
            readiness_status_context: ReadinessStatusContext::default(),
            last_renderer_degradation: None,
            diagnostic_dropped: 0,
            reliable_delivery_failures: 0,
            caption_slide: None,
            scroll: None,
            scroll_cadence: Duration::ZERO,
        };
        if runtime.state.seed_snapshot(&snapshot) {
            runtime.redraw_requested = true;
        }
        runtime.last_logical_caption_identity = logical_caption_identity(runtime.state());
        runtime
    }

    pub fn state(&self) -> &OverlayState {
        &self.state
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub fn mark_ready_for_test(&mut self) {
        self.ready = true;
    }

    pub fn ready_sent(&self) -> bool {
        self.ready
    }

    pub async fn submit_first_texture_for_test(&mut self) -> Result<(), RuntimeFailure> {
        self.first_texture_submitted = true;
        self.ready = true;
        Ok(())
    }

    pub fn apply_snapshot(
        &mut self,
        snapshot: OverlayPresentationSnapshot,
    ) -> SnapshotApplyOutcome {
        let current_revision = self.state.snapshot().revision;
        if snapshot.revision <= current_revision {
            return SnapshotApplyOutcome::Ignored {
                incoming_revision: snapshot.revision,
                current_revision,
            };
        }
        self.retained_frame = None;

        let previous_calibration = self.state.calibration().clone();
        let visual_changed = self.state.apply_snapshot(&snapshot);
        if let Some(scroll) = &mut self.scroll {
            if previous_calibration != snapshot.calibration {
                scroll.cancel_motion();
            } else {
                scroll.retire_missing(|channel, key, appearance| self.state.scene().slots().iter().flatten().any(|b|
                    (channel == Some(CaptionChannel::PeerChannel)) == (b.channel == "peer")
                    && key == b.occupant_key && appearance == b.appearance_seq));
            }
        }
        if let Some(slide) = &mut self.caption_slide {
            slide.prune(&self.state);
        }
        let spatial_reanchor_was_pending = self.spatial_lock.pending().is_some();
        self.pending_spatial_diagnostics.extend(
            self.spatial_lock
                .apply_snapshot_transition(&previous_calibration, self.state.snapshot())
                .diagnostics,
        );
        let logical_caption_identity = logical_caption_identity(self.state());
        if logical_caption_identity != self.last_logical_caption_identity {
            self.pending_logical_revision_acceptance = true;
            self.last_logical_caption_identity = logical_caption_identity;
        }
        if visual_changed
            || (!spatial_reanchor_was_pending && self.spatial_lock.pending().is_some())
        {
            self.redraw_requested = true;
            self.pending_presentation_causes.insert(PresentationCause {
                kind: PresentationCauseKind::SceneUpdate,
                channel: None,
                trigger_generation: Some(snapshot.revision),
            });
        }
        if self.first_texture_submitted && !self.redraw_requested {
            if let Some(slide) = &mut self.caption_slide {
                slide.accept_unchanged_pixels(&self.state);
            }
        }

        SnapshotApplyOutcome::Applied {
            incoming_revision: snapshot.revision,
            current_revision: self.state.snapshot().revision,
            visual_changed,
            redraw_requested: self.redraw_requested,
        }
    }

    async fn emit_owner_status(
        &self,
        bridge: &mut BridgeClient,
        health_challenge_id: Option<u64>,
        due_elapsed_ms: u64,
        recovering: bool,
        terminal_failed: bool,
        due_active: bool,
        primary_failure_reason: Option<&'static str>,
        cleanup_failure_reason: Option<&'static str>,
    ) -> Result<(), RuntimeFailure> {
        let latest_handoff_revision = self
            .last_presentation_correlation
            .map(|correlation| correlation.scene_generation);
        let has_drawable_text = self.has_drawable_text();
        let projection = project_owner_status(OwnerStatusInput {
            overlay_instance_id: bridge.overlay_instance_id(),
            runtime_generation: bridge.runtime_generation(),
            health_challenge_id,
            latest_applied_revision: self.state.snapshot().revision,
            latest_handoff_revision,
            desired_visible: self.desires_overlay_visible(|| has_drawable_text),
            observed_runtime_visible: self.runtime_visibility_observed,
            steamvr_scene_app: self.steamvr_scene_app.map(SteamVrSceneApp::as_str),
            steamvr_version: self.steamvr_version.as_deref(),
            has_drawable_text,
            first_texture_submitted: self.first_texture_submitted,
            spatial_pose_unavailable: self.spatial_pose_unavailable,
            due_elapsed_ms,
            recovering,
            terminal_failed,
            due_active,
            in_flight_stage: self
                .presentation_diagnostics
                .records()
                .back()
                .map(|record| record.stage),
            primary_failure_reason,
            cleanup_failure_reason,
            diagnostic_dropped: self.diagnostic_dropped,
            reliable_delivery_failures: self.reliable_delivery_failures,
        });
        bridge
            .send_json(projection.payload)
            .await
            .map_err(|error| RuntimeFailure::Bridge(error.to_string()))
    }

    async fn emit_readiness_health_status(
        &self,
        bridge: &mut BridgeClient,
        health_challenge_id: u64,
    ) -> Result<(), RuntimeFailure> {
        let status = self.readiness_status_context;
        self.emit_owner_status(
            bridge,
            Some(health_challenge_id),
            status.due_elapsed_ms(),
            status.recovering,
            false,
            status.due_started_at.is_some(),
            None,
            None,
        )
        .await
    }

    fn has_accepted_due_work(&self) -> bool {
        !self.spatial_pose_retry_pending() && self.redraw_requested
    }

    fn spatial_pose_retry_pending(&self) -> bool {
        self.spatial_pose_unavailable && self.spatial_lock.pending().is_some()
    }

    pub fn redraw_requested(&self) -> bool {
        self.redraw_requested
    }

    pub fn clear_redraw_flag(&mut self) {
        self.redraw_requested = false;
    }

    pub fn request_native_presentation_retry(&mut self) -> bool {
        if self.stopped {
            return false;
        }
        self.redraw_requested = true;
        self.pending_presentation_causes.insert(PresentationCause {
            kind: PresentationCauseKind::ExternalRetry,
            channel: None,
            trigger_generation: None,
        });
        true
    }

    fn request_fresh_presentation_retry(
        &mut self,
        channel: FreshRetryChannel,
        trigger_generation: u64,
    ) -> bool {
        if self.stopped {
            return false;
        }
        self.redraw_requested = true;
        self.pending_presentation_causes.insert(PresentationCause {
            kind: PresentationCauseKind::NativeFreshRetry,
            channel: Some(match channel {
                FreshRetryChannel::SelfChannel => PresentationCauseChannel::SelfChannel,
                FreshRetryChannel::Peer => PresentationCauseChannel::Peer,
            }),
            trigger_generation: Some(trigger_generation),
        });
        true
    }

    fn retain_failed_presentation_causes(&mut self, correlation: PresentationCorrelation) {
        let mut causes = correlation.logical_causes;
        causes.remove(PresentationCause {
            kind: PresentationCauseKind::CaptionMotion,
            channel: None,
            trigger_generation: None,
        });
        self.pending_presentation_causes.merge(causes);
    }

    fn retained_frame_matches(
        &self,
        blocks: &[CaptionBlock],
        presentation: &CaptionPresentation,
        backend: PresentationBackend,
        openvr_adapter_identity: crate::presentation::AdapterIdentity,
        renderer_adapter_identity: crate::presentation::AdapterIdentity,
        presentation_causes: PresentationCauses,
    ) -> bool {
        self.handoff_experiment == HandoffExperiment::CachedFrameRehandoff
            && presentation_causes.is_native_fresh_retry_only()
            && self.first_texture_submitted
            && !self.spatial_pose_retry_pending()
            && self.retained_frame.as_ref().is_some_and(|retained| {
                retained.scene_generation == self.state.snapshot().revision
                    && retained.blocks == blocks
                    && retained.presentation == *presentation
                    && retained.backend == backend
                    && retained.openvr_adapter_identity == openvr_adapter_identity
                    && retained.renderer_adapter_identity == renderer_adapter_identity
            })
    }

    async fn emit_renderer_degradation_if_changed(
        &mut self,
        logger: &OverlayLogger,
        diagnostics: &RenderDiagnostics,
    ) -> Result<(), RuntimeFailure> {
        let current = RendererDegradationSummary::from_diagnostics(diagnostics);
        if current == self.last_renderer_degradation {
            return Ok(());
        }
        self.last_renderer_degradation = current;
        let Some(summary) = current else {
            return Ok(());
        };
        logger
            .warn(format!(
                "renderer_degradation style_resolution_fallback_lines={} heuristic_layout_fallbacks={} scope=changed physical_hmd_visibility=not_observable",
                summary.style_resolution_fallback_lines,
                summary.heuristic_layout_fallbacks,
            ))
            .await
            .map_err(|error| RuntimeFailure::Bridge(error.to_string()))
    }

    fn record_visibility_request(
        &mut self,
        reason: &'static str,
        desired_visible: bool,
        succeeded: bool,
    ) {
        let (Some(correlation), Some(backend)) = (
            self.last_presentation_correlation,
            self.last_presentation_backend,
        ) else {
            return;
        };
        self.presentation_diagnostics.configure_event_metadata(
            reason,
            HandoffMode::Off,
            self.retained_frame
                .as_ref()
                .map(|retained| retained.content_identity),
        );
        self.presentation_diagnostics.record_visibility_request(
            correlation,
            backend,
            desired_visible,
            succeeded,
        );
    }

    pub async fn handle_event(&mut self, event: OverlayBridgeEvent) -> Result<(), RuntimeFailure> {
        match event {
            OverlayBridgeEvent::Shutdown => {
                self.shutdown_presentation();
                Ok(())
            }
        }
    }

    pub async fn handle_bridge_loss_for_test(&mut self) -> Result<(), RuntimeFailure> {
        let was_ready = self.ready;
        self.shutdown_presentation();
        if was_ready {
            Err(RuntimeFailure::RuntimeDisconnected)
        } else {
            Ok(())
        }
    }

    fn shutdown_presentation(&mut self) {
        self.stopped = true;
        self.redraw_requested = false;
        self.hide_deadline = None;
        self.caption_slide = None;
        self.scroll = None;
        self.retained_frame = None;
        self.overlay_visible = false;
        self.first_texture_submitted = false;
        self.presentation_diagnostics.shutdown();
        self.last_presentation_correlation = None;
        self.last_presentation_backend = None;
        self.pending_presentation_causes = PresentationCauses::default();
    }

    pub async fn emit_ready(
        &mut self,
        bridge: &mut BridgeClient,
        logger: &OverlayLogger,
    ) -> Result<(), RuntimeFailure> {
        let ready_event = json!({
            "type": "overlay_ready",
            "overlay_instance_id": bridge.overlay_instance_id(),
            "runtime_generation": bridge.runtime_generation(),
            "capabilities": {
                "execution_contract": {
                    "version": 1,
                    "revision": "r2"
                },
                "native_presentation_retry": {
                    "version": 2,
                    "ownership": "exclusive"
                },
                "speaker_identity_presentation": {
                    "version": 2,
                    "policy": "immutable_first_readable_style"
                }
            }
        });
        bridge
            .send_json(ready_event.clone())
            .await
            .map_err(|error| RuntimeFailure::Bridge(error.to_string()))?;
        logger
            .emit_stdout_event(&ready_event)
            .await
            .map_err(|error| RuntimeFailure::Bridge(error.to_string()))?;
        self.ready = true;
        Ok(())
    }

    pub async fn submit_frame_if_needed<S: OverlayFrameSubmitter>(
        &mut self,
        renderer: &CaptionRenderer,
        openvr: &mut S,
        bridge: &mut BridgeClient,
        logger: &OverlayLogger,
    ) -> Result<(), RuntimeFailure> {
        self.submit_frame_if_needed_with_timing(renderer, openvr, bridge, logger, false)
            .await
            .map(|_| ())
    }

    async fn submit_frame_if_needed_with_timing<S: OverlayFrameSubmitter>(
        &mut self,
        renderer: &CaptionRenderer,
        openvr: &mut S,
        bridge: &mut BridgeClient,
        logger: &OverlayLogger,
        preemptible: bool,
    ) -> Result<FrameCycleOutcome, RuntimeFailure> {
        if renderer.has_incomplete_producer() {
            let retained_observer = ReadinessCancellation::default();
            match renderer
                .prepare_frame_for_submission(&retained_observer)
                .await
            {
                ReadinessOutcome::Ready => {}
                ReadinessOutcome::TimedOut => return Err(RuntimeFailure::ReadinessTimedOut),
                ReadinessOutcome::Cancelled => return Err(RuntimeFailure::ReadinessCancelled),
                ReadinessOutcome::Failed => return Err(RuntimeFailure::ReadinessFailed),
                ReadinessOutcome::NativeFailed(failure) => return Err(RuntimeFailure::ReadinessNative(failure)),
            }
        }
        if self.stopped {
            return Err(RuntimeFailure::Stopped);
        }
        if self.first_texture_submitted && !self.redraw_requested {
            return Ok(FrameCycleOutcome::NoWork);
        }

        let prepare_started = Instant::now();
        let presentation = CaptionPresentation {
            background_alpha: self.state.calibration().background_alpha,
            text_scale: self.state.calibration().text_scale,
            speaker_divider: self.state.speaker_divider(),
        };
        renderer.set_presentation(presentation.clone());
        openvr
            .apply_calibration(self.state.calibration())
            .map_err(|error| RuntimeFailure::OpenVr(error.native_failure().at("calibration")))?;

        let presentation_backend = renderer.presentation_backend();
        let openvr_adapter_identity = renderer.openvr_adapter_identity();
        let renderer_adapter_identity = renderer.adapter_identity();
        self.presentation_diagnostics.configure_adapter_handoff(
            openvr_adapter_identity,
            renderer_adapter_identity,
            renderer.adapter_match(openvr_adapter_identity),
        );
        let scene_generation = self.state.snapshot().revision;
        let mut presentation_causes = std::mem::take(&mut self.pending_presentation_causes);
        let mut blocks = self.caption_blocks();
        let scroll_geometry = self.scroll.as_ref().map(|_| Geometry::new(presentation.text_scale));
        let sampled_at = self.caption_slide.as_ref().map(|_| Instant::now());
        let allow_entrances = self.first_texture_submitted;
        let mut displaced = false;
        let moving = if let (Some(slide), Some(sampled_at)) = (&self.caption_slide, sampled_at) {
            let slots = self.state.scene().slots();
            let samples = slide.sample(&self.state, sampled_at, allow_entrances);
            for (block, slot) in blocks.iter_mut().zip(slots.iter().flatten()) {
                if let Some(sample) = samples[slot.slot_index] {
                    block.main_slide_remaining = sample.remaining(sampled_at);
                    displaced |= block.main_slide_remaining != 0.0;
                }
            }
            displaced || slide.next_due().is_some()
        } else {
            false
        };
        if moving {
            presentation_causes.insert(PresentationCause {
                kind: PresentationCauseKind::CaptionMotion,
                channel: None,
                trigger_generation: None,
            });
        }
        let cached_rehandoff = !moving
            && !renderer.has_incomplete_producer()
            && self.retained_frame_matches(
                &blocks,
                &presentation,
                presentation_backend,
                openvr_adapter_identity,
                renderer_adapter_identity,
                presentation_causes,
            );
        let content_identity = self
            .retained_frame
            .as_ref()
            .filter(|_| cached_rehandoff)
            .map(|retained| retained.content_identity)
            .or_else(|| Some(frame_content_identity(&blocks, &presentation)));
        let handoff_mode = if cached_rehandoff {
            HandoffMode::CachedFrameRehandoff
        } else {
            HandoffMode::Off
        };
        self.presentation_diagnostics.configure_event_metadata(
            if cached_rehandoff {
                "cadence_identical_completed_frame"
            } else {
                "fresh_render_required"
            },
            handoff_mode,
            content_identity,
        );
        if self.pending_logical_revision_acceptance {
            self.presentation_diagnostics.accept_logical_revision(
                presentation_backend,
                scene_generation,
                presentation_causes.clone(),
            );
            self.pending_logical_revision_acceptance = false;
        }
        let presentation_correlation = if cached_rehandoff {
            let retained_render_generation = self
                .retained_frame
                .as_ref()
                .expect("matched retained frame")
                .render_generation;
            self.presentation_diagnostics.begin_rehandoff(
                scene_generation,
                presentation_causes,
                retained_render_generation,
            )
        } else {
            self.presentation_diagnostics
                .begin_presentation(scene_generation, presentation_causes)
        }
        .expect("active presentation diagnostics owner");
        let cpu_prepare_us = duration_us(prepare_started.elapsed());
        let has_drawable_text = blocks.iter().any(CaptionBlock::has_drawable_text);
        if has_drawable_text {
            if let Some(actual_visible) = openvr.observed_overlay_visible() {
                self.note_observed_runtime_visible(actual_visible);
                self.presentation_diagnostics.configure_event_metadata(
                    "runtime_visibility_query",
                    handoff_mode,
                    content_identity,
                );
                self.presentation_diagnostics.record_visibility(
                    presentation_correlation,
                    presentation_backend,
                    true,
                    actual_visible,
                    actual_visible,
                );
            }
        }
        let should_show_after_submit = has_drawable_text
            && !self.overlay_visible
            && self.visibility_request_pending != Some(true);
        if has_drawable_text {
            self.hide_deadline = None;
        } else if self.first_texture_submitted
            && (self.overlay_visible || self.visibility_request_pending == Some(true))
            && self.hide_deadline.is_none()
        {
            self.hide_deadline = Some(Instant::now() + EMPTY_OVERLAY_HIDE_DELAY);
        }
        let retained_before_cycle = self.retained_frame.take();
        let render_started = Instant::now();
        let mut next_scroll = self.scroll.as_ref().zip(scroll_geometry).filter(|_| !cached_rehandoff)
            .map(|(scene, g)|scene.prepare(&blocks,g,self.first_texture_submitted));
        let (frame, fresh_render) = if cached_rehandoff {
            (
                retained_before_cycle
                    .expect("matching retained frame remains available")
                    .frame,
                false,
            )
        } else {
            drop(retained_before_cycle);
            let render_result = if let Some((scene, g)) = next_scroll.as_mut().zip(scroll_geometry) {
                renderer.render_scroll_frame(blocks.clone(), scene, g)
            } else if blocks.is_empty() {
                renderer.render_empty_frame()
            } else {
                renderer.render_blocks_with_debug_overlay(blocks.clone(), None)
            };
            let cpu_render_us = duration_us(render_started.elapsed());
            self.presentation_diagnostics.record_render_return(
                presentation_correlation,
                presentation_backend,
                render_result.is_ok(),
                cpu_prepare_us,
                cpu_render_us,
            );
            match render_result {
                Ok(frame) => (Arc::new(frame), true),
                Err(error) => {
                    self.retain_failed_presentation_causes(presentation_correlation);
                    return Err(RuntimeFailure::Render(error.frame_failure()));
                }
            }
        };
        if fresh_render {
            self.emit_renderer_degradation_if_changed(logger, frame.diagnostics())
                .await?;
        }
        let self_block_count = visible_self_block_count(frame.layout());
        let readiness_cancellation = ReadinessCancellation::default();
        let readiness_started = Instant::now();
        if self.stopped {
            readiness_cancellation.cancel();
        }
        let mut readiness =
            Box::pin(renderer.prepare_frame_for_submission(&readiness_cancellation));
        let mut pending_message = None;
        let readiness_deadline = Instant::now() + GPU_READINESS_OWNER_TIMEOUT;
        let mut ignored_message_count = 0usize;
        let readiness_outcome = if preemptible {
            loop {
                tokio::select! {
                    biased;
                    message = bridge.next_message() => {
                        let health_challenge = match &message {
                            Ok(BridgeIncoming::HealthChallenge(challenge)) => {
                                self.emit_readiness_health_status(
                                    bridge,
                                    challenge.challenge_id,
                                )
                                .await?;
                                true
                            }
                            _ => false,
                        };
                        let ignored =
                            health_challenge || matches!(message, Ok(BridgeIncoming::Heartbeat));
                        if ignored {
                            if Instant::now() >= readiness_deadline {
                                break ReadinessOutcome::TimedOut;
                            }
                            ignored_message_count += 1;
                            if ignored_message_count >= MAX_IGNORED_MESSAGES_BEFORE_READINESS_POLL {
                                ignored_message_count = 0;
                                if let Some(outcome) = readiness.as_mut().now_or_never() {
                                    break outcome;
                                }
                            }
                            continue;
                        }
                        readiness_cancellation.cancel();
                        pending_message = Some(message);
                        break readiness.await;
                    }
                    _ = sleep_until(readiness_deadline) => break ReadinessOutcome::TimedOut,
                    outcome = &mut readiness => break outcome,
                }
            }
        } else {
            readiness.await
        };
        self.presentation_diagnostics.record_readiness(
            presentation_correlation,
            presentation_backend,
            readiness_outcome,
            duration_us(readiness_started.elapsed()),
        );
        if let Some(message) = pending_message.filter(|_| matches!(readiness_outcome, ReadinessOutcome::Ready | ReadinessOutcome::Cancelled | ReadinessOutcome::TimedOut)) {
            self.retain_failed_presentation_causes(presentation_correlation);
            return Ok(FrameCycleOutcome::Preempted(message));
        }
        if readiness_outcome != ReadinessOutcome::Ready {
            self.retain_failed_presentation_causes(presentation_correlation);
            let failure = match readiness_outcome {
                ReadinessOutcome::TimedOut => RuntimeFailure::ReadinessTimedOut,
                ReadinessOutcome::Cancelled => RuntimeFailure::ReadinessCancelled,
                ReadinessOutcome::Failed => RuntimeFailure::ReadinessFailed,
                ReadinessOutcome::NativeFailed(failure) => RuntimeFailure::ReadinessNative(failure),
                ReadinessOutcome::Ready => unreachable!(),
            };
            return Err(failure);
        }
        if has_drawable_text {
            if let Some(pending) = self.spatial_lock.pending() {
                let reanchor_result = openvr.reanchor_spatial_locked();
                match reanchor_result {
                    Ok(SpatialReanchorOutcome::Applied) => {
                        self.spatial_lock.complete_pending();
                        self.spatial_pose_unavailable = false;
                    }
                    Ok(SpatialReanchorOutcome::PoseUnavailable) => {
                        self.spatial_pose_unavailable = true;
                        self.redraw_requested = true;
                        self.retain_failed_presentation_causes(presentation_correlation);
                        self.pending_spatial_diagnostics.push(SpatialDiagnostic(format!(
                            "spatial_reanchor_pose_unavailable reason={} revision={scene_generation}",
                            pending.reason.as_str()
                        )));
                        self.emit_pending_spatial_diagnostics(logger).await;
                        return Ok(FrameCycleOutcome::NoWork);
                    }
                    Err(error) => {
                        self.retain_failed_presentation_causes(presentation_correlation);
                        return Err(RuntimeFailure::OpenVr(error.native_failure().at("reanchor")));
                    }
                }
            }
        }
        self.presentation_diagnostics.configure_event_metadata(
            if cached_rehandoff {
                "cached_completed_frame_rehandoff"
            } else {
                "fresh_render_submission"
            },
            handoff_mode,
            content_identity,
        );
        let aligned_old = if let (Some(next),Some(prior)) = (&next_scroll,&mut self.scroll) {
            match next.align_old_crop(prior, |g,row| openvr.request_scroll_bounds(g,row)) {
                Ok(alignment) => alignment.is_some(),
                Err(error) => {
                    self.retain_failed_presentation_causes(presentation_correlation);
                    return Err(RuntimeFailure::OpenVr(error.native_failure().at("scroll_bounds")));
                }
            }
        } else { false };
        self.presentation_diagnostics
            .record_submission_attempt(presentation_correlation, presentation_backend);
        let submission_started = Instant::now();
        let submission_result = openvr.submit_frame(&frame);
        self.presentation_diagnostics.record_submission_return(
            presentation_correlation,
            presentation_backend,
            submission_result.is_ok(),
            duration_us(submission_started.elapsed()),
        );
        if let Err(error) = submission_result {
            self.emit_pending_spatial_diagnostics(logger).await;
            self.retain_failed_presentation_causes(presentation_correlation);
            return Err(RuntimeFailure::OpenVr(error.native_failure().at("submit_frame")));
        }
        #[cfg(windows)]
        renderer.flush_submitted_frame();
        if let Some((mut scene, geometry)) = next_scroll.zip(scroll_geometry) {
            scene.published(Instant::now(), self.scroll_cadence);
            if !aligned_old {
                openvr.request_scroll_bounds(geometry,scene.requested_row)
                    .map_err(|e|RuntimeFailure::OpenVr(e.native_failure().at("scroll_bounds")))?;
            }
            self.scroll = Some(scene);
        }
        if should_show_after_submit {
            self.presentation_diagnostics.configure_event_metadata(
                "frame_submit_text_visible",
                handoff_mode,
                content_identity,
            );
            let visibility_result = openvr.set_overlay_visible(true);
            let visibility_succeeded = visibility_result.is_ok();
            self.presentation_diagnostics.record_visibility_request(
                presentation_correlation,
                presentation_backend,
                true,
                visibility_succeeded,
            );
            if visibility_succeeded {
                self.visibility_request_pending = Some(true);
                if let Some(observed) = openvr.observed_overlay_visible() {
                    self.note_observed_runtime_visible(observed);
                    self.presentation_diagnostics.record_visibility(
                        presentation_correlation,
                        presentation_backend,
                        true,
                        observed,
                        observed,
                    );
                }
            }
            if let Err(error) = visibility_result {
                return Err(RuntimeFailure::OpenVr(error.native_failure().at("show_overlay")));
            }
        }
        if !has_drawable_text && self.first_texture_submitted {
            self.hide_deadline = Some(Instant::now() + EMPTY_OVERLAY_HIDE_DELAY);
        }
        self.emit_pending_spatial_diagnostics(logger).await;
        self.last_presentation_correlation = Some(presentation_correlation);

        self.last_presentation_backend = Some(presentation_backend);
        self.last_submitted_had_self = self_block_count > 0;
        self.redraw_requested = false;
        if let (Some(slide), Some(sampled_at)) = (&mut self.caption_slide, sampled_at) {
            slide.submitted(&self.state, sampled_at, allow_entrances);
        }

        if !self.first_texture_submitted {
            self.first_texture_submitted = true;
            self.emit_ready(bridge, logger).await?;
        }

        self.retained_frame = (has_drawable_text && !displaced).then(|| RetainedFrame {
            frame,
            scene_generation,
            render_generation: presentation_correlation.render_generation,
            blocks,
            presentation,
            backend: presentation_backend,
            openvr_adapter_identity,
            renderer_adapter_identity,
            content_identity: content_identity.expect("frame identity is always computed"),
        });

        Ok(if cached_rehandoff {
            FrameCycleOutcome::CachedFrameRehandoff
        } else {
            FrameCycleOutcome::Submitted
        })
    }

    pub async fn run_event_loop<S: OverlayFrameSubmitter>(
        &mut self,
        bridge: &mut BridgeClient,
        renderer: &CaptionRenderer,
        openvr: &mut S,
        logger: &OverlayLogger,
    ) -> Result<(), RuntimeFailure> {
        let mut pending_message = None;
        loop {
            let hide_deadline = self.hide_deadline;
            let message = if let Some(message) = pending_message.take() {
                Some(message)
            } else {
                tokio::select! {
                    _ = sleep_until(hide_deadline.unwrap_or_else(Instant::now)), if hide_deadline.is_some() => {
                        self.handle_hide_deadline(openvr).await?;
                        None
                    }
                    message = bridge.next_message() => Some(message)
                }
            };
            if let Some(message) = message {
                let (continue_running, preempted_message) = self
                    .handle_bridge_message(message, renderer, openvr, bridge, logger)
                    .await?;
                if !continue_running {
                    return Ok(());
                }
                pending_message = preempted_message;
            }
        }
    }

    pub async fn submit_initial_frame_message_aware<S: OverlayFrameSubmitter>(
        &mut self,
        renderer: &CaptionRenderer,
        openvr: &mut S,
        bridge: &mut BridgeClient,
        logger: &OverlayLogger,
    ) -> Result<(), RuntimeFailure> {
        let mut pending_message = match self
            .submit_frame_if_needed_with_timing(renderer, openvr, bridge, logger, true)
            .await?
        {
            FrameCycleOutcome::Preempted(message) => Some(message),
            FrameCycleOutcome::Submitted
            | FrameCycleOutcome::CachedFrameRehandoff
            | FrameCycleOutcome::NoWork => None,
        };
        while let Some(message) = pending_message.take() {
            let (continue_running, next_message) = self
                .handle_bridge_message(message, renderer, openvr, bridge, logger)
                .await?;
            if !continue_running {
                return Ok(());
            }
            pending_message = if next_message.is_some() || !self.redraw_requested {
                next_message
            } else {
                match self
                    .submit_frame_if_needed_with_timing(renderer, openvr, bridge, logger, true)
                    .await?
                {
                    FrameCycleOutcome::Preempted(message) => Some(message),
                    FrameCycleOutcome::Submitted
                    | FrameCycleOutcome::CachedFrameRehandoff
                    | FrameCycleOutcome::NoWork => None,
                }
            };
        }
        Ok(())
    }

    async fn handle_bridge_message<S: OverlayFrameSubmitter>(
        &mut self,
        message: Result<BridgeIncoming, BridgeError>,
        renderer: &CaptionRenderer,
        openvr: &mut S,
        bridge: &mut BridgeClient,
        logger: &OverlayLogger,
    ) -> Result<(bool, Option<Result<BridgeIncoming, BridgeError>>), RuntimeFailure> {
        match message {
            Ok(BridgeIncoming::Heartbeat) => Ok((true, None)),
            Ok(BridgeIncoming::HealthChallenge(challenge)) => {
                self.emit_owner_status(
                    bridge,
                    Some(challenge.challenge_id),
                    0,
                    false,
                    false,
                    false,
                    None,
                    None,
                )
                .await?;
                Ok((true, None))
            }
            Ok(BridgeIncoming::Snapshot(snapshot)) => {
                self.apply_snapshot(snapshot);
                let pending = self
                    .submit_frame_if_needed_with_timing(renderer, openvr, bridge, logger, true)
                    .await?;
                Ok((true, pending.pending_message()))
            }
            Ok(BridgeIncoming::Event(event)) => {
                self.handle_event(event).await?;
                if self.stopped {
                    return Ok((false, None));
                }
                let pending = self
                    .submit_frame_if_needed_with_timing(renderer, openvr, bridge, logger, true)
                    .await?;
                Ok((true, pending.pending_message()))
            }
            Err(BridgeError::Disconnected) => {
                logger
                    .error("runtime_disconnected")
                    .await
                    .map_err(|error| RuntimeFailure::Bridge(error.to_string()))?;
                self.handle_bridge_loss_for_test().await?;
                logger
                    .emit_stdout_event(&json!({
                        "type": "runtime_error",
                        "failure_reason": "runtime_disconnected"
                    }))
                    .await
                    .map_err(|error| RuntimeFailure::Bridge(error.to_string()))?;
                Err(RuntimeFailure::RuntimeDisconnected)
            }
            Err(error) => Err(RuntimeFailure::Bridge(error.to_string())),
        }
    }

    async fn handle_hide_deadline<S: OverlayFrameSubmitter>(
        &mut self,
        openvr: &mut S,
    ) -> Result<(), RuntimeFailure> {
        self.hide_deadline = None;
        if !self.first_texture_submitted
            || (!self.overlay_visible && self.visibility_request_pending != Some(true))
            || self.has_drawable_text()
        {
            return Ok(());
        }
        self.presentation_diagnostics.configure_event_metadata(
            "empty_scene_hide_deadline",
            HandoffMode::Off,
            self.retained_frame
                .as_ref()
                .map(|retained| retained.content_identity),
        );
        let visibility_result = openvr.set_overlay_visible(false);
        let visibility_succeeded = visibility_result.is_ok();
        if visibility_succeeded {
            self.visibility_request_pending = Some(false);
        }
        if let (Some(correlation), Some(backend)) = (
            self.last_presentation_correlation,
            self.last_presentation_backend,
        ) {
            self.presentation_diagnostics.record_visibility_request(
                correlation,
                backend,
                false,
                visibility_succeeded,
            );
            if visibility_succeeded {
                if let Some(observed) = openvr.observed_overlay_visible() {
                    self.note_observed_runtime_visible(observed);
                    self.presentation_diagnostics.record_visibility(
                        correlation,
                        backend,
                        false,
                        observed,
                        !observed,
                    );
                }
            }
        }
        if let Err(error) = visibility_result {
            return Err(RuntimeFailure::OpenVr(error.native_failure().at("hide_overlay")));
        }
        Ok(())
    }

    fn has_drawable_text(&self) -> bool {
        self.state.scene().slots().iter().flatten().any(|slot| {
            has_drawable_caption_text(
                &slot.primary_text,
                &slot.secondary_text,
                slot.secondary_enabled,
            )
        })
    }

    fn desires_overlay_visible(&self, has_drawable_text: impl FnOnce() -> bool) -> bool {
        self.first_texture_submitted && (self.hide_deadline.is_some() || has_drawable_text())
    }

    fn note_observed_runtime_visible(&mut self, visible: bool) {
        self.overlay_visible = visible;
        self.runtime_visibility_observed = Some(visible);
        self.visibility_request_pending = None;
    }

    async fn emit_pending_spatial_diagnostics(&mut self, logger: &OverlayLogger) {
        let diagnostics = std::mem::take(&mut self.pending_spatial_diagnostics);
        for diagnostic in diagnostics {
            let SpatialDiagnostic(message) = diagnostic;
            let _ = logger.warn(message).await;
        }
    }

    pub fn presentation_diagnostics(&self) -> &PresentationDiagnostics {
        &self.presentation_diagnostics
    }

    #[doc(hidden)]
    pub fn pending_presentation_causes_for_test(&self) -> Vec<PresentationCause> {
        self.pending_presentation_causes.to_vec()
    }

    fn frame_progress(&self) -> FrameProgress {
        FrameProgress {
            correlation: self.last_presentation_correlation,
        }
    }
}

fn duration_us(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

fn frame_content_identity(blocks: &[CaptionBlock], presentation: &CaptionPresentation) -> u64 {
    let mut hasher = DefaultHasher::new();
    blocks.len().hash(&mut hasher);
    for block in blocks {
        block.id.hash(&mut hasher);
        block.occupant_key.hash(&mut hasher);
        block.occupant_generation.hash(&mut hasher);
        block.primary_text.hash(&mut hasher);
        block.secondary_text.hash(&mut hasher);
        block.secondary_enabled.hash(&mut hasher);
        block.primary_language.hash(&mut hasher);
        block.secondary_language.hash(&mut hasher);
        block.block_variant.hash(&mut hasher);
        block.channel.hash(&mut hasher);
        block.speaker_style.hash(&mut hasher);
        block.opacity.to_bits().hash(&mut hasher);
        block.offset_y_px.to_bits().hash(&mut hasher);
        block.height_scale.to_bits().hash(&mut hasher);
        block.slot_index.hash(&mut hasher);
        block.slot_top_px.to_bits().hash(&mut hasher);
        block.slot_assigned.hash(&mut hasher);
    }
    presentation.background_alpha.to_bits().hash(&mut hasher);
    presentation.text_scale.to_bits().hash(&mut hasher);
    presentation.speaker_divider.hash(&mut hasher);
    hasher.finish()
}

#[derive(Debug, Clone)]
pub struct NativePresentationRetryHandle {
    sender: mpsc::Sender<()>,
}

pub const NATIVE_FRESH_RETRY_CADENCE: Duration = Duration::from_millis(100);
pub const NATIVE_FRESH_RETRY_DEADLINE: Duration = Duration::from_millis(500);
pub const NATIVE_FRESH_RETRY_MAX_COMPLETED: u32 = 5;
pub const NATIVE_STREAM_RETRY_MAX_COMPLETED: u32 = 4;
pub const NATIVE_READINESS_NO_PROGRESS_TIMEOUT: Duration = Duration::from_secs(2);

impl NativePresentationRetryHandle {
    pub fn request(&self) -> bool {
        match self.sender.try_send(()) {
            Ok(()) | Err(mpsc::error::TrySendError::Full(())) => true,
            Err(mpsc::error::TrySendError::Closed(())) => false,
        }
    }
}

pub struct NativePresentationOwner<S: OverlayFrameSubmitter> {
    runtime: PresentationRuntime,
    renderer: Option<CaptionRenderer>,
    openvr: Option<S>,
    retry_sender: Option<mpsc::Sender<()>>,
    retry_receiver: mpsc::Receiver<()>,
    retry_policy: NativeFreshRetryPolicy,
    retry_episodes: RetryEpisodes,
    successful_attempt_audit: VecDeque<PresentationCorrelation>,
    readiness_timeouts_since_success: u32,
    readiness_no_progress_timeout: Duration,
    readiness_no_progress_deadline: Option<Instant>,
    readiness_retry_due: Option<Instant>,
    pose_wait_suspended: bool,
    next_status_due: Instant,
    last_retry_diagnostic_sequence: u64,
    runtime_stop_reason: Option<RuntimeStopReason>,
    caption_motion_trace_dir: Option<std::path::PathBuf>,
}

impl<S: OverlayFrameSubmitter> NativePresentationOwner<S> {
    pub fn new(
        snapshot: OverlayPresentationSnapshot,
        renderer: CaptionRenderer,
        openvr: S,
    ) -> Self {
        Self::new_with_profile(snapshot, renderer, openvr, QuietTailProfile::default())
    }

    pub fn new_with_profile(
        snapshot: OverlayPresentationSnapshot,
        renderer: CaptionRenderer,
        openvr: S,
        profile: QuietTailProfile,
    ) -> Self {
        let (retry_sender, retry_receiver) = mpsc::channel(1);
        let mut runtime = PresentationRuntime::new(snapshot);
        runtime.configure_retry_profile(profile.id());
        Self {
            runtime,
            renderer: Some(renderer),
            openvr: Some(openvr),
            retry_sender: Some(retry_sender),
            retry_receiver,
            retry_policy: NativeFreshRetryPolicy::new(
                NATIVE_FRESH_RETRY_CADENCE,
                profile.scheduling_wall(),
                profile.max_final_opportunities(),
            ),
            retry_episodes: RetryEpisodes::new(),
            successful_attempt_audit: VecDeque::with_capacity(NATIVE_FRESH_AUDIT_CAPACITY),
            readiness_timeouts_since_success: 0,
            readiness_no_progress_timeout: NATIVE_READINESS_NO_PROGRESS_TIMEOUT,
            readiness_no_progress_deadline: None,
            readiness_retry_due: None,
            pose_wait_suspended: false,
            next_status_due: Instant::now(),
            last_retry_diagnostic_sequence: 0,
            runtime_stop_reason: None,
            caption_motion_trace_dir: None,
        }
    }

    fn new_with_profile_and_experiment(
        snapshot: OverlayPresentationSnapshot,
        renderer: CaptionRenderer,
        openvr: S,
        profile: QuietTailProfile,
        experiment: HandoffExperiment,
    ) -> Self {
        let mut owner = Self::new_with_profile(snapshot, renderer, openvr, profile);
        owner.runtime.configure_handoff_experiment(experiment);
        owner
    }

    fn configure_caption_motion_trace(&mut self, log_dir: &Path, option: Option<&std::ffi::OsStr>) {
        if caption_motion_trace::requested(option) {
            self.caption_motion_trace_dir = Some(log_dir.to_path_buf());
            self.runtime
                .presentation_diagnostics
                .retain_for_shutdown_trace();
        }
    }

    #[doc(hidden)]
    pub fn set_handoff_experiment_for_test(&mut self, experiment: HandoffExperiment) {
        self.runtime.configure_handoff_experiment(experiment);
    }

    #[doc(hidden)]
    pub fn new_with_retry_policy_for_test(
        snapshot: OverlayPresentationSnapshot,
        renderer: CaptionRenderer,
        openvr: S,
        cadence: Duration,
        deadline: Duration,
        max_completed: u32,
    ) -> Self {
        let mut owner = Self::new(snapshot, renderer, openvr);
        owner.retry_policy = NativeFreshRetryPolicy {
            cadence,
            deadline,
            max_completed,
        };
        owner
    }

    #[doc(hidden)]
    pub fn set_readiness_no_progress_timeout_for_test(&mut self, timeout: Duration) {
        self.readiness_no_progress_timeout = timeout;
        self.readiness_no_progress_deadline = None;
    }

    #[doc(hidden)]
    pub fn readiness_timeout_count_for_test(&self) -> u32 {
        self.readiness_timeouts_since_success
    }

    pub fn runtime(&self) -> &PresentationRuntime {
        &self.runtime
    }

    pub fn retry_handle(&self) -> NativePresentationRetryHandle {
        NativePresentationRetryHandle {
            sender: self
                .retry_sender
                .as_ref()
                .expect("active native presentation owner")
                .clone(),
        }
    }

    pub fn resources_released(&self) -> bool {
        self.renderer.is_none() && self.openvr.is_none() && self.retry_sender.is_none()
    }

    #[doc(hidden)]
    pub fn fresh_retry_audit_for_test(
        &self,
    ) -> Vec<(&'static str, u64, &'static str, u32, Duration)> {
        self.retry_episodes.audit()
    }

    #[doc(hidden)]
    pub fn fresh_retry_audit_dropped_for_test(&self) -> u64 {
        self.retry_episodes.audit_dropped()
    }

    #[doc(hidden)]
    pub fn successful_attempt_audit_for_test(&self) -> Vec<PresentationCorrelation> {
        self.successful_attempt_audit.iter().copied().collect()
    }

    fn complete_due_progress(&mut self) {
        self.readiness_timeouts_since_success = 0;
        self.readiness_no_progress_deadline = None;
        self.readiness_retry_due = None;
    }

    fn capture_successful_attempt(&mut self) {
        self.complete_due_progress();
        let Some(correlation) = self.runtime.frame_progress().correlation else {
            return;
        };
        if self
            .successful_attempt_audit
            .back()
            .is_some_and(|previous| previous.submission_attempt == correlation.submission_attempt)
        {
            return;
        }
        if self.successful_attempt_audit.len() == NATIVE_FRESH_AUDIT_CAPACITY {
            self.successful_attempt_audit.pop_front();
        }
        self.successful_attempt_audit.push_back(correlation);
    }

    fn record_fresh_retry(&mut self, schedule: NativeFreshSchedule, outcome: &'static str) {
        self.push_fresh_retry_audit(schedule, outcome);
    }

    fn push_fresh_retry_audit(&mut self, schedule: NativeFreshSchedule, outcome: &'static str) {
        let correlation = (outcome == "completed")
            .then(|| self.runtime.frame_progress().correlation)
            .flatten();
        let execution = correlation.map(|correlation| {
            let mut observed = (false, false, false);
            for record in self
                .runtime
                .presentation_diagnostics
                .records()
                .iter()
                .rev()
                .filter(|record| {
                    record.render_generation == Some(correlation.render_generation)
                        && record.submission_attempt == Some(correlation.submission_attempt)
                        && record.scene_generation == correlation.scene_generation
                })
            {
                match (record.stage, record.outcome) {
                    (PresentationStage::RenderReturned, PresentationOutcome::Success) => {
                        observed.0 = true
                    }
                    (PresentationStage::ReadinessObserved, PresentationOutcome::Ready) => {
                        observed.1 = true
                    }
                    (PresentationStage::SubmissionReturned, PresentationOutcome::Success) => {
                        observed.2 = true
                    }
                    _ => {}
                }
                if observed == (true, true, true) {
                    break;
                }
            }
            observed
        });
        self.retry_episodes
            .record(&schedule, outcome, correlation, execution);
        if outcome == "completed" && schedule.completed >= schedule.max_completed {
            self.retry_episodes
                .record(&schedule, "exhausted", None, None);
        }
    }

    async fn flush_retry_diagnostics(&mut self, bridge: &BridgeClient, logger: &OverlayLogger) {
        for fact in self
            .retry_episodes
            .diagnostics_since(self.last_retry_diagnostic_sequence)
        {
            let correlation = fact.correlation;
            let _ = logger.warn(format!("native_retry {}", json!({
                "overlay_instance_id": bridge.overlay_instance_id(),
                "runtime_generation": bridge.runtime_generation(),
                "sequence": fact.sequence,
                "channel": fact.channel.name(),
                "trigger_generation": fact.trigger_generation,
                "scene_generation": fact.scene_generation,
                "episode_generation": fact.episode_generation,
                "phase": fact.phase,
                "target_identity_hash": fact.target_identity_hash,
                "outcome": fact.outcome,
                "completed": fact.completed,
                "maximum": fact.max_completed,
                "active": fact.active,
                "due_in_ms": fact.due_in.as_millis() as u64,
                "deadline_in_ms": fact.deadline_in.as_millis() as u64,
                "observed_at_ms": fact.at.as_millis() as u64,
                "render_generation": correlation.map(|value| value.render_generation),
                "submission_attempt": correlation.map(|value| value.submission_attempt),
                "submitted_scene_generation": correlation.map(|value| value.scene_generation),
                "fresh_rendered": fact.execution.map(|value| value.0),
                "producer_ready": fact.execution.map(|value| value.1),
                "submission_succeeded": fact.execution.map(|value| value.2),
                "audit_dropped": self.retry_episodes.audit_dropped(),
                "physical_hmd_visibility": "not_observable",
            }))).await;
            self.last_retry_diagnostic_sequence = fact.sequence;
        }
    }

    fn channel_generation(&self, channel: FreshRetryChannel) -> Option<u64> {
        let generations = self
            .runtime
            .state()
            .snapshot()
            .native_fresh_render_generations
            .as_ref();
        match channel {
            FreshRetryChannel::SelfChannel => generations.and_then(|value| value.self_generation),
            FreshRetryChannel::Peer => generations.and_then(|value| value.peer),
        }
    }

    fn channel_target_identity(&self, channel: FreshRetryChannel) -> Option<String> {
        let generations = self.runtime.state().native_fresh_render_generations()?;
        let selected = match channel {
            FreshRetryChannel::SelfChannel => generations.self_target.as_ref(),
            FreshRetryChannel::Peer => generations.peer_target.as_ref(),
        };
        if channel == FreshRetryChannel::SelfChannel
            && selected.is_some_and(|target| target == "scene:self")
        {
            let phase = self.channel_episode(channel)?.phase;
            let (nonempty, active_self) = self
                .runtime
                .state()
                .blocks()
                .iter()
                .filter(|block| {
                    has_drawable_caption_text(
                        &block.primary_text,
                        &block.secondary_text,
                        block.secondary_enabled,
                    )
                })
                .fold((false, false), |(_, active), block| {
                    (
                        true,
                        active
                            || (block.channel == "self"
                                && block.block_variant
                                    == OverlayPresentationBlockVariant::ActiveSelf),
                    )
                });
            return (nonempty && (phase == NativeQuietTailPhase::Stream) == active_self)
                .then(|| "scene:self".to_string());
        }
        let fallback;
        let selected = if let Some(selected) = selected {
            selected
        } else {
            let candidates = self
                .runtime
                .state()
                .blocks()
                .iter()
                .filter(|block| {
                    block.channel == channel.name()
                        && block.block_variant == OverlayPresentationBlockVariant::Finalized
                        && !block.primary_text.trim().is_empty()
                })
                .map(|block| block.id.as_str())
                .collect::<Vec<_>>();
            if candidates.len() != 1 {
                return None;
            }
            fallback = candidates[0].to_string();
            &fallback
        };
        let episode = self.channel_episode(channel)?;
        self.runtime
            .state()
            .blocks()
            .iter()
            .any(|block| {
                block.channel == channel.name()
                    && block.id == *selected
                    && (episode.phase == NativeQuietTailPhase::Stream
                        || block.block_variant == OverlayPresentationBlockVariant::Finalized)
                    && !block.primary_text.trim().is_empty()
            })
            .then(|| selected.clone())
    }

    fn channel_episode(&self, channel: FreshRetryChannel) -> Option<NativeQuietTailEpisode> {
        let generations = self.runtime.state().native_fresh_render_generations()?;
        if let Some(episodes) = generations.quiet_tail_episodes.as_ref() {
            return match channel {
                FreshRetryChannel::SelfChannel => episodes.self_episode.clone(),
                FreshRetryChannel::Peer => episodes.peer.clone(),
            };
        }
        self.channel_generation(channel)
            .map(|generation| NativeQuietTailEpisode {
                phase: NativeQuietTailPhase::Final,
                generation,
            })
    }

    async fn reconcile_fresh_schedules(
        &mut self,
        _logger: &OverlayLogger,
    ) -> Result<(), RuntimeFailure> {
        if self.retry_policy.max_completed == 0 {
            return Ok(());
        }
        for channel in [FreshRetryChannel::SelfChannel, FreshRetryChannel::Peer] {
            let current_cause = self
                .retry_episodes
                .schedule(channel)
                .is_some_and(|schedule| {
                    self.runtime
                        .pending_presentation_causes
                        .contains(Self::intent_cause(
                            schedule,
                            PresentationCauseKind::NativeFreshRetry,
                        ))
                });
            let result = self.retry_episodes.reconcile(
                channel,
                RetryIntent {
                    generation: self.channel_generation(channel),
                    episode: self.channel_episode(channel),
                    target_identity: self.channel_target_identity(channel),
                    required_scene_generation: self.runtime.state().snapshot().revision,
                },
                Instant::now(),
                self.retry_policy,
                NATIVE_STREAM_RETRY_MAX_COMPLETED,
                current_cause,
            );
            if let Some((_, next)) = result.cause_transfer {
                self.runtime
                    .pending_presentation_causes
                    .insert(Self::intent_cause(
                        &next,
                        PresentationCauseKind::NativeFreshRetry,
                    ));
            }
            for transition in result.transitions {
                self.record_fresh_retry(transition.schedule, transition.outcome);
            }
        }
        Ok(())
    }

    fn next_fresh_due(&self) -> Option<Instant> {
        if self.runtime.spatial_pose_retry_pending() {
            return None;
        }
        self.retry_episodes
            .schedules()
            .map(|schedule| schedule.next_due)
            .min()
    }

    fn next_caption_slide_due(&self) -> Option<Instant> {
        if self.readiness_retry_due.is_some() || self.runtime.spatial_pose_retry_pending() {
            return None;
        }
        self.runtime
            .caption_slide
            .as_ref()
            .and_then(CaptionSlide::next_due)
    }

    fn next_scroll_due(&self) -> Option<Instant> {
        self.runtime.scroll.as_ref().filter(|_| !self.runtime.redraw_requested)
            .and_then(|s| s.next_due)
    }

    fn next_retry_wake(&self) -> Option<Instant> {
        [
            self.next_fresh_due(),
            self.readiness_retry_due,
            self.readiness_no_progress_deadline,
            self.next_caption_slide_due(),
            self.next_scroll_due(),
            Some(self.next_status_due),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    fn arm_due_deadline(&mut self) {
        if self.readiness_no_progress_deadline.is_none() {
            self.readiness_no_progress_deadline =
                Some(Instant::now() + self.readiness_no_progress_timeout);
        }
    }
    fn sync_runtime_readiness_status_context(&mut self) {
        let due_started_at = self.readiness_no_progress_deadline.map(|deadline| {
            deadline
                .checked_sub(self.readiness_no_progress_timeout)
                .unwrap_or(deadline)
        });
        self.runtime.readiness_status_context = ReadinessStatusContext {
            due_started_at,
            recovering: self.readiness_retry_due.is_some()
                || self.readiness_timeouts_since_success > 0,
        };
    }

    async fn emit_current_status(
        &mut self,
        bridge: &mut BridgeClient,
        health_challenge_id: Option<u64>,
        logger: &OverlayLogger,
    ) -> Result<(), RuntimeFailure> {
        self.runtime.diagnostic_dropped = logger.dropped_records();
        self.runtime.reliable_delivery_failures = logger.reliable_delivery_failures();
        self.runtime.steamvr_scene_app = self
            .openvr
            .as_ref()
            .and_then(|openvr| openvr.steamvr_scene_app());
        if self.runtime.steamvr_version.is_none() {
            self.runtime.steamvr_version = self
                .openvr
                .as_ref()
                .and_then(|openvr| openvr.steamvr_version());
        }
        let now = Instant::now();
        let due_elapsed_ms = self
            .readiness_no_progress_deadline
            .map(|deadline| {
                let started = deadline
                    .checked_sub(self.readiness_no_progress_timeout)
                    .unwrap_or(deadline);
                now.saturating_duration_since(started).as_millis() as u64
            })
            .unwrap_or(0);
        self.runtime
            .emit_owner_status(
                bridge,
                health_challenge_id,
                due_elapsed_ms,
                self.readiness_retry_due.is_some() || self.readiness_timeouts_since_success > 0,
                false,
                self.readiness_no_progress_deadline.is_some(),
                None,
                None,
            )
            .await
    }

    async fn emit_terminal_status(
        &mut self,
        bridge: &mut BridgeClient,
        primary_failure_reason: Option<&'static str>,
        cleanup_failure_reason: Option<&'static str>,
    ) -> Result<(), RuntimeFailure> {
        let now = Instant::now();
        let due_elapsed_ms = self
            .readiness_no_progress_deadline
            .map(|deadline| {
                let started = deadline
                    .checked_sub(self.readiness_no_progress_timeout)
                    .unwrap_or(deadline);
                now.saturating_duration_since(started).as_millis() as u64
            })
            .unwrap_or(0);
        self.runtime
            .emit_owner_status(
                bridge,
                None,
                due_elapsed_ms,
                false,
                true,
                self.readiness_no_progress_deadline.is_some(),
                primary_failure_reason,
                cleanup_failure_reason,
            )
            .await
    }

    async fn finish_run(
        &mut self,
        bridge: &mut BridgeClient,
        logger: &OverlayLogger,
        result: Result<(), RuntimeFailure>,
    ) -> Result<(), RuntimeFailure> {
        let primary_failure_reason = result.as_ref().err().map(RuntimeFailure::failure_reason);
        let cleanup_result = self.teardown();
        self.flush_retry_diagnostics(bridge, logger).await;
        let cleanup_failure_reason = cleanup_result
            .as_ref()
            .err()
            .map(RuntimeFailure::failure_reason);
        self.runtime.diagnostic_dropped = logger.dropped_records();
        self.runtime.reliable_delivery_failures = logger.reliable_delivery_failures();
        if primary_failure_reason.is_some() || cleanup_failure_reason.is_some() {
            let terminal_status = self
                .emit_terminal_status(bridge, primary_failure_reason, cleanup_failure_reason)
                .await;
            let _ = logger.emit_stdout_event(&json!({
                "type": if self.runtime.ready_sent() { "runtime_error" } else { "startup_error" },
                "overlay_instance_id": bridge.overlay_instance_id(),
                "runtime_generation": bridge.runtime_generation(),
                "failure_reason": primary_failure_reason.or(cleanup_failure_reason),
                "primary_failure_reason": primary_failure_reason,
                "cleanup_failure_reason": cleanup_failure_reason,
                "native_failure": result.as_ref().err().and_then(RuntimeFailure::native_failure),
                "cleanup_native_failure": cleanup_result.as_ref().err().and_then(RuntimeFailure::native_failure),
                "diagnostic_dropped": logger.dropped_records(),
                "reliable_delivery_failures": logger.reliable_delivery_failures(),
                "evidence_state": if terminal_status.is_ok() { "retained" } else { "incomplete" },
            })).await;
        }
        let outcome = match result {
            Err(primary) => Err(primary),
            Ok(()) => match cleanup_result {
                Err(cleanup) => Err(cleanup),
                Ok(()) => logger
                    .emit_stdout_event(&json!({
                        "type": "shutdown_complete",
                        "overlay_instance_id": bridge.overlay_instance_id(),
                        "runtime_generation": bridge.runtime_generation(),
                        "stop_origin": if self.runtime_stop_reason.is_some() { "openvr" } else { "parent" },
                        "stop_reason": self.runtime_stop_reason.map_or_else(
                            || json!("app_requested"), |reason| json!(reason)
                        ),
                        "cleanup_succeeded": true,
                    }))
                    .await
                    .map_err(|error| RuntimeFailure::Bridge(error.to_string())),
            },
        };
        if let Some(directory) = self.caption_motion_trace_dir.take() {
            let (records, dropped_records) =
                self.runtime.presentation_diagnostics.take_shutdown_trace();
            let primary_failure_reason = primary_failure_reason.or_else(|| {
                if cleanup_failure_reason.is_none() {
                    outcome.as_ref().err().map(RuntimeFailure::failure_reason)
                } else {
                    None
                }
            });
            let trace = caption_motion_trace::ShutdownTrace {
                schema_version: 1,
                records,
                dropped_records,
                logger_dropped_records: logger.dropped_records(),
                reliable_delivery_failures: logger.reliable_delivery_failures(),
                completed: outcome.is_ok(),
                primary_failure_reason,
                cleanup_failure_reason,
            };
            if let Err(error) = trace.write_to(&directory) {
                let _ = logger
                    .warn(format!(
                        "caption_motion_trace_write_failed kind={:?}",
                        error.kind()
                    ))
                    .await;
            }
        }
        outcome
    }

    fn note_readiness_timeout(&mut self) -> Result<(), RuntimeFailure> {
        let now = Instant::now();
        if let Some(scroll) = &mut self.runtime.scroll {
            scroll.cancel_motion();
        }
        self.readiness_timeouts_since_success =
            self.readiness_timeouts_since_success.saturating_add(1);
        let deadline = *self
            .readiness_no_progress_deadline
            .get_or_insert(now + self.readiness_no_progress_timeout);
        if now >= deadline {
            return Err(RuntimeFailure::ReadinessStalled);
        }
        self.runtime.request_native_presentation_retry();
        let due = now + self.retry_policy.cadence;
        self.readiness_retry_due = Some(due);
        self.retry_episodes.set_all_next_due(due);
        Ok(())
    }

    async fn complete_frame_cycle(
        &mut self,
        result: Result<FrameCycleOutcome, RuntimeFailure>,
        _logger: &OverlayLogger,
    ) -> Result<Option<FrameCycleOutcome>, RuntimeFailure> {
        if self.pose_wait_suspended && !self.runtime.spatial_pose_retry_pending() {
            self.pose_wait_suspended = false;
        }
        match result {
            Ok(FrameCycleOutcome::NoWork) if self.runtime.spatial_pose_retry_pending() => {
                if let Some(scroll) = &mut self.runtime.scroll {
                    scroll.cancel_motion();
                }
                self.pose_wait_suspended = true;
                self.complete_due_progress();
                self.readiness_retry_due = Some(Instant::now() + self.retry_policy.cadence);
                Ok(Some(FrameCycleOutcome::NoWork))
            }
            Ok(outcome) => Ok(Some(outcome)),
            Err(RuntimeFailure::ReadinessTimedOut) => {
                self.note_readiness_timeout()?;
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    fn due_fresh_channels(&self, now: Instant) -> Vec<FreshRetryChannel> {
        self.retry_episodes
            .schedules()
            .filter(|schedule| schedule.next_due <= now)
            .map(|schedule| schedule.channel)
            .collect()
    }

    fn active_fresh_schedules(&self, now: Instant) -> Vec<NativeFreshSchedule> {
        self.retry_episodes
            .schedules()
            .filter(|schedule| schedule.next_due <= now && now <= schedule.deadline)
            .cloned()
            .collect()
    }

    fn submission_eligible_fresh_schedules(
        &self,
        now: Instant,
        current_handoff_due: bool,
    ) -> Vec<NativeFreshSchedule> {
        let scene_revision = self.runtime.state().snapshot().revision;
        self.retry_episodes
            .schedules()
            .filter(|schedule| {
                now <= schedule.deadline
                    && (schedule.next_due <= now
                        || (schedule.completed == 0
                            && schedule.required_scene_generation <= scene_revision
                            && (self.runtime.redraw_requested() || current_handoff_due)))
            })
            .cloned()
            .collect()
    }

    fn remove_temporary_intent_causes(&mut self, schedules: &[NativeFreshSchedule]) {
        for schedule in schedules {
            self.runtime
                .pending_presentation_causes
                .remove(Self::intent_cause(
                    schedule,
                    PresentationCauseKind::ActiveRetryIntent,
                ));
        }
    }

    fn intent_cause(
        schedule: &NativeFreshSchedule,
        kind: PresentationCauseKind,
    ) -> PresentationCause {
        PresentationCause {
            kind,
            channel: Some(match schedule.channel {
                FreshRetryChannel::SelfChannel => PresentationCauseChannel::SelfChannel,
                FreshRetryChannel::Peer => PresentationCauseChannel::Peer,
            }),
            trigger_generation: Some(schedule.trigger_generation),
        }
    }

    fn submission_covers_schedule(
        correlation: PresentationCorrelation,
        active: &NativeFreshSchedule,
        captured: &NativeFreshSchedule,
        cause_kind: PresentationCauseKind,
        current_generation: Option<u64>,
        current_target_identity: Option<&str>,
    ) -> bool {
        (active.same_intent(captured) || active.accepts_transferred_due_from(captured))
            && correlation
                .logical_causes
                .contains(Self::intent_cause(captured, cause_kind))
            && current_target_identity == Some(active.target_identity.as_str())
            && current_generation == Some(active.trigger_generation)
            && correlation.scene_generation >= active.required_scene_generation
    }

    async fn run_due_fresh_attempt(
        &mut self,
        channels: Vec<FreshRetryChannel>,
        bridge: &mut BridgeClient,
        logger: &OverlayLogger,
    ) -> Result<FrameCycleOutcome, RuntimeFailure> {
        let now = Instant::now();
        let mut due = Vec::new();
        for channel in channels {
            let Some(schedule) = self.retry_episodes.schedule(channel).cloned() else {
                continue;
            };
            if schedule.expired_at(now) {
                self.retry_episodes.take_schedule(channel);
                let disposition = if self.runtime.handoff_experiment
                    == HandoffExperiment::CachedFrameRehandoff
                    && schedule.completed == 0
                {
                    "experiment_expired_unsatisfied"
                } else {
                    "expired"
                };
                self.record_fresh_retry(schedule, disposition);
            } else {
                self.retry_episodes.record(&schedule, "due", None, None);
                due.push(schedule);
            }
        }
        if due.is_empty() {
            return Ok(FrameCycleOutcome::NoWork);
        }
        self.readiness_retry_due = None;
        for schedule in &due {
            self.runtime
                .request_fresh_presentation_retry(schedule.channel, schedule.trigger_generation);
        }
        let attempt = {
            let renderer = self.renderer.as_ref().expect("active renderer");
            let openvr = self.openvr.as_mut().expect("active OpenVR session");
            self.runtime
                .submit_frame_if_needed_with_timing(renderer, openvr, bridge, logger, true)
                .await
        };
        let outcome = match attempt {
            Ok(outcome) => outcome,
            Err(RuntimeFailure::ReadinessTimedOut) => {
                self.note_readiness_timeout()?;
                return Ok(FrameCycleOutcome::NoWork);
            }
            Err(primary_failure) => {
                for schedule in due {
                    if let Some(active) = self.retry_episodes.fail_matching(&schedule) {
                        self.push_fresh_retry_audit(active, "failed");
                    }
                }
                return Err(primary_failure);
            }
        };
        match &outcome {
            FrameCycleOutcome::Submitted => {
                self.capture_successful_attempt();
                self.satisfy_schedules_from_last_submission(
                    logger,
                    &due,
                    PresentationCauseKind::NativeFreshRetry,
                )
                .await?;
            }
            FrameCycleOutcome::CachedFrameRehandoff => {
                let now = Instant::now();
                for schedule in due {
                    if let Some(fact) = self.retry_episodes.defer_cached_rehandoff(
                        &schedule,
                        now,
                        self.retry_policy.cadence,
                    ) {
                        self.record_fresh_retry(fact, "experiment_cached_frame_rehandoff");
                    }
                }
            }
            FrameCycleOutcome::Preempted(_) => {
                for schedule in due {
                    if let Some(fact) = self.retry_episodes.matching_schedule(&schedule) {
                        self.record_fresh_retry(fact, "preempted");
                    }
                }
            }
            FrameCycleOutcome::NoWork => {}
        }
        Ok(outcome)
    }

    async fn satisfy_schedules_from_last_submission(
        &mut self,
        _logger: &OverlayLogger,
        captured_schedules: &[NativeFreshSchedule],
        cause_kind: PresentationCauseKind,
    ) -> Result<(), RuntimeFailure> {
        let Some(correlation) = self.runtime.frame_progress().correlation else {
            return Ok(());
        };
        for captured in captured_schedules {
            let channel = captured.channel;
            let current_generation = self.channel_generation(channel);
            let current_target_identity = self.channel_target_identity(channel);
            let Some(active) = self.retry_episodes.schedule(channel) else {
                continue;
            };
            if active.expired_at(Instant::now()) {
                let expired = self
                    .retry_episodes
                    .take_schedule(channel)
                    .expect("active schedule");
                self.record_fresh_retry(expired, "expired");
                continue;
            }
            if !Self::submission_covers_schedule(
                correlation,
                active,
                captured,
                cause_kind,
                current_generation,
                current_target_identity.as_deref(),
            ) {
                continue;
            }
            let Some(completed) = self.retry_episodes.complete_matching(
                captured,
                Instant::now(),
                self.retry_policy.cadence,
            ) else {
                continue;
            };
            self.record_fresh_retry(completed, "completed");
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn fresh_retry_evidence_for_test(&self) -> Vec<serde_json::Value> {
        self.retry_episodes
            .diagnostics_since(0)
            .map(|fact| {
                json!({
                    "channel": fact.channel.name(),
                    "trigger_generation": fact.trigger_generation,
                    "episode_generation": fact.episode_generation,
                    "scene_generation": fact.scene_generation,
                    "outcome": fact.outcome,
                    "active": fact.active,
                    "render_generation": fact.correlation.map(|value| value.render_generation),
                    "submission_attempt": fact.correlation.map(|value| value.submission_attempt),
                    "fresh_rendered": fact.execution.map(|value| value.0),
                    "producer_ready": fact.execution.map(|value| value.1),
                    "submission_succeeded": fact.execution.map(|value| value.2),
                })
            })
            .collect()
    }

    #[doc(hidden)]
    pub fn fresh_retry_schedules_for_test(&self) -> Vec<serde_json::Value> {
        let now = Instant::now();
        self.retry_episodes
            .schedules()
            .map(|schedule| {
                json!({
                    "channel": schedule.channel.name(),
                    "trigger_generation": schedule.trigger_generation,
                    "scene_generation": schedule.required_scene_generation,
                    "episode_generation": schedule.episode_generation,
                    "phase": schedule.phase,
                    "completed": schedule.completed,
                    "maximum": schedule.max_completed,
                    "due": schedule.next_due <= now,
                    "expired": schedule.expired_at(now),
                })
            })
            .collect()
    }

    pub async fn run(
        &mut self,
        bridge: &mut BridgeClient,
        logger: &OverlayLogger,
    ) -> Result<(), RuntimeFailure> {
        if let Err(error) = self.pump_openvr_events(logger, bridge).await {
            return self.finish_run(bridge, logger, Err(error)).await;
        }
        if self.runtime.is_stopped() {
            return self.finish_run(bridge, logger, Ok(())).await;
        }
        if let Err(error) = self.emit_current_status(bridge, None, logger).await {
            return self.finish_run(bridge, logger, Err(error)).await;
        }
        self.next_status_due = Instant::now() + Duration::from_millis(250);
        if self.runtime.has_accepted_due_work() {
            self.arm_due_deadline();
        }
        if let Err(error) = self.reconcile_fresh_schedules(logger).await {
            return self.finish_run(bridge, logger, Err(error)).await;
        }
        self.sync_runtime_readiness_status_context();
        let initial_result = {
            let renderer = self.renderer.as_ref().expect("active renderer");
            let openvr = self.openvr.as_mut().expect("active OpenVR session");
            self.runtime
                .submit_initial_frame_message_aware(renderer, openvr, bridge, logger)
                .await
        };
        let initial_timed_out = matches!(&initial_result, Err(RuntimeFailure::ReadinessTimedOut));
        if let Err(error) = initial_result {
            if !initial_timed_out {
                return self.finish_run(bridge, logger, Err(error)).await;
            }
            if let Err(error) = self.note_readiness_timeout() {
                return self.finish_run(bridge, logger, Err(error)).await;
            }
        }
        if self.runtime.spatial_pose_retry_pending() {
            self.pose_wait_suspended = true;
            self.complete_due_progress();
            self.readiness_retry_due = Some(Instant::now() + self.retry_policy.cadence);
        }
        if self.runtime.is_stopped() {
            return self.finish_run(bridge, logger, Ok(())).await;
        }
        if !initial_timed_out && self.runtime.frame_progress().correlation.is_some() {
            self.capture_successful_attempt();
        }
        if let Err(error) = self.reconcile_fresh_schedules(logger).await {
            return self.finish_run(bridge, logger, Err(error)).await;
        }
        let result = self.run_owned_event_loop(bridge, logger).await;
        self.finish_run(bridge, logger, result).await
    }

    async fn pump_openvr_events(
        &mut self,
        logger: &OverlayLogger,
        bridge: &BridgeClient,
    ) -> Result<(), RuntimeFailure> {
        let events = {
            let openvr = self.openvr.as_mut().expect("active OpenVR session");
            openvr.poll_runtime_events(MAX_OPENVR_EVENTS_PER_TURN)
        };
        let mut saw_overlay_hidden = false;
        let mut stop_reason = None;
        let mut quit_requested = false;
        let mut fatal_event = None;
        for event in events {
            match event.classify() {
                OpenVrEventClass::Ignore => {}
                OpenVrEventClass::StopRequested(reason) => {
                    stop_reason.get_or_insert(reason);
                    quit_requested |= reason == RuntimeStopReason::RuntimeQuit;
                }
                OpenVrEventClass::Fatal => {
                    fatal_event.get_or_insert(event);
                }
                OpenVrEventClass::Reconfigure => match event {
                    OpenVrRuntimeEvent::OverlayShown => {
                        self.runtime.note_observed_runtime_visible(true);
                    }
                    OpenVrRuntimeEvent::OverlayHidden => {
                        saw_overlay_hidden = true;
                        self.runtime.note_observed_runtime_visible(false);
                    }
                    _ => {}
                },
            }
        }
        let stop_result = if let Some(reason) = stop_reason {
            self.runtime_stop_reason = Some(reason);
            self.retry_sender = None;
            self.retry_receiver.close();
            self.runtime.shutdown_presentation();
            let admission = logger
                .emit_stdout_event(&json!({
                    "type": "runtime_stop_requested",
                    "overlay_instance_id": bridge.overlay_instance_id(),
                    "runtime_generation": bridge.runtime_generation(),
                    "stop_origin": "openvr",
                    "stop_reason": reason,
                }))
                .await
                .map_err(|error| RuntimeFailure::Bridge(error.to_string()));
            let acknowledgement = if quit_requested {
                self.openvr
                    .as_mut()
                    .expect("active OpenVR session")
                    .acknowledge_quit_exiting()
                    .map_err(|error| RuntimeFailure::OpenVr(error.native_failure().at("acknowledge_quit")))
            } else {
                Ok(())
            };
            admission.and(acknowledgement)
        } else {
            Ok(())
        };
        if fatal_event.is_some() {
            return Err(RuntimeFailure::OpenVr(NativeFailure::new("event_process_quit", Some(crate::openvr::OPENVR_EVENT_PROCESS_QUIT as i32))));
        }
        if stop_reason.is_some() {
            return stop_result;
        }
        let observed = {
            let openvr = self.openvr.as_mut().expect("active OpenVR session");
            openvr.observed_overlay_visible()
        };
        if let Some(visible) = observed {
            self.runtime.note_observed_runtime_visible(visible);
        }
        let desired_visible = self
            .runtime
            .desires_overlay_visible(|| self.runtime.has_drawable_text());
        if observed.is_some_and(|visible| visible == desired_visible)
            && self.runtime.visibility_request_pending.is_none()
            && !self.runtime.spatial_pose_retry_pending()
            && !self.runtime.has_accepted_due_work()
        {
            self.complete_due_progress();
        }
        let needs_reassert = match observed {
            Some(visible) => visible != desired_visible,
            None => saw_overlay_hidden && desired_visible,
        };
        if needs_reassert && self.runtime.visibility_request_pending != Some(desired_visible) {
            self.arm_due_deadline();
            let visibility_result = {
                let openvr = self.openvr.as_mut().expect("active OpenVR session");
                openvr.set_overlay_visible(desired_visible)
            };
            self.runtime.record_visibility_request(
                "runtime_visibility_reconcile",
                desired_visible,
                visibility_result.is_ok(),
            );
            visibility_result.map_err(|error| RuntimeFailure::OpenVr(error.native_failure().at("reconcile_visibility")))?;
            self.runtime.visibility_request_pending = Some(desired_visible);
        }
        Ok(())
    }

    async fn run_owned_event_loop(
        &mut self,
        bridge: &mut BridgeClient,
        logger: &OverlayLogger,
    ) -> Result<(), RuntimeFailure> {
        let mut pending_message = None;
        loop {
            self.flush_retry_diagnostics(bridge, logger).await;
            self.pump_openvr_events(logger, bridge).await?;
            if self.runtime.is_stopped() {
                return Ok(());
            }
            if self
                .readiness_no_progress_deadline
                .is_some_and(|deadline| deadline <= Instant::now())
            {
                return Err(RuntimeFailure::ReadinessStalled);
            }
            self.sync_runtime_readiness_status_context();
            let hide_deadline = self.runtime.hide_deadline;
            let retry_wake = self.next_retry_wake();
            let message = if let Some(message) = pending_message.take() {
                Some(message)
            } else {
                tokio::select! {
                    _ = sleep_until(retry_wake.unwrap_or_else(Instant::now)), if retry_wake.is_some() => {
                        let now = Instant::now();
                        if self
                            .readiness_no_progress_deadline
                            .is_some_and(|deadline| deadline <= now)
                        {
                            return Err(RuntimeFailure::ReadinessStalled);
                        }
                        if now >= self.next_status_due {
                            self.emit_current_status(bridge, None, logger).await?;
                            self.next_status_due = now
                                + if self.readiness_no_progress_deadline.is_some() {
                                    Duration::from_millis(250)
                                } else {
                                    Duration::from_secs(1)
                                };
                        }
                        let channels = self.due_fresh_channels(now);
                        if !channels.is_empty() {
                            self.arm_due_deadline();
                            self.sync_runtime_readiness_status_context();
                            let outcome = self.run_due_fresh_attempt(channels, bridge, logger).await?;
                            pending_message = outcome.pending_message();
                        } else if self.readiness_retry_due.is_some_and(|due| due <= now)
                            || self.next_caption_slide_due().is_some_and(|due| due <= now)
                        {
                            self.readiness_retry_due = None;
                            self.runtime.redraw_requested = true;
                            if self.runtime.has_accepted_due_work() {
                                self.arm_due_deadline();
                            }
                            self.sync_runtime_readiness_status_context();
                            let result = {
                                let renderer = self.renderer.as_ref().expect("active renderer");
                                let openvr = self.openvr.as_mut().expect("active OpenVR session");
                                self.runtime
                                    .submit_frame_if_needed_with_timing(
                                        renderer, openvr, bridge, logger, true,
                                    )
                                    .await
                            };
                            if let Some(outcome) = self.complete_frame_cycle(result, logger).await? {
                                if matches!(&outcome, FrameCycleOutcome::Submitted) {
                                    self.capture_successful_attempt();
                                }
                                pending_message = outcome.pending_message();
                            }
                        } else if self.next_scroll_due().is_some_and(|t|t<=now) {
                            let scene = self.runtime.scroll.as_mut().expect("active scroll");
                            if let Some(row) = scene.sample(now,self.runtime.scroll_cadence) {
                                let geometry = scene.geometry.expect("published scroll viewport");
                                self.openvr.as_mut().expect("active overlay").request_scroll_bounds(geometry,row)
                                    .map_err(|e|RuntimeFailure::OpenVr(e.native_failure().at("scroll_bounds")))?;
                            }
                        }
                        None
                    }
                    retry = self.retry_receiver.recv() => {
                        if retry.is_none() {
                            return Ok(());
                        }
                        let captured_schedules = self.active_fresh_schedules(Instant::now());
                        for schedule in &captured_schedules {
                            self.runtime.pending_presentation_causes.insert(Self::intent_cause(
                                schedule,
                                PresentationCauseKind::ActiveRetryIntent,
                            ));
                        }
                        if self.runtime.has_accepted_due_work() {
                            self.arm_due_deadline();
                        }
                        self.sync_runtime_readiness_status_context();
                        self.runtime.request_native_presentation_retry();
                        let renderer = self.renderer.as_ref().expect("active renderer");
                        let openvr = self.openvr.as_mut().expect("active OpenVR session");
                        let result = self
                            .runtime
                            .submit_frame_if_needed_with_timing(
                                renderer, openvr, bridge, logger, true,
                            )
                            .await;
                        match self.complete_frame_cycle(result, logger).await? {
                            Some(outcome) => {
                                if matches!(&outcome, FrameCycleOutcome::Submitted) {
                                    self.capture_successful_attempt();
                                    self.satisfy_schedules_from_last_submission(
                                        logger,
                                        &captured_schedules,
                                        PresentationCauseKind::ActiveRetryIntent,
                                    ).await?;
                                } else {
                                    for schedule in captured_schedules {
                                        self.runtime.pending_presentation_causes.remove(Self::intent_cause(
                                            &schedule,
                                            PresentationCauseKind::ActiveRetryIntent,
                                        ));
                                    }
                                }
                                pending_message = outcome.pending_message();
                            }
                            None => {
                                self.remove_temporary_intent_causes(&captured_schedules);
                                pending_message = None;
                            }
                        }
                        None
                    }
                    _ = sleep_until(hide_deadline.unwrap_or_else(Instant::now)), if hide_deadline.is_some() => {
                        let openvr = self.openvr.as_mut().expect("active OpenVR session");
                        self.runtime.handle_hide_deadline(openvr).await?;
                        None
                    }
                    message = bridge.next_message() => Some(message),
                    _ = sleep_until(Instant::now() + OPENVR_EVENT_POLL_INTERVAL) => None,
                }
            };
            if let Some(message) = message {
                if let Ok(BridgeIncoming::HealthChallenge(challenge)) = &message {
                    self.emit_current_status(bridge, Some(challenge.challenge_id), logger)
                        .await?;
                    continue;
                }
                let current_handoff_due = matches!(
                    &message,
                    Ok(BridgeIncoming::Snapshot(snapshot))
                        if snapshot.revision > self.runtime.state().snapshot().revision
                );
                let message = match message {
                    Ok(BridgeIncoming::Snapshot(snapshot)) => {
                        self.runtime.apply_snapshot(snapshot);
                        if current_handoff_due && self.runtime.has_accepted_due_work() {
                            self.arm_due_deadline();
                        }
                        self.reconcile_fresh_schedules(logger).await?;
                        None
                    }
                    other => Some(other),
                };
                self.sync_runtime_readiness_status_context();
                let previous_submission = self.runtime.frame_progress().correlation;
                let captured_schedules =
                    self.submission_eligible_fresh_schedules(Instant::now(), current_handoff_due);
                for schedule in &captured_schedules {
                    self.runtime
                        .pending_presentation_causes
                        .insert(Self::intent_cause(
                            schedule,
                            PresentationCauseKind::ActiveRetryIntent,
                        ));
                }
                let renderer = self.renderer.as_ref().expect("active renderer");
                let openvr = self.openvr.as_mut().expect("active OpenVR session");
                let handled = if let Some(message) = message {
                    self.runtime
                        .handle_bridge_message(message, renderer, openvr, bridge, logger)
                        .await
                } else {
                    self.runtime
                        .submit_frame_if_needed_with_timing(renderer, openvr, bridge, logger, true)
                        .await
                        .map(|outcome| (true, outcome.pending_message()))
                };
                let (continue_running, preempted_message) = match handled {
                    Ok(handled) => handled,
                    Err(RuntimeFailure::ReadinessTimedOut) => {
                        self.note_readiness_timeout()?;
                        self.remove_temporary_intent_causes(&captured_schedules);
                        continue;
                    }
                    Err(error) => {
                        self.remove_temporary_intent_causes(&captured_schedules);
                        return Err(error);
                    }
                };
                if !continue_running {
                    self.remove_temporary_intent_causes(&captured_schedules);
                    return Ok(());
                }
                pending_message = preempted_message;
                if self.runtime.has_accepted_due_work() {
                    self.arm_due_deadline();
                }
                self.reconcile_fresh_schedules(logger).await?;
                let current_submission = self.runtime.frame_progress().correlation;
                if current_submission != previous_submission && current_submission.is_some() {
                    self.capture_successful_attempt();
                    self.satisfy_schedules_from_last_submission(
                        logger,
                        &captured_schedules,
                        PresentationCauseKind::ActiveRetryIntent,
                    )
                    .await?;
                } else {
                    self.remove_temporary_intent_causes(&captured_schedules);
                }
            }
        }
    }

    fn teardown(&mut self) -> Result<(), RuntimeFailure> {
        self.retry_sender = None;
        self.retry_receiver.close();
        for schedule in self.retry_episodes.clear() {
            self.push_fresh_retry_audit(schedule, "teardown");
        }
        self.runtime.shutdown_presentation();
        let cleanup_result = if let Some(openvr) = self.openvr.as_mut() {
            let hide_result = if self.runtime_stop_reason.is_none() {
                openvr.set_overlay_visible(false)
            } else {
                Ok(())
            };
            let release_result = openvr.release_resources();
            match (hide_result, release_result) {
                (Ok(()), Ok(())) => Ok(()),
                (Err(hide), Ok(())) => Err(RuntimeFailure::OpenVr(hide.native_failure().at("cleanup_hide"))),
                (Ok(()), Err(release)) => Err(RuntimeFailure::OpenVr(release.native_failure().at("cleanup_release"))),
                (Err(hide), Err(release)) => Err(RuntimeFailure::OpenVr(
                    hide.native_failure().at("cleanup_hide")
                        .with_secondary(release.native_failure().at("cleanup_release"))
                )),
            }
        } else {
            Ok(())
        };
        self.openvr = None;
        self.renderer = None;
        cleanup_result
    }
}

fn logical_caption_identity(state: &OverlayState) -> LogicalCaptionIdentity {
    LogicalCaptionIdentity(
        state
            .scene()
            .slots()
            .iter()
            .flatten()
            .map(|slot| LogicalCaptionBlockIdentity {
                slot_index: slot.slot_index,
                channel: slot.channel.clone(),
                block_variant: slot.block_variant,
                primary_text: slot.primary_text.clone(),
                secondary_text: slot.secondary_text.clone(),
                secondary_enabled: slot.secondary_enabled,
                primary_language: slot.primary_language.clone(),
                secondary_language: slot.secondary_language.clone(),
                speaker_style: slot.speaker_style.clone(),
            })
            .collect(),
        state.speaker_divider(),
    )
}

fn visible_self_block_count(layout: &CaptionLayoutResult) -> usize {
    layout
        .visible_blocks
        .iter()
        .filter(|block| block.channel == Some(CaptionChannel::SelfChannel))
        .count()
}

pub fn startup_error_from_bridge_error(error: BridgeError) -> StartupError {
    match error {
        BridgeError::Auth(message) => StartupError::BridgeAuth(message),
        BridgeError::Connect(message) | BridgeError::Protocol(message) => {
            StartupError::Other(format!("bridge startup failed: {message}"))
        }
        BridgeError::Disconnected => {
            StartupError::Other("bridge disconnected during startup".into())
        }
    }
}

fn startup_error_from_preflight(error: OpenVrStartupPreflightError) -> StartupError {
    match error {
        OpenVrStartupPreflightError::SteamVrNotInstalled => StartupError::SteamVrNotInstalled,
        OpenVrStartupPreflightError::SteamVrNotRunning => StartupError::SteamVrNotRunning,
        OpenVrStartupPreflightError::HmdNotFound => StartupError::HmdNotFound,
        OpenVrStartupPreflightError::Init(message) => StartupError::OpenVrInit(message),
    }
}

pub async fn run_with_manifest(manifest: OverlayManifest) -> i32 {
    let profile = manifest.caption_quiet_tail_profile();
    run_with_manifest_and_profile(manifest, profile, HandoffExperiment::Off).await
}

async fn run_with_manifest_and_profile(
    manifest: OverlayManifest,
    quiet_tail_profile: QuietTailProfile,
    handoff_experiment: HandoffExperiment,
) -> i32 {
    let logger = match OverlayLogger::open(&manifest.log_dir).await {
        Ok(logger) => logger,
        Err(error) => {
            eprintln!("[overlay][ERROR] failed to initialize logging: {error}");
            return 1;
        }
    };

    let exit_code = 'runtime: {
        if let Err(error) = validate_manifest(&manifest) {
            emit_startup_failure(&logger, &error).await;
            break 'runtime error.exit_code();
        }

        if manifest.app_version != env!("CARGO_PKG_VERSION") {
            let _ = logger
                .warn(&format!(
                    "app_version mismatch accepted: manifest={} runtime={}",
                    manifest.app_version,
                    env!("CARGO_PKG_VERSION")
                ))
                .await;
        }

        let initialized = initialize_and_connect_runtime(&manifest, async {
            perform_startup_preflight().map_err(startup_error_from_preflight)?;
            initialize_runtime_resources(&manifest, &logger).await
        })
        .await;
        let ((renderer, openvr, scroll_period), mut bridge, snapshot) = match initialized {
            Ok(initialized) => initialized,
            Err(error) => {
                emit_startup_failure(&logger, &error).await;
                break 'runtime error.exit_code();
            }
        };

        let mut owner = NativePresentationOwner::new_with_profile_and_experiment(
            snapshot,
            renderer,
            openvr,
            quiet_tail_profile,
            handoff_experiment,
        );
        if let Some(period) = scroll_period {
            owner.runtime.use_basic_scroll(period);
        }
        if caption_slide::enabled_from_env() {
            owner.runtime.caption_slide = Some(CaptionSlide::default());
        }
        owner.configure_caption_motion_trace(
            Path::new(&manifest.log_dir),
            std::env::var_os("PURIPULY_CAPTION_MOTION_TRACE").as_deref(),
        );
        let runtime_result = owner.run(&mut bridge, &logger).await;
        let reached_ready = owner.runtime().ready_sent();
        let _ = bridge.close().await;

        if let Err(error) = runtime_result.as_ref() {
            if !reached_ready {
                let startup_error = startup_error_from_runtime_failure(error.clone());
                emit_startup_failure(&logger, &startup_error).await;
                break 'runtime startup_error.exit_code();
            }
        }

        break 'runtime match runtime_result {
            Ok(()) => 0,
            Err(RuntimeFailure::RuntimeDisconnected) => 1,
            Err(error) => {
                let _ = logger
                    .error(format!(
                        "runtime_failure reason={} revision={}",
                        error.failure_reason(),
                        owner.runtime().state().snapshot().revision,
                    ))
                    .await;
                let _ = logger
                    .emit_stdout_event(&json!({
                        "type": "runtime_error",
                        "failure_reason": error.failure_reason(),
                        "native_failure": error.native_failure(),
                    }))
                    .await;
                1
            }
        };
    };
    if logger.shutdown().is_err() && exit_code == 0 {
        1
    } else {
        exit_code
    }
}

pub async fn run_cli(args: &[String]) -> i32 {
    if args.get(1).is_some_and(|argument| argument == "--role") {
        return crate::photo::run_cli(args).await;
    }
    if args.len() == 2 && args[1] == "--version" {
        println!("{}", env!("CARGO_PKG_VERSION"));
        return 0;
    }

    if args.len() == 2 && args[1] == "--check-startup-contract" {
        println!(
            "{}",
            json!({
                "contract_version": EXPECTED_CONTRACT_VERSION,
                "app_version": env!("CARGO_PKG_VERSION"),
                "execution_contract": {"version": 1, "revision": "r2"},
                "native_presentation_retry": {"version": 2, "ownership": "exclusive"},
                "speaker_identity_presentation": {"version": 2, "policy": "immutable_first_readable_style"},
            })
        );
        return 0;
    }

    if args.len() != 3 || args[1] != "--config" {
        eprintln!(
            "usage: PuriPulyHeartOverlay --config <manifest.json> | --check-startup-contract | --version"
        );
        return 2;
    }

    let manifest = match load_manifest(Path::new(&args[2])) {
        Ok(manifest) => manifest,
        Err(error) => {
            eprintln!(
                "[overlay][ERROR] startup_failure reason={}",
                error.failure_reason()
            );
            emit_startup_failure_to_stderr(&error).await;
            return error.exit_code();
        }
    };
    if manifest.vr_compatibility_mode {
        return run_with_manifest(manifest).await;
    }

    let handoff_experiment = match resolve_handoff_experiment_from_env() {
        Ok(experiment) => experiment,
        Err(error) => {
            eprintln!(
                "[overlay][ERROR] startup_failure reason={}",
                error.failure_reason()
            );
            emit_startup_failure_to_stderr(&error).await;
            return error.exit_code();
        }
    };
    let quiet_tail_profile = match resolve_quiet_tail_profile_from_env(handoff_experiment) {
        Ok(profile) => profile,
        Err(error) => {
            eprintln!(
                "[overlay][ERROR] startup_failure reason={}",
                error.failure_reason()
            );
            emit_startup_failure_to_stderr(&error).await;
            return error.exit_code();
        }
    };
    run_with_manifest_and_profile(manifest, quiet_tail_profile, handoff_experiment).await
}

fn startup_error_from_runtime_failure(error: RuntimeFailure) -> StartupError {
    match error {
        RuntimeFailure::Render(message) => StartupError::RuntimeRender(message),
        RuntimeFailure::OpenVr(message) => StartupError::RuntimeOpenVr(message),
        RuntimeFailure::ReadinessTimedOut => StartupError::ReadinessTimedOut,
        RuntimeFailure::ReadinessCancelled => StartupError::ReadinessCancelled,
        RuntimeFailure::ReadinessFailed => StartupError::ReadinessFailed,
        RuntimeFailure::ReadinessNative(failure) => StartupError::ReadinessNative(failure),
        RuntimeFailure::ReadinessStalled => StartupError::ReadinessStalled,
        RuntimeFailure::Bridge(message) => StartupError::RuntimeBridge(message),
        RuntimeFailure::RuntimeDisconnected => StartupError::RuntimeDisconnected,
        RuntimeFailure::Stopped => StartupError::RuntimeStopped,
    }
}

fn startup_error_from_openvr(error: crate::openvr::OpenVrError) -> StartupError {
    StartupError::OpenVrInit(error.native_failure())
}

fn startup_error_from_renderer(error: crate::renderer::CaptionRenderError) -> StartupError {
    StartupError::RendererInit(error.native_failure())
}

async fn initialize_and_connect_runtime<R>(
    manifest: &OverlayManifest,
    initialize: impl Future<Output = Result<R, StartupError>>,
) -> Result<(R, BridgeClient, OverlayPresentationSnapshot), StartupError> {
    let resources = initialize.await?;
    let (bridge, snapshot) = BridgeClient::connect(manifest)
        .await
        .map_err(startup_error_from_bridge_error)?;
    Ok((resources, bridge, snapshot))
}

async fn initialize_runtime_resources(
    manifest: &OverlayManifest,
    logger: &OverlayLogger,
) -> Result<(CaptionRenderer, OpenVrOverlay, Option<Duration>), StartupError> {
    let openvr =
        OpenVrOverlay::new(&manifest.overlay_instance_id).map_err(startup_error_from_openvr)?;
    let scroll = std::env::var_os("PURIPULY_CAPTION_MOTION").is_some_and(|v| v == "scroll");
    let period = if scroll {
        let hz = openvr.display_refresh_rate_hz().filter(|v|(20.0..=360.0).contains(v))
            .ok_or_else(|| StartupError::Other("scroll needs a valid headset refresh rate".into()))?;
        Some(Duration::from_secs_f64(1. / f64::from(hz)))
    } else { None };
    let renderer = create_runtime_renderer(&openvr,scroll).map_err(startup_error_from_renderer)?;
    if let Some(warning) = renderer.font_initialization_warning() {
        logger
            .warn(warning)
            .await
            .map_err(|error| StartupError::Other(error.to_string()))?;
    }
    Ok((renderer, openvr, period))
}

fn create_runtime_renderer(
    openvr: &OpenVrOverlay,
    scroll: bool,
) -> Result<CaptionRenderer, crate::renderer::CaptionRenderError> {
    #[cfg(windows)]
    {
        if scroll { return CaptionRenderer::new_for_scroll_view(Some(&openvr.output_adapter())); }
        CaptionRenderer::new_for_openvr(&openvr.output_adapter())
    }

    #[cfg(not(windows))]
    {
        let _ = (openvr,scroll);
        CaptionRenderer::new_for_test()
    }
}

impl PresentationRuntime {
    fn use_basic_scroll(&mut self, period: Duration) {
        self.state.use_basic_scroll();
        self.last_logical_caption_identity = logical_caption_identity(&self.state);
        self.scroll = Some(ScrollScene::default());
        self.scroll_cadence = period;
    }

    pub fn caption_blocks(&self) -> Vec<CaptionBlock> {
        self.state
            .scene()
            .slots()
            .iter()
            .flatten()
            .map(|slot| {
                let mut block = caption_block_for_strip(slot);
                if self.scroll.is_some() { block.occupant_generation = slot.appearance_seq; }
                block
            })
            .collect()
    }
}

fn caption_block_for_strip(strip: &OverlaySlot) -> CaptionBlock {
    let channel = if strip.channel == "peer" {
        CaptionChannel::PeerChannel
    } else {
        CaptionChannel::SelfChannel
    };
    let variant = match strip.block_variant {
        crate::state::OverlayPresentationBlockVariant::ActiveSelf => {
            CaptionBlockVariant::ActiveSelf
        }
        crate::state::OverlayPresentationBlockVariant::ActivePeer => {
            CaptionBlockVariant::ActivePeer
        }
        crate::state::OverlayPresentationBlockVariant::Finalized => CaptionBlockVariant::Finalized,
    };

    CaptionBlock::new(strip.id.clone(), strip.primary_text.clone())
        .with_occupant(strip.occupant_key.clone(), strip.slot_entry_order)
        .with_channel(channel)
        .with_speaker_style(SpeakerStyle::from_token(strip.speaker_style.as_deref()))
        .with_variant(variant)
        .with_secondary_text(strip.secondary_text.clone(), strip.secondary_enabled)
        .with_language_metadata(
            strip.primary_language.clone(),
            strip.secondary_language.clone(),
        )
        .with_visual_state(1.0, 0.0, 1.0)
        .with_slot(strip.slot_index, strip.anchor_top_px)
}

#[cfg(test)]
mod tests {
    use crate::NativeFailure;
    use super::{
        initialize_and_connect_runtime, startup_error_from_runtime_failure, FrameCycleOutcome,
        FreshRetryChannel, NativeFreshSchedule, NativePresentationOwner, OverlayRuntime,
        RetainedFrame, RuntimeFailure, SnapshotApplyOutcome, StartupError,
        NATIVE_FRESH_AUDIT_CAPACITY, NATIVE_FRESH_RETRY_MAX_COMPLETED,
    };
    use crate::bridge::{BridgeClient, BridgeIncoming};
    use crate::logging::OverlayLogger;
    use crate::manifest::{
        HandoffExperiment, OverlayManifest, QuietTailProfile, EXPECTED_CONTRACT_VERSION,
    };

    #[test]
    fn runtime_and_startup_failure_reasons_preserve_first_distinct_cause() {
        assert_eq!(
            RuntimeFailure::Bridge("send".into()).failure_reason(),
            "bridge_failed"
        );
        assert_eq!(
            RuntimeFailure::Render(NativeFailure::new("draw", Some(-1))).failure_reason(),
            "render_failed"
        );
        assert_eq!(
            RuntimeFailure::OpenVr(NativeFailure::new("submit_frame", Some(10))).failure_reason(),
            "openvr_failed"
        );
        assert_eq!(
            startup_error_from_runtime_failure(RuntimeFailure::ReadinessTimedOut).failure_reason(),
            "gpu_readiness_late"
        );
        assert_eq!(
            startup_error_from_runtime_failure(RuntimeFailure::Bridge("auth".into()))
                .failure_reason(),
            "bridge_failed"
        );
    }
    use crate::openvr::{
        FakeOpenVr, OpenVrError, OpenVrRuntimeEvent, OverlayFrameSubmitter, SpatialReanchorOutcome,
    };
    use crate::presentation::{
        AdapterIdentity, PresentationBackend, PresentationCause, PresentationCauseChannel,
        PresentationCauseKind, PresentationCauses, PresentationCorrelation,
    };
    use crate::renderer::{
        CaptionBlock, CaptionBlockVariant, CaptionChannel, CaptionPresentation, CaptionRenderer,
        FontLanguageBucket, FontSource, RenderDiagnostics, RenderedFrame, StyleBucketSourceCount,
    };
    use crate::state::{
        OverlayPresentationBlock, OverlayPresentationBlockVariant, OverlayPresentationCalibration,
        OverlayPresentationSnapshot,
    };
    use futures_util::{SinkExt, StreamExt};
    use serde_json::json;
    use std::future::Future;
    use std::io;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    };
    use tokio::net::TcpListener;
    use tokio_tungstenite::{accept_async, tungstenite::Message};

    #[test]
    fn cached_rehandoff_requires_full_current_raster_and_control_identity() {
        let renderer = CaptionRenderer::new_for_test().unwrap();
        let blocks = vec![CaptionBlock::new("self:stable", "stable")
            .with_channel(CaptionChannel::SelfChannel)
            .with_variant(CaptionBlockVariant::Finalized)];
        let presentation = CaptionPresentation::default();
        let frame = Arc::new(renderer.render_blocks(blocks.clone()).unwrap());
        let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
            revision: 7,
            blocks: vec![block("self:stable", "self", "stable", "", true)],
            ..Default::default()
        });
        runtime.first_texture_submitted = true;
        runtime.configure_handoff_experiment(HandoffExperiment::CachedFrameRehandoff);
        let mut retry = PresentationCauses::default();
        retry.insert(PresentationCause {
            kind: PresentationCauseKind::NativeFreshRetry,
            channel: Some(PresentationCauseChannel::SelfChannel),
            trigger_generation: Some(1),
        });
        runtime.retained_frame = Some(RetainedFrame {
            frame,
            scene_generation: 7,
            render_generation: 3,
            blocks: blocks.clone(),
            presentation: presentation.clone(),
            backend: PresentationBackend::Test,
            openvr_adapter_identity: AdapterIdentity::Test,
            renderer_adapter_identity: AdapterIdentity::Test,
            content_identity: 42,
        });

        assert!(runtime.retained_frame_matches(
            &blocks,
            &presentation,
            PresentationBackend::Test,
            AdapterIdentity::Test,
            AdapterIdentity::Test,
            retry,
        ));
        let mut changed_blocks = blocks.clone();
        changed_blocks[0].primary_text = "changed".into();
        assert!(!runtime.retained_frame_matches(
            &changed_blocks,
            &presentation,
            PresentationBackend::Test,
            AdapterIdentity::Test,
            AdapterIdentity::Test,
            retry,
        ));
        let changed_presentation = CaptionPresentation {
            text_scale: 1.25,
            ..presentation.clone()
        };
        assert!(!runtime.retained_frame_matches(
            &blocks,
            &changed_presentation,
            PresentationBackend::Test,
            AdapterIdentity::Test,
            AdapterIdentity::Test,
            retry,
        ));
        let mut control = retry;
        control.insert(PresentationCause {
            kind: PresentationCauseKind::RuntimeControl,
            channel: None,
            trigger_generation: None,
        });
        assert!(!runtime.retained_frame_matches(
            &blocks,
            &presentation,
            PresentationBackend::Test,
            AdapterIdentity::Test,
            AdapterIdentity::Test,
            control,
        ));
    }
    #[test]
    fn native_fresh_audit_capacity_covers_simultaneous_production_journey() {
        let maximum_journey = 2 * (NATIVE_FRESH_RETRY_MAX_COMPLETED as usize + 2);
        assert!(NATIVE_FRESH_AUDIT_CAPACITY >= maximum_journey);
    }

    #[test]
    fn native_fresh_audit_drops_oldest_with_bounded_count() {
        let mut owner = NativePresentationOwner::new(
            OverlayPresentationSnapshot::default(),
            CaptionRenderer::new_for_test().unwrap(),
            FakeOpenVr::default(),
        );
        let now = tokio::time::Instant::now();
        for generation in 0..=NATIVE_FRESH_AUDIT_CAPACITY as u64 {
            owner.push_fresh_retry_audit(
                NativeFreshSchedule {
                    channel: FreshRetryChannel::SelfChannel,
                    trigger_generation: generation,
                    required_scene_generation: generation,
                    target_identity: "[\"target\"]".into(),
                    completed: 0,
                    max_completed: 20,
                    phase: crate::state::NativeQuietTailPhase::Final,
                    episode_generation: generation,
                    deadline: now,
                    next_due: now,
                },
                "scheduled",
            );
        }

        let audit = owner.fresh_retry_audit_for_test();
        assert_eq!(audit.len(), NATIVE_FRESH_AUDIT_CAPACITY);
        assert_eq!(owner.fresh_retry_audit_dropped_for_test(), 1);
        assert_eq!(audit.first().unwrap().1, 1);
    }

    fn schedule(
        channel: FreshRetryChannel,
        trigger_generation: u64,
        required_scene_generation: u64,
        now: Instant,
    ) -> NativeFreshSchedule {
        NativeFreshSchedule {
            channel,
            trigger_generation,
            required_scene_generation,
            target_identity: "[\"target\"]".into(),
            completed: 0,
            max_completed: 20,
            phase: crate::state::NativeQuietTailPhase::Final,
            episode_generation: trigger_generation,
            deadline: now + Duration::from_secs(2),
            next_due: now + Duration::from_millis(100),
        }
    }

    #[test]
    fn quiet_tail_deadline_is_inclusive_at_exact_due_boundary() {
        let now = Instant::now();
        let mut value = schedule(FreshRetryChannel::SelfChannel, 1, 1, now);
        value.next_due = now + Duration::from_millis(100);
        value.deadline = value.next_due;
        assert!(!value.expired_at(value.deadline));
        assert!(value.expired_at(value.deadline + Duration::from_nanos(1)));
    }

    #[test]
    fn normal_and_coalesced_capture_only_due_schedules_at_100ms() {
        let mut owner = NativePresentationOwner::new(
            OverlayPresentationSnapshot::default(),
            CaptionRenderer::new_for_test().unwrap(),
            FakeOpenVr::default(),
        );
        let now = Instant::now();
        let self_schedule = schedule(FreshRetryChannel::SelfChannel, 1, 1, now);
        let peer_schedule = schedule(FreshRetryChannel::Peer, 2, 1, now);
        owner
            .retry_episodes
            .replace_schedule(FreshRetryChannel::SelfChannel, self_schedule);
        owner
            .retry_episodes
            .replace_schedule(FreshRetryChannel::Peer, peer_schedule);
        assert!(owner
            .active_fresh_schedules(now + Duration::from_millis(99))
            .is_empty());
        let due = owner.active_fresh_schedules(now + Duration::from_millis(100));
        assert_eq!(due.len(), 2);
        assert!(due
            .iter()
            .any(|value| value.channel == FreshRetryChannel::SelfChannel));
        assert!(due
            .iter()
            .any(|value| value.channel == FreshRetryChannel::Peer));
    }

    #[test]
    fn newer_fresh_scene_captures_unserved_surviving_intent_without_future_or_extra_credit() {
        let mut owner = NativePresentationOwner::new(
            OverlayPresentationSnapshot {
                revision: 2,
                blocks: vec![block("peer:survivor", "peer", "synthetic", "", true)],
                ..Default::default()
            },
            CaptionRenderer::new_for_test().unwrap(),
            FakeOpenVr::default(),
        );
        let now = Instant::now();
        let mut pending = schedule(FreshRetryChannel::Peer, 2, 1, now);
        pending.target_identity = "peer:survivor".into();
        owner
            .retry_episodes
            .replace_schedule(FreshRetryChannel::Peer, pending.clone());
        assert_eq!(
            owner.submission_eligible_fresh_schedules(now, true).len(),
            1
        );
        pending.required_scene_generation = 3;
        owner
            .retry_episodes
            .replace_schedule(FreshRetryChannel::Peer, pending.clone());
        assert!(owner
            .submission_eligible_fresh_schedules(now, true)
            .is_empty());
        pending.required_scene_generation = 1;
        pending.completed = 1;
        owner
            .retry_episodes
            .replace_schedule(FreshRetryChannel::Peer, pending);
        assert!(owner
            .submission_eligible_fresh_schedules(now, true)
            .is_empty());
    }

    #[tokio::test]
    async fn stream_generation_replacement_preserves_due_and_budget_while_final_resets() {
        fn snapshot(
            revision: u64,
            generation: u64,
            phase: &str,
            episode: u64,
        ) -> OverlayPresentationSnapshot {
            serde_json::from_value(serde_json::json!({
                "revision": revision,
                "native_fresh_render_generations": {"peer": generation},
                "native_fresh_render_targets": {"peer": "peer:stable"},
                "native_quiet_tail_episodes": {"peer": {"phase": phase, "generation": episode}},
                "blocks": [{
                    "id": "peer:stable", "occupant_key": "peer:stable", "appearance_seq": 1,
                    "channel": "peer", "block_variant": if phase == "final" { "finalized" } else { "active_peer" },
                    "primary_text": "visible", "secondary_text": "", "secondary_enabled": false
                }]
            })).unwrap()
        }

        let logger = OverlayLogger::open(std::env::temp_dir()).await.unwrap();
        let mut owner = NativePresentationOwner::new_with_profile(
            snapshot(1, 1, "stream", 7),
            CaptionRenderer::new_for_test().unwrap(),
            FakeOpenVr::default(),
            QuietTailProfile::P05,
        );
        owner.reconcile_fresh_schedules(&logger).await.unwrap();
        let first_schedule = owner
            .retry_episodes
            .schedule(FreshRetryChannel::Peer)
            .unwrap()
            .clone();
        owner
            .retry_episodes
            .schedule_mut(FreshRetryChannel::Peer)
            .unwrap()
            .completed = 2;
        owner
            .retry_episodes
            .accounting_mut(FreshRetryChannel::Peer)
            .unwrap()
            .completed = 2;
        owner.runtime.apply_snapshot(snapshot(2, 2, "stream", 7));
        owner.reconcile_fresh_schedules(&logger).await.unwrap();
        let replaced_generation = owner
            .retry_episodes
            .schedule(FreshRetryChannel::Peer)
            .unwrap();
        assert_eq!(replaced_generation.trigger_generation, 2);
        assert_eq!(replaced_generation.required_scene_generation, 2);
        assert_eq!(replaced_generation.target_identity, "peer:stable");
        assert_eq!(replaced_generation.completed, 2);
        assert_eq!(replaced_generation.max_completed, 4);
        assert_eq!(replaced_generation.next_due, first_schedule.next_due);
        assert_eq!(replaced_generation.deadline, first_schedule.deadline);

        owner
            .retry_episodes
            .accounting_mut(FreshRetryChannel::Peer)
            .unwrap()
            .completed = 4;
        owner.retry_episodes.take_schedule(FreshRetryChannel::Peer);
        owner.runtime.apply_snapshot(snapshot(3, 3, "stream", 7));
        owner.reconcile_fresh_schedules(&logger).await.unwrap();
        assert!(owner
            .retry_episodes
            .schedule(FreshRetryChannel::Peer)
            .is_none());
        assert_eq!(
            owner
                .retry_episodes
                .accounting(FreshRetryChannel::Peer)
                .unwrap()
                .completed,
            4
        );

        let accounting = owner
            .retry_episodes
            .accounting_mut(FreshRetryChannel::Peer)
            .unwrap();
        accounting.completed = 0;
        accounting.deadline = Instant::now() - Duration::from_millis(1);
        owner.runtime.apply_snapshot(snapshot(4, 4, "stream", 7));
        owner.reconcile_fresh_schedules(&logger).await.unwrap();
        assert!(owner
            .retry_episodes
            .schedule(FreshRetryChannel::Peer)
            .is_none());

        owner.runtime.apply_snapshot(OverlayPresentationSnapshot {
            revision: 5,
            ..OverlayPresentationSnapshot::default()
        });
        owner.reconcile_fresh_schedules(&logger).await.unwrap();
        owner.runtime.apply_snapshot(OverlayPresentationSnapshot {
            revision: 6,
            ..OverlayPresentationSnapshot::default()
        });
        owner.reconcile_fresh_schedules(&logger).await.unwrap();
        owner.runtime.apply_snapshot(snapshot(7, 5, "stream", 7));
        owner.reconcile_fresh_schedules(&logger).await.unwrap();
        assert!(owner
            .retry_episodes
            .schedule(FreshRetryChannel::Peer)
            .is_none());

        owner.runtime.apply_snapshot(snapshot(8, 6, "stream", 8));
        owner.reconcile_fresh_schedules(&logger).await.unwrap();
        assert!(owner
            .retry_episodes
            .schedule(FreshRetryChannel::Peer)
            .is_some());

        owner.runtime.apply_snapshot(snapshot(9, 7, "final", 9));
        owner.reconcile_fresh_schedules(&logger).await.unwrap();
        let final_schedule = owner
            .retry_episodes
            .schedule(FreshRetryChannel::Peer)
            .unwrap();
        assert_eq!(final_schedule.completed, 0);
        assert_eq!(final_schedule.max_completed, 5);
    }

    #[tokio::test(start_paused = true)]
    async fn python_active_self_projection_drives_native_stream_and_final_accounting() {
        use crate::{NATIVE_FRESH_RETRY_CADENCE, NATIVE_FRESH_RETRY_DEADLINE};
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let output = std::process::Command::new("uv")
            .args([
                "run",
                "--locked",
                "python",
                "-m",
                "tests.helpers.overlay_active_freshness",
            ])
            .current_dir(root)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let snapshots: Vec<OverlayPresentationSnapshot> =
            serde_json::from_slice(&output.stdout).unwrap();
        let logger = OverlayLogger::open(std::env::temp_dir()).await.unwrap();
        let channel = FreshRetryChannel::SelfChannel;
        let mut owner = NativePresentationOwner::new_with_profile(
            snapshots[0].clone(),
            CaptionRenderer::new_for_test().unwrap(),
            FakeOpenVr::default(),
            QuietTailProfile::P05,
        );
        owner.reconcile_fresh_schedules(&logger).await.unwrap();
        let first = owner.retry_episodes.schedule(channel).unwrap().clone();
        assert_eq!(first.max_completed, 4);
        assert_eq!(
            first.deadline - (first.next_due - NATIVE_FRESH_RETRY_CADENCE),
            NATIVE_FRESH_RETRY_DEADLINE
        );
        owner.arm_due_deadline();
        let no_progress_deadline = owner.readiness_no_progress_deadline;
        tokio::time::advance(Duration::from_millis(800)).await;
        owner.runtime.apply_snapshot(snapshots[1].clone());
        owner.reconcile_fresh_schedules(&logger).await.unwrap();
        let updated = owner.retry_episodes.schedule(channel).unwrap().clone();
        assert_eq!(updated.completed, 0);
        assert!(updated.deadline > first.deadline);
        assert_eq!(updated.episode_generation, 3);
        assert_eq!(updated.trigger_generation, 3);
        assert_eq!(owner.readiness_no_progress_deadline, no_progress_deadline);
        assert!(owner
            .active_fresh_schedules(updated.next_due)
            .iter()
            .any(|value| value.same_intent(&updated)));
        for (index, snapshot) in snapshots[2..6].iter().enumerate() {
            owner.runtime.apply_snapshot(snapshot.clone());
            owner.reconcile_fresh_schedules(&logger).await.unwrap();
            let fresh = owner.retry_episodes.schedule(channel).unwrap().clone();
            assert_eq!(fresh.completed, 0);
            assert_eq!(fresh.max_completed, if index < 2 { 4 } else { 5 });
            assert_eq!(fresh.trigger_generation, 5 + index as u64 * 2);
            assert_eq!(fresh.episode_generation, fresh.trigger_generation);
            for count in 1..=fresh.max_completed {
                let due = owner.retry_episodes.schedule(channel).unwrap().clone();
                let result = owner
                    .retry_episodes
                    .complete_matching(&due, due.next_due, NATIVE_FRESH_RETRY_CADENCE)
                    .unwrap();
                assert_eq!(result.completed, count);
            }
            assert!(owner.retry_episodes.schedule(channel).is_none());
        }
        owner.runtime.apply_snapshot(snapshots[6].clone());
        owner.reconcile_fresh_schedules(&logger).await.unwrap();
        assert!(owner.retry_episodes.schedule(channel).is_none());
        assert!(owner.runtime.state().blocks().is_empty());
    }

    #[tokio::test]
    async fn diagnostic_profiles_schedule_zero_or_exactly_one_delayed_due_completion() {
        fn snapshot(revision: u64, generation: u64) -> OverlayPresentationSnapshot {
            serde_json::from_value(serde_json::json!({
                "revision": revision,
                "native_fresh_render_generations": {"self": generation},
                "native_fresh_render_targets": {"self": "self:stable"},
                "native_quiet_tail_episodes": {"self": {"phase": "final", "generation": 1}},
                "blocks": [{
                    "id": "self:stable", "occupant_key": "self:stable", "appearance_seq": 1,
                    "channel": "self", "block_variant": "finalized", "primary_text": "visible",
                    "secondary_text": "", "secondary_enabled": false
                }]
            }))
            .unwrap()
        }

        let logger = OverlayLogger::open(std::env::temp_dir()).await.unwrap();
        let mut none = NativePresentationOwner::new_with_profile(
            snapshot(1, 1),
            CaptionRenderer::new_for_test().unwrap(),
            FakeOpenVr::default(),
            crate::manifest::QuietTailProfile::NoRetry,
        );
        none.reconcile_fresh_schedules(&logger).await.unwrap();
        assert!(none
            .retry_episodes
            .schedule(FreshRetryChannel::SelfChannel)
            .is_none());

        let mut one = NativePresentationOwner::new_with_profile(
            snapshot(1, 1),
            CaptionRenderer::new_for_test().unwrap(),
            FakeOpenVr::default(),
            crate::manifest::QuietTailProfile::OneRetry,
        );
        one.reconcile_fresh_schedules(&logger).await.unwrap();
        let scheduled = one
            .retry_episodes
            .schedule(FreshRetryChannel::SelfChannel)
            .unwrap()
            .clone();
        assert_eq!(scheduled.max_completed, 1);
        assert!(!scheduled.expired_at(scheduled.next_due + Duration::from_millis(50)));
        assert_eq!(
            one.active_fresh_schedules(scheduled.next_due + Duration::from_millis(50))
                .len(),
            1
        );
        one.retry_episodes
            .accounting_mut(FreshRetryChannel::SelfChannel)
            .unwrap()
            .completed = 1;
        one.retry_episodes
            .take_schedule(FreshRetryChannel::SelfChannel);
        one.runtime.apply_snapshot(snapshot(2, 2));
        one.reconcile_fresh_schedules(&logger).await.unwrap();
        assert!(one
            .retry_episodes
            .schedule(FreshRetryChannel::SelfChannel)
            .is_none());
        assert_eq!(
            one.retry_episodes
                .accounting(FreshRetryChannel::SelfChannel)
                .unwrap()
                .completed,
            1
        );
    }

    fn correlation_for(
        schedule: &NativeFreshSchedule,
        scene_generation: u64,
        kind: PresentationCauseKind,
    ) -> PresentationCorrelation {
        let mut logical_causes = PresentationCauses::default();
        logical_causes.insert(PresentationCause {
            kind,
            channel: Some(match schedule.channel {
                FreshRetryChannel::SelfChannel => PresentationCauseChannel::SelfChannel,
                FreshRetryChannel::Peer => PresentationCauseChannel::Peer,
            }),
            trigger_generation: Some(schedule.trigger_generation),
        });
        PresentationCorrelation {
            logical_revision: 1,
            render_generation: 1,
            submission_attempt: 1,
            scene_generation,
            logical_causes,
        }
    }

    #[test]
    fn normal_submission_requires_exact_captured_intent_and_causal_scene() {
        let now = Instant::now();
        let mut captured = schedule(FreshRetryChannel::SelfChannel, 7, 11, now);
        captured.completed = 2;
        let correlation = correlation_for(&captured, 11, PresentationCauseKind::ActiveRetryIntent);
        assert!(
            NativePresentationOwner::<FakeOpenVr>::submission_covers_schedule(
                correlation,
                &captured,
                &captured,
                PresentationCauseKind::ActiveRetryIntent,
                Some(7),
                Some("[\"target\"]"),
            )
        );

        let replacement = schedule(FreshRetryChannel::SelfChannel, 8, 12, now);
        assert!(
            !NativePresentationOwner::<FakeOpenVr>::submission_covers_schedule(
                correlation,
                &replacement,
                &captured,
                PresentationCauseKind::ActiveRetryIntent,
                Some(8),
                Some("[\"target\"]"),
            )
        );

        let mut transferred = captured.clone();
        transferred.trigger_generation = 8;
        transferred.required_scene_generation = 12;
        assert!(
            !NativePresentationOwner::<FakeOpenVr>::submission_covers_schedule(
                correlation,
                &transferred,
                &captured,
                PresentationCauseKind::ActiveRetryIntent,
                Some(8),
                Some("[\"target\"]"),
            )
        );
        assert!(
            NativePresentationOwner::<FakeOpenVr>::submission_covers_schedule(
                correlation_for(&captured, 12, PresentationCauseKind::ActiveRetryIntent),
                &transferred,
                &captured,
                PresentationCauseKind::ActiveRetryIntent,
                Some(8),
                Some("[\"target\"]"),
            )
        );
        let mut new_episode = transferred.clone();
        new_episode.episode_generation += 1;
        new_episode.completed = 0;
        assert!(
            !NativePresentationOwner::<FakeOpenVr>::submission_covers_schedule(
                correlation_for(&captured, 12, PresentationCauseKind::ActiveRetryIntent),
                &new_episode,
                &captured,
                PresentationCauseKind::ActiveRetryIntent,
                Some(8),
                Some("[\"target\"]"),
            )
        );
        transferred.target_identity = "[\"different-target\"]".into();
        assert!(
            !NativePresentationOwner::<FakeOpenVr>::submission_covers_schedule(
                correlation_for(&captured, 12, PresentationCauseKind::ActiveRetryIntent),
                &transferred,
                &captured,
                PresentationCauseKind::ActiveRetryIntent,
                Some(8),
                Some("[\"different-target\"]"),
            )
        );
        assert!(
            !NativePresentationOwner::<FakeOpenVr>::submission_covers_schedule(
                correlation_for(&captured, 10, PresentationCauseKind::ActiveRetryIntent),
                &captured,
                &captured,
                PresentationCauseKind::ActiveRetryIntent,
                Some(7),
                Some("[\"target\"]"),
            )
        );
        assert!(
            !NativePresentationOwner::<FakeOpenVr>::submission_covers_schedule(
                correlation,
                &captured,
                &captured,
                PresentationCauseKind::ActiveRetryIntent,
                Some(7),
                None,
            )
        );
        assert!(
            !NativePresentationOwner::<FakeOpenVr>::submission_covers_schedule(
                correlation,
                &captured,
                &captured,
                PresentationCauseKind::ActiveRetryIntent,
                Some(7),
                Some("[\"different-target\"]"),
            )
        );
        let due_self = schedule(FreshRetryChannel::SelfChannel, 3, 20, now);
        let staggered_peer = schedule(FreshRetryChannel::Peer, 4, 20, now);
        let retry_correlation =
            correlation_for(&due_self, 20, PresentationCauseKind::NativeFreshRetry);
        assert!(
            NativePresentationOwner::<FakeOpenVr>::submission_covers_schedule(
                retry_correlation,
                &due_self,
                &due_self,
                PresentationCauseKind::NativeFreshRetry,
                Some(3),
                Some("[\"target\"]"),
            )
        );
        assert!(
            !NativePresentationOwner::<FakeOpenVr>::submission_covers_schedule(
                retry_correlation,
                &staggered_peer,
                &staggered_peer,
                PresentationCauseKind::NativeFreshRetry,
                Some(4),
                Some("[\"target\"]"),
            )
        );
    }

    use std::io::Write;
    use std::time::Duration;
    use tokio::time::Instant;

    #[derive(Clone, Copy)]
    enum ControlledSinkMode {
        Success,
        Error,
    }

    #[derive(Clone)]
    struct ControlledSink {
        mode: ControlledSinkMode,
        bytes: Arc<Mutex<Vec<u8>>>,
    }

    impl ControlledSink {
        fn new(mode: ControlledSinkMode) -> Self {
            Self {
                mode,
                bytes: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn contents(&self) -> Vec<u8> {
            self.bytes.lock().unwrap().clone()
        }

        async fn wait_for_text(&self, needle: &str) {
            tokio::time::timeout(Duration::from_millis(100), async {
                while !String::from_utf8_lossy(&self.contents()).contains(needle) {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
        }
    }

    impl Write for ControlledSink {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            match self.mode {
                ControlledSinkMode::Success => {
                    self.bytes.lock().unwrap().extend_from_slice(bytes);
                    Ok(bytes.len())
                }
                ControlledSinkMode::Error => Err(io::Error::other("sink failed")),
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            match self.mode {
                ControlledSinkMode::Success => Ok(()),
                ControlledSinkMode::Error => Err(io::Error::other("sink failed")),
            }
        }
    }

    fn controlled_logger(stdout: ControlledSink) -> OverlayLogger {
        OverlayLogger::from_streams(
            Box::new(stdout),
            Box::new(ControlledSink::new(ControlledSinkMode::Success)),
        )
    }

    fn block(
        id: &str,
        channel: &str,
        primary_text: &str,
        secondary_text: &str,
        secondary_enabled: bool,
    ) -> OverlayPresentationBlock {
        OverlayPresentationBlock {
            id: id.to_string(),
            occupant_key: id.to_string(),
            appearance_seq: 1,
            channel: channel.to_string(),
            block_variant: OverlayPresentationBlockVariant::Finalized,
            primary_text: primary_text.to_string(),
            secondary_text: secondary_text.to_string(),
            secondary_enabled,
            primary_language: None,
            secondary_language: None,
            update_id: None,
            origin_wall_clock_ms: None,
            session_scope: None,
            ..Default::default()
        }
    }

    fn slot_block(
        id: &str,
        occupant_key: &str,
        appearance_seq: u64,
        channel: &str,
        primary_text: &str,
    ) -> OverlayPresentationBlock {
        OverlayPresentationBlock {
            id: id.to_string(),
            occupant_key: occupant_key.to_string(),
            appearance_seq,
            channel: channel.to_string(),
            block_variant: OverlayPresentationBlockVariant::Finalized,
            primary_text: primary_text.to_string(),
            secondary_text: String::new(),
            secondary_enabled: true,
            primary_language: None,
            secondary_language: None,
            update_id: None,
            origin_wall_clock_ms: None,
            session_scope: None,
            ..Default::default()
        }
    }
    #[derive(Default)]
    struct EventFloodState {
        operations: Mutex<Vec<&'static str>>,
        poll_calls: AtomicUsize,
        max_events_in_one_poll: AtomicUsize,
    }

    struct EventFloodSubmitter {
        state: Arc<EventFloodState>,
    }

    impl OverlayFrameSubmitter for EventFloodSubmitter {
        fn submit_frame(&mut self, frame: &RenderedFrame) -> Result<(), OpenVrError> {
            self.state.operations.lock().unwrap().push(
                if frame.layout().visible_blocks.is_empty() {
                    "submit:empty"
                } else {
                    "submit:text"
                },
            );
            Ok(())
        }

        fn set_overlay_visible(&mut self, visible: bool) -> Result<(), OpenVrError> {
            self.state
                .operations
                .lock()
                .unwrap()
                .push(if visible { "show" } else { "hide" });
            Ok(())
        }

        fn poll_runtime_events(&mut self, max_events: usize) -> Vec<OpenVrRuntimeEvent> {
            self.state.poll_calls.fetch_add(1, Ordering::SeqCst);
            self.state
                .max_events_in_one_poll
                .fetch_max(max_events, Ordering::SeqCst);
            vec![OpenVrRuntimeEvent::Ignored(1); max_events]
        }
    }

    struct SpatialSubmitProbe {
        outcome: SpatialReanchorOutcome,
        operations: Vec<&'static str>,
    }

    impl OverlayFrameSubmitter for SpatialSubmitProbe {
        fn reanchor_spatial_locked(&mut self) -> Result<SpatialReanchorOutcome, OpenVrError> {
            self.operations.push("reanchor");
            Ok(self.outcome)
        }

        fn submit_frame(&mut self, _frame: &RenderedFrame) -> Result<(), OpenVrError> {
            self.operations.push("submit");
            Ok(())
        }

        fn set_overlay_visible(&mut self, visible: bool) -> Result<(), OpenVrError> {
            self.operations.push(if visible { "show" } else { "hide" });
            Ok(())
        }
    }

    struct HideFailureProbe;

    impl OverlayFrameSubmitter for HideFailureProbe {
        fn submit_frame(&mut self, _frame: &RenderedFrame) -> Result<(), OpenVrError> {
            Ok(())
        }

        fn set_overlay_visible(&mut self, visible: bool) -> Result<(), OpenVrError> {
            if visible {
                Ok(())
            } else {
                Err(OpenVrError::Submit("cleanup hide failed".into()))
            }
        }
    }

    fn controlled_manifest(address: std::net::SocketAddr) -> OverlayManifest {
        OverlayManifest {
            contract_version: EXPECTED_CONTRACT_VERSION,
            app_version: env!("CARGO_PKG_VERSION").to_string(),
            overlay_instance_id: "spatial-runtime-unit".to_string(),
            bridge_url: format!("ws://{address}"),
            session_token: "unit-token".to_string(),
            parent_pid: 1,
            startup_deadline_ms: 3000,
            log_dir: std::env::temp_dir().display().to_string(),
            log_level: "INFO".to_string(),
            locale: "en".to_string(),
            vr_compatibility_mode: false,
        }
    }

    async fn wait_for_owner_ready(
        ws: &mut tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>,
    ) {
        ws.send(Message::Text(
            json!({
                "type": "health_challenge",
                "challenge_id": 1,
                "overlay_instance_id": "spatial-runtime-unit",
                "runtime_generation": 1
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
        let mut ready = false;
        let mut healthy = false;
        while !ready || !healthy {
            let message = ws.next().await.unwrap().unwrap();
            let payload: serde_json::Value =
                serde_json::from_str(message.to_text().unwrap()).unwrap();
            ready |= payload["type"] == "overlay_ready";
            healthy |= payload["type"] == "owner_status" && payload["health_challenge_id"] == 1;
        }
    }

    async fn controlled_test_bridge(
        followup: Option<(Arc<tokio::sync::Notify>, OverlayPresentationSnapshot)>,
    ) -> (BridgeClient, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _auth = ws.next().await.unwrap().unwrap();
            ws.send(Message::Text(
                json!({
                    "type": "snapshot",
                    "payload": OverlayPresentationSnapshot::default()
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            if let Some((readiness_started, snapshot)) = followup {
                readiness_started.notified().await;
                ws.send(Message::Text(
                    json!({"type": "snapshot", "payload": snapshot})
                        .to_string()
                        .into(),
                ))
                .await
                .unwrap();
            }
            while ws.next().await.is_some() {}
        });
        let manifest = controlled_manifest(address);
        let (bridge, _) = BridgeClient::connect(&manifest).await.unwrap();
        (bridge, server)
    }

    type MotionSocket = tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>;

    #[derive(Default)]
    struct MotionSubmitter {
        requested: Vec<(crate::basic_scroll::Geometry, f64)>,
        fake: FakeOpenVr,
        caches: Vec<[u32; 6]>,
        exceptional_submissions: usize,
        reject_next_exception: bool,
        rejected_at_crop: Option<f64>,
    }

    impl OverlayFrameSubmitter for MotionSubmitter {
        fn submit_frame(&mut self, frame: &RenderedFrame) -> Result<(), OpenVrError> {
            if frame.canonical_exception() && std::mem::take(&mut self.reject_next_exception) {
                self.rejected_at_crop = self.requested.last().map(|(_,row)|*row);
                return Err(OpenVrError::Init("controlled publication failure".into()));
            }
            self.exceptional_submissions += usize::from(frame.canonical_exception());
            let d = frame.diagnostics();
            self.caches.push([
                d.layout_cache_hits,
                d.layout_cache_misses,
                d.line_cache_hits,
                d.line_cache_misses,
                d.block_cache_hits,
                d.block_cache_misses,
            ]);
            self.fake.submit_frame(frame)
        }

        fn request_scroll_bounds(&mut self,g:crate::basic_scroll::Geometry,row:f64)->Result<(),OpenVrError>{
            self.requested.push((g,row));
            Ok(())
        }

        fn set_overlay_visible(&mut self, visible: bool) -> Result<(), OpenVrError> {
            self.fake.set_overlay_visible(visible)
        }

        fn observed_overlay_visible(&self) -> Option<bool> {
            self.fake.observed_overlay_visible()
        }
    }

    async fn send_motion_socket(ws: &mut MotionSocket, message: serde_json::Value) {
        ws.send(Message::Text(message.to_string().into()))
            .await
            .unwrap();
    }

    struct MotionHarness {
        owner: NativePresentationOwner<MotionSubmitter>,
        bridge: BridgeClient,
        ws: MotionSocket,
        logger: OverlayLogger,
        last_sequence: u64,
    }

    impl MotionHarness {
        async fn new(renderer: CaptionRenderer, profile: QuietTailProfile, enabled: bool) -> Self {
            Self::with_initial(
                renderer,
                profile,
                enabled,
                block("self:hydration", "self", "quiet", "", true),
            )
            .await
        }

        async fn with_initial(
            renderer: CaptionRenderer,
            profile: QuietTailProfile,
            enabled: bool,
            initial: OverlayPresentationBlock,
        ) -> Self {
            Self::configured(renderer,profile,enabled,initial,false).await
        }

        async fn configured(renderer:CaptionRenderer,profile:QuietTailProfile,enabled:bool,initial:OverlayPresentationBlock,scroll:bool)->Self {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let manifest = controlled_manifest(listener.local_addr().unwrap());
            let server = async {
                let (stream, _) = listener.accept().await.unwrap();
                let mut ws = accept_async(stream).await.unwrap();
                ws.next().await.unwrap().unwrap();
                send_motion_socket(
                    &mut ws,
                    json!({"type": "snapshot", "payload": {
                        "revision": 1,
                        "blocks": [initial],
                    }}),
                )
                .await;
                ws
            };
            let (connected, ws) = tokio::join!(BridgeClient::connect(&manifest), server);
            let (mut bridge, snapshot) = connected.unwrap();
            let logger = controlled_logger(ControlledSink::new(ControlledSinkMode::Success));
            let mut owner = NativePresentationOwner::new_with_profile(
                snapshot,
                renderer,
                MotionSubmitter {
                    caches: Vec::with_capacity(64),
                    ..Default::default()
                },
                profile,
            );
            owner.runtime.caption_slide = enabled.then(super::CaptionSlide::default);
            if scroll {owner.runtime.use_basic_scroll(Duration::from_millis(11));}
            owner
                .runtime
                .submit_initial_frame_message_aware(
                    owner.renderer.as_ref().unwrap(),
                    owner.openvr.as_mut().unwrap(),
                    &mut bridge,
                    &logger,
                )
                .await
                .unwrap();
            assert!(owner.runtime.ready_sent());
            Self {
                owner,
                bridge,
                ws,
                logger,
                last_sequence: 0,
            }
        }

        fn collect(&mut self, label: &str, inputs: usize, elapsed: Duration) -> serde_json::Value {
            use crate::presentation::{PresentationOutcome, PresentationStage};
            let records = self.owner.runtime.presentation_diagnostics().records();
            let mut new = records
                .iter()
                .filter(|record| record.sequence > self.last_sequence);
            if let Some(first) = new.next() {
                assert_eq!(
                    first.sequence,
                    self.last_sequence + 1,
                    "diagnostic ring lost records in {label}"
                );
            }
            let records = records
                .iter()
                .filter(|record| record.sequence > self.last_sequence);
            let mut frames = Vec::new();
            let mut submits = 0;
            let mut render_returns = 0;
            let mut readiness_observations = 0;
            let mut motion_submits = 0;
            for record in records {
                match record.stage {
                    PresentationStage::RenderReturned => render_returns += 1,
                    PresentationStage::ReadinessObserved => readiness_observations += 1,
                    PresentationStage::SubmissionReturned => {
                        assert_eq!(record.outcome, PresentationOutcome::Success);
                        submits += 1;
                        motion_submits += usize::from(
                            record
                                .logical_causes
                                .iter()
                                .any(|cause| cause.kind == PresentationCauseKind::CaptionMotion),
                        );
                    }
                    _ => continue,
                }
                frames.push(record);
            }
            if let Some(last) = self
                .owner
                .runtime
                .presentation_diagnostics()
                .records()
                .back()
            {
                self.last_sequence = last.sequence;
            }
            let report = json!({
                "window": label,
                "measurement_complete": true,
                "snapshot_inputs": inputs,
                "elapsed_us": elapsed.as_micros() as u64,
                "render_returns": render_returns,
                "readiness_observations": readiness_observations,
                "submissions": submits,
                "motion_submissions": motion_submits,
                "cache_counts": self.owner.openvr.as_ref().unwrap().caches,
                "stages": frames,
            });
            self.owner.openvr.as_mut().unwrap().caches.clear();
            report
        }

        async fn window(
            &mut self,
            label: &str,
            inputs: &[(u64, serde_json::Value)],
            dwell_ms: u64,
        ) -> serde_json::Value {
            self.capture_window(label, inputs, |started| {
                tokio::time::sleep_until(started + Duration::from_millis(dwell_ms))
            })
            .await
            .unwrap_or_else(|reason| panic!("incomplete measurement window {label}: {reason}"))
        }

        async fn capture_window<F: Future<Output = ()>>(
            &mut self,
            label: &str,
            inputs: &[(u64, serde_json::Value)],
            stop: impl FnOnce(Instant) -> F,
        ) -> Result<serde_json::Value, &'static str> {
            let started = Instant::now();
            let drive = async {
                for (offset_ms, payload) in inputs {
                    tokio::time::sleep_until(started + Duration::from_millis(*offset_ms)).await;
                    send_motion_socket(
                        &mut self.ws,
                        json!({"type": "snapshot", "payload": payload}),
                    )
                    .await;
                }
                stop(started).await;
            };
            tokio::select! {
                _ = self.owner.run_owned_event_loop(&mut self.bridge, &self.logger) => {
                    return Err("owner left measurement window");
                }
                _ = drive => {}
            }
            let elapsed = started.elapsed();
            self.require_complete_window(
                inputs
                    .last()
                    .and_then(|(_, snapshot)| snapshot["revision"].as_u64()),
            )?;
            Ok(self.collect(label, inputs.len(), elapsed))
        }

        fn require_complete_window(&self, final_revision: Option<u64>) -> Result<(), &'static str> {
            use crate::presentation::{PresentationOutcome as Outcome, PresentationStage as Stage};
            let runtime = &self.owner.runtime;
            let records = runtime.presentation_diagnostics().records();
            let mut sequence = self.last_sequence;
            let mut pending = None;
            for record in records
                .iter()
                .filter(|record| record.sequence > self.last_sequence)
            {
                if record.sequence != sequence + 1 {
                    return Err("diagnostic ring lost window records");
                }
                sequence = record.sequence;
                let handoff = (
                    record.scene_generation,
                    record.render_generation,
                    record.submission_attempt,
                );
                match record.stage {
                    Stage::RenderReturned
                        if pending.is_none() && record.outcome == Outcome::Success =>
                    {
                        pending = Some((handoff, Stage::RenderReturned));
                    }
                    Stage::ReadinessObserved
                        if pending == Some((handoff, Stage::RenderReturned)) =>
                    {
                        match record.outcome {
                            Outcome::Ready => pending = Some((handoff, Stage::ReadinessObserved)),
                            Outcome::Cancelled | Outcome::TimedOut => pending = None,
                            _ => return Err("producer readiness failed"),
                        }
                    }
                    Stage::SubmissionAttempted
                        if pending == Some((handoff, Stage::ReadinessObserved)) =>
                    {
                        pending = Some((handoff, Stage::SubmissionAttempted));
                    }
                    Stage::SubmissionReturned
                        if pending == Some((handoff, Stage::SubmissionAttempted))
                            && record.outcome == Outcome::Success =>
                    {
                        pending = None;
                    }
                    Stage::RenderReturned
                    | Stage::ReadinessObserved
                    | Stage::SubmissionAttempted
                    | Stage::SubmissionReturned => {
                        return Err("uncorrelated render, readiness or submission");
                    }
                    _ => {}
                }
            }
            if pending.is_some()
                || self
                    .owner
                    .renderer
                    .as_ref()
                    .unwrap()
                    .has_incomplete_producer()
            {
                return Err("frame cycle incomplete");
            }
            if final_revision.is_some_and(|revision| runtime.state.snapshot().revision != revision)
            {
                return Err("final input was not applied");
            }
            if runtime.redraw_requested
                || runtime
                    .caption_slide
                    .as_ref()
                    .and_then(super::CaptionSlide::next_due)
                    .is_some()
                || self.owner.next_scroll_due().is_some()
                || self.owner.readiness_retry_due.is_some()
                || self.owner.readiness_no_progress_deadline.is_some()
                || self.owner.retry_episodes.schedules().next().is_some()
            {
                return Err("render-causing deadline still active");
            }
            Ok(())
        }

        async fn shutdown(self) {
            self.finish(true).await.unwrap();
        }

        async fn finish(mut self, orderly: bool) -> Result<(), RuntimeFailure> {
            let interrupted_revision = self.owner.runtime.state.snapshot().revision + 1;
            let pending_readiness = (!orderly).then(|| {
                let renderer = self.owner.renderer.as_ref().unwrap();
                let call = self
                    .owner
                    .runtime
                    .presentation_diagnostics
                    .render_count_for_test() as usize
                    + 1;
                let started = Arc::new(tokio::sync::Notify::new());
                renderer.set_test_readiness_pending_yields_on_call(call, usize::MAX);
                renderer.set_test_readiness_started_notify_on_call(call, started.clone());
                started
            });
            let driver =
                async {
                    if let Some(started) = pending_readiness {
                        send_motion_socket(&mut self.ws, json!({"type": "snapshot", "payload": {
                        "revision": interrupted_revision,
                        "blocks": [block("self:cancel", "self", "will be cancelled", "", true)],
                    }})).await;
                    started.notified().await;
                    self.ws.close(None).await.unwrap();
                } else {
                    send_motion_socket(&mut self.ws, json!({"type": "shutdown"})).await;
                }
            };
            let result = tokio::time::timeout(
                Duration::from_secs(2),
                async {
                    tokio::join!(
                        self.owner.run_owned_event_loop(&mut self.bridge, &self.logger),
                        driver,
                    ).0
                },
            )
            .await
            .unwrap();
            let result = self
                .owner
                .finish_run(&mut self.bridge, &self.logger, result)
                .await;
            assert!(self.owner.resources_released());
            assert!(self.owner.runtime.caption_slide.is_none());
            assert!(self.owner.runtime.scroll.is_none());
            let _ = self.bridge.close().await;
            self.logger.shutdown().unwrap();
            result
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn basic_scroll_owner_delayed_revision_publishes_the_elapsed_pose() {
        let a = slot_block("self:a", "a", 1, "self", "resident");
        let mut b = slot_block("peer:b", "b", 2, "peer", "incoming");
        let renderer = CaptionRenderer::new_for_scroll_view(None).unwrap();
        let mut h = MotionHarness::configured(renderer, QuietTailProfile::default(), false, a.clone(), true).await;
        let renderer = h.owner.renderer.as_ref().unwrap();
        let submitter = h.owner.openvr.as_mut().unwrap();
        let runtime = &mut h.owner.runtime;
        runtime.apply_snapshot(OverlayPresentationSnapshot {
            revision: 2, blocks: vec![a.clone(), b.clone()], ..Default::default()
        });
        runtime.submit_frame_if_needed(renderer, submitter, &mut h.bridge, &h.logger).await.unwrap();
        let (g, opening_row) = *submitter.requested.last().unwrap();
        let moving = runtime.scroll.as_ref().unwrap();
        let deadline = moving.started.unwrap() + Duration::from_millis(crate::basic_scroll::DURATION_MS);
        let rest = f64::from(moving.origin);
        assert_ne!(rest, opening_row);
        b.primary_text = "revised during motion".into();
        runtime.apply_snapshot(OverlayPresentationSnapshot {
            revision: 3, blocks: vec![a, b], ..Default::default()
        });
        let enqueued = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        renderer.set_windows_readiness_enqueue_barrier_for_test(enqueued.clone(), release.clone());
        let cycle = runtime.submit_frame_if_needed(renderer, submitter, &mut h.bridge, &h.logger);
        let delay = async {
            enqueued.notified().await;
            tokio::time::sleep_until(deadline + Duration::from_millis(20)).await;
            release.notify_one();
        };
        tokio::time::timeout(Duration::from_secs(3), async { tokio::join!(cycle, delay).0 }).await.unwrap().unwrap();
        assert_eq!(submitter.requested.last(), Some(&(g, rest)));
        assert_eq!(runtime.caption_blocks()[1].primary_text, "revised during motion");
        assert_eq!(runtime.scroll.as_ref().unwrap().next_due, None);
        assert_eq!(submitter.caches.len(), 3);
        h.shutdown().await;
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn basic_scroll_owner_records_only_the_old_alignment_if_exception_publication_fails() {
        let a=slot_block("self:a","a",1,"self","resident");
        let mut b=slot_block("peer:b","b",2,"peer","incoming");
        let mut h=MotionHarness::configured(CaptionRenderer::new_for_scroll_view(None).unwrap(),QuietTailProfile::P05,false,a.clone(),true).await;
        let renderer=h.owner.renderer.as_ref().unwrap();
        let sink=h.owner.openvr.as_mut().unwrap();
        let runtime=&mut h.owner.runtime;
        runtime.apply_snapshot(OverlayPresentationSnapshot{revision:2,blocks:vec![a.clone(),b.clone()],..Default::default()});
        runtime.submit_frame_if_needed(renderer,sink,&mut h.bridge,&h.logger).await.unwrap();
        let active=runtime.scroll.as_mut().unwrap();
        let started=active.started.unwrap();
        let g=active.geometry.unwrap();
        let row=active.sample(started+Duration::from_millis(100),Duration::from_millis(11)).unwrap();
        sink.request_scroll_bounds(g,row).unwrap();
        let prior_shift=active.shift;
        let nearest=row.round().rem_euclid(g.period() as f64);
        assert_ne!(nearest,row);
        let prior_buffer=active.buffer;
        let count=sink.requested.len();
        b.primary_text=format!("A{}", "\u{301}".repeat(128));
        b.primary_language=Some("en".into());
        runtime.apply_snapshot(OverlayPresentationSnapshot{revision:3,blocks:vec![a,b],..Default::default()});
        sink.reject_next_exception=true;
        assert!(runtime.submit_frame_if_needed(renderer,sink,&mut h.bridge,&h.logger).await.is_err());
        let active=runtime.scroll.as_ref().unwrap();
        assert_eq!(sink.rejected_at_crop,Some(nearest));
        assert_eq!(active.requested_row,nearest);
        assert_eq!(active.buffer,prior_buffer);
        assert_eq!(active.started,Some(started));
        assert!((active.shift-prior_shift).abs()<=0.5);
        assert_eq!(sink.requested.len(),count+1);
        assert_eq!(sink.exceptional_submissions,0);
        runtime.submit_frame_if_needed(renderer,sink,&mut h.bridge,&h.logger).await.unwrap();
        assert_eq!(sink.exceptional_submissions,1);
        let published=runtime.scroll.as_ref().unwrap();
        assert_eq!((published.shift,published.started,published.next_due),(0.,None,None));
        assert_eq!(published.requested_row,nearest);
        assert_ne!(published.buffer,prior_buffer);
        h.shutdown().await;
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn basic_scroll_owner_keeps_exception_static_and_resumes_without_an_extra_hydration() {
        let a=slot_block("self:a","a",1,"self","ordinary");
        let mut b=slot_block("peer:b","b",2,"peer",&format!("A{}", "\u{301}".repeat(128)));
        b.primary_language=Some("en".into());
        let c=slot_block("self:c","c",3,"self","fresh");
        let mut h=MotionHarness::configured(CaptionRenderer::new_for_scroll_view(None).unwrap(),QuietTailProfile::default(),false,a.clone(),true).await;
        h.collect("hydration",1,Duration::ZERO);
        let cut=h.window("exception",&[(0,json!({"revision":2,"blocks":[a.clone(),b]}))],80).await;
        assert_eq!(cut["submissions"],1);
        assert_eq!(h.owner.openvr.as_ref().unwrap().exceptional_submissions,1);
        assert_eq!(h.owner.next_scroll_due(),None);
        let n=h.owner.openvr.as_ref().unwrap().requested.len();
        let idle=h.window("static",&[],80).await;
        assert_eq!((idle["submissions"].as_u64(),idle["render_returns"].as_u64()),(Some(0),Some(0)));
        assert_eq!(h.owner.openvr.as_ref().unwrap().requested.len(),n);
        let fresh=h.window("recenter",&[(0,json!({"revision":3,"blocks":[a]}))],300).await;
        assert_eq!(fresh["submissions"],1);
        assert!(h.owner.openvr.as_ref().unwrap().requested.len()>n+2);
        assert_eq!(h.owner.next_scroll_due(),None);
        let cleared=h.window("clear",&[(0,json!({"revision":4,"blocks":[]})),(35,json!({"revision":5,"blocks":[c]}))],110).await;
        assert_eq!(cleared["submissions"],2);
        assert_eq!(h.owner.runtime.caption_blocks()[0].primary_text,"fresh");
        assert_eq!(h.owner.next_scroll_due(),None);
        h.shutdown().await;
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn basic_scroll_owner_does_not_publish_exceptional_ink_after_a_clear_preemption() {
        let a=slot_block("self:a","a",1,"self","retained");
        let mut b=slot_block("peer:b","b",2,"peer",&format!("A{}", "\u{301}".repeat(128)));
        b.primary_language=Some("en".into());
        let mut h=MotionHarness::configured(CaptionRenderer::new_for_scroll_view(None).unwrap(),QuietTailProfile::default(),false,a.clone(),true).await;
        let mut fit=b.clone();
        fit.primary_text="before".into();
        h.owner.runtime.apply_snapshot(OverlayPresentationSnapshot{revision:2,blocks:vec![a.clone(),fit],..Default::default()});
        let sink=h.owner.openvr.as_mut().unwrap();
        h.owner.runtime.submit_frame_if_needed(h.owner.renderer.as_ref().unwrap(),sink,&mut h.bridge,&h.logger).await.unwrap();
        let moving=h.owner.runtime.scroll.as_mut().unwrap();
        let g=moving.geometry.unwrap();
        let y=moving.sample(moving.started.unwrap()+Duration::from_millis(100),Duration::from_millis(11)).unwrap();
        assert_ne!(y.fract(),0.);
        sink.request_scroll_bounds(g,y).unwrap();
        let requested_before=sink.requested.len();
        h.collect("before",2,Duration::ZERO);
        let enqueued=Arc::new(tokio::sync::Notify::new());
        let release=Arc::new(tokio::sync::Notify::new());
        h.owner.renderer.as_ref().unwrap().set_windows_readiness_enqueue_barrier_for_test(enqueued.clone(),release.clone());
        let drive=async {
            send_motion_socket(&mut h.ws,json!({"type":"snapshot","payload":{"revision":3,"blocks":[a,b]}})).await;
            enqueued.notified().await;
            send_motion_socket(&mut h.ws,json!({"type":"snapshot","payload":{"revision":4,"blocks":[]}})).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
            release.notify_one();
            tokio::time::sleep(Duration::from_millis(80)).await;
        };
        tokio::time::timeout(Duration::from_secs(2),async {
            tokio::select! {_=h.owner.run_owned_event_loop(&mut h.bridge,&h.logger)=>panic!("owner stopped"),_=drive=>{}}
        }).await.unwrap();
        let log=h.collect("discarded exception",2,Duration::ZERO);
        assert_eq!(h.owner.openvr.as_ref().unwrap().exceptional_submissions,0);
        assert_eq!(h.owner.openvr.as_ref().unwrap().requested.len(),requested_before+1,"clear is the only new crop request");
        assert!(h.owner.runtime.caption_blocks().is_empty());
        assert!(h.owner.next_scroll_due().is_none());
        assert!(log["stages"].as_array().unwrap().iter().any(|r|r["scene_generation"]==3 && r["outcome"]=="cancelled"));
        assert!(log["stages"].as_array().unwrap().iter().any(|r|r["scene_generation"]==4 && r["stage"]=="submission_returned"));
        h.shutdown().await;
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn basic_scroll_owner_reports_unsupported_extent_and_releases_resources() {
        let a = slot_block("self:a", "a", 1, "self", "private-caption-body");
        let renderer = CaptionRenderer::new_for_scroll_view(None).unwrap();
        let mut h = MotionHarness::configured(renderer, QuietTailProfile::default(), false, a.clone(), true).await;
        let stdout = ControlledSink::new(ControlledSinkMode::Success);
        let logger = controlled_logger(stdout.clone());
        let snapshot = OverlayPresentationSnapshot {
            revision: 2, blocks: vec![a],
            calibration: OverlayPresentationCalibration { text_scale: 8., ..Default::default() },
            ..Default::default()
        };
        send_motion_socket(&mut h.ws, json!({"type":"snapshot","payload":snapshot})).await;
        let result = tokio::time::timeout(Duration::from_secs(3),
            h.owner.run_owned_event_loop(&mut h.bridge, &logger)).await.unwrap();
        assert_eq!(h.owner.openvr.as_ref().unwrap().caches.len(), 1);
        assert_eq!(h.owner.readiness_timeout_count_for_test(), 0);
        let result = h.owner.finish_run(&mut h.bridge, &logger, result).await;
        assert!(matches!(result, Err(RuntimeFailure::Render(_))));
        assert!(h.owner.resources_released());
        stdout.wait_for_text("\"type\":\"runtime_error\"").await;
        let events = String::from_utf8(stdout.contents()).unwrap();
        let terminal = events.lines().filter_map(|l| l.strip_prefix("EVENT "))
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .find(|r| r["type"] == "runtime_error").unwrap();
        assert_eq!(terminal["failure_reason"], "render_failed");
        assert_eq!(terminal["native_failure"]["native_stage"], "scroll_atlas_extent");
        assert!(terminal["cleanup_failure_reason"].is_null());
        assert!(!terminal.to_string().contains("private-caption-body"));
        h.bridge.close().await.unwrap();
        logger.shutdown().unwrap();
        h.logger.shutdown().unwrap();
    }

    #[tokio::test]
    async fn basic_scroll_owner_recovers_at_rest_then_accepts_fresh_motion() {
        let a = slot_block("self:a","a",1,"self","resident");
        let b = slot_block("peer:b","b",2,"peer","recovered");
        let c = slot_block("self:c","c",3,"self","next");
        let renderer = CaptionRenderer::new_for_test().unwrap();
        renderer.set_test_readiness_terminal_outcome_on_call(2,crate::ReadinessOutcome::TimedOut);
        let mut h = MotionHarness::configured(renderer,QuietTailProfile::default(),false,a.clone(),true).await;
        h.collect("startup",1,Duration::ZERO);
        let result = h.window("recovery",&[(0,json!({"revision":2,"blocks":[a,b.clone()]}))],300).await;
        assert_eq!(result["submissions"],1);
        assert!(result["stages"].as_array().unwrap().iter().any(|r|r["outcome"]=="timed_out"));
        assert!(h.owner.openvr.as_ref().unwrap().requested.iter().all(|(_,row)|*row==0.));
        let n=h.owner.openvr.as_ref().unwrap().requested.len();
        assert_eq!(h.window("fresh",&[(0,json!({"revision":3,"blocks":[b,c]}))],350).await["submissions"],1);
        assert!(h.owner.openvr.as_ref().unwrap().requested.len()>n+2);
        h.shutdown().await;
    }

    #[tokio::test]
    async fn basic_scroll_owner_schedules_bounds_only_and_preserves_retry_and_idle() {
        for profile in [QuietTailProfile::default(),QuietTailProfile::P05] {
            let a=slot_block("self:a","a",1,"self","steady survivor");
            let b=slot_block("peer:b","b",2,"peer","arrived");
            let mut h=MotionHarness::configured(CaptionRenderer::new_for_test().unwrap(),profile,false,a.clone(),true).await;
            assert_eq!(h.collect("startup",1,Duration::ZERO)["submissions"],1);
            let g=crate::basic_scroll::Geometry::new(1.);
            assert_eq!(h.owner.runtime.caption_blocks()[0].slot_top_px * crate::basic_scroll::SCALE, g.anchor(1,0,false).1 as f32);
            let changed=h.window("half",&[(0,json!({"revision":2,"blocks":[a,b],"native_fresh_render_generations":{"peer":1},"native_fresh_render_targets":{"peer":"peer:b"}}))],660).await;
            let calls=&h.owner.openvr.as_ref().unwrap().requested;
            assert!(calls.len()>3);
            assert_eq!(calls.last().unwrap().1, f64::from(g.anchor(1,0,false).1-g.anchor(2,0,false).1));
            let audit=h.owner.fresh_retry_audit_for_test();
            let completed=audit.iter().filter(|(_,_,o,_,_)|*o=="completed").count();
            if profile==QuietTailProfile::P05 {assert!((1..=NATIVE_FRESH_RETRY_MAX_COMPLETED as usize).contains(&completed));} else {assert_eq!(completed,0);}
            assert_eq!(changed["motion_submissions"],0);
            assert_eq!(changed["render_returns"],changed["submissions"]);
            assert_eq!(changed["submissions"].as_u64(),Some(if profile == QuietTailProfile::P05 {completed as u64} else {1}));
            let n=calls.len();
            assert_eq!(h.window("rest",&[],85).await["submissions"],0);
            assert_eq!(h.owner.openvr.as_ref().unwrap().requested.len(),n);
            assert_eq!(h.owner.fresh_retry_audit_for_test(),audit);
            h.shutdown().await;
        }
    }

    #[tokio::test]
    async fn basic_scroll_owner_never_publishes_a_preempted_arrangement() {
        let a=slot_block("self:a","a",1,"self","held");
        let b=slot_block("peer:b","b",2,"peer","cancel during readiness");
        let renderer=CaptionRenderer::new_for_test().unwrap();
        let started=Arc::new(tokio::sync::Notify::new());
        renderer.set_test_readiness_pending_yields_on_call(2,usize::MAX);
        renderer.set_test_readiness_started_notify_on_call(2,started.clone());
        let mut h=MotionHarness::configured(renderer,QuietTailProfile::default(),false,a.clone(),true).await;
        let drive=async {
            send_motion_socket(&mut h.ws,json!({"type":"snapshot","payload":{"revision":2,"blocks":[a,b]}})).await;
            started.notified().await;
            send_motion_socket(&mut h.ws,json!({"type":"snapshot","payload":{"revision":3,"blocks":[]}})).await;
            tokio::time::sleep(Duration::from_millis(70)).await;
        };
        tokio::select! {_=h.owner.run_owned_event_loop(&mut h.bridge,&h.logger)=>panic!("owner stopped"),_=drive=>{}}
        let log=h.collect("canceled",2,Duration::ZERO);
        let stages=log["stages"].as_array().unwrap();
        assert!(stages.iter().any(|r|r["scene_generation"]==2 && r["outcome"]=="cancelled"));
        assert!(!stages.iter().any(|r|r["scene_generation"]==2 && r["stage"]=="submission_returned"));
        assert!(stages.iter().any(|r|r["scene_generation"]==3 && r["stage"]=="submission_returned"));
        assert!(h.owner.runtime.caption_blocks().is_empty());
        assert!(h.owner.next_scroll_due().is_none());
        let fresh=h.window("fresh",&[(0,json!({"revision":4,"blocks":[slot_block("self:fresh","fresh",3,"self","after clear")]}))],100).await;
        assert_eq!(fresh["submissions"],1);
        assert_eq!(h.owner.runtime.caption_blocks()[0].primary_text,"after clear");
        h.shutdown().await;
    }

    #[tokio::test]
    async fn caption_motion_owner_settles_and_keeps_compatibility_retries_separate() {
        for profile in [QuietTailProfile::default(), QuietTailProfile::P05] {
            let mut harness =
                MotionHarness::new(CaptionRenderer::new_for_test().unwrap(), profile, true).await;
            let startup = harness.collect("startup", 1, Duration::ZERO);
            assert_eq!(startup["submissions"], 1);
            assert_eq!(startup["motion_submissions"], 0);
            let changed = harness
                .window(
                    "entered",
                    &[(
                        0,
                        json!({
                            "revision": 2,
                            "blocks": [block("peer:first", "peer", "new caption", "원문", true)],
                            "native_fresh_render_generations": {"peer": 1},
                            "native_fresh_render_targets": {"peer": "peer:first"},
                        }),
                    )],
                    640,
                )
                .await;
            let motion = changed["motion_submissions"].as_u64().unwrap();
            assert!((2..=11).contains(&motion), "{changed}");
            assert_eq!(changed["render_returns"], changed["submissions"]);
            assert_eq!(changed["readiness_observations"], changed["submissions"]);
            let retry_audit = harness.owner.fresh_retry_audit_for_test();
            let completed = retry_audit
                .iter()
                .filter(|(_, _, outcome, _, _)| *outcome == "completed")
                .count();
            if profile == QuietTailProfile::P05 {
                assert!((1..=NATIVE_FRESH_RETRY_MAX_COMPLETED as usize).contains(&completed));
            } else {
                assert_eq!(completed, 0);
                assert_eq!(changed["submissions"], motion);
            }
            assert_eq!(harness.window("idle", &[], 260).await["submissions"], 0);
            assert_eq!(harness.owner.fresh_retry_audit_for_test(), retry_audit);

            let cleared = harness.window("cleared", &[
                (0, json!({"revision": 3, "blocks": [block("self:replace", "self", "replace", "", true)]})),
                (50, json!({"revision": 4, "blocks": []})),
            ], 280).await;
            assert!(cleared["stages"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["scene_generation"] == 4));
            assert_eq!(
                harness.window("clear_idle", &[], 100).await["submissions"],
                0
            );
            let fresh = harness.window("fresh", &[(0, json!({
                "revision": 5, "blocks": [block("self:fresh", "self", "fresh after clear", "", true)]
            }))], 280).await;
            assert!(fresh["motion_submissions"].as_u64().unwrap() >= 1);
            harness.shutdown().await;
        }
    }

    #[tokio::test]
    async fn caption_motion_owner_waits_for_readiness_recovery_and_settles() {
        let renderer = CaptionRenderer::new_for_test().unwrap();
        renderer.set_test_readiness_terminal_outcome_on_call(3, crate::ReadinessOutcome::TimedOut);
        let mut harness = MotionHarness::new(renderer, QuietTailProfile::default(), true).await;
        harness.collect("startup", 1, Duration::ZERO);
        let entered = harness
            .window(
                "readiness_recovery",
                &[(
                    0,
                    json!({
                        "revision": 2,
                        "blocks": [block("self:late", "self", "Late GPU", "", true)],
                    }),
                )],
                330,
            )
            .await;
        let stages = entered["stages"].as_array().unwrap();
        let delayed = stages
            .iter()
            .find(|stage| stage["outcome"] == "timed_out")
            .unwrap();
        assert_eq!(delayed["scene_generation"], 2);
        assert!(stages.iter().all(|stage| {
            stage["stage"] != "submission_returned"
                || stage["render_generation"] != delayed["render_generation"]
        }));
        let recovered = stages
            .iter()
            .find(|stage| {
                stage["stage"] == "submission_returned"
                    && stage["sequence"].as_u64().unwrap() > delayed["sequence"].as_u64().unwrap()
            })
            .unwrap();
        assert_eq!(recovered["scene_generation"], 2);
        assert!(
            recovered["observed_at_ms"].as_u64().unwrap()
                >= delayed["observed_at_ms"].as_u64().unwrap() + 90
        );
        assert_eq!(
            harness.window("idle_after_recovery", &[], 100).await["submissions"],
            0
        );
        harness.shutdown().await;
    }

    #[tokio::test]
    async fn caption_motion_consumes_equal_text_promotion_only_if_displayed() {
        let mut source = block("peer:captured", "peer", "identical source", "", false);
        source.peer_primary_is_source = true;
        let mut equal = source.clone();
        equal.peer_primary_is_source = false;
        let mut changed = equal.clone();
        changed.primary_text = "changed translation".into();
        let profile = QuietTailProfile::default();
        let mut quiet = MotionHarness::with_initial(
            CaptionRenderer::new_for_test().unwrap(),
            profile,
            true,
            source.clone(),
        )
        .await;
        quiet.collect("startup", 1, Duration::ZERO);
        let role_only = quiet
            .window(
                "role_only",
                &[(0, json!({"revision": 2, "blocks": [equal]}))],
                70,
            )
            .await;
        assert_eq!(role_only["submissions"], 0);
        let corrected = quiet
            .window(
                "correction",
                &[(0, json!({"revision": 3, "blocks": [changed]}))],
                280,
            )
            .await;
        assert_eq!(corrected["submissions"], 1);
        assert_eq!(corrected["motion_submissions"], 0);
        quiet.shutdown().await;

        let renderer = CaptionRenderer::new_for_test().unwrap();
        let readiness_started = Arc::new(tokio::sync::Notify::new());
        renderer.set_test_readiness_pending_yields_on_call(2, usize::MAX);
        renderer.set_test_readiness_started_notify_on_call(2, readiness_started.clone());
        let mut preempted = MotionHarness::with_initial(renderer, profile, true, source).await;
        preempted.collect("startup", 1, Duration::ZERO);
        equal.speaker_style = Some("gold".into());
        let drive = async {
            send_motion_socket(
                &mut preempted.ws,
                json!({"type": "snapshot", "payload": {
                    "revision": 2, "blocks": [equal]
                }}),
            )
            .await;
            readiness_started.notified().await;
            send_motion_socket(
                &mut preempted.ws,
                json!({"type": "snapshot", "payload": {
                    "revision": 3, "blocks": [changed]
                }}),
            )
            .await;
            tokio::time::sleep(Duration::from_millis(280)).await;
        };
        tokio::select! {
            result = preempted.owner.run_owned_event_loop(&mut preempted.bridge, &preempted.logger) => {
                panic!("owner exited before the settled snapshot: {result:?}");
            }
            driven = tokio::time::timeout(Duration::from_secs(2), drive) => { driven.unwrap(); }
        }
        preempted.require_complete_window(Some(3)).unwrap();
        let report = preempted.collect("preempted_promotion", 2, Duration::ZERO);
        let stages = report["stages"].as_array().unwrap();
        assert!(stages
            .iter()
            .any(|r| r["scene_generation"] == 2 && r["outcome"] == "cancelled"));
        assert!(!stages
            .iter()
            .any(|r| r["scene_generation"] == 2 && r["stage"] == "submission_returned"));
        assert!(report["motion_submissions"].as_u64().unwrap() >= 2);
        preempted.shutdown().await;
    }

    #[tokio::test]
    async fn caption_motion_probe_rejects_interrupted_window_and_accepts_settled_input() {
        let input = [(
            0,
            json!({
                "revision": 2, "blocks": [block("self:new", "self", "new", "", true)]
            }),
        )];
        let renderer = CaptionRenderer::new_for_test().unwrap();
        let readiness_started = Arc::new(tokio::sync::Notify::new());
        renderer.set_test_readiness_pending_yields_on_call(2, usize::MAX);
        renderer.set_test_readiness_started_notify_on_call(2, readiness_started.clone());
        let mut interrupted = MotionHarness::new(renderer, QuietTailProfile::default(), true).await;
        interrupted.collect("startup", 1, Duration::ZERO);
        let rejected = interrupted
            .capture_window("interrupted", &input, |_| async {
                tokio::time::timeout(Duration::from_secs(1), readiness_started.notified())
                    .await
                    .unwrap();
            })
            .await;
        assert_eq!(rejected.unwrap_err(), "frame cycle incomplete");
        interrupted.shutdown().await;

        let mut settled = MotionHarness::new(
            CaptionRenderer::new_for_test().unwrap(),
            QuietTailProfile::default(),
            true,
        )
        .await;
        settled.collect("startup", 1, Duration::ZERO);
        let report = settled.window("settled_input", &input, 280).await;
        assert_eq!(report["measurement_complete"], true);
        assert_eq!(report["render_returns"], report["submissions"]);
        assert!(report["submissions"].as_u64().unwrap() >= 2);
        settled.shutdown().await;
    }

    #[tokio::test]
    async fn caption_motion_trace_exports_only_after_owner_shutdown_or_disconnect() {
        let root = std::env::temp_dir().join(format!(
            "caption-motion-trace-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        std::fs::create_dir(&root).unwrap();
        for (name, opt_in, orderly) in [
            ("off", None, true),
            ("normal", Some("1"), true),
            ("cancel", Some("1"), false),
        ] {
            let dir = root.join(name);
            std::fs::create_dir(&dir).unwrap();
            let output = dir.join(super::caption_motion_trace::FILE_NAME);
            let mut harness = MotionHarness::new(
                CaptionRenderer::new_for_test().unwrap(),
                QuietTailProfile::default(),
                true,
            )
            .await;
            harness
                .owner
                .configure_caption_motion_trace(&dir, opt_in.map(std::ffi::OsStr::new));
            harness.collect("startup", 1, Duration::ZERO);
            let active = harness.window("active", &[(0, json!({
                "revision": 2, "blocks": [block("self:trace", "self", "synthetic-private-caption-sentinel", "", true)]
            }))], 280).await;
            assert!(active["submissions"].as_u64().unwrap() >= 2);
            assert_eq!(harness.window("idle", &[], 70).await["submissions"], 0);
            assert!(!output.exists());
            let terminal = harness.finish(orderly).await;
            if orderly {
                terminal.unwrap();
            } else {
                assert_eq!(terminal.unwrap_err(), RuntimeFailure::RuntimeDisconnected);
            }
            if opt_in.is_none() {
                assert!(!output.exists());
                continue;
            }
            let bytes = std::fs::read(&output).unwrap();
            assert!(!String::from_utf8_lossy(&bytes).contains("synthetic-private-caption-sentinel"));
            let trace: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(trace["schema_version"], 1);
            assert_eq!(trace["completed"], orderly);
            assert_eq!(trace["dropped_records"], 0);
            assert_eq!(trace["logger_dropped_records"], 0);
            assert_eq!(trace["reliable_delivery_failures"], 0);
            assert_eq!(trace["cleanup_failure_reason"], serde_json::Value::Null);
            if orderly {
                assert_eq!(trace["primary_failure_reason"], serde_json::Value::Null);
                println!("CAPTION_MOTION_TRACE_FIXTURE {trace}");
            } else {
                assert_eq!(trace["primary_failure_reason"], "runtime_disconnected");
            }
            let records = trace["records"].as_array().unwrap();
            if !orderly {
                assert!(records
                    .iter()
                    .any(|r| r["scene_generation"] == 3 && r["outcome"] == "cancelled"));
                assert!(!records
                    .iter()
                    .any(|r| r["scene_generation"] == 3 && r["stage"] == "submission_returned"));
            }
            assert!(records
                .iter()
                .any(|r| r["scene_generation"] == 2 && r["stage"] == "submission_returned"));
            assert!(records.iter().all(|r| r["content_identity"].is_null()));
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(windows)]
    #[tokio::test]
    #[ignore = "synthetic timed Windows renderer comparison; uses a real D3D device without OpenVR"]
    async fn windows_graphics_caption_motion_probe() {
        let enabled = super::caption_slide::enabled_from_env();
        let initialization = Instant::now();
        let renderer = CaptionRenderer::new().unwrap();
        let init = initialization.elapsed();
        let mut harness = MotionHarness::new(renderer, QuietTailProfile::default(), enabled).await;
        println!(
            "MOTION_PROBE {}",
            json!({
                "variant": if enabled {"slide"} else {"off"},
                "renderer_init_us": init.as_micros() as u64,
                "retry_profile": QuietTailProfile::default().id(),
                "handoff": "controlled_fake_openvr",
                "cache_count_columns": ["layout_hits", "layout_misses", "line_hits", "line_misses", "block_hits", "block_misses"]
            })
        );
        println!(
            "MOTION_PROBE {}",
            harness.collect("startup", 1, Duration::ZERO)
        );
        let short = block("self:short", "self", "A warm conversation.", "", true);
        let source = |text: &str| OverlayPresentationBlock {
            block_variant: OverlayPresentationBlockVariant::ActivePeer,
            ..block("peer:turn", "peer", "", text, true)
        };
        let mut source_final = block("peer:turn", "peer", "こんにちは 세계", "", false);
        source_final.peer_primary_is_source = true;
        let wrapped = block(
            "peer:turn",
            "peer",
            "Thanks for speaking clearly 日本語\nThe lower line stays visible 한국어",
            "こんにちは 세계",
            true,
        );
        for (label, inputs, dwell) in [
            ("quiet", vec![], 250),
            (
                "short",
                vec![(0, json!({"revision": 2, "blocks": [short]}))],
                280,
            ),
            ("settled", vec![], 250),
            (
                "overlap_interim",
                vec![
                    (
                        0,
                        json!({"revision": 3, "blocks": [short, source("こん")], "speaker_divider": true}),
                    ),
                    (
                        35,
                        json!({"revision": 4, "blocks": [short, source("こんにちは")], "speaker_divider": true}),
                    ),
                    (
                        70,
                        json!({"revision": 5, "blocks": [short, source_final], "speaker_divider": true}),
                    ),
                ],
                280,
            ),
            (
                "wrapped_translation",
                vec![(
                    0,
                    json!({"revision": 6, "blocks": [short, wrapped], "speaker_divider": true}),
                )],
                280,
            ),
            (
                "supersede_clear",
                vec![
                    (0, json!({"revision": 7, "blocks": [short, source("old"),]})),
                    (
                        50,
                        json!({"revision": 8, "blocks": [block("self:replacement", "self", "Replacement", "", true)]}),
                    ),
                    (90, json!({"revision": 9, "blocks": []})),
                ],
                280,
            ),
            (
                "fresh_after_clear",
                vec![(0, json!({"revision": 10, "blocks": [short]}))],
                280,
            ),
            ("final_idle", vec![], 250),
        ] {
            let report = harness.window(label, &inputs, dwell).await;
            println!("MOTION_PROBE {report}");
            let stages = report["stages"].as_array().unwrap();
            for (index, submission) in stages
                .iter()
                .enumerate()
                .filter(|(_, stage)| stage["stage"] == "submission_returned")
            {
                assert!(
                    stages[..index].iter().any(|stage| {
                        stage["render_generation"] == submission["render_generation"]
                            && stage["outcome"] == "ready"
                    }),
                    "{label}: submission without earlier producer readiness"
                );
            }
            if inputs.is_empty() {
                assert_eq!(report["submissions"], 0, "{label}");
            } else {
                let revision = &inputs.last().unwrap().1["revision"];
                assert!(
                    report["stages"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|stage| stage["scene_generation"] == *revision
                            && stage["stage"] == "submission_returned"),
                    "{label}"
                );
            }
        }
        harness.shutdown().await;
    }

    #[tokio::test]
    async fn startup_initialization_can_exceed_acceptance_budget_before_authentication() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let manifest = controlled_manifest(listener.local_addr().unwrap());
        let initialization_release = Arc::new(tokio::sync::Notify::new());
        let server_release = initialization_release.clone();
        let server = tokio::spawn(async move {
            assert!(
                tokio::time::timeout(Duration::from_millis(2100), listener.accept())
                    .await
                    .is_err()
            );
            server_release.notify_one();
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let auth = ws.next().await.unwrap().unwrap();
            let auth: serde_json::Value = serde_json::from_str(auth.to_text().unwrap()).unwrap();
            assert_eq!(auth["type"], "auth");
            ws.send(Message::Text(
                json!({
                    "type": "snapshot",
                    "payload": {"revision": 9, "blocks": []}
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            wait_for_owner_ready(&mut ws).await;
            ws.send(Message::Text(json!({"type":"shutdown"}).to_string().into()))
                .await
                .unwrap();
            while ws.next().await.is_some() {}
        });
        let start = Instant::now();
        let initialized = initialize_and_connect_runtime(&manifest, async {
            initialization_release.notified().await;
            Ok((
                CaptionRenderer::new_for_test().unwrap(),
                FakeOpenVr::default(),
            ))
        });
        let ((renderer, openvr), mut bridge, snapshot) =
            tokio::time::timeout(Duration::from_secs(15), initialized)
                .await
                .unwrap()
                .unwrap();
        assert!(start.elapsed() > Duration::from_secs(2));
        assert_eq!(snapshot.revision, 9);
        let logger = controlled_logger(ControlledSink::new(ControlledSinkMode::Success));
        let mut owner = NativePresentationOwner::new(snapshot, renderer, openvr);
        tokio::time::timeout(Duration::from_secs(2), owner.run(&mut bridge, &logger))
            .await
            .unwrap()
            .unwrap();
        assert!(owner.runtime().ready_sent());
        let _ = bridge.close().await;
        server.await.unwrap();
        logger.shutdown().unwrap();
    }

    #[tokio::test]
    async fn startup_initialization_failures_preserve_cause_without_authentication() {
        for error in [
            StartupError::SteamVrNotRunning,
            StartupError::OpenVrInit(NativeFailure::new("openvr_init", Some(301))),
            StartupError::RendererInit(NativeFailure::new("renderer_init", Some(-1))),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let manifest = controlled_manifest(listener.local_addr().unwrap());
            let result =
                initialize_and_connect_runtime::<()>(&manifest, async { Err(error.clone()) }).await;
            assert!(matches!(result, Err(actual) if actual == error));
            assert!(
                tokio::time::timeout(Duration::from_millis(20), listener.accept())
                    .await
                    .is_err()
            );
        }
    }

    #[tokio::test]
    async fn startup_bridge_rejection_releases_initialized_resources() {
        struct Resources(Arc<AtomicUsize>);
        impl Drop for Resources {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let manifest = controlled_manifest(listener.local_addr().unwrap());
        let drops = Arc::new(AtomicUsize::new(0));
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _auth = ws.next().await.unwrap().unwrap();
            ws.send(Message::Text(
                json!({"type":"auth_error"}).to_string().into(),
            ))
            .await
            .unwrap();
        });
        let result =
            initialize_and_connect_runtime(&manifest, async { Ok(Resources(drops.clone())) }).await;
        assert!(matches!(result, Err(StartupError::BridgeAuth(_))));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn production_owner_openvr_event_flood_does_not_starve_snapshot_submit() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let state = Arc::new(EventFloodState::default());
        let server_state = state.clone();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _auth = ws.next().await.unwrap().unwrap();
            let first = json!({
                "revision": 1,
                "blocks": [block("self:flood-1", "self", "first", "", true)]
            });
            ws.send(Message::Text(
                json!({"type":"snapshot","payload":first})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            wait_for_owner_ready(&mut ws).await;
            let second = json!({
                "revision": 2,
                "blocks": [block("self:flood-2", "self", "second", "", true)]
            });
            ws.send(Message::Text(
                json!({"type":"snapshot","payload":second})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let submits = server_state
                        .operations
                        .lock()
                        .unwrap()
                        .iter()
                        .filter(|operation| operation.starts_with("submit"))
                        .count();
                    if submits >= 2 {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("second snapshot submit starved by OpenVR event flood");
            ws.send(Message::Text(json!({"type":"shutdown"}).to_string().into()))
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(50)).await;
        });
        let manifest = controlled_manifest(address);
        let (mut bridge, snapshot) = BridgeClient::connect(&manifest).await.unwrap();
        let stdout = ControlledSink::new(ControlledSinkMode::Success);
        let logger = controlled_logger(stdout.clone());
        let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
            snapshot,
            CaptionRenderer::new_for_test().unwrap(),
            EventFloodSubmitter {
                state: state.clone(),
            },
            Duration::from_millis(10),
            Duration::from_millis(100),
            2,
        );

        owner.run(&mut bridge, &logger).await.unwrap();

        assert!(state.poll_calls.load(Ordering::SeqCst) >= 1);
        assert!(state.max_events_in_one_poll.load(Ordering::SeqCst) <= 8);
        assert_eq!(
            state
                .operations
                .lock()
                .unwrap()
                .iter()
                .filter(|operation| operation.starts_with("submit"))
                .count(),
            2
        );
        assert!(owner.resources_released());
        assert!(String::from_utf8(stdout.contents())
            .unwrap()
            .contains("\"type\":\"shutdown_complete\""));
        logger.shutdown().unwrap();
        server.await.unwrap();
    }

    #[tokio::test]
    async fn orderly_owner_teardown_emits_shutdown_complete_after_resource_release() {
        let (mut bridge, server) = controlled_test_bridge(None).await;
        let stdout = ControlledSink::new(ControlledSinkMode::Success);
        let logger = controlled_logger(stdout.clone());
        let mut owner = NativePresentationOwner::new(
            OverlayPresentationSnapshot::default(),
            CaptionRenderer::new_for_test().unwrap(),
            FakeOpenVr::default(),
        );

        owner
            .finish_run(&mut bridge, &logger, Ok(()))
            .await
            .unwrap();
        assert!(owner.resources_released());
        stdout.wait_for_text("\"type\":\"shutdown_complete\"").await;
        let emitted = String::from_utf8(stdout.contents()).unwrap();
        assert!(emitted.contains("\"overlay_instance_id\":\"spatial-runtime-unit\""));
        assert!(emitted.contains("\"runtime_generation\":1"));
        logger.shutdown().unwrap();
        drop(bridge);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn failed_owner_teardown_does_not_emit_shutdown_complete() {
        let (mut bridge, server) = controlled_test_bridge(None).await;
        let stdout = ControlledSink::new(ControlledSinkMode::Success);
        let logger = controlled_logger(stdout.clone());
        let mut owner = NativePresentationOwner::new(
            OverlayPresentationSnapshot::default(),
            CaptionRenderer::new_for_test().unwrap(),
            HideFailureProbe,
        );

        assert!(matches!(
            owner.finish_run(&mut bridge, &logger, Ok(())).await,
            Err(RuntimeFailure::OpenVr(_))
        ));
        assert!(owner.resources_released());
        tokio::task::yield_now().await;
        assert!(!String::from_utf8(stdout.contents())
            .unwrap()
            .contains("\"type\":\"shutdown_complete\""));
        logger.shutdown().unwrap();
        drop(bridge);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn terminal_pipe_preserves_primary_cleanup_and_delivery_health_without_private_detail() {
        let (mut bridge, server) = controlled_test_bridge(None).await;
        let stdout = ControlledSink::new(ControlledSinkMode::Success);
        let logger = controlled_logger(stdout.clone());
        let mut owner = NativePresentationOwner::new(
            OverlayPresentationSnapshot::default(),
            CaptionRenderer::new_for_test().unwrap(),
            HideFailureProbe,
        );
        let result = owner
            .finish_run(
                &mut bridge,
                &logger,
                Err(RuntimeFailure::Render(
                    crate::renderer::CaptionRenderError::Draw("private-token-body-path".into())
                        .native_failure().at("render_frame")
                )),
            )
            .await;
        assert!(matches!(result, Err(RuntimeFailure::Render(_))));
        assert!(owner.resources_released());
        let emitted = String::from_utf8(stdout.contents()).unwrap();
        let terminal = emitted
            .lines()
            .filter_map(|line| line.strip_prefix("EVENT "))
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .find(|value| value["type"] == "startup_error")
            .unwrap();
        assert_eq!(terminal["failure_reason"], "render_failed");
        assert_eq!(terminal["primary_failure_reason"], "render_failed");
        assert_eq!(terminal["cleanup_failure_reason"], "openvr_failed");
        assert_eq!(terminal["native_failure"]["native_stage"], "render_frame");
        assert_eq!(terminal["cleanup_native_failure"]["native_stage"], "cleanup_hide");
        assert_eq!(terminal["diagnostic_dropped"], 0);
        assert_eq!(terminal["reliable_delivery_failures"], 0);
        assert!(!emitted.contains("private-token-body-path"));
        assert!(!emitted.contains("\"type\":\"shutdown_complete\""));
        logger.shutdown().unwrap();
        drop(bridge);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn spatial_diagnostic_write_failure_cannot_block_pose_unavailable_texture_submit() {
        let (mut bridge, server) = controlled_test_bridge(None).await;
        let renderer = CaptionRenderer::new_for_test().unwrap();
        let logger = controlled_logger(ControlledSink::new(ControlledSinkMode::Error));
        let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
            revision: 1,
            calibration: OverlayPresentationCalibration {
                anchor: "spatial_locked".to_string(),
                ..OverlayPresentationCalibration::default()
            },
            blocks: vec![block("self:A", "self", "A", "", true)],
            native_fresh_render_generations: None,
            ..Default::default()
        });
        runtime.first_texture_submitted = true;
        runtime.overlay_visible = true;
        let mut submitter = SpatialSubmitProbe {
            outcome: SpatialReanchorOutcome::PoseUnavailable,
            operations: Vec::new(),
        };

        let result = runtime
            .submit_frame_if_needed(&renderer, &mut submitter, &mut bridge, &logger)
            .await;

        assert!(result.is_ok());
        assert_eq!(submitter.operations, vec!["reanchor"]);
        assert!(runtime.redraw_requested);
        drop(bridge);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn spatial_diagnostic_write_failure_cannot_drop_preempted_latest_frame() {
        let readiness_started = Arc::new(tokio::sync::Notify::new());
        let latest_snapshot = OverlayPresentationSnapshot {
            revision: 3,
            calibration: OverlayPresentationCalibration {
                anchor: "spatial_locked".to_string(),
                ..OverlayPresentationCalibration::default()
            },
            blocks: vec![
                block("self:B", "self", "B", "", true),
                block("self:C", "self", "C", "", true),
            ],
            native_fresh_render_generations: None,
            ..Default::default()
        };
        let (mut bridge, server) =
            controlled_test_bridge(Some((readiness_started.clone(), latest_snapshot))).await;
        let renderer = CaptionRenderer::new_for_test().unwrap();
        renderer.set_test_readiness_pending_yields_on_call(1, usize::MAX);
        renderer.set_test_readiness_started_notify_on_call(1, readiness_started);
        let failing_logger = controlled_logger(ControlledSink::new(ControlledSinkMode::Error));
        let healthy_logger = controlled_logger(ControlledSink::new(ControlledSinkMode::Success));
        let calibration = OverlayPresentationCalibration {
            anchor: "spatial_locked".to_string(),
            ..OverlayPresentationCalibration::default()
        };
        let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
            revision: 1,
            calibration: calibration.clone(),
            blocks: vec![block("self:A", "self", "A", "", true)],
            native_fresh_render_generations: None,
            ..Default::default()
        });
        runtime.first_texture_submitted = true;
        runtime.overlay_visible = true;
        runtime.redraw_requested = false;
        runtime.spatial_lock.complete_pending();
        runtime.pending_spatial_diagnostics.clear();
        runtime.apply_snapshot(OverlayPresentationSnapshot {
            revision: 2,
            calibration,
            blocks: vec![
                block("self:A", "self", "A", "", true),
                block("self:B", "self", "B", "", true),
            ],
            native_fresh_render_generations: None,
            ..Default::default()
        });
        let mut submitter = SpatialSubmitProbe {
            outcome: SpatialReanchorOutcome::Applied,
            operations: Vec::new(),
        };

        let preempted = runtime
            .submit_frame_if_needed_with_timing(
                &renderer,
                &mut submitter,
                &mut bridge,
                &failing_logger,
                true,
            )
            .await
            .unwrap();

        let FrameCycleOutcome::Preempted(Ok(BridgeIncoming::Snapshot(snapshot))) = preempted else {
            panic!("expected latest snapshot preemption");
        };
        assert!(submitter.operations.is_empty());
        runtime.apply_snapshot(snapshot);
        runtime
            .submit_frame_if_needed(&renderer, &mut submitter, &mut bridge, &healthy_logger)
            .await
            .unwrap();
        assert_eq!(submitter.operations, vec!["reanchor", "submit"]);
        assert_eq!(runtime.state().snapshot().revision, 3);
        drop(bridge);
        server.await.unwrap();
    }

    #[test]
    fn runtime_accumulates_normal_external_self_and_peer_attempt_causes() {
        let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
        runtime.apply_snapshot(OverlayPresentationSnapshot {
            revision: 1,
            calibration: OverlayPresentationCalibration::default(),
            native_fresh_render_generations: None,
            blocks: vec![block("synthetic", "self", "synthetic", "", true)],
            ..Default::default()
        });
        assert!(runtime.request_native_presentation_retry());
        assert!(runtime.request_fresh_presentation_retry(FreshRetryChannel::SelfChannel, 4));
        assert!(runtime.request_fresh_presentation_retry(FreshRetryChannel::Peer, 9));

        let causes = runtime.pending_presentation_causes.to_vec();
        assert!(causes
            .iter()
            .any(|cause| cause.kind == PresentationCauseKind::Startup));
        assert!(causes
            .iter()
            .any(|cause| cause.kind == PresentationCauseKind::SceneUpdate
                && cause.trigger_generation == Some(1)));
        assert!(causes
            .iter()
            .any(|cause| cause.kind == PresentationCauseKind::ExternalRetry));
        assert!(causes.iter().any(|cause| cause.channel
            == Some(PresentationCauseChannel::SelfChannel)
            && cause.trigger_generation == Some(4)));
        assert!(causes.iter().any(
            |cause| cause.channel == Some(PresentationCauseChannel::Peer)
                && cause.trigger_generation == Some(9)
        ));
    }

    #[test]
    fn failed_attempt_causes_are_retained_with_newer_pending_activity() {
        let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
        let attempt_causes = std::mem::take(&mut runtime.pending_presentation_causes);
        runtime.presentation_diagnostics.accept_logical_revision(
            PresentationBackend::Test,
            0,
            attempt_causes,
        );
        let correlation = runtime
            .presentation_diagnostics
            .begin_presentation(0, attempt_causes)
            .unwrap();
        runtime.request_native_presentation_retry();

        runtime.retain_failed_presentation_causes(correlation);

        let causes = runtime.pending_presentation_causes.to_vec();
        assert!(causes
            .iter()
            .any(|cause| cause.kind == PresentationCauseKind::Startup));
        assert!(causes
            .iter()
            .any(|cause| cause.kind == PresentationCauseKind::ExternalRetry));
    }

    #[test]
    fn apply_snapshot_replaces_snapshot_blocks_and_calibration_without_retaining_removed_rows() {
        let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
            native_fresh_render_generations: None,
            revision: 1,
            calibration: OverlayPresentationCalibration::default(),
            blocks: vec![block("self:1", "self", "self one", "", true)],
            ..Default::default()
        });

        runtime.apply_snapshot(OverlayPresentationSnapshot {
            native_fresh_render_generations: None,
            revision: 2,
            calibration: OverlayPresentationCalibration {
                distance: 1.5,
                ..OverlayPresentationCalibration::default()
            },
            blocks: vec![block("peer:2", "peer", "peer two", "", true)],
            ..Default::default()
        });

        let blocks = runtime.caption_blocks();

        assert_eq!(
            runtime
                .state()
                .snapshot()
                .blocks
                .iter()
                .map(|block| (block.id.as_str(), block.primary_text.as_str()))
                .collect::<Vec<_>>(),
            vec![("peer:2", "peer two")]
        );
        assert_eq!(
            blocks
                .iter()
                .map(|block| (block.id.as_str(), block.primary_text.as_str()))
                .collect::<Vec<_>>(),
            vec![("peer:2", "peer two")]
        );
        assert_eq!(runtime.state().snapshot().revision, 2);
        assert_eq!(runtime.state().snapshot().calibration.distance, 1.5);
    }

    #[test]
    fn runtime_orders_snapshot_blocks_by_appearance_seq() {
        let runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
            native_fresh_render_generations: None,
            revision: 4,
            calibration: OverlayPresentationCalibration::default(),
            blocks: vec![
                slot_block("peer:newer", "peer:newer", 2, "peer", "newer"),
                slot_block("self:older", "self:older", 1, "self", "older"),
            ],
            ..Default::default()
        });

        let blocks = runtime.caption_blocks();

        assert_eq!(
            blocks
                .iter()
                .map(|block| (block.id.as_str(), block.primary_text.as_str()))
                .collect::<Vec<_>>(),
            vec![("self:older", "older"), ("peer:newer", "newer"),]
        );
    }

    #[tokio::test]
    async fn renderer_degradation_warning_is_bounded_to_changed_failure_episode() {
        let stdout = ControlledSink::new(ControlledSinkMode::Success);
        let logger = controlled_logger(stdout.clone());
        let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
        let degraded = RenderDiagnostics {
            heuristic_layout_fallback_count: 1,
            style_bucket_source_counts: vec![StyleBucketSourceCount {
                bucket: FontLanguageBucket::General,
                source: FontSource::SystemFallbackSentinel,
                count: 1,
            }],
            ..RenderDiagnostics::default()
        };

        for diagnostics in [
            &degraded,
            &degraded,
            &RenderDiagnostics::default(),
            &degraded,
        ] {
            runtime
                .emit_renderer_degradation_if_changed(&logger, diagnostics)
                .await
                .unwrap();
        }
        logger.warn("drain_marker").await.unwrap();
        stdout.wait_for_text("drain_marker").await;
        logger.shutdown().unwrap();
        let output = String::from_utf8(stdout.contents()).unwrap();
        assert_eq!(output.matches("renderer_degradation").count(), 2);
    }

    #[tokio::test]
    async fn font_fallback_line_changes_do_not_repeat_startup_warnings() {
        let stdout = ControlledSink::new(ControlledSinkMode::Success);
        let logger = controlled_logger(stdout.clone());
        let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
        for count in [1, 2, 0, 3] {
            let diagnostics = RenderDiagnostics {
                font_warmup_failures: 1,
                style_bucket_source_counts: vec![StyleBucketSourceCount {
                    bucket: FontLanguageBucket::CjkKo,
                    source: FontSource::SystemFont,
                    count,
                }],
                ..RenderDiagnostics::default()
            };
            runtime
                .emit_renderer_degradation_if_changed(&logger, &diagnostics)
                .await
                .unwrap();
        }
        logger.warn("drain_marker").await.unwrap();
        stdout.wait_for_text("drain_marker").await;
        logger.shutdown().unwrap();
        assert_eq!(
            String::from_utf8(stdout.contents()).unwrap(),
            "[overlay][WARN] drain_marker\n",
        );
    }

    #[test]
    fn runtime_apply_snapshot_reports_ignored_revisions_without_redraw() {
        let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
            native_fresh_render_generations: None,
            revision: 3,
            calibration: OverlayPresentationCalibration::default(),
            blocks: vec![block("self:1", "self", "hello", "", true)],
            ..Default::default()
        });
        runtime.clear_redraw_flag();

        let outcome = runtime.apply_snapshot(OverlayPresentationSnapshot {
            native_fresh_render_generations: None,
            revision: 2,
            calibration: OverlayPresentationCalibration::default(),
            blocks: vec![block("peer:2", "peer", "ignored", "", true)],
            ..Default::default()
        });

        assert_eq!(
            outcome,
            SnapshotApplyOutcome::Ignored {
                incoming_revision: 2,
                current_revision: 3,
            }
        );
        assert!(!runtime.redraw_requested());
    }
    mod runtime_stop_tests {
        use super::*;
        use futures_util::{SinkExt, StreamExt};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::net::TcpListener;
        use tokio_tungstenite::{accept_async, tungstenite::Message};

        struct StopProbe {
            events: Vec<OpenVrRuntimeEvent>,
            during_startup: bool,
            submitted: bool,
            release_fails: bool,
            acknowledgements: Arc<AtomicUsize>,
            releases: Arc<AtomicUsize>,
        }

        impl OverlayFrameSubmitter for StopProbe {
            fn submit_frame(
                &mut self,
                _: &RenderedFrame,
            ) -> Result<(), crate::openvr::OpenVrError> {
                self.submitted = true;
                Ok(())
            }

            fn set_overlay_visible(
                &mut self,
                visible: bool,
            ) -> Result<(), crate::openvr::OpenVrError> {
                assert!(visible, "runtime shutdown must not require HideOverlay");
                Ok(())
            }

            fn poll_runtime_events(&mut self, _: usize) -> Vec<OpenVrRuntimeEvent> {
                if self.during_startup || self.submitted {
                    std::mem::take(&mut self.events)
                } else {
                    Vec::new()
                }
            }

            fn acknowledge_quit_exiting(&mut self) -> Result<(), crate::openvr::OpenVrError> {
                self.acknowledgements.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }

            fn release_resources(&mut self) -> Result<(), crate::openvr::OpenVrError> {
                self.releases.fetch_add(1, Ordering::SeqCst);
                if self.release_fails {
                    Err(crate::openvr::OpenVrError::Submit("release failed".into()))
                } else {
                    Ok(())
                }
            }
        }

        #[tokio::test]
        async fn runtime_stop_releases_resources_without_hide_and_preserves_exact_cause() {
            for event in [
                OpenVrRuntimeEvent::Quit,
                OpenVrRuntimeEvent::DriverRequestedQuit,
            ] {
                for during_startup in [false, true] {
                    for release_fails in [false, true] {
                        for (own_fault, quit_first) in [(false, false), (true, false), (true, true)]
                        {
                            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                            let address = listener.local_addr().unwrap();
                            let server = tokio::spawn(async move {
                                let (stream, _) = listener.accept().await.unwrap();
                                let mut ws = accept_async(stream).await.unwrap();
                                ws.next().await.unwrap().unwrap();
                                ws.send(Message::Text(json!({
                            "type": "snapshot", "payload": OverlayPresentationSnapshot::default()
                        }).to_string().into())).await.unwrap();
                                while ws.next().await.is_some() {}
                            });
                            let manifest = OverlayManifest {
                                contract_version: EXPECTED_CONTRACT_VERSION,
                                app_version: env!("CARGO_PKG_VERSION").into(),
                                overlay_instance_id: "runtime-stop".into(),
                                bridge_url: format!("ws://{address}"),
                                session_token: "synthetic".into(),
                                parent_pid: 1,
                                startup_deadline_ms: 3000,
                                log_dir: std::env::temp_dir().display().to_string(),
                                log_level: "INFO".into(),
                                locale: "en".into(),
                                vr_compatibility_mode: false,
                            };
                            let (mut bridge, snapshot) =
                                BridgeClient::connect(&manifest).await.unwrap();
                            let stdout = ControlledSink::new(ControlledSinkMode::Success);
                            let logger = controlled_logger(stdout.clone());
                            let acknowledgements = Arc::new(AtomicUsize::new(0));
                            let releases = Arc::new(AtomicUsize::new(0));
                            let foreign_quit = OpenVrRuntimeEvent::ProcessQuit {
                                source: crate::openvr::OpenVrEventSource::System,
                                pid: std::process::id().wrapping_add(1).max(1),
                                old_pid: 0,
                                forced: false,
                                connection_lost: true,
                            };
                            let mut batch = vec![foreign_quit, OpenVrRuntimeEvent::Ignored(101)];
                            let owned_quit = OpenVrRuntimeEvent::ProcessQuit {
                                source: crate::openvr::OpenVrEventSource::System,
                                pid: std::process::id(),
                                old_pid: 0,
                                forced: false,
                                connection_lost: true,
                            };
                            if own_fault && !quit_first {
                                batch.push(owned_quit);
                            }
                            batch.push(event);
                            if own_fault && quit_first {
                                batch.push(owned_quit);
                            }
                            let mut owner = NativePresentationOwner::new(
                                snapshot,
                                CaptionRenderer::new_for_test().unwrap(),
                                StopProbe {
                                    events: batch,
                                    during_startup,
                                    submitted: false,
                                    release_fails,
                                    acknowledgements: acknowledgements.clone(),
                                    releases: releases.clone(),
                                },
                            );
                            let retry = owner.retry_handle();
                            let outcome = owner.run(&mut bridge, &logger).await;
                            assert_eq!(outcome.is_ok(), !release_fails && !own_fault);
                            assert!(owner.resources_released());
                            assert!(!retry.request());
                            assert_eq!(releases.load(Ordering::SeqCst), 1);
                            assert_eq!(
                                acknowledgements.load(Ordering::SeqCst),
                                usize::from(event == OpenVrRuntimeEvent::Quit)
                            );
                            let events: Vec<serde_json::Value> =
                                String::from_utf8(stdout.contents())
                                    .unwrap()
                                    .lines()
                                    .filter_map(|line| line.strip_prefix("EVENT "))
                                    .map(|line| serde_json::from_str(line).unwrap())
                                    .collect();
                            let admission = events
                                .iter()
                                .position(|value| value["type"] == "runtime_stop_requested")
                                .unwrap();
                            assert_eq!(events[admission]["stop_origin"], "openvr");
                            assert_eq!(
                                events[admission]["stop_reason"],
                                if event == OpenVrRuntimeEvent::Quit {
                                    "runtime_quit"
                                } else {
                                    "driver_requested_quit"
                                }
                            );
                            let terminal = events
                                .iter()
                                .position(|value| value["type"] == "shutdown_complete");
                            if release_fails || own_fault {
                                assert!(terminal.is_none());
                                if release_fails {
                                    assert!(events
                                        .iter()
                                        .any(|value| value["cleanup_failure_reason"]
                                            == "openvr_failed"));
                                }
                                if own_fault {
                                    assert!(events
                                        .iter()
                                        .any(|value| value["primary_failure_reason"]
                                            == "openvr_failed"));
                                    assert!(
                                        matches!(&outcome, Err(RuntimeFailure::OpenVr(reason)) if reason.native_stage == "event_process_quit" && reason.native_code == Some(701))
                                    );
                                }
                            } else {
                                let terminal = terminal.unwrap();
                                assert!(admission < terminal);
                                assert_eq!(
                                    events[terminal]["stop_reason"],
                                    events[admission]["stop_reason"]
                                );
                                assert_eq!(events[terminal]["cleanup_succeeded"], true);
                                assert!(!events
                                    .iter()
                                    .any(|value| value["type"] == "runtime_error"
                                        || value["type"] == "startup_error"));
                            }
                            logger.shutdown().unwrap();
                            drop(bridge);
                            server.await.unwrap();
                        }
                    }
                }
            }
        }
    }
}

async fn emit_startup_failure(logger: &OverlayLogger, error: &StartupError) {
    let _ = logger
        .error(format!("startup_failure reason={}", error.failure_reason()))
        .await;
    let _ = logger
        .emit_stderr_event(&json!({
            "type": "startup_error",
            "failure_reason": error.failure_reason(),
            "native_failure": error.native_failure(),
        }))
        .await;
}

async fn emit_startup_failure_to_stderr(error: &StartupError) {
    let mut stderr = io::stderr();
    let line = format!(
        "EVENT {}\n",
        json!({
            "type": "startup_error",
            "failure_reason": error.failure_reason(),
            "native_failure": error.native_failure(),
        })
    );
    let _ = stderr.write_all(line.as_bytes()).await;
    let _ = stderr.flush().await;
}
