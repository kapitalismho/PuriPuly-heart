use std::collections::VecDeque;
use std::future::Future;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use futures_util::FutureExt;
use serde_json::json;
use puripuly_messages::renderer::Surface;
use thiserror::Error;
use tokio::io::{self, AsyncWriteExt};
use tokio::sync::mpsc;
use tokio::time::{sleep_until, Instant};

use crate::basic_scroll::{CaptionOutput, Geometry, MAX_MOTION_HZ};
use crate::bridge::{BridgeClient, BridgeError, BridgeIncoming, OverlayBridgeEvent};
use crate::frame_cycle::{FrameCycleResult as FrameCycleOutcome, FrameProgress};
use crate::logging::OverlayLogger;
use crate::manifest::{
    load_manifest, resolve_handoff_experiment_from_env, resolve_quiet_tail_profile_from_env,
    validate_manifest, HandoffExperiment, OverlayManifest, QuietTailProfile,
    EXPECTED_CONTRACT_VERSION,
};
use crate::pipe::Pipe;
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
    RenderedFrame, ScrollSource, SpeakerStyle,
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
    OverlayPresentationSnapshot, OverlayPrivateNotice, OverlaySlot, OverlayState,
};
use crate::turn_motion::SmoothScene;

mod caption_motion_trace;
mod caption_scroll;
#[cfg(windows)]
mod caption_timer;
use caption_scroll::LiveTurns;

const EMPTY_OVERLAY_HIDE_DELAY: Duration = Duration::from_millis(500);
const GPU_READINESS_OWNER_TIMEOUT: Duration = Duration::from_millis(50);
const MAX_IGNORED_MESSAGES_BEFORE_READINESS_POLL: usize = 8;
const MAX_OPENVR_EVENTS_PER_TURN: usize = 8;
const OPENVR_EVENT_POLL_INTERVAL: Duration = Duration::from_millis(50);
const PRIVATE_NOTICE_MAX_TTL_MS: u64 = 86_400_000;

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
    confirmation_deadline: Option<Instant>,
    spatial_lock: SpatialReanchorPolicy,
    pending_spatial_diagnostics: Vec<SpatialDiagnostic>,
    handoff_experiment: HandoffExperiment,
    retained_frame: Option<RetainedFrame>,
    spatial_pose_unavailable: bool,
    readiness_status_context: ReadinessStatusContext,
    last_renderer_degradation: Option<RendererDegradationSummary>,
    diagnostic_dropped: u64,
    reliable_delivery_failures: u64,
    scroll: Option<SmoothScene>,
    prepared_scroll: Option<PreparedScroll>,
    scroll_cadence: Duration,
    private_notice: Option<ActivePrivateNotice>,
    last_private_notice_revision: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ActivePrivateNotice {
    text: String,
    expires_at: Instant,
}

#[derive(Clone, Debug)]
struct PreparedScroll {
    source: ScrollSource,
    blocks: Arc<Vec<CaptionBlock>>,
    turns: LiveTurns,
    content_identity: u64,
}

impl PartialEq for PreparedScroll {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.blocks, &other.blocks)
            && self.turns == other.turns
            && self.source.generation() == other.source.generation()
    }
}

#[derive(Debug, Clone)]
struct RetainedFrame {
    frame: Arc<RenderedFrame>,
    scene_generation: u64,
    render_generation: u64,
    blocks: Arc<Vec<CaptionBlock>>,
    presentation: CaptionPresentation,
    backend: PresentationBackend,
    openvr_adapter_identity: crate::presentation::AdapterIdentity,
    renderer_adapter_identity: crate::presentation::AdapterIdentity,
    private_notice: Option<String>,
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
            && self.private_notice == other.private_notice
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
            confirmation_deadline: None,
            spatial_lock,
            pending_spatial_diagnostics: spatial_result.diagnostics,
            spatial_pose_unavailable: false,
            handoff_experiment: HandoffExperiment::Off,
            retained_frame: None,
            readiness_status_context: ReadinessStatusContext::default(),
            last_renderer_degradation: None,
            diagnostic_dropped: 0,
            reliable_delivery_failures: 0,
            scroll: None,
            prepared_scroll: None,
            scroll_cadence: Duration::ZERO,
            private_notice: None,
            last_private_notice_revision: 0,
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
        let previous_calibration = self.state.calibration().clone();
        let visual_changed = self.state.apply_snapshot(&snapshot);
        let visual_changed = self.reconcile_scroll(
            visual_changed,
            previous_calibration != snapshot.calibration,
        );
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

        SnapshotApplyOutcome::Applied {
            incoming_revision: snapshot.revision,
            current_revision: self.state.snapshot().revision,
            visual_changed,
            redraw_requested: self.redraw_requested,
        }
    }

    pub fn private_notice_revision(&self) -> u64 {
        self.last_private_notice_revision
    }

    pub fn visible_private_notice_text(&self) -> Option<&str> {
        self.visible_private_notice_text_at(Instant::now())
    }

    fn visible_private_notice_text_at(&self, now: Instant) -> Option<&str> {
        self.private_notice
            .as_ref()
            .filter(|notice| now < notice.expires_at)
            .map(|notice| notice.text.as_str())
    }

    fn next_notice_due(&self) -> Option<Instant> {
        self.private_notice.as_ref().map(|notice| notice.expires_at)
    }

    fn apply_private_notice(&mut self, notice: OverlayPrivateNotice) -> bool {
        if self.stopped || notice.revision <= self.last_private_notice_revision {
            return false;
        }
        self.last_private_notice_revision = notice.revision;
        let now = Instant::now();
        let previous_visible = self
            .visible_private_notice_text_at(now)
            .map(str::to_owned);
        let next = (notice.ttl_ms > 0)
            .then(|| notice.single_line_text())
            .flatten()
            .map(|text| {
                let ttl_ms = notice.ttl_ms.min(PRIVATE_NOTICE_MAX_TTL_MS);
                ActivePrivateNotice {
                    text,
                    expires_at: now + Duration::from_millis(ttl_ms),
                }
            });
        let next_visible = next.as_ref().map(|notice| notice.text.clone());
        self.private_notice = next;
        if previous_visible != next_visible {
            self.redraw_requested = true;
            self.pending_presentation_causes.insert(PresentationCause {
                kind: PresentationCauseKind::PrivateNotice,
                channel: None,
                trigger_generation: Some(notice.revision),
            });
        }
        true
    }

    fn expire_private_notice(&mut self, now: Instant) -> bool {
        let expired = self
            .private_notice
            .as_ref()
            .is_some_and(|notice| now >= notice.expires_at);
        if !expired {
            return false;
        }
        self.private_notice = None;
        self.redraw_requested = true;
        self.pending_presentation_causes.insert(PresentationCause {
            kind: PresentationCauseKind::PrivateNotice,
            channel: None,
            trigger_generation: Some(self.last_private_notice_revision),
        });
        true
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
            .status(&projection.payload)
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
        if let Some(scroll) = &mut self.scroll {
            scroll.cancel_motion();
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
        private_notice: Option<&str>,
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
                    && retained.blocks.as_slice() == blocks
                    && retained.private_notice.as_deref() == private_notice
                    && !retained.frame.is_fully_transparent()
                    && retained.frame.sampled_shift() == 0.
                    && (self.scroll.is_none() || self.prepared_scroll.as_ref().is_some_and(|p|
                        retained.frame.source_generation() == Some(p.source.generation())))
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
        self.scroll = None;
        self.prepared_scroll = None;
        self.retained_frame = None;
        self.overlay_visible = false;
        self.first_texture_submitted = false;
        self.presentation_diagnostics.shutdown();
        self.last_presentation_correlation = None;
        self.last_presentation_backend = None;
        self.private_notice = None;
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
            .ready(&ready_event)
            .await
            .map_err(|error| RuntimeFailure::Bridge(error.to_string()))?;
        bridge
            .announce(logger, &ready_event)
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

    async fn wait_for_producer(
        &mut self,
        renderer: &CaptionRenderer,
        bridge: &mut BridgeClient,
        preemptible: bool,
        handoff: Option<(PresentationCorrelation, PresentationBackend)>,
    ) -> Result<Option<FrameCycleOutcome>, RuntimeFailure> {
        let started = Instant::now();
        let cancellation = ReadinessCancellation::default();
        let mut producer = Box::pin(renderer.prepare_frame_for_submission(&cancellation));
        let first_poll = producer.as_mut().now_or_never();
        let mut readiness = Box::pin(async {
            match first_poll {
                Some(done) => done,
                None => producer.await,
            }
        });
        let mut preempted = None;
        let outcome = if preemptible {
            let deadline = started + GPU_READINESS_OWNER_TIMEOUT;
            let mut ignored = 0;
            loop {
                tokio::select! {
                    biased;
                    message = bridge.next_message() => {
                        match message {
                            Ok(BridgeIncoming::HealthChallenge(challenge)) => {
                                self.emit_readiness_health_status(bridge, challenge.challenge_id).await?;
                            }
                            Ok(BridgeIncoming::Heartbeat) => {}
                            other => {
                                preempted = Some(other);
                                cancellation.cancel();
                                break readiness.as_mut().now_or_never()
                                    .unwrap_or(ReadinessOutcome::Cancelled);
                            }
                        }
                        if Instant::now() >= deadline {
                            break ReadinessOutcome::TimedOut;
                        }
                        ignored += 1;
                        if ignored == MAX_IGNORED_MESSAGES_BEFORE_READINESS_POLL {
                            ignored = 0;
                            if let Some(done) = readiness.as_mut().now_or_never() {
                                break done;
                            }
                        }
                    }
                    _ = sleep_until(deadline) => break ReadinessOutcome::TimedOut,
                    done = &mut readiness => break done,
                }
            }
        } else {
            readiness.await
        };
        if let Some((correlation, backend)) = handoff {
            self.presentation_diagnostics.record_readiness(
                correlation, backend, outcome, duration_us(started.elapsed()),
            );
            if preempted.is_some() || outcome != ReadinessOutcome::Ready {
                self.retain_failed_presentation_causes(correlation);
            }
        }
        match outcome {
            ReadinessOutcome::NativeFailed(failure) => Err(RuntimeFailure::ReadinessNative(failure)),
            ReadinessOutcome::Failed => Err(RuntimeFailure::ReadinessFailed),
            _ if preempted.is_some() => Ok(preempted.map(FrameCycleOutcome::Preempted)),
            ReadinessOutcome::Cancelled => Err(RuntimeFailure::ReadinessCancelled),
            ReadinessOutcome::TimedOut => Err(RuntimeFailure::ReadinessTimedOut),
            ReadinessOutcome::Ready => Ok(None),
        }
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
            if self.scroll.is_some() && self.visibility_request_pending != Some(false) {
                self.handle_hide_deadline(openvr).await?;
            }
            if let Some(preempted) = self.wait_for_producer(renderer, bridge, preemptible, None).await? {
                return Ok(preempted);
            }
        }
        if self.stopped {
            return Err(RuntimeFailure::Stopped);
        }
        if self.first_texture_submitted && !self.redraw_requested {
            return Ok(FrameCycleOutcome::NoWork);
        }

        let mut recompose = false;
        loop {
            if let Some(outcome) = self.try_submit_frame(
                renderer, openvr, bridge, logger, preemptible, recompose,
            ).await? {
                return Ok(outcome);
            }
            recompose = true;
        }
    }

    async fn try_submit_frame<S: OverlayFrameSubmitter>(
        &mut self,
        renderer: &CaptionRenderer,
        openvr: &mut S,
        bridge: &mut BridgeClient,
        logger: &OverlayLogger,
        preemptible: bool,
        recompose: bool,
    ) -> Result<Option<FrameCycleOutcome>, RuntimeFailure> {
        let prepare_started = Instant::now();
        self.expire_private_notice(prepare_started);
        let private_notice = self
            .visible_private_notice_text_at(prepare_started)
            .map(str::to_owned);
        renderer.set_private_notice(private_notice.as_deref());
        let mut expires_at = self.prepared_scroll.as_ref().and_then(|p| p.turns.next_expiry());
        let retired = expires_at.is_some_and(|end| end <= prepare_started);
        if retired {
            self.prepared_scroll = None;
        }
        let turns = if let Some(prepared) = &self.prepared_scroll {
            prepared.turns
        } else if self.scroll.is_some() {
            let turns = LiveTurns::from_state(&self.state, prepare_started);
            expires_at = turns.next_expiry();
            turns
        } else {
            LiveTurns::default()
        };
        let presentation = CaptionPresentation {
            background_alpha: self.state.calibration().background_alpha,
            text_scale: self.state.calibration().text_scale,
            speaker_divider: !turns.expired.contains(&true) && self.state.speaker_divider(),
        };
        if self.prepared_scroll.is_none() {
            renderer.set_presentation(presentation.clone());
            openvr.apply_calibration(self.state.calibration())
                .map_err(|error| RuntimeFailure::OpenVr(error.native_failure().at("calibration")))?;
        }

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
        let blocks = self.prepared_scroll.as_ref().map(|p| p.blocks.clone())
            .unwrap_or_else(|| Arc::new(self.live_caption_blocks(turns)));
        let moving = retired || recompose || self.scroll.as_ref().is_some_and(|scene| {
            !scene.at_rest() || scene.next_due(self.scroll_cadence).is_some_and(|due| due <= prepare_started)
        });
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
                private_notice.as_deref(),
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
            .or_else(|| {
                let base = self
                    .prepared_scroll
                    .as_ref()
                    .map(|prepared| prepared.content_identity)
                    .unwrap_or_else(|| frame_content_identity(&blocks, &presentation));
                Some(content_identity_with_notice(
                    base,
                    private_notice.as_deref(),
                ))
            });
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
        let mut presentation_correlation = if cached_rehandoff {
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
        let has_drawable_text =
            blocks.iter().any(CaptionBlock::has_drawable_text) || private_notice.is_some();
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
        } else if self.scroll.is_some() {
            if self.visibility_request_pending != Some(false) {
                self.handle_hide_deadline(openvr).await?;
            }
        } else if self.first_texture_submitted
            && (self.overlay_visible || self.visibility_request_pending == Some(true))
            && self.hide_deadline.is_none()
        {
            self.hide_deadline = Some(Instant::now() + EMPTY_OVERLAY_HIDE_DELAY);
        }
        let render_started = Instant::now();
        let mut next_scroll = None;
        let (mut frame, fresh_render) = if cached_rehandoff {
            (self.retained_frame.as_ref().unwrap().frame.clone(), false)
        } else {
            if self.scroll.is_none() {
                self.retained_frame = None;
            }
            let render_result = if let Some(scene) = &self.scroll {
                (|| {
                    let geometry = Geometry::new(presentation.text_scale);
                    let reuse = self.prepared_scroll.as_ref().is_some_and(|p|
                        renderer.scroll_source_is_current(&p.source) && !p.source.canonical_exception());
                    let mut candidate = scene.clone();
                    if !reuse {
                        let source = renderer.prepare_scroll_source(blocks.as_ref().clone(), geometry)?;
                        self.prepared_scroll = Some(PreparedScroll {
                            source,
                            blocks: blocks.clone(),
                            turns,
                            content_identity: frame_content_identity(&blocks, &presentation),
                        });
                    }
                    let source = &self.prepared_scroll.as_ref().unwrap().source;
                    if !reuse || scene.next_due(self.scroll_cadence).is_none()
                        || !self.retained_frame.as_ref().is_some_and(|f|
                            f.frame.source_generation() == Some(source.generation()))
                    {
                        candidate.change(&blocks, geometry, source, self.first_texture_submitted);
                        candidate.set_expirations(turns.deadlines);
                    }
                    let sampled_at = Instant::now();
                    let pose = candidate.sample(sampled_at);
                    let frame = renderer.compose_turns(source, pose.shifts, pose.alpha)?;
                    next_scroll = Some((candidate, pose, sampled_at));
                    Ok(frame)
                })()
            } else if blocks.is_empty() {
                renderer.render_empty_frame()
            } else {
                renderer.render_blocks_with_debug_overlay(blocks.as_ref().clone(), None)
            };
            let cpu_render_us = duration_us(render_started.elapsed());
            if recompose {
                self.presentation_diagnostics.configure_event_metadata(
                    "terminal_pose_recompose", handoff_mode, content_identity,
                );
            }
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
        if let Some(preempted) = self.wait_for_producer(renderer, bridge, preemptible,
            Some((presentation_correlation, presentation_backend))).await? {
            return Ok(Some(preempted));
        }
        if expires_at.is_some_and(|end| Instant::now() >= end) {
            self.retain_failed_presentation_causes(presentation_correlation);
            return Ok(None);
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
                        if let Some(scroll) = &mut self.scroll {
                            scroll.cancel_motion();
                        }
                        self.retain_failed_presentation_causes(presentation_correlation);
                        self.pending_spatial_diagnostics.push(SpatialDiagnostic(format!(
                            "spatial_reanchor_pose_unavailable reason={} revision={scene_generation}",
                            pending.reason.as_str()
                        )));
                        self.emit_pending_spatial_diagnostics(logger).await;
                        return Ok(Some(FrameCycleOutcome::NoWork));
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
        if let Some((scene, pose, sampled_at)) = next_scroll.as_mut() {
            let now = Instant::now();
            if scene.deadline().is_some_and(|t| *sampled_at < t && now >= t)
                && (pose.shifts != [0.; 2] || pose.alpha != [1.; 2])
            {
                *pose = scene.sample(now);
                presentation_correlation = self.presentation_diagnostics
                    .begin_presentation(scene_generation, presentation_causes)
                    .expect("active presentation diagnostics owner");
                self.presentation_diagnostics.configure_event_metadata(
                    "terminal_pose_recompose", handoff_mode, content_identity,
                );
                let started = Instant::now();
                let rest = renderer.compose_turns(
                    &self.prepared_scroll.as_ref().unwrap().source, pose.shifts, pose.alpha,
                );
                self.presentation_diagnostics.record_render_return(
                    presentation_correlation, presentation_backend, rest.is_ok(), 0, duration_us(started.elapsed()),
                );
                frame = Arc::new(rest.map_err(|e| {
                    self.retain_failed_presentation_causes(presentation_correlation);
                    RuntimeFailure::Render(e.frame_failure())
                })?);
                if let Some(preempted) = self.wait_for_producer(renderer, bridge, preemptible,
                    Some((presentation_correlation, presentation_backend))).await? {
                    return Ok(Some(preempted));
                }
            }
            if !renderer.scroll_frame_is_pending(&frame) {
                self.retain_failed_presentation_causes(presentation_correlation);
                return Err(RuntimeFailure::Render(NativeFailure::new("superseded_scroll_output", None)));
            }
        }
        if expires_at.is_some_and(|end| Instant::now() >= end) {
            self.retain_failed_presentation_causes(presentation_correlation);
            return Ok(None);
        }
        if self.confirmation_deadline.is_some_and(|deadline| Instant::now() > deadline)
            && presentation_correlation.logical_causes.is_confirmation_only()
        {
            self.redraw_requested = false;
            return Ok(Some(FrameCycleOutcome::NoWork));
        }
        self.presentation_diagnostics
            .record_submission_attempt(presentation_correlation, presentation_backend);
        let submission_started = Instant::now();
        let submission_result = openvr.submit_frame(&frame);
        let submitted_at = Instant::now();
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
        if let Some((mut scene, pose, _)) = next_scroll {
            renderer.commit_scroll_frame(&frame);
            scene.accept(pose, submitted_at);
            self.scroll = Some(scene);
        }
        self.retained_frame = (self.scroll.is_some() || has_drawable_text).then(|| RetainedFrame {
            frame, scene_generation, render_generation: presentation_correlation.render_generation,
            blocks, presentation, private_notice, backend: presentation_backend,
            openvr_adapter_identity, renderer_adapter_identity,
            content_identity: content_identity.unwrap(),
        });
        self.last_presentation_correlation = Some(presentation_correlation);
        self.last_presentation_backend = Some(presentation_backend);
        let first_submission = !self.first_texture_submitted;
        self.first_texture_submitted = true;
        self.last_submitted_had_self = self_block_count > 0;
        #[cfg(windows)]
        renderer.flush_submitted_frame();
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
        if self.scroll.is_none() && !has_drawable_text && !first_submission {
            self.hide_deadline = Some(Instant::now() + EMPTY_OVERLAY_HIDE_DELAY);
        }
        self.emit_pending_spatial_diagnostics(logger).await;
        self.redraw_requested = false;

        if !self.ready {
            self.emit_ready(bridge, logger).await?;
        }

        Ok(Some(if cached_rehandoff {
            FrameCycleOutcome::CachedFrameRehandoff
        } else {
            FrameCycleOutcome::Submitted
        }))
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
            let notice_due = self.next_notice_due();
            let message = if let Some(message) = pending_message.take() {
                Some(message)
            } else {
                tokio::select! {
                    _ = sleep_until(hide_deadline.unwrap_or_else(Instant::now)), if hide_deadline.is_some() => {
                        self.handle_hide_deadline(openvr).await?;
                        None
                    }
                    _ = sleep_until(notice_due.unwrap_or_else(Instant::now)), if notice_due.is_some() => {
                        self.expire_private_notice(Instant::now());
                        pending_message = self.submit_frame_if_needed_with_timing(
                            renderer, openvr, bridge, logger, true,
                        ).await?.pending_message();
                        None
                    }
                    message = bridge.next_message() => Some(message)
                }
            };
            if let Some(message) = message {
                if self.admit_bridge_message(message, bridge, logger).await? {
                    pending_message = self.submit_frame_if_needed_with_timing(
                        renderer, openvr, bridge, logger, true,
                    ).await?.pending_message();
                } else if self.stopped {
                    return Ok(());
                }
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
        self.submit_initial_frame_cycle(renderer, openvr, bridge, logger).await.map(drop)
    }

    async fn submit_initial_frame_cycle<S: OverlayFrameSubmitter>(
        &mut self,
        renderer: &CaptionRenderer,
        openvr: &mut S,
        bridge: &mut BridgeClient,
        logger: &OverlayLogger,
    ) -> Result<FrameCycleOutcome, RuntimeFailure> {
        loop {
            match self.submit_frame_if_needed_with_timing(renderer, openvr, bridge, logger, true).await? {
                FrameCycleOutcome::Preempted(message) => {
                    self.admit_bridge_message(message, bridge, logger).await?;
                    if self.stopped {
                        return Ok(FrameCycleOutcome::NoWork);
                    }
                }
                outcome => return Ok(outcome),
            }
        }
    }

    async fn admit_bridge_message(
        &mut self,
        message: Result<BridgeIncoming, BridgeError>,
        bridge: &mut BridgeClient,
        logger: &OverlayLogger,
    ) -> Result<bool, RuntimeFailure> {
        match message {
            Ok(BridgeIncoming::Heartbeat) => Ok(false),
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
                Ok(false)
            }
            Ok(BridgeIncoming::Snapshot(snapshot)) => {
                self.apply_snapshot(snapshot);
                Ok(true)
            }
            Ok(BridgeIncoming::PrivateNotice(notice)) => {
                self.apply_private_notice(notice);
                Ok(true)
            }
            Ok(BridgeIncoming::Event(event)) => {
                self.handle_event(event).await?;
                Ok(!self.stopped)
            }
            Err(BridgeError::Disconnected) => {
                logger
                    .error("runtime_disconnected")
                    .await
                    .map_err(|error| RuntimeFailure::Bridge(error.to_string()))?;
                self.handle_bridge_loss_for_test().await?;
                bridge
                    .announce(logger, &json!({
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
        if self.visible_private_notice_text().is_some() {
            return true;
        }
        if let Some(prepared) = &self.prepared_scroll {
            if prepared.turns.next_expiry().is_none_or(|end| end > Instant::now()) {
                return !prepared.blocks.is_empty();
            }
        }
        let turns = self.scroll.as_ref().map_or_else(LiveTurns::default, |_|
            LiveTurns::from_state(&self.state, Instant::now()));
        self.state.scene().slots().iter().flatten().any(|slot| {
            !turns.expired[slot.slot_index] && has_drawable_caption_text(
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

fn content_identity_with_notice(base: u64, private_notice: Option<&str>) -> u64 {
    let Some(private_notice) = private_notice else {
        return base;
    };
    let mut hasher = DefaultHasher::new();
    base.hash(&mut hasher);
    private_notice.hash(&mut hasher);
    hasher.finish()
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
        block.readings.hash(&mut hasher);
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
    pub fn set_caption_motion_for_test(&mut self, refresh_hz: f32) {
        self.runtime.configure_caption_motion(CaptionMotion::select(None, Some(refresh_hz)));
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

    fn confirmation_scene(&self) -> Option<&SmoothScene> {
        self.runtime.scroll.as_ref().filter(|_| self.runtime.handoff_experiment == HandoffExperiment::Off)
    }

    fn fresh_wake(&self, schedule: &NativeFreshSchedule) -> Instant {
        let Some(scene) = self.confirmation_scene() else {
            return schedule.next_due;
        };
        let expiry = schedule.deadline + Duration::from_nanos(1);
        if !scene.at_rest() {
            return expiry;
        }
        let due = scene.last_publication().map_or(schedule.next_due, |published| {
            schedule.next_due.max(published + self.retry_policy.cadence)
        });
        if scene.next_due(self.runtime.scroll_cadence).is_some_and(|tick| tick <= due) {
            return expiry;
        }
        due.min(expiry)
    }

    fn next_fresh_due(&self) -> Option<Instant> {
        if self.runtime.spatial_pose_retry_pending() {
            return None;
        }
        self.retry_episodes
            .schedules()
            .map(|schedule| self.fresh_wake(schedule))
            .min()
    }

    fn next_scroll_due(&self) -> Option<Instant> {
        self.runtime.scroll.as_ref().filter(|_| !self.runtime.redraw_requested
            && self.readiness_retry_due.is_none() && !self.runtime.spatial_pose_retry_pending())
            .and_then(|s| s.next_due(self.runtime.scroll_cadence))
    }

    fn next_retry_wake(&self, scroll_due: Option<Instant>) -> Instant {
        [
            self.next_fresh_due(),
            self.readiness_retry_due,
            self.readiness_no_progress_deadline,
            scroll_due,
            self.runtime.next_notice_due(),
        ]
        .into_iter()
        .flatten()
        .fold(self.next_status_due, Instant::min)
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
        let cleanup_result = self.teardown().await;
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
            let _ = bridge.announce(logger, &json!({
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
        if let Err(primary) = &result {
            let _ = bridge.failed(primary, cleanup_result.as_ref().err());
        } else if let Err(cleanup) = &cleanup_result {
            let _ = bridge.failed(cleanup, None);
        }
        let outcome = match result {
            Err(primary) => Err(primary),
            Ok(()) => match cleanup_result {
                Err(cleanup) => Err(cleanup),
                Ok(()) => bridge
                    .announce(logger, &json!({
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

    async fn present_due_frame(
        &mut self,
        bridge: &mut BridgeClient,
        logger: &OverlayLogger,
    ) -> Result<Option<FrameCycleOutcome>, RuntimeFailure> {
        let causes = self.runtime.pending_presentation_causes;
        if causes.is_confirmation_only() && self.confirmation_scene().is_some() {
            let deadline = self.retry_episodes.schedules()
                .filter(|schedule| causes.contains(Self::intent_cause(
                    schedule, PresentationCauseKind::NativeFreshRetry,
                )))
                .map(|schedule| schedule.deadline)
                .max();
            if deadline.is_none_or(|end| Instant::now() > end) {
                self.runtime.pending_presentation_causes = PresentationCauses::default();
                self.runtime.clear_redraw_flag();
                self.complete_due_progress();
                return Ok(Some(FrameCycleOutcome::NoWork));
            }
            self.runtime.confirmation_deadline = deadline;
        }
        let renderer = self.renderer.as_ref().expect("active renderer");
        let openvr = self.openvr.as_mut().expect("active OpenVR session");
        let result = self.runtime.submit_frame_if_needed_with_timing(
            renderer, openvr, bridge, logger, true,
        ).await;
        if self.runtime.confirmation_deadline.take().is_some()
            && matches!(result, Ok(FrameCycleOutcome::NoWork))
            && !self.runtime.redraw_requested()
        {
            self.complete_due_progress();
        }
        self.complete_frame_cycle(result)
    }

    fn complete_frame_cycle(
        &mut self,
        result: Result<FrameCycleOutcome, RuntimeFailure>,
    ) -> Result<Option<FrameCycleOutcome>, RuntimeFailure> {
        match result {
            Ok(FrameCycleOutcome::NoWork) if self.runtime.spatial_pose_retry_pending() => {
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
            .filter(|schedule| self.fresh_wake(schedule) <= now)
            .map(|schedule| schedule.channel)
            .collect()
    }

    fn active_fresh_schedules(&self, now: Instant) -> Vec<NativeFreshSchedule> {
        self.retry_episodes
            .schedules()
            .filter(|schedule| self.fresh_wake(schedule) <= now && now <= schedule.deadline)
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
                    && (self.fresh_wake(schedule) <= now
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
        self.arm_due_deadline();
        self.sync_runtime_readiness_status_context();
        self.readiness_retry_due = None;
        for schedule in &due {
            self.runtime
                .request_fresh_presentation_retry(schedule.channel, schedule.trigger_generation);
        }
        let outcome = match self.present_due_frame(bridge, logger).await {
            Ok(Some(outcome)) => outcome,
            Ok(None) => return Ok(FrameCycleOutcome::NoWork),
            Err(RuntimeFailure::ReadinessStalled) => return Err(RuntimeFailure::ReadinessStalled),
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
        let completed_at = Instant::now();
        for captured in captured_schedules {
            let channel = captured.channel;
            let current_generation = self.channel_generation(channel);
            let current_target_identity = self.channel_target_identity(channel);
            let Some(active) = self.retry_episodes.schedule(channel) else {
                continue;
            };
            if active.expired_at(completed_at) {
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
                completed_at,
                self.retry_policy.cadence,
            ) else {
                continue;
            };
            if self.confirmation_scene().is_some()
                && correlation.logical_causes.contains(Self::intent_cause(
                    captured, PresentationCauseKind::NativeFreshRetry,
                ))
            {
                self.retry_episodes.take_schedule(channel);
            }
            self.record_fresh_retry(completed, "completed");
        }
        Ok(())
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
                    "due": self.fresh_wake(schedule) <= now,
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
        if let Err(error) = self.pump_openvr_events(bridge, logger).await {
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
                .submit_initial_frame_cycle(renderer, openvr, bridge, logger)
                .await
        };
        match self.complete_frame_cycle(initial_result) {
            Ok(Some(FrameCycleOutcome::Submitted | FrameCycleOutcome::CachedFrameRehandoff)) => {
                self.capture_successful_attempt();
            }
            Ok(_) => {}
            Err(error) => return self.finish_run(bridge, logger, Err(error)).await,
        }
        if self.runtime.is_stopped() {
            return self.finish_run(bridge, logger, Ok(())).await;
        }
        if let Err(error) = bridge.applied(self.runtime.state().snapshot().revision) {
            let failure = RuntimeFailure::Bridge(error.to_string());
            return self.finish_run(bridge, logger, Err(failure)).await;
        }
        if let Err(error) = self.reconcile_fresh_schedules(logger).await {
            return self.finish_run(bridge, logger, Err(error)).await;
        }
        let result = self.run_owned_event_loop(bridge, logger).await;
        self.finish_run(bridge, logger, result).await
    }

    async fn pump_openvr_events(
        &mut self,
        bridge: &mut BridgeClient,
        logger: &OverlayLogger,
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
            bridge
                .stopping(reason)
                .map_err(|error| RuntimeFailure::Bridge(error.to_string()))?;
            let admission = bridge
                .announce(logger, &json!({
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
        let can_reassert = !desired_visible || self.runtime.scroll.is_none()
            || self.runtime.retained_frame.as_ref().is_some_and(|r|
                !r.frame.is_fully_transparent()
                    && (!self.runtime.redraw_requested || r.scene_generation == self.runtime.state.snapshot().revision));
        if needs_reassert && can_reassert && self.runtime.visibility_request_pending != Some(desired_visible) {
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
        #[cfg(windows)]
        let mut frame_timer = caption_timer::CaptionTimer::default();
        #[cfg(windows)]
        let real_time = self.renderer.as_ref()
            .is_some_and(|renderer| renderer.presentation_backend() != PresentationBackend::Test);
        loop {
            self.flush_retry_diagnostics(bridge, logger).await;
            self.pump_openvr_events(bridge, logger).await?;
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
            let message = if let Some(message) = pending_message.take() {
                Some(message)
            } else {
                let scroll_due = self.next_scroll_due();
                let retry_wake = self.next_retry_wake(scroll_due);
                #[cfg(windows)]
                let wake = frame_timer.wait(
                    retry_wake,
                    real_time && scroll_due.is_some_and(|due| due <= Instant::now() + self.runtime.scroll_cadence * 2),
                );
                #[cfg(not(windows))]
                let wake = sleep_until(retry_wake);
                tokio::select! {
                    _ = wake => {
                        let now = Instant::now();
                        let notice_expired = self.runtime.expire_private_notice(now);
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
                            let outcome = self.run_due_fresh_attempt(channels, bridge, logger).await?;
                            pending_message = outcome.pending_message();
                        } else if self.readiness_retry_due.is_some_and(|due| due <= now)
                            || self.next_scroll_due().is_some_and(|due| due <= now)
                            || notice_expired
                        {
                            self.readiness_retry_due = None;
                            self.runtime.redraw_requested = true;
                            if self.runtime.has_accepted_due_work() {
                                self.arm_due_deadline();
                            }
                            self.sync_runtime_readiness_status_context();
                            if let Some(outcome) = self.present_due_frame(bridge, logger).await? {
                                if matches!(&outcome, FrameCycleOutcome::Submitted) {
                                    self.capture_successful_attempt();
                                }
                                pending_message = outcome.pending_message();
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
                        match self.present_due_frame(bridge, logger).await? {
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
                let scene = match &message {
                    Ok(BridgeIncoming::Snapshot(snapshot)) => Some(snapshot.revision),
                    _ => None,
                };
                let current_handoff_due = scene
                    .is_some_and(|revision| revision > self.runtime.state().snapshot().revision);
                if !self.runtime.admit_bridge_message(message, bridge, logger).await? {
                    if self.runtime.is_stopped() {
                        return Ok(());
                    }
                    continue;
                }
                if current_handoff_due && self.runtime.has_accepted_due_work() {
                    self.arm_due_deadline();
                }
                self.reconcile_fresh_schedules(logger).await?;
                self.sync_runtime_readiness_status_context();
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
                let presented = self.present_due_frame(bridge, logger).await;
                if let (Ok(_), Some(revision)) = (&presented, scene) {
                    bridge
                        .applied(revision)
                        .map_err(|error| RuntimeFailure::Bridge(error.to_string()))?;
                }
                let outcome = match presented {
                    Ok(Some(outcome)) => outcome,
                    Ok(None) => {
                        self.remove_temporary_intent_causes(&captured_schedules);
                        continue;
                    }
                    Err(error) => {
                        self.remove_temporary_intent_causes(&captured_schedules);
                        return Err(error);
                    }
                };
                if self.runtime.has_accepted_due_work() {
                    self.arm_due_deadline();
                }
                self.reconcile_fresh_schedules(logger).await?;
                if matches!(outcome, FrameCycleOutcome::Submitted | FrameCycleOutcome::CachedFrameRehandoff) {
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
                pending_message = outcome.pending_message();
            }
        }
    }

    async fn teardown(&mut self) -> Result<(), RuntimeFailure> {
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
        let drain_result = if let Some(renderer) = self.renderer.as_ref().filter(|r|
            !self.runtime.scroll_cadence.is_zero() && r.has_incomplete_producer())
        {
            let cancellation = ReadinessCancellation::default();
            match tokio::time::timeout(GPU_READINESS_OWNER_TIMEOUT,
                renderer.prepare_frame_for_submission(&cancellation)).await {
                Ok(ReadinessOutcome::Ready) => Ok(()),
                Ok(ReadinessOutcome::NativeFailed(e)) => Err(RuntimeFailure::ReadinessNative(e)),
                Ok(ReadinessOutcome::Cancelled) => Err(RuntimeFailure::ReadinessCancelled),
                Ok(ReadinessOutcome::Failed) => Err(RuntimeFailure::ReadinessFailed),
                Ok(ReadinessOutcome::TimedOut) | Err(_) => Err(RuntimeFailure::ReadinessTimedOut),
            }
        } else { Ok(()) };
        self.renderer = None;
        cleanup_result.and(drain_result)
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
            initialize_runtime_resources(&manifest.overlay_instance_id, &logger).await
        })
        .await;
        let (resources, bridge, snapshot) = match initialized {
            Ok(initialized) => initialized,
            Err(error) => {
                emit_startup_failure(&logger, &error).await;
                break 'runtime error.exit_code();
            }
        };
        let captions = Captions {
            resources,
            snapshot,
            log_directory: PathBuf::from(&manifest.log_dir),
            quiet_tail_profile,
            handoff_experiment,
        };
        captions.present(bridge, &logger).await
    };
    if logger.shutdown().is_err() && exit_code == 0 {
        1
    } else {
        exit_code
    }
}

async fn run_over_pipe() -> i32 {
    let mut pipe = match Pipe::over_stdio() {
        Ok(pipe) => pipe,
        Err(error) => {
            eprintln!("[overlay][ERROR] standard input and output unavailable: {error}");
            return 1;
        }
    };
    let logger = match OverlayLogger::open("").await {
        Ok(logger) => logger,
        Err(error) => {
            eprintln!("[overlay][ERROR] failed to initialize logging: {error}");
            return 1;
        }
    };
    let instance = std::process::id().to_string();
    let exit_code = match prepare_over_pipe(&mut pipe, &instance, &logger).await {
        Ok(Some(captions)) => {
            captions
                .present(BridgeClient::over_pipe(pipe, instance), &logger)
                .await
        }
        Ok(None) => 0,
        Err(error) => {
            emit_startup_failure(&logger, &error).await;
            let _ = pipe.failed_to_start(&error);
            error.exit_code()
        }
    };
    let _ = logger.shutdown();
    exit_code
}

async fn prepare_over_pipe(
    pipe: &mut Pipe,
    instance: &str,
    logger: &OverlayLogger,
) -> Result<Option<Captions>, StartupError> {
    let Some(start) = pipe.start().await? else {
        return Ok(None);
    };
    let Surface::Steamvr {
        compatibility,
        log_directory,
    } = start.surface
    else {
        return Err(StartupError::Manifest(
            "this program draws SteamVR captions only".into(),
        ));
    };
    let (quiet_tail_profile, handoff_experiment) = if compatibility {
        (QuietTailProfile::P05, HandoffExperiment::Off)
    } else {
        let experiment = resolve_handoff_experiment_from_env()?;
        (resolve_quiet_tail_profile_from_env(experiment)?, experiment)
    };
    perform_startup_preflight().map_err(startup_error_from_preflight)?;
    let resources = initialize_runtime_resources(instance, logger).await?;
    let scene = pipe.first_scene().await.map_err(startup_error_from_bridge_error)?;
    Ok(scene.map(|snapshot| Captions {
        resources,
        snapshot,
        log_directory,
        quiet_tail_profile,
        handoff_experiment,
    }))
}

type RuntimeResources = (CaptionRenderer, OpenVrOverlay, CaptionMotion);

struct Captions {
    resources: RuntimeResources,
    snapshot: OverlayPresentationSnapshot,
    log_directory: PathBuf,
    quiet_tail_profile: QuietTailProfile,
    handoff_experiment: HandoffExperiment,
}

impl Captions {
    async fn present(self, mut bridge: BridgeClient, logger: &OverlayLogger) -> i32 {
        let Self {
            resources: (renderer, openvr, motion),
            snapshot,
            log_directory,
            quiet_tail_profile,
            handoff_experiment,
        } = self;

        #[cfg(windows)]
        {
            let text_scale = snapshot.calibration.text_scale;
            renderer.set_presentation(CaptionPresentation {
                text_scale,
                ..Default::default()
            });
            if let Err(error) = renderer.warm_up_caption_motion(Geometry::new(text_scale)) {
                eprintln!("Caption motion warm-up failed: {error}");
            }
        }

        let mut owner = NativePresentationOwner::new_with_profile_and_experiment(
            snapshot,
            renderer,
            openvr,
            quiet_tail_profile,
            handoff_experiment,
        );
        owner.runtime.configure_caption_motion(motion);
        owner.configure_caption_motion_trace(
            &log_directory,
            std::env::var_os("PURIPULY_CAPTION_MOTION_TRACE").as_deref(),
        );
        let runtime_result = owner.run(&mut bridge, logger).await;
        let reached_ready = owner.runtime().ready_sent();
        let _ = bridge.close().await;

        if let Err(error) = runtime_result.as_ref() {
            if !reached_ready {
                let startup_error = startup_error_from_runtime_failure(error.clone());
                emit_startup_failure(logger, &startup_error).await;
                return startup_error.exit_code();
            }
        }

        match runtime_result {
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
                let _ = bridge
                    .announce(logger, &json!({
                        "type": "runtime_error",
                        "failure_reason": error.failure_reason(),
                        "native_failure": error.native_failure(),
                    }))
                    .await;
                1
            }
        }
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

    if args.len() == 1 {
        return run_over_pipe().await;
    }

    if args.len() != 3 || args[1] != "--config" {
        eprintln!(
            "usage: PuriPulyHeartOverlay [--config <manifest.json> | --check-startup-contract | --version]"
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CaptionMotion {
    period: Duration,
    output: CaptionOutput,
}

impl CaptionMotion {
    fn select(setting: Option<&std::ffi::OsStr>, refresh: Option<f32>) -> Self {
        let hz = refresh.filter(|v| (20.0..=360.0).contains(v)).unwrap_or(60.);
        let output = if setting == Some(std::ffi::OsStr::new("h2")) {
            CaptionOutput::Half
        } else {
            CaptionOutput::WideMax
        };
        let period = Duration::from_secs_f64(1. / f64::from(hz.min(MAX_MOTION_HZ)));
        Self { period, output }
    }
}

async fn initialize_runtime_resources(
    overlay_instance_id: &str,
    logger: &OverlayLogger,
) -> Result<RuntimeResources, StartupError> {
    let openvr =
        OpenVrOverlay::new(overlay_instance_id).map_err(startup_error_from_openvr)?;
    let mut motion = CaptionMotion::select(
        std::env::var_os("PURIPULY_CAPTION_MOTION").as_deref(),
        openvr.display_refresh_rate_hz(),
    );
    if motion.output == CaptionOutput::WideMax
        && !openvr.configure_caption_aspect(motion.output.texel_aspect())
            .map_err(startup_error_from_openvr)?
    {
        motion.output = CaptionOutput::Half;
        logger.warn("SteamVR caption aspect unavailable; using square texels")
            .await.map_err(|error| StartupError::Other(error.to_string()))?;
    }
    let renderer = create_runtime_renderer(&openvr, motion.output).map_err(startup_error_from_renderer)?;
    if let Some(warning) = renderer.font_initialization_warning() {
        logger
            .warn(warning)
            .await
            .map_err(|error| StartupError::Other(error.to_string()))?;
    }
    Ok((renderer, openvr, motion))
}

fn create_runtime_renderer(
    openvr: &OpenVrOverlay,
    output: CaptionOutput,
) -> Result<CaptionRenderer, crate::renderer::CaptionRenderError> {
    #[cfg(windows)]
    {
        let renderer = CaptionRenderer::new_for_caption_output(
            Some(&openvr.output_adapter()), Geometry::new(1.), output,
        )?;
        if let Err(error) = renderer.enable_event_readiness() {
            eprintln!("Caption event unavailable; using GPU query: {error}");
        }
        Ok(renderer)
    }

    #[cfg(not(windows))]
    {
        let _ = (openvr, output);
        CaptionRenderer::new_for_test()
    }
}

impl PresentationRuntime {
    fn configure_caption_motion(&mut self, motion: CaptionMotion) {
        self.scroll = Some(SmoothScene::default());
        self.scroll_cadence = motion.period;
    }

    pub fn caption_blocks(&self) -> Vec<CaptionBlock> {
        self.live_caption_blocks(LiveTurns::default())
    }

    fn live_caption_blocks(&self, turns: LiveTurns) -> Vec<CaptionBlock> {
        self.state
            .scene()
            .slots()
            .iter()
            .flatten()
            .filter(|slot| !turns.expired[slot.slot_index])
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
        .with_readings(strip.readings.clone())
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
        OverlayPresentationSnapshot, OverlayPrivateNotice,
    };
    use futures_util::{SinkExt, StreamExt};
    use serde_json::json;
    use std::io;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    };
    use tokio::net::TcpListener;
    use tokio_tungstenite::{accept_async, tungstenite::Message};

    #[tokio::test(start_paused = true)]
    async fn private_notice_replaces_extends_and_expires_without_replaying_stale_revisions() {
        let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
        assert_eq!(runtime.private_notice_revision(), 0);
        assert_eq!(runtime.visible_private_notice_text(), None);

        assert!(runtime.apply_private_notice(OverlayPrivateNotice {
            revision: 1,
            text: Some("  first notice ".into()),
            ttl_ms: 1000,
        }));
        assert_eq!(runtime.private_notice_revision(), 1);
        assert_eq!(runtime.visible_private_notice_text(), Some("first notice"));
        assert!(runtime.redraw_requested);
        assert!(runtime
            .pending_presentation_causes
            .to_vec()
            .iter()
            .any(|cause| cause.kind == PresentationCauseKind::PrivateNotice));
        runtime.clear_redraw_flag();
        runtime.pending_presentation_causes = PresentationCauses::default();

        assert!(!runtime.apply_private_notice(OverlayPrivateNotice {
            revision: 1,
            text: Some("duplicate".into()),
            ttl_ms: 1000,
        }));
        assert!(!runtime.redraw_requested);
        assert_eq!(runtime.visible_private_notice_text(), Some("first notice"));

        assert!(runtime.apply_private_notice(OverlayPrivateNotice {
            revision: 2,
            text: Some("second".into()),
            ttl_ms: 500,
        }));
        assert_eq!(runtime.visible_private_notice_text(), Some("second"));
        assert!(runtime.redraw_requested);
        runtime.clear_redraw_flag();
        runtime.pending_presentation_causes = PresentationCauses::default();

        tokio::time::advance(Duration::from_millis(300)).await;
        assert!(runtime.apply_private_notice(OverlayPrivateNotice {
            revision: 3,
            text: Some("second".into()),
            ttl_ms: 1000,
        }));
        assert!(!runtime.redraw_requested);
        assert!(runtime.pending_presentation_causes.to_vec().is_empty());
        tokio::time::advance(Duration::from_millis(800)).await;
        assert_eq!(runtime.visible_private_notice_text(), Some("second"));
        tokio::time::advance(Duration::from_millis(250)).await;
        assert_eq!(runtime.visible_private_notice_text(), None);

        let now = Instant::now();
        assert!(runtime.expire_private_notice(now));
        assert!(runtime.redraw_requested);
        assert!(!runtime.expire_private_notice(now));
        assert!(!runtime.apply_private_notice(OverlayPrivateNotice {
            revision: 3,
            text: Some("replay".into()),
            ttl_ms: 500,
        }));
        assert_eq!(runtime.visible_private_notice_text(), None);
    }

    #[tokio::test(start_paused = true)]
    async fn private_notice_clear_and_shutdown_never_replay() {
        let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
        assert!(runtime.apply_private_notice(OverlayPrivateNotice {
            revision: 4,
            text: Some("shown".into()),
            ttl_ms: 10_000,
        }));
        runtime.clear_redraw_flag();
        runtime.pending_presentation_causes = PresentationCauses::default();
        assert!(runtime.apply_private_notice(OverlayPrivateNotice {
            revision: 5,
            text: None,
            ttl_ms: 0,
        }));
        assert_eq!(runtime.visible_private_notice_text(), None);
        assert_eq!(runtime.private_notice_revision(), 5);
        assert!(runtime.redraw_requested);
        assert!(runtime
            .pending_presentation_causes
            .to_vec()
            .iter()
            .any(|cause| cause.kind == PresentationCauseKind::PrivateNotice));
        runtime.clear_redraw_flag();
        runtime.pending_presentation_causes = PresentationCauses::default();
        assert!(!runtime.apply_private_notice(OverlayPrivateNotice {
            revision: 5,
            text: None,
            ttl_ms: 0,
        }));
        assert!(!runtime.redraw_requested);

        runtime.shutdown_presentation();
        assert!(!runtime.apply_private_notice(OverlayPrivateNotice {
            revision: 6,
            text: Some("after stop".into()),
            ttl_ms: 500,
        }));
        assert_eq!(runtime.visible_private_notice_text(), None);
        let restarted = OverlayRuntime::new(OverlayPresentationSnapshot::default());
        assert_eq!(restarted.private_notice_revision(), 0);
        assert_eq!(restarted.visible_private_notice_text(), None);
    }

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
            blocks: Arc::new(blocks.clone()),
            presentation: presentation.clone(),
            backend: PresentationBackend::Test,
            openvr_adapter_identity: AdapterIdentity::Test,
            renderer_adapter_identity: AdapterIdentity::Test,
            private_notice: None,
            content_identity: 42,
        });

        assert!(runtime.retained_frame_matches(
            &blocks,
            &presentation,
            None,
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
            None,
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
            None,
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
            None,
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

        let logger = OverlayLogger::from_streams(Box::new(std::io::sink()), Box::new(std::io::sink()));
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

        let logger = OverlayLogger::from_streams(Box::new(std::io::sink()), Box::new(std::io::sink()));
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

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct SubmittedScroll {
        source: u64,
        index: usize,
        texture: usize,
        shift: f64,
        blank: bool,
    }

    #[derive(Default)]
    struct MotionSubmitter {
        scroll_frames: Vec<SubmittedScroll>,
        fake: FakeOpenVr,
        exceptional_submissions: usize,
        reject_next: bool,
        reject_show: bool,
    }

    impl OverlayFrameSubmitter for MotionSubmitter {
        fn submit_frame(&mut self, frame: &RenderedFrame) -> Result<(), OpenVrError> {
            if std::mem::take(&mut self.reject_next) {
                return Err(OpenVrError::Init("controlled publication failure".into()));
            }
            self.fake.submit_frame(frame)?;
            if let Some(index) = frame.output_index() {
                self.scroll_frames.push(SubmittedScroll {
                    source: frame.source_generation().unwrap(), index,
                    texture: frame.texture_ptr().unwrap() as usize,
                    shift: frame.sampled_shift(), blank: frame.is_fully_transparent(),
                });
            }
            self.exceptional_submissions += usize::from(frame.canonical_exception());
            Ok(())
        }

        fn set_overlay_visible(&mut self, visible: bool) -> Result<(), OpenVrError> {
            if visible && std::mem::take(&mut self.reject_show) {
                return Err(OpenVrError::Submit("controlled show failure".into()));
            }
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
        async fn new(renderer: CaptionRenderer, profile: QuietTailProfile) -> Self {
            Self::with_initial(
                renderer,
                profile,
                block("self:hydration", "self", "quiet", "", true),
            )
            .await
        }

        async fn with_initial(
            renderer: CaptionRenderer,
            profile: QuietTailProfile,
            initial: OverlayPresentationBlock,
        ) -> Self {
            Self::with_motion(renderer, profile, initial, super::CaptionMotion::select(None, Some(90.))).await
        }

        async fn with_motion(
            renderer: CaptionRenderer,
            profile: QuietTailProfile,
            initial: OverlayPresentationBlock,
            motion: super::CaptionMotion,
        ) -> Self {
            Self::with_seed(renderer, profile, initial, motion, false).await
        }

        async fn with_seed(
            renderer: CaptionRenderer,
            profile: QuietTailProfile,
            initial: OverlayPresentationBlock,
            motion: super::CaptionMotion,
            lower_slot: bool,
        ) -> Self {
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
                        "lower_slot": lower_slot,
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
                MotionSubmitter::default(),
                profile,
            );
            owner.runtime.configure_caption_motion(motion);
            owner.runtime.presentation_diagnostics.retain_for_shutdown_trace();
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

        fn collect(&mut self, label: &str) -> serde_json::Value {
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
            json!({
                "render_returns": render_returns,
                "readiness_observations": readiness_observations,
                "submissions": submits,
                "motion_submissions": motion_submits,
                "stages": frames,
            })
        }

        async fn window(
            &mut self,
            label: &str,
            inputs: &[(u64, serde_json::Value)],
            dwell_ms: u64,
        ) -> serde_json::Value {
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
                tokio::time::sleep_until(started + Duration::from_millis(dwell_ms)).await;
            };
            tokio::select! {
                result = self.owner.run_owned_event_loop(&mut self.bridge, &self.logger) => {
                    panic!("owner left {label}: {result:?}");
                }
                _ = drive => {}
            }
            self.require_complete_window(
                inputs
                    .last()
                    .and_then(|(_, snapshot)| snapshot["revision"].as_u64()),
            ).unwrap_or_else(|reason| panic!("incomplete window {label}: {reason}"));
            self.collect(label)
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
                        if (pending.is_none() || (record.reason == "terminal_pose_recompose"
                            && matches!(pending, Some(((scene, _, _), Stage::ReadinessObserved))
                                if scene == record.scene_generation)))
                            && record.outcome == Outcome::Success =>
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
            assert!(self.owner.runtime.scroll.is_none());
            let _ = self.bridge.close().await;
            self.logger.shutdown().unwrap();
            result
        }
    }

    #[tokio::test]
    async fn smooth_confirmation_preempted_by_metadata_is_submitted_only_once() {
        let a = slot_block("self:a", "a", 1, "self", "Unchanged");
        let renderer = CaptionRenderer::new_for_test().unwrap();
        let started = Arc::new(tokio::sync::Notify::new());
        renderer.set_test_readiness_started_notify_on_call(2, started.clone());
        renderer.set_test_readiness_pending_yields_on_call(2, usize::MAX);
        let mut h = MotionHarness::with_motion(
            renderer, QuietTailProfile::P05, a.clone(),
            super::CaptionMotion::select(None, Some(90.)),
        ).await;
        let update = |revision| json!({"type":"snapshot","payload":{
            "revision": revision, "blocks": [a],
            "native_fresh_render_generations": {"self": 1},
            "native_fresh_render_targets": {"self": "self:a"}
        }});
        let drive = async {
            send_motion_socket(&mut h.ws, update(2)).await;
            started.notified().await;
            send_motion_socket(&mut h.ws, update(3)).await;
            tokio::time::sleep(Duration::from_millis(170)).await;
        };
        tokio::select! {
            _ = h.owner.run_owned_event_loop(&mut h.bridge, &h.logger) => panic!("owner stopped"),
            result = tokio::time::timeout(Duration::from_secs(2), drive) => result.unwrap(),
        }
        assert_eq!(h.owner.runtime.state.snapshot().revision, 3);
        assert_eq!(h.owner.openvr.as_ref().unwrap().scroll_frames.len(), 2);
        assert!(h.owner.next_fresh_due().is_none());
        h.shutdown().await;
    }

    #[tokio::test]
    async fn smooth_confirmation_cannot_cross_its_deadline_in_readiness() {
        let a = slot_block("self:a", "a", 1, "self", "Settled");
        let renderer = CaptionRenderer::new_for_test().unwrap();
        let started = Arc::new(tokio::sync::Notify::new());
        renderer.set_test_readiness_started_notify_on_call(2, started.clone());
        renderer.set_test_readiness_pending_yields_on_call(2, 4);
        let mut h = MotionHarness::with_motion(
            renderer, QuietTailProfile::P05, a.clone(),
            super::CaptionMotion::select(None, Some(90.)),
        ).await;
        tokio::time::pause();
        h.owner.runtime.apply_snapshot(serde_json::from_value(json!({
            "revision": 2, "blocks": [a],
            "native_fresh_render_generations": {"self": 1},
            "native_fresh_render_targets": {"self": "self:a"}
        })).unwrap());
        h.owner.reconcile_fresh_schedules(&h.logger).await.unwrap();
        tokio::time::advance(super::NATIVE_FRESH_RETRY_DEADLINE - Duration::from_millis(3)).await;
        let channels = h.owner.due_fresh_channels(Instant::now());
        assert_eq!(channels, [FreshRetryChannel::SelfChannel]);
        let delay = async {
            started.notified().await;
            tokio::time::advance(Duration::from_millis(6)).await;
        };
        let (outcome, ()) = tokio::join!(
            h.owner.run_due_fresh_attempt(channels, &mut h.bridge, &h.logger), delay,
        );
        assert!(matches!(outcome.unwrap(), FrameCycleOutcome::NoWork));
        assert_eq!(h.owner.openvr.as_ref().unwrap().scroll_frames.len(), 1);
        assert!(h.owner.readiness_no_progress_deadline.is_none());
        assert!(!h.owner.runtime.redraw_requested());
        tokio::time::resume();
        h.shutdown().await;
    }

    #[tokio::test]
    async fn smooth_owner_recovers_at_rest_then_accepts_fresh_motion() {
        let a = slot_block("self:a","a",1,"self","resident");
        let b = slot_block("peer:b","b",2,"peer","recovered");
        let c = slot_block("self:c","c",3,"self","next");
        let renderer = CaptionRenderer::new_for_test().unwrap();
        renderer.set_test_readiness_terminal_outcome_on_call(2,crate::ReadinessOutcome::TimedOut);
        let mut h = MotionHarness::with_initial(renderer, QuietTailProfile::default(), a.clone()).await;
        h.collect("startup");
        let result = h.window("recovery",&[(0,json!({"revision":2,"blocks":[a,b.clone()]}))],300).await;
        assert_eq!(result["submissions"],1);
        assert!(result["stages"].as_array().unwrap().iter().any(|r|r["outcome"]=="timed_out"));
        assert!(h.owner.openvr.as_ref().unwrap().scroll_frames.iter().all(|f| f.shift == 0.));
        let fresh = h.window("fresh",&[(0,json!({"revision":3,"blocks":[b,c]}))],350).await;
        assert!(fresh["motion_submissions"].as_u64().unwrap() > 1);
        assert_eq!(h.owner.openvr.as_ref().unwrap().scroll_frames.last().unwrap().shift, 0.);
        h.shutdown().await;
    }


    #[tokio::test]
    async fn smooth_owner_never_publishes_a_preempted_arrangement() {
        let a=slot_block("self:a","a",1,"self","held");
        let b=slot_block("peer:b","b",2,"peer","cancel during readiness");
        let renderer=CaptionRenderer::new_for_test().unwrap();
        let started=Arc::new(tokio::sync::Notify::new());
        renderer.set_test_readiness_pending_yields_on_call(2,usize::MAX);
        renderer.set_test_readiness_started_notify_on_call(2,started.clone());
        let mut h = MotionHarness::with_initial(renderer, QuietTailProfile::default(), a.clone()).await;
        let drive=async {
            send_motion_socket(&mut h.ws,json!({"type":"snapshot","payload":{"revision":2,"blocks":[a,b]}})).await;
            started.notified().await;
            send_motion_socket(&mut h.ws,json!({"type":"snapshot","payload":{"revision":3,"blocks":[]}})).await;
            tokio::time::sleep(Duration::from_millis(70)).await;
        };
        tokio::select! {_=h.owner.run_owned_event_loop(&mut h.bridge,&h.logger)=>panic!("owner stopped"),_=drive=>{}}
        let log = h.collect("canceled");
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
    async fn caption_motion_owner_waits_for_readiness_recovery_and_settles() {
        let renderer = CaptionRenderer::new_for_test().unwrap();
        renderer.set_test_readiness_terminal_outcome_on_call(3, crate::ReadinessOutcome::TimedOut);
        let mut harness = MotionHarness::new(renderer, QuietTailProfile::default()).await;
        harness.collect("startup");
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
    async fn smooth_same_turn_promotion_does_not_replay_after_preemption() {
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
            source.clone(),
        )
        .await;
        quiet.collect("startup");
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
        let mut preempted = MotionHarness::with_initial(renderer, profile, source).await;
        preempted.collect("startup");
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
        let report = preempted.collect("preempted_promotion");
        let stages = report["stages"].as_array().unwrap();
        assert!(stages
            .iter()
            .any(|r| r["scene_generation"] == 2 && r["outcome"] == "cancelled"));
        assert!(!stages
            .iter()
            .any(|r| r["scene_generation"] == 2 && r["stage"] == "submission_returned"));
        assert_eq!(report["submissions"], 1);
        assert_eq!(report["motion_submissions"], 0);
        assert_eq!(preempted.owner.runtime.retained_frame.as_ref().unwrap().blocks[0].primary_text, changed.primary_text);
        preempted.shutdown().await;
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
            )
            .await;
            harness
                .owner
                .configure_caption_motion_trace(&dir, opt_in.map(std::ffi::OsStr::new));
            harness.collect("startup");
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
