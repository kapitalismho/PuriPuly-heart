use futures_util::FutureExt;
use serde_json::json;
use std::collections::VecDeque;
use std::future::Future;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    mpsc, Arc, Mutex,
};
use std::time::Duration;
use tokio::time::Instant;

use puripuly_heart_overlay::logging::OverlayLogger;
use puripuly_heart_overlay::quiet_tail::{resolve_handoff_experiment, HandoffExperiment};
use puripuly_heart_overlay::openvr::OpenVrEventSource;
use puripuly_heart_overlay::runtime::SnapshotApplyOutcome;
use puripuly_heart_overlay::state::{
    NativeQuietTailEpisode, NativeQuietTailEpisodes, NativeQuietTailPhase,
};
use puripuly_heart_overlay::{Line, NativeFailure, NativeFreshRenderGenerations, Pipe, PipeError};
use puripuly_heart_overlay::{
    resolve_quiet_tail_profile, AdapterIdentity, CaptionChannel,
    CaptionPresentation, CaptionRenderer, NativePresentationOwner, OpenVrError,
    OpenVrRuntimeEvent, OverlayFrameSubmitter,
    OverlayPresentationBlock, OverlayPresentationBlockVariant, OverlayPresentationCalibration,
    OverlayPresentationSnapshot, OverlayRuntime, PresentationBackend, PresentationCause,
    PresentationCauseChannel, PresentationCauseKind, PresentationOutcome, PresentationStage,
    PresentationStrategy, QuietTailProfile, ReadinessOutcome, RenderedFrame, RuntimeFailure,
    SemanticRetirementFrontier, SpatialReanchorOutcome, SpeakerDividerBand, SpeakerStyle,
    StartupError, NATIVE_FRESH_RETRY_CADENCE,
    NATIVE_FRESH_RETRY_DEADLINE, NATIVE_FRESH_RETRY_MAX_COMPLETED,
    NATIVE_READINESS_NO_PROGRESS_TIMEOUT,
};
use puripuly_messages::renderer::RENDERER_CONTRACT;

mod parent;
use parent::{connection, episode, refresh, refreshed, scene, Refresh};

#[test]
fn native_fresh_retry_production_policy_matches_dd_002() {
    assert_eq!(NATIVE_FRESH_RETRY_CADENCE, Duration::from_millis(100));
    assert_eq!(NATIVE_FRESH_RETRY_DEADLINE, Duration::from_millis(500));
    assert_eq!(NATIVE_FRESH_RETRY_MAX_COMPLETED, 5);
    assert_eq!(NATIVE_READINESS_NO_PROGRESS_TIMEOUT, Duration::from_secs(2));
}

#[test]
fn native_snapshots_preserve_current_lower_index_until_python_omits_it() {
    let semantic_block = |id: &str, index: u64| {
        let mut block = block(id, "self", id, "", true);
        block.publication_scope = Some("self-session".into());
        block.publication_generation = Some(7);
        block.publication_order = Some(5);
        block.publication_index = Some(index);
        block
    };
    let frontier = SemanticRetirementFrontier {
        scope: "self-session".into(),
        generation: 7,
        order: 5,
        index: 1,
    };
    let snapshot = |revision, blocks| OverlayPresentationSnapshot {
        revision,
        blocks,
        semantic_retirement_frontiers: vec![frontier.clone()],
        ..Default::default()
    };
    let mut runtime = OverlayRuntime::new(snapshot(1, vec![semantic_block("A", 0)]));
    assert_eq!(runtime.state().snapshot().blocks[0].id, "A");
    assert_eq!(
        runtime.state().snapshot().blocks[0].publication_index,
        Some(0)
    );

    assert!(matches!(
        runtime.apply_snapshot(snapshot(
            2,
            vec![semantic_block("A", 0), semantic_block("B", 1)]
        )),
        SnapshotApplyOutcome::Applied { .. }
    ));
    assert!(matches!(
        runtime.apply_snapshot(snapshot(3, vec![semantic_block("A", 0)])),
        SnapshotApplyOutcome::Applied { .. }
    ));
    assert_eq!(runtime.state().snapshot().blocks[0].id, "A");
    for revision in [3, 2] {
        assert!(matches!(
            runtime.apply_snapshot(snapshot(revision, vec![])),
            SnapshotApplyOutcome::Ignored { .. }
        ));
        assert_eq!(runtime.state().snapshot().blocks[0].id, "A");
    }
    assert!(matches!(
        runtime.apply_snapshot(snapshot(4, vec![])),
        SnapshotApplyOutcome::Applied { .. }
    ));
    assert!(runtime.state().snapshot().blocks.is_empty());
    assert!(matches!(
        runtime.apply_snapshot(snapshot(3, vec![semantic_block("A", 0)])),
        SnapshotApplyOutcome::Ignored { .. }
    ));
    assert!(runtime.state().snapshot().blocks.is_empty());
}

#[test]
fn quiet_tail_profiles_have_exact_walls_and_opportunity_maxima() {
    for (profile, milliseconds, maximum) in [
        (QuietTailProfile::P05, 500, 5),
        (QuietTailProfile::P10, 1000, 10),
        (QuietTailProfile::P15, 1500, 15),
        (QuietTailProfile::P20, 2000, 20),
        (QuietTailProfile::NoRetry, 0, 0),
        (QuietTailProfile::OneRetry, 2000, 1),
    ] {
        assert_eq!(
            profile.scheduling_wall(),
            Duration::from_millis(milliseconds)
        );
        assert_eq!(profile.max_final_opportunities(), maximum);
    }
}

#[test]
fn quiet_tail_requires_the_cached_handoff_experiment() {
    assert_eq!(
        resolve_quiet_tail_profile(HandoffExperiment::Off, None).unwrap(),
        QuietTailProfile::NoRetry
    );
    assert_eq!(
        resolve_quiet_tail_profile(HandoffExperiment::Off, Some(std::ffi::OsStr::new("p05"))).unwrap(),
        QuietTailProfile::NoRetry
    );
    let experiment = HandoffExperiment::CachedFrameRehandoff;
    assert_eq!(
        resolve_quiet_tail_profile(experiment, None).unwrap(),
        QuietTailProfile::P05
    );
    for (value, profile) in [
        ("p05", QuietTailProfile::P05),
        ("p10", QuietTailProfile::P10),
        ("p15", QuietTailProfile::P15),
        ("p20", QuietTailProfile::P20),
        ("no_retry", QuietTailProfile::NoRetry),
        ("one_retry", QuietTailProfile::OneRetry),
    ] {
        assert_eq!(
            resolve_quiet_tail_profile(experiment, Some(std::ffi::OsStr::new(value))).unwrap(),
            profile
        );
    }
    let error = resolve_quiet_tail_profile(experiment, Some(std::ffi::OsStr::new("P20"))).unwrap_err();
    assert!(matches!(error, StartupError::Start(_)));
    assert!(!error.to_string().contains("P20"));
}

#[test]
fn handoff_experiment_environment_resolves_strictly_and_defaults_off() {
    assert_eq!(
        resolve_handoff_experiment(None).unwrap(),
        HandoffExperiment::Off
    );
    assert_eq!(
        resolve_handoff_experiment(Some(std::ffi::OsStr::new("off"))).unwrap(),
        HandoffExperiment::Off
    );
    assert_eq!(
        resolve_handoff_experiment(Some(std::ffi::OsStr::new("cached_frame_rehandoff"))).unwrap(),
        HandoffExperiment::CachedFrameRehandoff
    );
    let error =
        resolve_handoff_experiment(Some(std::ffi::OsStr::new("skip_identical_frame"))).unwrap_err();
    assert!(matches!(error, StartupError::Start(_)));
    assert!(!error.to_string().contains("skip_identical_frame"));
}

#[cfg(windows)]
#[test]
fn non_unicode_handoff_experiment_fails_without_value_disclosure() {
    use std::os::windows::ffi::OsStringExt;

    let value = std::ffi::OsString::from_wide(&[0xd800]);
    let error = resolve_handoff_experiment(Some(value.as_os_str())).unwrap_err();
    assert!(matches!(error, StartupError::Start(_)));
    assert_eq!(error.failure_reason(), "manifest_invalid");
    assert_eq!(
        error.to_string(),
        "start invalid: handoff experiment environment value is invalid"
    );
}
#[cfg(windows)]
#[test]
fn non_unicode_quiet_tail_environment_value_fails_without_value_disclosure() {
    use std::os::windows::ffi::OsStringExt;

    let value = std::ffi::OsString::from_wide(&[0xd800]);
    let error = resolve_quiet_tail_profile(
        HandoffExperiment::CachedFrameRehandoff,
        Some(value.as_os_str()),
    )
    .unwrap_err();
    assert!(matches!(error, StartupError::Start(_)));
    assert_eq!(error.failure_reason(), "manifest_invalid");
    assert_eq!(
        error.to_string(),
        "start invalid: quiet tail profile environment value is invalid"
    );
}

fn overlay_binary() -> &'static str {
    env!("CARGO_BIN_EXE_PuriPulyHeartOverlay")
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

fn spatial_calibration() -> OverlayPresentationCalibration {
    OverlayPresentationCalibration {
        anchor: "spatial_locked".to_string(),
        ..OverlayPresentationCalibration::default()
    }
}

fn presentation_snapshot(
    revision: u64,
    calibration: OverlayPresentationCalibration,
    blocks: Vec<OverlayPresentationBlock>,
) -> OverlayPresentationSnapshot {
    OverlayPresentationSnapshot {
        revision,
        calibration,
        blocks,
        native_fresh_render_generations: None,
        ..Default::default()
    }
}

fn semantic_spatial_block(id: &str, index: Option<u64>) -> OverlayPresentationBlock {
    let mut block = block(id, "self", id, "", true);
    if let Some(index) = index {
        block.publication_scope = Some("self-session".into());
        block.publication_generation = Some(7);
        block.publication_order = Some(5);
        block.publication_index = Some(index);
    }
    block
}

fn semantic_spatial_snapshot(
    revision: u64,
    blocks: Vec<OverlayPresentationBlock>,
    retired_index: Option<u64>,
) -> OverlayPresentationSnapshot {
    let mut snapshot = presentation_snapshot(revision, spatial_calibration(), blocks);
    if let Some(index) = retired_index {
        snapshot.semantic_retirement_frontiers = vec![SemanticRetirementFrontier {
            scope: "self-session".into(),
            generation: 7,
            order: 5,
            index,
        }];
    }
    snapshot
}

fn slot_block(
    id: &str,
    occupant_key: &str,
    appearance_seq: u64,
    channel: &str,
    primary_text: &str,
    secondary_text: &str,
    secondary_enabled: bool,
) -> OverlayPresentationBlock {
    OverlayPresentationBlock {
        id: id.to_string(),
        occupant_key: occupant_key.to_string(),
        appearance_seq,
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

fn active_self_block(id: &str, primary_text: &str) -> OverlayPresentationBlock {
    OverlayPresentationBlock {
        id: id.to_string(),
        occupant_key: id.to_string(),
        appearance_seq: 1,
        channel: "self".to_string(),
        block_variant: OverlayPresentationBlockVariant::ActiveSelf,
        primary_text: primary_text.to_string(),
        secondary_text: String::new(),
        secondary_enabled: true,
        primary_language: None,
        secondary_language: None,
        ..Default::default()
    }
}

#[derive(Default)]
struct SharedSubmitProgress {
    submits: AtomicUsize,
    text_submits: AtomicUsize,
}

async fn wait_for_test_progress(what: &str, mut observed: impl FnMut() -> bool) {
    let settled = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if observed() {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(settled.is_ok(), "submit progress timeout what={what}");
}

async fn wait_on_paused_clock(what: &str, mut observed: impl FnMut() -> bool) {
    let settled = tokio::time::timeout(Duration::from_secs(5), async {
        while !observed() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await;
    assert!(settled.is_ok(), "virtual progress timeout what={what}");
}

async fn run_through_window(
    window: Duration,
    run: impl Future<Output = Result<(), RuntimeFailure>>,
) {
    let started = Instant::now();
    run.await.unwrap();
    let ran = started.elapsed();
    assert!(ran >= window, "owner stopped after {ran:?} of {window:?}");
}

fn advance_paused_clock_within_call(duration: Duration) {
    assert!(tokio::time::advance(duration).now_or_never().is_none());
}

#[derive(Default)]
struct RecordingSubmitter {
    calls: usize,
    spatial_reanchor_calls: usize,
    spatial_reanchor_outcome: Option<SpatialReanchorOutcome>,
    calibration_anchors: Vec<String>,
    fail: bool,
    operations: Vec<&'static str>,
    submitted_blocks: Option<Vec<Vec<(String, String)>>>,
    visibility_changes: Vec<bool>,
    last_visible: Option<bool>,
    fail_show: bool,
    fail_hide: bool,
    progress: Option<Arc<SharedSubmitProgress>>,
}

impl RecordingSubmitter {
    fn failing() -> Self {
        Self {
            fail: true,
            ..Self::default()
        }
    }
}

impl OverlayFrameSubmitter for RecordingSubmitter {
    fn apply_calibration(
        &mut self,
        calibration: &OverlayPresentationCalibration,
    ) -> Result<(), OpenVrError> {
        self.calibration_anchors.push(calibration.anchor.clone());
        Ok(())
    }

    fn submit_frame(&mut self, frame: &RenderedFrame) -> Result<(), OpenVrError> {
        self.calls += 1;
        let operation = if frame.layout().visible_blocks.is_empty() {
            "submit:empty"
        } else {
            "submit:text"
        };
        self.operations.push(operation);
        if let Some(submitted_blocks) = &mut self.submitted_blocks {
            submitted_blocks.push(
                frame
                    .layout()
                    .visible_blocks
                    .iter()
                    .map(|block| {
                        (
                            block.id.clone(),
                            block
                                .primary_lines
                                .iter()
                                .map(|line| line.text.as_str())
                                .collect::<Vec<_>>()
                                .join("\n"),
                        )
                    })
                    .collect(),
            );
        }
        if let Some(progress) = &self.progress {
            progress.submits.fetch_add(1, Ordering::SeqCst);
            if operation == "submit:text" {
                progress.text_submits.fetch_add(1, Ordering::SeqCst);
            }
        }
        if self.fail {
            return Err(OpenVrError::Submit("submit failed".into()));
        }
        assert_eq!(frame.width(), 4096);
        Ok(())
    }

    fn reanchor_spatial_locked(&mut self) -> Result<SpatialReanchorOutcome, OpenVrError> {
        self.spatial_reanchor_calls += 1;
        self.operations.push("reanchor");
        Ok(self
            .spatial_reanchor_outcome
            .unwrap_or(SpatialReanchorOutcome::Applied))
    }

    fn set_overlay_visible(&mut self, visible: bool) -> Result<(), OpenVrError> {
        self.operations.push(if visible { "show" } else { "hide" });
        if (visible && self.fail_show) || (!visible && self.fail_hide) {
            return Err(OpenVrError::Submit("visibility failed".into()));
        }
        self.last_visible = Some(visible);
        self.visibility_changes.push(visible);
        Ok(())
    }
}

#[derive(Default)]
struct OwnedSubmitterState {
    operations: Mutex<Vec<&'static str>>,
    drops: AtomicUsize,
    first_texture_ptr: AtomicUsize,
    texture_pointer_mismatches: AtomicUsize,
    runtime_events: Mutex<VecDeque<OpenVrRuntimeEvent>>,
    runtime_event_batches: Mutex<Vec<(Instant, usize, Vec<OpenVrRuntimeEvent>)>>,
    empty_submitted_at: Mutex<Option<Instant>>,
    hide_requested_at: Mutex<Option<Instant>>,
}

struct OwnedSubmitterProbe {
    state: Arc<OwnedSubmitterState>,
    fail_submit: bool,
    fail_on_submission: Option<usize>,
    submit_delay: Duration,
}

impl OverlayFrameSubmitter for OwnedSubmitterProbe {
    fn submit_frame(&mut self, frame: &RenderedFrame) -> Result<(), OpenVrError> {
        if !self.submit_delay.is_zero() {
            advance_paused_clock_within_call(self.submit_delay);
        }
        let mut operations = self.state.operations.lock().unwrap();
        let submission = operations
            .iter()
            .filter(|operation| operation.starts_with("submit"))
            .count()
            + 1;
        operations.push(if frame.layout().visible_blocks.is_empty() {
            "submit:empty"
        } else {
            "submit:text"
        });
        let texture_ptr = frame.texture_ptr().unwrap() as usize;
        let first = self.state.first_texture_ptr.load(Ordering::SeqCst);
        if first == 0 {
            let _ = self.state.first_texture_ptr.compare_exchange(
                0,
                texture_ptr,
                Ordering::SeqCst,
                Ordering::SeqCst,
            );
        } else if first != texture_ptr {
            self.state
                .texture_pointer_mismatches
                .fetch_add(1, Ordering::SeqCst);
        }
        if self.fail_submit || self.fail_on_submission == Some(submission) {
            return Err(OpenVrError::Submit("owned submit failed".into()));
        }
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
}

struct PoseRecoverySubmitter {
    state: Arc<OwnedSubmitterState>,
    pose_available_at: Instant,
    visible: bool,
}

impl OverlayFrameSubmitter for PoseRecoverySubmitter {
    fn reanchor_spatial_locked(&mut self) -> Result<SpatialReanchorOutcome, OpenVrError> {
        self.state.operations.lock().unwrap().push("reanchor");
        Ok(if Instant::now() >= self.pose_available_at {
            SpatialReanchorOutcome::Applied
        } else {
            SpatialReanchorOutcome::PoseUnavailable
        })
    }

    fn submit_frame(&mut self, _frame: &RenderedFrame) -> Result<(), OpenVrError> {
        self.state.operations.lock().unwrap().push("submit:text");
        Ok(())
    }

    fn set_overlay_visible(&mut self, visible: bool) -> Result<(), OpenVrError> {
        self.state
            .operations
            .lock()
            .unwrap()
            .push(if visible { "show" } else { "hide" });
        self.visible = visible;
        Ok(())
    }

    fn observed_overlay_visible(&self) -> Option<bool> {
        Some(self.visible)
    }
}

struct CleanupFailureSubmitter {
    state: Arc<OwnedSubmitterState>,
    emit_fatal_event: bool,
    fatal_event_emitted: bool,
}

impl OverlayFrameSubmitter for CleanupFailureSubmitter {
    fn submit_frame(&mut self, _frame: &RenderedFrame) -> Result<(), OpenVrError> {
        self.state.operations.lock().unwrap().push("submit:text");
        Ok(())
    }

    fn set_overlay_visible(&mut self, visible: bool) -> Result<(), OpenVrError> {
        self.state
            .operations
            .lock()
            .unwrap()
            .push(if visible { "show" } else { "hide" });
        if visible {
            Ok(())
        } else {
            Err(OpenVrError::Submit("cleanup visibility failed".into()))
        }
    }

    fn poll_runtime_events(&mut self, _max_events: usize) -> Vec<OpenVrRuntimeEvent> {
        if self.emit_fatal_event
            && !self.fatal_event_emitted
            && self.state.operations.lock().unwrap().contains(&"show")
        {
            self.fatal_event_emitted = true;
            vec![OpenVrRuntimeEvent::ProcessQuit {
                source: OpenVrEventSource::System,
                pid: std::process::id(),
                old_pid: 0,
                forced: false,
                connection_lost: true,
            }]
        } else {
            Vec::new()
        }
    }
}

#[derive(Default)]
struct DivergingVisibilitySubmitter {
    operations: Vec<&'static str>,
    observed: Option<bool>,
}

impl OverlayFrameSubmitter for DivergingVisibilitySubmitter {
    fn submit_frame(&mut self, frame: &RenderedFrame) -> Result<(), OpenVrError> {
        self.operations
            .push(if frame.layout().visible_blocks.is_empty() {
                "submit:empty"
            } else {
                "submit:text"
            });
        Ok(())
    }

    fn set_overlay_visible(&mut self, visible: bool) -> Result<(), OpenVrError> {
        self.operations.push(if visible { "show" } else { "hide" });
        self.observed = Some(visible);
        Ok(())
    }

    fn observed_overlay_visible(&self) -> Option<bool> {
        self.observed
    }
}

struct OverlayHiddenSubmitter {
    state: Arc<OwnedSubmitterState>,
    shown: bool,
    hidden_emitted: bool,
}

impl OverlayFrameSubmitter for OverlayHiddenSubmitter {
    fn submit_frame(&mut self, frame: &RenderedFrame) -> Result<(), OpenVrError> {
        self.state
            .operations
            .lock()
            .unwrap()
            .push(if frame.layout().visible_blocks.is_empty() {
                "submit:empty"
            } else {
                "submit:text"
            });
        Ok(())
    }

    fn set_overlay_visible(&mut self, visible: bool) -> Result<(), OpenVrError> {
        self.state
            .operations
            .lock()
            .unwrap()
            .push(if visible { "show" } else { "hide" });
        if visible {
            self.shown = true;
        }
        Ok(())
    }

    fn poll_runtime_events(&mut self, _max_events: usize) -> Vec<OpenVrRuntimeEvent> {
        if self.shown && !self.hidden_emitted {
            self.hidden_emitted = true;
            vec![OpenVrRuntimeEvent::OverlayHidden]
        } else {
            Vec::new()
        }
    }
}

struct ObservedVisibilitySubmitter {
    state: Arc<OwnedSubmitterState>,
    observed: Option<bool>,
}

impl OverlayFrameSubmitter for ObservedVisibilitySubmitter {
    fn submit_frame(&mut self, frame: &RenderedFrame) -> Result<(), OpenVrError> {
        self.state
            .operations
            .lock()
            .unwrap()
            .push(if frame.layout().visible_blocks.is_empty() {
                "submit:empty"
            } else {
                "submit:text"
            });
        if frame.layout().visible_blocks.is_empty() {
            *self.state.empty_submitted_at.lock().unwrap() = Some(Instant::now());
        }
        Ok(())
    }

    fn set_overlay_visible(&mut self, visible: bool) -> Result<(), OpenVrError> {
        self.state
            .operations
            .lock()
            .unwrap()
            .push(if visible { "show" } else { "hide" });
        if !visible {
            self.state
                .hide_requested_at
                .lock()
                .unwrap()
                .get_or_insert_with(Instant::now);
        }
        self.observed = Some(visible);
        Ok(())
    }

    fn observed_overlay_visible(&self) -> Option<bool> {
        self.observed
    }

    fn poll_runtime_events(&mut self, max_events: usize) -> Vec<OpenVrRuntimeEvent> {
        let mut pending = self.state.runtime_events.lock().unwrap();
        let count = max_events.min(pending.len());
        let events = pending.drain(..count).collect::<Vec<_>>();
        if !events.is_empty() {
            self.state.runtime_event_batches.lock().unwrap().push((
                Instant::now(),
                max_events,
                events.clone(),
            ));
        }
        events
    }
}

struct DelayedVisibilitySubmitter {
    state: Arc<OwnedSubmitterState>,
    observed: Mutex<Option<bool>>,
    pending: Mutex<Option<(bool, Instant)>>,
    delay: Duration,
}

impl OverlayFrameSubmitter for DelayedVisibilitySubmitter {
    fn submit_frame(&mut self, frame: &RenderedFrame) -> Result<(), OpenVrError> {
        self.state
            .operations
            .lock()
            .unwrap()
            .push(if frame.layout().visible_blocks.is_empty() {
                "submit:empty"
            } else {
                "submit:text"
            });
        Ok(())
    }

    fn set_overlay_visible(&mut self, visible: bool) -> Result<(), OpenVrError> {
        self.state
            .operations
            .lock()
            .unwrap()
            .push(if visible { "show" } else { "hide" });
        *self.pending.lock().unwrap() = Some((visible, Instant::now() + self.delay));
        Ok(())
    }

    fn observed_overlay_visible(&self) -> Option<bool> {
        let ready = self
            .pending
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|(_, due)| Instant::now() >= *due);
        if ready {
            if let Some((visible, _)) = self.pending.lock().unwrap().take() {
                *self.observed.lock().unwrap() = Some(visible);
            }
        }
        *self.observed.lock().unwrap()
    }
}

impl Drop for OwnedSubmitterProbe {
    fn drop(&mut self) {
        self.state.drops.fetch_add(1, Ordering::SeqCst);
    }
}

struct DelayedSecondSubmitter {
    state: Arc<OwnedSubmitterState>,
    submissions: usize,
}

impl OverlayFrameSubmitter for DelayedSecondSubmitter {
    fn submit_frame(&mut self, frame: &RenderedFrame) -> Result<(), OpenVrError> {
        self.submissions += 1;
        if self.submissions == 2 {
            advance_paused_clock_within_call(Duration::from_millis(150));
        }
        self.state
            .operations
            .lock()
            .unwrap()
            .push(if frame.layout().visible_blocks.is_empty() {
                "submit:empty"
            } else {
                "submit:text"
            });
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
}

fn test_logger() -> OverlayLogger {
    OverlayLogger::from_streams(Box::new(std::io::sink()), Box::new(std::io::sink()))
}

struct WriterStream {
    _open: mpsc::Sender<()>,
}

impl Write for WriterStream {
    fn write(&mut self, line: &[u8]) -> std::io::Result<usize> {
        Ok(line.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn observed_logger() -> (OverlayLogger, mpsc::Receiver<()>) {
    let (_open, ended) = mpsc::channel();
    let logger =
        OverlayLogger::from_streams(Box::new(WriterStream { _open }), Box::new(std::io::sink()));
    (logger, ended)
}

fn assert_writer_ends(logger: OverlayLogger, ended: mpsc::Receiver<()>) {
    drop(logger);
    assert_eq!(
        ended.recv_timeout(Duration::from_secs(5)),
        Err(mpsc::RecvTimeoutError::Disconnected)
    );
}

#[tokio::test]
async fn spatial_locked_reanchors_only_for_unseen_drawable_turn_ids() {
    let (mut pipe, _parent) = connection();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let mut runtime = OverlayRuntime::new(presentation_snapshot(
        1,
        spatial_calibration(),
        vec![block("self:A", "self", "A", "", true)],
    ));
    let mut submitter = RecordingSubmitter::default();

    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 1);

    let mut same_a = block("self:A", "self", "A streaming", "translated", true);
    same_a.block_variant = OverlayPresentationBlockVariant::ActiveSelf;
    runtime.apply_snapshot(presentation_snapshot(
        2,
        spatial_calibration(),
        vec![same_a],
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();

    let refreshed_a = block("self:A", "self", "A final", "translated final", true);
    runtime.apply_snapshot(presentation_snapshot(
        3,
        spatial_calibration(),
        vec![refreshed_a.clone()],
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert!(runtime.request_native_presentation_retry());
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 1);

    runtime.apply_snapshot(presentation_snapshot(4, spatial_calibration(), vec![]));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    runtime.apply_snapshot(presentation_snapshot(
        5,
        spatial_calibration(),
        vec![refreshed_a.clone()],
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 1);

    runtime.apply_snapshot(presentation_snapshot(
        6,
        spatial_calibration(),
        vec![refreshed_a, block("peer:B", "peer", "B", "", true)],
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 2);

    runtime.apply_snapshot(presentation_snapshot(
        7,
        spatial_calibration(),
        vec![block("peer:B", "peer", "B", "", true)],
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 2);

    runtime.apply_snapshot(presentation_snapshot(
        8,
        spatial_calibration(),
        vec![
            block("peer:B", "peer", "B", "", true),
            block("self:C", "self", "C", "", true),
        ],
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 3);

    runtime.apply_snapshot(presentation_snapshot(
        9,
        spatial_calibration(),
        vec![
            block("self:D", "self", "D", "", true),
            block("peer:E", "peer", "E", "", true),
        ],
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 4);

    assert!(matches!(
        runtime.apply_snapshot(presentation_snapshot(
            8,
            spatial_calibration(),
            vec![block("self:F", "self", "F", "", true)],
        )),
        SnapshotApplyOutcome::Ignored { .. }
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 4);
    for (index, operation) in submitter.operations.iter().enumerate() {
        if *operation == "reanchor" {
            assert_eq!(submitter.operations.get(index + 1), Some(&"submit:text"));
        }
    }

}

#[tokio::test]
async fn spatial_current_lower_index_survives_later_child_retirement_without_reanchor() {
    let (mut pipe, _parent) = connection();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let mut runtime = OverlayRuntime::new(semantic_spatial_snapshot(
        1,
        vec![semantic_spatial_block("A", None)],
        None,
    ));
    let mut submitter = RecordingSubmitter::default();
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 1);
    runtime.apply_snapshot(semantic_spatial_snapshot(
        2,
        vec![
            semantic_spatial_block("A", None),
            semantic_spatial_block("B", Some(1)),
        ],
        None,
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 2);
    runtime.apply_snapshot(semantic_spatial_snapshot(
        3,
        vec![
            semantic_spatial_block("A", Some(0)),
            semantic_spatial_block("B", Some(1)),
        ],
        None,
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 2);
    runtime.apply_snapshot(semantic_spatial_snapshot(
        4,
        vec![semantic_spatial_block("A", Some(0))],
        Some(1),
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(runtime.state().snapshot().blocks[0].id, "A");
    assert_eq!(submitter.spatial_reanchor_calls, 2);
}

#[tokio::test]
async fn spatial_hydrated_identity_reanchors_only_after_eligible_absent_gc() {
    let (mut pipe, _parent) = connection();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let mut runtime = OverlayRuntime::new(semantic_spatial_snapshot(
        1,
        vec![semantic_spatial_block("A", None)],
        None,
    ));
    let mut submitter = RecordingSubmitter::default();
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    for (revision, blocks, frontier) in [
        (2, vec![semantic_spatial_block("A", Some(0))], None),
        (3, vec![semantic_spatial_block("A", None)], None),
        (4, vec![], None),
        (5, vec![semantic_spatial_block("A", Some(0))], None),
    ] {
        runtime.apply_snapshot(semantic_spatial_snapshot(revision, blocks, frontier));
        runtime
            .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
            .await
            .unwrap();
        assert_eq!(submitter.spatial_reanchor_calls, 1);
    }
    for (revision, generation, order) in [(6, 8, 5), (8, 7, 4)] {
        let mut wrong_frontier = semantic_spatial_snapshot(revision, vec![], Some(0));
        wrong_frontier.semantic_retirement_frontiers[0].generation = generation;
        wrong_frontier.semantic_retirement_frontiers[0].order = order;
        runtime.apply_snapshot(wrong_frontier);
        runtime.apply_snapshot(semantic_spatial_snapshot(
            revision + 1,
            vec![semantic_spatial_block("A", Some(0))],
            None,
        ));
        runtime
            .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
            .await
            .unwrap();
        assert_eq!(submitter.spatial_reanchor_calls, 1);
    }
    runtime.apply_snapshot(semantic_spatial_snapshot(10, vec![], Some(0)));
    runtime.apply_snapshot(semantic_spatial_snapshot(
        11,
        vec![semantic_spatial_block("A", Some(0))],
        Some(0),
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 2);
}

#[tokio::test]
async fn spatial_child_zero_retirement_preserves_child_one_history() {
    let (mut pipe, _parent) = connection();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let mut runtime = OverlayRuntime::new(semantic_spatial_snapshot(
        1,
        vec![
            semantic_spatial_block("A", Some(0)),
            semantic_spatial_block("B", Some(1)),
        ],
        None,
    ));
    let mut submitter = RecordingSubmitter::default();
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    for (revision, blocks) in [
        (2, vec![semantic_spatial_block("B", Some(1))]),
        (3, vec![]),
        (4, vec![semantic_spatial_block("B", Some(1))]),
    ] {
        runtime.apply_snapshot(semantic_spatial_snapshot(revision, blocks, Some(0)));
        runtime
            .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
            .await
            .unwrap();
        assert_eq!(submitter.spatial_reanchor_calls, 1);
    }
    runtime.apply_snapshot(semantic_spatial_snapshot(
        5,
        vec![
            semantic_spatial_block("A", Some(0)),
            semantic_spatial_block("B", Some(1)),
        ],
        Some(0),
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 2);
}

#[tokio::test]
async fn spatial_history_capacity_reopens_only_for_reclaimable_known_identity() {
    let (mut pipe, _parent) = connection();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let mut known = OverlayRuntime::new(semantic_spatial_snapshot(
        1,
        vec![semantic_spatial_block("known:0", Some(0))],
        None,
    ));
    let mut submitter = RecordingSubmitter::default();
    known
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    for index in 1..64 {
        known.apply_snapshot(semantic_spatial_snapshot(
            index + 1,
            vec![semantic_spatial_block(
                &format!("known:{index}"),
                Some(index),
            )],
            None,
        ));
    }
    known
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 2);
    known.apply_snapshot(semantic_spatial_snapshot(
        65,
        vec![semantic_spatial_block("known:64", Some(64))],
        None,
    ));
    known
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 2);
    known.apply_snapshot(semantic_spatial_snapshot(
        66,
        vec![semantic_spatial_block("known:64", Some(64))],
        Some(0),
    ));
    known
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 3);

    let mut unknown = OverlayRuntime::new(semantic_spatial_snapshot(
        1,
        vec![semantic_spatial_block("unknown:0", None)],
        None,
    ));
    let mut unknown_submitter = RecordingSubmitter::default();
    unknown
        .submit_frame_if_needed(&renderer, &mut unknown_submitter, &mut pipe, &logger)
        .await
        .unwrap();
    for index in 1..64 {
        unknown.apply_snapshot(semantic_spatial_snapshot(
            index + 1,
            vec![semantic_spatial_block(&format!("unknown:{index}"), None)],
            None,
        ));
    }
    unknown
        .submit_frame_if_needed(&renderer, &mut unknown_submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(unknown_submitter.spatial_reanchor_calls, 2);
    unknown.apply_snapshot(semantic_spatial_snapshot(
        65,
        vec![semantic_spatial_block("unknown:64", None)],
        Some(64),
    ));
    unknown
        .submit_frame_if_needed(&renderer, &mut unknown_submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(unknown_submitter.spatial_reanchor_calls, 2);
}

#[tokio::test]
async fn spatial_mode_and_placement_calibration_transitions_request_once() {
    let (mut pipe, _parent) = connection();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let visible_a = vec![block("self:A", "self", "A", "", true)];
    let mut runtime = OverlayRuntime::new(presentation_snapshot(
        1,
        OverlayPresentationCalibration::default(),
        visible_a.clone(),
    ));
    let mut submitter = RecordingSubmitter::default();

    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 0);

    runtime.apply_snapshot(presentation_snapshot(
        2,
        spatial_calibration(),
        visible_a.clone(),
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 1);

    let mut presentation_only = spatial_calibration();
    presentation_only.background_alpha = 0.2;
    presentation_only.text_scale = 1.25;
    runtime.apply_snapshot(presentation_snapshot(
        3,
        presentation_only.clone(),
        vec![block("self:A", "self", "A updated", "", true)],
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 1);

    presentation_only.offset_x = 0.25;
    runtime.apply_snapshot(presentation_snapshot(
        4,
        presentation_only,
        visible_a.clone(),
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 2);

    let mut offset_y_changed = spatial_calibration();
    offset_y_changed.offset_x = 0.25;
    offset_y_changed.offset_y = -0.5;
    runtime.apply_snapshot(presentation_snapshot(
        5,
        offset_y_changed.clone(),
        visible_a.clone(),
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 3);

    offset_y_changed.distance = 1.75;
    runtime.apply_snapshot(presentation_snapshot(
        6,
        offset_y_changed,
        visible_a.clone(),
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 4);

    runtime.apply_snapshot(presentation_snapshot(
        7,
        OverlayPresentationCalibration::default(),
        visible_a.clone(),
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 4);
    assert_eq!(submitter.calibration_anchors.last().unwrap(), "head_locked");

    runtime.apply_snapshot(presentation_snapshot(8, spatial_calibration(), vec![]));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 4);
    runtime.apply_snapshot(presentation_snapshot(9, spatial_calibration(), visible_a));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 5);

}

#[tokio::test]
async fn unavailable_spatial_pose_defers_handoff_and_retries_same_occupant() {
    let (mut pipe, _parent) = connection();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let mut runtime = OverlayRuntime::new(presentation_snapshot(
        1,
        spatial_calibration(),
        vec![block("self:A", "self", "A", "", true)],
    ));
    let mut submitter = RecordingSubmitter {
        spatial_reanchor_outcome: Some(SpatialReanchorOutcome::PoseUnavailable),
        ..RecordingSubmitter::default()
    };

    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.operations, ["reanchor"]);
    assert_eq!(submitter.calls, 0);
    assert_eq!(submitter.spatial_reanchor_calls, 1);

    submitter.spatial_reanchor_outcome = Some(SpatialReanchorOutcome::Applied);
    assert!(runtime.request_native_presentation_retry());
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(
        submitter.operations,
        ["reanchor", "reanchor", "submit:text", "show"]
    );
    assert_eq!(submitter.calls, 1);
    assert_eq!(submitter.spatial_reanchor_calls, 2);

    runtime.apply_snapshot(presentation_snapshot(
        2,
        spatial_calibration(),
        vec![block("self:A", "self", "A refresh", "", true)],
    ));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.calls, 2);
    assert_eq!(submitter.spatial_reanchor_calls, 2);

}

#[tokio::test]
async fn pending_spatial_reanchor_skips_empty_frame_and_applies_on_drawable_reappearance() {
    let (mut pipe, _parent) = connection();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let visible_a = vec![block("self:A", "self", "A", "", true)];
    let mut runtime = OverlayRuntime::new(presentation_snapshot(
        1,
        spatial_calibration(),
        visible_a.clone(),
    ));
    let mut submitter = RecordingSubmitter::default();

    runtime.apply_snapshot(presentation_snapshot(2, spatial_calibration(), vec![]));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 0);
    assert_eq!(submitter.operations, vec!["submit:empty"]);

    runtime.apply_snapshot(presentation_snapshot(3, spatial_calibration(), visible_a));
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.spatial_reanchor_calls, 1);
    assert_eq!(
        submitter.operations,
        vec!["submit:empty", "reanchor", "submit:text", "show"]
    );

}

#[tokio::test]
async fn spatial_reanchor_is_deferred_until_latest_gpu_ready_frame_after_preemption() {
    let (mut pipe, mut parent) = connection();
    let readiness_started = Arc::new(tokio::sync::Notify::new());
    let core_readiness_started = readiness_started.clone();
    let submit_progress = Arc::new(SharedSubmitProgress::default());
    let core_progress = submit_progress.clone();
    let core = tokio::spawn(async move {
        let first = presentation_snapshot(
            1,
            spatial_calibration(),
            vec![block("self:A", "self", "A", "", true)],
        );
        parent.show(first).await;
        parent.ready().await;
        let second = presentation_snapshot(
            2,
            spatial_calibration(),
            vec![
                block("self:A", "self", "A", "", true),
                block("peer:B", "peer", "B", "", true),
            ],
        );
        parent.show(second).await;
        core_readiness_started.notified().await;
        let third = presentation_snapshot(
            3,
            spatial_calibration(),
            vec![
                block("peer:B", "peer", "B", "", true),
                block("self:C", "self", "C", "", true),
            ],
        );
        parent.show(third).await;
        wait_for_test_progress("spatial-preemption-second-submit", || {
            core_progress.submits.load(Ordering::SeqCst) >= 2
        })
        .await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    renderer.set_test_readiness_pending_yields_on_call(2, usize::MAX);
    renderer.set_test_readiness_started_notify_on_call(2, readiness_started);
    let logger = test_logger();
    let mut runtime = OverlayRuntime::new(snapshot);
    let mut submitter = RecordingSubmitter::default();
    submitter.progress = Some(submit_progress);

    runtime
        .submit_initial_frame_message_aware(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();

    tokio::time::timeout(
        Duration::from_secs(3),
        runtime.run_event_loop(&mut pipe, &renderer, &mut submitter, &logger),
    )
    .await
    .unwrap()
    .unwrap();

    assert_eq!(submitter.spatial_reanchor_calls, 2);
    assert_eq!(submitter.calls, 2);
    assert_eq!(
        submitter.operations,
        vec!["reanchor", "submit:text", "show", "reanchor", "submit:text"]
    );
    assert_eq!(runtime.state().snapshot().revision, 3);
    core.await.unwrap();
}

#[tokio::test]
async fn event_loop_cancels_stale_readiness_submits_latest_then_handles_shutdown() {
    let (mut pipe, mut parent) = connection();
    let submit_progress = Arc::new(SharedSubmitProgress::default());
    let core_progress = submit_progress.clone();
    let readiness_started = Arc::new(tokio::sync::Notify::new());
    let core_readiness_started = readiness_started.clone();
    let core = tokio::spawn(async move {
        for revision in [0, 1, 2] {
            if revision == 2 {
                tokio::time::timeout(Duration::from_secs(5), core_readiness_started.notified())
                    .await
                    .expect("revision 1 never entered producer readiness");
            }
            let snapshot = presentation_snapshot(
                revision,
                OverlayPresentationCalibration::default(),
                if revision == 0 {
                    vec![]
                } else {
                    vec![block(
                        "self:cancel",
                        "self",
                        &format!("synthetic-{revision}"),
                        "",
                        true,
                    )]
                },
            );
            parent.show(snapshot).await;
        }
        wait_for_test_progress("stale-readiness-latest-submit", || {
            core_progress.submits.load(Ordering::SeqCst) >= 1
        })
        .await;
        parent.ready().await;
    });
    let initial_snapshot = pipe.first_scene().await.unwrap().unwrap();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    renderer.set_test_readiness_pending_yields_on_call(1, usize::MAX);
    renderer.set_test_readiness_started_notify_on_call(1, readiness_started);
    let logger = test_logger();
    let mut runtime = OverlayRuntime::new(initial_snapshot);
    let mut submitter = RecordingSubmitter {
        progress: Some(submit_progress),
        submitted_blocks: Some(Vec::new()),
        ..Default::default()
    };

    tokio::time::timeout(
        Duration::from_secs(1),
        runtime.run_event_loop(&mut pipe, &renderer, &mut submitter, &logger),
    )
    .await
    .unwrap()
    .unwrap();

    core.await.unwrap();
    assert_eq!(submitter.calls, 1);
    assert_eq!(
        submitter.submitted_blocks.unwrap(),
        vec![vec![("self:cancel".to_string(), "synthetic-2".to_string())]],
        "only the latest scene may reach the submit boundary after readiness cancellation"
    );
    assert_eq!(submitter.operations.first(), Some(&"submit:text"));
    assert!(runtime.is_stopped());
    assert!(runtime.presentation_diagnostics().records().is_empty());
}

#[tokio::test]
async fn initial_readiness_processes_new_snapshot_before_submit_and_ready() {
    let (mut pipe, mut parent) = connection();
    let latest = block("self:initial-latest", "self", "latest", "", true);
    parent.show(scene(1, vec![latest])).await;
    let renderer = CaptionRenderer::new_for_test().unwrap();
    renderer.set_test_readiness_pending_yields(10_000);
    let logger = test_logger();
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
    let mut submitter = RecordingSubmitter::default();

    runtime
        .submit_initial_frame_message_aware(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();

    assert_eq!(submitter.calls, 1);
    assert_eq!(runtime.state().snapshot().revision, 1);
    assert!(runtime.ready_sent());
    assert_eq!(parent.said(), [json!({"type": "ready"})]);
}

#[tokio::test]
async fn a_readiness_that_never_comes_times_out_without_submission() {
    let (mut pipe, _parent) = connection();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    renderer.set_test_readiness_pending_yields(1_000_000);
    let logger = test_logger();
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
    let mut submitter = RecordingSubmitter::default();
    let started = std::time::Instant::now();

    let failure = runtime
        .submit_initial_frame_message_aware(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap_err();

    assert_eq!(failure, RuntimeFailure::ReadinessTimedOut);
    assert!(started.elapsed() < Duration::from_millis(200));
    assert_eq!(submitter.calls, 0);
    assert_eq!(
        runtime
            .presentation_diagnostics()
            .records()
            .back()
            .unwrap()
            .outcome,
        PresentationOutcome::TimedOut
    );
}

#[tokio::test]
async fn a_closed_pipe_preempts_before_submission() {
    let (mut pipe, parent) = connection();
    drop(parent);
    let renderer = CaptionRenderer::new_for_test().unwrap();
    renderer.set_test_readiness_pending_yields(1_000_000);
    let logger = test_logger();
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
    let mut submitter = RecordingSubmitter::default();

    runtime
        .submit_initial_frame_message_aware(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();

    assert!(runtime.is_stopped());
    assert_eq!(submitter.calls, 0);
    assert!(!runtime.ready_sent());
}
#[tokio::test]
async fn forced_readiness_terminal_failures_never_submit_and_are_typed() {
    for (outcome, expected_failure, expected_diagnostic) in [
        (
            ReadinessOutcome::TimedOut,
            RuntimeFailure::ReadinessTimedOut,
            PresentationOutcome::TimedOut,
        ),
        (
            ReadinessOutcome::Cancelled,
            RuntimeFailure::ReadinessCancelled,
            PresentationOutcome::Cancelled,
        ),
        (
            ReadinessOutcome::Failed,
            RuntimeFailure::ReadinessFailed,
            PresentationOutcome::Failure,
        ),
        (
            ReadinessOutcome::NativeFailed(NativeFailure::new("gpu_query_poll", Some(-2005270523))),
            RuntimeFailure::ReadinessNative(NativeFailure::new(
                "gpu_query_poll",
                Some(-2005270523),
            )),
            PresentationOutcome::Failure,
        ),
    ] {
        let renderer = CaptionRenderer::new_for_test().unwrap();
        renderer.set_test_readiness_terminal_outcome(outcome);
        let logger = test_logger();
        let (mut pipe, _parent) = connection();
        let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
        let mut submitter = RecordingSubmitter::default();

        let failure = runtime
            .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
            .await
            .unwrap_err();

        assert_eq!(failure, expected_failure);
        assert_eq!(submitter.calls, 0);
        let records = runtime.presentation_diagnostics().records();
        assert_eq!(
            records.back().unwrap().stage,
            PresentationStage::ReadinessObserved
        );
        assert_eq!(records.back().unwrap().outcome, expected_diagnostic);
        assert!(!records
            .iter()
            .any(|record| record.stage == PresentationStage::SubmissionAttempted));
    }
}

#[test]
fn readiness_failures_expose_typed_parent_failure_reasons() {
    for (failure, reason) in [
        (RuntimeFailure::ReadinessTimedOut, "gpu_readiness_late"),
        (
            RuntimeFailure::ReadinessCancelled,
            "gpu_readiness_cancelled",
        ),
        (RuntimeFailure::ReadinessFailed, "gpu_query_failed"),
        (RuntimeFailure::ReadinessStalled, "gpu_stalled"),
        (
            RuntimeFailure::ReadinessNative(NativeFailure::new("gpu_query_create", Some(-1))),
            "gpu_query_failed",
        ),
    ] {
        assert_eq!(failure.failure_reason(), reason);
    }
}

#[test]
fn runtime_returns_standardized_startup_failure_codes_before_ready() {
    assert_eq!(StartupError::ContractMismatch("bad".into()).exit_code(), 10);
    assert_eq!(StartupError::SteamVrNotInstalled.exit_code(), 20);
    assert_eq!(StartupError::SteamVrNotRunning.exit_code(), 20);
    assert_eq!(StartupError::HmdNotFound.exit_code(), 20);
    assert_eq!(
        StartupError::OpenVrInit(NativeFailure::new("openvr_init", Some(301))).exit_code(),
        20
    );
    assert_eq!(
        StartupError::RendererInit(NativeFailure::new("renderer_init", Some(-1))).exit_code(),
        21
    );
    assert_eq!(StartupError::ReadinessCancelled.exit_code(), 21);
    assert_eq!(StartupError::ReadinessFailed.exit_code(), 21);
    assert_eq!(StartupError::ReadinessStalled.exit_code(), 21);
}

#[test]
fn runtime_exposes_specific_preflight_failure_reasons() {
    assert_eq!(
        StartupError::SteamVrNotInstalled.failure_reason(),
        "steamvr_not_installed"
    );
    assert_eq!(
        StartupError::SteamVrNotRunning.failure_reason(),
        "steamvr_not_running"
    );
    assert_eq!(StartupError::HmdNotFound.failure_reason(), "hmd_not_found");
}

#[tokio::test]
async fn runtime_rejects_submission_after_stop_without_new_work() {
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let (mut pipe, _parent) = connection();
    let mut submitter = RecordingSubmitter::default();

    let logger = test_logger();
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
    runtime.shutdown_presentation();

    let error = runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap_err();

    assert_eq!(error, RuntimeFailure::Stopped);
    assert_eq!(submitter.calls, 0);
    assert!(runtime.presentation_diagnostics().records().is_empty());
}

#[tokio::test]
async fn runtime_emits_overlay_ready_only_after_first_texture_submit() {
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let (mut pipe, mut parent) = connection();
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
    let mut submitter = RecordingSubmitter::default();

    assert!(!runtime.ready_sent());

    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();

    assert_eq!(submitter.calls, 1);
    assert!(runtime.ready_sent());
    assert!(parent.said().contains(&json!({"type": "ready"})));
}

#[tokio::test]
async fn runtime_correlates_allowlisted_presentation_stages_without_payload_data() {
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let (mut pipe, _parent) = connection();
    let unsafe_block = block(
        "raw-user-identifier",
        "peer",
        "private caption transcript",
        "private translation payload",
        true,
    );
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
        revision: 934,
        calibration: OverlayPresentationCalibration::default(),
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        blocks: vec![unsafe_block],
        ..Default::default()
    });
    let mut submitter = RecordingSubmitter::default();

    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();

    let records = runtime.presentation_diagnostics().records();
    assert_eq!(records.len(), 6);
    assert_eq!(
        records
            .iter()
            .map(|record| record.stage)
            .collect::<Vec<_>>(),
        vec![
            PresentationStage::LogicalRevisionAccepted,
            PresentationStage::RenderReturned,
            PresentationStage::ReadinessObserved,
            PresentationStage::SubmissionAttempted,
            PresentationStage::SubmissionReturned,
            PresentationStage::VisibilityRequested,
        ]
    );
    assert_eq!(records[2].outcome, PresentationOutcome::Ready);
    assert_eq!(records[4].outcome, PresentationOutcome::Success);
    assert_eq!(records[1].scene_generation, 934);
    assert_eq!(records[1].logical_causes.len(), 1);
    assert_eq!(
        records[1].logical_causes[0].kind,
        puripuly_heart_overlay::PresentationCauseKind::Startup
    );
    assert!(records[1].cpu_prepare_us.is_some());
    assert!(records[1].cpu_render_us.is_some());
    assert!(records[2].readiness_us.is_some());
    assert!(records[4].submission_return_us.is_some());
    assert_eq!(records[4].retry_profile, "no_retry");
    assert!(!records[4].candidate_build_identity.is_empty());
    assert!(records[4].candidate_build_identity.len() <= 64);
    assert!(records
        .iter()
        .all(|record| record.strategy == PresentationStrategy::BoundedGpuCompletion));
    assert!(records
        .iter()
        .all(|record| record.backend != PresentationBackend::D3d11Warp));
    assert!(records
        .iter()
        .all(|record| record.renderer_adapter_identity != AdapterIdentity::NotObservedStageOne));
    assert_eq!(records[5].desired_visible, Some(true));
    assert_eq!(records[5].observed_runtime_visible, None);
    assert!(records
        .iter()
        .skip(1)
        .all(|record| record.logical_revision == records[0].logical_revision));
    assert!(records
        .iter()
        .skip(1)
        .all(|record| record.render_generation == Some(1)));
    let serialized = serde_json::to_string(records).unwrap();
    for prohibited in [
        "raw-user-identifier",
        "private caption transcript",
        "private translation payload",
    ] {
        assert!(!serialized.contains(prohibited));
    }
    assert!(serialized.contains("physical_hmd_visibility\":\"not_observable"));

}

#[tokio::test]
async fn runtime_caption_blocks_keep_channel_metadata_for_color_only_rendering() {
    let runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        revision: 3,
        calibration: OverlayPresentationCalibration::default(),
        blocks: vec![
            block("self:1", "self", "hello", "안녕", true),
            block("peer:2", "peer", "세상", "world", false),
        ],
        ..Default::default()
    });

    let blocks = runtime.caption_blocks();
    let channels = blocks
        .iter()
        .map(|block| {
            (
                block.id.as_str(),
                (
                    block.channel,
                    block.primary_text.as_str(),
                    block.secondary_enabled,
                ),
            )
        })
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(
        channels.get("self:1"),
        Some(&(Some(CaptionChannel::SelfChannel), "hello", true))
    );
    assert_eq!(
        channels.get("peer:2"),
        Some(&(Some(CaptionChannel::PeerChannel), "세상", false))
    );
}

#[test]
fn runtime_caption_fitting_survives_promotion_and_resets_for_reused_slot_identity() {
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let primary_text = "한".repeat(200);
    let secondary_text = "원".repeat(200);
    let mut occupant = slot_block(
        "self:active",
        "self:turn",
        1,
        "self",
        &primary_text,
        &secondary_text,
        true,
    );
    occupant.block_variant = OverlayPresentationBlockVariant::ActiveSelf;
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
        revision: 1,
        blocks: vec![occupant.clone()],
        ..Default::default()
    });
    let initial = renderer.render_blocks(runtime.caption_blocks()).unwrap();
    let shrunk_primary = initial.layout().visible_blocks[0].primary_lines[0].font_size_px;
    let shrunk_secondary = initial.layout().visible_blocks[0]
        .secondary_line
        .as_ref()
        .unwrap()
        .font_size_px;
    assert!((shrunk_primary - 132.0 * 0.8).abs() < 0.01);
    assert!((shrunk_secondary - 81.84 * 0.8).abs() < 0.01);
    assert_eq!(
        runtime.state().snapshot().blocks[0].primary_text,
        primary_text
    );
    assert_eq!(
        runtime.state().snapshot().blocks[0].secondary_text,
        secondary_text
    );

    occupant.id = "self:finalized".into();
    occupant.block_variant = OverlayPresentationBlockVariant::Finalized;
    occupant.primary_text = "short primary".into();
    occupant.secondary_text = "short secondary".into();
    runtime.apply_snapshot(OverlayPresentationSnapshot {
        revision: 2,
        blocks: vec![occupant.clone()],
        ..Default::default()
    });
    let promoted = renderer.render_blocks(runtime.caption_blocks()).unwrap();
    assert_eq!(
        promoted.layout().visible_blocks[0].primary_lines[0].font_size_px,
        shrunk_primary
    );
    assert_eq!(
        promoted.layout().visible_blocks[0]
            .secondary_line
            .as_ref()
            .unwrap()
            .font_size_px,
        shrunk_secondary,
    );

    runtime.apply_snapshot(OverlayPresentationSnapshot {
        revision: 3,
        ..Default::default()
    });
    runtime.apply_snapshot(OverlayPresentationSnapshot {
        revision: 4,
        blocks: vec![occupant],
        ..Default::default()
    });
    let reoccupied = renderer.render_blocks(runtime.caption_blocks()).unwrap();
    assert!(
        (reoccupied.layout().visible_blocks[0].primary_lines[0].font_size_px - 132.0).abs() < 0.01
    );
    assert!(
        (reoccupied.layout().visible_blocks[0]
            .secondary_line
            .as_ref()
            .unwrap()
            .font_size_px
            - 81.84)
            .abs()
            < 0.01
    );
}

#[test]
fn style_only_snapshot_repaints_same_text_without_reassigning_slot() {
    let mut original = slot_block(
        "peer:color",
        "peer:color",
        1,
        "peer",
        "HELLO",
        "WORLD",
        true,
    );
    original.speaker_style = Some("gold".into());
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
        revision: 1,
        blocks: vec![original.clone()],
        ..Default::default()
    });
    let initial = runtime.caption_blocks()[0].clone();
    assert_eq!(initial.channel, Some(CaptionChannel::PeerChannel));
    assert_eq!(initial.speaker_style, SpeakerStyle::Gold);
    let original_slot = runtime.state().scene().slots()[0].as_ref().unwrap().clone();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let initial_layout = renderer.render_blocks(vec![initial]).unwrap();
    runtime.clear_redraw_flag();

    original.speaker_style = Some("cyan".into());
    let outcome = runtime.apply_snapshot(OverlayPresentationSnapshot {
        revision: 2,
        blocks: vec![original.clone()],
        ..Default::default()
    });
    assert!(matches!(
        outcome,
        SnapshotApplyOutcome::Applied {
            visual_changed: true,
            redraw_requested: true,
            ..
        }
    ));
    let updated_slot = runtime.state().scene().slots()[0].as_ref().unwrap();
    assert_eq!(updated_slot.slot_index, original_slot.slot_index);
    assert_eq!(
        updated_slot.slot_entry_order,
        original_slot.slot_entry_order
    );
    assert_eq!(updated_slot.occupant_key, original_slot.occupant_key);
    let updated = runtime.caption_blocks()[0].clone();
    assert_eq!(updated.channel, Some(CaptionChannel::PeerChannel));
    assert_eq!(updated.speaker_style, SpeakerStyle::Cyan);
    let updated_layout = renderer.render_blocks(vec![updated.clone()]).unwrap();
    assert_ne!(
        initial_layout.layout().visible_blocks[0].speaker_style,
        updated_layout.layout().visible_blocks[0].speaker_style,
    );
    assert_eq!(
        updated_layout.layout().visible_blocks[0]
            .secondary_line
            .as_ref()
            .unwrap()
            .text,
        "WORLD"
    );

    runtime.clear_redraw_flag();
    let replay = runtime.apply_snapshot(OverlayPresentationSnapshot {
        revision: 3,
        blocks: vec![original.clone()],
        ..Default::default()
    });
    assert!(matches!(
        replay,
        SnapshotApplyOutcome::Applied {
            visual_changed: false,
            ..
        }
    ));
    assert_eq!(
        runtime.caption_blocks()[0].speaker_style,
        SpeakerStyle::Cyan
    );

    original.speaker_style = Some("not-supported".into());
    runtime.apply_snapshot(OverlayPresentationSnapshot {
        revision: 4,
        blocks: vec![original],
        ..Default::default()
    });
    assert_eq!(
        runtime.caption_blocks()[0].speaker_style,
        SpeakerStyle::Gray
    );
}

fn overflow_pair_snapshot(revision: u64, speaker_divider: bool) -> OverlayPresentationSnapshot {
    let mut upper = slot_block("peer:e", "peer:e", 1, "peer", "EEEE", "eeee", true);
    upper.speaker_style = Some("gray".into());
    let mut lower = slot_block("peer:f", "peer:f", 2, "peer", "FFFF", "ffff", true);
    lower.speaker_style = Some("gray".into());
    OverlayPresentationSnapshot {
        revision,
        blocks: vec![upper, lower],
        speaker_divider,
        ..Default::default()
    }
}

fn rendered_speaker_divider(runtime: &OverlayRuntime) -> Option<SpeakerDividerBand> {
    let renderer = CaptionRenderer::new_for_test().unwrap();
    renderer.set_presentation(CaptionPresentation {
        speaker_divider: runtime.state().speaker_divider(),
        ..CaptionPresentation::default()
    });
    renderer
        .render_blocks(runtime.caption_blocks())
        .unwrap()
        .layout()
        .speaker_divider
}

fn centered_divider() -> SpeakerDividerBand {
    use puripuly_heart_overlay::basic_scroll::{Geometry, SCALE};
    use puripuly_heart_overlay::CaptionLayoutPolicy;

    let geometry = Geometry::new(1.);
    let block_height = CaptionLayoutPolicy::default().measured_block_height_px(true, 1., 1.);
    let upper_bottom = geometry.anchor(0) as f32 / SCALE + block_height;
    let lower_top = geometry.anchor(1) as f32 / SCALE;
    let top_px = ((lower_top + upper_bottom) * 0.5 - 6.).round();
    SpeakerDividerBand {
        left_px: 1388.0,
        top_px,
        right_px: 2708.0,
        bottom_px: top_px + 12.,
    }
}

#[test]
fn divider_only_snapshot_repaints_and_replays_from_current_snapshot() {
    let expected = centered_divider();
    let mut runtime = OverlayRuntime::new(overflow_pair_snapshot(1, false));
    assert_eq!(rendered_speaker_divider(&runtime), None);
    runtime.clear_redraw_flag();

    let outcome = runtime.apply_snapshot(overflow_pair_snapshot(2, true));
    assert!(matches!(
        outcome,
        SnapshotApplyOutcome::Applied {
            visual_changed: true,
            redraw_requested: true,
            ..
        }
    ));
    assert_eq!(rendered_speaker_divider(&runtime), Some(expected));

    runtime.clear_redraw_flag();
    let unchanged = runtime.apply_snapshot(overflow_pair_snapshot(3, true));
    assert!(matches!(
        unchanged,
        SnapshotApplyOutcome::Applied {
            visual_changed: false,
            ..
        }
    ));

    let replayed = OverlayRuntime::new(runtime.state().snapshot().clone());
    assert_eq!(rendered_speaker_divider(&replayed), Some(expected));

    runtime.clear_redraw_flag();
    let removed = runtime.apply_snapshot(overflow_pair_snapshot(4, false));
    assert!(matches!(
        removed,
        SnapshotApplyOutcome::Applied {
            visual_changed: true,
            redraw_requested: true,
            ..
        }
    ));
    assert_eq!(rendered_speaker_divider(&runtime), None);
}

#[test]
fn divider_requires_two_occupied_slots_and_ignores_slot_order() {
    let expected = Some(centered_divider());
    let mut runtime = OverlayRuntime::new(overflow_pair_snapshot(1, true));
    let first_slots = runtime
        .state()
        .scene()
        .slots()
        .iter()
        .map(|slot| slot.as_ref().unwrap().occupant_key.clone())
        .collect::<Vec<_>>();
    assert_eq!(rendered_speaker_divider(&runtime), expected);

    let mut single = overflow_pair_snapshot(2, true);
    single.blocks.truncate(1);
    runtime.apply_snapshot(single);
    assert!(!runtime.state().speaker_divider());
    assert_eq!(rendered_speaker_divider(&runtime), None);

    let mut newer = slot_block("peer:g", "peer:g", 3, "peer", "GGGG", "gggg", true);
    newer.speaker_style = Some("gray".into());
    let mut swapped = overflow_pair_snapshot(3, true);
    swapped.blocks = vec![newer.clone(), swapped.blocks[0].clone()];
    runtime.apply_snapshot(swapped);
    let swapped_slots = runtime
        .state()
        .scene()
        .slots()
        .iter()
        .map(|slot| slot.as_ref().unwrap().occupant_key.clone())
        .collect::<Vec<_>>();
    assert_eq!(swapped_slots[0], first_slots[0]);
    assert_eq!(swapped_slots[1], "peer:g");
    assert_eq!(rendered_speaker_divider(&runtime), expected);

    let mut sticky = overflow_pair_snapshot(4, true);
    let mut newest = slot_block("peer:h", "peer:h", 4, "peer", "HHHH", "hhhh", true);
    newest.speaker_style = Some("gray".into());
    sticky.blocks = vec![newer];
    runtime.apply_snapshot(sticky.clone());
    assert_eq!(rendered_speaker_divider(&runtime), None);
    sticky.revision = 5;
    sticky.blocks.push(newest);
    runtime.apply_snapshot(sticky);
    assert_eq!(rendered_speaker_divider(&runtime), expected);
}

#[tokio::test]
async fn runtime_caption_blocks_carry_primary_and_secondary_languages_from_slots() {
    let mut localized = block("peer:localized", "peer", "日本語", "번역", true);
    localized.primary_language = Some("ja".into());
    localized.secondary_language = Some("ko".into());
    let runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
        revision: 4,
        calibration: OverlayPresentationCalibration::default(),
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        blocks: vec![localized],
        ..Default::default()
    });

    let blocks = runtime.caption_blocks();

    assert_eq!(blocks[0].primary_language.as_deref(), Some("ja"));
    assert_eq!(blocks[0].secondary_language.as_deref(), Some("ko"));
}

#[test]
fn runtime_language_only_snapshot_redraws_without_slot_identity_reset() {
    let mut initial = slot_block(
        "self:language",
        "self:language",
        7,
        "self",
        "こんにちは",
        "",
        true,
    );
    initial.primary_language = Some("ko".into());
    let mut updated = initial.clone();
    updated.primary_language = Some("ja".into());
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        revision: 1,
        calibration: OverlayPresentationCalibration::default(),
        blocks: vec![initial],
        ..Default::default()
    });
    runtime.clear_redraw_flag();
    let original_slot = runtime.state().scene().slots()[0]
        .as_ref()
        .expect("initial slot should exist")
        .clone();

    let outcome = runtime.apply_snapshot(OverlayPresentationSnapshot {
        revision: 2,
        calibration: OverlayPresentationCalibration::default(),
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        blocks: vec![updated],
        ..Default::default()
    });

    assert!(matches!(
        outcome,
        SnapshotApplyOutcome::Applied {
            visual_changed: true,
            redraw_requested: true,
            ..
        }
    ));
    let slot = runtime.state().scene().slots()[0]
        .as_ref()
        .expect("updated slot should stay assigned");
    assert_eq!(slot.slot_index, original_slot.slot_index);
    assert_eq!(slot.slot_entry_order, original_slot.slot_entry_order);
    assert_eq!(slot.occupant_key, original_slot.occupant_key);
    assert_eq!(slot.appearance_seq, original_slot.appearance_seq);
    assert_eq!(slot.primary_language.as_deref(), Some("ja"));
    assert_eq!(
        runtime.caption_blocks()[0].primary_language.as_deref(),
        Some("ja")
    );
}

#[test]
fn runtime_keeps_active_self_and_finalized_rows_visible_within_two_slot_cap() {
    let runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        revision: 1,
        calibration: OverlayPresentationCalibration::default(),
        blocks: vec![
            slot_block("peer:2", "peer:2", 2, "peer", "second", "", true),
            OverlayPresentationBlock {
                id: "self:active".into(),
                occupant_key: "self:merge-1".into(),
                appearance_seq: 3,
                channel: "self".into(),
                block_variant: OverlayPresentationBlockVariant::ActiveSelf,
                primary_text: "speaking".into(),
                secondary_text: String::new(),
                secondary_enabled: true,
                primary_language: None,
                secondary_language: None,
                ..Default::default()
            },
        ],
        ..Default::default()
    });

    assert_eq!(
        runtime
            .caption_blocks()
            .iter()
            .map(|block| block.id.as_str())
            .collect::<Vec<_>>(),
        vec!["peer:2", "self:active"]
    );
}

#[test]
fn runtime_renderer_uses_fixed_slot_bounds_when_secondary_slot_changes() {
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        revision: 1,
        calibration: OverlayPresentationCalibration::default(),
        blocks: vec![
            slot_block("self:1", "self:1", 1, "self", "hello", "", false),
            slot_block("peer:2", "peer:2", 2, "peer", "second", "", false),
        ],
        ..Default::default()
    });
    let initial = renderer.render_blocks(runtime.caption_blocks()).unwrap();

    runtime.apply_snapshot(OverlayPresentationSnapshot {
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        revision: 2,
        calibration: OverlayPresentationCalibration::default(),
        blocks: vec![
            slot_block("self:1", "self:1", 1, "self", "hello", "translated", true),
            slot_block("peer:2", "peer:2", 2, "peer", "second", "", false),
        ],
        ..Default::default()
    });

    let updated = renderer.render_blocks(runtime.caption_blocks()).unwrap();
    let initial_peer = initial
        .layout()
        .visible_blocks
        .iter()
        .find(|block| block.id == "peer:2")
        .expect("initial peer block should render");
    let updated_self = updated
        .layout()
        .visible_blocks
        .iter()
        .find(|block| block.id == "self:1")
        .expect("updated self block should render");
    let updated_peer = updated
        .layout()
        .visible_blocks
        .iter()
        .find(|block| block.id == "peer:2")
        .expect("updated peer block should render");

    assert_eq!(
        updated_self.bounds.top_px,
        initial.layout().visible_blocks[0].bounds.top_px
    );
    assert_eq!(updated_peer.bounds.top_px, initial_peer.bounds.top_px);
}

#[tokio::test]
async fn runtime_does_not_emit_overlay_ready_when_first_texture_submit_fails() {
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let (mut pipe, mut parent) = connection();
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
    let mut submitter = RecordingSubmitter::failing();

    let err = runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap_err();

    assert_eq!(submitter.calls, 1);
    assert!(matches!(err, RuntimeFailure::OpenVr(_)));
    assert!(!runtime.ready_sent());
    let records = runtime.presentation_diagnostics().records();
    assert_eq!(
        records.back().unwrap().stage,
        PresentationStage::SubmissionReturned
    );
    assert_eq!(
        records.back().unwrap().outcome,
        PresentationOutcome::Failure
    );
    assert!(parent.said().is_empty());
}

#[tokio::test]
async fn runtime_records_failed_show_visibility_without_false_observation() {
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let (mut pipe, _parent) = connection();
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
        revision: 1,
        calibration: OverlayPresentationCalibration::default(),
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        blocks: vec![block("self:show", "self", "visible", "", true)],
        ..Default::default()
    });
    let mut submitter = RecordingSubmitter {
        fail_show: true,
        ..RecordingSubmitter::default()
    };

    let error = runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap_err();

    assert!(matches!(error, RuntimeFailure::OpenVr(_)));
    let visibility = runtime.presentation_diagnostics().records().back().unwrap();
    assert_eq!(visibility.stage, PresentationStage::VisibilityRequested);
    assert_eq!(visibility.outcome, PresentationOutcome::Failure);
    assert_eq!(visibility.desired_visible, Some(true));
    assert_eq!(visibility.observed_runtime_visible, None);
    assert_eq!(submitter.operations, vec!["submit:text", "show"]);
    assert!(!runtime.ready_sent());
}

#[tokio::test(start_paused = true)]
async fn runtime_records_failed_hide_visibility_without_false_observation() {
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let (mut pipe, _parent) = connection();
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
        revision: 1,
        calibration: OverlayPresentationCalibration::default(),
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        blocks: vec![block("self:hide", "self", "visible", "", true)],
        ..Default::default()
    });
    let mut submitter = RecordingSubmitter::default();
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    runtime.apply_snapshot(OverlayPresentationSnapshot {
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        revision: 2,
        calibration: OverlayPresentationCalibration::default(),
        blocks: vec![],
        ..Default::default()
    });
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    let grace_submission = runtime.presentation_diagnostics().records().back().unwrap();
    assert_eq!(
        grace_submission.stage,
        PresentationStage::SubmissionReturned
    );
    assert_eq!(grace_submission.outcome, PresentationOutcome::Success);
    assert_eq!(grace_submission.desired_visible, None);
    assert_eq!(grace_submission.observed_runtime_visible, None);
    submitter.fail_hide = true;
    tokio::time::sleep(Duration::from_millis(550)).await;

    let error = runtime
        .run_event_loop(&mut pipe, &renderer, &mut submitter, &logger)
        .await
        .unwrap_err();

    assert!(matches!(error, RuntimeFailure::OpenVr(_)));
    let visibility = runtime.presentation_diagnostics().records().back().unwrap();
    assert_eq!(visibility.stage, PresentationStage::VisibilityRequested);
    assert_eq!(visibility.outcome, PresentationOutcome::Failure);
    assert_eq!(visibility.desired_visible, Some(false));
    assert_eq!(visibility.observed_runtime_visible, None);
    assert_eq!(submitter.operations.last(), Some(&"hide"));
}

#[tokio::test]
async fn runtime_reasserts_show_when_cached_visible_but_actual_hidden() {
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let (mut pipe, _parent) = connection();
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
        revision: 1,
        calibration: OverlayPresentationCalibration::default(),
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        blocks: vec![block("self:visible", "self", "visible", "", true)],
        ..Default::default()
    });
    let mut submitter = DivergingVisibilitySubmitter::default();
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert_eq!(submitter.operations, vec!["submit:text", "show"]);

    submitter.observed = Some(false);
    runtime.apply_snapshot(OverlayPresentationSnapshot {
        revision: 2,
        calibration: OverlayPresentationCalibration::default(),
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        blocks: vec![block("self:later", "self", "later", "", true)],
        ..Default::default()
    });
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();

    assert_eq!(
        submitter.operations,
        vec!["submit:text", "show", "submit:text", "show"]
    );
}

#[tokio::test]
async fn native_owner_retries_unchanged_caption_with_new_generation() {
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let logger = test_logger();
    let (mut pipe, _parent) = connection();
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot {
        revision: 1,
        calibration: OverlayPresentationCalibration::default(),
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        blocks: vec![block("self:retry", "self", "stable", "", true)],
        ..Default::default()
    });
    let mut submitter = RecordingSubmitter::default();

    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    assert!(runtime.request_native_presentation_retry());
    assert!(runtime.request_native_presentation_retry());
    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();

    let submissions = runtime
        .presentation_diagnostics()
        .records()
        .iter()
        .filter(|record| record.stage == PresentationStage::SubmissionReturned)
        .map(|record| (record.logical_revision, record.render_generation))
        .collect::<Vec<_>>();
    assert_eq!(submissions, vec![(1, Some(1)), (1, Some(2))]);
    assert_eq!(submitter.calls, 2);
    assert_eq!(
        submitter.calibration_anchors,
        vec!["head_locked", "head_locked"]
    );

    runtime.shutdown_presentation();
    assert!(!runtime.request_native_presentation_retry());
    assert!(!runtime.redraw_requested());
}

#[tokio::test(start_paused = true)]
async fn production_owner_coalesces_retry_and_releases_resources_on_shutdown() {
    let window = Duration::from_millis(1500);
    let (mut pipe, mut parent) = connection();
    let core = tokio::spawn(async move {
        let captions = vec![
            block("self:owner", "self", "stable", "", true),
            block("peer:owner", "peer", "stable", "", true),
        ];
        let first = refreshed(scene(1, captions), Some(refresh(1)), Some(refresh(2)));
        parent.show(first).await;
        parent.ready().await;
        tokio::time::sleep(window).await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let state = Arc::new(OwnedSubmitterState::default());
    let submitter = OwnedSubmitterProbe {
        state: state.clone(),
        fail_submit: false,
        fail_on_submission: None,
        submit_delay: Duration::ZERO,
    };
    let renderer = CaptionRenderer::new_for_test().unwrap();
    renderer.set_test_readiness_terminal_outcome_on_call(2, ReadinessOutcome::TimedOut);
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        renderer,
        submitter,
        Duration::from_millis(10),
        Duration::from_secs(1),
        1,
    );

    run_through_window(window, owner.run(&mut pipe, &test_logger())).await;

    assert!(owner.resources_released());
    assert_eq!(state.drops.load(Ordering::SeqCst), 1);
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
    let attempts = owner.successful_attempt_audit_for_test();
    let retry = |kind, channel, trigger_generation| PresentationCause {
        kind,
        channel,
        trigger_generation,
    };
    assert_eq!(
        attempts.last().unwrap().logical_causes.to_vec(),
        vec![
            retry(PresentationCauseKind::ExternalRetry, None, None),
            retry(
                PresentationCauseKind::NativeFreshRetry,
                Some(PresentationCauseChannel::SelfChannel),
                Some(1),
            ),
            retry(
                PresentationCauseKind::NativeFreshRetry,
                Some(PresentationCauseChannel::Peer),
                Some(2),
            ),
        ]
    );
    assert_eq!(state.operations.lock().unwrap().last(), Some(&"hide"));
    core.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn diagnostic_profiles_execute_exact_delayed_physical_and_logical_attempts() {
    let window = Duration::from_millis(450);
    for (profile, expected_retry_attempts) in [
        (QuietTailProfile::OneRetry, 1usize),
        (QuietTailProfile::NoRetry, 0usize),
    ] {
        let (mut pipe, mut parent) = connection();
        let state = Arc::new(OwnedSubmitterState::default());
        let core = tokio::spawn(async move {
            let first = refreshed(scene(1, vec![block("self:diagnostic","self","one","",true)]), Some(episode(1, "self:diagnostic", NativeQuietTailPhase::Final, 1)), None);
            parent.show(first).await;
            parent.ready().await;
            let second = refreshed(scene(2, vec![block("self:diagnostic","self","two","",true)]), Some(episode(1, "self:diagnostic", NativeQuietTailPhase::Final, 1)), None);
            parent.show(second).await;
            tokio::time::sleep(window).await;
        });
        let snapshot = pipe.first_scene().await.unwrap().unwrap();
        let mut owner = NativePresentationOwner::new_with_profile(
            snapshot,
            CaptionRenderer::new_for_test().unwrap(),
            DelayedSecondSubmitter {
                state: state.clone(),
                submissions: 0,
            },
            profile,
        );
        run_through_window(window, owner.run(&mut pipe, &test_logger())).await;
        let retry_attempts = owner
            .successful_attempt_audit_for_test()
            .iter()
            .filter(|attempt| {
                attempt.logical_causes.to_vec().iter().any(|cause| {
                    matches!(
                        cause.kind,
                        PresentationCauseKind::NativeFreshRetry
                            | PresentationCauseKind::ActiveRetryIntent
                    )
                })
            })
            .count();
        let logical_completions = owner
            .fresh_retry_audit_for_test()
            .iter()
            .filter(|fact| fact.2 == "completed")
            .count();
        assert_eq!(retry_attempts, expected_retry_attempts);
        assert_eq!(logical_completions, expected_retry_attempts);
        assert!(
            state
                .operations
                .lock()
                .unwrap()
                .iter()
                .filter(|operation| operation.starts_with("submit"))
                .count()
                >= 1 + expected_retry_attempts
        );
        core.await.unwrap();
    }
}

#[tokio::test(start_paused = true)]
async fn production_owner_runs_independent_self_and_peer_fresh_schedules_to_exact_max() {
    let window = Duration::from_millis(500);
    let (mut pipe, mut parent) = connection();
    let core = tokio::spawn(async move {
        let first = refreshed(scene(1, vec![
                block("self:auto", "self", "self", "", true),
                block("peer:auto", "peer", "peer", "", true)
            ]), Some(refresh(u64::MAX)), Some(refresh(0)));
        parent.show(first).await;
        parent.ready().await;
        tokio::time::sleep(window).await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let state = Arc::new(OwnedSubmitterState::default());
    let submitter = OwnedSubmitterProbe {
        state: state.clone(),
        fail_submit: false,
        fail_on_submission: None,
        submit_delay: Duration::ZERO,
    };
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        submitter,
        Duration::from_millis(1),
        Duration::from_millis(50),
        2,
    );

    run_through_window(window, owner.run(&mut pipe, &test_logger())).await;

    let submits = state
        .operations
        .lock()
        .unwrap()
        .iter()
        .filter(|operation| operation.starts_with("submit"))
        .count();
    assert_eq!(submits, 3);
    let audit = owner.fresh_retry_audit_for_test();
    let scheduled_self = audit
        .iter()
        .find(|fact| fact.0 == "self" && fact.2 == "scheduled")
        .unwrap();
    let first_self_completion = audit
        .iter()
        .find(|fact| fact.0 == "self" && fact.2 == "completed")
        .unwrap();
    assert!(first_self_completion.4 >= scheduled_self.4 + Duration::from_millis(1));
    assert_eq!(
        audit
            .iter()
            .filter(|fact| fact.2 == "completed")
            .map(|fact| (fact.0, fact.1, fact.3))
            .collect::<Vec<_>>(),
        vec![
            ("self", u64::MAX, 1),
            ("peer", 0, 1),
            ("self", u64::MAX, 2),
            ("peer", 0, 2),
        ]
    );
    let coalesced = owner
        .successful_attempt_audit_for_test()
        .into_iter()
        .filter(|attempt| {
            attempt.logical_causes.contains(PresentationCause {
                kind: PresentationCauseKind::NativeFreshRetry,
                channel: Some(PresentationCauseChannel::SelfChannel),
                trigger_generation: Some(u64::MAX),
            }) && attempt.logical_causes.contains(PresentationCause {
                kind: PresentationCauseKind::NativeFreshRetry,
                channel: Some(PresentationCauseChannel::Peer),
                trigger_generation: Some(0),
            })
        })
        .count();
    assert_eq!(coalesced, 2);
    assert!(owner.resources_released());
    core.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn production_owner_stale_scene_cannot_satisfy_newer_schedule() {
    let (mut pipe, mut parent) = connection();
    let state = Arc::new(OwnedSubmitterState::default());
    let core_state = state.clone();
    let core = tokio::spawn(async move {
        let first = refreshed(scene(1, vec![block("self:stale", "self", "one", "", true)]), Some(refresh(1)), None);
        parent.show(first).await;
        parent.ready().await;
        let second = refreshed(scene(2, vec![block("self:stale", "self", "one", "", true)]), Some(refresh(2)), None);
        parent.show(second).await;
        wait_on_paused_clock("stale-scene-first-submit", || {
            core_state
                .operations
                .lock()
                .unwrap()
                .iter()
                .filter(|op| op.starts_with("submit"))
                .count()
                >= 1
        })
        .await;
        assert_eq!(
            core_state
                .operations
                .lock()
                .unwrap()
                .iter()
                .filter(|op| op.starts_with("submit"))
                .count(),
            1
        );
        wait_on_paused_clock("stale-scene-second-submit", || {
            core_state
                .operations
                .lock()
                .unwrap()
                .iter()
                .filter(|op| op.starts_with("submit"))
                .count()
                >= 2
        })
        .await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        OwnedSubmitterProbe {
            state: state.clone(),
            fail_submit: false,
            fail_on_submission: None,
            submit_delay: Duration::ZERO,
        },
        Duration::from_millis(50),
        Duration::from_millis(100),
        1,
    );
    owner
        .run(&mut pipe, &test_logger())
        .await
        .unwrap();
    let audit = owner.fresh_retry_audit_for_test();
    assert!(!audit
        .iter()
        .any(|fact| fact.1 == 1 && fact.2 == "completed"));
    let generation_two_scheduled = audit
        .iter()
        .position(|fact| fact.1 == 2 && fact.2 == "scheduled")
        .unwrap();
    let generation_two_completed = audit
        .iter()
        .position(|fact| fact.1 == 2 && fact.2 == "completed")
        .unwrap_or_else(|| panic!("generation two did not complete: {audit:?}"));
    assert!(generation_two_scheduled < generation_two_completed);
    assert!(!owner
        .successful_attempt_audit_for_test()
        .iter()
        .any(|attempt| attempt.scene_generation == 1
            && attempt.logical_causes.contains(PresentationCause {
                kind: PresentationCauseKind::ActiveRetryIntent,
                channel: Some(PresentationCauseChannel::SelfChannel),
                trigger_generation: Some(2),
            })));
    assert_eq!(
        audit
            .iter()
            .filter(|fact| fact.1 == 2 && fact.2 == "completed")
            .count(),
        1
    );
    let successful_attempts = owner.successful_attempt_audit_for_test();
    assert!(
        successful_attempts.iter().any(|attempt| {
            attempt.scene_generation == 2
                && attempt.logical_causes.contains(PresentationCause {
                    kind: PresentationCauseKind::NativeFreshRetry,
                    channel: Some(PresentationCauseChannel::SelfChannel),
                    trigger_generation: Some(2),
                })
        }),
        "missing transferred retry completion in {successful_attempts:?}"
    );
    assert_eq!(
        state
            .operations
            .lock()
            .unwrap()
            .iter()
            .filter(|op| op.starts_with("submit"))
            .count(),
        2
    );
    core.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn production_owner_self_cancellation_leaves_peer_schedule_completing() {
    let (mut pipe, mut parent) = connection();
    let state = Arc::new(OwnedSubmitterState::default());
    let core_state = state.clone();
    let core = tokio::spawn(async move {
        let first = refreshed(scene(1, vec![
                block("self:cancel-one", "self", "self", "", true),
                block("peer:continue", "peer", "peer", "", true)
            ]), Some(refresh(1)), Some(refresh(2)));
        parent.show(first).await;
        parent.ready().await;
        let second = refreshed(scene(2, vec![block("peer:continue", "peer", "peer", "", true)]), Some(refresh(1)), Some(refresh(2)));
        parent.show(second).await;
        wait_on_paused_clock("independent-cancel-peer-completes", || {
            core_state
                .operations
                .lock()
                .unwrap()
                .iter()
                .filter(|operation| operation.starts_with("submit"))
                .count()
                >= 2
        })
        .await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        OwnedSubmitterProbe {
            state: state.clone(),
            fail_submit: false,
            fail_on_submission: None,
            submit_delay: Duration::ZERO,
        },
        Duration::from_millis(10),
        Duration::from_millis(100),
        1,
    );
    owner
        .run(&mut pipe, &test_logger())
        .await
        .unwrap();
    let audit = owner.fresh_retry_audit_for_test();
    assert_eq!(
        audit
            .iter()
            .filter(|fact| fact.0 == "self" && fact.2 == "cancelled")
            .count(),
        1
    );
    assert!(!audit
        .iter()
        .any(|fact| fact.0 == "self" && fact.2 == "completed"));
    assert_eq!(
        audit
            .iter()
            .filter(|fact| fact.0 == "peer" && fact.2 == "completed")
            .count(),
        1
    );
    assert!(owner
        .successful_attempt_audit_for_test()
        .iter()
        .any(
            |attempt| attempt.logical_causes.contains(PresentationCause {
                kind: PresentationCauseKind::ActiveRetryIntent,
                channel: Some(PresentationCauseChannel::Peer),
                trigger_generation: Some(2),
            })
        ));
    assert_eq!(
        state
            .operations
            .lock()
            .unwrap()
            .iter()
            .filter(|op| op.starts_with("submit"))
            .count(),
        2
    );
    core.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn production_owner_coalesced_two_channel_submission_failure_bounds_both() {
    let (mut pipe, mut parent) = connection();
    let core = tokio::spawn(async move {
        let first = refreshed(scene(1, vec![
                block("self:fail-both", "self", "self", "", true),
                block("peer:fail-both", "peer", "peer", "", true)
            ]), Some(refresh(1)), Some(refresh(2)));
        parent.show(first).await;
        parent.ready().await;
        tokio::time::sleep(Duration::from_millis(600)).await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let state = Arc::new(OwnedSubmitterState::default());
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        OwnedSubmitterProbe {
            state: state.clone(),
            fail_submit: false,
            fail_on_submission: Some(2),
            submit_delay: Duration::ZERO,
        },
        Duration::from_millis(5),
        Duration::from_millis(100),
        1,
    );
    assert!(matches!(
        owner
            .run(&mut pipe, &test_logger())
            .await
            .unwrap_err(),
        RuntimeFailure::OpenVr(_)
    ));
    let audit = owner.fresh_retry_audit_for_test();
    assert_eq!(audit.iter().filter(|fact| fact.2 == "failed").count(), 2);
    assert_eq!(audit.iter().filter(|fact| fact.2 == "completed").count(), 0);
    assert_eq!(
        state
            .operations
            .lock()
            .unwrap()
            .iter()
            .filter(|op| op.starts_with("submit"))
            .count(),
        2
    );
    assert!(owner.resources_released());
    assert!(owner
        .runtime()
        .pending_presentation_causes_for_test()
        .is_empty());
    core.await.unwrap();
}

#[tokio::test]
async fn production_owner_coalesced_two_channel_shutdown_tears_down_both() {
    let (mut pipe, mut parent) = connection();
    let core = tokio::spawn(async move {
        let first = refreshed(scene(1, vec![
                block("self:stop-both", "self", "self", "", true),
                block("peer:stop-both", "peer", "peer", "", true)
            ]), Some(refresh(1)), Some(refresh(2)));
        parent.show(first).await;
        parent.ready().await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let state = Arc::new(OwnedSubmitterState::default());
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        OwnedSubmitterProbe {
            state: state.clone(),
            fail_submit: false,
            fail_on_submission: None,
            submit_delay: Duration::ZERO,
        },
        Duration::from_millis(100),
        Duration::from_secs(1),
        2,
    );
    owner
        .run(&mut pipe, &test_logger())
        .await
        .unwrap();
    let audit = owner.fresh_retry_audit_for_test();
    assert_eq!(audit.iter().filter(|fact| fact.2 == "teardown").count(), 2);
    assert_eq!(audit.iter().filter(|fact| fact.2 == "completed").count(), 0);
    assert_eq!(
        state
            .operations
            .lock()
            .unwrap()
            .iter()
            .filter(|op| op.starts_with("submit"))
            .count(),
        1
    );
    assert!(owner.resources_released());
    assert!(owner
        .runtime()
        .pending_presentation_causes_for_test()
        .is_empty());
    core.await.unwrap();
}

#[tokio::test]
async fn production_owner_replaces_channel_token_and_empty_snapshot_cancels_schedule() {
    let (mut pipe, mut parent) = connection();
    let state = Arc::new(OwnedSubmitterState::default());
    let core_state = state.clone();
    let core = tokio::spawn(async move {
        let first = refreshed(scene(1, vec![block("self:replace", "self", "one", "", true)]), Some(refresh(u64::MAX)), None);
        parent.show(first).await;
        parent.ready().await;
        let second = refreshed(scene(2, vec![block("self:new-target", "self", "two", "", true)]), Some(refresh(u64::MAX)), None);
        parent.show(second).await;
        wait_for_test_progress("replacement-second-submit", || {
            core_state
                .operations
                .lock()
                .unwrap()
                .iter()
                .filter(|operation| operation.starts_with("submit"))
                .count()
                >= 2
        })
        .await;
        parent.show(refreshed(scene(3, vec![]), Some(refresh(u64::MAX)), None)).await;
        wait_for_test_progress("replacement-empty-submit", || {
            core_state
                .operations
                .lock()
                .unwrap()
                .iter()
                .filter(|operation| operation.starts_with("submit"))
                .count()
                >= 3
        })
        .await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let retry_submitter = OwnedSubmitterProbe {
        state: state.clone(),
        fail_submit: false,
        fail_on_submission: None,
        submit_delay: Duration::ZERO,
    };
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        retry_submitter,
        Duration::from_millis(50),
        Duration::from_secs(1),
        20,
    );

    owner
        .run(&mut pipe, &test_logger())
        .await
        .unwrap();

    assert_eq!(owner.runtime().state().snapshot().revision, 3);
    assert!(owner.runtime().state().blocks().is_empty());
    assert!(owner.resources_released());
    let submit_count = state
        .operations
        .lock()
        .unwrap()
        .iter()
        .filter(|operation| operation.starts_with("submit"))
        .count();
    let audit = owner.fresh_retry_audit_for_test();
    let scheduled = audit
        .iter()
        .enumerate()
        .filter(|(_, fact)| fact.0 == "self" && fact.1 == u64::MAX && fact.2 == "scheduled")
        .collect::<Vec<_>>();
    assert_eq!(scheduled.len(), 1);
    assert!(!audit
        .iter()
        .any(|fact| fact.0 == "self" && fact.1 == u64::MAX && fact.2 == "replaced"));
    assert!(audit
        .iter()
        .any(|fact| fact.0 == "self" && fact.1 == u64::MAX && fact.2 == "cancelled"));
    assert_eq!(submit_count, 3);
    core.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn production_owner_preemption_preserves_due_and_completes_on_pending_snapshot() {
    let (mut pipe, mut parent) = connection();
    let state = Arc::new(OwnedSubmitterState::default());
    let core_state = state.clone();
    let readiness_started = Arc::new(tokio::sync::Notify::new());
    let core_readiness_started = readiness_started.clone();
    let core = tokio::spawn(async move {
        let first = refreshed(scene(1, vec![block("self:preempt", "self", "one", "", true)]), Some(episode(7, "self:preempt", NativeQuietTailPhase::Final, 1)), None);
        parent.show(first).await;
        parent.ready().await;
        core_readiness_started.notified().await;
        let second = refreshed(scene(2, vec![block("self:preempt", "self", "two", "", true)]), Some(episode(8, "self:preempt", NativeQuietTailPhase::Final, 1)), None);
        parent.show(second).await;
        wait_on_paused_clock("preemption-due-submit", || {
            core_state
                .operations
                .lock()
                .unwrap()
                .iter()
                .filter(|operation| operation.starts_with("submit"))
                .count()
                >= 2
        })
        .await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    renderer.set_test_readiness_pending_yields_on_call(2, usize::MAX);
    renderer.set_test_readiness_started_notify_on_call(2, readiness_started);
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        renderer,
        OwnedSubmitterProbe {
            state: state.clone(),
            fail_submit: false,
            fail_on_submission: None,
            submit_delay: Duration::ZERO,
        },
        Duration::ZERO,
        Duration::from_millis(200),
        1,
    );

    owner
        .run(&mut pipe, &test_logger())
        .await
        .unwrap();

    let audit = owner.fresh_retry_audit_for_test();
    let preempted = audit
        .iter()
        .find(|fact| fact.0 == "self" && fact.1 == 7 && fact.2 == "preempted")
        .unwrap();
    assert_eq!(preempted.3, 0);
    let completed = audit
        .iter()
        .find(|fact| fact.0 == "self" && fact.1 == 8 && fact.2 == "completed")
        .unwrap();
    assert_eq!(completed.3, 1);
    assert!(!audit
        .iter()
        .any(|fact| fact.0 == "self" && fact.1 == 7 && fact.2 == "completed"));
    let successful_attempts = owner.successful_attempt_audit_for_test();
    let normal_completion = successful_attempts
        .iter()
        .find(|attempt| {
            attempt.scene_generation == 2
                && attempt.logical_causes.contains(PresentationCause {
                    kind: PresentationCauseKind::NativeFreshRetry,
                    channel: Some(PresentationCauseChannel::SelfChannel),
                    trigger_generation: Some(8),
                })
        })
        .unwrap_or_else(|| panic!("missing retry completion in {successful_attempts:?}"));
    assert_eq!(normal_completion.scene_generation, 2);
    assert!(completed.4 >= preempted.4);
    assert!(owner.runtime().state().snapshot().revision >= 2);
    assert_eq!(owner.runtime().state().blocks()[0].primary_text, "two");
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
    core.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn production_owner_active_schedule_readiness_failure_is_terminal() {
    let (mut pipe, mut parent) = connection();
    let core = tokio::spawn(async move {
        let first = refreshed(scene(1, vec![block("peer:failure", "peer", "text", "", true)]), None, Some(refresh(4)));
        parent.show(first).await;
        parent.ready().await;
        tokio::time::sleep(Duration::from_millis(800)).await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    renderer.set_test_readiness_terminal_outcome_on_call(2, ReadinessOutcome::Failed);
    let state = Arc::new(OwnedSubmitterState::default());
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        renderer,
        OwnedSubmitterProbe {
            state: state.clone(),
            fail_submit: false,
            fail_on_submission: None,
            submit_delay: Duration::ZERO,
        },
        Duration::from_millis(10),
        Duration::from_millis(100),
        2,
    );

    let failure = owner
        .run(&mut pipe, &test_logger())
        .await
        .unwrap_err();

    assert_eq!(failure, RuntimeFailure::ReadinessFailed);
    assert_eq!(failure.failure_reason(), "gpu_query_failed");
    assert_eq!(
        owner
            .fresh_retry_audit_for_test()
            .iter()
            .filter(|fact| fact.0 == "peer" && fact.1 == 4 && fact.2 == "failed")
            .count(),
        1
    );
    assert!(owner.resources_released());
    assert_eq!(
        state
            .operations
            .lock()
            .unwrap()
            .iter()
            .filter(|operation| operation.starts_with("submit"))
            .count(),
        1
    );
    assert!(owner
        .runtime()
        .pending_presentation_causes_for_test()
        .is_empty());
    core.await.unwrap();
}

#[tokio::test]
async fn production_owner_single_readiness_timeout_retries_without_submit_or_exit() {
    let (mut pipe, mut parent) = connection();
    let core = tokio::spawn(async move {
        let first = refreshed(scene(1, vec![block("peer:timeout", "peer", "text", "", true)]), None, Some(refresh(4)));
        parent.show(first).await;
        parent.ready().await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    renderer.set_test_readiness_terminal_outcome_on_call(1, ReadinessOutcome::TimedOut);
    let state = Arc::new(OwnedSubmitterState::default());
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        renderer,
        OwnedSubmitterProbe {
            state: state.clone(),
            fail_submit: false,
            fail_on_submission: None,
            submit_delay: Duration::ZERO,
        },
        Duration::from_millis(10),
        Duration::from_millis(100),
        2,
    );

    owner
        .run(&mut pipe, &test_logger())
        .await
        .unwrap();

    assert_eq!(
        state
            .operations
            .lock()
            .unwrap()
            .iter()
            .filter(|operation| operation.starts_with("submit"))
            .count(),
        1
    );
    assert_eq!(owner.readiness_timeout_count_for_test(), 0);
    assert!(owner.resources_released());
    core.await.unwrap();
}

#[tokio::test]
async fn production_owner_overlay_hidden_reasserts_show_when_desired_visible() {
    let (mut pipe, mut parent) = connection();
    let state = Arc::new(OwnedSubmitterState::default());
    let core_state = state.clone();
    let core = tokio::spawn(async move {
        let snapshot = scene(1, vec![block("self:hidden", "self", "visible", "", true)]);
        parent.show(snapshot).await;
        parent.ready().await;
        let waited = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let shows = core_state
                    .operations
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|operation| **operation == "show")
                    .count();
                if shows >= 2 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await;
        assert!(waited.is_ok(), "OverlayHidden did not reassert ShowOverlay");
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        OverlayHiddenSubmitter {
            state: state.clone(),
            shown: false,
            hidden_emitted: false,
        },
        Duration::from_millis(10),
        Duration::from_millis(100),
        2,
    );
    owner
        .run(&mut pipe, &test_logger())
        .await
        .unwrap();
    let operations = state.operations.lock().unwrap().clone();
    assert!(
        operations.starts_with(&["submit:text", "show", "show"]),
        "unexpected visibility operations: {operations:?}"
    );
    assert!(owner.resources_released());
    core.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn production_owner_event_pump_preserves_idle_hide_tail() {
    let (mut pipe, mut parent) = connection();
    let state = Arc::new(OwnedSubmitterState::default());
    let core_state = state.clone();
    let core = tokio::spawn(async move {
        let first = scene(1, vec![block("self:tail", "self", "visible", "", true)]);
        parent.show(first).await;
        parent.ready().await;

        let first_empty = scene(2, vec![]);
        parent.show(first_empty).await;
        wait_on_paused_clock("first transparent snapshot", || {
            core_state
                .operations
                .lock()
                .unwrap()
                .contains(&"submit:empty")
        })
        .await;
        tokio::time::sleep(Duration::from_millis(150)).await;
        let during_grace = core_state.operations.lock().unwrap().clone();
        assert!(
            !during_grace.iter().any(|operation| *operation == "hide"),
            "transparent-frame grace hid early: {during_grace:?}"
        );

        let replacement = scene(3, vec![block("self:tail-next", "self", "next", "", true)]);
        parent.show(replacement).await;
        wait_on_paused_clock("replacement content during grace", || {
            core_state
                .operations
                .lock()
                .unwrap()
                .iter()
                .filter(|operation| **operation == "submit:text")
                .count()
                >= 2
        })
        .await;
        let after_replacement = core_state.operations.lock().unwrap().clone();
        assert!(
            !after_replacement
                .iter()
                .any(|operation| *operation == "hide")
                && after_replacement
                    .iter()
                    .filter(|operation| **operation == "show")
                    .count()
                    == 1,
            "empty-to-content grace churned visibility: {after_replacement:?}"
        );

        let second_empty = scene(4, vec![]);
        parent.show(second_empty).await;
        wait_on_paused_clock("second transparent snapshot", || {
            core_state
                .operations
                .lock()
                .unwrap()
                .iter()
                .filter(|operation| **operation == "submit:empty")
                .count()
                >= 2
        })
        .await;
        let second_empty_seen = Instant::now();
        wait_on_paused_clock("transparent-frame grace expiry", || {
            core_state.operations.lock().unwrap().contains(&"hide")
        })
        .await;
        assert!(second_empty_seen.elapsed() < Duration::from_secs(2));
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        ObservedVisibilitySubmitter {
            state: state.clone(),
            observed: None,
        },
        Duration::from_millis(10),
        Duration::from_millis(100),
        2,
    );
    owner.set_readiness_no_progress_timeout_for_test(Duration::from_millis(200));
    owner
        .run(&mut pipe, &test_logger())
        .await
        .unwrap();
    assert!(owner.resources_released());
    core.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn production_owner_process_quit_preserves_empty_handoff_hide_grace_and_shutdown() {
    let (mut pipe, mut parent) = connection();
    let state = Arc::new(OwnedSubmitterState::default());
    let core_state = state.clone();
    let core = tokio::spawn(async move {
        parent.show(scene(1, vec![block("self:process-quit", "self", "visible", "", true)])).await;
        parent.ready().await;
        parent.show(scene(2, vec![])).await;
        wait_on_paused_clock("successful empty submission", || {
            core_state.empty_submitted_at.lock().unwrap().is_some()
        })
        .await;

        assert_eq!(parent.next().await, json!({"type": "applied", "scene": 1}));
        assert_eq!(parent.next().await, json!({"type": "applied", "scene": 2}));
        assert!(!core_state.operations.lock().unwrap().contains(&"hide"));
        let owned_pid = std::process::id();
        let foreign_pid = owned_pid.wrapping_add(1).max(1);
        core_state
            .runtime_events
            .lock()
            .unwrap()
            .extend((0..17).map(|index| OpenVrRuntimeEvent::ProcessQuit {
                source: if index % 2 == 0 {
                    OpenVrEventSource::Overlay
                } else {
                    OpenVrEventSource::System
                },
                pid: foreign_pid,
                old_pid: owned_pid,
                forced: index % 2 == 0,
                connection_lost: index % 3 == 0,
            }));
        wait_on_paused_clock("foreign ProcessQuit delivery", || {
            core_state.runtime_events.lock().unwrap().is_empty()
        })
        .await;
        assert!(!core_state.operations.lock().unwrap().contains(&"hide"));
        wait_on_paused_clock("empty Hide grace completion", || {
            core_state.hide_requested_at.lock().unwrap().is_some()
        })
        .await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let mut owner = NativePresentationOwner::new(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        ObservedVisibilitySubmitter {
            state: state.clone(),
            observed: None,
        },
    );
    let (logger, writer_ended) = observed_logger();
    tokio::time::timeout(Duration::from_secs(10), owner.run(&mut pipe, &logger))
        .await
        .expect("owner failed to finish graceful shutdown")
        .unwrap();
    core.await.unwrap();
    assert!(owner.resources_released());
    assert_eq!(owner.readiness_timeout_count_for_test(), 0);
    assert!(owner.fresh_retry_schedules_for_test().is_empty());
    let attempts = owner.successful_attempt_audit_for_test();
    assert_eq!(attempts.len(), 2);
    let empty = attempts[1];
    assert_eq!(
        (
            empty.logical_revision,
            empty.render_generation,
            empty.submission_attempt,
            empty.scene_generation
        ),
        (2, 2, 2, 2)
    );
    assert_eq!(attempts[0].scene_generation, 1);
    let operations = state.operations.lock().unwrap().clone();
    assert!(operations.starts_with(&["submit:text", "show", "submit:empty", "hide"]));
    assert!(operations[4..].iter().all(|operation| *operation == "hide"));
    let submitted_at = state.empty_submitted_at.lock().unwrap().unwrap();
    let hidden_at = state.hide_requested_at.lock().unwrap().unwrap();
    assert!(hidden_at.duration_since(submitted_at) >= Duration::from_millis(500));
    let batches = state.runtime_event_batches.lock().unwrap();
    assert_eq!(
        batches
            .iter()
            .map(|(_, _, events)| events.len())
            .collect::<Vec<_>>(),
        vec![8, 8, 1]
    );
    for (polled_at, maximum, events) in batches.iter() {
        assert_eq!(*maximum, 8);
        assert!(*polled_at >= submitted_at);
        assert!(polled_at.duration_since(submitted_at) < Duration::from_millis(500));
        assert!(*polled_at < hidden_at);
        assert!(events.iter().all(|event| matches!(
            event,
            OpenVrRuntimeEvent::ProcessQuit { pid, .. } if *pid != std::process::id()
        )));
    }
    assert_writer_ends(logger, writer_ended);
}

#[tokio::test]
async fn production_owner_own_process_quit_events_remain_fatal() {
    for event in [
        OpenVrRuntimeEvent::ProcessQuit {
            source: OpenVrEventSource::Overlay,
            pid: std::process::id(),
            old_pid: 0,
            forced: false,
            connection_lost: false,
        },
        OpenVrRuntimeEvent::ProcessQuit {
            source: OpenVrEventSource::System,
            pid: std::process::id(),
            old_pid: 0,
            forced: false,
            connection_lost: true,
        },
    ] {
        let (mut pipe, mut parent) = connection();
        let state = Arc::new(OwnedSubmitterState::default());
        let core_state = state.clone();
        let core = tokio::spawn(async move {
            parent.show(scene(1, vec![block("self:fatal-quit", "self", "visible", "", true)])).await;
            parent.ready().await;
            core_state.runtime_events.lock().unwrap().push_back(event);
            assert_eq!(parent.next().await, json!({"type": "applied", "scene": 1}));
            assert_eq!(
                parent.next().await,
                json!({
                    "type": "failed",
                    "reason": "openvr_failed",
                    "native": {"stage": "event_process_quit", "code": 701}
                })
            );
        });
        let snapshot = pipe.first_scene().await.unwrap().unwrap();
        let mut owner = NativePresentationOwner::new(
            snapshot,
            CaptionRenderer::new_for_test().unwrap(),
            ObservedVisibilitySubmitter {
                state: state.clone(),
                observed: None,
            },
        );
        let (logger, writer_ended) = observed_logger();
        let failure = tokio::time::timeout(Duration::from_secs(5), owner.run(&mut pipe, &logger))
            .await
            .expect("genuine quit event did not stop the owner")
            .unwrap_err();
        assert!(
            matches!(&failure, RuntimeFailure::OpenVr(cause)
                if cause.native_stage == "event_process_quit" && cause.native_code == Some(701)),
            "wrong terminal result for {event:?}: {failure:?}"
        );
        assert!(owner.resources_released());
        assert_eq!(
            state.operations.lock().unwrap().as_slice(),
            ["submit:text", "show", "hide"]
        );
        let batches = state.runtime_event_batches.lock().unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].1, 8);
        assert_eq!(batches[0].2, vec![event]);
        core.await.unwrap();
        assert_writer_ends(logger, writer_ended);
    }
}

#[tokio::test(start_paused = true)]
async fn production_owner_empty_scene_stays_settled_during_silent_input() {
    let window = Duration::from_secs(5);
    let (mut pipe, mut parent) = connection();
    let state = Arc::new(OwnedSubmitterState::default());
    let core = tokio::spawn(async move {
        let first = scene(1, vec![block("self:idle-regression", "self", "caption", "", true)]);
        parent.show(first).await;
        parent.ready().await;

        let empty = scene(2, vec![]);
        parent.show(empty).await;
        tokio::time::sleep(window).await;

        assert_eq!(
            parent.said(),
            [
                json!({"type": "applied", "scene": 1}),
                json!({"type": "applied", "scene": 2})
            ]
        );
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        ObservedVisibilitySubmitter {
            state: state.clone(),
            observed: None,
        },
        Duration::from_millis(100),
        Duration::from_millis(500),
        2,
    );

    run_through_window(window, owner.run(&mut pipe, &test_logger())).await;
    core.await.unwrap();
    let operations = state.operations.lock().unwrap().clone();
    assert_eq!(
        operations
            .iter()
            .filter(|operation| operation.starts_with("submit"))
            .count(),
        2,
        "silent empty input repeated frame submission: {operations:?}"
    );
    assert_eq!(
        operations
            .iter()
            .filter(|operation| **operation == "show")
            .count(),
        1,
        "silent empty input re-showed the transparent overlay: {operations:?}"
    );
    assert_eq!(owner.successful_attempt_audit_for_test().len(), 2);
    assert_eq!(owner.readiness_timeout_count_for_test(), 0);
    assert!(owner.resources_released());
}

#[tokio::test(start_paused = true)]
async fn production_owner_submits_new_text_after_idle_without_periodic_redraw() {
    let window = Duration::from_millis(3200);
    let (mut pipe, mut parent) = connection();
    let state = Arc::new(OwnedSubmitterState::default());
    let core_state = state.clone();
    let core = tokio::spawn(async move {
        let snapshot = refreshed(scene(1, vec![block("self:stable", "self", "stable", "", true)]), Some(refresh(1)), None);
        parent.show(snapshot).await;
        parent.ready().await;
        tokio::time::sleep(window).await;
        assert_eq!(
            core_state.operations.lock().unwrap().as_slice(),
            ["submit:text", "show"]
        );
        parent.show(refreshed(scene(2, vec![block("self:stable", "self", "new after idle", "", true)]), Some(refresh(2)), None)).await;
        wait_on_paused_clock("new caption after idle", || {
            core_state.operations.lock().unwrap().len() == 3
        })
        .await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let mut owner = NativePresentationOwner::new(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        ObservedVisibilitySubmitter {
            state: state.clone(),
            observed: None,
        },
    );
    owner.set_readiness_no_progress_timeout_for_test(Duration::from_millis(100));

    run_through_window(window, owner.run(&mut pipe, &test_logger())).await;
    core.await.unwrap();
    assert_eq!(owner.readiness_timeout_count_for_test(), 0);
    assert!(owner.fresh_retry_audit_for_test().is_empty());
    assert_eq!(
        owner.runtime().presentation_diagnostics().render_count_for_test(),
        2
    );
    assert_eq!(
        state.operations.lock().unwrap().as_slice(),
        ["submit:text", "show", "submit:text", "hide"]
    );
}
#[tokio::test]
async fn cached_frame_rehandoff_reuses_completed_texture_without_fresh_progress_credit() {
    let (mut pipe, mut parent) = connection();
    let state = Arc::new(OwnedSubmitterState::default());
    let core_state = state.clone();
    let core = tokio::spawn(async move {
        let snapshot = refreshed(scene(1, vec![block("self:experiment", "self", "stable", "", true)]), Some(episode(1, "self:experiment", NativeQuietTailPhase::Final, 1)), None);
        parent.show(snapshot).await;
        parent.ready().await;

        let mut last_submit_count = 0;
        let mut stable_since = tokio::time::Instant::now();
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let submit_count = core_state
                    .operations
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|operation| operation.starts_with("submit"))
                    .count();
                if submit_count != last_submit_count {
                    last_submit_count = submit_count;
                    stable_since = tokio::time::Instant::now();
                }
                if submit_count >= 2
                    && stable_since.elapsed() >= Duration::from_millis(150)
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "cached rehandoff schedule did not become observably quiescent; submissions={last_submit_count} operations={:?}",
                core_state.operations.lock().unwrap()
            )
        });
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let mut owner = NativePresentationOwner::new_with_profile(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        OwnedSubmitterProbe {
            state: state.clone(),
            fail_submit: false,
            fail_on_submission: None,
            submit_delay: Duration::ZERO,
        },
        QuietTailProfile::P05,
    );
    owner.set_handoff_experiment_for_test(HandoffExperiment::CachedFrameRehandoff);
    owner
        .run(&mut pipe, &test_logger())
        .await
        .unwrap();
    let operations = state.operations.lock().unwrap().clone();
    let submit_count = operations
        .iter()
        .filter(|operation| operation.starts_with("submit"))
        .count();
    assert!(
        submit_count >= 2,
        "expected initial submit plus cached rehandoff: {operations:?}"
    );
    assert!(state.first_texture_ptr.load(Ordering::SeqCst) != 0);
    assert_eq!(
        state.texture_pointer_mismatches.load(Ordering::SeqCst),
        0,
        "cached rehandoff changed texture pointer: {operations:?}"
    );
    assert_eq!(
        owner.successful_attempt_audit_for_test().len(),
        1,
        "cached submissions incorrectly earned fresh progress: {:?}",
        owner.successful_attempt_audit_for_test()
    );
    let retry_audit = owner.fresh_retry_audit_for_test();
    let experiment_facts = retry_audit
        .iter()
        .filter(|fact| fact.2 == "experiment_cached_frame_rehandoff")
        .collect::<Vec<_>>();
    assert!(
        !experiment_facts.is_empty(),
        "no cached rehandoff audit fact: {retry_audit:?}"
    );
    assert!(experiment_facts.iter().all(|fact| fact.3 == 0));
    assert!(
        retry_audit
            .iter()
            .any(|fact| fact.2 == "experiment_expired_unsatisfied" && fact.3 == 0),
        "experimental episode did not expire unsatisfied within its bounded deadline: {retry_audit:?}"
    );
    assert!(owner.resources_released());
    core.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn production_owner_surviving_peer_transition_never_hides_with_delayed_observation() {
    let window = Duration::from_millis(600);
    let (mut pipe, mut parent) = connection();
    let state = Arc::new(OwnedSubmitterState::default());
    let core_state = state.clone();
    let core = tokio::spawn(async move {
        let first = scene(1, vec![
                block("self:ending", "self", "self", "", true),
                block("peer:survives", "peer", "peer", "", true)
            ]);
        parent.show(first).await;
        parent.ready().await;

        let second = scene(2, vec![block("peer:survives", "peer", "peer", "", true)]);
        parent.show(second).await;
        wait_on_paused_clock("surviving-peer-submit", || {
            core_state
                .operations
                .lock()
                .unwrap()
                .iter()
                .filter(|operation| **operation == "submit:text")
                .count()
                == 2
        })
        .await;
        tokio::time::sleep(window).await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let mut owner = NativePresentationOwner::new(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        DelayedVisibilitySubmitter {
            state: state.clone(),
            observed: Mutex::new(None),
            pending: Mutex::new(None),
            delay: Duration::from_millis(50),
        },
    );

    run_through_window(window, owner.run(&mut pipe, &test_logger())).await;
    assert_eq!(
        state.operations.lock().unwrap().as_slice(),
        ["submit:text", "show", "submit:text", "hide"]
    );
    assert!(owner.resources_released());
    core.await.unwrap();
}

#[derive(Debug, PartialEq)]
enum TrackingReceipt {
    Reanchor(SpatialReanchorOutcome),
    Submit(Vec<String>, f64, tokio::time::Instant),
}

struct TrackingProbe {
    outcomes: VecDeque<SpatialReanchorOutcome>,
    receipts: tokio::sync::mpsc::UnboundedSender<TrackingReceipt>,
}

impl OverlayFrameSubmitter for TrackingProbe {
    fn reanchor_spatial_locked(&mut self) -> Result<SpatialReanchorOutcome, OpenVrError> {
        let outcome = self.outcomes.pop_front().expect("unexpected reanchor");
        self.receipts.send(TrackingReceipt::Reanchor(outcome)).unwrap();
        Ok(outcome)
    }

    fn submit_frame(&mut self, frame: &RenderedFrame) -> Result<(), OpenVrError> {
        let shift = frame.sampled_shift();
        let ids = frame.layout().visible_blocks.iter().map(|b| b.id.clone()).collect();
        self.receipts.send(TrackingReceipt::Submit(ids, shift, tokio::time::Instant::now())).unwrap();
        Ok(())
    }

    fn set_overlay_visible(&mut self, _: bool) -> Result<(), OpenVrError> {
        Ok(())
    }
}

async fn receive_tracking(receipts: &mut tokio::sync::mpsc::UnboundedReceiver<TrackingReceipt>) -> TrackingReceipt {
    tokio::time::timeout(Duration::from_secs(2), receipts.recv()).await
        .expect("current scene was not handed off without another snapshot").unwrap()
}

async fn exercise_spatial_scroll_recovery(scheduled_loss: bool) {
    use puripuly_heart_overlay::basic_scroll::Geometry;
    use SpatialReanchorOutcome::{Applied, PoseUnavailable};

    let (mut pipe, mut parent) = connection();
    let (tx, mut receipts) = tokio::sync::mpsc::unbounded_channel();
    let core = tokio::spawn(async move {
        let a = slot_block("self:a", "a", 1, "self", "resident", "", true);
        let b = slot_block("peer:b", "b", 2, "peer", "recovered", "", true);
        let c = slot_block("self:c", "c", 3, "self", "fresh", "", true);
        let snapshot = |revision, blocks| presentation_snapshot(revision, spatial_calibration(), blocks);
        parent.show(snapshot(1, vec![a.clone()])).await;
        parent.ready().await;
        assert_eq!(receive_tracking(&mut receipts).await, TrackingReceipt::Reanchor(Applied));
        assert!(matches!(receive_tracking(&mut receipts).await, TrackingReceipt::Submit(ids, 0., _) if ids == ["self:a"]));
        let mut update = snapshot(2, vec![a, b.clone()]);
        if scheduled_loss {
            update = refreshed(update, None, Some(Refresh { target: Some("peer:b"), ..refresh(1) }));
        }
        parent.show(update).await;
        assert_eq!(receive_tracking(&mut receipts).await, TrackingReceipt::Reanchor(PoseUnavailable));
        if scheduled_loss {
            assert_eq!(receive_tracking(&mut receipts).await, TrackingReceipt::Reanchor(PoseUnavailable));
        }
        assert_eq!(receive_tracking(&mut receipts).await, TrackingReceipt::Reanchor(Applied));
        assert!(matches!(receive_tracking(&mut receipts).await, TrackingReceipt::Submit(ids, 0., _) if ids == ["self:a", "peer:b"]));
        assert!(tokio::time::timeout(Duration::from_millis(240), receipts.recv()).await.is_err(),
            "recovery replayed motion or renewed a retry episode");

        parent.show(snapshot(3, vec![b, c])).await;
        assert_eq!(receive_tracking(&mut receipts).await, TrackingReceipt::Reanchor(Applied));
        let TrackingReceipt::Submit(ids, shift, start) = receive_tracking(&mut receipts).await else { panic!("missing new arrangement") };
        assert_eq!(ids, ["peer:b", "self:c"]);
        assert_eq!(shift, f64::from(Geometry::new(1.).pitch));
        let mut saw_intermediate = false;
        loop {
            let TrackingReceipt::Submit(current, sampled, at) = receive_tracking(&mut receipts).await else { panic!("motion unexpectedly reanchored") };
            assert_eq!(current, ids);
            let elapsed = (at - start).as_secs_f64() * 1000.;
            let x = (elapsed / 130.).min(1.);
            let expected = shift * (1. - x).powi(2) * (1. + 2. * x);
            assert!((sampled - expected).abs() < 1e-6);
            if sampled == 0. {
                assert!((130.0..=131.001).contains(&elapsed), "terminal handoff at {elapsed} ms");
                break;
            }
            saw_intermediate |= sampled > 0. && sampled < shift;
        }
        assert!(saw_intermediate);
    });
    let initial = pipe.first_scene().await.unwrap().unwrap();
    let mut outcomes = VecDeque::from([Applied, PoseUnavailable]);
    if scheduled_loss { outcomes.push_back(PoseUnavailable); }
    outcomes.extend([Applied, Applied]);
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        initial, CaptionRenderer::new_for_test().unwrap(),
        TrackingProbe { outcomes, receipts: tx },
        Duration::from_millis(80), Duration::from_millis(500), 1,
    );
    owner.set_caption_motion_for_test(90.);
    owner.set_readiness_no_progress_timeout_for_test(Duration::from_millis(50));
    let logger = test_logger();
    let result = tokio::time::timeout(Duration::from_secs(5), owner.run(&mut pipe, &logger)).await;
    core.await.unwrap();
    result.expect("owner did not complete shutdown").unwrap();
    assert!(owner.resources_released());
    if scheduled_loss {
        let audit = owner.fresh_retry_audit_for_test();
        assert_eq!(audit.iter().filter(|(_, _, event, _, _)| *event == "due").count(), 2);
        assert_eq!(audit.iter().filter(|(_, _, event, _, _)| *event == "completed").count(), 1);
    }
}

#[tokio::test(start_paused = true)]
async fn production_owner_spatial_scroll_snapshot_loss_recovers_current_scene_without_replay() {
    exercise_spatial_scroll_recovery(false).await;
}

#[tokio::test(start_paused = true)]
async fn production_owner_spatial_scroll_scheduled_loss_recovers_current_scene_without_replay() {
    exercise_spatial_scroll_recovery(true).await;
}

#[tokio::test(start_paused = true)]
async fn production_owner_pose_wait_outlives_no_progress_budget_then_handoffs_same_occupant() {
    let (mut pipe, parent) = connection();
    let state = Arc::new(OwnedSubmitterState::default());
    let core_state = state.clone();
    let pose_available_at = Instant::now() + Duration::from_millis(800);
    let core = tokio::spawn(async move {
        let snapshot = presentation_snapshot(1, spatial_calibration(), vec![block("self:pose-wait", "self", "tracked", "", true)]);
        parent.show(snapshot).await;
        wait_on_paused_clock("initial pose-unavailable reanchor", || {
            core_state.operations.lock().unwrap().contains(&"reanchor")
        })
        .await;
        tokio::time::sleep(Duration::from_millis(350)).await;
        assert!(
            !core_state
                .operations
                .lock()
                .unwrap()
                .contains(&"submit:text"),
            "pose-unavailable wait submitted an unanchored frame"
        );
        tokio::time::sleep(Duration::from_millis(550)).await;
        assert!(
            core_state
                .operations
                .lock()
                .unwrap()
                .contains(&"submit:text"),
            "current occupant was not handed off after pose recovery"
        );
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        PoseRecoverySubmitter {
            state: state.clone(),
            pose_available_at,
            visible: false,
        },
        Duration::from_millis(20),
        Duration::from_millis(100),
        5,
    );
    owner.set_readiness_no_progress_timeout_for_test(Duration::from_millis(250));

    let result = owner
        .run(&mut pipe, &test_logger())
        .await;
    let observed_operations = state.operations.lock().unwrap().clone();
    assert!(
        result.is_ok(),
        "pose recovery owner failed: {result:?}; operations={observed_operations:?}"
    );
    core.await.unwrap();
    let operations = state.operations.lock().unwrap().clone();
    assert_eq!(
        operations
            .iter()
            .filter(|operation| **operation == "submit:text")
            .count(),
        1
    );
    assert!(
        operations
            .iter()
            .filter(|operation| **operation == "reanchor")
            .count()
            > 1
    );
    assert!(owner.resources_released());
}

#[tokio::test]
async fn production_owner_preserves_primary_failure_and_reports_hide_cleanup_failure() {
    let (mut pipe, mut parent) = connection();
    let core = tokio::spawn(async move {
        let snapshot = scene(1, vec![block("self:cleanup-primary", "self", "visible", "", true)]);
        parent.show(snapshot).await;
        parent.ready().await;
        assert_eq!(parent.next().await, json!({"type": "applied", "scene": 1}));
        let failed = parent.next().await;
        assert_eq!(failed["reason"], "openvr_failed");
        assert_eq!(failed["native"]["stage"], "event_process_quit");
        assert_eq!(failed["cleanup"]["native"]["stage"], "cleanup_hide");
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let mut owner = NativePresentationOwner::new(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        CleanupFailureSubmitter {
            state: Arc::new(OwnedSubmitterState::default()),
            emit_fatal_event: true,
            fatal_event_emitted: false,
        },
    );

    let failure = owner
        .run(&mut pipe, &test_logger())
        .await
        .unwrap_err();
    assert!(
        matches!(&failure, RuntimeFailure::OpenVr(cause) if cause.native_stage == "event_process_quit" && cause.native_code == Some(701)),
        "primary terminal cause was replaced: {failure:?}"
    );
    assert!(owner.resources_released());
    core.await.unwrap();
}

#[tokio::test]
async fn production_owner_promotes_hide_cleanup_failure_after_successful_shutdown() {
    let (mut pipe, mut parent) = connection();
    let core = tokio::spawn(async move {
        let snapshot = scene(1, vec![block("self:cleanup-only", "self", "visible", "", true)]);
        parent.show(snapshot).await;
        parent.ready().await;
        parent.leave();
        assert_eq!(parent.next().await, json!({"type": "applied", "scene": 1}));
        let failed = parent.next().await;
        assert_eq!(failed["reason"], "openvr_failed");
        assert_eq!(failed["native"]["stage"], "cleanup_hide");
        assert_eq!(failed.get("cleanup"), None);
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let mut owner = NativePresentationOwner::new(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        CleanupFailureSubmitter {
            state: Arc::new(OwnedSubmitterState::default()),
            emit_fatal_event: false,
            fatal_event_emitted: false,
        },
    );

    let failure = owner
        .run(&mut pipe, &test_logger())
        .await
        .unwrap_err();
    assert!(
        matches!(&failure, RuntimeFailure::OpenVr(cause) if cause.native_stage == "cleanup_hide"),
        "cleanup failure was not terminal: {failure:?}"
    );
    assert!(owner.resources_released());
    core.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn production_owner_readiness_no_progress_escalates_under_snapshot_churn_without_submit() {
    exercise_readiness_no_progress_churn(false).await;
}

#[tokio::test(start_paused = true)]
async fn production_owner_scene_milestones_do_not_reset_no_progress_or_release_gpu_owner() {
    exercise_readiness_no_progress_churn(true).await;
}

async fn exercise_readiness_no_progress_churn(self_scene: bool) {
    let (mut pipe, parent) = connection();
    let churn_sent = Arc::new(AtomicUsize::new(0));
    let core_churn_sent = churn_sent.clone();
    let core = tokio::spawn(async move {
        let first = if self_scene {
            refreshed(scene(1, vec![active_self_block("self:milestones", "synthetic source"),
                    block("peer:timeouts", "peer", "synthetic peer", "", true)]), Some(episode(1, "scene:self", NativeQuietTailPhase::Stream, 1)), Some(episode(1, "peer:timeouts", NativeQuietTailPhase::Final, 1)))
        } else {
            refreshed(scene(1, vec![block("peer:timeouts", "peer", "text", "", true)]), None, Some(refresh(4)))
        };
        parent.show(first).await;
        for _ in 0..150 {
            tokio::time::advance(Duration::from_millis(10)).await;
        }
        let churn_deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        let mut revision = 2_u64;
        while tokio::time::Instant::now() < churn_deadline {
            let text = format!("text-{revision}");
            let snapshot = if self_scene {
                refreshed(scene(revision, vec![active_self_block("self:milestones", &text),
                        block("peer:timeouts", "peer", "synthetic peer", "", true)]), Some(episode(2 * revision - 1, "scene:self", NativeQuietTailPhase::Stream, 2 * revision - 1)), Some(episode(1, "peer:timeouts", NativeQuietTailPhase::Final, 1)))
            } else {
                refreshed(scene(revision, vec![block("peer:timeouts", "peer", &text, "", true)]), None, Some(refresh(revision)))
            };
            if !parent.show(snapshot).await {
                break;
            }
            core_churn_sent.fetch_add(1, Ordering::SeqCst);
            revision += 1;
            tokio::time::advance(Duration::from_millis(1)).await;
        }
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    renderer.set_test_readiness_pending_yields(usize::MAX);
    renderer.set_test_readiness_pending_persists_across_cancellation(true);
    let state = Arc::new(OwnedSubmitterState::default());
    let submitter = OwnedSubmitterProbe {
        state: state.clone(),
        fail_submit: false,
        fail_on_submission: None,
        submit_delay: Duration::ZERO,
    };
    let mut owner = if self_scene {
        NativePresentationOwner::new_with_profile(snapshot, renderer, submitter, QuietTailProfile::P05)
    } else {
        NativePresentationOwner::new_with_retry_policy_for_test(
            snapshot,
            renderer,
            submitter,
            Duration::from_millis(10),
            Duration::from_millis(100),
            2,
        )
    };
    let no_progress_timeout = if self_scene {
        NATIVE_READINESS_NO_PROGRESS_TIMEOUT
    } else {
        Duration::from_millis(2200)
    };
    if !self_scene {
        owner.set_readiness_no_progress_timeout_for_test(no_progress_timeout);
    }
    let started = Instant::now();

    let failure = tokio::time::timeout(
        Duration::from_millis(4000),
        owner.run(&mut pipe, &test_logger()),
    )
    .await
    .expect("readiness no-progress deadline was starved by snapshot churn")
    .unwrap_err();
    let stalled_after = started.elapsed();

    assert_eq!(failure, RuntimeFailure::ReadinessStalled);
    assert_eq!(failure.failure_reason(), "gpu_stalled");
    assert!(
        stalled_after >= no_progress_timeout
            && stalled_after < no_progress_timeout + Duration::from_millis(10),
        "no-progress deadline moved: stalled after {stalled_after:?}"
    );
    assert!(owner.readiness_timeout_count_for_test() > 5);
    assert!(churn_sent.load(Ordering::SeqCst) > 100);
    assert_eq!(
        state
            .operations
            .lock()
            .unwrap()
            .iter()
            .filter(|operation| operation.starts_with("submit"))
            .count(),
        0
    );
    assert!(owner.runtime().state().snapshot().revision > 100);
    assert!(owner.resources_released());
    drop(pipe);
    core.await.unwrap();
    if self_scene {
        assert_eq!(
            owner
                .runtime()
                .presentation_diagnostics()
                .render_count_for_test(),
            1
        );
        assert!(owner
            .fresh_retry_audit_for_test()
            .iter()
            .any(|fact| fact.0 == "self" && fact.1 > 1 && fact.2 == "scheduled"));
        assert!(owner.successful_attempt_audit_for_test().is_empty());
        assert!(owner.fresh_retry_schedules_for_test().is_empty());
    }
}

#[tokio::test]
async fn production_owner_shutdown_records_active_schedule_teardown() {
    let (mut pipe, mut parent) = connection();
    let core = tokio::spawn(async move {
        let first = refreshed(scene(1, vec![block("peer:disconnect", "peer", "text", "", true)]), None, Some(refresh(32)));
        parent.show(first).await;
        parent.ready().await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        OwnedSubmitterProbe {
            state: Arc::new(OwnedSubmitterState::default()),
            fail_submit: false,
            fail_on_submission: None,
            submit_delay: Duration::ZERO,
        },
        Duration::from_millis(100),
        Duration::from_secs(1),
        2,
    );

    owner.run(&mut pipe, &test_logger()).await.unwrap();

    assert_eq!(
        owner
            .fresh_retry_audit_for_test()
            .iter()
            .filter(|fact| fact.0 == "peer" && fact.1 == 32 && fact.2 == "teardown")
            .count(),
        1
    );
    core.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn production_owner_slow_submission_has_no_catch_up_and_expires_cleanly() {
    let window = Duration::from_millis(800);
    let (mut pipe, mut parent) = connection();
    let core = tokio::spawn(async move {
        let first = refreshed(scene(1, vec![block("self:slow", "self", "text", "", true)]), Some(refresh(12)), None);
        parent.show(first).await;
        parent.ready().await;
        tokio::time::sleep(window).await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let state = Arc::new(OwnedSubmitterState::default());
    let mut owner = NativePresentationOwner::new_with_retry_policy_for_test(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        OwnedSubmitterProbe {
            state: state.clone(),
            fail_submit: false,
            fail_on_submission: None,
            submit_delay: Duration::from_millis(20),
        },
        Duration::from_millis(5),
        Duration::from_millis(200),
        2,
    );

    run_through_window(window, owner.run(&mut pipe, &test_logger())).await;

    let audit = owner.fresh_retry_audit_for_test();
    let completions = audit
        .iter()
        .filter(|fact| fact.2 == "completed")
        .collect::<Vec<_>>();
    assert_eq!(completions.len(), 2);
    for pair in completions.windows(2) {
        assert!(pair[1].4 >= pair[0].4 + Duration::from_millis(25));
    }
    assert_eq!(
        state
            .operations
            .lock()
            .unwrap()
            .iter()
            .filter(|operation| operation.starts_with("submit"))
            .count(),
        3
    );
    assert!(!owner.runtime().redraw_requested());
    assert!(owner.resources_released());
    core.await.unwrap();
}

#[tokio::test]
async fn production_owner_releases_resources_on_terminal_submission_failure() {
    let (mut pipe, _parent) = connection();
    let state = Arc::new(OwnedSubmitterState::default());
    let submitter = OwnedSubmitterProbe {
        state: state.clone(),
        fail_submit: true,
        fail_on_submission: None,
        submit_delay: Duration::ZERO,
    };
    let mut owner = NativePresentationOwner::new(
        OverlayPresentationSnapshot::default(),
        CaptionRenderer::new_for_test().unwrap(),
        submitter,
    );

    let failure = owner
        .run(&mut pipe, &test_logger())
        .await
        .unwrap_err();

    assert!(matches!(failure, RuntimeFailure::OpenVr(_)));
    assert!(owner.resources_released());
    assert_eq!(state.drops.load(Ordering::SeqCst), 1);
    assert_eq!(state.operations.lock().unwrap().last(), Some(&"hide"));
}

#[tokio::test(start_paused = true)]
async fn runtime_cancels_pending_idle_hide_when_new_text_arrives() {
    let (mut pipe, mut parent) = connection();
    let core = tokio::spawn(async move {
        parent.show(scene(1, vec![block("self:1", "self", "hello", "", true)])).await;

        parent.ready().await;

        parent.show(scene(2, vec![])).await;

        tokio::time::sleep(Duration::from_millis(250)).await;

        let third = scene(3, vec![block("self:2", "self", "back again", "", true)]);
        parent.show(third).await;

        tokio::time::sleep(Duration::from_millis(650)).await;
    });

    let logger = test_logger();

    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let mut runtime = OverlayRuntime::new(snapshot);
    let mut submitter = RecordingSubmitter::default();

    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    runtime
        .run_event_loop(&mut pipe, &renderer, &mut submitter, &logger)
        .await
        .unwrap();

    core.await.unwrap();

    assert!(!submitter.visibility_changes.contains(&false));
}

#[tokio::test(start_paused = true)]
async fn runtime_submits_text_frame_before_revealing_overlay_after_idle_hide() {
    let (mut pipe, mut parent) = connection();
    let submit_progress = Arc::new(SharedSubmitProgress::default());
    let core_progress = submit_progress.clone();
    let core = tokio::spawn(async move {
        parent.show(scene(1, vec![block("self:1", "self", "hello", "", true)])).await;

        parent.ready().await;

        parent.show(scene(2, vec![])).await;

        tokio::time::sleep(Duration::from_millis(650)).await;

        let third = scene(3, vec![block("self:2", "self", "visible again", "", true)]);
        parent.show(third).await;

        wait_on_paused_clock("reveal-order-text-submit", || {
            core_progress.text_submits.load(Ordering::SeqCst) >= 2
        })
        .await;
    });

    let logger = test_logger();

    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let renderer = CaptionRenderer::new_for_test().unwrap();
    let mut runtime = OverlayRuntime::new(snapshot);
    let mut submitter = RecordingSubmitter::default();
    submitter.progress = Some(submit_progress);

    runtime
        .submit_frame_if_needed(&renderer, &mut submitter, &mut pipe, &logger)
        .await
        .unwrap();
    runtime
        .run_event_loop(&mut pipe, &renderer, &mut submitter, &logger)
        .await
        .unwrap();

    core.await.unwrap();

    let hide_index = submitter
        .operations
        .iter()
        .rposition(|operation| *operation == "hide")
        .expect("expected idle hide before reveal");
    assert_eq!(
        &submitter.operations[hide_index + 1..hide_index + 3],
        &["submit:text", "show"]
    );
}

#[test]
fn cli_refuses_unknown_arguments() {
    let output = Command::new(overlay_binary())
        .arg("--unknown")
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("usage:"));
}

#[test]
fn cli_without_arguments_is_spoken_to_over_standard_input_and_output() {
    let speak = |lines: &str, environment: &[(&str, &str)]| {
        let mut child = Command::new(overlay_binary())
            .envs(environment.iter().copied())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(lines.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(!String::from_utf8_lossy(&output.stderr).contains("private-value"));
        (
            output.status.code(),
            String::from_utf8(output.stdout).unwrap(),
        )
    };
    let start = |contract: u32| {
        let surface = json!({"kind": "steamvr", "compatibility": false, "log_directory": "logs"});
        format!("{}\n", json!({"type": "start", "contract": contract, "surface": surface}))
    };
    let failed = |reason: &str| format!("{{\"type\":\"failed\",\"reason\":\"{reason}\"}}\n");

    assert_eq!(speak("", &[]), (Some(0), String::new()));
    assert_eq!(speak(&start(1), &[]), (Some(10), failed("contract_mismatch")));
    let handoff = "PURIPULY_OVERLAY_HANDOFF_EXPERIMENT";
    let quiet_tail = "PURIPULY_OVERLAY_QUIET_TAIL_PROFILE";
    for environment in [
        &[(handoff, "private-value")][..],
        &[(handoff, "cached_frame_rehandoff"), (quiet_tail, "private-value")],
    ] {
        assert_eq!(
            speak(&start(RENDERER_CONTRACT), environment),
            (Some(1), failed("manifest_invalid"))
        );
    }
}

#[tokio::test(start_paused = true)]
async fn submission_return_after_native_wall_is_expired_not_credited() {
    let (mut pipe, mut parent) = connection();
    let state = Arc::new(OwnedSubmitterState::default());
    let core_state = state.clone();
    let core = tokio::spawn(async move {
        for (revision, generation) in [(1, 1), (2, 3)] {
            let snapshot = refreshed(scene(revision, vec![active_self_block("self:slow-return", &format!("synthetic {revision}"))]), Some(episode(generation, "scene:self", NativeQuietTailPhase::Stream, generation)), None);
            parent.show(snapshot).await;
            if revision == 1 {
                parent.ready().await;
            }
        }
        wait_on_paused_clock("late-return-current-submit", || {
            core_state
                .operations
                .lock()
                .unwrap()
                .iter()
                .filter(|operation| operation.starts_with("submit"))
                .count()
                >= 2
        })
        .await;
    });
    let snapshot = pipe.first_scene().await.unwrap().unwrap();
    let mut owner = NativePresentationOwner::new_with_profile(
        snapshot,
        CaptionRenderer::new_for_test().unwrap(),
        OwnedSubmitterProbe {
            state,
            fail_submit: false,
            fail_on_submission: None,
            submit_delay: Duration::from_millis(550),
        },
        QuietTailProfile::P05,
    );
    owner
        .run(&mut pipe, &test_logger())
        .await
        .unwrap();
    let audit = owner.fresh_retry_audit_for_test();
    assert!(audit
        .iter()
        .any(|fact| fact.1 == 3 && fact.2 == "expired" && fact.3 == 0));
    assert!(!audit.iter().any(|fact| fact.2 == "completed"));
    let submissions = owner.successful_attempt_audit_for_test();
    assert_eq!(submissions.len(), 2);
    assert_eq!(submissions[1].scene_generation, 2);
    assert!(submissions[1].render_generation > submissions[0].render_generation);
    assert!(owner.resources_released());
    core.await.unwrap();
}
