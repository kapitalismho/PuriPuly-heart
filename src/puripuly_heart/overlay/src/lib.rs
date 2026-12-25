pub mod basic_scroll;
mod frame_cycle;
pub mod logging;
pub mod openvr;
pub mod photo;
pub mod pipe;
pub mod presentation;
pub mod quiet_tail;
pub mod readings;
pub mod renderer;
mod retry_episode;
pub mod runtime;
mod runtime_diagnostics;
pub use runtime_diagnostics::{NativeCause, NativeFailure};
mod spatial_policy;
pub mod state;
pub mod turn_motion;
#[cfg(windows)]
mod win_wait;

pub use logging::OverlayLogger;
pub use openvr::{
    submit_texture, FakeOpenVr, OpenVrError, OpenVrEventClass, OpenVrOutputAdapter, OpenVrOverlay,
    OpenVrRuntimeEvent, OverlayAnchorMode, OverlayFrameSubmitter, OverlayPlacementPolicy,
    SpatialReanchorOutcome, OPENVR_EVENT_DRIVER_REQUESTED_QUIT, OPENVR_EVENT_OVERLAY_HIDDEN,
    OPENVR_EVENT_OVERLAY_SHOWN, OPENVR_EVENT_PROCESS_QUIT, OPENVR_EVENT_QUIT,
};
pub use pipe::{Line, Pipe, PipeError};
pub use presentation::{
    AdapterIdentity, AdapterMatch, CompositorAttribution, PendingPresentationDiagnostics,
    PhysicalHmdVisibility, PresentationBackend, PresentationCause, PresentationCauseChannel,
    PresentationCauseKind, PresentationCauses, PresentationCorrelation,
    PresentationDiagnosticRecord, PresentationDiagnostics, PresentationOutcome, PresentationStage,
    PresentationStrategy, ReadinessCancellation, ReadinessOutcome,
};
pub use quiet_tail::{
    resolve_quiet_tail_profile, resolve_quiet_tail_profile_from_env, QuietTailProfile,
    QUIET_TAIL_PROFILE_ENV,
};
#[cfg(windows)]
pub use renderer::WindowsBundledFontCollection;
pub use renderer::{
    bundled_font_dir_candidates, runtime_bundled_font_dirs, BlockBounds, BundledFaceId,
    BundledFaceSet, CaptionBlock, CaptionBlockVariant, CaptionChannel, CaptionDebugOverlay,
    CaptionLayoutPolicy, CaptionLayoutResult, CaptionLineLayout, CaptionPresentation,
    CaptionRenderError, CaptionRenderer, DamageBand, FontFallbackReason, FontLanguageBucket,
    FontResolver, FontSource, FontWeight, RenderedFrame, ScrollSource, ResolvedFontStyle, SpeakerDividerBand,
    SpeakerStyle, StyleBucketSourceCount, TextFamilyKey, TextLocaleKey, TextStyleDescriptor,
    TextStyleKey, VisibleCaptionBlock, BUNDLED_FONT_FILE_NAMES,
};
pub use runtime::{
    run_cli, NativePresentationOwner, OverlayRuntime, RuntimeFailure,
    StartupError, NATIVE_FRESH_RETRY_CADENCE, NATIVE_FRESH_RETRY_DEADLINE,
    NATIVE_FRESH_RETRY_MAX_COMPLETED, NATIVE_READINESS_NO_PROGRESS_TIMEOUT,
};
pub use state::{
    NativeFreshRenderGenerations, OverlayCalibration, OverlayPresentationBlock,
    OverlayPresentationBlockVariant, OverlayPresentationCalibration, OverlayPresentationSnapshot,
    OverlayScene, OverlaySlot, OverlayState, OverlayStateSnapshot, SemanticRetirementFrontier,
};
