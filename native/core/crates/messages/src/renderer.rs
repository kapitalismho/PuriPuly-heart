use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;

use crate::Channel;

pub const RENDERER_CONTRACT: u32 = 18;
pub const MAX_SCENE_BYTES: usize = 1024 * 1024;
pub const MAX_NOTICE_CHARACTERS: usize = 160;

tagged_lines! {
    enum ToRenderer by "type" {
        Start(Start) = "start",
        Scene(Arc<Scene>) = "scene",
        Notice(Notice) = "notice",
        ClearNotice = "clear_notice",
        Bounds(Bounds) = "bounds",
        Look(Look) = "look",
        Interaction(Interaction) = "interaction",
    }
    enum FromRenderer by "type" {
        Ready = "ready",
        Applied { scene: u64, } = "applied",
        Failed(RendererFailure) = "failed",
        Stopped { reason: StopReason, } = "stopped",
        Moved(Bounds) = "moved",
        Interaction(Interaction) = "interaction",
    }
    enum Surface by "kind" {
        Steamvr { compatibility: bool, log_directory: PathBuf, } = "steamvr",
        Desktop {
            locale: String,
            bounds: Bounds,
            look: Look,
            mode: InteractionMode,
        } = "desktop",
    }
}

objects! {
    struct Start {
        contract: u32,
        surface: Surface,
    }
    #[derive(Copy)]
    struct Bounds {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    }
    #[derive(Copy)]
    struct Look {
        background_alpha: f64,
        swap_caption_languages: bool,
    }
    #[derive(Copy, Eq, Hash)]
    struct Interaction {
        mode: InteractionMode,
    }
    #[derive(Eq, Hash)]
    struct Notice {
        text: String,
        ttl_ms: u64,
    }
    #[derive(Eq, Hash)]
    struct Scene {
        number: u64,
        calibration: Calibration,
        blocks: Vec<Block>,
    } defaulted {
        refresh: Refreshes,
        retirement_frontiers: Vec<Publication>,
        speaker_divider: bool,
        lower_slot: bool,
    }
    struct Calibration {
        anchor: String,
        offset_x: f64,
        offset_y: f64,
        distance: f64,
        text_scale: f64,
        background_alpha: f64,
    }
    #[derive(Eq, Hash)]
    struct Block {
        id: String,
        occupant_key: String,
        appearance_seq: u64,
        channel: Channel,
        block_variant: BlockVariant,
        primary_text: Arc<str>,
        secondary_text: Arc<str>,
        secondary_enabled: bool,
    } optional {
        primary_language: Arc<str>,
        secondary_language: Arc<str>,
        speaker_style: SpeakerStyle,
        publication: Publication,
        primary_reading_text: Arc<str>,
        primary_readings: Arc<[ReadingSpan]>,
        secondary_reading_text: Arc<str>,
        secondary_readings: Arc<[ReadingSpan]>,
        expires_at_ms: u64,
    } defaulted {
        peer_primary_is_source: bool,
        primary_reading_eligible: bool,
        secondary_reading_eligible: bool,
    }
    #[derive(Eq, Hash)]
    struct ReadingSpan {
        start: usize,
        end: usize,
        text: String,
    } optional {
        reading: String,
        language: String,
        scheme: ReadingScheme,
    }
    #[derive(Eq, Hash)]
    struct Publication {
        scope: Arc<str>,
        generation: u64,
        order: u64,
        index: u64,
    }
    #[derive(Default, Eq, Hash)]
    struct Refreshes {
    } optional {
        own = "self": Refresh,
        peer: Refresh,
    }
    #[derive(Eq, Hash)]
    struct Refresh {
        generation: u64,
    } optional {
        target: RefreshTarget,
    }
    #[derive(Eq, Hash)]
    struct RefreshTarget {
        id: String,
        phase: RefreshPhase,
        episode: u64,
    }
    #[derive(Eq, Hash)]
    struct RendererFailure {
        reason: FailureReason,
    } optional {
        phase: RendererPhase,
        native: NativeFailure,
        cleanup: CleanupFailure,
    }
    #[derive(Eq, Hash)]
    struct CleanupFailure {
        reason: FailureReason,
    } optional {
        native: NativeFailure,
    }
    #[derive(Eq, Hash)]
    struct NativeFailure {
        stage: String,
        code: Option<i32>,
    } optional {
        secondary: NativeCause,
    }
    #[derive(Eq, Hash)]
    struct NativeCause {
        stage: String,
        code: Option<i32>,
    }
}

defined_names! {
    enum BlockVariant {
        ActiveSelf = "active_self",
        ActivePeer = "active_peer",
        Finalized = "finalized",
    }
    enum SpeakerStyle {
        Gray = "gray",
        Gold = "gold",
        Cyan = "cyan",
        Coral = "coral",
        Blue = "blue",
    }
    enum ReadingScheme {
        Furigana = "furigana",
        RevisedRomanization = "rr",
        Pinyin = "pinyin",
    }
    enum RefreshPhase {
        Stream = "stream",
        Final = "final",
    }
    enum InteractionMode {
        Edit = "edit",
        PassThrough = "pass_through",
    }
    enum StopReason {
        RuntimeQuit = "runtime_quit",
        DriverRequestedQuit = "driver_requested_quit",
    }
    enum RendererPhase {
        Launched = "launched",
        Connected = "connected",
        BoundsConfirmed = "bounds_confirmed",
        VisibleConfirmed = "visible_confirmed",
        Ready = "ready",
    }
    enum FailureReason {
        StartInvalid = "manifest_invalid",
        ContractMismatch = "contract_mismatch",
        SteamvrNotInstalled = "steamvr_not_installed",
        SteamvrNotRunning = "steamvr_not_running",
        HmdNotFound = "hmd_not_found",
        OpenvrInitFailed = "openvr_init_failed",
        RendererInitFailed = "renderer_init_failed",
        GpuReadinessLate = "gpu_readiness_late",
        GpuReadinessCancelled = "gpu_readiness_cancelled",
        GpuQueryFailed = "gpu_query_failed",
        GpuStalled = "gpu_stalled",
        BridgeFailed = "bridge_failed",
        RenderFailed = "render_failed",
        OpenvrFailed = "openvr_failed",
        RuntimeDisconnected = "runtime_disconnected",
        Stopped = "stopped",
        ShutdownCleanupFailed = "shutdown_cleanup_failed",
        WindowRevealLost = "window_reveal_lost",
        WindowBoundsFailed = "window_bounds_failed",
        WindowConfigurationFailed = "window_configuration_failed",
        RuntimeCrashed = "runtime_crashed",
        Unknown = "unknown",
    }
}

impl Refreshes {
    pub fn is_empty(&self) -> bool {
        crate::schema::is_default(self)
    }
}

impl Eq for Calibration {}

impl Hash for Calibration {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.anchor.hash(state);
        for number in [
            self.offset_x,
            self.offset_y,
            self.distance,
            self.text_scale,
            self.background_alpha,
        ] {
            (number + 0.0).to_bits().hash(state);
        }
    }
}

impl Default for Calibration {
    fn default() -> Self {
        Self {
            anchor: "head_locked".to_owned(),
            offset_x: 0.0,
            offset_y: -0.45,
            distance: 1.1,
            text_scale: 1.0,
            background_alpha: 0.24,
        }
    }
}
