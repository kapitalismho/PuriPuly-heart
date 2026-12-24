use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const PHOTO_CONTRACT: u32 = 1;
pub const MOST_BLOCKS: usize = 4096;

pub type FileId = [String; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhotoBackend {
    Openvr,
    Probe,
    Offscreen,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhotoStart {
    pub contract: u32,
    pub backend: PhotoBackend,
    pub model: PathBuf,
    pub runtime: PathBuf,
    pub wrist_calibration: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_directory: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum ToPhoto {
    #[serde(rename = "start")]
    Start(PhotoStart),
    #[serde(rename = "photo_snapshot")]
    Snapshot { revision: u64, photo: Option<Photo> },
    #[serde(rename = "photo_prepare")]
    Prepare(PrepareRequest),
    #[serde(rename = "photo_haptic")]
    Haptic {
        photo_id: String,
        attempt_id: u64,
        block_id: u64,
    },
    #[serde(rename = "photo_probe_pull")]
    ProbePull { photo_id: String, event_id: String },
    #[serde(rename = "photo_probe_hide")]
    ProbeHide { photo_id: String },
    #[serde(rename = "photo_debug_export")]
    DebugExport { photo_id: String, label: String },
    #[serde(rename = "photo_debug_quiesce")]
    DebugQuiesce { request_id: String },
    #[serde(rename = "photo_debug_preview_source")]
    DebugPreviewSource { photo_id: String },
    #[serde(rename = "shutdown")]
    Shutdown,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum FromPhoto {
    #[serde(rename = "photo_ready")]
    Ready,
    #[serde(rename = "photo_state_received")]
    StateReceived {
        photo_id: Option<String>,
        attempt_id: u64,
        revision: u64,
        block_count: usize,
    },
    #[serde(rename = "photo_prepared")]
    Prepared(PreparedFiles),
    #[serde(rename = "photo_prepare_failed")]
    PrepareFailed {
        photo_id: String,
        attempt_id: u64,
        code: String,
    },
    #[serde(rename = "photo_pull")]
    Pull { photo_id: String, event_id: String },
    #[serde(rename = "photo_hidden")]
    Hidden { photo_id: String },
    #[serde(rename = "photo_first_block_drawn")]
    FirstBlockDrawn {
        photo_id: String,
        attempt_id: u64,
        block_id: u64,
    },
    #[serde(rename = "photo_image_timing")]
    ImageTiming {
        photo_id: String,
        attempt_id: u64,
        block_id: u64,
        stage: String,
        duration_ms: f64,
    },
    #[serde(rename = "photo_interaction")]
    Interaction {
        photo_id: String,
        attempt_id: u64,
        #[serde(flatten)]
        measured: Map<String, Value>,
    },
    #[serde(rename = "photo_shutdown_complete")]
    ShutdownComplete,
    #[serde(rename = "photo_debug_quiescent")]
    DebugQuiescent { request_id: String },
    #[serde(rename = "photo_debug_wrist_calibrated")]
    DebugWristCalibrated { calibration: Value },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrepareRequest {
    pub photo_id: String,
    pub attempt_id: u64,
    pub source_path: String,
    pub output_dir: String,
    pub expected_file_id: FileId,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreparedFiles {
    pub photo_id: String,
    pub attempt_id: u64,
    pub source_path: PathBuf,
    pub jpeg_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub scale: f64,
    pub offset_x: u32,
    pub offset_y: u32,
    pub preparation_ms: f64,
    pub decode_ms: f64,
    pub resize_ms: f64,
    pub jpeg_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhotoPhase {
    Offer,
    Preparing,
    Requesting,
    Completed,
    CompletedCorrected,
    Partial,
    NoText,
    Failed,
    Limited,
    Expired,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhotoImage {
    pub path: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhotoPreparation {
    pub block_id: u64,
    pub bbox: [f64; 4],
    pub source: Option<String>,
    pub source_line_count: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayoutHint {
    Bubble,
    Strip,
    Heading,
    HeadingLeft,
    HeadingRight,
    Item,
    Left,
    Center,
    Right,
    #[default]
    #[serde(other)]
    Auto,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FontHint {
    Sans,
    Round,
    Hand,
    Auto,
    #[default]
    #[serde(other)]
    Legacy,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhotoBlock {
    pub block_id: u64,
    pub bbox: [f64; 4],
    pub source: String,
    #[serde(default, skip_serializing_if = "LayoutHint::is_auto")]
    pub layout: LayoutHint,
    #[serde(default, skip_serializing_if = "FontHint::is_legacy")]
    pub font: FontHint,
    pub translation: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Photo {
    pub photo_id: String,
    pub path: String,
    pub file_size: u64,
    pub expected_file_id: FileId,
    pub shutter_unix_ms: u64,
    pub attempt_id: u64,
    #[serde(default)]
    pub target_language: Option<String>,
    pub phase: PhotoPhase,
    pub offer_open: bool,
    pub visible: bool,
    pub image: Option<PhotoImage>,
    pub preparations: Vec<PhotoPreparation>,
    pub blocks: Vec<PhotoBlock>,
    pub excluded_blocks: Vec<u64>,
    pub failure_code: Option<String>,
    pub first_block_drawn: bool,
}

impl LayoutHint {
    fn is_auto(&self) -> bool {
        *self == Self::Auto
    }
}

impl FontHint {
    fn is_legacy(&self) -> bool {
        *self == Self::Legacy
    }
}

impl Photo {
    pub fn can_pull(&self) -> bool {
        self.offer_open
            || self.attempt_id > 0
                && matches!(
                    self.phase,
                    PhotoPhase::Preparing
                        | PhotoPhase::Requesting
                        | PhotoPhase::Completed
                        | PhotoPhase::CompletedCorrected
                        | PhotoPhase::Partial
                        | PhotoPhase::NoText
                )
    }
}
