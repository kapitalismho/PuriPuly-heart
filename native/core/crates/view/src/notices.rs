use puripuly_messages::{Message, Notice, NoticeAction};

use crate::captions;
use crate::status::{
    CaptionsStatus, GemmaFailure, GemmaNotice, GpuNotice, GpuNoticeAction, GpuNoticeStatus,
    NoticeStatus, RecognitionNotice,
};

const NAMED_RECOGNITION_MODELS: [&str; 4] = [
    "cohere-transcribe-2.0-nano-q8-0-transcribe-cpu",
    "gigaam-v4-e2e-rnnt-q8-0-transcribe-cpu",
    "fun-asr-nano-2512-q8-0-transcribe-cpu",
    "kanaria-v1.0-ja-q8",
];
const WORK_FIRST: [&str; 3] = ["managed_gemma", "gpu", "local_stt"];

#[derive(Clone, Debug, Default)]
pub struct NoticeOrder {
    arrived: Vec<String>,
    first: Option<String>,
}

impl NoticeOrder {
    pub fn section(&mut self, status: &NoticeStatus, captions: &CaptionsStatus) -> Vec<Notice> {
        let mut notices = current(status, captions);
        notices.sort_by_key(|notice| {
            self.arrived
                .iter()
                .position(|id| *id == notice.id)
                .unwrap_or(self.arrived.len())
        });
        self.arrived.clear();
        self.arrived
            .extend(notices.iter().map(|notice| notice.id.clone()));
        let working = WORK_FIRST.into_iter().find_map(|id| {
            notices
                .iter()
                .position(|notice| notice.id == id && notice.working)
        });
        let first = working.or_else(|| {
            notices
                .iter()
                .position(|notice| Some(&notice.id) == self.first.as_ref())
        });
        if let Some(first) = first {
            notices[..=first].rotate_right(1);
        }
        self.first = notices.first().map(|notice| notice.id.clone());
        notices
    }
}

fn current(status: &NoticeStatus, captions: &CaptionsStatus) -> Vec<Notice> {
    let plain = |id: &str, message: &str, tone: &str| notice(id, Message::new(message), tone);
    [
        status
            .managed_auth_pending
            .then(|| plain("managed_auth", "dashboard.managed_auth_pending", "info")),
        status.recognition.as_ref().map(recognition),
        status.gpu.as_ref().map(gpu),
        status.gemma.map(gemma),
        captions.fell_back_to_desktop.then(|| {
            plain(
                "overlay_fallback",
                "dashboard.overlay_session_fallback_desktop",
                "info",
            )
        }),
        status
            .vrchat_osc_disabled
            .then(|| plain("vrchat_osc", "dashboard.vrchat_osc_disabled", "warning")),
        captions::failure_message(captions)
            .map(|message| notice("overlay_failure", message, "error")),
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn notice(id: &str, message: Message, tone: &str) -> Notice {
    Notice {
        id: id.to_owned(),
        message,
        tone: tone.to_owned(),
        progress_percent: None,
        working: false,
        action: None,
    }
}

fn recognition(status: &RecognitionNotice) -> Notice {
    let about = |key: &str, model: &str| {
        let message = Message::new(format!("dashboard.local_stt_notice_{key}"));
        if NAMED_RECOGNITION_MODELS.contains(&model) {
            message.with("model", Message::new(format!("local_stt.model.{model}")))
        } else {
            message.with("model", model)
        }
    };
    let plain = |key: &str| Message::new(format!("dashboard.local_stt_notice_{key}"));
    let (message, tone) = match status {
        RecognitionNotice::OwnLoading => (plain("self_loading"), "info"),
        RecognitionNotice::PeerLoading => (plain("peer_loading"), "info"),
        RecognitionNotice::StartFailed => (plain("start_failed"), "error"),
        RecognitionNotice::Missing { model } => (about("missing_model", model), "warning"),
        RecognitionNotice::Invalid { model } => (about("invalid_model", model), "warning"),
        RecognitionNotice::DownloadFailed { model } => {
            (about("download_failed_model", model), "error")
        }
        RecognitionNotice::Downloading { model, percent } => {
            let message = match percent {
                Some(percent) => {
                    about("downloading_progress_model", model).with("percent", i64::from(*percent))
                }
                None => about("downloading_model", model),
            };
            return Notice {
                progress_percent: *percent,
                working: true,
                ..notice("local_stt", message, "info")
            };
        }
    };
    notice("local_stt", message, tone)
}

fn gpu(status: &GpuNotice) -> Notice {
    let (key, tone, percent) = match status.status {
        GpuNoticeStatus::DiscoveryFailed => ("discovery_failed", "error", None),
        GpuNoticeStatus::Unsupported => ("unsupported", "warning", None),
        GpuNoticeStatus::UnavailableDevice => ("unavailable_device", "warning", None),
        GpuNoticeStatus::NotInstalled => ("not_installed", "warning", None),
        GpuNoticeStatus::Invalid => ("invalid", "warning", None),
        GpuNoticeStatus::Installing { percent } => ("installing", "info", Some(percent)),
        GpuNoticeStatus::CudaPreparation { percent } => ("cuda_preparation", "info", Some(percent)),
        GpuNoticeStatus::InstallFailed => ("install_failed", "error", None),
        GpuNoticeStatus::ActivationFailed => ("activation_failed", "error", None),
    };
    let message = with_percent(Message::new(format!("dashboard.gpu_notice.{key}")), percent);
    Notice {
        progress_percent: percent,
        working: matches!(status.status, GpuNoticeStatus::Installing { .. }),
        action: status.action.map(|action| NoticeAction {
            id: action.as_str().to_owned(),
            label: matches!(
                action,
                GpuNoticeAction::Rediscover | GpuNoticeAction::Restart
            )
            .then(|| Message::new(format!("dashboard.gpu_action.{}", action.as_str()))),
        }),
        ..notice("gpu", message, tone)
    }
}

fn gemma(status: GemmaNotice) -> Notice {
    let (key, tone, percent, working) = match status {
        GemmaNotice::Checking => ("checking", "info", None, true),
        GemmaNotice::Downloading { percent } => ("downloading", "info", Some(percent), true),
        GemmaNotice::DownloadingRuntime { percent } => {
            ("runtime_download", "info", Some(percent), true)
        }
        GemmaNotice::Preparing => ("preparing", "info", None, true),
        GemmaNotice::Failed(GemmaFailure::RuntimeFiles) => {
            ("runtime_files_failed", "error", None, false)
        }
        GemmaNotice::Failed(GemmaFailure::GpuOnly) => ("gpu_only_failed", "error", None, false),
        GemmaNotice::Failed(GemmaFailure::Other) => ("failed", "error", None, false),
        GemmaNotice::Cancelled => ("cancelled", "warning", None, false),
    };
    let message = Message::new(format!("dashboard.managed_gemma_notice.{key}"));
    let message = if matches!(status, GemmaNotice::DownloadingRuntime { .. }) {
        message.with("backend", "CUDA")
    } else {
        message
    };
    Notice {
        progress_percent: percent,
        working,
        action: working.then(|| NoticeAction {
            id: "cancel".to_owned(),
            label: Some(Message::new("model_assets.action.cancel")),
        }),
        ..notice("managed_gemma", with_percent(message, percent), tone)
    }
}

fn with_percent(message: Message, percent: Option<u8>) -> Message {
    match percent {
        Some(percent) => message.with("percent", i64::from(percent)),
        None => message,
    }
}
