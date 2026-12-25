use puripuly_base::Channel;
use puripuly_messages::MicrophoneWay;
use puripuly_settings::Settings;
use serde_json::{Map, Value, json};

use crate::diagnostics::Diagnostic;
use crate::receipt::{Outcome, Status};

pub const MOST_CANDIDATES: usize = 4;
pub const CANDIDATE_SECONDS: f64 = 3.0;

const VR_DRIVERS: [&[&str]; 4] = [
    &["virtual desktop audio"],
    &["steam streaming microphone"],
    &["oculus virtual audio device"],
    &[
        "picostreamingmicrophone",
        "pico streaming virtual audio",
        "pico streaming audio microphone array",
        "pico streaming audio wave microphone array",
    ],
];
const LABEL_CHARACTERS: usize = 160;
const PROBABILITIES_KEPT: usize = 16;
const AUDIBLE: f64 = 0.001;
const RECOGNITION_SAMPLE_SECONDS: f64 = 26336.0 / 22050.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CaptureState {
    #[default]
    Stopped,
    WaitingForModel,
    WaitingForProvider,
    Starting,
    Running,
    Stopping,
    Faulted,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CaptureStatus {
    pub state: CaptureState,
    pub wanted: bool,
    pub provider: Option<String>,
    pub provider_failed: bool,
    pub failure_reason: Option<String>,
    pub target_reason: Option<String>,
    pub can_retry: bool,
    pub failure: Option<Diagnostic>,
    pub device: Option<DeviceInUse>,
    pub recognizer: Option<Recognizer>,
    pub credential: Option<bool>,
    pub voice_failures: Vec<VoiceFailure>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recognizer {
    pub model: Option<&'static str>,
    pub backend: Option<String>,
    pub device: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VoiceFailure {
    pub target: String,
    pub action: String,
    pub failure: Diagnostic,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceInUse {
    Microphone {
        name: String,
        host_api: String,
        way: MicrophoneWay,
        fallback: bool,
    },
    Output {
        name: String,
        fallback: bool,
    },
    Program {
        name: String,
        kind: String,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TestState {
    #[default]
    Off,
    Pending,
    Ready,
    Failed,
    Stopping,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TestedChannel {
    pub state: TestState,
    pub failure_reason: Option<&'static str>,
    pub failure: Option<Diagnostic>,
    pub device: Option<DeviceInUse>,
    pub level: f64,
    pub probability: f64,
    pub speech: bool,
    pub threshold: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudioTest {
    pub own: TestedChannel,
    pub peer: TestedChannel,
    pub restore: Vec<Channel>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub host_api: String,
    pub device: String,
    pub index: usize,
    pub current: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tried {
    pub candidate: Candidate,
    pub opened: bool,
    pub frames: u32,
    pub threshold: Option<f64>,
    pub samples: Vec<TriedSample>,
    pub elapsed_ms: u64,
    pub failure_code: Option<&'static str>,
    pub failure: Option<Diagnostic>,
    pub device: Option<DeviceInUse>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriedSample {
    pub level: f64,
    pub probability: f64,
    pub speech: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Restoration {
    #[default]
    NotNeeded,
    Restored,
    Skipped,
    Failed,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Diagnosis {
    pub host_api: String,
    pub device: String,
    pub tried: Vec<Tried>,
    pub own: Restoration,
    pub peer: Restoration,
    pub failure_code: Option<&'static str>,
    pub cancelled: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum RecognitionProbe {
    Heard {
        provider: String,
        samples: usize,
        rate: u32,
        result: Probed,
    },
    Failed(Diagnostic),
    Cancelled,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Probed {
    Succeeded,
    Empty(Diagnostic),
    Failed(Diagnostic),
}

impl CaptureState {
    fn as_str(self) -> &'static str {
        match self {
            Self::Stopped => "stopped",
            Self::WaitingForModel => "admission_pending",
            Self::WaitingForProvider => "provider_pending",
            Self::Starting => "starting",
            Self::Running => "running",
            Self::Stopping => "stopping",
            Self::Faulted => "faulted",
        }
    }
}

impl CaptureStatus {
    fn provider_status(&self) -> &'static str {
        match self.state {
            CaptureState::Stopped => "detached",
            CaptureState::WaitingForModel | CaptureState::WaitingForProvider => "pending",
            CaptureState::Starting | CaptureState::Running => "ready",
            CaptureState::Stopping => "releasing",
            CaptureState::Faulted if self.provider_failed => "failed",
            CaptureState::Faulted => "detached",
        }
    }

    fn runs(&self) -> bool {
        self.state == CaptureState::Running
    }

    fn details(&self, channel: Channel) -> Value {
        let mut details = json!({
            "state": self.state.as_str(),
            "provider_status": self.provider_status(),
            "desired_active": self.wanted,
            "effective_active": self.runs(),
            "provider_id": self.provider,
            "failure_reason": self.failure_reason,
            "has_source": self.runs(),
            "failure_diagnostics": self.failure.as_ref().map(Diagnostic::to_json),
            "device": self.device.as_ref().map(DeviceInUse::to_json),
        });
        if channel == Channel::Peer {
            details["target_reason"] = json!(self.target_reason);
            details["retry_available"] = self.can_retry.into();
        }
        details
    }
}

impl DeviceInUse {
    pub fn to_json(&self) -> Value {
        match self {
            Self::Microphone {
                name,
                host_api,
                way,
                fallback,
            } => json!({
                "kind": "input_device",
                "name": name,
                "host_api": host_api,
                "way": way,
                "default_fallback": fallback,
                "metadata_availability": "observed",
            }),
            Self::Output { name, fallback } => json!({
                "kind": "output_device",
                "name": name,
                "default_fallback": fallback,
            }),
            Self::Program { name, kind } => json!({
                "kind": "process",
                "name": name,
                "process_kind": kind,
                "default_fallback": false,
            }),
        }
    }
}

pub(crate) fn capture_channel(
    settings: &Settings,
    channel: Channel,
    status: Option<&CaptureStatus>,
) -> Value {
    let intent = &settings.intent;
    let (provider, route) = match channel {
        Channel::Own => (&intent.stt.provider, intent.translation.self_voice_route),
        Channel::Peer => (
            &intent.peer_stt.provider,
            intent.translation.peer_voice_route,
        ),
    };
    let direct = settings.uses_direct_voice(channel);
    let running = status.filter(|status| status.runs());
    let used = running.and_then(|status| status.provider.as_deref());
    let recognizer = running.and_then(|status| status.recognizer.as_ref());
    let mut answer = json!({
        "selected_provider": if direct { route.as_str() } else { provider.as_str() },
        "runtime_provider": used,
        "capture_attached_provider": used,
        "desired_active": status.is_some_and(|status| status.wanted),
        "effective_active": running.is_some(),
        "pending_handoff": false,
        "failure_reason": status.and_then(|status| status.failure_reason.as_deref()),
        "provider_status": status.map(CaptureStatus::provider_status),
        "capture": status.map(|status| status.details(channel)),
        "provider": recognizer.map(|recognizer| {
            json!({
                "channel": channel.as_str(),
                "provider_id": used,
                "model_id": recognizer.model,
                "effective_backend": recognizer.backend,
                "device_id": recognizer.device,
            })
        }),
    });
    if direct {
        let credential = status.and_then(|status| status.credential);
        answer["credential_status"] = match credential {
            None => "unknown",
            Some(true) => "available",
            Some(false) => "missing",
        }
        .into();
        answer["credential_available"] = json!(credential);
        answer["voice_channel_active"] = running.is_some().into();
        answer["voice_target_failures"] = status
            .map_or(&[][..], |status| &status.voice_failures)
            .iter()
            .map(|voice| {
                json!({
                    "target_language": voice.target,
                    "code": voice.failure.field("code"),
                    "action": voice.action,
                    "diagnostic_id": voice.failure.field("diagnostic_id"),
                })
            })
            .collect();
    }
    answer
}

pub(crate) fn channels(
    settings: &Settings,
    captures: Option<(&CaptureStatus, &CaptureStatus)>,
) -> Value {
    json!({
        "self": capture_channel(settings, Channel::Own, captures.map(|both| both.0)),
        "peer": capture_channel(settings, Channel::Peer, captures.map(|both| both.1)),
    })
}

pub fn ineffective(
    settings: &Settings,
    captures: (&CaptureStatus, &CaptureStatus),
) -> Option<Value> {
    let Value::Object(mut channels) = channels(settings, Some(captures)) else {
        return None;
    };
    channels.retain(|_, channel| {
        channel["selected_provider"] != channel["runtime_provider"]
            && !channel["failure_reason"].is_null()
    });
    (!channels.is_empty()).then(|| {
        json!({
            "status": "degraded",
            "reason": "selected_provider_not_effective",
            "channels": channels,
        })
    })
}

impl TestState {
    fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Pending => "pending",
            Self::Ready => "ready",
            Self::Failed => "failed",
            Self::Stopping => "stopping",
        }
    }
}

impl TestedChannel {
    fn brief(&self) -> Value {
        json!({
            "state": self.state.as_str(),
            "failure_reason": self.failure_reason,
            "failure_type": null,
            "device": self.device.as_ref().map_or_else(|| json!({}), DeviceInUse::to_json),
            "meter_level": self.level,
            "speech_probability": self.probability,
            "speech_detected": self.speech,
            "speech_threshold": self.threshold,
        })
    }

    fn to_json(&self) -> Value {
        let mut channel = self.brief();
        channel["diagnostics"] = json!(self.failure.as_ref().map(Diagnostic::to_json));
        channel["device_metadata_availability"] = metadata(self.device.as_ref()).into();
        channel["recovery_diagnostics"] = json!([]);
        no_others(&mut channel);
        channel
    }
}

fn metadata(device: Option<&DeviceInUse>) -> &'static str {
    match device {
        Some(DeviceInUse::Microphone { .. }) => "observed",
        _ => "unknown",
    }
}

fn no_others(answer: &mut Value) {
    answer["secondary_diagnostics"] = json!([]);
    answer["secondary_omitted_count"] = 0.into();
    answer["secondary_truncated"] = false.into();
}

impl AudioTest {
    pub fn channel(&mut self, channel: Channel) -> &mut TestedChannel {
        match channel {
            Channel::Own => &mut self.own,
            Channel::Peer => &mut self.peer,
        }
    }

    pub fn state(&self) -> &'static str {
        let is = |state: TestState| self.own.state == state || self.peer.state == state;
        let both = |state: TestState| self.own.state == state && self.peer.state == state;
        if is(TestState::Stopping) {
            "stopping"
        } else if is(TestState::Pending) {
            "pending"
        } else if both(TestState::Ready) {
            "ready"
        } else if is(TestState::Ready) {
            "degraded"
        } else if is(TestState::Failed) {
            "failed"
        } else {
            "off"
        }
    }

    pub fn to_json(&self) -> Value {
        self.with_channels(TestedChannel::to_json)
    }

    pub(crate) fn brief(&self) -> Value {
        self.with_channels(TestedChannel::brief)
    }

    fn with_channels(&self, shown: fn(&TestedChannel) -> Value) -> Value {
        let state = self.state();
        let open = |channel: &TestedChannel| channel.state == TestState::Ready;
        json!({
            "state": state,
            "desired_active": matches!(state, "pending" | "ready" | "degraded"),
            "effective_active": open(&self.own) || open(&self.peer),
            "channels": { "self": shown(&self.own), "peer": shown(&self.peer) },
            "restore_capture": self
                .restore
                .iter()
                .map(|channel| channel.as_str())
                .collect::<Vec<_>>(),
        })
    }
}

fn label(text: &str) -> String {
    text.chars()
        .filter(|character| !character.is_control())
        .collect::<String>()
        .trim()
        .chars()
        .take(LABEL_CHARACTERS)
        .collect()
}

fn vr_driver(name: &str) -> Option<usize> {
    let name = name.to_lowercase();
    VR_DRIVERS
        .iter()
        .position(|names| names.iter().any(|driver| name.contains(driver)))
}

pub fn candidates(
    mut found: Vec<Candidate>,
    saved_host_api: &str,
    saved_device: &str,
) -> Vec<Candidate> {
    let saved_device = saved_device.to_lowercase();
    found.sort_by_key(|candidate| {
        (
            !candidate.current,
            vr_driver(&candidate.device).is_none(),
            candidate.device.to_lowercase() != saved_device,
            crate::fields::actual_host_api(&candidate.host_api)
                != crate::fields::actual_host_api(saved_host_api),
            candidate.index,
        )
    });
    let mut drivers = [false; VR_DRIVERS.len()];
    let mut place = |candidate: &Candidate| {
        let first = vr_driver(&candidate.device)
            .is_some_and(|driver| !std::mem::replace(&mut drivers[driver], true));
        if candidate.current {
            0
        } else if first {
            1
        } else {
            2
        }
    };
    let mut placed: Vec<(u8, Candidate)> = found
        .into_iter()
        .map(|candidate| (place(&candidate), candidate))
        .collect();
    placed.sort_by_key(|(place, _)| *place);
    placed.truncate(MOST_CANDIDATES);
    placed.into_iter().map(|(_, candidate)| candidate).collect()
}

impl Candidate {
    fn id(&self) -> String {
        format!("input-{}", self.index)
    }
}

impl Tried {
    pub fn new(candidate: Candidate) -> Self {
        Self {
            candidate,
            opened: false,
            frames: 0,
            threshold: None,
            samples: Vec::new(),
            elapsed_ms: 0,
            failure_code: None,
            failure: None,
            device: None,
        }
    }

    fn speech(&self) -> bool {
        self.samples.iter().any(|sample| sample.speech)
    }

    fn rank(&self) -> u8 {
        if self.failure_code.is_some() {
            0
        } else if self.speech() {
            3
        } else if self.frames > 0 {
            2
        } else {
            u8::from(self.opened)
        }
    }

    fn peak(&self) -> f64 {
        self.samples
            .iter()
            .fold(0.0, |peak, sample| sample.level.max(peak))
    }

    fn probabilities(&self) -> (Option<f64>, Option<f64>) {
        let all = || self.samples.iter().map(|sample| sample.probability);
        (all().reduce(f64::min), all().reduce(f64::max))
    }

    fn silent(&self) -> bool {
        self.samples.iter().any(|sample| sample.level <= AUDIBLE)
    }

    fn to_json(&self) -> Value {
        let candidate = &self.candidate;
        let (lowest, highest) = self.probabilities();
        let mut kept: Vec<f64> = Vec::new();
        for sample in &self.samples {
            if kept.len() < PROBABILITIES_KEPT && !kept.contains(&sample.probability) {
                kept.push(sample.probability);
            }
        }
        let mut answer = json!({
            "id": candidate.id(),
            "input_host_api": label(&candidate.host_api),
            "input_device": label(&candidate.device),
            "device_index": candidate.index,
            "current_route": candidate.current,
            "opened": self.opened,
            "frames_received": self.frames > 0,
            "frame_count": self.frames,
            "vad_sample_count": self.samples.len(),
            "silence_observed": self.silent(),
            "speech_detected": self.speech(),
            "peak_level": self.peak(),
            "speech_probability_min": lowest,
            "speech_probability_max": highest,
            "speech_threshold": self.threshold,
            "observed_speech_probabilities": kept,
            "elapsed_ms": self.elapsed_ms,
            "failure_code": self.failure_code,
            "cleanup_complete": true,
            "diagnostics": self.failure.as_ref().map(Diagnostic::to_json),
            "device": self.device.as_ref().map(DeviceInUse::to_json),
            "device_metadata_availability": metadata(self.device.as_ref()),
            "recovery_diagnostics": [],
        });
        no_others(&mut answer);
        answer
    }

    pub fn line(&self) -> String {
        let candidate = &self.candidate;
        let (_, highest) = self.probabilities();
        let millionths = |value: f64| (value * 1_000_000.0) as i64;
        format!(
            "[Capture] audio_diagnose_candidate target_index={} candidate_current_route={} \
             opened={} frames_received={} frame_count={} vad_sample_count={} silence_observed={} \
             speech_detected={} level_ppm={} speech_probability_ppm={} elapsed_ms={} \
             audio_failure_code={} cleanup_complete=true",
            candidate.index,
            candidate.current,
            self.opened,
            self.frames > 0,
            self.frames,
            self.samples.len(),
            self.silent(),
            self.speech(),
            millionths(self.peak()),
            millionths(highest.unwrap_or_default()),
            self.elapsed_ms,
            self.failure_code.unwrap_or("none"),
        )
    }
}

impl Restoration {
    fn as_str(self) -> &'static str {
        match self {
            Self::NotNeeded => "not_needed",
            Self::Restored => "restored",
            Self::Skipped => "skipped",
            Self::Failed => "failed",
        }
    }
}

impl Diagnosis {
    fn completed(&self) -> bool {
        !self.tried.is_empty()
    }

    fn best(&self) -> Option<&Tried> {
        self.tried
            .iter()
            .rev()
            .max_by_key(|tried| tried.rank())
            .filter(|tried| tried.rank() > 0)
    }

    pub fn line(&self) -> String {
        format!(
            "[Capture] audio_diagnose_completed count={} cleanup_complete=true \
             audio_restore_self={} audio_restore_peer={} audio_failure_code={} outcome={}",
            self.tried.len(),
            self.own.as_str(),
            self.peer.as_str(),
            self.failure_code.unwrap_or("none"),
            if self.cancelled {
                "cancelled"
            } else {
                "completed"
            },
        )
    }
}

impl From<&Diagnosis> for Outcome {
    fn from(diagnosis: &Diagnosis) -> Self {
        let restored =
            diagnosis.own != Restoration::Failed && diagnosis.peer != Restoration::Failed;
        let best = diagnosis.best();
        let status = if diagnosis.cancelled {
            Status::Cancelled
        } else if !restored {
            Status::Failed
        } else if best.is_some_and(|tried| tried.rank() >= 2) {
            Status::Applied
        } else {
            Status::ActionRequired
        };
        let state = if diagnosis.cancelled {
            "cancelled"
        } else if diagnosis.completed() {
            "completed"
        } else {
            "unavailable"
        };
        let failure_code = diagnosis
            .failure_code
            .or_else(|| (!restored).then_some("restore_failed"));
        let mut answer = json!({
            "state": state,
            "scope": "local_capture_vad",
            "current_route": {
                "input_host_api": label(&diagnosis.host_api),
                "input_device": label(&diagnosis.device),
            },
            "candidates": diagnosis.tried.iter().map(Tried::to_json).collect::<Vec<_>>(),
            "selected_candidate_id": best.map(|tried| tried.candidate.id()),
            "selection_basis": best.map(|tried| match tried.rank() {
                1 => "opened",
                2 => "frames",
                _ => "speech",
            }),
            "cleanup_complete": true,
            "restoration": {
                "self": diagnosis.own.as_str(),
                "peer": diagnosis.peer.as_str(),
            },
            "failure_code": failure_code,
            "bounds": {
                "max_candidates": MOST_CANDIDATES,
                "candidate_timeout_s": CANDIDATE_SECONDS,
            },
        });
        no_others(&mut answer);
        Outcome::new(status)
            .with("recognition", "not_exercised")
            .with("settings_changed", false)
            .with("diagnosis", answer)
    }
}

impl Outcome {
    pub fn capture(
        settings: &Settings,
        channel: Channel,
        status: &CaptureStatus,
        action: Option<&str>,
    ) -> Self {
        let told = |status| Self::new(status);
        let outcome = match status.state {
            CaptureState::Stopped if !status.wanted => told(Status::Applied),
            CaptureState::Running if status.failure_reason.is_none() => told(Status::Applied),
            _ => match action {
                Some(action) => told(Status::ActionRequired).with("action", action),
                None => told(Status::Degraded),
            },
        };
        outcome.with("channel", capture_channel(settings, channel, Some(status)))
    }

    pub fn nothing_to_retry() -> Self {
        Self::new(Status::Rejected).with("reason", "no_faulted_process_capture")
    }

    pub fn audio_test_started(test: &AudioTest) -> Self {
        let outcome = match test.state() {
            "ready" => Self::new(Status::Applied),
            "off" | "stopping" => Self::new(Status::Cancelled),
            "pending" | "degraded" => Self::new(Status::Degraded),
            _ => Self::new(Status::ActionRequired).with("action", "select_available_audio_devices"),
        };
        outcome.with("audio_test", test.to_json())
    }

    pub fn audio_test_stopped(test: &AudioTest) -> Self {
        Self::new(Status::Applied).with("audio_test", test.to_json())
    }

    pub fn recognition_probe(
        settings: &Settings,
        channel: Channel,
        revisions: (u64, u64),
        probe: RecognitionProbe,
    ) -> Self {
        let intent = &settings.intent;
        let languages = &intent.languages;
        let (provider, language, mode) = match channel {
            Channel::Own => (
                &intent.stt.provider,
                languages.source_language.as_str(),
                "manual",
            ),
            Channel::Peer => (
                &intent.peer_stt.provider,
                languages.effective_peer_source(),
                languages.peer_source_mode.as_str(),
            ),
        };
        let scope = if provider.as_str() == "rolling_free" {
            "single_eligible_rolling_member"
        } else {
            "isolated_configured_backend_session"
        };
        let mut details = Map::from_iter([
            ("channel".to_owned(), channel.as_str().into()),
            ("captured_generation".to_owned(), Value::Null),
            ("current_generation".to_owned(), Value::Null),
            ("captured_settings_revision".to_owned(), revisions.0.into()),
            ("current_settings_revision".to_owned(), revisions.1.into()),
            ("final_event".to_owned(), Value::Null),
            ("configured_provider".to_owned(), provider.as_str().into()),
            ("exercised_provider".to_owned(), Value::Null),
            ("recognition_scope".to_owned(), scope.into()),
            ("configured_language".to_owned(), language.into()),
            ("source_mode".to_owned(), mode.into()),
            (
                "fixture_duration_seconds".to_owned(),
                RECOGNITION_SAMPLE_SECONDS.into(),
            ),
        ]);
        for name in [
            "accuracy",
            "capture",
            "translation",
            "output_delivery",
            "display",
        ] {
            details.insert(name.to_owned(), "not_exercised".into());
        }
        let mut put = |name: &str, value: Value| details.insert(name.to_owned(), value);
        let no_result = Some("recognition_probe_no_final_result");
        let (mut status, mut result, mut code, failure) = match probe {
            RecognitionProbe::Heard {
                provider,
                samples,
                rate,
                result,
            } => {
                let final_event = if provider == "gemini_transcribe" {
                    "final_recognition_unit"
                } else {
                    "authoritative_turn_final"
                };
                put("exercised_provider", provider.into());
                put("input_samples", samples.into());
                put("sample_rate_hz", rate.into());
                put("cleanup_complete", true.into());
                let (status, result, code, failure) = match result {
                    Probed::Succeeded => {
                        put("final_event", final_event.into());
                        (Status::Applied, "succeeded", None, None)
                    }
                    Probed::Empty(failure) => (Status::Failed, "empty", no_result, Some(failure)),
                    Probed::Failed(failure) => (Status::Failed, "failed", no_result, Some(failure)),
                };
                put("recognition_execution_result", result.into());
                (status, result, code, failure)
            }
            RecognitionProbe::Failed(failure) => (
                Status::Failed,
                "failed",
                Some("recognition_probe_failed"),
                Some(failure),
            ),
            RecognitionProbe::Cancelled => (Status::Cancelled, "cancelled", None, None),
        };
        if revisions.0 != revisions.1 && status != Status::Cancelled {
            (status, result, code) = (Status::Failed, "stale", Some("stale_provider_completion"));
        }
        put("secondary_diagnostics", json!([]));
        put("recognition_result", result.into());
        if let Some(code) = code {
            put("error", json!({ "code": code }));
        }
        if let Some(failure) = failure {
            put("failure_category", failure.field("category"));
            put("diagnostic_id", failure.field("diagnostic_id"));
            put("diagnostics", failure.to_json());
        }
        Self { status, details }
    }
}
