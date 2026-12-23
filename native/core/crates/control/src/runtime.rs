use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use puripuly_audio::program::Program;
use puripuly_audio::{loopback, microphone};
use puripuly_base::speech::LanguageRun;
use puripuly_base::{Channel, Failure, Turn, TurnId};
use puripuly_captions as captions;
use puripuly_gemma as gemma;
use puripuly_listening as listening;
use puripuly_local as local;
use puripuly_models as models;
use puripuly_readings::{Answer as Reading, DictionaryState};
use puripuly_services as services;
use puripuly_settings::Settings;
use puripuly_translation::{self as translation, Answer, Request, Secret, ServiceConfig};
use puripuly_vrchat as vrchat;
use tokio::sync::oneshot;

#[derive(Clone, Debug, PartialEq)]
pub struct Configuration {
    pub settings: Arc<Settings>,
    pub translating: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Part {
    Listening,
    Typing,
    Captions,
    Readings,
    Conversation,
    Translation,
    Models,
    Vrchat,
}

impl Part {
    pub const CLOSING_ORDER: [Self; 8] = [
        Self::Listening,
        Self::Typing,
        Self::Captions,
        Self::Readings,
        Self::Conversation,
        Self::Translation,
        Self::Models,
        Self::Vrchat,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Listening => "listening",
            Self::Typing => "typing",
            Self::Captions => "captions",
            Self::Readings => "readings",
            Self::Conversation => "conversation",
            Self::Translation => "translation",
            Self::Models => "models",
            Self::Vrchat => "vrchat",
        }
    }
}

#[derive(Debug)]
pub enum Submission {
    Admitted {
        turn: TurnId,
        settled: oneshot::Receiver<()>,
    },
    Refused {
        turn: Option<TurnId>,
        code: &'static str,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DictionaryAction {
    Download,
    Delete,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelAction {
    Download(Option<models::Source>),
    Import(PathBuf),
    Delete,
}

#[derive(Clone, Debug, PartialEq)]
pub enum KeyCheck {
    Translation(translation::KeyCheck),
    Recognition(services::KeyCheck),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trial {
    pub microphone: microphone::State,
    pub opened: bool,
    pub frames: u32,
    pub samples: Vec<Heard>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Heard {
    pub level: f64,
    pub probability: f64,
    pub speech: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Recognized {
    pub provider: Arc<str>,
    pub samples: usize,
    pub rate: u32,
    pub text_found: Result<bool, Failure>,
}

#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum Notice {
    Captions(captions::Status),
    CaptionsReport(captions::Report),
    Vrchat(vrchat::Status),
    OscDisabled(bool),
    Dictionary(DictionaryState),
    ReadingsChanged,
    Listening(Channel, listening::State),
    Level(Channel, listening::Reading),
    Microphone(microphone::State),
    Loopback(loopback::Captured),
    Microphones(Arc<microphone::Listing>),
    Models(Arc<models::Snapshot>),
    Processor(Channel, local::Status),
    Gpu(local::Status),
    Gemma(Arc<gemma::Status>),
    Turn(Arc<Turn>),
    Withdrawn(TurnId),
    ChatboxSent(Option<TurnId>),
    Failed {
        failure: Failure,
        channel: Option<Channel>,
        turn: Option<TurnId>,
    },
}

pub struct Configured {
    pub failures: Vec<Failure>,
    pub taken_up: Pin<Box<dyn Future<Output = Vec<Failure>> + Send>>,
}

pub trait Runtime: Send + Sync + 'static {
    fn configure(&self, configuration: Configuration) -> impl Future<Output = Configured> + Send;

    fn use_service(
        &self,
        service: Option<ServiceConfig>,
    ) -> impl Future<Output = Result<(), Failure>> + Send;

    fn probe(&self, request: Request) -> impl Future<Output = Result<Answer, Failure>> + Send;

    fn verify(
        &self,
        check: KeyCheck,
        key: Secret,
    ) -> impl Future<Output = Result<(), Failure>> + Send;

    fn submit_line(&self, text: &str) -> impl Future<Output = Submission> + Send;

    fn composing(&self, active: bool);

    fn capture(&self, channel: Channel, on: bool) -> impl Future<Output = listening::State> + Send;

    fn retry_capture(&self) -> impl Future<Output = listening::State> + Send;

    fn measure(&self, channel: Channel, on: bool);

    fn try_microphone(
        &self,
        choice: microphone::Choice,
        limit: Duration,
    ) -> impl Future<Output = Trial> + Send;

    fn probe_recognition(
        &self,
        channel: Channel,
        sound: Arc<[f32]>,
        rate: u32,
    ) -> impl Future<Output = Result<Recognized, Failure>> + Send;

    fn outputs(&self) -> impl Future<Output = Result<Vec<String>, Failure>> + Send;

    fn programs(&self) -> impl Future<Output = Vec<Program>> + Send;

    fn model(
        &self,
        package: models::Package,
        action: ModelAction,
    ) -> impl Future<Output = Result<(), Failure>> + Send;

    fn cancel_model(&self, package: models::Package) -> impl Future<Output = bool> + Send;

    fn check_models(&self) -> impl Future<Output = ()> + Send;

    fn look_for_gpus(&self) -> impl Future<Output = local::Status> + Send;

    fn restart_gpu(&self) -> impl Future<Output = local::Status> + Send;

    fn gemma_adapters(&self) -> impl Future<Output = Vec<gemma::Adapter>> + Send;

    fn prepare_gemma(
        &self,
        download: bool,
    ) -> impl Future<Output = Result<Arc<gemma::Status>, Failure>> + Send;

    fn cancel_gemma(&self) -> impl Future<Output = bool> + Send;

    fn show_captions(&self, on: bool) -> impl Future<Output = captions::Status> + Send;

    fn lock_captions(
        &self,
        locked: bool,
    ) -> impl Future<Output = Result<captions::Status, captions::Unavailable>> + Send;

    fn recentre_captions(&self) -> impl Future<Output = ()> + Send;

    fn calibrate(
        &self,
        edit: captions::CalibrationEdit,
    ) -> impl Future<Output = Result<captions::Status, captions::Unavailable>> + Send;

    fn annotate(&self, text: &Arc<str>, language: &str, heard: &[LanguageRun]) -> Reading;

    fn rediscover(&self) -> impl Future<Output = vrchat::Rediscovery> + Send;

    fn show_avatar(&self, state: vrchat::AvatarState);

    fn dictionary(
        &self,
        action: DictionaryAction,
    ) -> impl Future<Output = Result<(), Failure>> + Send;

    fn cancel_dictionary(&self) -> bool;

    fn check_dictionary(&self);

    fn close(&self, part: Part) -> impl Future<Output = Result<(), Failure>> + Send;
}
