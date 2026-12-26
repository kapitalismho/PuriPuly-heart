use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use puripuly_accounts as accounts;
use puripuly_audio::program::Program;
use puripuly_audio::{loopback, microphone};
use puripuly_base::speech::LanguageRun;
use puripuly_base::{Channel, Failure, PhotoStatus, Turn, TurnId};
use puripuly_captions as captions;
use puripuly_gemma as gemma;
use puripuly_link as link;
use puripuly_listening as listening;
use puripuly_local as local;
use puripuly_models as models;
use puripuly_photo::Calibration;
use puripuly_puri::Puri;
use puripuly_readings::{Answer as Reading, DictionaryState};
use puripuly_scene as scene;
use puripuly_services as services;
use puripuly_settings::{ProcessTarget, Settings};
use puripuly_signin::chatgpt;
use puripuly_translation::{self as translation, Answer, Request, Secret, ServiceConfig};
use puripuly_voice as voice;
use puripuly_vrchat as vrchat;
use tokio::sync::oneshot;

pub type Show = Box<dyn Fn(&str) -> bool + Send + Sync>;
pub type MayStore = Box<dyn Fn() -> bool + Send + Sync>;

#[derive(Clone, Debug, PartialEq)]
pub struct Configuration {
    pub settings: Arc<Settings>,
    pub translating: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Part {
    Chat,
    Voice,
    Link,
    Listening,
    Typing,
    Captions,
    Photos,
    Readings,
    Conversation,
    Translation,
    Models,
    Vrchat,
    Accounts,
}

impl Part {
    pub const CLOSING_ORDER: [Self; 13] = [
        Self::Chat,
        Self::Voice,
        Self::Link,
        Self::Listening,
        Self::Typing,
        Self::Captions,
        Self::Photos,
        Self::Readings,
        Self::Conversation,
        Self::Translation,
        Self::Models,
        Self::Vrchat,
        Self::Accounts,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Voice => "voice_input",
            Self::Link => "direct_link",
            Self::Listening => "listening",
            Self::Typing => "typing",
            Self::Captions => "captions",
            Self::Photos => "photos",
            Self::Readings => "readings",
            Self::Conversation => "conversation",
            Self::Translation => "translation",
            Self::Models => "models",
            Self::Vrchat => "vrchat",
            Self::Accounts => "accounts",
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

#[derive(Clone, PartialEq, Eq)]
pub enum LinkOrder {
    Start,
    Stop,
    Invite,
    Join(String),
}

#[derive(Clone, PartialEq, Eq)]
pub enum LinkAnswer {
    Done,
    Invitation(String),
    Joined(bool),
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

#[derive(Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum Notice {
    Captions(captions::Status),
    CaptionsReport(captions::Report),
    Vrchat(vrchat::Status),
    OscDisabled(bool),
    Wish(vrchat::Ticket, vrchat::Wish),
    Dictionary(DictionaryState),
    ReadingsChanged,
    Listening(Channel, listening::State),
    Level(Channel, listening::Reading),
    Microphone(microphone::State),
    Loopback(loopback::Captured),
    Microphones(Arc<microphone::Listing>),
    Models,
    Processor(Channel, local::Status),
    Gpu(local::Status),
    Gemma(Arc<gemma::Status>),
    Turn(Arc<Turn>),
    Withdrawn(TurnId),
    ChatboxSent(Option<TurnId>),
    Managed(accounts::Status),
    ManagedKeyChanged,
    TrialUsedUp,
    ChatGptMoved,
    PhotoMoved,
    ChatMoved,
    Voice(voice::Status),
    Command(voice::Report),
    LinkMoved,
    LinkSpeech(link::Speech),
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

    fn missing_program(
        &self,
        program: &ProcessTarget,
    ) -> impl Future<Output = Option<&'static str>> + Send;

    fn model(
        &self,
        package: models::Package,
        action: ModelAction,
    ) -> impl Future<Output = Result<(), Failure>> + Send;

    fn cancel_model(&self, package: models::Package) -> impl Future<Output = bool> + Send;

    fn check_models(&self) -> impl Future<Output = ()> + Send;
    fn model_snapshot(&self) -> Arc<models::Snapshot>;

    fn gpu_status(&self) -> local::Status;

    fn look_for_gpus(&self) -> impl Future<Output = ()> + Send;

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

    fn avatar_decided(&self, ticket: vrchat::Ticket, applied: bool);

    fn dictionary(
        &self,
        action: DictionaryAction,
    ) -> impl Future<Output = Result<(), Failure>> + Send;

    fn cancel_dictionary(&self) -> bool;

    fn check_dictionary(&self);

    fn open_page(&self, url: &str) -> bool;

    fn sign_in_managed(
        &self,
        request: accounts::SignIn,
    ) -> impl Future<Output = Result<(), accounts::Refusal>> + Send;

    fn cancel_managed_sign_in(&self) -> bool;

    fn sign_out_managed(
        &self,
        source: accounts::Source,
    ) -> impl Future<Output = Result<(), accounts::Refusal>> + Send;

    fn prepare_managed(&self) -> impl Future<Output = Result<(), accounts::Refusal>> + Send;

    fn refresh_managed(
        &self,
    ) -> impl Future<Output = (accounts::Status, Result<(), accounts::Refusal>)> + Send;

    fn sign_in_openrouter(
        &self,
        show: Show,
    ) -> impl Future<Output = Result<puripuly_secrets::Secret, Failure>> + Send;

    fn chatgpt(&self) -> chatgpt::Status;

    fn look_at_chatgpt(&self) -> impl Future<Output = ()> + Send;

    fn sign_in_chatgpt(
        &self,
        show: Show,
        may_store: MayStore,
    ) -> impl Future<Output = Result<chatgpt::SignedIn, chatgpt::SignInFailed>> + Send;

    fn sign_out_chatgpt(&self) -> impl Future<Output = chatgpt::SignedOut> + Send;

    fn key_changed(&self);

    fn photo(&self) -> PhotoStatus;

    fn photo_status(&self, refresh: bool) -> impl Future<Output = PhotoStatus> + Send;

    fn test_photo(&self) -> impl Future<Output = Result<&'static str, Calibration>> + Send;

    fn scene(&self) -> Option<scene::Status>;

    fn chat(&self) -> Option<Puri>;

    fn voice_status(&self) -> voice::Status;

    fn apply_voice_input(&self) -> impl Future<Output = voice::Status> + Send;

    fn interpret(&self, transcript: String) -> impl Future<Output = voice::Decision> + Send;

    fn carried_out(&self, turn: voice::Turn, receipt: voice::Receipt);

    fn reserve_microphone(&self, reserved: bool) -> impl Future<Output = ()> + Send;

    fn link_status(&self) -> link::Status;

    fn direct_link(
        &self,
        order: LinkOrder,
    ) -> impl Future<Output = Result<LinkAnswer, link::Stopped>> + Send;

    fn close(&self, part: Part) -> impl Future<Output = Result<(), Failure>> + Send;
}
