use std::sync::Arc;

use puripuly_base::{Channel, Failure, Turn, TurnId};
use puripuly_captions as captions;
use puripuly_readings::{Answer as Reading, DictionaryState};
use puripuly_settings::Settings;
use puripuly_translation::{Answer, KeyCheck, Request, Secret, ServiceConfig};
use puripuly_vrchat as vrchat;
use tokio::sync::oneshot;

#[derive(Clone, Debug, PartialEq)]
pub struct Configuration {
    pub settings: Arc<Settings>,
    pub translating: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Part {
    Typing,
    Captions,
    Readings,
    Conversation,
    Translation,
    Vrchat,
}

impl Part {
    pub const CLOSING_ORDER: [Self; 6] = [
        Self::Typing,
        Self::Captions,
        Self::Readings,
        Self::Conversation,
        Self::Translation,
        Self::Vrchat,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Typing => "typing",
            Self::Captions => "captions",
            Self::Readings => "readings",
            Self::Conversation => "conversation",
            Self::Translation => "translation",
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

#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum Notice {
    Captions(captions::Status),
    CaptionsReport(captions::Report),
    Vrchat(vrchat::Status),
    OscDisabled(bool),
    Dictionary(DictionaryState),
    ReadingsChanged,
    Turn(Arc<Turn>),
    Withdrawn(TurnId),
    ChatboxSent(Option<TurnId>),
    Failed {
        failure: Failure,
        channel: Option<Channel>,
        turn: Option<TurnId>,
    },
}

pub trait Runtime: Send + Sync + 'static {
    fn configure(&self, configuration: Configuration) -> impl Future<Output = Vec<Failure>> + Send;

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

    fn annotate(&self, text: &Arc<str>, language: &str) -> Reading;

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
