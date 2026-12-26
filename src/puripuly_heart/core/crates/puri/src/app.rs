use puripuly_base::Failure;
use puripuly_messages::request::{Method, RequestError, Subscription};
use puripuly_messages::{Map, Message, Need, OperationStatus};
use puripuly_secrets::Secret;
use tokio::sync::mpsc;

pub trait App: Send + Sync + 'static {
    fn request(&self, method: Method) -> impl Future<Output = Result<Map, RequestError>> + Send;

    fn follow(
        &self,
        wanted: Subscription,
    ) -> impl Future<Output = Result<mpsc::Receiver<Map>, RequestError>> + Send;

    fn text(&self, message: &Message) -> Option<String>;

    fn open_settings(&self, section: &str, provider: Option<&str>) -> bool;

    fn enter_key(&self, credential: &str, value: Secret) -> impl Future<Output = Checked> + Send;

    fn talk(&self, on: bool) -> impl Future<Output = Done> + Send;

    fn log(&self) -> impl Future<Output = Option<Vec<u8>>> + Send;
}

#[derive(Clone, Debug, PartialEq)]
pub enum Checked {
    Verified,
    Replaced,
    Failed {
        message: Option<Message>,
        failure: Option<Box<Failure>>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Done {
    pub status: OperationStatus,
    pub code: Option<String>,
    pub message: Option<Message>,
    pub needs: Option<Need>,
    pub diagnostic_id: Option<String>,
}

impl Done {
    pub fn new(status: OperationStatus) -> Self {
        Self {
            status,
            code: None,
            message: None,
            needs: None,
            diagnostic_id: None,
        }
    }

    pub fn applied() -> Self {
        Self::new(OperationStatus::Applied)
    }

    pub(crate) fn code(mut self, code: &str) -> Self {
        self.code = Some(code.to_owned());
        self
    }

    pub(crate) fn told(mut self, message: &str) -> Self {
        self.message = Some(Message::new(message));
        self
    }
}
