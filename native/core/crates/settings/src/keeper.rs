use std::sync::Arc;

use puripuly_base::{Failure, FailureCategory};
use tokio::sync::{mpsc, oneshot};

use crate::{Settings, State};

pub type Edit = Box<dyn FnOnce(&mut State) + Send>;

pub struct Keep {
    pub edit: Edit,
    pub kept: oneshot::Sender<Result<Arc<Settings>, Failure>>,
}

#[derive(Clone)]
pub struct Keeper(mpsc::UnboundedSender<Keep>);

impl Keeper {
    pub fn new() -> (Self, mpsc::UnboundedReceiver<Keep>) {
        let (keeps, inbox) = mpsc::unbounded_channel();
        (Self(keeps), inbox)
    }

    pub async fn keep(
        &self,
        edit: impl FnOnce(&mut State) + Send + 'static,
    ) -> Result<Arc<Settings>, Failure> {
        let (kept, answer) = oneshot::channel();
        let _ = self.0.send(Keep {
            edit: Box::new(edit),
            kept,
        });
        answer.await.unwrap_or_else(|_| {
            Err(Failure::new(
                "settings",
                "save",
                "settings_owner_closed",
                FailureCategory::Persistence,
            ))
        })
    }
}
