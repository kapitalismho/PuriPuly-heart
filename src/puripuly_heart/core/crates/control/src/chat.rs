use std::pin::Pin;
use std::sync::Arc;

use puripuly_base::Channel;
use puripuly_catalog::{Outcome, Status};
use puripuly_messages::request::{Method, RequestError, Subscription};
use puripuly_messages::{
    Command, CommandResult, DictationResult, Feed, Map, Message, NavigationState, OperationStatus,
};
use puripuly_puri::{App, Checked, Done, Puri};
use puripuly_secrets::Secret;
use puripuly_settings::VerifiedProvider;
use puripuly_view::{known, render};
use tokio::sync::mpsc;

use crate::answer::{Answer, Shown};
use crate::client::capture;
use crate::core::{Core, Plan, Shared};
use crate::runtime::Runtime;
use crate::schedule::SessionId;
use crate::start::Control;
use crate::work;

const UNAVAILABLE: &str = "agent_chat.unavailable";

impl From<Done> for Answer {
    fn from(done: Done) -> Self {
        Self {
            outcome: Outcome::new(match done.status {
                OperationStatus::Running => Status::Running,
                OperationStatus::Applied => Status::Applied,
                OperationStatus::Noop => Status::Noop,
                OperationStatus::Degraded => Status::Degraded,
                OperationStatus::Rejected => Status::Rejected,
                OperationStatus::PersistenceFailed => Status::PersistenceFailed,
                OperationStatus::Failed => Status::Failed,
                OperationStatus::ActionRequired => Status::ActionRequired,
                OperationStatus::Cancelled => Status::Cancelled,
                OperationStatus::Interrupted => Status::Interrupted,
            }),
            shown: Shown {
                code: done.code,
                message: done.message,
                needs: done.needs,
                diagnostic_id: done.diagnostic_id,
                ..Shown::new(done.status)
            },
            failure: None,
        }
    }
}

impl From<Answer> for Done {
    fn from(answer: Answer) -> Self {
        let shown = answer.shown;
        Self {
            status: shown.status,
            code: shown.code,
            message: shown.message,
            needs: shown.needs,
            diagnostic_id: shown.diagnostic_id,
        }
    }
}

fn checked(refused: Option<&Answer>) -> Checked {
    match refused {
        None => Checked::Verified,
        Some(answer) if answer.shown.status == OperationStatus::Cancelled => Checked::Replaced,
        Some(answer) => Checked::Failed {
            message: answer.shown.message.clone(),
            failure: answer.failure.clone(),
        },
    }
}

type Asking = Pin<Box<dyn Future<Output = Answer> + Send>>;

fn asking<A: Into<Answer>>(asked: impl Future<Output = A> + Send + 'static) -> Asking {
    Box::pin(async { asked.await.into() })
}

fn ask(puri: &Puri, command: Command) -> Asking {
    match command {
        Command::ChatPrepare => puri.prepare(),
        Command::ChatCancel => puri.cancel(),
        Command::ChatReset => puri.reset(),
        Command::ChatSend(given) => return asking(puri.send(given.text, given.diagnostic_id)),
        Command::ChatConfirm(given) => return asking(puri.confirm(given.card)),
        Command::ChatDismiss(given) => return asking(puri.dismiss(given.card)),
        Command::ChatEnterKey(given) => {
            return asking(puri.enter_key(given.card, Secret::from(given.value)));
        }
        Command::ChatSendReport(given) => return asking(puri.send_report(given.card)),
        Command::ChatOpenSetup(given) => {
            let opened = puri.open_setup(given.action);
            return Box::pin(async {
                match opened.await {
                    Ok(setup) => Answer::returning(CommandResult::Setup(setup)),
                    Err(done) => done.into(),
                }
            });
        }
        Command::ChatDictationStart(given) => {
            return asking(puri.start_dictation(given.base.unwrap_or_default()));
        }
        Command::ChatDictationStop(given) => {
            let stopped = puri.stop_dictation(given.send.unwrap_or(false));
            return Box::pin(async {
                let (done, text) = stopped.await;
                let mut answer = Answer::from(done);
                if answer.shown.status == OperationStatus::Applied {
                    answer.shown.result = Some(CommandResult::Dictation(DictationResult { text }));
                }
                answer
            });
        }
        _ => unreachable!("only the commands of the chat are asked of Puri"),
    }
    Box::pin(std::future::ready(Answer::applied()))
}

impl<R: Runtime> Shared<R> {
    pub fn chat(self: &Arc<Self>, command: Command, session: SessionId) -> Plan<R> {
        let shared = self.clone();
        Plan::begun(move |_| {
            let puri = shared.runtime.chat();
            let starts = matches!(command, Command::ChatDictationStart(_));
            let asked = puri.as_ref().map(|puri| ask(puri, command));
            async move {
                let answer = match asked {
                    Some(asked) => asked.await,
                    None => Answer::unavailable(UNAVAILABLE),
                };
                let listens = starts && answer.shown.status == OperationStatus::Applied;
                let abandoned = shared.change(|core| {
                    core.chat_moved = true;
                    if listens {
                        core.dictating = Some(session);
                    }
                    listens && !core.sessions.iter().any(|(known, _)| *known == session)
                });
                if let Some(puri) = puri.filter(|_| abandoned) {
                    puri.stop_dictation(false).await;
                }
                Ok(answer)
            }
        })
        .quiet()
    }

    pub fn stop_dictation_of(&self, core: &mut Core<R>, session: SessionId) {
        if core.dictating.take_if(|by| *by == session).is_some()
            && let Some(puri) = self.runtime.chat()
        {
            self.spawn(async move {
                puri.stop_dictation(false).await;
            });
        }
    }

    pub fn key_checked(&self, provider: VerifiedProvider, refused: Option<&Answer>) {
        if let Some(puri) = self.runtime.chat() {
            puri.key_checked(provider.as_str(), checked(refused));
        }
    }
}

impl<R: Runtime> App for Control<R> {
    async fn request(&self, method: Method) -> Result<Map, RequestError> {
        self.shared.clone().answer(method, Some("puri")).await
    }

    async fn follow(&self, wanted: Subscription) -> Result<mpsc::Receiver<Map>, RequestError> {
        self.shared.follow_events(wanted)
    }

    fn text(&self, message: &Message) -> Option<String> {
        let settings = self.shared.look(|core| core.settings.clone());
        known(&message.id).then(|| render(&settings.intent.ui.locale, message))
    }

    fn open_settings(&self, section: &str, provider: Option<&str>) -> bool {
        self.shared.change(|core| {
            let shown = core
                .sessions
                .iter()
                .any(|(_, client)| client.attends() && client.watches(Feed::Chat));
            if shown {
                core.navigation = NavigationState {
                    sequence: core.navigation.sequence + 1,
                    section: Some(section.to_owned()),
                    provider: provider.map(str::to_owned),
                };
            }
            shown
        })
    }

    async fn enter_key(&self, credential: &str, value: Secret) -> Checked {
        let plan = work::enter_key(credential.to_owned(), value, false);
        let answer = self.shared.run_own("credentials.set", plan).await;
        let works = match answer.outcome.status {
            Status::Applied => true,
            Status::Degraded => answer.shown.code.as_deref() != Some(work::NOT_VERIFIED),
            _ => false,
        };
        checked((!works).then_some(&answer))
    }

    async fn talk(&self, on: bool) -> Done {
        let plan = capture(Channel::Own, on, false);
        self.shared.run_own("capture.set", plan).await.into()
    }

    async fn log(&self) -> Option<Vec<u8>> {
        let log = self.shared.log.clone();
        let reading = tokio::task::spawn_blocking(move || {
            log.flush();
            std::fs::read(log.path()).ok()
        });
        reading.await.ok().flatten()
    }
}
