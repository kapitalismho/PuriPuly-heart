use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use puripuly_base::{Failure, FailureCategory};
use puripuly_catalog::{Diagnostic, Outcome, Status};
use puripuly_link::{self as link, Presence, Route, Speech, Stopped};
use puripuly_messages::{
    CommandResult, DirectLinkMode, InvitationResult, LinkSpeech, LinkSpeechKind, Message, NeedKind,
    ReceiveRoute,
};
use puripuly_settings::Settings;
use puripuly_view::{LinkParticipant, LinkPresence, LinkStatus};
use tokio::sync::oneshot;

use crate::answer::Answer;
use crate::core::{Core, Edited, Plan, Shared};
use crate::runtime::{LinkAnswer, LinkOrder, Runtime};
use crate::schedule::Lane;

const NOTICE: i64 = 1;
const FAILED: &str = "direct_link_failed";
const TROUBLE: &str = "direct_link.error";

type Answered = Result<LinkAnswer, Stopped>;
type Ordered = Pin<Box<dyn Future<Output = Answered> + Send>>;
type Remembered = oneshot::Receiver<(bool, Ordered)>;

#[derive(Default)]
pub(crate) struct DirectLink {
    status: link::Status,
    pub speech: Vec<LinkSpeech>,
}

pub(crate) fn notice_accepted(settings: &Settings) -> bool {
    settings.state.peer_sharing.notice_version >= NOTICE
}

pub(crate) fn wanted(settings: &Settings) -> bool {
    settings.intent.peer_sharing.enabled && notice_accepted(settings)
}

impl DirectLink {
    pub fn moved(&mut self, status: link::Status) {
        let here = |speech: &LinkSpeech| {
            let mut people = status.participants.iter();
            people.any(|person| person.number == speech.number)
        };
        self.speech.retain(here);
        self.status = status;
    }

    pub fn said(&mut self, speech: Speech) {
        self.speech.retain(|known| known.number != speech.number);
        self.speech.push(LinkSpeech {
            number: speech.number,
            turn: speech.original.to_string(),
            kind: if speech.translated {
                LinkSpeechKind::Translation
            } else {
                LinkSpeechKind::Original
            },
            text: speech.text.to_string(),
        });
    }

    pub fn shown(&self, settings: &Settings) -> LinkStatus {
        let status = &self.status;
        LinkStatus {
            available: true,
            active: status.active,
            mode: match (status.active, status.manual) {
                (false, _) => DirectLinkMode::Off,
                (true, true) => DirectLinkMode::Manual,
                (true, false) => DirectLinkMode::Auto,
            },
            receive_route: match status.route {
                Route::Off => ReceiveRoute::Off,
                Route::Waiting => ReceiveRoute::Waiting,
                Route::Connecting => ReceiveRoute::Connecting,
                Route::Direct => ReceiveRoute::Direct,
                Route::GameAudio => ReceiveRoute::GameAudio,
            },
            outgoing_ready: status.outgoing_ready,
            notice_accepted: notice_accepted(settings),
            participants: status.participants.iter().map(participant).collect(),
            fallback_reason: status.fallback_reason.map(str::to_owned),
        }
    }
}

fn participant(person: &link::Participant) -> LinkParticipant {
    LinkParticipant {
        number: person.number,
        name: person.name.as_ref().map(ToString::to_string),
        presence: match person.presence {
            Presence::Absent => LinkPresence::Absent,
            Presence::Preparing => LinkPresence::Preparing,
            Presence::Connected => LinkPresence::Connected,
        },
        palette_index: person.color.map(u32::from),
    }
}

pub(crate) fn order<R: Runtime>(operation: &'static str, order: LinkOrder) -> Plan<R> {
    Plan::act(Lane::Free, move |shared: Arc<Shared<R>>| async move {
        if !shared.look(|core| notice_accepted(&core.settings)) {
            return Ok(shared.link_failed(operation));
        }
        Ok(match shared.ask_link(order).await {
            Ok(LinkAnswer::Done | LinkAnswer::Joined(true)) => Answer::applied(),
            Ok(LinkAnswer::Joined(false)) => {
                Answer::rejected("invalid_invitation", "direct_link.invite.invalid")
            }
            Ok(LinkAnswer::Invitation(invitation)) => {
                let result = CommandResult::Invitation(InvitationResult { invitation });
                let mut answer = Answer::returning(result);
                answer.shown.message = Some(Message::new("direct_link.invite.copied"));
                answer
            }
            Err(Stopped) => shared.link_failed(operation),
        })
    })
    .quiet()
}

impl<R: Runtime> Core<R> {
    pub fn link_status(&self) -> LinkStatus {
        self.link.shown(&self.settings)
    }

    fn remember_link(&mut self, enabled: bool, order: LinkOrder) -> Remembered {
        let (tell, told) = oneshot::channel();
        let plan = Plan::change(move |held| {
            let mut settings = held.settings.clone();
            settings.intent.peer_sharing.enabled = enabled;
            if enabled {
                let accepted = &mut settings.state.peer_sharing.notice_version;
                *accepted = (*accepted).max(NOTICE);
            }
            Edited::save(settings)
        })
        .in_turn(move |shared, saved| {
            if saved || !enabled {
                let _ = tell.send((saved, ordered(shared, order)));
            }
        });
        self.submit_own("settings.apply", plan);
        told
    }
}

impl<R: Runtime> Shared<R> {
    pub fn start_link(self: &Arc<Self>, accept_notice: bool) -> Plan<R> {
        let shared = self.clone();
        Plan::begun(move |core| {
            let agreed = accept_notice || notice_accepted(&core.settings);
            let remembered = agreed.then(|| core.remember_link(true, LinkOrder::Start));
            async move {
                let Some(remembered) = remembered else {
                    let asked = Outcome::new(Status::ActionRequired);
                    let mut answer = Answer::from(asked.with("reason", "consent_required"));
                    answer.shown.message = None;
                    return Ok(answer.needing(NeedKind::Consent, "direct_link"));
                };
                Ok(if carried_out(remembered).await {
                    Answer::applied()
                } else {
                    shared.link_failed("start")
                })
            }
        })
        .quiet()
    }

    pub fn stop_link(self: &Arc<Self>) -> Plan<R> {
        let shared = self.clone();
        Plan::begun(move |core| {
            let remembered = core.remember_link(false, LinkOrder::Stop);
            async move {
                Ok(if carried_out(remembered).await {
                    Answer::applied()
                } else {
                    shared.link_failed("stop")
                })
            }
        })
        .quiet()
    }
    pub fn resume_link(self: &Arc<Self>) {
        if !self.look(|core| wanted(&core.settings)) {
            return;
        }
        let shared = self.clone();
        self.spawn(async move {
            if shared.ask_link(LinkOrder::Start).await.is_err() {
                shared.link_failed("resume");
            }
        });
    }

    async fn ask_link(self: &Arc<Self>, order: LinkOrder) -> Answered {
        let answer = self.runtime.direct_link(order).await;
        self.change(|core| core.link.moved(self.runtime.link_status()));
        answer
    }

    fn link_failed(&self, operation: &str) -> Answer {
        let failure = Failure::new(
            "direct_link",
            operation,
            FAILED,
            FailureCategory::Unavailable,
        );
        let recorded = Diagnostic(self.failures.report(&failure));
        Answer::failed(&recorded, Message::new(TROUBLE))
    }
}

async fn carried_out(remembered: Remembered) -> bool {
    match remembered.await {
        Ok((saved, ordered)) => ordered.await.is_ok() && saved,
        Err(_) => false,
    }
}

fn ordered<R: Runtime>(shared: Arc<Shared<R>>, order: LinkOrder) -> Ordered {
    let mut answer: Ordered = Box::pin(async move { shared.ask_link(order).await });
    match answer
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(done) => Box::pin(std::future::ready(done)),
        Poll::Pending => answer,
    }
}
