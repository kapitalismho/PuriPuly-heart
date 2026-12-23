use std::collections::HashMap;
use std::sync::Arc;

use puripuly_base::{Channel, Clock, Failure, FailureCategory, TurnId};
use puripuly_captions::CaptionsHandle;
use puripuly_control::runtime::{Notice, Submission};
use puripuly_conversation::{
    Conversation, Effect, Event, GiveUp, Languages, Limits, Refusal, Request, Ticket, TypedLine,
    TypingReason,
};
use puripuly_translation::{Request as Wanted, Translator};
use puripuly_vrchat as vrchat;
use tokio::sync::{mpsc, oneshot};
use tokio::task::AbortHandle;
use tokio::time::sleep_until;

use crate::journal::Journal;

const EMPTY: &str = "text_not_admitted";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Speaking {
    pub languages: Languages,
    pub translating: bool,
    pub prompt: Option<Arc<str>>,
}

enum Order {
    Submit(String, oneshot::Sender<Submission>),
    Composing(bool),
    Configure(Speaking),
    Serve(Option<Translator>, oneshot::Sender<()>),
    Limit(Translator),
    Answered(Ticket, Result<Arc<str>, Failure>),
    Close(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct Turns(mpsc::UnboundedSender<Order>);

pub struct Listeners {
    pub journal: Journal,
    pub captions: CaptionsHandle,
    pub vrchat: vrchat::VrchatHandle,
    pub control: mpsc::UnboundedSender<Notice>,
}

impl Turns {
    pub fn start(speaking: Speaking, clock: Clock, listeners: Listeners) -> Self {
        let (orders, inbox) = mpsc::unbounded_channel();
        let mut conversation = Conversation::new(speaking.languages.clone(), Limits::default());
        conversation.on_event(
            clock.now(),
            Event::TranslationSwitched(speaking.translating),
        );
        let owner = Owner {
            conversation,
            clock,
            speaking,
            listeners,
            translator: None,
            running: HashMap::new(),
            settling: HashMap::new(),
            orders: orders.downgrade(),
        };
        tokio::spawn(owner.run(inbox));
        Self(orders)
    }

    pub async fn submit(&self, text: &str) -> Submission {
        let (reply, answer) = oneshot::channel();
        self.send(Order::Submit(text.to_owned(), reply));
        answer.await.unwrap_or(Submission::Refused {
            turn: None,
            code: EMPTY,
        })
    }

    pub fn composing(&self, active: bool) {
        self.send(Order::Composing(active));
    }

    pub fn configure(&self, speaking: Speaking) {
        self.send(Order::Configure(speaking));
    }

    pub async fn serve(&self, translator: Option<Translator>) {
        self.ask(|done| Order::Serve(translator, done)).await;
    }

    pub fn limit(&self, translator: Translator) {
        self.send(Order::Limit(translator));
    }

    pub async fn close(&self) {
        self.ask(Order::Close).await;
    }

    async fn ask(&self, order: impl FnOnce(oneshot::Sender<()>) -> Order) {
        let (done, finished) = oneshot::channel();
        self.send(order(done));
        let _ = finished.await;
    }

    fn send(&self, order: Order) {
        let _ = self.0.send(order);
    }
}

struct Owner {
    conversation: Conversation,
    clock: Clock,
    speaking: Speaking,
    listeners: Listeners,
    translator: Option<Translator>,
    running: HashMap<Ticket, AbortHandle>,
    settling: HashMap<TurnId, oneshot::Sender<()>>,
    orders: mpsc::WeakUnboundedSender<Order>,
}

impl Owner {
    async fn run(mut self, mut inbox: mpsc::UnboundedReceiver<Order>) {
        loop {
            let wake = self
                .conversation
                .next_wake()
                .map(|at| self.clock.instant(at).into());
            let alarm = async {
                match wake {
                    Some(at) => sleep_until(at).await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                order = inbox.recv() => match order {
                    Some(Order::Close(done)) => {
                        self.apply(Event::Cleared);
                        let _ = done.send(());
                        return;
                    }
                    Some(order) => self.obey(order),
                    None => return,
                },
                () = alarm => self.apply(Event::Tick),
            }
        }
    }

    fn obey(&mut self, order: Order) {
        match order {
            Order::Submit(text, reply) => {
                let submission = match TypedLine::new(&text) {
                    Some(line) => self.submit(line),
                    None => Submission::Refused {
                        turn: None,
                        code: EMPTY,
                    },
                };
                let _ = reply.send(submission);
            }
            Order::Composing(active) => self.apply(Event::Composing(active)),
            Order::Configure(speaking) => {
                let before = std::mem::replace(&mut self.speaking, speaking);
                if before.languages != self.speaking.languages {
                    self.apply(Event::LanguagesChanged(self.speaking.languages.clone()));
                }
                if before.translating != self.speaking.translating {
                    self.apply(Event::TranslationSwitched(self.speaking.translating));
                }
            }
            Order::Serve(translator, done) => {
                self.translator = translator;
                self.apply(Event::ServiceReplaced {
                    available: self.translator.is_some(),
                });
                let _ = done.send(());
            }
            Order::Limit(translator) => self.translator = Some(translator),
            Order::Answered(ticket, result) => {
                self.running.remove(&ticket);
                self.apply(Event::Answered { ticket, result });
            }
            Order::Close(_) => unreachable!("closing ends the loop"),
        }
    }

    fn submit(&mut self, line: TypedLine) -> Submission {
        let effects = self
            .conversation
            .on_event(self.clock.now(), Event::Typed(line));
        let mut submission = Submission::Refused {
            turn: None,
            code: EMPTY,
        };
        for effect in effects {
            match effect {
                Effect::Admitted(turn) => {
                    let (settle, settled) = oneshot::channel();
                    self.settling.insert(turn, settle);
                    submission = Submission::Admitted { turn, settled };
                }
                Effect::Refused(refusal) => {
                    let turn = match refusal {
                        Refusal::NothingToTranslate(turn) => Some(turn),
                        Refusal::Overloaded => None,
                    };
                    submission = Submission::Refused {
                        turn,
                        code: refusal.code(),
                    };
                }
                effect => self.carry_out(effect),
            }
        }
        submission
    }

    fn apply(&mut self, event: Event) {
        for effect in self.conversation.on_event(self.clock.now(), event) {
            self.carry_out(effect);
        }
    }

    fn carry_out(&mut self, effect: Effect) {
        match effect {
            Effect::Translate(request) => self.translate(request),
            Effect::StopTranslation(ticket) => {
                if let Some(task) = self.running.remove(&ticket) {
                    task.abort();
                }
            }
            Effect::Turn(turn) => {
                self.listeners.journal.moved(&turn);
                self.listeners.captions.turn(turn.clone());
                if let Some(own) = vrchat::OwnTurn::new(turn.clone()) {
                    self.listeners.vrchat.turn(own);
                }
                if turn.settled() {
                    self.settling.remove(&turn.id).map(|settle| settle.send(()));
                }
                self.tell(Notice::Turn(turn));
            }
            Effect::Withdrawn(turn) => {
                self.listeners.journal.withdrawn(turn);
                self.listeners.captions.withdrawn(turn);
                self.listeners.vrchat.withdrawn(turn);
                self.tell(Notice::Withdrawn(turn));
            }
            Effect::Typing(reason, on) => {
                let reason = match reason {
                    TypingReason::Composing => vrchat::TypingReason::Input,
                    TypingReason::Submitted(turn) => vrchat::TypingReason::Submitted(turn),
                };
                self.listeners.vrchat.typing(reason, on);
            }
            Effect::Failed { turn, failure } => self.fail(turn, failure),
            Effect::GaveUp { turn, reason } => {
                let category = match reason {
                    GiveUp::Overloaded => FailureCategory::Unavailable,
                    GiveUp::WaitedTooLong | GiveUp::NoAnswer => FailureCategory::Timeout,
                };
                let code = reason.code();
                self.fail(
                    turn,
                    Failure::new("translation", "translate", code, category),
                );
            }
            Effect::Admitted(_) | Effect::Refused(_) => {
                unreachable!("only a typed line is admitted or refused")
            }
        }
    }

    fn translate(&mut self, request: Request) {
        let (Some(translator), Some(orders)) = (self.translator.clone(), self.orders.upgrade())
        else {
            return;
        };
        self.listeners.journal.asked(&request);
        let ticket = request.ticket;
        let wanted = Wanted {
            channel: Channel::Own,
            source: request.source,
            target_language: request.target,
            context: request.context.to_vec(),
            prompt: self.speaking.prompt.clone(),
            participants: None,
        };
        let task = tokio::spawn(async move {
            let result = translator.translate(wanted).await.map(|answer| answer.text);
            let _ = orders.send(Order::Answered(ticket, result));
        });
        self.running.insert(ticket, task.abort_handle());
    }

    fn fail(&self, turn: TurnId, failure: Failure) {
        self.tell(Notice::Failed {
            failure,
            channel: Some(Channel::Own),
            turn: Some(turn),
        });
    }

    fn tell(&self, notice: Notice) {
        let _ = self.listeners.control.send(notice);
    }
}
