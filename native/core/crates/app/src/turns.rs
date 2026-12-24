use std::collections::HashMap;
use std::sync::Arc;

use puripuly_base::{Channel, Clock, Failure, FailureCategory, Origin, TargetState, Turn, TurnId};
use puripuly_captions::{CaptionsHandle, Lifecycle, Status};
use puripuly_catalog::turn_identity;
use puripuly_control::runtime::{Notice, Submission};
use puripuly_conversation::{
    Conversation, Effect, Event, GiveUp, Kind, Limits, Refusal, Request, Service, Settings, Ticket,
    TypedLine, TypingReason,
};
use puripuly_host::{Circumstances, Failures};
use puripuly_listening::Switch;
use puripuly_translation::{self as translation, Request as Wanted, Translator};
use puripuly_vrchat as vrchat;
use tokio::sync::{mpsc, oneshot};
use tokio::task::AbortHandle;
use tokio::time::sleep_until;

use crate::journal::Journal;
use crate::link::DirectLink;

const EMPTY: &str = "text_not_admitted";

enum Order {
    Submit(Option<TypedLine>, oneshot::Sender<Submission>),
    Composing(bool),
    People(Option<u32>),
    Configure(Settings),
    Captions(bool),
    Serve(Option<Translator>, oneshot::Sender<()>),
    Limit(Translator),
    Happened(Event),
    Answered(Ticket, Result<Arc<str>, Failure>),
    Close(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct Turns(mpsc::UnboundedSender<Order>);

pub struct Listeners {
    pub journal: Journal,
    pub failures: Failures,
    pub captions: CaptionsHandle,
    pub vrchat: vrchat::VrchatHandle,
    pub talk: Switch,
    pub listen: Switch,
    pub link: DirectLink,
    pub control: mpsc::UnboundedSender<Notice>,
    pub translated: Option<oneshot::Sender<()>>,
}

impl Turns {
    pub fn start(settings: Settings, clock: Clock, listeners: Listeners) -> Self {
        let (orders, inbox) = mpsc::unbounded_channel();
        let settings = Arc::new(settings);
        let owner = Owner {
            conversation: Conversation::new(settings.clone(), Limits::default()),
            clock,
            settings,
            listeners,
            translator: None,
            people: None,
            running: HashMap::new(),
            settling: HashMap::new(),
            orders: orders.downgrade(),
        };
        tokio::spawn(owner.run(inbox));
        Self(orders)
    }

    pub async fn submit(&self, line: Option<TypedLine>) -> Submission {
        let (reply, answer) = oneshot::channel();
        self.send(Order::Submit(line, reply));
        answer.await.unwrap_or(Submission::Refused {
            turn: None,
            code: EMPTY,
        })
    }

    pub fn composing(&self, active: bool) {
        self.send(Order::Composing(active));
    }

    pub fn people(&self, people: Option<u32>) {
        self.send(Order::People(people));
    }

    pub fn configure(&self, settings: Settings) {
        self.send(Order::Configure(settings));
    }

    pub fn captions(&self, status: &Status) {
        let on = status.wanted && status.lifecycle != Lifecycle::Failed;
        self.send(Order::Captions(on));
    }

    pub async fn serve(&self, translator: Option<Translator>) {
        self.ask(|done| Order::Serve(translator, done)).await;
    }

    pub fn happened(&self, event: Event) {
        self.send(Order::Happened(event));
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
    settings: Arc<Settings>,
    listeners: Listeners,
    translator: Option<Translator>,
    people: Option<u32>,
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
            Order::Submit(line, reply) => {
                let submission = match line {
                    Some(line) => self.submit(line),
                    None => Submission::Refused {
                        turn: None,
                        code: EMPTY,
                    },
                };
                let _ = reply.send(submission);
            }
            Order::Composing(active) => self.apply(Event::Composing(active)),
            Order::People(people) => self.people = people,
            Order::Configure(settings) => {
                let captions = self.settings.captions;
                self.configure(Settings {
                    captions,
                    ..settings
                });
            }
            Order::Captions(captions) if captions == self.settings.captions => {}
            Order::Captions(captions) => {
                let settings = Settings::clone(&self.settings);
                self.configure(Settings {
                    captions,
                    ..settings
                });
            }
            Order::Serve(translator, done) => {
                self.translator = translator;
                let service = self.translator.as_ref().map(|translator| Service {
                    insists: translator.insists(),
                    slots: translator.preview_slots(),
                });
                self.apply(Event::ServiceReplaced(service));
                let _ = done.send(());
            }
            Order::Happened(event) => self.apply(event),
            Order::Limit(translator) => self.translator = Some(translator),
            Order::Answered(ticket, result) => {
                self.running.remove(&ticket);
                self.listeners.journal.ended(ticket);
                self.apply(Event::Answered { ticket, result });
            }
            Order::Close(_) => unreachable!("closing ends the loop"),
        }
    }

    fn configure(&mut self, settings: Settings) {
        self.settings = Arc::new(settings);
        self.apply(Event::Configured(self.settings.clone()));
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
                self.listeners.journal.ended(ticket);
                if let Some(task) = self.running.remove(&ticket) {
                    task.abort();
                }
            }
            Effect::Turn(turn) => {
                if counts_as_success(&turn)
                    && let Some(tell) = self.listeners.translated.take()
                {
                    let _ = tell.send(());
                }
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
                    TypingReason::Speaking => vrchat::TypingReason::Speech,
                };
                self.listeners.vrchat.typing(reason, on);
            }
            Effect::Failed {
                channel,
                turn,
                failure,
            } => self.fail(channel, turn, failure),
            Effect::GaveUp {
                channel,
                turn,
                reason,
            } => {
                let category = match reason {
                    GiveUp::Overloaded => FailureCategory::Unavailable,
                    GiveUp::WaitedTooLong | GiveUp::NoAnswer => FailureCategory::Timeout,
                };
                self.listeners.failures.report_as(
                    &Failure::new("translation", "translate", reason.code(), category),
                    &Circumstances {
                        channel: Some(channel),
                        turn_id: Some(&turn_identity(turn)),
                        ..Circumstances::default()
                    },
                );
            }
            Effect::Piece(piece) => self.listeners.captions.piece(piece),
            Effect::PieceFrozen { piece, may_return } => {
                self.listeners.captions.piece_frozen(piece, may_return);
            }
            Effect::PieceGone(piece) => self.listeners.captions.piece_gone(piece),
            Effect::PiecesStopped => self.listeners.captions.pieces_stopped(),
            Effect::Holding(segments) => {
                let (own, peer) = segments
                    .into_iter()
                    .partition(|segment| segment.channel == Channel::Own);
                self.listeners.talk.holding(own);
                self.listeners.listen.holding(peer);
            }
            Effect::EarlyUseful(Channel::Own, early) => self.listeners.talk.early_useful(early),
            Effect::EarlyUseful(Channel::Peer, early) => {
                self.listeners.listen.early_useful(early);
            }
            Effect::OriginalsTranslated(originals, text) => {
                self.listeners.link.link.translated(originals, text);
            }
            Effect::Originals(originals) => self.listeners.link.originals(originals),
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
            channel: request.channel,
            kind: match request.kind {
                Kind::Final => translation::Kind::Final,
                Kind::Preview => translation::Kind::Preview,
                Kind::Repair => translation::Kind::Repair,
                Kind::Continuation => translation::Kind::Continuation,
            },
            neighbours: translation::Neighbours {
                parts: request.neighbours.parts,
                index: request.neighbours.index,
            },
            source: request.source,
            target_language: request.target,
            context: request.context.to_vec(),
            speaker: request.speaker,
            prompt: request.prompt,
            participants: self.people,
        };
        let task = tokio::spawn(async move {
            let result = translator.translate(wanted).await.map(|answer| answer.text);
            let _ = orders.send(Order::Answered(ticket, result));
        });
        self.running.insert(ticket, task.abort_handle());
    }

    fn fail(&self, channel: Channel, turn: TurnId, failure: Failure) {
        self.tell(Notice::Failed {
            failure,
            channel: Some(channel),
            turn: Some(turn),
        });
    }

    fn tell(&self, notice: Notice) {
        let _ = self.listeners.control.send(notice);
    }
}

fn counts_as_success(turn: &Turn) -> bool {
    let spoken_by_me = turn.channel == Channel::Own && turn.origin == Origin::Spoken;
    let translated = |state: &TargetState| match state {
        TargetState::Ready(text) => !text.trim().is_empty(),
        _ => false,
    };
    !spoken_by_me && turn.targets.iter().any(|target| translated(&target.state))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use puripuly_base::Clock;
    use puripuly_captions::{self as captions, Command, Guide, GuideRequest, Guides, Renderers};
    use tokio::sync::mpsc;
    use tokio::time::timeout;

    use super::{Order, Turns};
    use crate::parts::tell_captions;

    struct NoGuides;

    impl Guides for NoGuides {
        fn guide(&self, _request: &GuideRequest) -> Guide {
            Guide::None
        }
    }

    #[tokio::test]
    async fn captions_that_cannot_start_count_as_off() {
        let settings = captions::Settings {
            target: captions::Target::Desktop,
            ..captions::Settings::default()
        };
        let clock = Clock::default();
        let (captions, reports) = captions::start(captions::Setup {
            renderers: Renderers::StandIn(Vec::new()),
            ..captions::Setup::new(settings, Arc::new(NoGuides), clock)
        });
        let (orders, mut inbox) = mpsc::unbounded_channel();
        let (notices, _notices) = mpsc::unbounded_channel();
        tokio::spawn(tell_captions(
            captions.clone(),
            reports,
            Turns(orders),
            notices,
        ));
        captions.command(Command::Set(true)).await.unwrap();
        let mut told = Vec::new();
        while told.last() != Some(&false) {
            let order = timeout(Duration::from_secs(5), inbox.recv()).await;
            if let Some(Order::Captions(on)) = order.expect("captions that failed are off") {
                told.push(on);
            }
        }
        assert!(told[0]);
    }
}
