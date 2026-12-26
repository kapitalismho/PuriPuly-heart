use std::collections::HashMap;
use std::sync::Arc;

use puripuly_base::speech::{Heard, Interruption};
use puripuly_base::voice::Voiced;
use puripuly_base::{Channel, Clock, Failure, FailureCategory};
use puripuly_network::{HttpClients, Secret};
use puripuly_services::{LiveNews, LiveTranslation};
use puripuly_settings::language_info;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::{oneshot, watch};
use tokio::time::sleep_until;

use crate::machine::{Effect, Event, LaneId, LaneNews, Languages, Machine, Sound, is_refusal};

const COMPONENT: &str = "provider.gemini_live_translate";
const CODES: &str = "gemini_live_translate";
const SET_KEY: &str = "set_gemini_api_key";

pub struct Setup {
    pub channel: Channel,
    pub languages: Languages,
    pub http: HttpClients,
    pub key: Secret,
    pub clock: Clock,
    pub address: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Trouble {
    pub target: Arc<str>,
    pub action: &'static str,
    pub failure: Failure,
}

pub struct Direct {
    stop: oneshot::Sender<()>,
    prepare: UnboundedSender<()>,
    released: oneshot::Receiver<()>,
    troubles: watch::Receiver<Vec<Trouble>>,
}

enum Order {
    Say(Sound),
    Close,
}

struct Owner {
    setup: Setup,
    machine: Machine,
    lanes: HashMap<LaneId, UnboundedSender<Order>>,
    news: UnboundedSender<(LaneId, LiveNews)>,
    voiced: UnboundedSender<Voiced>,
    troubles: watch::Sender<Vec<Trouble>>,
}

pub fn translate(
    setup: Setup,
    heard: UnboundedReceiver<Heard>,
) -> (Direct, UnboundedReceiver<Voiced>) {
    let (stop, stopped) = oneshot::channel();
    let (prepare, wishes) = unbounded_channel();
    let (release, released) = oneshot::channel();
    let (troubles, watching) = watch::channel(Vec::new());
    let (voiced, spoken) = unbounded_channel();
    let (news, inbox) = unbounded_channel();
    let owner = Owner {
        machine: Machine::new(setup.channel, setup.languages.clone()),
        setup,
        lanes: HashMap::new(),
        news,
        voiced,
        troubles,
    };
    tokio::spawn(async move {
        owner.run(heard, inbox, wishes, stopped).await;
        let _ = release.send(());
    });
    let direct = Direct {
        stop,
        prepare,
        released,
        troubles: watching,
    };
    (direct, spoken)
}

impl Direct {
    pub fn troubles(&self) -> watch::Receiver<Vec<Trouble>> {
        self.troubles.clone()
    }

    pub fn prepare(&self) {
        let _ = self.prepare.send(());
    }

    pub async fn stop(self) {
        let _ = self.stop.send(());
        let _ = self.released.await;
    }
}

impl Trouble {
    pub fn key_missing(channel: Channel, target: &Arc<str>) -> Self {
        Self::new(channel, target, "credential_required", None)
    }

    pub fn key_unreadable(channel: Channel, target: &Arc<str>) -> Self {
        Self::new(channel, target, "credential_read_failed", None)
    }

    fn new(channel: Channel, target: &Arc<str>, reason: &str, cause: Option<Failure>) -> Self {
        let (action, category) = match reason {
            "credential_required" => (SET_KEY, FailureCategory::Authentication),
            "credential_read_failed" => {
                ("retry_gemini_credential_read", FailureCategory::Unavailable)
            }
            "startup_failed" | "transport_failed" => (
                "check_gemini_connection_and_speak_again",
                FailureCategory::Unavailable,
            ),
            "translation_stalled" => ("speak_again", FailureCategory::Timeout),
            _ => ("speak_again", FailureCategory::Unavailable),
        };
        let refused = cause.as_ref().filter(|cause| is_refusal(cause));
        let (action, category) =
            refused.map_or((action, category), |cause| (SET_KEY, cause.category));
        let known = language_info(target).map_or("unknown", |language| language.code);
        let code = format!("{CODES}.{reason}");
        let mut failure = Failure::new(COMPONENT, "voice_translate", &code, category)
            .with("target_language", known);
        let channel = match channel {
            Channel::Own => "self",
            Channel::Peer => "peer",
        };
        log::warn!(
            "[Gemini Live Translate] channel={channel} target={known} reason={reason} \
             action={action} id={}",
            failure.id
        );
        if let Some(cause) = cause {
            log::warn!(
                "[Gemini Live Translate] cause of {}: {cause} category={:?} status={:?} \
                 fields={:?}",
                failure.id,
                cause.category,
                cause.status,
                cause.fields,
            );
            failure = failure.because(cause);
        }
        Self {
            target: Arc::clone(target),
            action,
            failure,
        }
    }
}

impl Owner {
    async fn run(
        mut self,
        mut heard: UnboundedReceiver<Heard>,
        mut inbox: UnboundedReceiver<(LaneId, LiveNews)>,
        mut wishes: UnboundedReceiver<()>,
        mut stopped: oneshot::Receiver<()>,
    ) {
        let clock = self.setup.clock;
        let mut running = true;
        while running || !self.machine.is_over() {
            let wake = self.machine.next_wake().map(|at| clock.instant(at).into());
            let event = tokio::select! {
                biased;
                _ = &mut stopped, if running => Event::Stop,
                Some((lane, news)) = inbox.recv() => {
                    if matches!(news, LiveNews::Released(_)) {
                        self.lanes.remove(&lane);
                    }
                    Event::Lane { lane, news: of_lane(news) }
                }
                heard = heard.recv(), if running => match heard {
                    Some(Heard::Sound { block, .. }) => Event::Sound {
                        samples: block.samples,
                        voiced: block.voiced,
                    },
                    Some(Heard::Interrupted(Interruption::Muted | Interruption::HandedOver)) => {
                        Event::Paused
                    }
                    Some(_) => continue,
                    None => Event::Stop,
                },
                Some(()) = wishes.recv() => Event::Prepare,
                () = async { sleep_until(wake.unwrap()).await }, if wake.is_some() => Event::Tick,
            };
            running &= event != Event::Stop;
            self.happens(event);
        }
    }

    fn happens(&mut self, event: Event) {
        for effect in self.machine.on_event(self.setup.clock.now(), event) {
            self.carry_out(effect);
        }
    }

    fn carry_out(&mut self, effect: Effect) {
        match effect {
            Effect::Open { lane, target } => {
                let connection = LiveTranslation::open(
                    &self.setup.http,
                    &self.setup.key,
                    self.setup.address.as_deref(),
                    (&self.setup.languages.source, &target),
                    self.setup.channel == Channel::Own,
                    self.setup.clock,
                );
                let (orders, inbox) = unbounded_channel();
                self.lanes.insert(lane, orders);
                tokio::spawn(serve(lane, connection, inbox, self.news.clone()));
            }
            Effect::Send { lane, sound } => self.tell(lane, Order::Say(sound)),
            Effect::Close { lane } => self.tell(lane, Order::Close),
            Effect::Voiced(voiced) => {
                let _ = self.voiced.send(voiced);
            }
            Effect::Failed {
                target,
                reason,
                cause,
            } => {
                let trouble = Trouble::new(self.setup.channel, &target, reason.as_str(), cause);
                self.troubles.send_if_modified(|troubles| {
                    let known = troubles.iter_mut().find(|known| known.target == target);
                    match known {
                        Some(known) if trouble.action == SET_KEY => *known = trouble,
                        Some(_) => return false,
                        None => troubles.push(trouble),
                    }
                    true
                });
            }
            Effect::Working { target } => {
                self.troubles.send_if_modified(|troubles| {
                    let before = troubles.len();
                    troubles.retain(|known| known.target != target);
                    troubles.len() != before
                });
            }
        }
    }

    fn tell(&self, lane: LaneId, order: Order) {
        if let Some(orders) = self.lanes.get(&lane) {
            let _ = orders.send(order);
        }
    }
}

fn of_lane(news: LiveNews) -> LaneNews {
    match news {
        LiveNews::Ready => LaneNews::Ready,
        LiveNews::Sent => LaneNews::Sent,
        LiveNews::Source { text, language } => LaneNews::Source { text, language },
        LiveNews::Translation(text) => LaneNews::Translation(text),
        LiveNews::MustGo => LaneNews::MustGo,
        LiveNews::Released(failure) => LaneNews::Released(failure),
    }
}

async fn serve(
    lane: LaneId,
    mut connection: LiveTranslation,
    mut orders: UnboundedReceiver<Order>,
    news: UnboundedSender<(LaneId, LiveNews)>,
) {
    let mut wanted = true;
    loop {
        tokio::select! {
            order = orders.recv(), if wanted => match order {
                Some(Order::Say(Sound::Heard(pieces))) => {
                    connection.say(pieces.iter().map(|piece| &**piece));
                }
                Some(Order::Say(Sound::Silence(samples))) => connection.say_nothing(samples),
                Some(Order::Close) | None => {
                    wanted = false;
                    connection.close();
                }
            },
            said = connection.next() => {
                let over = matches!(said, LiveNews::Released(_));
                let _ = news.send((lane, said));
                if over {
                    return;
                }
            }
        }
    }
}
