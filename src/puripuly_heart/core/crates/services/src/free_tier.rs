use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use puripuly_base::speech::{Outcome, Recognizer, SourceLanguage};
use puripuly_base::{Channel, Clock};
use puripuly_network::Secret;
use puripuly_recognition::{Manners, News, Order, Refusal, Service, Session, Terms};
use puripuly_settings::SttProvider;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};

use standing::{Name, Standing, Step, Ticket, Walk};

mod standing;
#[cfg(test)]
mod tests;

const PROVIDER: &str = "rolling_free";

pub type Build = Box<dyn Fn(Secret) -> Arc<dyn Service> + Send + Sync>;

pub struct FreeTier {
    inner: Arc<Inner>,
}

struct Inner {
    chosen: Vec<Name>,
    builds: [Build; 3],
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    standing: Standing,
    keyed: [Option<(Secret, Arc<dyn Service>)>; 3],
}

pub struct Builds {
    pub scribe: Build,
    pub gemini: Build,
    pub deepgram: Build,
}

impl FreeTier {
    pub fn new(chosen: &[SttProvider], builds: Builds) -> Self {
        let named = |name: &Name| chosen.iter().any(|provider| named(provider) == Some(*name));
        Self {
            inner: Arc::new(Inner {
                chosen: Name::IN_ORDER.into_iter().filter(named).collect(),
                builds: [builds.scribe, builds.gemini, builds.deepgram],
                state: Mutex::default(),
            }),
        }
    }

    pub fn set_key(&self, provider: &SttProvider, key: Option<Secret>) {
        let Some(name) = named(provider) else {
            return;
        };
        let key = key
            .map(|key| Secret::new(key.expose().trim()))
            .filter(|key| !key.expose().is_empty());
        let mut state = self.inner.state();
        let known = state.keyed[name as usize].as_ref().map(|(key, _)| key);
        if known != key.as_ref() {
            state.standing.rekey(name, key.is_some());
            state.keyed[name as usize] = key.map(|key| {
                let service = self.inner.builds[name as usize](key.clone());
                (key, service)
            });
        }
    }
}

fn named(provider: &SttProvider) -> Option<Name> {
    match provider {
        SttProvider::ElevenlabsScribe => Some(Name::Scribe),
        SttProvider::GeminiTranscribe => Some(Name::Gemini),
        SttProvider::Deepgram => Some(Name::Deepgram),
        _ => None,
    }
}

impl Service for FreeTier {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn terms(&self, _channel: Channel) -> Terms {
        Terms::default()
    }

    fn open(&self, channel: Channel, recognizer: Arc<Recognizer>, clock: Clock) -> Session {
        let known = is_known(&recognizer);
        self.start(known, move |service| {
            service.open(channel, recognizer.clone(), clock)
        })
    }

    fn open_command(
        &self,
        channel: Channel,
        recognizer: Arc<Recognizer>,
        clock: Clock,
        words: Arc<[String]>,
    ) -> Session {
        let known = is_known(&recognizer);
        self.start(known, move |service| {
            service.open_command(channel, recognizer.clone(), clock, words.clone())
        })
    }
}

fn is_known(recognizer: &Recognizer) -> bool {
    matches!(recognizer.source, SourceLanguage::Fixed(_))
}

impl FreeTier {
    fn start(
        &self,
        language_known: bool,
        open: impl Fn(&dyn Service) -> Session + Send + Sync + 'static,
    ) -> Session {
        let inner = Arc::clone(&self.inner);
        Session::start(async move |orders, news| {
            inner.serve(open, language_known, orders, &news).await;
        })
    }
}

impl Inner {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn step(&self, walk: &mut Walk) -> Result<(Ticket, Arc<dyn Service>), News> {
        let state = self.state();
        match state.standing.next(walk) {
            Step::Stop(refusal) => {
                if state.standing.none_left(walk) {
                    log::warn!(
                        "[Recognition] All configured speech recognition services are unavailable."
                    );
                }
                Err(News::Lost(refusal))
            }
            Step::Open(ticket) => {
                let keyed = state.keyed[ticket.name as usize].as_ref();
                let (_, service) = keyed.expect("only a member with a key is opened");
                Ok((ticket, Arc::clone(service)))
            }
        }
    }

    async fn serve(
        &self,
        open: impl Fn(&dyn Service) -> Session,
        language_known: bool,
        mut orders: UnboundedReceiver<Order>,
        news: &UnboundedSender<News>,
    ) {
        let mut walk = Walk::among(&self.chosen, language_known);
        let mut listening = true;
        let mut wished = true;
        loop {
            let (ticket, service) = match self.step(&mut walk) {
                Ok(found) => found,
                Err(refusal) => {
                    let _ = news.send(refusal);
                    return;
                }
            };
            let mut session = open(&*service);
            let mut ready = false;
            let mut moves_on = false;
            loop {
                tokio::select! {
                    order = orders.recv(), if listening => {
                        let order = order.unwrap_or(Order::Close);
                        listening = order != Order::Close;
                        wished &= listening && order != Order::Finish;
                        let _ = session.orders.send(order);
                    }
                    told = session.news.recv() => match told {
                        None | Some(News::Released) => break,
                        Some(News::Lost(refusal)) if !ready => {
                            moves_on = true;
                            self.passed_over(&mut walk, ticket, refusal);
                        }
                        Some(told) => {
                            ready |= matches!(told, News::Ready(_));
                            let _ = news.send(self.heard(&walk, ticket, told));
                        }
                    }
                }
            }
            if !(moves_on && wished) {
                return;
            }
        }
    }

    fn passed_over(&self, walk: &mut Walk, ticket: Ticket, refusal: Refusal) {
        let failure = refusal.failure.to_string();
        let out = self.state().standing.not_opened(walk, ticket, refusal);
        let disposition = if out { "excluded" } else { "transient" };
        let provider = ticket.name.provider();
        log::warn!("[STT][Rolling] provider={provider} disposition={disposition} {failure}");
    }

    fn heard(&self, walk: &Walk, ticket: Ticket, told: News) -> News {
        if let News::Closed { outcome, .. } = &told {
            self.closed(ticket, outcome);
        }
        match told {
            News::Ready(manners) => News::Ready(Manners {
                member: Some(ticket.name.provider().into()),
                ..manners
            }),
            News::Lost(refusal) => News::Lost(self.state().standing.lost(walk, ticket, refusal)),
            told => told,
        }
    }

    fn closed(&self, ticket: Ticket, outcome: &Outcome) {
        match outcome {
            Outcome::Failed(failure) | Outcome::Partial(_, failure) => {
                self.state().standing.failed(ticket, failure);
            }
            Outcome::Final(_) | Outcome::Empty if self.state().standing.answered(ticket) => {
                let provider = ticket.name.provider();
                log::info!("[STT][Rolling] recovered provider={provider}");
            }
            _ => {}
        }
    }
}
