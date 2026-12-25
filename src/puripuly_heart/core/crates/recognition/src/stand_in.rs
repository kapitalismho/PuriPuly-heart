use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};

use puripuly_base::speech::{Outcome, Position, Recognizer, SegmentId, Transcript};
use puripuly_base::{Channel, Clock};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use crate::service::{Manners, News, Order, Service, Session, Speech, Terms};

pub struct Opened {
    pub channel: Channel,
    pub recognizer: Arc<Recognizer>,
    pub orders: UnboundedReceiver<Order>,
    pub news: UnboundedSender<News>,
}

type Play = Box<dyn Fn(Opened) + Send + Sync>;

pub struct StandIn {
    provider: Arc<str>,
    terms: Terms,
    play: Play,
    left: Mutex<Vec<(Channel, bool)>>,
}

impl StandIn {
    pub fn by_hand(provider: &str, terms: Terms) -> (Arc<Self>, UnboundedReceiver<Opened>) {
        let (sessions, opened) = unbounded_channel();
        let play = move |session| {
            let _ = sessions.send(session);
        };
        (Self::new(provider, terms, Box::new(play)), opened)
    }

    pub fn answering(
        provider: &str,
        terms: Terms,
        manners: Manners,
        answer: impl Fn(SegmentId, usize) -> Outcome + Send + Sync + 'static,
    ) -> Arc<Self> {
        let answer = Arc::new(answer);
        let play = move |session| {
            tokio::spawn(answering(session, manners.clone(), answer.clone()));
        };
        Self::new(provider, terms, Box::new(play))
    }

    pub fn left(&self) -> Vec<(Channel, bool)> {
        self.left
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn new(provider: &str, terms: Terms, play: Play) -> Arc<Self> {
        Arc::new(Self {
            provider: provider.into(),
            terms,
            play,
            left: Mutex::default(),
        })
    }
}

impl Service for StandIn {
    fn provider(&self) -> &str {
        &self.provider
    }

    fn terms(&self, _channel: Channel) -> Terms {
        self.terms
    }

    fn open(&self, channel: Channel, recognizer: Arc<Recognizer>, _clock: Clock) -> Session {
        let (orders, received) = unbounded_channel();
        let (sent, news) = unbounded_channel();
        (self.play)(Opened {
            channel,
            recognizer,
            orders: received,
            news: sent,
        });
        Session { orders, news }
    }

    fn left(&self, channel: Channel, returning: bool) {
        self.left
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((channel, returning));
    }
}

pub fn words(text: &str) -> Transcript {
    Transcript {
        text: text.into(),
        ..Transcript::default()
    }
}

async fn answering(
    mut session: Opened,
    manners: Manners,
    answer: Arc<impl Fn(SegmentId, usize) -> Outcome>,
) {
    let continuous = manners.continuous;
    let mut units = 0;
    let mut samples = VecDeque::new();
    let _ = session.news.send(News::Ready(manners));
    while let Some(order) = session.orders.recv().await {
        let news = match order {
            Order::Begin { segment, .. } => {
                samples.push_back((segment, 0));
                continue;
            }
            Order::Sound { segment, block } => {
                if let Some((_, heard)) = samples.back_mut() {
                    *heard += block.samples.len();
                }
                News::Sent {
                    segment: segment.filter(|_| !continuous),
                    up_to: Position(block.at.0 + block.samples.len() as u64),
                }
            }
            Order::End { segment, .. } => {
                let heard = samples.pop_front().map_or(0, |(_, heard)| heard);
                units += 1;
                News::Closed {
                    speech: if continuous {
                        Speech::Unit(units)
                    } else {
                        Speech::Segment(segment)
                    },
                    outcome: answer(segment, heard),
                    joined: Vec::new(),
                }
            }
            Order::Finish | Order::Close => break,
            Order::Wanted { .. } | Order::Join { .. } | Order::Interrupted(_) => continue,
        };
        let _ = session.news.send(news);
    }
}
