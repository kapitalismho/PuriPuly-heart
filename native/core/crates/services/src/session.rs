use std::collections::VecDeque;
use std::time::Duration;

use puripuly_base::speech::{Position, SegmentId};
use puripuly_base::{Clock, Failure, Time};
use puripuly_network::Frame;
use puripuly_recognition::{News, Order, Refusal, Session};
use reqwest::Client;
use reqwest::header::HeaderMap;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio::time::sleep_until;
use url::Url;

use crate::wire::{Wire, WireEvent};

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Event {
    Order(Order),
    Wire(WireEvent),
    Tick,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Effect {
    Open(Url),
    Say(Frame),
    Hang(u16),
    News(News),
    Note(String),
    End,
}

pub(crate) trait Machine: Send + 'static {
    fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect>;

    fn wake(&self) -> Option<Time>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Mark {
    pub segment: Option<SegmentId>,
    pub up_to: Position,
}

#[derive(Clone, Default)]
pub(crate) struct Outbox(VecDeque<Option<Mark>>);

impl Outbox {
    pub(crate) fn say(&mut self, frame: Frame, mark: Option<Mark>, effects: &mut Vec<Effect>) {
        if self.0.is_empty() {
            effects.extend(mark.map(Mark::started));
        }
        self.0.push_back(mark);
        effects.push(Effect::Say(frame));
    }

    pub(crate) fn said(&mut self, effects: &mut Vec<Effect>) {
        self.0.pop_front();
        effects.extend(self.0.front().copied().flatten().map(Mark::started));
    }
}

impl Mark {
    fn started(self) -> Effect {
        Effect::News(News::Sent {
            segment: self.segment,
            up_to: self.up_to,
        })
    }
}

pub(crate) struct Line {
    pub client: Client,
    pub headers: HeaderMap,
    pub within: Duration,
    pub farewell: Duration,
}

pub(crate) fn start<M: Machine>(
    prepared: Result<(M, Line, Url), Failure>,
    clock: Clock,
) -> Session {
    Session::start(move |orders, news| async move {
        match prepared {
            Ok((machine, line, url)) => run(machine, line, url, orders, news, clock).await,
            Err(failure) => {
                let _ = news.send(News::Lost(Refusal {
                    failure,
                    again: false,
                    rest: None,
                }));
            }
        }
    })
}

pub(crate) async fn run(
    mut machine: impl Machine,
    line: Line,
    url: Url,
    mut orders: UnboundedReceiver<Order>,
    news: UnboundedSender<News>,
    clock: Clock,
) {
    let open = |url| {
        Wire::open(
            &line.client,
            url,
            line.headers.clone(),
            line.within,
            line.farewell,
        )
    };
    let mut wire = Some(open(url));
    let mut listening = true;
    loop {
        let wake = machine.wake().map(|at| clock.instant(at).into());
        let event = tokio::select! {
            biased;
            event = async { wire.as_mut().unwrap().next().await }, if wire.is_some() => {
                if event == WireEvent::Gone {
                    wire = None;
                }
                Event::Wire(event)
            }
            order = orders.recv(), if listening => {
                let order = order.unwrap_or(Order::Close);
                listening = order != Order::Close;
                Event::Order(order)
            }
            () = async { sleep_until(wake.unwrap()).await }, if wake.is_some() => Event::Tick,
        };
        for effect in machine.on_event(clock.now(), event) {
            match effect {
                Effect::Open(url) => wire = Some(open(url)),
                Effect::Say(frame) => {
                    if let Some(wire) = &wire {
                        wire.say(frame);
                    }
                }
                Effect::Hang(code) => {
                    if let Some(wire) = &wire {
                        wire.close(code);
                    }
                }
                Effect::News(message) => {
                    let _ = news.send(message);
                }
                Effect::Note(line) => log::info!("{line}"),
                Effect::End => return,
            }
        }
    }
}
