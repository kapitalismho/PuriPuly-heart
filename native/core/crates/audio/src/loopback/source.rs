use std::collections::VecDeque;

use puripuly_base::{Clock, Failure, Time};
use tokio::sync::watch;
use wasapi::WasapiError;

use super::delivery::{Delivery, Unheard};
use super::machine::{Choice, Effect, Event, Machine, Output, Outputs, Wish};
use super::stream::{Feed, code};
use super::{Captured, Capturing, Stop, not_opened};
use crate::listener::Outlet;

pub(super) trait Backend {
    fn changed(&mut self) -> bool;

    fn look(&self) -> Result<Outputs, WasapiError>;

    fn open(&self, output: &Output) -> Result<Box<dyn Feed>, WasapiError>;
}

pub(super) struct OutputSource<B> {
    backend: B,
    machine: Machine,
    feed: Option<Box<dyn Feed>>,
    delivery: Delivery,
    state: watch::Sender<Captured>,
    refused: Option<String>,
    read: Time,
    clock: Clock,
}

impl<B: Backend> OutputSource<B> {
    pub fn open(
        backend: B,
        wish: Wish,
        outlet: Outlet,
        clock: Clock,
    ) -> Result<(Self, watch::Receiver<Captured>), Failure> {
        let choice = backend
            .look()
            .map_err(|error| not_opened(Some(code(&error))))
            .map(|outputs| wish.choose(&outputs))?
            .ok_or_else(|| not_opened(None))?;
        let feed = backend
            .open(&choice.output)
            .map_err(|error| not_opened(Some(code(&error))))?;
        announce(&wish, &choice, feed.as_ref());
        let (state, states) = watch::channel(captured(Some(&choice)));
        let source = Self {
            backend,
            delivery: Delivery::new(feed.format(), outlet, clock),
            feed: Some(feed),
            machine: Machine::new(wish, choice),
            state,
            refused: None,
            read: clock.now(),
            clock,
        };
        Ok((source, states))
    }

    fn tell(&mut self, event: Event) {
        let mut events = VecDeque::from([event]);
        while let Some(event) = events.pop_front() {
            for effect in self.machine.on_event(self.clock.now(), event) {
                match effect {
                    Effect::Look => events.push_back(match self.backend.look() {
                        Ok(outputs) => Event::Found(outputs),
                        Err(error) => self.refuse(None, &error),
                    }),
                    Effect::Close => self.feed = None,
                    Effect::Open(choice) => {
                        events.push_back(match self.backend.open(&choice.output) {
                            Ok(feed) => self.adopt(feed, &choice),
                            Err(error) => self.refuse(Some(&choice.output), &error),
                        });
                    }
                    Effect::Report(choice) => {
                        self.state.send_replace(captured(choice.as_ref()));
                    }
                }
            }
        }
    }

    fn adopt(&mut self, feed: Box<dyn Feed>, choice: &Choice) -> Event {
        announce(self.machine.wish(), choice, feed.as_ref());
        let now = self.clock.now();
        self.delivery.moved(feed.format(), now.since(self.read));
        self.read = now;
        self.refused = None;
        self.feed = Some(feed);
        Event::Opened
    }

    fn refuse(&mut self, output: Option<&Output>, error: &WasapiError) -> Event {
        let refused = format!(
            "device={:?} code={}",
            output.map(|output| output.name.as_str()),
            code(error)
        );
        if self.refused.as_ref() != Some(&refused) {
            log::warn!("[Capture] pc_sound_not_opened {refused}");
            self.refused = Some(refused);
        }
        Event::Refused
    }
}

impl<B: Backend> Capturing for OutputSource<B> {
    fn turn(&mut self) -> Result<(), Stop> {
        if let Some(feed) = &mut self.feed {
            match self.delivery.pass_on(feed.as_mut()) {
                Ok(()) => self.read = self.clock.now(),
                Err(Unheard::Nobody) => return Err(Stop::Unheard),
                Err(Unheard::Broken(error)) => {
                    log::warn!("[Capture] pc_sound_lost code={}", code(&error));
                    self.tell(Event::Lost);
                }
            }
        }
        if self.backend.changed() {
            self.tell(Event::Changed);
        }
        let now = self.clock.now();
        if self.machine.next_look().is_some_and(|at| at <= now) {
            self.tell(Event::Tick);
        }
        Ok(())
    }

    fn end(self, failure: Failure) {
        self.delivery.end(&self.state, failure);
    }
}

fn captured(choice: Option<&Choice>) -> Captured {
    choice.map_or(Captured::NoOutput, |choice| Captured::Output {
        name: choice.output.name.clone(),
        fallback: choice.fallback,
    })
}

fn announce(wish: &Wish, choice: &Choice, feed: &dyn Feed) {
    if choice.fallback {
        log::warn!(
            "[Peer · Capture] The selected loopback device is unavailable; \
             the default loopback device is active."
        );
    }
    let requested = match wish {
        Wish::Default => "",
        Wish::Named(name) => name,
    };
    let format = feed.format();
    log::info!(
        "[AudioDiag][Loopback][peer] requested_device={requested:?} \
         resolved_device_name={:?} resolved_channels={} actual_sample_rate_hz={} \
         used_default_fallback={}",
        choice.output.name,
        format.channels,
        format.rate,
        choice.fallback,
    );
}
