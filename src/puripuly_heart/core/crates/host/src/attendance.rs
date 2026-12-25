#[cfg(test)]
mod every_order;

use std::collections::BTreeSet;

use puripuly_base::Time;

pub const FIRST_CLIENT_MS: u64 = 30_000;
pub const GRACE_MS: u64 = 3_000;
pub const UNATTENDED_MS: u64 = 30_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClientId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Via {
    Input,
    Pipe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Parting {
    Farewell,
    Lost,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Event {
    Joined {
        client: ClientId,
        via: Via,
        attends: bool,
    },
    Left {
        client: ClientId,
        parting: Parting,
    },
    InputClosed,
    AskedToEnd,
    Tick,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StopReason {
    NoClient,
    WindowClosed,
    WindowLost,
    AskedToEnd,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Effect {
    StopListening,
    StopCore(StopReason),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Watch {
    Idle,
    FirstClient(Time),
    Grace(Time),
    Unattended(Time),
    Over,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Attendance {
    attended: bool,
    windows: BTreeSet<ClientId>,
    input: Option<ClientId>,
    watch: Watch,
}

impl Attendance {
    pub fn new(attended: bool, now: Time) -> Self {
        let watch = if attended {
            Watch::FirstClient(now.after(FIRST_CLIENT_MS))
        } else {
            Watch::Idle
        };
        Self {
            attended,
            windows: BTreeSet::new(),
            input: None,
            watch,
        }
    }

    pub fn next_wake(&self) -> Option<Time> {
        match self.watch {
            Watch::Idle | Watch::Over => None,
            Watch::FirstClient(at) | Watch::Grace(at) | Watch::Unattended(at) => Some(at),
        }
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Option<Effect> {
        if self.watch == Watch::Over {
            return None;
        }
        match event {
            Event::Joined {
                client,
                via,
                attends,
            } => {
                if attends {
                    self.windows.insert(client);
                    self.watch = Watch::Idle;
                    if via == Via::Input {
                        self.input = Some(client);
                    }
                }
                None
            }
            Event::Left { client, parting } => {
                if !self.windows.remove(&client) || !self.windows.is_empty() {
                    return None;
                }
                match parting {
                    Parting::Farewell => self.window_closed(),
                    Parting::Lost if self.input == Some(client) => {
                        Some(self.stop(StopReason::WindowLost))
                    }
                    Parting::Lost => {
                        self.watch = Watch::Grace(now.after(GRACE_MS));
                        None
                    }
                }
            }
            Event::InputClosed => {
                if let Some(client) = self.input {
                    self.windows.remove(&client);
                }
                self.windows
                    .is_empty()
                    .then(|| self.stop(StopReason::WindowLost))
            }
            Event::AskedToEnd => Some(self.stop(StopReason::AskedToEnd)),
            Event::Tick if self.next_wake().is_some_and(|at| at <= now) => match self.watch {
                Watch::FirstClient(_) => Some(self.stop(StopReason::NoClient)),
                Watch::Grace(_) => {
                    self.watch = if self.attended {
                        Watch::Unattended(now.after(UNATTENDED_MS))
                    } else {
                        Watch::Idle
                    };
                    Some(Effect::StopListening)
                }
                Watch::Unattended(_) => Some(self.stop(StopReason::WindowLost)),
                Watch::Idle | Watch::Over => None,
            },
            Event::Tick => None,
        }
    }

    fn window_closed(&mut self) -> Option<Effect> {
        Some(if self.attended {
            self.stop(StopReason::WindowClosed)
        } else {
            Effect::StopListening
        })
    }

    fn stop(&mut self, reason: StopReason) -> Effect {
        self.watch = Watch::Over;
        Effect::StopCore(reason)
    }
}
