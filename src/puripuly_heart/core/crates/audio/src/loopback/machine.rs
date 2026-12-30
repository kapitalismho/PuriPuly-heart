use puripuly_base::Time;

use crate::DeviceId;

pub const SETTLE_MS: u64 = 200;
pub const RETRY_MS: u64 = 2_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Wish {
    Default,
    Named(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Output {
    pub id: DeviceId,
    pub name: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outputs {
    pub present: Vec<Output>,
    pub default: Option<DeviceId>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Choice {
    pub output: Output,
    pub fallback: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Changed,
    Found(Outputs),
    Opened,
    Refused,
    Lost,
    Tick,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    Look,
    Close,
    Open(Choice),
    Report(Option<Choice>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Machine {
    wish: Wish,
    current: Option<Choice>,
    opening: Option<Choice>,
    look_at: Option<Time>,
}

impl Wish {
    pub fn named(name: &str) -> Self {
        if name.is_empty() {
            Self::Default
        } else {
            Self::Named(name.to_owned())
        }
    }

    pub fn choose(&self, outputs: &Outputs) -> Option<Choice> {
        let named = match self {
            Self::Default => None,
            Self::Named(name) => outputs.present.iter().find(|output| output.name == *name),
        };
        if let Some(output) = named {
            return Some(Choice {
                output: output.clone(),
                fallback: false,
            });
        }
        let default = outputs.default.as_ref()?;
        let output = outputs
            .present
            .iter()
            .find(|output| output.id == *default)?;
        Some(Choice {
            output: output.clone(),
            fallback: *self != Self::Default,
        })
    }
}

impl Machine {
    pub fn new(wish: Wish, current: Choice) -> Self {
        Self {
            wish,
            current: Some(current),
            opening: None,
            look_at: None,
        }
    }

    pub fn wish(&self) -> &Wish {
        &self.wish
    }

    pub fn next_look(&self) -> Option<Time> {
        self.look_at
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        match event {
            Event::Changed => self.look_at = Some(now.after(SETTLE_MS)),
            Event::Found(outputs) => self.found(now, &outputs, &mut effects),
            Event::Opened => {
                self.current = self.opening.take();
                effects.push(Effect::Report(self.current.clone()));
            }
            Event::Refused => {
                self.opening = None;
                self.look_at = Some(now.after(RETRY_MS));
            }
            Event::Lost => {
                self.leave(&mut effects);
                self.look_at = Some(now);
            }
            Event::Tick => {}
        }
        if self.look_at.is_some_and(|at| at <= now) {
            self.look_at = None;
            effects.push(Effect::Look);
        }
        effects
    }

    fn found(&mut self, now: Time, outputs: &Outputs, effects: &mut Vec<Effect>) {
        let choice = self.wish.choose(outputs);
        let captured = |choice: &Choice| {
            self.current
                .as_ref()
                .is_some_and(|current| current.output.id == choice.output.id)
        };
        if choice.as_ref().is_some_and(captured) {
            if self.current != choice {
                self.current = choice;
                effects.push(Effect::Report(self.current.clone()));
            }
            return;
        }
        if let Some(choice) = choice {
            self.opening = Some(choice.clone());
            effects.push(Effect::Open(choice));
        } else if self.current.is_none() {
            self.look_at = Some(now.after(RETRY_MS));
        }
    }

    fn leave(&mut self, effects: &mut Vec<Effect>) {
        if self.current.take().is_some() {
            effects.push(Effect::Close);
            effects.push(Effect::Report(None));
        }
    }
}
