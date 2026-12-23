use puripuly_base::Time;
use puripuly_base::speech::{BLOCK, Block, Boundary, Interruption, Position, RATE};

use crate::cut::{Cut, PauseId, Rule, Step, Unanswered, Verdict};
use crate::gate::{Change, Gate, Observed};
use crate::settings::{Cutting, Settings};
use crate::tape::Tape;

pub const WINDOW: usize = 8 * RATE;

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Scored {
        block: Block,
        began: Time,
        muted: bool,
    },
    Rest {
        block: Block,
        muted: bool,
    },
    Interrupted(Interruption),
    Changed(Settings),
    Shared(bool),
    Answered(PauseId, Time, Result<f32, Unanswered>),
    Tick,
    Ended,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    Began {
        onset: bool,
        ends_after_ms: u64,
        from: Position,
        lead: Vec<Block>,
    },
    Sound {
        inside: bool,
        block: Block,
    },
    Ended {
        boundary: Boundary,
        silence_ms: u64,
        unfinished: bool,
        at: Time,
    },
    Interrupted(Interruption),
    ForgetSound,
    Prepare,
    Ask(PauseId, Vec<f32>),
    Decided(Verdict),
    Observed(Observed),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Machine {
    gate: Gate,
    cut: Cut,
    tape: Tape,
    overlap: Vec<Block>,
    turn: Tape,
    since: Time,
    muted: bool,
}

impl Machine {
    pub fn new(settings: Settings) -> Self {
        Self {
            gate: Gate::new(settings),
            cut: Cut::default(),
            tape: Tape::default(),
            overlap: Vec::new(),
            turn: Tape::default(),
            since: Time::ZERO,
            muted: false,
        }
    }

    pub fn settings(&self) -> &Settings {
        self.gate.settings()
    }

    pub fn following(&self) -> bool {
        self.gate.following()
    }

    pub fn rising(&self) -> usize {
        self.gate.rising()
    }

    pub fn next_wake(&self) -> Option<Time> {
        self.cut.next_wake()
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        match event {
            Event::Scored {
                block,
                began,
                muted,
            } => {
                if self.gate.rising() == 0 {
                    self.since = began;
                }
                self.scored(now, block, muted, &mut effects);
            }
            Event::Rest { block, muted } => {
                if !muted {
                    effects.push(Effect::Sound {
                        inside: false,
                        block,
                    });
                }
            }
            Event::Interrupted(interruption) => {
                self.close(now, Boundary::Interrupted, &mut effects);
                self.muted = false;
                effects.push(Effect::Interrupted(interruption));
            }
            Event::Changed(settings) => self.gate.change(settings),
            Event::Shared(shared) => self.gate.share(shared),
            Event::Answered(pause, at, answer) => self.cut.on_answer(pause, at, answer),
            Event::Tick => {
                if let Some(boundary) = self.cut.on_time(now) {
                    self.end(now, boundary, &mut effects);
                }
            }
            Event::Ended => self.close(now, Boundary::SourceEnded, &mut effects),
        }
        effects
    }

    fn scored(&mut self, now: Time, mut block: Block, muted: bool, effects: &mut Vec<Effect>) {
        if muted && !self.muted {
            effects.push(Effect::Interrupted(Interruption::Muted));
        }
        self.muted = muted;
        let settings = *self.gate.settings();
        let observed = self.gate.on_block(block.likeness);
        block.voiced = observed.voiced;
        effects.push(Effect::Observed(observed));
        if let Some(Change::Began {
            onset,
            pre_roll,
            proved,
        }) = observed.change
        {
            self.begin(&settings, onset, pre_roll, proved, &block, effects);
        }
        let ended = match observed.change {
            Some(Change::Ended {
                boundary,
                silence_ms,
            }) => Some((boundary, silence_ms)),
            _ => None,
        };
        let inside = self.gate.speaking() || ended.is_some();
        if inside || !muted {
            effects.push(Effect::Sound {
                inside,
                block: block.clone(),
            });
        }
        if let Some((boundary, silence_ms)) = ended {
            effects.push(Effect::Ended {
                boundary,
                silence_ms,
                unfinished: false,
                at: now,
            });
        }
        if observed.settled {
            self.overlap.clear();
            effects.push(Effect::ForgetSound);
        }
        if muted && settings.cutting == Cutting::Never {
            self.forget();
            effects.push(Effect::ForgetSound);
            return;
        }
        let heard = block.heard;
        let samples = block.samples.len();
        if inside && matches!(settings.cutting, Cutting::ForDelivery { .. }) {
            self.turn.push(block.clone(), WINDOW);
        }
        self.tape
            .push(block, self.gate.settings().pre_roll() + 2 * BLOCK);
        for step in self.cut.on_block(now, heard, samples, observed.voiced) {
            match step {
                Step::Ask(pause) => effects.push(Effect::Ask(pause, self.turn.window(WINDOW))),
                Step::Decided(verdict) => effects.push(Effect::Decided(verdict)),
                Step::Cut(boundary) => self.end(now, boundary, effects),
            }
        }
    }

    fn begin(
        &mut self,
        settings: &Settings,
        onset: bool,
        pre_roll: usize,
        proved: usize,
        block: &Block,
        effects: &mut Vec<Effect>,
    ) {
        let lead = if onset {
            self.turn.clear();
            self.tape.last(pre_roll + (proved - 1) * BLOCK)
        } else {
            std::mem::take(&mut self.overlap)
        };
        let first = match proved {
            1 => block,
            _ => &lead[lead.len() + 1 - proved],
        };
        let from = first.at;
        if let Cutting::ForDelivery { cloud, smart_turn } = settings.cutting {
            for block in &lead {
                self.turn.push(block.clone(), WINDOW);
            }
            if smart_turn {
                effects.push(Effect::Prepare);
            }
            let rule = Rule {
                cloud,
                smart_turn,
                hangover_ms: settings.hangover_ms,
            };
            self.cut.begin(rule, self.since);
        }
        effects.push(Effect::Began {
            onset,
            ends_after_ms: settings.hangover_ms,
            from,
            lead,
        });
    }

    fn end(&mut self, now: Time, boundary: Boundary, effects: &mut Vec<Effect>) {
        let silence_ms = self.gate.silence_ms();
        let unfinished = self.cut.end();
        if boundary == Boundary::Deadline {
            let overlap = self.gate.cut_off();
            self.overlap = self.tape.last(overlap);
        } else {
            self.forget();
            effects.push(Effect::ForgetSound);
        }
        effects.push(Effect::Ended {
            boundary,
            silence_ms,
            unfinished,
            at: now,
        });
    }

    fn close(&mut self, now: Time, boundary: Boundary, effects: &mut Vec<Effect>) {
        if self.gate.speaking() {
            self.end(now, boundary, effects);
        } else {
            self.forget();
            effects.push(Effect::ForgetSound);
        }
    }

    fn forget(&mut self) {
        self.gate.reset();
        self.tape.clear();
        self.overlap.clear();
        self.turn.clear();
    }
}
