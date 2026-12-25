use puripuly_base::speech::{BLOCK, BLOCK_MS, Boundary, RATE};

use crate::settings::{Cutting, Settings};

pub const SHARED_FROM_MS: u64 = 4_000;
pub const SHARED_PAUSE_MS: u64 = 192;
pub const OVERLAP_MS: usize = 300;

const OVERLAP: usize = OVERLAP_MS * RATE / 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Phase {
    Quiet,
    Rising { blocks: usize, pre_roll: usize },
    Speaking { blocks: u64, silent: u64 },
    CutOff { silent: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observed {
    pub voiced: bool,
    pub threshold: f64,
    pub change: Option<Change>,
    pub discarded: usize,
    pub settled: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    Began {
        onset: bool,
        pre_roll: usize,
        proved: usize,
    },
    Ended {
        boundary: Boundary,
        silence_ms: u64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Gate {
    settings: Settings,
    next: Option<Settings>,
    phase: Phase,
    kept: usize,
    voiced: bool,
    shared: bool,
}

impl Gate {
    pub fn new(settings: Settings) -> Self {
        Self {
            settings,
            next: None,
            phase: Phase::Quiet,
            kept: 0,
            voiced: false,
            shared: false,
        }
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    pub fn speaking(&self) -> bool {
        matches!(self.phase, Phase::Speaking { .. })
    }

    pub fn following(&self) -> bool {
        matches!(self.phase, Phase::Speaking { .. } | Phase::CutOff { .. })
    }

    pub fn rising(&self) -> usize {
        match self.phase {
            Phase::Rising { blocks, .. } => blocks,
            _ => 0,
        }
    }

    pub fn share(&mut self, shared: bool) {
        self.shared = shared;
    }

    pub fn change(&mut self, settings: Settings) {
        self.next = Some(settings);
        if !self.speaking() {
            if let Phase::Rising { .. } = self.phase {
                self.phase = Phase::Quiet;
            }
            self.settle();
        }
    }

    pub fn on_block(&mut self, likeness: f32) -> Observed {
        let threshold = match self.phase {
            Phase::Speaking { .. } | Phase::CutOff { .. } => self.settings.exit(),
            _ if self.settings.cutting == Cutting::Never && self.voiced => self.settings.exit(),
            Phase::Quiet | Phase::Rising { .. } => self.settings.onset,
        };
        let voiced = f64::from(likeness) >= threshold;
        self.voiced = voiced;
        let mut observed = Observed {
            voiced,
            threshold,
            change: None,
            discarded: 0,
            settled: false,
        };
        match self.phase {
            _ if self.settings.cutting == Cutting::Never => {}
            Phase::Quiet if voiced => self.rise(0, self.kept, &mut observed),
            Phase::Quiet => {}
            Phase::Rising { blocks, pre_roll } if voiced => {
                self.rise(blocks, pre_roll, &mut observed);
            }
            Phase::Rising { blocks, .. } => {
                observed.discarded = blocks;
                self.phase = Phase::Quiet;
            }
            Phase::CutOff { .. } if voiced => {
                self.phase = Phase::Speaking {
                    blocks: 1,
                    silent: 0,
                };
                observed.change = Some(Change::Began {
                    onset: false,
                    pre_roll: 0,
                    proved: 1,
                });
            }
            Phase::CutOff { silent } => {
                let silent = silent + 1;
                observed.settled = silent >= self.settings.hangover_blocks().max(1);
                self.phase = if observed.settled {
                    Phase::Quiet
                } else {
                    Phase::CutOff { silent }
                };
            }
            Phase::Speaking { blocks, silent } => {
                let blocks = blocks + 1;
                let silent = if voiced { 0 } else { silent + 1 };
                self.phase = Phase::Speaking { blocks, silent };
                if let Some(boundary) = self.natural_end(blocks, silent) {
                    observed.change = Some(Change::Ended {
                        boundary,
                        silence_ms: silent * BLOCK_MS,
                    });
                    observed.settled = true;
                    self.phase = Phase::Quiet;
                    self.settle();
                }
            }
        }
        self.kept = (self.kept + BLOCK).min(self.settings.pre_roll());
        observed
    }

    pub fn silence_ms(&self) -> u64 {
        match self.phase {
            Phase::Speaking { silent, .. } => silent * BLOCK_MS,
            _ => 0,
        }
    }

    pub fn cut_off(&mut self) -> usize {
        let Phase::Speaking { blocks, .. } = self.phase else {
            return 0;
        };
        let overlap = OVERLAP.min(blocks as usize * BLOCK).min(self.kept);
        self.phase = Phase::CutOff { silent: 0 };
        self.settle();
        overlap
    }

    pub fn reset(&mut self) {
        self.phase = Phase::Quiet;
        self.kept = 0;
        self.voiced = false;
        self.settle();
    }

    fn rise(&mut self, blocks: usize, pre_roll: usize, observed: &mut Observed) {
        let blocks = blocks + 1;
        if blocks < self.settings.onset_blocks() {
            self.phase = Phase::Rising { blocks, pre_roll };
            return;
        }
        self.phase = Phase::Speaking {
            blocks: blocks as u64,
            silent: 0,
        };
        observed.change = Some(Change::Began {
            onset: true,
            pre_roll,
            proved: blocks,
        });
    }

    fn natural_end(&self, blocks: u64, silent: u64) -> Option<Boundary> {
        if silent == 0 || self.settings.cutting != Cutting::AtSilence {
            None
        } else if silent >= self.settings.hangover_blocks() {
            Some(Boundary::Silence)
        } else if self.shared
            && blocks * BLOCK_MS > SHARED_FROM_MS
            && silent * BLOCK_MS >= SHARED_PAUSE_MS
        {
            Some(Boundary::Pause)
        } else {
            None
        }
    }

    fn settle(&mut self) {
        if let Some(settings) = self.next.take() {
            self.settings = settings;
            if settings.cutting == Cutting::Never {
                self.phase = Phase::Quiet;
            }
            self.kept = self.kept.min(settings.pre_roll());
        }
    }
}
