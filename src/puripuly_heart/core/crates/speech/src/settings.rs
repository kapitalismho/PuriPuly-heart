use puripuly_base::speech::{BLOCK_MS, RATE};

const LOWEST: f64 = 0.10;
const EXIT_BELOW_ONSET: f64 = 0.10;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub onset: f64,
    pub hangover_ms: u64,
    pub pre_roll_ms: u64,
    pub cutting: Cutting,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cutting {
    AtSilence,
    ForDelivery { cloud: bool, smart_turn: bool },
    Never,
}

impl Settings {
    pub const OWN: Self = Self {
        onset: 0.3,
        hangover_ms: 400,
        pre_roll_ms: 500,
        cutting: Cutting::AtSilence,
    };

    pub const PEER: Self = Self {
        onset: 0.4,
        hangover_ms: 500,
        pre_roll_ms: 500,
        cutting: Cutting::ForDelivery {
            cloud: false,
            smart_turn: true,
        },
    };

    pub fn exit(&self) -> f64 {
        LOWEST.max(self.onset - EXIT_BELOW_ONSET)
    }

    pub fn onset_blocks(&self) -> usize {
        match self.cutting {
            Cutting::ForDelivery { .. } => 3,
            Cutting::AtSilence | Cutting::Never => 1,
        }
    }

    pub(crate) fn hangover_blocks(&self) -> u64 {
        self.hangover_ms.div_ceil(BLOCK_MS)
    }

    pub(crate) fn pre_roll(&self) -> usize {
        (self.pre_roll_ms.max(1) as usize) * (RATE / 1000)
    }
}
