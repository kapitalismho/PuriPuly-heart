use puripuly_base::Channel;
use puripuly_base::speech::{BLOCK_MS, Block};

use crate::catalog::{Model, Place};

const CLEAR_SPEECH: f32 = 0.5;
const CLEAR_BLOCKS: usize = 4;
const HINT_OF_SPEECH: f32 = 0.07;
const ABOVE_PAUSE_DB: f64 = 15.0;
const LEAST_POWER: f64 = 1e-12;
const USUAL_SPEED: f64 = 0.08;
const KANARIA_PEER_BUDGET_MS: u64 = 128;
const UNCANCELLABLE_MARGIN_MS: u64 = 24;

pub const PAUSE_MS: u64 = 192;
pub const SHORTEST_HANGOVER_MS: u64 = 400;
pub const LEFT_AFTER_PAUSE_MS: u64 = 200;
pub const SHORTEST_SPEECH_MS: u64 = 500;
pub const LONGEST_SPEECH_MS: u64 = 8_000;
pub const ATTEMPTS: u8 = 2;
pub const PREVIEW_MS: u64 = 5_000;
pub const PREVIEW_DUE_MS: u64 = 6_000;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pause {
    clear: usize,
    speech: Vec<f64>,
    silence: Vec<f64>,
    hint: bool,
}

impl Pause {
    pub fn hear(&mut self, block: &Block) {
        let energy: f64 = block
            .samples
            .iter()
            .map(|sample| f64::from(*sample) * f64::from(*sample))
            .sum();
        let power = energy / block.samples.len().max(1) as f64;
        if block.voiced {
            self.speech.push(power);
            self.silence.clear();
        } else {
            self.silence.push(power);
        }
        self.clear += usize::from(block.likeness >= CLEAR_SPEECH);
        self.hint |= block.likeness >= HINT_OF_SPEECH;
    }

    pub fn recognized_so_far(&mut self) {
        self.hint = false;
    }

    pub fn only_silence_followed(&self) -> bool {
        !self.hint
            && self.clear >= CLEAR_BLOCKS
            && !self.silence.is_empty()
            && rank(&self.speech, 0.75).max(LEAST_POWER) / rank(&self.silence, 0.5).max(LEAST_POWER)
                >= 10_f64.powf(ABOVE_PAUSE_DB / 10.0)
    }
}

fn rank(values: &[f64], share: f64) -> f64 {
    let mut values = values.to_vec();
    values.sort_unstable_by(f64::total_cmp);
    let place = share * values.len().saturating_sub(1) as f64;
    let below = place.floor() as usize;
    let Some(low) = values.get(below) else {
        return 0.0;
    };
    let high = values.get(below + 1).unwrap_or(low);
    low + (high - low) * place.fract()
}

pub fn pause_budget(hangover_ms: u64, silence_ms: u64) -> u64 {
    (hangover_ms.div_ceil(BLOCK_MS) * BLOCK_MS).saturating_sub(silence_ms)
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Speed(Option<f64>);

impl Speed {
    pub fn learn(&mut self, decode_ms: u64, audio_ms: f64) {
        if audio_ms > 0.0 {
            let share = decode_ms as f64 / audio_ms;
            self.0 = Some(self.0.map_or(share, |known| (known + share) / 2.0));
        }
    }

    pub fn has_room(self, model: Model, channel: Channel, audio_ms: f64, budget_ms: u64) -> bool {
        if model.place() == Place::Gpu {
            return true;
        }
        let mut budget = budget_ms as f64;
        if !model.cancels() {
            if channel == Channel::Peer && self.0.is_some() {
                budget = budget.min(KANARIA_PEER_BUDGET_MS as f64);
            }
            budget -= UNCANCELLABLE_MARGIN_MS as f64;
        }
        self.0.unwrap_or(USUAL_SPEED) * audio_ms <= budget
    }
}
