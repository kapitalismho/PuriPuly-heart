use crate::Format;

pub(super) const SILENT: f32 = 1.0 / 32_768.0;
const FIRST: usize = 2;

pub(super) struct Mixer {
    channels: usize,
    first_carry: bool,
    others: Vec<bool>,
    share: f32,
    step: f32,
    mixed: Vec<f32>,
}

fn carries(sample: f32) -> bool {
    sample != 0.0 && sample.abs() != SILENT
}

impl Mixer {
    pub fn new(format: Format) -> Self {
        let channels = usize::from(format.channels);
        Self {
            channels,
            first_carry: channels <= FIRST,
            others: vec![false; channels.saturating_sub(FIRST)],
            share: 0.0,
            step: 1.0 / format.rate as f32,
            mixed: Vec::new(),
        }
    }

    pub fn mix(&mut self, sound: &[f32]) -> &[f32] {
        let frames = sound.chunks_exact(self.channels);
        self.first_carry |= frames
            .clone()
            .any(|frame| frame.iter().take(FIRST).any(|sample| carries(*sample)));
        if !self.first_carry {
            for frame in frames.clone() {
                for (other, sample) in self.others.iter_mut().zip(&frame[FIRST..]) {
                    *other |= carries(*sample);
                }
            }
        }
        let count = self.others.iter().filter(|carries| **carries).count();
        let wanted = 1.0 / count.max(1) as f32;
        if count > 0 && self.share == 0.0 {
            self.share = wanted;
        }
        let first_share = 1.0 / self.channels.min(FIRST) as f32;
        self.mixed.clear();
        for frame in frames {
            let first: f32 = frame.iter().take(FIRST).sum();
            let mut mixed = first * first_share;
            if count > 0 {
                self.share = (self.share - self.step).max(wanted);
                let others = self.others.iter().zip(&frame[FIRST..]);
                mixed += self.share
                    * others
                        .filter(|(carries, _)| **carries)
                        .map(|(_, sample)| sample)
                        .sum::<f32>();
            }
            self.mixed.push(mixed);
        }
        &self.mixed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: usize = 1_000;

    fn mixer(channels: u16) -> Mixer {
        Mixer::new(Format {
            rate: RATE as u32,
            channels,
        })
    }

    fn last(mixer: &mut Mixer, frame: &[f32]) -> f32 {
        *mixer.mix(&frame.repeat(RATE)).last().unwrap()
    }

    #[test]
    fn the_first_two_inputs_are_averaged_whatever_the_others_carry() {
        assert_eq!(last(&mut mixer(1), &[0.5]), 0.5);
        assert_eq!(last(&mut mixer(2), &[0.5, 0.25]), 0.375);
        assert_eq!(last(&mut mixer(2), &[0.5, 0.0]), 0.25);
        assert_eq!(last(&mut mixer(5), &[0.5, 0.0, 0.5, 0.001, 0.5]), 0.25);
        assert_eq!(
            last(&mut mixer(3), &[0.5 * SILENT, 0.0, 0.5]),
            0.25 * SILENT
        );
    }

    #[test]
    fn the_others_are_heard_while_the_first_two_are_silent_and_their_level_never_jumps() {
        let mut mixer = mixer(5);
        assert_eq!(
            last(&mut mixer, &[SILENT, 0.0, 0.5, 0.0, 0.0]),
            0.5 + SILENT / 2.0
        );
        let fading = mixer.mix(&[0.0, 0.0, 0.5, 0.25, 0.0].repeat(RATE)).to_vec();
        assert!((fading[0] - 0.75).abs() < 0.001 && fading[RATE - 1] == 0.375);
        assert!(
            fading
                .windows(2)
                .all(|pair| (pair[0] - pair[1]).abs() < 0.001)
        );
        assert_eq!(last(&mut mixer, &[0.5, 0.0, 0.5, 0.0, 0.5]), 0.5);
    }
}
