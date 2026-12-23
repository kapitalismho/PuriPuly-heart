use crate::Format;

pub(super) const SILENT: f32 = 1.0 / 32_768.0;
const ALWAYS_MIXED: usize = 2;

pub(super) struct Mixer {
    carries: Vec<bool>,
    mixed: Vec<f32>,
}

impl Mixer {
    pub fn new(format: Format) -> Self {
        let channels = usize::from(format.channels);
        Self {
            carries: vec![channels <= ALWAYS_MIXED; channels],
            mixed: Vec::new(),
        }
    }

    pub fn mix(&mut self, sound: &[f32]) -> &[f32] {
        let frames = sound.chunks_exact(self.carries.len());
        for frame in frames.clone() {
            for (carries, sample) in self.carries.iter_mut().zip(frame) {
                *carries |= sample.abs() > SILENT;
            }
        }
        let carrying = self.carries.iter().filter(|carries| **carries).count();
        let share = 1.0 / carrying.max(1) as f32;
        self.mixed.clear();
        self.mixed
            .extend(frames.map(|frame| frame.iter().sum::<f32>() * share));
        &self.mixed
    }
}
