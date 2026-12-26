use puripuly_base::speech::RATE;

pub(super) fn wav(pcm: &[u8]) -> Vec<u8> {
    let rate = RATE as u32;
    let length = pcm.len() as u32;
    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend(b"RIFF");
    wav.extend((36 + length).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16_u32.to_le_bytes());
    wav.extend(1_u16.to_le_bytes());
    wav.extend(1_u16.to_le_bytes());
    wav.extend(rate.to_le_bytes());
    wav.extend((rate * 2).to_le_bytes());
    wav.extend(2_u16.to_le_bytes());
    wav.extend(16_u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend(length.to_le_bytes());
    wav.extend(pcm);
    wav
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Upsampling {
    previous: Option<i32>,
    odd: bool,
}

impl Upsampling {
    pub(super) fn upsample(&mut self, pcm: &[u8]) -> Vec<u8> {
        let mut wire = Vec::with_capacity(pcm.len() * 3 / 2 + 2);
        let mut push = |sum: i32| wire.extend(((sum + 1).div_euclid(3) as i16).to_le_bytes());
        for sample in pcm.as_chunks::<2>().0 {
            let current = i32::from(i16::from_le_bytes(*sample));
            let previous = self.previous.unwrap_or(current);
            if self.odd {
                push(previous + 2 * current);
            } else {
                push(2 * previous + current);
                push(3 * current);
            }
            self.previous = Some(current);
            self.odd = !self.odd;
        }
        wire
    }
}
