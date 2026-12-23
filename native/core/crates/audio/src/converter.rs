use puripuly_base::Time;
use puripuly_base::speech::{Interruption, Piece, Position, RATE};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler, WindowFunction};

const LEAST_CHUNK: u32 = 160;
const SAMPLES_PER_MS: u64 = RATE as u64 / 1_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Format {
    pub rate: u32,
    pub channels: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    Counted(u64),
    Estimated(u64),
}

pub struct Converter {
    format: Format,
    mixed: usize,
    resampling: Option<Resampling>,
    start: u64,
    taken: u64,
    next: u64,
}

struct Resampling {
    fft: Fft<f32>,
    waiting: Vec<f32>,
    made: Vec<f32>,
    skip: usize,
}

impl Converter {
    pub fn new(format: Format) -> Self {
        Self::mixing(format, format.channels)
    }

    pub fn mixing(format: Format, channels: u16) -> Self {
        Self {
            format,
            mixed: channels.min(format.channels).into(),
            resampling: (format.rate as usize != RATE).then(|| Resampling::new(format.rate)),
            start: 0,
            taken: 0,
            next: 0,
        }
    }

    pub fn starting(self, at: Position) -> Self {
        Self {
            start: at.0,
            next: at.0,
            ..self
        }
    }

    pub fn format(&self) -> Format {
        self.format
    }

    pub fn position(&self) -> Position {
        Position(self.next)
    }

    pub fn convert(&mut self, sound: &[f32], heard: Time) -> Option<Piece> {
        let width = usize::from(self.format.channels);
        let share = 1.0 / self.mixed as f32;
        let mono = sound
            .chunks_exact(width)
            .map(|frame| frame[..self.mixed].iter().sum::<f32>() * share);
        self.taken += (sound.len() / width) as u64;
        let samples = match &mut self.resampling {
            None => mono.collect(),
            Some(resampling) => {
                resampling.waiting.extend(mono);
                resampling.resample()
            }
        };
        self.piece(samples, heard)
    }

    pub fn lost(&mut self, loss: Loss) -> Interruption {
        let (Loss::Counted(frames) | Loss::Estimated(frames)) = loss;
        if let Some(resampling) = &mut self.resampling {
            resampling.restart();
        }
        self.taken += frames;
        let next = self.projected();
        let samples = next - self.next;
        self.next = next;
        Interruption::Lost {
            samples: matches!(loss, Loss::Counted(_)).then_some(samples),
        }
    }

    pub fn finish(mut self, heard: Time) -> Option<Piece> {
        let wanted = (self.projected() - self.next) as usize;
        let resampling = self.resampling.as_mut()?;
        let mut samples = Vec::with_capacity(wanted);
        while samples.len() < wanted {
            let chunk = resampling.fft.input_frames_next();
            resampling.waiting.resize(chunk, 0.0);
            samples.extend(resampling.resample());
        }
        samples.truncate(wanted);
        self.piece(samples, heard)
    }

    fn piece(&mut self, samples: Vec<f32>, heard: Time) -> Option<Piece> {
        if samples.is_empty() {
            return None;
        }
        let at = Position(self.next);
        self.next += samples.len() as u64;
        let behind = self.projected().saturating_sub(self.next) / SAMPLES_PER_MS;
        Some(Piece {
            at,
            heard: Time(heard.0.saturating_sub(behind)),
            samples,
        })
    }

    fn projected(&self) -> u64 {
        let rate = u64::from(self.format.rate);
        self.start + (self.taken * RATE as u64 + rate / 2) / rate
    }
}

fn gcd(one: u32, other: u32) -> u32 {
    if other == 0 {
        one
    } else {
        gcd(other, one % other)
    }
}

impl Resampling {
    fn new(rate: u32) -> Self {
        let least = (rate / 100).max(LEAST_CHUNK);
        let whole = rate / gcd(rate, RATE as u32);
        let even = if whole.is_multiple_of(2) {
            whole
        } else {
            2 * whole
        };
        let chunk = least.next_multiple_of(even) as usize;
        let fft = Fft::new_custom(
            rate as usize,
            RATE,
            chunk,
            1,
            1,
            WindowFunction::BlackmanHarris2,
            FixedSync::Both,
        )
        .expect("a sample rate above zero");
        Self {
            waiting: Vec::with_capacity(4 * fft.input_frames_max()),
            made: vec![0.0; fft.output_frames_max()],
            skip: fft.output_delay(),
            fft,
        }
    }

    fn restart(&mut self) {
        self.fft.reset();
        self.waiting.clear();
        self.skip = self.fft.output_delay();
    }

    fn resample(&mut self) -> Vec<f32> {
        let chunk = self.fft.input_frames_next();
        let size = self.made.len();
        let chunks = self.waiting.len() / chunk;
        let mut samples = Vec::with_capacity(chunks * size);
        for sound in self.waiting.chunks_exact(chunk) {
            let sound = InterleavedSlice::new(sound, 1, chunk).expect("one whole chunk");
            let mut made =
                InterleavedSlice::new_mut(&mut self.made, 1, size).expect("room for one chunk");
            self.fft
                .process_into_buffer(&sound, &mut made, None)
                .expect("buffers of the resampler's own size");
            let skipped = self.skip.min(size);
            self.skip -= skipped;
            samples.extend_from_slice(&self.made[skipped..]);
        }
        self.waiting.drain(..chunks * chunk);
        samples
    }
}
