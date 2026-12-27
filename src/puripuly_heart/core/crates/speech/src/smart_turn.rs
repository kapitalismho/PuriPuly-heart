use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, OnceLock};
use std::thread;

use ort::session::Session;
use ort::value::TensorRef;
use puripuly_base::{Clock, Failure, FailureCategory, Time};
use realfft::{RealFftPlanner, RealToComplex};

use crate::cut::{PauseId, Unanswered};
use crate::machine::WINDOW;
use crate::runtime::Runtime;

const FFT: usize = 400;
const HOP: usize = 160;
const BINS: usize = FFT / 2 + 1;
const FRAMES: usize = WINDOW / HOP;
const MELS: usize = 80;
const MEL_FLOOR: f64 = 1e-10;
const EPSILON: f32 = 1e-7;
const LANGUAGES: [&str; 21] = [
    "ar", "zh", "da", "nl", "de", "en", "fi", "fr", "hi", "id", "it", "ja", "ko", "no", "pl", "pt",
    "ru", "es", "tr", "uk", "vi",
];

pub fn judges_language(language: &str) -> bool {
    let language = language.trim().to_lowercase();
    let base = language.split(['-', '_']).next().unwrap_or_default();
    LANGUAGES.contains(&base)
}

struct MelBand {
    first: usize,
    weights: Vec<f64>,
}

struct Analysis {
    fft: Arc<dyn RealToComplex<f64>>,
    hann: [f64; FFT],
    mel: Vec<MelBand>,
}

impl Analysis {
    fn get() -> &'static Self {
        static ANALYSIS: OnceLock<Analysis> = OnceLock::new();
        ANALYSIS.get_or_init(|| Self {
            fft: RealFftPlanner::new().plan_fft_forward(FFT),
            hann: std::array::from_fn(|index| {
                0.5 - 0.5 * (std::f64::consts::TAU * index as f64 / FFT as f64).cos()
            }),
            mel: mel_bands(),
        })
    }
}

fn mel_to_hertz(mel: f64) -> f64 {
    if mel >= 15.0 {
        1000.0 * ((6.4_f64.ln() / 27.0) * (mel - 15.0)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

fn mel_bands() -> Vec<MelBand> {
    let highest = 15.0 + (8.0_f64).ln() * 27.0 / 6.4_f64.ln();
    let edges: Vec<f64> = (0..MELS + 2)
        .map(|index| mel_to_hertz(highest * index as f64 / (MELS + 1) as f64))
        .collect();
    edges
        .windows(3)
        .map(|edge| {
            let weight = |bin: usize| {
                let hertz = bin as f64 * 8000.0 / (BINS - 1) as f64;
                let rising = (hertz - edge[0]) / (edge[1] - edge[0]);
                let falling = (edge[2] - hertz) / (edge[2] - edge[1]);
                rising.min(falling).max(0.0) * 2.0 / (edge[2] - edge[0])
            };
            let inside = |bin: &usize| weight(*bin) > 0.0;
            let first = (0..BINS).find(inside).unwrap_or(0);
            MelBand {
                first,
                weights: (first..BINS).take_while(inside).map(weight).collect(),
            }
        })
        .collect()
}

fn sum(values: &[f32], of: impl Fn(f32) -> f32 + Copy) -> f32 {
    if values.len() > 128 {
        let half = values.len() / 2;
        let (left, right) = values.split_at(half - half % 8);
        return sum(left, of) + sum(right, of);
    }
    let (eights, rest) = values.as_chunks::<8>();
    let mut sums = [0.0_f32; 8];
    for eight in eights {
        for (sum, value) in sums.iter_mut().zip(eight) {
            *sum += of(*value);
        }
    }
    let [a, b, c, d, e, f, g, h] = sums;
    let whole = ((a + b) + (c + d)) + ((e + f) + (g + h));
    rest.iter().fold(whole, |sum, value| sum + of(*value))
}

pub fn features(sound: &[f32]) -> Vec<f32> {
    let analysis = Analysis::get();
    let count = sound.len() as f32;
    let mean = sum(sound, |sample| sample) / count;
    let variance = sum(sound, |sample| (sample - mean) * (sample - mean)) / count;
    let scale = (variance + EPSILON).sqrt();
    let half = FFT / 2;
    let last = sound.len() - 1;
    let sample = |index: usize| {
        let index = index.abs_diff(half);
        let index = if index > last {
            2 * last - index
        } else {
            index
        };
        f64::from((sound[index] - mean) / scale)
    };
    let mut input = analysis.fft.make_input_vec();
    let mut spectrum = analysis.fft.make_output_vec();
    let mut scratch = analysis.fft.make_scratch_vec();
    let mut power = [0.0; BINS];
    let mut mel = vec![0.0_f64; MELS * FRAMES];
    for frame in 0..FRAMES {
        for (index, value) in input.iter_mut().enumerate() {
            *value = sample(frame * HOP + index) * analysis.hann[index];
        }
        analysis
            .fft
            .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
            .expect("the buffers come from this transform");
        for (power, bin) in power.iter_mut().zip(&spectrum) {
            *power = bin.norm_sqr();
        }
        for (band, filter) in analysis.mel.iter().enumerate() {
            let energy: f64 = filter
                .weights
                .iter()
                .zip(&power[filter.first..])
                .map(|(weight, power)| weight * power)
                .sum();
            mel[band * FRAMES + frame] = energy.max(MEL_FLOOR).log10();
        }
    }
    let floor = mel.iter().copied().fold(f64::NEG_INFINITY, f64::max) - 8.0;
    mel.iter()
        .map(|value| ((value.max(floor) + 4.0) / 4.0) as f32)
        .collect()
}

pub struct SmartTurnModel(Session);

impl SmartTurnModel {
    pub fn load(runtime: &Runtime, model: &Path) -> Result<Self, Failure> {
        runtime
            .session(model, |builder| {
                let builder = builder
                    .with_intra_threads(2)?
                    .with_parallel_execution(false)?
                    .with_memory_pattern(false)?
                    .with_config_entry("session.force_spinning_stop", "1")?;
                if is_x86_feature_detected!("avx512vnni") || is_x86_feature_detected!("avxvnni") {
                    Ok(builder)
                } else {
                    builder.with_config_entry("session.x64quantprecision", "1")
                }
            })
            .map(Self)
            .map_err(|error| failed("smart_turn_prepare", &error))
    }

    pub fn score(&mut self, sound: &[f32]) -> Result<f32, Failure> {
        self.run(&features(sound))
            .map_err(|error| failed("smart_turn_predict", &error))
    }

    fn run(&mut self, features: &[f32]) -> ort::Result<f32> {
        let outputs = self.0.run(ort::inputs![
            "input_features" => TensorRef::from_array_view(([1, MELS, FRAMES], features))?,
        ])?;
        let (_, score) = outputs[0].try_extract_tensor::<f32>()?;
        Ok(score[0])
    }
}

struct Question {
    pause: PauseId,
    sound: Vec<f32>,
    answers: Sender<Answer>,
}

pub(crate) struct Answer {
    pub pause: PauseId,
    pub at: Time,
    pub score: Result<f32, Unanswered>,
}

const LOADING: u8 = 0;
const FREE: u8 = 1;
const BUSY: u8 = 2;
const BROKEN: u8 = 3;

struct Judge {
    questions: Sender<Question>,
    state: Arc<AtomicU8>,
}

struct Shared {
    runtime: Runtime,
    model: PathBuf,
    clock: Clock,
    judge: OnceLock<Judge>,
}

#[derive(Clone)]
pub struct SmartTurn(Arc<Shared>);

impl SmartTurn {
    pub fn new(runtime: Runtime, model: PathBuf, clock: Clock) -> Self {
        Self(Arc::new(Shared {
            runtime,
            model,
            clock,
            judge: OnceLock::new(),
        }))
    }

    pub fn prepare(&self) {
        self.judge();
    }

    pub(crate) fn ask(
        &self,
        pause: PauseId,
        sound: Vec<f32>,
        answers: &Sender<Answer>,
    ) -> Result<(), Unanswered> {
        let judge = self.judge();
        match judge
            .state
            .compare_exchange(FREE, BUSY, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => judge
                .questions
                .send(Question {
                    pause,
                    sound,
                    answers: answers.clone(),
                })
                .map_err(|_| Unanswered::Unavailable),
            Err(BUSY) => Err(Unanswered::Busy),
            Err(_) => Err(Unanswered::Unavailable),
        }
    }

    fn judge(&self) -> &Judge {
        self.0.judge.get_or_init(|| {
            let (questions, inbox) = mpsc::channel();
            let state = Arc::new(AtomicU8::new(LOADING));
            let (runtime, model) = (self.0.runtime.clone(), self.0.model.clone());
            let (clock, shared) = (self.0.clock, state.clone());
            let spawned = thread::Builder::new()
                .name("smart-turn".into())
                .spawn(move || judge_turns(&runtime, &model, clock, &inbox, &shared));
            if let Err(error) = spawned {
                log::warn!("{}", failed("smart_turn_prepare", &error));
                state.store(BROKEN, Ordering::Release);
            }
            Judge { questions, state }
        })
    }
}

fn judge_turns(
    runtime: &Runtime,
    model: &Path,
    clock: Clock,
    questions: &Receiver<Question>,
    state: &AtomicU8,
) {
    let mut model = match SmartTurnModel::load(runtime, model) {
        Ok(model) => model,
        Err(failure) => {
            log::warn!("{failure}");
            state.store(BROKEN, Ordering::Release);
            return;
        }
    };
    state.store(FREE, Ordering::Release);
    while let Ok(question) = questions.recv() {
        let score = match model.score(&question.sound) {
            Ok(score) if score.is_finite() => Ok(score),
            Ok(_) => {
                log::warn!("{}", failure("smart_turn_predict", "nonfinite"));
                Err(Unanswered::NotFinite)
            }
            Err(failure) => {
                log::warn!("{failure}");
                Err(Unanswered::Failed)
            }
        };
        let _ = question.answers.send(Answer {
            pause: question.pause,
            at: clock.now(),
            score,
        });
        state.store(FREE, Ordering::Release);
    }
}

fn failure(operation: &str, reason: &str) -> Failure {
    Failure::new(
        "capture.peer",
        operation,
        &format!("capture.peer.smart_turn_{reason}"),
        FailureCategory::Internal,
    )
}

fn failed(operation: &str, error: &dyn std::fmt::Display) -> Failure {
    failure(operation, "failed").with("detail", error.to_string())
}
