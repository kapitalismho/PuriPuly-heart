use puripuly_base::speech::{BLOCK_MS, RATE, SegmentId};

use crate::gate::Observed;
use crate::settings::Settings;

const INTERVAL_MS: u64 = 10_000;

#[derive(Clone, Debug, Default)]
struct Window {
    samples: usize,
    energy: f64,
    highest: Option<f32>,
    thresholds: Option<(f64, f64)>,
    voiced: u64,
    discarded: u64,
    longest_discarded: usize,
    committed: u64,
    rollovers: u64,
    settings: Option<Settings>,
}

#[derive(Debug, Default)]
pub struct Journal {
    window: Window,
    generation: u64,
}

fn score(value: Option<f64>) -> String {
    value.map_or_else(|| "unknown".to_owned(), |value| format!("{value:.4}"))
}

impl Journal {
    pub fn block(
        &mut self,
        samples: &[f32],
        likeness: f32,
        observed: &Observed,
        settings: &Settings,
        rising: usize,
    ) {
        let window = &mut self.window;
        window.settings.get_or_insert(*settings);
        window.samples += samples.len();
        window.energy += samples
            .iter()
            .map(|&sample| f64::from(sample) * f64::from(sample))
            .sum::<f64>();
        window.highest = Some(window.highest.map_or(likeness, |high| high.max(likeness)));
        let threshold = observed.threshold;
        window.thresholds = Some(
            window
                .thresholds
                .map_or((threshold, threshold), |(low, high)| {
                    (low.min(threshold), high.max(threshold))
                }),
        );
        window.voiced += u64::from(observed.voiced);
        if observed.discarded > 0 {
            window.discarded += 1;
            window.longest_discarded = window.longest_discarded.max(observed.discarded);
        }
        if (window.samples * 1000 / RATE) as u64 >= INTERVAL_MS {
            self.flush("interval", rising);
        }
    }

    pub fn committed(&mut self, segment: SegmentId, onset: bool, settings: &Settings) {
        self.window.committed += 1;
        self.window.rollovers += u64::from(!onset);
        let applied = if onset {
            settings.onset
        } else {
            settings.exit()
        };
        log::info!(
            "[VAD] committed channel=peer utterance_id={} kind={} applied_threshold={applied:.4} \
             onset_threshold={:.4} continuation_threshold={:.4} start_commit_chunks={}",
            segment.number,
            if onset { "onset" } else { "rollover" },
            settings.onset,
            settings.exit(),
            settings.onset_blocks(),
        );
    }

    pub fn renewed(&mut self) {
        self.flush("settings_change", 0);
        self.generation += 1;
    }

    pub fn flush(&mut self, reason: &str, rising: usize) {
        let window = std::mem::take(&mut self.window);
        let Some(settings) = window.settings else {
            return;
        };
        log::info!(
            "[VAD] window channel=peer reason={reason} generation={} observed_audio_ms={} \
             input_rms={:.5} max_probability={} threshold_min={} threshold_max={} \
             threshold_hits={} candidate_discarded={} candidate_max_run_ms={:.1} \
             candidate_pending_chunks={rising} committed={} rollovers={} onset_threshold={:.4} \
             continuation_threshold={:.4} start_debounce_chunks={} start_commit_chunks={}",
            self.generation,
            window.samples * 1000 / RATE,
            (window.energy / window.samples.max(1) as f64).sqrt(),
            score(window.highest.map(f64::from)),
            score(window.thresholds.map(|(low, _)| low)),
            score(window.thresholds.map(|(_, high)| high)),
            window.voiced,
            window.discarded,
            (window.longest_discarded as u64 * BLOCK_MS) as f64,
            window.committed,
            window.rollovers,
            settings.onset,
            settings.exit(),
            settings.onset_blocks(),
            settings.onset_blocks(),
        );
    }
}
