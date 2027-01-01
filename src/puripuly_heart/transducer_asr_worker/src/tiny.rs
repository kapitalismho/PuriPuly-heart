use std::fs;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use flate2::read::GzDecoder;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tinyasr::{Files, Models, Transcription};

use crate::protocol::{HotwordSpec, TinyArgs};
use crate::{Engine, PROTOCOL, Transcript, milliseconds};

use crate::tinyasr_packs;

const VAD_SHA256: &str = "ec27d5c98bcd1f7936d0ff3fd6003eb937f8c431b9ab4da5843b40b73e403d82";
const MODEL_INVALID: &str = "model_invalid";
const VAD_INVALID: &str = "vad_invalid";
const THREADS: usize = 2;
const BEAM_SIZE: usize = 4;

fn verified(path: &Path, sha256: &str) -> Option<Vec<u8>> {
    fs::read(path)
        .ok()
        .filter(|bytes| format!("{:x}", Sha256::digest(bytes)) == sha256)
}

pub struct Tiny {
    models: Models,
    language: &'static str,
}

impl Tiny {
    pub fn start(args: &TinyArgs) -> Result<(Self, Value)> {
        let started = Instant::now();
        let (pack, language) =
            tinyasr_packs::resolve(&args.language).context("unsupported language")?;
        let vad = verified(&args.vad_path, VAD_SHA256).context(VAD_INVALID)?;
        let archive = verified(&args.model_path, pack.info().sha256).context(MODEL_INVALID)?;
        let mut asr = Vec::with_capacity(archive.len());
        GzDecoder::new(archive.as_slice())
            .read_to_end(&mut asr)
            .map_err(|_| anyhow!(MODEL_INVALID))?;
        drop(archive);
        let mut models = Models::load(Files {
            asr: &asr,
            vad: &vad,
        })
        .map_err(|_| anyhow!(MODEL_INVALID))?;
        if !models.langs().contains(&language) {
            bail!(MODEL_INVALID);
        }
        models.set_threads(THREADS);
        let ready = json!({
            "event": "ready",
            "protocol": PROTOCOL,
            "language": language,
            "load_ms": milliseconds(started),
        });
        Ok((Self { models, language }, ready))
    }
}

impl Engine for Tiny {
    const MAX_SAMPLES: u64 = 16_000 * 120;

    fn recognize(&mut self, samples: &[f32], _: Vec<HotwordSpec>) -> Result<Transcript> {
        if samples.iter().any(|sample| !sample.is_finite()) {
            bail!("audio contains non-finite samples");
        }
        let started = Instant::now();
        let mut transcription =
            Transcription::new(&self.models, samples, &[self.language], BEAM_SIZE);
        let mut text = String::new();
        for word in transcription.by_ref().flatten() {
            if !word.join && !text.is_empty() {
                text.push(' ');
            }
            text.push_str(&word.text);
        }
        Ok(Transcript {
            text,
            recognize_ms: milliseconds(started),
            speech_detected: Some(transcription.position() > 0.0),
        })
    }
}
