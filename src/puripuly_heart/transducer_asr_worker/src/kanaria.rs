use std::ffi::CStr;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use parapper_models::backend::reazon_ort::{
    DEFAULT_HOTWORD_PHRASE_MULTIPLIER, ReazonDecodingStrategy, ReazonSpeechOrtAsrEngine,
};
use parapper_models::decoder::hotword::HotwordEntry;
use parapper_models::{AsrEngine, AsrModel, AsrPrecision, AsrTranscript};
use serde_json::{Value, json};

use crate::hotwords::Vocabulary;
use crate::protocol::{HotwordSpec, KanariaArgs};
use crate::{Engine, PROTOCOL, Transcript, milliseconds};

const PARAPPER_COMMIT: &str = "88f91f47b455d60bb4bba8e6362e25aaa4324c65";
const TOKENS_FILE: &str = "tokens.txt";

pub fn ort_api_version(path: &Path) -> Result<String> {
    unsafe {
        let library = libloading::Library::new(path)?;
        let getter: libloading::Symbol<unsafe extern "C" fn() -> *const ort::sys::OrtApiBase> =
            library.get(b"OrtGetApiBase")?;
        let base = getter();
        if base.is_null() {
            bail!("OrtGetApiBase returned null");
        }
        Ok(CStr::from_ptr(((*base).GetVersionString)())
            .to_string_lossy()
            .into_owned())
    }
}

pub struct Kanaria {
    engine: ReazonSpeechOrtAsrEngine,
    args: KanariaArgs,
}

impl Kanaria {
    pub fn start(args: KanariaArgs, hotwords: Option<Vec<HotwordSpec>>) -> Result<(Self, Value)> {
        let ort_path = args.ort_dylib.canonicalize().with_context(|| {
            format!(
                "ONNX Runtime library not found: {}",
                args.ort_dylib.display()
            )
        })?;
        let started = Instant::now();
        drop(ort::init_from(&ort_path)?);
        let validation = hotwords
            .map(|specs| {
                Vocabulary::load(&args.model_dir.join(TOKENS_FILE))
                    .map(|vocabulary| vocabulary.validate(specs))
            })
            .transpose()?;
        let engine = ReazonSpeechOrtAsrEngine::new_with_decoding_and_hotwords(
            &args.model_dir,
            AsrModel::KanariaJaLocal,
            AsrPrecision::Int8Float32,
            args.threads,
            ReazonDecodingStrategy::ModifiedBeam {
                beam_size: args.beam_size,
            },
            validation
                .as_ref()
                .map_or(&[], |validation| validation.accepted.as_slice()),
        )?;
        let mut ready = json!({
            "event": "ready",
            "protocol": PROTOCOL,
            "pid": std::process::id(),
            "load_ms": milliseconds(started),
            "parapper_commit": PARAPPER_COMMIT,
            "ort_api_version": ort_api_version(&ort_path)?,
            "decoding": {"strategy": "ModifiedBeam", "beam_size": args.beam_size},
            "threads": args.threads,
        });
        if let Some(validation) = validation {
            ready["hotwords"] = json!({
                "accepted": validation.accepted.len(),
                "rejected": validation.rejected,
            });
        }
        Ok((Self { engine, args }, ready))
    }

    fn transcribe(&mut self, samples: &[f32], hotwords: &[HotwordEntry]) -> Result<AsrTranscript> {
        if hotwords.is_empty() {
            return self.engine.recognize(samples);
        }
        let encoded = self.engine.encode(samples)?;
        self.engine
            .decode_encoded_with_hotword_entries_phrase_multiplier(
                &encoded,
                self.args.beam_size,
                hotwords,
                DEFAULT_HOTWORD_PHRASE_MULTIPLIER,
            )
    }
}

impl Engine for Kanaria {
    const MAX_SAMPLES: u64 = 16_000 * 600;

    fn recognize(&mut self, samples: &[f32], hotwords: Vec<HotwordSpec>) -> Result<Transcript> {
        let accepted = if hotwords.is_empty() {
            Vec::new()
        } else {
            Vocabulary::load(&self.args.model_dir.join(TOKENS_FILE))?
                .validate(hotwords)
                .accepted
        };
        let started = Instant::now();
        let transcript = self.transcribe(samples, &accepted)?;
        Ok(Transcript {
            text: transcript.text,
            recognize_ms: milliseconds(started),
            speech_detected: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires KANARIA_MODEL_DIR, KANARIA_ORT_DYLIB, KANARIA_TEST_WAV, KANARIA_TEST_HOTWORD and KANARIA_TEST_READING"]
    fn startup_and_request_hotwords_bias_recognition() {
        let env = |name: &str| std::env::var(name).expect(name);
        let wav = std::fs::read(env("KANARIA_TEST_WAV")).unwrap();
        let data = wav
            .windows(4)
            .position(|window| window == b"data")
            .expect("WAV data chunk");
        let samples: Vec<f32> = wav[data + 8..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32768.0)
            .collect();
        let args = || KanariaArgs {
            model_dir: env("KANARIA_MODEL_DIR").into(),
            ort_dylib: env("KANARIA_ORT_DYLIB").into(),
            threads: 2,
            beam_size: 4,
            await_hotwords: false,
        };
        let surface = env("KANARIA_TEST_HOTWORD");
        let hint = || HotwordSpec {
            surface: surface.clone(),
            readings: vec![env("KANARIA_TEST_READING")],
        };
        let (mut plain, ready) = Kanaria::start(args(), None).unwrap();
        assert_eq!(ready["ort_api_version"], "1.24.4");
        assert!(ready.get("hotwords").is_none());
        let unbiased = plain.recognize(&samples, Vec::new()).unwrap().text;
        assert!(!unbiased.contains(&surface), "{unbiased}");
        let hinted = plain.recognize(&samples, vec![hint()]).unwrap().text;
        assert!(hinted.contains(&surface), "{hinted}");
        let after = plain.recognize(&samples, Vec::new()).unwrap().text;
        assert_eq!(after, unbiased);
        drop(plain);
        let unknown = HotwordSpec {
            surface: "Ⅻ☃".to_owned(),
            readings: Vec::new(),
        };
        let (mut biased, ready) = Kanaria::start(args(), Some(vec![hint(), unknown])).unwrap();
        assert_eq!(ready["hotwords"], json!({"accepted": 1, "rejected": 1}));
        let result = biased.recognize(&samples, Vec::new()).unwrap().text;
        assert!(result.contains(&surface), "{result}");
    }
}
