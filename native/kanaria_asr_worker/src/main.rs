#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod hotwords;
mod protocol;

use std::ffi::CStr;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use parapper_models::backend::reazon_ort::{ReazonDecodingStrategy, ReazonSpeechOrtAsrEngine};
use parapper_models::decoder::hotword::HotwordEntry;
use parapper_models::{AsrEngine, AsrModel, AsrPrecision};
use serde_json::{Value, json};

use hotwords::Vocabulary;
use protocol::{Args, Command, HotwordSpec, MAX_SAMPLES, Request};

const PROTOCOL: u32 = 1;
const PARAPPER_COMMIT: &str = "88f91f47b455d60bb4bba8e6362e25aaa4324c65";
const TOKENS_FILE: &str = "tokens.txt";

struct Worker {
    args: Args,
    vocabulary: Vocabulary,
    engine: ReazonSpeechOrtAsrEngine,
    hotwords: Vec<HotwordEntry>,
}

fn milliseconds(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

fn ort_api_version(path: &Path) -> Result<String> {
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

impl Worker {
    fn load_engine(args: &Args, hotwords: &[HotwordEntry]) -> Result<ReazonSpeechOrtAsrEngine> {
        ReazonSpeechOrtAsrEngine::new_with_decoding_and_hotwords(
            &args.model_dir,
            AsrModel::KanariaJaLocal,
            AsrPrecision::Int8Float32,
            args.threads,
            ReazonDecodingStrategy::ModifiedBeam {
                beam_size: args.beam_size,
            },
            hotwords,
        )
    }

    fn start(args: Args) -> Result<(Self, Value)> {
        let ort_path = args.ort_dylib.canonicalize().with_context(|| {
            format!(
                "ONNX Runtime library not found: {}",
                args.ort_dylib.display()
            )
        })?;
        let started = Instant::now();
        drop(ort::init_from(&ort_path)?);
        let vocabulary = Vocabulary::load(&args.model_dir.join(TOKENS_FILE))?;
        let engine = Self::load_engine(&args, &[])?;
        let load_ms = milliseconds(started);
        let ready = json!({
            "event": "ready",
            "protocol": PROTOCOL,
            "pid": std::process::id(),
            "load_ms": load_ms,
            "parapper_commit": PARAPPER_COMMIT,
            "ort_api_version": ort_api_version(&ort_path)?,
            "decoding": {"strategy": "ModifiedBeam", "beam_size": args.beam_size},
            "threads": args.threads,
        });
        Ok((
            Self {
                args,
                vocabulary,
                engine,
                hotwords: Vec::new(),
            },
            ready,
        ))
    }

    fn set_hotwords(&mut self, id: u64, entries: Vec<HotwordSpec>) -> Value {
        let validation = self.vocabulary.validate(entries);
        let started = Instant::now();
        if validation.accepted != self.hotwords {
            match Self::load_engine(&self.args, &validation.accepted) {
                Ok(engine) => {
                    self.engine = engine;
                    self.hotwords = validation.accepted;
                }
                Err(error) => {
                    return json!({"id": id, "status": "error", "error": format!("{error:#}")});
                }
            }
        }
        json!({
            "id": id,
            "status": "ok",
            "accepted": self.hotwords.len(),
            "rejected": validation.rejected,
            "load_ms": milliseconds(started),
        })
    }

    fn recognize(&mut self, id: u64, samples: &[f32]) -> Value {
        let started = Instant::now();
        match self.engine.recognize(samples) {
            Ok(transcript) => json!({
                "id": id,
                "status": "ok",
                "text": transcript.text,
                "recognize_ms": milliseconds(started),
            }),
            Err(error) => json!({"id": id, "status": "error", "error": format!("{error:#}")}),
        }
    }
}

fn emit(stdout: &mut impl Write, value: &Value) -> Result<()> {
    serde_json::to_writer(&mut *stdout, value)?;
    stdout.write_all(b"\n")?;
    stdout.flush()?;
    Ok(())
}

fn payload_bytes(samples: u64) -> Result<u64> {
    samples
        .checked_mul(4)
        .context("audio payload size overflows")
}

fn read_samples(stdin: &mut impl Read, samples: u64) -> Result<Vec<f32>> {
    let count = usize::try_from(samples)?;
    let mut audio = Vec::with_capacity(count);
    let mut buffer = [0_u8; 8192];
    while audio.len() < count {
        let remaining = count - audio.len();
        let bytes = remaining.min(buffer.len() / 4) * 4;
        let chunk = &mut buffer[..bytes];
        stdin
            .read_exact(chunk)
            .context("audio payload ended early")?;
        audio.extend(
            chunk
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes),
        );
    }
    Ok(audio)
}

fn discard_samples(stdin: &mut impl Read, samples: u64) -> Result<()> {
    let expected = payload_bytes(samples)?;
    if io::copy(&mut stdin.take(expected), &mut io::sink())? != expected {
        bail!("audio payload ended early");
    }
    Ok(())
}

fn serve(args: Args, stdout: &mut impl Write) -> Result<()> {
    let (mut worker, ready) = Worker::start(args)?;
    emit(stdout, &ready)?;
    let mut stdin = BufReader::new(io::stdin().lock());
    let mut header = String::new();
    loop {
        header.clear();
        if stdin.read_line(&mut header)? == 0 {
            return Ok(());
        }
        let response = match protocol::parse_request(&header)? {
            Request::Hotwords { id, entries } => worker.set_hotwords(id, entries),
            Request::Recognize { id, samples } if samples > MAX_SAMPLES => {
                discard_samples(&mut stdin, samples)?;
                json!({
                    "id": id,
                    "status": "error",
                    "error": format!("recognize request exceeds {MAX_SAMPLES} samples"),
                })
            }
            Request::Recognize { id, samples } => {
                let audio = read_samples(&mut stdin, samples)?;
                worker.recognize(id, &audio)
            }
            Request::Invalid { id, error } => json!({"id": id, "status": "error", "error": error}),
        };
        emit(stdout, &response)?;
    }
}

fn main() {
    let mut stdout = io::stdout().lock();
    let outcome =
        protocol::parse_args(std::env::args().skip(1)).and_then(|command| match command {
            Command::Version => {
                writeln!(stdout, "{}", env!("CARGO_PKG_VERSION"))?;
                Ok(())
            }
            Command::Serve(args) => serve(args, &mut stdout),
        });
    if let Err(error) = outcome {
        let _ = emit(
            &mut stdout,
            &json!({"event": "fatal", "error": format!("{error:#}")}),
        );
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_little_endian_f32_payloads() {
        let bytes: Vec<u8> = [0.5_f32, -1.0, 0.25]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(
            read_samples(&mut bytes.as_slice(), 3).unwrap(),
            [0.5, -1.0, 0.25]
        );
        assert!(read_samples(&mut &bytes[..11], 3).is_err());
    }

    #[test]
    fn discards_oversized_payloads_to_keep_the_stream_aligned() {
        let bytes = [1_u8; 13];
        let mut stream = &bytes[..];
        discard_samples(&mut stream, 3).unwrap();
        assert_eq!(stream, [1]);
        assert!(discard_samples(&mut &bytes[..], 4).is_err());
        assert!(payload_bytes(u64::MAX).is_err());
    }

    #[test]
    #[ignore = "requires KANARIA_MODEL_DIR, KANARIA_ORT_DYLIB and KANARIA_TEST_WAV"]
    fn recognizes_with_and_without_hotwords() {
        let env = |name: &str| std::path::PathBuf::from(std::env::var_os(name).expect(name));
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
        let (mut worker, ready) = Worker::start(Args {
            model_dir: env("KANARIA_MODEL_DIR"),
            ort_dylib: env("KANARIA_ORT_DYLIB"),
            threads: 2,
            beam_size: 4,
        })
        .unwrap();
        assert_eq!(ready["ort_api_version"], "1.24.4");
        let plain = worker.recognize(1, &samples);
        assert!(plain["text"].as_str().unwrap().contains("愛理"), "{plain}");
        let response = worker.set_hotwords(
            2,
            vec![
                HotwordSpec {
                    surface: "アイリ".to_owned(),
                    readings: vec!["あいり".to_owned()],
                },
                HotwordSpec {
                    surface: "Ⅻ☃".to_owned(),
                    readings: Vec::new(),
                },
            ],
        );
        assert_eq!(response["status"], "ok", "{response}");
        assert_eq!(response["accepted"], 1);
        assert_eq!(response["rejected"][0]["surface"], "Ⅻ☃");
        let biased = worker.recognize(3, &samples);
        assert!(
            biased["text"].as_str().unwrap().contains("アイリ"),
            "{biased}"
        );
    }
}
