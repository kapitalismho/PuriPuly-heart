#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod hotwords;
mod protocol;

use std::ffi::CStr;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use parapper_models::backend::reazon_ort::{
    DEFAULT_HOTWORD_PHRASE_MULTIPLIER, ReazonDecodingStrategy, ReazonSpeechOrtAsrEngine,
};
use parapper_models::decoder::hotword::HotwordEntry;
use parapper_models::{AsrEngine, AsrModel, AsrPrecision, AsrTranscript};
use serde_json::{Value, json};

use hotwords::Vocabulary;
use protocol::{Args, Command, HotwordSpec, MAX_SAMPLES, Recognize};

const PROTOCOL: u32 = 1;
const PARAPPER_COMMIT: &str = "88f91f47b455d60bb4bba8e6362e25aaa4324c65";
const TOKENS_FILE: &str = "tokens.txt";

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

fn start(
    args: &Args,
    hotwords: Option<Vec<HotwordSpec>>,
) -> Result<(ReazonSpeechOrtAsrEngine, Value)> {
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
    Ok((engine, ready))
}

fn transcribe(
    engine: &mut ReazonSpeechOrtAsrEngine,
    samples: &[f32],
    beam_size: usize,
    hotwords: &[HotwordEntry],
) -> Result<AsrTranscript> {
    if hotwords.is_empty() {
        return engine.recognize(samples);
    }
    let encoded = engine.encode(samples)?;
    engine.decode_encoded_with_hotword_entries_phrase_multiplier(
        &encoded,
        beam_size,
        hotwords,
        DEFAULT_HOTWORD_PHRASE_MULTIPLIER,
    )
}

fn recognize(
    engine: &mut ReazonSpeechOrtAsrEngine,
    id: u64,
    samples: &[f32],
    beam_size: usize,
    hotwords: &[HotwordEntry],
) -> Value {
    let started = Instant::now();
    match transcribe(engine, samples, beam_size, hotwords) {
        Ok(transcript) => json!({
            "id": id,
            "status": "ok",
            "text": transcript.text,
            "recognize_ms": milliseconds(started),
        }),
        Err(error) => json!({"id": id, "status": "error", "error": format!("{error:#}")}),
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

fn read_header(stdin: &mut impl BufRead, header: &mut String) -> Result<bool> {
    header.clear();
    Ok(stdin.read_line(header)? != 0)
}

fn serve(args: Args, stdout: &mut impl Write) -> Result<()> {
    let mut stdin = BufReader::new(io::stdin().lock());
    let mut header = String::new();
    let hotwords = if args.await_hotwords {
        if !read_header(&mut stdin, &mut header)? {
            bail!("stdin closed before the hotwords header");
        }
        Some(protocol::parse_hotwords(&header)?)
    } else {
        None
    };
    let (mut engine, ready) = start(&args, hotwords)?;
    emit(stdout, &ready)?;
    while read_header(&mut stdin, &mut header)? {
        let Recognize {
            id,
            samples,
            hotwords,
        } = protocol::parse_request(&header)?;
        let response = if samples > MAX_SAMPLES {
            discard_samples(&mut stdin, samples)?;
            json!({
                "id": id,
                "status": "error",
                "error": format!("recognize request exceeds {MAX_SAMPLES} samples"),
            })
        } else {
            let audio = read_samples(&mut stdin, samples)?;
            let accepted = if hotwords.is_empty() {
                Vec::new()
            } else {
                Vocabulary::load(&args.model_dir.join(TOKENS_FILE))?
                    .validate(hotwords)
                    .accepted
            };
            recognize(&mut engine, id, &audio, args.beam_size, &accepted)
        };
        emit(stdout, &response)?;
    }
    Ok(())
}

fn main() {
    let mut stdout = io::stdout().lock();
    let outcome =
        protocol::parse_args(std::env::args().skip(1)).and_then(|command| match command {
            Command::Version => {
                writeln!(stdout, "{}", env!("CARGO_PKG_VERSION"))?;
                Ok(())
            }
            Command::CheckOrt(path) => {
                let path = path.canonicalize()?;
                writeln!(stdout, "{}", ort_api_version(&path)?)?;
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
        let args = Args {
            model_dir: env("KANARIA_MODEL_DIR").into(),
            ort_dylib: env("KANARIA_ORT_DYLIB").into(),
            threads: 2,
            beam_size: 4,
            await_hotwords: false,
        };
        let surface = env("KANARIA_TEST_HOTWORD");
        let (mut plain, ready) = start(&args, None).unwrap();
        assert_eq!(ready["ort_api_version"], "1.24.4");
        assert!(ready.get("hotwords").is_none());
        let unbiased = recognize(&mut plain, 1, &samples, args.beam_size, &[]);
        assert!(
            !unbiased["text"].as_str().unwrap().contains(&surface),
            "{unbiased}"
        );
        let request = Vocabulary::load(&args.model_dir.join(TOKENS_FILE))
            .unwrap()
            .validate(vec![HotwordSpec {
                surface: surface.clone(),
                readings: vec![env("KANARIA_TEST_READING")],
            }])
            .accepted;
        let hinted = recognize(&mut plain, 2, &samples, args.beam_size, &request);
        assert!(
            hinted["text"].as_str().unwrap().contains(&surface),
            "{hinted}"
        );
        let after = recognize(&mut plain, 3, &samples, args.beam_size, &[]);
        assert_eq!(after["text"], unbiased["text"]);
        drop(plain);
        let (mut biased, ready) = start(
            &args,
            Some(vec![
                HotwordSpec {
                    surface: surface.clone(),
                    readings: vec![env("KANARIA_TEST_READING")],
                },
                HotwordSpec {
                    surface: "Ⅻ☃".to_owned(),
                    readings: Vec::new(),
                },
            ]),
        )
        .unwrap();
        assert_eq!(ready["hotwords"], json!({"accepted": 1, "rejected": 1}));
        let result = recognize(&mut biased, 4, &samples, args.beam_size, &[]);
        assert!(
            result["text"].as_str().unwrap().contains(&surface),
            "{result}"
        );
    }
}
