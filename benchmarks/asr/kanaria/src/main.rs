use std::ffi::CStr;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use parapper_models::backend::reazon_ort::{ReazonDecodingStrategy, ReazonSpeechOrtAsrEngine};
use parapper_models::{AsrEngine, AsrModel, AsrPrecision};
use serde::Deserialize;
use serde_json::{Value, json};

const PROTOCOL: u32 = 1;
const PARAPPER_COMMIT: &str = "88f91f47b455d60bb4bba8e6362e25aaa4324c65";
const MAX_SAMPLES: usize = 16_000 * 600;

struct Args {
    model_dir: PathBuf,
    ort_dylib: PathBuf,
    threads: i32,
    decoding: ReazonDecodingStrategy,
}

#[derive(Deserialize)]
struct Request {
    id: u64,
    samples: usize,
}

fn parse_args() -> Result<Args> {
    let mut model_dir = None;
    let mut ort_dylib = None;
    let mut threads = None;
    let mut decoding = None;
    let mut beam_size = None;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| anyhow!("{flag} requires a value"))?;
        match flag.as_str() {
            "--model-dir" => model_dir = Some(PathBuf::from(value)),
            "--ort-dylib" => ort_dylib = Some(PathBuf::from(value)),
            "--threads" => threads = Some(value.parse::<i32>()?),
            "--decoding" => decoding = Some(value),
            "--beam-size" => beam_size = Some(value.parse::<usize>()?),
            _ => bail!("unknown argument {flag}"),
        }
    }
    let decoding = match (decoding.as_deref(), beam_size) {
        (Some("greedy"), None) => ReazonDecodingStrategy::Greedy,
        (Some("modified-beam"), Some(beam_size)) if beam_size > 0 => {
            ReazonDecodingStrategy::ModifiedBeam { beam_size }
        }
        _ => bail!("--decoding greedy, or --decoding modified-beam --beam-size N, is required"),
    };
    Ok(Args {
        model_dir: model_dir.ok_or_else(|| anyhow!("--model-dir is required"))?,
        ort_dylib: ort_dylib.ok_or_else(|| anyhow!("--ort-dylib is required"))?,
        threads: threads.ok_or_else(|| anyhow!("--threads is required"))?,
        decoding,
    })
}

fn decoding_json(decoding: ReazonDecodingStrategy) -> Value {
    match decoding {
        ReazonDecodingStrategy::Greedy => json!({"strategy": "Greedy"}),
        ReazonDecodingStrategy::ModifiedBeam { beam_size } => {
            json!({"strategy": "ModifiedBeam", "beam_size": beam_size})
        }
        _ => json!({"strategy": "unsupported"}),
    }
}

/// Reads `OrtApiBase::GetVersionString` from the library ort already loaded.
fn ort_api_version(path: &Path) -> Result<String> {
    // SAFETY: the same ONNX Runtime library is already loaded by ort; this only
    // takes another reference and calls its exported version getter.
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

fn emit(stdout: &mut impl Write, value: &Value) -> Result<()> {
    serde_json::to_writer(&mut *stdout, value)?;
    stdout.write_all(b"\n")?;
    stdout.flush()?;
    Ok(())
}

fn read_samples(stdin: &mut impl Read, count: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0_u8; count * 4];
    stdin
        .read_exact(&mut bytes)
        .context("audio payload ended early")?;
    Ok(bytes
        .chunks_exact(4)
        .map(|value| f32::from_le_bytes([value[0], value[1], value[2], value[3]]))
        .collect())
}

fn serve(args: &Args, stdout: &mut impl Write) -> Result<()> {
    if !args.ort_dylib.is_file() {
        bail!(
            "ONNX Runtime library not found: {}",
            args.ort_dylib.display()
        );
    }
    // SAFETY: set before any thread or ONNX Runtime API exists in this process.
    unsafe { std::env::set_var("ORT_DYLIB_PATH", &args.ort_dylib) };
    let started = Instant::now();
    let mut engine = ReazonSpeechOrtAsrEngine::new_with_decoding(
        &args.model_dir,
        AsrModel::KanariaJaLocal,
        AsrPrecision::Int8Float32,
        args.threads,
        args.decoding,
    )?;
    let load_ms = started.elapsed().as_secs_f64() * 1000.0;
    emit(
        stdout,
        &json!({
            "event": "ready",
            "protocol": PROTOCOL,
            "pid": std::process::id(),
            "load_ms": load_ms,
            "backend": "Parapper-ASR Rust/ONNX Runtime 1.24.4 CPU worker",
            "engine": "parapper-models ReazonSpeechOrtAsrEngine::new_with_decoding",
            "parapper_commit": PARAPPER_COMMIT,
            "model": "AsrModel::KanariaJaLocal",
            "precision": "AsrPrecision::Int8Float32",
            "decoding": decoding_json(args.decoding),
            "requested_threads": args.threads,
            "ort_dylib_file": args.ort_dylib.file_name().map(|name| name.to_string_lossy().into_owned()),
            "ort_api_version": ort_api_version(&args.ort_dylib)?,
            "ort_build_info": ort::info(),
        }),
    )?;
    let mut stdin = BufReader::new(io::stdin().lock());
    let mut header = String::new();
    loop {
        header.clear();
        if stdin.read_line(&mut header)? == 0 {
            return Ok(());
        }
        let request: Request =
            serde_json::from_str(header.trim_end()).context("invalid request header")?;
        if request.samples > MAX_SAMPLES {
            bail!("request {} exceeds {MAX_SAMPLES} samples", request.id);
        }
        let samples = read_samples(&mut stdin, request.samples)?;
        let started = Instant::now();
        let result = engine.recognize(&samples);
        let recognize_ms = started.elapsed().as_secs_f64() * 1000.0;
        let response = match result {
            Ok(transcript) => json!({
                "id": request.id,
                "status": "ok",
                "text": transcript.text,
                "token_count": transcript.tokens.len(),
                "recognize_ms": recognize_ms,
            }),
            Err(error) => json!({
                "id": request.id,
                "status": "error",
                "error": format!("{error:#}"),
                "recognize_ms": recognize_ms,
            }),
        };
        emit(stdout, &response)?;
    }
}

fn main() {
    let mut stdout = io::stdout().lock();
    let outcome = parse_args().and_then(|args| serve(&args, &mut stdout));
    if let Err(error) = outcome {
        let _ = emit(
            &mut stdout,
            &json!({"event": "fatal", "error": format!("{error:#}")}),
        );
        std::process::exit(1);
    }
}
