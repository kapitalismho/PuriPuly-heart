#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod hotwords;
mod kanaria;
mod protocol;
mod tiny;
#[path = "../../core/crates/base/src/tinyasr.rs"]
pub mod tinyasr_packs;

use std::io::{self, BufRead, Read, Write};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};

use kanaria::Kanaria;
use protocol::{Command, HotwordSpec, Recognize};
use tiny::Tiny;

const PROTOCOL: u32 = 1;
const MAX_HEADER_BYTES: u64 = 1 << 20;

struct Transcript {
    text: String,
    recognize_ms: f64,
    speech_detected: Option<bool>,
}

trait Engine {
    const MAX_SAMPLES: u64;

    fn recognize(&mut self, samples: &[f32], hotwords: Vec<HotwordSpec>) -> Result<Transcript>;
}

fn milliseconds(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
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
    let length = stdin.take(MAX_HEADER_BYTES).read_line(header)?;
    if length as u64 == MAX_HEADER_BYTES && !header.ends_with('\n') {
        bail!("header exceeds {MAX_HEADER_BYTES} bytes");
    }
    Ok(length != 0)
}

fn response(id: u64, outcome: Result<Transcript>) -> Value {
    match outcome {
        Ok(transcript) => {
            let mut response = json!({
                "id": id,
                "status": "ok",
                "text": transcript.text,
                "recognize_ms": transcript.recognize_ms,
            });
            if let Some(speech_detected) = transcript.speech_detected {
                response["speech_detected"] = speech_detected.into();
            }
            response
        }
        Err(error) => json!({"id": id, "status": "error", "error": format!("{error:#}")}),
    }
}

fn serve<E: Engine>(
    mut engine: E,
    ready: &Value,
    stdin: &mut impl BufRead,
    stdout: &mut impl Write,
) -> Result<()> {
    emit(stdout, ready)?;
    let mut header = String::new();
    while read_header(stdin, &mut header)? {
        let Recognize {
            id,
            samples,
            hotwords,
        } = protocol::parse_request(&header)?;
        let outcome = if samples > E::MAX_SAMPLES {
            discard_samples(stdin, samples)?;
            Err(anyhow!(
                "recognize request exceeds {} samples",
                E::MAX_SAMPLES
            ))
        } else {
            let audio = read_samples(stdin, samples)?;
            engine.recognize(&audio, hotwords)
        };
        emit(stdout, &response(id, outcome))?;
    }
    Ok(())
}

fn run(command: Command, stdout: &mut impl Write) -> Result<()> {
    match command {
        Command::Version => writeln!(stdout, "{}", env!("CARGO_PKG_VERSION"))?,
        Command::CheckOrt(path) => {
            let version = kanaria::ort_api_version(&path.canonicalize()?)?;
            writeln!(stdout, "{version}")?;
        }
        Command::Kanaria(args) => {
            let mut stdin = io::stdin().lock();
            let hotwords = if args.await_hotwords {
                let mut header = String::new();
                if !read_header(&mut stdin, &mut header)? {
                    bail!("stdin closed before the hotwords header");
                }
                Some(protocol::parse_hotwords(&header)?)
            } else {
                None
            };
            let (engine, ready) = Kanaria::start(args, hotwords)?;
            serve(engine, &ready, &mut stdin, stdout)?;
        }
        Command::Tiny(args) => {
            let (engine, ready) = Tiny::start(&args)?;
            serve(engine, &ready, &mut io::stdin().lock(), stdout)?;
        }
    }
    Ok(())
}

fn main() {
    let mut stdout = io::stdout().lock();
    let outcome = protocol::parse_args(std::env::args().skip(1))
        .and_then(|command| run(command, &mut stdout));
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

    struct Silence;

    impl Engine for Silence {
        const MAX_SAMPLES: u64 = 2;

        fn recognize(&mut self, samples: &[f32], _: Vec<HotwordSpec>) -> Result<Transcript> {
            if samples.is_empty() {
                bail!("no audio");
            }
            Ok(Transcript {
                text: String::new(),
                recognize_ms: 0.0,
                speech_detected: Some(false),
            })
        }
    }

    #[test]
    fn rejected_and_failed_requests_leave_the_worker_serving() {
        let mut input = Vec::new();
        for (id, samples) in [(1, 3), (2, 0), (3, 2)] {
            input.extend_from_slice(
                format!("{{\"type\":\"recognize\",\"id\":{id},\"samples\":{samples}}}\n")
                    .as_bytes(),
            );
            input.extend(std::iter::repeat_n(b'\n', samples * 4));
        }
        let mut output = Vec::new();
        serve(
            Silence,
            &json!({"event": "ready"}),
            &mut input.as_slice(),
            &mut output,
        )
        .unwrap();
        let lines: Vec<Value> = output
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice(line).unwrap())
            .collect();
        assert_eq!(
            lines,
            [
                json!({"event": "ready"}),
                json!({"id": 1, "status": "error", "error": "recognize request exceeds 2 samples"}),
                json!({"id": 2, "status": "error", "error": "no audio"}),
                json!({"id": 3, "status": "ok", "text": "", "recognize_ms": 0.0, "speech_detected": false}),
            ]
        );
    }

    #[test]
    fn rejects_a_header_that_never_ends() {
        let endless = vec![b' '; MAX_HEADER_BYTES as usize + 1];
        assert!(read_header(&mut endless.as_slice(), &mut String::new()).is_err());
    }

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
}
