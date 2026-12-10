use std::path::PathBuf;

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use serde_json::Value;

pub const MAX_SAMPLES: u64 = 16_000 * 600;

#[derive(Debug, PartialEq)]
pub struct Args {
    pub model_dir: PathBuf,
    pub ort_dylib: PathBuf,
    pub threads: i32,
    pub beam_size: usize,
}

#[derive(Debug, PartialEq)]
pub enum Command {
    Version,
    Serve(Args),
}

pub fn parse_args(arguments: impl IntoIterator<Item = String>) -> Result<Command> {
    let mut arguments = arguments.into_iter().peekable();
    if arguments.peek().is_some_and(|flag| flag == "--version") {
        arguments.next();
        if arguments.next().is_some() {
            bail!("--version takes no other arguments");
        }
        return Ok(Command::Version);
    }
    let mut model_dir = None;
    let mut ort_dylib = None;
    let mut threads = None;
    let mut beam_size = None;
    while let Some(flag) = arguments.next() {
        let value = arguments
            .next()
            .ok_or_else(|| anyhow!("{flag} requires a value"))?;
        let previous = match flag.as_str() {
            "--model-dir" => model_dir.replace(PathBuf::from(value)).map(drop),
            "--ort-dylib" => ort_dylib.replace(PathBuf::from(value)).map(drop),
            "--threads" => threads.replace(positive::<i32>(&flag, &value)?).map(drop),
            "--beam-size" => beam_size
                .replace(positive::<usize>(&flag, &value)?)
                .map(drop),
            _ => bail!("unknown argument {flag}"),
        };
        if previous.is_some() {
            bail!("{flag} was given more than once");
        }
    }
    Ok(Command::Serve(Args {
        model_dir: model_dir.ok_or_else(|| anyhow!("--model-dir is required"))?,
        ort_dylib: ort_dylib.ok_or_else(|| anyhow!("--ort-dylib is required"))?,
        threads: threads.ok_or_else(|| anyhow!("--threads is required"))?,
        beam_size: beam_size.ok_or_else(|| anyhow!("--beam-size is required"))?,
    }))
}

fn positive<T>(flag: &str, value: &str) -> Result<T>
where
    T: std::str::FromStr + PartialOrd + Default,
{
    value
        .parse::<T>()
        .ok()
        .filter(|parsed| *parsed > T::default())
        .ok_or_else(|| anyhow!("{flag} must be a positive integer"))
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct HotwordSpec {
    pub surface: String,
    #[serde(default)]
    pub readings: Vec<String>,
}

#[derive(Debug, PartialEq)]
pub enum Request {
    Hotwords { id: u64, entries: Vec<HotwordSpec> },
    Recognize { id: u64, samples: u64 },
    Invalid { id: u64, error: String },
}

#[derive(Deserialize)]
struct HotwordsBody {
    entries: Vec<HotwordSpec>,
}

pub fn parse_request(header: &str) -> Result<Request> {
    let value: Value = serde_json::from_str(header.trim_end()).context("invalid request header")?;
    let id = value
        .get("id")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow!("request header has no integer id"))?;
    match value.get("type").and_then(Value::as_str) {
        Some("recognize") => {
            let samples = value
                .get("samples")
                .and_then(Value::as_u64)
                .ok_or_else(|| anyhow!("recognize request {id} has no integer samples"))?;
            Ok(Request::Recognize { id, samples })
        }
        Some("hotwords") => Ok(match HotwordsBody::deserialize(&value) {
            Ok(body) => Request::Hotwords {
                id,
                entries: body.entries,
            },
            Err(error) => Request::Invalid {
                id,
                error: format!("invalid hotwords request: {error}"),
            },
        }),
        _ => bail!("request {id} has an unsupported type"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> Result<Command> {
        parse_args(values.iter().map(|value| (*value).to_owned()))
    }

    #[test]
    fn parses_the_contract_command_line() {
        assert_eq!(
            args(&[
                "--model-dir",
                "C:/models/kanaria",
                "--ort-dylib",
                "C:/worker/onnxruntime.dll",
                "--threads",
                "2",
                "--beam-size",
                "4",
            ])
            .unwrap(),
            Command::Serve(Args {
                model_dir: PathBuf::from("C:/models/kanaria"),
                ort_dylib: PathBuf::from("C:/worker/onnxruntime.dll"),
                threads: 2,
                beam_size: 4,
            })
        );
        assert_eq!(args(&["--version"]).unwrap(), Command::Version);
    }

    #[test]
    fn rejects_incomplete_or_invalid_command_lines() {
        let full = [
            "--model-dir",
            "m",
            "--ort-dylib",
            "o",
            "--threads",
            "2",
            "--beam-size",
            "4",
        ];
        for missing in (0..full.len()).step_by(2) {
            let mut partial = full.to_vec();
            partial.drain(missing..missing + 2);
            assert!(args(&partial).is_err(), "{partial:?}");
        }
        for (flag, value) in [("--threads", "0"), ("--beam-size", "0"), ("--threads", "x")] {
            let mut invalid = full.to_vec();
            let index = invalid.iter().position(|item| *item == flag).unwrap();
            invalid[index + 1] = value;
            assert!(args(&invalid).is_err(), "{flag} {value}");
        }
        assert!(args(&[&full[..], &["--threads", "3"]].concat()).is_err());
        assert!(args(&[&full[..], &["--decoding", "greedy"]].concat()).is_err());
        assert!(args(&["--version", "--threads", "2"]).is_err());
    }

    #[test]
    fn parses_recognize_and_hotword_requests() {
        assert_eq!(
            parse_request("{\"type\":\"recognize\",\"id\":7,\"samples\":16000}\n").unwrap(),
            Request::Recognize {
                id: 7,
                samples: 16_000
            }
        );
        assert_eq!(
            parse_request(
                "{\"type\":\"hotwords\",\"id\":8,\"entries\":[{\"surface\":\"アイリ\",\"readings\":[\"あいり\"]},{\"surface\":\"VRChat\"}]}\r\n"
            )
            .unwrap(),
            Request::Hotwords {
                id: 8,
                entries: vec![
                    HotwordSpec {
                        surface: "アイリ".to_owned(),
                        readings: vec!["あいり".to_owned()],
                    },
                    HotwordSpec {
                        surface: "VRChat".to_owned(),
                        readings: Vec::new(),
                    },
                ],
            }
        );
    }

    #[test]
    fn malformed_hotwords_body_is_a_request_error_not_a_stream_failure() {
        let request =
            parse_request("{\"type\":\"hotwords\",\"id\":3,\"entries\":[{\"readings\":[]}]}")
                .unwrap();
        assert!(matches!(request, Request::Invalid { id: 3, .. }));
    }

    #[test]
    fn headers_that_desynchronize_the_stream_are_fatal() {
        for header in [
            "not json",
            "{\"type\":\"recognize\",\"samples\":1}",
            "{\"type\":\"recognize\",\"id\":1}",
            "{\"type\":\"recognize\",\"id\":1,\"samples\":-1}",
            "{\"type\":\"shutdown\",\"id\":1}",
            "{\"id\":1}",
        ] {
            assert!(parse_request(header).is_err(), "{header}");
        }
    }
}
