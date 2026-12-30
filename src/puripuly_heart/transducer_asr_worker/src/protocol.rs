use std::path::PathBuf;

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, PartialEq)]
pub struct KanariaArgs {
    pub model_dir: PathBuf,
    pub ort_dylib: PathBuf,
    pub threads: i32,
    pub beam_size: usize,
    pub await_hotwords: bool,
}

#[derive(Debug, PartialEq)]
pub struct TinyArgs {
    pub language: String,
    pub model_path: PathBuf,
    pub vad_path: PathBuf,
}

#[derive(Debug, PartialEq)]
pub enum Command {
    Version,
    CheckOrt(PathBuf),
    Kanaria(KanariaArgs),
    Tiny(TinyArgs),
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
    if arguments.peek().is_some_and(|flag| flag == "--check-ort") {
        arguments.next();
        let path = arguments
            .next()
            .context("--check-ort requires a DLL path")?;
        if arguments.next().is_some() {
            bail!("--check-ort takes exactly one DLL path");
        }
        return Ok(Command::CheckOrt(PathBuf::from(path)));
    }
    if arguments.peek().is_some_and(|flag| flag == "--tinyasr") {
        arguments.next();
        let values: Vec<String> = arguments.collect();
        let Ok([language, model_path, vad_path]) = <[String; 3]>::try_from(values) else {
            bail!("--tinyasr takes a language, a model path and a VAD path");
        };
        return Ok(Command::Tiny(TinyArgs {
            language,
            model_path: model_path.into(),
            vad_path: vad_path.into(),
        }));
    }
    let mut model_dir = None;
    let mut ort_dylib = None;
    let mut threads = None;
    let mut beam_size = None;
    let mut await_hotwords = false;
    while let Some(flag) = arguments.next() {
        if flag == "--await-hotwords" {
            if await_hotwords {
                bail!("{flag} was given more than once");
            }
            await_hotwords = true;
            continue;
        }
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
    Ok(Command::Kanaria(KanariaArgs {
        model_dir: model_dir.ok_or_else(|| anyhow!("--model-dir is required"))?,
        ort_dylib: ort_dylib.ok_or_else(|| anyhow!("--ort-dylib is required"))?,
        threads: threads.ok_or_else(|| anyhow!("--threads is required"))?,
        beam_size: beam_size.ok_or_else(|| anyhow!("--beam-size is required"))?,
        await_hotwords,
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

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum StartupHeader {
    Hotwords { entries: Vec<HotwordSpec> },
}

pub fn parse_hotwords(header: &str) -> Result<Vec<HotwordSpec>> {
    let StartupHeader::Hotwords { entries } =
        serde_json::from_str(header.trim_end()).context("invalid hotwords header")?;
    Ok(entries)
}

#[derive(Debug, PartialEq)]
pub struct Recognize {
    pub id: u64,
    pub samples: u64,
    pub hotwords: Vec<HotwordSpec>,
}

pub fn parse_request(header: &str) -> Result<Recognize> {
    let value: Value = serde_json::from_str(header.trim_end()).context("invalid request header")?;
    let id = value
        .get("id")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow!("request header has no integer id"))?;
    if value.get("type").and_then(Value::as_str) != Some("recognize") {
        bail!("request {id} has an unsupported type");
    }
    let samples = value
        .get("samples")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow!("recognize request {id} has no integer samples"))?;
    let hotwords = match value.get("hotwords") {
        Some(entries) => Vec::deserialize(entries)
            .with_context(|| format!("recognize request {id} has invalid hotwords"))?,
        None => Vec::new(),
    };
    Ok(Recognize {
        id,
        samples,
        hotwords,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: [&str; 8] = [
        "--model-dir",
        "m",
        "--ort-dylib",
        "o",
        "--threads",
        "2",
        "--beam-size",
        "4",
    ];

    fn args(values: &[&str]) -> Result<Command> {
        parse_args(values.iter().map(|value| (*value).to_owned()))
    }

    #[test]
    fn parses_the_contract_command_line() {
        let expected = |await_hotwords| {
            Command::Kanaria(KanariaArgs {
                model_dir: PathBuf::from("m"),
                ort_dylib: PathBuf::from("o"),
                threads: 2,
                beam_size: 4,
                await_hotwords,
            })
        };
        assert_eq!(args(&FULL).unwrap(), expected(false));
        assert_eq!(
            args(&[&["--await-hotwords"], &FULL[..]].concat()).unwrap(),
            expected(true)
        );
        assert_eq!(args(&["--version"]).unwrap(), Command::Version);
        assert_eq!(
            args(&["--check-ort", "onnxruntime.dll"]).unwrap(),
            Command::CheckOrt(PathBuf::from("onnxruntime.dll"))
        );
        assert_eq!(
            args(&["--tinyasr", "ko", "model.tzf.gz", "vad.onnx"]).unwrap(),
            Command::Tiny(TinyArgs {
                language: "ko".to_owned(),
                model_path: PathBuf::from("model.tzf.gz"),
                vad_path: PathBuf::from("vad.onnx"),
            })
        );
    }

    #[test]
    fn rejects_incomplete_or_invalid_command_lines() {
        for missing in (0..FULL.len()).step_by(2) {
            let mut partial = FULL.to_vec();
            partial.drain(missing..missing + 2);
            assert!(args(&partial).is_err(), "{partial:?}");
        }
        for (flag, value) in [("--threads", "0"), ("--beam-size", "0"), ("--threads", "x")] {
            let mut invalid = FULL.to_vec();
            let index = invalid.iter().position(|item| *item == flag).unwrap();
            invalid[index + 1] = value;
            assert!(args(&invalid).is_err(), "{flag} {value}");
        }
        assert!(args(&[&FULL[..], &["--threads", "3"]].concat()).is_err());
        assert!(args(&[&FULL[..], &["--decoding", "greedy"]].concat()).is_err());
        assert!(args(&[&FULL[..], &["--await-hotwords", "--await-hotwords"]].concat()).is_err());
        assert!(args(&["--version", "--threads", "2"]).is_err());
        assert!(args(&["--check-ort"]).is_err());
        assert!(args(&["--check-ort", "onnxruntime.dll", "--version"]).is_err());
        assert!(args(&["--tinyasr", "ko", "model.tzf.gz"]).is_err());
        assert!(args(&["--tinyasr", "ko", "model.tzf.gz", "vad.onnx", "2"]).is_err());
    }

    #[test]
    fn parses_the_startup_hotwords_header() {
        assert_eq!(
            parse_hotwords(
                "{\"type\":\"hotwords\",\"entries\":[{\"surface\":\"アイリ\",\"readings\":[\"あいり\"]},{\"surface\":\"VRChat\"}]}\r\n"
            )
            .unwrap(),
            vec![
                HotwordSpec {
                    surface: "アイリ".to_owned(),
                    readings: vec!["あいり".to_owned()],
                },
                HotwordSpec {
                    surface: "VRChat".to_owned(),
                    readings: Vec::new(),
                },
            ]
        );
        for header in [
            "",
            "not json",
            "{\"type\":\"recognize\",\"entries\":[]}",
            "{\"type\":\"hotwords\"}",
            "{\"type\":\"hotwords\",\"entries\":[{\"readings\":[]}]}",
        ] {
            assert!(parse_hotwords(header).is_err(), "{header}");
        }
    }

    #[test]
    fn parses_recognize_requests_and_rejects_anything_else() {
        assert_eq!(
            parse_request("{\"type\":\"recognize\",\"id\":7,\"samples\":16000}\n").unwrap(),
            Recognize {
                id: 7,
                samples: 16_000,
                hotwords: Vec::new(),
            }
        );
        assert_eq!(
            parse_request(
                "{\"type\":\"recognize\",\"id\":8,\"samples\":1,\"hotwords\":[{\"surface\":\"アイリ\",\"readings\":[\"あいり\"]}]}"
            )
            .unwrap()
            .hotwords,
            vec![HotwordSpec {
                surface: "アイリ".to_owned(),
                readings: vec!["あいり".to_owned()],
            }]
        );
        for header in [
            "not json",
            "{\"type\":\"recognize\",\"samples\":1}",
            "{\"type\":\"recognize\",\"id\":1}",
            "{\"type\":\"recognize\",\"id\":1,\"samples\":-1}",
            "{\"type\":\"recognize\",\"id\":1,\"samples\":1,\"hotwords\":[{}]}",
            "{\"type\":\"hotwords\",\"id\":1,\"entries\":[]}",
            "{\"id\":1}",
        ] {
            assert!(parse_request(header).is_err(), "{header}");
        }
    }
}
