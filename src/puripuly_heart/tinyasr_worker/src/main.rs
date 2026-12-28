use flate2::read::GzDecoder;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{BufRead, Read, Write};
use std::path::Path;
use std::time::Instant;
use std::{env, fs};
use tinyasr::{Files, Models, Transcription};

const REV: &str = "7a22af6ecb5b28aab96afb92be6b528b079a4d7d";
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn verified(path: &Path, hash: &str) -> Result<Vec<u8>> {
    let bytes = fs::read(path)?;
    if format!("{:x}", Sha256::digest(&bytes)) != hash {
        return Err("SHA256 mismatch".into());
    }
    Ok(bytes)
}

fn load(lang: &str, cache: &Path, vad: &Path) -> Result<Models> {
    let (name, hash) = match lang {
        "zh-Hans" | "zh-Hant" => (
            "zh",
            "533cd1ccf30fc6f4e0308dfa81f80f0323bacc51a927c1850a24e7a8e176bb59",
        ),
        "en" => (
            "en-es-it-pt",
            "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20",
        ),
        "ja" => (
            "ja",
            "a45ae9ceefd835f445129186d305162ee40a2c7603b2c8bd762e4a51cbb303d7",
        ),
        "ko" => (
            "ko",
            "90628502ceb88b0d06f7d47a0d01f2a2c5be7ff5df940050c8a58837396a24f0",
        ),
        _ => return Err("unsupported language".into()),
    };
    let vad = verified(
        vad,
        "ec27d5c98bcd1f7936d0ff3fd6003eb937f8c431b9ab4da5843b40b73e403d82",
    )?;
    fs::create_dir_all(cache)?;
    let file = format!("{name}.tzf.gz");
    let path = cache.join(&file);
    if !path.exists() {
        use std::os::windows::process::CommandExt;
        let part = path.with_extension(format!("{}.part", std::process::id()));
        let curl = std::path::PathBuf::from(env::var_os("SystemRoot").ok_or("SystemRoot")?)
            .join("System32/curl.exe");
        let url = format!(
            "https://huggingface.co/TelegramMessenger/TinyASR/resolve/{REV}/models/{file}?download=true"
        );
        let done = std::process::Command::new(curl)
            .creation_flags(0x08000000)
            .args(["-fsSL", "--proto", "=https", "--max-time", "180", "-o"])
            .arg(&part)
            .arg(url)
            .stdin(std::process::Stdio::null())
            .status()?;
        if !done.success() || verified(&part, hash).is_err() {
            let _ = fs::remove_file(part);
            return Err("download or verification failed".into());
        }
        if path.exists() {
            let _ = fs::remove_file(part);
        } else {
            fs::rename(part, &path)?;
        }
    }
    let bytes = verified(&path, hash)?;
    let mut asr = Vec::new();
    GzDecoder::new(&bytes[..]).read_to_end(&mut asr)?;
    let mut models = Models::load(Files {
        asr: &asr,
        vad: &vad,
    })?;
    if !models.langs().contains(&lang) {
        return Err("model language mismatch".into());
    }
    models.set_threads(2);
    Ok(models)
}

fn run() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let lang = args
        .next()
        .ok_or("language")?
        .into_string()
        .map_err(|_| "language")?;
    let start = Instant::now();
    let models = load(
        &lang,
        Path::new(&args.next().ok_or("cache")?),
        Path::new(&args.next().ok_or("vad")?),
    )?;
    println!(
        "{}",
        json!({"event":"ready","protocol":1,"language":lang,"load_ms":start.elapsed().as_millis()})
    );
    let mut input = std::io::stdin().lock();
    loop {
        std::io::stdout().flush()?;
        let mut line = String::new();
        if (&mut input).take(65536).read_line(&mut line)? == 0 {
            return Ok(());
        }
        let task: Value = serde_json::from_str(&line)?;
        let id = task["id"].as_u64().ok_or("id")?;
        let n = task["samples"]
            .as_u64()
            .filter(|n| *n <= 16000 * 120)
            .ok_or("samples")?;
        if task["type"] != "recognize" {
            return Err("unknown task".into());
        }
        let mut buf = vec![0; n as usize * 4];
        input.read_exact(&mut buf)?;
        let start = Instant::now();
        let audio: Vec<_> = buf
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        if audio.iter().any(|v| !v.is_finite()) {
            println!("{}", json!({"id":id,"status":"error","recognize_ms":0}));
            continue;
        }
        let mut text = String::new();
        for word in Transcription::new(&models, &audio, &[&lang], tinyasr::DEFAULT_BEAM).flatten() {
            if !word.join && !text.is_empty() {
                text.push(' ');
            }
            text.push_str(&word.text);
        }
        println!(
            "{}",
            json!({"id":id,"status":"ok","text":text,"recognize_ms":start.elapsed().as_secs_f64()*1000.0})
        );
    }
}

fn main() {
    if let Err(error) = run() {
        println!("{}", json!({"event":"fatal","error":error.to_string()}));
        std::process::exit(1);
    }
}
