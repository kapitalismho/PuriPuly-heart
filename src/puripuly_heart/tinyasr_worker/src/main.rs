use flate2::read::GzDecoder;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{BufRead, Read, Write};
use std::path::Path;
use std::time::Instant;
use std::{env, fs};
use tinyasr::{Files, Models, Transcription};

const VAD_SHA256: &str = "ec27d5c98bcd1f7936d0ff3fd6003eb937f8c431b9ab4da5843b40b73e403d82";
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn expected_hash(lang: &str) -> Option<&'static str> {
    Some(match lang {
        "zh-Hans" | "zh-Hant" => "533cd1ccf30fc6f4e0308dfa81f80f0323bacc51a927c1850a24e7a8e176bb59",
        "en" | "es" | "it" | "pt" => {
            "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20"
        }
        "ja" => "a45ae9ceefd835f445129186d305162ee40a2c7603b2c8bd762e4a51cbb303d7",
        "ko" => "90628502ceb88b0d06f7d47a0d01f2a2c5be7ff5df940050c8a58837396a24f0",
        "fr" | "de" => "bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226",
        "ru" | "uk" => "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53",
        "nl" | "sv" | "no" | "da" => {
            "f3953e13b986071c11fc333ae6d9ca973fc0a67e9364fb5203e4ac7082e8d234"
        }
        "pl" | "cs" | "sk" => "66ecf9a7b787e9dc77e8b1eb56357e38f309101ea8c531825b34961f8da891fd",
        "hu" | "fi" | "et" => "1a9748a89206e1dd0d34111d36e9c26e6ce81118da9258287601adcaaebca353",
        "id" | "ms" => "5f4dc3a9a59b4ffbac3dfcef3cbd487c1859cb3967f38c1400e7a85230ae7eac",
        "lt" | "lv" => "908d833e27a77289c20ff114b9567e45836d33eb7b79af037df649906b7d6991",
        "ar" => "ab77dcb6a17fd2b4b0d0ecf1534f6b1147ab28dbabcd6e5a4c4340bdd5eeb4e3",
        "bg" => "5a0818f88129b4ca15a6e5684901329a056661d9b8b8025d69ac8bb242d9d189",
        "el" => "d3f8672c1908d2bcc34c92ee33b32ea89deea0c0e94559b923d5b4a7f3cc2361",
        "hi" => "e3e961db0dfb0fc7508b70015280a1e7aae97d5a458840ca08b7d475e59a94ed",
        "ro" => "3ded1e7a2330cf38ebabbf1521d90f91ab6f3c32fbf01be009910fc190546d91",
        "th" => "0293cfe94a3a344c308365e348570427d6436f7bcc737da961d69eedc4c2b7d8",
        "tr" => "8c24de3262e4615cb0734a32be7ebf9e48eaddf60d9a9bfd4f95d16bb0691a78",
        "vi" => "57435cb0ccc03aabd571b15fe550dcb5474f7abc75d4e7f541aaa7d5cf6d25fe",
        _ => return None,
    })
}

fn verified(path: &Path, hash: &str) -> Result<Vec<u8>> {
    let bytes = fs::read(path).map_err(|_| "model_invalid")?;
    if format!("{:x}", Sha256::digest(&bytes)) != hash {
        return Err("model_invalid".into());
    }
    Ok(bytes)
}

fn resolve_lang<'a>(supported: &[&'a str], requested: &str) -> Option<&'a str> {
    if requested == "no" {
        return ["no", "no-Bokmål", "nb", "no-Nynorsk", "nn"]
            .into_iter()
            .find(|code| supported.contains(code));
    }
    supported.iter().copied().find(|&code| code == requested)
}

fn load(lang: &str, model_path: &Path, vad_path: &Path) -> Result<(Models, String)> {
    let hash = expected_hash(lang).ok_or("unsupported language")?;
    let vad = verified(vad_path, VAD_SHA256).map_err(|_| "vad_invalid")?;
    let bytes = verified(model_path, hash)?;
    let mut asr = Vec::new();
    GzDecoder::new(&bytes[..])
        .read_to_end(&mut asr)
        .map_err(|_| "model_invalid")?;
    let mut models = Models::load(Files {
        asr: &asr,
        vad: &vad,
    })
    .map_err(|_| "model_invalid")?;
    let resolved = resolve_lang(&models.langs(), lang)
        .ok_or("model_invalid")?
        .to_owned();
    models.set_threads(2);
    Ok((models, resolved))
}

fn run() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let first = args.next().ok_or("language")?;
    if first == "--version" {
        println!("{}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let lang = first.into_string().map_err(|_| "language")?;
    let model_path = args.next().ok_or("model")?;
    let vad_path = args.next().ok_or("vad")?;
    let start = Instant::now();
    let (models, resolved) = load(&lang, Path::new(&model_path), Path::new(&vad_path))?;
    println!(
        "{}",
        json!({"event":"ready","protocol":1,"language":resolved,"load_ms":start.elapsed().as_millis()})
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
        for word in Transcription::new(&models, &audio, &[resolved.as_str()], tinyasr::DEFAULT_BEAM)
            .flatten()
        {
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

#[test]
fn norwegian_uses_the_script_in_the_pinned_nordic_pack() {
    let languages = ["nl", "sv", "no-Bokmål", "no-Nynorsk", "da", "is", "af"];
    assert_eq!(resolve_lang(&languages, "no"), Some("no-Bokmål"));
    assert_eq!(resolve_lang(&languages, "sv"), Some("sv"));
    assert_eq!(resolve_lang(&languages, "en"), None);
    assert_eq!(resolve_lang(&["nl", "da"], "no"), None);
}
