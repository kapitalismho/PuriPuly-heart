use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use puripuly_base::paths;
use puripuly_network::HttpClients;
use puripuly_settings::language_info;
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;
use tokio::task::spawn_blocking;
use tokio::time::timeout;
use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows::core::HSTRING;

const ORIGIN: &str = "https://raw.githubusercontent.com";
const MIRROR: &str = "https://gh-proxy.com";
const FETCHED_WITHIN: Duration = Duration::from_secs(60);
const OWN_FONTS: [&str; 7] = ["ar", "hi", "th", "ja", "ko", "zh-CN", "zh-TW"];

#[derive(Clone, Debug, PartialEq, Eq)]
struct Font {
    size: u64,
    digest: String,
    path: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unfit {
    Checksum,
    Unreachable,
    Unwritable,
}

pub(crate) fn folder() -> PathBuf {
    paths::user_data().join("models").join("photo-fonts")
}

pub(crate) fn prefers_china(locale: &str) -> bool {
    let locale = locale.trim().replace('_', "-").to_ascii_lowercase();
    matches!(locale.as_str(), "zh-cn" | "zh-hk" | "zh-hant-hk")
}

fn note(told: &str) {
    log::info!("[Photo] fonts {told}");
}

impl Font {
    fn file(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or_default()
    }

    fn is_at(&self, folder: &Path) -> bool {
        let content = std::fs::read(folder.join(self.file()));
        content.is_ok_and(|content| {
            content.len() as u64 == self.size && hex(&Sha256::digest(&content)) == self.digest
        })
    }

    fn addresses(&self, china: bool) -> [String; 2] {
        let origin = format!("{ORIGIN}/{}", self.path);
        let mirror = format!("{MIRROR}/{origin}");
        if china {
            [mirror, origin]
        } else {
            [origin, mirror]
        }
    }
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn listed(catalog: &str, language: &str) -> Vec<Font> {
    let code = language_info(language).map(|language| language.code);
    let bucket = code
        .filter(|code| OWN_FONTS.contains(code))
        .unwrap_or("general");
    let font = |row: &str| {
        let columns: Vec<_> = row.split('|').collect();
        let [code, slot, _, size, digest, path] = columns.as_slice() else {
            return None;
        };
        (*code == bucket && *slot == "bold").then_some(Font {
            size: size.parse().ok()?,
            digest: (*digest).to_owned(),
            path: (*path).to_owned(),
        })
    };
    catalog.lines().filter_map(font).collect()
}

fn missing(language: &str, folder: &Path) -> std::io::Result<Vec<Font>> {
    let data = paths::shared_data();
    let installed = data.join("fonts").join("photo");
    let catalog = std::fs::read_to_string(data.join("photo-fonts.txt"))?;
    if std::fs::symlink_metadata(folder).is_ok_and(|about| about.file_type().is_symlink()) {
        return Err(std::io::Error::other("the font folder is a link"));
    }
    let mut missing = listed(&catalog, language);
    missing.retain(|font| !font.is_at(&installed) && !font.is_at(folder));
    if missing.is_empty() {
        return Ok(missing);
    }
    std::fs::create_dir_all(folder)?;
    for font in &missing {
        if installed.join(font.file()).exists() || folder.join(font.file()).exists() {
            note(&format!(
                "failure_code=photo_font_checksum reason={}",
                font.file()
            ));
        }
    }
    Ok(missing)
}

fn free_space(folder: &Path) -> Option<u64> {
    let mut free = 0;
    unsafe { GetDiskFreeSpaceExW(&HSTRING::from(folder), Some(&mut free), None, None) }.ok()?;
    Some(free)
}

pub(crate) async fn provide(http: HttpClients, folder: PathBuf, language: String, china: bool) {
    let (wanted, into) = (language.clone(), folder.clone());
    let missing = match spawn_blocking(move || missing(&wanted, &into)).await {
        Ok(Ok(missing)) => missing,
        _ => return note("failure_code=photo_font_cache"),
    };
    if missing.is_empty() {
        return;
    }
    note(&format!("outcome=downloading reason={language}"));
    let needed = missing.iter().map(|font| font.size).sum();
    if free_space(&folder).is_some_and(|free| free < needed) {
        return note("failure_code=photo_font_disk_space");
    }
    let mut outcome = "ready";
    for font in &missing {
        if !fetch_either(&http, &folder, font, china).await {
            outcome = "bundled_fallback";
        }
    }
    note(&format!("outcome={outcome} reason={language}"));
}

async fn fetch_either(http: &HttpClients, folder: &Path, font: &Font, china: bool) -> bool {
    for address in font.addresses(china) {
        let fetched = timeout(FETCHED_WITHIN, fetch(http, &address, folder, font)).await;
        let code = match fetched.unwrap_or(Err(Unfit::Unreachable)) {
            Ok(()) => return true,
            Err(Unfit::Checksum) => "photo_font_checksum",
            Err(Unfit::Unreachable) => "photo_font_unavailable",
            Err(Unfit::Unwritable) => "photo_font_cache",
        };
        note(&format!("failure_code={code} reason={}", font.file()));
        if code == "photo_font_cache" {
            break;
        }
    }
    false
}

async fn fetch(http: &HttpClients, address: &str, folder: &Path, font: &Font) -> Result<(), Unfit> {
    let client = http.outside().map_err(|_| Unfit::Unreachable)?;
    let asking = client.get(address).header("accept-encoding", "identity");
    let mut response = asking.send().await.map_err(|_| Unfit::Unreachable)?;
    if !response.status().is_success() {
        return Err(Unfit::Unreachable);
    }
    let mut content = Vec::with_capacity(font.size as usize);
    while let Some(chunk) = response.chunk().await.map_err(|_| Unfit::Unreachable)? {
        content.extend_from_slice(&chunk);
        if content.len() as u64 > font.size {
            return Err(Unfit::Checksum);
        }
    }
    if content.len() as u64 != font.size || hex(&Sha256::digest(&content)) != font.digest {
        return Err(Unfit::Checksum);
    }
    let (folder, file) = (folder.to_path_buf(), font.file().to_owned());
    let kept = spawn_blocking(move || {
        let mut part = NamedTempFile::with_suffix_in(".part", &folder)?;
        part.write_all(&content)?;
        part.persist(folder.join(file)).map_err(|error| error.error)
    });
    match kept.await {
        Ok(Ok(_)) => Ok(()),
        _ => Err(Unfit::Unwritable),
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    const CATALOG: &str = "general|regular|x|1|aa|a/One.ttf
general|bold|x|2|bb|a/Two.ttf
ja|bold|x|3|cc|b/Three.otf
ko|bold|x|4|dd|c/Four.otf";

    #[test]
    fn only_the_fonts_of_the_language_are_fetched_from_the_nearer_source_first() {
        let files = |language| -> Vec<String> {
            let fonts = listed(CATALOG, language);
            fonts.iter().map(|font| font.file().to_owned()).collect()
        };
        assert_eq!(files("ja"), ["Three.otf"]);
        assert_eq!(files("en"), ["Two.ttf"]);
        let origin = "https://raw.githubusercontent.com/b/Three.otf".to_owned();
        let mirror = format!("https://gh-proxy.com/{origin}");
        let font = &listed(CATALOG, "ja")[0];
        for (locales, order) in [
            (["en", "zh-TW"], [&origin, &mirror]),
            (["zh_CN", "zh-HK"], [&mirror, &origin]),
        ] {
            for locale in locales {
                assert_eq!(font.addresses(prefers_china(locale)).each_ref(), order);
            }
        }
    }

    #[tokio::test]
    async fn only_a_whole_font_takes_the_place_of_a_damaged_one() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let mut asked = [0; 4096];
                let length = stream.read(&mut asked).await.unwrap();
                let (status, body) = match &asked[..length] {
                    asked if asked.starts_with(b"GET /whole ") => ("200 OK", "font"),
                    asked if asked.starts_with(b"GET /other ") => ("200 OK", "tnof"),
                    asked if asked.starts_with(b"GET /longer ") => ("200 OK", "fonts"),
                    asked if asked.starts_with(b"GET /cut ") => ("200 OK", "fon"),
                    _ => ("404 Not Found", "font"),
                };
                let length = if body == "fon" { 4 } else { body.len() };
                let answer = format!(
                    "HTTP/1.1 {status}\r\nconnection: close\r\ncontent-length: {length}\r\n\r\n{body}"
                );
                let _ = stream.write_all(answer.as_bytes()).await;
            }
        });
        let folder = tempfile::tempdir().unwrap();
        let font = Font {
            size: 4,
            digest: hex(&Sha256::digest(b"font")),
            path: "a/One.ttf".to_owned(),
        };
        std::fs::write(folder.path().join("One.ttf"), "fomt").unwrap();
        assert!(!font.is_at(folder.path()));
        let http = HttpClients::new();
        for (name, result) in [
            ("other", Err(Unfit::Checksum)),
            ("longer", Err(Unfit::Checksum)),
            ("cut", Err(Unfit::Unreachable)),
            ("missing", Err(Unfit::Unreachable)),
            ("whole", Ok(())),
        ] {
            let address = format!("{origin}/{name}");
            let fetched = fetch(&http, &address, folder.path(), &font).await;
            assert_eq!(fetched, result, "{name}");
            assert_eq!(font.is_at(folder.path()), result.is_ok(), "{name}");
            assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 1);
        }
    }
}
