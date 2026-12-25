use std::io;
use std::path::{Component, Path, PathBuf, Prefix};

use sha2::{Digest, Sha256};
use windows::Win32::Globalization::{LCMAP_LOWERCASE, LCMapStringEx};
use windows::core::PCWSTR;

use crate::security;

const PIPES: &str = r"\\.\pipe\";
const NAME: &str = "puripuly-heart";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Identity {
    pub(crate) settings: String,
    pub(crate) user: String,
    pub(crate) pipe: String,
}

impl Identity {
    pub(crate) fn of(settings: &Path) -> io::Result<Self> {
        let settings = canonical(settings)?;
        let user = security::current_user()?;
        let digest: String = Sha256::digest(settings.as_bytes())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let pipe = format!("{PIPES}{}{digest}", prefix(&user));
        Ok(Self {
            settings,
            user,
            pipe,
        })
    }
}

fn prefix(user: &str) -> String {
    format!("{NAME}.{user}.")
}

pub(crate) fn pipes_of_current_user() -> io::Result<Vec<String>> {
    let prefix = prefix(&security::current_user()?);
    Ok(std::fs::read_dir(PIPES)?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name.starts_with(&prefix))
        .map(|name| format!("{PIPES}{name}"))
        .collect())
}

fn canonical(path: &Path) -> io::Result<String> {
    let absolute = std::path::absolute(path)?;
    let (existing, resolved) = absolute
        .ancestors()
        .find_map(|ancestor| Some((ancestor, std::fs::canonicalize(ancestor).ok()?)))
        .unwrap_or_else(|| (absolute.as_path(), absolute.clone()));
    let missing = absolute.strip_prefix(existing).unwrap_or(Path::new(""));
    let whole = plain(&if missing.as_os_str().is_empty() {
        resolved
    } else {
        resolved.join(missing)
    });
    lowercase(&whole.to_string_lossy().replace('/', "\\"))
}

fn plain(path: &Path) -> PathBuf {
    let mut parts = path.components();
    let Some(Component::Prefix(prefix)) = parts.next() else {
        return path.to_path_buf();
    };
    let start = match prefix.kind() {
        Prefix::VerbatimDisk(disk) => format!("{}:", char::from(disk)),
        Prefix::VerbatimUNC(server, share) => {
            format!(
                r"\\{}\{}",
                server.to_string_lossy(),
                share.to_string_lossy()
            )
        }
        _ => return path.to_path_buf(),
    };
    let mut plain = PathBuf::from(start);
    plain.push(parts.as_path());
    plain
}

fn lowercase(text: &str) -> io::Result<String> {
    if text.is_empty() {
        return Ok(String::new());
    }
    let wide: Vec<u16> = text.encode_utf16().collect();
    let mut mapped = vec![0; wide.len()];
    let count = unsafe {
        LCMapStringEx(
            PCWSTR([0].as_ptr()),
            LCMAP_LOWERCASE,
            &wide,
            Some(&mut mapped),
            None,
            None,
            Default::default(),
        )
    };
    if count == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(String::from_utf16_lossy(&mapped[..count as usize]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spellings_of_one_file_share_an_identity() {
        let folder = tempfile::tempdir().unwrap();
        let settings = folder.path().join("Settings Ä.json");
        let before = Identity::of(&settings).unwrap();
        let other_case = folder.path().join("SETTINGS ä.JSON");
        assert_eq!(before, Identity::of(&other_case).unwrap());
        std::fs::write(&settings, "{}").unwrap();
        assert_eq!(before, Identity::of(&settings).unwrap());
        let shouting = PathBuf::from(settings.to_string_lossy().to_uppercase().replace('\\', "/"));
        assert_eq!(before, Identity::of(&shouting).unwrap());
        let detour = folder.path().join("x").join("..").join("settings ä.json");
        assert_eq!(before, Identity::of(&detour).unwrap());
        assert_ne!(
            before.pipe,
            Identity::of(&folder.path().join("other.json"))
                .unwrap()
                .pipe
        );
        assert!(!before.settings.starts_with(r"\\?\"));
    }
}
