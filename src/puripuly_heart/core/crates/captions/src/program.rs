use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use puripuly_base::paths;
use sha2::{Digest, Sha256};
use windows::Win32::Foundation::{CloseHandle, RECT};
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
};
use windows::Win32::UI::WindowsAndMessaging::{
    SPI_GETWORKAREA, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS, SystemParametersInfoW,
};

use crate::status::Cause;

const OVERLAY: &str = "PuriPulyHeartOverlay.exe";
const WINDOW: &str = "PuriPulyHeart.exe";
const OPENVR: &str = "openvr_api.dll";
const OPENVR_SHA256: &str = "bab8ac6ef64e68a9ca53315b0014d131088584b2efdfa6db511d67ec03cfcb4a";
const STEAMVR_SERVER: &str = "vrserver.exe";

#[derive(Clone, Debug)]
pub struct Programs {
    pub directory: PathBuf,
    pub checkout: Option<PathBuf>,
    pub window: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unusable {
    pub cause: Cause,
    pub detail: String,
}

impl Unusable {
    pub fn new(cause: Cause, detail: impl Into<String>) -> Self {
        Self {
            cause,
            detail: detail.into(),
        }
    }
}

impl Programs {
    pub fn from_environment() -> Self {
        let directory = paths::executable_directory();
        Self {
            checkout: directory
                .ancestors()
                .find(|path| path.join("src/puripuly_heart/overlay/src").is_dir())
                .map(Path::to_path_buf),
            directory,
            window: std::env::var_os("PURIPULY_HEART_WINDOW")
                .filter(|value| !value.is_empty())
                .map(PathBuf::from),
        }
    }

    pub fn desktop(&self) -> Result<PathBuf, Unusable> {
        let built = self.checkout.as_ref().map(|checkout| {
            checkout
                .join("src/puripuly_heart/client/build/windows/x64/runner/Release")
                .join(WINDOW)
        });
        let candidates = match &self.window {
            Some(window) => vec![window.clone()],
            None => [Some(self.directory.join(WINDOW)), built]
                .into_iter()
                .flatten()
                .collect(),
        };
        existing(&candidates)
    }

    pub fn steamvr(&self) -> Result<PathBuf, Unusable> {
        let packaged = self.directory.join(OVERLAY);
        let staged = self
            .checkout
            .as_ref()
            .map(|checkout| (checkout, checkout.join("build/overlay").join(OVERLAY)));
        if let Some((checkout, staged)) = &staged
            && let Some(built) = modified(staged)
            && modified(&packaged).is_none_or(|packaged| built > packaged)
        {
            if let Some(source) = newer_source(checkout, built) {
                return Err(Unusable::new(
                    Cause::StaleOverlayBuild,
                    format!("{} changed later", source.display()),
                ));
            }
            refresh_openvr(
                &checkout.join("third_party/openvr"),
                &staged.with_file_name(OPENVR),
            )
            .map_err(|detail| Unusable::new(Cause::VendoredOpenVrMissing, detail))?;
            return Ok(staged.clone());
        }
        let candidates: Vec<_> = [Some(packaged), staged.map(|(_, path)| path)]
            .into_iter()
            .flatten()
            .collect();
        let program = existing(&candidates)?;
        let library = program.with_file_name(OPENVR);
        match fs::read(&library) {
            Ok(content) if hash(&content) == OPENVR_SHA256 => Ok(program),
            Ok(_) => Err(Unusable::new(
                Cause::OpenVrHashMismatch,
                library.display().to_string(),
            )),
            Err(error) => Err(Unusable::new(
                Cause::PackagedOpenVrMissing,
                format!("{}: {error}", library.display()),
            )),
        }
    }
}

fn existing(candidates: &[PathBuf]) -> Result<PathBuf, Unusable> {
    candidates
        .iter()
        .find(|path| path.is_file())
        .cloned()
        .ok_or_else(|| {
            let looked: Vec<_> = candidates
                .iter()
                .map(|path| path.display().to_string())
                .collect();
            Unusable::new(Cause::MissingExecutable, looked.join(", "))
        })
}

fn modified(path: &Path) -> Option<SystemTime> {
    fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
}

fn newer_source(checkout: &Path, built: SystemTime) -> Option<PathBuf> {
    let overlay = checkout.join("src/puripuly_heart/overlay");
    let messages = checkout.join("src/puripuly_heart/core/crates/messages");
    let mut pending = vec![
        overlay.join("Cargo.toml"),
        overlay.join("Cargo.lock"),
        overlay.join("build.rs"),
        checkout.join("src/puripuly_heart/windows_version.rs"),
        overlay.join("src"),
        messages.join("Cargo.toml"),
        messages.join("src"),
    ];
    while let Some(path) = pending.pop() {
        if path.is_dir() {
            pending.extend(
                fs::read_dir(&path)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|entry| entry.path())
                    .filter(|path| {
                        path.is_dir() || path.extension().is_some_and(|extension| extension == "rs")
                    }),
            );
        } else if modified(&path).is_some_and(|changed| changed > built) {
            return Some(path);
        }
    }
    None
}

fn refresh_openvr(bundle: &Path, library: &Path) -> Result<(), String> {
    let read =
        |path: PathBuf| fs::read(&path).map_err(|error| format!("{}: {error}", path.display()));
    let source = read(bundle.join("win64").join(OPENVR))?;
    let stated = read(bundle.join("win64").join(format!("{OPENVR}.sha256")))?;
    read(bundle.join("LICENSE"))?;
    read(bundle.join("README.md"))?;
    let expected = format!("{OPENVR_SHA256} *{OPENVR}");
    let stated = String::from_utf8_lossy(&stated).replace("\r\n", "\n");
    if stated.strip_suffix('\n').unwrap_or(&stated) != expected || hash(&source) != OPENVR_SHA256 {
        return Err(format!("{} does not match its checksum", bundle.display()));
    }
    if fs::read(library).is_ok_and(|present| present == source) {
        return Ok(());
    }
    fs::write(library, source).map_err(|error| format!("{}: {error}", library.display()))
}

fn hash(content: &[u8]) -> String {
    Sha256::digest(content)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub fn steamvr_absent() -> bool {
    lacks_steamvr(&running_programs())
}

fn lacks_steamvr(running: &[String]) -> bool {
    !running.is_empty()
        && !running
            .iter()
            .any(|name| name.eq_ignore_ascii_case(STEAMVR_SERVER))
}

fn running_programs() -> Vec<String> {
    let mut entry = PROCESSENTRY32W {
        dwSize: size_of::<PROCESSENTRY32W>() as u32,
        ..Default::default()
    };
    let mut names = Vec::new();
    unsafe {
        let Ok(snapshot) = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) else {
            return names;
        };
        let mut found = Process32FirstW(snapshot, &mut entry).is_ok();
        while found {
            let length = entry
                .szExeFile
                .iter()
                .position(|unit| *unit == 0)
                .unwrap_or(entry.szExeFile.len());
            names.push(String::from_utf16_lossy(&entry.szExeFile[..length]));
            found = Process32NextW(snapshot, &mut entry).is_ok();
        }
        let _ = CloseHandle(snapshot);
    }
    names
}

pub fn centered(width: f64, height: f64) -> (f64, f64) {
    let mut area = RECT::default();
    let known = unsafe {
        SystemParametersInfoW(
            SPI_GETWORKAREA,
            0,
            Some((&raw mut area).cast()),
            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
        )
    };
    if known.is_err() {
        return (0.0, 0.0);
    }
    let middle = |start: i32, end: i32, length: f64| {
        f64::from(start) + (f64::from(end - start) - length) / 2.0
    };
    (
        middle(area.left, area.right, width),
        middle(area.top, area.bottom, height),
    )
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::time::Duration;

    use super::*;

    fn put(path: PathBuf, content: &[u8]) -> PathBuf {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, content).unwrap();
        path
    }

    #[test]
    fn steamvr_is_missing_only_when_the_running_programs_are_known() {
        for (running, missing) in [
            (&[][..], false),
            (&["explorer.exe", "VRServer.EXE"], false),
            (&["explorer.exe", "vrserver.exe.bak"], true),
        ] {
            let running: Vec<_> = running.iter().copied().map(str::to_owned).collect();
            assert_eq!(lacks_steamvr(&running), missing, "{running:?}");
        }
    }

    #[test]
    fn the_headset_program_needs_a_fresh_build_and_the_right_library() {
        let real = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../../third_party/openvr");
        let root = tempfile::tempdir().unwrap();
        let root = root.path();
        let mut programs = Programs {
            directory: root.join("installed"),
            checkout: None,
            window: None,
        };
        let cause = |programs: &Programs| programs.steamvr().unwrap_err().cause;

        assert_eq!(cause(&programs), Cause::MissingExecutable);
        let installed = put(root.join("installed").join(OVERLAY), b"");
        assert_eq!(cause(&programs), Cause::PackagedOpenVrMissing);
        put(root.join("installed").join(OPENVR), b"other");
        assert_eq!(cause(&programs), Cause::OpenVrHashMismatch);
        fs::copy(
            real.join("win64").join(OPENVR),
            root.join("installed").join(OPENVR),
        )
        .unwrap();
        assert_eq!(programs.steamvr(), Ok(installed));

        let source = put(root.join("src/puripuly_heart/overlay/src/main.rs"), b"");
        let staged = put(root.join("build/overlay").join(OVERLAY), b"");
        programs.checkout = Some(root.to_path_buf());
        let built = SystemTime::now() + Duration::from_secs(60);
        File::options()
            .write(true)
            .open(&staged)
            .unwrap()
            .set_modified(built)
            .unwrap();
        assert_eq!(cause(&programs), Cause::VendoredOpenVrMissing);
        for name in [
            "LICENSE",
            "README.md",
            "win64/openvr_api.dll",
            "win64/openvr_api.dll.sha256",
        ] {
            put(
                root.join("third_party/openvr").join(name),
                &fs::read(real.join(name)).unwrap(),
            );
        }
        put(root.join("build/overlay").join(OPENVR), b"old");
        assert_eq!(programs.steamvr(), Ok(staged.clone()));
        assert_eq!(
            hash(&fs::read(staged.with_file_name(OPENVR)).unwrap()),
            OPENVR_SHA256
        );
        let shared = put(
            root.join("src/puripuly_heart/core/crates/messages/src/lib.rs"),
            b"",
        );
        let contract = put(
            root.join("src/puripuly_heart/core/crates/messages/Cargo.toml"),
            b"",
        );
        for source in [source, shared, contract] {
            let file = File::options().write(true).open(&source).unwrap();
            file.set_modified(built + Duration::from_secs(60)).unwrap();
            assert_eq!(cause(&programs), Cause::StaleOverlayBuild, "{source:?}");
            file.set_modified(built).unwrap();
        }
        assert_eq!(programs.steamvr(), Ok(staged));
    }
}
