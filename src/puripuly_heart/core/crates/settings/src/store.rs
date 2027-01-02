use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use jiff::Timestamp;
use puripuly_base::{Failure, FailureCategory};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use uuid::Uuid;
use windows::Win32::Globalization::GetUserDefaultLocaleName;

use crate::extensions::{check_shape, merge, unknown_keys};
use crate::ids::VerifiedProvider;
use crate::json::{same_object, to_text};
use crate::migrate::{allows_telemetry, is_canonical, migrate, own_prompt, version, version_label};
use crate::{Intent, Invalid, SETTINGS_VERSION, Settings, State};

const BACKUP_ATTEMPTS: usize = 100;
const LOCALE_NAME_LENGTH: usize = 85;

#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("the settings file cannot be read: {0}")]
    Unreadable(io::Error),
    #[error("the settings file is not a JSON object")]
    Damaged,
    #[error("the settings file is refused: {0}")]
    Refused(#[from] Invalid),
    #[error("the settings file has the newer version {0} and is refused: {1}")]
    Newer(i64, Invalid),
    #[error("the settings file cannot be backed up: {0}")]
    Backup(io::Error),
    #[error(transparent)]
    Save(#[from] SaveError),
}

#[derive(Debug, thiserror::Error)]
pub enum SaveError {
    #[error("the settings cannot be saved: {0}")]
    Invalid(#[from] Invalid),
    #[error("the settings cannot be written: {0}")]
    Write(#[from] io::Error),
}

#[derive(Debug)]
pub struct Loaded {
    pub settings: Settings,
    pub migrated: bool,
    pub backup: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct Loading {
    pub now: SystemTime,
    pub locale: Option<String>,
    pub telemetry_id: String,
}

impl Loading {
    pub fn current() -> Self {
        Self {
            now: SystemTime::now(),
            locale: system_locale(),
            telemetry_id: Uuid::new_v4().simple().to_string(),
        }
    }
}

impl LoadError {
    pub fn is_damaged(&self) -> bool {
        matches!(self, Self::Damaged | Self::Refused(_) | Self::Newer(..))
    }

    pub fn reason(&self) -> &'static str {
        match self {
            Self::Unreadable(_) => "settings_unreadable",
            Self::Backup(_) | Self::Save(_) => "settings_locked",
            _ => "settings_damaged",
        }
    }

    pub fn failure(&self) -> Failure {
        let (code, failure) = match self {
            Self::Unreadable(error) => ("settings_read_failed", Some(error)),
            Self::Damaged => ("settings_parse_failed", None),
            Self::Refused(_) | Self::Newer(..) => ("settings_migration_failed", None),
            Self::Backup(error) => ("settings_backup_failed", Some(error)),
            Self::Save(error) => return error.failure(),
        };
        let mut diagnosis = described("load", code, failure);
        match self {
            Self::Refused(Invalid(path)) => diagnosis = diagnosis.with("path", *path),
            Self::Newer(version, Invalid(path)) => {
                diagnosis = diagnosis.with("version", *version).with("path", *path);
            }
            _ => {}
        }
        diagnosis
    }
}

impl SaveError {
    pub fn failure(&self) -> Failure {
        match self {
            Self::Invalid(Invalid(path)) => {
                described("save", "settings_save_failed", None).with("path", *path)
            }
            Self::Write(error) => described("save", "settings_save_failed", Some(error)),
        }
    }
}

fn described(operation: &str, code: &str, error: Option<&io::Error>) -> Failure {
    let failure = Failure::new("settings", operation, code, FailureCategory::Persistence);
    match error {
        Some(error) => {
            let failure = failure.with("kind", error.kind().to_string());
            match error.raw_os_error() {
                Some(code) => failure.with("os_error", code),
                None => failure,
            }
        }
        None => failure,
    }
}

fn system_locale() -> Option<String> {
    let mut name = [0_u16; LOCALE_NAME_LENGTH];
    let length = unsafe { GetUserDefaultLocaleName(&mut name) };
    let length = usize::try_from(length).ok()?.checked_sub(1)?;
    Some(String::from_utf16_lossy(&name[..length]))
}

pub fn ui_locale(system: Option<&str>) -> &'static str {
    let name = system.unwrap_or_default().trim().to_lowercase();
    match name.split(['-', '_', '.', '@']).next().unwrap_or_default() {
        "ko" => "ko",
        "ja" => "ja",
        "zh" => "zh-CN",
        "ru" => "ru",
        _ => "en",
    }
}

pub fn open(path: &Path) -> Result<Loaded, LoadError> {
    if fs::exists(path).map_err(LoadError::Unreadable)? {
        return load(path);
    }
    let settings = first_run();
    save(path, &settings)?;
    Ok(Loaded {
        settings,
        migrated: false,
        backup: None,
    })
}

fn first_run() -> Settings {
    let loading = Loading::current();
    let locale = ui_locale(loading.locale.as_deref());
    Settings::first_run(Some(locale), loading.telemetry_id)
}

pub fn store_telemetry(path: &Path, enabled: bool) -> Result<(), LoadError> {
    let mut settings = if fs::exists(path).map_err(LoadError::Unreadable)? {
        match load(path) {
            Err(error) if error.is_damaged() => return note_telemetry(path, enabled),
            loaded => loaded?.settings,
        }
    } else {
        first_run()
    };
    settings.set_telemetry(enabled);
    Ok(save(path, &settings)?)
}

fn note_telemetry(path: &Path, enabled: bool) -> Result<(), LoadError> {
    let original = fs::read(path).map_err(LoadError::Unreadable)?;
    let Ok(mut raw) = parse(&original) else {
        return Ok(());
    };
    if allows_telemetry(&raw) != enabled
        && let Some(intent) = raw.get_mut("intent").and_then(Value::as_object_mut)
    {
        intent.insert("telemetry".to_owned(), json!({ "enabled": enabled }));
        write(path, &to_text(&Value::Object(raw))).map_err(SaveError::Write)?;
    }
    Ok(())
}

pub fn reset(path: &Path) -> Result<Loaded, LoadError> {
    reset_with(path, Loading::current())
}

pub fn reset_with(path: &Path, loading: Loading) -> Result<Loaded, LoadError> {
    let original = fs::read(path).map_err(LoadError::Unreadable)?;
    let mut settings = Settings::reset(
        Some(ui_locale(loading.locale.as_deref())),
        loading.telemetry_id,
    );
    if !parse(&original).is_ok_and(|raw| allows_telemetry(&raw)) {
        settings.set_telemetry(false);
    }
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    let name = format!("{file}.damaged.{}", stamp(loading.now));
    let backup = back_up(path, &name, ".bak", &original).map_err(LoadError::Backup)?;
    save(path, &settings)?;
    Ok(Loaded {
        settings,
        migrated: false,
        backup: Some(backup),
    })
}

fn stamp(now: SystemTime) -> String {
    Timestamp::try_from(now)
        .unwrap_or_default()
        .strftime("%Y%m%dT%H%M%SZ")
        .to_string()
}

pub fn load(path: &Path) -> Result<Loaded, LoadError> {
    load_with(path, Loading::current())
}

pub fn load_with(path: &Path, loading: Loading) -> Result<Loaded, LoadError> {
    let original = fs::read(path).map_err(LoadError::Unreadable)?;
    let raw = parse(&original)?;
    let settings = if is_canonical(&raw) {
        let settings = convert(&raw, &loading.telemetry_id)?;
        let document = settings.to_file();
        if same_object(&shortened(raw.clone()), &document) {
            return Ok(Loaded {
                settings,
                migrated: false,
                backup: None,
            });
        }
        convert(&document, &loading.telemetry_id)?
    } else {
        Settings::reset(
            Some(ui_locale(loading.locale.as_deref())),
            loading.telemetry_id,
        )
    };
    let label = version_label(&raw);
    let time = stamp(loading.now);
    if let Some(prompt) = own_prompt(&raw) {
        let name = format!("system_prompt.pre-v{label}.{time}");
        back_up(path, &name, ".txt", prompt.as_bytes()).map_err(LoadError::Backup)?;
    }
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    let name = format!("{file}.pre-v{label}.{time}");
    let backup = back_up(path, &name, ".bak", &original).map_err(LoadError::Backup)?;
    save(path, &settings)?;
    Ok(Loaded {
        settings,
        migrated: true,
        backup: Some(backup),
    })
}

fn parse(bytes: &[u8]) -> Result<Map<String, Value>, LoadError> {
    let text = std::str::from_utf8(bytes).map_err(|_| LoadError::Damaged)?;
    if let Ok(raw) = serde_json::from_str(text) {
        return Ok(raw);
    }
    serde_json::from_str(&without_constants(text))
        .ok()
        .filter(|raw| !is_canonical(raw))
        .ok_or(LoadError::Damaged)
}

fn without_constants(text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    let mut rest = text;
    let mut quoted = false;
    while let Some(next) = rest.chars().next() {
        if !quoted
            && let Some(name) = ["NaN", "-Infinity", "Infinity"]
                .iter()
                .find(|name| rest.starts_with(**name))
        {
            plain.push_str("null");
            rest = &rest[name.len()..];
            continue;
        }
        let taken = match next {
            '\\' if quoted => rest.chars().take(2).map(char::len_utf8).sum(),
            _ => next.len_utf8(),
        };
        quoted ^= next == '"';
        plain.push_str(&rest[..taken]);
        rest = &rest[taken..];
    }
    plain
}

#[derive(Deserialize)]
struct Document {
    #[serde(default)]
    intent: Intent,
    #[serde(default)]
    state: State,
}

fn read(raw: &Map<String, Value>) -> Result<Document, Invalid> {
    check_shape(raw)?;
    Document::deserialize(raw).map_err(|_| Invalid("type"))
}

fn convert(raw: &Map<String, Value>, telemetry_id: &str) -> Result<Settings, LoadError> {
    for section in ["intent", "state"] {
        if !raw.get(section).is_some_and(Value::is_object) {
            return Err(Invalid(section).into());
        }
    }
    let version = version(raw)?;
    settled(raw, version, telemetry_id).map_err(|invalid| {
        if version > SETTINGS_VERSION {
            LoadError::Newer(version, invalid)
        } else {
            LoadError::Refused(invalid)
        }
    })
}

fn settled(
    raw: &Map<String, Value>,
    version: i64,
    telemetry_id: &str,
) -> Result<Settings, Invalid> {
    read(raw)?;
    let mut raw = raw.clone();
    migrate(&mut raw, version, telemetry_id);
    let extensions = unknown_keys(&raw)?;
    let Document { intent, state } = read(&raw)?;
    let mut settings = Settings {
        intent,
        state,
        extensions,
    };
    settings.settle_with(|| telemetry_id.to_owned());
    settings.check()?;
    Ok(settings)
}

fn shortened(mut document: Map<String, Value>) -> Map<String, Value> {
    let Some(entries) = document
        .get_mut("state")
        .and_then(|state| state.get_mut("provider_verification"))
        .and_then(Value::as_object_mut)
    else {
        return document;
    };
    for provider in VerifiedProvider::ALL {
        if let Some(entry) = entries.get_mut(provider.as_str())
            && entry.get("status") == Some(&json!("unknown"))
        {
            *entry = json!({"status": "unknown"});
        }
    }
    document
}

fn back_up(path: &Path, name: &str, suffix: &str, content: &[u8]) -> io::Result<PathBuf> {
    for attempt in 0..BACKUP_ATTEMPTS {
        let number = if attempt == 0 {
            String::new()
        } else {
            format!(".{attempt}")
        };
        let candidate = path.with_file_name(format!("{name}{number}{suffix}"));
        let mut file = match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        };
        if let Err(error) = file.write_all(content).and_then(|()| file.sync_all()) {
            drop(file);
            let _ = fs::remove_file(&candidate);
            return Err(error);
        }
        return Ok(candidate);
    }
    Err(io::ErrorKind::AlreadyExists.into())
}

pub fn save(path: &Path, settings: &Settings) -> Result<(), SaveError> {
    settings.check()?;
    Ok(write(path, &settings.to_file_text())?)
}

fn write(path: &Path, text: &str) -> io::Result<()> {
    let directory = path.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(directory)?;
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    let mut pending = tempfile::Builder::new()
        .prefix(&format!(".{file}."))
        .suffix(".tmp")
        .tempfile_in(directory)?;
    pending.write_all(text.replace('\n', "\r\n").as_bytes())?;
    pending.as_file().sync_all()?;
    let pending = pending
        .into_temp_path()
        .keep()
        .map_err(|error| error.error)?;
    if let Err(error) = fs::rename(&pending, path) {
        let _ = fs::remove_file(&pending);
        return Err(error);
    }
    Ok(())
}

impl Settings {
    pub fn from_json(raw: &Map<String, Value>) -> Result<Self, LoadError> {
        convert(raw, &Uuid::new_v4().simple().to_string())
    }

    fn document(&self) -> Map<String, Value> {
        let mut document = Map::from_iter([
            ("settings_version".to_owned(), json!(SETTINGS_VERSION)),
            ("intent".to_owned(), json!(self.intent)),
            ("state".to_owned(), json!(self.state)),
        ]);
        merge(&mut document, &self.extensions);
        document
    }

    pub fn to_json(&self) -> Value {
        Value::Object(self.document())
    }

    fn to_file(&self) -> Map<String, Value> {
        shortened(self.document())
    }

    pub fn to_file_text(&self) -> String {
        to_text(&Value::Object(self.to_file()))
    }
}
