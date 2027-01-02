use std::path::Path;
use std::time::Duration;

use clap::ValueEnum;
use puripuly_models::{CPU_AUTO, Catalog, Item, Source, receipt};
use puripuly_settings::LoadError;
use serde_json::{Value, json};

use crate::command_line::ThisUser;

const DONE: i32 = 0;
const FAILED: i32 = 1;
const NOT_STORED: i32 = 23;
const PATIENCE: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, ValueEnum)]
pub enum Preference {
    Enable,
    Disable,
}

pub fn telemetry(settings: &Path, preference: Preference) -> i32 {
    let enabled = matches!(preference, Preference::Enable);
    let Err(category) = store(settings, enabled) else {
        return DONE;
    };
    let operation = if enabled { "enable" } else { "disable" };
    eprintln!(
        "installer_telemetry_preference operation={operation} status=failure failure_category={category}"
    );
    NOT_STORED
}

fn store(settings: &Path, enabled: bool) -> Result<(), String> {
    let unexpected = |_| "unexpected_error".to_owned();
    let refused = |error: LoadError| {
        let code = error.failure().code;
        code.trim_start_matches("settings_").to_owned()
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(unexpected)?;
    let reserved = runtime
        .block_on(puripuly_host::reserve(settings, PATIENCE))
        .map_err(unexpected)?;
    if reserved.is_some() {
        puripuly_settings::store_telemetry(settings, enabled).map_err(refused)?;
    } else {
        let change = json!({ "changes": { "telemetry.enabled": enabled } }).to_string();
        let words = [
            "--timeout",
            "10",
            "settings",
            "apply",
            "--arguments",
            &change,
        ];
        let config = ["--config".into(), settings.into()];
        puripuly_cli::run(
            config.into_iter().chain(words.map(Into::into)),
            ThisUser::default(),
        );
    }
    let stored = match puripuly_settings::load(settings) {
        Err(error) if error.is_damaged() => return Ok(()),
        loaded => loaded.map_err(refused)?.settings,
    };
    let known = stored.state.telemetry.anonymous_id.is_some();
    if (stored.intent.telemetry.enabled, known) == (enabled, enabled) {
        Ok(())
    } else {
        Err("save_failed".to_owned())
    }
}

pub fn write_data(file: &Path) -> i32 {
    let text = format!("{:#}\n", data());
    match std::fs::write(file, text) {
        Ok(()) => DONE,
        Err(error) => {
            eprintln!("{}: {error}", file.display());
            FAILED
        }
    }
}

fn data() -> Value {
    let catalog = Catalog::default();
    let models = CPU_AUTO.iter().filter_map(|package| {
        let Item::Model(model) = &catalog.items[package] else {
            return None;
        };
        let sources = [Source::HuggingFace, Source::HfMirror].map(|source| {
            json!({
                "name": source.as_str(),
                "revision": model.revision,
                "receipt": receipt(model, source),
            })
        });
        let files = model.files.iter().map(|file| {
            json!({
                "path": file.path,
                "bytes": file.bytes,
                "sha256": file.sha256,
                "urls": {
                    "huggingface": catalog.hubs.url(model, file, Source::HuggingFace),
                    "hf_mirror": catalog.hubs.url(model, file, Source::HfMirror),
                },
            })
        });
        Some(json!({
            "id": model.id,
            "folder": model.id,
            "sources": sources,
            "files": files.collect::<Vec<_>>(),
        }))
    });
    json!({ "models": models.collect::<Vec<_>>() })
}
