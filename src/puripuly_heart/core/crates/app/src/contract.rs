use std::path::Path;

use puripuly_catalog::{Base, Offered, settings_choices};
use puripuly_settings::Settings;

const DONE: i32 = 0;
const FAILED: i32 = 1;

pub fn write(directory: &Path) -> i32 {
    let base = Base {
        instance: "",
        revision: 0,
    };
    let choices = settings_choices(base, &Settings::default(), Offered::default());
    let Some(tools) = puripuly_puri::contract::tools(&choices) else {
        eprintln!("The settings offered to Puri have no tool schema");
        return FAILED;
    };
    let photo = serde_json::to_string_pretty(&puripuly_photo::contract())
        .expect("a JSON value can be written");
    let files = [
        ("app-tools.ts", tools),
        ("context-modules.ts", puripuly_puri::contract::contexts()),
        ("photo-contract.json", photo + "\n"),
    ];
    for (name, text) in files {
        if let Err(error) = std::fs::write(directory.join(name), text) {
            eprintln!("{name}: {error}");
            return FAILED;
        }
    }
    DONE
}
