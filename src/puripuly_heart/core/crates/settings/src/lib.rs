mod capture;
mod choices;
mod extensions;
mod ids;
mod intent;
mod json;
mod keeper;
mod languages;
mod migrate;
mod photo;
mod presets;
mod private;
mod prompts;
mod services;
mod settle;
mod state;
mod store;

use serde_json::{Map, Value};

pub use capture::{CaptureTarget, ProcessTarget, executable_identity};
pub use choices::{CONNECTION_PRIORITY, llm_provider, secondary_source_languages};
pub use ids::*;
pub use intent::*;
pub use json::{python_float, same, to_text};
pub use keeper::{Edit, Keep, Keeper};
pub use languages::{LANGUAGES, Language, language_info};
pub use photo::inferred_coordinates;
pub use presets::{PresetConfiguration, PresetError, PresetSlot, Presets, alias_key, clean_alias};
pub use private::{
    Url, contains_private_provider_options, contains_private_transport_value, private_options,
};
pub use prompts::{default_prompt, luna_prompt, normalize_prompt_override, resolve_prompt};
pub use services::{
    normalize_api_host, normalize_local_llm_base_url, parse_photo_extra_body, photo_endpoint,
    validate_photo_extra_body, workspace_api_host_region,
};
pub use settle::{
    RESERVED_LLM_OPTIONS, SENSITIVE_LLM_OPTIONS, normalize_chatbox_source_format,
    valid_chatbox_source_format,
};
pub use state::*;
pub use store::{
    LoadError, Loaded, Loading, SaveError, load, load_with, open, reset, reset_with, save,
    store_telemetry, ui_locale,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid settings value: {0}")]
pub struct Invalid(pub &'static str);

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settings {
    pub intent: Intent,
    pub state: State,
    pub extensions: Map<String, Value>,
}
