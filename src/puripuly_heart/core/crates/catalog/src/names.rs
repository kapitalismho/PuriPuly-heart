use serde_json::{Map, Value, json};

use Accepted::{OneOf, Text};

use crate::fields;

pub struct CommandInfo {
    pub name: &'static str,
    pub description: &'static str,
    pub arguments: &'static [(&'static str, Accepted)],
    pub cancellable: bool,
}

pub enum Accepted {
    Text(&'static str),
    OneOf(&'static [&'static str]),
}

const fn command(
    name: &'static str,
    description: &'static str,
    arguments: &'static [(&'static str, Accepted)],
    cancellable: bool,
) -> CommandInfo {
    CommandInfo {
        name,
        description,
        arguments,
        cancellable,
    }
}

pub const COMMANDS: &[CommandInfo] = &[
    command("app.stop", "Request ordered host shutdown", &[], false),
    command(
        "capture.set",
        "Set self or peer capture explicitly",
        &[
            ("channel", OneOf(&["self", "peer"])),
            ("enabled", Text("boolean")),
            (
                "accept_terms",
                Text("optional boolean (true only for peer enabled; defaults false)"),
            ),
        ],
        false,
    ),
    command(
        "voice_input.set",
        "Start or stop SteamVR gesture input for this instance",
        &[
            ("enabled", Text("boolean")),
            ("hand", Text("optional left or right (default: saved hand)")),
        ],
        false,
    ),
    command(
        "translation.set",
        "Set translation explicitly",
        &[("enabled", Text("boolean"))],
        false,
    ),
    command(
        "translation.probe",
        "Probe the attached translation backend without publishing output",
        &[("channel", OneOf(&["self", "peer"]))],
        true,
    ),
    command(
        "recognition.probe",
        "Probe Self or Peer recognition with bundled speech without capture or output",
        &[("channel", OneOf(&["self", "peer"]))],
        true,
    ),
    command(
        "text.submit",
        "Submit manual text through the self pipeline",
        &[("text", Text("non-empty string (protected content)"))],
        false,
    ),
    command(
        "audio.test",
        "Start or stop the microphone and loopback audio test",
        &[("enabled", Text("boolean"))],
        false,
    ),
    command(
        "audio.diagnose",
        "Diagnose actual microphone routes using bounded local capture and VAD",
        &[],
        true,
    ),
    command(
        "audio.target.set",
        "Set peer loopback target",
        &[("value", Text("available audio.target option value"))],
        false,
    ),
    command("audio.retry", "Retry lost peer process target", &[], false),
    command(
        "settings.apply",
        "Apply focused typed settings changes",
        &[(
            "changes",
            Text("object of settings_fields to typed values (or direct typed fields)"),
        )],
        false,
    ),
    command(
        "presets.save",
        "Save or replace a preset with the current or an edited configuration",
        &[
            ("slot", Text("integer slot 1..3")),
            (
                "configuration",
                Text("optional complete preset configuration; default is the current one"),
            ),
            (
                "slot_revision",
                Text("optional nonnegative revision from presets.inspect"),
            ),
        ],
        false,
    ),
    command(
        "presets.rename",
        "Rename a stable preset slot",
        &[
            ("slot", Text("integer slot 1..3")),
            ("alias", Text("short unique alias")),
            (
                "slot_revision",
                Text("optional nonnegative revision from presets.inspect"),
            ),
        ],
        false,
    ),
    command(
        "presets.apply",
        "Preflight and apply a saved configuration",
        &[
            (
                "selector",
                Text("integer slot 1..3 or exact normalized alias"),
            ),
            (
                "slot_revision",
                Text("optional nonnegative revision from presets.inspect"),
            ),
        ],
        false,
    ),
    command(
        "provider.apply",
        "Apply self and peer STT changes together",
        &[
            ("channel", OneOf(&["self", "peer", "both"])),
            ("provider", Text("settings.choices stt_providers")),
            ("self", Text("optional settings.choices stt_providers")),
            ("peer", Text("optional settings.choices stt_providers")),
        ],
        false,
    ),
    command(
        "models.install",
        "Install or repair selected CPU/GPU ASR assets",
        &[
            ("backend", Text("cpu or gpu (default gpu)")),
            (
                "model_ids",
                Text(
                    "optional list of backend-compatible models.status IDs; empty means backend default",
                ),
            ),
        ],
        true,
    ),
    command(
        "models.prepare",
        "Inspect CPU or GPU model readiness and integrity",
        &[
            ("backend", Text("cpu or gpu (default cpu)")),
            ("verify_checksums", Text("optional boolean (default false)")),
        ],
        false,
    ),
    command(
        "models.cancel",
        "Cancel an active CPU/GPU model installation or one model download",
        &[
            ("backend", Text("cpu or gpu (optional; default gpu)")),
            (
                "model_id",
                Text("optional models.status assets ID; cancels that model's download instead"),
            ),
        ],
        false,
    ),
    command(
        "models.download",
        "Download or repair an ASR model, translation model, or reading dictionary",
        &[
            ("model_id", Text("models.status assets ID")),
            (
                "source",
                Text(
                    "auto (default); ASR and translation models also accept huggingface, modelscope or hf-mirror",
                ),
            ),
        ],
        false,
    ),
    command(
        "models.import",
        "Import one Gemma model from a folder with the pinned files",
        &[
            ("model_id", Text("importable models.status assets ID")),
            (
                "directory",
                Text("folder that contains the model's required_files"),
            ),
        ],
        false,
    ),
    command(
        "models.delete",
        "Delete one installed local model",
        &[("model_id", Text("models.status assets ID"))],
        false,
    ),
    command(
        "gemma.prepare",
        "Prepare managed local Gemma model assets",
        &[],
        true,
    ),
    command(
        "gemma.cancel",
        "Cancel managed local Gemma preparation",
        &[],
        false,
    ),
    command(
        "models.retry",
        "Retry GPU activation after installation",
        &[("backend", Text("gpu (optional; default gpu)"))],
        false,
    ),
    command("gpu.discover", "Discover available GPU devices", &[], false),
    command(
        "secrets.set",
        "Store provider credential (value never returned)",
        &[
            ("name", Text("declared secrets.presence key")),
            ("value", Text("non-empty secret (stdin/hidden input only)")),
        ],
        false,
    ),
    command(
        "secrets.delete",
        "Delete provider credential",
        &[("name", Text("declared secrets.presence key"))],
        false,
    ),
    command(
        "secrets.verify",
        "Verify provider credential separately from storage",
        &[
            ("name", Text("secret key")),
            ("value", Text("non-empty secret (stdin/hidden input only)")),
        ],
        false,
    ),
    command(
        "auth.login",
        "Authorize a QQ, Discord, OpenRouter, or ChatGPT account with explicit browser consent",
        &[
            (
                "provider",
                OneOf(&["qq", "discord", "openrouter", "chatgpt"]),
            ),
            ("qq_identity", Text("required non-empty string for QQ")),
            (
                "credential",
                Text("required non-empty secret for QQ (stdin/hidden input only)"),
            ),
            (
                "open_browser",
                Text("optional boolean, default false (OAuth only)"),
            ),
            (
                "key_only",
                Text(
                    "optional boolean, default false; keep the translation connection (OpenRouter only)",
                ),
            ),
        ],
        false,
    ),
    command(
        "auth.logout",
        "Remove locally stored account authorization (ChatGPT also requests remote revocation)",
        &[(
            "provider",
            OneOf(&["qq", "discord", "openrouter", "chatgpt"]),
        )],
        false,
    ),
    command(
        "overlay.set",
        "Set overlay enabled state",
        &[("enabled", Text("boolean"))],
        false,
    ),
    command(
        "overlay.lock",
        "Lock/unlock desktop caption positioning",
        &[("locked", Text("boolean"))],
        false,
    ),
    command(
        "overlay.size",
        "Select desktop overlay size",
        &[("preset", Text("settings.choices overlay size"))],
        false,
    ),
    command(
        "overlay.position.reset",
        "Reset desktop overlay position",
        &[],
        false,
    ),
    command(
        "photo.test_coordinates",
        "Calibrate automatic coordinates on the custom photo server using synthetic text",
        &[],
        false,
    ),
    command(
        "overlay.calibrate",
        "Begin, change, apply or cancel overlay calibration",
        &[
            ("action", OneOf(&["begin", "change", "apply", "cancel"])),
            (
                "field",
                Text(
                    "required for change: anchor, offset_x, offset_y, distance, text_scale, background_alpha",
                ),
            ),
            (
                "value",
                Text("required for change; type/range depends on field"),
            ),
        ],
        false,
    ),
    command(
        "osc.discovery.retry",
        "Refresh or recover automatic OSC discovery without changing settings",
        &[],
        false,
    ),
    command(
        "accounts.managed.refresh",
        "Re-read the managed credential's allowance without a translation request",
        &[],
        false,
    ),
];

pub const QUERIES: [&str; 22] = [
    "accounts.status",
    "app.status",
    "audio.devices",
    "audio.processes",
    "audio.target",
    "auth.status",
    "capture.channels",
    "consent.peer_translation",
    "diagnostics.health",
    "diagnostics.history",
    "gpu.status",
    "models.status",
    "osc.status",
    "overlay.status",
    "photo.status",
    "presets.inspect",
    "providers.status",
    "secrets.presence",
    "settings.choices",
    "settings.current",
    "voice_input.interpret",
    "voice_input.status",
];

pub const TOPICS: [&str; 13] = [
    "operation",
    "voice_input",
    "settings",
    "auth",
    "capture",
    "transcript",
    "translation",
    "caption_shown",
    "osc_sent",
    "session_state_changed",
    "error",
    "logs",
    "gap",
];

pub const SECRETS: [&str; 12] = [
    "openrouter_api_key",
    "openai_api_key",
    "deepseek_api_key",
    "deepgram_api_key",
    "gemini_api_key",
    "elevenlabs_scribe_api_key",
    "soniox_api_key",
    "local_llm_api_key",
    "photo_api_key",
    "custom_stt_api_key",
    "alibaba_api_key_beijing",
    "alibaba_api_key_singapore",
];

impl Accepted {
    pub(crate) fn to_json(&self) -> Value {
        match self {
            Text(text) => json!(text),
            OneOf(values) => json!(values),
        }
    }
}

pub(crate) fn accepted(command: &str, argument: &str) -> Value {
    COMMANDS
        .iter()
        .filter(|known| known.name == command)
        .flat_map(|known| known.arguments)
        .find(|(name, _)| *name == argument)
        .map_or(Value::Null, |(_, accepted)| accepted.to_json())
}

pub fn secret_names<'a>(
    extension_secrets: impl IntoIterator<Item = &'a str>,
) -> impl Iterator<Item = &'a str> {
    SECRETS.into_iter().chain(extension_secrets)
}

pub fn capabilities<'a>(
    instance: &str,
    extension_secrets: impl IntoIterator<Item = &'a str>,
) -> Value {
    let commands: Map<String, Value> = COMMANDS
        .iter()
        .map(|command| {
            let arguments: Map<String, Value> = command
                .arguments
                .iter()
                .map(|(name, accepted)| ((*name).to_owned(), accepted.to_json()))
                .collect();
            let described = json!({
                "description": command.description,
                "arguments": arguments,
                "cancellable": command.cancellable,
            });
            (command.name.to_owned(), described)
        })
        .collect();
    json!({
        "version": 1,
        "instance_id": instance,
        "commands": commands,
        "queries": QUERIES,
        "query_arguments": {
            "voice_input.interpret": {
                "transcript": "private finalized transcript, 1..512 characters",
            },
            "presets.inspect": {
                "include_configuration": "optional boolean; include local configuration",
            },
            "diagnostics.history": {
                "operation_id": "optional operation identity",
                "diagnostic_id": "optional failure identity",
                "instance_id": "optional originating host identity",
                "after": "optional nonnegative diagnostic sequence",
                "limit": "integer 1..100, default 50",
            },
            "diagnostics.health": {},
            "photo.status": {
                "refresh": "optional boolean; true re-reads today's managed photo allowance",
            },
        },
        "settings_fields": fields::names(),
        "secret_keys": secret_names(extension_secrets).collect::<Vec<_>>(),
        "topics": TOPICS,
    })
}
