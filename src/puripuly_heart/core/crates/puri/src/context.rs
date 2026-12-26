use std::collections::BTreeMap;

use puripuly_messages::Map;
use serde_json::{Value, json};

use crate::fields::{self, Catalog, Field, Kind, Words, written};
use crate::project::{self, at, pick};
use crate::{privacy, provider};

pub(crate) const MODULES: [&str; 8] = [
    "core",
    "audio",
    "recognition",
    "translation",
    "accounts",
    "languages",
    "output",
    "general",
];
pub(crate) const DESCRIPTIONS: [(&str, &str); 7] = [
    (
        "audio",
        "Microphone, loopback, audio devices, host APIs and voice activity detection.",
    ),
    (
        "recognition",
        "Speech recognition providers, quality, cloud allowances, GPU choice, vocabulary and recognition key readiness.",
    ),
    (
        "translation",
        "Translation models, connections, speed, GPU choice, custom routes, prompts and translation key readiness.",
    ),
    (
        "accounts",
        "ChatGPT subscription/sign-in and managed QQ/Discord account readiness, usage and account actions.",
    ),
    (
        "languages",
        "Self and Peer source/target languages, secondary translation and automatic language detection.",
    ),
    (
        "output",
        "Captions, desktop/VR overlays, VRChat chatbox, OSC connection and microphone mute synchronization.",
    ),
    (
        "general",
        "App UI language, clipboard, anonymous usage-data settings, and VR photo translation settings and availability.",
    ),
];
pub(crate) const TOPICS: [&str; 9] = [
    "accounts",
    "audio",
    "diagnostics",
    "general",
    "languages",
    "output",
    "overview",
    "recognition",
    "translation",
];
const FIELDS: [(&str, &[&str]); 6] = [
    (
        "audio",
        &[
            "audio.input_host_api",
            "audio.input_device",
            "audio.output_device",
            "self_vad.speech_threshold",
            "peer_vad.speech_threshold",
            "peer_vad.hangover_ms",
            "peer_vad.pre_roll_ms",
        ],
    ),
    (
        "recognition",
        &[
            "stt.provider",
            "peer_stt.provider",
            "stt.cloud_free_tier_providers",
            "stt.elevenlabs_scribe.enable_speaker_diarization",
            "stt.soniox.enable_speaker_diarization",
            "stt.gpu_device_id",
            "stt.custom.endpoint",
            "stt.custom.model",
            "stt.custom.realtime_profile",
            "stt.custom.extra_json",
            "custom_vocabulary",
        ],
    ),
    (
        "translation",
        &[
            "translation.model",
            "translation.self_voice_route",
            "translation.peer_voice_route",
            "translation.connection",
            "translation.connection_history",
            "translation.previous_llm_model",
            "translation.gpu_device_id",
            "translation.http_extension_id",
            "translation.qwen.region",
            "translation.qwen.beijing.api_host",
            "translation.qwen.singapore.api_host",
            "local_llm.base_url",
            "local_llm.model",
            "local_llm.extra_body_json",
            "prompts.system_prompt_override",
            "prompts.value",
        ],
    ),
    (
        "languages",
        &[
            "languages.source",
            "languages.secondary_source",
            "languages.target",
            "languages.secondary_target",
            "languages.peer_source",
            "languages.peer_target",
            "languages.peer_source_mode",
            "peer_expected_languages",
        ],
    ),
    (
        "output",
        &[
            "overlay.target",
            "overlay.translation.enabled",
            "overlay.peer_original.enabled",
            "overlay.vr_compatibility_mode",
            "overlay.background_alpha",
            "overlay.swap_caption_languages",
            "overlay.desktop_size",
            "readings.japanese_furigana",
            "readings.korean_romanization",
            "readings.mandarin_pinyin",
            "osc.connection",
            "chatbox.source.enabled",
            "chatbox.source.format",
            "chatbox.activation_notice.enabled",
            "vrc_mic_intercept.enabled",
        ],
    ),
    (
        "general",
        &[
            "locale",
            "clipboard.enabled",
            "telemetry.enabled",
            "photo.enabled",
            "photo.route",
            "photo.base_url",
            "photo.model",
            "photo.extra_body_json",
            "photo.coordinates",
            "photo.delete_translated",
        ],
    ),
];
const KEYS: [(&str, &[&str]); 2] = [
    (
        "recognition",
        &[
            "deepgram_api_key",
            "gemini_api_key",
            "elevenlabs_scribe_api_key",
            "soniox_api_key",
            "custom_stt_api_key",
            "alibaba_api_key_beijing",
            "alibaba_api_key_singapore",
        ],
    ),
    (
        "translation",
        &[
            "openrouter_api_key",
            "openai_api_key",
            "deepseek_api_key",
            "local_llm_api_key",
            "alibaba_api_key_beijing",
            "alibaba_api_key_singapore",
        ],
    ),
];
pub(crate) const SECRETS: [&str; 12] = [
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
pub(crate) const COVERAGE: [&str; 8] = [
    "instance_id",
    "lookup",
    "oldest_sequence",
    "latest_sequence",
    "next_after",
    "gap",
    "evicted_records",
    "truncated",
];

pub(crate) const QUERIES: [&str; 9] = [
    "accounts.status",
    "app.status",
    "settings.current",
    "settings.choices",
    "secrets.presence",
    "audio.devices",
    "overlay.status",
    "osc.status",
    "photo.status",
];

pub(crate) type Modules = Vec<&'static str>;

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Look {
    pub topic: &'static str,
    pub diagnostic_id: Option<String>,
    pub operation_id: Option<String>,
    pub after: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Seen {
    pub at: String,
    pub monotonic: f64,
    pub answers: BTreeMap<&'static str, Map>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Around {
    pub activity: Value,
    pub actions: Vec<Value>,
    pub operations: Vec<Value>,
    pub confirmation: Value,
    pub reports: Vec<Value>,
    pub exhausted: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Known {
    pub revision: Option<u64>,
    pub settings: Map,
}

pub(crate) fn ordered<'a>(modules: impl IntoIterator<Item = &'a str>) -> Modules {
    let chosen: Vec<&str> = modules.into_iter().collect();
    let known = |module: &&str| *module == "core" || chosen.contains(module);
    MODULES.into_iter().filter(known).collect()
}

pub(crate) fn about_topic(topic: &str) -> Modules {
    match topic {
        "overview" => MODULES.to_vec(),
        topic => ordered([topic]),
    }
}

pub(crate) fn about_provider(id: &str) -> Modules {
    match provider::find(id) {
        Some(provider) => ordered(
            KEYS.iter()
                .filter(|(_, keys)| keys.contains(&provider.secret))
                .map(|(module, _)| *module),
        ),
        None => MODULES.to_vec(),
    }
}

pub(crate) fn about_card(card: &Value) -> Modules {
    match at(card, "command").as_str() {
        Some("auth.logout") => return ordered(["translation", "accounts"]),
        Some("overlay.position.reset") => return ordered(["output"]),
        Some("secrets.delete") => {
            let name = at(at(card, "arguments"), "name").as_str();
            let name = name.unwrap_or_default();
            let holding: Vec<_> = KEYS
                .iter()
                .filter(|(_, keys)| keys.contains(&name))
                .map(|(module, _)| *module)
                .collect();
            if holding.is_empty() {
                return MODULES.to_vec();
            }
            return ordered(holding);
        }
        _ => {}
    }
    let mut names = Vec::new();
    for (name, given) in at(card, "changes").as_object().into_iter().flatten() {
        match given {
            Value::Object(group) if name == "languages" => {
                names.extend(group.keys().map(|name| format!("languages.{name}")));
            }
            _ => names.push(name.clone()),
        }
    }
    let home = |name: &String| {
        let mut homes = FIELDS.iter();
        homes.find(|(_, fields)| fields.contains(&name.as_str()))
    };
    let homes: Option<Vec<_>> = names
        .iter()
        .map(|name| home(name).map(|(module, _)| *module))
        .collect();
    match homes {
        Some(homes) if !homes.is_empty() => ordered(homes),
        _ => MODULES.to_vec(),
    }
}

impl Look {
    pub fn about(topic: &'static str) -> Self {
        Self {
            topic,
            ..Self::default()
        }
    }

    pub fn wants(&self, query: &str) -> bool {
        let modules = about_topic(self.topic);
        let about = |names: &[&str]| names.iter().any(|name| modules.contains(name));
        match query {
            "app.status" | "settings.current" | "diagnostics" => true,
            "settings.choices" => about(&[
                "audio",
                "recognition",
                "translation",
                "languages",
                "output",
                "general",
            ]),
            "audio.devices" => about(&["audio"]),
            "secrets.presence" => about(&["recognition", "translation"]),
            "accounts.status" => about(&["translation", "accounts"]),
            "overlay.status" | "osc.status" => about(&["output"]),
            "photo.status" => about(&["general"]),
            _ => false,
        }
    }

    pub fn filters(&self) -> Map {
        let mut filters = Map::new();
        if self.topic == "diagnostics" {
            if let Some(id) = &self.diagnostic_id {
                filters.insert("diagnostic_id".into(), id.as_str().into());
            }
            if let Some(id) = &self.operation_id {
                filters.insert("operation_id".into(), id.as_str().into());
            }
            if let Some(after) = self.after {
                filters.insert("after".into(), after.into());
            }
        }
        filters
    }
}

impl Seen {
    fn answer(&self, name: &str) -> Option<&Map> {
        self.answers.get(name)
    }

    fn missing(&self, look: &Look) -> Vec<&'static str> {
        let missed = |name: &&str| look.wants(name) && !self.answers.contains_key(*name);
        let mut missing: Vec<_> = QUERIES.into_iter().filter(missed).collect();
        for name in ["diagnostics.health", "diagnostics.history"] {
            if !self.answers.contains_key(name) {
                missing.push(name);
            }
        }
        missing
    }

    pub fn known(&self) -> Option<Known> {
        let current = self.answer("settings.current")?;
        Some(Known {
            revision: current.get("revision").and_then(Value::as_u64),
            settings: settings(current),
        })
    }

    fn accounts(&self) -> Value {
        project::accounts(&self.answer("accounts.status").cloned().into())
    }
}

fn only(given: &Value, names: &[&str]) -> Map {
    let named = |name: &&str| Some(((*name).to_owned(), given.get(*name)?.clone()));
    names.iter().filter_map(named).collect()
}

pub(crate) fn settings(current: &Map) -> Map {
    let intent = current
        .get("settings")
        .map_or(&Value::Null, |settings| at(settings, "intent"));
    let osc = at(intent, "osc");
    fields::readable()
        .map(|field| {
            let given = match field.name {
                "osc.connection" => json!({
                    "mode": at(osc, "connection_mode"),
                    "send_port": at(osc, "send_port"),
                    "receive_port": at(osc, "receive_port"),
                }),
                _ => match field.path.split('.').fold(intent, at) {
                    Value::String(text) => privacy::label(text).into(),
                    given => given.clone(),
                },
            };
            (field.name.to_owned(), given)
        })
        .collect()
}

pub(crate) fn after_change(current: &Map) -> Value {
    let given = current.get("private_presence").and_then(Value::as_object);
    let private = |name: &str| fields::find(name).is_some_and(Field::private);
    let presence: Map = given
        .into_iter()
        .flatten()
        .filter(|(name, given)| private(name) && given.is_boolean())
        .map(|(name, given)| (name.clone(), given.clone()))
        .collect();
    json!({
        "revision": current.get("revision"),
        "settings": settings(current),
        "private_presence": presence,
    })
}

pub(crate) fn model_context(
    look: &Look,
    modules: &[&'static str],
    seen: &Seen,
    around: &Around,
    words: &Words,
) -> Map {
    let mut result = Map::new();
    result.insert("observed_at".into(), seen.at.as_str().into());
    result.insert("observed_monotonic".into(), seen.monotonic.into());
    result.insert("modules".into(), json!(modules));
    let missing = seen.missing(look);
    result.insert("missing".into(), json!(missing));
    if look.topic == "diagnostics" {
        result.insert("modules".into(), json!([]));
        result.insert("view".into(), "diagnostics".into());
        result.insert("diagnostics".into(), diagnostics(look, seen));
        return result;
    }
    let mut catalogs = Map::new();
    let catalog = seen.answer("settings.choices").map(Catalog::new);
    for module in modules {
        let about = Module {
            name: module,
            seen,
            words,
            catalog: catalog.as_ref(),
        };
        let shown = match *module {
            "core" => core(look, seen, around),
            "accounts" => about.accounts(),
            _ => {
                let (shown, described) = about.settings();
                if !described.is_empty() {
                    catalogs.insert((*module).into(), described.into());
                }
                about.more(shown)
            }
        };
        result.insert((*module).into(), shown);
    }
    if !catalogs.is_empty() {
        result.insert("catalogs".into(), catalogs.into());
    }
    result
}

fn core(look: &Look, seen: &Seen, around: &Around) -> Value {
    let headers = |items: &[Value]| items.iter().map(header).collect::<Vec<_>>();
    let app = seen.answer("app.status").cloned().map(Value::from);
    let shown = app.as_ref().map(|app| {
        let names = [
            "translation_enabled",
            "translation_runtime_ready",
            "overlay_target",
            "stopping",
        ];
        pick(app, &names)
    });
    let channels = app.as_ref().map(|app| {
        let channels = at(app, "channels");
        json!({
            "self": project::channel(at(channels, "self")),
            "peer": project::channel(at(channels, "peer")),
        })
    });
    json!({
        "revision": seen.answer("settings.current").and_then(|current| current.get("revision")),
        "app": shown,
        "channels": channels,
        "activity": around.activity,
        "recent_actions": headers(&around.actions),
        "operations": headers(&around.operations),
        "pending_confirmation": around.confirmation,
        "support_reports": around.reports,
        "puri_allowance": project::allowance(around.exhausted),
        "diagnostics": diagnostics(look, seen),
    })
}

struct Module<'a> {
    name: &'static str,
    seen: &'a Seen,
    words: &'a Words,
    catalog: Option<&'a Catalog>,
}

impl Module<'_> {
    fn accounts(&self) -> Value {
        let accounts = self.seen.accounts();
        let actions = provider::ACCOUNT_ACTIONS.iter().map(|action| action.id);
        json!({
            "chatgpt": accounts["chatgpt"],
            "managed": accounts["managed"],
            "actions": actions.collect::<Vec<_>>(),
        })
    }

    fn settings(&self) -> (Map, Map) {
        let named = FIELDS.iter().find(|(module, _)| *module == self.name);
        let current = self.seen.answer("settings.current");
        let values = current.map(settings);
        let mut result = Map::new();
        let (mut kept, mut private, mut open) = (Map::new(), Map::new(), Map::new());
        let mut groups = Map::new();
        let mut offered: Vec<(&str, Value)> = Vec::new();
        let mut shared: Vec<(&str, Value)> = Vec::new();
        for name in named.map_or(&[][..], |(_, fields)| fields) {
            let Some(field) = fields::find(name) else {
                continue;
            };
            let label = fields::spoken(self.words, &fields::label(self.words, name));
            let description = written(self.words, &field.description());
            let mut entry = Map::new();
            if description != label {
                entry.insert("description".into(), description.into());
            }
            entry.insert("label".into(), label.into());
            if field.private() {
                let presence = current
                    .and_then(|current| current.get("private_presence")?.get(name)?.as_bool());
                let presence = match presence {
                    Some(true) => "saved",
                    Some(false) => "empty",
                    None => "unknown",
                };
                private.insert((*name).into(), presence.into());
            } else if let Some(given) = values.as_ref().and_then(|values| values.get(*name)) {
                kept.insert((*name).into(), given.clone());
            }
            if field.kind == Kind::Milliseconds {
                entry.insert("unit".into(), "ms".into());
            }
            let choices = match self.catalog {
                Some(catalog) if catalog.knows(name) && !field.private() => {
                    catalog.offered(self.words, name)
                }
                _ => Value::Null,
            };
            if !choices.is_null() {
                let fixed = !field.kind.offers_what_is_there() && fixed(&choices);
                let mut choices = compact(&choices);
                if !fixed {
                    open.insert((*name).into(), choices);
                } else {
                    let named_as = match *name {
                        "peer_expected_languages" => "languages.source",
                        "stt.cloud_free_tier_providers" => "stt.provider",
                        _ => "",
                    };
                    let source = offered.iter().find(|(known, _)| *known == named_as);
                    if let Value::Object(choices) = &mut choices {
                        for (given, label) in choices.iter_mut() {
                            if let Some((_, source)) = source
                                && label == given.as_str()
                                && let Some(better) = source.get(given)
                            {
                                *label = better.clone();
                            }
                        }
                        if let Some(none) = choices.shift_remove("") {
                            entry.insert("empty_label".into(), none);
                        }
                    }
                    match shared.iter().find(|(_, known)| *known == choices) {
                        Some((first, _)) => {
                            entry.insert("options_from".into(), (*first).into());
                        }
                        None => {
                            entry.insert("options".into(), choices.clone());
                            shared.push((name, choices.clone()));
                        }
                    }
                    offered.push((name, choices));
                }
            }
            let section = written(self.words, &field.section());
            let group = groups.entry(section).or_insert_with(|| json!({}));
            group[*name] = entry.into();
        }
        result.insert("settings".into(), kept.into());
        for (name, given) in [("private", private), ("options", open)] {
            if !given.is_empty() {
                result.insert(name.into(), given.into());
            }
        }
        (result, groups)
    }

    fn more(&self, mut result: Map) -> Value {
        if let Some((_, names)) = KEYS.iter().find(|(module, _)| *module == self.name) {
            self.keys(&mut result, names);
        }
        if self.name == "translation" {
            let accounts = self.seen.accounts();
            let managed = [
                "provider",
                "selected",
                "credential_present",
                "trial",
                "budget",
            ];
            let chatgpt = ["signed_in", "sign_in_required", "in_progress"];
            result.insert(
                "managed".into(),
                only(&accounts["managed"], &managed).into(),
            );
            result.insert(
                "chatgpt".into(),
                only(&accounts["chatgpt"], &chatgpt).into(),
            );
        }
        if matches!(self.name, "translation" | "recognition") {
            let values = self.seen.answer("settings.current").map(settings);
            let given = |name: &str| values.as_ref().and_then(|values| values.get(name)).cloned();
            let named = [
                "languages.source",
                "languages.secondary_source",
                "languages.peer_source",
                "languages.peer_source_mode",
            ];
            let languages: Map = named
                .into_iter()
                .map(|name| (name.to_owned(), given(name).into()))
                .collect();
            result.insert("input_languages".into(), languages.into());
        }
        if self.name == "audio" {
            result.insert("devices".into(), devices(self.seen.answer("audio.devices")));
            if let Some(app) = self.seen.answer("app.status") {
                let test = app.get("audio_test").unwrap_or(&Value::Null);
                result.insert("audio_test".into(), project::audio_test(test));
            }
        }
        if self.name == "output" {
            let overlay = self.seen.answer("overlay.status").map(|overlay| {
                let overlay = Value::from(overlay.clone());
                let mut shown = project::overlay(at(&overlay, "output"));
                shown.extend(pick(&overlay, &["locked"]));
                shown
            });
            let osc = self.seen.answer("osc.status");
            let osc = osc.map(|osc| project::osc(osc.get("output").unwrap_or(&Value::Null)));
            result.insert("overlay".into(), json!(overlay));
            result.insert("osc".into(), json!(osc));
        }
        if self.name == "general"
            && let Some(photo) = self.seen.answer("photo.status")
        {
            let names = [
                "enabled",
                "route",
                "availability",
                "coordinates",
                "remaining",
                "allowance",
                "helium_remaining",
                "gemini_fallback",
            ];
            let photo = pick(&photo.clone().into(), &names);
            result.insert("photo".into(), photo.into());
        }
        result.into()
    }

    fn keys(&self, result: &mut Map, names: &[&str]) {
        if let Some(secrets) = self.seen.answer("secrets.presence") {
            let presence = secret_presence(secrets);
            result.insert("keys".into(), only(&presence.into(), names).into());
        }
        let current = self.seen.answer("settings.current");
        let checked = current.and_then(|current| {
            let state = current.get("settings")?.get("state")?;
            state.get("provider_verification")?.as_object()
        });
        let checked = provider::PROVIDERS.iter().filter_map(|provider| {
            let status = checked?.get(provider.id)?.get("status")?.as_str()?;
            let known = matches!(status, "verified" | "failed" | "skipped");
            (known && names.contains(&provider.secret))
                .then(|| (provider.id.to_owned(), Value::from(status)))
        });
        result.insert("verification".into(), checked.collect());
    }
}

pub(crate) fn secret_presence(answer: &Map) -> Map {
    let given = answer
        .get("effective_presence")
        .or_else(|| answer.get("presence"));
    let given = given.and_then(Value::as_object).into_iter().flatten();
    given
        .filter(|(name, given)| SECRETS.contains(&name.as_str()) && given.is_boolean())
        .map(|(name, given)| (name.clone(), given.clone()))
        .collect()
}

fn devices(answer: Option<&Map>) -> Value {
    let Some(answer) = answer.cloned().map(Value::from) else {
        return json!({ "availability": "query_failed", "host_apis": [], "microphones": [] });
    };
    let errors = at(&answer, "errors");
    let failed: Vec<_> = ["microphones", "loopback_outputs"]
        .into_iter()
        .filter(|part| errors.get(part).is_some())
        .collect();
    let list = |name: &str| at(&answer, name).as_array();
    let (hosts, microphones) = (list("host_apis"), list("microphones"));
    let availability = match () {
        () if failed.contains(&"microphones") => "unavailable",
        () if hosts.is_none() || microphones.is_none() => "unknown",
        () => "available",
    };
    let named = hosts.into_iter().flatten().take(32);
    let named = named.filter_map(|host| host.as_str().map(privacy::label));
    let heard = microphones.into_iter().flatten().take(64);
    let heard = heard.filter_map(|microphone| {
        let name = microphone.get("name")?.as_str()?;
        let host = microphone.get("host_api")?.as_str()?;
        let (shown, shown_host) = (privacy::label(name), privacy::label(host));
        Some(json!({
            "selected_host_api": *at(microphone, "selected_host_api") == true,
            "selectable": shown == name && shown_host == host,
            "input_device": shown,
            "input_host_api": shown_host,
        }))
    });
    json!({
        "availability": availability,
        "host_apis": named.collect::<Vec<_>>(),
        "microphones": heard.collect::<Vec<_>>(),
        "unavailable_components": failed,
        "truncated": hosts.is_some_and(|hosts| hosts.len() > 32)
            || microphones.is_some_and(|microphones| microphones.len() > 64),
    })
}

fn fixed(choices: &Value) -> bool {
    match choices {
        Value::Object(groups) => groups.values().all(fixed),
        Value::Array(items) => items.iter().all(|item| {
            item.as_object().is_some_and(|option| {
                let plain = |given: &Value| !given.is_array() && !given.is_object();
                option.get("value").is_some_and(plain)
                    && option.get("label").is_none_or(plain)
                    && option.len() == 1 + usize::from(option.contains_key("label"))
            })
        }),
        _ => false,
    }
}

fn compact(choices: &Value) -> Value {
    let items = match choices {
        Value::Object(groups) => {
            let each = groups
                .iter()
                .map(|(name, given)| (name.clone(), compact(given)));
            return each.collect();
        }
        Value::Array(items) => items,
        choices => return choices.clone(),
    };
    let named: Option<Map> = items
        .iter()
        .map(|item| {
            let option = item.as_object()?;
            let given = option.get("value")?.as_str()?;
            let extra = option.len() > 1 + usize::from(option.contains_key("label"));
            let label = option.get("label").unwrap_or(&option["value"]);
            (!extra).then(|| (given.to_owned(), label.clone()))
        })
        .collect();
    if let Some(named) = named
        && named.len() == items.len()
    {
        return named.into();
    }
    let each = items.iter().map(|item| match item {
        Value::Object(option) if option.contains_key("value") => option
            .iter()
            .filter(|(name, given)| *name != "label" || **given != option["value"])
            .map(|(name, given)| (name.clone(), given.clone()))
            .collect(),
        item => compact(item),
    });
    each.collect()
}

fn diagnostics(look: &Look, seen: &Seen) -> Value {
    let history = seen.answer("diagnostics.history");
    let health = seen.answer("diagnostics.health").cloned().map(Value::from);
    let health = health.unwrap_or_default();
    let filters = look.filters();
    let mut records: Vec<Value> = history
        .and_then(|history| history.get("records")?.as_array())
        .map(|records| records.iter().rev().cloned().collect())
        .unwrap_or_default();
    let mut result = Map::new();
    let coverage = history.cloned().map(Value::from).unwrap_or_default();
    let mut coverage = pick(&coverage, &COVERAGE[1..]);
    if !filters.is_empty() {
        coverage.insert("filters".into(), filters.clone().into());
    }
    if let Some(id) = look.diagnostic_id.as_deref().filter(|_| filters.is_empty()) {
        let found = seen.answer("diagnostics.requested");
        let mut first: Vec<Value> = found
            .and_then(|found| found.get("records")?.as_array().cloned())
            .unwrap_or_default();
        records.retain(|record| *at(record, "diagnostic_id") != id);
        first.append(&mut records);
        records = first;
        let lookup = match found {
            Some(found) => found.get("lookup").cloned().unwrap_or_default(),
            None => "query_failed".into(),
        };
        result.insert(
            "requested".into(),
            json!({ "diagnostic_id": id, "lookup": lookup }),
        );
    }
    records.truncate(10);
    result.insert("records".into(), records.into());
    result.insert("coverage".into(), coverage.into());
    let kept = |given: Option<&Value>| given.cloned().unwrap_or_else(|| "unknown".into());
    let availability = json!({
        "history": match history {
            Some(history) => kept(history.get("availability")),
            None => "query_failed".into(),
        },
        "health": match &health {
            Value::Object(whole) => kept(
                at(&health, "history")
                    .get("availability")
                    .or_else(|| whole.get("availability")),
            ),
            _ => "query_failed".into(),
        },
    });
    let retained = |given: &Value| *given == "retained_current_run";
    if !retained(&availability["history"]) || !retained(&availability["health"]) {
        result.insert("availability".into(), availability);
    }
    let mut issues = Map::new();
    for (part, name) in [
        ("history", "evicted_records"),
        ("history", "rejected_records"),
        ("history", "subscriber_delivery_failures"),
        ("history", "file_projection_failures"),
        ("file", "delivery_failures"),
        ("file", "dropped_records"),
    ] {
        let count = at(at(&health, part), name);
        if count.as_u64().is_some_and(|count| count > 0) {
            issues.insert(format!("{part}.{name}"), count.clone());
        }
    }
    let file = at(&health, "file");
    if *at(file, "writer_alive") == false {
        issues.insert("file.writer_alive".into(), false.into());
    }
    let written = at(file, "availability");
    if !written.is_null() && *written != "active" {
        issues.insert("file.availability".into(), written.clone());
    }
    if !issues.is_empty() {
        result.insert("health_issues".into(), issues.into());
    }
    result.into()
}

pub(crate) fn plain_evidence(given: &Value) -> Value {
    match given {
        Value::Object(given) => {
            let sampled = "observed_speech_probabilities";
            let mut result: Map = given
                .iter()
                .filter(|(name, _)| *name != sampled)
                .map(|(name, given)| (name.clone(), plain_evidence(given)))
                .collect();
            if given.contains_key(sampled) {
                result.insert("samples".into(), "omitted_from_model".into());
            }
            result.into()
        }
        Value::Array(items) => items.iter().map(plain_evidence).collect(),
        given => given.clone(),
    }
}

fn header(operation: &Value) -> Value {
    let result = at(operation, "result");
    let receipt = result.get("receipt").unwrap_or(at(operation, "receipt"));
    let mut header = project::receipt(result);
    header.extend(project::receipt(receipt));
    header.extend(only(operation, &["action_id", "tool", "phase", "changed"]));
    header.extend(only(result, &["status", "changes", "code", "error"]));
    let told = [
        "instance_id",
        "operation_id",
        "request_id",
        "status",
        "terminal",
        "revision",
        "diagnostic_id",
        "reason",
        "effect",
        "error",
        "saved",
        "runtime_ready",
        "settings_changed",
        "cleanup_complete",
        "cleanup_outcome",
        "diagnosis",
        "output",
        "recognition_result",
        "channel",
        "recognition_scope",
        "translation_result",
        "failure_category",
        "target_results",
        "target_languages",
        "turn_id",
        "configured_provider",
        "exercised_provider",
        "output_delivery",
        "display",
        "runtime_observation",
        "transaction",
    ];
    if let Value::Object(told) = plain_evidence(&only(receipt, &told).into()) {
        header.extend(told);
    }
    header.into()
}
