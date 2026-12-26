use std::collections::{BTreeSet, VecDeque};

use puripuly_messages::Map;
use puripuly_settings::{WASAPI_COMPATIBILITY, llm_provider};
use serde_json::{Value, json};

use crate::context::{Known, Seen, secret_presence};
use crate::fields::{self, Catalog, Kind, Words};
use crate::project::{self, at, text};
use crate::{provider, tools};

const MOST_AT_ONCE: usize = 2;
const PAIRS: [[&str; 2]; 3] = [
    ["translation.model", "translation.connection"],
    ["audio.input_host_api", "audio.input_device"],
    ["chatbox.source.enabled", "chatbox.source.format"],
];
const CREDENTIALED: [&str; 5] = [
    "stt.provider",
    "peer_stt.provider",
    "stt.cloud_free_tier_providers",
    "translation.model",
    "translation.connection",
];
const INTERRUPTS: [(&str, &[&str]); 2] = [
    (
        "self",
        &[
            "audio.input_host_api",
            "audio.input_device",
            "stt.provider",
            "stt.cloud_free_tier_providers",
            "self_vad.speech_threshold",
            "languages",
            "translation.model",
            "translation.connection",
        ],
    ),
    (
        "peer",
        &[
            "peer_stt.provider",
            "stt.cloud_free_tier_providers",
            "peer_vad.speech_threshold",
            "peer_vad.hangover_ms",
            "peer_vad.pre_roll_ms",
            "peer_expected_languages",
            "languages",
            "translation.model",
            "translation.connection",
        ],
    ),
];

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Card {
    pub id: String,
    pub revision: u64,
    pub draft: Draft,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Draft {
    pub command: Option<(&'static str, Map)>,
    pub changes: Map,
    pub previous: Map,
    pub effects: Vec<String>,
    pub route_effects: Vec<Value>,
    pub presentation: Map,
}

impl Card {
    pub fn to_model(&self) -> Value {
        let draft = &self.draft;
        let mut told = json!({
            "id": self.id,
            "revision": self.revision,
            "changes": draft.changes,
            "effects": draft.effects,
            "presentation": draft.presentation,
        });
        match &draft.command {
            Some((command, arguments)) => {
                told["command"] = (*command).into();
                told["arguments"] = arguments.clone().into();
            }
            None => told["route_effects"] = draft.route_effects.clone().into(),
        }
        told
    }
}

pub(crate) fn questions(changes: &Map) -> Vec<&'static str> {
    let about = |names: &[&str]| names.iter().any(|name| changes.contains_key(*name));
    let mut questions = vec!["settings.choices", "app.status"];
    if about(&PAIRS[1]) {
        questions.push("audio.devices");
    }
    if about(&CREDENTIALED) {
        questions.push("secrets.presence");
    }
    if about(&PAIRS[0]) {
        questions.push("accounts.status");
    }
    questions
}

pub(crate) fn drafts(
    action: &tools::Action,
    arguments: &Map,
    seen: &Seen,
    known: Option<&Known>,
    words: &Words,
) -> Result<(u64, VecDeque<Draft>), Value> {
    let answer = |name: &str| seen.answers.get(name);
    let Some(choices) = answer("settings.choices").cloned().map(Value::from) else {
        return Err(tools::rejected(
            "settings_unavailable",
            "Settings choices are unavailable.",
        ));
    };
    let Some(schema) = tools::settings_schema(&choices) else {
        return Err(tools::rejected(
            "settings_unavailable",
            "Settings choices are unavailable.",
        ));
    };
    let invalid = |explanation: &str| tools::rejected("invalid_arguments", explanation);
    if let Some(problem) = action.problem(arguments, &schema) {
        return Err(invalid(&action.wrong(&problem)));
    }
    let given = arguments.get("changes").and_then(Value::as_object);
    let mut changes = given.cloned().unwrap_or_default();
    let nothing = |given: &Value| given.as_object().is_some_and(Map::is_empty);
    if changes.is_empty() || changes.get("languages").is_some_and(nothing) {
        return Err(invalid("Provide at least one supported change."));
    }
    let Some((known, Some(revision))) = known.map(|known| (known, known.revision)) else {
        return Err(tools::rejected(
            "context_required",
            "Read current settings before changing them.",
        ));
    };
    let mut settings = known.settings.clone();
    if PAIRS[0].iter().any(|name| changes.contains_key(*name)) {
        for name in PAIRS[0] {
            let now = settings.get(name).cloned().unwrap_or_default();
            changes.entry(name).or_insert(now);
        }
        if !connects(&changes, &choices) {
            return Err(invalid(
                "unsupported translation model and connection combination",
            ));
        }
    }
    if PAIRS[1].iter().any(|name| changes.contains_key(*name)) {
        available_route(&changes, &choices, seen, &settings).map_err(invalid)?;
    }
    for (name, given) in &changes {
        let open = fields::find(name).is_some_and(|field| field.kind.offers_what_is_there());
        if open && !PAIRS[1].contains(&name.as_str()) && !offered(&choices, name, given) {
            return Err(invalid(
                "Requested setting choice is not currently available.",
            ));
        }
    }
    let circumstances = Circumstances {
        app: answer("app.status").cloned().unwrap_or_default().into(),
        secrets: answer("secrets.presence").map(secret_presence),
        accounts: answer("accounts.status")
            .map(|accounts| project::accounts(&accounts.clone().into())),
    };
    let catalog = Catalog::new(choices.as_object().unwrap_or(&Map::new()));
    let drafts = grouped(&changes).into_iter().map(|changes| {
        let previous: Map = changes
            .iter()
            .map(|(name, given)| {
                let before = match given {
                    Value::Object(group) if name == "languages" => group
                        .keys()
                        .map(|name| {
                            let before = settings.get(&format!("languages.{name}"));
                            (name.clone(), before.cloned().unwrap_or_default())
                        })
                        .collect(),
                    _ => settings.get(name).cloned().unwrap_or_default(),
                };
                (name.clone(), before)
            })
            .collect();
        let changed: BTreeSet<&str> = changes
            .iter()
            .filter(|(name, given)| previous.get(*name) != Some(*given))
            .map(|(name, _)| name.as_str())
            .collect();
        for (name, given) in &changes {
            match given {
                Value::Object(group) if name == "languages" => {
                    for (name, given) in group {
                        settings.insert(format!("languages.{name}"), given.clone());
                    }
                }
                given => {
                    settings.insert(name.clone(), given.clone());
                }
            }
        }
        let route_effects = circumstances.route_effects(&changed, &settings);
        let effects = circumstances.effects(&changed, &route_effects);
        let described = changes.keys().filter(|name| catalog.knows(name));
        let described = described
            .filter_map(|name| Some((name.clone(), catalog.describe(words, name)?)))
            .collect();
        Draft {
            command: None,
            changes,
            previous,
            effects,
            route_effects,
            presentation: described,
        }
    });
    Ok((revision, drafts.collect()))
}

fn connects(changes: &Map, choices: &Value) -> bool {
    let offered = &choices["choices"]["translation.connection"];
    let connections = offered.get(text(changes, "translation.model"));
    let connection = changes.get("translation.connection");
    connections
        .and_then(Value::as_array)
        .is_some_and(|connections| connection.is_some_and(|given| connections.contains(given)))
}

fn offered(choices: &Value, name: &str, given: &Value) -> bool {
    let options = choices["choices"].get(name).and_then(Value::as_array);
    options.into_iter().flatten().any(|option| match option {
        Value::Object(option) => {
            option.get("value") == Some(given) && option.get("available") != Some(&false.into())
        }
        option => option == given,
    })
}

fn available_route(
    changes: &Map,
    choices: &Value,
    seen: &Seen,
    settings: &Map,
) -> Result<(), &'static str> {
    let unknown = "Audio route enumeration unavailable.";
    let chosen = |name: &str| changes.get(name).or_else(|| settings.get(name));
    let hosts = choices["choices"].get(PAIRS[1][0]);
    let hosts = hosts.and_then(Value::as_array).ok_or(unknown)?;
    let host = chosen(PAIRS[1][0]).and_then(Value::as_str);
    let host = host.filter(|host| {
        let there =
            |option: &Value| *at(option, "value") == **host && *at(option, "available") == true;
        hosts.iter().any(there)
    });
    let host = match host
        .ok_or("Audio host API is not currently available.")?
        .trim()
    {
        WASAPI_COMPATIBILITY => "Windows WASAPI",
        host => host,
    };
    let devices = seen.answers.get("audio.devices");
    let devices = devices
        .and_then(|devices| devices.get("microphones")?.as_array())
        .ok_or(unknown)?;
    let device = chosen(PAIRS[1][1]).and_then(Value::as_str);
    let device = device.ok_or("Audio input device is unavailable.")?;
    let there = |found: &Value| {
        *at(found, "name") == device && (host.is_empty() || *at(found, "host_api") == host)
    };
    if device.is_empty() || devices.iter().any(there) {
        return Ok(());
    }
    Err("Audio input device is not available for the requested host API.")
}

fn grouped(changes: &Map) -> Vec<Map> {
    let mut blocks: Vec<Map> = Vec::new();
    let mut done: Vec<&str> = Vec::new();
    for (name, given) in changes {
        if done.contains(&name.as_str()) {
            continue;
        }
        let pair = PAIRS.iter().find(|pair| pair.contains(&name.as_str()));
        match (pair, given) {
            (Some(pair), _) => {
                let both = pair
                    .iter()
                    .filter_map(|name| Some(((*name).to_owned(), changes.get(*name)?.clone())));
                blocks.push(both.collect());
                done.extend(pair);
            }
            (None, Value::Object(group)) if name == "languages" => {
                let spoken = ["source", "secondary_source"];
                let both = spoken.iter().all(|name| group.contains_key(*name));
                let together = |name: &str| both && spoken.contains(&name);
                let mut language = |names: Map| {
                    blocks.push(Map::from_iter([("languages".to_owned(), names.into())]));
                };
                if both {
                    let both = spoken
                        .iter()
                        .map(|name| ((*name).to_owned(), group[*name].clone()));
                    language(both.collect());
                }
                for (name, given) in group.iter().filter(|(name, _)| !together(name)) {
                    language(Map::from_iter([(name.clone(), given.clone())]));
                }
            }
            (None, given) => blocks.push(Map::from_iter([(name.clone(), given.clone())])),
        }
    }
    let mut groups: Vec<Map> = Vec::new();
    let mut count = MOST_AT_ONCE;
    for block in blocks {
        let width = match block.get("languages") {
            Some(Value::Object(languages)) => languages.len(),
            _ => 1,
        };
        if count + width > MOST_AT_ONCE || groups.is_empty() {
            groups.push(Map::new());
            count = 0;
        }
        count += width;
        let Some(group) = groups.last_mut() else {
            continue;
        };
        for (name, given) in block {
            match (group.get_mut(&name), given) {
                (Some(Value::Object(languages)), Value::Object(more)) => languages.extend(more),
                (_, given) => {
                    group.insert(name, given);
                }
            }
        }
    }
    groups
}

struct Circumstances {
    app: Value,
    secrets: Option<Map>,
    accounts: Option<Value>,
}

fn readiness<'a>(present: impl IntoIterator<Item = Option<&'a Value>>) -> &'static str {
    let present: Vec<_> = present
        .into_iter()
        .map(|given| given.and_then(Value::as_bool))
        .collect();
    if present.contains(&Some(true)) {
        "present"
    } else if !present.is_empty() && present.iter().all(|given| *given == Some(false)) {
        "absent"
    } else {
        "unknown"
    }
}

fn recognition_secret(provider: &str) -> Option<&'static str> {
    let id = match provider {
        "gemini_transcribe" => "gemini",
        "deepgram" | "elevenlabs_scribe" | "soniox" => provider,
        _ => return None,
    };
    provider::find(id).map(|provider| provider.secret)
}

fn regional_secret(settings: &Map) -> Option<&'static str> {
    match text(settings, "translation.qwen.region") {
        "beijing" => Some("alibaba_api_key_beijing"),
        "singapore" => Some("alibaba_api_key_singapore"),
        _ => None,
    }
}

fn translator(model: &str, connection: &str) -> String {
    if connection == "custom_http" {
        return connection.to_owned();
    }
    let service = llm_provider(&model.into(), &connection.into());
    service.map_or_else(String::new, |service| service.as_str().to_owned())
}

fn cost(fact: &mut Value, cost: &str, requirement: &str, readiness: &str) {
    fact["cost"] = cost.into();
    fact["credential_requirement"] = requirement.into();
    fact["credential_readiness"] = readiness.into();
}

impl Circumstances {
    fn secret(&self, name: Option<&str>) -> &'static str {
        let given = name.map(|name| self.secrets.as_ref()?.get(name));
        readiness(given)
    }

    fn route_effects(&self, changed: &BTreeSet<&str>, settings: &Map) -> Vec<Value> {
        let mut effects = Vec::new();
        for (name, scope) in [
            ("stt.provider", "self_recognition"),
            ("peer_stt.provider", "peer_recognition"),
        ] {
            let provider = text(settings, name);
            let members_changed = changed.contains("stt.cloud_free_tier_providers");
            if !changed.contains(name) && !(members_changed && provider == "rolling_free") {
                continue;
            }
            let mut fact = json!({ "scope": scope, "provider": provider });
            let secret = match provider {
                "qwen_audio" => regional_secret(settings),
                provider => recognition_secret(provider),
            };
            if provider == "rolling_free" {
                let members = settings.get("stt.cloud_free_tier_providers");
                let members = members.and_then(Value::as_array).into_iter().flatten();
                let keys = members.filter_map(|member| recognition_secret(member.as_str()?));
                let present = keys.map(|name| self.secrets.as_ref()?.get(name));
                let ready = readiness(present);
                cost(&mut fact, "free_tier_eligible", "any_free_tier_key", ready);
            } else if secret.is_some() || provider == "qwen_audio" {
                let allowance = provider::allowance(provider);
                let kind = match allowance {
                    Some(_) => "free_credit_or_allowance",
                    None => "provider_billed",
                };
                cost(&mut fact, kind, "api_key", self.secret(secret));
                if let Some(allowance) = allowance {
                    fact["allowance_kind"] = allowance.into();
                    fact["allowance_remaining"] = Value::Null;
                }
            } else {
                let custom = provider.starts_with("custom");
                let kind = if custom { "custom" } else { "local" };
                cost(&mut fact, kind, "none", "not_required");
            }
            effects.push(fact);
        }
        if PAIRS[0].iter().any(|name| changed.contains(name)) {
            effects.push(self.translation_effect(settings));
        }
        effects
    }

    fn translation_effect(&self, settings: &Map) -> Value {
        let [model, connection] = PAIRS[0].map(|name| text(settings, name));
        let provider = translator(model, connection);
        let mut fact = json!({
            "scope": "translation",
            "provider": provider,
            "connection": connection,
        });
        let account = |name: &str| at(self.accounts.as_ref().unwrap_or(&Value::Null), name);
        match connection {
            "managed" | "managed_china" => {
                let managed = account("managed");
                let owner = match connection {
                    "managed_china" => "qq",
                    _ => "discord",
                };
                let own = *at(managed, "provider") == owner;
                let present = own.then(|| at(managed, "credential_present"));
                let ready = readiness([present]);
                cost(&mut fact, "managed_budget", "managed_account", ready);
                if own {
                    fact["budget"] = at(managed, "budget").clone();
                }
            }
            "chatgpt" => {
                let chatgpt = account("chatgpt");
                let signed_out = Value::Bool(false);
                let present = match *at(chatgpt, "sign_in_required") == true {
                    true => &signed_out,
                    false => at(chatgpt, "signed_in"),
                };
                let ready = readiness([Some(present)]);
                cost(&mut fact, "subscription", "chatgpt_account", ready);
            }
            "openrouter" | "openrouter_korea" | "official_byok" => {
                let secret = match provider.as_str() {
                    "qwen" => regional_secret(settings),
                    provider => provider::find(provider).map(|provider| provider.secret),
                };
                cost(&mut fact, "provider_billed", "api_key", self.secret(secret));
            }
            connection => {
                let kind = match connection {
                    "public_api" => "public",
                    "custom_http" => "custom",
                    _ => "local",
                };
                cost(&mut fact, kind, "none", "not_required");
            }
        }
        fact
    }

    fn effects(&self, changed: &BTreeSet<&str>, routes: &[Value]) -> Vec<String> {
        let mut effects: Vec<String> = Vec::new();
        let mut add = |effect: String| {
            if !effects.contains(&effect) {
                effects.push(effect);
            }
        };
        for route in routes {
            let given = |name: &str| at(route, name).as_str().unwrap_or_default();
            let label = match given("scope") {
                "self_recognition" => "Self recognition",
                "peer_recognition" => "Peer recognition",
                _ => "Translation",
            };
            match given("cost") {
                "provider_billed" => add(format!(
                    "{label} switches to a paid service billed by the provider or prepaid balance."
                )),
                "free_credit_or_allowance" if given("provider") != "gemini_transcribe" => {
                    add(format!(
                        "{label} offers free credit or allowance; usage can be billed on a paid account."
                    ));
                }
                "managed_budget" => add(
                    "Translation uses the managed account's entitlement and budget.".to_owned(),
                ),
                "subscription" => add(
                    "Translation uses the ChatGPT subscription's limits, not managed budget or API balance."
                        .to_owned(),
                ),
                _ => {}
            }
            match given("credential_readiness") {
                "absent" => {
                    let credential = match given("credential_requirement") {
                        "any_free_tier_key" => "an eligible free-tier key",
                        "managed_account" | "chatgpt_account" => "account authorization",
                        _ => "a provider key",
                    };
                    add(format!(
                        "{label} cannot start until {credential} is available."
                    ));
                }
                "unknown" => add(format!(
                    "{label} credential readiness is unknown; availability has not been confirmed."
                )),
                _ => {}
            }
        }
        for (channel, names) in INTERRUPTS {
            let state = at(at(&self.app, "channels"), channel);
            let capture = at(state, "capture");
            let on = ["effective_active", "desired_active"];
            let active = on
                .iter()
                .any(|name| *at(state, name) == true || *at(capture, name) == true);
            let unseen = state.as_object().is_none_or(Map::is_empty);
            if (active || unseen) && names.iter().any(|name| changed.contains(name)) {
                add(format!("This change may interrupt {channel} recognition."));
            }
        }
        let translating = self.app.get("translation_enabled");
        let about = ["languages", "translation.model", "translation.connection"];
        if translating.is_none_or(|given| *given == true)
            && about.iter().any(|name| changed.contains(name))
        {
            add("This change may interrupt active translation.".to_owned());
        }
        effects
    }
}

pub(crate) fn command_question(command: &str, arguments: &Map) -> Option<&'static str> {
    match command {
        "secrets.delete" => Some("secrets.presence"),
        "auth.logout" if text(arguments, "provider") == "openrouter" => Some("secrets.presence"),
        "auth.logout" => Some("accounts.status"),
        _ => None,
    }
}

pub(crate) fn command_draft(
    command: &'static str,
    arguments: Map,
    seen: &Seen,
) -> Result<(u64, Draft), Value> {
    let unavailable = || json!({ "status": "unavailable", "code": "settings_unavailable" });
    let revision = seen.known().and_then(|known| known.revision);
    let revision = revision.ok_or_else(unavailable)?;
    let answer = match command_question(command, &arguments) {
        Some(question) => Some(seen.answers.get(question).ok_or_else(unavailable)?),
        None => None,
    };
    let provider = text(&arguments, "provider");
    let before = match (command, provider) {
        ("auth.logout", "chatgpt" | "qq" | "discord") => {
            let accounts = project::accounts(&answer.cloned().into());
            let managed = &accounts["managed"];
            match provider {
                "chatgpt" => accounts["chatgpt"]["signed_in"].clone(),
                provider if managed["provider"] == provider => {
                    managed["credential_present"].clone()
                }
                _ => Value::Null,
            }
        }
        (command, _) => {
            let name = match command {
                "secrets.delete" => text(&arguments, "name"),
                _ => "openrouter_api_key",
            };
            let present = answer.map(secret_presence);
            present
                .and_then(|present| present.get(name).cloned())
                .unwrap_or_default()
        }
    };
    let (field, after, effect) = match command {
        "secrets.delete" => (
            format!("secrets.{}", text(&arguments, "name")),
            Value::from(false),
            "Removes only the locally stored credential; the provider-side key is not revoked.",
        ),
        "auth.logout" => (
            format!("accounts.{provider}"),
            Value::from(false),
            "Removes this app's stored authorization; only ChatGPT also requests remote revocation.",
        ),
        _ => (
            "overlay.desktop_position".to_owned(),
            Value::from("default"),
            "Clears the saved desktop caption position and unlocks the window.",
        ),
    };
    if before == after {
        return Err(json!({ "status": "rejected", "code": "already_applied" }));
    }
    let previous = match before {
        Value::Null => Map::new(),
        before => Map::from_iter([(field.clone(), before)]),
    };
    let draft = Draft {
        command: Some((command, arguments)),
        changes: Map::from_iter([(field, after)]),
        previous,
        effects: vec![effect.to_owned()],
        ..Draft::default()
    };
    Ok((revision, draft))
}

pub(crate) fn named_choices(presentation: &Map, name: &str) -> fields::Labels {
    let named = fields::find(name)
        .is_some_and(|field| matches!(field.kind, Kind::Gpu | Kind::Extension | Kind::Device));
    let choices = presentation
        .get(name)
        .and_then(|described| described.get("choices")?.as_array())
        .filter(|_| named);
    let Some(choices) = choices else {
        return fields::Labels::none();
    };
    let real =
        fields::names_given(choices).filter(|(given, _)| !given.is_empty() && given != "auto");
    fields::Labels::new(real)
}
