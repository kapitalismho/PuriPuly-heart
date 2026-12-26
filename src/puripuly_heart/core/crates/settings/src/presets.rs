use caseless::default_case_fold_str;
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{Map, Value, json};
use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

use crate::ids::QwenRegion;
use crate::intent::{Intent, Languages};
use crate::json::same;
use crate::private::{
    contains_auth_literal, contains_private_provider_options, contains_private_url,
};
use crate::{Invalid, Settings};

const PRESET_VERSION: i64 = 2;
const SECOND_SOURCE: &str = "secondary_source_language";
const SECOND_SOURCE_POSITION: usize = 3;

const CJK_NUMERALS: &str = "㐅㒃㠪㭍一七万三两九二五亖京亿什仟仨伍佰俩倆億兆兩八六十千卄卅卌叁参參叄四壱壹幺廾廿弌弍弎弐拐拾捌柒洞漆玖百皕秭肆萬貮貳贰鈎钩阡陆陌陸零參拾兩零六陸什𠀁𠁤𠃢𠄡𠤪𠦃𠦌𠦜𠫪𠫽𠬙𢎐𢦘𣬛𦉭廾";

const RESERVED_NUMBERS: [&str; 6] = ["one", "two", "three", "first", "second", "third"];

const RESERVED_HEADS: [&str; 26] = [
    "preset",
    "presets",
    "slot",
    "talk",
    "listen",
    "translation",
    "translate",
    "caption",
    "captions",
    "all",
    "status",
    "conversation",
    "peer",
    "self",
    "secondary",
    "enable",
    "disable",
    "turn",
    "set",
    "switch",
    "on",
    "off",
    "auto",
    "manual",
    "cancel",
    "undo",
];

macro_rules! configuration_fields {
    ($use:ident) => {
        $use! {
            languages.source_language,
            languages.target_language,
            languages.secondary_target_language,
            languages.peer_source_language,
            languages.peer_target_language,
            languages.peer_source_mode,
            languages.peer_expected_languages,
            stt.provider,
            stt.drain_timeout_s,
            stt.vad_speech_threshold,
            stt.low_latency_vad_hangover_ms,
            stt.low_latency_merge_gap_ms,
            stt.low_latency_spec_retry_max,
            stt.custom_vocabulary_enabled,
            stt.custom_terms,
            stt.gpu_device_id,
            stt.cloud_free_tier_providers,
            stt.deepgram.model,
            stt.gemini_transcribe.model,
            stt.elevenlabs_scribe.model,
            stt.elevenlabs_scribe.enable_speaker_diarization,
            stt.soniox.model,
            stt.soniox.endpoint,
            stt.soniox.keepalive_interval_s,
            stt.soniox.trailing_silence_ms,
            stt.soniox.enable_speaker_diarization,
            stt.custom.mode,
            stt.custom.compatibility,
            stt.custom.endpoint,
            stt.custom.model,
            stt.custom.extra,
            stt.custom.realtime_profile,
            peer_stt.provider,
            audio.ring_buffer_ms,
            desktop_audio.vad_speech_threshold,
            desktop_audio.vad_hangover_ms,
            desktop_audio.vad_pre_roll_ms,
            translation.model,
            translation.connection,
            translation.http_extension_id,
            translation.concurrency_limit,
            translation.openrouter_routing_mode,
            translation.openrouter_model,
            translation.openrouter_selected_source,
            translation.openrouter_selection_alias,
            translation.openrouter_provider_routing,
            translation.deepseek.llm_model,
            translation.qwen.region,
            translation.qwen.llm_model,
            translation.qwen.beijing.endpoint_mode,
            translation.qwen.beijing.api_host,
            translation.qwen.singapore.endpoint_mode,
            translation.qwen.singapore.api_host,
            translation.gpu_device_id,
            translation.self_voice_route,
            translation.peer_voice_route,
            local_llm.backend,
            local_llm.base_url,
            local_llm.model,
            local_llm.extra_body,
        }
    };
}

macro_rules! define_configuration {
    ($($first:ident $(. $rest:ident)+),+ $(,)?) => {
        const FIELDS: &[&[&str]] = &[$(&[stringify!($first), $(stringify!($rest)),+]),+];

        fn copy_fields(from: &Intent, to: &mut Intent) {
            $(Clone::clone_from(&mut to.$first$(.$rest)+, &from.$first$(.$rest)+);)+
        }

        fn equal_fields(left: &Intent, right: &Intent) -> bool {
            $(equal(&left.$first$(.$rest)+, &right.$first$(.$rest)+))&&+
        }
    };
}

configuration_fields!(define_configuration);

fn equal<T: PartialEq + Serialize>(left: &T, right: &T) -> bool {
    left == right || same(&json!(left), &json!(right))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PresetError {
    #[error("the configuration holds inline credentials")]
    Private,
    #[error("the configuration is not valid")]
    Invalid,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PresetConfiguration {
    intent: Box<Intent>,
    second_source: bool,
}

impl PresetConfiguration {
    pub fn from_json(raw: &Map<String, Value>) -> Result<Self, PresetError> {
        let mut projected = project(raw)?;
        let second_source = match raw
            .get("languages")
            .and_then(|section| section.get(SECOND_SOURCE))
        {
            Some(value) => {
                refuse_private(SECOND_SOURCE, value)?;
                insert_second_source(&mut projected, value.clone());
                true
            }
            None => false,
        };
        let projected = Value::Object(projected);
        let mut intent: Intent =
            serde_json::from_value(projected.clone()).map_err(|_| PresetError::Invalid)?;
        let mut settings = Settings::default();
        copy_fields(&intent, &mut settings.intent);
        settings.intent.languages.secondary_source_language =
            std::mem::take(&mut intent.languages.secondary_source_language);
        settings.settle();
        settings.intent.translation.openrouter_model = intent.translation.openrouter_model;
        settings.check().map_err(|_| PresetError::Invalid)?;
        let configuration = Self::of(&settings.intent, second_source);
        if same(&configuration.to_json(), &projected) {
            Ok(configuration)
        } else {
            Err(PresetError::Invalid)
        }
    }

    pub fn to_json(&self) -> Value {
        let intent = json!(self.intent);
        let mut projected = Map::new();
        for path in FIELDS {
            let value = path.iter().fold(&intent, |section, name| &section[*name]);
            insert(&mut projected, path, value.clone());
        }
        if self.second_source {
            let second = self.intent.languages.secondary_source_language.clone();
            insert_second_source(&mut projected, second.into());
        }
        Value::Object(projected)
    }

    pub fn languages(&self) -> &Languages {
        &self.intent.languages
    }

    fn of(source: &Intent, second_source: bool) -> Self {
        let mut intent = Box::<Intent>::default();
        copy_fields(source, &mut intent);
        if second_source {
            intent
                .languages
                .secondary_source_language
                .clone_from(&source.languages.secondary_source_language);
        }
        Self {
            intent,
            second_source,
        }
    }
}

impl Serialize for PresetConfiguration {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.to_json().serialize(serializer)
    }
}

fn insert(target: &mut Map<String, Value>, path: &[&str], value: Value) {
    match path {
        [name] => {
            target.insert((*name).to_owned(), value);
        }
        [section, rest @ ..] => {
            let section = target.entry(*section).or_insert_with(|| json!({}));
            if let Value::Object(section) = section {
                insert(section, rest, value);
            }
        }
        [] => {}
    }
}

fn insert_second_source(projected: &mut Map<String, Value>, value: Value) {
    if let Some(Value::Object(languages)) = projected.get_mut("languages") {
        languages.shift_insert(SECOND_SOURCE_POSITION, SECOND_SOURCE.to_owned(), value);
    }
}

fn project(raw: &Map<String, Value>) -> Result<Map<String, Value>, PresetError> {
    let mut projected = Map::new();
    for path in FIELDS {
        let name = path[path.len() - 1];
        let mut section = raw;
        for part in &path[..path.len() - 1] {
            section = section
                .get(*part)
                .and_then(Value::as_object)
                .ok_or(PresetError::Invalid)?;
        }
        let value = match (section.get(name), name) {
            (Some(value), _) => value.clone(),
            (None, "realtime_profile") => json!("legacy"),
            (None, "self_voice_route" | "peer_voice_route") => json!("asr_llm"),
            (None, _) => return Err(PresetError::Invalid),
        };
        refuse_private(name, &value)?;
        insert(&mut projected, path, value);
    }
    Ok(projected)
}

fn refuse_private(name: &str, value: &Value) -> Result<(), PresetError> {
    let private = match (name, value) {
        ("extra" | "extra_body", options) => contains_private_provider_options(options),
        ("endpoint" | "base_url", Value::String(text)) => {
            contains_private_url(text) || contains_auth_literal(text)
        }
        (_, Value::String(text)) => contains_auth_literal(text),
        _ => false,
    };
    if private {
        Err(PresetError::Private)
    } else {
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PresetSlot {
    pub slot: u8,
    pub alias: String,
    pub revision: i64,
    pub configuration: Option<PresetConfiguration>,
    pub invalid_configuration: bool,
    pub http_extension_fingerprint: Option<String>,
}

impl PresetSlot {
    pub fn empty(slot: u8) -> Self {
        Self {
            slot,
            alias: String::new(),
            revision: 0,
            configuration: None,
            invalid_configuration: false,
            http_extension_fingerprint: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawPresets")]
pub struct Presets {
    pub version: i64,
    pub slots: [PresetSlot; 3],
    pub active_slot: Option<u8>,
    pub seeded: bool,
}

impl Default for Presets {
    fn default() -> Self {
        Self {
            version: PRESET_VERSION,
            slots: [1, 2, 3].map(PresetSlot::empty),
            active_slot: None,
            seeded: false,
        }
    }
}

impl Presets {
    pub fn slot(&self, number: u8) -> Option<&PresetSlot> {
        self.slots.iter().find(|entry| entry.slot == number)
    }

    pub fn resolve(&self, selector: &str) -> Option<&PresetSlot> {
        let key = alias_key(selector);
        match key.as_str() {
            "" => None,
            "1" => self.slot(1),
            "2" => self.slot(2),
            "3" => self.slot(3),
            key => self
                .slots
                .iter()
                .find(|entry| alias_key(&entry.alias) == key),
        }
    }

    pub fn update(&mut self, slot: PresetSlot, activate: bool) {
        let revision = self
            .slots
            .iter()
            .map(|entry| entry.revision)
            .max()
            .unwrap_or(0)
            + 1;
        if activate {
            self.active_slot = Some(slot.slot);
        }
        if let Some(entry) = self.slots.iter_mut().find(|entry| entry.slot == slot.slot) {
            *entry = PresetSlot { revision, ..slot };
        }
    }

    pub fn clear(&mut self, slot: u8) {
        self.update(PresetSlot::empty(slot), false);
        if self.active_slot == Some(slot) {
            self.active_slot = None;
        }
    }
}

#[derive(Deserialize)]
#[serde(default)]
struct RawPresets {
    version: i64,
    slots: Vec<Map<String, Value>>,
    active_slot: Option<i64>,
    seeded: bool,
}

impl Default for RawPresets {
    fn default() -> Self {
        Self {
            version: 1,
            slots: Vec::new(),
            active_slot: None,
            seeded: false,
        }
    }
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct RawSlot {
    slot: i64,
    alias: String,
    revision: i64,
    configuration: Option<Map<String, Value>>,
    invalid_configuration: bool,
    http_extension_fingerprint: Option<String>,
}

impl TryFrom<RawPresets> for Presets {
    type Error = Invalid;

    fn try_from(raw: RawPresets) -> Result<Self, Invalid> {
        const INVALID: Invalid = Invalid("intent.presets");
        if !matches!(raw.version, 1 | PRESET_VERSION) {
            return Err(INVALID);
        }
        let mut entries = Vec::with_capacity(raw.slots.len());
        for entry in raw.slots {
            let entry: RawSlot =
                serde_json::from_value(Value::Object(entry)).map_err(|_| INVALID)?;
            entries.push(entry);
        }
        let mut aliases: Vec<String> = Vec::new();
        let slots = [1_u8, 2, 3].map(|number| {
            let Some(at) = entries
                .iter()
                .position(|entry| entry.slot == i64::from(number))
            else {
                return PresetSlot::empty(number);
            };
            let entry = entries.remove(at);
            let mut alias = clean_alias(&entry.alias).unwrap_or_default();
            let key = alias_key(&alias);
            if aliases.contains(&key) {
                alias.clear();
            } else if !key.is_empty() {
                aliases.push(key);
            }
            let configuration = entry
                .configuration
                .map(|raw| PresetConfiguration::from_json(&raw));
            PresetSlot {
                slot: number,
                alias,
                revision: entry.revision.max(0),
                invalid_configuration: entry.invalid_configuration
                    || matches!(configuration, Some(Err(_))),
                configuration: configuration.and_then(Result::ok),
                http_extension_fingerprint: entry
                    .http_extension_fingerprint
                    .filter(|text| raw.version == PRESET_VERSION && is_fingerprint(text)),
            }
        });
        Ok(Self {
            version: PRESET_VERSION,
            slots,
            active_slot: raw
                .active_slot
                .and_then(|slot| u8::try_from(slot).ok())
                .filter(|slot| (1..=3).contains(slot)),
            seeded: raw.seeded,
        })
    }
}

fn is_fingerprint(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn single_spaced(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn alias_key(alias: &str) -> String {
    single_spaced(&default_case_fold_str(&alias.nfkc().collect::<String>()))
}

pub fn clean_alias(alias: &str) -> Option<String> {
    let display = single_spaced(&alias.nfkc().collect::<String>());
    let key = alias_key(&display);
    let valid = (1..=32).contains(&display.chars().count())
        && display.starts_with(is_alphanumeric)
        && display.ends_with(is_alphanumeric)
        && display
            .chars()
            .all(|next| is_alphanumeric(next) || matches!(next, ' ' | '-' | '\''))
        && !key.chars().all(is_numeric)
        && !RESERVED_NUMBERS.contains(&key.as_str())
        && !key
            .split([' ', '\'', '-'])
            .next()
            .is_some_and(|head| RESERVED_HEADS.contains(&head));
    valid.then_some(display)
}

fn is_alphanumeric(character: char) -> bool {
    matches!(
        character.general_category_group(),
        GeneralCategoryGroup::Letter | GeneralCategoryGroup::Number
    )
}

fn is_numeric(character: char) -> bool {
    character.general_category_group() == GeneralCategoryGroup::Number
        || CJK_NUMERALS.contains(character)
}

impl Settings {
    pub fn snapshot(&self) -> Result<PresetConfiguration, PresetError> {
        let configuration = PresetConfiguration::of(&self.intent, true);
        if let Value::Object(raw) = configuration.to_json() {
            project(&raw)?;
        }
        Ok(configuration)
    }

    pub fn matches(&self, configuration: &PresetConfiguration) -> bool {
        let saved = &configuration.intent;
        equal_fields(&self.intent, saved)
            && (!configuration.second_source
                || self.intent.languages.secondary_source_language
                    == saved.languages.secondary_source_language)
    }

    pub fn same_configuration(&self, other: &Self) -> bool {
        equal_fields(&self.intent, &other.intent)
            && self.intent.languages.secondary_source_language
                == other.intent.languages.secondary_source_language
    }

    pub fn materialize(&self, configuration: &PresetConfiguration) -> Self {
        let mut settings = self.clone();
        if self.matches(configuration) {
            return settings;
        }
        copy_fields(&configuration.intent, &mut settings.intent);
        if configuration.second_source {
            settings
                .intent
                .languages
                .secondary_source_language
                .clone_from(&configuration.intent.languages.secondary_source_language);
        }
        let before = &self.intent.translation;
        let translation = &mut settings.intent.translation;
        for region in QwenRegion::ALL {
            let (old, new) = (
                before.qwen.endpoint(*region),
                translation.qwen.endpoint_mut(*region),
            );
            if (old.endpoint_mode, &old.api_host) != (new.endpoint_mode, &new.api_host) {
                new.revision += 1;
            }
        }
        if translation.self_voice_route != before.self_voice_route {
            translation.previous_llm_model = None;
        }
        settings.settle();
        settings
    }

    pub fn active_preset(&self) -> Option<u8> {
        let presets = &self.intent.presets;
        let slot = presets.slot(presets.active_slot?)?;
        self.matches(slot.configuration.as_ref()?)
            .then_some(slot.slot)
    }

    pub fn seeded(&self, http_extension_fingerprint: Option<String>) -> Option<Self> {
        let presets = &self.intent.presets;
        let filled =
            |entry: &PresetSlot| entry.configuration.is_some() || entry.invalid_configuration;
        if presets.seeded || presets.slots.iter().any(filled) {
            return None;
        }
        let mut settings = self.clone();
        settings.intent.presets.seeded = true;
        if let Ok(configuration) = self.snapshot() {
            let slot = PresetSlot {
                configuration: Some(configuration),
                http_extension_fingerprint,
                ..presets.slots[0].clone()
            };
            settings.intent.presets.update(slot, true);
        }
        Some(settings)
    }
}
