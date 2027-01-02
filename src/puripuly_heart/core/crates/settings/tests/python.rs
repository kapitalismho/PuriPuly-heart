use std::collections::BTreeMap;
use std::fs;
use std::os::windows::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Duration, SystemTime};

use puripuly_settings::{
    Connection, DEFAULT_CHATBOX_SOURCE_FORMAT, LoadError, Loaded, Loading, PresetConfiguration,
    ProcessTarget, QwenRegion, Settings, SttProvider, TranslationModel, VoiceRoute, alias_key,
    clean_alias, contains_private_provider_options, contains_private_transport_value,
    language_info, llm_provider, load, load_with, normalize_api_host,
    normalize_chatbox_source_format, normalize_local_llm_base_url, photo_endpoint, reset_with,
    same, save, secondary_source_languages, to_text, ui_locale, valid_chatbox_source_format,
    validate_photo_extra_body,
};
use serde_json::{Map, Value, json};

const TELEMETRY_ID: &str = "00000000000040008000000000000718";
const NOW: u64 = 1_797_987_723;

fn values(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values/settings")
        .join(name)
}

fn text(name: &str) -> String {
    fs::read_to_string(values(name))
        .unwrap()
        .replace("\r\n", "\n")
}

fn cases(name: &str) -> Vec<Value> {
    serde_json::from_str(&text(name)).unwrap()
}

fn loading() -> Loading {
    Loading {
        now: SystemTime::UNIX_EPOCH + Duration::from_secs(NOW),
        locale: Some("zh-CN".into()),
        telemetry_id: TELEMETRY_ID.into(),
    }
}

struct Outcome {
    result: Result<Loaded, LoadError>,
    saved: String,
    others: BTreeMap<String, Vec<u8>>,
}

fn convert(content: &[u8]) -> Outcome {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.json");
    fs::write(&path, content).unwrap();
    let result = load_with(&path, loading());
    let mut others = BTreeMap::new();
    for entry in fs::read_dir(directory.path()).unwrap() {
        let entry = entry.unwrap();
        if entry.path() != path {
            others.insert(
                entry.file_name().into_string().unwrap(),
                fs::read(entry.path()).unwrap(),
            );
        }
    }
    Outcome {
        result,
        saved: fs::read_to_string(&path).unwrap(),
        others,
    }
}

fn compare(case: &Value, content: &[u8], outcome: &Outcome) {
    let status = case["status"].as_str().unwrap();
    let loaded = match &outcome.result {
        Ok(loaded) => loaded,
        Err(error) => {
            let python = match status {
                "read_failed" => "settings_unreadable",
                "parse_failed" | "migration_failed" => "settings_damaged",
                "success" => "accepted",
                _ => "settings_locked",
            };
            assert_eq!(error.reason(), python, "{error}: {case}");
            assert_eq!(outcome.saved.as_bytes(), content);
            assert!(outcome.others.is_empty());
            return;
        }
    };
    assert_eq!(status, "success", "accepted: {case}");
    assert_eq!(json!(loaded.migrated), case["migrated"], "{case}");
    let mut expected = BTreeMap::new();
    if let Some(name) = case["backup"].as_str() {
        expected.insert(name.to_owned(), content.to_vec());
    }
    if let Some([name, prompt]) = case["prompt_backup"].as_array().map(Vec::as_slice) {
        expected.insert(
            name.as_str().unwrap().to_owned(),
            prompt.as_str().unwrap().as_bytes().to_vec(),
        );
    }
    assert_eq!(outcome.others, expected, "{case}");
}

fn difference(left: &str, right: &str) -> String {
    left.lines()
        .zip(right.lines())
        .enumerate()
        .find(|(_, (left, right))| left != right)
        .map_or_else(
            || "one is longer".to_owned(),
            |(line, (left, right))| format!("line {}: {left} | {right}", line + 1),
        )
}

#[test]
fn every_release_converts_as_in_python() {
    let cases = cases("releases.json");
    assert_eq!(cases.len(), 26 * 3);
    for case in cases {
        let name = case["file"].as_str().unwrap();
        let content = text(name).replace('\n', case["line_end"].as_str().unwrap());
        let outcome = convert(content.as_bytes());
        compare(&case, content.as_bytes(), &outcome);
        let expected = text(case["converted"].as_str().unwrap()).replace('\n', "\r\n");
        assert!(
            outcome.saved == expected,
            "{name}: {}",
            difference(&outcome.saved, &expected)
        );
        let again = convert(outcome.saved.as_bytes());
        assert!(!again.result.unwrap().migrated, "{name} converts twice");
    }
}

fn leaves(value: &Value, path: String, found: &mut Map<String, Value>) {
    match value {
        Value::Object(values) if !values.is_empty() => {
            for (name, value) in values {
                leaves(value, format!("{path}/{name}"), found);
            }
        }
        Value::Array(values) if values.iter().any(Value::is_object) => {
            for (index, value) in values.iter().enumerate() {
                leaves(value, format!("{path}/{index}"), found);
            }
        }
        _ => {
            found.insert(path, value.clone());
        }
    }
}

static PLAIN: LazyLock<Map<String, Value>> = LazyLock::new(|| {
    let plain = json!({"settings_version": 63, "intent": {}, "state": {}});
    let plain = convert(plain.to_string().as_bytes()).saved;
    let mut found = Map::new();
    leaves(
        &serde_json::from_str(&plain).unwrap(),
        String::new(),
        &mut found,
    );
    found
});

fn changed(document: &Value) -> Map<String, Value> {
    let mut after = Map::new();
    leaves(document, String::new(), &mut after);
    after.retain(|path, value| PLAIN.get(path).is_none_or(|before| !same(before, value)));
    after
}

fn overlay(target: &mut Value, values: &Value) {
    match (target, values) {
        (Value::Object(target), Value::Object(values)) if !values.is_empty() => {
            for (name, value) in values {
                overlay(target.entry(name).or_insert(Value::Null), value);
            }
        }
        (target, value) => *target = value.clone(),
    }
}

fn compare_conversion(case: &Value) {
    let mut document = case["document"].clone();
    if case["complete"] == json!(true) {
        document = Settings::default().to_json();
        overlay(&mut document, &case["document"]);
    }
    let content = document.to_string();
    let outcome = convert(content.as_bytes());
    if case["status"] == json!("save_failed") {
        assert!(
            !convert(outcome.saved.as_bytes()).result.unwrap().migrated,
            "{case}"
        );
        return;
    }
    compare(case, content.as_bytes(), &outcome);
    if outcome.result.is_err() {
        return;
    }
    let again = convert(outcome.saved.as_bytes());
    assert!(!again.result.unwrap().migrated, "again: {case}");
    let mut actual = Map::new();
    leaves(
        &serde_json::from_str(&outcome.saved).unwrap(),
        String::new(),
        &mut actual,
    );
    let mut expected = PLAIN.clone();
    expected.retain(|path, _| !case["gone"].as_array().unwrap().contains(&json!(path)));
    expected.extend(case["set"].as_object().unwrap().clone());
    for (path, expected) in &expected {
        let found = actual.shift_remove(path);
        assert!(
            found.as_ref().is_some_and(|found| same(found, expected)),
            "{path}: {found:?}, not {expected}: {}",
            case["document"]
        );
    }
    assert!(
        actual.is_empty(),
        "unexpected {actual:?}: {}",
        case["document"]
    );
}

#[test]
fn old_and_odd_values_convert_as_in_python() {
    let cases = cases("conversions.json");
    std::thread::scope(|scope| {
        for part in cases.chunks(cases.len().div_ceil(8)) {
            scope.spawn(|| part.iter().for_each(compare_conversion));
        }
    });
}

#[test]
fn presets_match_and_apply_as_in_python() {
    for case in cases("presets.json") {
        let settings = Settings::from_json(case["document"].as_object().unwrap()).unwrap();
        let raw = case["configuration"].as_object().unwrap();
        let configuration = PresetConfiguration::from_json(raw).unwrap();
        assert!(
            same(&configuration.to_json(), &case["configuration"]),
            "{case}"
        );
        assert_eq!(
            json!(settings.matches(&configuration)),
            case["matches"],
            "{case}"
        );
        let applied = settings.materialize(&configuration);
        assert_eq!(
            json!(applied.matches(&configuration)),
            case["matches_after"],
            "{case}"
        );
        let mut actual = changed(&serde_json::from_str(&applied.to_file_text()).unwrap());
        actual.shift_remove("/state/telemetry/anonymous_id");
        assert!(
            same(&Value::Object(actual.clone()), &case["set"]),
            "{}\nnot\n{}",
            Value::Object(actual),
            case["set"]
        );
    }
}

fn answer<T: Into<Value>, E>(result: Result<T, E>) -> Value {
    result.map_or(Value::Null, Into::into)
}

fn selected(case: &Value) -> Settings {
    let mut settings = Settings::default();
    settings.intent.translation.model = TranslationModel::from(case[0].as_str().unwrap());
    settings.intent.translation.connection = Connection::from(case[1].as_str().unwrap());
    settings
}

#[test]
fn rules_answer_as_in_python() {
    let rules: Map<String, Value> = serde_json::from_str(&text("rules.json")).unwrap();
    for (rule, cases) in &rules {
        for case in cases.as_array().unwrap() {
            let input = case[0].as_str().unwrap_or_default();
            let options = case[0].as_object();
            let (actual, expected) = match rule.as_str() {
                "private_text" => (json!(contains_private_transport_value(input)), &case[1]),
                "private_options" => (json!(contains_private_provider_options(&case[0])), &case[1]),
                "photo_options" => (
                    answer(validate_photo_extra_body(options.unwrap()).map(|()| true)),
                    &case[1],
                ),
                "api_host" => {
                    let region = QwenRegion::parse(case[1].as_str().unwrap()).unwrap();
                    (answer(normalize_api_host(input, region)), &case[2])
                }
                "local_url" => (answer(normalize_local_llm_base_url(input)), &case[1]),
                "photo_url" => (answer(photo_endpoint(input)), &case[1]),
                "alias" => {
                    assert_eq!(alias_key(input), case[1], "{case}");
                    (json!(clean_alias(input)), &case[2])
                }
                "chatbox_format" => {
                    let kept =
                        normalize_chatbox_source_format(input, DEFAULT_CHATBOX_SOURCE_FORMAT);
                    assert_eq!(kept == input, valid_chatbox_source_format(input));
                    (json!(valid_chatbox_source_format(input)), &case[1])
                }
                "program" => {
                    let target = match case[1].as_str().unwrap() {
                        "vrchat" => ProcessTarget::vrchat(input),
                        _ => ProcessTarget::generic(input),
                    };
                    let path = target.map(|target| match target {
                        ProcessTarget::Generic(path) | ProcessTarget::Vrchat(path) => path,
                        ProcessTarget::Discord(channel) => channel.as_str().to_owned(),
                    });
                    (answer(path), &case[2])
                }
                "float" => (json!(to_text(&case[0])), &case[1]),
                "language" => (
                    json!(language_info(input).map(|language| language.code)),
                    &case[1],
                ),
                "secondary_source" => {
                    let rolling: Vec<SttProvider> =
                        serde_json::from_value(case[1].clone()).unwrap();
                    let offered = secondary_source_languages(&SttProvider::from(input), &rolling);
                    (json!(offered.collect::<Vec<_>>()), &case[2])
                }
                "connections" => {
                    let model = TranslationModel::from(input);
                    assert_eq!(json!(model.connections()), case[1]);
                    (json!(model.default_connection()), &case[2])
                }
                "provider" => {
                    let chosen = selected(case).intent.translation;
                    (
                        json!(llm_provider(&chosen.model, &chosen.connection)),
                        &case[2],
                    )
                }
                "materialized" => {
                    let mut settings = selected(case);
                    settings.materialize_translation();
                    settings.settle();
                    (json!(settings.intent.translation), &case[2])
                }
                "voice_route" => {
                    let mut settings = selected(case);
                    for route in case[2].as_array().unwrap() {
                        let route = VoiceRoute::parse(route.as_str().unwrap()).unwrap();
                        settings.intent.translation.set_self_voice_route(route);
                    }
                    settings.settle();
                    (json!(settings.intent.translation), &case[3])
                }
                "first_run" => {
                    let locale = ui_locale(Some(input));
                    (
                        Settings::first_run(Some(locale), TELEMETRY_ID.into()).to_json(),
                        &case[1],
                    )
                }
                "reset" => {
                    let locale = ui_locale(Some(input));
                    (
                        Settings::reset(Some(locale), TELEMETRY_ID.into()).to_json(),
                        &case[1],
                    )
                }
                other => panic!("unknown rule {other}"),
            };
            assert!(same(&actual, expected), "{rule} {case}: {actual}");
        }
    }
}

#[test]
fn tinyasr_gives_way_once_to_cpu_auto_where_its_language_is_gone() {
    let (tiny, auto) = (SttProvider::LocalTinyAsr, SttProvider::LocalCpuAuto);
    let saved = |source: &str, peer: &str, version: i64| {
        let mut settings = Settings::default();
        settings.intent.stt.provider = tiny.clone();
        settings.intent.peer_stt.provider = tiny.clone();
        settings.intent.languages.source_language = source.into();
        settings.intent.languages.peer_source_language = peer.into();
        let mut document = settings.seeded(None).unwrap().to_json();
        document["settings_version"] = json!(version);
        document.to_string()
    };
    for (source, peer, own, other) in [
        ("en", "ko", &auto, &tiny),
        ("vi", "ja", &tiny, &auto),
        ("id", "ms", &tiny, &tiny),
        ("th", "", &tiny, &tiny),
        ("zh-CN", "", &auto, &auto),
        ("sv", "th", &auto, &tiny),
    ] {
        let outcome = convert(saved(source, peer, 62).as_bytes());
        let loaded = outcome.result.unwrap();
        assert!(loaded.migrated, "{source} {peer}");
        let intent = &loaded.settings.intent;
        assert_eq!(
            (&intent.stt.provider, &intent.peer_stt.provider),
            (own, other),
            "{source} {peer}"
        );
        assert_eq!(
            loaded.settings.active_preset(),
            Some(1),
            "{source} {peer}: the preset was left behind"
        );
        assert!(!convert(outcome.saved.as_bytes()).result.unwrap().migrated);
    }
    let chosen_later = convert(saved("en", "ja", 63).as_bytes()).result.unwrap();
    let intent = &chosen_later.settings.intent;
    assert_eq!(
        (&intent.stt.provider, &intent.peer_stt.provider),
        (&tiny, &tiny)
    );
}

#[test]
fn slot_one_is_filled_once_and_only_while_all_are_empty() {
    let settings = Settings::default();
    let seeded = settings.seeded(Some("f".repeat(64))).unwrap();
    let presets = &seeded.intent.presets;
    assert_eq!(
        (presets.active_slot, presets.slots[0].revision),
        (Some(1), 1)
    );
    assert_eq!(seeded.active_preset(), Some(1));
    assert!(seeded.seeded(None).is_none());

    let mut changed = seeded.clone();
    changed.intent.languages.target_language = "ja".into();
    assert_eq!(changed.active_preset(), None);

    let mut private = settings.clone();
    private.intent.stt.custom.endpoint = "https://user:pass@localhost/v1".into();
    let private = private.seeded(None).unwrap();
    assert!(private.intent.presets.seeded);
    assert!(private.intent.presets.slots[0].configuration.is_none());
}

#[test]
fn an_old_default_prompt_is_dropped_once_and_kept_when_chosen_later() {
    let old = text("2.14.0.edited.json");
    let prompt = |document: &str| {
        let document: Value = serde_json::from_str(document).unwrap();
        document["intent"]["prompts"]["system_prompt_override"].clone()
    };
    let default = prompt(&old);
    assert!(default.is_string());
    let updated = convert(old.as_bytes()).saved;
    assert_eq!(prompt(&updated), Value::Null);

    let kept = |document: &str, chosen: &Value| {
        let mut document: Value = serde_json::from_str(document).unwrap();
        document["intent"]["prompts"]["system_prompt_override"] = chosen.clone();
        let settings = convert(document.to_string().as_bytes())
            .result
            .unwrap()
            .settings;
        assert_eq!(
            &json!(settings.intent.prompts.system_prompt_override),
            chosen
        );
    };
    kept(&updated, &default);
    kept(&old, &prompt(&text("2.6.0.edited.json")));
}

#[test]
fn a_file_without_usable_text_is_refused_and_kept() {
    let old = br#"{"settings_version": 12, "ui": {"scale": NaN, "name": "NaN \" -Infinity"}}"#;
    assert!(convert(old).result.unwrap().migrated);
    let contents: [&[u8]; 6] = [
        b"",
        b"[]",
        b"{\"intent\": ",
        b"\xff\xfe{}",
        b"\xef\xbb\xbf{\"intent\": {}, \"state\": {}}",
        br#"{"settings_version": 63, "intent": {"other": NaN}, "state": {}}"#,
    ];
    for content in contents {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("settings.json");
        fs::write(&path, content).unwrap();
        assert_eq!(load(&path).unwrap_err().reason(), "settings_damaged");
        assert_eq!(fs::read(&path).unwrap(), content);
        assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 1);
    }
    assert_eq!(
        load(&values("nothing")).unwrap_err().reason(),
        "settings_unreadable"
    );
}

#[test]
fn a_newer_file_keeps_its_choices_and_what_this_version_does_not_know() {
    let mut document = Settings::default().to_json();
    document["settings_version"] = json!(999);
    document["intent"]["ui"]["locale"] = json!("ja");
    document["intent"]["ui"]["later"] = json!({"kept": [1, 2]});
    document["intent"]["stt"]["provider"] = json!("a_later_service");
    document["intent"]["telemetry"]["enabled"] = json!(false);
    document["intent"]["prompts"]["system_prompt_override"] = json!("Translate like a friend.");
    let content = document.to_string();
    let outcome = convert(content.as_bytes());
    let loaded = outcome.result.unwrap();
    assert_eq!(loaded.settings.intent.ui.locale, "ja");
    assert!(!loaded.settings.intent.telemetry.enabled);
    let saved: Value = serde_json::from_str(&outcome.saved).unwrap();
    for path in [
        "/intent/ui/later",
        "/intent/stt/provider",
        "/intent/prompts/system_prompt_override",
    ] {
        assert_eq!(saved.pointer(path), document.pointer(path), "{path}");
    }
    let name = "settings.json.pre-v999.20261223T010203Z.bak".to_owned();
    assert_eq!(outcome.others, BTreeMap::from([(name, content.into())]));

    document["intent"]["ui"] = json!("a later shape");
    let content = document.to_string();
    let outcome = convert(content.as_bytes());
    let error = outcome.result.unwrap_err();
    assert_eq!(error.reason(), "settings_damaged");
    assert!(matches!(error, LoadError::Newer(999, _)));
    assert_eq!(outcome.saved, content);
}

#[test]
fn a_reset_keeps_the_original_and_never_turns_telemetry_back_on() {
    let refused = |telemetry: Value| {
        json!({"settings_version": 63, "intent": {"ui": 1, "telemetry": telemetry}, "state": {}})
            .to_string()
            .into_bytes()
    };
    for (content, telemetry) in [
        (Vec::new(), false),
        (b"{\"intent\": ".to_vec(), false),
        (vec![0; 64], false),
        (refused(json!({"enabled": false})), false),
        (
            refused(json!({"enabled": true, "consent": "decline"})),
            false,
        ),
        (refused(json!("on")), false),
        (refused(json!({"enabled": true})), true),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("settings.json");
        fs::write(&path, &content).unwrap();
        assert!(load(&path).unwrap_err().is_damaged());
        let backup = reset_with(&path, loading()).unwrap().backup.unwrap();
        assert_eq!(
            backup.file_name().unwrap(),
            "settings.json.damaged.20261223T010203Z.bak"
        );
        assert_eq!(fs::read(backup).unwrap(), content);
        let loaded = load(&path).unwrap();
        assert!(!loaded.migrated);
        assert_eq!(loaded.settings.intent.telemetry.enabled, telemetry);
        assert_eq!(
            loaded.settings.state.telemetry.anonymous_id.is_some(),
            telemetry
        );
    }
}

#[test]
fn a_taken_backup_name_gets_a_number() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.json");
    let backup = directory
        .path()
        .join("settings.json.pre-v12.20261223T010203Z.bak");
    fs::write(&path, r#"{"settings_version": 12}"#).unwrap();
    fs::write(&backup, "earlier").unwrap();
    let loaded = load_with(&path, loading()).unwrap();
    assert_eq!(fs::read(backup).unwrap(), b"earlier");
    assert_eq!(
        loaded.backup.unwrap().file_name().unwrap(),
        "settings.json.pre-v12.20261223T010203Z.1.bak"
    );
}

#[test]
fn a_file_that_cannot_be_backed_up_is_not_converted() {
    const TIME: &str = "20261223T010203Z";
    let original = r#"{"settings_version": 30, "system_prompt": "Translate like a friend."}"#;
    for (name, suffix, kept) in [
        ("settings.json.pre-v30", ".bak", 1),
        ("system_prompt.pre-v30", ".txt", 0),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("settings.json");
        fs::write(&path, original).unwrap();
        for attempt in 0..100 {
            let number = match attempt {
                0 => String::new(),
                attempt => format!(".{attempt}"),
            };
            let taken = format!("{name}.{TIME}{number}{suffix}");
            fs::write(directory.path().join(taken), "earlier").unwrap();
        }
        let error = load_with(&path, loading()).unwrap_err();
        assert_eq!(error.failure().code, "settings_backup_failed");
        assert_eq!(fs::read_to_string(&path).unwrap(), original);
        let files = fs::read_dir(directory.path()).unwrap().count();
        assert_eq!(files, 101 + kept, "{suffix}");
    }
}

#[test]
fn a_file_that_cannot_be_replaced_stays_and_is_reported_as_locked() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.json");
    let original = r#"{"settings_version": 12}"#;
    fs::write(&path, original).unwrap();
    let held = fs::File::open(&path).unwrap();
    let mut permissions = held.metadata().unwrap().permissions();
    permissions.set_readonly(true);
    fs::set_permissions(&path, permissions.clone()).unwrap();
    let error = load_with(&path, loading()).unwrap_err();
    assert_eq!(error.reason(), "settings_locked");
    assert_eq!(fs::read_to_string(&path).unwrap(), original);
    let backup = path.with_file_name("settings.json.pre-v12.20261223T010203Z.bak");
    assert_eq!(fs::read_to_string(backup).unwrap(), original);
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(false);
    fs::set_permissions(&path, permissions).unwrap();
}

#[test]
fn an_open_file_is_replaced_by_an_ordinary_one() {
    const FILE_ATTRIBUTE_TEMPORARY: u32 = 0x100;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.json");
    let mut settings = Settings::first_run(None, TELEMETRY_ID.into());
    save(&path, &settings).unwrap();
    let open = fs::File::open(&path).unwrap();
    settings.intent.ui.locale = "ko".into();
    save(&path, &settings).unwrap();
    drop(open);
    assert_eq!(load(&path).unwrap().settings, settings);
    let attributes = fs::metadata(&path).unwrap().file_attributes();
    assert_eq!(attributes & FILE_ATTRIBUTE_TEMPORARY, 0);
    assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 1);
}

#[test]
fn an_invalid_edit_never_reaches_the_file() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.json");
    save(&path, &Settings::first_run(None, TELEMETRY_ID.into())).unwrap();
    let before = fs::read(&path).unwrap();
    let mut settings = load(&path).unwrap().settings;
    settings.intent.overlay.calibration.distance = f64::NAN;
    assert!(save(&path, &settings).is_err());
    assert_eq!(fs::read(&path).unwrap(), before);
}
