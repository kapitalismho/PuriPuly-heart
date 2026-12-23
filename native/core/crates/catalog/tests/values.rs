use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use puripuly_base::{Channel, Target, TargetState, Text, Time, Turn};
use puripuly_base::{TurnId, TurnPhase};
use puripuly_catalog::*;
use puripuly_messages::request::Subscription;
use puripuly_messages::{Need, NeedKind, UnavailableReason};
use puripuly_settings::Settings;
use puripuly_view::{
    Devices, Extension, Gpu, Keys, LOCAL_MODELS, LoopbackName, LoopbackTarget, Microphone,
    ModelAsset, ModelPurpose, ModelState, ModelStatus, PhotoStatus, TranslationStatus,
};
use serde_json::{Map, Value, json};

const INSTANCE: &str = "<instance_id>";
const ANONYMOUS: &str = "<anonymous_id>";
const LOOPBACK: &str = "Speakers (Example) [Loopback]";

fn values(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../protocol/values/catalog")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn object(value: &Value) -> Map<String, Value> {
    value.as_object().unwrap().clone()
}

fn settings(value: &Value) -> Settings {
    Settings::from_json(value.as_object().unwrap()).unwrap()
}

fn comparable(value: &Value) -> Value {
    match value {
        Value::Number(number) => json!(number.as_f64()),
        Value::Array(items) => items.iter().map(comparable).collect(),
        Value::Object(fields) => {
            let mut fields: Map<String, Value> = fields
                .iter()
                .map(|(name, value)| (name.clone(), comparable(value)))
                .collect();
            fields.sort_keys();
            fields.into()
        }
        value => value.clone(),
    }
}

fn assert_exact(actual: &Value, expected: &Value, context: &str) {
    let text = |value| serde_json::to_string_pretty(&comparable(value)).unwrap();
    pretty_assertions::assert_eq!(text(actual), text(expected), "{context}");
}

fn devices() -> Devices {
    let microphone = |host_api: &str| Microphone {
        name: "Headset (Example)".into(),
        host_api: host_api.into(),
    };
    Devices {
        host_apis: vec!["MME".into(), "Windows WASAPI".into()],
        microphones: vec![microphone("MME"), microphone("Windows WASAPI")],
        loopback: targets(),
        recognition_gpus: None,
        translation_gpus: Some(vec![gpu("gpu:0123456789abcdef01234567", "Example GPU")]),
    }
}

fn gpu(id: &str, name: &str) -> Gpu {
    Gpu {
        id: id.into(),
        name: name.into(),
        backend: "Vulkan".into(),
    }
}

fn targets() -> Vec<LoopbackTarget> {
    let target = |value: &str, name, selectable| LoopbackTarget {
        value: value.into(),
        name,
        selectable,
        count: None,
    };
    vec![
        target(
            "process:generic:c:\\example\\game.exe",
            LoopbackName::Plain("Game".into()),
            false,
        ),
        target(
            "device:",
            LoopbackName::Known("settings.default_option"),
            true,
        ),
        target(
            &format!("device:{LOOPBACK}"),
            LoopbackName::Plain(LOOPBACK.into()),
            true,
        ),
    ]
}

#[test]
fn every_argument_is_judged_as_the_python_core_judges_it() {
    let cases = values("arguments.json");
    for case in cases["commands"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let Some(arguments) = case["arguments"].as_object() else {
            continue;
        };
        let error = Command::parse(name, arguments.clone())
            .err()
            .map(|error| error.0);
        assert_eq!(error, case["error"].as_str(), "{case}");
    }
    for case in cases["queries"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let Some(arguments) = case["arguments"].as_object() else {
            continue;
        };
        let error = Query::parse(name, arguments.clone())
            .err()
            .map(|error| error.0);
        assert_eq!(error, case["error"].as_str(), "{case}");
    }
}

#[test]
fn every_field_change_leaves_the_settings_the_python_core_leaves() {
    let values = values("changes.json");
    let before = settings(&values["settings"]);
    let devices = Devices {
        recognition_gpus: Some(vec![gpu("Vulkan7", "")]),
        ..devices()
    };
    let extensions = [Extension {
        id: "example".into(),
        name: "Example".into(),
        description: None,
        fingerprint: String::new(),
        secrets: Vec::new(),
    }];
    let available = Available {
        devices: Some(&devices),
        extensions: &extensions,
    };
    for case in values["cases"].as_array().unwrap() {
        let changed = match Command::parse(
            "settings.apply",
            object(&json!({
                "changes": case["changes"],
            })),
        ) {
            Ok(Command::ApplySettings(changes)) => changes.apply(&before, available),
            Ok(other) => panic!("{other:?}"),
            Err(error) => Err(error),
        };
        match (changed, case["error"].as_str()) {
            (Ok(changed), None) => {
                let mut expected = values["settings"].clone();
                for (path, value) in case["changed"].as_object().unwrap() {
                    *expected.pointer_mut(path).unwrap() = value.clone();
                }
                assert_exact(&changed.to_json(), &expected, &case["changes"].to_string());
            }
            (changed, error) => {
                assert_eq!(changed.err().map(|error| error.0), error, "{case}");
            }
        }
    }
}

#[test]
fn current_settings_hide_private_values() {
    let values = values("privacy.json");
    let base = Base {
        instance: INSTANCE,
        revision: 0,
    };
    let mut chosen = settings(&values["settings"]);
    chosen.state.telemetry.anonymous_id = Some(ANONYMOUS.into());
    assert_exact(
        &base.current_settings(&chosen),
        &values["output"],
        "settings.current",
    );
}

#[test]
fn a_core_without_an_area_answers_as_the_python_core_without_its_owner() {
    let values = values("absent.json");
    let base = Base {
        instance: INSTANCE,
        revision: 0,
    };
    let mut chosen = settings(&crate::values("privacy.json")["settings"]);
    chosen.intent.local_llm = Default::default();
    let ordinary = &values["ordinary"];
    let photo = PhotoStatus::default();
    let empty = object(&json!({}));
    for (name, expected) in ordinary.as_object().unwrap() {
        let answer = match Query::parse(name, empty.clone()).unwrap() {
            Query::AccountsStatus => base.accounts_status(),
            Query::AuthStatus => base.auth_status(&chosen),
            Query::CaptureChannels | Query::ProvidersStatus => base.capture_channels(&chosen),
            Query::GpuStatus => base.gpu_status(),
            Query::ModelsStatus => base.models_status(&[]),
            Query::PhotoStatus { .. } => base.photo_status(&chosen, &photo),
            Query::VoiceInputStatus => base.voice_input_status(&chosen),
            other => panic!("{other:?}"),
        };
        assert_exact(&answer, expected, name);
    }
    assert_exact(
        &base.voice_interpretation(),
        &values["interpret"],
        "interpret",
    );

    let mut direct = chosen.clone();
    let route = puripuly_settings::VoiceRoute::GeminiLiveTranslate;
    direct.intent.translation.self_voice_route = route;
    direct.intent.translation.peer_voice_route = route;
    assert_exact(
        &base.capture_channels(&direct),
        &values["direct_voice"],
        "direct voice",
    );

    let mut off = chosen.clone();
    off.intent.photo.enabled = false;
    assert_exact(
        &base.photo_status(&off, &photo),
        &values["photo_off"],
        "photo off",
    );
    let mut gemini = chosen;
    gemini.intent.photo.route = puripuly_settings::PhotoRoute::Gemini;
    assert_exact(
        &base.photo_status(&gemini, &photo),
        &values["photo_gemini"],
        "photo gemini",
    );
}

#[test]
fn a_running_session_is_answered_as_the_python_core_answered_it() {
    let values = values("live.json");
    let mut current = settings(&values["settings"]).seeded(None).unwrap();
    current.state.main_input_hint.first_launch_completed = true;
    let devices = devices();
    let targets = targets();
    let available = Available {
        devices: Some(&devices),
        extensions: &[],
    };
    let offered = Offered {
        devices: Some(&devices),
        targets: &targets,
        ..Offered::default()
    };
    let models = models();
    let mut compared = BTreeMap::<String, usize>::new();

    for step in values["steps"].as_array().unwrap() {
        let arguments: Vec<&str> = step["arguments"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        let mut expected = step["output"].clone();
        expected
            .as_object_mut()
            .unwrap()
            .shift_remove("output_version");
        let revision = expected["revision"].as_u64().unwrap_or_default();
        let base = Base {
            instance: INSTANCE,
            revision,
        };
        let given = arguments
            .iter()
            .position(|part| *part == "--arguments")
            .map_or_else(Map::new, |at| {
                serde_json::from_str(arguments[at + 1]).unwrap()
            });

        let actual = match arguments[..] {
            ["capabilities"] => capabilities(INSTANCE, []),
            ["query", name, ..] => {
                let Ok(query) = Query::parse(name, given) else {
                    assert_eq!(step["exit"], 3, "{arguments:?}");
                    continue;
                };
                match query {
                    Query::CurrentSettings => base.current_settings(&current),
                    Query::SettingsChoices => {
                        without_local_models(&mut expected);
                        settings_choices(base, &current, offered)
                    }
                    Query::AudioDevices => base.audio_devices(&current, Some(&devices)),
                    Query::AudioTarget => base.audio_target(&current, &targets),
                    Query::AudioProcesses => base.audio_processes(&current, &targets),
                    Query::PeerTranslationConsent => base.peer_translation_consent(&current),
                    Query::OverlayStatus => {
                        base.overlay_status(&current, false, &OverlayOutput::default())
                    }
                    Query::OscStatus => {
                        let reported = json!("what the chatbox owner reports");
                        expected["output"] = reported.clone();
                        base.osc_status((Some(19000), Some(19001)), reported)
                    }
                    Query::ModelsStatus => {
                        expected["state"] = Value::Null;
                        expected["gemma"] = Value::Null;
                        base.models_status(&models)
                    }
                    Query::PhotoStatus { .. } => {
                        let status = PhotoStatus {
                            route: Some("managed".into()),
                            ..PhotoStatus::default()
                        };
                        base.photo_status(&current, &status)
                    }
                    Query::SecretsPresence => base.secrets_presence(&Keys::default(), [], None),
                    Query::VoiceInputStatus => base.voice_input_status(&current),
                    Query::AppStatus => {
                        let actual = base.app_status(
                            &current,
                            TranslationStatus {
                                ready: true,
                                ..TranslationStatus::default()
                            },
                            1,
                            false,
                        );
                        expected["host_pid"] = 1.into();
                        for channel in ["self", "peer"] {
                            without_capture(&mut expected["channels"][channel]);
                        }
                        expected["scene_observation"]["observation_succeeded"] = Value::Null;
                        expected["scene_observation"]["process_present"] = Value::Null;
                        actual
                    }
                    Query::Presets {
                        include_configuration,
                    } => base.presets(&current, include_configuration, |entry| {
                        unavailable(&expected["slots"][usize::from(entry.slot) - 1])
                    }),
                    _ => continue,
                }
            }
            ["command", name, ..] => {
                let outcome = if arguments.contains(&"--expected-revision") {
                    Outcome::revision_conflict(revision)
                } else {
                    match Command::parse(name, given) {
                        Err(error) => error.into(),
                        Ok(Command::ApplySettings(changes)) => {
                            current = changes.apply(&current, available).unwrap();
                            Outcome::committed(Commit::Applied)
                        }
                        Ok(Command::SetCapture { enabled: true, .. }) => {
                            Outcome::accept_peer_terms()
                        }
                        Ok(command @ Command::SetCapture { .. }) => {
                            let outcome = without_owner(&command, &current).unwrap();
                            without_capture(&mut expected["channel"]);
                            outcome
                        }
                        Ok(command) => without_owner(&command, &current).unwrap(),
                    }
                };
                receipt(revision, outcome)
            }
            ["presets", "rename", "2", _] => receipt(
                revision,
                Outcome::preset_saved(
                    PresetRef {
                        slot: 2,
                        revision: 2,
                    },
                    true,
                ),
            ),
            ["presets", "rename", "3", alias] => {
                let refusal = if alias == "2" {
                    PresetRefusal::InvalidAlias
                } else {
                    PresetRefusal::DuplicateAlias
                };
                let preset = PresetRef {
                    slot: 3,
                    revision: 0,
                };
                receipt(revision, Outcome::preset_refused(preset, refusal))
            }
            ["presets", "save", _] => {
                let preset = PresetRef {
                    slot: 2,
                    revision: 3,
                };
                receipt(
                    revision,
                    Outcome::preset_saved(preset, expected["status"] == "applied"),
                )
            }
            ["presets", "apply", "3"] => receipt(
                revision,
                Outcome::preset_refused(
                    PresetRef {
                        slot: 3,
                        revision: 0,
                    },
                    PresetRefusal::Empty,
                ),
            ),
            ["presets", "apply", "nowhere"] => receipt(revision, Outcome::unknown_preset()),
            ["presets", "apply", "2", ..] => {
                let preset = PresetRef {
                    slot: 2,
                    revision: 3,
                };
                let outcome = if arguments.len() > 3 {
                    Outcome::preset_refused(preset, PresetRefusal::RevisionConflict)
                } else {
                    let PresetState::Unavailable(reasons) = unavailable(&expected["error"]) else {
                        unreachable!()
                    };
                    Outcome::preset_unavailable(preset, &reasons)
                };
                receipt(revision, outcome)
            }
            ["models", "cancel"] => {
                let command = Command::CancelInstall {
                    backend: Backend::Gpu,
                };
                receipt(revision, without_owner(&command, &current).unwrap())
            }
            ["gemma", "cancel"] => receipt(
                revision,
                without_owner(&Command::CancelGemma, &current).unwrap(),
            ),
            ["overlay", "lock", _] | ["overlay", "reset-position"] => {
                receipt(revision, Outcome::desktop_overlay_unavailable())
            }
            ["overlay", "set", "off"] => {
                let output = OverlayOutput::default().to_json(&current.intent.overlay.target);
                receipt(revision, Outcome::overlay_set(false, output))
            }
            ["app", "stop", _] => {
                Receipt::accepted(INSTANCE, "<operation_id>", "<request_id>", revision)
                    .to_json()
                    .into()
            }
            ["asr", "set", ..] => {
                let Ok(Command::ApplySettings(changes)) = Command::parse(
                    "provider.apply",
                    object(&json!({ "channel": "peer", "provider": "deepgram" })),
                ) else {
                    unreachable!()
                };
                current = changes.apply(&current, available).unwrap();
                receipt(revision, Outcome::committed(Commit::Applied))
            }
            _ => continue,
        };
        assert_exact(&actual, &expected, &format!("{arguments:?}"));
        *compared.entry(arguments[0].to_owned()).or_default() += 1;
    }
    assert_eq!(
        compared,
        BTreeMap::from([
            ("app".into(), 1),
            ("asr".into(), 1),
            ("capabilities".into(), 1),
            ("command".into(), 6),
            ("gemma".into(), 1),
            ("models".into(), 1),
            ("overlay".into(), 3),
            ("presets".into(), 9),
            ("query".into(), 20),
        ])
    );
}

fn receipt(revision: u64, outcome: Outcome) -> Value {
    let mut receipt = Receipt::accepted(INSTANCE, "<operation_id>", "<request_id>", revision);
    receipt.outcome = outcome;
    receipt.to_json().into()
}

fn models() -> Vec<ModelState> {
    let dictionary = ModelAsset {
        id: "unidic-lite-1.0.8",
        name: "UniDic-lite 1.0.8",
        description: "",
        purpose: ModelPurpose::Reading,
        size_bytes: 47_356_746,
        importable: false,
        required_files: &[],
    };
    LOCAL_MODELS
        .iter()
        .copied()
        .chain([dictionary])
        .map(|asset| ModelState {
            asset,
            status: ModelStatus::Missing,
            progress_percent: None,
            failure: None,
        })
        .collect()
}

fn without_capture(channel: &mut Value) {
    for name in ["runtime_provider", "provider_status", "capture", "provider"] {
        assert!(channel.get(name).is_some(), "{name}");
        channel[name] = Value::Null;
    }
}

fn without_local_models(expected: &mut Value) {
    expected["command_choices"]["models.install.ids"] = json!([]);
    expected["models"]["local_asr"] = json!([]);
    expected["models"]["local_asr_owner_available"] = false.into();
}

fn unavailable(slot: &Value) -> PresetState {
    let reasons = slot["reasons"].as_array().unwrap();
    let problems = slot["problems"].as_array().unwrap();
    let reason = |(text, problem): (&Value, &Value)| UnavailableReason {
        message: serde_json::from_value(problem["message"].clone()).unwrap(),
        text: text.as_str().unwrap().to_owned(),
        needs: serde_json::from_value(problem["needs"].clone()).unwrap(),
    };
    PresetState::Unavailable(reasons.iter().zip(problems).map(reason).collect())
}

fn turn(phase: TurnPhase, targets: &[TargetState]) -> Turn {
    let language: Arc<str> = "en".into();
    Turn {
        id: TurnId(1),
        channel: Channel::Own,
        typed: false,
        source: Text {
            text: "typed".into(),
            language: "ko".into(),
        },
        targets: targets
            .iter()
            .map(|state| Target {
                language: language.clone(),
                state: state.clone(),
            })
            .collect(),
        phase,
        started: Time::default(),
    }
}

fn stories() -> BTreeMap<&'static str, Vec<Turn>> {
    use TargetState::{Failed, Pending, Ready};
    use TurnPhase::{Cancelled, Closed, Complete, Expired, Open};
    let one = || Ready("one".into());
    let two = || Ready("two".into());
    BTreeMap::from([
        (
            "complete",
            vec![
                turn(Open, &[Pending]),
                turn(Closed, &[Pending, Pending]),
                turn(Closed, &[Pending, two()]),
                turn(Closed, &[Pending, two()]),
                turn(Complete, &[one(), two()]),
                turn(Complete, &[one(), two()]),
            ],
        ),
        ("first seen complete", vec![turn(Complete, &[one()])]),
        (
            "blank translation",
            vec![turn(Closed, &[Ready(" ".into())]), turn(Complete, &[one()])],
        ),
        (
            "failed",
            vec![turn(TurnPhase::Failed, &[Failed]), turn(Complete, &[one()])],
        ),
        (
            "cancelled",
            vec![turn(Cancelled, &[Pending]), turn(Complete, &[one()])],
        ),
        (
            "expired",
            vec![
                turn(Closed, &[Pending]),
                turn(Expired, &[Pending]),
                turn(Complete, &[one()]),
            ],
        ),
    ])
}

fn everything(log: &mut EventLog) -> Vec<Map<String, Value>> {
    let mut follower = log
        .follow(Subscription {
            include_transcripts: true,
            include_translations: true,
            after: Some(0),
            ..Subscription::default()
        })
        .unwrap();
    let read = log.read(&mut follower);
    log.leave(follower);
    read
}

#[test]
fn a_turn_is_published_once_with_each_finished_translation() {
    let values = values("events.json");
    let stories = stories();
    assert_eq!(values["turns"].as_object().unwrap().len(), stories.len());
    for (name, story) in stories {
        let mut log = EventLog::new("instance");
        let mut lengths = Vec::new();
        for turn in &story {
            log.publish_turn(turn);
            lengths.push(log.sequence());
        }
        let expected = &values["turns"][name];
        assert_exact(&json!(lengths), &expected["after_each"], name);
        assert_exact(&json!(everything(&mut log)), &expected["events"], name);
    }
}

#[test]
fn a_typed_line_is_announced_as_in_the_recorded_session() {
    let values = values("live.json");
    let recorded = values["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|event| event["topic"] == "transcript");
    let mut expected = object(recorded.unwrap());
    expected.shift_remove("output_version");
    expected["sequence"] = 1.into();
    expected["utterance_id"] = turn_identity(TurnId(1)).into();
    let mut typed = turn(TurnPhase::Closed, &[TargetState::SourceOnly]);
    typed.typed = true;
    typed.source.text = "A typed line".into();
    let mut log = EventLog::new(INSTANCE);
    log.publish_turn(&typed);
    assert_exact(
        &json!(everything(&mut log)),
        &json!([expected]),
        "typed line",
    );
}

#[test]
fn a_follower_receives_what_it_asked_for_and_learns_of_gaps() {
    let values = values("events.json");
    let mut log = EventLog::new("instance");
    for turn in &stories()["complete"] {
        log.publish_turn(turn);
    }
    log.publish(Event::Settings { revision: 4 });
    log.publish(Event::Capture {
        channel: Channel::Peer,
    });
    assert_exact(&json!(everything(&mut log)), &values["history"], "history");

    let read = |log: &mut EventLog, request: &Value, context: &str, expected: &Value| {
        let mut subscription = json!({
            "topics": [],
            "include_transcripts": false,
            "include_translations": false,
            "after": 0,
        });
        subscription
            .as_object_mut()
            .unwrap()
            .extend(object(request));
        let mut follower = log.follow(subscribed(&subscription)).unwrap();
        let mut received = log.read(&mut follower);
        received.truncate(if context == "evicted" { 2 } else { usize::MAX });
        assert!(log.read(&mut follower).is_empty());
        log.leave(follower);
        assert_eq!(json!(received), *expected, "{context}: {request}");
    };
    for case in values["subscribers"].as_array().unwrap() {
        read(&mut log, &case["request"], "request", &case["received"]);
    }
    let mut evicted = EventLog::new("instance");
    for revision in 0..300 {
        evicted.publish(Event::Settings { revision });
    }
    for case in values["evicted"].as_array().unwrap() {
        read(
            &mut evicted,
            &json!({ "after": case["after"] }),
            "evicted",
            &case["received"],
        );
    }
}

fn subscribed(request: &Value) -> Subscription {
    Subscription {
        topics: serde_json::from_value(request["topics"].clone()).unwrap(),
        channel: match request.get("channel").and_then(Value::as_str) {
            Some("self") => Some(puripuly_messages::Channel::Own),
            Some("peer") => Some(puripuly_messages::Channel::Peer),
            _ => None,
        },
        include_transcripts: request["include_transcripts"] == true,
        include_translations: request["include_translations"] == true,
        after: request["after"].as_u64(),
        cursor_instance_id: request
            .get("cursor_instance_id")
            .and_then(Value::as_str)
            .map(str::to_owned),
    }
}

#[test]
fn operations_are_announced_as_in_the_recorded_session() {
    let values = values("live.json");
    let mut log = EventLog::new(INSTANCE);
    let mut expected = Vec::new();
    for event in values["events"].as_array().unwrap() {
        if event["topic"] != "operation" || !event["turn_id"].is_null() {
            continue;
        }
        let status = match event["status"].as_str().unwrap() {
            "applied" => Status::Applied,
            "noop" => Status::Noop,
            "rejected" => Status::Rejected,
            "action_required" => Status::ActionRequired,
            other => panic!("{other}"),
        };
        let revision = event["revision"].as_u64().unwrap();
        let mut receipt = Receipt::accepted(INSTANCE, "<operation_id>", "<request_id>", revision);
        receipt.outcome = Outcome::new(status);
        log.publish(Event::Operation {
            receipt: &receipt,
            revision,
        });
        let mut event = object(event);
        event.shift_remove("output_version");
        event["sequence"] = log.sequence().into();
        expected.push(event);
    }
    assert!(expected.len() > 20);
    assert_exact(&json!(everything(&mut log)), &json!(expected), "operations");
}

#[test]
fn a_failed_operation_and_its_log_entry_lead_to_the_same_record() {
    let record = object(&json!({
        "diagnostic_id": "0123456789abcdef",
        "severity": "error",
        "code": "settings_write_failed",
        "category": "transaction",
    }));
    let failure = Diagnostic(record.clone());
    let mut receipt = Receipt::accepted(INSTANCE, "operation", "request", 3);
    receipt.outcome = Outcome::committed(Commit::NotSaved(&failure));
    let mut log = EventLog::new(INSTANCE);
    log.publish(Event::Log { failure: &failure });
    log.publish(Event::Operation {
        receipt: &receipt,
        revision: 3,
    });
    let events = everything(&mut log);
    assert_eq!(
        Value::from(events[0].clone()),
        json!({
            "topic": "logs",
            "level": "error",
            "kind": "failure",
            "diagnostic": record,
            "sequence": 1,
            "instance_id": INSTANCE,
        })
    );
    assert_eq!(events[1]["status"], "persistence_failed");
    assert_eq!(events[1]["diagnostic_id"], record["diagnostic_id"]);
}

#[test]
fn work_of_a_later_area_is_refused_and_settings_work_is_not() {
    let settings = Settings::default();
    let area = |name: &str, arguments: Value| {
        let command = Command::parse(name, object(&arguments)).unwrap();
        without_owner(&command, &settings).map(|outcome| receipt(1, outcome))
    };
    for (name, arguments, expected) in [
        (
            "capture.set",
            json!({ "channel": "self", "enabled": true }),
            "sound",
        ),
        ("audio.test", json!({ "enabled": true }), "sound"),
        ("models.install", json!({}), "local_models"),
        (
            "models.delete",
            json!({ "model_id": LOCAL_MODELS[0].id }),
            "local_models",
        ),
        ("gpu.discover", json!({}), "gpu"),
        ("auth.login", json!({ "provider": "chatgpt" }), "accounts"),
        ("photo.test_coordinates", json!({}), "photo"),
        ("voice_input.set", json!({ "enabled": true }), "voice_input"),
    ] {
        let refused = area(name, arguments).unwrap();
        assert_eq!(refused["status"], "rejected", "{name}");
        assert_eq!(refused["terminal"], true, "{name}");
        assert_eq!(
            refused["error"],
            json!({ "code": "unavailable", "area": expected }),
            "{name}"
        );
    }
    for (name, arguments) in [
        ("text.submit", json!({ "text": "line" })),
        (
            "models.download",
            json!({ "model_id": "unidic-lite-1.0.8" }),
        ),
        ("audio.target.set", json!({ "value": "device:" })),
        ("voice_input.set", json!({ "enabled": false })),
    ] {
        assert!(area(name, arguments).is_none(), "{name}");
    }
}

#[test]
fn a_line_with_nothing_to_translate_is_refused_under_its_own_name() {
    let refused = receipt(1, Outcome::text_refused(TurnId(7)));
    let expected = json!({
        "status": "rejected",
        "error": { "code": "text_not_admitted" },
        "admission": "rejected",
        "turn_id": turn_identity(TurnId(7)),
        "child_turn_ids": [],
        "output_delivery": "unobserved",
    });
    for (name, value) in expected.as_object().unwrap() {
        assert_eq!(refused[name], *value, "{name}");
    }
}

#[test]
fn a_blocked_translation_names_what_is_missing() {
    let reason = UnavailableReason {
        message: puripuly_messages::Message::new("availability.credential_missing"),
        text: "Translation: add a key.".into(),
        needs: Some(Need::new(NeedKind::Credential, "openai_api_key")),
    };
    let blocked = receipt(1, Outcome::translation_blocked(false, false, &[reason]));
    assert_eq!(blocked["status"], "action_required");
    assert_eq!(
        blocked["error"],
        json!({
            "code": "translation_unavailable",
            "reasons": ["Translation: add a key."],
            "problems": [{
                "message": { "id": "availability.credential_missing", "values": {} },
                "needs": { "kind": "credential", "id": "openai_api_key" },
            }],
        })
    );
}
