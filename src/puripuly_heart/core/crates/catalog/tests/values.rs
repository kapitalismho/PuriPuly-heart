use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use puripuly_base::{Channel, Origin, PhotoStatus, Target, TargetState, Text, Time, Turn};
use puripuly_base::{TurnId, TurnPhase};
use puripuly_catalog::*;
use puripuly_messages::request::Subscription;
use puripuly_messages::{Need, NeedKind, UnavailableReason};
use puripuly_settings::Settings;
use puripuly_view::{
    Devices, Extension, Gpu, Keys, LOCAL_MODELS, LoopbackName, LoopbackTarget, ManagedStatus,
    Microphone, ModelAsset, ModelPurpose, ModelState, ModelStatus, TranslationStatus,
};
use puripuly_voice::machine::Machine;
use puripuly_voice::{Decision, Verdict};
use serde_json::{Map, Value, json};
use uuid::Uuid;

const INSTANCE: &str = "<instance_id>";
const ANONYMOUS: &str = "<anonymous_id>";
const LOOPBACK: &str = "Speakers (Example) [Loopback]";

fn values(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values/catalog")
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
fn accounts_answer_as_the_python_core() {
    let values = values("accounts.json");
    let base = Base {
        instance: INSTANCE,
        revision: 0,
    };
    let mut chosen = settings(&crate::values("privacy.json")["settings"]);
    chosen.intent.local_llm = Default::default();
    let record = |value: &Value| value.as_object().cloned().map(Diagnostic);
    for case in values["statuses"].as_array().unwrap() {
        let (own, managed) = (&case["chatgpt"], &case["managed"]);
        let failure = record(&case["auth"]["chatgpt"]["diagnostics"]);
        let chatgpt = ChatGptStatus {
            signed_in: own[0].as_bool(),
            in_progress: own[1] == json!(true),
            sign_in_required: own[2] == json!(true),
            failure: failure.as_ref(),
        };
        let percent = managed["budget"]["remaining_percent"].as_u64();
        let status = ManagedStatus {
            provider: managed["provider"].as_str().map(str::to_owned),
            available: managed["available"] == json!(true),
            selected: managed["selected"] == json!(true),
            key_present: managed["credential_present"] == json!(true),
            in_progress: managed["in_progress"] == json!(true),
            trial: managed["trial"].as_str().map(str::to_owned),
            remaining_visible: true,
            remaining_percent: percent.map(|percent| u8::try_from(percent).unwrap()),
        };
        let trouble = record(&case["accounts"]["managed"]["diagnostics"]);
        let usage = Usage {
            stale: managed["budget"]["availability"] == json!("stale"),
            failure: trouble.as_ref(),
        };
        let answer = base.accounts_status(chatgpt, &status, usage);
        assert_exact(&answer, &case["accounts"], "accounts.status");
        let auth = AuthStatus {
            action: case["action"].as_str().unwrap(),
            prompt_kind: "discord",
            failure_kind: "cancelled",
            challenge: (case["challenge"] == json!(true)).then_some(Challenge {
                operation_id: "<operation_id>",
                provider: Account::Discord,
                authorization_url: "https://example.test/authorize",
            }),
        };
        let answer = base.auth_status(&chosen, auth, chatgpt);
        assert_exact(&answer, &case["auth"], "auth.status");
    }
    let told = |outcome: Outcome| {
        let mut told = Map::from_iter([("status".to_owned(), outcome.status.as_str().into())]);
        told.extend(outcome.details);
        Value::Object(told)
    };
    let chatgpt = &values["chatgpt"];
    for (name, first) in [("first", true), ("again", false)] {
        assert_exact(
            &told(Outcome::chatgpt_signed_in(first)),
            &chatgpt[name],
            name,
        );
    }
    for (code, expected) in chatgpt["refused"].as_object().unwrap() {
        let failure = record(&expected["diagnostics"]).unwrap();
        let answer = told(Outcome::chatgpt_not_signed_in(code, &failure));
        assert_exact(&answer, expected, code);
    }
    for case in values["chatgpt_out"].as_array().unwrap() {
        let flag = |index: usize| case[index] == json!(true);
        let failure = record(&case[2]["diagnostics"]);
        let answer = Outcome::chatgpt_signed_out(flag(0), flag(1), failure.as_ref());
        assert_exact(&told(answer), &case[2], "chatgpt out");
    }
    let saved = Outcome::committed(Commit::Applied);
    let answer = told(Outcome::signed_in(saved, Account::Discord));
    assert_exact(&answer, &values["discord"], "discord");
    for (name, status, reason) in [
        (
            "qq_pending",
            Status::ActionRequired,
            "resolve_pending_authorization",
        ),
        ("qq_refused", Status::Rejected, "authorization_failed"),
    ] {
        let answer = told(Outcome::not_signed_in(status, Account::Qq, reason));
        assert_exact(&answer, &values[name], name);
    }
}

fn no_voice_input() -> Value {
    Machine::new(Uuid::nil()).status().to_json()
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
    let undecided = Decision {
        verdict: Verdict::Unavailable("classifier_not_attached".into()),
        route: None,
    };
    let ordinary = &values["ordinary"];
    let photo = PhotoStatus::default();
    let empty = object(&json!({}));
    for (name, expected) in ordinary.as_object().unwrap() {
        let answer = match Query::parse(name, empty.clone()).unwrap() {
            Query::CaptureChannels | Query::ProvidersStatus => base.capture_channels(&chosen, None),
            Query::GpuStatus => base.gpu_status(None),
            Query::ModelsStatus => base.models_status(&[], None, &ModelFailures::new()),
            Query::PhotoStatus { .. } => base.photo_status(&chosen, &photo),
            Query::VoiceInputStatus => base.voice_input_status(no_voice_input(), None),
            other => panic!("{other:?}"),
        };
        assert_exact(&answer, expected, name);
    }
    assert_exact(
        &base.voice_interpretation(undecided.to_json()),
        &values["interpret"],
        "interpret",
    );

    let mut direct = chosen.clone();
    let route = puripuly_settings::VoiceRoute::GeminiLiveTranslate;
    direct.intent.translation.self_voice_route = route;
    direct.intent.translation.peer_voice_route = route;
    assert_exact(
        &base.capture_channels(&direct, None),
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
        models: &models(),
        ..Offered::default()
    };
    let models = models();
    let off = CaptureStatus::default();
    let captures = Some((&off, &off));
    let idle_gemma = GemmaState {
        state: "idle",
        ..GemmaState::default()
    };
    let idle_gpu = GpuState {
        phase: "inactive",
        origin: "settings",
        ..GpuState::default()
    };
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
                        let mut choices = settings_choices(base, &current, offered);
                        if let Some(stt) = choices["providers"]["stt"].as_array_mut() {
                            stt.retain(|provider| provider != "local_tinyasr");
                        }
                        for key in ["stt.provider", "peer_stt.provider"] {
                            if let Some(list) = choices["choices"][key].as_array_mut() {
                                list.retain(|provider| provider != "local_tinyasr");
                            }
                        }
                        choices
                    }
                    Query::CaptureChannels => {
                        for channel in ["self", "peer"] {
                            narrowed_capture(&mut expected["channels"][channel]);
                        }
                        base.capture_channels(&current, captures)
                    }
                    Query::GpuStatus => {
                        let actual = base.gpu_status(Some(&idle_gpu));
                        narrowed(&mut expected["runtime"], &actual["runtime"]);
                        actual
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
                        let actual =
                            base.models_status(&models, Some(&idle_gemma), &ModelFailures::new());
                        narrowed(&mut expected["state"], &actual["state"]);
                        actual
                    }
                    Query::PhotoStatus { .. } => {
                        let status = PhotoStatus {
                            route: Some("managed"),
                            ..PhotoStatus::default()
                        };
                        base.photo_status(&current, &status)
                    }
                    Query::SecretsPresence => base.secrets_presence(&Keys::default(), [], None),
                    Query::VoiceInputStatus => base.voice_input_status(no_voice_input(), None),
                    Query::AppStatus => {
                        let seen = &expected["scene_observation"];
                        let scene = json!({
                            "process_observation_succeeded": seen["observation_succeeded"],
                            "process_present": seen["process_present"],
                            "observation_diagnostic_id": seen["observation_diagnostic_id"],
                        });
                        let actual = base.app_status(
                            &current,
                            captures,
                            &AudioTest::default(),
                            TranslationStatus {
                                ready: true,
                                ..TranslationStatus::default()
                            },
                            false,
                            Some(&scene),
                        );
                        expected["host_pid"] = std::process::id().into();
                        for channel in ["self", "peer"] {
                            narrowed_capture(&mut expected["channels"][channel]);
                        }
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
                        Ok(Command::SetCapture { channel, .. }) => {
                            narrowed_capture(&mut expected["channel"]);
                            Outcome::capture(&current, channel, &off, None)
                        }
                        Ok(Command::RetryAudio) => Outcome::nothing_to_retry(),
                        Ok(command) => panic!("{command:?}"),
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
                receipt(revision, Outcome::install_called_off(Backend::Gpu, false))
            }
            ["gemma", "cancel"] => receipt(revision, Outcome::gemma_called_off(false)),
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
            ("query".into(), 22),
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
        .filter(|asset| !asset.id.starts_with("tinyasr-"))
        .chain([dictionary])
        .map(|asset| ModelState {
            asset,
            status: if model_backend(asset.id) == Backend::Gpu {
                ModelStatus::Unchecked
            } else {
                ModelStatus::Missing
            },
            progress_percent: None,
            failure: None,
        })
        .collect()
}

fn narrowed(expected: &mut Value, actual: &Value) {
    let known = actual.as_object().unwrap();
    expected
        .as_object_mut()
        .unwrap()
        .retain(|name, _| known.contains_key(name));
}

fn narrowed_capture(channel: &mut Value) {
    channel["runtime_provider"] = Value::Null;
    channel["provider_status"] = "detached".into();
    channel["provider"] = Value::Null;
    let capture = channel["capture"].as_object_mut().unwrap();
    capture.retain(|name, _| {
        [
            "state",
            "desired_active",
            "effective_active",
            "failure_reason",
            "has_source",
            "failure_diagnostics",
            "target_reason",
            "retry_available",
        ]
        .contains(&name.as_str())
    });
    capture.insert("provider_status".into(), "detached".into());
    capture.insert("provider_id".into(), Value::Null);
    capture.insert("device".into(), Value::Null);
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
        place: TurnId(1),
        after: None,
        channel: Channel::Own,
        origin: Origin::Spoken,
        heard: Arc::default(),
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
    typed.origin = Origin::Typed;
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

fn narrowed_deeply(expected: &mut Value, actual: &Value) {
    match (expected, actual) {
        (Value::Object(expected), Value::Object(actual)) => {
            expected.retain(|name, _| actual.contains_key(name));
            for (name, value) in expected {
                narrowed_deeply(value, &actual[name]);
            }
        }
        (Value::Array(expected), Value::Array(actual)) => {
            for (expected, actual) in expected.iter_mut().zip(actual) {
                narrowed_deeply(expected, actual);
            }
        }
        _ => {}
    }
}

fn without_failures(value: &mut Value) {
    match value {
        Value::Object(fields) => {
            fields.remove("failure_category");
            fields.remove("diagnostic_id");
            for (name, value) in fields {
                if ["diagnostics", "failure_diagnostics"].contains(&name.as_str()) {
                    *value = (!value.is_null()).into();
                } else {
                    without_failures(value);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(without_failures),
        _ => {}
    }
}

const NOT_TOLD: &[&str] = &[
    "admission_reason",
    "capture_target",
    "cleanup_debt",
    "closed",
    "device_type",
    "effective_delivery_profile",
    "effective_language",
    "effective_vad_hangover_ms",
    "generation",
    "has_loop_task",
    "has_vad",
    "language",
    "memory_free_bytes",
    "memory_total_bytes",
    "registry_index",
    "requested_delivery_profile",
    "requested_language",
    "requested_vad_hangover_ms",
    "resolved_target",
    "runtime_signature",
    "smart_turn_availability",
    "source_open_diagnostics",
    "source_open_recovered",
    "target_status",
];

fn assert_told(outcome: Outcome, expected: &Value, added: &[&str], context: &str) {
    let mut actual = receipt(1, outcome);
    let mut expected = expected.clone();
    let known = expected.as_object().unwrap();
    actual
        .as_object_mut()
        .unwrap()
        .retain(|name, _| known.contains_key(name));
    without_failures(&mut actual);
    without_failures(&mut expected);
    let mut both = actual.clone();
    narrowed_deeply(&mut both, &expected);
    let only_in = |one: &Value, other: &Value| -> BTreeSet<String> {
        let known = names_of(other);
        let names = names_of(one).into_iter();
        names.filter(|name| !known.contains(name)).collect()
    };
    let known = |names: &BTreeSet<String>, known: &[&str]| {
        names.iter().all(|name| known.contains(&name.as_str()))
    };
    let (extra, missing) = (only_in(&actual, &expected), only_in(&expected, &actual));
    assert!(known(&extra, added), "{context}: {extra:?}");
    assert!(known(&missing, NOT_TOLD), "{context}: {missing:?}");
    narrowed_deeply(&mut expected, &actual);
    assert_exact(&both, &expected, context);
}

fn names_of(value: &Value) -> Vec<String> {
    match value {
        Value::Object(fields) => fields
            .iter()
            .flat_map(|(name, value)| std::iter::once(name.clone()).chain(names_of(value)))
            .collect(),
        Value::Array(items) => items.iter().flat_map(names_of).collect(),
        _ => Vec::new(),
    }
}

fn some_failure() -> Diagnostic {
    Diagnostic(object(
        &json!({ "code": "code", "category": "unknown", "diagnostic_id": "one" }),
    ))
}

fn list(value: &Value) -> &Vec<Value> {
    value.as_array().unwrap()
}

fn channel_of(value: &Value) -> Channel {
    if value == "self" {
        Channel::Own
    } else {
        Channel::Peer
    }
}

#[test]
fn an_audio_test_is_answered_as_python_answers_it() {
    let tested = |state: &Value, reason| {
        let state = match state.as_str().unwrap() {
            "off" => TestState::Off,
            "pending" => TestState::Pending,
            "ready" => TestState::Ready,
            "failed" => TestState::Failed,
            _ => TestState::Stopping,
        };
        let (ready, failed) = (state == TestState::Ready, state == TestState::Failed);
        TestedChannel {
            state,
            failure_reason: failed.then_some(reason),
            failure: failed.then(some_failure),
            device: None,
            level: if ready { 0.25 } else { 0.0 },
            probability: if ready { 0.75 } else { 0.0 },
            speech: ready,
            threshold: (state != TestState::Off).then_some(0.5),
        }
    };
    let cases = values("sound.json");
    for case in list(&cases["tests"]) {
        let test = AudioTest {
            own: tested(&case["self"], "no_audio_frames"),
            peer: tested(&case["peer"], "target_unavailable"),
            restore: Vec::new(),
        };
        let context = format!("{} {}", case["self"], case["peer"]);
        assert_told(
            Outcome::audio_test_started(&test),
            &case["answer"],
            &[],
            &context,
        );
    }
}

#[test]
fn the_microphone_check_tries_the_same_routes_in_the_same_order() {
    let found: Vec<(&str, &str)> = vec![
        ("MME", "Microphone (USB)"),
        ("MME", "Steam Streaming Microphone"),
        ("Windows WASAPI", "Virtual Desktop Audio"),
        ("Windows WASAPI", "Headset (Example)"),
        ("Windows WASAPI", "Steam Streaming Microphone"),
        ("Windows DirectSound", "Headset (Example)"),
        ("Windows WASAPI", "PICO Streaming Virtual Audio"),
    ];
    let cases = values("sound.json");
    for case in list(&cases["candidates"]) {
        let text = |name: &str| case[name].as_str().unwrap();
        let current = case["current"].as_u64().map(|index| index as usize);
        let listed = found
            .iter()
            .enumerate()
            .map(|(index, (host_api, device))| Candidate {
                host_api: (*host_api).into(),
                device: (*device).into(),
                index,
                current: current == Some(index),
            })
            .collect();
        let chosen: Vec<_> = candidates(listed, text("host_api"), text("device"))
            .iter()
            .map(|candidate| candidate.index)
            .collect();
        assert_eq!(json!(chosen), case["chosen"], "{case}");
    }
}

#[test]
fn the_microphone_check_is_answered_as_python_answers_it() {
    let sample = |level, probability| TriedSample {
        level,
        probability,
        speech: probability >= 0.5,
    };
    let (quiet, loud, spoken) = (sample(0.0005, 0.1), sample(0.3, 0.2), sample(0.4, 0.9));
    let cases = values("sound.json");
    for case in list(&cases["diagnoses"]) {
        let current = case["current"].as_u64().map(|index| index as usize);
        let tried: Vec<Tried> = list(&case["tried"])
            .iter()
            .enumerate()
            .map(|(index, route)| {
                let (opened, samples) = match route.as_str().unwrap() {
                    "refused" => (false, vec![]),
                    "opened" => (true, vec![]),
                    "quiet" => (true, vec![quiet, quiet]),
                    "loud" => (true, vec![quiet, loud]),
                    "broken" => (true, vec![quiet, loud, spoken]),
                    _ => (true, vec![quiet, loud, spoken]),
                };
                let failure_code = match route.as_str().unwrap() {
                    "refused" => Some("source_open_failed"),
                    "broken" => Some("capture_failed"),
                    _ => None,
                };
                Tried {
                    opened,
                    frames: samples.len() as u32,
                    threshold: (!samples.is_empty()).then_some(0.5),
                    samples,
                    failure_code,
                    failure: failure_code.map(|_| some_failure()),
                    ..Tried::new(Candidate {
                        host_api: "MME".into(),
                        device: format!("Microphone {index}"),
                        index,
                        current: current == Some(index),
                    })
                }
            })
            .collect();
        let ended = |channel: &str| {
            if !list(&case["running"]).contains(&channel.into()) {
                Restoration::NotNeeded
            } else if case["restores"] == true {
                Restoration::Restored
            } else {
                Restoration::Failed
            }
        };
        let diagnosis = Diagnosis {
            host_api: "MME".into(),
            device: "Microphone 0".into(),
            failure_code: match current {
                _ if tried.is_empty() => Some("no_input_candidates"),
                None => Some("input_route_unavailable"),
                Some(_) => None,
            },
            tried,
            own: ended("self"),
            peer: ended("peer"),
            cancelled: false,
        };
        let context = case["tried"].to_string();
        assert_told(
            Outcome::from(&diagnosis),
            &case["answer"],
            &["device"],
            &context,
        );
    }
}

#[test]
fn a_recognition_probe_is_answered_as_python_answers_it() {
    let cases = values("sound.json");
    for case in list(&cases["probes"]) {
        let mut chosen = settings(&values("privacy.json")["settings"]);
        chosen.intent.stt.provider = serde_json::from_value(case["provider"].clone()).unwrap();
        chosen.intent.languages.source_language = "ko".into();
        let heard = |result| RecognitionProbe::Heard {
            provider: case["answer"]["exercised_provider"]
                .as_str()
                .unwrap()
                .into(),
            samples: 19_110,
            rate: 16_000,
            result,
        };
        let probe = match case["name"].as_str().unwrap() {
            "nothing" => heard(Probed::Empty(some_failure())),
            "broken" => RecognitionProbe::Failed(some_failure()),
            "cancelled" => RecognitionProbe::Cancelled,
            _ => heard(Probed::Succeeded),
        };
        let revision = |index: usize| case["revisions"][index].as_u64().unwrap();
        let outcome =
            Outcome::recognition_probe(&chosen, Channel::Own, (revision(0), revision(1)), probe);
        let mut expected = case["answer"].clone();
        for generation in ["captured_generation", "current_generation"] {
            expected[generation] = Value::Null;
        }
        assert_told(outcome, &expected, &[], &case["name"].to_string());
    }
}

#[test]
fn a_capture_is_answered_as_python_answers_it() {
    let chosen = settings(&values("privacy.json")["settings"]);
    let cases = values("sound.json");
    for case in list(&cases["captures"]) {
        let channel = channel_of(&case["channel"]);
        let state = match case["state"].as_str().unwrap() {
            "stopped" => CaptureState::Stopped,
            "running" => CaptureState::Running,
            _ => CaptureState::Faulted,
        };
        let text = |name: &str| case[name].as_str().map(str::to_owned);
        let status = CaptureStatus {
            state,
            wanted: state != CaptureState::Stopped,
            provider: case["answer"]["channel"]["runtime_provider"]
                .as_str()
                .map(str::to_owned),
            provider_failed: case["reason"] == "provider_failed",
            failure_reason: text("reason"),
            target_reason: text("target_reason"),
            can_retry: !case["target_reason"].is_null(),
            ..CaptureStatus::default()
        };
        let action =
            (!case["target_reason"].is_null()).then_some("select_available_capture_target");
        let outcome = Outcome::capture(&chosen, channel, &status, action);
        let mut expected = case["answer"].clone();
        expected["channel"]["provider"] = Value::Null;
        assert_told(outcome, &expected, &["device"], &case.to_string());
    }
}

#[test]
fn a_search_for_gpus_is_answered_as_python_answers_it() {
    let cases = values("sound.json");
    for case in list(&cases["gpus"]) {
        let name = case["name"].as_str().unwrap();
        let (state, failure) = match name {
            "found" => ("not_installed", None),
            "none" => ("unsupported", Some("unsupported")),
            _ => ("discovery_failed", Some("discovery_failed")),
        };
        let gpu = GpuFound {
            id: "Vulkan0".into(),
            name: "Vulkan0".into(),
            description: "Example GPU".into(),
            registry_index: 0,
            device_type: "gpu".into(),
            memory_total_bytes: 1024,
            memory_free_bytes: 512,
        };
        let found = GpuState {
            state: Some(state),
            devices: (name == "found").then_some(gpu).into_iter().collect(),
            looked: true,
            look_failure: failure,
            origin: "settings",
            ..GpuState::default()
        };
        assert_told(
            Outcome::gpus_looked_for(&found),
            &case["gpu.discover"],
            &[],
            name,
        );
        assert_told(
            Outcome::gpu_retried(&found),
            &case["models.retry"],
            &[],
            name,
        );
    }
}

#[test]
fn an_installation_is_answered_as_python_answers_it() {
    let cases = values("sound.json");
    for case in list(&cases["installs"]) {
        let cancelled = case["cancelled"] == true;
        let names = |list: &Value| !list.as_array().unwrap().is_empty();
        let code = if cancelled { "cancelled" } else { "disk_full" };
        let result = Installed {
            installed: names(&case["installed"])
                .then_some("local_kanaria")
                .into_iter()
                .collect(),
            failed: names(&case["failed"])
                .then(|| ("local_kanaria", code.to_owned()))
                .into_iter()
                .collect(),
            cancelled,
            failures: Vec::new(),
        };
        let context = case.to_string();
        assert_told(
            Outcome::installed(result, Value::Null),
            &case["answer"],
            &[],
            &context,
        );
    }
}
