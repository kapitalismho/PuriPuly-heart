use std::path::Path;

use puripuly_base::Channel;
use puripuly_base::speech::SourceLanguage;
use puripuly_listening::{Hearer, Service, Source, ear};
use puripuly_local::Place;
use puripuly_settings::{CaptureTarget, ProcessTarget, Settings};
use puripuly_speech::Cutting;
use serde_json::{Map, Value, json};

fn put(settings: &mut Value, path: &str, value: &Value) {
    let place = path
        .split('.')
        .fold(settings, |place, name| &mut place[name]);
    *place = value.clone();
}

fn plan(settings: &Settings, channel: Channel) -> Value {
    let peer = channel == Channel::Peer;
    let hearer = Hearer::new(settings, channel);
    let ear = ear(settings, channel, &hearer);
    let mut heard = json!({
        "threshold": ear.onset,
        "hangover": ear.hangover_ms,
        "pre_roll": ear.pre_roll_ms,
    });
    if let Cutting::ForDelivery { cloud, smart_turn } = ear.cutting {
        heard["cloud"] = cloud.into();
        heard["smart_turn"] = smart_turn.into();
    }
    let keys: Vec<_> = hearer.keys().iter().map(|key| key.name).collect();
    let mut told = json!({ "provider": hearer.provider(), "ear": heard, "keys": keys });
    if let Source::PcSound {
        target,
        output_device,
    } = Source::new(settings, channel)
    {
        told["target"] = match target {
            CaptureTarget::DefaultOutput => json!(["default_output_device", null, null]),
            CaptureTarget::NamedOutput(name) => json!(["named_output_device", name, null]),
            CaptureTarget::Process(ProcessTarget::Vrchat(program)) => {
                json!(["process", null, program])
            }
            CaptureTarget::Process(program) => panic!("{program:?} was not chosen"),
        };
        told["output"] = output_device.into();
    }
    let description = match &hearer {
        Hearer::Voice(languages) => {
            told["voice"] = json!({ "source": languages.source, "targets": languages.targets });
            return told;
        }
        Hearer::Recognizer(description) => description,
    };
    let languages = &settings.intent.languages;
    let first = if peer {
        languages.effective_peer_source()
    } else {
        languages.source_language.as_str()
    };
    let local = matches!(description.service, Service::Local { .. });
    let (mode, expected) = match &description.source {
        SourceLanguage::Fixed(language) => {
            assert_eq!(&**language, first);
            let expected = if peer {
                json!(languages.peer_expected_languages)
            } else {
                json!([language])
            };
            ("manual", expected)
        }
        SourceLanguage::Detected { expected } if peer && local => {
            assert_eq!(**expected, [first.into()]);
            ("auto", json!(languages.peer_expected_languages))
        }
        SourceLanguage::Detected { expected } => ("auto", json!(expected)),
    };
    told["mode"] = mode.into();
    told["language"] = first.into();
    told["expected"] = expected;
    told["words"] = json!(description.vocabulary);
    match &description.service {
        Service::Local { model: None, .. } => return json!({ "unsupported": true }),
        Service::Local {
            model: Some(model),
            device,
        } => {
            told["model"] = model.id().into();
            if model.place() == Place::Gpu {
                told["device"] = device.as_str().into();
            }
        }
        Service::Qwen { host, .. } => told["endpoint"] = json!(host),
        Service::FreeTier { members, .. } => {
            let members: Vec<_> = members.iter().map(|member| member.as_str()).collect();
            told["members"] = json!(members);
        }
        _ => {}
    }
    told
}

#[test]
fn settings_choose_the_same_service_as_in_python() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values/listening/plans.jsonl");
    let base = Settings::default().to_json();
    let mut cases = 0;
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let case: Map<String, Value> = serde_json::from_str(line).unwrap();
        let mut settings = base.clone();
        for (path, value) in case["patch"].as_object().unwrap() {
            put(&mut settings, path, value);
        }
        let settings = Settings::from_json(settings.as_object().unwrap()).unwrap();
        for (channel, name) in [(Channel::Own, "own"), (Channel::Peer, "peer")] {
            let mut expected = case[name].clone();
            if expected["endpoint"].is_null() {
                expected.as_object_mut().unwrap().remove("endpoint");
            }
            let made = plan(&settings, channel);
            assert_eq!(made, expected, "{name}: {line}");
        }
        cases += 1;
    }
    assert_eq!(cases, 600);
}
