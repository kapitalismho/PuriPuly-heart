use puripuly_base::{Channel, PhotoStatus};
use puripuly_messages::{ReceiveRoute, VoicePhase};
use puripuly_settings::{PhotoRoute, inferred_coordinates};
use puripuly_view::{
    COHERE_NANO, CaptionsStatus, DashboardStatus, Evidence, ExtensionsStatus, ModelStatus,
    NoticeOrder, NoticeStatus, RecognitionNotice, SignedIn, VoiceStatus, build_choices,
    captions_section, consent_section, credentials_section, dashboard_section, extensions_section,
    inspect_availability, models_section, photo_section, presets_section, project_settings,
    recognition_choice, settings_section, voice_control_section,
};
use serde::Serialize;
use serde_json::{Map, Value};

use crate::common::{Differences, Values, devices, models};

fn written(section: impl Serialize) -> Value {
    serde_json::to_value(section).unwrap()
}

#[test]
fn a_running_core_shows_the_same() {
    let values = Values::open("core");
    let shared = |place: &Value| values.list("shared")[place.as_u64().unwrap() as usize].clone();
    let world = Evidence {
        devices: devices(&values.document["devices"]),
        models: models(&Value::Null, ModelStatus::Missing),
        extensions: Some(Vec::new()),
        accounts: SignedIn {
            chatgpt: Some(false),
            managed: false,
        },
        ..Evidence::default()
    };
    let mut differences = Differences::default();
    for (place, case) in values.list("cases").iter().enumerate() {
        let settings = values.settings(case);
        let found = inspect_availability(&settings, &settings, &world);
        let captions = CaptionsStatus::default();
        let mut expected: Map<String, Value> = case["sections"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(name, place)| (name.clone(), shared(place)))
            .collect();
        for rule in expected["choices"]["fields"]
            .as_object_mut()
            .unwrap()
            .values_mut()
        {
            *rule = shared(rule);
        }
        let mut compare = |name: &str, actual: Value| {
            differences.compare(&format!("{place}: {name}"), actual, &expected[name]);
        };
        let revision = shared(&case["sections"]["settings"])["revision"]
            .as_i64()
            .unwrap();
        compare(
            "settings",
            written(settings_section(project_settings(&settings), revision)),
        );
        let mut choices = written(build_choices(&settings, &world, Some(&found)));
        for field in ["recognition.self", "recognition.peer"] {
            if let Some(options) = choices["fields"][field]["options"].as_array_mut() {
                options.retain(|option| option["value"] != "local_tinyasr");
            }
        }
        compare("choices", choices);
        compare(
            "presets",
            written(presets_section(&settings, Some(&world), |_| false)),
        );
        compare(
            "credentials",
            written(credentials_section(&settings, &world)),
        );
        compare("models", written(models_section(&world.models)));
        compare("consent", written(consent_section(&settings, false)));
        compare(
            "captions",
            written(captions_section(&settings, &captions, None)),
        );
        let recognizer = recognition_choice(&settings, Channel::Own);
        let missing = (recognizer == "local_cpu_auto").then(|| RecognitionNotice::Missing {
            model: COHERE_NANO.to_owned(),
        });
        let status = NoticeStatus {
            recognition: missing,
            ..NoticeStatus::default()
        };
        compare(
            "notices",
            written(NoticeOrder::default().section(&status, &captions)),
        );
        compare(
            "extensions",
            written(extensions_section(&ExtensionsStatus::default())),
        );
        let photo = &settings.intent.photo;
        let custom = photo.route == PhotoRoute::Custom;
        let coordinates = custom.then(|| inferred_coordinates(&photo.model)).flatten();
        let status = PhotoStatus {
            route: Some(photo.route.as_str()),
            coordinates: coordinates.map(|found| &*found.as_str().to_owned().leak()),
            ..PhotoStatus::default()
        };
        compare("photo", written(photo_section(&settings, &status)));
        let voice = VoiceStatus {
            available: false,
            capture_available: false,
            ready: false,
            phase: VoicePhase::Idle,
        };
        compare(
            "voice_control",
            written(voice_control_section(&settings, &voice, None)),
        );
        let mut status = DashboardStatus::default();
        status.translation.ready = true;
        let route = ReceiveRoute::Off;
        let dashboard = dashboard_section(&settings, &status, &captions, route, &found);
        compare("dashboard", written(dashboard));
    }
    differences.finish();
}
