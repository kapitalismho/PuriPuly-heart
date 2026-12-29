use crate::common::{Differences, Values, evidence, patch, stored};
use puripuly_base::Channel;
use puripuly_messages::SettingsChanges;
use puripuly_view::{Rejection, build_choices, check_listed, plan_settings, project_settings};
use puripuly_view::{inspect_availability, presets_section, unproven};
use serde_json::{Map, Value, json};

fn refusal(rejection: &Rejection) -> Value {
    json!({ "field": rejection.field, "reason": rejection.reason })
}

#[test]
fn changes_are_planned_as_today() {
    let values = Values::open("plans");
    let worlds: Vec<_> = values.list("evidence").iter().map(evidence).collect();
    let mut differences = Differences::default();
    for case in values.list("cases") {
        let name = case["name"].as_str().unwrap();
        let settings = values.settings(case);
        let world = &worlds[case["evidence"].as_u64().unwrap() as usize];
        let changes: SettingsChanges = serde_json::from_value(case["changes"].clone()).unwrap();
        let swap = case["swap"].as_str().map(|channel| match channel {
            "self" => Channel::Own,
            _ => Channel::Peer,
        });
        let plan = match plan_settings(&settings, changes, swap, world) {
            Ok(plan) => plan,
            Err(rejection) => {
                differences.compare(name, refusal(&rejection), &case["rejected"]);
                continue;
            }
        };
        if let Some(rejected) = case.get("rejected") {
            differences.compare(name, "accepted", rejected);
            continue;
        }
        let mut expected = stored(&settings);
        let mut changed = case["stored"].clone();
        if let Some(changed) = changed.as_object_mut() {
            changed.retain(|path, _| path.starts_with("intent/") || path.starts_with("state/"));
        }
        patch(&mut expected, &changed);
        differences.compare(
            &format!("{name}: stored"),
            stored(&plan.settings),
            &expected,
        );
        let flags = json!({
            "changed": plan.changed,
            "provider_changed": plan.provider_changed,
            "provider_only": plan.provider_only,
            "loopback_target": plan.loopback_target,
        });
        for (flag, value) in flags.as_object().unwrap() {
            differences.compare(&format!("{name}: {flag}"), value, &case[flag]);
        }
        let unlisted = check_listed(&settings, &plan, world).err();
        let unlisted = unlisted.as_ref().map(refusal);
        differences.compare(&format!("{name}: unlisted"), unlisted, &case["unlisted"]);

        let mut projected = project_settings(&plan.settings);
        if let Some(target) = plan.loopback_target {
            projected.values.audio_loopback_target = target;
        }
        projected.withheld.sort_unstable();
        let mut shown = values.base_values();
        shown.extend(case["values"].as_object().unwrap().clone());
        differences.compare(
            &format!("{name}: values"),
            projected.values,
            &Value::Object(shown),
        );
        differences.compare(
            &format!("{name}: withheld"),
            projected.withheld,
            &case["withheld"],
        );
    }
    differences.finish();
}

#[test]
fn an_empty_private_value_that_comes_back_keeps_the_stored_one() {
    let values = Values::open("plans");
    let private = values
        .list("cases")
        .iter()
        .find(|case| case["name"] == "private values");
    let settings = values.settings(private.unwrap());
    let shown = project_settings(&settings);
    assert_eq!(shown.values.local_llm_base_url, "");
    let world = evidence(&json!({}));
    let returned: SettingsChanges = serde_json::from_value(json!({
        "local_llm.base_url": "",
        "local_llm.extra_body_json": "",
        "stt.custom.endpoint": "",
        "stt.custom.extra_json": "",
        "photo.base_url": "",
        "photo.extra_body_json": "",
    }))
    .unwrap();
    let plan = plan_settings(&settings, returned, None, &world).unwrap();
    assert_eq!(stored(&plan.settings), stored(&settings));
    assert!(!plan.changed);

    let plan = plan_settings(
        &plan.settings,
        SettingsChanges {
            photo_base_url: Some("http://127.0.0.1:1".into()),
            ..Default::default()
        },
        None,
        &world,
    )
    .unwrap();
    let cleared = SettingsChanges {
        photo_base_url: Some(String::new()),
        ..Default::default()
    };
    let plan = plan_settings(&plan.settings, cleared, None, &world).unwrap();
    assert_eq!(plan.settings.intent.photo.base_url, "");
}

#[test]
fn choices_are_offered_as_today() {
    let values = Values::open("choices");
    let worlds: Vec<_> = values.list("evidence").iter().map(evidence).collect();
    let place =
        |list: &str, place: &Value| values.list(list)[place.as_u64().unwrap() as usize].clone();
    let first = values.list("cases")[0]["choices"]["fields"]
        .as_object()
        .unwrap();
    let mut differences = Differences::default();
    for case in values.list("cases") {
        let name = case["name"].as_str().unwrap();
        let settings = values.settings(case);
        let world = &worlds[case["evidence"].as_u64().unwrap() as usize];
        let found = inspect_availability(&settings, &settings, world);
        let mut expected = case["choices"].clone();
        let mut fields = first.clone();
        fields.extend(expected["fields"].as_object().unwrap().clone());
        let fields: Map<_, _> = fields
            .iter()
            .map(|(field, rule)| (field.clone(), place("rules", rule)))
            .collect();
        expected["fields"] = Value::Object(fields);
        expected["checked"] = true.into();
        differences.compare(
            name,
            build_choices(&settings, world, Some(&found)),
            &expected,
        );
        differences.compare(
            &format!("{name}: unproven"),
            unproven(&settings, &world.keys),
            &case["unproven"],
        );
        let reasons = |found: &puripuly_view::Availability| {
            fn written<K: ToString>(
                found: &std::collections::BTreeMap<K, Vec<puripuly_messages::UnavailableReason>>,
            ) -> Value {
                let kept = found.iter().filter(|(_, reasons)| !reasons.is_empty());
                kept.map(|(value, reasons)| {
                    let reasons = reasons
                        .iter()
                        .map(|reason| json!({ "text": reason.text, "needs": reason.needs }));
                    (value.to_string(), reasons.collect())
                })
                .collect::<Map<_, _>>()
                .into()
            }
            json!({
                "self": written(&found.own),
                "peer": written(&found.peer),
                "translation": written(&found.translation),
                "connection": written(&found.connection),
                "extension": written(&found.extension),
            })
        };
        differences.compare(
            &format!("{name}: reasons"),
            reasons(&found),
            &place("reasons", &case["reasons"]),
        );
        differences.compare(
            &format!("{name}: trusted"),
            reasons(&found.trusting(&settings, &world.keys)),
            &place("reasons", &case["trusted"]),
        );
    }
    differences.finish();
}

#[test]
fn automatic_cpu_recognition_needs_only_the_model_of_its_language() {
    use puripuly_settings::{LANGUAGES, Settings, SttProvider};
    use puripuly_view::{Evidence, ModelStatus, supports};

    let world = Evidence {
        models: crate::common::models(&Value::Null, ModelStatus::Missing),
        ..Evidence::default()
    };
    let expected = |code: &str| match code {
        "zh-CN" | "zh-TW" => Some("fun-asr-nano-2512-q8-0-transcribe-cpu"),
        "ja" => Some("kanaria-v1.0-ja-q8"),
        "ru" => Some("gigaam-v4-e2e-rnnt-q8-0-transcribe-cpu"),
        "ar" | "de" | "el" | "en" | "es" | "fr" | "it" | "nl" | "pl" | "pt" => {
            Some("cohere-transcribe-2.0-nano-q8-0-transcribe-cpu")
        }
        "ko" => Some("tinyasr-ko"),
        "vi" => Some("tinyasr-vi"),
        "th" => Some("tinyasr-th-lo"),
        "id" | "ms" => Some("tinyasr-id-ms"),
        _ => None,
    };
    for language in LANGUAGES {
        let code = language.code;
        let mut settings = Settings::default();
        settings.intent.stt.provider = SttProvider::LocalCpuAuto;
        settings.intent.peer_stt.provider = SttProvider::LocalCpuAuto;
        settings.intent.languages.source_language = code.into();
        settings.intent.languages.peer_source_language = code.into();
        let found = inspect_availability(&settings, &settings, &world);
        assert_eq!(supports("local_cpu_auto", code), expected(code).is_some());
        for reasons in [&found.own["local_cpu_auto"], &found.peer["local_cpu_auto"]] {
            let [reason] = &reasons[..] else {
                panic!("{code}: {reasons:?}");
            };
            let needs = reason.needs.as_ref().map(|need| need.id.as_str());
            assert_eq!(needs, expected(code), "{code}");
            let problem = match expected(code) {
                Some(_) => "availability.asset_missing",
                None => "availability.language_unsupported",
            };
            assert_eq!(reason.message.id, problem, "{code}");
        }
    }
}

#[test]
fn presets_are_described_as_today() {
    let values = Values::open("presets");
    let mut differences = Differences::default();
    for case in values.list("cases") {
        let name = case["name"].as_str().unwrap();
        let settings = values.settings(case);
        let world = evidence(&case["evidence"]);
        let running = |_: &_| case["running"] == true;
        differences.compare(
            name,
            presets_section(&settings, Some(&world), running),
            &case["presets"],
        );
        differences.compare(
            &format!("{name}: unchecked"),
            presets_section(&settings, None, running),
            &case["unchecked"],
        );
    }
    differences.finish();
}
