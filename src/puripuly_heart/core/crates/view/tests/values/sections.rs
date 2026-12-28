use puripuly_base::PhotoStatus;
use puripuly_messages::{Calibration, ReceiveRoute, VoicePhase};
use puripuly_settings::{CaptureTarget, PhotoCoordinates, PhotoRoute, inferred_coordinates};
use puripuly_view::{
    AccountsStatus, DashboardStatus, GemmaFailure, GemmaNotice, GpuNotice, GpuNoticeAction,
    GpuNoticeStatus, LinkParticipant, LinkPresence, LinkStatus, ListenStatus, LoopbackName,
    ManagedStatus, ModelStatus, NoticeOrder, NoticeStatus, Program, RecognitionNotice, TalkPhase,
    TalkStatus, TranslationStatus, VoiceStatus, accounts_section, captions_section,
    credentials_section, dashboard_section, direct_link_section, inspect_availability,
    loopback_options, loopback_target, loopback_value, models_section, photo_section,
    voice_control_section,
};
use serde_json::{Value, json};

use crate::common::{Differences, Values, captions, checks, evidence, flag, models, text};

#[test]
fn programs_and_outputs_are_listed_as_today() {
    let values = Values::open("sections");
    let mut differences = Differences::default();
    for (place, case) in values.list("loopback").iter().enumerate() {
        let target = |value: &Value| loopback_target(value.as_str().unwrap()).unwrap();
        let program = |found: &Value| Program {
            target: match target(&found["value"]) {
                CaptureTarget::Process(process) => process,
                other => panic!("{other:?}"),
            },
            name: text(&found["name"]).unwrap(),
            count: found["count"].as_u64().map(|count| count as u32),
            selectable: flag(found, "enabled"),
        };
        let programs: Vec<Program> = case["programs"]
            .as_array()
            .unwrap()
            .iter()
            .map(program)
            .collect();
        let outputs: Vec<String> = parsed(&case["outputs"]);
        let current = target(&case["current"]);
        let options: Vec<Value> = loopback_options(&programs, &outputs, &current)
            .into_iter()
            .map(|option| {
                let (name, known) = match option.name {
                    LoopbackName::Known(id) => (id.to_owned(), true),
                    LoopbackName::Plain(name) => (name, false),
                };
                json!({
                    "value": option.value,
                    "name": name,
                    "known": known,
                    "selectable": option.selectable,
                    "count": option.count,
                })
            })
            .collect();
        differences.compare(&format!("loopback {place}"), options, &case["options"]);
        differences.compare(
            &format!("loopback {place}: value"),
            loopback_value(&current),
            &case["value"],
        );
    }
    differences.finish();
}

fn percent(value: &Value) -> Option<u8> {
    value.as_u64().map(|percent| percent as u8)
}

fn parsed<T: serde::de::DeserializeOwned>(value: &Value) -> T {
    serde_json::from_value(value.clone()).unwrap()
}

#[test]
fn the_dashboard_reads_as_today() {
    let values = Values::open("sections");
    let mut differences = Differences::default();
    for case in values.list("dashboard") {
        let settings = values.settings(case);
        let world = evidence(&case["evidence"]);
        let blocked =
            inspect_availability(&settings, &settings, &world).trusting(&settings, &world.keys);
        let status = &case["status"];
        let (talk, listen) = (&status["talk"], &status["listen"]);
        let translation = &status["translation"];
        let starting: Vec<String> = parsed(&status["starting"]);
        let starting = |name: &str| starting.iter().any(|starting| starting == name);
        let status = DashboardStatus {
            talk: TalkStatus {
                wanted: flag(talk, "wanted"),
                active: flag(talk, "active"),
                starting: starting("self"),
                tried: flag(talk, "tried"),
                failure: text(&talk["failure"]),
                phase: match talk["phase"].as_str() {
                    Some("stopping") => TalkPhase::Stopping,
                    Some("failed") => TalkPhase::Failed,
                    _ => TalkPhase::Settled,
                },
                device: parsed(&talk["device"]),
            },
            listen: ListenStatus {
                wanted: flag(listen, "wanted"),
                active: flag(listen, "active"),
                starting: if flag(listen, "wanted") {
                    flag(listen, "starting")
                } else {
                    starting("peer")
                },
                warning: text(&listen["warning"]),
                device: parsed(&listen["device"]),
            },
            translation: TranslationStatus {
                on: flag(translation, "on"),
                starting: if flag(translation, "on") {
                    flag(translation, "starting")
                } else {
                    starting("translation")
                },
                ready: flag(translation, "ready") && !flag(translation, "needs_key"),
            },
        };
        let route = &case["route"];
        let route = if route.is_null() {
            ReceiveRoute::Off
        } else {
            parsed(route)
        };
        let shown = captions(&case["captions"]);
        differences.compare(
            case["name"].as_str().unwrap(),
            dashboard_section(&settings, &status, &shown, route, &blocked),
            &case["dashboard"],
        );
    }
    differences.finish();
}

#[test]
fn captions_read_as_today() {
    let values = Values::open("sections");
    let mut differences = Differences::default();
    for (place, case) in values.list("captions").iter().enumerate() {
        let settings = values.settings(case);
        let placement: Option<Calibration> = parsed(&case["placement"]);
        differences.compare(
            &format!("captions {place}"),
            captions_section(&settings, &captions(&case["captions"]), placement),
            &case["section"],
        );
    }
    differences.finish();
}

fn notices(status: &Value) -> NoticeStatus {
    let recognition = |found: &Value| {
        let model = || text(&found["model_id"]).unwrap();
        match found["status"].as_str().unwrap() {
            "self_loading" => RecognitionNotice::OwnLoading,
            "peer_loading" => RecognitionNotice::PeerLoading,
            "start_failed" => RecognitionNotice::StartFailed,
            "missing" => RecognitionNotice::Missing { model: model() },
            "invalid" => RecognitionNotice::Invalid { model: model() },
            "downloading" => RecognitionNotice::Downloading {
                model: model(),
                percent: percent(&found["percent"]),
            },
            "download_failed" => RecognitionNotice::DownloadFailed { model: model() },
            other => panic!("{other}"),
        }
    };
    let gpu = |found: &Value| {
        let percent = percent(&found["progress_percent"]).unwrap_or(0);
        GpuNotice {
            status: match found["status"].as_str().unwrap() {
                "discovery_failed" => GpuNoticeStatus::DiscoveryFailed,
                "unsupported" => GpuNoticeStatus::Unsupported,
                "unavailable_device" => GpuNoticeStatus::UnavailableDevice,
                "not_installed" => GpuNoticeStatus::NotInstalled,
                "invalid" => GpuNoticeStatus::Invalid,
                "installing" => GpuNoticeStatus::Installing { percent },
                "cuda_preparation" => GpuNoticeStatus::CudaPreparation { percent },
                "install_failed" => GpuNoticeStatus::InstallFailed,
                "activation_failed" => GpuNoticeStatus::ActivationFailed,
                other => panic!("{other}"),
            },
            action: found["action"].as_str().map(|action| match action {
                "install" => GpuNoticeAction::Install,
                "repair" => GpuNoticeAction::Repair,
                "reinstall" => GpuNoticeAction::Reinstall,
                "rediscover" => GpuNoticeAction::Rediscover,
                "restart" => GpuNoticeAction::Restart,
                other => panic!("{other}"),
            }),
        }
    };
    let gemma = |found: &Value| {
        let percent = percent(&found["progress_percent"]).unwrap_or(0);
        match found["status"].as_str().unwrap() {
            "checking" => GemmaNotice::Checking,
            "downloading" if found["runtime_download"].is_null() => {
                GemmaNotice::Downloading { percent }
            }
            "downloading" => GemmaNotice::DownloadingRuntime { percent },
            "preparing" => GemmaNotice::Preparing,
            "failed" if found["failure_phase"] == "runtime_files" => {
                GemmaNotice::Failed(GemmaFailure::RuntimeFiles)
            }
            "failed" if found["gpu_only"] == true => GemmaNotice::Failed(GemmaFailure::GpuOnly),
            "failed" => GemmaNotice::Failed(GemmaFailure::Other),
            "cancelled" => GemmaNotice::Cancelled,
            other => panic!("{other}"),
        }
    };
    NoticeStatus {
        managed_auth_pending: status["managed_auth_pending"] == true,
        recognition: status.get("local_stt").map(recognition),
        gpu: status.get("gpu").map(gpu),
        gemma: status.get("managed_gemma").map(gemma),
        vrchat_osc_disabled: status["vrchat_osc"] == true,
    }
}

#[test]
fn notices_keep_the_order_of_today() {
    let values = Values::open("sections");
    let mut differences = Differences::default();
    let mut order = NoticeOrder::default();
    for (place, case) in values.list("notices").iter().enumerate() {
        differences.compare(
            &format!("notices {place}"),
            order.section(&notices(&case["status"]), &captions(&case["captions"])),
            &case["notices"],
        );
    }
    differences.finish();
}

#[test]
fn direct_link_reads_as_today() {
    let values = Values::open("sections");
    let mut differences = Differences::default();
    for (place, case) in values.list("direct_link").iter().enumerate() {
        let status = &case["status"];
        let person = |found: &Value| LinkParticipant {
            number: found["number"].as_u64().unwrap() as u32,
            name: text(&found["name"]),
            presence: match found["state"].as_str().unwrap() {
                "connected" => LinkPresence::Connected,
                "preparing" => LinkPresence::Preparing,
                _ => LinkPresence::Absent,
            },
            palette_index: found["palette_index"].as_u64().map(|index| index as u32),
        };
        let status = LinkStatus {
            available: flag(status, "available"),
            active: flag(status, "active"),
            mode: parsed(&status["mode"]),
            receive_route: parsed(&status["receive_route"]),
            outgoing_ready: flag(status, "outgoing_ready"),
            notice_accepted: true,
            participants: status["participants"]
                .as_array()
                .unwrap()
                .iter()
                .map(person)
                .collect(),
            fallback_reason: text(&status["fallback_reason"]),
        };
        differences.compare(
            &format!("direct link {place}"),
            direct_link_section(&status),
            &case["section"],
        );
    }
    differences.finish();
}

#[test]
fn models_read_as_today() {
    let values = Values::open("sections");
    let mut differences = Differences::default();
    for (place, case) in values.list("models").iter().enumerate() {
        let mut found = models(&case["models"], ModelStatus::Missing);
        for model in &mut found {
            model.failure = text(&case["failures"][model.asset.id]);
            if model.status == ModelStatus::Downloading {
                model.progress_percent = percent(&case["progress"]);
            }
        }
        differences.compare(
            &format!("models {place}"),
            models_section(&found),
            &case["section"],
        );
    }
    differences.finish();
}

#[test]
fn credentials_read_as_today() {
    let values = Values::open("sections");
    let mut differences = Differences::default();
    for case in values.list("credentials") {
        let mut world = evidence(&case["evidence"]);
        world.keys.checks = checks(&case["checks"]);
        differences.compare(
            case["name"].as_str().unwrap(),
            credentials_section(&values.settings(case), &world),
            &case["section"],
        );
    }
    differences.finish();
}

#[test]
fn photo_translation_reads_as_today() {
    let values = Values::open("sections");
    let mut differences = Differences::default();
    for (place, case) in values.list("photo").iter().enumerate() {
        let status = &case["status"];
        let settings = values.settings(case);
        let photo = &settings.intent.photo;
        if photo.route == PhotoRoute::Custom && photo.coordinates == PhotoCoordinates::Auto {
            differences.compare(
                &format!("photo {place}: inferred"),
                inferred_coordinates(&photo.model),
                &status["coordinates"],
            );
        }
        let status = PhotoStatus {
            route: text(&status["route"]).map(|route| &*route.leak()),
            remaining: status["remaining"].as_i64(),
            allowance: status["allowance"].as_i64(),
            helium_remaining: status["helium_remaining"].as_i64(),
            coordinates: text(&status["coordinates"]).map(|found| &*found.leak()),
            testing: flag(case, "testing"),
        };
        differences.compare(
            &format!("photo {place}"),
            photo_section(&settings, &status),
            &case["section"],
        );
    }
    differences.finish();
}

#[test]
fn voice_control_reads_as_today() {
    let values = Values::open("sections");
    let mut differences = Differences::default();
    for (place, case) in values.list("voice_control").iter().enumerate() {
        let status = VoiceStatus {
            available: flag(&case["status"], "available"),
            capture_available: flag(&case["status"], "capture_available"),
            ready: flag(&case["status"], "ready"),
            phase: VoicePhase::Listening,
        };
        differences.compare(
            &format!("voice control {place}"),
            voice_control_section(&values.settings(case), &status, None),
            &case["section"],
        );
    }
    differences.finish();
}

#[test]
fn accounts_read_as_today() {
    let values = Values::open("sections");
    let mut differences = Differences::default();
    for (place, case) in values.list("accounts").iter().enumerate() {
        let (managed, remaining) = (&case["managed"], &case["remaining"]);
        let status = AccountsStatus {
            chatgpt: parsed(&case["chatgpt"]),
            managed: ManagedStatus {
                provider: text(&managed["provider"]),
                available: flag(managed, "available"),
                selected: flag(managed, "selected"),
                key_present: flag(managed, "credential_present"),
                in_progress: flag(managed, "in_progress"),
                trial: text(&managed["trial"]),
                remaining_visible: remaining["visible"] == true,
                remaining_percent: percent(&remaining["remaining_percent"]),
            },
            sign_in: parsed(&case["sign_in"]),
        };
        differences.compare(
            &format!("accounts {place}"),
            accounts_section(&values.settings(case), &status),
            &case["section"],
        );
    }
    differences.finish();
}
