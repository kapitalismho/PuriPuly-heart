use serde_json::{Map, Value, json};

use crate::privacy;

const CHANNEL: [&str; 8] = [
    "selected_provider",
    "runtime_provider",
    "capture_attached_provider",
    "desired_active",
    "effective_active",
    "pending_handoff",
    "failure_reason",
    "provider_status",
];
const CAPTURE: [&str; 9] = [
    "state",
    "generation",
    "desired_active",
    "effective_active",
    "has_source",
    "cleanup_debt",
    "closed",
    "source_open_recovered",
    "retry_available",
];
const OVERLAY: [&str; 18] = [
    "settings_available",
    "desired_enabled",
    "configured_target",
    "effective_target",
    "attempting_target",
    "lifecycle",
    "runtime_active",
    "process_state",
    "presentation_ready",
    "desktop_visible",
    "failure_reason",
    "auto_restart_scheduled",
    "fallback_active",
    "recovery_active",
    "recovery_reason",
    "ingress_stopped",
    "generation",
    "effective_vr_compatibility_mode",
];
const RECEIPT: [&str; 30] = [
    "instance_id",
    "operation_id",
    "request_id",
    "status",
    "terminal",
    "revision",
    "code",
    "current_revision",
    "diagnostic_id",
    "effect",
    "reason",
    "saved",
    "runtime_ready",
    "translation_enabled",
    "settings_changed",
    "cancel_requested",
    "cleanup_complete",
    "cleanup_outcome",
    "translation_result",
    "recognition_result",
    "output_delivery",
    "turn_id",
    "admitted",
    "model_id",
    "backend",
    "verified",
    "present",
    "category",
    "disposition",
    "verification",
];
const PROBE: [&str; 27] = [
    "translation_result",
    "recognition_result",
    "recognition_execution_result",
    "channel",
    "captured_settings_revision",
    "current_settings_revision",
    "final_event",
    "configured_provider",
    "exercised_provider",
    "recognition_scope",
    "input_samples",
    "sample_rate_hz",
    "fixture_duration_seconds",
    "configured_language",
    "source_mode",
    "accuracy",
    "capture",
    "translation",
    "captured_generation",
    "current_generation",
    "source_language",
    "target_language",
    "output_delivery",
    "display",
    "failure_category",
    "managed_access",
    "managed_remaining_percent",
];
const FAILURE: [&str; 7] = [
    "diagnostics",
    "cause_diagnostics",
    "failure_diagnostics",
    "query_diagnostics",
    "discovery_diagnostics",
    "avatar_diagnostics",
    "source_open_diagnostics",
];
const FAILURES: [(&str, usize, &str, &str); 6] = [
    (
        "secondary_diagnostics",
        4,
        "secondary_omitted_count",
        "secondary_truncated",
    ),
    (
        "recovered_diagnostics",
        8,
        "recovered_diagnostics_omitted_count",
        "recovered_failures_truncated",
    ),
    (
        "recovery_diagnostics",
        8,
        "recovery_diagnostics_omitted_count",
        "recovery_diagnostics_truncated",
    ),
    (
        "runtime_failures",
        8,
        "runtime_failures_omitted_count",
        "runtime_failures_truncated",
    ),
    (
        "service_failures",
        8,
        "service_failures_omitted_count",
        "service_failures_truncated",
    ),
    (
        "dispatch_failures",
        8,
        "dispatch_failures_omitted_count",
        "dispatch_failures_truncated",
    ),
];

static NOTHING: Value = Value::Null;

pub(crate) fn at<'a>(source: &'a Value, name: &str) -> &'a Value {
    source.get(name).unwrap_or(&NOTHING)
}

pub(crate) fn text<'a>(given: &'a Map<String, Value>, name: &str) -> &'a str {
    given.get(name).and_then(Value::as_str).unwrap_or_default()
}

pub(crate) fn pick(source: &Value, names: &[&str]) -> Map<String, Value> {
    let shown = |given: &Value| match given {
        Value::String(text) => privacy::is_label(text),
        Value::Array(_) | Value::Object(_) => false,
        _ => true,
    };
    let given = source.as_object().into_iter().flatten();
    given
        .filter(|(name, given)| names.contains(&name.as_str()) && shown(given))
        .map(|(name, given)| (name.clone(), given.clone()))
        .collect()
}

fn failures(source: &Value) -> Map<String, Value> {
    let mut found = Map::new();
    for name in FAILURE {
        if let given @ Value::Object(_) = at(source, name) {
            found.insert(name.into(), given.clone());
        }
    }
    for name in ["secondary_diagnostics_truncated", "diagnostics_truncated"] {
        if let given @ Value::Bool(_) = at(source, name) {
            found.insert(name.into(), given.clone());
        }
    }
    for (name, most, omitted, truncated) in FAILURES {
        found.extend(pick(source, &[truncated, omitted]));
        if let Value::Array(given) = at(source, name) {
            let given: Vec<_> = given.iter().filter(|item| item.is_object()).collect();
            let more = given.len().saturating_sub(most);
            found.insert(name.into(), json!(&given[..given.len() - more]));
            if more > 0 {
                let before = at(source, omitted).as_u64().unwrap_or_default();
                found.insert(omitted.into(), (before + more as u64).into());
                found.insert(truncated.into(), true.into());
            }
        }
    }
    found
}

pub(crate) fn channel(source: &Value) -> Value {
    let capture = at(source, "capture");
    let mut taken = pick(capture, &CAPTURE);
    let target = at(at(capture, "capture_target"), "kind");
    if let Some("default_output_device" | "named_output_device" | "process") = target.as_str() {
        taken.insert("target_kind".into(), target.clone());
    }
    taken.extend(failures(capture));
    let mut result = pick(source, &CHANNEL);
    result.extend(failures(source));
    result.insert("capture".into(), taken.into());
    let provider = failures(at(source, "provider"));
    if !provider.is_empty() {
        result.insert("provider".into(), provider.into());
    }
    result.into()
}

pub(crate) fn overlay(source: &Value) -> Map<String, Value> {
    let mut result = pick(source, &OVERLAY);
    result.extend(failures(source));
    result
}

fn words_only(mut result: Map<String, Value>) -> Map<String, Value> {
    result.retain(|name, given| {
        let coded = ["reason", "code", "effect", "status", "verification"];
        let word = |text: &str| {
            let mut letters = text.bytes().filter(|next| !matches!(next, b'_' | b'.'));
            let named = text.bytes().any(|next| !matches!(next, b'_' | b'.'));
            named && letters.all(|next| next.is_ascii_lowercase() || next.is_ascii_digit())
        };
        !coded.contains(&name.as_str()) || given.as_str().is_none_or(word)
    });
    result
}

pub(crate) fn receipt(source: &Value) -> Map<String, Value> {
    let mut result = words_only(pick(source, &RECEIPT));
    result.extend(failures(source));
    for name in ["error", "runtime_observation"] {
        let given = at(source, name);
        if given.is_object() {
            let mut shown = words_only(pick(given, &RECEIPT));
            if let Value::Object(channels) = at(given, "channels")
                && name == "runtime_observation"
            {
                shown.insert("channels".into(), both(channels, channel));
            }
            result.insert(name.into(), shown.into());
        }
    }
    let changed = at(source, "channel");
    if changed.is_object() {
        result.insert("channel".into(), channel(changed));
    }
    let output = at(source, "output");
    if output.is_object() {
        result.insert("output".into(), failures(output).into());
    }
    let transaction = at(source, "transaction");
    if transaction.is_object() {
        result.insert("transaction".into(), receipt(transaction).into());
    }
    let test = at(source, "audio_test");
    if test.is_object() {
        result.insert("audio_test".into(), audio_test(test));
    }
    result
}

fn both(channels: &Map<String, Value>, shown: impl Fn(&Value) -> Value) -> Value {
    let known = channels
        .iter()
        .filter(|(name, given)| matches!(name.as_str(), "self" | "peer") && given.is_object());
    known
        .map(|(name, given)| (name.clone(), shown(given)))
        .collect()
}

pub(crate) fn audio_test(source: &Value) -> Value {
    let mut result = pick(source, &["state", "desired_active", "effective_active"]);
    let tested = |given: &Value| {
        let mut shown = pick(
            given,
            &[
                "state",
                "failure_reason",
                "failure_type",
                "device_metadata_availability",
            ],
        );
        shown.extend(receipt(given));
        shown.into()
    };
    let nobody = Map::new();
    let channels = at(source, "channels").as_object().unwrap_or(&nobody);
    result.insert("channels".into(), both(channels, tested));
    result.into()
}

pub(crate) fn osc(source: &Value) -> Value {
    let mut result = pick(
        source,
        &[
            "configured_mode",
            "effective_mode",
            "query_failure",
            "discovery_observation",
            "avatar_observation",
            "local_availability",
            "destination_source",
            "receiver_available",
            "sender_available",
            "query_service_started",
            "discovered_remote_present",
        ],
    );
    result.insert("remote_delivery".into(), "unacknowledged".into());
    result.extend(failures(source));
    let published = at(source, "state_publication");
    if published.is_object() {
        let shown = pick(
            published,
            &[
                "diagnostic_id",
                "code",
                "local_send_completed",
                "local_send_requested",
                "disposition",
            ],
        );
        result.insert("state_publication".into(), shown.into());
    }
    let listener = at(source, "local_listener");
    if listener.as_object().is_some_and(|given| !given.is_empty()) {
        let mut shown = pick(listener, &["status", "observed_at"]);
        shown.entry("status").or_insert_with(|| "unknown".into());
        shown.insert(
            "vrchat_running".into(),
            Some(at(listener, "vrchat_running"))
                .filter(|given| given.is_boolean())
                .cloned()
                .into(),
        );
        result.insert("local_listener".into(), shown.into());
    }
    result.into()
}

fn osc_receipt(source: &Value) -> Map<String, Value> {
    let mut result = words_only(pick(
        source,
        &[
            "instance_id",
            "operation_id",
            "request_id",
            "status",
            "terminal",
            "revision",
            "diagnostic_id",
            "reason",
            "effect",
            "retry_started",
        ],
    ));
    result.extend(failures(source));
    if source.get("output").is_some() {
        result.insert("output".into(), osc(at(source, "output")));
    }
    result
}

fn diagnosis(source: &Value) -> Value {
    let mut result = pick(
        source,
        &[
            "state",
            "scope",
            "selected_candidate_id",
            "selection_basis",
            "cleanup_complete",
            "failure_code",
        ],
    );
    result.extend(receipt(source));
    let route = |given: &Value| -> Map<String, Value> {
        let named = ["input_host_api", "input_device"].into_iter();
        named
            .filter_map(|name| {
                let text = at(given, name).as_str()?;
                Some((name.to_owned(), privacy::label(text).into()))
            })
            .collect()
    };
    result.insert(
        "current_route".into(),
        route(at(source, "current_route")).into(),
    );
    let candidates = at(source, "candidates").as_array().into_iter().flatten();
    let candidates = candidates.take(4).map(|candidate| {
        let mut shown = pick(
            candidate,
            &[
                "id",
                "device_index",
                "current_route",
                "opened",
                "frames_received",
                "frame_count",
                "vad_sample_count",
                "silence_observed",
                "speech_detected",
                "peak_level",
                "speech_probability_min",
                "speech_probability_max",
                "speech_threshold",
                "elapsed_ms",
                "failure_code",
                "device_metadata_availability",
                "cleanup_complete",
            ],
        );
        shown.extend(receipt(candidate));
        if let Value::Array(samples) = at(candidate, "observed_speech_probabilities") {
            let samples = &samples[..samples.len().min(16)];
            shown.insert("observed_speech_probabilities".into(), json!(samples));
        }
        shown.extend(route(candidate));
        Value::from(shown)
    });
    result.insert("candidates".into(), candidates.collect());
    result.insert(
        "restoration".into(),
        pick(at(source, "restoration"), &["self", "peer"]).into(),
    );
    result.insert(
        "bounds".into(),
        pick(
            at(source, "bounds"),
            &["max_candidates", "candidate_timeout_s"],
        )
        .into(),
    );
    result.into()
}

pub(crate) fn operation(source: &Value, command: &str) -> Value {
    if command == "osc.discovery.retry" {
        return osc_receipt(source).into();
    }
    let mut result = receipt(source);
    result.extend(pick(source, &["reason", "action", "recognition"]));
    result.extend(pick(source, &PROBE));
    let error = at(source, "error");
    if error.is_object() {
        let shown = pick(error, &["code", "type", "current_revision"]);
        result.insert("error".into(), shown.into());
    }
    let diagnosed = at(source, "diagnosis");
    if diagnosed.is_object() {
        result.insert("diagnosis".into(), diagnosis(diagnosed));
    }
    if let Value::Array(targets) = at(source, "target_languages") {
        let targets: Vec<_> = targets.iter().filter(|target| target.is_string()).collect();
        result.insert(
            "target_languages".into(),
            json!(&targets[..targets.len().min(2)]),
        );
    }
    if let Value::Array(targets) = at(source, "target_results") {
        let targets = targets.iter().take(2).map(|target| {
            let mut shown = receipt(target);
            shown.extend(pick(
                target,
                &["target_language", "translation_result", "turn_id"],
            ));
            Value::from(shown)
        });
        result.insert("target_results".into(), targets.collect());
    }
    result.into()
}

pub(crate) fn accounts(source: &Value) -> Value {
    let (chatgpt, managed) = (at(source, "chatgpt"), at(source, "managed"));
    let flags = |given: &Value, names: &[&str]| -> Map<String, Value> {
        let flag = |name: &&str| Some(at(given, name)).filter(|flag| flag.is_boolean());
        names
            .iter()
            .map(|name| ((*name).to_owned(), flag(name).cloned().into()))
            .collect()
    };
    let budget = at(managed, "budget");
    let remaining = at(budget, "remaining_percent").as_u64();
    let remaining = remaining.filter(|percent| *percent <= 100);
    let availability = match (at(budget, "availability").as_str(), remaining) {
        (Some("cached"), Some(_)) => "cached",
        (Some("stale"), _) => "stale",
        _ => "unknown",
    };
    let remaining = remaining.filter(|_| availability == "cached");
    let mut signed = flags(
        chatgpt,
        &["available", "signed_in", "in_progress", "sign_in_required"],
    );
    signed.insert(
        "usage".into(),
        json!({ "availability": "unavailable", "remaining_percent": null }),
    );
    signed.extend(receipt(chatgpt));
    let provider = at(managed, "provider").as_str();
    let trial = at(managed, "trial").as_str().filter(|trial| {
        [
            "not_claimed",
            "blocked_by_other_sign_in",
            "sign_in_pending",
            "active",
            "exhausted",
            "claimed",
            "claimed_without_key",
        ]
        .contains(trial)
    });
    let mut given = Map::new();
    given.insert(
        "provider".into(),
        provider
            .filter(|name| matches!(*name, "qq" | "discord"))
            .into(),
    );
    given.extend(flags(
        managed,
        &["available", "selected", "credential_present", "in_progress"],
    ));
    given.insert("trial".into(), trial.unwrap_or("unknown").into());
    given.insert(
        "budget".into(),
        json!({
            "unit": "percent",
            "remaining_percent": remaining,
            "availability": availability,
            "freshness": "unknown",
        }),
    );
    given.extend(receipt(managed));
    json!({ "chatgpt": signed, "managed": given })
}

pub(crate) fn allowance(exhausted: bool) -> Value {
    json!({
        "unit": "submitted_prompt_turns",
        "limit": 30,
        "period": "server_utc_day",
        "remaining": null,
        "availability": "unavailable",
        "exhaustion": if exhausted { "observed" } else { "not_observed" },
    })
}

const LOCAL: [&str; 48] = [
    "state",
    "status",
    "available",
    "ready",
    "active",
    "model_id",
    "id",
    "backend",
    "device_id",
    "label",
    "name",
    "display_name",
    "description",
    "failure_code",
    "progress_percent",
    "size_bytes",
    "purpose",
    "importable",
    "installed",
    "valid",
    "integrity",
    "operation",
    "origin",
    "generation",
    "revision",
    "closed",
    "runtime_ready",
    "provider",
    "phase",
    "in_progress",
    "cancel_requested",
    "ui_state",
    "discovery_attempted",
    "discovery_failed",
    "discovery_failure_state",
    "discovery_origin",
    "pending_count",
    "configured_device_id",
    "model_resident",
    "retry_required",
    "availability",
    "pending_startups",
    "truncated",
    "close_complete",
    "pending_temporary_directories",
    "temporary_cleanup_diagnostic_id",
    "detail_rejected",
    "gpu_model_id",
];
const LOCAL_PARTS: [&str; 13] = [
    "state",
    "runtime",
    "gemma",
    "assets",
    "models",
    "devices",
    "required_files",
    "required_cpu_model_ids",
    "activities",
    "active_channels",
    "pending_channels",
    "startup_cleanup",
    "cleanup_failures",
];

fn local(source: &Value, depth: usize) -> Value {
    match source {
        _ if depth > 5 => Value::Null,
        Value::Array(items) => items
            .iter()
            .take(100)
            .map(|item| local(item, depth + 1))
            .collect(),
        Value::Object(given) => {
            let mut result = pick(source, &LOCAL);
            result.extend(receipt(source));
            for (name, part) in given {
                let nested = part.is_object() || part.is_array();
                if LOCAL_PARTS.contains(&name.as_str()) && nested {
                    result.insert(name.clone(), local(part, depth + 1));
                }
            }
            result.into()
        }
        Value::String(text) if privacy::is_label(text) => source.clone(),
        _ => Value::Null,
    }
}

pub(crate) fn query(name: &str, source: &Value) -> Value {
    let mut result = pick(
        source,
        &["instance_id", "revision", "status", "availability"],
    );
    match name {
        "auth.status" => {
            result.extend(receipt(source));
            result.extend(pick(
                source,
                &["action", "prompt_kind", "failure_kind", "consent_accepted"],
            ));
            let given = at(source, "chatgpt");
            let mut chatgpt = pick(
                given,
                &["available", "signed_in", "in_progress", "sign_in_required"],
            );
            chatgpt.extend(receipt(given));
            result.insert("chatgpt".into(), chatgpt.into());
            result.insert("login_available_locally".into(), true.into());
        }
        "consent.peer_translation" => {
            let accepted = *at(source, "accepted") == true;
            result.insert("accepted".into(), accepted.into());
            result.insert("acceptance".into(), "local_informed_click_only".into());
        }
        _ => {
            if let Value::Object(given) = local(source, 0) {
                result.extend(given);
            }
        }
    }
    result.into()
}
