use puripuly_base::Channel;
use puripuly_messages::{Message, UnavailableReason};
use puripuly_settings::{CaptureTarget, OverlayTarget, PhotoRoute, PresetSlot, Settings};
use puripuly_view::{
    CaptionsLifecycle, Devices, Keys, LoopbackName, LoopbackTarget, ModelPurpose, ModelState,
    PhotoStatus, Stored, TranslationStatus, loopback_options, loopback_value, photo_availability,
    render,
};
use serde_json::{Map, Value, json};

use crate::diagnostics::Diagnostic;
use crate::fields::{actual_host_api, loopback_outputs};
use crate::names::secret_names;
use crate::privacy::{private_presence, redact};
use crate::receipt::explain;

#[derive(Clone, Copy, Debug)]
pub struct Base<'a> {
    pub instance: &'a str,
    pub revision: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OverlayOutput {
    pub desired: bool,
    pub lifecycle: CaptionsLifecycle,
    pub running: bool,
    pub presented: bool,
    pub attempting: Option<OverlayTarget>,
    pub compatibility: Option<bool>,
    pub desktop_visible: bool,
    pub generation: Option<String>,
    pub failure_reason: Option<String>,
    pub failure: Option<Diagnostic>,
    pub restart_scheduled: bool,
    pub fell_back: bool,
    pub recovering: Option<String>,
    pub stopping: bool,
    pub calibrating: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PresetState {
    Matching { runtime_converged: Option<bool> },
    Modified,
    Unavailable(Vec<UnavailableReason>),
}

impl Default for OverlayOutput {
    fn default() -> Self {
        Self {
            desired: false,
            lifecycle: CaptionsLifecycle::Off,
            running: false,
            presented: false,
            attempting: None,
            compatibility: None,
            desktop_visible: false,
            generation: None,
            failure_reason: None,
            failure: None,
            restart_scheduled: false,
            fell_back: false,
            recovering: None,
            stopping: false,
            calibrating: false,
        }
    }
}

impl Base<'_> {
    pub(crate) fn answer(self, rest: Value) -> Value {
        let mut answer = Map::new();
        answer.insert("instance_id".into(), self.instance.into());
        answer.insert("revision".into(), self.revision.into());
        if let Value::Object(rest) = rest {
            answer.extend(rest);
        }
        answer.into()
    }

    pub fn current_settings(self, settings: &Settings) -> Value {
        let mut document = settings.to_json();
        if let Some(intent) = document.get_mut("intent").and_then(Value::as_object_mut) {
            intent.shift_remove("presets");
        }
        self.answer(json!({
            "private_presence": private_presence(settings),
            "settings": redact(document),
        }))
    }

    pub fn app_status(
        self,
        settings: &Settings,
        translation: TranslationStatus,
        host_pid: u32,
        stopping: bool,
    ) -> Value {
        self.answer(json!({
            "host_pid": host_pid,
            "channels": channels(settings),
            "audio_test": audio_test(),
            "translation_enabled": translation.on,
            "translation_runtime_ready": translation.ready,
            "text_translation_runtime_ready": translation.ready,
            "overlay_target": settings.intent.overlay.target,
            "stopping": stopping,
            "scene_observation": {
                "observation_succeeded": null,
                "process_present": null,
                "observation_diagnostic_id": null,
            },
        }))
    }

    pub fn capture_channels(self, settings: &Settings) -> Value {
        self.answer(json!({ "channels": channels(settings) }))
    }

    pub fn audio_devices(self, settings: &Settings, devices: Option<&Devices>) -> Value {
        self.answer(audio_devices(settings, devices).into())
    }

    pub fn audio_target(self, settings: &Settings, targets: &[LoopbackTarget]) -> Value {
        self.answer(audio_targets(settings, targets.iter()))
    }

    pub fn audio_processes(self, settings: &Settings, targets: &[LoopbackTarget]) -> Value {
        let programs = targets
            .iter()
            .filter(|target| target.value.starts_with("process:"));
        self.answer(audio_targets(settings, programs))
    }

    pub fn gpu_status(self) -> Value {
        self.answer(json!({ "state": null, "runtime": null }))
    }

    pub fn models_status(self, models: &[ModelState]) -> Value {
        self.answer(json!({
            "state": null,
            "gemma": null,
            "assets": models.iter().map(model_asset).collect::<Vec<_>>(),
        }))
    }

    pub fn overlay_status(
        self,
        settings: &Settings,
        locked: bool,
        output: &OverlayOutput,
    ) -> Value {
        let overlay = &settings.intent.overlay;
        let desktop = &overlay.desktop_flet;
        let calibration = &overlay.calibration;
        self.answer(json!({
            "target": overlay.target,
            "locked": locked,
            "settings": {
                "target": overlay.target,
                "show_translation": overlay.show_translation,
                "show_peer_original": overlay.show_peer_original,
                "desktop_size_preset": desktop.size_preset,
                "desktop_background_alpha": desktop.visual.background_alpha,
                "desktop_swap_caption_languages": desktop.swap_caption_languages,
                "calibration": {
                    "anchor": calibration.anchor,
                    "distance": calibration.distance,
                    "offset_x": calibration.offset_x,
                    "offset_y": calibration.offset_y,
                    "text_scale": calibration.text_scale,
                },
                "vr_compatibility_mode": overlay.vr_compatibility_mode,
            },
            "output": output.to_json(&overlay.target),
        }))
    }

    pub fn osc_status(self, ports: (Option<u16>, Option<u16>), output: Value) -> Value {
        self.answer(json!({ "ports": [ports.0, ports.1], "output": output }))
    }

    pub fn photo_status(self, settings: &Settings, status: &PhotoStatus) -> Value {
        let photo = &settings.intent.photo;
        let connected = status.route.as_deref();
        let mut answer = json!({
            "enabled": photo.enabled,
            "route": photo.route,
            "availability": photo_availability(photo, status),
        });
        if connected == Some("custom") {
            answer["coordinates"] = json!(status.coordinates);
        }
        if photo.route == PhotoRoute::Gemini {
            answer["helium_remaining"] = json!(status.helium_remaining);
            answer["gemini_fallback"] = json!(photo.gemini_fallback);
        }
        if matches!(connected, Some("managed" | "gemini")) && status.remaining.is_some() {
            answer["remaining"] = json!(status.remaining);
            answer["allowance"] = json!(status.allowance);
        }
        self.answer(answer)
    }

    pub fn accounts_status(self) -> Value {
        self.answer(json!({
            "chatgpt": {
                "available": false,
                "signed_in": null,
                "in_progress": null,
                "sign_in_required": null,
            },
            "managed": {},
        }))
    }

    pub fn auth_status(self, settings: &Settings) -> Value {
        self.answer(json!({
            "action": "none",
            "prompt_kind": "none",
            "failure_kind": "none",
            "consent_accepted": settings.state.peer_translation.eula_accepted,
            "challenge": null,
            "chatgpt": {
                "signed_in": null,
                "in_progress": null,
                "sign_in_required": null,
                "availability": "unavailable",
            },
        }))
    }

    pub fn peer_translation_consent(self, settings: &Settings) -> Value {
        let terms = Message::new("peer_translation_eula.body");
        self.answer(json!({
            "accepted": settings.state.peer_translation.eula_accepted,
            "terms": render(&settings.intent.ui.locale, &terms),
        }))
    }

    pub fn secrets_presence<'a>(
        self,
        keys: &Keys,
        extension_secrets: impl IntoIterator<Item = &'a str>,
        failure: Option<&Diagnostic>,
    ) -> Value {
        if failure.is_some()
            || keys
                .stored
                .values()
                .any(|stored| *stored == Stored::Unreadable)
        {
            return self.answer(json!({
                "status": "failed",
                "error": {
                    "code": failure.map_or_else(
                        || "secret_store_unavailable".into(),
                        |failure| failure.field("code"),
                    ),
                },
                "diagnostics": failure.map(Diagnostic::to_json),
            }));
        }
        let mut presence = Map::new();
        let mut effective = Map::new();
        for name in secret_names(extension_secrets) {
            let stored = keys.stored.get(name) == Some(&Stored::Present);
            presence.insert(name.to_owned(), stored.into());
            effective.insert(name.to_owned(), keys.present(name).into());
        }
        self.answer(json!({
            "status": "applied",
            "presence": presence,
            "effective_presence": effective,
        }))
    }

    pub fn voice_input_status(self, settings: &Settings) -> Value {
        self.answer(json!({
            "enabled": false,
            "hand": settings.intent.voice_input.hand,
            "generation": 0,
            "session": null,
            "seq": 0,
            "ms": 0,
            "epoch": 0,
            "turn": 0,
            "state": "disabled",
            "reason": null,
            "worker_running": false,
            "available": false,
            "capture_available": false,
            "ready": false,
            "last_command": null,
            "last_decision": null,
            "last_terminal": null,
            "last_loss": null,
            "last_execution": null,
        }))
    }

    pub fn voice_interpretation(self) -> Value {
        self.answer(json!({
            "status": "unavailable",
            "route": null,
            "reason": "classifier_not_attached",
            "settings": null,
        }))
    }

    pub fn presets(
        self,
        settings: &Settings,
        include_configuration: bool,
        mut state: impl FnMut(&PresetSlot) -> PresetState,
    ) -> Value {
        let presets = &settings.intent.presets;
        let slots: Vec<Value> = presets
            .slots
            .iter()
            .map(|entry| {
                let filled = entry.configuration.is_some() || entry.invalid_configuration;
                let state = filled.then(|| state(entry));
                let converged = match state {
                    Some(PresetState::Matching { runtime_converged }) => runtime_converged,
                    _ => None,
                };
                let mut slot = json!({
                    "slot": entry.slot,
                    "alias": entry.alias,
                    "slot_revision": entry.revision,
                    "active": presets.active_slot == Some(entry.slot),
                    "runtime_converged": converged,
                    "reasons": [],
                });
                if include_configuration {
                    let configuration = entry.configuration.as_ref();
                    slot["configuration"] =
                        configuration.map_or(Value::Null, |saved| redact(saved.to_json()));
                    if let Some(saved) = configuration {
                        slot["effective_secondary_source_language"] = settings
                            .materialize(saved)
                            .effective_secondary_source_language()
                            .into();
                    }
                }
                slot["state"] = match state {
                    None => "empty",
                    Some(PresetState::Matching { .. }) => "matching",
                    Some(PresetState::Modified) => "modified",
                    Some(PresetState::Unavailable(_)) => "unavailable",
                }
                .into();
                if let (Some(PresetState::Unavailable(reasons)), Some(slot)) =
                    (state, slot.as_object_mut())
                {
                    slot.extend(explain(&reasons));
                }
                slot
            })
            .collect();
        self.answer(json!({
            "version": presets.version,
            "active_slot": presets.active_slot,
            "slots": slots,
        }))
    }
}

impl OverlayOutput {
    pub fn to_json(&self, configured: &OverlayTarget) -> Value {
        let process = self.running.then_some(match self.lifecycle {
            CaptionsLifecycle::Off => "stopped",
            CaptionsLifecycle::Starting | CaptionsLifecycle::Recovering => "starting",
            lifecycle => lifecycle.as_str(),
        });
        let ready =
            self.running && self.presented && self.lifecycle == CaptionsLifecycle::Connected;
        json!({
            "settings_available": true,
            "desired_enabled": self.desired,
            "configured_target": configured,
            "effective_target": self.attempting.as_ref().filter(|_| ready),
            "effective_vr_compatibility_mode": self.compatibility.filter(|_| ready),
            "attempting_target": self.attempting,
            "lifecycle": self.lifecycle.as_str(),
            "runtime_active": self.running,
            "process_state": process,
            "presentation_ready": ready,
            "desktop_visible": (self.attempting == Some(OverlayTarget::Desktop))
                .then_some(self.desktop_visible),
            "generation": self.generation,
            "failure_reason": self.failure_reason,
            "failure_diagnostics": self.failure.as_ref().map(Diagnostic::to_json),
            "auto_restart_scheduled": self.restart_scheduled,
            "fallback_active": self.fell_back,
            "recovery_active": self.recovering.is_some(),
            "recovery_reason": self.recovering,
            "ingress_stopped": self.stopping,
            "calibration_draft_active": self.calibrating,
        })
    }
}

fn channels(settings: &Settings) -> Value {
    json!({
        "self": capture_channel(settings, Channel::Own),
        "peer": capture_channel(settings, Channel::Peer),
    })
}

pub(crate) fn capture_channel(settings: &Settings, channel: Channel) -> Value {
    let intent = &settings.intent;
    let (provider, route) = match channel {
        Channel::Own => (&intent.stt.provider, intent.translation.self_voice_route),
        Channel::Peer => (
            &intent.peer_stt.provider,
            intent.translation.peer_voice_route,
        ),
    };
    let direct = settings.uses_direct_voice(channel);
    let mut status = json!({
        "selected_provider": if direct { route.as_str() } else { provider.as_str() },
        "runtime_provider": null,
        "capture_attached_provider": null,
        "desired_active": false,
        "effective_active": false,
        "pending_handoff": false,
        "failure_reason": null,
        "provider_status": null,
        "capture": null,
        "provider": null,
    });
    if direct {
        status["credential_status"] = "unknown".into();
        status["credential_available"] = Value::Null;
        status["voice_channel_active"] = false.into();
        status["voice_target_failures"] = json!([]);
    }
    status
}

pub(crate) fn audio_test() -> Value {
    let channel = json!({
        "state": "off",
        "failure_reason": null,
        "failure_type": null,
        "device": {},
        "meter_level": 0.0,
        "speech_probability": 0.0,
        "speech_detected": false,
        "speech_threshold": null,
    });
    json!({
        "state": "off",
        "desired_active": false,
        "effective_active": false,
        "channels": { "self": channel, "peer": channel },
        "restore_capture": [],
    })
}

fn audio_targets<'a>(
    settings: &Settings,
    targets: impl Iterator<Item = &'a LoopbackTarget>,
) -> Value {
    let locale = &settings.intent.ui.locale;
    let label = |name: &LoopbackName| match name {
        LoopbackName::Known(id) => render(locale, &Message::new(*id)),
        LoopbackName::Plain(name) => name.clone(),
    };
    let options: Vec<Value> = targets
        .map(|target| {
            let section = if target.value.starts_with("process:") {
                "settings.desktop_audio.section.process"
            } else {
                "settings.desktop_audio.section.device"
            };
            let message = match &target.name {
                LoopbackName::Known(id) => Some(Message::new(*id)),
                LoopbackName::Plain(_) => None,
            };
            json!({
                "value": target.value,
                "label": label(&target.name),
                "description": "",
                "disabled": !target.selectable,
                "section": render(locale, &Message::new(section)),
                "message": message,
                "count": target.count,
            })
        })
        .collect();
    let current = &settings.intent.desktop_audio.capture_target;
    let selected = loopback_value(current);
    let effective = match current {
        CaptureTarget::NamedOutput(name) => name.clone(),
        _ => loopback_options(&[], &[], current)
            .iter()
            .find(|option| option.value == selected)
            .map_or_else(String::new, |option| label(&option.name)),
    };
    json!({ "options": options, "selected": selected, "effective": effective })
}

pub(crate) fn audio_devices(settings: &Settings, devices: Option<&Devices>) -> Map<String, Value> {
    let selected = &settings.intent.audio.input_host_api;
    let actual = actual_host_api(selected);
    let errors = match devices {
        Some(_) => json!({}),
        None => json!({ "microphones": "Unavailable", "loopback_outputs": "Unavailable" }),
    };
    let empty = Devices::default();
    let devices = devices.unwrap_or(&empty);
    let microphones: Vec<Value> = devices
        .microphones
        .iter()
        .map(|microphone| {
            json!({
                "name": microphone.name,
                "host_api": microphone.host_api,
                "selected_host_api": actual.is_empty() || microphone.host_api == actual,
            })
        })
        .collect();
    Map::from_iter([
        ("host_apis".to_owned(), json!(devices.host_apis)),
        ("microphones".to_owned(), microphones.into()),
        (
            "loopback_outputs".to_owned(),
            loopback_outputs(devices).collect::<Vec<_>>().into(),
        ),
        ("errors".to_owned(), errors),
        (
            "selected_input_host_api".to_owned(),
            selected.as_str().into(),
        ),
    ])
}

fn model_asset(model: &ModelState) -> Value {
    let asset = &model.asset;
    json!({
        "model_id": asset.id,
        "name": asset.name,
        "purpose": match asset.purpose {
            ModelPurpose::Recognition => "asr",
            ModelPurpose::Translation => "translation",
            ModelPurpose::Reading => "reading",
        },
        "size_bytes": asset.size_bytes,
        "status": model.status.as_str(),
        "progress_percent": model.progress_percent,
        "failure_code": model.failure,
        "importable": asset.importable,
        "required_files": asset.required_files,
        "failure_diagnostics": null,
        "recovery_diagnostics": [],
        "secondary_diagnostics": [],
    })
}
