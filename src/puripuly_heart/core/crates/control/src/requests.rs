use std::sync::Arc;
use std::time::Duration;

use puripuly_base::{Channel, PhotoStatus};
use puripuly_catalog::{
    Base as Place, Command, Diagnostic, Offered, Outcome, PresetState, Query, capabilities,
    diagnostics_health,
};
use puripuly_messages::request::{Method, RequestError, Subscription};
use puripuly_view::preset_problems;
use serde_json::{Map, Value};
use tokio::sync::mpsc;

use crate::core::{Core, Plan, Shared};
use crate::operations::{Name, Submitted};
use crate::runtime::Runtime;
use crate::schedule::{Author, Base, Lane, OpId};
use crate::voice::EXECUTE;
use crate::work;

const LONGEST_REQUEST_ID: usize = 128;
const FOLLOWED_AT_ONCE: usize = 64;

type Reply = Result<Map<String, Value>, RequestError>;

fn invalid() -> RequestError {
    RequestError::new("invalid_arguments", "Control arguments are invalid")
}

fn not_now() -> RequestError {
    RequestError::new("operation_error", "Control request could not complete")
}

fn unknown_operation() -> RequestError {
    RequestError::new(
        "unknown_or_expired_operation",
        "Operation identity is unknown or expired in this application instance",
    )
}

fn object(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        _ => unreachable!("an answer is an object"),
    }
}

impl<R: Runtime> Shared<R> {
    pub async fn answer(self: Arc<Self>, method: Method, by: Option<&'static str>) -> Reply {
        match method {
            Method::Capabilities => {
                let extensions = self.look(|core| core.evidence.clone());
                let names = extension_secrets(&extensions);
                Ok(object(capabilities(&self.instance, names.iter().copied())))
            }
            Method::Query { name, values } => {
                let query = Query::parse(&name, values).map_err(|_| invalid())?;
                if let Query::InterpretVoice { transcript } = query {
                    return Ok(self.interpret(transcript).await);
                }
                if lists_devices(&query) {
                    self.look_for_devices().await;
                }
                if matches!(query, Query::AuthStatus) {
                    self.look_at_accounts().await;
                }
                let photo = match query {
                    Query::PhotoStatus { refresh } => self.runtime.photo_status(refresh).await,
                    _ => PhotoStatus::default(),
                };
                self.query(query, &photo)
            }
            Method::Submit {
                name,
                values,
                request_id,
                expected_revision,
            } => {
                if name == "audio.target.set" {
                    self.look_for_devices().await;
                }
                self.submit_request(&name, values, request_id, expected_revision, by)
            }
            Method::Operation { operation_id } => {
                let op = self.operation(&operation_id)?;
                self.receipt(op)
            }
            Method::Wait {
                operation_id,
                timeout,
            } => {
                let op = self.operation(&operation_id)?;
                self.wait_for(op, timeout).await
            }
            Method::Cancel { operation_id } => {
                let op = self.operation(&operation_id)?;
                self.cancel_request(op).await
            }
            Method::Subscribe(_) => Err(invalid()),
        }
    }

    async fn interpret(&self, transcript: String) -> Map<String, Value> {
        let revision = self.look(|core| core.schedule.revision());
        let decision = self.runtime.interpret(transcript).await;
        let place = Place {
            instance: &self.instance,
            revision,
        };
        object(place.voice_interpretation(decision.to_json()))
    }

    fn operation(&self, id: &str) -> Result<OpId, RequestError> {
        self.look(|core| core.operations.by_id(id))
            .ok_or_else(unknown_operation)
    }

    fn receipt(&self, op: OpId) -> Reply {
        self.look(|core| {
            let record = core.operations.get(op).ok_or_else(unknown_operation)?;
            Ok(record.receipt(&self.instance).to_json())
        })
    }

    async fn wait_for(&self, op: OpId, timeout: Option<f64>) -> Reply {
        let limit = match timeout {
            Some(seconds) => Some(Duration::try_from_secs_f64(seconds).map_err(|_| invalid())?),
            None => None,
        };
        if let Some(finished) = self.look(|core| core.operations.wait(op)) {
            let told = match limit {
                Some(limit) => tokio::time::timeout(limit, finished).await.ok(),
                None => Some(finished.await),
            };
            if let Some(Ok(receipt)) = told {
                return Ok(receipt.to_json());
            }
        }
        self.receipt(op)
    }

    async fn cancel_request(self: &Arc<Self>, op: OpId) -> Reply {
        let cancellable = self.change(|core| {
            let record = core.operations.get(op).ok_or_else(unknown_operation)?;
            if record.answer.is_some() {
                return Ok(None);
            }
            if record.command == EXECUTE {
                let receipt = record.receipt(&self.instance).to_json();
                core.cancel_command(op);
                return Ok(Some(receipt));
            }
            if !record.cancellable {
                return Ok(Some(record.receipt(&self.instance).cannot_cancel()));
            }
            core.cancel(op);
            Ok(None)
        })?;
        match cancellable {
            Some(receipt) => Ok(receipt),
            None => self.wait_for(op, None).await,
        }
    }

    fn submit_request(
        self: &Arc<Self>,
        name: &str,
        values: Map<String, Value>,
        request_id: String,
        expected_revision: Option<Value>,
        by: Option<&'static str>,
    ) -> Reply {
        let length = request_id.chars().count();
        let known = Command::known(name);
        if !known || !(1..=LONGEST_REQUEST_ID).contains(&length) {
            return Err(invalid());
        }
        let base = match &expected_revision {
            None | Some(Value::Null) => Base::Any,
            Some(revision) => Base::Revision(revision.as_u64().ok_or_else(invalid)?),
        };
        let input = serde_json::json!([values, expected_revision]).to_string();
        let command = name;
        let plan = match Command::parse(name, values) {
            Ok(command) if self.look(|core| undeclared(&command, core)) => {
                let unknown = puripuly_catalog::InvalidArguments("secret name");
                Plan::answer(Outcome::from(unknown).into()).on(Lane::Ordered)
            }
            Ok(command) => work::run_command(command),
            Err(error) => Plan::answer(Outcome::from(error).into()).on(Lane::Ordered),
        };
        let mut plan = plan.based_on(base);
        if let Some(by) = by {
            plan = plan.noted("by", by);
        }
        self.change(|core| {
            if core.schedule.frozen() {
                return Err(not_now());
            }
            let name = Name::Request(request_id);
            let op = match core.submit(name, command, &input, Author::Core, plan) {
                Ok(Submitted::New(op) | Submitted::Known(op)) => op,
                Err(crate::operations::Refusal::Reused) => return Err(invalid()),
                Err(crate::operations::Refusal::Full) => return Err(not_now()),
            };
            let record = core.operations.get(op).ok_or_else(unknown_operation)?;
            Ok(record.receipt(&self.instance).to_json())
        })
    }

    fn query(&self, query: Query, photo: &PhotoStatus) -> Reply {
        if let Query::DiagnosticsHistory(given) = &query {
            return self.failures.history(given);
        }
        self.look(|core| {
            let place = Place {
                instance: &self.instance,
                revision: core.schedule.revision(),
            };
            let settings = core.settings.clone();
            let evidence = core.evidence.clone();
            let targets = &evidence.devices.loopback;
            let captures =
                [Channel::Own, Channel::Peer].map(|channel| self.capture_status(core, channel));
            let captures = Some((&captures[0], &captures[1]));
            let gpu = core.machines.gpu_answer(&settings, &core.sound);
            Ok(object(match query {
                Query::AccountsStatus => {
                    let failure = core
                        .usage_failure()
                        .map(|failure| Diagnostic(self.failures.report(failure)));
                    core.accounts_answer(place, failure.as_ref())
                }
                Query::AppStatus => place.app_status(
                    &settings,
                    captures,
                    &core.sound.tested(),
                    core.translation(),
                    core.schedule.frozen() || *self.stop_asked.borrow(),
                    self.runtime.scene().map(|scene| scene.output()).as_ref(),
                ),
                Query::AudioDevices => place.audio_devices(&settings, Some(&evidence.devices)),
                Query::AudioProcesses => place.audio_processes(&settings, targets),
                Query::AudioTarget => place.audio_target(&settings, targets),
                Query::AuthStatus => core.auth_answer(place),
                Query::CaptureChannels | Query::ProvidersStatus => {
                    place.capture_channels(&settings, captures)
                }
                Query::PeerTranslationConsent => place.peer_translation_consent(&settings),
                Query::DiagnosticsHealth => {
                    diagnostics_health(self.failures.health(), core.events.health())
                }
                Query::DiagnosticsHistory(given) => {
                    return self.failures.history(&given);
                }
                Query::GpuStatus => place.gpu_status(Some(&gpu)),
                Query::ModelsStatus => place.models_status(
                    &settings,
                    &evidence.models,
                    Some(&core.machines.gemma_answer(&self.failures)),
                    &core.machines.model_failures(&self.failures),
                ),
                Query::OscStatus => place.osc_status(core.vrchat.ports(), core.vrchat.output()),
                Query::OverlayStatus => {
                    let output = self.overlay_output(&core.captions);
                    place.overlay_status(&settings, core.captions.locked, &output)
                }
                Query::PhotoStatus { .. } => place.photo_status(&settings, photo),
                Query::Presets {
                    include_configuration,
                } => place.presets(&settings, include_configuration, |slot| {
                    let problems = preset_problems(&settings, slot, &evidence);
                    let Some(saved) = &slot.configuration else {
                        return PresetState::Unavailable(problems);
                    };
                    if !problems.is_empty() {
                        PresetState::Unavailable(problems)
                    } else if settings.matches(saved) {
                        PresetState::Matching {
                            runtime_converged: Some(core.runs(&settings)),
                        }
                    } else {
                        PresetState::Modified
                    }
                }),
                Query::SecretsPresence => {
                    let names = extension_secrets(&evidence);
                    place.secrets_presence(&evidence.keys, names, None)
                }
                Query::SettingsChoices => {
                    let ids: Vec<&str> = evidence
                        .extensions
                        .iter()
                        .flatten()
                        .map(|extension| extension.id.as_str())
                        .collect();
                    puripuly_catalog::settings_choices(
                        place,
                        &settings,
                        Offered {
                            devices: Some(&evidence.devices),
                            targets,
                            extension_ids: &ids,
                            extension_secrets: &extension_secrets(&evidence),
                            extension_errors: core.extensions.refused.len(),
                            models: &evidence.models,
                            gpu: Some(&gpu),
                        },
                    )
                }
                Query::CurrentSettings => place.current_settings(&settings),
                Query::InterpretVoice { .. } => return Err(invalid()),
                Query::VoiceInputStatus => {
                    let voice = &core.voice;
                    place.voice_input_status(voice.status.to_json(), voice.last.as_ref())
                }
            }))
        })
    }

    pub fn follow_events(
        self: &Arc<Self>,
        wanted: Subscription,
    ) -> Result<mpsc::Receiver<Map<String, Value>>, RequestError> {
        let mut follower = self
            .look(|core: &mut Core<R>| core.events.follow(wanted))
            .map_err(|_| invalid())?;
        let (events, followed) = mpsc::channel(FOLLOWED_AT_ONCE);
        let mut happened = self.happened.subscribe();
        let shared = self.clone();
        self.spawn(async move {
            'following: loop {
                happened.borrow_and_update();
                for event in shared.look(|core| core.events.read(&mut follower)) {
                    if events.send(event).await.is_err() {
                        break 'following;
                    }
                }
                tokio::select! {
                    changed = happened.changed() => if changed.is_err() { break },
                    () = events.closed() => break,
                }
            }
            shared.look(|core| core.events.leave(follower));
        });
        Ok(followed)
    }
}

fn lists_devices(query: &Query) -> bool {
    matches!(
        query,
        Query::AudioDevices | Query::AudioProcesses | Query::AudioTarget | Query::SettingsChoices
    )
}

fn undeclared<R: Runtime>(command: &Command, core: &Core<R>) -> bool {
    match command {
        Command::SetSecret { name, .. }
        | Command::DeleteSecret { name }
        | Command::VerifySecret { name, .. } => !core.declares(name),
        _ => false,
    }
}

fn extension_secrets(evidence: &puripuly_view::Evidence) -> Vec<&str> {
    evidence
        .extensions
        .iter()
        .flatten()
        .flat_map(|extension| extension.secrets.iter().map(|secret| secret.key.as_str()))
        .collect()
}
