use std::sync::Arc;
use std::time::Duration;

use puripuly_base::{Channel, Failure, FailureCategory};
use puripuly_captions as captions;
use puripuly_captions::CalibrationEdit;
use puripuly_catalog::{
    Area, Base as Place, Command, Diagnostic, Outcome, OverlayOutput, Status, TargetProbe,
};
use puripuly_messages::{Message, Need, NeedKind, UnavailableReason, Verification};
use puripuly_secrets::Secret;
use puripuly_settings::{Connection, OverlaySize, Settings, VerifiedProvider};
use puripuly_translation::extension::Extensions;
use puripuly_translation::{Request, Secret as ServiceKey, verification_message};
use puripuly_view::{Check, KeyCheck, Keys, ManagedKey, Scope, credential, model_failure};
use puripuly_vrchat::RediscoveryOutcome;
use serde_json::{Value, json};

use crate::answer::Answer;
use crate::core::{Core, Done, Edited, Plan, Shared, Then};
use crate::edits;
use crate::publish::{dictionary_model, lifecycle, overlay_target};
use crate::runtime::{Configuration, DictionaryAction, Runtime, Submission};
use crate::schedule::{Lane, Resource, SessionId};
use crate::service::{self, Account};

const LINE_SETTLES_WITHIN: Duration = Duration::from_secs(10);
const FAILED: &str = "operation.failed";

pub(crate) fn known_provider(name: &str) -> Option<VerifiedProvider> {
    VerifiedProvider::parse(credential(name)?.provider?)
}

pub(crate) fn stop<R: Runtime>() -> Plan<R> {
    Plan::act(Lane::Free, |shared: Arc<Shared<R>>| async move {
        shared.stop_asked.send_replace(true);
        Ok(Outcome::stopping().into())
    })
}

pub(crate) fn without_owner<R: Runtime>(command: Command) -> Plan<R> {
    let lane = match &command {
        Command::SetCapture {
            channel, enabled, ..
        } => capture_lane(*channel, *enabled),
        Command::TestAudio { enabled: false }
        | Command::CancelInstall { .. }
        | Command::CancelDownload { .. }
        | Command::DownloadModel { .. }
        | Command::ImportModel { .. }
        | Command::DeleteModel { .. }
        | Command::ProbeRecognition { .. }
        | Command::TestPhotoCoordinates
        | Command::CancelGemma => Lane::Free,
        _ => Lane::Ordered,
    };
    Plan::act(lane, move |shared: Arc<Shared<R>>| async move {
        let settings = shared.look(|core| core.settings.clone());
        let outcome = puripuly_catalog::without_owner(&command, &settings)
            .unwrap_or_else(|| Outcome::unavailable(Area::Sound));
        Ok(outcome.into())
    })
}

fn capture_lane(channel: Channel, on: bool) -> Lane {
    let resource = match channel {
        Channel::Own => Resource::Talk,
        Channel::Peer => Resource::Listen,
    };
    Lane::Switch { resource, on }
}

pub(crate) fn capture<R: Runtime>(
    channel: Channel,
    enabled: bool,
    accept_terms: bool,
    by_person: bool,
) -> Plan<R> {
    let command = Command::SetCapture {
        channel,
        enabled,
        accept_terms,
    };
    if !enabled {
        return without_owner(command);
    }
    let unavailable = || Answer::from(Outcome::unavailable(Area::Sound));
    Plan::change(move |held| {
        let blocked = held
            .survey
            .blocked
            .recognition_blocks(held.settings, channel);
        if by_person && let Some(answer) = key_rejected(blocked, &held.evidence.keys) {
            return Edited::Answer(answer);
        }
        if channel == Channel::Own || held.settings.state.peer_translation.eula_accepted {
            return Edited::Answer(unavailable());
        }
        if !accept_terms {
            return Edited::Answer(Outcome::accept_peer_terms().into());
        }
        let mut settings = held.settings.clone();
        settings.state.peer_translation.eula_accepted = true;
        Edited::shaped(settings, move |answer| {
            if answer.saved() {
                unavailable().with("consent_accepted", true)
            } else {
                answer.with("consent_accepted", false)
            }
        })
    })
    .on(capture_lane(channel, true))
}

pub(crate) fn voice_input<R: Runtime>(
    enabled: bool,
    hand: Option<puripuly_settings::Hand>,
) -> Plan<R> {
    let told = move |settings: &Settings| -> Answer {
        if enabled {
            return Outcome::unavailable(Area::VoiceInput).into();
        }
        let mut status = Place {
            instance: "",
            revision: 0,
        }
        .voice_input_status(settings);
        if let Some(status) = status.as_object_mut() {
            status.shift_remove("instance_id");
            status.shift_remove("revision");
        }
        Answer::applied().with("voice_input", status)
    };
    Plan::change(move |held| {
        let mut settings = held.settings.clone();
        let voice = &mut settings.intent.voice_input;
        voice.enabled = enabled;
        voice.hand = hand.unwrap_or(voice.hand);
        let answer = told(&settings);
        if settings == *held.settings {
            return Edited::Answer(answer);
        }
        Edited::shaped(settings, |saved| if saved.saved() { answer } else { saved })
    })
}

pub(crate) fn translate<R: Runtime>(on: bool, by_person: bool) -> Plan<R> {
    let lane = Lane::Switch {
        resource: Resource::Translation,
        on,
    };
    Plan::act(lane, move |shared: Arc<Shared<R>>| async move {
        if !on {
            let failures = shared.set_translating(false).await;
            return Ok(shared.translation_answer(&failures));
        }
        if by_person && let Some(answer) = shared.look(sign_in_needed) {
            return Ok(answer);
        }
        let settings = shared.look(|core| core.settings.clone());
        let renewed = shared.renew_service(&settings).await;
        if renewed.is_err() || !shared.look(|core| core.ready()) {
            if let Err(failure) = &renewed {
                shared.failures.report(failure);
            }
            shared.set_translating(false).await;
            return Ok(shared.look(|core| {
                let reasons = Check {
                    committed: &settings,
                    evidence: &core.evidence,
                    doubted: &Default::default(),
                }
                .inspect(&settings, Scope::Translation);
                Outcome::translation_blocked(core.translating, core.ready(), &reasons).into()
            }));
        }
        let failures = shared.set_translating(true).await;
        Ok(shared.translation_answer(&failures))
    })
}

fn sign_in_needed<R>(core: &mut Core<R>) -> Option<Answer> {
    let needed = |message: Message, id: &str| {
        Answer::refused(Status::ActionRequired, "sign_in_required", message)
            .needing(NeedKind::Account, id)
    };
    let connection = &core.settings.intent.translation.connection;
    if *connection == Connection::Chatgpt && !core.evidence.accounts.chatgpt {
        return Some(needed(
            Message::new("availability.chatgpt_sign_in"),
            "chatgpt",
        ));
    }
    if let Some(account) = Account::of(connection)
        && core.evidence.managed_key(account) == ManagedKey::Missing
    {
        let message = Message::new("availability.managed_account_missing")
            .with("scope", Message::new("availability.scope.translation"));
        return Some(needed(message, account.as_str()));
    }
    let survey = core.survey();
    key_rejected(
        survey.blocked.translation_blocks(&core.settings),
        &core.evidence.keys,
    )
}

pub(crate) fn key_rejected(reasons: &[UnavailableReason], keys: &Keys) -> Option<Answer> {
    let rejected = |need: &Need| keys.rejected(&need.id);
    reasons
        .iter()
        .find(|reason| reason.needs.as_ref().is_some_and(rejected))
        .map(|reason| Answer::blocked("credential_rejected", reason))
}

pub(crate) trait Managed {
    fn managed_key(&self, account: Account) -> ManagedKey;
}

impl Managed for puripuly_view::Evidence {
    fn managed_key(&self, account: Account) -> ManagedKey {
        match account {
            Account::Discord => self.managed.discord,
            Account::Qq => self.managed.qq,
        }
    }
}

pub(crate) fn say<R: Runtime>(text: String) -> Plan<R> {
    Plan::act(Lane::Line, move |shared: Arc<Shared<R>>| async move {
        match shared.runtime.submit_line(&text).await {
            Submission::Admitted { turn, settled } => {
                let _ = tokio::time::timeout(LINE_SETTLES_WITHIN, settled).await;
                Ok(Outcome::text_admitted(turn).into())
            }
            Submission::Refused { turn, code } => {
                log::info!("[Control] a typed line was refused: {code}");
                Ok(turn
                    .map_or_else(Outcome::text_unavailable, Outcome::text_refused)
                    .into())
            }
        }
    })
}

pub(crate) fn show_captions<R: Runtime>(on: bool) -> Plan<R> {
    Plan::act(Lane::Ordered, move |shared: Arc<Shared<R>>| async move {
        let status = shared.runtime.show_captions(on).await;
        let output = shared.overlay_output(&status);
        let target = shared.change(|core| {
            core.captions = status;
            core.settings.intent.overlay.target.clone()
        });
        Ok(Outcome::overlay_set(on, output.to_json(&target)).into())
    })
}

pub(crate) fn lock_captions<R: Runtime>(locked: bool) -> Plan<R> {
    Plan::act(Lane::Ordered, move |shared: Arc<Shared<R>>| async move {
        Ok(match shared.runtime.lock_captions(locked).await {
            Ok(status) => {
                shared.change(|core| core.captions = status);
                Answer::applied()
            }
            Err(_) => Outcome::desktop_overlay_unavailable().into(),
        })
    })
}

pub(crate) fn resize_captions<R: Runtime>(size: OverlaySize) -> Plan<R> {
    Plan::change(move |held| {
        edits::edit_settings(held, |settings| {
            settings.intent.overlay.desktop_flet.size_preset = size;
        })
    })
}

pub(crate) fn recentre_captions<R: Runtime>() -> Plan<R> {
    Plan::change(|held| {
        let desktop = puripuly_settings::OverlayTarget::Desktop;
        if held.settings.intent.overlay.target != desktop && !held.on_desktop {
            return Edited::Answer(Outcome::desktop_overlay_unavailable().into());
        }
        let mut settings = held.settings.clone();
        edits::move_window(&mut settings, None);
        Edited::save(settings)
    })
    .then(Then::Recentre)
}

pub(crate) fn calibrate<R: Runtime>(edit: CalibrationEdit, session: Option<SessionId>) -> Plan<R> {
    if !edit.valid() {
        return Plan::answer(Outcome::from(puripuly_catalog::InvalidArguments("value")).into());
    }
    if edit == CalibrationEdit::Apply {
        return Plan::change(edits::apply_placement).then(Then::ApplyPlacement);
    }
    let placing = edit != CalibrationEdit::Cancel;
    Plan::act(Lane::Ordered, move |shared: Arc<Shared<R>>| async move {
        let Ok(status) = shared.runtime.calibrate(edit).await else {
            return Ok(Outcome::desktop_overlay_unavailable().into());
        };
        let draft = status.draft.clone();
        shared.change(|core| {
            core.captions = status;
            if !placing {
                core.placing.clear();
            } else if let Some(session) = session {
                core.placing.insert(session);
                if !core.sessions.iter().any(|(known, _)| *known == session) {
                    core.end_placement(session);
                }
            }
        });
        let details = draft
            .as_ref()
            .map(edits::placement_details)
            .unwrap_or_default();
        Ok(Answer::applied().with_all(details))
    })
}

pub(crate) fn dictionary<R: Runtime>(action: DictionaryAction) -> Plan<R> {
    Plan::act(Lane::Free, move |shared: Arc<Shared<R>>| async move {
        let result = shared.runtime.dictionary(action).await;
        let asset = shared.dictionary_asset();
        match result {
            Ok(()) => Ok(Answer::applied().with("asset", asset)),
            Err(failure) if failure.code == "cancelled" => {
                let outcome = Outcome::new(Status::Cancelled)
                    .with("error", json!({ "code": "cancelled" }))
                    .with("asset", asset);
                Ok(outcome.into())
            }
            Err(failure) => {
                let recorded = Diagnostic(shared.failures.report(&failure));
                Ok(Answer::failed(&recorded, model_failure(&failure.code)).with("asset", asset))
            }
        }
    })
}

pub(crate) fn cancel_dictionary<R: Runtime>(model: String) -> Plan<R> {
    Plan::act(Lane::Free, move |shared: Arc<Shared<R>>| async move {
        let outcome = if shared.runtime.cancel_dictionary() {
            Outcome::new(Status::Cancelled).with("reason", Value::Null)
        } else {
            Outcome::new(Status::Rejected).with("reason", "no_active_download")
        };
        Ok(outcome.with("model_id", model).into())
    })
}

pub(crate) fn refused_model<R: Runtime>(code: &'static str) -> Plan<R> {
    let outcome = Outcome::new(Status::Failed)
        .with("error", json!({ "code": code }))
        .with("asset", Value::Null);
    let mut answer = Answer::from(outcome);
    answer.shown.message = Some(model_failure(code));
    Plan::answer(answer)
}

pub(crate) fn is_dictionary(model: &str) -> bool {
    model == puripuly_readings::DICTIONARY_ID
}

pub(crate) fn is_local(model: &str) -> bool {
    puripuly_view::LOCAL_MODELS
        .iter()
        .any(|known| known.id == model)
}

pub(crate) fn set_key<R: Runtime>(name: String, value: Option<Secret>, verify: bool) -> Plan<R> {
    let provider = known_provider(&name);
    let stores = value.is_some();
    let plan = Plan::key(name.clone(), value);
    let Some(provider) = provider else {
        return plan;
    };
    let plan = plan.editing(move |held| {
        let mut settings = held.settings.clone();
        settings.forget_verification(provider);
        if let Some(region) = service::qwen_region(provider) {
            settings
                .intent
                .translation
                .qwen
                .endpoint_mut(region)
                .revision += 1;
        }
        Edited::save(settings)
    });
    if verify && stores {
        plan.verifying(move |shared| async move { shared.verify_saved(&name).await })
    } else {
        plan
    }
}

pub(crate) fn verify_secret<R: Runtime>(name: String, value: String) -> Plan<R> {
    Plan::act(Lane::Free, move |shared: Arc<Shared<R>>| async move {
        let settings = shared.look(|core| core.settings.clone());
        let check =
            known_provider(&name).and_then(|provider| service::key_check(&settings, provider));
        let Some(check) = check else {
            return Ok(Outcome::secret_not_verifiable().into());
        };
        let key = ServiceKey::new(value.trim());
        Ok(match shared.runtime.verify(check, key).await {
            Ok(()) => Outcome::secret_verified().into(),
            Err(failure) => {
                shared.failures.report(&failure);
                Outcome::secret_not_verified().into()
            }
        })
    })
}

pub(crate) fn probe<R: Runtime>(channel: Channel) -> Plan<R> {
    Plan::act(Lane::Free, move |shared: Arc<Shared<R>>| async move {
        let (settings, ready) = shared.look(|core| (core.settings.clone(), core.ready()));
        let languages = &settings.intent.languages;
        let (source, targets) = match channel {
            Channel::Own => (
                languages.source_language.as_str(),
                vec![
                    languages.target_language.as_str(),
                    &languages.secondary_target_language,
                ],
            ),
            Channel::Peer => (
                languages.effective_peer_source(),
                vec![languages.effective_peer_target()],
            ),
        };
        let mut results: Vec<(String, TargetProbe)> = targets
            .into_iter()
            .filter(|target| !target.is_empty())
            .map(|target| (target.to_owned(), TargetProbe::NotStarted))
            .collect();
        for (target, result) in &mut results {
            *result = if ready {
                shared.probe_target(source, target).await
            } else {
                TargetProbe::Unavailable {
                    code: "translation_backend_unavailable",
                }
            };
            if *result != TargetProbe::Succeeded {
                break;
            }
        }
        Ok(Outcome::translation_probe(channel, source, &results).into())
    })
    .cancellable()
}

pub(crate) fn rediscover<R: Runtime>() -> Plan<R> {
    Plan::act(Lane::Ordered, |shared: Arc<Shared<R>>| async move {
        let found = shared.runtime.rediscover().await;
        let status = match found.outcome {
            RediscoveryOutcome::Applied => Status::Applied,
            RediscoveryOutcome::Degraded => Status::Degraded,
            RediscoveryOutcome::Rejected => Status::Rejected,
        };
        let mut outcome = Outcome::new(status);
        if let Value::Object(mut details) = found.output() {
            details.shift_remove("status");
            outcome.details = details;
        }
        shared.change(|core| core.vrchat = found.status);
        Ok(outcome.into())
    })
}

pub(crate) fn reload_extensions<R: Runtime>() -> Plan<R> {
    Plan::act(Lane::Ordered, |shared: Arc<Shared<R>>| async move {
        let directory = shared.extensions_directory.clone();
        let loaded = tokio::task::spawn_blocking(move || Extensions::load(&directory)).await;
        let extensions = match loaded {
            Ok(Ok(extensions)) => extensions,
            Ok(Err(_)) | Err(_) => {
                let failure = Failure::new(
                    "extensions",
                    "reload",
                    "extensions_unreadable",
                    FailureCategory::Persistence,
                );
                let recorded = Diagnostic(shared.failures.report(&failure));
                return Ok(Answer::failed(&recorded, Message::new(FAILED)));
            }
        };
        let names: Vec<String> = extensions
            .loaded
            .iter()
            .flat_map(|extension| extension.secret_keys().map(|(_, name)| name))
            .collect();
        let changed = shared.change(|core| {
            let before = core.extension_in_use();
            core.evidence_mut().extensions = Some(edits::extensions(&extensions.loaded));
            core.extensions = Arc::new(extensions);
            core.extension_in_use() != before
        });
        for name in names {
            shared.refresh_key(&name).await;
        }
        if !changed {
            return Ok(Answer::applied());
        }
        let failures = shared.activate(true).await;
        Ok(shared.committed(&failures))
    })
}

impl<R> Core<R> {
    fn extension_in_use(&self) -> Option<String> {
        let id = self
            .settings
            .intent
            .translation
            .http_extension_id
            .as_deref()?;
        let used = self.settings.intent.translation.model
            == puripuly_settings::TranslationModel::CustomHttp;
        self.extensions
            .get(id)
            .filter(|_| used)
            .map(|extension| extension.fingerprint())
    }
}

impl<R: Runtime> Core<R> {
    pub fn end_placement(&mut self, session: SessionId) {
        if self.placing.remove(&session) && self.placing.is_empty() {
            self.submit_own(
                "overlay.calibrate",
                calibrate(CalibrationEdit::Cancel, None),
            );
        }
    }
}

impl<R: Runtime> Shared<R> {
    fn committed(&self, failures: &[Failure]) -> Answer {
        let recorded: Vec<Diagnostic> = failures
            .iter()
            .map(|failure| Diagnostic(self.failures.report(failure)))
            .collect();
        Outcome::committed(if recorded.is_empty() {
            puripuly_catalog::Commit::Applied
        } else {
            puripuly_catalog::Commit::Degraded(&recorded)
        })
        .into()
    }

    async fn set_translating(self: &Arc<Self>, on: bool) -> Vec<Failure> {
        let settings = self.change(|core| {
            core.translating = on;
            core.settings.clone()
        });
        self.runtime
            .configure(Configuration {
                settings,
                translating: on,
            })
            .await
    }

    fn translation_answer(&self, failures: &[Failure]) -> Answer {
        let (on, ready) = self.look(|core| (core.translating, core.ready()));
        let outcome = Outcome::translation_enabled(on);
        let Some(first) = failures.first() else {
            return outcome.into();
        };
        for failure in &failures[1..] {
            self.failures.report(failure);
        }
        let mut outcome = outcome
            .with("runtime_ready", ready)
            .with("diagnostics", self.failures.report(first));
        outcome.status = Status::Degraded;
        outcome.into()
    }

    pub fn overlay_output(&self, status: &captions::Status) -> OverlayOutput {
        OverlayOutput {
            desired: status.wanted,
            lifecycle: lifecycle(status.lifecycle),
            running: status.running,
            presented: status.visible,
            attempting: status.attempting.or(status.effective).map(overlay_target),
            compatibility: status.compatibility,
            desktop_visible: status.effective == Some(captions::Target::Desktop) && status.visible,
            generation: None,
            failure_reason: status.cause.map(|cause| cause.as_str().to_owned()),
            failure: status
                .failure
                .as_ref()
                .map(|failure| Diagnostic(self.failures.report(failure))),
            restart_scheduled: status.restarting,
            fell_back: status.fallback.is_some(),
            recovering: status.recovering.map(|cause| cause.as_str().to_owned()),
            stopping: false,
            calibrating: status.draft.is_some(),
        }
    }

    fn dictionary_asset(&self) -> Value {
        let model = self.look(|core| dictionary_model(&core.dictionary));
        let mut status = Place {
            instance: "",
            revision: 0,
        }
        .models_status(&[model]);
        status["assets"][0].take()
    }

    async fn probe_target(&self, source: &str, target: &str) -> TargetProbe {
        let Some(request) = Request::probe(source, target) else {
            return TargetProbe::Unavailable {
                code: "translation_direction_unavailable",
            };
        };
        let failure = match self.runtime.probe(request).await {
            Ok(answer) if !answer.text.trim().is_empty() => return TargetProbe::Succeeded,
            Ok(_) => Failure::new(
                "translation_request",
                "translation_probe",
                "translation_probe_invalid_response",
                FailureCategory::Provider,
            ),
            Err(failure) => failure,
        };
        TargetProbe::Failed(Diagnostic(self.failures.report(&failure)))
    }

    pub async fn saved_key(&self, name: &str) -> Result<Option<Secret>, Answer> {
        match self.secrets.get(name).await {
            Ok(value) => Ok(value.filter(|value| !value.is_blank())),
            Err(failure) => {
                let recorded = Diagnostic(self.failures.report(&failure));
                Err(Answer::failed(&recorded, Message::new(FAILED)))
            }
        }
    }

    pub async fn verify_saved(self: &Arc<Self>, name: &str) -> Done {
        let missing = || Answer::rejected("credential_missing", FAILED);
        let Some(provider) = known_provider(name) else {
            return Err(missing());
        };
        let Some(key) = self.saved_key(name).await? else {
            return Err(missing());
        };
        let settings = self.look(|core| core.settings.clone());
        let Some(check) = service::key_check(&settings, provider) else {
            return Ok(Answer::unavailable(FAILED));
        };
        let verifying = KeyCheck {
            state: Verification::Verifying,
            message: None,
        };
        self.change(|core| core.set_check(name, Some(verifying)));
        let verified = self
            .runtime
            .verify(check, ServiceKey::new(key.expose().trim()))
            .await;
        let current = self.saved_key(name).await.ok().flatten();
        if current.as_ref().map(Secret::expose) != Some(key.expose()) {
            self.change(|core| core.set_check(name, None));
            return Err(Answer {
                shown: crate::answer::Shown {
                    code: Some("replaced".to_owned()),
                    ..crate::answer::Shown::new(puripuly_messages::OperationStatus::Cancelled)
                },
                outcome: Outcome::new(Status::Cancelled).with("reason", "replaced"),
            });
        }
        self.record_verification(name, provider, &key, verified.is_ok())
            .await;
        let Err(failure) = verified else {
            self.change(|core| core.set_check(name, None));
            return Ok(Answer::applied());
        };
        let message = verification_message(&failure);
        let recorded = Diagnostic(self.failures.report(&failure));
        self.change(|core| {
            let state = Verification::Failed;
            core.set_check(
                name,
                Some(KeyCheck {
                    state,
                    message: Some(message.clone()),
                }),
            );
        });
        let mut answer = Answer::failed(&recorded, message);
        answer.outcome.status = Status::Degraded;
        answer.shown.status = puripuly_messages::OperationStatus::Degraded;
        answer.shown.code = Some("verification_failed".to_owned());
        Err(answer)
    }

    async fn record_verification(
        self: &Arc<Self>,
        name: &str,
        provider: VerifiedProvider,
        key: &Secret,
        works: bool,
    ) {
        let (name, key) = (name.to_owned(), Secret::from(key.expose().to_owned()));
        let plan = Plan::change(move |held| {
            let verifying = |check: &KeyCheck| check.state == Verification::Verifying;
            if !held.evidence.keys.checks.get(&name).is_some_and(verifying) {
                return Edited::Answer(Answer::noop());
            }
            let mut settings = held.settings.clone();
            settings.forget_verification(provider);
            let bound = !works || {
                let proof = service::proof(&settings, provider, &name, &key);
                settings.bind_verification(provider, proof).is_ok()
            };
            if bound {
                Edited::save(settings)
            } else {
                Edited::Answer(Answer::noop())
            }
        })
        .on(Lane::Aside)
        .quiet();
        if let Some(op) = self.change(|core| core.submit_own("credentials.verify", plan)) {
            self.finished(op).await;
        }
    }
}

pub(crate) fn run_command<R: Runtime>(command: Command) -> Plan<R> {
    match command {
        Command::Stop => stop(),
        Command::SetCapture {
            channel,
            enabled,
            accept_terms,
        } => capture(channel, enabled, accept_terms, false),
        Command::SetVoiceInput { enabled, hand } => voice_input(enabled, hand),
        Command::SetTranslation { enabled } => translate(enabled, false),
        Command::ProbeTranslation { channel } => probe(channel),
        Command::SubmitText { text } => say(text),
        Command::SetAudioTarget { value } => Plan::change(move |held| {
            let targets = &held.evidence.devices.loopback;
            match puripuly_catalog::audio_target_change(&value, held.settings, targets) {
                Ok(settings) if settings == *held.settings => Edited::Answer(Answer::applied()),
                Ok(settings) => Edited::save(settings),
                Err(outcome) => Edited::Answer(outcome.into()),
            }
        }),
        Command::ApplySettings(changes) => {
            let aside = changes.names().eq(["locale"]);
            let plan = Plan::change(move |held| {
                let available = puripuly_catalog::Available {
                    devices: Some(&held.evidence.devices),
                    extensions: held.evidence.extensions.as_deref().unwrap_or_default(),
                };
                match changes.apply(held.settings, available) {
                    Ok(settings) if settings == *held.settings => Edited::Answer(Answer::noop()),
                    Ok(settings) => Edited::save(settings),
                    Err(invalid) => Edited::Answer(Outcome::from(invalid).into()),
                }
            });
            if aside { plan.on(Lane::Aside) } else { plan }
        }
        Command::SavePreset {
            slot,
            configuration,
            slot_revision,
        } => {
            let snapshot = configuration.map_or(edits::Snapshot::Current, edits::Snapshot::Given);
            Plan::change(move |held| edits::save_preset(held, slot, slot_revision, snapshot))
        }
        Command::RenamePreset {
            slot,
            alias,
            slot_revision,
        } => Plan::change(move |held| edits::rename_preset(held, slot, slot_revision, &alias)),
        Command::ApplyPreset {
            selector,
            slot_revision,
        } => Plan::change(move |held| edits::apply_preset(held, &selector, slot_revision)),
        Command::DownloadModel { model_id, source } if is_dictionary(&model_id) => {
            if source == puripuly_catalog::ModelSource::Auto {
                dictionary(DictionaryAction::Download)
            } else {
                refused_model("unsupported_source")
            }
        }
        Command::DeleteModel { model_id } if is_dictionary(&model_id) => {
            dictionary(DictionaryAction::Delete)
        }
        Command::ImportModel { model_id, .. } if is_dictionary(&model_id) => {
            refused_model("unsupported_source")
        }
        Command::CancelDownload { model_id } if !is_local(&model_id) => {
            if is_dictionary(&model_id) {
                cancel_dictionary(model_id)
            } else {
                Plan::answer(
                    Outcome::new(Status::Rejected)
                        .with("model_id", model_id)
                        .with("reason", "no_active_download")
                        .into(),
                )
            }
        }
        Command::DownloadModel { model_id, .. }
        | Command::ImportModel { model_id, .. }
        | Command::DeleteModel { model_id }
            if !is_local(&model_id) =>
        {
            refused_model("unknown_model")
        }
        Command::SetSecret { name, value } => {
            let value = Some(value.trim()).filter(|value| !value.is_empty());
            set_key(
                name,
                value.map(|value| Secret::from(value.to_owned())),
                false,
            )
        }
        Command::DeleteSecret { name } => set_key(name, None, false),
        Command::VerifySecret { name, value } => verify_secret(name, value),
        Command::SetOverlay { enabled } => show_captions(enabled),
        Command::LockOverlay { locked } => lock_captions(locked),
        Command::ResizeOverlay { size } => resize_captions(size),
        Command::ResetOverlayPosition => recentre_captions(),
        Command::Calibrate(calibrate_as) => calibrate(calibration_edit(calibrate_as), None),
        Command::RetryOscDiscovery => rediscover(),
        command => without_owner(command),
    }
}

fn calibration_edit(edit: puripuly_catalog::Calibrate) -> CalibrationEdit {
    use puripuly_catalog::{Calibrate, CalibrationChange as Change};
    match edit {
        Calibrate::Begin => CalibrationEdit::Begin,
        Calibrate::Apply => CalibrationEdit::Apply,
        Calibrate::Cancel => CalibrationEdit::Cancel,
        Calibrate::Change(change) => match change {
            Change::Anchor(anchor) => CalibrationEdit::Anchor(anchor.as_str().to_owned()),
            Change::OffsetX(value) => CalibrationEdit::OffsetX(value),
            Change::OffsetY(value) => CalibrationEdit::OffsetY(value),
            Change::Distance(value) => CalibrationEdit::Distance(value),
            Change::TextScale(value) => CalibrationEdit::TextScale(value),
            Change::BackgroundAlpha(value) => CalibrationEdit::BackgroundAlpha(value),
        },
    }
}
