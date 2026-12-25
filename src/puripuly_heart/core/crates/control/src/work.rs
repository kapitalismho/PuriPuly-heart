use std::sync::Arc;
use std::time::Duration;

use puripuly_accounts::Source;
use puripuly_base::{Channel, Failure, FailureCategory};
use puripuly_captions as captions;
use puripuly_captions::CalibrationEdit;
use puripuly_catalog::{Command, Diagnostic, Outcome, OverlayOutput, Status, TargetProbe};
use puripuly_messages::{
    Message, Need, NeedKind, OperationStatus, UnavailableReason, Verification,
};
use puripuly_models::Package;
use puripuly_secrets::Secret;
use puripuly_settings::{Connection, OverlaySize, Settings, VerifiedProvider};
use puripuly_translation::extension::Extensions;
use puripuly_translation::{Request, Secret as ServiceKey, verification_message};
use puripuly_view::{Check, KeyCheck, Keys, ManagedKey, Scope, credential, model_failure};
use puripuly_vrchat::RediscoveryOutcome;
use serde_json::{Value, json};

use crate::accounts;
use crate::answer::{Answer, Shown};
use crate::core::{Core, Done, Edited, Held, Plan, Replacing, Shared, Then, boxed};
use crate::edits;
use crate::machines;
use crate::publish::{lifecycle, overlay_target};
use crate::runtime::{Configuration, DictionaryAction, ModelAction, Runtime, Submission};
use crate::schedule::{Lane, Resource, SessionId};
use crate::service;
use crate::sound::{self, By};

const LINE_SETTLES_WITHIN: Duration = Duration::from_secs(10);
const FAILED: &str = "operation.failed";
pub(crate) const NOT_VERIFIED: &str = "verification_failed";

pub(crate) fn known_provider(name: &str) -> Option<VerifiedProvider> {
    VerifiedProvider::parse(credential(name)?.provider?)
}

pub(crate) fn stop<R: Runtime>() -> Plan<R> {
    Plan::act(Lane::Free, |shared: Arc<Shared<R>>| async move {
        shared.stop_asked.send_replace(true);
        Ok(Outcome::stopping().into())
    })
}

pub(crate) fn voice_input<R: Runtime>(
    enabled: bool,
    hand: Option<puripuly_settings::Hand>,
) -> Plan<R> {
    Plan::change(move |held| {
        let mut settings = held.settings.clone();
        let voice = &mut settings.intent.voice_input;
        voice.enabled = enabled;
        voice.hand = hand.unwrap_or(voice.hand);
        Edited::save(settings)
    })
    .verifying(move |shared: Arc<Shared<R>>| async move {
        let voice = shared.runtime.apply_voice_input().await;
        let status = if voice.running == enabled {
            Status::Applied
        } else {
            Status::Failed
        };
        Err(Outcome::new(status)
            .with("voice_input", voice.to_json())
            .into())
    })
}

pub(crate) fn translate<R: Runtime>(on: bool, by_person: bool) -> Plan<R> {
    let lane = Lane::Switch {
        resource: Resource::Translation,
        on,
    };
    if on {
        return Plan::change(|held| Edited::save(held.settings.clone()))
            .then(Then::Translate { by_person })
            .on(lane);
    }
    Plan::act(lane, |shared: Arc<Shared<R>>| async move {
        let failures = shared.set_translating(false).await;
        Ok(shared.translation_answer(&failures))
    })
}

impl<R: Runtime> Core<R> {
    fn translates_once_gemma_runs(&self) -> bool {
        self.translating && self.waits_for_gemma() && !self.settings.uses_direct_voice(Channel::Own)
    }
}

impl<R: Runtime> Shared<R> {
    pub async fn start_translating(self: &Arc<Self>, by_person: bool) -> Answer {
        if by_person {
            self.look_at_accounts().await;
            if let Some(answer) = self.look(sign_in_needed) {
                return answer;
            }
        }
        let direct = self.look(|core| core.settings.uses_direct_voice(Channel::Own));
        let managed =
            |core: &mut Core<R>| service::account(&core.settings.intent.translation.connection);
        if let Some(account) = self.look(managed).filter(|_| !direct)
            && let Err(reason) = self.prepare_managed().await
        {
            self.set_translating(false).await;
            return self.look(|core| {
                if core.evidence.managed_key(account) != ManagedKey::Ready {
                    let outcome = Outcome::new(Status::ActionRequired);
                    return outcome.with("action", account.as_str()).into();
                }
                let Some(reason) = reason else {
                    return core.untranslatable();
                };
                Outcome::new(Status::Degraded)
                    .with("reason", reason)
                    .with("translation_enabled", core.translating)
                    .with("runtime_ready", core.ready())
                    .into()
            });
        }
        let settings = self.look(|core| core.settings.clone());
        let renewed = self.renew_service(&settings).await;
        if renewed.is_err() || !self.look(|core| core.ready()) {
            if let Err(failure) = &renewed {
                self.failures.report(failure);
            }
            self.set_translating(false).await;
            return self.look(|core| core.untranslatable());
        }
        let failures = self.set_translating(true).await;
        self.translation_answer(&failures)
    }

    pub async fn once_gemma_runs(self: &Arc<Self>, started: Answer) -> Answer {
        while self.look(|core| core.translates_once_gemma_runs()) {
            let failure = match self.runtime.prepare_gemma(true).await {
                Ok(_) => break,
                Err(failure)
                    if (failure.fields.get("reason")).is_some_and(|why| why == "superseded") =>
                {
                    continue;
                }
                Err(failure) => failure,
            };
            let give_up = Plan::act(Lane::Ordered, |shared: Arc<Self>| async move {
                if shared.look(|core| core.translates_once_gemma_runs()) {
                    shared.set_translating(false).await;
                }
                Ok(Answer::applied())
            });
            self.run_own("translation.set", give_up.quiet()).await;
            return self.gemma_failed(&failure);
        }
        started
    }
}

fn sign_in_needed<R: Runtime>(core: &mut Core<R>) -> Option<Answer> {
    let needed = |message: Message, id: &str| {
        Answer::refused(Status::ActionRequired, "sign_in_required", message)
            .needing(NeedKind::Account, id)
    };
    let connection = &core.settings.intent.translation.connection;
    let direct = core.settings.uses_direct_voice(Channel::Own);
    if *connection == Connection::Chatgpt && !direct && core.evidence.accounts.chatgpt != Some(true)
    {
        return Some(needed(
            Message::new("availability.chatgpt_sign_in"),
            "chatgpt",
        ));
    }
    if core.accounts.signing_in_managed() {
        let message = Message::new("dashboard.managed_auth_pending");
        return Some(Answer::refused(
            Status::ActionRequired,
            "sign_in_in_progress",
            message,
        ));
    }
    if let Some(account) = service::account(connection)
        && matches!(
            core.evidence.managed_key(account),
            ManagedKey::Missing | ManagedKey::Conflict
        )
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
    fn managed_key(&self, account: Source) -> ManagedKey;
}

impl Managed for puripuly_view::Evidence {
    fn managed_key(&self, account: Source) -> ManagedKey {
        match account {
            Source::Discord => self.managed.discord,
            Source::Qq => self.managed.qq,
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
        Ok(shared.transferred(puripuly_readings::DICTIONARY_ID, result))
    })
    .about(puripuly_readings::DICTIONARY_ID)
}

pub(crate) fn cancel_dictionary<R: Runtime>(model: String) -> Plan<R> {
    Plan::act(Lane::Free, move |shared: Arc<Shared<R>>| async move {
        let done = shared.runtime.cancel_dictionary();
        Ok(Outcome::download_called_off(&model, done).into())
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

pub(crate) fn set_key<R: Runtime>(name: String, value: Option<Secret>) -> Plan<R> {
    let provider = known_provider(&name);
    let plan = Plan::key(name, value);
    match provider {
        Some(provider) => plan.editing(move |held| Edited::save(unproven(held, provider))),
        None => plan,
    }
}

pub(crate) fn enter_key<R: Runtime>(name: String, key: Secret, tells_puri: bool) -> Plan<R> {
    let Some(provider) = known_provider(&name) else {
        return set_key(name, Some(key));
    };
    let (first, other) = (name.clone(), name.clone());
    let (new, proven) = (key.clone(), key.clone());
    let replacing = Replacing {
        check: boxed(move |shared: Arc<Shared<R>>, _| async move {
            let checked = shared.check_new(provider, &new).await;
            if tells_puri
                && let Err(refused) = &checked
                && refused.failure.is_some()
            {
                shared.key_checked(provider, Some(refused));
            }
            checked
        }),
        edit: Box::new(move |held| {
            let mut settings = unproven(held, provider);
            let proof = service::proof(&settings, provider, &other, &proven);
            let _ = settings.bind_verification(provider, proof);
            Edited::save(settings)
        }),
        act: tells_puri.then(|| {
            boxed(move |shared: Arc<Shared<R>>, _| {
                shared.key_checked(provider, None);
                std::future::ready(Ok(Answer::applied()))
            })
        }),
    };
    set_key(name, Some(key))
        .verifying(move |shared| async move {
            if tells_puri {
                shared.verify_saved(&first).await
            } else {
                shared.check_saved(&first).await
            }
        })
        .unless_first(replacing)
}

fn unproven(held: &Held<'_>, provider: VerifiedProvider) -> Settings {
    let mut settings = held.settings.clone();
    settings.forget_verification(provider);
    if let Some(region) = service::qwen_region(provider) {
        let qwen = &mut settings.intent.translation.qwen;
        qwen.endpoint_mut(region).revision += 1;
    }
    settings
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
        let (settings, service) = shared.look(|core| (core.settings.clone(), core.service()));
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
            *result = if service.is_some() {
                shared.probe_target(source, target).await
            } else {
                TargetProbe::Unavailable {
                    code: "translation_backend_unavailable",
                }
            };
            if shared.look(|core| core.service() != service) {
                *result = TargetProbe::Stale;
            }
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
        let failures = shared.activate(true).await.failures;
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
    fn untranslatable(&self) -> Answer {
        let reasons = Check {
            committed: &self.settings,
            evidence: &self.evidence,
            doubted: &Default::default(),
        }
        .inspect(&self.settings, Scope::Translation);
        Outcome::translation_blocked(self.translating, self.ready(), &reasons).into()
    }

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
            .failures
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

    async fn probe_target(&self, source: &str, target: &str) -> TargetProbe {
        let Some(request) = Request::probe(source, target) else {
            return TargetProbe::Unavailable {
                code: "translation_direction_unavailable",
            };
        };
        if self.look(|core| core.waits_for_gemma()) {
            return TargetProbe::Unavailable {
                code: "translation_preparation_required",
            };
        }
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
        let checked = self.check_saved(name).await;
        let told = match &checked {
            Ok(answer) => answer.outcome.status == Status::Applied,
            Err(answer) => answer.failure.is_some(),
        };
        if let Some(provider) = known_provider(name).filter(|_| told) {
            self.key_checked(provider, checked.as_ref().err());
        }
        checked
    }

    pub async fn check_saved(self: &Arc<Self>, name: &str) -> Done {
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
            return Err(replaced());
        }
        self.record_verification(name, provider, &key, verified.is_ok())
            .await;
        let Err(failure) = verified else {
            self.change(|core| core.set_check(name, None));
            return Ok(Answer::applied());
        };
        let mut answer = self.not_verified(&failure);
        self.change(|core| {
            let state = Verification::Failed;
            let message = answer.shown.message.clone();
            core.set_check(name, Some(KeyCheck { state, message }));
        });
        answer.outcome.status = Status::Degraded;
        answer.shown.status = OperationStatus::Degraded;
        Err(answer)
    }

    async fn check_new(&self, provider: VerifiedProvider, key: &Secret) -> Done {
        let settings = self.look(|core| core.settings.clone());
        let Some(check) = service::key_check(&settings, provider) else {
            return Err(Answer::unavailable(FAILED));
        };
        let key = ServiceKey::new(key.expose().trim());
        match self.runtime.verify(check, key).await {
            Ok(()) => Ok(Answer::applied()),
            Err(failure) => Err(self.not_verified(&failure)),
        }
    }

    fn not_verified(&self, failure: &Failure) -> Answer {
        let message = verification_message(failure);
        let recorded = Diagnostic(self.failures.report(failure));
        let mut answer = Answer::failed(&recorded, message);
        answer.shown.code = Some(NOT_VERIFIED.to_owned());
        answer.failure = Some(Box::new(failure.clone()));
        answer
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

pub(crate) fn replaced() -> Answer {
    Answer {
        shown: Shown {
            code: Some("replaced".to_owned()),
            ..Shown::new(OperationStatus::Cancelled)
        },
        outcome: Outcome::new(Status::Cancelled).with("reason", "replaced"),
        failure: None,
    }
}

pub(crate) fn test_photo<R: Runtime>(by_person: bool) -> Plan<R> {
    Plan::act(Lane::Free, move |shared: Arc<Shared<R>>| async move {
        let Ok(coordinates) = shared.runtime.test_photo().await else {
            let failed = Outcome::new(Status::Failed)
                .with("error", json!({ "code": "photo_calibration_failed" }));
            let mut answer = Answer::from(failed);
            if by_person {
                answer.shown.message = Some(Message::new("settings.photo.test_failed"));
            }
            return Ok(answer);
        };
        if by_person {
            shared.runtime.photo_status(true).await;
        }
        Ok(Answer::applied().with("coordinates", coordinates))
    })
}

pub(crate) fn run_command<R: Runtime>(command: Command) -> Plan<R> {
    match command {
        Command::Stop => stop(),
        Command::SetCapture {
            channel,
            enabled,
            accept_terms,
        } => sound::capture(channel, enabled, accept_terms, By::Program),
        Command::SetVoiceInput { enabled, hand } => voice_input(enabled, hand),
        Command::SetTranslation { enabled } => translate(enabled, false),
        Command::ProbeTranslation { channel } => probe(channel),
        Command::SubmitText { text } => say(text),
        Command::TestAudio { enabled } => sound::test_sound(enabled),
        Command::DiagnoseAudio => sound::diagnose(),
        Command::RetryAudio => sound::retry_capture(),
        Command::ProbeRecognition { channel } => sound::probe_recognition(channel),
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
        Command::CancelDownload { model_id } if is_dictionary(&model_id) => {
            cancel_dictionary(model_id)
        }
        Command::CancelDownload { model_id } => match Package::from_id(&model_id) {
            Some(package) => machines::cancel_model(package),
            None => Plan::answer(Outcome::download_called_off(&model_id, false).into()),
        },
        Command::DownloadModel { model_id, source } => match Package::from_id(&model_id) {
            Some(package) => {
                machines::model(package, ModelAction::Download(machines::source(source)))
            }
            None => refused_model("unknown_model"),
        },
        Command::ImportModel {
            model_id,
            directory,
        } => match Package::from_id(&model_id) {
            Some(package) => machines::import(package, directory),
            None => refused_model("unknown_model"),
        },
        Command::DeleteModel { model_id } => match Package::from_id(&model_id) {
            Some(package) => machines::model(package, ModelAction::Delete),
            None => refused_model("unknown_model"),
        },
        Command::InstallModels { backend, model_ids } => machines::install(backend, model_ids),
        Command::PrepareModels { .. } => machines::prepare(),
        Command::CancelInstall { backend } => machines::cancel_install(backend),
        Command::RetryModels => machines::retry_gpu(),
        Command::DiscoverGpus => machines::discover_gpus(),
        Command::PrepareGemma => machines::prepare_gemma(),
        Command::CancelGemma => machines::cancel_gemma(),
        Command::SetSecret { name, value } => {
            let value = Some(value.trim()).filter(|value| !value.is_empty());
            set_key(name, value.map(|value| Secret::from(value.to_owned())))
        }
        Command::DeleteSecret { name } => set_key(name, None),
        Command::VerifySecret { name, value } => verify_secret(name, value),
        Command::SetOverlay { enabled } => show_captions(enabled),
        Command::LockOverlay { locked } => lock_captions(locked),
        Command::ResizeOverlay { size } => resize_captions(size),
        Command::ResetOverlayPosition => recentre_captions(),
        Command::Calibrate(calibrate_as) => calibrate(calibration_edit(calibrate_as), None),
        Command::RetryOscDiscovery => rediscover(),
        Command::LogIn(given) => accounts::log_in(given),
        Command::LogOut { provider } => accounts::log_out(provider),
        Command::RefreshManagedAccount => accounts::refresh(),
        Command::TestPhotoCoordinates => test_photo(false),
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
