use std::sync::Arc;

use puripuly_base::Channel;
use puripuly_captions::CalibrationEdit;
use puripuly_catalog::{Command as Catalog, Outcome, Status};
use puripuly_messages::{
    self as messages, Accepted, CalibrationAction, CalibrationField, Command, CommandMessage,
    CommandResult, LaunchItem, OperationStatus, OverlayCalibrateArguments, PresetsSaveArguments,
    PreviewResult, RefusalCode, RefusalError, Refused, RevealResult, Scalar,
    SettingsApplyArguments, SettingsChanges,
};
use puripuly_models::Package;
use puripuly_secrets::Secret;
use puripuly_settings::{Settings, default_prompt};
use puripuly_view::inspect_availability;

use crate::answer::Answer;
use crate::core::{Core, Edited, Plan, Shared};
use crate::edits::{self, Snapshot};
use crate::operations::{Name, Refusal, Submitted};
use crate::runtime::{LinkOrder, Runtime};
use crate::schedule::{Author, Base, Lane, SessionId};
use crate::sound::By;
use crate::{accounts, link, machines, service, sound, work};

const FAILED: &str = "operation.failed";
const LOCAL_RECOGNITION: &str = "local_cpu_auto";
const TRANSFERS: [&str; 2] = ["models.download", "models.import"];
const SIGN_IN: &str = "accounts.sign_in";
const CHAT: &str = "chat.send";

fn refusal(code: RefusalCode) -> RefusalError {
    RefusalError { code, detail: None }
}

impl<R: Runtime> Shared<R> {
    pub fn client_command(
        self: &Arc<Self>,
        session: SessionId,
        message: CommandMessage,
        post: impl FnOnce(Result<Accepted, Refused>),
    ) {
        let id = message.id.clone();
        self.change(|core| {
            post(match self.submit_client(core, session, message) {
                Ok(()) => Ok(Accepted { id }),
                Err(error) => Err(Refused { id, error }),
            });
        });
    }

    fn submit_client(
        self: &Arc<Self>,
        core: &mut Core<R>,
        session: SessionId,
        message: CommandMessage,
    ) -> Result<(), RefusalError> {
        let CommandMessage {
            id,
            name,
            arguments,
            revision,
        } = message;
        let input = serde_json::json!([arguments, revision]).to_string();
        let command = match Command::decode(&name, arguments) {
            Err(error) if error.code == RefusalCode::UnknownCommand => return Err(error),
            _ if core.schedule.frozen() => return Err(refusal(RefusalCode::Stopping)),
            decoded => decoded?,
        };
        let based = matches!(
            command,
            Command::SettingsApply(_) | Command::LanguagesSwap(_) | Command::PromptReset
        );
        if based && revision.is_none() {
            return Err(refusal(RefusalCode::RevisionRequired));
        }
        let base = revision
            .filter(|_| based)
            .map_or(Base::Any, |revision| Base::Seen(revision.unsigned_abs()));
        let command_name = command.name();
        let plan = self.client_plan(core, command, session).based_on(base);
        let author = Author::Session(session);
        let submitted = core.submit(Name::Client(id), command_name, &input, author, plan);
        let op = match submitted {
            Ok(Submitted::New(op) | Submitted::Known(op)) => op,
            Err(Refusal::Reused) => return Err(refusal(RefusalCode::IdReused)),
            Err(Refusal::Full) => return Err(refusal(RefusalCode::Busy)),
        };
        if !core.operations.follow(op, session)
            && let Some(record) = core.operations.get(op)
            && let Some(operation) = record.operation()
        {
            let result = record
                .answer
                .as_ref()
                .and_then(|answer| answer.shown.result.clone());
            let id = operation.id.clone();
            core.replies.push((
                session,
                messages::Finished {
                    id,
                    operation,
                    result,
                },
            ));
        }
        Ok(())
    }

    pub fn client_cancel(
        self: &Arc<Self>,
        id: String,
        post: impl FnOnce(Result<Accepted, Refused>),
    ) {
        self.change(|core| {
            let found = core.operations.by_client_id(&id);
            let code = match found.and_then(|op| core.operations.get(op)) {
                None => Some(RefusalCode::NotRunning),
                Some(record) if record.answer.is_some() => Some(RefusalCode::NotRunning),
                Some(record) if TRANSFERS.contains(&record.command.as_str()) => {
                    self.cancel_transfer(record.subject.as_deref());
                    None
                }
                Some(record) if record.command == SIGN_IN => {
                    self.cancel_sign_in(core);
                    None
                }
                Some(record) if record.command == CHAT => {
                    if let Some(puri) = self.runtime.chat() {
                        puri.cancel();
                    }
                    None
                }
                Some(_) => Some(RefusalCode::NotCancellable),
            };
            post(match code {
                None => Ok(Accepted { id }),
                Some(code) => Err(Refused {
                    id,
                    error: refusal(code),
                }),
            });
        });
    }

    fn cancel_transfer(self: &Arc<Self>, model: Option<&str>) {
        match model.and_then(Package::from_id) {
            Some(package) => {
                let shared = self.clone();
                self.spawn(async move {
                    shared.runtime.cancel_model(package).await;
                });
            }
            None => {
                self.runtime.cancel_dictionary();
            }
        }
    }

    fn client_plan(
        self: &Arc<Self>,
        core: &mut Core<R>,
        command: Command,
        session: SessionId,
    ) -> Plan<R> {
        match command {
            Command::AppStop => work::stop(),
            Command::CaptureSet(given) => capture(
                side(given.channel),
                given.enabled,
                given.accept_terms.unwrap_or(false),
            ),
            Command::TranslationSet(given) => work::translate(given.enabled, true),
            Command::OverlaySet(given) => work::show_captions(given.enabled),
            Command::OverlayLock(given) => work::lock_captions(given.locked),
            Command::OverlayPositionReset => work::recentre_captions(),
            Command::OverlayCalibrate(given) => match calibration(given) {
                Some(edit) => work::calibrate(edit, Some(session)),
                None => {
                    let invalid = puripuly_catalog::InvalidArguments("calibration");
                    Plan::answer(Outcome::from(invalid).into())
                }
            },
            Command::TextSubmit(given) if given.text.trim().is_empty() => {
                Plan::answer(Outcome::from(puripuly_catalog::InvalidArguments("text")).into())
            }
            Command::TextSubmit(given) => work::say(given.text),
            Command::TypingSet(given) => {
                let shared = self.clone();
                Plan::now(move |_| {
                    shared.runtime.composing(given.active);
                    Answer::applied()
                })
                .quiet()
            }
            Command::SettingsApply(SettingsApplyArguments { changes }) => {
                self.change_settings(*changes)
            }
            Command::SettingsPreview(given) => {
                Plan::now(move |core| preview(core, *given.changes, given.slot)).quiet()
            }
            Command::LanguagesSwap(given) => {
                let channel = side(given.channel);
                Plan::change(move |held| {
                    edits::apply_changes(held, SettingsChanges::default(), Some(channel))
                })
            }
            Command::PromptReset => self.change_settings(SettingsChanges {
                prompt_text: Some(default_prompt().to_owned()),
                ..SettingsChanges::default()
            }),
            Command::RecognitionUseLocal(given) => {
                let local = Some(LOCAL_RECOGNITION.to_owned());
                self.change_settings(match side(given.channel) {
                    Channel::Own => SettingsChanges {
                        recognition_self: local,
                        ..SettingsChanges::default()
                    },
                    Channel::Peer => SettingsChanges {
                        recognition_peer: local,
                        ..SettingsChanges::default()
                    },
                })
            }
            Command::PresetsApply(given) => {
                let selector = puripuly_catalog::Selector::Slot(given.slot);
                let revision = given.slot_revision.unsigned_abs();
                Plan::change(move |held| edits::apply_preset(held, &selector, Some(revision)))
            }
            Command::PresetsSave(given) => {
                let PresetsSaveArguments {
                    slot,
                    slot_revision,
                    changes,
                    base,
                    swap,
                } = given;
                let snapshot = match changes {
                    Some(changes) => Snapshot::Changed {
                        changes,
                        base,
                        swap: swap.map(side),
                    },
                    None => Snapshot::Current,
                };
                let revision = slot_revision.unsigned_abs();
                Plan::change(move |held| edits::save_preset(held, slot, Some(revision), snapshot))
            }
            Command::PresetsActivate(given) => {
                Plan::change(move |held| edits::activate_preset(held, given.slot)).quiet()
            }
            Command::PresetsClear(given) => {
                let revision = given.slot_revision.unsigned_abs();
                Plan::change(move |held| edits::clear_preset(held, given.slot, revision)).quiet()
            }
            Command::PresetsRename(given) => {
                let revision = given.slot_revision.unsigned_abs();
                Plan::change(move |held| {
                    edits::rename_preset(held, given.slot, Some(revision), &given.alias)
                })
            }
            Command::ModelsDownload(given) => {
                let source = given.source.as_deref().unwrap_or("auto");
                match puripuly_catalog::ModelSource::parse(&source.replace('_', "-")) {
                    Some(source) => work::run_command(Catalog::DownloadModel {
                        model_id: given.model,
                        source,
                    }),
                    None => {
                        let unknown = puripuly_catalog::InvalidArguments("model source");
                        Plan::answer(Outcome::from(unknown).into())
                    }
                }
            }
            Command::ModelsImport(given) => work::run_command(Catalog::ImportModel {
                model_id: given.model,
                directory: given.directory,
            }),
            Command::ModelsDelete(given) => work::run_command(Catalog::DeleteModel {
                model_id: given.model,
            }),
            Command::ModelsCancel(given) => work::run_command(Catalog::CancelDownload {
                model_id: given.model,
            })
            .telling(|mut answer, _| {
                if answer.shown.status == OperationStatus::Cancelled {
                    answer.shown.status = OperationStatus::Applied;
                }
                answer
            }),
            Command::ModelsRefresh => Plan::act(Lane::Free, |shared: Arc<Self>| async move {
                shared.runtime.check_dictionary();
                shared.runtime.check_models().await;
                Ok(Answer::applied())
            })
            .quiet(),
            Command::GemmaCancel => work::run_command(Catalog::CancelGemma),
            Command::GpuDiscover => work::run_command(Catalog::DiscoverGpus),
            Command::GpuAct(given) => machines::act_on_gpu(given.action),
            Command::CredentialsSet(given) => {
                let value = given.value.trim();
                if !core.declares(&given.credential) {
                    return rejected("unknown_credential");
                }
                if value.is_empty() {
                    return rejected("empty_credential");
                }
                let value = Secret::from(value.to_owned());
                work::set_key(given.credential, Some(value), true)
            }
            Command::CredentialsClear(given) => {
                if !core.declares(&given.credential) {
                    return rejected("unknown_credential");
                }
                work::set_key(given.credential, None, false)
            }
            Command::CredentialsVerify(given) => {
                Plan::act(Lane::Free, move |shared: Arc<Self>| async move {
                    shared.verify_saved(&given.credential).await
                })
                .quiet()
            }
            Command::CredentialsReveal(given) => {
                if !core.declares(&given.credential) {
                    return rejected("unknown_credential").quiet();
                }
                Plan::act(Lane::Free, move |shared: Arc<Self>| async move {
                    let Some(key) = shared.saved_key(&given.credential).await? else {
                        return Ok(Answer::rejected("credential_missing", FAILED));
                    };
                    let value = key.expose().to_owned();
                    Ok(Answer::returning(CommandResult::Reveal(RevealResult {
                        value,
                    })))
                })
                .quiet()
            }
            Command::AccountsSignIn(given) => self.sign_in(core, given),
            Command::AccountsSignOut(given) => accounts::sign_out(given.provider),
            Command::AccountsCancelSignIn => Plan::answer(if self.cancel_sign_in(core) {
                Answer::applied()
            } else {
                Answer::noop()
            })
            .quiet(),
            Command::AccountsRefresh => Plan::act(Lane::Free, |shared: Arc<Self>| async move {
                shared.refresh_usage().await;
                Ok(Answer::applied())
            })
            .quiet(),
            Command::PhotoRefresh => Plan::act(Lane::Free, |shared: Arc<Self>| async move {
                shared.runtime.photo_status(true).await;
                Ok(Answer::applied())
            })
            .quiet(),
            Command::ExtensionsReload => work::reload_extensions(),
            Command::PhotoTestCoordinates => work::test_photo(true),
            Command::AudioRetry => work::run_command(Catalog::RetryAudio),
            Command::AudioRefreshDevices => sound::refresh_devices(),
            Command::OscRetry => work::rediscover(),
            Command::DirectLinkStart(given) => {
                self.start_link(given.accept_notice.unwrap_or(false))
            }
            Command::DirectLinkStop => self.stop_link(),
            Command::DirectLinkLeave => link::order("leave", LinkOrder::Start),
            Command::DirectLinkInvite => link::order("invite", LinkOrder::Invite),
            Command::DirectLinkJoin(given) => {
                link::order("join", LinkOrder::Join(given.invitation))
            }
            Command::ChatPrepare
            | Command::ChatSend(_)
            | Command::ChatCancel
            | Command::ChatReset
            | Command::ChatConfirm(_)
            | Command::ChatDismiss(_)
            | Command::ChatEnterKey(_)
            | Command::ChatSendReport(_)
            | Command::ChatOpenSetup(_)
            | Command::ChatDictationStart(_)
            | Command::ChatDictationStop(_) => self.chat(command, session),
            Command::LaunchDismiss(given) => dismiss(given.item, given.opened.unwrap_or(false)),
            Command::AlertsDismiss(given) => Plan::act(Lane::Free, move |shared: Arc<Self>| {
                shared.change(|core| core.alerts.dismiss(&given.alert));
                std::future::ready(Ok(Answer::applied()))
            })
            .quiet(),
        }
    }

    fn change_settings(self: &Arc<Self>, changes: SettingsChanges) -> Plan<R> {
        let aside = changes.names() == ["locale"];
        let checks_region = changes.translation_qwen_api_host.is_some();
        let plan = Plan::change(move |held| edits::apply_changes(held, changes, None));
        let plan = if aside { plan.on(Lane::Aside) } else { plan };
        if !checks_region {
            return plan;
        }
        let shared = self.clone();
        plan.telling(move |answer, core| {
            let name = service::qwen_key(core.settings.intent.translation.qwen.region);
            let kept = answer.saved() || answer.outcome.status == Status::Noop;
            if kept && core.evidence.keys.stored(name) {
                let checking = shared.clone();
                shared.spawn(async move {
                    let _ = checking.verify_saved(name).await;
                });
            }
            answer
        })
    }
}

pub(crate) fn capture<R: Runtime>(channel: Channel, on: bool, accept_terms: bool) -> Plan<R> {
    sound::capture(channel, on, accept_terms, By::Person).telling(move |answer, core| {
        if channel == Channel::Own {
            core.sound.tried_talk = on;
        }
        explained(answer, channel, core)
    })
}

fn preview<R: Runtime>(core: &mut Core<R>, changes: SettingsChanges, slot: Option<u8>) -> Answer {
    let held = core.held();
    let base = edits::preset_base(held.settings, slot);
    let candidate: Settings = match edits::planned(&held, &base, changes, None) {
        Ok(candidate) => candidate,
        Err(rejection) => return Answer::misplaced(rejection),
    };
    let availability = inspect_availability(&candidate, held.settings, held.evidence);
    Answer::returning(CommandResult::Preview(PreviewResult {
        values: Box::new(puripuly_view::project_settings(&candidate).values),
        choices: Arc::new(puripuly_view::build_choices(
            &candidate,
            held.evidence,
            Some(&availability),
        )),
    }))
}

fn side(channel: messages::Channel) -> Channel {
    match channel {
        messages::Channel::Own => Channel::Own,
        messages::Channel::Peer => Channel::Peer,
    }
}

fn rejected<R: Runtime>(code: &str) -> Plan<R> {
    Plan::answer(Answer::rejected(code, FAILED))
}

fn explained<R: Runtime>(mut answer: Answer, channel: Channel, core: &mut Core<R>) -> Answer {
    let shown = &answer.shown;
    let not_applied = matches!(
        shown.status,
        OperationStatus::Failed
            | OperationStatus::Rejected
            | OperationStatus::ActionRequired
            | OperationStatus::Interrupted
            | OperationStatus::Degraded
    );
    if !not_applied || shown.needs.is_some() {
        return answer;
    }
    let survey = core.survey();
    let reasons = survey.blocked.recognition_blocks(&core.settings, channel);
    if let Some(first) = reasons.first() {
        answer.shown.status = OperationStatus::ActionRequired;
        answer.shown.message = Some(first.message.clone());
        answer.shown.needs = reasons.iter().find_map(|reason| reason.needs.clone());
    }
    answer
}

fn calibration(given: OverlayCalibrateArguments) -> Option<CalibrationEdit> {
    Some(match given.action {
        CalibrationAction::Begin => CalibrationEdit::Begin,
        CalibrationAction::Apply => CalibrationEdit::Apply,
        CalibrationAction::Cancel => CalibrationEdit::Cancel,
        CalibrationAction::Change => {
            let number = match &given.value {
                Some(Scalar::Number(value)) => value.as_f64(),
                _ => None,
            };
            match (given.field?, given.value) {
                (CalibrationField::Anchor, Some(Scalar::Text(anchor))) => {
                    CalibrationEdit::Anchor(anchor)
                }
                (CalibrationField::Anchor, _) => return None,
                (CalibrationField::OffsetX, _) => CalibrationEdit::OffsetX(number?),
                (CalibrationField::OffsetY, _) => CalibrationEdit::OffsetY(number?),
                (CalibrationField::Distance, _) => CalibrationEdit::Distance(number?),
                (CalibrationField::TextScale, _) => CalibrationEdit::TextScale(number?),
            }
        }
    })
}

fn dismiss<R: Runtime>(item: LaunchItem, opened: bool) -> Plan<R> {
    let clear = move |answer: Answer, core: &mut Core<R>| {
        match item {
            LaunchItem::FounderLetter => core.launch.founder_letter = false,
            LaunchItem::Update => core.launch.update = None,
            LaunchItem::StarPrompt => core.launch.star_prompt = false,
        }
        answer
    };
    if item == LaunchItem::StarPrompt && opened {
        return Plan::change(|held| {
            let mut settings = held.settings.clone();
            settings.state.github_star_prompt.clicked = true;
            if settings == *held.settings {
                return Edited::Answer(Answer::applied());
            }
            Edited::save(settings)
        })
        .telling(clear)
        .quiet();
    }
    Plan::answer(Answer::applied()).telling(clear).quiet()
}
