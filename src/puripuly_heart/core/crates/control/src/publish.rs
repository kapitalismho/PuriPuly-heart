use std::sync::Arc;

use puripuly_base::speech::LanguageRun;
use puripuly_base::{self as base, Channel, Text, TurnId};
use puripuly_captions as captions;
use puripuly_listening::Phase;
use puripuly_messages as messages;
use puripuly_messages::{AppPhase, AppState, ConversationEntry, ExtensionProblem, ReadingSpan};
use puripuly_models::{Package, Snapshot, Status as Kept};
use puripuly_readings as readings;
use puripuly_settings::{OscMode, OverlayTarget, Settings, SttProvider};
use puripuly_translation::extension::Extensions;
use puripuly_view::{
    CaptionsLifecycle, CaptionsStatus, DashboardStatus, ExtensionsStatus, ListenStatus, ManagedKey,
    ModelState, ModelStatus, NoticeStatus, Origin, OscAvailability, OscStatus, Passage, Starting,
    TalkPhase, TalkStatus, TranslationStatus, VoiceStatus,
};
use puripuly_vrchat as vrchat;

use crate::core::{Core, Shared, Survey};
use crate::runtime::Runtime;
use crate::schedule::Resource;
use crate::service;
use crate::sound;
use crate::work::Managed;

pub(crate) struct Shown {
    survey: Arc<Survey>,
    revision: u64,
    running: Option<Arc<Settings>>,
}

impl<R: Runtime> Shared<R> {
    pub async fn keep_published(self: Arc<Self>) {
        loop {
            self.changed.notified().await;
            self.publish();
        }
    }

    pub fn publish_first(&self) {
        let state = &self.published;
        state.set(AppState {
            phase: AppPhase::Ready,
            core_version: messages::CORE_VERSION.to_owned(),
            instance_id: self.instance.clone(),
            attended: self.attended,
            log_directory: self.log.directory().display().to_string(),
        });
        state.set(puripuly_view::chat_section());
        self.publish();
    }

    pub fn publish(&self) {
        self.look(|core| {
            self.publish_settings(core);
            self.publish_running(core);
            self.publish_conversation(core);
            for (session, finished) in std::mem::take(&mut core.replies) {
                if let Some((_, client)) = core.sessions.iter().find(|(id, _)| *id == session) {
                    client.post(finished);
                }
            }
        });
    }

    fn publish_settings(&self, core: &mut Core<R>) {
        let survey = core.survey();
        let revision = core.schedule.revision();
        let same = |left: &Option<Arc<Settings>>, right: &Option<Arc<Settings>>| {
            left.as_ref().map(Arc::as_ptr) == right.as_ref().map(Arc::as_ptr)
        };
        if core.shown.as_ref().is_some_and(|shown| {
            Arc::ptr_eq(&shown.survey, &survey)
                && shown.revision == revision
                && same(&shown.running, &core.running)
        }) {
            return;
        }
        let state = &self.published;
        let (settings, evidence) = (core.settings.clone(), core.evidence.clone());
        state.set(puripuly_view::settings_section(
            puripuly_view::project_settings(&settings),
            core.schedule.ledger().revision() as i64,
        ));
        state.set(puripuly_view::build_choices(
            &settings,
            &evidence,
            Some(&survey.availability),
        ));
        state.set(puripuly_view::presets_section(
            &settings,
            Some(&evidence),
            |wanted| core.runs(wanted),
        ));
        state.set(puripuly_view::models_section(&evidence.models));
        state.set(puripuly_view::extensions_section(&ExtensionsStatus {
            directory: self.extensions_directory.display().to_string(),
            problems: problems(&core.extensions),
        }));
        state.set(puripuly_view::credentials_section(&settings, &evidence));
        let accepted = crate::link::notice_accepted(&settings);
        state.set(puripuly_view::consent_section(&settings, accepted));
        core.shown = Some(Shown {
            survey,
            revision,
            running: core.running.clone(),
        });
    }

    fn publish_running(&self, core: &mut Core<R>) {
        let state = &self.published;
        let survey = core.survey();
        let (settings, evidence) = (core.settings.clone(), core.evidence.clone());
        state.set(puripuly_view::accounts_section(
            &settings,
            &core.accounts.status(&settings, evidence.accounts.managed),
        ));
        let captions = captions_status(&core.captions);
        let dashboard = DashboardStatus {
            starting: Starting {
                talk: core.starts(Channel::Own),
                listen: core.starts(Channel::Peer),
                translation: core.schedule.starting(Resource::Translation),
            },
            talk: core.talk(),
            listen: core.listen(),
            translation: core.translation(),
        };
        let link = core.link_status();
        state.set(puripuly_view::direct_link_section(&link));
        state.set(puripuly_view::dashboard_section(
            &settings,
            &dashboard,
            &captions,
            link.receive_route,
            &survey.blocked,
        ));
        let notices = NoticeStatus {
            recognition: core.recognition_notice(),
            gpu: core.machines.gpu_notice(&settings),
            gemma: core.machines.gemma_notice(),
            vrchat_osc_disabled: core.osc_disabled,
            managed_auth_pending: core.accounts.signing_in_managed(),
        };
        state.set::<Vec<messages::Notice>>(core.notices.section(&notices, &captions));
        state.set::<Vec<messages::Alert>>(core.alerts.section());
        let placement = core.captions.draft.as_ref().map(placement);
        state.set(puripuly_view::captions_section(
            &settings, &captions, placement,
        ));
        state.set(puripuly_view::osc_section(
            &settings,
            &osc_status(&core.vrchat),
        ));
        state.set(puripuly_view::photo_section(
            &settings,
            &self.runtime.photo(),
        ));
        state.set(core.launch.clone());
        state.set(core.navigation.clone());
        state.set(messages::LiveState {
            voice_command: core.voice.heard(),
            direct_link: core.link.speech.clone(),
            ..core.live.section()
        });
        let voice = &core.voice.status;
        state.set(puripuly_view::voice_control_section(
            &settings,
            &VoiceStatus {
                available: voice.available,
                capture_available: voice.capture_available,
                ready: voice.ready,
                phase: voice.phase,
            },
            voice.result.as_ref().map(|shown| shown.outcome.clone()),
        ));
        if std::mem::take(&mut core.chat_moved)
            && let Some(puri) = self.runtime.chat()
        {
            let chat = puri.watch().borrow().clone();
            state.set::<messages::ChatState>(chat.state.clone());
            state.replace(chat.messages.iter().cloned());
        }
        if core.operations.moved() {
            state.replace(core.operations.shown());
        }
        let captures = (core.sound.told_talk, core.sound.listen.wanted);
        let mut avatar = avatar(&settings, captures, core.translating, core.captions.wanted);
        if let (Some(now), Some(before)) = (&mut avatar, &core.avatar) {
            for (resource, now, before) in [
                (Resource::Talk, &mut now.talk, before.talk),
                (Resource::Listen, &mut now.listen, before.listen),
                (
                    Resource::Translation,
                    &mut now.translation,
                    before.translation,
                ),
            ] {
                if core.schedule.switching(resource) {
                    *now = before;
                }
            }
        }
        if core.avatar != avatar {
            core.avatar.clone_from(&avatar);
            if let Some(avatar) = avatar {
                self.runtime.show_avatar(avatar);
            }
        }
        for (ticket, applied) in core.decided.drain(..) {
            self.runtime.avatar_decided(ticket, applied);
        }
    }

    fn publish_conversation(&self, core: &mut Core<R>) {
        let moved = std::mem::take(&mut core.moved);
        if std::mem::take(&mut core.redraw) {
            if core.times.len() != core.history.entries().len() {
                let kept: std::collections::HashSet<_> = core
                    .history
                    .entries()
                    .iter()
                    .map(|entry| entry.id)
                    .collect();
                core.times.retain(|turn, _| kept.contains(turn));
            }
            let entries: Vec<_> = core
                .history
                .entries()
                .iter()
                .map(|entry| Arc::new(self.conversation(core, entry)))
                .collect();
            self.published.replace(entries);
            return;
        }
        for (turn, channel) in moved {
            match core
                .history
                .entries()
                .iter()
                .rev()
                .find(|entry| entry.id == turn)
            {
                Some(entry) => {
                    self.published.put(self.conversation(core, entry));
                }
                None => {
                    let id = puripuly_view::conversation_id(channel, turn);
                    self.published.remove::<ConversationEntry>(&id);
                    core.times.remove(&turn);
                }
            }
        }
    }

    fn conversation(
        &self,
        core: &Core<R>,
        entry: &puripuly_conversation::Entry,
    ) -> ConversationEntry {
        puripuly_view::conversation_entry(puripuly_view::Entry {
            id: entry.id,
            channel: entry.channel,
            origin: match entry.origin {
                base::Origin::Typed => Origin::Typed,
                base::Origin::Copied => Origin::Clipboard,
                base::Origin::Spoken | base::Origin::Direct => Origin::Microphone,
            },
            time: core.times.get(&entry.id).map_or("", String::as_str),
            active: entry.active,
            source: self.passage(&entry.source, &entry.heard, entry.readable),
            translations: entry
                .translations
                .iter()
                .map(|text| self.passage(text, &[], true))
                .collect(),
            failed: entry.failed,
        })
    }

    fn passage<'a>(&self, text: &'a Text, heard: &[LanguageRun], readable: bool) -> Passage<'a> {
        let (read, readings) = if readable {
            match self.runtime.annotate(&text.text, &text.language, heard) {
                readings::Answer::Unreadable => (false, None),
                readings::Answer::Later => (true, None),
                readings::Answer::Now(annotation) => (true, Some(spans(&annotation))),
            }
        } else {
            (false, None)
        };
        Passage {
            text,
            read,
            readings,
        }
    }
}

impl<R: Runtime> Core<R> {
    fn talk(&self) -> TalkStatus {
        let state = &self.sound.talk;
        TalkStatus {
            wanted: state.wanted,
            active: state.phase == Phase::On,
            tried: self.sound.tried_talk,
            failure: state.trouble.as_ref().map(|trouble| trouble.code()),
            phase: match state.phase {
                Phase::Stopping => TalkPhase::Stopping,
                Phase::Failed => TalkPhase::Failed,
                _ => TalkPhase::Settled,
            },
            device: self.sound.shown(Channel::Own),
        }
    }

    fn listen(&self) -> ListenStatus {
        let state = &self.sound.listen;
        let trouble = state.trouble.as_ref();
        ListenStatus {
            wanted: state.wanted,
            active: state.phase == Phase::On,
            starting: self.starts(Channel::Peer),
            warning: trouble
                .filter(|_| sound::listens_to_program(&self.settings))
                .map(|trouble| trouble.code()),
            device: self.sound.shown(Channel::Peer),
        }
    }

    pub fn runs(&self, wanted: &Settings) -> bool {
        self.running
            .as_ref()
            .is_some_and(|running| running.same_configuration(wanted))
    }

    pub fn translation(&self) -> TranslationStatus {
        let account = service::account(&self.settings.intent.translation.connection);
        let on_trial = account
            .is_some_and(|account| self.evidence.managed_key(account) != ManagedKey::Conflict);
        let ready = self.ready() || on_trial;
        TranslationStatus {
            on: self.translating,
            starting: self.schedule.starting(Resource::Translation),
            needs_key: !ready,
            ready,
        }
    }

    pub fn declares(&self, name: &str) -> bool {
        let extensions = self.evidence.extensions.iter().flatten();
        let mut added = extensions.flat_map(|extension| &extension.secrets);
        puripuly_catalog::SECRETS.contains(&name) || added.any(|secret| secret.key == name)
    }

    pub fn conversation_moved(&mut self, turn: TurnId, channel: Channel) {
        self.moved.insert(turn, channel);
    }
}

fn spans(annotation: &readings::Annotation) -> Vec<ReadingSpan> {
    annotation
        .spans()
        .iter()
        .map(|span| ReadingSpan {
            text: span.text.to_string(),
            reading: span
                .reading
                .as_ref()
                .map(|reading| reading.text.to_string()),
            language: span
                .reading
                .as_ref()
                .map(|reading| reading.language.as_str().to_owned()),
        })
        .collect()
}

fn problems(extensions: &Extensions) -> Vec<ExtensionProblem> {
    extensions
        .refused
        .iter()
        .map(|refused| ExtensionProblem {
            file: refused
                .path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default(),
            detail: refused.reason.clone(),
        })
        .collect()
}

pub(crate) fn overlay_target(target: captions::Target) -> OverlayTarget {
    match target {
        captions::Target::SteamVr => OverlayTarget::SteamVr,
        captions::Target::Desktop => OverlayTarget::Desktop,
    }
}

pub(crate) fn lifecycle(lifecycle: captions::Lifecycle) -> CaptionsLifecycle {
    match lifecycle {
        captions::Lifecycle::Off => CaptionsLifecycle::Off,
        captions::Lifecycle::Starting => CaptionsLifecycle::Starting,
        captions::Lifecycle::Recovering => CaptionsLifecycle::Recovering,
        captions::Lifecycle::Connected => CaptionsLifecycle::Connected,
        captions::Lifecycle::Stopping => CaptionsLifecycle::Stopping,
        captions::Lifecycle::Failed => CaptionsLifecycle::Failed,
    }
}

fn captions_status(status: &captions::Status) -> CaptionsStatus {
    CaptionsStatus {
        wanted: status.wanted,
        lifecycle: lifecycle(status.lifecycle),
        failure: status.cause.map(|cause| cause.as_str().to_owned()),
        activation_pending: status.restarting,
        running: status.running,
        presented: status.effective.is_some() && status.visible,
        target: status.effective.map(overlay_target),
        desktop_visible: status.effective == Some(captions::Target::Desktop) && status.visible,
        locked: status.locked,
    }
}

pub(crate) fn placement(draft: &messages::renderer::Calibration) -> messages::Calibration {
    messages::Calibration {
        anchor: draft.anchor.clone(),
        distance: draft.distance,
        offset_x: draft.offset_x,
        offset_y: draft.offset_y,
        text_scale: draft.text_scale,
    }
}

fn osc_status(status: &vrchat::Status) -> OscStatus {
    OscStatus {
        availability: match status.availability {
            vrchat::Availability::Starting => OscAvailability::Starting,
            vrchat::Availability::Available => OscAvailability::Available,
            vrchat::Availability::Off => OscAvailability::Off,
            vrchat::Availability::ReceiverUnavailable => OscAvailability::ReceiverUnavailable,
            vrchat::Availability::SenderUnavailable => OscAvailability::SenderUnavailable,
            vrchat::Availability::Closed => OscAvailability::Closed,
        },
        effective_mode: match status.effective_mode() {
            vrchat::ConnectionMode::Automatic => OscMode::Automatic,
            vrchat::ConnectionMode::Manual => OscMode::Manual,
            vrchat::ConnectionMode::Off => OscMode::Off,
        },
        send_port: status.send_port,
        receive_port: status.receive_port,
        discovered: status.remote.is_some(),
    }
}

pub(crate) fn avatar(
    settings: &Settings,
    (talk, listen): (bool, bool),
    translation: bool,
    captions: bool,
) -> Option<vrchat::AvatarState> {
    let intent = &settings.intent;
    let languages = &intent.languages;
    let language = vrchat::LanguageId::from_code;
    let second = |code: &str| (!code.is_empty()).then(|| language(code));
    let realtime = intent.stt.custom.mode.as_str() == "realtime";
    let recognizer = |provider: &SttProvider| {
        vrchat::RecognizerId::from_name(match provider.as_str() {
            "custom" if realtime => "custom_realtime",
            "custom" => "custom_offline",
            name => name,
        })
    };
    Some(vrchat::AvatarState {
        talk,
        listen,
        translation,
        captions,
        peer_source_auto: languages.peer_source_mode.as_str() == "auto",
        mute_sync: intent.osc.vrc_mic_intercept,
        chatbox_source: intent.osc.chatbox_include_source,
        own_source: language(&languages.source_language)?,
        own_second_source: second(settings.effective_secondary_source_language()).flatten(),
        own_target: language(&languages.target_language)?,
        own_second_target: second(&languages.secondary_target_language).flatten(),
        peer_source: language(languages.effective_peer_source())?,
        peer_target: language(languages.effective_peer_target())?,
        own_recognizer: recognizer(&intent.stt.provider)?,
        peer_recognizer: recognizer(&intent.peer_stt.provider)?,
        translator: vrchat::TranslatorId::from_selection(
            intent.translation.model.as_str(),
            intent.translation.connection.as_str(),
        )?,
        preset: settings
            .active_preset()
            .and_then(vrchat::PresetSlot::from_number),
    })
}

pub(crate) fn dictionary_model(state: &readings::DictionaryState) -> ModelState {
    ModelState {
        asset: puripuly_view::ModelAsset {
            id: readings::DICTIONARY_ID,
            name: readings::DICTIONARY_NAME,
            description: "unidic_lite",
            purpose: puripuly_view::ModelPurpose::Reading,
            size_bytes: readings::DICTIONARY_BYTES,
            importable: false,
            required_files: &[],
        },
        status: match state.status {
            readings::DictionaryStatus::Missing => ModelStatus::Missing,
            readings::DictionaryStatus::Invalid => ModelStatus::Invalid,
            readings::DictionaryStatus::Installed => ModelStatus::Installed,
            readings::DictionaryStatus::Downloading { .. } => ModelStatus::Downloading,
            readings::DictionaryStatus::Deleting => ModelStatus::Deleting,
        },
        progress_percent: state.status.percent(),
        failure: state.failure.as_ref().map(|failure| failure.code.clone()),
    }
}

pub(crate) fn models(
    dictionary: &readings::DictionaryState,
    snapshot: &Snapshot,
) -> Vec<ModelState> {
    puripuly_view::LOCAL_MODELS
        .iter()
        .map(|asset| {
            let state = Package::from_id(asset.id)
                .map(|package| snapshot.of(package))
                .unwrap_or_default();
            let (status, progress_percent) = match state.status {
                Kept::Unchecked => (ModelStatus::Unchecked, None),
                Kept::Missing => (ModelStatus::Missing, None),
                Kept::Invalid => (ModelStatus::Invalid, None),
                Kept::Installed => (ModelStatus::Installed, None),
                Kept::Downloading { percent } => (ModelStatus::Downloading, Some(percent)),
                Kept::Importing { percent } => (ModelStatus::Importing, Some(percent)),
                Kept::Preparing => (ModelStatus::Downloading, Some(100)),
                Kept::Deleting => (ModelStatus::Deleting, None),
            };
            ModelState {
                asset: *asset,
                status,
                progress_percent,
                failure: state.failure.as_ref().map(|failure| failure.code.clone()),
            }
        })
        .chain([dictionary_model(dictionary)])
        .collect()
}
