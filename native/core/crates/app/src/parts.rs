use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use puripuly_accounts::{Refusal, SignIn, Source, Status as Managed};
use puripuly_audio::loopback;
use puripuly_audio::microphone::{self, Choice, Microphone};
use puripuly_audio::program::{self, Program};
use puripuly_base::speech::LanguageRun;
use puripuly_base::{Channel, Clock, Failure, FailureCategory, PhotoStatus, paths};
use puripuly_captions::{
    self as captions, CaptionsHandle, Command, Guide, GuideRequest, Guides, ReadingScheme,
    ReadingSpan,
};
use puripuly_control::runtime::{
    Configuration, Configured, DictionaryAction, Heard, KeyCheck, LinkAnswer, LinkOrder, MayStore,
    ModelAction, Notice, Part, Recognized, Runtime, Show, Submission, Trial,
};
use puripuly_conversation::{Event, TypedLine};
use puripuly_gemma::{self as gemma, GemmaHandle};
use puripuly_helpers::{ClipboardHandle, start_clipboard};
use puripuly_host::{self as host, Circumstances, Failures, Log, Severity};
use puripuly_link::Stopped;
use puripuly_listening::{
    self as listening, EarFiles, Ears, FreeTiers, Hearer, Plan, Switch, Tools,
};
use puripuly_local::{self as local, Programs, Stage};
use puripuly_models::{self as models, ModelsHandle, Package};
use puripuly_photo::Calibration;
use puripuly_puri::Puri;
use puripuly_readings::{self as readings, Annotation, Language, ReadingsHandle};
use puripuly_relay::Access;
use puripuly_scene as scene;
use puripuly_secrets::SecretStore;
use puripuly_settings::{Keeper, ProcessTarget, Settings};
use puripuly_signin::chatgpt::{self, SignInFailed, SignedIn, SignedOut};
use puripuly_translation::{
    Answer, Disposition, HttpClients, Readiness, Reporter, Request, Secret, ServiceConfig,
    Translator,
};
use puripuly_voice::{self as voice, VoiceHandle};
use puripuly_vrchat::{self as vrchat, VrchatEvent, VrchatHandle};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::spawn_blocking;

use crate::accounts::{self, Accounts};
use crate::convert;
use crate::demand::Demand;
use crate::greetings::Greetings;
use crate::hearing::{let_go, tell_changes, tell_news};
use crate::journal::Journal;
use crate::launch::Launch;
use crate::link::{DirectLink, Parties};
use crate::mute::MuteSync;
use crate::photos::{Needs, Photos};
use crate::puri::Chat;
use crate::surroundings::Scene;
use crate::turns::{Listeners, Turns};
use crate::{relay, surroundings, voice as voice_input};

const LOOKING_BEGINS: Duration = Duration::from_millis(500);

pub struct Parts {
    captions: CaptionsHandle,
    vrchat: VrchatHandle,
    readings: ReadingsHandle,
    turns: Turns,
    http: HttpClients,
    service: Mutex<Service>,
    report: Reporter,
    settings: watch::Receiver<Arc<Settings>>,
    secrets: SecretStore,
    tools: Tools,
    talk: Switch,
    listen: Switch,
    mute: MuteSync,
    models: ModelsHandle,
    gemma: GemmaHandle,
    demand: Demand,
    accounts: Accounts,
    access: Access,
    photos: Photos,
    scene: Option<Arc<Scene>>,
    link: DirectLink,
    clipboard: ClipboardHandle,
    voice: VoiceHandle,
    puri: Arc<OnceLock<Puri>>,
}

pub struct Started {
    pub parts: Parts,
    pub notices: mpsc::UnboundedReceiver<Notice>,
    pub chat: Chat,
    pub launch: Launch,
}

struct Service {
    translator: Option<Translator>,
    concurrency: usize,
    readiness: Readiness,
}

struct ReadingGuides(ReadingsHandle);

impl Guides for ReadingGuides {
    fn guide(&self, request: &GuideRequest) -> Guide {
        match annotated(&self.0, &request.text, &request.language, &request.heard) {
            readings::Answer::Unreadable => Guide::None,
            readings::Answer::Later => Guide::Pending,
            readings::Answer::Now(annotation) => Guide::Ready(spans(&annotation)),
        }
    }
}

fn annotated(
    readings: &ReadingsHandle,
    text: &Arc<str>,
    language: &str,
    heard: &[LanguageRun],
) -> readings::Answer {
    let runs: Vec<_> = heard
        .iter()
        .map(|run| readings::LanguageRun {
            text: &text[run.text.clone()],
            language: &run.language,
        })
        .collect();
    readings.annotate(text, language, &runs)
}

fn spans(annotation: &Annotation) -> Arc<[ReadingSpan]> {
    let span = |span: &readings::Span| ReadingSpan {
        start: span.start,
        end: span.end,
        text: span.text.to_string(),
        reading: span
            .reading
            .as_ref()
            .map(|reading| reading.text.to_string()),
        language: span
            .reading
            .as_ref()
            .map(|reading| reading.language.as_str().to_owned()),
        scheme: span.reading.as_ref().map(|reading| match reading.language {
            Language::Japanese => ReadingScheme::Furigana,
            Language::Chinese => ReadingScheme::Pinyin,
            Language::Korean => ReadingScheme::RevisedRomanization,
        }),
    };
    annotation.spans().iter().map(span).collect()
}

fn reporter(failures: Failures) -> Reporter {
    Arc::new(move |failure, disposition| {
        let disposition = match disposition {
            Disposition::Recovered => host::Disposition::Recovered,
            Disposition::Degraded => host::Disposition::Degraded,
        };
        failures.report_as(
            &failure,
            &Circumstances {
                severity: Severity::Warning,
                disposition,
                stage: Some("translate"),
                ..Circumstances::default()
            },
        );
    })
}

impl Parts {
    pub fn start(
        settings_now: watch::Receiver<Arc<Settings>>,
        settings_path: &Path,
        secrets: &SecretStore,
        keeper: &Keeper,
        failures: Failures,
        log: Log,
    ) -> Started {
        let opened = settings_now.borrow().clone();
        let settings = &*opened;
        let clock = Clock::default();
        let (notices, outbox) = mpsc::unbounded_channel();
        let http = HttpClients::new();
        let readings = ReadingsHandle::start(
            &paths::user_data().join("models"),
            http.outside().cloned().map_err(Failure::from),
        );
        readings.configure(convert::readings(settings), &settings.intent.ui.locale);
        let (captions, reports) = captions::start(captions::Setup::new(
            convert::captions(settings, false),
            Arc::new(ReadingGuides(readings.clone())),
            clock,
        ));
        let (vrchat, events) =
            VrchatHandle::start(convert::connection(settings), convert::chatbox(settings));
        let (models, releases) = models::start(models::Setup::new(
            http.clone(),
            settings.intent.ui.locale.as_str(),
        ));
        let local = local::start(
            Arc::new(models.clone()),
            Programs::from_environment(),
            clock,
        );
        let gemma = gemma::start(gemma::Setup::new(
            Arc::new(models.clone()),
            http.clone(),
            clock,
        ));
        let tools = Tools {
            clock,
            models: models.clone(),
            local: local.clone(),
            http: http.clone(),
            microphone: Microphone::start(microphone::Setup {
                choice: convert::microphone(settings),
                clock,
                microphones: microphone::from_environment(),
            }),
            ears: Ears::new(EarFiles::from_environment(), clock),
            free_tiers: FreeTiers::default(),
        };
        let accounts = Accounts::start(
            settings_now.clone(),
            secrets,
            keeper,
            &http,
            &failures,
            &notices,
        );
        let access = Access::new(
            http.clone(),
            Arc::new(accounts.managed().installation()),
            relay::broker(settings),
            relay::LOOPBACK,
        );
        let photos = Photos::start(
            Needs {
                settings: settings_now.clone(),
                settings_path,
                keeper,
                secrets,
                http: &http,
                managed: relay::photo_line(&access),
                chatgpt: accounts.chatgpt(),
                clock,
            },
            notices.clone(),
        );
        let (translated, first_translation) = oneshot::channel();
        let (news, heard) = mpsc::unbounded_channel();
        let talk = Switch::start(Channel::Own, tools.clone(), news.clone());
        let listen = Switch::start(Channel::Peer, tools.clone(), news);
        let demand = Demand::new(gemma.clone(), opened.clone());
        let mute = MuteSync::new(talk.clone(), settings.intent.osc.vrc_mic_intercept, clock);
        let speaking = convert::speaking(settings, false);
        let concurrency = speaking.concurrency;
        let (link, linked) = DirectLink::start(clock);
        let turns = Turns::start(
            speaking,
            clock,
            Listeners {
                journal: Journal::new(log.clone()),
                failures: failures.clone(),
                captions: captions.clone(),
                vrchat: vrchat.clone(),
                talk: talk.clone(),
                listen: listen.clone(),
                link: link.clone(),
                control: notices.clone(),
                translated: Some(translated),
            },
        );
        let scene = surroundings::watch_scene(settings, &turns, photos.handle(), &link, &failures);
        let parties = Parties {
            talk: talk.clone(),
            listen: listen.clone(),
            turns: turns.clone(),
            scene: scene.clone(),
        };
        tokio::spawn(link.clone().carry_out(linked, parties, notices.clone()));
        let (clipboard, copied) = start_clipboard(settings.intent.clipboard.auto_translate_enabled);
        tokio::spawn(surroundings::say_copied(
            copied,
            turns.clone(),
            failures.clone(),
        ));
        let voice = voice_input::start(settings_now.clone(), &tools, secrets, log, &notices);
        let puri = Arc::new(OnceLock::new());
        let chat = Chat {
            puri: puri.clone(),
            relay: relay::relay(&access),
            clock,
            failures: failures.clone(),
            notices: notices.clone(),
        };
        let launch = Launch {
            http: http.clone(),
            keeper: keeper.clone(),
            accounts: accounts.managed().clone(),
            failures: failures.clone(),
            translated: first_translation,
        };
        tokio::spawn(tell_captions(
            captions.clone(),
            reports,
            turns.clone(),
            notices.clone(),
        ));
        tokio::spawn(tell_vrchat(
            events,
            mute.clone(),
            failures.clone(),
            notices.clone(),
        ));
        tokio::spawn(tell_news(
            heard,
            Greetings::new(vrchat.clone(), settings_now.clone(), clock),
            turns.clone(),
            demand.clone(),
            link.clone(),
            notices.clone(),
        ));
        tokio::spawn(let_go(releases, local.clone(), gemma.clone()));
        let tell = || notices.clone();
        tell_changes(tools.microphone.watch(), tell(), Notice::Microphone);
        tell_changes(tools.microphone.devices(), tell(), Notice::Microphones);
        tell_changes(models.watch(), tell(), Notice::Models);
        tell_changes(gemma.watch(), tell(), Notice::Gemma);
        tell_changes(local.gpu(), tell(), Notice::Gpu);
        for channel in [Channel::Own, Channel::Peer] {
            tell_changes(local.processor(channel), tell(), move |status| {
                Notice::Processor(channel, status)
            });
        }
        tokio::spawn(tell_readings(readings.clone(), captions.clone(), notices));
        let service = Mutex::new(Service {
            translator: None,
            concurrency,
            readiness: convert::readiness(settings, false),
        });
        let report = reporter(failures);
        Started {
            parts: Self {
                captions,
                vrchat,
                readings,
                turns,
                http,
                service,
                report,
                settings: settings_now,
                secrets: secrets.clone(),
                tools,
                talk,
                listen,
                mute,
                models,
                gemma,
                demand,
                accounts,
                access,
                photos,
                scene,
                link,
                clipboard,
                voice,
                puri,
            },
            notices: outbox,
            chat,
            launch,
        }
    }

    fn service<T>(&self, change: impl FnOnce(&mut Service) -> T) -> T {
        change(&mut self.service.lock().unwrap_or_else(PoisonError::into_inner))
    }

    fn settings(&self) -> Arc<Settings> {
        self.settings.borrow().clone()
    }

    fn switch(&self, channel: Channel) -> &Switch {
        match channel {
            Channel::Own => &self.talk,
            Channel::Peer => &self.listen,
        }
    }

    async fn plan(
        &self,
        settings: &Settings,
        channel: Channel,
    ) -> impl Future<Output = Option<Failure>> + Send + use<> {
        let switch = self.switch(channel);
        let plan = Plan::new(settings, channel, &self.secrets).await;
        let before = switch.state();
        let taken_up = switch.adopt(plan);
        async move {
            let after = taken_up.await;
            let trouble = after.trouble.as_ref().filter(|_| before.wanted)?;
            let known = before
                .trouble
                .is_some_and(|before| before.failure.id == trouble.failure.id);
            (after.kept() || !known).then(|| trouble.failure.as_ref().clone())
        }
    }
}

pub async fn tell_captions(
    captions: CaptionsHandle,
    mut reports: mpsc::UnboundedReceiver<captions::Report>,
    turns: Turns,
    notices: mpsc::UnboundedSender<Notice>,
) {
    let mut status = captions.watch();
    loop {
        let notice = tokio::select! {
            report = reports.recv() => match report {
                Some(captions::Report::Seen(piece, seen)) => {
                    turns.happened(Event::Seen { piece, seen });
                    continue;
                }
                Some(report) => Notice::CaptionsReport(report),
                None => return,
            },
            Ok(()) = status.changed() => {
                let status = status.borrow_and_update().clone();
                turns.captions(&status);
                Notice::Captions(status)
            }
        };
        if notices.send(notice).is_err() {
            return;
        }
    }
}

async fn tell_vrchat(
    mut events: mpsc::UnboundedReceiver<VrchatEvent>,
    mute: MuteSync,
    failures: Failures,
    notices: mpsc::UnboundedSender<Notice>,
) {
    while let Some(event) = events.recv().await {
        let notice = match event {
            VrchatEvent::Status(status) => {
                mute.receive(status.receive_port.is_some());
                Notice::Vrchat(*status)
            }
            VrchatEvent::Muted(muted) => {
                mute.muted(muted);
                continue;
            }
            VrchatEvent::OscDisabled(disabled) => Notice::OscDisabled(disabled),
            VrchatEvent::Sent(turn) => Notice::ChatboxSent(Some(turn)),
            VrchatEvent::Failed(incident) => {
                failures.report_as(
                    &incident.failure,
                    &Circumstances {
                        severity: incident.severity,
                        disposition: incident.disposition,
                        stage: incident.stage,
                        ..Circumstances::default()
                    },
                );
                continue;
            }
            VrchatEvent::Wish { ticket, wish } => Notice::Wish(ticket, wish),
        };
        if notices.send(notice).is_err() {
            return;
        }
    }
}

async fn tell_readings(
    readings: ReadingsHandle,
    captions: CaptionsHandle,
    notices: mpsc::UnboundedSender<Notice>,
) {
    let (mut changes, mut dictionary) = (readings.changes(), readings.dictionary());
    dictionary.mark_changed();
    loop {
        let notice = tokio::select! {
            changed = changes.changed() => match changed {
                Ok(()) => {
                    captions.guides_changed();
                    Notice::ReadingsChanged
                }
                Err(_) => return,
            },
            Ok(()) = dictionary.changed() => {
                Notice::Dictionary(dictionary.borrow_and_update().clone())
            }
        };
        if notices.send(notice).is_err() {
            return;
        }
    }
}

impl Runtime for Parts {
    async fn configure(&self, configuration: Configuration) -> Configured {
        let settings = &*configuration.settings;
        let speaking = convert::speaking(settings, configuration.translating);
        let limit = speaking.concurrency;
        let readiness = convert::readiness(settings, configuration.translating);
        let replaced = self.service(|service| {
            let changed = std::mem::replace(&mut service.readiness, readiness) != readiness;
            if let Some(translator) = service.translator.as_ref().filter(|_| changed) {
                translator.keep_ready(readiness);
            }
            if std::mem::replace(&mut service.concurrency, limit) == limit {
                return None;
            }
            let translator = service.translator.take()?.with_concurrency(limit);
            Some(service.translator.insert(translator).clone())
        });
        if let Some(translator) = replaced {
            self.turns.limit(translator);
        }
        self.readings
            .configure(convert::readings(settings), &settings.intent.ui.locale);
        let captions = convert::captions(settings, configuration.translating);
        let _ = self.captions.command(Command::Configure(captions)).await;
        self.vrchat.configure_chatbox(convert::chatbox(settings));
        self.vrchat.connect(convert::connection(settings));
        self.turns.configure(speaking);
        self.demand
            .configure(configuration.settings.clone(), configuration.translating);
        self.models.set_locale(settings.intent.ui.locale.as_str());
        self.accounts.configure(settings);
        self.access.ask(relay::broker(settings));
        self.photos.configure(settings);
        if let Some(scene) = &self.scene {
            scene.configure(settings);
        }
        self.clipboard
            .configure(settings.intent.clipboard.auto_translate_enabled);
        self.mute.follow(settings.intent.osc.vrc_mic_intercept);
        self.tools.microphone.choose(convert::microphone(settings));
        let (talk, listen) = tokio::join!(
            self.plan(settings, Channel::Own),
            self.plan(settings, Channel::Peer),
        );
        Configured {
            failures: Vec::new(),
            taken_up: Box::pin(async {
                let (talk, listen) = tokio::join!(talk, listen);
                talk.into_iter().chain(listen).collect()
            }),
        }
    }

    async fn use_service(&self, service: Option<ServiceConfig>) -> Result<(), Failure> {
        let selection = match &service {
            Some(ServiceConfig::Gemma(selection)) => Some(selection.clone()),
            _ => None,
        };
        let translator = self.service(|current| {
            current.translator = service.map(|service| {
                let report = self.report.clone();
                match service {
                    ServiceConfig::Gemma(selection) => {
                        Translator::on_gemma(self.gemma.with(selection), report)
                    }
                    ServiceConfig::ChatGpt => self.accounts.translator(report),
                    service => Translator::new(service, self.http.clone(), report),
                }
                .with_concurrency(current.concurrency)
            });
            if let Some(translator) = &current.translator {
                translator.keep_ready(current.readiness);
            }
            current.translator.clone()
        });
        self.demand.choose(selection);
        self.turns.serve(translator).await;
        Ok(())
    }

    async fn probe(&self, request: Request) -> Result<Answer, Failure> {
        match self.service(|service| service.translator.clone()) {
            Some(translator) => translator.translate(request).await,
            None => Err(Failure::new(
                "translation",
                "probe",
                "translation_unavailable",
                FailureCategory::Unavailable,
            )),
        }
    }

    async fn verify(&self, check: KeyCheck, key: Secret) -> Result<(), Failure> {
        match check {
            KeyCheck::Translation(check) => check.run(&key, &self.http).await,
            KeyCheck::Recognition(check) => check.run(&key, &self.http).await,
        }
    }

    async fn submit_line(&self, text: &str) -> Submission {
        self.turns.submit(TypedLine::new(text)).await
    }

    fn composing(&self, active: bool) {
        self.turns.composing(active);
    }

    async fn capture(&self, channel: Channel, on: bool) -> listening::State {
        self.switch(channel).set(on).await
    }

    async fn retry_capture(&self) -> listening::State {
        self.listen.retry().await
    }

    fn measure(&self, channel: Channel, on: bool) {
        self.switch(channel).measure(on);
    }

    async fn try_microphone(&self, choice: Choice, limit: Duration) -> Trial {
        let settings = self.settings();
        let hearer = Hearer::new(&settings, Channel::Own);
        let ear = listening::ear(&settings, Channel::Own, &hearer);
        let tried = listening::try_microphone(&self.tools, choice, ear, limit).await;
        Trial {
            microphone: tried.microphone,
            opened: tried.opened,
            frames: u32::try_from(tried.levels.len()).unwrap_or(u32::MAX),
            samples: tried
                .levels
                .iter()
                .map(|level| Heard {
                    level: level.peak.into(),
                    probability: level.likeness.into(),
                    speech: level.voiced,
                })
                .collect(),
        }
    }

    async fn probe_recognition(
        &self,
        channel: Channel,
        sound: Arc<[f32]>,
        rate: u32,
    ) -> Result<Recognized, Failure> {
        let plan = Plan::new(&self.settings(), channel, &self.secrets).await;
        let probed = listening::probe(&self.tools, channel, &plan, &sound, rate).await?;
        Ok(Recognized {
            provider: plan.hearer.provider().into(),
            samples: probed.samples,
            rate: puripuly_base::speech::RATE as u32,
            text_found: probed.text_found,
        })
    }

    async fn outputs(&self) -> Result<Vec<String>, Failure> {
        let names = spawn_blocking(loopback::output_names).await;
        let refused = |detail: String| {
            let category = FailureCategory::Unavailable;
            Failure::new("capture", "enumerate", "outputs_unavailable", category)
                .with("detail", detail)
        };
        names
            .map_err(|error| refused(error.to_string()))?
            .map_err(|error| refused(error.to_string()))
    }

    async fn programs(&self) -> Vec<Program> {
        let found = spawn_blocking(|| program::processes().map(|found| program::programs(&found)));
        match found.await {
            Ok(Ok(programs)) => programs,
            Ok(Err(error)) => {
                log::warn!("[Capture] programs_unknown {error}");
                Vec::new()
            }
            Err(_) => Vec::new(),
        }
    }

    async fn missing_program(&self, target: &ProcessTarget) -> Option<&'static str> {
        if !program::supported() {
            return Some(program::Missing::UnsupportedPlatform.as_str());
        }
        let target = target.clone();
        let look = move || program::processes().map(|found| program::find(&target, &found).err());
        match spawn_blocking(look).await {
            Ok(Ok(missing)) => missing.map(program::Missing::as_str),
            Ok(Err(error)) => {
                log::warn!("[Capture] programs_unknown {error}");
                Some(program::Missing::NoProcess.as_str())
            }
            Err(_) => Some(program::Missing::NoProcess.as_str()),
        }
    }

    async fn model(&self, package: Package, action: ModelAction) -> Result<(), Failure> {
        match action {
            ModelAction::Download(source) => self.models.download(package, source).await,
            ModelAction::Import(folder) => self.models.import(package, folder).await,
            ModelAction::Delete => self.models.delete(package).await,
        }
    }

    async fn cancel_model(&self, package: Package) -> bool {
        self.models.cancel(package).await
    }

    async fn check_models(&self) {
        self.models.refresh();
        for package in Package::all() {
            self.models.installed(package).await;
        }
    }

    fn gpu_status(&self) -> local::Status {
        self.tools.local.gpu().borrow().clone()
    }

    async fn look_for_gpus(&self) {
        let mut status = self.tools.local.gpu();
        status.mark_unchanged();
        self.tools.local.look_for_gpus();
        let looking = |status: &local::Status| status.stage == Stage::Looking;
        let _ = tokio::time::timeout(LOOKING_BEGINS, status.wait_for(looking)).await;
        let _ = status.wait_for(|status| !looking(status)).await;
    }

    async fn gemma_adapters(&self) -> Vec<gemma::Adapter> {
        self.gemma.adapters().await
    }

    async fn prepare_gemma(&self, download: bool) -> Result<Arc<gemma::Status>, Failure> {
        self.demand.prepare(download).await
    }

    async fn cancel_gemma(&self) -> bool {
        self.gemma.cancel().await
    }

    async fn show_captions(&self, on: bool) -> captions::Status {
        let _ = self.captions.command(Command::Set(on)).await;
        self.captions.settled().await
    }

    async fn lock_captions(&self, locked: bool) -> Result<captions::Status, captions::Unavailable> {
        self.captions.command(Command::Lock(locked)).await
    }

    async fn recentre_captions(&self) {
        let _ = self.captions.command(Command::ResetWindow).await;
    }

    async fn calibrate(
        &self,
        edit: captions::CalibrationEdit,
    ) -> Result<captions::Status, captions::Unavailable> {
        self.captions.command(Command::Calibrate(edit)).await
    }

    fn annotate(&self, text: &Arc<str>, language: &str, heard: &[LanguageRun]) -> readings::Answer {
        annotated(&self.readings, text, language, heard)
    }

    async fn rediscover(&self) -> vrchat::Rediscovery {
        self.vrchat.rediscover().await
    }

    fn show_avatar(&self, state: vrchat::AvatarState) {
        self.vrchat.publish(state);
    }

    fn avatar_decided(&self, ticket: vrchat::Ticket, applied: bool) {
        self.vrchat.decided(ticket, applied);
    }

    async fn dictionary(&self, action: DictionaryAction) -> Result<(), Failure> {
        match action {
            DictionaryAction::Download => self.readings.download().await,
            DictionaryAction::Delete => self.readings.delete().await,
        }
    }

    fn cancel_dictionary(&self) -> bool {
        self.readings.cancel()
    }

    fn check_dictionary(&self) {
        self.readings.refresh();
    }

    fn open_page(&self, url: &str) -> bool {
        accounts::open_page(url)
    }

    async fn sign_in_managed(&self, request: SignIn) -> Result<(), Refusal> {
        self.accounts.sign_in(request).await
    }

    fn cancel_managed_sign_in(&self) -> bool {
        self.accounts.cancel_sign_in()
    }

    async fn sign_out_managed(&self, source: Source) -> Result<(), Refusal> {
        self.accounts.sign_out(source).await
    }

    async fn prepare_managed(&self) -> Result<(), Refusal> {
        self.accounts.prepare().await
    }

    async fn refresh_managed(&self) -> (Managed, Result<(), Refusal>) {
        self.accounts.refresh().await
    }

    async fn sign_in_openrouter(&self, show: Show) -> Result<puripuly_secrets::Secret, Failure> {
        self.accounts.sign_in_openrouter(show).await
    }

    fn chatgpt(&self) -> chatgpt::Status {
        self.accounts.chatgpt().watch().borrow().clone()
    }

    async fn look_at_chatgpt(&self) {
        self.accounts.chatgpt().look().await;
    }

    async fn sign_in_chatgpt(
        &self,
        show: Show,
        may_store: MayStore,
    ) -> Result<SignedIn, SignInFailed> {
        self.accounts.sign_in_chatgpt(show, may_store).await
    }

    async fn sign_out_chatgpt(&self) -> SignedOut {
        self.accounts.sign_out_chatgpt().await
    }

    fn key_changed(&self) {
        self.photos.handle().access_changed();
    }

    fn photo(&self) -> PhotoStatus {
        self.photos.now()
    }

    async fn photo_status(&self, refresh: bool) -> PhotoStatus {
        self.photos.status(refresh).await
    }

    async fn test_photo(&self) -> Result<&'static str, Calibration> {
        self.photos.handle().test_coordinates().await
    }

    fn scene(&self) -> Option<scene::Status> {
        self.scene.as_ref().map(|scene| scene.status())
    }

    fn chat(&self) -> Option<Puri> {
        self.puri.get().cloned()
    }

    fn voice_status(&self) -> voice::Status {
        self.voice.watch().borrow().clone()
    }

    async fn apply_voice_input(&self) -> voice::Status {
        self.voice.apply().await
    }

    async fn interpret(&self, transcript: String) -> voice::Decision {
        self.voice.interpret(transcript).await
    }

    fn carried_out(&self, turn: voice::Turn, receipt: voice::Receipt) {
        self.voice.carried_out(turn, receipt);
    }

    fn reserve_microphone(&self, reserved: bool) -> impl Future<Output = ()> + Send {
        self.voice.reserve_microphone(reserved)
    }

    fn link_status(&self) -> puripuly_link::Status {
        self.link.link.status()
    }

    async fn direct_link(&self, order: LinkOrder) -> Result<LinkAnswer, Stopped> {
        let link = &self.link.link;
        Ok(match order {
            LinkOrder::Start => {
                link.start().await?;
                LinkAnswer::Done
            }
            LinkOrder::Stop => {
                link.stop().await?;
                LinkAnswer::Done
            }
            LinkOrder::Invite => LinkAnswer::Invitation(link.invite().await?),
            LinkOrder::Join(invitation) => LinkAnswer::Joined(link.join(&invitation).await?),
        })
    }

    async fn close(&self, part: Part) -> Result<(), Failure> {
        match part {
            Part::Voice => self.voice.close().await,
            Part::Link => self.link.link.close().await,
            Part::Chat => {
                if let Some(puri) = self.puri.get() {
                    puri.close().await;
                }
            }
            Part::Photos => {
                self.photos.handle().close().await;
                if let Some(scene) = &self.scene {
                    scene.close().await;
                }
            }
            Part::Listening => {
                tokio::join!(self.talk.close(), self.listen.close());
                self.tools.microphone.close().await;
            }
            Part::Models => {
                tokio::join!(self.gemma.close(), self.models.close());
            }
            Part::Typing => {
                self.clipboard.close().await;
                self.vrchat.stop_typing();
            }
            Part::Captions => self.captions.close().await,
            Part::Readings => self.readings.close().await,
            Part::Conversation => self.turns.close().await,
            Part::Translation => self.service(|service| service.translator = None),
            Part::Vrchat => self.vrchat.close().await,
            Part::Accounts => self.accounts.close().await,
        }
        Ok(())
    }
}
