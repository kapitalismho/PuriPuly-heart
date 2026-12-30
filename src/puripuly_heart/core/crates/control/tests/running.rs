#[path = "running/keys.rs"]
mod keys;
#[path = "running/link.rs"]
mod link;
#[path = "running/spoken.rs"]
mod spoken;

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::Duration;

use puripuly_accounts::{self as accounts, Refusal, Refused, Source};
use puripuly_audio::program::Program;
use puripuly_audio::{loopback, microphone};
use puripuly_base::speech::LanguageRun;
use puripuly_base::tinyasr::Pack;
use puripuly_base::{
    Channel, Failure, FailureCategory, Origin, PhotoStatus, Target, TargetState, Text, Time, Turn,
    TurnId, TurnPhase,
};
use puripuly_captions as captions;
use puripuly_control::{
    Configuration, Configured, Control, DictionaryAction, Heard, KeyCheck, LineSubmission,
    LinkAnswer, LinkOrder, ModelAction, Notice, Opening, Part, Recognized, Runtime, Trial,
    runtime::{MayStore, Show},
};
use puripuly_gemma as gemma;
use puripuly_host::{Claim, Host, HostConfig, Launch};
use puripuly_listening as listening;
use puripuly_local as local;
use puripuly_models::{Package, machine as models};
use puripuly_photo::Calibration;
use puripuly_puri::{self as puri, Puri};
use puripuly_readings as readings;
use puripuly_relay::{Access, Answering, Installation, Relay};
use puripuly_scene as scene;
use puripuly_secrets::{Backend, ManagedIdentity, SavedIdentity, Secret, SecretStore};
use puripuly_settings::{Keeper, ProcessTarget, Settings};
use puripuly_signin::chatgpt;
use puripuly_translation as translation;
use puripuly_voice as voice;
use puripuly_vrchat as vrchat;
use serde_json::{Map, Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::net::windows::named_pipe::NamedPipeClient;
use tokio::sync::{oneshot, watch};

const KEY: &str = "sk-or-first-key-0001";
const OTHER_KEY: &str = "sk-or-second-key-0002";

static SANDBOX: LazyLock<tempfile::TempDir> = LazyLock::new(|| {
    let folder = tempfile::tempdir().unwrap();
    unsafe {
        std::env::set_var("LOCALAPPDATA", folder.path());
        std::env::set_var("APPDATA", folder.path());
        for name in puripuly_view::environment_names() {
            std::env::remove_var(name);
        }
    }
    folder
});

type Checked = Box<dyn FnOnce() + Send>;

struct Fake {
    calls: Mutex<Vec<String>>,
    failing: Mutex<bool>,
    key_works: Mutex<bool>,
    captions_open: watch::Sender<bool>,
    service_open: watch::Sender<bool>,
    dictionary_open: watch::Sender<bool>,
    lines: Mutex<Vec<oneshot::Sender<()>>>,
    service: Mutex<Option<translation::ServiceConfig>>,
    capture_open: watch::Sender<bool>,
    plans_taken: watch::Sender<bool>,
    plan_failure: Mutex<Option<Failure>>,
    troubles: Mutex<Vec<(Channel, listening::Trouble)>>,
    trial: Mutex<Trial>,
    gpus: Mutex<local::Status>,
    adapters_open: watch::Sender<bool>,
    model_open: watch::Sender<bool>,
    model_failure: Mutex<Option<Failure>>,
    models: Mutex<Arc<models::Snapshot>>,
    key_open: watch::Sender<bool>,
    avatar: Mutex<Vec<Avatar>>,
    secrets: Mutex<Option<SecretStore>>,
    sign_in_open: watch::Sender<bool>,
    sign_in_cancelled: watch::Sender<bool>,
    stores_open: watch::Sender<bool>,
    not_prepared: Mutex<Option<Refusal>>,
    not_signed_out: Mutex<Option<Refusal>>,
    probe_open: watch::Sender<bool>,
    trial_open: watch::Sender<bool>,
    chatgpt_failure: Mutex<Option<String>>,
    chatgpt: Mutex<chatgpt::Status>,
    chatgpt_stored: Mutex<Option<chatgpt::Status>>,
    revoking: watch::Sender<bool>,
    puri: OnceLock<Puri>,
    coordinates: Mutex<Option<&'static str>>,
    recognizer: Mutex<Option<Arc<str>>>,
    programs_checked: Mutex<VecDeque<Checked>>,
    receipts: Mutex<Vec<(voice::Turn, voice::Receipt)>>,
    microphone: Mutex<Vec<bool>>,
    link_orders: Mutex<Vec<String>>,
    link_open: watch::Sender<bool>,
    link: Mutex<puripuly_link::Status>,
}

struct Nobody;

impl Installation for Nobody {
    fn identity<'a>(&'a self, _: &'a url::Url) -> Answering<'a, Arc<ManagedIdentity>> {
        Box::pin(std::future::pending())
    }
}

fn unreachable_relay() -> Option<Relay> {
    let http = translation::HttpClients::new();
    let nowhere = "http://127.0.0.1:9";
    let access = Access::new(http, Arc::new(Nobody), nowhere.to_owned(), true);
    Relay::new(access, &format!("{nowhere}/v1/respond"), true)
}

const PAGE: &str = "https://example.test/authorize";
const NEXT_PAGE: &str = "https://example.test/authorize-again";

#[derive(Clone, Debug, PartialEq)]
enum Avatar {
    Shows(vrchat::AvatarState),
    Decided(u64, bool),
}

#[derive(Clone)]
struct Runner(Arc<Fake>);

impl Runner {
    fn new() -> Self {
        Self(Arc::new(Fake {
            calls: Mutex::default(),
            failing: Mutex::new(false),
            key_works: Mutex::new(true),
            captions_open: watch::channel(true).0,
            service_open: watch::channel(true).0,
            dictionary_open: watch::channel(true).0,
            lines: Mutex::default(),
            service: Mutex::default(),
            capture_open: watch::channel(true).0,
            plans_taken: watch::channel(true).0,
            plan_failure: Mutex::default(),
            troubles: Mutex::default(),
            trial: Mutex::default(),
            gpus: Mutex::new(local::Status {
                stage: local::Stage::Empty,
                model: None,
                gpus: Some(Arc::from([])),
                backend: None,
                device: None,
                failure: None,
            }),
            adapters_open: watch::channel(true).0,
            model_open: watch::channel(true).0,
            model_failure: Mutex::default(),
            models: Mutex::default(),
            key_open: watch::channel(true).0,
            avatar: Mutex::default(),
            secrets: Mutex::default(),
            sign_in_open: watch::channel(true).0,
            sign_in_cancelled: watch::channel(false).0,
            stores_open: watch::channel(true).0,
            not_prepared: Mutex::default(),
            not_signed_out: Mutex::default(),
            probe_open: watch::channel(true).0,
            trial_open: watch::channel(true).0,
            chatgpt_failure: Mutex::default(),
            chatgpt_stored: Mutex::default(),
            chatgpt: Mutex::new(chatgpt::Status {
                signed_in: Some(false),
                email: None,
            }),
            revoking: watch::channel(false).0,
            puri: OnceLock::new(),
            coordinates: Mutex::default(),
            recognizer: Mutex::new(Some("deepgram".into())),
            programs_checked: Mutex::default(),
            receipts: Mutex::default(),
            microphone: Mutex::default(),
            link_orders: Mutex::default(),
            link_open: watch::channel(true).0,
            link: Mutex::default(),
        }))
    }

    fn note(&self, call: impl Into<String>) {
        self.0.calls.lock().unwrap().push(call.into());
    }

    fn calls(&self) -> Vec<String> {
        std::mem::take(&mut self.0.calls.lock().unwrap())
    }

    async fn store(&self, name: &str, value: Option<&str>) {
        let secrets = self.0.secrets.lock().unwrap().clone().unwrap();
        let value = value.map(|value| Secret::from(value.to_owned()));
        let _ = secrets.replace(name, value).await.unwrap();
    }

    async fn authorized(&self) -> bool {
        let (mut open, mut cancelled) = (
            self.0.sign_in_open.subscribe(),
            self.0.sign_in_cancelled.subscribe(),
        );
        tokio::select! {
            biased;
            _ = cancelled.wait_for(|cancelled| *cancelled) => false,
            _ = open.wait_for(|open| *open) => true,
        }
    }

    async fn until_called(&self, call: &str) {
        for _ in 0..1_000 {
            if self.0.calls.lock().unwrap().iter().any(|made| made == call) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("{call} was not called");
    }

    fn captions(&self, on: bool) -> captions::Status {
        captions::Status {
            wanted: on,
            lifecycle: if on {
                captions::Lifecycle::Connected
            } else {
                captions::Lifecycle::Off
            },
            effective: on.then_some(captions::Target::SteamVr),
            ..captions::Status::default()
        }
    }
}

fn refusal(refused: Refused, code: &'static str) -> Refusal {
    Refusal {
        refused,
        code,
        message: None,
        failure: None,
    }
}

fn managed(remaining_percent: Option<u8>) -> accounts::Status {
    accounts::Status {
        provider: Some(Source::Discord),
        available: true,
        key_present: true,
        trial: accounts::Trial::Active,
        remaining_percent,
        percent_is_stale: false,
        usage_failure: None,
        sign_in: None,
    }
}

fn failure(code: &str) -> Failure {
    Failure::new("trial", "work", code, FailureCategory::Provider)
}

impl Runtime for Runner {
    async fn configure(&self, configuration: Configuration) -> Configured {
        self.note(format!(
            "configure translating={}",
            configuration.translating
        ));
        let failing = *self.0.failing.lock().unwrap();
        let mut taken = self.0.plans_taken.subscribe();
        let trouble = self.0.plan_failure.lock().unwrap().clone();
        Configured {
            failures: failing
                .then(|| failure("not_configured"))
                .into_iter()
                .collect(),
            taken_up: Box::pin(async move {
                let _ = taken.wait_for(|taken| *taken).await;
                trouble.into_iter().collect()
            }),
        }
    }

    async fn use_service(&self, service: Option<translation::ServiceConfig>) {
        self.note(if service.is_some() {
            "service"
        } else {
            "no service"
        });
        let mut open = self.0.service_open.subscribe();
        let _ = open.wait_for(|open| *open).await;
        *self.0.service.lock().unwrap() = service;
    }

    async fn probe(&self, request: translation::Request) -> Result<translation::Answer, Failure> {
        self.note(format!("probe {}", request.target_language));
        let mut open = self.0.probe_open.subscribe();
        let _ = open.wait_for(|open| *open).await;
        if &*request.target_language == "fr" {
            return Err(failure("refused"));
        }
        Ok(translation::Answer { text: "ok".into() })
    }

    async fn verify(&self, _: KeyCheck, _: translation::Secret) -> Result<(), Failure> {
        self.note("verify");
        let mut open = self.0.key_open.subscribe();
        let _ = open.wait_for(|open| *open).await;
        if *self.0.key_works.lock().unwrap() {
            return Ok(());
        }
        Err(Failure::new(
            "trial",
            "verify",
            "refused",
            FailureCategory::Authentication,
        ))
    }

    async fn submit_line(&self, _: &str) -> LineSubmission {
        let (done, settled) = oneshot::channel();
        self.0.lines.lock().unwrap().push(done);
        self.note("line");
        LineSubmission::Admitted {
            turn: TurnId(7),
            settled,
        }
    }

    fn composing(&self, active: bool) {
        self.note(format!("composing {active}"));
    }

    async fn capture(&self, channel: Channel, on: bool) -> listening::State {
        self.note(format!("capture {channel:?} {on}"));
        if on {
            let mut open = self.0.capture_open.subscribe();
            let _ = open.wait_for(|open| *open).await;
        }
        let troubles = self.0.troubles.lock().unwrap();
        let trouble = troubles
            .iter()
            .find(|(troubled, _)| *troubled == channel && on)
            .map(|(_, trouble)| trouble.clone());
        listening::State {
            wanted: on,
            phase: match (on, &trouble) {
                (false, _) => listening::Phase::Off,
                (true, None) => listening::Phase::On,
                (true, Some(_)) => listening::Phase::Failed,
            },
            trouble,
            provider: self.0.recognizer.lock().unwrap().clone().filter(|_| on),
            ..listening::State::default()
        }
    }

    async fn retry_capture(&self) -> listening::State {
        self.capture(Channel::Peer, true).await
    }

    fn measure(&self, channel: Channel, on: bool) {
        self.note(format!("measure {channel:?} {on}"));
    }

    async fn try_microphone(&self, choice: microphone::Choice, _: Duration) -> Trial {
        self.note(format!(
            "try {} {} {}",
            choice.host_api, choice.device, choice.fallback
        ));
        let mut open = self.0.trial_open.subscribe();
        let _ = open.wait_for(|open| *open).await;
        self.0.trial.lock().unwrap().clone()
    }

    async fn probe_recognition(
        &self,
        _: Channel,
        sound: Arc<[f32]>,
        rate: u32,
    ) -> Result<Recognized, Failure> {
        Ok(Recognized {
            provider: "deepgram".into(),
            samples: sound.len(),
            rate,
            text_found: Ok(true),
        })
    }

    async fn outputs(&self) -> Result<Vec<String>, Failure> {
        Ok(vec!["Speakers".to_owned()])
    }

    async fn programs(&self) -> Vec<Program> {
        Vec::new()
    }

    async fn missing_program(&self, _: &ProcessTarget) -> Option<&'static str> {
        let checked = self.0.programs_checked.lock().unwrap().pop_front();
        if let Some(checked) = checked {
            checked();
        }
        None
    }

    async fn model(&self, package: Package, action: ModelAction) -> Result<(), Failure> {
        self.note(format!("model {} {action:?}", package.id()));
        let mut open = self.0.model_open.subscribe();
        let _ = open.wait_for(|open| *open).await;
        self.0
            .model_failure
            .lock()
            .unwrap()
            .clone()
            .map_or(Ok(()), Err)
    }

    async fn cancel_model(&self, package: Package) -> bool {
        self.note(format!("cancel {}", package.id()));
        let running = !*self.0.model_open.borrow();
        if running {
            *self.0.model_failure.lock().unwrap() = Some(failure("cancelled"));
            self.0.model_open.send_replace(true);
        }
        running
    }

    async fn check_models(&self) {}

    fn model_snapshot(&self) -> Arc<models::Snapshot> {
        self.0.models.lock().unwrap().clone()
    }

    fn gpu_status(&self) -> local::Status {
        self.0.gpus.lock().unwrap().clone()
    }

    async fn look_for_gpus(&self) {
        self.0.gpus.lock().unwrap().failure = None;
        self.note("look for gpus");
    }

    async fn gemma_adapters(&self) -> Vec<gemma::Adapter> {
        let mut open = self.0.adapters_open.subscribe();
        let _ = open.wait_for(|open| *open).await;
        Vec::new()
    }

    async fn prepare_gemma(&self, download: bool) -> Result<Arc<gemma::Status>, Failure> {
        self.note(format!("prepare gemma {download}"));
        let mut open = self.0.model_open.subscribe();
        let _ = open.wait_for(|open| *open).await;
        match self.0.model_failure.lock().unwrap().take() {
            Some(failure) => Err(failure),
            None => Ok(Arc::default()),
        }
    }

    async fn cancel_gemma(&self) -> bool {
        false
    }

    async fn show_captions(&self, on: bool) -> captions::Status {
        self.note(format!("captions {on}"));
        let mut open = self.0.captions_open.subscribe();
        let _ = open.wait_for(|open| *open).await;
        self.captions(on)
    }

    async fn lock_captions(&self, _: bool) -> Result<captions::Status, captions::Unavailable> {
        Err(captions::Unavailable)
    }

    async fn recentre_captions(&self) {
        self.note("recentre");
    }

    async fn calibrate(
        &self,
        edit: captions::CalibrationEdit,
    ) -> Result<captions::Status, captions::Unavailable> {
        self.note(format!("calibrate {edit:?}"));
        let ends = matches!(
            edit,
            captions::CalibrationEdit::Apply | captions::CalibrationEdit::Cancel
        );
        let draft = captions::Calibration {
            anchor: "spatial_locked".to_owned(),
            offset_x: 0.5,
            offset_y: 0.25,
            distance: 2.0,
            text_scale: 1.5,
            background_alpha: 0.4,
        };
        Ok(captions::Status {
            draft: (!ends).then_some(draft),
            ..self.captions(true)
        })
    }

    fn annotate(&self, _: &Arc<str>, _: &str, _: &[LanguageRun]) -> readings::Answer {
        readings::Answer::Unreadable
    }

    async fn rediscover(&self) -> vrchat::Rediscovery {
        vrchat::Rediscovery {
            outcome: vrchat::RediscoveryOutcome::Applied,
            reason: None,
            started: true,
            failure: None,
            status: vrchat::Status::default(),
        }
    }

    fn show_avatar(&self, state: vrchat::AvatarState) {
        self.0.avatar.lock().unwrap().push(Avatar::Shows(state));
    }

    fn avatar_decided(&self, ticket: vrchat::Ticket, applied: bool) {
        let decided = Avatar::Decided(ticket.0, applied);
        self.0.avatar.lock().unwrap().push(decided);
    }

    async fn dictionary(&self, action: DictionaryAction) -> Result<(), Failure> {
        self.note(format!("dictionary {action:?}"));
        let mut open = self.0.dictionary_open.subscribe();
        let _ = open.wait_for(|open| *open).await;
        Ok(())
    }

    fn cancel_dictionary(&self) -> bool {
        false
    }

    fn check_dictionary(&self) {}

    fn open_page(&self, url: &str) -> bool {
        self.note(format!("open {url}"));
        true
    }

    async fn sign_in_managed(&self, request: accounts::SignIn) -> Result<(), Refusal> {
        self.note("sign in");
        if !self.authorized().await {
            return Err(refusal(Refused::Cancelled, "cancelled"));
        }
        if let Some(refusal) = self.0.not_prepared.lock().unwrap().clone() {
            return Err(refusal);
        }
        let name = match request {
            accounts::SignIn::Discord { .. } => "openrouter_managed_api_key",
            accounts::SignIn::Qq { .. } => return Err(refusal(Refused::Rejected, "refused")),
        };
        self.store(name, Some("sk-or-managed")).await;
        Ok(())
    }

    fn cancel_managed_sign_in(&self) -> bool {
        self.0.sign_in_cancelled.send_replace(true);
        true
    }

    async fn sign_out_managed(&self, source: Source) -> Result<(), Refusal> {
        self.note("sign out");
        if let Some(refusal) = self.0.not_signed_out.lock().unwrap().take() {
            return Err(refusal);
        }
        let name = match source {
            Source::Discord => "openrouter_managed_api_key",
            Source::Qq => "openrouter_managed_qq_api_key",
        };
        self.store(name, None).await;
        Ok(())
    }

    async fn prepare_managed(&self) -> Result<(), Refusal> {
        self.note("prepare");
        self.0
            .not_prepared
            .lock()
            .unwrap()
            .clone()
            .map_or(Ok(()), Err)
    }

    async fn refresh_managed(&self) -> (accounts::Status, Result<(), Refusal>) {
        self.note("refresh");
        (managed(Some(62)), Ok(()))
    }

    async fn sign_in_openrouter(&self, show: Show) -> Result<Secret, Failure> {
        assert!(show(PAGE));
        self.authorized().await;
        if let Some(reason) = self.0.chatgpt_failure.lock().unwrap().as_deref() {
            return Err(translation::openrouter_auth::failed(
                "callback_wait",
                reason,
            ));
        }
        Ok(Secret::from(OTHER_KEY.to_owned()))
    }

    fn chatgpt(&self) -> chatgpt::Status {
        self.0.chatgpt.lock().unwrap().clone()
    }

    async fn look_at_chatgpt(&self) {
        if let Some(stored) = self.0.chatgpt_stored.lock().unwrap().take() {
            *self.0.chatgpt.lock().unwrap() = stored;
        }
    }

    async fn sign_in_chatgpt(
        &self,
        show: Show,
        may_store: MayStore,
    ) -> Result<chatgpt::SignedIn, chatgpt::SignInFailed> {
        assert!(show(PAGE) && show(NEXT_PAGE));
        self.authorized().await;
        if let Some(code) = self.0.chatgpt_failure.lock().unwrap().clone() {
            let failure = failure(&code);
            return Err(chatgpt::SignInFailed { code, failure });
        }
        if !may_store() {
            let failure = failure("cancelled");
            let code = failure.code.clone();
            return Err(chatgpt::SignInFailed { code, failure });
        }
        self.note("store the sign-in");
        let mut open = self.0.stores_open.subscribe();
        let _ = open.wait_for(|open| *open).await;
        self.store(chatgpt::REFRESH_TOKEN, Some("refresh")).await;
        *self.0.chatgpt.lock().unwrap() = chatgpt::Status {
            signed_in: Some(true),
            email: Some("someone@example.test".to_owned()),
        };
        Ok(chatgpt::SignedIn { first: true })
    }

    async fn sign_out_chatgpt(&self) -> chatgpt::SignedOut {
        self.store(chatgpt::REFRESH_TOKEN, None).await;
        *self.0.chatgpt.lock().unwrap() = chatgpt::Status {
            signed_in: Some(false),
            email: None,
        };
        self.note("sign out of chatgpt");
        let _ = self.0.revoking.subscribe().wait_for(|busy| !busy).await;
        chatgpt::SignedOut {
            remote_revoked: false,
            local_credentials_removed: true,
            failure: None,
        }
    }

    fn key_changed(&self) {}

    fn photo(&self) -> PhotoStatus {
        let coordinates = self.0.coordinates.lock().unwrap();
        PhotoStatus {
            route: coordinates.map(|_| "custom"),
            coordinates: *coordinates,
            ..PhotoStatus::default()
        }
    }

    async fn photo_status(&self, refresh: bool) -> PhotoStatus {
        self.note(format!("photo {refresh}"));
        self.photo()
    }

    async fn test_photo(&self) -> Result<&'static str, Calibration> {
        let coordinates = *self.0.coordinates.lock().unwrap();
        coordinates.ok_or(Calibration::Unavailable)
    }

    fn scene(&self) -> Option<scene::Status> {
        Some(scene::Status {
            processes_seen: Some(true),
            vrchat_present: Some(false),
            ..scene::Status::default()
        })
    }

    fn chat(&self) -> Option<Puri> {
        self.0.puri.get().cloned()
    }

    fn voice_status(&self) -> voice::Status {
        voice::machine::Machine::new(uuid::Uuid::nil()).status()
    }

    async fn apply_voice_input(&self) -> voice::Status {
        self.voice_status()
    }

    async fn interpret(&self, _: String) -> voice::Decision {
        voice::Decision {
            verdict: voice::Verdict::Unavailable("not_ready".into()),
            route: None,
        }
    }

    fn carried_out(&self, turn: voice::Turn, receipt: voice::Receipt) {
        self.note(format!("carried out {}", turn.number));
        self.0.receipts.lock().unwrap().push((turn, receipt));
    }

    fn reserve_microphone(&self, reserved: bool) -> impl Future<Output = ()> + Send {
        let mut known = self.0.microphone.lock().unwrap();
        if known.last() != Some(&reserved) {
            known.push(reserved);
            self.note(format!("microphone reserved {reserved}"));
        }
        drop(known);
        async move { self.note(format!("microphone given {reserved}")) }
    }

    fn link_status(&self) -> puripuly_link::Status {
        self.0.link.lock().unwrap().clone()
    }

    async fn direct_link(&self, order: LinkOrder) -> Result<LinkAnswer, puripuly_link::Stopped> {
        let (name, answer) = match order {
            LinkOrder::Start => ("start", LinkAnswer::Done),
            LinkOrder::Stop => ("stop", LinkAnswer::Done),
            LinkOrder::Invite => ("invite", LinkAnswer::Invitation("PURI-one".to_owned())),
            LinkOrder::Join(given) => ("join", LinkAnswer::Joined(given == "PURI-one")),
        };
        self.0.link_orders.lock().unwrap().push(name.to_owned());
        let mut open = self.0.link_open.subscribe();
        let _ = open.wait_for(|open| *open).await;
        self.0.link.lock().unwrap().active = name != "stop";
        Ok(answer)
    }

    async fn close(&self, part: Part) {
        self.note(format!("close {}", part.as_str()));
    }
}

struct Core {
    control: Control<Runner>,
    runner: Runner,
    host: Host,
    folder: tempfile::TempDir,
    pipe: String,
    settings: watch::Receiver<Arc<Settings>>,
}

struct Window {
    pipe: BufReader<NamedPipeClient>,
    sections: Map<String, Value>,
    operations: Map<String, Value>,
    conversation: Map<String, Value>,
    messages: Vec<Value>,
}

fn secrets(folder: &Path) -> SecretStore {
    SecretStore::with_backend(Backend::EncryptedFile {
        path: folder.join("secrets.json"),
        passphrase: Secret::from("trial".to_owned()),
    })
}

fn openrouter() -> Settings {
    let mut settings = Settings::default();
    let translation = &mut settings.intent.translation;
    translation.model = puripuly_settings::TranslationModel::Gemma4;
    translation.connection = puripuly_settings::Connection::Openrouter;
    settings.intent.stt.provider = puripuly_settings::SttProvider::Deepgram;
    settings.intent.peer_stt.provider = puripuly_settings::SttProvider::Deepgram;
    settings.materialize_translation();
    settings
}

async fn claim(folder: &Path) -> Claim {
    let config = HostConfig {
        settings: Some(folder.join("settings.json")),
        ..HostConfig::default()
    };
    match Host::claim(config).await.unwrap() {
        Launch::Owner(claim) => claim,
        Launch::Relay(_) | Launch::Refused(_) => panic!("someone owns a fresh folder"),
    }
}

impl Core {
    async fn start(settings: Settings, key: Option<&str>) -> Self {
        LazyLock::force(&SANDBOX);
        let folder = tempfile::tempdir_in(SANDBOX.path()).unwrap();
        puripuly_settings::save(&folder.path().join("settings.json"), &settings).unwrap();
        let store = secrets(folder.path());
        if let Some(key) = key {
            store
                .set("openrouter_api_key", Secret::from(key.to_owned()))
                .await
                .unwrap();
            store
                .set("deepgram_api_key", Secret::from("trial".to_owned()))
                .await
                .unwrap();
        }
        let runner = Runner::new();
        *runner.0.secrets.lock().unwrap() = Some(store.clone());
        let claim = claim(folder.path()).await;
        let extensions = folder.path().join("extensions");
        let (saved, settings) = watch::channel(Arc::new(settings));
        let opening = Opening::of(&claim, saved, false, store, extensions);
        let control = Control::start(opening, runner.clone()).await;
        let host = claim.serve(Arc::new(control.clone())).await.unwrap();
        let found = puripuly_host::discover(&folder.path().join("settings.json"))
            .await
            .unwrap();
        runner.calls();
        Self {
            control,
            runner,
            host,
            folder,
            pipe: found.unwrap().pipe,
            settings,
        }
    }

    fn gpus_move(&self, status: local::Status) {
        *self.runner.0.gpus.lock().unwrap() = status.clone();
        self.control.notice(Notice::Gpu(status));
    }

    fn chat(&self, relay: Option<Relay>) -> Puri {
        let (puri, _) = puri::start(puri::Setup {
            app: Arc::new(self.control.clone()),
            relay,
            clock: puripuly_base::Clock::default(),
        });
        let _ = self.runner.0.puri.set(puri.clone());
        let (mut changes, control) = (puri.watch(), self.control.clone());
        control.notice(Notice::ChatMoved);
        tokio::spawn(async move {
            while changes.changed().await.is_ok() {
                changes.mark_unchanged();
                control.notice(Notice::ChatMoved);
            }
        });
        puri
    }

    async fn hears_a_test(&self) {
        self.runner.until_called("measure Own true").await;
        self.runner.until_called("measure Peer true").await;
        for notice in [
            Notice::Loopback(loopback::Captured::Output {
                name: "Speakers".to_owned(),
                fallback: true,
            }),
            Notice::Level(Channel::Peer, heard(0.5)),
            Notice::Level(Channel::Own, heard(0.25)),
        ] {
            self.control.notice(notice);
        }
    }

    fn settings_file(&self) -> std::path::PathBuf {
        self.folder.path().join("settings.json")
    }

    async fn until_settings(&self, hold: impl Fn(&Settings) -> bool) {
        let keeper = self.keeper();
        for _ in 0..400 {
            if hold(&keeper.keep(|_| {}).await.unwrap()) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("the settings never came to it");
    }

    async fn until_recognized_by(&self, provider: &str) {
        self.until_settings(|settings| settings.intent.stt.provider.as_str() == provider)
            .await;
    }

    fn saved(&self) -> Value {
        serde_json::from_slice(&std::fs::read(self.settings_file()).unwrap()).unwrap()
    }

    fn refuse_saving(&self, refuse: bool) {
        let path = self.settings_file();
        let mut permissions = std::fs::metadata(&path).unwrap().permissions();
        permissions.set_readonly(refuse);
        std::fs::set_permissions(path, permissions).unwrap();
    }

    async fn stored_key(&self) -> Option<String> {
        let key = secrets(self.folder.path())
            .get("openrouter_api_key")
            .await
            .unwrap();
        key.map(|key| key.expose().to_owned())
    }

    async fn window(&self) -> Window {
        self.window_that(false).await
    }

    async fn window_that(&self, attends: bool) -> Window {
        let mut window = Window {
            pipe: BufReader::new(connect(&self.pipe).await),
            sections: Map::new(),
            operations: Map::new(),
            conversation: Map::new(),
            messages: Vec::new(),
        };
        window
            .say(json!({
                "type": "hello", "protocol": 2, "attend": attends,
                "client": { "name": "trial", "version": "1" },
            }))
            .await;
        while !window.sections.contains_key("settings") {
            window.read().await;
        }
        window
    }

    async fn ask(&self, method: &str, arguments: Value) -> Value {
        let mut pipe = BufReader::new(connect(&self.pipe).await);
        let request =
            json!({ "protocol": 1, "request_id": "r", "method": method, "arguments": arguments });
        pipe.get_mut()
            .write_all(format!("{request}\n").as_bytes())
            .await
            .unwrap();
        let mut line = String::new();
        tokio::time::timeout(Duration::from_secs(20), pipe.read_line(&mut line))
            .await
            .unwrap_or_else(|_| panic!("no answer to {method}"))
            .unwrap();
        serde_json::from_str(&line).unwrap()
    }

    async fn submit(&self, name: &str, arguments: Value, id: &str) -> Value {
        let asked = json!({ "name": name, "values": arguments, "request_id": id });
        let accepted = self.ask("submit", asked).await;
        let Some(operation) = accepted["result"]["operation_id"].as_str() else {
            return accepted;
        };
        let wait = json!({ "operation_id": operation, "timeout": 15 });
        self.ask("wait", wait).await["result"].clone()
    }
}

async fn until(holds: impl Fn() -> bool) {
    for _ in 0..1_000 {
        if holds() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("it never came true");
}

async fn connect(pipe: &str) -> NamedPipeClient {
    for _ in 0..400 {
        if let Ok(pipe) = puripuly_host::open(pipe) {
            return pipe;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("no pipe");
}

impl Window {
    async fn say(&mut self, message: Value) {
        self.pipe
            .get_mut()
            .write_all(format!("{message}\n").as_bytes())
            .await
            .unwrap();
    }

    async fn read(&mut self) -> Value {
        let mut line = String::new();
        tokio::time::timeout(Duration::from_secs(20), self.pipe.read_line(&mut line))
            .await
            .expect("a message in time")
            .unwrap();
        let message: Value =
            serde_json::from_str(&line).unwrap_or_else(|_| panic!("not a message: {line:?}"));
        if message["type"] == "state" {
            let sections = message["sections"].as_object().unwrap().clone();
            self.sections
                .extend(sections.into_iter().filter(|(_, value)| !value.is_null()));
            let changed = message["collections"]["operations"]["put"].as_array();
            for operation in changed.into_iter().flatten() {
                let id = operation["id"].as_str().unwrap().to_owned();
                self.operations.insert(id, operation.clone());
            }
            let lines = &message["collections"]["conversation"];
            if lines["reset"] == true {
                self.conversation.clear();
            }
            for id in lines["drop"].as_array().into_iter().flatten() {
                self.conversation.remove(id.as_str().unwrap());
            }
            for line in lines["put"].as_array().into_iter().flatten() {
                let id = line["id"].as_str().unwrap().to_owned();
                self.conversation.insert(id, line.clone());
            }
        }
        self.messages.push(message.clone());
        message
    }

    async fn send(&mut self, name: &str, arguments: Value, revision: Option<i64>) -> String {
        static SENT: AtomicU32 = AtomicU32::new(0);
        let id = format!("trial-command-{:08}", SENT.fetch_add(1, Ordering::Relaxed));
        self.send_as(&id, name, arguments, revision).await;
        id
    }

    async fn send_as(&mut self, id: &str, name: &str, arguments: Value, revision: Option<i64>) {
        let mut command =
            json!({ "type": "command", "id": id, "name": name, "arguments": arguments });
        if let Some(revision) = revision {
            command["revision"] = revision.into();
        }
        self.say(command).await;
    }

    async fn until(&mut self, kind: &str, id: &str) -> Value {
        loop {
            let message = self.read().await;
            if message["id"] == id && message["type"] == kind {
                return message;
            }
            assert!(
                message["id"] != id || message["type"] != "refused" || kind == "refused",
                "refused: {message}"
            );
        }
    }

    async fn run(&mut self, name: &str, arguments: Value) -> Value {
        let revision = self.revision();
        let id = self.send(name, arguments, Some(revision)).await;
        let finished = self.until("finished", &id).await;
        assert_eq!(
            self.operations[&id], finished["operation"],
            "shown before its answer"
        );
        finished
    }

    fn revision(&self) -> i64 {
        self.sections["settings"]["revision"].as_i64().unwrap()
    }
}

fn changes(name: &str, value: impl Into<Value>) -> Value {
    json!({ "changes": { name: value.into() } })
}

#[tokio::test(flavor = "multi_thread")]
async fn a_saved_choice_is_on_screen_and_on_disk_before_its_answer() {
    let core = Core::start(Settings::default(), None).await;
    let mut window = core.window().await;
    let done = window
        .run(
            "settings.apply",
            changes("overlay.translation.enabled", false),
        )
        .await;
    assert_eq!(done["operation"]["status"], "applied");
    assert_eq!(
        window.sections["settings"]["values"]["overlay.translation.enabled"],
        false
    );
    assert_eq!(core.saved()["intent"]["overlay"]["show_translation"], false);
    assert_eq!(core.runner.calls(), ["configure translating=false"]);

    let again = window
        .run(
            "settings.apply",
            changes("overlay.translation.enabled", false),
        )
        .await;
    assert_eq!(again["operation"]["status"], "noop");
    assert_eq!(core.runner.calls(), Vec::<String>::new());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_preset_edit_reports_a_failed_activation_after_saving() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    *core.runner.0.failing.lock().unwrap() = true;
    let rename = json!({ "slot": 2, "alias": "Game" });
    let outcome = core.submit("presets.rename", rename, "rename").await;
    assert_eq!(outcome["status"], "degraded", "{outcome}");
    assert_eq!(outcome["saved"], true);
    assert_eq!(outcome["slot"], 2);
    assert!(
        outcome["transaction"]["diagnostics"]["diagnostic_id"].is_string(),
        "{outcome}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_choice_that_cannot_start_is_kept_and_one_that_cannot_be_saved_is_not() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let mut window = core.window().await;
    let recognizer = json!({ "credential": "deepgram_api_key", "value": "dg-key" });
    window.run("credentials.set", recognizer).await;
    let preset = |window: &Window| window.sections["presets"]["slots"][0]["state"].clone();
    assert_eq!(preset(&window), "running");
    *core.runner.0.failing.lock().unwrap() = true;
    let kept = window
        .run(
            "settings.apply",
            changes("overlay.translation.enabled", false),
        )
        .await;
    assert_eq!(kept["operation"]["status"], "degraded");
    assert!(kept["operation"]["diagnostic_id"].is_string());
    assert_eq!(preset(&window), "not_running");
    assert_eq!(core.saved()["intent"]["overlay"]["show_translation"], false);

    *core.runner.0.failing.lock().unwrap() = false;
    core.refuse_saving(true);
    let lost = window
        .run(
            "settings.apply",
            changes("overlay.translation.enabled", true),
        )
        .await;
    core.refuse_saving(false);
    assert_eq!(lost["operation"]["status"], "persistence_failed");
    assert_eq!(lost["operation"]["message"]["id"], "operation.save_failed");
    assert_eq!(
        window.sections["settings"]["values"]["overlay.translation.enabled"],
        false
    );
    assert_eq!(core.saved()["intent"]["overlay"]["show_translation"], false);
}

#[tokio::test(flavor = "multi_thread")]
async fn only_another_windows_edit_is_a_conflict() {
    let core = Core::start(Settings::default(), None).await;
    let (mut one, mut two) = (core.window().await, core.window().await);
    let seen = one.revision();
    let first = one.send(
        "settings.apply",
        changes("overlay.translation.enabled", false),
        Some(seen),
    );
    let first = first.await;
    let second = one
        .send(
            "settings.apply",
            changes("overlay.peer_original.enabled", false),
            Some(seen),
        )
        .await;
    assert_eq!(
        one.until("finished", &first).await["operation"]["status"],
        "applied"
    );
    assert_eq!(
        one.until("finished", &second).await["operation"]["status"],
        "applied"
    );

    let late = two
        .send(
            "settings.apply",
            changes("overlay.translation.enabled", true),
            Some(seen),
        )
        .await;
    let refused = two.until("finished", &late).await;
    assert_eq!(refused["operation"]["status"], "rejected");
    assert_eq!(refused["operation"]["code"], "revision_conflict");
    assert_eq!(
        refused["operation"]["message"]["id"],
        "operation.changed_elsewhere"
    );
    assert_eq!(core.saved()["intent"]["overlay"]["show_translation"], false);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_key_and_its_check_change_together() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let mut window = core.window().await;
    let verify = json!({ "credential": "openrouter_api_key" });
    let proven = window.run("credentials.verify", verify).await;
    assert_eq!(proven["operation"]["status"], "applied");
    let set = json!({ "credential": "openrouter_api_key", "value": OTHER_KEY });
    core.refuse_saving(true);
    let lost = window.run("credentials.set", set.clone()).await;
    core.refuse_saving(false);
    assert_eq!(lost["operation"]["status"], "persistence_failed");
    assert_eq!(core.stored_key().await.as_deref(), Some(KEY));

    let kept = window.run("credentials.set", set.clone()).await;
    assert_eq!(kept["operation"]["status"], "applied");
    assert_eq!(core.stored_key().await.as_deref(), Some(OTHER_KEY));
    let proof = &core.saved()["state"]["provider_verification"]["openrouter"];
    assert_eq!(proof["secret_key"], "openrouter_api_key");
    assert_eq!(
        proof["verifier_evidence"],
        json!({ "source": "provider_verifier" })
    );

    *core.runner.0.key_works.lock().unwrap() = false;
    let unproven = window.run(
        "credentials.verify",
        json!({ "credential": "openrouter_api_key" }),
    );
    let unproven = unproven.await;
    assert_eq!(unproven["operation"]["status"], "degraded");
    assert_eq!(unproven["operation"]["code"], "verification_failed");
    assert_eq!(
        unproven["operation"]["message"]["id"],
        "error.api_key_invalid"
    );

    let shown = window
        .run(
            "credentials.reveal",
            json!({ "credential": "openrouter_api_key" }),
        )
        .await;
    assert_eq!(shown["result"], json!({ "value": OTHER_KEY }));
    let told: Vec<String> = window
        .messages
        .iter()
        .filter(|message| message["result"].is_null())
        .map(Value::to_string)
        .collect();
    assert!(
        told.iter()
            .all(|message| !message.contains(KEY) && !message.contains(OTHER_KEY))
    );
    let log = std::fs::read_to_string(
        SANDBOX
            .path()
            .join("puripuly-heart")
            .join("puripuly_heart.log"),
    );
    assert!(!log.unwrap_or_default().contains(OTHER_KEY));
}

#[tokio::test(flavor = "multi_thread")]
async fn turning_translation_off_overtakes_turning_it_on() {
    let core = Core::start(openrouter(), None).await;
    let mut window = core.window().await;
    secrets(core.folder.path())
        .set("openrouter_api_key", Secret::from(KEY.to_owned()))
        .await
        .unwrap();
    core.runner.0.service_open.send_replace(false);
    let on = window
        .send("translation.set", json!({ "enabled": true }), None)
        .await;
    core.runner.until_called("service").await;
    let off = window
        .send("translation.set", json!({ "enabled": false }), None)
        .await;
    let mut ended = BTreeMap::new();
    while ended.len() < 2 {
        let message = window.read().await;
        if message["type"] == "finished" {
            let id = message["id"].as_str().unwrap().to_owned();
            ended.insert(id, message["operation"]["status"].clone());
        }
    }
    assert_eq!(ended[&on], "cancelled");
    assert_eq!(ended[&off], "applied");
    assert_eq!(window.sections["dashboard"]["translation"]["on"], false);
    assert_eq!(
        core.runner.calls().last().unwrap(),
        "configure translating=false"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_typed_line_holds_later_changes_but_not_the_language_of_the_app() {
    let core = Core::start(Settings::default(), None).await;
    let mut window = core.window().await;
    let revision = Some(window.revision());
    let line = window
        .send("text.submit", json!({ "text": "hello" }), None)
        .await;
    core.runner.until_called("line").await;
    let held = window.send(
        "settings.apply",
        changes("overlay.translation.enabled", false),
        revision,
    );
    let held = held.await;
    let locale = window
        .send("settings.apply", changes("locale", "ko"), revision)
        .await;
    let talk = json!({ "channel": "self", "enabled": false });
    let quiet = window.send("capture.set", talk, None).await;
    let mut order = Vec::new();
    while order.len() < 4 {
        let message = window.read().await;
        if message["type"] == "finished" {
            assert_eq!(message["operation"]["status"], "applied", "{message}");
            order.push(message["id"].as_str().unwrap().to_owned());
            if order.len() == 2 {
                core.runner
                    .0
                    .lines
                    .lock()
                    .unwrap()
                    .pop()
                    .unwrap()
                    .send(())
                    .unwrap();
            }
        }
    }
    order[..2].sort();
    let mut passing = [locale, quiet];
    passing.sort();
    assert_eq!(order[..2], passing);
    assert_eq!(order[2..], [line, held]);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_same_id_runs_once_and_answers_twice() {
    let core = Core::start(Settings::default(), None).await;
    let mut window = core.window().await;
    let id = "one-command-sent-twice";
    let given = json!({ "active": true });
    window.send_as(id, "typing.set", given.clone(), None).await;
    let first = window.until("finished", id).await;
    window.send_as(id, "typing.set", given, None).await;
    assert_eq!(window.until("finished", id).await, first);
    window
        .send_as(id, "typing.set", json!({ "active": false }), None)
        .await;
    let refused = window.until("refused", id).await;
    assert_eq!(refused["error"]["code"], "id_reused");
    assert_eq!(core.runner.calls(), ["composing true"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn leaving_while_placing_captions_puts_them_back() {
    let core = Core::start(Settings::default(), None).await;
    let mut window = core.window().await;
    let begin = window
        .run("overlay.calibrate", json!({ "action": "begin" }))
        .await;
    assert_eq!(begin["operation"]["status"], "applied");
    let apply = window
        .run("overlay.calibrate", json!({ "action": "apply" }))
        .await;
    assert_eq!(apply["operation"]["status"], "applied");
    let saved = core.saved()["intent"]["overlay"]["calibration"].clone();
    assert_eq!(
        (&saved["anchor"], &saved["distance"]),
        (&json!("spatial_locked"), &json!(2.0))
    );
    window
        .run("overlay.calibrate", json!({ "action": "begin" }))
        .await;
    drop(window);
    core.runner.until_called("calibrate Cancel").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn presets_are_saved_applied_and_refused_by_slot_revision() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let slots = core
        .ask("query", json!({ "name": "presets.inspect", "values": {} }))
        .await["result"]
        .clone();
    assert_eq!(slots["active_slot"], 1);
    assert_eq!(slots["slots"][0]["state"], "matching");
    let first = slots["slots"][0]["slot_revision"].clone();

    let stale = core.submit(
        "presets.apply",
        json!({ "selector": 1, "slot_revision": 99 }),
        "a",
    );
    let stale = stale.await;
    assert_eq!(stale["error"]["code"], "slot_revision_conflict");
    assert_eq!(
        (&stale["slot"], &stale["slot_revision"]),
        (&json!(1), &first)
    );

    let empty = core
        .submit("presets.apply", json!({ "selector": 2 }), "b")
        .await;
    assert_eq!(empty["error"]["code"], "empty_preset");
    let saved = core.submit("presets.save", json!({ "slot": 2 }), "c").await;
    assert_eq!(
        (&saved["status"], &saved["saved"]),
        (&json!("applied"), &json!(true))
    );
    assert_eq!(saved["slot_revision"], first.as_u64().unwrap() + 1);
    let kept = core.submit("presets.save", json!({ "slot": 2 }), "d").await;
    assert_eq!(
        (&kept["status"], &kept["saved"]),
        (&json!("noop"), &json!(true))
    );
    let named = core
        .submit("presets.rename", json!({ "slot": 2, "alias": "Game" }), "e")
        .await;
    assert_eq!(named["status"], "applied");
    let twice = core
        .submit("presets.rename", json!({ "slot": 1, "alias": "game" }), "f")
        .await;
    assert_eq!(twice["error"]["code"], "duplicate_alias");
    core.refuse_saving(true);
    let lost = core
        .submit(
            "presets.rename",
            json!({ "slot": 2, "alias": "Other" }),
            "g",
        )
        .await;
    core.refuse_saving(false);
    assert_eq!(
        (&lost["status"], &lost["saved"]),
        (&json!("persistence_failed"), &json!(false))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_preset_is_bound_to_the_extension_installed_when_it_is_saved() {
    const EXAMPLE: &str =
        include_str!("../../../../../../docs/http-extensions/examples/mymemory.json");
    let mut settings = Settings::default();
    let translation = &mut settings.intent.translation;
    translation.model = puripuly_settings::TranslationModel::CustomHttp;
    translation.connection = puripuly_settings::Connection::CustomHttp;
    translation.http_extension_id = Some("mymemory".into());
    let core = Core::start(settings, None).await;
    let fingerprint = || {
        let saved = puripuly_settings::load(&core.settings_file()).unwrap();
        let [first, ..] = &saved.settings.intent.presets.slots;
        first.http_extension_fingerprint.clone()
    };
    let slot = json!({ "slot": 1 });
    let unbound = core.submit("presets.save", slot.clone(), "a").await;
    assert_eq!(unbound["saved"], true);
    assert_eq!(unbound["configuration_state"], "unavailable");
    assert_eq!(fingerprint(), None);

    let folder = core.folder.path().join("extensions");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("mymemory.json"), EXAMPLE).unwrap();
    let mut window = core.window().await;
    window.run("extensions.reload", json!({})).await;
    let applied = json!({ "selector": 1 });
    let refused = core.submit("presets.apply", applied.clone(), "c").await;
    assert_eq!(refused["status"], "rejected");
    let bound = core.submit("presets.save", slot, "d").await;
    assert_eq!(bound["status"], "applied");
    assert_eq!(
        fingerprint().as_deref(),
        Some("d6c203f00d9b7e20f39a7ad7cf0bfa480efbf58a7b886565392aafebe48f6255")
    );

    let changed = EXAMPLE.replace("translatedText", "other");
    std::fs::write(folder.join("mymemory.json"), changed).unwrap();
    window.run("extensions.reload", json!({})).await;
    let refused = core.submit("presets.apply", applied, "f").await;
    assert_eq!(refused["status"], "rejected");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_preset_never_holds_a_credential() {
    let mut settings = openrouter();
    let private = json!({ "subscription-key": "synthetic" });
    settings.intent.stt.custom.extra = private.as_object().unwrap().clone();
    let core = Core::start(settings, None).await;
    let before = std::fs::read(core.settings_file()).unwrap();
    let refused = core.submit("presets.save", json!({ "slot": 2 }), "a").await;
    assert_eq!(refused["error"]["code"], "inline_credentials");
    assert_eq!(std::fs::read(core.settings_file()).unwrap(), before);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_with_an_old_revision_changes_nothing() {
    let core = Core::start(Settings::default(), None).await;
    let apply = |id: &str, revision: Option<u64>, on: bool| {
        let mut asked = json!({
            "name": "settings.apply",
            "values": changes("overlay.translation.enabled", on),
            "request_id": id,
        });
        if let Some(revision) = revision {
            asked["expected_revision"] = revision.into();
        }
        asked
    };
    let done = core.ask("submit", apply("first", None, false)).await["result"].clone();
    let wait = json!({ "operation_id": done["operation_id"] });
    let done = core.ask("wait", wait).await["result"].clone();
    assert_eq!(
        (&done["status"], &done["revision"]),
        (&json!("applied"), &json!(2))
    );
    let late = core.ask("submit", apply("second", Some(1), true)).await["result"].clone();
    let wait = json!({ "operation_id": late["operation_id"] });
    let late = core.ask("wait", wait).await["result"].clone();
    assert_eq!(
        late["error"],
        json!({ "code": "revision_conflict", "current_revision": 2 })
    );
    let reused = core.ask("submit", apply("first", None, true)).await;
    assert_eq!(reused["error"]["code"], "invalid_arguments");
    let unknown = core
        .ask("operation", json!({ "operation_id": "nobody" }))
        .await;
    assert_eq!(unknown["error"]["code"], "unknown_or_expired_operation");
}

fn managed_openrouter() -> Settings {
    let mut settings = openrouter();
    settings.intent.translation.connection = puripuly_settings::Connection::Managed;
    settings.materialize_translation();
    settings
}

impl Window {
    async fn until_section(&mut self, name: &str, pointer: &str, value: Value) {
        while self.sections[name].pointer(pointer) != Some(&value) {
            self.read().await;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn signing_in_is_shown_until_it_ends_and_turns_translation_on() {
    let core = Core::start(managed_openrouter(), None).await;
    let mut window = core.window().await;
    let missing = window
        .run("translation.set", json!({ "enabled": true }))
        .await;
    assert_eq!(missing["operation"]["code"], "sign_in_required");
    assert_eq!(missing["operation"]["needs"]["id"], "discord");

    core.runner.0.sign_in_open.send_replace(false);
    core.runner.calls();
    let wanted = json!({ "provider": "discord", "enable_translation": true });
    let signing = window.send("accounts.sign_in", wanted.clone(), None).await;
    core.runner.until_called("sign in").await;
    window
        .until_section("accounts", "/sign_in/phase", json!("starting"))
        .await;
    assert_eq!(window.sections["accounts"]["managed"]["in_progress"], true);
    let refused = window
        .run("translation.set", json!({ "enabled": true }))
        .await;
    assert_eq!(refused["operation"]["code"], "sign_in_in_progress");

    let mut status = managed(None);
    status.sign_in = Some(accounts::SigningIn {
        source: Source::Discord,
        phase: accounts::Phase::AuthorizationRequired,
        authorization_url: Some(PAGE.to_owned()),
    });
    core.control.notice(Notice::Managed(status));
    window
        .until_section("accounts", "/sign_in/authorization_url", json!(PAGE))
        .await;
    let asked = json!({ "name": "auth.status", "values": {} });
    let answer = core.ask("query", asked).await["result"].clone();
    assert_eq!(answer["action"], "in_progress");
    assert_eq!(answer["challenge"]["authorization_url"], PAGE);

    let again = window.run("accounts.sign_in", wanted).await;
    assert_eq!(again["operation"]["status"], "noop");
    assert_eq!(again["operation"]["code"], "in_progress");
    core.runner.until_called(&format!("open {PAGE}")).await;
    let other = json!({ "provider": "chatgpt" });
    let other = window.run("accounts.sign_in", other).await;
    assert_eq!(other["operation"]["status"], "rejected");
    assert_eq!(
        other["operation"]["message"]["id"],
        "dashboard.managed_auth_pending"
    );

    core.runner.0.sign_in_open.send_replace(true);
    let done = window.until("finished", &signing).await;
    assert_eq!(done["operation"]["status"], "applied", "{done}");
    assert_eq!(done["operation"]["message"]["id"], "discord_auth.success");
    assert_eq!(window.sections["accounts"]["sign_in"], Value::Null);
    let account = &window.sections["accounts"]["managed"];
    assert_eq!(account["credential_present"], true);
    assert_eq!(
        window.sections["dashboard"]["translation"]["state"], "on",
        "{}",
        window.sections["dashboard"]["translation"]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_sign_in_is_cancelled_by_its_name_and_by_the_command() {
    let core = Core::start(managed_openrouter(), None).await;
    let mut window = core.window().await;
    core.runner.0.sign_in_open.send_replace(false);
    for provider in ["discord", "chatgpt", "openrouter"] {
        for by_name in [true, false] {
            core.runner.0.sign_in_cancelled.send_replace(false);
            let wanted = json!({ "provider": provider, "open_browser": false });
            let signing = window.send("accounts.sign_in", wanted, None).await;
            window
                .until_section("accounts", "/sign_in/provider", json!(provider))
                .await;
            if by_name {
                let cancel = json!({ "type": "cancel", "id": signing });
                window.say(cancel).await;
            } else {
                window
                    .send("accounts.cancel_sign_in", json!({}), None)
                    .await;
            }
            let done = window.until("finished", &signing).await;
            assert_eq!(done["operation"]["status"], "cancelled", "{provider}");
            assert_eq!(window.sections["accounts"]["sign_in"], Value::Null);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_sign_in_cancelled_while_it_is_stored_says_that_it_is_stored() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let mut window = core.window().await;
    let gates = [
        ("openrouter", "service", &core.runner.0.service_open),
        ("chatgpt", "store the sign-in", &core.runner.0.stores_open),
    ];
    for (provider, storing, gate) in gates {
        gate.send_replace(false);
        core.runner.calls();
        let wanted = json!({ "provider": provider });
        let signing = window.send("accounts.sign_in", wanted, None).await;
        core.runner.until_called(storing).await;
        window.run("accounts.cancel_sign_in", json!({})).await;
        gate.send_replace(true);
        let done = window.until("finished", &signing).await;
        assert_eq!(done["operation"]["status"], "applied", "{done}");
        assert_eq!(window.sections["accounts"]["sign_in"], Value::Null);
    }
    assert_eq!(core.stored_key().await.as_deref(), Some(OTHER_KEY));
    assert_eq!(
        window.sections["accounts"]["chatgpt"]["signed_in"],
        json!(true)
    );
}

fn alerts(window: &Window) -> Vec<&str> {
    let shown = window.sections["alerts"].as_array().unwrap();
    let message = |alert: &Value| {
        assert_eq!(alert["tone"], "error", "{alert}");
    };
    shown.iter().for_each(message);
    shown
        .iter()
        .map(|alert| alert["message"]["id"].as_str().unwrap())
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn whoever_asks_an_account_that_cannot_start_is_told_in_the_window() {
    let core = Core::start(managed_openrouter(), None).await;
    let mut window = core.window().await;
    let refuses = |id: &str| {
        let refusal = Refusal {
            message: Some(puripuly_messages::Message::new(id)),
            ..refusal(Refused::ActionRequired, "account_not_ready")
        };
        *core.runner.0.not_prepared.lock().unwrap() = Some(refusal);
    };
    refuses("discord_auth.error.action_required");
    let on = json!({ "enabled": true });
    let refused = window.run("translation.set", on.clone()).await;
    assert_eq!(refused["operation"]["code"], "sign_in_required");
    assert_eq!(alerts(&window), Vec::<&str>::new());

    core.submit("translation.set", on, "program").await;
    window
        .until_section(
            "alerts",
            "/0/message/id",
            json!("discord_auth.error.action_required"),
        )
        .await;
    refuses("discord_auth.error.retry");
    let (_, applied) = core.wish(1, vrchat::Wish::Translation(true)).await;
    assert!(!applied);
    let later = json!("discord_auth.error.retry");
    window
        .until_section("alerts", "/1/message/id", later.clone())
        .await;

    refuses("discord_auth.error.recovery_pending");
    let sign_in = json!({ "provider": "discord" });
    window.run("accounts.sign_in", sign_in).await;
    let last = json!("discord_auth.error.recovery_pending");
    window.until_section("alerts", "/2/message/id", last).await;
    *core.runner.0.chatgpt_failure.lock().unwrap() = Some("callback_timeout".to_owned());
    let sign_in = json!({ "provider": "openrouter" });
    window.run("accounts.sign_in", sign_in).await;
    assert_eq!(
        alerts(&window).last(),
        Some(&"error.openrouter_auth.callback_timeout")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_chosen_recognizer_that_cannot_run_is_degraded_and_an_account_is_not() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let choose = async |name: &str, value: &str, id: &str| {
        let told = core
            .submit("settings.apply", changes(name, value), id)
            .await;
        told["status"].as_str().unwrap().to_owned()
    };
    assert_eq!(
        choose("translation.connection", "managed", "1").await,
        "applied"
    );
    assert_eq!(choose("peer_stt.provider", "soniox", "2").await, "applied");
    assert_eq!(choose("stt.provider", "soniox", "3").await, "degraded");
    assert_eq!(core.saved()["intent"]["stt"]["provider"], "soniox");
    assert_eq!(choose("stt.provider", "deepgram", "4").await, "applied");
}

#[tokio::test(flavor = "multi_thread")]
async fn only_a_recognizer_that_was_tried_in_vain_degrades_later_changes() {
    let status = async |core: &Core, name: &str, value: Value, id: &str| {
        let changes = changes(name, value);
        let told = core.submit("settings.apply", changes, id).await;
        told["status"].as_str().unwrap().to_owned()
    };
    let mut settings = openrouter();
    settings.intent.stt.provider = puripuly_settings::SttProvider::LocalQwenGpu;
    let core = Core::start(settings, Some(KEY)).await;
    let gpu_models = [Package::QwenGpu, Package::CohereGpu];
    let mut models = models::Machine::new(gpu_models);
    for package in gpu_models {
        models.on_event(models::Event::Checked(package, models::Found::Missing));
    }
    let missing = Arc::new(models.snapshot());
    *core.runner.0.models.lock().unwrap() = missing;
    core.control.notice(Notice::Models);
    assert_eq!(status(&core, "locale", "ko".into(), "1").await, "applied");
    let other = "local_cohere_gpu".into();
    assert_eq!(status(&core, "stt.provider", other, "2").await, "degraded");
    assert_eq!(status(&core, "locale", "en".into(), "3").await, "degraded");

    let mut settings = openrouter();
    settings.intent.stt.provider = puripuly_settings::SttProvider::Deepgram;
    let core = Core::start(settings.clone(), Some(KEY)).await;
    let mut window = core.window().await;
    let key = json!({ "credential": "deepgram_api_key" });
    window.run("credentials.clear", key).await;
    assert_eq!(status(&core, "locale", "ko".into(), "4").await, "applied");
    let core = Core::start(settings, None).await;
    assert_eq!(status(&core, "locale", "ko".into(), "5").await, "degraded");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_command_that_names_nothing_known_is_refused_as_python_refuses_it() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let mut window = core.window().await;
    let unheard = changes("audio.loopback_target", "");
    let done = window.run("settings.apply", unheard).await;
    assert_eq!(done["operation"]["status"], "action_required", "{done}");
    assert_eq!(done["operation"]["code"], "capture_target_unavailable");
    let model = json!({ "model": "local_qwen_cpu", "source": "nowhere" });
    let done = window.run("models.download", model).await;
    assert_eq!(done["operation"]["status"], "rejected", "{done}");
    assert_eq!(done["operation"]["code"], "invalid_arguments");
    let done = window.run("direct_link.start", json!({})).await;
    assert_eq!(done["operation"]["code"], "consent_required", "{done}");
    assert_eq!(done["operation"]["message"], Value::Null);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_good_key_is_good_although_its_recognizer_does_not_start() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    core.chat(relay_that_offers_a_key_card().await);
    let mut window = core.window().await;
    let puri = core.runner.0.puri.get().cloned().unwrap();
    window.run("chat.send", json!({ "text": "hello" })).await;
    let id = match &puri.watch().borrow().state.cards[..] {
        [puripuly_messages::ChatCard::KeyEntry(card)] => card.id.clone(),
        cards => panic!("{cards:?}"),
    };
    *core.runner.0.plan_failure.lock().unwrap() = Some(failure("connect_failed"));
    let other = json!({ "credential": "deepgram_api_key", "value": "first-key" });
    let saved = window.run("credentials.set", other).await;
    assert_eq!(saved["operation"]["status"], "degraded", "{saved}");
    let entered = json!({ "card": id, "value": "a-key" });
    let told = window.run("chat.enter_key", entered).await;
    assert_eq!(told["operation"]["status"], "applied", "{told}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_chatgpt_plan_translates_after_its_sign_in_and_stops_before_its_sign_out() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let mut window = core.window().await;
    *core.runner.0.chatgpt_failure.lock().unwrap() = Some("plan_scope_missing".to_owned());
    let wanted = json!({
        "provider": "chatgpt", "select_translation": true, "enable_translation": true,
    });
    let refused = window.run("accounts.sign_in", wanted.clone()).await;
    assert_eq!(refused["operation"]["status"], "rejected");
    assert_eq!(refused["operation"]["code"], "plan_scope_missing");
    let message = &refused["operation"]["message"]["id"];
    assert_eq!(message, "chatgpt_auth.error.plan_not_enabled");
    assert!(refused["operation"]["diagnostic_id"].is_string());

    *core.runner.0.chatgpt_failure.lock().unwrap() = None;
    let done = window.run("accounts.sign_in", wanted).await;
    assert_eq!(done["operation"]["status"], "applied", "{done}");
    assert_eq!(done["operation"]["message"]["id"], "chatgpt_auth.success");
    assert_eq!(
        core.saved()["intent"]["translation"]["connection"],
        "chatgpt"
    );
    assert_eq!(
        *core.runner.0.service.lock().unwrap(),
        Some(translation::ServiceConfig::ChatGpt)
    );
    let account = &window.sections["accounts"]["chatgpt"];
    assert_eq!(account["email"], "someone@example.test");
    let asked = |window: &Window| {
        let dashboard = window.sections["dashboard"].to_string();
        dashboard.contains("availability.chatgpt_sign_in")
    };
    assert!(!asked(&window), "still asks for the sign-in");

    core.runner.calls();
    let left = json!({ "provider": "chatgpt" });
    let left = window.run("accounts.sign_out", left).await;
    assert_eq!(left["operation"]["status"], "degraded");
    let message = &left["operation"]["message"]["id"];
    assert_eq!(message, "chatgpt_auth.signed_out_local_only");
    assert_eq!(
        core.runner.calls(),
        [
            "configure translating=false",
            "sign out of chatgpt",
            "no service"
        ]
    );
    let missing = window
        .run("translation.set", json!({ "enabled": true }))
        .await;
    assert_eq!(missing["operation"]["code"], "sign_in_required");
    assert_eq!(missing["operation"]["needs"]["id"], "chatgpt");
    assert!(asked(&window));
}

#[tokio::test(flavor = "multi_thread")]
async fn accounts_are_read_again_when_they_matter() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let mut window = core.window().await;
    let stored = |signed_in| {
        *core.runner.0.chatgpt_stored.lock().unwrap() = Some(chatgpt::Status {
            signed_in: Some(signed_in),
            email: None,
        });
    };
    let sign_in = json!({ "provider": "chatgpt", "select_translation": true });
    window.run("accounts.sign_in", sign_in.clone()).await;

    stored(false);
    let asked = json!({ "name": "auth.status", "values": {} });
    let told = core.ask("query", asked).await["result"].clone();
    assert_eq!(told["chatgpt"]["signed_in"], false, "{told}");

    let on = json!({ "enabled": true });
    let refused = window.run("translation.set", on.clone()).await;
    assert_eq!(refused["operation"]["code"], "sign_in_required");
    stored(true);
    let started = window.run("translation.set", on).await;
    assert_eq!(started["operation"]["status"], "applied", "{started}");

    stored(false);
    core.runner.calls();
    let told = window.run("accounts.sign_in", sign_in).await;
    assert_eq!(told["operation"]["status"], "applied", "{told}");
    let calls = core.runner.calls();
    assert!(calls.iter().any(|call| call == "store the sign-in"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_second_page_of_a_sign_in_replaces_the_first() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let mut window = core.window().await;
    let mut pipe = BufReader::new(connect(&core.pipe).await);
    let follow = json!({
        "protocol": 1, "request_id": "f", "method": "subscribe",
        "arguments": { "topics": ["auth"] },
    });
    let follow = format!("{follow}\n");
    pipe.get_mut().write_all(follow.as_bytes()).await.unwrap();
    let mut lines = pipe.lines();
    let subscribed = lines.next_line().await.unwrap().unwrap();
    assert!(subscribed.contains("subscribed"), "{subscribed}");
    core.runner.0.sign_in_open.send_replace(false);
    let wanted = json!({ "provider": "chatgpt", "open_browser": false });
    let signing = window.send("accounts.sign_in", wanted, None).await;
    window
        .until_section("accounts", "/sign_in/authorization_url", json!(NEXT_PAGE))
        .await;
    for page in [PAGE, NEXT_PAGE] {
        let line = tokio::time::timeout(Duration::from_secs(5), lines.next_line()).await;
        let line = line.unwrap().unwrap().unwrap();
        assert!(line.contains(page), "{line}");
    }
    core.runner.0.sign_in_open.send_replace(true);
    window.until("finished", &signing).await;
}
#[tokio::test(flavor = "multi_thread")]
async fn a_slow_sign_out_does_not_undo_a_newer_sign_in() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let mut window = core.window().await;
    let chatgpt = json!({ "provider": "chatgpt" });
    window.run("accounts.sign_in", chatgpt.clone()).await;
    core.runner.0.revoking.send_replace(true);
    let leaving = window
        .send("accounts.sign_out", chatgpt.clone(), None)
        .await;
    core.runner.until_called("sign out of chatgpt").await;
    let done = window.run("accounts.sign_in", chatgpt).await;
    assert_eq!(done["operation"]["status"], "applied", "{done}");
    core.runner.0.revoking.send_replace(false);
    window.until("finished", &leaving).await;
    let account = &window.sections["accounts"]["chatgpt"];
    assert_eq!(account["signed_in"], true, "{account}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_key_from_openrouter_is_kept_with_its_proof_and_replaces_only_a_trial() {
    let core = Core::start(managed_openrouter(), None).await;
    let mut window = core.window().await;
    let wanted = json!({ "provider": "openrouter" });
    let done = window.run("accounts.sign_in", wanted).await;
    let message = &done["operation"]["message"]["id"];
    assert_eq!(message, "openrouter.pkce.connected");
    assert_eq!(core.stored_key().await.as_deref(), Some(OTHER_KEY));
    let connection = |core: &Core| core.saved()["intent"]["translation"]["connection"].clone();
    assert_eq!(connection(&core), "managed");
    assert!(core.saved().to_string().contains("openrouter_pkce"));

    let wanted = json!({ "provider": "openrouter" });
    let told = core.submit("auth.login", wanted, "cli").await;
    assert_eq!(told["status"], "applied", "{told}");
    assert_eq!(told["authorization"], "complete");
    assert_eq!(connection(&core), "openrouter");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_used_up_trial_turns_translation_off_and_shows_the_letter() {
    let core = Core::start(managed_openrouter(), None).await;
    let wanted = json!({ "provider": "discord" });
    core.submit("auth.login", wanted, "sign in").await;
    let mut window = core.window().await;
    let on = json!({ "enabled": true });
    let done = window.run("translation.set", on.clone()).await;
    assert_eq!(done["operation"]["status"], "applied", "{done}");
    core.control.notice(Notice::TrialUsedUp);
    window
        .until_section("launch", "/founder_letter", json!(true))
        .await;
    while window.sections["dashboard"]["translation"]["state"] == "on" {
        window.read().await;
    }
    let used_up = refusal(Refused::ActionRequired, "managed_trial_exhausted");
    *core.runner.0.not_prepared.lock().unwrap() = Some(used_up);
    let refused = window.run("translation.set", on).await;
    assert_eq!(refused["operation"]["status"], "degraded");
    assert_eq!(refused["operation"]["code"], "managed_trial_exhausted");

    let mut settings = managed_openrouter();
    settings.intent.translation.self_voice_route =
        puripuly_settings::VoiceRoute::GeminiLiveTranslate;
    let core = Core::start(settings, None).await;
    core.submit("auth.login", json!({ "provider": "discord" }), "sign in")
        .await;
    let mut window = core.window().await;
    let on = json!({ "enabled": true });
    let done = window.run("translation.set", on).await;
    assert_eq!(done["operation"]["status"], "applied", "{done}");
    core.control.notice(Notice::TrialUsedUp);
    window
        .run("settings.apply", changes("languages.target", "ja"))
        .await;
    assert_eq!(window.sections["launch"]["founder_letter"], false);
    assert_eq!(window.sections["dashboard"]["translation"]["on"], true);
}

#[tokio::test(flavor = "multi_thread")]
async fn signing_out_touches_translation_only_through_the_account_in_use() {
    let core = Core::start(managed_openrouter(), None).await;
    let discord = json!({ "provider": "discord" });
    core.submit("auth.login", discord.clone(), "sign in").await;
    core.submit("translation.set", json!({ "enabled": true }), "on")
        .await;
    let mut window = core.window().await;
    let translates = |window: &Window| window.sections["dashboard"]["translation"]["on"] == true;
    let switches = || {
        let mut calls = core.runner.calls();
        calls.retain(|call| call.starts_with("configure") || call == "sign out");
        calls
    };

    core.runner.calls();
    let left = json!({ "provider": "qq" });
    let left = window.run("accounts.sign_out", left).await;
    assert_eq!(left["operation"]["status"], "applied", "{left}");
    assert_eq!(switches(), ["sign out"]);
    assert!(translates(&window));

    let refused = refusal(Refused::Failed, "not_saved");
    *core.runner.0.not_signed_out.lock().unwrap() = Some(refused);
    let kept = core.submit("auth.logout", discord.clone(), "fails").await;
    assert_eq!(kept["status"], "persistence_failed", "{kept}");
    assert_eq!(
        switches(),
        [
            "configure translating=false",
            "sign out",
            "configure translating=true"
        ]
    );
    window.until_tile("translation", "on").await;

    let keeper = core.keeper();
    keeper
        .keep(|state| {
            let managed = &mut state.managed_connection;
            managed.pending_delivery_ack_source = Some("discord".into());
            managed.pending_delivery_ack_delivery_id = Some("delivery".into());
            managed.pending_delivery_ack_managed_credential_ref = Some("credential".into());
        })
        .await
        .unwrap();
    let waits = core.submit("auth.logout", discord, "waits").await;
    assert_eq!(waits["status"], "action_required", "{waits}");
    assert_eq!(waits["action"], "resolve_pending_managed_authorization");
    assert_eq!(switches(), Vec::<String>::new());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_followed_request_is_told_once() {
    let core = Core::start(Settings::default(), None).await;
    let mut pipe = BufReader::new(connect(&core.pipe).await);
    let follow = json!({
        "protocol": 1, "request_id": "f", "method": "subscribe",
        "arguments": { "topics": ["operation", "settings"] },
    });
    pipe.get_mut()
        .write_all(format!("{follow}\n").as_bytes())
        .await
        .unwrap();
    let mut lines = pipe.lines();
    assert!(
        lines
            .next_line()
            .await
            .unwrap()
            .unwrap()
            .contains("subscribed")
    );
    core.submit(
        "settings.apply",
        changes("overlay.translation.enabled", false),
        "x",
    )
    .await;
    let mut topics = Vec::new();
    for _ in 0..2 {
        let line = tokio::time::timeout(Duration::from_secs(5), lines.next_line())
            .await
            .unwrap();
        let line: Value = serde_json::from_str(&line.unwrap().unwrap()).unwrap();
        topics.push(line["event"]["topic"].as_str().unwrap().to_owned());
    }
    topics.sort();
    assert_eq!(topics, ["operation", "settings"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn every_client_command_ends() {
    let mut settings = openrouter();
    settings.intent.overlay.target = puripuly_settings::OverlayTarget::Desktop;
    let core = Core::start(settings, Some(KEY)).await;
    core.chat(None);
    let mut window = core.window().await;
    let line = core.runner.clone();
    tokio::spawn(async move {
        line.until_called("line").await;
        line.0.lines.lock().unwrap().clear();
    });
    let key = json!({ "credential": "openrouter_api_key" });
    let slot = json!({ "slot": 3, "slot_revision": 0 });
    let model = json!({ "model": puripuly_readings::DICTIONARY_ID });
    let given = |name: &str| match name {
        "capture.set" => json!({ "channel": "peer", "enabled": true }),
        "translation.set" | "overlay.set" => json!({ "enabled": true }),
        "overlay.lock" => json!({ "locked": true }),
        "overlay.calibrate" => json!({ "action": "change", "field": "distance", "value": 2 }),
        "text.submit" => json!({ "text": "hi" }),
        "typing.set" => json!({ "active": true }),
        "settings.apply" | "settings.preview" => changes("overlay.translation.enabled", false),
        "languages.swap" | "recognition.use_local" => json!({ "channel": "self" }),
        "presets.apply" | "presets.save" | "presets.clear" => slot.clone(),
        "presets.activate" => json!({ "slot": null }),
        "presets.rename" => json!({ "slot": 2, "slot_revision": 0, "alias": "Game" }),
        "models.download" | "models.delete" | "models.cancel" => model.clone(),
        "models.import" => json!({ "model": "unknown", "directory": "C:/nowhere" }),
        "gpu.act" => json!({ "action": "restart" }),
        "credentials.set" => json!({ "credential": "openrouter_api_key", "value": OTHER_KEY }),
        "credentials.verify" | "credentials.reveal" | "credentials.clear" => key.clone(),
        "accounts.sign_in" | "accounts.sign_out" => json!({ "provider": "discord" }),
        "direct_link.start" => json!({ "accept_notice": true }),
        "direct_link.join" => json!({ "invitation": "x" }),
        "chat.send" => json!({ "text": "hi" }),
        "chat.confirm" | "chat.dismiss" | "chat.send_report" => json!({ "card": "x" }),
        "chat.enter_key" => json!({ "card": "x", "value": "y" }),
        "chat.open_setup" => json!({ "action": "x" }),
        "launch.dismiss" => json!({ "item": "star_prompt", "opened": true }),
        "alerts.dismiss" => json!({ "alert": "1" }),
        _ => json!({}),
    };
    let mut found = Vec::new();
    for name in puripuly_messages::Command::NAMES {
        let done = window.run(name, given(name)).await;
        let operation = &done["operation"];
        assert_ne!(operation["code"], "internal_error", "{name}");
        found.push(format!(
            "{name} {} {}",
            operation["status"].as_str().unwrap(),
            operation["code"].as_str().unwrap_or("-")
        ));
    }
    assert_eq!(found, CLIENT_ANSWERS);
}

const CLIENT_ANSWERS: [&str; 59] = [
    "app.stop applied -",
    "capture.set action_required accept_peer_translation_terms",
    "translation.set applied -",
    "overlay.set applied -",
    "overlay.lock action_required desktop_overlay_unavailable",
    "overlay.position.reset applied -",
    "overlay.calibrate applied -",
    "text.submit applied -",
    "typing.set applied -",
    "settings.apply applied -",
    "settings.preview applied -",
    "languages.swap applied -",
    "prompt.reset noop -",
    "recognition.use_local applied -",
    "presets.apply rejected empty_preset",
    "presets.save applied -",
    "presets.activate applied -",
    "presets.clear rejected slot_revision_conflict",
    "presets.rename applied -",
    "models.download applied -",
    "models.import failed unknown_model",
    "models.delete applied -",
    "models.cancel rejected no_active_download",
    "models.refresh applied -",
    "gemma.cancel rejected no_active_preparation",
    "gpu.discover action_required -",
    "gpu.act applied -",
    "credentials.set applied -",
    "credentials.clear degraded -",
    "credentials.verify rejected credential_missing",
    "credentials.reveal rejected credential_missing",
    "accounts.sign_in applied -",
    "accounts.cancel_sign_in noop -",
    "accounts.sign_out applied -",
    "accounts.refresh applied -",
    "extensions.reload applied -",
    "photo.test_coordinates failed photo_calibration_failed",
    "photo.refresh applied -",
    "audio.retry rejected no_faulted_process_capture",
    "audio.refresh_devices applied -",
    "osc.retry applied -",
    "direct_link.start applied -",
    "direct_link.stop applied -",
    "direct_link.leave applied -",
    "direct_link.invite applied -",
    "direct_link.join rejected invalid_invitation",
    "chat.prepare applied -",
    "chat.send rejected unavailable",
    "chat.cancel applied -",
    "chat.reset applied -",
    "chat.confirm rejected -",
    "chat.dismiss rejected stale_card",
    "chat.enter_key rejected stale_request",
    "chat.send_report rejected unavailable",
    "chat.open_setup rejected stale_action",
    "chat.dictation.start rejected unavailable",
    "chat.dictation.stop noop -",
    "launch.dismiss applied -",
    "alerts.dismiss applied -",
];

#[tokio::test(flavor = "multi_thread")]
async fn every_request_command_and_query_ends() {
    let mut settings = openrouter();
    settings.intent.overlay.target = puripuly_settings::OverlayTarget::Desktop;
    let core = Core::start(settings, Some(KEY)).await;
    let line = core.runner.clone();
    tokio::spawn(async move {
        line.until_called("line").await;
        line.0.lines.lock().unwrap().clear();
    });
    let known = core.ask("capabilities", json!({})).await["result"].clone();
    let model = json!({ "model_id": puripuly_readings::DICTIONARY_ID });
    let given = |name: &str| match name {
        "capture.set" => json!({ "channel": "self", "enabled": true }),
        "voice_input.set" | "audio.test" => json!({ "enabled": false }),
        "translation.set" | "overlay.set" => json!({ "enabled": true }),
        "recognition.probe" => json!({ "channel": "self" }),
        "text.submit" => json!({ "text": "hi" }),
        "audio.target.set" => json!({ "value": "device:nothing" }),
        "settings.apply" => changes("overlay.translation.enabled", false),
        "presets.save" => json!({ "slot": 2 }),
        "presets.rename" => json!({ "slot": 2, "alias": "Game" }),
        "presets.apply" => json!({ "selector": "game" }),
        "provider.apply" => json!({ "channel": "both", "provider": "deepgram" }),
        "models.cancel" | "models.download" | "models.delete" => model.clone(),
        "models.import" => json!({ "model_id": "unknown", "directory": "C:/nowhere" }),
        "secrets.set" | "secrets.verify" => {
            json!({ "name": "openrouter_api_key", "value": OTHER_KEY })
        }
        "secrets.delete" => json!({ "name": "openrouter_api_key" }),
        "auth.login" => json!({ "provider": "discord" }),
        "auth.logout" => json!({ "provider": "discord" }),
        "overlay.lock" => json!({ "locked": true }),
        "overlay.size" => json!({ "preset": "large" }),
        "overlay.calibrate" => json!({ "action": "begin" }),
        _ => json!({}),
    };
    let mut found = Vec::new();
    for name in known["commands"].as_object().unwrap().keys() {
        let done = core.submit(name, given(name), name).await;
        assert_eq!(done["terminal"], true, "{name}: {done}");
        let code = [&done["error"]["code"], &done["reason"], &done["action"]]
            .into_iter()
            .find_map(Value::as_str)
            .unwrap_or("-");
        found.push(format!(
            "{name} {} {code}",
            done["status"].as_str().unwrap()
        ));
    }
    found.sort();
    assert_eq!(found, REQUEST_ANSWERS);

    let mut queries = 0;
    for name in known["queries"].as_array().unwrap() {
        let name = name.as_str().unwrap();
        let arguments = match name {
            "voice_input.interpret" => json!({ "transcript": "hello" }),
            _ => json!({}),
        };
        let answer = core
            .ask("query", json!({ "name": name, "values": arguments }))
            .await;
        assert!(answer["result"].is_object(), "{name}: {answer}");
        queries += 1;
    }
    assert_eq!(queries, 22);
}

const REQUEST_ANSWERS: [&str; 39] = [
    "accounts.managed.refresh applied -",
    "app.stop applied -",
    "audio.diagnose action_required -",
    "audio.retry rejected no_faulted_process_capture",
    "audio.target.set rejected invalid_arguments",
    "audio.test applied -",
    "auth.login applied -",
    "auth.logout applied -",
    "capture.set applied -",
    "gemma.cancel rejected no_active_preparation",
    "gemma.prepare applied -",
    "gpu.discover action_required -",
    "models.cancel rejected no_active_download",
    "models.delete applied -",
    "models.download applied -",
    "models.import failed unknown_model",
    "models.install applied -",
    "models.prepare applied -",
    "models.retry applied -",
    "osc.discovery.retry applied -",
    "overlay.calibrate applied -",
    "overlay.lock action_required desktop_overlay_unavailable",
    "overlay.position.reset applied -",
    "overlay.set applied -",
    "overlay.size applied -",
    "photo.test_coordinates failed photo_calibration_failed",
    "presets.apply noop -",
    "presets.rename applied -",
    "presets.save applied -",
    "provider.apply noop -",
    "recognition.probe applied -",
    "secrets.delete degraded -",
    "secrets.set applied -",
    "secrets.verify applied Verification successful",
    "settings.apply applied -",
    "text.submit applied -",
    "translation.probe applied -",
    "translation.set applied -",
    "voice_input.set applied -",
];

fn turn(id: u64, text: &str, state: TargetState, phase: TurnPhase) -> Notice {
    Notice::Turn(Arc::new(Turn {
        id: TurnId(id),
        place: TurnId(id),
        after: None,
        channel: Channel::Own,
        origin: Origin::Typed,
        heard: Default::default(),
        source: Text {
            text: text.into(),
            language: "ko".into(),
        },
        targets: vec![Target {
            language: "en".into(),
            state,
        }],
        phase,
        started: Time::ZERO,
    }))
}

#[tokio::test(flavor = "multi_thread")]
async fn a_photo_test_tells_its_coordinates_or_that_it_failed() {
    let core = Core::start(Settings::default(), None).await;
    let mut window = core.window().await;
    let failed = window.run("photo.test_coordinates", json!({})).await;
    assert_eq!(failed["operation"]["status"], "failed");
    assert_eq!(failed["operation"]["code"], "photo_calibration_failed");
    assert_eq!(
        failed["operation"]["message"]["id"],
        "settings.photo.test_failed"
    );
    core.runner.calls();
    *core.runner.0.coordinates.lock().unwrap() = Some("pixel");
    let done = window.run("photo.test_coordinates", json!({})).await;
    assert_eq!(done["operation"]["status"], "applied");
    assert_eq!(window.sections["photo"]["coordinates"], "pixel");
    assert_eq!(core.runner.calls(), ["photo true"]);

    let asked = core
        .submit("photo.test_coordinates", json!({}), "test")
        .await;
    assert_eq!(asked["coordinates"], "pixel", "{asked}");
    let query = |refresh| json!({ "name": "photo.status", "values": { "refresh": refresh } });
    core.ask("query", query(false)).await;
    core.ask("query", query(true)).await;
    assert_eq!(core.runner.calls(), ["photo false", "photo true"]);
    let status = core.ask("query", json!({ "name": "app.status" })).await;
    let scene = &status["result"]["scene_observation"];
    assert_eq!(scene["observation_succeeded"], true);
    assert_eq!(scene["process_present"], false);
}

#[tokio::test(flavor = "multi_thread")]
async fn dictation_ends_with_the_window_that_started_it() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let puri = core.chat(unreachable_relay());
    let mut window = core.window().await;
    let mut other = core.window().await;
    window
        .say(json!({ "type": "watch", "feeds": ["chat"] }))
        .await;
    core.runner.calls();
    let started = window
        .run("chat.dictation.start", json!({ "base": "hello" }))
        .await;
    assert_eq!(started["operation"]["status"], "applied", "{started}");
    assert_eq!(core.runner.calls().last().unwrap(), "capture Own true");
    while window.sections["chat"]["dictation"]["active"] != true {
        window.read().await;
    }
    drop(other);
    other = core.window().await;
    assert!(puri.watch().borrow().state.dictation.active);
    drop(window);
    core.runner.until_called("capture Own false").await;
    assert!(!puri.watch().borrow().state.dictation.active);

    let started = other
        .run("chat.dictation.start", json!({ "base": "bye" }))
        .await;
    assert_eq!(started["operation"]["status"], "applied", "{started}");
    let stopped = other.run("chat.dictation.stop", json!({})).await;
    assert_eq!(stopped["result"]["text"], "bye");
    let again = other.run("chat.dictation.stop", json!({})).await;
    assert_eq!(again["operation"]["status"], "noop");
}

#[tokio::test(flavor = "multi_thread")]
async fn chat_commands_reach_puri_in_the_order_they_were_given() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    core.chat(unreachable_relay());
    let mut window = core.window().await;
    for _ in 0..40 {
        let sent = window
            .send("chat.send", json!({ "text": "hello" }), None)
            .await;
        window.send("chat.cancel", json!({}), None).await;
        let done = window.until("finished", &sent).await;
        assert_eq!(done["operation"]["status"], "cancelled", "{done}");
        window.run("chat.reset", json!({})).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn puri_opens_settings_only_where_someone_sees_the_chat() {
    use puripuly_puri::App;
    let core = Core::start(Settings::default(), None).await;
    let mut window = core.window().await;
    let feeds = json!({ "type": "watch", "feeds": ["chat"] });
    window.say(feeds.clone()).await;
    window.run("typing.set", json!({ "active": false })).await;
    assert!(!core.control.open_settings("api", None), "it only looks on");
    let mut person = core.window_that(true).await;
    person.run("typing.set", json!({ "active": false })).await;
    assert!(!core.control.open_settings("api", None), "no chat is shown");
    person.say(feeds).await;
    person.run("typing.set", json!({ "active": false })).await;
    assert!(core.control.open_settings("api", Some("openrouter")));
    while person.sections["navigation"]["sequence"] != 1 {
        person.read().await;
    }
    assert_eq!(
        person.sections["navigation"],
        json!({ "sequence": 1, "section": "api", "provider": "openrouter" })
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn nothing_asks_for_a_star_while_something_else_is_shown() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let mut window = core.window().await;
    assert!(core.control.is_quiet());
    core.runner.0.sign_in_open.send_replace(false);
    let signing = window
        .send(
            "accounts.sign_in",
            json!({ "provider": "openrouter" }),
            None,
        )
        .await;
    until(|| !core.control.is_quiet()).await;
    core.runner.0.sign_in_open.send_replace(true);
    window.until("finished", &signing).await;
    assert!(core.control.is_quiet());

    core.control.offer_update(puripuly_messages::UpdateInfo {
        version: "9.0.0".to_owned(),
        url: PAGE.to_owned(),
        notes: "notes".to_owned(),
    });
    assert!(!core.control.is_quiet());
    while window.sections["launch"]["update"].is_null() {
        window.read().await;
    }
    window
        .run("launch.dismiss", json!({ "item": "update" }))
        .await;
    assert!(core.control.is_quiet());
    core.control.ask_for_star();
    while window.sections["launch"]["star_prompt"] != true {
        window.read().await;
    }
    core.control.notice(Notice::Failed {
        failure: failure("trouble"),
        channel: None,
        turn: None,
    });
    assert!(!core.control.is_quiet());
}

impl Window {
    async fn next_entry(&mut self) -> Value {
        loop {
            let message = self.read().await;
            let put = &message["collections"]["conversation"]["put"];
            if let Some(entry) = put.as_array().and_then(|put| put.first()) {
                return entry.clone();
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_line_reaches_a_watching_window_and_leaves_with_its_turn() {
    let core = Core::start(Settings::default(), None).await;
    let mut window = core.window().await;
    window
        .say(json!({ "type": "watch", "feeds": ["conversation"] }))
        .await;
    core.control.notice(turn(
        4,
        "안녕",
        TargetState::Ready("Hello".into()),
        TurnPhase::Complete,
    ));
    let shown = window.next_entry().await;
    assert_eq!(shown["id"], "self:4");
    assert_eq!(shown["origin"]["id"], "source.you");
    assert_eq!(shown["translations"][0]["text"], "Hello");
    assert_eq!(shown["time"].as_str().unwrap().len(), 5);
    let ready = TargetState::Ready("Hi".into());
    let Notice::Turn(copied) = turn(5, "안녕", ready, TurnPhase::Complete) else {
        unreachable!();
    };
    core.control.notice(Notice::Turn(Arc::new(Turn {
        origin: Origin::Copied,
        ..Turn::clone(&copied)
    })));
    let copied = window.next_entry().await;
    assert_eq!(copied["origin"]["id"], "source.clipboard");
    core.control.notice(Notice::Withdrawn(TurnId(4)));
    loop {
        let message = window.read().await;
        if message["collections"]["conversation"]["drop"] == json!(["self:4"]) {
            break;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn closing_answers_running_work_and_closes_owners_in_order() {
    let core = Core::start(Settings::default(), None).await;
    let mut window = core.window().await;
    core.runner.0.captions_open.send_replace(false);
    let running = window
        .send("overlay.set", json!({ "enabled": true }), None)
        .await;
    core.runner.until_called("captions true").await;
    let waiting = window.send("overlay.position.reset", json!({}), None).await;
    window.until("accepted", &waiting).await;
    window.run("app.stop", json!({})).await;
    core.control.stop_requested().await;
    core.control.close().await;
    let mut statuses = BTreeMap::new();
    while statuses.len() < 2 {
        let message = window.read().await;
        if message["type"] == "finished" {
            let id = message["id"].as_str().unwrap().to_owned();
            statuses.insert(id, message["operation"]["status"].clone());
        }
    }
    assert_eq!(statuses[&running], "interrupted");
    assert_eq!(statuses[&waiting], "interrupted");
    let late = window
        .send("typing.set", json!({ "active": true }), None)
        .await;
    assert_eq!(
        window.until("refused", &late).await["error"]["code"],
        "stopping"
    );
    assert_eq!(
        core.runner.calls()[1..],
        [
            "close chat",
            "close voice_input",
            "close direct_link",
            "close listening",
            "close typing",
            "close captions",
            "close photos",
            "close readings",
            "close conversation",
            "close translation",
            "close models",
            "close vrchat",
            "close accounts",
        ]
    );
    core.host.finish().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_command_is_answered_however_many_finish_before_it() {
    let core = Core::start(Settings::default(), None).await;
    let mut window = core.window().await;
    core.runner.0.dictionary_open.send_replace(false);
    let model = json!({ "model": readings::DICTIONARY_ID });
    let long = window.send("models.download", model, None).await;
    let asked = json!({
        "name": "models.download",
        "values": { "model_id": readings::DICTIONARY_ID },
        "request_id": "long",
    });
    let accepted = core.ask("submit", asked).await;
    let operation = accepted["result"]["operation_id"].clone();
    let waiting = core.ask("wait", json!({ "operation_id": operation, "timeout": 15 }));
    let work = async {
        for _ in 0..600 {
            window.run("typing.set", json!({ "active": true })).await;
        }
        core.runner.0.dictionary_open.send_replace(true);
        window.until("finished", &long).await
    };
    let (waited, finished) = tokio::join!(waiting, work);
    assert_eq!(waited["result"]["status"], "applied", "{waited}");
    assert_eq!(finished["operation"]["status"], "applied");
    assert_eq!(window.operations[&long]["status"], "applied");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_line_given_up_keeps_what_was_shown() {
    let core = Core::start(Settings::default(), None).await;
    let mut window = core.window().await;
    window
        .say(json!({ "type": "watch", "feeds": ["conversation"] }))
        .await;
    let line = |id, typed, states: &[TargetState], phase| {
        Notice::Turn(Arc::new(Turn {
            id: TurnId(id),
            place: TurnId(id),
            after: None,
            channel: Channel::Own,
            origin: if typed { Origin::Typed } else { Origin::Spoken },
            heard: Default::default(),
            source: Text {
                text: "안녕".into(),
                language: "ko".into(),
            },
            targets: states
                .iter()
                .map(|state| Target {
                    language: "en".into(),
                    state: state.clone(),
                })
                .collect(),
            phase,
            started: Time::ZERO,
        }))
    };
    let ready = || TargetState::Ready("Hello".into());
    let (pending, cancelled) = (TargetState::Pending, TargetState::Cancelled);
    for notice in [
        line(1, true, &[ready(), pending.clone()], TurnPhase::Closed),
        line(1, true, &[ready(), cancelled.clone()], TurnPhase::Cancelled),
        line(2, true, std::slice::from_ref(&pending), TurnPhase::Closed),
        line(
            2,
            true,
            std::slice::from_ref(&cancelled),
            TurnPhase::Cancelled,
        ),
        line(3, true, &[TargetState::SourceOnly], TurnPhase::Expired),
        line(4, false, &[pending, ready()], TurnPhase::Closed),
        line(4, false, &[cancelled, ready()], TurnPhase::Cancelled),
        line(5, false, &[ready()], TurnPhase::Complete),
        Notice::Withdrawn(TurnId(5)),
        line(6, true, &[ready()], TurnPhase::Complete),
    ] {
        core.control.notice(notice);
    }
    while !window.conversation.contains_key("self:6") {
        window.read().await;
    }
    let shown: Vec<_> = window
        .conversation
        .values()
        .map(|line| {
            assert_eq!(line["source"][0]["text"], "안녕");
            assert_eq!(line["active"], false);
            let translations = line["translations"].as_array().unwrap().len();
            (line["id"].as_str().unwrap(), translations)
        })
        .collect();
    assert_eq!(
        shown,
        [
            ("self:1", 1),
            ("self:2", 0),
            ("self:3", 0),
            ("self:4", 1),
            ("self:6", 1),
        ]
    );
    let live = &window.sections["live"];
    assert_eq!(live["latest"], "self");
    assert_eq!(live["self"]["status"], "complete");
    assert_eq!(live["self"]["translations"][0]["text"], "Hello");
}

#[tokio::test(flavor = "multi_thread")]
async fn typing_and_previews_take_effect_in_the_order_they_arrive() {
    let core = Core::start(Settings::default(), None).await;
    let mut window = core.window().await;
    let (mut sent, mut previews) = (String::new(), Vec::new());
    for number in 0..200 {
        let (name, arguments) = match number % 4 {
            0 => (
                "settings.preview",
                changes("overlay.translation.enabled", false),
            ),
            _ => ("typing.set", json!({ "active": number % 2 == 1 })),
        };
        let id = format!("trial-in-order-{number:03}");
        let command = json!({ "type": "command", "id": id, "name": name, "arguments": arguments });
        sent.push_str(&format!("{command}\n"));
        previews.push(id);
    }
    window
        .pipe
        .get_mut()
        .write_all(sent.as_bytes())
        .await
        .unwrap();
    let mut finished = Vec::new();
    while finished.len() < previews.len() {
        let message = window.read().await;
        assert_ne!(message["type"], "refused");
        if message["type"] == "finished" {
            finished.push(message["id"].as_str().unwrap().to_owned());
        }
    }
    let typed: Vec<_> = (0..200)
        .filter(|number| number % 4 != 0)
        .map(|number| format!("composing {}", number % 2 == 1))
        .collect();
    assert_eq!(core.runner.calls(), typed);
    assert_eq!(finished, previews);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_revision_rises_only_when_something_was_written() {
    let mut settings = Settings::default();
    settings.intent.overlay.target = puripuly_settings::OverlayTarget::Desktop;
    let core = Core::start(settings, None).await;
    let mut window = core.window().await;
    let seen = window.revision();
    let key = |value: &str| json!({ "name": "soniox_api_key", "value": value });
    let gone = json!({ "name": "soniox_api_key" });
    let place = |action: &str| json!({ "action": action });
    let mut revision = 1;
    for (number, (name, arguments, writes)) in [
        ("overlay.position.reset", json!({}), false),
        ("secrets.delete", gone.clone(), false),
        ("secrets.set", key("first"), true),
        ("secrets.set", key("first"), false),
        ("secrets.set", key("second"), true),
        ("overlay.calibrate", place("begin"), false),
        ("overlay.calibrate", place("apply"), true),
        ("overlay.calibrate", place("begin"), false),
        ("overlay.calibrate", place("apply"), false),
        ("secrets.delete", gone, true),
    ]
    .into_iter()
    .enumerate()
    {
        let before = std::fs::read(core.settings_file()).unwrap();
        let done = core.submit(name, arguments, &number.to_string()).await;
        assert_eq!(done["status"], "applied", "{done}");
        revision += u64::from(writes);
        assert_eq!(done["revision"], revision, "{number} {name}");
        if !writes {
            assert_eq!(std::fs::read(core.settings_file()).unwrap(), before);
        }
    }
    let reset = window.run("overlay.position.reset", json!({})).await;
    assert_eq!(reset["operation"]["status"], "applied");
    assert_eq!(window.revision(), seen + 1);
    let exact = json!({
        "name": "settings.apply",
        "values": changes("overlay.translation.enabled", false),
        "request_id": "exact",
        "expected_revision": revision,
    });
    let accepted = core.ask("submit", exact).await["result"].clone();
    let wait = json!({ "operation_id": accepted["operation_id"], "timeout": 15 });
    let done = core.ask("wait", wait).await;
    assert_eq!(done["result"]["status"], "applied", "{done}");
}

#[tokio::test(flavor = "multi_thread")]
async fn only_the_key_in_use_touches_translation() {
    for on in [false, true] {
        let core = Core::start(openrouter(), Some(KEY)).await;
        core.submit("translation.set", json!({ "enabled": on }), "on")
            .await;
        core.runner.calls();
        let set = |name: &str| json!({ "name": name, "value": OTHER_KEY });
        let gone = |name: &str| json!({ "name": name });
        for (number, (command, arguments, status, service)) in [
            ("secrets.set", set("openai_api_key"), "applied", None),
            ("secrets.delete", gone("openai_api_key"), "applied", None),
            (
                "secrets.set",
                set("alibaba_api_key_beijing"),
                "applied",
                None,
            ),
            (
                "secrets.delete",
                gone("openrouter_api_key"),
                "degraded",
                Some("no service"),
            ),
            (
                "secrets.delete",
                gone("openrouter_api_key"),
                "degraded",
                None,
            ),
            ("secrets.delete", gone("deepseek_api_key"), "applied", None),
            (
                "secrets.set",
                set("alibaba_api_key_beijing"),
                "applied",
                None,
            ),
            (
                "secrets.delete",
                gone("alibaba_api_key_beijing"),
                "applied",
                None,
            ),
            (
                "secrets.set",
                set("openrouter_api_key"),
                "applied",
                Some("service"),
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let done = core.submit(command, arguments, &number.to_string()).await;
            assert_eq!(done["status"], status, "{on} {number} {done}");
            let calls = core.runner.calls();
            let given = calls.iter().find(|call| call.ends_with("service"));
            assert_eq!(given.map(String::as_str), service, "{on} {number}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn only_the_region_in_use_touches_translation() {
    let mut settings = openrouter();
    let translation = &mut settings.intent.translation;
    translation.model = puripuly_settings::TranslationModel::Qwen38Flash;
    translation.connection = puripuly_settings::Connection::OfficialByok;
    translation.qwen.region = puripuly_settings::QwenRegion::Singapore;
    settings.materialize_translation();
    let core = Core::start(settings, None).await;
    for (number, (name, value, status)) in [
        ("alibaba_api_key_beijing", None, "applied"),
        ("alibaba_api_key_singapore", Some(KEY), "applied"),
        ("alibaba_api_key_beijing", Some(KEY), "applied"),
        ("alibaba_api_key_singapore", None, "degraded"),
        ("alibaba_api_key_beijing", None, "applied"),
    ]
    .into_iter()
    .enumerate()
    {
        let (command, arguments) = match value {
            Some(value) => ("secrets.set", json!({ "name": name, "value": value })),
            None => ("secrets.delete", json!({ "name": name })),
        };
        let done = core.submit(command, arguments, &number.to_string()).await;
        assert_eq!(done["status"], status, "{number} {done}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_placement_belongs_to_nobody_once_it_is_applied() {
    let core = Core::start(Settings::default(), None).await;
    let place = |action: &str| json!({ "action": action });
    let (mut first, mut second) = (core.window().await, core.window().await);
    first.run("overlay.calibrate", place("begin")).await;
    first.run("overlay.calibrate", place("apply")).await;
    second.run("overlay.calibrate", place("begin")).await;
    drop(second);
    core.runner.until_called("calibrate Cancel").await;

    first.run("overlay.calibrate", place("begin")).await;
    first.run("overlay.calibrate", place("apply")).await;
    core.submit("overlay.calibrate", place("begin"), "cli")
        .await;
    core.runner.calls();
    drop(first);
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(core.runner.calls(), Vec::<String>::new());
}

fn capture(channel: &str, enabled: bool) -> Value {
    json!({ "channel": channel, "enabled": enabled })
}

impl Window {
    async fn both(&mut self, ids: [&str; 2]) -> [Value; 2] {
        let mut ended = BTreeMap::new();
        while ids.iter().any(|id| !ended.contains_key(*id)) {
            let message = self.read().await;
            if message["type"] == "finished" {
                let id = message["id"].as_str().unwrap().to_owned();
                ended.insert(id, message["operation"].clone());
            }
        }
        ids.map(|id| ended[id].clone())
    }

    async fn until_tile(&mut self, tile: &str, state: &str) {
        while self.sections["dashboard"][tile]["state"] != state {
            self.read().await;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_capture_that_starts_holds_nothing_up_and_a_stop_withdraws_it() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let mut window = core.window().await;
    core.runner.0.capture_open.send_replace(false);
    let on = window
        .send("capture.set", capture("self", true), None)
        .await;
    core.runner.until_called("capture Own true").await;
    window.until_tile("talk", "starting").await;
    let changed = window
        .run(
            "settings.apply",
            changes("overlay.translation.enabled", false),
        )
        .await;
    assert_eq!(changed["operation"]["status"], "applied");
    assert_eq!(window.sections["dashboard"]["talk"]["state"], "starting");
    let off = window
        .send("capture.set", capture("self", false), None)
        .await;
    let ended = window.both([&on, &off]).await;
    assert_eq!(ended[0]["status"], "cancelled");
    assert_eq!(ended[1]["status"], "applied");
    assert_eq!(window.sections["dashboard"]["talk"]["state"], "off");
    let calls = core.runner.calls();
    let captures: Vec<_> = calls
        .iter()
        .filter(|call| call.starts_with("capture"))
        .collect();
    assert_eq!(captures, ["capture Own true", "capture Own false"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_capture_that_fails_to_start_is_not_shown_as_starting() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let mut window = core.window().await;
    let trouble = listening::Trouble {
        reason: listening::Reason::SourceOpenFailed,
        failure: Arc::new(failure("refused")),
    };
    *core.runner.0.troubles.lock().unwrap() = vec![(Channel::Own, trouble)];
    let done = window.run("capture.set", capture("self", true)).await;
    assert_eq!(done["operation"]["status"], "degraded");
    let talk = &window.sections["dashboard"]["talk"];
    assert_eq!(
        (&talk["on"], &talk["state"]),
        (&json!(true), &json!("warning"))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn hearing_others_begins_only_with_consent_that_was_saved() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let with_terms = json!({ "channel": "peer", "enabled": true, "accept_terms": true });
    let asked = core.submit("capture.set", capture("peer", true), "a").await;
    assert_eq!(asked["action"], "accept_peer_translation_terms");
    core.refuse_saving(true);
    let lost = core.submit("capture.set", with_terms.clone(), "b").await;
    core.refuse_saving(false);
    assert_eq!(lost["status"], "persistence_failed");
    assert_eq!(lost["consent_accepted"], false);
    assert!(
        !core
            .runner
            .calls()
            .iter()
            .any(|call| call.starts_with("capture"))
    );
    let done = core.submit("capture.set", with_terms, "c").await;
    assert_eq!(done["status"], "applied", "{done}");
    assert_eq!(
        done["transaction"]["status"],
        "settings_commit_success_runtime_applied"
    );
    assert_eq!(
        core.saved()["state"]["peer_translation"]["eula_accepted"],
        true
    );
    assert_eq!(done["channel"]["effective_active"], true);
}

fn local(provider: puripuly_settings::SttProvider, gpu: &str) -> Settings {
    let mut settings = openrouter();
    settings.intent.stt.provider = provider;
    settings.intent.stt.gpu_device_id = gpu.to_owned();
    settings
}

#[tokio::test(flavor = "multi_thread")]
async fn a_recognizer_that_cannot_run_gives_way_to_the_old_one_with_its_gpu() {
    let old = local(puripuly_settings::SttProvider::LocalQwenGpu, "Vulkan0");
    let core = Core::start(old, Some(KEY)).await;
    let mut window = core.window().await;
    window.run("capture.set", capture("self", true)).await;
    let new = json!({ "changes": {
        "stt.provider": "local_cohere_gpu",
        "stt.gpu_device_id": "Vulkan1",
    } });
    let gpus = ["Vulkan0", "Vulkan1"].map(|id| local::Gpu {
        id: id.into(),
        name: id.into(),
        description: "Example GPU".into(),
        ..local::Gpu::default()
    });
    let status = local::Status {
        gpus: Some(Arc::from(gpus)),
        ..core.runner.0.gpus.lock().unwrap().clone()
    };
    core.gpus_move(status);
    let changed = core.submit("settings.apply", new, "new").await;
    assert_eq!(changed["status"], "applied", "{changed}");
    core.submit(
        "settings.apply",
        changes("overlay.translation.enabled", false),
        "other",
    )
    .await;
    assert_eq!(core.saved()["intent"]["stt"]["gpu_device_id"], "Vulkan1");
    let kept = refused(&core.saved());
    core.control
        .notice(Notice::Listening(Channel::Own, kept.clone()));
    core.until_recognized_by("local_qwen_gpu").await;
    let saved = core.saved();
    assert_eq!(saved["intent"]["stt"]["gpu_device_id"], "Vulkan0");
    assert_eq!(saved["intent"]["overlay"]["show_translation"], false);

    let shows = |shown: bool| changes("overlay.translation.enabled", shown);
    core.submit("settings.apply", shows(true), "between").await;
    core.control.notice(Notice::Listening(Channel::Own, kept));
    core.submit("settings.apply", shows(false), "last").await;
    let saved = core.saved();
    assert_eq!(saved["intent"]["stt"]["provider"], "local_qwen_gpu");
}

fn refused(settings: &Value) -> listening::State {
    let settings = Settings::from_json(settings.as_object().unwrap()).unwrap();
    let hearer = listening::Hearer::new(&settings, Channel::Own);
    let plan = listening::Plan {
        keys: Ok(Vec::new()),
        ear: listening::ear(&settings, Channel::Own, &hearer),
        source: listening::Source::new(&settings, Channel::Own),
        hearer,
    };
    listening::State {
        wanted: true,
        phase: listening::Phase::On,
        refused: Some(Arc::new(plan)),
        ..listening::State::default()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn two_recognizers_that_cannot_run_give_way_to_the_first_and_the_new_language_stays() {
    let old = local(puripuly_settings::SttProvider::LocalQwenGpu, "Vulkan0");
    let core = Core::start(old, Some(KEY)).await;
    core.submit("capture.set", capture("self", true), "talk")
        .await;
    let first = core.saved();
    let mut refusals = Vec::new();
    for (number, change) in [
        changes("stt.provider", "local_cohere_gpu"),
        changes("languages", json!({ "source": "ja" })),
        changes("stt.provider", "local_cpu_auto"),
    ]
    .into_iter()
    .enumerate()
    {
        let changed = core
            .submit("settings.apply", change, &number.to_string())
            .await;
        assert_eq!(changed["status"], "applied", "{changed}");
        refusals.push(refused(&core.saved()));
    }
    let last = refusals.pop().unwrap();
    for state in refusals {
        core.control.notice(Notice::Listening(Channel::Own, state));
    }
    core.submit(
        "settings.apply",
        changes("overlay.translation.enabled", false),
        "other",
    )
    .await;
    let provider = |saved: &Value| saved["intent"]["stt"]["provider"].clone();
    assert_eq!(provider(&core.saved()), "local_cpu_auto");
    core.control.notice(Notice::Listening(Channel::Own, last));
    core.until_recognized_by("local_qwen_gpu").await;
    let saved = core.saved();
    assert_eq!(saved["intent"]["languages"]["source_language"], "ja");
    assert_eq!(saved["intent"]["overlay"]["show_translation"], false);

    core.control
        .notice(Notice::Listening(Channel::Own, refused(&saved)));
    let language = |saved: &Value| saved["intent"]["languages"]["source_language"].clone();
    let spoken = language(&first);
    core.until_settings(|settings| settings.intent.languages.source_language.as_str() == spoken)
        .await;
    let ends = core.saved();
    assert_eq!(language(&ends), language(&first));
    assert_eq!(provider(&ends), "local_qwen_gpu");
    core.control
        .notice(Notice::Listening(Channel::Own, refused(&ends)));
    core.submit(
        "settings.apply",
        changes("overlay.translation.enabled", true),
        "last",
    )
    .await;
    let last = core.saved();
    assert_eq!(last["intent"]["stt"], ends["intent"]["stt"]);
    assert_eq!(last["intent"]["languages"], ends["intent"]["languages"]);
}

fn heard(level: f64) -> listening::Reading {
    listening::Reading {
        level,
        probability: 0.9,
        threshold: 0.5,
        speech: true,
        failure: None,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_audio_test_pauses_talk_and_brings_it_back() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    core.submit("capture.set", capture("self", true), "talk")
        .await;
    core.runner.calls();
    let test = |enabled: bool| json!({ "enabled": enabled });
    let asked = core.submit("audio.test", test(true), "on");
    let (started, ()) = tokio::join!(asked, core.hears_a_test());
    assert_eq!(started["status"], "applied", "{started}");
    let told = &started["audio_test"];
    assert_eq!(told["channels"]["peer"]["meter_level"], 0.5);
    assert_eq!(told["restore_capture"], json!(["self"]));
    let speakers = json!({
        "kind": "output_device", "name": "Speakers", "default_fallback": true,
    });
    assert_eq!(told["channels"]["peer"]["device"], speakers);
    let calls = core.runner.calls();
    let before = [
        "microphone reserved true",
        "microphone given true",
        "capture Own false",
    ];
    assert_eq!(calls[..3], before);

    let stopped = core.submit("audio.test", test(false), "off").await;
    assert_eq!(stopped["audio_test"]["state"], "off");
    core.runner.until_called("capture Own true").await;
    let calls = core.runner.calls();
    assert!(calls.contains(&"measure Own false".to_owned()), "{calls:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn turning_talk_on_ends_an_audio_test_that_still_waits() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let asked = core.submit("audio.test", json!({ "enabled": true }), "on");
    let talks = async {
        core.runner.until_called("measure Own true").await;
        core.submit("audio.test", json!({ "enabled": false }), "off")
            .await;
        core.submit("capture.set", capture("self", true), "talk")
            .await
    };
    let (test, talk) = tokio::join!(asked, talks);
    assert_eq!(test["status"], "cancelled", "{test}");
    assert_eq!(talk["status"], "applied", "{talk}");
}

async fn hearing_both_sides() -> Core {
    let mut settings = openrouter();
    settings.state.peer_translation.eula_accepted = true;
    let core = Core::start(settings, Some(KEY)).await;
    core.control.notice(microphones(&["Desk"]));
    for channel in ["self", "peer"] {
        core.submit("capture.set", capture(channel, true), channel)
            .await;
    }
    core.runner.calls();
    core
}

#[tokio::test(flavor = "multi_thread")]
async fn a_channel_turned_off_while_sound_is_checked_stays_off() {
    let sides = [
        ("self", "Own", "peer", "Peer"),
        ("peer", "Peer", "self", "Own"),
    ];
    for (left, left_channel, kept, kept_channel) in sides {
        let off = capture(left, false);
        let returns = |core: &Core| {
            let calls = core.runner.calls();
            [left_channel, kept_channel]
                .map(|channel| calls.contains(&format!("capture {channel} true")))
        };

        let core = hearing_both_sides().await;
        let test = |enabled: bool| json!({ "enabled": enabled });
        let asked = core.submit("audio.test", test(true), "test");
        let (started, ()) = tokio::join!(asked, core.hears_a_test());
        assert_eq!(
            started["audio_test"]["restore_capture"],
            json!(["self", "peer"])
        );
        core.submit("capture.set", off.clone(), "off").await;
        core.submit("audio.test", test(false), "stop").await;
        core.runner
            .until_called(&format!("capture {kept_channel} true"))
            .await;
        assert_eq!(returns(&core), [false, true], "{left}");

        let core = hearing_both_sides().await;
        core.runner.0.trial_open.send_replace(false);
        let asked = core.submit("audio.diagnose", json!({}), "check");
        let leaves = async {
            let tries = |call: &String| call.starts_with("try");
            until(|| core.runner.0.calls.lock().unwrap().iter().any(tries)).await;
            core.submit("capture.set", off, "off").await;
            core.runner.0.trial_open.send_replace(true);
        };
        let (checked, ()) = tokio::join!(asked, leaves);
        let restored = &checked["diagnosis"]["restoration"];
        assert_eq!(restored[left], "skipped", "{checked}");
        assert_eq!(restored[kept], "restored", "{checked}");
        assert_eq!(returns(&core), [false, true], "{left}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_departing_window_revokes_both_paused_captures() {
    use puripuly_host::{Handler, HostEvent};
    for diagnosis in [true, false] {
        let core = hearing_both_sides().await;
        if diagnosis {
            core.runner.0.trial_open.send_replace(false);
            let asked = core.submit("audio.diagnose", json!({}), "check");
            let leaves = async {
                until(|| {
                    core.runner
                        .0
                        .calls
                        .lock()
                        .unwrap()
                        .iter()
                        .any(|call| call.starts_with("try"))
                })
                .await;
                core.control.notify(HostEvent::StopListening);
                core.runner.0.trial_open.send_replace(true);
            };
            let (checked, ()) = tokio::join!(asked, leaves);
            for side in ["self", "peer"] {
                assert_eq!(
                    checked["diagnosis"]["restoration"][side], "skipped",
                    "{checked}"
                );
            }
        } else {
            let asked = core.submit("audio.test", json!({"enabled": true}), "test");
            let (started, ()) = tokio::join!(asked, core.hears_a_test());
            assert_eq!(
                started["audio_test"]["restore_capture"],
                json!(["self", "peer"])
            );
            core.control.notify(HostEvent::StopListening);
            let stopped = core
                .submit("audio.test", json!({"enabled": false}), "stop")
                .await;
            assert_eq!(stopped["audio_test"]["state"], "off");
        }
        let calls = core.runner.calls();
        assert!(
            !calls
                .iter()
                .any(|call| call.starts_with("capture ") && call.ends_with("true")),
            "{calls:?}"
        );
    }
}

fn microphones(names: &[&str]) -> Notice {
    let endpoints = names
        .iter()
        .map(|name| microphone::Endpoint {
            id: (*name).into(),
            name: (*name).into(),
            label: (*name).into(),
            adapter: "Adapter".into(),
            own: None,
        })
        .collect::<Vec<_>>();
    Notice::Microphones(Arc::new(microphone::Listing {
        default: endpoints.first().map(|endpoint| endpoint.id.clone()),
        endpoints,
        ..microphone::Listing::default()
    }))
}

#[tokio::test(flavor = "multi_thread")]
async fn the_microphone_check_tries_every_microphone_and_brings_talk_back() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    core.control.notice(microphones(&["Desk", "Headset"]));
    core.submit("capture.set", capture("self", true), "talk")
        .await;
    let mut window = core.window().await;
    window
        .say(json!({ "type": "watch", "feeds": ["levels.self"] }))
        .await;
    core.runner.until_called("measure Own true").await;
    core.runner.calls();
    *core.runner.0.trial.lock().unwrap() = Trial {
        microphone: microphone::State {
            stage: microphone::Stage::Open,
            device: Some(microphone::Found {
                id: "Headset".into(),
                name: "Headset".into(),
                own: None,
            }),
            way: Some(microphone::Way::Mme),
            ..microphone::State::default()
        },
        opened: true,
        frames: 3,
        samples: vec![Heard {
            level: 0.5,
            probability: 0.9,
            speech: true,
        }],
    };
    let done = core.submit("audio.diagnose", json!({}), "check").await;
    assert_eq!(done["status"], "applied", "{done}");
    let diagnosis = &done["diagnosis"];
    assert_eq!(diagnosis["restoration"]["self"], "restored");
    assert_eq!(diagnosis["selection_basis"], "speech");
    assert_eq!(diagnosis["candidates"][0]["current_route"], true);
    assert_eq!(diagnosis["candidates"][0]["device"]["way"], "mme");
    let calls = core.runner.calls();
    let before = [
        "measure Own false",
        "microphone reserved true",
        "microphone given true",
        "capture Own false",
    ];
    assert_eq!(calls[..4], before);
    let after = [
        "capture Own true",
        "measure Own true",
        "microphone reserved false",
    ];
    assert_eq!(calls[calls.len() - 3..], after);
    let tried: Vec<_> = calls
        .iter()
        .filter(|call| call.starts_with("try"))
        .collect();
    assert!(tried[0].ends_with("true"), "{tried:?}");
    assert!(tried[1..].iter().all(|call| call.ends_with("false")));
    assert!(tried.iter().any(|call| call.contains("Headset")));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_download_is_cancelled_by_the_name_of_its_model() {
    let core = Core::start(Settings::default(), None).await;
    core.runner.0.model_open.send_replace(false);
    let model = json!({ "model_id": Package::Kanaria.id() });
    let download = core.submit("models.download", model.clone(), "get");
    let cancel = async {
        core.runner
            .until_called(&format!("model {} Download(None)", Package::Kanaria.id()))
            .await;
        core.submit("models.cancel", model.clone(), "stop").await
    };
    let (download, cancel) = tokio::join!(download, cancel);
    assert_eq!(download["status"], "cancelled", "{download}");
    assert_eq!(cancel["status"], "cancelled", "{cancel}");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_install_without_names_gets_only_the_cpu_models_in_use() {
    use puripuly_settings::SttProvider::{
        self, Deepgram, LocalCohereNano, LocalCpuAuto, LocalTinyAsr, Soniox,
    };
    const COHERE: &str = "cohere-transcribe-2.0-nano-q8-0-transcribe-cpu";
    const FUN: &str = "fun-asr-nano-2512-q8-0-transcribe-cpu";
    const KANARIA: &str = "kanaria-v1.0-ja-q8";
    type Side = (SttProvider, &'static str);
    let cases: [(Side, Side, &[&str]); 11] = [
        (
            (LocalCpuAuto, "ko"),
            (LocalCpuAuto, "en"),
            &["tinyasr-ko", COHERE],
        ),
        (
            (LocalCohereNano, "ko"),
            (LocalCpuAuto, "vi"),
            &[COHERE, "tinyasr-vi"],
        ),
        ((LocalCpuAuto, "en"), (LocalCpuAuto, "fr"), &[COHERE]),
        (
            (LocalCpuAuto, "id"),
            (LocalTinyAsr, "ms"),
            &["tinyasr-id-ms"],
        ),
        (
            (LocalCpuAuto, "ja"),
            (LocalCohereNano, "en"),
            &[KANARIA, COHERE],
        ),
        (
            (LocalCpuAuto, "th"),
            (LocalTinyAsr, "id"),
            &["tinyasr-th-lo", "tinyasr-id-ms"],
        ),
        ((LocalCpuAuto, "ja"), (Deepgram, "zh-CN"), &[KANARIA]),
        ((LocalCpuAuto, "sv"), (LocalCpuAuto, "ja"), &[KANARIA]),
        ((Deepgram, "ja"), (Soniox, "zh-CN"), &[KANARIA, FUN]),
        ((LocalCpuAuto, "sv"), (Deepgram, "en"), &[]),
        ((Deepgram, "sv"), (Soniox, "uk"), &[]),
    ];
    for ((own, source), (peer, peer_source), models) in cases {
        let mut settings = Settings::default();
        settings.intent.stt.provider = own;
        settings.intent.peer_stt.provider = peer;
        settings.intent.languages.source_language = source.into();
        settings.intent.languages.peer_source_language = peer_source.into();
        let core = Core::start(settings, None).await;
        let done = core
            .submit("models.install", json!({ "backend": "cpu" }), "get")
            .await;
        let context = format!("{source} {peer_source}: {done}");
        if models.is_empty() {
            assert_eq!(done["status"], "rejected", "{context}");
            assert_eq!(done["reason"], "language_unsupported", "{context}");
        } else {
            assert_eq!(done["status"], "applied", "{context}");
            assert_eq!(done["installed_model_ids"], json!(models), "{context}");
        }
        let downloads: Vec<_> = core
            .runner
            .calls()
            .into_iter()
            .filter(|call| call.starts_with("model "))
            .collect();
        let expected: Vec<_> = models
            .iter()
            .map(|id| format!("model {id} Download(None)"))
            .collect();
        assert_eq!(downloads, expected, "{context}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tinyasr_pack_in_a_batch_download_is_cancelled() {
    let core = Core::start(Settings::default(), None).await;
    core.runner.0.model_open.send_replace(false);
    let pack = Package::TinyAsr(Pack::Zh);
    let mut machine = models::Machine::new([pack]);
    machine.on_event(models::Event::Checked(pack, models::Found::Missing));
    machine.on_event(models::Event::Work(
        pack,
        models::Job::Fetch { source: None },
    ));
    machine.on_event(models::Event::Progress(pack, models::Step::Percent(40)));
    assert_eq!(
        machine.snapshot().of(pack).status,
        models::Status::Downloading { percent: 40 }
    );
    *core.runner.0.models.lock().unwrap() = Arc::new(machine.snapshot());
    core.control.notice(Notice::Models);
    let install = core.submit(
        "models.install",
        json!({ "backend": "cpu", "model_ids": [pack.id()] }),
        "get",
    );
    let cancel = async {
        core.runner
            .until_called(&format!("model {} Download(None)", pack.id()))
            .await;
        core.submit("models.cancel", json!({ "backend": "cpu" }), "stop")
            .await
    };
    let (install, cancel) = tokio::join!(install, cancel);
    assert_eq!(install["status"], "cancelled", "{install}");
    assert_eq!(cancel["status"], "cancelled", "{cancel}");
    assert!(
        core.runner
            .calls()
            .iter()
            .any(|call| call == &format!("cancel {}", pack.id())),
        "{:?}",
        core.runner.calls()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_missing_automatic_model_is_announced_for_peer_when_self_is_installed() {
    let mut settings = Settings::default();
    settings.intent.stt.provider = puripuly_settings::SttProvider::LocalCpuAuto;
    settings.intent.peer_stt.provider = puripuly_settings::SttProvider::LocalCpuAuto;
    settings.intent.languages.source_language = "ja".into();
    settings.intent.languages.peer_source_language = "th".into();
    settings.intent.languages.peer_source_mode = puripuly_settings::PeerSourceMode::Manual;
    let core = Core::start(settings, None).await;
    let mut window = core.window().await;
    window
        .run(
            "capture.set",
            json!({ "channel": "peer", "enabled": true, "accept_terms": true }),
        )
        .await;
    let needed = Package::TinyAsr(Pack::ThLo);
    let mut machine = models::Machine::new([Package::CohereNano, Package::Kanaria, needed]);
    for (package, found) in [
        (Package::CohereNano, models::Found::Missing),
        (Package::Kanaria, models::Found::Whole),
        (needed, models::Found::Missing),
    ] {
        machine.on_event(models::Event::Checked(package, found));
    }
    *core.runner.0.models.lock().unwrap() = Arc::new(machine.snapshot());
    core.control.notice(Notice::Models);
    let notice = loop {
        if let Some(notice) = window.sections["notices"]
            .as_array()
            .and_then(|notices| notices.iter().find(|notice| notice["id"] == "local_stt"))
        {
            break notice.clone();
        }
        window.read().await;
    };
    assert_eq!(
        notice["message"]["id"],
        "dashboard.local_stt_notice_missing_model"
    );
    assert_eq!(
        notice["message"]["values"]["model"]["id"],
        "local_stt.model.tinyasr-th-lo"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_microphone_no_way_can_open_is_named_with_what_to_do() {
    let core = Core::start(Settings::default(), None).await;
    let mut window = core.window().await;
    window
        .say(json!({ "type": "watch", "feeds": ["levels.self"] }))
        .await;
    core.runner.until_called("measure Own true").await;
    let failed = |cause: Failure| {
        let mut failure = failure("capture.self.source_open_failed");
        failure.causes = vec![cause];
        Arc::new(failure)
    };
    let refused = || failure("open").with("outcome", "refused");
    let denied = || refused().with("windows_code", "0x80070005");
    for (cause, message) in [
        (refused(), "audio_test.error.microphone_open_failed"),
        (denied(), "audio_test.error.microphone_access_denied"),
    ] {
        let failure = failed(cause);
        core.control.notice(Notice::Microphone(microphone::State {
            stage: microphone::Stage::Failed,
            attempts: vec![microphone::Attempt {
                device: microphone::Found {
                    id: "Desk".into(),
                    name: "Desk".into(),
                    own: None,
                },
                way: microphone::Way::Wasapi,
                format: None,
                outcome: microphone::Outcome::Silent,
                after_ms: 5,
            }],
            failure: Some(failure.clone()),
            ..microphone::State::default()
        }));
        let reading = listening::Reading {
            failure: Some(failure),
            ..listening::Reading::default()
        };
        core.control.notice(Notice::Level(Channel::Own, reading));
        let told = loop {
            let read = window.read().await;
            if read["type"] == "levels" && read["channels"]["self"]["failure"]["id"] == message {
                break read["channels"]["self"]["failure"].clone();
            }
        };
        assert_eq!(told["values"]["device"], "Desk", "{told}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_gpu_that_broke_is_shown_and_starts_again_only_when_asked() {
    let settings = local(puripuly_settings::SttProvider::LocalQwenGpu, "auto");
    let core = Core::start(settings, Some(KEY)).await;
    let mut window = core.window().await;
    let again = json!({ "action": "restart" });
    core.control.notice(Notice::Gemma(Arc::new(gemma::Status {
        stage: gemma::Stage::Ready,
        selection: Some(gemma::Selection::gpu(gemma::Model::E4b, "gpu:1")),
        route: Some(gemma::Route::Cpu),
        reason: Some(gemma::Reason::StartFailed(gemma::Route::Vulkan)),
        ..gemma::Status::default()
    })));
    let gpu = local::Gpu {
        id: "Vulkan0".into(),
        name: "Vulkan0".into(),
        description: "Example GPU".into(),
        ..local::Gpu::default()
    };
    let healthy = local::Status {
        gpus: Some(Arc::from([gpu])),
        ..core.runner.0.gpus.lock().unwrap().clone()
    };
    *core.runner.0.gpus.lock().unwrap() = healthy.clone();
    window
        .run("gpu.act", json!({ "action": "rediscover" }))
        .await;
    window.run("gpu.act", again.clone()).await;
    core.runner.calls();
    core.runner.0.adapters_open.send_replace(false);
    let looking = json!({ "action": "rediscover" });
    let looking = window.send("gpu.act", looking, None).await;
    core.runner.until_called("look for gpus").await;
    core.gpus_move(local::Status {
        failure: Some(local::Trouble::new("load_failed")),
        ..healthy
    });
    core.runner.0.adapters_open.send_replace(true);
    window.until("finished", &looking).await;
    let shown = |window: &Window| {
        let notices = window.sections["notices"].as_array().unwrap().clone();
        notices.into_iter().find(|notice| notice["id"] == "gpu")
    };
    while shown(&window).is_none_or(|notice| notice["action"].is_null()) {
        window.read().await;
    }
    let notice = shown(&window).unwrap();
    assert_eq!(notice["action"]["id"], "restart");
    core.runner.calls();
    window.run("gpu.act", again).await;
    assert_eq!(core.runner.calls(), ["look for gpus"]);
    assert_eq!(shown(&window), None);
    let alerts = window.sections["alerts"].to_string();
    assert!(
        alerts.contains("dashboard.managed_gemma_notice.fallback"),
        "{alerts}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_change_of_microphone_or_speakers_reaches_every_window() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let mut window = core.window().await;
    let open = |name: &str, way: microphone::Way, fallback: bool| {
        Notice::Microphone(microphone::State {
            stage: microphone::Stage::Open,
            device: Some(microphone::Found {
                id: name.into(),
                name: name.into(),
                own: None,
            }),
            way: Some(way),
            fallback,
            ..microphone::State::default()
        })
    };
    core.control
        .notice(open("Desk", microphone::Way::Wasapi, false));
    window.run("capture.set", capture("self", true)).await;
    let desk = json!({ "name": "Desk", "way": "wasapi", "fallback": false });
    assert_eq!(window.sections["dashboard"]["talk"]["device"], desk);
    core.control
        .notice(open("Headset", microphone::Way::Mme, true));
    while window.sections["dashboard"]["talk"]["device"] == desk {
        window.read().await;
    }
    let headset = json!({ "name": "Headset", "way": "mme", "fallback": true });
    assert_eq!(window.sections["dashboard"]["talk"]["device"], headset);
    window.run("capture.set", capture("self", false)).await;
    let tiles = &window.sections["dashboard"];
    assert_eq!(tiles["talk"].get("device"), None);

    core.control.notice(Notice::Listening(
        Channel::Peer,
        listening::State {
            wanted: true,
            phase: listening::Phase::On,
            ..listening::State::default()
        },
    ));
    core.control
        .notice(Notice::Loopback(loopback::Captured::Output {
            name: "Speakers".to_owned(),
            fallback: true,
        }));
    while window.sections["dashboard"]["listen"]["device"].is_null() {
        window.read().await;
    }
    let speakers = json!({ "name": "Speakers", "way": null, "fallback": true });
    assert_eq!(window.sections["dashboard"]["listen"]["device"], speakers);
}

#[tokio::test(flavor = "multi_thread")]
async fn talk_goes_off_at_once_while_a_change_and_listen_wait() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let mut window = core.window().await;
    let runner = &core.runner.0;
    runner.capture_open.send_replace(false);
    runner.plans_taken.send_replace(false);
    let talk = window
        .send("capture.set", capture("self", true), None)
        .await;
    core.runner.until_called("capture Own true").await;
    let shows = changes("overlay.translation.enabled", false);
    let revision = Some(window.revision());
    let changed = window.send("settings.apply", shows, revision).await;
    let with_terms = json!({ "channel": "peer", "enabled": true, "accept_terms": true });
    let listen = window.send("capture.set", with_terms, None).await;
    core.runner.until_called("capture Peer true").await;
    let translation = json!({ "enabled": false });
    window.run("translation.set", translation).await;

    let off = window
        .send("capture.set", capture("self", false), None)
        .await;
    let ended = window.both([&talk, &off]).await;
    assert_eq!(ended[0]["status"], "cancelled");
    assert_eq!(ended[1]["status"], "applied");
    assert_eq!(window.sections["dashboard"]["talk"]["state"], "off");

    runner.plans_taken.send_replace(true);
    runner.capture_open.send_replace(true);
    let ended = window.both([&changed, &listen]).await;
    assert_eq!(ended[0]["status"], "applied");
    assert_eq!(ended[1]["status"], "applied");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_recognizer_that_refuses_a_change_is_told_with_it_and_raises_no_alert() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let mut window = core.window().await;
    let refused = failure("credential_missing");
    *core.runner.0.plan_failure.lock().unwrap() = Some(refused.clone());
    let told = window
        .run(
            "settings.apply",
            changes("overlay.translation.enabled", false),
        )
        .await;
    assert_eq!(told["operation"]["status"], "degraded");
    let state = listening::State {
        wanted: true,
        phase: listening::Phase::Failed,
        trouble: Some(listening::Trouble {
            reason: listening::Reason::ProviderFailed,
            failure: Arc::new(refused.clone()),
        }),
        ..listening::State::default()
    };
    core.control.notice(Notice::Listening(Channel::Own, state));
    window.until_tile("talk", "warning").await;
    assert_eq!(window.sections["alerts"], json!([]));

    core.control.notice(Notice::Failed {
        failure: refused,
        channel: Some(Channel::Own),
        turn: None,
    });
    while window.sections["alerts"] == json!([]) {
        window.read().await;
    }
    let alert = &window.sections["alerts"][0];
    assert_eq!(alert["message"]["id"], "stt.failure");
}

impl Core {
    fn keeper(&self) -> Keeper {
        let (keeper, mut keeps) = Keeper::new();
        let control = self.control.clone();
        tokio::spawn(async move {
            while let Some(keep) = keeps.recv().await {
                control.keep(keep);
            }
        });
        keeper
    }
}

async fn shown(keeper: &Keeper, count: i64) -> Result<Arc<Settings>, Failure> {
    let kept = keeper.keep(move |state| state.github_star_prompt.show_count = count);
    tokio::time::timeout(Duration::from_secs(10), kept)
        .await
        .expect("a part is answered while a command waits for it")
}

#[tokio::test(flavor = "multi_thread")]
async fn a_part_saves_while_a_command_waits_for_it_and_nothing_restarts() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let keeper = core.keeper();
    let mut window = core.window().await;
    let revision = window.revision();
    core.runner.0.captions_open.send_replace(false);
    let captions = window
        .send("overlay.set", json!({ "enabled": true }), None)
        .await;
    core.runner.until_called("captions true").await;

    let kept = shown(&keeper, 3).await.unwrap();
    assert_eq!(kept.state.github_star_prompt.show_count, 3);
    let counted = |core: &Core| core.saved()["state"]["github_star_prompt"]["show_count"].clone();
    assert_eq!(counted(&core), 3);
    core.runner.0.captions_open.send_replace(true);
    window.until("finished", &captions).await;
    let same = changes("overlay.translation.enabled", true);
    let told = window.send("settings.apply", same, Some(revision)).await;
    let told = window.until("finished", &told).await;
    assert_eq!(told["operation"]["status"], "noop", "{told}");
    let restarted = |call: &String| call.starts_with("configure") || call.ends_with("service");
    assert!(!core.runner.calls().iter().any(restarted));

    core.control.close().await;
    shown(&keeper, 4).await.unwrap();
    assert_eq!(counted(&core), 4);
}

#[tokio::test(flavor = "multi_thread")]
async fn whoever_reads_the_settings_sees_what_a_part_and_a_command_saved() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let count = || core.settings.borrow().state.github_star_prompt.show_count;
    shown(&core.keeper(), 7).await.unwrap();
    assert_eq!(count(), 7);
    let hidden = changes("overlay.translation.enabled", false);
    core.submit("settings.apply", hidden, "hide").await;
    assert_eq!(count(), 7);
    assert!(!core.settings.borrow().intent.overlay.show_translation);
}

#[tokio::test(flavor = "multi_thread")]
async fn parts_and_commands_save_at_once_without_losing_a_change() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let keeper = core.keeper();
    let mut window = core.window().await;
    let part = tokio::spawn(async move {
        for count in 1..=40 {
            shown(&keeper, count).await.unwrap();
        }
    });
    for round in 0..20 {
        let shows = changes("overlay.translation.enabled", round % 2 == 1);
        window.run("settings.apply", shows).await;
    }
    part.await.unwrap();
    let saved = core.saved();
    assert_eq!(saved["state"]["github_star_prompt"]["show_count"], 40);
    assert_eq!(saved["intent"]["overlay"]["show_translation"], true);
}

impl Core {
    async fn wish(&self, ticket: u64, wish: vrchat::Wish) -> (Vec<Avatar>, bool) {
        let ticket = vrchat::Ticket(ticket);
        self.control.notice(Notice::Wish(ticket, wish));
        for _ in 0..1_000 {
            {
                let mut seen = self.runner.0.avatar.lock().unwrap();
                if let Some(Avatar::Decided(known, applied)) = seen.last().cloned() {
                    assert_eq!(known, ticket.0);
                    seen.pop();
                    return (std::mem::take(&mut seen), applied);
                }
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("{wish:?} was never decided");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_avatar_is_answered_after_it_was_shown_what_became_of_its_wish() {
    use vrchat::Wish;
    let core = Core::start(openrouter(), Some(KEY)).await;
    core.runner.0.avatar.lock().unwrap().clear();
    let last = |seen: &[Avatar]| match seen.last() {
        Some(Avatar::Shows(state)) => *state,
        other => panic!("{other:?}"),
    };
    let (seen, applied) = core.wish(1, Wish::Translation(true)).await;
    assert!(applied && last(&seen).translation, "{seen:?}");
    let (seen, applied) = core.wish(2, Wish::MuteSync(true)).await;
    assert!(applied && last(&seen).mute_sync, "{seen:?}");
    assert_eq!(core.saved()["intent"]["osc"]["vrc_mic_intercept"], true);
    let (seen, applied) = core.wish(3, Wish::MuteSync(true)).await;
    assert!(applied && seen.is_empty(), "{seen:?}");

    core.refuse_saving(true);
    let (seen, applied) = core.wish(4, Wish::ChatboxSource(true)).await;
    core.refuse_saving(false);
    assert!(!applied && seen.is_empty(), "{seen:?}");

    let empty = vrchat::PresetSlot::from_number(3).unwrap();
    let (_, applied) = core.wish(5, Wish::Preset(empty)).await;
    assert!(!applied);

    core.runner.0.capture_open.send_replace(false);
    let mut window = core.window().await;
    let on = json!({ "channel": "self", "enabled": true });
    let talking = window.send("capture.set", on, None).await;
    core.runner.until_called("capture Own true").await;
    let (seen, applied) = core.wish(6, Wish::Captions(true)).await;
    assert!(
        applied && last(&seen).captions && !last(&seen).talk,
        "{seen:?}"
    );
    core.runner.0.capture_open.send_replace(true);
    window.until("finished", &talking).await;

    core.control.close().await;
    let (_, applied) = core.wish(7, Wish::MuteSync(false)).await;
    assert!(!applied);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_command_and_a_preset_leave_what_a_part_kept() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let keeper = core.keeper();
    let mut window = core.window().await;
    let told = core.submit("presets.save", json!({ "slot": 2 }), "a").await;
    assert_eq!(told["status"], "applied", "{told}");
    let target = |code: &str| changes("languages.target", code);
    window.run("settings.apply", target("ja")).await;
    shown(&keeper, 3).await.unwrap();

    core.refuse_saving(true);
    let told = window.run("settings.apply", target("fr")).await;
    core.refuse_saving(false);
    assert_eq!(told["operation"]["status"], "persistence_failed", "{told}");
    let kept = shown(&keeper, 3).await.unwrap();
    assert_eq!(kept.state.github_star_prompt.show_count, 3);
    assert_eq!(kept.intent.languages.target_language, "ja");

    let told = core
        .submit("presets.apply", json!({ "selector": 2 }), "b")
        .await;
    assert_eq!(told["status"], "applied", "{told}");
    let saved = core.saved();
    assert_eq!(saved["intent"]["languages"]["target_language"], "en");
    assert_eq!(saved["state"]["github_star_prompt"]["show_count"], 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_part_moves_the_revision_only_when_python_would() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let keeper = core.keeper();
    let window = core.window().await;
    let seen = window.revision();
    let revision = async || {
        let asked = json!({ "name": "accounts.status", "values": {} });
        core.ask("query", asked).await["result"]["revision"].clone()
    };
    shown(&keeper, 1).await.unwrap();
    let before = revision().await.as_u64().unwrap();
    keeper
        .keep(|state| state.photo.helium_used = 7)
        .await
        .unwrap();
    assert_eq!(core.saved()["state"]["photo"]["helium_used"], 7);
    keeper
        .keep(|state| state.photo.helium_used = 8)
        .await
        .unwrap();
    assert_eq!(revision().await, before);
    shown(&keeper, 2).await.unwrap();
    keeper.keep(|_| {}).await.unwrap();
    assert_eq!(revision().await, before + 1);
    let mut window = window;
    let same = changes("overlay.translation.enabled", false);
    let told = window.send("settings.apply", same, Some(seen)).await;
    let told = window.until("finished", &told).await;
    assert_eq!(told["operation"]["status"], "applied", "{told}");
}

#[tokio::test(flavor = "multi_thread")]
async fn what_cannot_be_saved_is_told_to_the_part_and_changes_nothing() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let keeper = core.keeper();
    core.refuse_saving(true);
    let refused = shown(&keeper, 3).await.unwrap_err();
    core.refuse_saving(false);
    assert_eq!(refused.code, "settings_save_failed");
    let kept = keeper.keep(|_| {}).await.unwrap();
    assert_eq!(kept.state.github_star_prompt.show_count, 0);
}

fn gemma_on_the_cpu() -> Settings {
    let mut settings = openrouter();
    let translation = &mut settings.intent.translation;
    translation.model = puripuly_settings::TranslationModel::ManagedGemma;
    translation.connection = puripuly_settings::Connection::Cpu;
    settings.materialize_translation();
    settings
}

#[tokio::test(flavor = "multi_thread")]
async fn a_probe_never_starts_gemma() {
    let core = Core::start(gemma_on_the_cpu(), Some(KEY)).await;
    core.runner.calls();
    let asked = json!({ "channel": "self" });
    let told = core
        .submit("translation.probe", asked.clone(), "early")
        .await;
    assert_eq!(told["status"], "action_required", "{told}");
    let reason = "translation_preparation_required";
    assert!(told.to_string().contains(reason), "{told}");
    assert_eq!(core.runner.calls(), Vec::<String>::new());

    let selection = Some(gemma::Selection::cpu());
    core.control.notice(Notice::Gemma(Arc::new(gemma::Status {
        stage: gemma::Stage::Ready,
        selection: selection.clone(),
        serves: selection,
        ..gemma::Status::default()
    })));
    let told = core.submit("translation.probe", asked, "ready").await;
    assert_eq!(told["status"], "applied", "{told}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_probe_tells_nothing_about_a_service_that_was_replaced() {
    let mut settings = openrouter();
    settings.intent.languages.secondary_target_language = "ja".into();
    let core = Core::start(settings, Some(KEY)).await;
    core.runner.0.probe_open.send_replace(false);
    let asked = core.submit("translation.probe", json!({ "channel": "self" }), "probe");
    let replaces = async {
        core.runner.until_called("probe en").await;
        let key = json!({ "name": "openrouter_api_key", "value": OTHER_KEY });
        core.submit("secrets.set", key, "key").await;
        core.runner.0.probe_open.send_replace(true);
    };
    let (told, ()) = tokio::join!(asked, replaces);
    assert_eq!(told["status"], "failed", "{told}");
    assert_eq!(told["translation_result"], "stale");
    assert_eq!(told["error"]["code"], "stale_provider_completion");
    let results: Vec<_> = told["target_results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|result| &result["translation_result"])
        .collect();
    assert_eq!(results, ["stale", "not_started"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn translation_is_on_only_once_gemma_runs() {
    let core = Core::start(gemma_on_the_cpu(), Some(KEY)).await;
    let mut window = core.window().await;
    let on = json!({ "enabled": true });
    core.runner.0.model_open.send_replace(false);
    let starting = window.send("translation.set", on.clone(), None).await;
    window.until_tile("translation", "starting").await;
    let changed = window
        .run("settings.apply", changes("languages.target", "ja"))
        .await;
    assert_eq!(changed["operation"]["status"], "applied", "{changed}");
    assert_eq!(
        window.sections["dashboard"]["translation"]["state"],
        "starting"
    );

    *core.runner.0.model_failure.lock().unwrap() = Some(failure("runtime_missing"));
    core.runner.0.model_open.send_replace(true);
    let failed = window.until("finished", &starting).await;
    assert_eq!(failed["operation"]["status"], "failed", "{failed}");
    assert_eq!(
        core.runner.calls().last().unwrap(),
        "configure translating=false"
    );
    window.until_tile("translation", "off").await;

    let done = window.run("translation.set", on.clone()).await;
    assert_eq!(done["operation"]["status"], "applied", "{done}");
    window.until_tile("translation", "on").await;

    core.runner.0.model_open.send_replace(false);
    let starting = window.send("translation.set", on, None).await;
    window.until_tile("translation", "starting").await;
    let off = json!({ "enabled": false });
    let off = window.send("translation.set", off, None).await;
    let [starting, off] = window.both([&starting, &off]).await;
    assert_eq!(starting["status"], "cancelled");
    assert_eq!(off["status"], "applied");
    window.until_tile("translation", "off").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_change_that_makes_gemma_start_over_leaves_translation_on() {
    let core = Core::start(gemma_on_the_cpu(), Some(KEY)).await;
    let mut window = core.window().await;
    core.runner.0.model_open.send_replace(false);
    let on = json!({ "enabled": true });
    let starting = window.send("translation.set", on, None).await;
    window.until_tile("translation", "starting").await;
    core.runner.until_called("prepare gemma true").await;
    core.runner.calls();
    let replaced = failure("model_assets.cancelled").with("reason", "superseded");
    *core.runner.0.model_failure.lock().unwrap() = Some(replaced);
    core.runner.0.model_open.send_replace(true);
    let done = window.until("finished", &starting).await;
    assert_eq!(done["operation"]["status"], "applied", "{done}");
    assert_eq!(core.runner.calls(), ["prepare gemma true"]);
    window.until_tile("translation", "on").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cancelled_preparation_of_gemma_is_no_failure() {
    let core = Core::start(gemma_on_the_cpu(), Some(KEY)).await;
    core.runner.0.model_open.send_replace(false);
    let asked = json!({ "name": "gemma.prepare", "values": {}, "request_id": "early" });
    let accepted = core.ask("submit", asked).await["result"].clone();
    core.runner.until_called("prepare gemma true").await;
    let operation = json!({ "operation_id": accepted["operation_id"] });
    let told = core.ask("cancel", operation).await["result"].clone();
    assert_eq!(told["status"], "cancelled", "{told}");
    assert!(told.get("cancellation").is_none(), "{told}");
    core.runner.0.model_open.send_replace(true);
    *core.runner.0.model_failure.lock().unwrap() = Some(failure("model_assets.cancelled"));
    let told = core.submit("gemma.prepare", json!({}), "prepare").await;
    assert_eq!(told["status"], "cancelled", "{told}");
    let window = core.window().await;
    assert_eq!(window.sections["alerts"], json!([]));
}

struct Someone(Arc<ManagedIdentity>);

impl Installation for Someone {
    fn identity<'a>(&'a self, _: &'a url::Url) -> Answering<'a, Arc<ManagedIdentity>> {
        Box::pin(std::future::ready(Ok(self.0.clone())))
    }
}

type Asked = Arc<Mutex<Vec<String>>>;

fn service_says(path: &str, call: &(&str, Value), asked: usize) -> (&'static str, String) {
    let json = "application/json";
    match path {
        "/v1/puri/token" => {
            let token = json!({
                "access_token": "synthetic",
                "token_type": "Bearer",
                "expires_in": 3600,
                "expires_at": "2100-01-01T00:00:00Z",
            });
            (json, token.to_string())
        }
        "/v1/classify" => {
            let chosen = |name, choice| json!({ "name": name, "type": "choice", "choice": choice });
            let answers = [chosen("route", "work"), chosen("effort", "low")];
            (json, json!({ "answers": answers }).to_string())
        }
        "/v1/respond" => {
            let output = match asked {
                0 => json!({
                    "type": "function_call",
                    "status": "completed",
                    "call_id": "call_1",
                    "name": call.0,
                    "arguments": call.1.to_string(),
                }),
                _ => json!({
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "Enter the key." }],
                }),
            };
            let response = json!({ "status": "completed", "output": [output] });
            let event = json!({ "type": "completed", "response": response });
            ("text/event-stream", format!("data: {event}\n\n"))
        }
        path => panic!("{path}"),
    }
}

async fn relay_that_offers_a_key_card() -> Option<Relay> {
    let card = json!({ "view": "provider_setup", "provider": "deepgram" });
    relay_that_calls("open_app", card).await.0
}

async fn relay_that_calls(name: &'static str, arguments: Value) -> (Option<Relay>, Asked) {
    let folder = tempfile::tempdir().unwrap();
    let store = SecretStore::with_backend(Backend::EncryptedFile {
        path: folder.path().join("secrets.json"),
        passphrase: Secret::from("synthetic".to_owned()),
    });
    let identity = store.create_identity(SavedIdentity::default()).await;
    let someone = Someone(Arc::new(identity.unwrap()));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let asked = Asked::default();
    let (kept, call) = (asked.clone(), Arc::new((name, arguments)));
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let (asked, call) = (kept.clone(), call.clone());
            tokio::spawn(async move {
                let mut stream = BufReader::new(stream);
                loop {
                    let (mut path, mut length) = (String::new(), 0);
                    loop {
                        let mut line = String::new();
                        if stream.read_line(&mut line).await.unwrap_or(0) == 0 {
                            return;
                        }
                        let line = line.trim_end().to_ascii_lowercase();
                        if line.is_empty() {
                            break;
                        }
                        if path.is_empty() {
                            path = line.split(' ').nth(1).unwrap().to_owned();
                        }
                        if let Some(size) = line.strip_prefix("content-length: ") {
                            length = size.parse().unwrap();
                        }
                    }
                    let mut body = vec![0; length];
                    stream.read_exact(&mut body).await.unwrap();
                    let before = {
                        let mut asked = asked.lock().unwrap();
                        if path == "/v1/respond" {
                            asked.push(String::from_utf8(body).unwrap());
                        }
                        asked.len().saturating_sub(1)
                    };
                    let (media, body) = service_says(&path, &call, before);
                    let length = body.len();
                    let head = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: {media}\r\ncontent-length: {length}\r\n\r\n"
                    );
                    let said = [head, body].concat();
                    stream.write_all(said.as_bytes()).await.unwrap();
                }
            });
        }
    });
    let http = translation::HttpClients::new();
    let access = Access::new(http, Arc::new(someone), origin.clone(), true);
    (
        Relay::new(access, &format!("{origin}/v1/respond"), true),
        asked,
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn puri_is_told_whether_anyone_sees_the_report() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let report = json!({ "action": "report", "summary": "It is broken." });
    let (relay, asked) = relay_that_calls("manage_proposal", report).await;
    core.chat(relay);
    let mut window = core.window().await;
    let hello = json!({ "text": "hello" });
    let seen = || {
        let asked = asked.lock().unwrap();
        let seen = |seen: bool| format!(r#"\"displayed\":{seen}"#);
        [true, false].map(|value| asked.last().unwrap().contains(&seen(value)))
    };
    window.run("chat.send", hello.clone()).await;
    window.run("chat.send", hello.clone()).await;
    assert_eq!(seen(), [false, true]);
    window
        .say(json!({ "type": "watch", "feeds": ["chat"] }))
        .await;
    window.run("chat.send", hello).await;
    assert_eq!(seen(), [true, true]);
}

#[tokio::test(flavor = "multi_thread")]
async fn puri_hears_of_each_checked_key_once_and_of_none_whose_turn_is_over() {
    let core = Core::start(openrouter(), Some(KEY)).await;
    let puri = core.chat(relay_that_offers_a_key_card().await);
    let mut window = core.window().await;
    let hello = json!({ "text": "hello" });
    window.run("chat.send", hello.clone()).await;
    let card = || match &puri.watch().borrow().state.cards[..] {
        [puripuly_messages::ChatCard::KeyEntry(card)] => card.clone(),
        cards => panic!("{cards:?}"),
    };
    let heard = async |result: &str| {
        let archive = puri.archive().await;
        let told = archive.iter().map(Value::to_string);
        told.filter(|told| told.contains(&format!("key_verification provider=deepgram {result}")))
            .count()
    };
    let entered = json!({ "card": card().id, "value": "a-key" });

    *core.runner.0.key_works.lock().unwrap() = false;
    let told = window.run("chat.enter_key", entered.clone()).await;
    assert_eq!(told["operation"]["code"], "verification_failed", "{told}");
    assert!(card().failed);
    assert_eq!(heard("result=failed").await, 1);

    *core.runner.0.key_works.lock().unwrap() = true;
    core.runner.0.key_open.send_replace(false);
    core.runner.calls();
    let sent = window.send("chat.enter_key", entered, None).await;
    core.runner.until_called("verify").await;
    window.run("chat.send", hello).await;
    core.runner.0.key_open.send_replace(true);
    window.until("finished", &sent).await;
    assert_eq!(heard("result=success").await, 0);

    let settings = json!({ "credential": "deepgram_api_key", "value": "another-key" });
    *core.runner.0.key_works.lock().unwrap() = false;
    window.run("credentials.set", settings.clone()).await;
    assert_eq!(heard("result=failed").await, 2);
    *core.runner.0.key_works.lock().unwrap() = true;
    window.run("credentials.set", settings).await;
    assert_eq!(heard("result=success").await, 1);
}
