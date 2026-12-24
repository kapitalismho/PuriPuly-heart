use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use puripuly_audio::program::Program;
use puripuly_audio::{loopback, microphone};
use puripuly_base::speech::LanguageRun;
use puripuly_base::{
    Channel, Failure, FailureCategory, Origin, Target, TargetState, Text, Time, Turn, TurnId,
    TurnPhase,
};
use puripuly_captions as captions;
use puripuly_control::{
    Configuration, Configured, Control, DictionaryAction, Heard, KeyCheck, LineSubmission,
    ModelAction, Notice, Opening, Part, Recognized, Runtime, Trial,
};
use puripuly_gemma as gemma;
use puripuly_host::{Claim, Host, HostConfig, Launch};
use puripuly_listening as listening;
use puripuly_local as local;
use puripuly_models::Package;
use puripuly_readings as readings;
use puripuly_secrets::{Backend, Secret, SecretStore};
use puripuly_settings::Settings;
use puripuly_translation as translation;
use puripuly_vrchat as vrchat;
use serde_json::{Map, Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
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
    model_open: watch::Sender<bool>,
    model_failure: Mutex<Option<Failure>>,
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
            model_open: watch::channel(true).0,
            model_failure: Mutex::default(),
        }))
    }

    fn note(&self, call: impl Into<String>) {
        self.0.calls.lock().unwrap().push(call.into());
    }

    fn calls(&self) -> Vec<String> {
        std::mem::take(&mut self.0.calls.lock().unwrap())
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
            running: on,
            visible: on,
            effective: on.then_some(captions::Target::SteamVr),
            ..captions::Status::default()
        }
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

    async fn use_service(
        &self,
        service: Option<translation::ServiceConfig>,
    ) -> Result<(), Failure> {
        self.note(if service.is_some() {
            "service"
        } else {
            "no service"
        });
        let mut open = self.0.service_open.subscribe();
        let _ = open.wait_for(|open| *open).await;
        *self.0.service.lock().unwrap() = service;
        Ok(())
    }

    async fn probe(&self, request: translation::Request) -> Result<translation::Answer, Failure> {
        if &*request.target_language == "fr" {
            return Err(failure("refused"));
        }
        Ok(translation::Answer { text: "ok".into() })
    }

    async fn verify(&self, _: KeyCheck, _: translation::Secret) -> Result<(), Failure> {
        self.note("verify");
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

    async fn look_for_gpus(&self) -> local::Status {
        self.note("look for gpus");
        self.0.gpus.lock().unwrap().clone()
    }

    async fn restart_gpu(&self) -> local::Status {
        self.note("restart gpu");
        self.0.gpus.lock().unwrap().clone()
    }

    async fn gemma_adapters(&self) -> Vec<gemma::Adapter> {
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

    fn show_avatar(&self, _: vrchat::AvatarState) {}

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

    async fn close(&self, part: Part) -> Result<(), Failure> {
        self.note(format!("close {}", part.as_str()));
        Ok(())
    }
}

struct Core {
    control: Control<Runner>,
    runner: Runner,
    host: Host,
    folder: tempfile::TempDir,
    pipe: String,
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
        let claim = claim(folder.path()).await;
        let extensions = folder.path().join("extensions");
        let opening = Opening::of(&claim, settings, false, store, extensions);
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
        }
    }

    fn settings_file(&self) -> std::path::PathBuf {
        self.folder.path().join("settings.json")
    }

    async fn until_recognized_by(&self, provider: &str) {
        for _ in 0..400 {
            if self.saved()["intent"]["stt"]["provider"] == provider {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("{} still recognizes", self.saved()["intent"]["stt"]);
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
        let mut window = Window {
            pipe: BufReader::new(connect(&self.pipe).await),
            sections: Map::new(),
            operations: Map::new(),
            conversation: Map::new(),
            messages: Vec::new(),
        };
        window
            .say(json!({
                "type": "hello", "protocol": 2, "attend": false,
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

const CLIENT_ANSWERS: [&str; 58] = [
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
    "accounts.sign_in rejected unavailable",
    "accounts.cancel_sign_in noop -",
    "accounts.sign_out rejected unavailable",
    "accounts.refresh applied -",
    "extensions.reload applied -",
    "photo.test_coordinates rejected unavailable",
    "photo.refresh applied -",
    "audio.retry rejected no_faulted_process_capture",
    "audio.refresh_devices applied -",
    "osc.retry applied -",
    "direct_link.start rejected unavailable",
    "direct_link.stop rejected unavailable",
    "direct_link.leave rejected unavailable",
    "direct_link.invite rejected unavailable",
    "direct_link.join rejected unavailable",
    "chat.send rejected unavailable",
    "chat.cancel applied -",
    "chat.reset applied -",
    "chat.confirm rejected unavailable",
    "chat.dismiss rejected stale_card",
    "chat.enter_key rejected unavailable",
    "chat.send_report rejected unavailable",
    "chat.open_setup rejected unavailable",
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
    "accounts.managed.refresh rejected unavailable",
    "app.stop applied -",
    "audio.diagnose action_required -",
    "audio.retry rejected no_faulted_process_capture",
    "audio.target.set rejected invalid_arguments",
    "audio.test applied -",
    "auth.login rejected unavailable",
    "auth.logout rejected unavailable",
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
    "photo.test_coordinates rejected unavailable",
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
    let shown = loop {
        let message = window.read().await;
        let put = &message["collections"]["conversation"]["put"];
        if let Some(entry) = put.as_array().and_then(|put| put.first()) {
            break entry.clone();
        }
    };
    assert_eq!(shown["id"], "self:4");
    assert_eq!(shown["origin"]["id"], "source.you");
    assert_eq!(shown["translations"][0]["text"], "Hello");
    assert_eq!(shown["time"].as_str().unwrap().len(), 5);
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
            "close listening",
            "close typing",
            "close captions",
            "close readings",
            "close conversation",
            "close translation",
            "close models",
            "close vrchat",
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
        line(5, true, &[ready()], TurnPhase::Complete),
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
    let live = &window.sections["live"]["self"];
    assert_eq!(live["status"], "cancelled");
    assert_eq!(live["translations"], json!([]));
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
        runs_cuda: false,
    });
    let status = local::Status {
        gpus: Some(Arc::from(gpus)),
        ..core.runner.0.gpus.lock().unwrap().clone()
    };
    core.control.notice(Notice::Gpu(status));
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
    for _ in 0..400 {
        if language(&core.saved()) == language(&first) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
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
    let hears = async {
        core.runner.until_called("measure Own true").await;
        core.runner.until_called("measure Peer true").await;
        core.control
            .notice(Notice::Loopback(loopback::Captured::Output {
                name: "Speakers".to_owned(),
                fallback: true,
            }));
        core.control
            .notice(Notice::Level(Channel::Peer, heard(0.5)));
        core.control
            .notice(Notice::Level(Channel::Own, heard(0.25)));
    };
    let (started, ()) = tokio::join!(asked, hears);
    assert_eq!(started["status"], "applied", "{started}");
    let told = &started["audio_test"];
    assert_eq!(told["channels"]["peer"]["meter_level"], 0.5);
    assert_eq!(told["restore_capture"], json!(["self"]));
    let speakers = json!({
        "kind": "output_device", "name": "Speakers", "default_fallback": true,
    });
    assert_eq!(told["channels"]["peer"]["device"], speakers);
    assert_eq!(core.runner.calls()[0], "capture Own false");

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
    assert_eq!(calls.first().unwrap(), "capture Own false");
    assert_eq!(calls.last().unwrap(), "capture Own true");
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
        runs_cuda: false,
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
    core.control.notice(Notice::Gpu(local::Status {
        failure: Some(local::Trouble::new("load_failed")),
        ..healthy
    }));
    let shown = |window: &Window| {
        let notices = window.sections["notices"].as_array().unwrap().clone();
        notices.into_iter().find(|notice| notice["id"] == "gpu")
    };
    while shown(&window).is_none_or(|notice| notice["action"].is_null()) {
        window.read().await;
    }
    let notice = shown(&window).unwrap();
    assert_eq!(notice["action"]["id"], "restart");
    let calls = core.runner.calls();
    assert!(!calls.contains(&"restart gpu".to_owned()), "{calls:?}");
    window.run("gpu.act", again).await;
    assert_eq!(core.runner.calls(), ["restart gpu"]);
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
