use puripuly_messages::ChatCard;
use puripuly_puri::Puri;
use puripuly_secrets::Secret;
use serde_json::{Value, json};

use super::{Core, Window, openrouter, relay_that_offers_a_key_card, secrets};

const NAME: &str = "deepgram_api_key";
const FIRST: &str = "first-key";
const NEW: &str = "new-key";
const NEWER: &str = "newer-key";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    Settings,
    Puri,
}

struct Scene {
    core: Core,
    window: Window,
    puri: Puri,
    from: Way,
}

impl Scene {
    async fn new(from: Way) -> Self {
        let core = Core::start(openrouter(), None).await;
        let puri = core.chat(relay_that_offers_a_key_card().await);
        let window = core.window().await;
        let mut scene = Self {
            core,
            window,
            puri,
            from,
        };
        let first = scene.enter(Way::Settings, FIRST).await;
        assert_eq!(scene.answer(&first).await, ("applied".into(), Value::Null));
        let hello = json!({ "text": "hello" });
        scene.window.run("chat.send", hello).await;
        scene.core.runner.calls();
        scene
    }

    fn card(&self) -> (String, bool) {
        match &self.puri.watch().borrow().state.cards[..] {
            [ChatCard::KeyEntry(card)] => (card.id.clone(), card.failed),
            cards => panic!("{cards:?}"),
        }
    }

    async fn enter(&mut self, from: Way, key: &str) -> String {
        let (name, given) = match from {
            Way::Settings => (
                "credentials.set",
                json!({ "credential": NAME, "value": key }),
            ),
            Way::Puri => (
                "chat.enter_key",
                json!({ "card": self.card().0, "value": key }),
            ),
        };
        self.window.send(name, given, None).await
    }

    async fn entered_and_checked(&mut self) -> String {
        self.core.runner.0.key_open.send_replace(false);
        let sent = self.enter(self.from, NEW).await;
        self.core.runner.until_called("verify").await;
        assert_eq!(self.stored().await.as_deref(), Some(FIRST));
        self.shows("verifying").await;
        assert_eq!(self.proof(), json!("deepgram_api_key"));
        sent
    }

    fn checks_end(&self, works: bool) {
        *self.core.runner.0.key_works.lock().unwrap() = works;
        self.core.runner.0.key_open.send_replace(true);
    }

    async fn answer(&mut self, sent: &str) -> (String, Value) {
        let told = self.window.until("finished", sent).await;
        let status = told["operation"]["status"].as_str().unwrap().to_owned();
        (status, told["operation"]["code"].clone())
    }

    async fn stored(&self) -> Option<String> {
        let held = secrets(self.core.folder.path()).get(NAME).await.unwrap();
        held.map(|key| key.expose().to_owned())
    }

    fn proof(&self) -> Value {
        let saved = self.core.saved();
        saved["state"]["provider_verification"]["deepgram"]["secret_key"].clone()
    }

    async fn shows(&mut self, state: &str) {
        loop {
            let entries = self.window.sections["credentials"]["entries"].as_array();
            let entry = entries.unwrap().iter().find(|entry| entry["id"] == NAME);
            if entry.unwrap()["verification"] == state {
                return;
            }
            self.window.read().await;
        }
    }

    async fn heard(&self, result: &str) -> usize {
        let line = format!("key_verification provider=deepgram result={result}");
        let archive = self.puri.archive().await;
        let told = archive.iter().map(Value::to_string);
        told.filter(|told| told.contains(&line)).count()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_key_replaces_a_working_one_after_its_check() {
    for from in [Way::Settings, Way::Puri] {
        let mut scene = Scene::new(from).await;
        let heard = usize::from(from == Way::Puri);
        let sent = scene.entered_and_checked().await;
        let setting = super::changes("overlay.translation.enabled", false);
        let other = scene.window.run("settings.apply", setting).await;
        assert_eq!(other["operation"]["status"], "applied", "{other}");
        scene.checks_end(true);
        assert_eq!(scene.answer(&sent).await, ("applied".into(), Value::Null));
        assert_eq!(scene.stored().await.as_deref(), Some(NEW), "{from:?}");
        assert_eq!(scene.proof(), json!(NAME));
        scene.shows("verified").await;
        assert_eq!(scene.heard("success").await, heard, "{from:?}");
        let checks = scene.core.runner.calls();
        let checks = checks.iter().filter(|call| *call == "verify").count();
        assert_eq!(checks, 1, "{from:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_key_that_fails_its_check_leaves_the_working_one() {
    for from in [Way::Settings, Way::Puri] {
        let mut scene = Scene::new(from).await;
        let heard = usize::from(from == Way::Puri);
        let sent = scene.entered_and_checked().await;
        scene.checks_end(false);
        let failed = ("failed".to_owned(), json!("verification_failed"));
        assert_eq!(scene.answer(&sent).await, failed, "{from:?}");
        assert_eq!(scene.stored().await.as_deref(), Some(FIRST));
        assert_eq!(scene.proof(), json!(NAME));
        scene.shows("verified").await;
        assert_eq!(scene.heard("failed").await, heard, "{from:?}");
        assert_eq!(scene.card().1, from == Way::Puri);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_newer_key_ends_the_check_of_the_one_before() {
    for (from, newer) in [
        (Way::Settings, Way::Settings),
        (Way::Settings, Way::Puri),
        (Way::Puri, Way::Settings),
    ] {
        let mut scene = Scene::new(from).await;
        let sent = scene.entered_and_checked().await;
        scene.core.runner.calls();
        let heard = usize::from(from == Way::Puri || newer == Way::Puri);
        let newer = scene.enter(newer, NEWER).await;
        let replaced = ("cancelled".to_owned(), json!("replaced"));
        assert_eq!(scene.answer(&sent).await, replaced, "{from:?}");
        assert_eq!(scene.stored().await.as_deref(), Some(FIRST));
        scene.core.runner.until_called("verify").await;
        scene.shows("verifying").await;
        scene.checks_end(true);
        assert_eq!(scene.answer(&newer).await, ("applied".into(), Value::Null));
        assert_eq!(scene.stored().await.as_deref(), Some(NEWER), "{from:?}");
        assert_eq!(scene.heard("success").await, heard, "{from:?}");
        assert_eq!(scene.heard("failed").await, 0, "{from:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn removing_the_saved_key_ends_the_check_of_the_new_one() {
    for from in [Way::Settings, Way::Puri] {
        let mut scene = Scene::new(from).await;
        let sent = scene.entered_and_checked().await;
        let gone = json!({ "credential": NAME });
        let cleared = scene.window.send("credentials.clear", gone, None).await;
        let replaced = ("cancelled".to_owned(), json!("replaced"));
        assert_eq!(scene.answer(&sent).await, replaced, "{from:?}");
        assert_eq!(scene.answer(&cleared).await.0, "applied", "{from:?}");
        scene.checks_end(true);
        assert_eq!(scene.stored().await, None, "{from:?}");
        assert_eq!(scene.proof(), Value::Null);
        scene.shows("unverified").await;
        assert_eq!(scene.heard("success").await, 0, "{from:?}");
        assert!(!scene.card().1);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_key_saved_by_another_program_outlives_the_check() {
    for from in [Way::Settings, Way::Puri] {
        let mut scene = Scene::new(from).await;
        let sent = scene.entered_and_checked().await;
        let store = secrets(scene.core.folder.path());
        store
            .set(NAME, Secret::from(NEWER.to_owned()))
            .await
            .unwrap();
        scene.checks_end(true);
        let replaced = ("cancelled".to_owned(), json!("replaced"));
        assert_eq!(scene.answer(&sent).await, replaced, "{from:?}");
        assert_eq!(scene.stored().await.as_deref(), Some(NEWER), "{from:?}");
        assert_eq!(scene.heard("success").await, 0, "{from:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_checked_key_that_cannot_be_saved_leaves_everything_as_it_was() {
    for from in [Way::Settings, Way::Puri] {
        let mut scene = Scene::new(from).await;
        scene.checks_end(false);
        let old = json!({ "credential": NAME });
        scene.window.run("credentials.verify", old).await;
        scene.shows("failed").await;
        scene.core.runner.calls();
        scene.core.runner.0.key_open.send_replace(false);
        let sent = scene.enter(from, NEW).await;
        scene.core.runner.until_called("verify").await;
        scene.shows("verifying").await;
        scene.core.refuse_saving(true);
        scene.checks_end(true);
        let ended = scene.answer(&sent).await;
        scene.core.refuse_saving(false);
        assert_ne!(ended.0, "applied", "{from:?}");
        if from == Way::Settings {
            assert_eq!(ended.0, "persistence_failed");
        }
        assert_eq!(scene.stored().await.as_deref(), Some(FIRST), "{from:?}");
        scene.shows("failed").await;
        assert_eq!(scene.heard("success").await, 0, "{from:?}");
        assert_eq!(scene.card().1, from == Way::Puri, "{from:?}");
    }
}
