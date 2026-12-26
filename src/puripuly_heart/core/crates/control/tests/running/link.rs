use puripuly_link::{Participant, Presence, Route, Speech, Status};

use super::*;

fn sharing(enabled: bool) -> Settings {
    let mut settings = Settings::default();
    settings.intent.peer_sharing.enabled = enabled;
    settings.state.peer_sharing.notice_version = 1;
    settings
}

fn person(number: u32) -> Participant {
    Participant {
        number,
        name: Some(Arc::from(format!("person {number}"))),
        presence: Presence::Connected,
        color: Some(2),
    }
}

fn status(people: &[u32]) -> Status {
    Status {
        active: true,
        manual: false,
        route: Route::Direct,
        outgoing_ready: true,
        participants: people.iter().copied().map(person).collect(),
        fallback_reason: None,
    }
}

fn speech(number: u32, original: u64, translated: bool, text: &str) -> Notice {
    Notice::LinkSpeech(Speech {
        number,
        original,
        translated,
        text: Arc::from(text),
    })
}

impl Core {
    fn link_is(&self, status: Status) {
        *self.runner.0.link.lock().unwrap() = status;
        self.control.notice(Notice::LinkMoved);
    }

    fn orders(&self) -> Vec<String> {
        self.runner.0.link_orders.lock().unwrap().clone()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn direct_link_starts_only_with_an_accepted_notice_that_was_saved() {
    let core = Core::start(Settings::default(), None).await;
    let mut window = core.window().await;
    let asked = window.run("direct_link.start", json!({})).await["operation"].clone();
    assert_eq!(asked["status"], "action_required", "{asked}");
    assert_eq!(asked["code"], "consent_required");
    assert_eq!(
        asked["needs"],
        json!({ "kind": "consent", "id": "direct_link" })
    );
    for name in ["direct_link.invite", "direct_link.leave"] {
        let refused = window.run(name, json!({})).await["operation"].clone();
        assert_eq!(refused["code"], "direct_link_failed", "{name}: {refused}");
    }
    let accepting = json!({ "accept_notice": true });
    core.refuse_saving(true);
    let lost = window.run("direct_link.start", accepting.clone()).await["operation"].clone();
    core.refuse_saving(false);
    assert_eq!(lost["status"], "failed", "{lost}");
    assert_eq!(lost["message"]["id"], "direct_link.error");
    assert!(core.orders().is_empty());
    let done = window.run("direct_link.start", accepting).await["operation"].clone();
    assert_eq!(done["status"], "applied", "{done}");
    assert_eq!(window.sections["direct_link"]["mode"], "auto");
    assert_eq!(core.orders(), ["start"]);
    let saved = core.saved();
    assert_eq!(saved["intent"]["peer_sharing"]["enabled"], true);
    assert_eq!(saved["state"]["peer_sharing"]["notice_version"], 1);
    window
        .until_section("direct_link", "/notice_accepted", true.into())
        .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn stopping_reaches_the_link_even_when_it_cannot_be_remembered() {
    let core = Core::start(sharing(true), None).await;
    let mut window = core.window().await;
    core.refuse_saving(true);
    let lost = window.run("direct_link.stop", json!({})).await["operation"].clone();
    core.refuse_saving(false);
    assert_eq!(lost["code"], "direct_link_failed", "{lost}");
    assert_eq!(core.orders(), ["start", "stop"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_start_and_a_stop_reach_the_link_as_they_were_given_and_saved() {
    let core = Core::start(sharing(false), None).await;
    let mut window = core.window().await;
    core.runner.0.link_open.send_replace(false);
    let mut asked = Vec::new();
    for place in 0..12 {
        let name = ["direct_link.start", "direct_link.stop"][place % 2];
        asked.push(window.send(name, json!({}), None).await);
    }
    until(|| core.orders().len() == asked.len()).await;
    assert_eq!(core.orders(), ["start", "stop"].repeat(6));
    let typing = window.run("languages.swap", json!({ "channel": "self" }));
    assert_eq!(typing.await["operation"]["status"], "applied");
    core.runner.0.link_open.send_replace(true);
    while !asked.is_empty() {
        let message = window.read().await;
        if message["type"] == "finished" {
            asked.retain(|id| message["id"] != *id);
        }
    }
    assert_eq!(core.saved()["intent"]["peer_sharing"]["enabled"], false);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_invitation_is_handed_out_and_a_wrong_one_is_refused() {
    let core = Core::start(sharing(false), None).await;
    let mut window = core.window().await;
    let invited = window.run("direct_link.invite", json!({})).await;
    assert_eq!(invited["result"], json!({ "invitation": "PURI-one" }));
    assert_eq!(
        invited["operation"]["message"]["id"],
        "direct_link.invite.copied"
    );
    for (invitation, status) in [("PURI-one", "applied"), ("else", "rejected")] {
        let given = json!({ "invitation": invitation });
        let joined = window.run("direct_link.join", given).await["operation"].clone();
        assert_eq!(joined["status"], status, "{joined}");
        if status == "rejected" {
            assert_eq!(joined["code"], "invalid_invitation");
            assert_eq!(joined["message"]["id"], "direct_link.invite.invalid");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_launch_resumes_direct_link_only_when_it_was_on_and_agreed() {
    let core = Core::start(sharing(true), None).await;
    until(|| core.orders() == ["start"]).await;
    let mut settings = sharing(true);
    settings.state.peer_sharing.notice_version = 0;
    let core = Core::start(settings, None).await;
    let mut window = core.window().await;
    window.run("direct_link.stop", json!({})).await;
    assert_eq!(core.orders(), ["stop"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_last_words_of_everyone_connected_are_shown() {
    let core = Core::start(sharing(false), None).await;
    let mut window = core.window().await;
    window
        .say(json!({ "type": "watch", "feeds": ["conversation"] }))
        .await;
    while !window.sections.contains_key("live") {
        window.read().await;
    }
    core.link_is(status(&[1, 2]));
    for notice in [
        speech(1, 40, false, "one"),
        speech(2, 41, false, "two"),
        speech(1, 40, true, "uno"),
    ] {
        core.control.notice(notice);
    }
    let shown = json!([
        { "number": 2, "turn": "41", "kind": "original", "text": "two" },
        { "number": 1, "turn": "40", "kind": "translation", "text": "uno" },
    ]);
    window.until_section("live", "/direct_link", shown).await;
    window
        .until_section("dashboard", "/direct_link_active", true.into())
        .await;
    assert_eq!(window.sections["direct_link"]["mode"], "auto");
    core.link_is(status(&[2]));
    let left = json!([{ "number": 2, "turn": "41", "kind": "original", "text": "two" }]);
    window.until_section("live", "/direct_link", left).await;
}
