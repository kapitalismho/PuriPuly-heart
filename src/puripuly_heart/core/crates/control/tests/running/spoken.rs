use puripuly_settings::{CaptureTarget, ProcessTarget};
use puripuly_voice::{
    Control as Switch, Done, Goal, Happened, LastCommand, LastDecision, Omission, Plan, Receipt,
    Report, Switches, Turn, Wanted,
};
use uuid::Uuid;

use super::*;

const SESSION: Uuid = Uuid::from_u128(7);

fn turn(number: u64) -> Turn {
    Turn {
        session: SESSION,
        epoch: 3,
        number,
    }
}

fn talk(on: bool) -> Goal {
    Goal::Switch(Switch::Talk, on)
}

fn captions(on: bool) -> Goal {
    Goal::Switch(Switch::Captions, on)
}

fn consented() -> Settings {
    let mut settings = openrouter();
    settings.intent.overlay.target = puripuly_settings::OverlayTarget::Desktop;
    settings.state.peer_translation.eula_accepted = true;
    settings
}

impl Core {
    fn begin(&self, number: u64) {
        let began = Report::Began(turn(number));
        self.control.notice(Notice::Command(began));
    }

    fn say(&self, number: u64, goals: &[Goal], omissions: &[Omission]) {
        let wanted = Wanted {
            goals: goals.to_vec(),
            omissions: omissions.to_vec(),
        };
        let turn = turn(number);
        let run = Report::Run(Plan { turn, wanted });
        self.control.notice(Notice::Command(run));
    }

    async fn receipt(&self, number: u64) -> Receipt {
        for _ in 0..2_000 {
            let receipts = self.runner.0.receipts.lock().unwrap().clone();
            let mut told = receipts.iter().filter(|(told, _)| *told == turn(number));
            if let Some((_, receipt)) = told.next() {
                assert!(told.next().is_none(), "a turn was answered twice");
                return receipt.clone();
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("turn {number} was never answered");
    }

    async fn last_execution(&self) -> Value {
        let asked = json!({ "name": "voice_input.status", "values": {} });
        let answer = self.ask("query", asked).await;
        answer["result"]["last_execution"].clone()
    }

    async fn execution(&self) -> String {
        let last = self.last_execution().await;
        last["operation_id"].as_str().unwrap().to_owned()
    }

    async fn carried_out(&self, number: u64, goals: &[Goal], omissions: &[Omission]) -> Value {
        self.begin(number);
        self.say(number, goals, omissions);
        self.receipt(number).await;
        let wait = json!({ "operation_id": self.execution().await, "timeout": 5 });
        self.ask("wait", wait).await["result"].clone()
    }
}

fn controls(goal: &Value, of: &str) -> Vec<(String, Value)> {
    let controls = goal["controls"].as_object().unwrap();
    controls
        .iter()
        .map(|(name, state)| (name.clone(), state[of].clone()))
        .collect()
}

fn each(states: [(&str, Value); 4]) -> Vec<(String, Value)> {
    let mut states: Vec<_> = states
        .into_iter()
        .map(|(name, state)| (name.to_owned(), state))
        .collect();
    states.sort_by(|(one, _), (other, _)| one.cmp(other));
    states
}

#[tokio::test(flavor = "multi_thread")]
async fn turning_everything_on_leaves_out_listening_without_consent() {
    let mut settings = consented();
    settings.state.peer_translation.eula_accepted = false;
    let core = Core::start(settings, Some(KEY)).await;
    let on = [Goal::All(Switches::all(true)), Goal::Status];
    let done = core.carried_out(1, &on, &[]).await;
    assert_eq!(done["status"], "partial", "{done}");
    assert_eq!(
        (&done["session"], &done["epoch"], &done["turn"]),
        (&json!(SESSION.to_string()), &json!(3), &json!(1))
    );
    let mut told = controls(&done["goals"][0], "status");
    told.sort_by(|(one, _), (other, _)| one.cmp(other));
    assert_eq!(
        told,
        each([
            ("talk", "applied".into()),
            ("listen", "skipped".into()),
            ("translation", "applied".into()),
            ("captions", "applied".into()),
        ])
    );
    let listen = &done["goals"][0]["controls"]["listen"];
    assert_eq!(listen["reason"], "desktop_peer_consent_required");
    let mut seen = controls(&done["goals"][1]["observation"], "effective");
    seen.sort_by(|(one, _), (other, _)| one.cmp(other));
    assert_eq!(
        seen,
        each([
            ("talk", true.into()),
            ("listen", false.into()),
            ("translation", true.into()),
            ("captions", true.into()),
        ])
    );
    assert!(
        !core
            .runner
            .calls()
            .contains(&"capture Peer true".to_owned())
    );
    let off = [Goal::All(Switches::all(false)), Goal::Status];
    let done = core.carried_out(2, &off, &[]).await;
    assert_eq!(done["status"], "applied", "{done}");
    let seen = controls(&done["goals"][1]["observation"], "effective");
    assert!(seen.iter().all(|(_, on)| on == false), "{done}");
    assert_eq!(core.last_execution().await["turn"], 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_empty_preset_does_not_hold_back_the_switches() {
    let core = Core::start(consented(), Some(KEY)).await;
    let empty = Goal::Preset {
        slot: 2,
        revision: 0,
    };
    let goals = [talk(true), empty, captions(true)];
    let done = core.carried_out(1, &goals, &[]).await;
    assert_eq!(done["status"], "partial", "{done}");
    assert_eq!(done["reason"], "empty_preset");
    let goals = done["goals"].as_array().unwrap();
    let goals: Vec<_> = goals.iter().map(|goal| &goal["status"]).collect();
    assert_eq!(goals, ["rejected", "applied", "applied"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_preset_changed_since_it_was_heard_stops_the_command() {
    let core = Core::start(consented(), Some(KEY)).await;
    core.submit("presets.save", json!({ "slot": 1 }), "a").await;
    let slot = &core.saved()["intent"]["presets"]["slots"][0]["revision"];
    let stale = Goal::Preset {
        slot: 1,
        revision: slot.as_i64().unwrap(),
    };
    let renamed = json!({ "slot": 1, "alias": "Night" });
    let renamed = core.submit("presets.rename", renamed, "b").await;
    assert_eq!(renamed["status"], "applied", "{renamed}");
    core.runner.calls();
    let done = core.carried_out(1, &[talk(true), stale], &[]).await;
    assert_eq!(done["status"], "rejected", "{done}");
    assert_eq!(done["reason"], "slot_revision_conflict");
    assert!(!core.runner.calls().contains(&"capture Own true".to_owned()));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_preset_and_its_languages_are_saved_as_one_change() {
    let mut settings = consented();
    settings.intent.languages.secondary_target_language = "fr".to_owned();
    let core = Core::start(settings, Some(KEY)).await;
    core.submit("presets.save", json!({ "slot": 1 }), "a").await;
    let ja = changes("languages", json!({ "target": "ja" }));
    let applied = core.submit("settings.apply", ja, "b").await;
    assert_eq!(applied["status"], "applied", "{applied}");
    let slot = &core.saved()["intent"]["presets"]["slots"][0]["revision"];
    let preset = Goal::Preset {
        slot: 1,
        revision: slot.as_i64().unwrap(),
    };
    let revision = core.ask("query", json!({ "name": "app.status", "values": {} }));
    let revision = revision.await["result"]["revision"].as_i64().unwrap();
    let goals = [
        Goal::BothLanguages("fr"),
        preset,
        Goal::SecondTarget(Some("en")),
        Goal::Status,
    ];
    let done = core.carried_out(1, &goals, &[]).await;
    assert_eq!(done["status"], "applied", "{done}");
    assert_eq!(done["revision"], revision + 1);
    let languages = core.saved()["intent"]["languages"].clone();
    assert_eq!(languages["target_language"], "fr");
    assert_eq!(languages["secondary_target_language"], "en");
    let observed = &done["goals"][3]["observation"]["presets"][0];
    assert_eq!(observed["state"], "modified");
    let slot = &core.saved()["intent"]["presets"]["slots"][0]["revision"];
    let preset = Goal::Preset {
        slot: 1,
        revision: slot.as_i64().unwrap(),
    };
    let done = core.carried_out(2, &[preset], &[]).await;
    assert_eq!(done["status"], "applied", "{done}");
    assert_eq!(
        core.saved()["intent"]["languages"]["secondary_target_language"],
        "fr"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_language_is_tried_alone_when_its_preset_could_not_be_saved() {
    let mut settings = consented();
    let program = ProcessTarget::generic("C:\\games\\talk.exe").unwrap();
    settings.intent.desktop_audio.capture_target = CaptureTarget::Process(program);
    let core = Core::start(settings, Some(KEY)).await;
    core.submit("presets.save", json!({ "slot": 1 }), "a").await;
    *core.runner.0.recognizer.lock().unwrap() = None;
    let listening = core.submit("capture.set", capture("peer", true), "b").await;
    assert_eq!(listening["status"], "applied", "{listening}");
    let ja = changes("languages", json!({ "source": "ja" }));
    let applied = core.submit("settings.apply", ja, "c").await;
    assert_eq!(applied["status"], "applied", "{applied}");
    let slot = &core.saved()["intent"]["presets"]["slots"][0]["revision"];
    let preset = Goal::Preset {
        slot: 1,
        revision: slot.as_i64().unwrap(),
    };
    let path = core.settings_file();
    let writable = |on: bool| {
        let path = path.clone();
        move || {
            let mut permissions = std::fs::metadata(&path).unwrap().permissions();
            permissions.set_readonly(!on);
            std::fs::set_permissions(path, permissions).unwrap();
        }
    };
    core.runner.0.programs_checked.lock().unwrap().extend([
        Box::new(writable(false)) as Checked,
        Box::new(writable(true)) as Checked,
    ]);
    let done = core
        .carried_out(1, &[preset, Goal::OwnTarget("fr")], &[])
        .await;
    core.refuse_saving(false);
    assert_eq!(done["status"], "partial", "{done}");
    assert_eq!(done["goals"][0]["status"], "failed");
    assert_eq!(done["goals"][1]["status"], "applied");
    let languages = core.saved()["intent"]["languages"].clone();
    assert_eq!(languages["target_language"], "fr");
    assert_eq!(languages["source_language"], "ja");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_newer_change_or_a_cancel_stops_what_is_left_of_a_command() {
    let core = Core::start(consented(), Some(KEY)).await;
    core.begin(1);
    core.submit("capture.set", capture("self", false), "a")
        .await;
    core.say(1, &[talk(true)], &[]);
    let late = core.receipt(1).await;
    assert_eq!(late.status, Done::Cancelled);
    assert_eq!(late.reason.as_deref(), Some("state_changed"));

    for (number, cancels) in [(2, false), (3, true)] {
        core.runner.calls();
        core.runner.0.capture_open.send_replace(false);
        core.begin(number);
        core.say(number, &[talk(true), captions(true), Goal::Status], &[]);
        core.runner.until_called("capture Own true").await;
        let running = core.last_execution().await;
        assert_eq!(running["status"], "pending");
        let reason = if cancels {
            let cancel = json!({ "operation_id": running["operation_id"] });
            core.ask("cancel", cancel).await;
            "cancelled"
        } else {
            let ja = changes("languages", json!({ "source": "ja" }));
            core.submit("settings.apply", ja, "b").await;
            "state_changed"
        };
        let receipt = core.receipt(number).await;
        assert_eq!(receipt.status, Done::Cancelled);
        assert_eq!(receipt.reason.as_deref(), Some(reason));
        assert_eq!(receipt.goals[1].status, Done::Unattempted);
        core.runner.0.capture_open.send_replace(true);
        assert!(!core.runner.calls().contains(&"captions true".to_owned()));
        core.submit(
            "capture.set",
            capture("self", false),
            &format!("off {number}"),
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn what_a_part_keeps_leaves_a_command_alone() {
    let core = Core::start(consented(), Some(KEY)).await;
    let keeper = core.keeper();
    core.begin(1);
    shown(&keeper, 1).await.unwrap();
    core.runner.0.capture_open.send_replace(false);
    core.say(1, &[talk(true), captions(true)], &[]);
    core.runner.until_called("capture Own true").await;
    shown(&keeper, 2).await.unwrap();
    core.runner.0.capture_open.send_replace(true);
    let receipt = core.receipt(1).await;
    assert_eq!(receipt.status, Done::Applied, "{receipt:?}");
    let shown = &core.saved()["state"]["github_star_prompt"]["show_count"];
    assert_eq!(shown, 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_setting_changed_beside_a_command_stops_the_rest_of_it() {
    let core = Core::start(consented(), Some(KEY)).await;
    core.begin(1);
    core.runner.0.capture_open.send_replace(false);
    core.say(1, &[talk(true), captions(true)], &[]);
    core.runner.until_called("capture Own true").await;
    let size = json!({ "preset": "large" });
    let sized = core.submit("overlay.size", size, "size");
    let (sized, receipt) = tokio::join!(sized, core.receipt(1));
    core.runner.0.capture_open.send_replace(true);
    assert_eq!(sized["status"], "applied", "{sized}");
    assert_eq!(receipt.status, Done::Cancelled, "{receipt:?}");
    assert_eq!(receipt.reason.as_deref(), Some("state_changed"));
    assert!(!core.runner.calls().contains(&"captions true".to_owned()));
}

#[tokio::test(flavor = "multi_thread")]
async fn every_step_of_a_command_is_told_in_order() {
    let core = Core::start(consented(), Some(KEY)).await;
    let mut pipe = BufReader::new(connect(&core.pipe).await);
    let wanted = json!({ "topics": ["voice_input"] });
    let request =
        json!({ "protocol": 1, "request_id": "r", "method": "subscribe", "arguments": wanted });
    let request = format!("{request}\n");
    pipe.get_mut().write_all(request.as_bytes()).await.unwrap();
    let mut lines = pipe.lines();
    lines.next_line().await.unwrap().unwrap();
    let step = |kind| {
        Report::Happened(Happened::Command(LastCommand {
            kind,
            reason: None,
            turn: turn(1),
        }))
    };
    let decided = Report::Happened(Happened::Decision(LastDecision {
        turn: turn(1),
        status: "accepted",
        route: Some("local"),
        reason: None,
    }));
    for report in [
        step("capture_ready"),
        Report::Began(turn(1)),
        step("capture_ended"),
        step("transcript_ready"),
        decided,
    ] {
        core.control.notice(Notice::Command(report));
    }
    core.say(1, &[captions(true)], &[]);
    let mut told = Vec::new();
    while told.last().is_none_or(|last| last != "applied") {
        let line = lines.next_line();
        let line = tokio::time::timeout(Duration::from_secs(5), line).await;
        let line: Value = serde_json::from_str(&line.unwrap().unwrap().unwrap()).unwrap();
        let event = &line["event"];
        let named = event["status"].as_str().or(event["kind"].as_str());
        told.push(named.unwrap().to_owned());
    }
    let expected = [
        "capture_ready",
        "capture_ended",
        "transcript_ready",
        "accepted",
        "pending",
        "applied",
    ];
    assert_eq!(told, expected);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_turn_ends_the_command_before_it() {
    let core = Core::start(consented(), Some(KEY)).await;
    core.runner.0.capture_open.send_replace(false);
    core.begin(1);
    core.say(1, &[talk(true)], &[]);
    core.runner.until_called("capture Own true").await;
    core.begin(2);
    let receipt = core.receipt(1).await;
    assert_eq!(receipt.status, Done::Cancelled);
    assert_eq!(receipt.reason.as_deref(), Some("superseded"));
    core.say(1, &[captions(true)], &[]);
    core.runner.0.capture_open.send_replace(true);
    core.say(2, &[captions(true)], &[Omission::Unsupported]);
    let receipt = core.receipt(2).await;
    assert_eq!(receipt.status, Done::Partial, "{receipt:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn closing_answers_a_running_voice_command_before_voice_input_closes() {
    let core = Core::start(consented(), Some(KEY)).await;
    core.runner.0.capture_open.send_replace(false);
    core.begin(1);
    core.say(1, &[talk(true), captions(true)], &[]);
    core.runner.until_called("capture Own true").await;
    core.control.close().await;
    let receipt = core.receipt(1).await;
    assert_eq!(receipt.status, Done::Cancelled);
    assert_eq!(receipt.reason.as_deref(), Some("host_stopping"));
    let calls = core.runner.calls();
    let place = |wanted: &str| calls.iter().position(|call| call == wanted).unwrap();
    assert!(place("carried out 1") < place("close voice_input"));
    core.host.finish().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_sound_test_keeps_the_microphone_from_voice_input() {
    let core = Core::start(consented(), Some(KEY)).await;
    let reserved = || core.runner.0.microphone.lock().unwrap().clone();
    let asked = core.submit("audio.test", json!({ "enabled": true }), "a");
    let (testing, ()) = tokio::join!(asked, core.hears_a_test());
    assert_eq!(testing["status"], "applied", "{testing}");
    assert_eq!(reserved(), [true]);
    let done = core.carried_out(1, &[talk(true)], &[]).await;
    assert_eq!(done["status"], "rejected", "{done}");
    assert_eq!(done["reason"], "audio_test_active");
    core.submit("audio.test", json!({ "enabled": false }), "b")
        .await;
    until(|| reserved() == [true, false]).await;
}
