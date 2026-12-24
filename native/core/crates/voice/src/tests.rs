use std::sync::Arc;

use puripuly_accounts::Source;
use puripuly_base::{Failure, Time};
use puripuly_messages::{Message, Phrase, VoiceOutcome};
use puripuly_network::HttpClients;
use puripuly_secrets::{Backend, Secret, SecretStore, names};
use puripuly_settings::{
    CheckOutcome, Connection, Evidence, Hand, LANGUAGES, Settings, TranslationModel, Verification,
};
use serde_json::{Map, Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use uuid::Uuid;

use crate::decide::{Addresses, Decider, TrialKey, TrialKeys, TrialKeysRead};
use crate::feedback::{self, Feedback, KNOWN_REASONS};
use crate::local::{Slot, confirm_preset, interpret};
use crate::machine::{Event, Machine, Microphone};
use crate::plan::{
    Control, Decision, Done, Goal, GoalReceipt, Observed, Receipt, SwitchReceipt, Switches, Turn,
    Verdict, Wanted,
};
use crate::{questions, wire};

fn values(name: &str) -> Value {
    let path = format!(
        "{}/../../../../protocol/values/voice/{name}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn text(value: &Value) -> &str {
    value.as_str().unwrap()
}

fn rows(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}

fn catalogs(values: &Value) -> Vec<Vec<Slot>> {
    rows(&values["catalogs"])
        .iter()
        .map(|catalog| {
            rows(catalog)
                .iter()
                .zip(1..)
                .map(|(entry, slot)| Slot {
                    slot,
                    alias: text(&entry[0]).to_owned(),
                    revision: entry[1].as_i64().unwrap(),
                })
                .collect()
        })
        .collect()
}

fn meant(result: Result<Option<Wanted>, &'static str>) -> Value {
    match result {
        Err(reason) => reason.into(),
        Ok(None) => Value::Null,
        Ok(Some(wanted)) => {
            let goals = wanted.goals.iter();
            let goals: Vec<_> = goals
                .map(|goal| json!([goal.intent(), goal.argument()]))
                .collect();
            let omissions: Vec<_> = wanted.omissions.iter().map(|part| part.as_str()).collect();
            json!({"goals": goals, "omissions": omissions})
        }
    }
}

fn differences(cases: usize, different: &[String]) {
    assert!(
        different.is_empty(),
        "{} of {cases} differ:\n{}",
        different.len(),
        different[..different.len().min(12)].join("\n")
    );
}

#[test]
fn a_sentence_means_what_it_means_in_python() {
    let values = values("phrases");
    let catalogs = catalogs(&values);
    let cases = rows(&values["cases"]);
    assert!(cases.len() > 1_500);
    let mut different = Vec::new();
    for case in cases {
        let (said, slots) = (
            text(&case[0]),
            &catalogs[case[1].as_u64().unwrap() as usize],
        );
        let found = meant(interpret(said, slots));
        let named: Vec<_> = (1..=3)
            .filter(|slot| confirm_preset(said, slots, *slot).is_ok())
            .collect();
        if found != case[2] || json!(named) != case[3] {
            different.push(format!("{case}\n  found {found} {named:?}"));
        }
    }
    differences(cases.len(), &different);
}

#[test]
fn an_answer_means_what_it_means_in_python() {
    let values = values("answers");
    let catalogs = catalogs(&values);
    let cases = rows(&values["cases"]);
    let mut different = Vec::new();
    for case in cases {
        let mut answers = values["usual"].clone();
        for (name, answer) in case[2].as_object().unwrap() {
            answers[name] = answer.clone();
        }
        let answers = answers.as_object().unwrap().iter();
        let answers = answers
            .map(|(name, answer)| (name.clone(), text(answer).to_owned()))
            .collect();
        let slots = &catalogs[case[1].as_u64().unwrap() as usize];
        let found = meant(questions::decode(text(&case[0]), slots, &answers).map(Some));
        if found != case[3] {
            different.push(format!("{case}\n  found {found}"));
        }
    }
    differences(cases.len(), &different);
}

struct NoTrial;

impl TrialKeys for NoTrial {
    fn read(&self, _: &Settings, _: Source) -> TrialKeysRead {
        Box::pin(async { Ok(None) })
    }
}

struct Trial(Source, Result<TrialKey, ()>);

impl TrialKeys for Trial {
    fn read(&self, _: &Settings, account: Source) -> TrialKeysRead {
        let found = match &self.1 {
            Ok(key) => Ok((account == self.0).then(|| key.clone())),
            Err(()) => Err(Failure::new(
                "secrets",
                "read",
                "unreadable",
                puripuly_base::FailureCategory::Unavailable,
            )),
        };
        Box::pin(async { found })
    }
}

fn verified(provider: &str, name: &str, key: &str) -> Verification {
    Verification::Checked(Box::new(Evidence {
        outcome: CheckOutcome::Verified,
        provider: provider.to_owned(),
        secret_key: name.to_owned(),
        secret_revision: None,
        secret_fingerprint: Some(Secret::from(key.to_owned()).fingerprint()),
        verifier_context: Map::from_iter([("flow".to_owned(), "test".into())]),
        verifier_evidence: Map::new(),
    }))
}

fn settings_with(slots: &[Slot]) -> Settings {
    let mut settings = Settings::default();
    for (known, slot) in settings.intent.presets.slots.iter_mut().zip(slots) {
        (known.slot, known.revision) = (slot.slot, slot.revision);
        known.alias = slot.alias.clone();
    }
    settings
}

struct Bench {
    decider: Decider,
    listener: TcpListener,
    settings: watch::Sender<Arc<Settings>>,
    _folder: tempfile::TempDir,
}

async fn bench(settings: Settings, held: &[(&str, &str)], trial: Arc<dyn TrialKeys>) -> Bench {
    let folder = tempfile::tempdir().unwrap();
    let secrets = SecretStore::with_backend(Backend::EncryptedFile {
        path: folder.path().join("secrets.json"),
        passphrase: Secret::from("test".to_owned()),
    });
    for (name, key) in held {
        secrets
            .set(name, Secret::from((*key).to_owned()))
            .await
            .unwrap();
    }
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = |path| {
        let port = listener.local_addr().unwrap().port();
        reqwest::Url::parse(&format!("http://127.0.0.1:{port}/{path}")).unwrap()
    };
    let addresses = Addresses {
        openrouter: address("openrouter_decider"),
        gemini: address("gemini_decision"),
    };
    let (settings, watched) = watch::channel(Arc::new(settings));
    Bench {
        decider: Decider {
            settings: watched,
            secrets,
            trial_keys: trial,
            http: HttpClients::new(),
            addresses,
        },
        listener,
        settings,
        _folder: folder,
    }
}

struct Received {
    path: String,
    headers: Vec<(String, String)>,
    body: String,
}

impl Received {
    fn header(&self, name: &str) -> Option<&str> {
        let mut headers = self.headers.iter();
        headers
            .find(|(known, _)| known == name)
            .map(|(_, value)| value.as_str())
    }
}

async fn next_question(listener: &TcpListener) -> (Received, TcpStream) {
    let patience = std::time::Duration::from_secs(5);
    let (mut stream, _) = tokio::time::timeout(patience, listener.accept())
        .await
        .expect("no question came")
        .unwrap();
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        head.push(stream.read_u8().await.unwrap());
    }
    let head = String::from_utf8(head).unwrap();
    let mut lines = head.lines();
    let path = lines.next().unwrap().split(' ').nth(1).unwrap()[1..].to_owned();
    let headers: Vec<_> = lines
        .filter_map(|line| line.split_once(": "))
        .map(|(name, value)| (name.to_lowercase(), value.to_owned()))
        .collect();
    let mut received = Received {
        path,
        headers,
        body: String::new(),
    };
    let length = received.header("content-length").unwrap().parse().unwrap();
    let mut asked = vec![0; length];
    stream.read_exact(&mut asked).await.unwrap();
    received.body = String::from_utf8(asked).unwrap();
    (received, stream)
}

async fn reply(mut stream: TcpStream, status: u64, body: &str) {
    let head = format!(
        "HTTP/1.1 {status} Answer\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    stream.write_all(body.as_bytes()).await.unwrap();
    stream.shutdown().await.unwrap();
}

async fn answer_next(listener: &TcpListener, status: u64, body: &str) -> Received {
    let (received, stream) = next_question(listener).await;
    reply(stream, status, body).await;
    received
}

fn asks_only(service: &str, slots: &[Slot]) -> (Settings, [(&'static str, &'static str); 1]) {
    let mut settings = settings_with(slots);
    let verification = &mut settings.state.provider_verification;
    let name = if service == "gemini_decision" {
        verification.gemini = verified("gemini", names::GEMINI, "synthetic");
        names::GEMINI
    } else {
        verification.openrouter = verified("openrouter", names::OPENROUTER, "synthetic");
        settings.intent.translation.model = TranslationModel::Gemma4;
        settings.intent.translation.connection = Connection::Openrouter;
        names::OPENROUTER
    };
    (settings, [(name, "synthetic")])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_service_is_asked_byte_for_byte_as_in_python() {
    let catalogs = catalogs(&values("phrases"));
    for case in rows(&values("requests")) {
        let service = text(&case["service"]);
        let slots = &catalogs[case["catalog"].as_u64().unwrap() as usize];
        let asked = questions::ask(
            if service == "gemini_decision" {
                questions::Service::Gemini
            } else {
                questions::Service::OpenRouter
            },
            text(&case["text"]),
            slots,
        );
        let user = (service != "gemini_decision").then_some("someone");
        let body = match user {
            Some(user) => {
                crate::decide::openrouter_body(&asked.state, &asked.questions, Some(user))
            }
            None => crate::decide::gemini_body(&asked.state, &asked.questions),
        };
        assert_eq!(body.to_string(), text(&case["body"]));

        let (settings, held) = asks_only(service, slots);
        let bench = bench(settings, &held, Arc::new(NoTrial)).await;
        let deciding = bench.decider.decide(text(&case["text"]).into());
        let (decision, received) = tokio::join!(deciding, answer_next(&bench.listener, 501, "{}"));
        assert_eq!(received.path, service);
        for (name, expected) in case["headers"].as_object().unwrap() {
            assert_eq!(received.header(name), expected.as_str(), "{service} {name}");
        }
        let without_user = text(&case["body"]).replace(",\"user\":\"someone\"", "");
        assert_eq!(received.body, without_user);
        let refused = Verdict::Unavailable("check_classifier_access".into());
        assert_eq!(decision.verdict, refused);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_service_answer_ends_as_in_python() {
    let values = values("answers");
    let slots = &catalogs(&values)[0];
    let mut different = Vec::new();
    let cases = rows(&values["responses"]);
    let mut benches = Vec::new();
    for service in ["openrouter_decider", "gemini_decision"] {
        let (settings, held) = asks_only(service, slots);
        benches.push((service, bench(settings, &held, Arc::new(NoTrial)).await));
    }
    for case in cases {
        let service = text(&case["service"]);
        let mut known = benches.iter();
        let (_, bench) = known.find(|(name, _)| *name == service).unwrap();
        let deciding = bench
            .decider
            .decide("Make those words on the page vanish".into());
        let answering = answer_next(
            &bench.listener,
            case["status"].as_u64().unwrap(),
            text(&case["body"]),
        );
        let (decision, _) = tokio::join!(deciding, answering);
        assert_eq!(decision.route.unwrap(), service);
        let status = decision.verdict.as_str();
        let found = match decision.verdict {
            Verdict::Accepted(wanted) => json!([status, meant(Ok(Some(wanted)))]),
            verdict => json!([status, verdict.reason()]),
        };
        if found != case["result"] {
            different.push(format!("{case}\n  found {found}"));
        }
    }
    differences(cases.len(), &different);
}

async fn asked_with(bench: &Bench, status: u64, body: &str) -> (Decision, Received) {
    let deciding = bench.decider.decide("Do the usual thing".into());
    tokio::join!(deciding, answer_next(&bench.listener, status, body))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_openrouter_key_is_the_one_translation_uses_or_the_only_verified_one() {
    let trial = |account| {
        let key = TrialKey {
            key: Secret::from("trial".to_owned()),
            user: Some("someone".to_owned()),
        };
        Arc::new(Trial(account, Ok(key)))
    };
    let own = [(names::OPENROUTER, "synthetic")];
    let (own_only, _) = asks_only("openrouter_decider", &[]);

    let mut elsewhere = own_only.clone();
    elsewhere.intent.translation.model = TranslationModel::ManagedGemma;
    let ambiguous = bench(elsewhere.clone(), &own, trial(Source::Qq)).await;
    let decision = ambiguous.decider.decide("Do the usual thing".into()).await;
    let expected = Verdict::Unavailable("ambiguous_openrouter_account".into());
    assert_eq!(decision.verdict, expected);

    let mut managed = own_only.clone();
    managed.intent.translation.connection = Connection::Managed;
    let used = bench(managed.clone(), &own, trial(Source::Discord)).await;
    let (_, received) = asked_with(&used, 500, "").await;
    assert_eq!(received.header("authorization"), Some("Bearer trial"));
    assert!(received.body.ends_with(",\"user\":\"someone\"}"));

    let used = bench(own_only.clone(), &own, trial(Source::Discord)).await;
    let (_, received) = asked_with(&used, 500, "").await;
    assert_eq!(received.header("authorization"), Some("Bearer synthetic"));

    let no_key = Verdict::Unavailable("connect_voice_classifier".into());
    let connection = &mut managed.state.managed_connection;
    connection.active_managed_expires_at = Some("2026-01-01T00:00:00Z".to_owned());
    let expired = managed.clone();
    let connection = &mut managed.state.managed_connection;
    connection.active_managed_expires_at = None;
    connection.pending_delivery_ack_source = Some("discord".to_owned());
    let changed_key = [(names::OPENROUTER, "another")];
    for (settings, held, keys) in [
        (expired, own, trial(Source::Discord)),
        (managed, own, trial(Source::Discord)),
        (own_only.clone(), changed_key, trial(Source::Discord)),
        (Settings::default(), own, trial(Source::Discord)),
    ] {
        let mut settings = settings;
        if settings == Settings::default() {
            settings.intent.translation.model = TranslationModel::Gemma4;
            settings.intent.translation.connection = Connection::Openrouter;
        }
        let bench = bench(settings, &held, keys).await;
        let decision = bench.decider.decide("Do the usual thing".into()).await;
        assert_eq!(decision.verdict, no_key);
    }

    let mut managed = own_only;
    managed.intent.translation.connection = Connection::Managed;
    let unreadable = bench(managed, &own, Arc::new(Trial(Source::Discord, Err(())))).await;
    let decision = unreadable.decider.decide("Do the usual thing".into()).await;
    let expected = Verdict::Unavailable("check_credential_storage".into());
    assert_eq!(decision.verdict, expected);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slow_service_leaves_time_for_the_next_and_a_changed_setting_ends_the_question() {
    let (mut settings, _) = asks_only("openrouter_decider", &[]);
    settings.intent.translation.connection = Connection::Managed;
    settings.state.provider_verification.gemini = verified("gemini", names::GEMINI, "second");
    let trial = TrialKey {
        key: Secret::from("trial".to_owned()),
        user: None,
    };
    let trial = Arc::new(Trial(Source::Discord, Ok(trial)));
    let bench = bench(settings.clone(), &[(names::GEMINI, "second")], trial).await;
    let began = std::time::Instant::now();
    let silent_then_refused = async {
        let (kept, _) = bench.listener.accept().await.unwrap();
        let received = answer_next(&bench.listener, 401, "").await;
        drop(kept);
        received
    };
    let deciding = bench.decider.decide("Do the usual thing".into());
    let (decision, received) = tokio::join!(deciding, silent_then_refused);
    assert_eq!(received.path, "gemini_decision");
    assert_eq!(decision.route, Some("gemini_decision"));
    let took = began.elapsed().as_millis();
    assert!((2_200..3_400).contains(&took), "{took}");

    let never = async { bench.listener.accept().await.unwrap() };
    let with_gemini = settings.clone();
    settings.state.provider_verification.gemini = Verification::Unknown;
    bench.settings.send_replace(Arc::new(settings.clone()));
    let began = std::time::Instant::now();
    let deciding = bench.decider.decide("Do the usual thing".into());
    let (decision, _kept) = tokio::join!(deciding, never);
    assert_eq!(decision.verdict, Verdict::Unavailable("deadline".into()));
    let took = began.elapsed().as_millis();
    assert!((3_500..4_200).contains(&took), "{took}");

    let answers = values("answers");
    let good = text(&rows(&answers["responses"])[0]["body"]).to_owned();
    let mut elsewhere = settings.clone();
    let connection = &mut elsewhere.state.managed_connection;
    connection.founder_letter_seen_credential_ref = Some("seen".to_owned());
    elsewhere.intent.ui.locale = "ko".to_owned();
    let mut other_preset = elsewhere.clone();
    other_preset.intent.presets.slots[0].alias = "Lab".to_owned();
    for (changed, matters) in [
        (elsewhere, false),
        (other_preset, true),
        (with_gemini, true),
    ] {
        bench.settings.send_replace(Arc::new(settings.clone()));
        let changing = async {
            let (_, stream) = next_question(&bench.listener).await;
            bench.settings.send_replace(Arc::new(changed));
            reply(stream, 200, &good).await;
        };
        let deciding = bench.decider.decide("Do the usual thing".into());
        let (decision, _) = tokio::join!(deciding, changing);
        let ended = decision.verdict == Verdict::Unavailable("settings_changed".into());
        assert_eq!(ended, matters, "{decision:?}");
    }
}

fn code(value: &Value) -> &'static str {
    LANGUAGES
        .iter()
        .find(|language| *value == language.code)
        .unwrap()
        .code
}

fn done(value: &Value) -> Done {
    [
        Done::Unattempted,
        Done::Applied,
        Done::Noop,
        Done::Skipped,
        Done::Rejected,
        Done::Partial,
        Done::Degraded,
        Done::Failed,
        Done::Cancelled,
    ]
    .into_iter()
    .find(|done| *value == done.as_str())
    .unwrap()
}

fn control(name: &str) -> Control {
    Control::ALL
        .into_iter()
        .find(|control| control.as_str() == name)
        .unwrap()
}

fn goal(intent: &str, argument: &Value) -> Goal {
    match intent {
        "apply_preset" => Goal::Preset {
            slot: argument["slot"].as_u64().unwrap() as u8,
            revision: argument["revision"].as_i64().unwrap(),
        },
        "set_lang_both" => Goal::BothLanguages(code(argument)),
        "set_self_target" => Goal::OwnTarget(code(argument)),
        "set_peer_source" => Goal::PeerSource(code(argument)),
        "set_peer_auto" => Goal::PeerAuto,
        "set_self_dst2" => Goal::SecondTarget((!argument.is_null()).then(|| code(argument))),
        "toggle_all" => Goal::All(
            Control::ALL
                .into_iter()
                .fold(Switches::default(), |all, control| {
                    all.with(control, argument[control.as_str()].as_bool())
                }),
        ),
        "status" => Goal::Status,
        toggle => Goal::Switch(
            control(toggle.strip_prefix("toggle_").unwrap()),
            argument.as_bool().unwrap(),
        ),
    }
}

fn reason(value: &Value) -> Option<crate::plan::Reason> {
    value.as_str().map(|reason| reason.to_owned().into())
}

fn receipt(value: &Value) -> Receipt {
    let goals = rows(&value["goals"]).iter().map(|row| {
        let switches = row["controls"].as_object().into_iter().flatten();
        let observed = row["observation"].as_object().map(|observed| Observed {
            preset: rows(&observed["presets"])
                .iter()
                .find(|preset| preset["active"] == true)
                .map(|preset| preset["slot"].as_u64().unwrap() as u8),
            source: text(&observed["languages"]["self_source"]).to_owned(),
            target: text(&observed["languages"]["self_target"]).to_owned(),
            controls: observed["controls"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(name, state)| (control(name), state["effective"] == true))
                .collect(),
        });
        GoalReceipt {
            goal: goal(text(&row["intent"]), &row["argument"]),
            status: done(&row["status"]),
            reason: reason(&row["reason"]),
            switches: switches
                .map(|(name, fact)| SwitchReceipt {
                    control: control(name),
                    on: fact["requested"] == true,
                    status: done(&fact["status"]),
                    reason: reason(&fact["reason"]),
                })
                .collect(),
            observed,
        }
    });
    Receipt {
        status: done(&value["status"]),
        reason: reason(&value["reason"]),
        goals: goals.collect(),
    }
}

fn shown(feedback: &Feedback) -> Value {
    let notice = feedback.notice.as_ref().map(|notice| {
        let parts = notice.parts.iter();
        let parts: Vec<_> = parts
            .map(|part| puripuly_view::render("en", part))
            .collect();
        parts.join(" · ")
    });
    json!([
        feedback.cue.map(|cue| cue.as_str()),
        notice,
        feedback.notice.as_ref().map(|notice| notice.ttl_ms),
    ])
}

fn plain(phrase: &Phrase) -> String {
    match phrase {
        Phrase::Text(text) => text.clone(),
        Phrase::Message(message) => puripuly_view::render("en", message),
    }
}

fn left(outcome: Option<VoiceOutcome>) -> Value {
    outcome.map_or(Value::Null, |outcome| {
        let lines = outcome.lines.iter();
        let lines: Vec<_> = lines
            .map(|line| {
                json!([
                    plain(&line.text),
                    line.kind,
                    line.reason.as_ref().map(plain)
                ])
            })
            .collect();
        json!([lines, outcome.note.as_ref().map(plain)])
    })
}

const TURN: Turn = Turn {
    session: Uuid::nil(),
    epoch: 1,
    number: 1,
};

#[test]
fn a_finished_command_shows_and_taps_as_in_python() {
    let values = values("feedback");
    for case in rows(&values["receipts"]) {
        let receipt = receipt(&case["receipt"]);
        assert_eq!(
            shown(&feedback::executed(&receipt, true)),
            case["seen"],
            "{case}"
        );
        assert_eq!(
            shown(&feedback::executed(&receipt, false)),
            case["unseen"],
            "{case}"
        );
        assert_eq!(
            left(feedback::execution_result(TURN, &receipt)),
            case["left"],
            "{case}"
        );
    }
    for case in rows(&values["ends"]) {
        let reason = reason(&case["reason"]).unwrap();
        let cancelled = case["kind"] == "cancelled";
        let seen = |visible| shown(&feedback::ended(&reason, cancelled, visible));
        assert_eq!(seen(true), case["seen"], "{case}");
        assert_eq!(seen(false), case["unseen"], "{case}");
        let kept = if case["kind"] == "decision" {
            let verdict = match text(&case["status"]) {
                "rejected" => Verdict::Rejected(reason.clone()),
                _ => Verdict::Unavailable(reason.clone()),
            };
            feedback::decision_result(
                TURN,
                &Decision {
                    verdict,
                    route: None,
                },
            )
        } else {
            feedback::ended_result(TURN, &reason)
        };
        assert_eq!(left(kept), case["left"], "{case}");
    }
}

#[test]
fn every_reason_with_a_text_is_known() {
    let texts = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../../src/puripuly_heart/data/i18n/en.json"
    );
    let texts: Map<String, Value> = serde_json::from_slice(&std::fs::read(texts).unwrap()).unwrap();
    let mut written: Vec<_> = texts
        .keys()
        .filter_map(|id| id.strip_prefix("voice.feedback.reason."))
        .filter(|reason| *reason != "default")
        .collect();
    let mut known = KNOWN_REASONS.to_vec();
    written.sort_unstable();
    known.sort_unstable();
    assert_eq!(known, written);
    for language in LANGUAGES {
        let id = Message::new(format!("language.{}", language.code)).id;
        assert!(texts.contains_key(&id), "{id}");
    }
}

#[test]
fn the_controller_lines_are_read_as_in_python() {
    for (number, case) in rows(&values("gestures")).iter().enumerate() {
        let mut machine = Machine::new(Uuid::nil());
        let steps = rows(&case["steps"]);
        let began = Time(steps[0]["now"].as_u64().unwrap() - 1_000);
        machine.on_event(began, Event::Wanted(Some(Hand::Left)));
        let session = machine.status().session.unwrap();
        for (index, (step, seen)) in steps.iter().zip(rows(&case["seen"])).enumerate() {
            let now = Time(step["now"].as_u64().unwrap());
            let sealed = machine.status().last_terminal;
            let event = match step["line"].as_str() {
                Some(line) => {
                    let line = line.replace("\"$\"", &format!("\"{session}\""));
                    Event::Input(wire::read(&line, session))
                }
                None => {
                    let status = machine.status();
                    let turn = Turn {
                        session,
                        epoch: status.epoch,
                        number: status.turn,
                    };
                    let news = if step["microphone"] == true {
                        Microphone::Open
                    } else {
                        Microphone::Failed
                    };
                    Event::Microphone(turn, news)
                }
            };
            machine.on_event(now, event);
            let status = machine.status();
            let released = status
                .last_terminal
                .filter(|last| Some(last) != sealed.as_ref() && last.kind == "released");
            let found = json!([
                status.state,
                status.reason,
                status.epoch,
                status.turn,
                status.available,
                status.capture_available,
                status.ready,
                released.map(|released| released.can_seal),
            ]);
            assert_eq!(found, *seen, "session {number} step {index}: {step}");
        }
    }
}
