use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, LazyLock};

use puripuly_base::{Clock, Failure, FailureCategory, Time};
use puripuly_messages::{ChatCard, Map};
use puripuly_relay::{Problem, RelayFailure};
use puripuly_secrets::Secret;
use regex::Regex;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::stand_in::{StandIn, known, merge};
use crate::app::{App, Checked};
use crate::chat::{Chat, Shown, card_id};
use crate::look::{look, survey};
use crate::machine::{Answer, Effect, Event, Machine, Made};
use crate::owner::act;

static CONVERSATIONS: &str =
    include_str!("../../../../../../../protocol/values/puri/conversations.json");
static IDENTITY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[0-9a-f]{32}\b|\bPP-[0-9A-F]{16}\b").unwrap());
static DIAGNOSTICS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r" diagnostics=\{.*\}$").unwrap());

struct Player {
    app: Arc<StandIn>,
    machine: Machine,
    shown: Shown,
    chat: Chat,
    now: Time,
    before: Vec<Value>,
}

#[derive(Default)]
struct Played {
    asked: Vec<Value>,
    outcome: Value,
    moments: Vec<Value>,
}

fn unpacked(value: Value) -> Value {
    match value {
        Value::Object(given) => {
            let mut given: Vec<_> = given
                .into_iter()
                .filter(|(name, _)| !["observed_at", "observed_monotonic"].contains(&name.as_str()))
                .map(|(name, item)| (name, unpacked(item)))
                .collect();
            given.sort_by(|(first, _), (second, _)| first.cmp(second));
            given.into_iter().collect()
        }
        Value::Array(items) => items.into_iter().map(unpacked).collect(),
        Value::String(text) => {
            let start = "[app notice] confirmation ";
            let body = text.strip_prefix(start);
            let kind = body.map_or("", |_| start);
            let body = body.unwrap_or(&text);
            match serde_json::from_str::<Map>(body) {
                Ok(inner) => json!({ "json": unpacked(inner.into()), "text": kind }),
                Err(_) => DIAGNOSTICS.replace(&text, "").into_owned().into(),
            }
        }
        given => given,
    }
}

fn numbered(value: Value) -> Value {
    let text = unpacked(value).to_string();
    let mut known = HashMap::new();
    let text = IDENTITY.replace_all(&text, |found: &regex::Captures| {
        let next = known.len() + 1;
        let number = known.entry(found[0].to_owned()).or_insert(next);
        format!("<{number}>")
    });
    serde_json::from_str(&text).unwrap()
}

fn failure(code: &str) -> RelayFailure {
    let problem = match code {
        "service_busy" => Problem::Busy,
        "service_allowance_exhausted" => Problem::AllowanceExhausted,
        "edge_challenge" => Problem::EdgeChallenge,
        "stream_interrupted" => Problem::StreamInterrupted,
        "connection_failed" => Problem::Unreachable,
        code => panic!("{code}"),
    };
    problem.into()
}

impl Player {
    fn new() -> Self {
        let ids = Arc::new(|last: u64| format!("{last:032x}"));
        let mut machine = Machine::new(Arc::new(known), ids, true);
        machine.on_event(Time::ZERO, Event::Following(true));
        machine.on_event(Time::ZERO, Event::OnScreen(true));
        Self {
            app: Arc::new(StandIn::new()),
            chat: Shown::first(&machine),
            machine,
            shown: Shown::default(),
            now: Time(100_000),
            before: Vec::new(),
        }
    }

    async fn carry(&mut self, step: &Value, first: Event) -> Played {
        let state = &self.chat.state;
        let mut played = Played {
            moments: vec![json!({ "status": state.status, "reply": state.reply })],
            ..Played::default()
        };
        let mut answers: VecDeque<Value> = step["answers"].as_array().unwrap().clone().into();
        let mut answer = move || {
            let answer = answers.pop_front().expect("an answer from Relay");
            match answer["refused"].as_str() {
                Some(code) => Err(failure(code)),
                None => Ok(answer),
            }
        };
        let (events, mut happened) = mpsc::unbounded_channel();
        events.send(first).unwrap();
        let clock = Clock::default();
        while let Ok(event) = happened.try_recv() {
            let effects = self.machine.on_event(self.now, event);
            if let Some(chat) = self.shown.show(&mut self.machine, &self.chat) {
                let state = &chat.state;
                let moment = json!({ "status": state.status, "reply": state.reply });
                if played.moments.last() != Some(&moment) {
                    played.moments.push(moment);
                }
                self.chat = chat;
            }
            for effect in effects {
                let app = self.app.clone();
                let event = match effect {
                    Effect::Prepare(job) => Event::Ready(job, Ok(())),
                    Effect::Look(job, wanted) => {
                        Event::Found(job, look(app, clock, wanted).await.into())
                    }
                    Effect::Ask(job, names) => {
                        Event::Found(job, survey(app, clock, names).await.into())
                    }
                    Effect::Classify(job, _, question) => {
                        played.asked.push(json!({ "classify": [question] }));
                        let answer = answer().map(|answer| answer.as_object().unwrap().clone());
                        Event::Classified(job, answer)
                    }
                    Effect::Respond(job, asked) => {
                        let same = asked.input.iter().zip(&self.before);
                        let kept = same.take_while(|(now, before)| now == before).count();
                        played.asked.push(json!({
                            "kept": kept,
                            "input": asked.input[kept..],
                            "effort": asked.effort,
                            "route": asked.route,
                            "allow_tools": asked.allow_tools,
                        }));
                        self.before = asked.input.to_vec();
                        let answer = answer().map(|answer| {
                            for text in answer["text"].as_array().unwrap() {
                                let text = text.as_str().unwrap().to_owned();
                                events.send(Event::Told(job, text)).unwrap();
                            }
                            answer["response"].as_object().unwrap().clone()
                        });
                        Event::Answered(job, answer)
                    }
                    Effect::OpenSettings(job, section, provider) => {
                        Event::Opened(job, app.open_settings(&section, provider.as_deref()))
                    }
                    Effect::Act(job, order) => {
                        act(app, events.clone(), job, order).await;
                        continue;
                    }
                    Effect::EnterKey(job, credential, secret) => {
                        Event::KeyEntered(job, app.enter_key(credential, secret).await)
                    }
                    Effect::Report(job, _) => {
                        let made = Made {
                            bytes: "bundle".into(),
                            codes: Vec::new(),
                        };
                        let category = FailureCategory::Connectivity;
                        let failed = Failure::new("example", "report", "failed", category);
                        let result = match step["uploaded"].as_bool() {
                            Some(false) => Err(Box::new(failed)),
                            _ => Ok(()),
                        };
                        Event::Reported(job, Some(made), result)
                    }
                    Effect::Answer(_, answer) => {
                        let (done, result) = match answer {
                            Answer::Done(done) => (done, Value::Null),
                            Answer::Setup(result) => (crate::Done::applied(), json!(result)),
                            Answer::Dictated(done, text) => (done, json!({ "text": text })),
                        };
                        played.outcome = json!({
                            "status": done.status,
                            "code": done.code,
                            "message": done.message,
                            "result": result,
                        });
                        continue;
                    }
                    Effect::Talk(_)
                    | Effect::Stop(_)
                    | Effect::Quit
                    | Effect::Failed(..)
                    | Effect::Note(_) => continue,
                };
                events.send(event).unwrap();
            }
        }
        played
    }

    fn card(&self, wanted: Option<&str>) -> String {
        let cards = &self.chat.state.cards;
        let found = cards.iter().find(|card| {
            let card = json!(card);
            wanted.is_none_or(|wanted| card["kind"] == wanted || card["action"] == wanted)
        });
        if let Some(card) = found {
            return card_id(card).to_owned();
        }
        let console = cards.iter().find_map(|card| match card {
            ChatCard::KeyEntry(card) => card.console_action.clone(),
            _ => None,
        });
        console.unwrap_or_else(|| "none".to_owned())
    }

    async fn play(&mut self, step: &Value) -> Value {
        let wait = step["later"].as_u64().unwrap_or(1) * 1000;
        self.now = self.now.after(wait);
        let verified = step["verified"].as_bool().unwrap_or(true);
        {
            let mut world = self.app.0.lock().unwrap();
            if let Some(patch) = step.get("patch") {
                merge(&mut world.answers, patch);
            }
            world.receipts = step["receipts"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .into();
            world.submitted.clear();
            world.verified = verified;
        }
        if let Some(watched) = step["watched"].as_bool() {
            self.machine.on_event(self.now, Event::OnScreen(watched));
            self.shown.show(&mut self.machine, &self.chat);
        }
        let text = |name: &str| step[name].as_str().map(str::to_owned);
        let given = text("card");
        let event = match step["do"].as_str().unwrap() {
            "send" => Event::Send {
                reply: 1,
                text: text("text").unwrap(),
                diagnostic_id: text("diagnostic_id"),
            },
            "reset" => Event::Reset,
            "confirm" => Event::Confirm(1, self.card(Some("change"))),
            "dismiss" => Event::Dismiss(1, given.unwrap_or_else(|| self.card(None))),
            "send_report" => Event::SendReport(1, self.card(Some("report"))),
            "enter_key" => {
                let secret = Secret::from(text("value").unwrap());
                Event::EnterKey(1, self.card(Some("key_entry")), secret)
            }
            "open_setup" => Event::OpenSetup(1, self.card(step["kind"].as_str())),
            "key_checked" => {
                let checked = match verified {
                    true => Checked::Verified,
                    false => panic!("only a verified key"),
                };
                Event::KeyChecked(text("provider").unwrap(), checked)
            }
            other => panic!("{other}"),
        };
        let before = self.chat.messages.clone();
        let mut played = self.carry(step, event).await;
        if step["do"] == "reset" {
            played.outcome = json!({
                "status": "applied", "code": null, "message": null, "result": null,
            });
        }
        let changed = self
            .chat
            .messages
            .iter()
            .filter(|now| !before.contains(now));
        json!({
            "asked": played.asked,
            "submitted": self.app.0.lock().unwrap().submitted,
            "outcome": played.outcome,
            "moments": played.moments,
            "state": *self.chat.state,
            "messages": changed.collect::<Vec<_>>(),
        })
    }
}

fn differences(at: &str, ours: &Value, theirs: &Value, found: &mut Vec<String>) {
    match (ours, theirs) {
        (Value::Object(ours), Value::Object(theirs)) => {
            for name in ours
                .keys()
                .chain(theirs.keys().filter(|name| !ours.contains_key(*name)))
            {
                let none = Value::from("<absent>");
                let [ours, theirs] = [ours, theirs].map(|given| given.get(name).unwrap_or(&none));
                differences(&format!("{at}.{name}"), ours, theirs, found);
            }
        }
        (Value::Array(ours), Value::Array(theirs)) if at.ends_with(".moments") => {
            let mut theirs = theirs.iter();
            if let Some(moment) = ours
                .iter()
                .find(|ours| !theirs.any(|theirs| theirs == *ours))
            {
                found.push(format!("{at} shows {moment}"));
            }
        }
        (Value::Array(ours), Value::Array(theirs)) if ours.len() == theirs.len() => {
            for (index, (ours, theirs)) in ours.iter().zip(theirs).enumerate() {
                differences(&format!("{at}[{index}]"), ours, theirs, found);
            }
        }
        (ours, theirs) if ours != theirs => {
            found.push(format!("{at}\n  ours   {ours}\n  python {theirs}"));
        }
        _ => {}
    }
}

#[tokio::test]
async fn conversations_go_as_in_python() {
    let conversations: Map = serde_json::from_str(CONVERSATIONS).unwrap();
    let mut found = Vec::new();
    for (name, steps) in &conversations {
        let mut player = Player::new();
        let steps = steps.as_array().unwrap();
        let mut played = Vec::new();
        for step in steps {
            played.push(player.play(&step["step"]).await);
        }
        let played = numbered(played.into());
        for (index, (ours, step)) in played.as_array().unwrap().iter().zip(steps).enumerate() {
            differences(
                &format!("{name}[{index}]"),
                ours,
                &step["expected"],
                &mut found,
            );
        }
    }
    assert!(
        found.is_empty(),
        "{} differences\n{}",
        found.len(),
        found.join("\n")
    );
}
