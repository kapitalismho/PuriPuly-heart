use std::collections::{BTreeMap, BTreeSet, VecDeque};

use puripuly_base::{Channel, TargetState, Turn, TurnId, TurnPhase};
use puripuly_messages::request::Subscription;
use serde_json::{Map, Value, json};

use crate::arguments::{Account, InvalidArguments, blank};
use crate::diagnostics::Diagnostic;
use crate::names::TOPICS;
use crate::receipt::{Receipt, turn_identity};

const HISTORY: usize = 256;
const REMEMBERED_TURNS: usize = 256;

#[derive(Clone, Debug)]
pub enum Event<'a> {
    Settings {
        revision: u64,
    },
    Capture {
        channel: Channel,
    },
    Operation {
        receipt: &'a Receipt,
        revision: u64,
    },
    Error {
        channel: Option<Channel>,
        turn: Option<TurnId>,
        failure: &'a Diagnostic,
    },
    Log {
        failure: &'a Diagnostic,
    },
    ChatboxSent {
        turn: Option<TurnId>,
    },
    CaptionShown {
        turn: TurnId,
        channel: Channel,
    },
    VoiceInput(&'a Value),
    Auth {
        operation: &'a str,
        phase: &'a str,
        provider: Option<Account>,
        authorization_url: Option<&'a str>,
    },
}

#[derive(Debug)]
pub struct EventLog {
    instance: String,
    history: VecDeque<Map<String, Value>>,
    sequence: u64,
    published: BTreeMap<TurnId, Published>,
    followers: usize,
    left: u64,
    gaps: u64,
}

#[derive(Debug)]
enum Published {
    Targets(BTreeSet<usize>),
    Finished,
}

#[derive(Debug)]
pub struct Follower {
    subscription: Subscription,
    cursor: u64,
    refused: Option<&'static str>,
}

impl Follower {
    pub fn cursor(&self) -> u64 {
        self.cursor
    }
}

impl EventLog {
    pub fn new(instance: &str) -> Self {
        Self {
            instance: instance.to_owned(),
            history: VecDeque::with_capacity(HISTORY),
            sequence: 0,
            published: BTreeMap::new(),
            followers: 0,
            left: 0,
            gaps: 0,
        }
    }

    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    pub fn publish(&mut self, event: Event<'_>) {
        let entry = match event {
            Event::Settings { revision } => json!({ "topic": "settings", "revision": revision }),
            Event::Capture { channel } => {
                json!({ "topic": "capture", "channel": channel.as_str() })
            }
            Event::Operation { receipt, revision } => {
                let details = &receipt.outcome.details;
                let none = json!([]);
                json!({
                    "topic": "operation",
                    "operation_id": receipt.operation_id,
                    "status": receipt.outcome.status.as_str(),
                    "terminal": receipt.outcome.status.terminal(),
                    "revision": revision,
                    "diagnostic_id": receipt.diagnostic_id(),
                    "turn_id": details.get("turn_id"),
                    "child_turn_ids": details.get("child_turn_ids").unwrap_or(&none),
                })
            }
            Event::Error {
                channel,
                turn,
                failure,
            } => {
                let mut record = failure.to_json();
                record["channel"] = json!(channel.map(Channel::as_str));
                record["turn_id"] = json!(turn.map(turn_identity));
                json!({
                    "topic": "error",
                    "channel": channel.map(Channel::as_str),
                    "source": "unknown",
                    "error": { "code": failure.field("code"), "diagnostics": record },
                    "diagnostic_id": failure.field("diagnostic_id"),
                })
            }
            Event::Auth {
                operation,
                phase,
                provider,
                authorization_url,
            } => {
                let mut entry =
                    json!({ "topic": "auth", "operation_id": operation, "phase": phase });
                if let Some(provider) = provider {
                    entry["provider"] = provider.as_str().into();
                }
                if let Some(url) = authorization_url {
                    entry["authorization_url"] = url.into();
                }
                entry
            }
            Event::VoiceInput(told) => {
                let mut entry = json!({ "topic": "voice_input" });
                if let (Value::Object(entry), Value::Object(told)) = (&mut entry, told) {
                    entry.extend(told.clone());
                }
                entry
            }
            Event::Log { failure } => json!({
                "topic": "logs",
                "level": failure.field("severity"),
                "kind": "failure",
                "diagnostic": failure.to_json(),
            }),
            Event::ChatboxSent { turn } => {
                let mut entry = json!({ "topic": "osc_sent", "channel": "self", "source": "osc" });
                if let Some(turn) = turn {
                    entry["utterance_id"] = turn_identity(turn).into();
                }
                entry
            }
            Event::CaptionShown { turn, channel } => json!({
                "topic": "caption_shown",
                "channel": channel.as_str(),
                "source": "captions",
                "utterance_id": turn_identity(turn),
            }),
        };
        self.push(entry);
    }

    pub fn publish_turn(&mut self, turn: &Turn) {
        if matches!(turn.phase, TurnPhase::Cancelled | TurnPhase::Expired) {
            self.withdraw(turn.id);
            return;
        }
        if turn.phase == TurnPhase::Open {
            return;
        }
        let mut published = match self.published.remove(&turn.id) {
            Some(Published::Finished) => {
                self.withdraw(turn.id);
                return;
            }
            Some(Published::Targets(published)) => published,
            None => {
                let source = if spoken(turn) { "capture" } else { "unknown" };
                self.push(json!({
                    "topic": "transcript",
                    "channel": turn.channel.as_str(),
                    "source": source,
                    "utterance_id": turn_identity(turn.id),
                    "text": turn.source.text.as_ref(),
                }));
                BTreeSet::new()
            }
        };
        for (index, target) in turn.targets.iter().enumerate() {
            let TargetState::Ready(text) = &target.state else {
                continue;
            };
            if blank(text) || !published.insert(index) {
                continue;
            }
            let source = if spoken(turn) {
                "translation"
            } else {
                "unknown"
            };
            self.push(json!({
                "topic": "translation",
                "channel": turn.channel.as_str(),
                "source": source,
                "utterance_id": turn_identity(turn.id),
                "target_index": index,
                "text": text.as_ref(),
            }));
        }
        let state = if turn.settled() {
            Published::Finished
        } else {
            Published::Targets(published)
        };
        self.remember(turn.id, state);
    }

    pub fn withdraw(&mut self, turn: TurnId) {
        self.remember(turn, Published::Finished);
    }

    fn remember(&mut self, turn: TurnId, state: Published) {
        self.published.insert(turn, state);
        while self.published.len() > REMEMBERED_TURNS {
            self.published.pop_first();
        }
    }

    fn push(&mut self, entry: Value) {
        let Value::Object(mut entry) = entry else {
            return;
        };
        self.sequence += 1;
        entry.insert("sequence".into(), self.sequence.into());
        entry.insert("instance_id".into(), self.instance.as_str().into());
        if self.history.len() == HISTORY {
            self.history.pop_front();
        }
        self.history.push_back(entry);
    }

    pub fn follow(&mut self, subscription: Subscription) -> Result<Follower, InvalidArguments> {
        if !subscription
            .topics
            .iter()
            .all(|topic| TOPICS.contains(&topic.as_str()))
        {
            return Err(InvalidArguments("unsupported event topic"));
        }
        let foreign = subscription
            .cursor_instance_id
            .as_ref()
            .is_some_and(|wanted| *wanted != self.instance);
        let refused = if foreign {
            Some("foreign_instance")
        } else if subscription
            .after
            .is_some_and(|after| after > self.sequence)
        {
            Some("invalid_cursor")
        } else {
            None
        };
        self.followers += 1;
        let cursor = subscription.after.unwrap_or(self.sequence);
        Ok(Follower {
            subscription,
            cursor,
            refused,
        })
    }

    pub fn leave(&mut self, _follower: Follower) {
        self.followers -= 1;
        self.left += 1;
    }

    pub fn read(&mut self, follower: &mut Follower) -> Vec<Map<String, Value>> {
        let mut read = Vec::new();
        if let Some(reason) = follower.refused.take() {
            let after = follower.subscription.after;
            read.push(self.gap(self.sequence, json!(after), reason));
            follower.cursor = self.sequence;
        }
        let before = self.sequence - self.history.len() as u64;
        if follower.cursor < before {
            read.push(self.gap(before, follower.cursor.into(), "history_evicted"));
            follower.cursor = before;
        }
        let seen = (follower.cursor - before) as usize;
        read.extend(
            self.history
                .range(seen..)
                .filter_map(|entry| project(entry, &follower.subscription)),
        );
        follower.cursor = self.sequence;
        read
    }

    fn gap(&mut self, sequence: u64, after: Value, reason: &str) -> Map<String, Value> {
        self.gaps += 1;
        Map::from_iter([
            ("sequence".to_owned(), sequence.into()),
            ("instance_id".to_owned(), self.instance.as_str().into()),
            ("topic".to_owned(), "gap".into()),
            ("after".to_owned(), after),
            ("reason".to_owned(), reason.into()),
            ("snapshot_required".to_owned(), true.into()),
        ])
    }

    pub fn health(&self) -> Value {
        json!({
            "active_subscribers": self.followers,
            "retained_events": self.history.len(),
            "history_capacity": HISTORY,
            "latest_sequence": self.sequence,
            "oldest_sequence": self.sequence - self.history.len() as u64 + 1,
            "evicted_events": self.sequence - self.history.len() as u64,
            "subscriber_gaps": self.gaps,
            "disconnected_consumers": self.left,
            "restart_resets_history": true,
        })
    }
}

fn spoken(turn: &Turn) -> bool {
    !turn.typed() && turn.channel == Channel::Own
}

fn project(entry: &Map<String, Value>, subscription: &Subscription) -> Option<Map<String, Value>> {
    let topic = entry
        .get("topic")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let listed =
        subscription.topics.is_empty() || subscription.topics.iter().any(|wanted| wanted == topic);
    let wanted = subscription.channel.map(|channel| channel.as_str());
    let channel = entry.get("channel").and_then(Value::as_str);
    if !listed || (wanted.is_some() && channel.is_some() && channel != wanted) {
        return None;
    }
    let mut entry = entry.clone();
    let text = match topic {
        "transcript" => subscription.include_transcripts,
        "translation" => subscription.include_translations,
        _ => false,
    };
    if !text {
        entry.shift_remove("text");
    }
    Some(entry)
}
