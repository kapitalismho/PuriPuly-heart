use puripuly_base::Time;
use puripuly_messages::{Map, OperationStatus};
use serde_json::{Value, json};

use super::{
    Act, Effect, Job, KEPT_OPERATIONS, Machine, Offer, Order, Purpose, Reply, ReportState, Running,
    Scope, TOLD_OPERATIONS, joined, no_card, outcome, status, text,
};
use crate::app::Done;
use crate::context::{self, Known, MODULES, Seen};
use crate::conversation::NOTICE;
use crate::project::{self, at};
use crate::proposal::{self, Card, Draft};
use crate::tools::Action;

impl Machine {
    pub(super) fn propose(
        &mut self,
        action: &'static Action,
        arguments: &Map,
        seen: &Seen,
    ) -> Value {
        let known = self.known.as_ref();
        let drafts = proposal::drafts(action, arguments, seen, known, self.words());
        let (revision, mut drafts) = match drafts {
            Ok(drafts) => drafts,
            Err(result) => return result,
        };
        self.drop_card();
        if let Some(first) = drafts.pop_front() {
            self.stage_card(revision, first);
        }
        self.queue = drafts;
        self.needs_confirmation()
    }

    pub(super) fn stage_card(&mut self, revision: u64, draft: Draft) {
        let id = self.id();
        self.card = Some(Card {
            id,
            revision,
            draft,
        });
    }

    pub(super) fn needs_confirmation(&self) -> Value {
        json!({
            "status": "needs_confirmation",
            "confirmation": self.card.as_ref().map(Card::to_model),
        })
    }

    pub(super) fn read_operation(&self, identity: &str) -> Value {
        let mut operations = self.operations.iter().map(|(_, operation)| operation);
        let named =
            operations.find(|operation| *at(receipt(operation), "operation_id") == identity);
        match named {
            Some(operation) => told_operation(operation),
            None => json!({ "status": "not_retained", "operation_id": identity }),
        }
    }

    pub(super) fn run_command(
        &mut self,
        command: &'static str,
        arguments: Map,
        call: &str,
    ) -> Result<Running, Value> {
        let signature = json!([command, arguments]).to_string();
        let same = |act: &Act| matches!(&act.purpose, Purpose::Command { signature: known } if *known == signature);
        if let Some((job, _)) = self.acts.iter().find(|(_, act)| same(act)) {
            return Ok(Running::Act(*job));
        }
        let job = self.job();
        self.acts.insert(
            job,
            Act {
                request_id: call.to_owned(),
                tool: command,
                purpose: Purpose::Command { signature },
            },
        );
        self.push(Effect::Act(
            job,
            Order {
                command,
                arguments,
                request_id: call.to_owned(),
                revision: None,
                then_settings: false,
            },
        ));
        Ok(Running::Act(job))
    }

    pub(super) fn submitted(&mut self, job: Job, receipt: Map) {
        let Some(act) = self.acts.get(&job) else {
            return;
        };
        let mut action = Map::new();
        action.insert("tool".into(), act.tool.into());
        action.insert("action_id".into(), act.request_id.as_str().into());
        action.insert("phase".into(), "submitted".into());
        match &act.purpose {
            Purpose::Command { .. } => {}
            Purpose::Apply { card, .. } => {
                action.insert("changes".into(), card.draft.changes.clone().into());
                action.insert("expected_revision".into(), card.revision.into());
            }
            Purpose::CardCommand { .. } => return,
        }
        let receipt = project::operation(&receipt.into(), act.tool);
        action.insert("receipt".into(), receipt);
        self.record_action(action);
    }

    pub(super) fn finished(
        &mut self,
        now: Time,
        job: Job,
        receipt: Option<Map>,
        current: Option<Map>,
    ) {
        let Some(act) = self.acts.remove(&job) else {
            return;
        };
        let mut result = match receipt {
            Some(receipt) => {
                let told = act.told(receipt);
                json!({ "status": status(&told), "receipt": told })
            }
            None => act.purpose.refused(),
        };
        let mut action = Map::new();
        action.insert("action_id".into(), act.request_id.into());
        action.insert("tool".into(), act.tool.into());
        action.insert("phase".into(), "completed".into());
        match act.purpose {
            Purpose::Command { .. } => {
                action.insert("result".into(), result.clone());
                self.record_action(action);
                self.command_finished(job, &result);
            }
            Purpose::Apply {
                card,
                proposal,
                reply,
            } => {
                result["changes"] = card.draft.changes.clone().into();
                match &current {
                    Some(current) => {
                        self.known = Some(Known {
                            revision: current.get("revision").and_then(Value::as_u64),
                            settings: context::settings(current),
                        });
                        result["context"] = context::after_change(current);
                    }
                    None => result["context_unavailable"] = true.into(),
                }
                if !card.draft.route_effects.is_empty() {
                    result["route_effects"] = card.draft.route_effects.clone().into();
                }
                let ours = proposal == self.proposal && !self.closed;
                let revision = at(at(&result, "receipt"), "revision").as_u64();
                let mut resume = ours;
                if ours {
                    let next = revision.filter(|_| status(&result) == "applied");
                    match next.and_then(|revision| Some((revision, self.queue.pop_front()?))) {
                        Some((revision, draft)) => {
                            self.stage_card(revision, draft);
                            result["confirmation"] =
                                self.card.as_ref().map(Card::to_model).unwrap_or_default();
                            resume = false;
                        }
                        None => self.queue.clear(),
                    }
                }
                let changed = card.draft.changes != card.draft.previous;
                action.insert("changed".into(), changed.into());
                action.insert("result".into(), result.clone());
                self.record_action(action);
                self.confirmed(now, reply, &card, &result, resume);
            }
            Purpose::CardCommand { card, reply } => {
                if let Some((command, _)) = &card.draft.command {
                    result["command"] = (*command).into();
                }
                result["changes"] = card.draft.changes.clone().into();
                action.insert("result".into(), result.clone());
                self.record_action(action);
                self.confirmed(now, reply, &card, &result, true);
            }
        }
    }

    fn command_finished(&mut self, job: Job, result: &Value) {
        let Some((id, name, Running::Act(expected))) = self.running() else {
            return;
        };
        if *expected != job {
            return;
        }
        let topic = self.working_on.as_ref().and_then(|(_, topic)| *topic);
        let told = context::plain_evidence(result);
        self.record_result(&id, &name, topic, &told);
        self.ran(&name, &told);
        self.run_next();
    }

    fn record_action(&mut self, action: Map) {
        let identity = text(&action, "action_id").to_owned();
        let mut recorded = Map::from_iter([("type".to_owned(), "app_operation".into())]);
        recorded.extend(action.clone());
        self.conversation.record(recorded.into());
        let result = action.get("result").unwrap_or(&Value::Null);
        let changed = action.get("changed") == Some(&true.into());
        if changed && matches!(status(result), "applied" | "degraded") {
            self.changes.push_back(action.clone().into());
            if self.changes.len() > TOLD_OPERATIONS {
                self.changes.pop_front();
            }
        }
        match self.operations.iter_mut().find(|(id, _)| *id == identity) {
            Some((_, operation)) => operation.extend(action),
            None => self.operations.push((identity, action)),
        }
        if self.operations.len() > KEPT_OPERATIONS
            && let Some(oldest) = self
                .operations
                .iter()
                .position(|(_, operation)| !is_pending(operation))
        {
            self.operations.remove(oldest);
        }
    }

    pub(super) fn confirm(&mut self, reply: Reply, id: &str) {
        let Some(card) = self.card.take_if(|card| card.id == id) else {
            return self.answer(reply, outcome(&no_card()));
        };
        self.confirming
            .insert(card.id.clone(), self.scope_of(&card));
        self.card_scope = None;
        let job = self.job();
        let request_id = self.id();
        let (tool, arguments) = match &card.draft.command {
            Some((command, arguments)) => (*command, arguments.clone()),
            None => {
                let changes = card.draft.changes.clone();
                (
                    "settings.apply",
                    Map::from_iter([("changes".into(), changes.into())]),
                )
            }
        };
        let is_command = card.draft.command.is_some();
        let order = Order {
            command: tool,
            arguments,
            request_id: request_id.clone(),
            revision: Some(card.revision),
            then_settings: !is_command,
        };
        let purpose = match is_command {
            true => {
                self.queue.clear();
                Purpose::CardCommand { card, reply }
            }
            false => Purpose::Apply {
                card,
                proposal: self.proposal,
                reply,
            },
        };
        self.acts.insert(
            job,
            Act {
                request_id,
                tool,
                purpose,
            },
        );
        self.push(Effect::Act(job, order));
    }

    fn scope_of(&self, card: &Card) -> Scope {
        let scope = match &self.card_scope {
            Some((id, scope)) if *id == card.id => scope.clone(),
            _ => Scope {
                modules: MODULES.to_vec(),
                ..Scope::default()
            },
        };
        Scope {
            modules: joined(&scope, &context::about_card(&card.to_model())),
            ..scope
        }
    }

    fn decline(&mut self, now: Time, id: &str) {
        let Some(card) = self.card.take_if(|card| card.id == id) else {
            return;
        };
        self.drop_card();
        let mut result = json!({ "status": "declined", "changes": card.draft.changes });
        match &card.draft.command {
            Some((command, _)) => result["command"] = (*command).into(),
            None => result["revision"] = card.revision.into(),
        }
        self.quiet_notice(now, &confirmation(id, &result));
    }

    fn confirmed(&mut self, now: Time, reply: Reply, card: &Card, result: &Value, resume: bool) {
        if matches!(status(result), "applied" | "degraded") {
            let label = crate::chat::applied(self.words(), &card.draft.changes);
            self.applied.extend(label);
        }
        self.answer(reply, outcome(result));
        let Some(scope) = self.confirming.remove(&card.id) else {
            return;
        };
        if let (Some(next), Value::Object(_)) = (&self.card, at(result, "confirmation")) {
            let modules = joined(&scope, &context::about_card(&next.to_model()));
            let id = next.id.clone();
            self.card_scope = Some((
                id,
                Scope {
                    modules,
                    ..scope.clone()
                },
            ));
        }
        let text = confirmation(&card.id, result);
        match resume {
            true => self.accept_notice(now, text, scope),
            false => self.quiet_notice(now, &text),
        }
    }

    pub(super) fn dismiss(&mut self, now: Time, reply: Reply, id: &str) {
        let shown = crate::chat::cards(self);
        let Some(card) = shown.iter().find(|card| crate::chat::card_id(card) == id) else {
            let done = Done::new(OperationStatus::Rejected).code("stale_card");
            return self.answer(reply, done);
        };
        match card {
            puripuly_messages::ChatCard::Change(_) => self.decline(now, id),
            puripuly_messages::ChatCard::KeyEntry(_) => self.cancel_entry(now, id),
            puripuly_messages::ChatCard::Report(_) => {
                let offered =
                    |offer: &&mut Offer| offer.id == id && offer.state == ReportState::Offered;
                if let Some(offer) = self.offers.iter_mut().find(offered) {
                    offer.state = ReportState::Rejected;
                    let text = format!("{NOTICE} support_report offer_id={id} result=declined");
                    self.quiet_notice(now, &text);
                }
            }
            _ => {}
        }
        self.dismissed.push(id.to_owned());
        self.answer(reply, Done::applied());
    }

    pub(super) fn drop_card(&mut self) {
        self.card = None;
        self.card_scope = None;
        self.queue.clear();
        self.proposal += 1;
    }
}

impl Act {
    fn told(&self, receipt: Map) -> Value {
        let receipt = receipt.into();
        match self.purpose {
            Purpose::CardCommand { .. } => project::receipt(&receipt).into(),
            _ => project::operation(&receipt, self.tool),
        }
    }
}

impl Purpose {
    fn refused(&self) -> Value {
        match self {
            Self::Command { .. } => json!({ "status": "not_executed", "code": "app_refused" }),
            Self::Apply { .. } => json!({
                "status": "failed",
                "error": { "code": "settings_operation_unavailable" },
            }),
            Self::CardCommand { .. } => {
                json!({ "status": "failed", "code": "control_operation_unavailable" })
            }
        }
    }
}

pub(super) fn is_pending(operation: &Map) -> bool {
    text(operation, "phase") == "submitted"
}

fn receipt(operation: &Map) -> &Value {
    let told = operation
        .get("result")
        .and_then(|result| result.get("receipt"));
    told.or(operation.get("receipt")).unwrap_or(&Value::Null)
}

fn told_operation(operation: &Map) -> Value {
    match operation.get("result") {
        Some(result) => context::plain_evidence(result),
        None => json!({ "status": "pending", "receipt": receipt(operation) }),
    }
}

fn confirmation(id: &str, result: &Value) -> String {
    format!(
        "{NOTICE} confirmation {}",
        json!({ "card_id": id, "result": result })
    )
}
