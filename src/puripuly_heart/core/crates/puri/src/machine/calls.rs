use std::sync::Arc;

use puripuly_messages::Map;
use serde_json::{Value, json};

use super::{
    Call, Effect, EntryState, Job, KeyEntry, Link, Machine, Offer, ReportState, Resolved, Running,
    Scope, Stage, Turn, Used, joined, no_card, status, text,
};
use crate::context::{self, Look, Seen, ordered};
use crate::project::{self, at};
use crate::proposal;
use crate::provider::{self, ACCOUNT_ACTIONS};
use crate::tools::{self, Action, Handler};

impl Machine {
    pub(super) fn usable(&self, calls: &[Map]) -> bool {
        let id = |call: &Map| text(call, "call_id").to_owned();
        let earlier = |id: &str| {
            let items = self.conversation.items().iter();
            let mut calls = items.filter(|item| *at(item, "type") == "function_call");
            calls.any(|call| *at(call, "call_id") == id)
        };
        calls.iter().enumerate().all(|(index, call)| {
            let own = id(call);
            text(call, "status") == "completed"
                && !own.is_empty()
                && !calls[..index].iter().any(|call| id(call) == own)
                && !earlier(&own)
        })
    }

    pub(super) fn refuse_all(&mut self, calls: &[Map], result: &Value) {
        for call in calls {
            self.record_result(text(call, "call_id"), text(call, "name"), None, result);
        }
    }

    pub(super) fn start_work(&mut self) {
        let first = self.jobs;
        let Some(Turn {
            stage: Stage::Working(work),
            ..
        }) = &mut self.turn
        else {
            return;
        };
        let looks: Option<Vec<Look>> = work
            .calls
            .iter()
            .map(|call| match &call.resolved {
                Resolved::Run(action, arguments)
                    if call.name == "read_app" && action.handler == Handler::Context =>
                {
                    Some(look(action, arguments))
                }
                _ => None,
            })
            .collect();
        let Some(looks) = looks.filter(|looks| looks.len() > 1) else {
            return self.run_next();
        };
        self.jobs += looks.len() as u64;
        let numbered = looks.into_iter().zip(first + 1..);
        work.together = numbered.map(|(look, job)| (job, look, None)).collect();
        self.working_on = work
            .together
            .first()
            .map(|(_, look, _)| ("read_app".to_owned(), Some(look.topic)));
        for (job, look, _) in &work.together {
            self.effects.push(Effect::Look(*job, look.clone()));
        }
    }

    pub(super) fn found_together(&mut self) {
        let Some(Turn {
            stage: Stage::Working(work),
            ..
        }) = &mut self.turn
        else {
            return;
        };
        let work = std::mem::take(work);
        for (call, (_, look, seen)) in work.calls.iter().zip(&work.together) {
            if let Some(seen) = seen {
                self.record_look(&call.id, &call.name, look, seen, false);
            }
        }
        self.respond();
    }

    pub(super) fn run_next(&mut self) {
        loop {
            let Some(Turn {
                stage: Stage::Working(work),
                ..
            }) = &mut self.turn
            else {
                return;
            };
            let Some(call) = work.calls.get(work.at) else {
                return self.respond();
            };
            let (id, name) = (call.id.clone(), call.name.clone());
            let resolved = call.resolved.clone();
            if let Some(code) = work.blocked.filter(|_| name != "read_app") {
                let result = json!({ "status": "not_executed", "code": code });
                work.at += 1;
                self.record_result(&id, &name, None, &result);
                continue;
            }
            let (action, arguments) = match resolved {
                Resolved::Refused(result) => {
                    self.record_result(&id, &name, None, &result);
                    self.ran(&name, &result);
                    continue;
                }
                Resolved::Run(action, arguments) => (action, arguments),
            };
            self.working_on = Some((name.clone(), Some(action.value)));
            let running = match self.run(action, arguments, &id) {
                Ok(running) => running,
                Err(result) => {
                    self.record_result(&id, &name, Some(action.value), &result);
                    self.ran(&name, &result);
                    continue;
                }
            };
            if let Some(Turn {
                stage: Stage::Working(work),
                ..
            }) = &mut self.turn
            {
                work.running = Some(running);
            }
            return;
        }
    }

    pub(super) fn ran(&mut self, family: &str, result: &Value) {
        let Some(Turn {
            stage: Stage::Working(work),
            ..
        }) = &mut self.turn
        else {
            return;
        };
        work.at += 1;
        work.running = None;
        match status(result) {
            "needs_confirmation" => work.blocked = Some("confirmation_pending"),
            "pending" | "action_required" | "failed" | "rejected" | "unavailable" | "cancelled"
            | "interrupted" | "degraded" | "partial" | "persistence_failed" | "not_executed" => {
                work.blocked = Some(match family {
                    "read_app" => "read_failed",
                    _ => "previous_call_blocked",
                });
            }
            _ if *at(result, "controls_staged") == true => {
                work.blocked = Some("user_action_required");
            }
            _ => {}
        }
    }

    fn run(
        &mut self,
        action: &'static Action,
        arguments: Map,
        call: &str,
    ) -> Result<Running, Value> {
        match action.handler {
            Handler::Context => {
                let look = look(action, &arguments);
                let job = self.job();
                self.push(Effect::Look(job, look.clone()));
                Ok(Running::Look(job, look))
            }
            Handler::Query(name) => {
                let job = self.job();
                self.push(Effect::Ask(job, vec![name]));
                Ok(Running::Query(job, name))
            }
            Handler::Settings => {
                let job = self.job();
                let nothing = Map::new();
                let changes = arguments.get("changes").and_then(Value::as_object);
                let questions = proposal::questions(changes.unwrap_or(&nothing));
                self.push(Effect::Ask(job, questions));
                Ok(Running::Propose(job, action, arguments))
            }
            Handler::Card(command) => {
                let job = self.job();
                let question = proposal::command_question(command, &arguments);
                let questions = std::iter::once("settings.current").chain(question);
                self.push(Effect::Ask(job, questions.collect()));
                Ok(Running::Card(job, command, arguments))
            }
            Handler::Command(command, binding) => {
                let bound = binding
                    .iter()
                    .map(|(name, given)| ((*name).into(), (*given).into()));
                let arguments: Map = bound.chain(arguments).collect();
                self.run_command(command, arguments, call)
            }
            Handler::Operation => Err(self.read_operation(text(&arguments, "operation_id"))),
            Handler::Navigation => self.navigate(&arguments),
            Handler::Setup => Err(self.setup(action, text(&arguments, "provider"))),
            Handler::Report => Err(self.offer_report(text(&arguments, "summary"))),
            Handler::Withdraw => {
                let id = text(&arguments, "card_id");
                Err(match self.card.take_if(|card| card.id == id) {
                    Some(card) => {
                        self.drop_card();
                        json!({ "status": "withdrawn", "card_id": card.id })
                    }
                    None => no_card(),
                })
            }
        }
    }

    fn setup(&mut self, action: &Action, name: &str) -> Value {
        let Some(provider) = provider::find(name) else {
            return tools::rejected("invalid_arguments", "Provide only a supported provider.");
        };
        let mut result = tools::setup(provider, self.navigated.get(name));
        if action.family == "open_app" {
            self.stage_setup(provider);
            result["controls_staged"] = true.into();
            result["displayed"] = false.into();
        }
        result
    }

    pub(super) fn stage_setup(&mut self, provider: &'static provider::Provider) {
        let generation = self.generation;
        let id = format!("secure-{generation}-{}", provider.id);
        for entry in &mut self.entries {
            if entry.provider != provider {
                entry.state = EntryState::Over;
                self.links
                    .retain(|link| link.entry.as_ref() != Some(&entry.id));
            }
        }
        if self.entries.iter().any(|entry| entry.id == id) {
            return;
        }
        for (kind, _) in provider.links {
            let action = provider.action(kind);
            self.links.push(Link {
                id: format!("{generation}:{action}"),
                action,
                provider: provider.id,
                kind,
                shown: false,
                entry: Some(id.clone()),
            });
        }
        self.entries.push(KeyEntry {
            id,
            provider,
            state: EntryState::Pending,
            failed: false,
        });
    }

    fn stage_accounts(&mut self) -> bool {
        let generation = self.generation;
        let mut staged = false;
        for action in &ACCOUNT_ACTIONS {
            let id = format!("{generation}:{}", action.id);
            if self.links.iter().any(|link| link.id == id) {
                continue;
            }
            staged = true;
            self.links.push(Link {
                id,
                action: action.id.to_owned(),
                provider: action.provider,
                kind: action.kind,
                shown: false,
                entry: None,
            });
        }
        staged
    }

    fn offer_report(&mut self, summary: &str) -> Value {
        if summary.trim().is_empty() {
            return json!({ "status": "rejected", "code": "invalid_tool_call" });
        }
        let staged = |offer: &&Offer| offer.state == ReportState::Pending;
        if let Some(offer) = self.offers.iter().find(staged) {
            return json!({ "status": offer.state.as_str(), "offer_id": offer.id });
        }
        let id = format!("support-{}", self.offers.len() + 1);
        let result = json!({ "status": "pending", "offer_id": id });
        self.offers.push(Offer {
            id,
            summary: summary.to_owned(),
            message: None,
            state: ReportState::Pending,
            ticket: None,
            archive: Arc::default(),
            made: None,
            displayed: false,
            clicked: false,
        });
        result
    }

    fn navigate(&mut self, arguments: &Map) -> Result<Running, Value> {
        let section = text(arguments, "section").to_owned();
        let named = arguments.get("provider").and_then(Value::as_str);
        let provider = named.and_then(provider::find);
        if provider.is_some() && section != "api" {
            return Err(tools::rejected(
                "invalid_arguments",
                "Unsupported provider or settings section.",
            ));
        }
        if let Some(provider) = provider {
            self.watched = Some((provider.id, self.scope.clone()));
        }
        let job = self.job();
        let named = provider.map(|provider| provider.id.to_owned());
        self.push(Effect::OpenSettings(job, section.clone(), named.clone()));
        Ok(Running::Open(job, named))
    }

    pub(super) fn opened(&mut self, job: Job, opened: bool) {
        let Some((id, name, Running::Open(expected, provider))) = self.running() else {
            return;
        };
        if *expected != job {
            return;
        }
        let provider = provider.clone();
        let visible = opened && provider.is_some();
        let mut result = json!({
            "opened": opened,
            "field_visible": visible,
            "completion_observable": provider.is_some(),
            "verification_available": visible,
            "status": if opened { "opened" } else { "unavailable" },
        });
        if let Some(provider) = provider {
            let mut told = result.clone();
            told["source"] = "last_navigation".into();
            self.navigated.insert(provider, told);
        }
        if opened {
            result["controls_staged"] = true.into();
        }
        self.record_result(&id, &name, Some("settings"), &result);
        self.ran(&name, &result);
        self.run_next();
    }

    pub(super) fn running(&self) -> Option<(String, String, &Running)> {
        let Stage::Working(work) = &self.turn.as_ref()?.stage else {
            return None;
        };
        let call = work.calls.get(work.at)?;
        Some((call.id.clone(), call.name.clone(), work.running.as_ref()?))
    }

    pub(super) fn found_alone(&mut self, job: Job, seen: &Seen) {
        let Some(Turn {
            stage: Stage::Working(work),
            ..
        }) = &mut self.turn
        else {
            return;
        };
        let expected = match &work.running {
            Some(
                Running::Look(at, _)
                | Running::Query(at, _)
                | Running::Propose(at, ..)
                | Running::Card(at, ..),
            ) => *at,
            _ => return,
        };
        if expected != job {
            return;
        }
        let Some(running) = work.running.take() else {
            return;
        };
        let call = &work.calls[work.at];
        let (id, name) = (call.id.clone(), call.name.clone());
        let topic = match &call.resolved {
            Resolved::Run(action, _) => Some(action.value),
            Resolved::Refused(_) => None,
        };
        let result = match running {
            Running::Look(_, look) => {
                let result = self.record_look(&id, &name, &look, seen, name == "open_app");
                self.ran(&name, &result);
                return self.run_next();
            }
            Running::Query(_, query) => match seen.answers.get(query) {
                Some(answer) => json!({
                    "status": "observed",
                    "result": project::query(query, &answer.clone().into()),
                }),
                None => json!({ "status": "unavailable", "code": "query_unavailable" }),
            },
            Running::Propose(_, action, arguments) => self.propose(action, &arguments, seen),
            Running::Card(_, command, arguments) => {
                match proposal::command_draft(command, arguments, seen) {
                    Ok((revision, draft)) => {
                        self.drop_card();
                        self.stage_card(revision, draft);
                        self.needs_confirmation()
                    }
                    Err(result) => result,
                }
            }
            Running::Act(_) | Running::Open(..) => return,
        };
        self.record_result(&id, &name, topic, &result);
        self.ran(&name, &result);
        self.run_next();
    }

    fn record_look(
        &mut self,
        id: &str,
        name: &str,
        look: &Look,
        seen: &Seen,
        stage: bool,
    ) -> Value {
        self.observe(seen);
        let staged = stage && look.topic == "accounts" && self.stage_accounts();
        let modules = context::about_topic(look.topic);
        let view = context::model_context(look, &modules, seen, &self.around(), self.words());
        let view = self.conversation.news(view, staged.then_some("accounts"));
        let none = |name: &str| match view.get(name) {
            Some(Value::Array(items)) => items.is_empty(),
            Some(Value::Object(items)) => items.is_empty(),
            _ => true,
        };
        let unchanged = none("missing")
            && none("catalogs")
            && view.get("unchanged").is_some()
            && view.get("unchanged") == view.get("modules");
        let mut result = json!({
            "status": if unchanged { "unchanged" } else { "observed" },
            "context": view,
        });
        if staged {
            result["controls_staged"] = true.into();
            result["displayed"] = false.into();
        }
        self.record_result(id, name, Some(look.topic), &result);
        self.conversation.remember(&view);
        result
    }

    pub(super) fn record_result(
        &mut self,
        id: &str,
        name: &str,
        topic: Option<&'static str>,
        result: &Value,
    ) {
        if matches!(status(result), "observed" | "unchanged") {
            let looked = at(at(result, "context"), "modules").as_array();
            let looked = looked.into_iter().flatten().filter_map(Value::as_str);
            let modules: Vec<&str> = self.scope.modules.iter().copied().chain(looked).collect();
            if !modules.is_empty() {
                self.scope.modules = ordered(modules);
            }
        }
        if status(result) == "needs_confirmation"
            && let Some(card) = &self.card
        {
            let modules = joined(&self.scope, &context::about_card(&card.to_model()));
            let scope = Scope {
                modules,
                ..self.scope.clone()
            };
            self.card_scope = Some((card.id.clone(), scope));
        }
        self.conversation.append_recorded(json!({
            "type": "function_call_output",
            "call_id": id,
            "output": result.to_string(),
        }));
        self.used.push(Used {
            family: name.to_owned(),
            topic,
            status: status(result).to_owned(),
        });
    }
}

pub(super) fn resolve(call: &Map) -> Call {
    let name = text(call, "name").to_owned();
    let known = tools::FAMILIES.iter().any(|(family, ..)| *family == name);
    let arguments = serde_json::from_str(text(call, "arguments"));
    let resolved = match arguments {
        Ok(Value::Object(arguments)) if known => {
            let accepted = tools::select(&name, &arguments)
                .and_then(|action| Some((action, action.accepts(arguments)?)));
            match accepted {
                Some((action, arguments)) => Resolved::Run(action, arguments),
                None => Resolved::Refused(json!({
                    "status": "rejected",
                    "code": "invalid_tool_call",
                    "explanation": "Choose a supported action and supply only its applicable fields; omit nulls.",
                })),
            }
        }
        _ => Resolved::Refused(json!({ "status": "rejected", "code": "invalid_tool_call" })),
    };
    Call {
        id: text(call, "call_id").to_owned(),
        name,
        resolved,
    }
}

fn look(action: &Action, arguments: &Map) -> Look {
    let named = |name: &str| arguments.get(name)?.as_str().map(str::to_owned);
    Look {
        topic: action.value,
        diagnostic_id: named("diagnostic_id"),
        operation_id: named("operation_id"),
        after: arguments.get("after").and_then(Value::as_u64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::stand_in::{WORLD, known};

    #[test]
    fn every_call_is_taken_as_in_python() {
        let exported = include_str!("../../../../../../../protocol/values/puri/calls.json");
        let exported: Value = serde_json::from_str(exported).unwrap();
        let mut seen = Seen::default();
        let choices = WORLD["settings.choices"].as_object().unwrap().clone();
        seen.answers.insert("settings.choices", choices);
        for row in exported["calls"].as_array().unwrap() {
            let call = json!({ "name": row["tool"], "arguments": row["arguments"].to_string() });
            let answer = match resolve(call.as_object().unwrap()).resolved {
                Resolved::Refused(answer) => answer,
                Resolved::Run(action, arguments) if action.handler == Handler::Settings => {
                    proposal::drafts(action, &arguments, &seen, None, &known).unwrap_err()
                }
                Resolved::Run(_, arguments) => json!({ "takes": arguments }),
            };
            assert_eq!(
                answer, row["answer"],
                "{} {}",
                row["tool"], row["arguments"]
            );
        }
    }
}
