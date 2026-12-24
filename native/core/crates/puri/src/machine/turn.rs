use std::sync::Arc;

use puripuly_base::Time;
use puripuly_messages::{Map, OperationStatus};
use puripuly_relay::{Effort, Problem, RelayFailure, Route};
use serde_json::{Value, json};

use super::calls::resolve;
use super::changes::is_pending;
use super::{
    Answer, Asked, COMPONENT, DECIDE_MS, Effect, Entry, EntryState, Job, LONGEST_PROMPT_MS, Live,
    MOST_CALLS, MOST_CALLS_AT_ONCE, Machine, Notice, Offer, Reply, ReportState, Scope, Stage,
    TOLD_OPERATIONS, Turn, Work, joined, text, unusable,
};
use crate::app::Done;
use crate::context::{self, Around, Look, MODULES, Modules, Seen};
use crate::conversation::{Role, user};
use crate::project::at;
use crate::proposal::Card;
use crate::routing::{self, Decision, Relation};
use crate::sentences::Sentences;

impl Machine {
    pub(super) fn interrupt(&mut self) {
        self.withdraw_offer();
        self.entries.clear();
        self.links.clear();
        self.generation += 1;
        self.live = None;
        self.working_on = None;
        let Some(turn) = self.turn.take() else { return };
        self.push(Effect::Quit);
        if turn.waits {
            self.conversation.append(user(&turn.text));
        }
        self.close_calls();
        self.told_turn(
            turn.reply,
            Done::new(OperationStatus::Cancelled).code("cancelled"),
        );
    }

    fn withdraw_offer(&mut self) {
        for offer in &mut self.offers {
            if offer.state == ReportState::Pending {
                offer.state = ReportState::Cancelled;
            }
        }
    }

    pub(super) fn told_turn(&mut self, reply: Option<(Reply, Option<String>)>, done: Done) {
        match reply {
            Some((reply, Some(text))) => {
                self.push(Effect::Answer(reply, Answer::Dictated(done, text)));
            }
            Some((reply, None)) => self.answer(reply, done),
            None => {}
        }
    }

    fn close_calls(&mut self) {
        let items = self.conversation.items().clone();
        let given = |item: &Value| at(item, "call_id").as_str().map(str::to_owned);
        let kind = |item: &&Value, kind: &str| *at(item, "type") == kind;
        let answered: Vec<_> = items
            .iter()
            .filter(|item| kind(item, "function_call_output"))
            .filter_map(given)
            .collect();
        for item in items.iter().filter(|item| kind(item, "function_call")) {
            let Some(id) = given(item).filter(|id| !answered.contains(id)) else {
                continue;
            };
            let name = at(item, "name").as_str().unwrap_or("unknown").to_owned();
            let result = json!({ "status": "cancelled", "code": "turn_cancelled" });
            self.record_result(&id, &name, None, &result);
        }
    }

    pub(super) fn begin(
        &mut self,
        entry: Entry,
        text: String,
        reply: Option<(Reply, Option<String>)>,
        notice: Option<Notice>,
    ) {
        let from_notice = notice.is_some();
        self.generation += 1;
        self.links.clear();
        for entry in std::mem::take(&mut self.entries) {
            if entry.shown() {
                self.stage_setup(entry.provider);
            }
        }
        self.used.clear();
        self.responses = 0;
        let goes_on = from_notice
            || !self.notices.is_empty()
            || !self.quiet.is_empty()
            || self.watched.is_some()
            || self.card.is_some()
            || !self.confirming.is_empty();
        self.conversation.begin(goes_on);
        let mut message = None;
        if let Some(notice) = notice {
            message = Some(notice.index);
            self.append_notice(notice);
        } else {
            while let Some(notice) = self.notices.pop_front() {
                self.scope = Scope {
                    modules: joined(&self.scope, &notice.scope.modules),
                    message: Some(notice.index),
                    summary: notice.scope.summary.clone(),
                };
                self.append_notice(notice);
            }
        }
        self.append_quiet(None);
        self.conversation.trim();
        let gone = |index: usize| self.conversation.said()[index].archived;
        if self.scope.message.is_some_and(gone) {
            self.scope = Scope::default();
        }
        let question = matches!(entry, Entry::Message).then(|| {
            let last = self.last_change();
            routing::question(
                &text,
                &self.conversation,
                self.scope.summary.as_deref(),
                last.as_deref(),
                &self.scope.modules,
            )
        });
        if !from_notice {
            message = Some(self.conversation.display(Role::User, text.clone(), None));
            self.conversation.record(user(&text));
        }
        let job = self.job();
        self.turn = Some(Turn {
            entry,
            text,
            waits: !from_notice,
            message,
            reply,
            question,
            decision: None,
            seen: None,
            calls: 0,
            stage: Stage::Preparing(job),
        });
        if self.exhausted {
            self.append_user();
            self.finish_with(
                "agent_chat.service_allowance_exhausted",
                "service_unavailable",
                None,
            );
            return;
        }
        self.push(Effect::Prepare(job));
    }

    fn last_change(&self) -> Option<String> {
        let last = self.changes.back()?;
        let parts = [
            at(last, "tool"),
            at(last, "phase"),
            at(at(last, "result"), "status"),
        ];
        let parts: Vec<_> = parts.into_iter().filter_map(Value::as_str).collect();
        Some(parts.join(" / "))
    }

    fn append_quiet(&mut self, before: Option<usize>) {
        while let Some((_, item)) = self
            .quiet
            .pop_front_if(|(index, _)| before.is_none_or(|before| *index <= before))
        {
            self.conversation.append(item);
        }
    }

    pub(super) fn append_notice(&mut self, notice: Notice) {
        self.append_quiet(Some(notice.index));
        self.conversation.append(notice.item);
        self.conversation.attach(notice.index);
    }

    fn append_user(&mut self) {
        let Some(turn) = self.turn.as_mut().filter(|turn| turn.waits) else {
            return;
        };
        turn.waits = false;
        let item = user(&turn.text);
        self.conversation.append(item);
    }

    pub(super) fn accept_notice(&mut self, now: Time, text: String, scope: Scope) {
        self.active_at = Some(now);
        let item = user(&text);
        let index = self.conversation.display_alone(Role::Notice, text, None);
        self.conversation.record(item.clone());
        self.push(Effect::Note(json!({
            "kind": "app_notice",
            "text": self.conversation.said()[index].text,
        })));
        self.notices.push_back(Notice {
            item,
            index,
            effort: self.last_effort,
            scope,
        });
    }

    pub(super) fn quiet_notice(&mut self, now: Time, text: &str) {
        self.active_at = Some(now);
        let item = user(text);
        self.conversation.record(item.clone());
        self.quiet.push_back((self.conversation.said().len(), item));
    }

    pub(super) fn settle(&mut self) {
        if self.closed {
            return;
        }
        while self.turn.is_none()
            && self.enabled
            && self.asking.prompt.is_some()
            && let Some(notice) = self.notices.pop_front()
        {
            let entry = Entry::Notice(notice.effort, notice.scope.clone());
            self.begin(entry, String::new(), None, Some(notice));
        }
    }

    pub(super) fn ready(&mut self, now: Time, job: Job, ready: Result<(), RelayFailure>) {
        let Some(turn) = self.turn.as_ref() else {
            return;
        };
        if !matches!(turn.stage, Stage::Preparing(expected) if expected == job) {
            return;
        }
        if self.asking.left() == 0 || now.since(self.asking.started) >= LONGEST_PROMPT_MS {
            return self.failed(Problem::TurnExhausted.into());
        }
        if let Err(failure) = ready {
            return self.failed(failure);
        }
        let look = self.job();
        self.push(Effect::Look(look, self.first_look()));
        let Some(turn) = self.turn.as_mut() else {
            return;
        };
        turn.stage = Stage::Deciding {
            look,
            classify: None,
        };
        let decision = match &turn.entry {
            Entry::Message => return self.classify(now),
            Entry::Error(_) => Decision::given("error", Effort::High, Route::Work),
            Entry::Notice(effort, _) => Decision::given("notice", *effort, Route::Work),
        };
        self.decided(decision);
    }

    fn first_look(&self) -> Look {
        let entry = self.turn.as_ref().map(|turn| &turn.entry);
        Look {
            diagnostic_id: match entry {
                Some(Entry::Error(id)) => Some(id.clone()),
                _ => None,
            },
            ..Look::about("overview")
        }
    }

    fn classify(&mut self, now: Time) {
        let job = self.job();
        let Some(Turn {
            question,
            stage: Stage::Deciding { classify, .. },
            ..
        }) = &mut self.turn
        else {
            return;
        };
        let (Some(question), Some(prompt)) = (question.take(), self.asking.prompt.clone()) else {
            return;
        };
        *classify = Some((job, now.after(DECIDE_MS)));
        self.responses += 1;
        self.push(Effect::Classify(job, prompt, question));
    }

    pub(super) fn classified(&mut self, job: Job, answer: Result<Map, RelayFailure>) {
        let Some(turn) = self.turn.as_mut() else {
            return;
        };
        let Stage::Deciding { classify, .. } = &mut turn.stage else {
            return;
        };
        if classify.take_if(|(expected, _)| *expected == job).is_none() {
            return;
        }
        let decision = match answer {
            Ok(answer) => Decision::read(&answer),
            Err(failure) if failure.problem.told_by_service() => {
                let decision = Decision {
                    source: "error",
                    ..Decision::fallback(failure.problem.as_str())
                };
                self.told_decision(&decision, &[], "unavailable", None);
                return self.failed(failure);
            }
            Err(failure) => {
                if failure.evidence.is_some() {
                    let failure =
                        failure.describe(COMPONENT, "agent_chat", "agent_transport_failed");
                    self.push(Effect::Failed(Box::new(failure), true));
                }
                Decision::fallback("classify_transport_error")
            }
        };
        self.decided(decision);
    }

    fn told_decision(
        &mut self,
        decision: &Decision,
        modules: &[&str],
        source: &str,
        reason: Option<&str>,
    ) {
        let entry = match self.turn.as_ref().map(|turn| &turn.entry) {
            Some(Entry::Error(_)) => "error",
            Some(Entry::Notice(..)) => "notice",
            _ => "message",
        };
        self.push(Effect::Note(json!({
            "kind": "decision",
            "generation": self.generation,
            "entry": entry,
            "source": decision.source,
            "route": decision.route,
            "effort": decision.effort,
            "reason": decision.reason,
            "context_mode": "selected",
            "context_modules": modules,
            "context_source": source,
            "context_reason": reason,
            "context_relation": decision.relation.as_str(),
        })));
    }

    fn select(&self, decision: &Decision) -> (Modules, &'static str, Option<&'static str>) {
        if decision.brief() {
            return (Vec::new(), "brief", None);
        }
        match self.turn.as_ref().map(|turn| &turn.entry) {
            Some(Entry::Error(_)) => return (MODULES.to_vec(), "error", None),
            Some(Entry::Notice(_, scope)) if scope.modules.is_empty() => {
                return (MODULES.to_vec(), "fallback", Some("missing_notice_context"));
            }
            Some(Entry::Notice(_, scope)) => return (scope.modules.clone(), "notice", None),
            _ => {}
        }
        match &decision.modules {
            None => (
                MODULES.to_vec(),
                "fallback",
                Some(decision.reason.unwrap_or("unclear_route")),
            ),
            Some(modules) if decision.relation == Relation::Continue => {
                (joined(&self.scope, modules), "model", None)
            }
            Some(modules) => (modules.clone(), "model", None),
        }
    }

    pub(super) fn decided(&mut self, decision: Decision) {
        let (modules, source, reason) = self.select(&decision);
        self.told_decision(&decision, &modules, source, reason);
        let brief = decision.brief();
        let Some(turn) = self.turn.as_mut() else {
            return;
        };
        let look = match &turn.stage {
            Stage::Deciding { look, .. } => *look,
            _ => return,
        };
        turn.decision = Some(Decision {
            modules: Some(modules),
            ..decision
        });
        if brief {
            if turn.seen.is_none() {
                self.push(Effect::Stop(look));
            }
            self.append_user();
            return self.respond();
        }
        if let Some(seen) = turn.seen.take() {
            self.work(&seen);
        }
    }

    pub(super) fn found(&mut self, job: Job, seen: Box<Seen>) {
        let Some(turn) = self.turn.as_mut() else {
            return;
        };
        match &mut turn.stage {
            Stage::Deciding { look, .. } if *look == job => {
                if turn.decision.is_some() {
                    return self.work(&seen);
                }
                turn.seen = Some(seen);
            }
            Stage::Working(work) => {
                if let Some(slot) = work.together.iter_mut().find(|(at, ..)| *at == job) {
                    slot.2 = Some(seen);
                    if work.together.iter().all(|(.., seen)| seen.is_some()) {
                        self.found_together();
                    }
                    return;
                }
                self.found_alone(job, &seen);
            }
            _ => {}
        }
    }

    fn work(&mut self, seen: &Seen) {
        let Some(turn) = self.turn.as_ref() else {
            return;
        };
        let Some(decision) = turn.decision.clone() else {
            return;
        };
        let modules = decision.modules.unwrap_or_default();
        let before = match &turn.entry {
            Entry::Notice(_, scope) => scope,
            _ => &self.scope,
        };
        let goes_on =
            matches!(turn.entry, Entry::Notice(..)) || decision.relation == Relation::Continue;
        let summary = before.summary.clone().filter(|_| goes_on);
        let summary = summary
            .unwrap_or_else(|| routing::shortened(&turn.text, routing::LONGEST_SUMMARY).to_owned());
        let message = turn.message;
        self.last_effort = decision.effort;
        self.observe(seen);
        self.scope = Scope {
            modules: modules.clone(),
            message,
            summary: Some(summary),
        };
        self.conversation.append(json!({
            "type": "configuration_update",
            "reasoning": { "effort": decision.effort },
        }));
        let look = self.first_look();
        let view = context::model_context(&look, &modules, seen, &self.around(), self.words());
        let view = self.conversation.news(view, None);
        let told = json!({ "app_context": view }).to_string();
        self.conversation.append_recorded(user(&told));
        self.conversation.remember(&view);
        self.append_user();
        self.respond();
    }

    pub(super) fn observe(&mut self, seen: &Seen) {
        if let Some(known) = seen.known() {
            self.known = Some(known);
        }
    }

    pub(super) fn around(&self) -> Around {
        let (pending, finished): (Vec<_>, Vec<_>) = self
            .operations
            .iter()
            .map(|(_, operation)| operation)
            .partition(|operation| is_pending(operation));
        let skipped = finished.len().saturating_sub(TOLD_OPERATIONS);
        let operations = pending
            .into_iter()
            .chain(finished.into_iter().skip(skipped));
        let shown = |offer: &&Offer| {
            let index = offer.message;
            index.is_some_and(|index| !self.conversation.said()[index].archived)
        };
        let reports: Vec<_> = self.offers.iter().filter(shown).collect();
        let skipped = reports.len().saturating_sub(TOLD_OPERATIONS);
        Around {
            activity: self.activity.facts(),
            actions: self.changes.iter().cloned().collect(),
            operations: operations.cloned().map(Value::from).collect(),
            confirmation: self.card.as_ref().map(Card::to_model).unwrap_or_default(),
            reports: reports[skipped..]
                .iter()
                .map(|offer| offer.to_model())
                .collect(),
            exhausted: self.exhausted,
        }
    }

    pub(super) fn respond(&mut self) {
        let job = self.job();
        let (Some(turn), Some(prompt)) = (self.turn.as_mut(), self.asking.prompt.clone()) else {
            return;
        };
        let Some(decision) = &turn.decision else {
            return;
        };
        self.responses += 1;
        let (route, effort) = (decision.route, decision.effort);
        turn.stage = Stage::Answering(job);
        let more = turn.calls < MOST_CALLS && prompt.left() > 1;
        let input = match route {
            Route::OutOfScope => Arc::new(vec![user(&turn.text)]),
            Route::Social => {
                let said = self
                    .conversation
                    .active()
                    .filter_map(|said| match said.role {
                        Role::User => Some(user(&said.text)),
                        Role::Puri => Some(json!({ "role": "assistant", "content": said.text })),
                        _ => None,
                    });
                Arc::new(said.collect())
            }
            _ => self.conversation.items().clone(),
        };
        self.working_on = None;
        self.live = Some(Live {
            id: format!("{}:{}", self.generation, self.responses),
            sentences: Sentences::default(),
        });
        self.push(Effect::Respond(
            job,
            Asked {
                prompt,
                input,
                effort,
                route,
                allow_tools: more && !matches!(route, Route::Social | Route::OutOfScope),
            },
        ));
    }

    pub(super) fn told(&mut self, job: Job, more: &str) {
        let current = |turn: &Turn| matches!(turn.stage, Stage::Answering(at) if at == job);
        if self.turn.as_ref().is_some_and(current)
            && let Some(live) = &mut self.live
        {
            live.sentences.push(more);
        }
    }

    pub(super) fn answered(&mut self, job: Job, answer: Result<Map, RelayFailure>) {
        let Some(turn) = self.turn.as_ref() else {
            return;
        };
        if !matches!(turn.stage, Stage::Answering(at) if at == job) {
            return;
        }
        let route = turn.decision.as_ref().map(|decision| decision.route);
        let mut answer = match answer {
            Ok(answer) => answer,
            Err(failure) => return self.failed(failure),
        };
        let whole = text(&answer, "status") == "completed";
        let output = match answer.remove("output") {
            Some(Value::Array(output)) if output.iter().all(Value::is_object) => output,
            _ => return self.failed(unusable()),
        };
        self.live = None;
        let item_done =
            |item: &Value| matches!(at(item, "status").as_str(), None | Some("completed"));
        let calls: Vec<Map> = output
            .iter()
            .filter(|item| *at(item, "type") == "function_call")
            .filter_map(|item| item.as_object().cloned())
            .collect();
        if !whole || !output.iter().all(item_done) || !self.usable(&calls) {
            return self.finish_with("agent_chat.interrupted", "interrupted", None);
        }
        if !calls.is_empty() && self.asking.left() == 0 {
            return self.failed(Problem::TurnExhausted.into());
        }
        let reply = said(&output);
        if calls.is_empty() && reply.is_empty() {
            return self.finish_with("agent_chat.interrupted", "interrupted", None);
        }
        if route == Some(Route::OutOfScope) {
            if !calls.is_empty() {
                return self.finish_with("agent_chat.interrupted", "interrupted", None);
            }
            self.conversation
                .append_recorded(json!({ "role": "assistant", "content": reply }));
            return self.finish_reply(reply);
        }
        for item in output {
            self.conversation.append_recorded(item);
        }
        if calls.is_empty() {
            return self.finish_reply(reply);
        }
        if route == Some(Route::Social) {
            let result = json!({ "status": "not_executed", "code": "social_turn" });
            self.refuse_all(&calls, &result);
            return self.finish_with("agent_chat.interrupted", "interrupted", None);
        }
        let Some(turn) = self.turn.as_mut() else {
            return;
        };
        if calls.len() > MOST_CALLS_AT_ONCE || turn.calls + calls.len() > MOST_CALLS {
            let result = json!({ "status": "rejected", "code": "tool_limit" });
            self.refuse_all(&calls, &result);
            return self.finish_with("agent_chat.tool_limit", "interrupted", None);
        }
        turn.calls += calls.len();
        let calls: Vec<_> = calls.iter().map(resolve).collect();
        turn.stage = Stage::Working(Work {
            calls,
            ..Work::default()
        });
        self.start_work();
    }

    fn failed(&mut self, failure: RelayFailure) {
        self.append_user();
        self.live = None;
        let problem = failure.problem;
        match problem {
            Problem::AllowanceExhausted => self.exhausted = true,
            Problem::TurnExhausted => {
                if let Some(prompt) = &self.asking.prompt {
                    prompt.exhaust();
                }
            }
            _ => {}
        }
        let (message, status, code) = match problem.told_by_service() {
            true => (
                problem.as_str(),
                "service_unavailable",
                "agent_service_failed",
            ),
            false => {
                let message = match problem {
                    Problem::EdgeChallenge => "edge_challenge",
                    Problem::UnexpectedHtml
                    | Problem::UnexpectedStatus
                    | Problem::InvalidResponse => "unexpected_response",
                    Problem::Proxy => "proxy_failed",
                    Problem::Tls => "tls_failed",
                    Problem::StreamInterrupted | Problem::StreamInvalid => "interrupted",
                    _ => "connection_failed",
                };
                (message, "failed", "agent_transport_failed")
            }
        };
        let failure = failure.describe(COMPONENT, "agent_chat", code);
        let id = failure.id.clone();
        self.push(Effect::Failed(Box::new(failure), false));
        self.finish_with(&format!("agent_chat.{message}"), status, Some(id));
    }

    fn finish_with(&mut self, message: &str, code: &str, diagnostic_id: Option<String>) {
        self.note(message);
        let status = match code {
            "interrupted" => OperationStatus::Cancelled,
            _ => OperationStatus::Failed,
        };
        let mut done = Done::new(status).code(code);
        done.diagnostic_id = diagnostic_id;
        self.finish(done);
    }

    fn finish_reply(&mut self, reply: String) {
        let index = self.conversation.display(Role::Puri, reply, None);
        for offer in &mut self.offers {
            if offer.state == ReportState::Pending {
                offer.message = Some(index);
                offer.state = ReportState::Offered;
            }
        }
        for entry in &mut self.entries {
            if entry.state == EntryState::Pending {
                entry.state = EntryState::Ready;
            }
        }
        for link in &mut self.links {
            link.shown = true;
        }
        self.finish(Done::applied());
    }

    fn finish(&mut self, done: Done) {
        self.withdraw_offer();
        self.live = None;
        self.working_on = None;
        let Some(turn) = self.turn.take() else { return };
        self.push(Effect::Quit);
        self.conversation.trim();
        self.told_turn(turn.reply, done);
    }
}

pub(super) fn said(output: &[Value]) -> String {
    let messages = output
        .iter()
        .filter(|item| *at(item, "type") == "message" && *at(item, "role") == "assistant");
    let parts = messages.filter_map(|item| at(item, "content").as_array());
    let texts = parts.flatten().filter_map(|part| {
        match at(part, "type").as_str() {
            Some("output_text" | "refusal") => {}
            _ => return None,
        }
        part.get("text").or_else(|| part.get("refusal"))?.as_str()
    });
    texts.collect::<Vec<_>>().join("\n")
}
