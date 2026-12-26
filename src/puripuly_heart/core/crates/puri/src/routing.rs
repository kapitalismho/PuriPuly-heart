use puripuly_messages::Map;
use puripuly_relay::{Effort, Route};
use serde_json::{Value, json};

use crate::context::{MODULES, Modules};
use crate::conversation::{Conversation, Role, user};

const RECENT: usize = 4;
const LONGEST_RECENT: usize = 600;
pub(crate) const LONGEST_SUMMARY: usize = 240;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Relation {
    New,
    Continue,
    Unclear,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Decision {
    pub route: Route,
    pub effort: Effort,
    pub modules: Option<Modules>,
    pub relation: Relation,
    pub source: &'static str,
    pub reason: Option<&'static str>,
}

impl Relation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::New => "new",
            Self::Continue => "continue",
            Self::Unclear => "unclear",
        }
    }
}

impl Decision {
    pub fn fallback(reason: &'static str) -> Self {
        Self {
            source: "fallback",
            reason: Some(reason),
            ..Self::given("fallback", Effort::High, Route::Unclear)
        }
    }

    pub fn given(source: &'static str, effort: Effort, route: Route) -> Self {
        Self {
            route,
            effort,
            modules: None,
            relation: Relation::Unclear,
            source,
            reason: None,
        }
    }

    pub fn brief(&self) -> bool {
        matches!(self.route, Route::Social | Route::OutOfScope)
    }

    pub fn read(answer: &Map) -> Self {
        let Some(Value::Array(answers)) = answer.get("answers") else {
            return Self::fallback("invalid_classification");
        };
        let name = |answer: &Value| answer.get("name")?.as_str().map(str::to_owned);
        let about_context = |answer: &Value| {
            name(answer).is_some_and(|name| {
                let module = name.strip_prefix("context_");
                module.is_some_and(|name| name == "relation" || MODULES[1..].contains(&name))
            })
        };
        let refused = |answer: &&Value| {
            answer.get("type").and_then(Value::as_str) == Some("refusal") && !about_context(answer)
        };
        if answers.iter().any(|answer| refused(&answer)) {
            return Self {
                effort: Effort::Low,
                route: Route::OutOfScope,
                ..Self::fallback("classification_refused")
            };
        }
        let chosen = |wanted: &str| {
            let mut named = answers
                .iter()
                .filter(|answer| name(answer).as_deref() == Some(wanted));
            let only = named.next().filter(|_| named.next().is_none())?;
            let kind = only.get("type")?.as_str()?;
            only.get("choice")?.as_str().filter(|_| kind == "choice")
        };
        let route = match chosen("route") {
            Some("work") => Route::Work,
            Some("social") => Route::Social,
            Some("out_of_scope") => Route::OutOfScope,
            Some("unclear") => Route::Unclear,
            _ => return Self::fallback("invalid_route"),
        };
        let effort = match chosen("effort") {
            Some("low") => Some(Effort::Low),
            Some("medium") => Some(Effort::Medium),
            Some("high") => Some(Effort::High),
            _ => None,
        };
        let brief = matches!(route, Route::Social | Route::OutOfScope);
        let settled = match brief {
            true => Effort::Low,
            false => effort.unwrap_or(Effort::High),
        };
        let mut decision = Self::given("model", settled, route);
        if effort.is_none() {
            decision.source = "fallback";
            decision.reason = Some("invalid_effort");
        } else if route == Route::Work {
            decision.select(chosen);
        }
        decision
    }

    fn select<'a>(&mut self, chosen: impl Fn(&str) -> Option<&'a str>) {
        let choices: Option<Vec<_>> = MODULES[1..]
            .iter()
            .map(|module| Some((*module, chosen(&format!("context_{module}"))?)))
            .collect();
        let (Some(choices), Some(relation)) = (choices, chosen("context_relation")) else {
            self.reason = Some("invalid_context_selection");
            return;
        };
        self.relation = match relation {
            "new" => Relation::New,
            "continue" => Relation::Continue,
            _ => {
                self.reason = Some("unclear_context_relation");
                return;
            }
        };
        let decided = |(_, choice): &(&str, &str)| matches!(*choice, "include" | "omit");
        if !choices.iter().all(decided) {
            self.reason = Some("unclear_context_selection");
            return;
        }
        let included = choices.iter().filter(|(_, choice)| *choice == "include");
        let included = included.map(|(module, _)| *module);
        self.modules = Some(std::iter::once("core").chain(included).collect());
    }
}

pub(crate) fn shortened(text: &str, most: usize) -> &str {
    let end = text.char_indices().nth(most).map(|(end, _)| end);
    &text[..end.unwrap_or(text.len())]
}

pub(crate) fn question(
    text: &str,
    conversation: &Conversation,
    task: Option<&str>,
    last_action: Option<&str>,
    modules: &[&'static str],
) -> Value {
    let recent = conversation.active().rev().filter_map(|said| {
        let role = match said.role {
            Role::User => "user",
            Role::Puri => "assistant",
            Role::Notice | Role::Reset { .. } => return None,
        };
        Some(json!({ "role": role, "content": shortened(&said.text, LONGEST_RECENT) }))
    });
    let mut recent: Vec<_> = recent.take(RECENT).collect();
    recent.reverse();
    let short = |text: &&str| !text.is_empty();
    let asked = json!({
        "current_message": text,
        "recent_messages": recent,
        "active_task": task.filter(short).map(|task| shortened(task, LONGEST_SUMMARY)),
        "last_puri_action": last_action.filter(short).map(|last| shortened(last, LONGEST_SUMMARY)),
        "previous_modules": modules,
    });
    user(&asked.to_string())
}
