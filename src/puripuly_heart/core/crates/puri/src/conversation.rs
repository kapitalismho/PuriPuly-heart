use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::sync::Arc;

use puripuly_messages::{Map, Message};
use serde_json::{Value, json};

pub(crate) const NOTICE: &str = "[app notice]";
const MOST_CHARACTERS: usize = 48_000 * 4;
const KEPT_CHARACTERS: usize = 18_000 * 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    User,
    Puri,
    Notice,
    Reset { idle: bool },
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Said {
    pub role: Role,
    pub text: String,
    pub message: Option<Message>,
    pub archived: bool,
}

#[derive(Debug, Default)]
#[cfg_attr(test, derive(Clone))]
struct Group {
    serial: u64,
    items: usize,
    characters: usize,
    messages: Vec<usize>,
}

type Baselines = BTreeMap<String, (Value, u64)>;

#[derive(Debug, Default)]
#[cfg_attr(test, derive(Clone))]
pub(crate) struct Conversation {
    items: Arc<Vec<Value>>,
    said: Vec<Said>,
    archive: Vec<Value>,
    groups: VecDeque<Group>,
    serial: u64,
    modules: Baselines,
    core: Baselines,
    catalogs: Baselines,
}

struct Characters(usize);

impl io::Write for Characters {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 += bytes.iter().filter(|byte| **byte & 0xc0 != 0x80).count();
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn characters(item: &Value) -> usize {
    let mut counted = Characters(0);
    let _ = serde_json::to_writer(&mut counted, item);
    counted.0
}

pub(crate) fn user(text: &str) -> Value {
    json!({ "role": "user", "content": text })
}

impl Said {
    pub fn hidden(&self) -> bool {
        self.role == Role::Notice && self.text.starts_with(NOTICE)
    }
}

impl Conversation {
    pub fn items(&self) -> &Arc<Vec<Value>> {
        &self.items
    }

    pub fn said(&self) -> &[Said] {
        &self.said
    }

    pub fn archive(&self) -> &[Value] {
        &self.archive
    }

    pub fn active(&self) -> impl DoubleEndedIterator<Item = &Said> {
        let indexes = self.groups.iter().flat_map(|group| &group.messages);
        indexes.map(|index| &self.said[*index])
    }

    pub fn begin(&mut self, goes_on: bool) {
        if !goes_on || self.groups.is_empty() {
            self.serial += 1;
            self.groups.push_back(Group {
                serial: self.serial,
                ..Group::default()
            });
        }
    }

    pub fn record(&mut self, item: Value) {
        let kind = item.get("type").and_then(Value::as_str);
        if !matches!(kind, Some("reasoning" | "configuration_update")) {
            self.archive.push(item);
        }
    }

    pub fn append(&mut self, item: Value) {
        if self.groups.is_empty() {
            self.begin(false);
        }
        if let Some(group) = self.groups.back_mut() {
            group.items += 1;
            group.characters += characters(&item);
        }
        Arc::make_mut(&mut self.items).push(item);
    }

    pub fn append_recorded(&mut self, item: Value) {
        self.record(item.clone());
        self.append(item);
    }

    pub fn display(&mut self, role: Role, text: String, message: Option<Message>) -> usize {
        let index = self.display_alone(role, text, message);
        if let Some(group) = self.groups.back_mut() {
            group.messages.push(index);
        }
        index
    }

    pub fn display_alone(&mut self, role: Role, text: String, message: Option<Message>) -> usize {
        self.said.push(Said {
            role,
            text,
            message,
            archived: false,
        });
        self.said.len() - 1
    }

    pub fn attach(&mut self, index: usize) {
        if let Some(group) = self.groups.back_mut() {
            group.messages.push(index);
        }
    }

    pub fn trim(&mut self) {
        let mut characters: usize = self.groups.iter().map(|group| group.characters).sum();
        if characters <= MOST_CHARACTERS {
            return;
        }
        while self.groups.len() > 1 && characters > KEPT_CHARACTERS {
            let Some(group) = self.groups.pop_front() else {
                return;
            };
            Arc::make_mut(&mut self.items).drain(..group.items);
            characters -= group.characters;
            for known in [&mut self.modules, &mut self.core, &mut self.catalogs] {
                known.retain(|_, (_, serial)| *serial != group.serial);
            }
            for index in group.messages {
                self.said[index].archived = true;
            }
        }
    }

    pub fn reset(&mut self, idle: bool) {
        self.items = Arc::default();
        self.groups.clear();
        for known in [&mut self.modules, &mut self.core, &mut self.catalogs] {
            known.clear();
        }
        for said in &mut self.said {
            said.archived = true;
        }
        self.display_alone(Role::Reset { idle }, String::new(), None);
        let separator = match idle {
            true => "30분이 지나 새 대화로 시작했어요",
            false => "새 대화로 시작했어요",
        };
        self.record(json!({
            "role": "system",
            "content": separator,
            "type": "conversation_separator",
        }));
    }

    pub fn news(&self, mut context: Map, forced: Option<&str>) -> Map {
        let named = |given: Option<&Value>| -> Vec<String> {
            let given = given.and_then(Value::as_array).into_iter().flatten();
            given.filter_map(Value::as_str).map(str::to_owned).collect()
        };
        let whole = !named(context.get("missing")).is_empty() || context.contains_key("view");
        if whole {
            return context;
        }
        let mut result = Map::new();
        for name in ["observed_at", "observed_monotonic", "modules", "missing"] {
            if let Some(given) = context.get(name) {
                result.insert(name.into(), given.clone());
            }
        }
        if let Some(Value::Object(mut catalogs)) = context.shift_remove("catalogs") {
            catalogs.retain(|module, given| !same(&self.catalogs, module, given));
            if !catalogs.is_empty() {
                result.insert("catalogs".into(), catalogs.into());
            }
        }
        let mut unchanged = Vec::new();
        for module in named(context.get("modules")) {
            let Some(mut given) = context.shift_remove(&module) else {
                continue;
            };
            let known = match (&mut given, module.as_str()) {
                (Value::Object(core), "core") => {
                    core.retain(|name, given| !same(&self.core, name, given));
                    core.is_empty()
                }
                (given, module) => forced != Some(module) && same(&self.modules, module, given),
            };
            match known {
                true => unchanged.push(module),
                false => {
                    result.insert(module, given);
                }
            }
        }
        if !unchanged.is_empty() {
            result.insert("unchanged".into(), json!(unchanged));
        }
        result
    }

    pub fn remember(&mut self, context: &Map) {
        if context.contains_key("view") {
            return;
        }
        let listed = |name: &str| context.get(name).and_then(Value::as_array);
        let modules = listed("modules").into_iter().flatten();
        let modules = modules.filter_map(Value::as_str);
        if listed("missing").is_some_and(|missing| !missing.is_empty()) {
            for module in modules {
                self.modules.remove(module);
                self.catalogs.remove(module);
                if module == "core" {
                    self.core.clear();
                }
            }
            return;
        }
        let serial = self.serial;
        let keep = |known: &mut Baselines, given: Option<&Value>| {
            for (name, given) in given.and_then(Value::as_object).into_iter().flatten() {
                known.insert(name.clone(), (given.clone(), serial));
            }
        };
        keep(&mut self.catalogs, context.get("catalogs"));
        for module in modules {
            match (context.get(module), module) {
                (core, "core") => keep(&mut self.core, core),
                (Some(given), module) => {
                    self.modules.insert(module.into(), (given.clone(), serial));
                }
                _ => {}
            }
        }
    }
}

fn same(known: &Baselines, name: &str, given: &Value) -> bool {
    known.get(name).is_some_and(|(before, _)| before == given)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_conversation_forgets_whole_groups_from_the_front() {
        let mut conversation = Conversation::default();
        let context = |text: &str| -> Map {
            let context = json!({ "modules": ["audio"], "missing": [], "audio": { "at": text } });
            context.as_object().unwrap().clone()
        };
        let fill = |conversation: &mut Conversation, which: usize| {
            conversation.begin(false);
            conversation.display(Role::User, which.to_string(), None);
            conversation.append(json!({ "type": "function_call", "call_id": which }));
            conversation.append(json!({
                "type": "function_call_output",
                "call_id": which,
                "output": "가".repeat(50_000),
            }));
            conversation.trim();
        };
        fill(&mut conversation, 0);
        conversation.remember(&context("first"));
        fill(&mut conversation, 1);
        fill(&mut conversation, 2);
        assert_eq!(conversation.items().len(), 6);
        assert!(
            !conversation
                .news(context("first"), None)
                .contains_key("audio")
        );

        fill(&mut conversation, 3);
        let left: Vec<_> = conversation
            .items()
            .iter()
            .map(|item| &item["call_id"])
            .collect();
        assert_eq!(left, [3, 3]);
        let archived: Vec<_> = conversation
            .said()
            .iter()
            .map(|said| said.archived)
            .collect();
        assert_eq!(archived, [true, true, true, false]);
        assert!(
            conversation
                .news(context("first"), None)
                .contains_key("audio")
        );
    }
}
