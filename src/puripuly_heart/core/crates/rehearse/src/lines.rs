use std::io::{BufRead, Write};
use std::sync::Arc;

use puripuly_base::Failure;
use puripuly_messages::ChatMessage;
use puripuly_puri::{Chat, Report};
use puripuly_view::render;
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

use crate::Asked;

pub fn read() -> UnboundedReceiver<Result<Asked, String>> {
    let (sender, receiver) = unbounded_channel();
    std::thread::spawn(move || {
        let lines = std::io::stdin().lock().lines().map_while(Result::ok);
        for line in lines.filter(|line| !line.trim().is_empty()) {
            let asked = serde_json::from_str(&line).map_err(|error| error.to_string());
            if sender.send(asked).is_err() {
                return;
            }
        }
    });
    receiver
}

pub fn say(line: Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{line}").and_then(|()| out.flush());
}

fn told(failure: &Failure) -> Value {
    json!({
        "component": failure.component,
        "operation": failure.operation,
        "code": failure.code,
        "category": failure.category,
        "status": failure.status,
        "fields": failure.fields,
    })
}

pub fn report(report: Report) {
    say(match report {
        Report::Failed { failure, degraded } => {
            json!({ "event": "failed", "failure": told(&failure), "degraded": degraded })
        }
        Report::Decided(note) => json!({ "event": "decided", "decision": note }),
    });
}

pub struct Shown {
    locale: String,
    messages: Vec<Arc<ChatMessage>>,
}

impl Shown {
    pub fn new(locale: String) -> Self {
        Self {
            locale,
            messages: Vec::new(),
        }
    }

    pub fn tell(&mut self, chat: &Chat) {
        let changed = chat.messages.iter().enumerate().filter(|(index, message)| {
            let known = self.messages.get(*index);
            known.is_none_or(|known| !Arc::ptr_eq(known, message))
        });
        let messages: Vec<_> = changed
            .map(|(_, message)| {
                let text = match &message.message {
                    Some(message) => render(&self.locale, message),
                    None => message.lines.join("\n"),
                };
                json!({ "id": message.id, "kind": message.kind, "text": text })
            })
            .collect();
        say(json!({ "event": "chat", "state": *chat.state, "messages": messages }));
        self.messages.clone_from(&chat.messages);
    }
}
