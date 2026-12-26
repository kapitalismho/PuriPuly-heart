use std::collections::VecDeque;

use puripuly_messages::text::Value as MessageValue;
use puripuly_messages::{Alert, AlertTone, Message};

use crate::text::known;

const LIMIT: usize = 20;

#[derive(Clone, Debug, Default)]
pub struct AlertLog {
    alerts: VecDeque<Alert>,
    last: u64,
    failed: bool,
}

impl AlertLog {
    pub fn add(&mut self, message: Message, tone: AlertTone, diagnostic_id: Option<String>) {
        self.alerts
            .retain(|alert| alert.tone != tone || alert.message != message);
        self.last += 1;
        self.failed |= tone == AlertTone::Error;
        self.alerts.push_back(Alert {
            id: self.last.to_string(),
            message,
            tone,
            diagnostic_id,
        });
        if self.alerts.len() > LIMIT {
            self.alerts.pop_front();
        }
    }

    pub fn failed(&self) -> bool {
        self.failed
    }

    pub fn dismiss(&mut self, id: &str) -> bool {
        let before = self.alerts.len();
        self.alerts.retain(|alert| alert.id != id);
        self.alerts.len() != before
    }

    pub fn section(&self) -> Vec<Alert> {
        self.alerts.iter().cloned().collect()
    }
}

pub fn failure_message(message: Message) -> Message {
    if !known(&message.id) {
        return Message::new("error.unknown");
    }
    let named = match message.values.get("category") {
        Some(MessageValue::Text(category)) => Some(format!("error.category.{category}")),
        _ => None,
    };
    match named.filter(|id| known(id)) {
        Some(id) => message.with("category", Message::new(id)),
        None => message,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(log: &AlertLog) -> Vec<String> {
        log.section().into_iter().map(|alert| alert.id).collect()
    }

    #[test]
    fn the_same_alert_again_replaces_the_older_one_under_a_new_number() {
        let mut log = AlertLog::default();
        log.add(
            Message::new("error.unknown"),
            AlertTone::Error,
            Some("a".into()),
        );
        log.add(Message::new("error.unknown"), AlertTone::Info, None);
        log.add(
            Message::new("error.unknown"),
            AlertTone::Error,
            Some("b".into()),
        );
        assert_eq!(ids(&log), ["2", "3"]);
        assert_eq!(log.section()[1].diagnostic_id.as_deref(), Some("b"));
        assert!(log.dismiss("2"));
        assert!(!log.dismiss("2"));
        assert_eq!(ids(&log), ["3"]);
    }

    #[test]
    fn only_the_newest_twenty_alerts_stay() {
        let mut log = AlertLog::default();
        for number in 0..23i64 {
            let message = Message::new("error.unknown").with("number", number);
            log.add(message, AlertTone::Info, None);
        }
        assert_eq!(log.section().len(), 20);
        assert_eq!(ids(&log)[0], "4");
    }

    #[test]
    fn a_failure_without_a_text_of_its_own_says_that_it_is_unknown() {
        assert_eq!(
            failure_message(Message::new("nothing.like.this")).id,
            "error.unknown"
        );
    }
}
