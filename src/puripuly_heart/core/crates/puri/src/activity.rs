use puripuly_messages::Map;
use serde_json::{Value, json};

#[derive(Debug, Default)]
#[cfg_attr(test, derive(Clone))]
struct Received {
    generation: Option<u64>,
    transcript: Option<f64>,
    translation: Option<f64>,
}

#[derive(Debug, Default)]
#[cfg_attr(test, derive(Clone))]
pub(crate) struct Activity {
    following: Option<bool>,
    own: Received,
    peer: Received,
}

impl Activity {
    pub fn following(&mut self, on: bool) {
        *self = Self {
            following: Some(on),
            ..Self::default()
        };
    }

    pub fn record(&mut self, now: f64, event: &Map) {
        let text = |name: &str| event.get(name).and_then(Value::as_str);
        if text("topic") == Some("gap") {
            return self.following(true);
        }
        let received = match text("channel") {
            Some("self") => &mut self.own,
            Some("peer") => &mut self.peer,
            _ => return,
        };
        match text("topic") {
            Some("capture") => {
                let generation = event.get("generation").and_then(Value::as_u64);
                if generation.is_some() && generation != received.generation {
                    *received = Received {
                        generation,
                        ..Received::default()
                    };
                }
            }
            Some("transcript") => received.transcript = Some(now),
            Some("translation") => received.translation = Some(now),
            _ => {}
        }
    }

    pub fn facts(&self) -> Value {
        let told = |received: &Received| {
            json!({
                "generation": received.generation,
                "transcript_observed_monotonic": received.transcript,
                "translation_observed_monotonic": received.translation,
            })
        };
        json!({
            "availability": match self.following {
                None => "not_subscribed",
                Some(true) => "subscribed",
                Some(false) => "unavailable",
            },
            "self": told(&self.own),
            "peer": told(&self.peer),
        })
    }
}
