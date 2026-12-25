use std::collections::VecDeque;

use puripuly_network::Frame;
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Line {
    None,
    Connecting,
    Open,
    Dying,
}

#[derive(Clone)]
pub(super) struct Far {
    pub offers: bool,
    pub forgets: bool,
    pub line: Line,
    pub up: VecDeque<Frame>,
    pub down: VecDeque<Value>,
    pub taken: Vec<u8>,
    pub answers: Vec<Value>,
    pub greeted: bool,
    pub finalized: usize,
    tokens: usize,
}

impl Far {
    pub fn new(offers: bool) -> Self {
        Self {
            offers,
            forgets: false,
            line: Line::Connecting,
            up: VecDeque::new(),
            down: VecDeque::new(),
            taken: Vec::new(),
            answers: Vec::new(),
            greeted: false,
            finalized: 0,
            tokens: 0,
        }
    }

    pub fn cut(&mut self) {
        self.line = Line::Dying;
        self.up.clear();
        self.down.clear();
    }

    pub fn say(&mut self, frame: Frame) {
        assert_eq!(self.line, Line::Open);
        if self.greeted {
            return self.up.push_back(frame);
        }
        assert_eq!(frame, Frame::Text("greeting".into()));
        self.greeted = true;
        if self.offers {
            let token = self.token();
            self.down.push_back(json!({
                "type": "reconnect",
                "reconnect_token": token,
                "reconnect_url": "wss://example.test/again",
            }));
        }
    }

    fn token(&mut self) -> String {
        self.tokens += 1;
        format!("token-{}", self.tokens)
    }

    fn answer(&mut self, tokens: Value) {
        let mut answer = json!({"tokens": tokens});
        if self.offers {
            answer["seq"] = (self.answers.len() + 1).into();
        }
        self.answers.push(answer.clone());
        self.down.push_back(answer);
    }

    pub fn take(&mut self) {
        let text = match self.up.pop_front().unwrap() {
            Frame::Binary(bytes) => {
                self.taken.push(bytes[0]);
                let heard = (bytes[0] > 0).then(|| {
                    json!({"text": char::from(b'a' - 1 + bytes[0]).to_string(), "is_final": true})
                });
                return self.answer(heard.into_iter().collect());
            }
            Frame::Text(text) => serde_json::from_str::<Value>(&text).unwrap(),
        };
        match text["type"].as_str().unwrap() {
            "finalize" => {
                self.taken.push(0);
                self.finalized += 1;
                self.answer(json!([{"text": "<fin>", "is_final": true}]));
            }
            "ping" => self
                .down
                .push_back(json!({"type": "pong", "id": text["id"]})),
            "reconnect" => {
                if self.forgets && text["reconnect_token"] != format!("token-{}", self.tokens) {
                    let refusal = json!({"error_code": 404, "error_type": "reconnect_failed"});
                    return self.down.push_back(refusal);
                }
                let token = self.token();
                self.down.push_back(json!({
                    "type": "reconnected",
                    "reconnect_token": token,
                    "last_request": self.taken.len(),
                }));
                let last = text["last_seq"].as_u64().unwrap() as usize;
                self.down.extend(self.answers[last..].iter().cloned());
            }
            kind => panic!("{kind}"),
        }
    }
}
