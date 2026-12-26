use std::sync::Arc;

use reqwest::Client;
use reqwest::header::CONTENT_TYPE;
use serde_json::{Value, json};

use puripuly_network::TransportError;

use crate::machine::SlotId;
use crate::slot::{Heard, View};
use crate::trouble::Trouble;

const TEMPERATURE: f64 = 0.6;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reply {
    pub text: String,
    pub prompt_tokens: u64,
    pub cached_tokens: Option<u64>,
    pub completion_tokens: u64,
    pub prompt_ms: f64,
    pub generation_ms: f64,
    pub tokens_per_second: f64,
    pub drafted: Option<u64>,
    pub accepted: Option<u64>,
}

#[derive(Clone)]
pub(crate) struct Llama {
    client: Client,
    address: Arc<str>,
}

struct Response {
    status: u16,
    body: Vec<u8>,
}

impl Response {
    fn is_fine(&self) -> bool {
        (200..300).contains(&self.status)
    }

    fn json(&self) -> Option<Value> {
        serde_json::from_slice(&self.body).ok()
    }
}

pub fn template_body(system: &str, user: &str) -> Value {
    json!({
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "add_generation_prompt": true,
    })
}

pub fn completion_body(prompt: &str, slot: SlotId, tokens: Option<u32>) -> Value {
    let mut body = json!({
        "prompt": prompt,
        "stream": false,
        "temperature": TEMPERATURE,
        "cache_prompt": true,
        "id_slot": slot,
    });
    if let Some(tokens) = tokens {
        body["n_predict"] = tokens.into();
    }
    body
}

pub fn read_reply(payload: &Value) -> Result<Reply, Trouble> {
    let text = payload["content"].as_str().unwrap_or_default().trim();
    if text.is_empty() {
        return Err(Trouble::Unusable("empty_content"));
    }
    let timings = &payload["timings"];
    let number = |name: &str| timings[name].as_f64();
    let count = |name: &str| number(name).map(|value| value as u64);
    let generation_ms = number("predicted_ms")
        .or_else(|| number("generation_ms"))
        .unwrap_or_default();
    let completion_tokens = count("predicted_n").unwrap_or_default();
    let measured = number("predicted_per_second").or_else(|| number("generation_tps"));
    let tokens_per_second = match measured.filter(|speed| *speed > 0.0) {
        Some(speed) => speed,
        None if generation_ms > 0.0 => completion_tokens as f64 * 1_000.0 / generation_ms,
        None => 0.0,
    };
    Ok(Reply {
        text: text.to_owned(),
        prompt_tokens: count("prompt_n").unwrap_or_default(),
        cached_tokens: count("cache_n"),
        completion_tokens,
        prompt_ms: number("prompt_ms").unwrap_or_default(),
        generation_ms,
        tokens_per_second,
        drafted: count("draft_n"),
        accepted: count("draft_n_accepted"),
    })
}

pub fn read_slot(payload: &Value, slot: SlotId) -> View {
    let found = payload
        .as_array()
        .and_then(|slots| slots.iter().find(|found| found["id"] == slot));
    let Some(found) = found else {
        return View::Unreadable;
    };
    let task = found["id_task"].as_i64().filter(|task| *task >= 0);
    match found["is_processing"].as_bool() {
        Some(true) => View::Busy { task },
        Some(false) => View::Idle { task },
        None => View::Unreadable,
    }
}

impl Llama {
    pub fn new(client: Client, port: u16) -> Self {
        Self {
            client,
            address: format!("http://127.0.0.1:{port}").into(),
        }
    }

    async fn get(&self, path: &str) -> Result<Response, Trouble> {
        receive(self.client.get(format!("{}{path}", self.address))).await
    }

    async fn post(&self, path: &str, body: &Value) -> Result<Response, Trouble> {
        let request = self
            .client
            .post(format!("{}{path}", self.address))
            .header(CONTENT_TYPE, "application/json")
            .body(body.to_string());
        receive(request).await
    }

    pub async fn is_ready(&self) -> bool {
        self.get("/health")
            .await
            .is_ok_and(|response| response.status == 200)
    }

    pub async fn look(&self, slot: SlotId) -> View {
        match self.get("/slots").await {
            Ok(response) if response.is_fine() => response
                .json()
                .map_or(View::Unreadable, |slots| read_slot(&slots, slot)),
            _ => View::Unreadable,
        }
    }

    pub async fn restore(&self, slot: SlotId, file: &str) -> Heard {
        self.keep(slot, "restore", file).await
    }

    pub async fn save(&self, slot: SlotId, file: &str) -> Heard {
        self.keep(slot, "save", file).await
    }

    async fn keep(&self, slot: SlotId, action: &str, file: &str) -> Heard {
        let path = format!("/slots/{slot}?action={action}");
        match self.post(&path, &json!({"filename": file})).await {
            Ok(response) if response.is_fine() => Heard::Done,
            Ok(response) if response.status == 404 => Heard::Absent,
            Ok(response) => Heard::Refused(Trouble::Status(response.status)),
            Err(trouble) => Heard::Lost(trouble),
        }
    }

    pub async fn template(&self, system: &str, user: &str) -> Result<String, Trouble> {
        let body = template_body(system, user);
        let response = self.post("/apply-template", &body).await?;
        if !response.is_fine() {
            return Err(Trouble::Status(response.status));
        }
        let payload = response.json().ok_or(Trouble::Unusable("invalid_json"))?;
        match payload["prompt"].as_str() {
            Some(prompt) if !prompt.is_empty() => Ok(prompt.to_owned()),
            _ => Err(Trouble::Unusable("missing_prompt")),
        }
    }

    pub async fn prime(&self, slot: SlotId, system: &str) -> Heard {
        let prompt = match self.template(system, " ").await {
            Ok(prompt) => prompt,
            Err(trouble) => return Heard::Refused(trouble),
        };
        let body = completion_body(&prompt, slot, Some(1));
        match self.post("/completion", &body).await {
            Ok(response) if response.is_fine() && response.json().is_some() => Heard::Done,
            Ok(response) if response.is_fine() => Heard::Refused(Trouble::Unusable("invalid_json")),
            Ok(response) => Heard::Refused(Trouble::Status(response.status)),
            Err(trouble) => Heard::Lost(trouble),
        }
    }

    pub async fn complete(&self, slot: SlotId, prompt: &str) -> Heard {
        let body = completion_body(prompt, slot, None);
        match self.post("/completion", &body).await {
            Ok(response) if response.is_fine() => Heard::Answered(
                response
                    .json()
                    .ok_or(Trouble::Unusable("invalid_json"))
                    .and_then(|payload| read_reply(&payload))
                    .map(Arc::new),
            ),
            Ok(response) => Heard::Refused(Trouble::Status(response.status)),
            Err(trouble) => Heard::Lost(trouble),
        }
    }
}

async fn receive(request: reqwest::RequestBuilder) -> Result<Response, Trouble> {
    let exchange = async {
        let response = request.send().await?;
        let status = response.status().as_u16();
        let body = response.bytes().await?.to_vec();
        Ok(Response { status, body })
    };
    exchange.await.map_err(|error: reqwest::Error| {
        Trouble::Transport(TransportError::of(&error, false).reason())
    })
}
