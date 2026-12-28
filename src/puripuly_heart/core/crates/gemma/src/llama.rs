use std::borrow::Cow;
use std::sync::Arc;

use bytes::Bytes;
use reqwest::Client;
use reqwest::header::CONTENT_TYPE;
use serde::Deserialize;
use serde_json::{Value, json};

use puripuly_network::TransportError;

use crate::choice::Route;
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
    body: Bytes,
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

pub fn completion_body(prompt: &str, slot: SlotId, tokens: Option<u32>, stream: bool) -> Value {
    let mut body = json!({
        "prompt": prompt,
        "stream": stream,
        "temperature": TEMPERATURE,
        "cache_prompt": true,
        "id_slot": slot,
    });
    if let Some(tokens) = tokens {
        body["n_predict"] = tokens.into();
    } else {
        body["response_fields"] = json!(["content", "stop", "timings"]);
    }
    body
}

pub fn read_reply(mut payload: Value) -> Result<Reply, Trouble> {
    let Some(Value::String(text)) = payload.get_mut("content").map(Value::take) else {
        return Err(Trouble::Unusable("empty_content"));
    };
    reply(text, &payload["timings"])
}

fn reply(mut text: String, timings: &Value) -> Result<Reply, Trouble> {
    text.truncate(text.trim_end().len());
    if text.is_empty() {
        return Err(Trouble::Unusable("empty_content"));
    }
    text.drain(..text.len() - text.trim_start().len());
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
        text,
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

#[derive(Deserialize)]
struct Piece<'a> {
    #[serde(borrow)]
    content: Cow<'a, str>,
    stop: bool,
    #[serde(default)]
    timings: Value,
    error: Option<serde::de::IgnoredAny>,
    prompt_progress: Option<serde::de::IgnoredAny>,
}

#[derive(Default)]
struct Stream {
    pending: Vec<u8>,
    text: String,
    timings: Option<Value>,
    needs_separator: bool,
}

const INVALID_STREAM: Trouble = Trouble::Unusable("invalid_stream");

impl Stream {
    fn push(&mut self, chunk: &[u8]) -> Result<(), Trouble> {
        for part in chunk.split_inclusive(|byte| *byte == b'\n') {
            let Some(line) = part.strip_suffix(b"\n") else {
                self.pending.extend_from_slice(part);
                continue;
            };
            let line = if self.pending.is_empty() {
                line
            } else {
                self.pending.extend_from_slice(line);
                &self.pending
            };
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            if line.is_empty() {
                self.needs_separator = false;
            } else if !line.starts_with(b":") {
                if self.needs_separator || self.timings.is_some() {
                    return Err(INVALID_STREAM);
                }
                let data = line
                    .strip_prefix(b"data:")
                    .ok_or(INVALID_STREAM)?
                    .trim_ascii_start();
                if !data.starts_with(b"{") {
                    return Err(INVALID_STREAM);
                }
                let piece: Piece<'_> = serde_json::from_slice(data).map_err(|_| {
                    let error = serde_json::from_slice::<Value>(data).unwrap_or_default();
                    error["error"]["code"]
                        .as_u64()
                        .filter(|code| (400..600).contains(code))
                        .map_or(INVALID_STREAM, |code| Trouble::Status(code as u16))
                })?;
                if piece.error.is_some()
                    || (piece.prompt_progress.is_some()
                        && (piece.stop || !piece.content.is_empty()))
                {
                    return Err(INVALID_STREAM);
                }
                self.text.push_str(&piece.content);
                if piece.stop {
                    self.timings = Some(piece.timings);
                }
                self.needs_separator = true;
            }
            self.pending.clear();
        }
        Ok(())
    }

    fn finish(self) -> Result<Reply, Trouble> {
        if !self.pending.is_empty() || self.needs_separator {
            return Err(INVALID_STREAM);
        }
        reply(self.text, &self.timings.ok_or(INVALID_STREAM)?)
    }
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

    fn post(&self, path: &str, body: &Value) -> reqwest::RequestBuilder {
        self.client
            .post(format!("{}{path}", self.address))
            .header(CONTENT_TYPE, "application/json")
            .body(body.to_string())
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
        match receive(self.post(&path, &json!({"filename": file}))).await {
            Ok(response) if response.is_fine() => Heard::Done,
            Ok(response) if response.status == 404 => Heard::Absent,
            Ok(response) => Heard::Refused(Trouble::Status(response.status)),
            Err(trouble) => Heard::Lost(trouble),
        }
    }

    pub async fn template(&self, system: &str, user: &str) -> Result<String, Trouble> {
        let body = template_body(system, user);
        let response = receive(self.post("/apply-template", &body)).await?;
        if !response.is_fine() {
            return Err(Trouble::Status(response.status));
        }
        let mut payload = response.json().ok_or(Trouble::Unusable("invalid_json"))?;
        match payload.get_mut("prompt").map(Value::take) {
            Some(Value::String(prompt)) if !prompt.is_empty() => Ok(prompt),
            _ => Err(Trouble::Unusable("missing_prompt")),
        }
    }

    pub async fn prime(&self, slot: SlotId, system: &str) -> Heard {
        let prompt = match self.template(system, " ").await {
            Ok(prompt) => prompt,
            Err(trouble) => return Heard::Refused(trouble),
        };
        let body = completion_body(&prompt, slot, Some(1), false);
        match receive(self.post("/completion", &body)).await {
            Ok(response) if response.is_fine() && response.json().is_some() => Heard::Done,
            Ok(response) if response.is_fine() => Heard::Refused(Trouble::Unusable("invalid_json")),
            Ok(response) => Heard::Refused(Trouble::Status(response.status)),
            Err(trouble) => Heard::Lost(trouble),
        }
    }

    pub async fn complete(&self, slot: SlotId, prompt: &str, stream: Option<Route>) -> Heard {
        let mut body = completion_body(prompt, slot, None, stream.is_some());
        if stream == Some(Route::Cpu) {
            body["return_progress"] = true.into();
        }
        let request = self.post("/completion", &body);
        if stream.is_some() {
            return streamed(request)
                .await
                .unwrap_or_else(|error| Heard::Lost(transport(error)));
        }
        match receive(request).await {
            Ok(response) if response.is_fine() => Heard::Answered(
                response
                    .json()
                    .ok_or(Trouble::Unusable("invalid_json"))
                    .and_then(read_reply)
                    .map(Arc::new),
            ),
            Ok(response) => Heard::Refused(Trouble::Status(response.status)),
            Err(trouble) => Heard::Lost(trouble),
        }
    }
}

async fn streamed(request: reqwest::RequestBuilder) -> Result<Heard, reqwest::Error> {
    let mut response = request.send().await?;
    if !response.status().is_success() {
        return Ok(Heard::Refused(Trouble::Status(response.status().as_u16())));
    }
    let mut stream = Stream::default();
    while let Some(chunk) = response.chunk().await? {
        if let Err(trouble) = stream.push(&chunk) {
            return Ok(Heard::Refused(trouble));
        }
    }
    Ok(match stream.finish() {
        Ok(reply) => Heard::Answered(Ok(Arc::new(reply))),
        Err(trouble) => Heard::Refused(trouble),
    })
}

fn transport(error: reqwest::Error) -> Trouble {
    Trouble::Transport(TransportError::of(&error, false).reason())
}

async fn receive(request: reqwest::RequestBuilder) -> Result<Response, Trouble> {
    let response = request.send().await.map_err(transport)?;
    let status = response.status().as_u16();
    let body = response.bytes().await.map_err(transport)?;
    Ok(Response { status, body })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_complete_stream_yields_the_joined_translation() {
        let data = concat!(
            ":\n\n",
            "data: {\"content\":\"\",\"stop\":false,\"prompt_progress\":{\"processed\":128}}\n\n",
            "data: {\"content\":\"  안녕\",\"stop\":false}\r\n\r\n",
            "data: {\"content\":\"\\n世界! \",\"stop\":false}\n\n",
            "data: {\"content\":\"\",\"stop\":true,\"timings\":{\"predicted_n\":4,\"cache_n\":9,",
            "\"prompt_n\":7,\"prompt_ms\":2.5,\"predicted_ms\":80,\"draft_n\":5,\"draft_n_accepted\":3}}\n\n"
        );
        for split in 0..=data.len() {
            let (head, tail) = data.as_bytes().split_at(split);
            let mut stream = Stream::default();
            stream.push(head).unwrap();
            stream.push(tail).unwrap();
            let reply = stream.finish().unwrap();
            assert_eq!(reply.text, "안녕\n世界!");
            assert_eq!(reply.completion_tokens, 4);
            assert_eq!(reply.cached_tokens, Some(9));
            assert_eq!(reply.prompt_tokens, 7);
            assert_eq!(reply.prompt_ms, 2.5);
            assert_eq!(reply.generation_ms, 80.0);
            assert_eq!(reply.tokens_per_second, 50.0);
            assert_eq!(reply.drafted, Some(5));
            assert_eq!(reply.accepted, Some(3));
        }
        for cut in 0..data.len() {
            let mut stream = Stream::default();
            stream.push(&data.as_bytes()[..cut]).unwrap();
            assert!(stream.finish().is_err());
        }
    }

    #[test]
    fn errors_and_data_after_stop_never_return_partial_text() {
        for (last, expected) in [
            ("data: {\"error\":{\"code\":503}}\n\n", Trouble::Status(503)),
            ("data: {broken}\n\n", INVALID_STREAM),
            ("data: [\"late\",true,null,null,null]\n\n", INVALID_STREAM),
            (
                "data: {\"content\":\"\",\"stop\":true,\"prompt_progress\":{}}\n\n",
                INVALID_STREAM,
            ),
            (
                "data: {\"content\":\"late\",\"stop\":false,\"prompt_progress\":{}}\n\n",
                INVALID_STREAM,
            ),
            (
                "data: {\"error\":{},\"content\":\"\",\"stop\":true}\n\n",
                INVALID_STREAM,
            ),
            ("data: {\"content\":\"x\"}\n\n", INVALID_STREAM),
            (
                "data: {\"content\":\"\",\"stop\":true}\n\ndata: {\"content\":\"late\",\"stop\":false}\n\n",
                INVALID_STREAM,
            ),
        ] {
            let mut stream = Stream::default();
            stream
                .push(b"data: {\"content\":\"old\",\"stop\":false}\n\n")
                .unwrap();
            assert_eq!(stream.push(last.as_bytes()), Err(expected));
        }
    }
}
