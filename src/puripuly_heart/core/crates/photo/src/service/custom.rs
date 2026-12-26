use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use puripuly_base::paths;
use puripuly_network::first_party::media_type;
use puripuly_network::{HttpClients, Secret, TransportError};
use reqwest::Response;
use reqwest::header::CONTENT_TYPE;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc::UnboundedSender;
use tokio::time::timeout;

use super::{Model, News, Question, responses, say, told as is_told};
use crate::answer::{Answer, Found, Naming};
use crate::coordinates::{Coordinates, measured};
use crate::picture::send_size;
use crate::problem::Problem;
use crate::prompt::{Boxes, Detail, Prompt, prompt};
use crate::wire::{Broken, Lines, Written, whole};

const MEASURES_WITHIN: Duration = Duration::from_secs(300);
const UNCERTAIN: Problem = Problem::last("photo_coordinates_uncertain");
const INVALID: Problem = Problem::INVALID;
const CUT: Problem = Problem::last("photo_stream_incomplete");
const THINKS: &str = "<think>";
const THOUGHT: &str = "</think>";

pub struct Server {
    pub identity: String,
    pub endpoint: String,
    pub model: String,
    pub key: Option<Secret>,
    pub options: Map<String, Value>,
    pub without_schema: AtomicBool,
}

fn lost(error: &reqwest::Error) -> Problem {
    Problem::last(Problem::from(TransportError::of(error, false)).code)
}

pub(crate) fn measuring_prompt() -> Prompt {
    Prompt {
        instructions: concat!(
            r#"Locate all printed words. Return only JSON: {"blocks":[{"bbox_2d":[a,b,c,d],"#,
            r#""source":"word","translation":"word"}]}. One tight bounding box per word. "#,
            "Use your native bounding box coordinate order and units, as four integers. ",
            "Copy the exact visible word into both source and translation.",
        )
        .to_owned(),
        user_message: "Locate the words in this 1280x720 image.".to_owned(),
        schema: prompt(
            "en",
            [1, 1],
            Boxes::Stated(Coordinates::PixelXyxy),
            Detail::Plain,
        )
        .schema,
    }
}

pub(crate) async fn measure(server: &Server, http: &HttpClients) -> Result<Coordinates, Problem> {
    let picture = paths::shared_data().join("photo-calibration.jpg");
    let picture = tokio::fs::read(picture)
        .await
        .map_err(|_| Problem::last("photo_request_failed"))?;
    let picture = STANDARD.encode(picture);
    let mut answer = Answer::new(Naming::Any);
    let mut blocks = Vec::new();
    let prompt = measuring_prompt();
    let asking = chat(server, http, &picture, &prompt, |text| {
        let found = answer.read(&text).into_iter();
        blocks.extend(found.filter_map(|found| match found {
            Found::Block { block, .. } => Some(block),
            _ => None,
        }));
    });
    let asked = timeout(MEASURES_WITHIN, asking).await;
    asked.map_err(|_| Problem::last("photo_timeout"))??;
    answer.finish().map_err(|_| UNCERTAIN)?;
    measured(&blocks).ok_or(UNCERTAIN)
}

pub(crate) async fn ask(
    server: &Server,
    http: &HttpClients,
    coordinates: Coordinates,
    question: &Question,
    detail: Detail,
    told: &UnboundedSender<News>,
) -> Result<(), Problem> {
    let picture = &question.picture;
    let size = send_size(picture.size);
    let boxes = Boxes::Stated(coordinates);
    let prompt = prompt(&question.language, size, boxes, detail);
    let _ = told.send(News::Sent(Some(coordinates)));
    chat(server, http, &picture.jpeg_base64, &prompt, |text| {
        say(told, text)
    })
    .await?;
    let _ = told.send(News::Finished {
        model: Model::Custom.as_str().to_owned(),
        usage: json!({}),
    });
    Ok(())
}

pub(crate) fn body(server: &Server, picture: &str, prompt: &Prompt) -> (Map<String, Value>, bool) {
    let Value::Object(mut body) = json!({
        "model": server.model,
        "stream": true,
        "messages": [
            { "role": "system", "content": prompt.instructions },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": { "url": format!("data:image/jpeg;base64,{picture}") },
                    },
                    { "type": "text", "text": prompt.user_message },
                ],
            },
        ],
    }) else {
        unreachable!("the literal is an object")
    };
    for (name, value) in &server.options {
        body.insert(name.clone(), value.clone());
    }
    let ours =
        !server.without_schema.load(Ordering::Relaxed) && !body.contains_key("response_format");
    if ours {
        body.insert(
            "response_format".to_owned(),
            json!({
                "type": "json_schema",
                "json_schema": { "name": "blocks", "strict": true, "schema": prompt.schema },
            }),
        );
    }
    (body, ours)
}

async fn chat(
    server: &Server,
    http: &HttpClients,
    picture: &str,
    prompt: &Prompt,
    mut say: impl FnMut(String),
) -> Result<(), Problem> {
    let client = http.photo_server().map_err(Problem::from)?;
    let (mut body, ours) = body(server, picture, prompt);
    let mut retried = false;
    loop {
        let mut asking = client
            .post(&server.endpoint)
            .header(CONTENT_TYPE, "application/json");
        if let Some(key) = &server.key {
            asking = asking.header("authorization", responses::bearer(key.expose())?);
        }
        let sent = Written::Compact.write(&Value::Object(body.clone()));
        let response = asking.body(sent).send().await;
        let response = response.map_err(|error| lost(&error))?;
        let status = response.status().as_u16();
        if ours && !retried && matches!(status, 400 | 422) {
            let refusal = whole(response).await.map_err(|error| lost(&error))?;
            if refuses_schema(&refusal) {
                body.shift_remove("response_format");
                retried = true;
                continue;
            }
        } else if status == 200 {
            let mut json = Json::default();
            hear(response, &mut json, &mut say).await?;
            if !json.started {
                return Err(INVALID);
            }
            if retried {
                server.without_schema.store(true, Ordering::Relaxed);
            }
            return Ok(());
        }
        return Err(Problem::last(Problem::of_status(status).code));
    }
}

async fn hear(
    response: Response,
    json: &mut Json,
    say: &mut impl FnMut(String),
) -> Result<(), Problem> {
    if !media_type(response.headers()).contains("text/event-stream") {
        let body = whole(response).await.map_err(|error| lost(&error))?;
        let answer: Value = serde_json::from_slice(&body).map_err(|_| INVALID)?;
        let (text, _) = choice(&answer, false)?;
        say(json.take(text)?);
        return Ok(());
    }
    let mut lines = Lines::of(response);
    let mut stopped = false;
    loop {
        let data = lines.data().await.map_err(|broken| match broken {
            Broken::Off(error) => lost(&error),
            Broken::Cut => CUT,
        })?;
        let Some(data) = data else {
            return if stopped { Ok(()) } else { Err(CUT) };
        };
        let data = data.trim();
        if data == "[DONE]" {
            return Ok(());
        }
        let chunk: Value = serde_json::from_str(data).map_err(|_| INVALID)?;
        let (text, stop) = choice(&chunk, true)?;
        if !text.is_empty() {
            if stopped {
                return Err(INVALID);
            }
            say(json.take(text)?);
        }
        stopped |= stop;
    }
}

fn choice(answer: &Value, streamed: bool) -> Result<(&str, bool), Problem> {
    if !answer.is_object() || is_told(answer.get("error")) {
        return Err(INVALID);
    }
    let choice = match answer["choices"].as_array().map(Vec::as_slice) {
        Some([]) if streamed => return Ok(("", false)),
        Some([choice]) if choice.is_object() => choice,
        _ => return Err(INVALID),
    };
    let stop = match &choice["finish_reason"] {
        Value::Null => false,
        Value::String(reason) if reason == "stop" => true,
        _ => return Err(CUT),
    };
    let message = match &choice[if streamed { "delta" } else { "message" }] {
        Value::Null if stop => return Ok(("", true)),
        Value::Object(message) => message,
        _ => return Err(INVALID),
    };
    if is_told(message.get("refusal")) || is_told(message.get("tool_calls")) {
        return Err(INVALID);
    }
    match message.get("content") {
        None | Some(Value::Null) => Ok(("", stop)),
        Some(Value::String(text)) => Ok((text, stop)),
        Some(_) => Err(INVALID),
    }
}

#[derive(Default)]
pub(crate) struct Json {
    held: String,
    thinking: bool,
    started: bool,
    brackets: usize,
    quoted: bool,
    escaped: bool,
}

impl Json {
    pub(crate) fn take(&mut self, text: &str) -> Result<String, Problem> {
        let mut rest = std::mem::take(&mut self.held);
        rest.push_str(text);
        let mut rest = rest.as_str();
        let mut kept = String::new();
        while let Some(next) = rest.chars().next() {
            if self.thinking {
                let Some(end) = rest.find(THOUGHT) else {
                    let begun = (1..THOUGHT.len())
                        .rev()
                        .find(|length| rest.ends_with(&THOUGHT[..*length]));
                    self.held = THOUGHT[..begun.unwrap_or(0)].to_owned();
                    break;
                };
                self.thinking = false;
                rest = &rest[end + THOUGHT.len()..];
                continue;
            }
            if next == '<' && !self.quoted && !self.escaped {
                if let Some(after) = rest.strip_prefix(THINKS) {
                    self.thinking = true;
                    rest = after;
                    continue;
                }
                if THINKS.starts_with(rest) {
                    self.held = rest.to_owned();
                    break;
                }
            }
            if self.escaped {
                self.escaped = false;
            } else if self.started {
                match next {
                    '"' => self.quoted = !self.quoted,
                    '\\' if self.quoted => self.escaped = true,
                    _ => {}
                }
            } else {
                match next {
                    '[' => self.brackets += 1,
                    ']' => self.brackets = self.brackets.saturating_sub(1),
                    '{' if self.brackets > 0 => return Err(INVALID),
                    '{' => self.started = true,
                    _ => {}
                }
            }
            if self.started {
                kept.push(next);
            }
            rest = &rest[next.len_utf8()..];
        }
        Ok(kept)
    }
}

pub(crate) fn refuses_schema(body: &[u8]) -> bool {
    let body: Value = serde_json::from_slice(body)
        .unwrap_or_else(|_| String::from_utf8_lossy(body).into_owned().into());
    let mut error = &body;
    if let Value::Object(fields) = error {
        error = fields
            .get("error")
            .or(fields.get("detail"))
            .unwrap_or(error);
    }
    if let Value::Array(errors) = error {
        let [only] = errors.as_slice() else {
            return false;
        };
        error = only;
    }
    let (message, about_schema) = match error {
        Value::String(message) => (message.clone(), false),
        Value::Object(fields) => {
            let nowhere = Vec::new();
            let location = match fields.get("loc") {
                None => &nowhere,
                Some(Value::Array(location)) => location,
                Some(_) => return false,
            };
            let named = [fields.get("param"), fields.get("field")];
            let mut places = location.iter().chain(named.into_iter().flatten());
            let about_schema = places
                .clone()
                .any(|place| place == "response_format" || place == "json_schema");
            if !about_schema && places.any(|place| is_told(Some(place)) && place != "body") {
                return false;
            }
            let words = ["message", "msg", "code", "type", "detail"];
            let words = words.iter().filter_map(|name| fields.get(*name)?.as_str());
            (words.collect::<Vec<_>>().join(" "), about_schema)
        }
        _ => return false,
    };
    let message = message.split('{').next().unwrap_or_default();
    let message = message.to_lowercase().replace(['_', '-'], " ");
    let says = |words: &[&str]| words.iter().any(|word| message.contains(word));
    let elsewhere = says(&[
        "api key",
        "authentication",
        "unauthorized",
        "forbidden",
        "rate limit",
        "model not found",
        "unknown model",
        "timeout",
        "timed out",
    ]);
    let refuses = || {
        says(&["response format", "json schema"])
            && says(&[
                "unsupported",
                "not support",
                "not available",
                "not allowed",
                "not permitted",
                "invalid",
                "unknown",
                "unrecognized",
                "not implemented",
                "not accept",
            ])
    };
    !elsewhere && (about_schema || refuses())
}
