use puripuly_network::first_party::media_type;
use puripuly_network::{HttpClients, Secret};
use reqwest::Response;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderValue};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc::UnboundedSender;
use url::Url;

use super::selected::Selected;
use super::{Model, News, Question, google, read, say};
use crate::picture::send_size;
use crate::problem::Problem;
use crate::prompt::{Boxes, Detail, prompt};
use crate::wire::{Broken, Lines, Upload, Written, lost, whole};

const RESPONSES: &str = "https://api.openai.com/v1/responses";
const LONGEST_ANSWER: u32 = 8192;

pub(crate) fn asked(question: &Question, detail: Detail) -> Map<String, Value> {
    let picture = &question.picture;
    let size = send_size(picture.size);
    let prompt = prompt(&question.language, size, Boxes::Pixels, detail);
    let image = format!("data:image/jpeg;base64,{}", picture.jpeg_base64);
    let Value::Object(body) = json!({
        "model": Model::Luna.as_str(),
        "store": false,
        "prompt_cache_options": { "mode": "explicit" },
        "reasoning": { "effort": "none" },
        "instructions": prompt.instructions,
        "input": [{
            "type": "message",
            "role": "user",
            "content": [
                { "type": "input_image", "image_url": image },
                { "type": "input_text", "text": prompt.user_message },
            ],
        }],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "blocks",
                "schema": prompt.schema,
                "strict": true,
            }
        },
    }) else {
        unreachable!("the literal is an object")
    };
    body
}

pub(crate) fn body(question: &Question, detail: Detail) -> Vec<u8> {
    let mut body = asked(question, detail);
    body.insert("stream".to_owned(), true.into());
    body.insert("max_output_tokens".to_owned(), LONGEST_ANSWER.into());
    Written::Ascii.write(&body.into())
}

pub(crate) fn bearer(token: &str) -> Result<HeaderValue, Problem> {
    let mut value =
        HeaderValue::from_str(&format!("Bearer {token}")).map_err(|_| Problem::REFUSED_KEY)?;
    value.set_sensitive(true);
    Ok(value)
}

pub(super) async fn ask(
    http: &HttpClients,
    key: &Secret,
    question: &Question,
    detail: Detail,
    told: &UnboundedSender<News>,
) -> Result<(), Problem> {
    let url = Url::parse(RESPONSES).expect("a constant address");
    let line = http.first_party(&url)?;
    let asking = line
        .client
        .post(url)
        .header(AUTHORIZATION, bearer(key.expose())?)
        .header(CONTENT_TYPE, "application/json")
        .body(Upload::body(body(question, detail), told.clone()));
    super::within(async {
        let response = asking.send().await.map_err(|error| lost(&error))?;
        answered(response, told).await
    })
    .await
}

pub(crate) async fn answered(
    response: Response,
    told: &UnboundedSender<News>,
) -> Result<(), Problem> {
    let status = response.status().as_u16();
    if status != 200 {
        let body = whole(response).await.map_err(|error| lost(&error))?;
        return Err(google::refused(Problem::of_status(status), &body));
    }
    if media_type(response.headers()) != "text/event-stream" {
        return Err(Problem::INVALID);
    }
    let mut lines = Lines::of(response);
    let mut heard = Heard::default();
    loop {
        let data = lines.data().await.map_err(|broken| match broken {
            Broken::Off(error) => lost(&error),
            Broken::Cut => Problem::INCOMPLETE,
        })?;
        let event = read(&data.ok_or(Problem::INCOMPLETE)?)?;
        if let Some(finished) = heard.hear(&event, true, |text| say(told, text))? {
            let _ = told.send(finished);
            return Ok(());
        }
    }
}

#[derive(Default)]
pub(crate) struct Heard(Selected);

impl Heard {
    pub(crate) fn hear(
        &mut self,
        event: &Map<String, Value>,
        must_say_completed: bool,
        mut say: impl FnMut(String),
    ) -> Result<Option<News>, Problem> {
        say(self.0.hear(event)?);
        let kind = event.get("type").and_then(Value::as_str);
        match kind.unwrap_or_default() {
            "response.completed" => {
                let nothing = Map::new();
                let response = event.get("response").and_then(Value::as_object);
                let response = response.unwrap_or(&nothing);
                let status = response.get("status").and_then(Value::as_str);
                if status != Some("completed") && (must_say_completed || status.is_some()) {
                    return Err(Problem::INCOMPLETE);
                }
                if refuses(response) {
                    return Err(Problem::UNSAFE);
                }
                say(self.0.finish(response)?);
                Ok(Some(finished(response)))
            }
            kind @ ("response.failed" | "response.incomplete" | "error") => {
                let own = event.get("error").filter(|error| super::told(Some(error)));
                let nested = event
                    .get("response")
                    .and_then(|response| response.get("error"));
                Err(Problem::of_event(
                    own.or(nested),
                    kind == "response.incomplete",
                ))
            }
            "response.refusal.delta" | "response.refusal.done" => Err(Problem::UNSAFE),
            "text_delta" | "completed" if must_say_completed => Err(Problem::INVALID),
            _ => Ok(None),
        }
    }
}

pub(crate) fn refuses(response: &Map<String, Value>) -> bool {
    let output = response.get("output").and_then(Value::as_array);
    output.into_iter().flatten().any(|item| {
        let content = item["content"].as_array().into_iter().flatten();
        content
            .into_iter()
            .any(|part| part["type"].as_str() == Some("refusal"))
    })
}

pub(crate) fn finished(response: &Map<String, Value>) -> News {
    let model = response.get("model").and_then(Value::as_str);
    let model = model.filter(|model| !model.is_empty());
    let usage = response
        .get("usage")
        .filter(|usage| super::told(Some(usage)));
    News::Finished {
        model: model.unwrap_or(Model::Luna.as_str()).to_owned(),
        usage: usage.cloned().unwrap_or_else(|| json!({})),
    }
}
