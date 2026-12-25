use puripuly_network::{HttpClients, Secret};
use reqwest::Response;
use reqwest::header::{CONTENT_TYPE, HeaderValue};
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedSender;
use url::Url;

use super::{Manner, Model, News, Question, read, say, told as is_told};
use crate::picture::send_size;
use crate::problem::Problem;
use crate::prompt::{Boxes, prompt};
use crate::wire::{Lines, Upload, Written, lost, whole};

const MODELS: &str = "https://generativelanguage.googleapis.com/v1beta/models";
const ULTRA_HIGH: &str = "MEDIA_RESOLUTION_ULTRA_HIGH";

#[derive(Clone, Copy, Debug, Default)]
pub struct Tuning {
    pub thinking: Option<&'static str>,
    pub resolution: Option<&'static str>,
}

fn key(secret: &Secret) -> Result<HeaderValue, Problem> {
    let mut value = HeaderValue::from_str(secret.expose()).map_err(|_| Problem::REFUSED_KEY)?;
    value.set_sensitive(true);
    Ok(value)
}

fn address(model: Model, call: &str) -> Url {
    let address = format!("{MODELS}/{}{call}", model.as_str());
    Url::parse(&address).expect("a constant address")
}

pub(super) async fn look_up(
    http: &HttpClients,
    secret: &Secret,
    model: Model,
) -> Result<(), Problem> {
    let url = address(model, "");
    let line = http.first_party(&url)?;
    let asking = line.client.get(url).header("x-goog-api-key", key(secret)?);
    let response = asking.send().await.map_err(|error| lost(&error))?;
    if response.status() != 200 {
        return Err(refusal(response).await?);
    }
    let body = whole(response).await.map_err(|error| lost(&error))?;
    let about: Value = serde_json::from_slice(&body).map_err(|_| Problem::INVALID)?;
    if about["name"] == format!("models/{}", model.as_str()) {
        Ok(())
    } else {
        Err(Problem::REJECTED)
    }
}

pub(crate) fn body(question: &Question, model: Model, manner: Manner) -> Value {
    let picture = &question.picture;
    let size = send_size(picture.size);
    let prompt = prompt(&question.language, size, Boxes::Google, manner.detail);
    let helium = model == Model::Helium;
    let usual = if helium {
        ULTRA_HIGH
    } else {
        "MEDIA_RESOLUTION_HIGH"
    };
    let resolution = manner.tuning.resolution.unwrap_or(usual);
    let mut image = json!({
        "inline_data": { "mime_type": "image/jpeg", "data": picture.jpeg_base64 },
    });
    let mut config = json!({
        "maxOutputTokens": if helium { 65536 } else { 8192 },
        "thinkingConfig": { "thinkingLevel": manner.tuning.thinking.unwrap_or("MINIMAL") },
        "responseMimeType": "application/json",
        "responseJsonSchema": prompt.schema,
    });
    if resolution == ULTRA_HIGH {
        image["mediaResolution"] = json!({ "level": resolution });
    } else {
        config["mediaResolution"] = resolution.into();
    }
    json!({
        "systemInstruction": { "parts": [{ "text": prompt.instructions }] },
        "contents": [{ "role": "user", "parts": [image, { "text": prompt.user_message }] }],
        "generationConfig": config,
    })
}

pub(super) async fn ask(
    http: &HttpClients,
    secret: &Secret,
    model: Model,
    question: &Question,
    manner: Manner,
    told: &UnboundedSender<News>,
) -> Result<(), Problem> {
    let url = address(model, ":streamGenerateContent?alt=sse");
    let line = http.first_party(&url)?;
    let body = Written::Compact.write(&body(question, model, manner));
    let asking = line
        .client
        .post(url)
        .header("x-goog-api-key", key(secret)?)
        .header(CONTENT_TYPE, "application/json")
        .body(Upload::body(body, told.clone()));
    let response = asking.send().await.map_err(|error| lost(&error))?;
    answered(response, model, told).await
}

pub(crate) async fn answered(
    response: Response,
    model: Model,
    told: &UnboundedSender<News>,
) -> Result<(), Problem> {
    if response.status() != 200 {
        return Err(refusal(response).await?);
    }
    let mut lines = Lines::of(response);
    let mut heard = Heard::new(model);
    while let Some(line) = lines.next().await.map_err(|error| lost(&error))? {
        heard.hear(&line, |text| say(told, text))?;
    }
    let _ = told.send(heard.end()?);
    Ok(())
}

async fn refusal(response: Response) -> Result<Problem, Problem> {
    let usual = Problem::of_status(response.status().as_u16());
    let body = whole(response).await.map_err(|error| lost(&error))?;
    Ok(refused(usual, &body))
}

pub(crate) fn refused(usual: Problem, body: &[u8]) -> Problem {
    let Ok(answer) = serde_json::from_slice::<Value>(body) else {
        return usual;
    };
    let error = &answer["error"];
    let details = error["details"].as_array().into_iter().flatten();
    let mut reasons = details.filter_map(|detail| detail["reason"].as_str());
    if reasons.any(|reason| matches!(reason, "API_KEY_INVALID" | "API_KEY_EXPIRED")) {
        return Problem::REFUSED_KEY;
    }
    match error["status"].as_str() {
        Some("UNAUTHENTICATED" | "PERMISSION_DENIED" | "RESOURCE_EXHAUSTED") => {
            Problem::of_event(Some(error), false)
        }
        _ => usual,
    }
}

struct Heard {
    model: String,
    usage: Value,
    stopped: bool,
}

impl Heard {
    fn new(model: Model) -> Self {
        Self {
            model: model.as_str().to_owned(),
            usage: json!({}),
            stopped: false,
        }
    }

    fn hear(&mut self, line: &str, mut say: impl FnMut(String)) -> Result<(), Problem> {
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            return Ok(());
        };
        if data.is_empty() || data == "[DONE]" {
            return Ok(());
        }
        let mut chunk = read(data)?;
        if is_told(chunk.get("error")) {
            return Err(Problem::of_event(chunk.get("error"), false));
        }
        let blocked = chunk
            .get("promptFeedback")
            .map(|found| &found["blockReason"]);
        if is_told(blocked) {
            return Err(Problem::UNSAFE);
        }
        if is_told(chunk.get("usageMetadata")) {
            self.usage = chunk["usageMetadata"].take();
        }
        if let Some(Value::String(model)) = chunk.get("modelVersion")
            && !model.is_empty()
        {
            model.clone_into(&mut self.model);
        }
        let candidates = match chunk.get("candidates") {
            Some(Value::Array(candidates)) => candidates.as_slice(),
            _ => &[],
        };
        let candidate = match candidates {
            [] => return Ok(()),
            [candidate] => candidate,
            _ => return Err(Problem::INVALID),
        };
        let mut ratings = candidate["safetyRatings"].as_array().into_iter().flatten();
        if ratings.any(|rating| is_told(rating.get("blocked"))) {
            return Err(Problem::UNSAFE);
        }
        let reason = candidate["finishReason"].as_str().unwrap_or_default();
        match reason {
            "" | "STOP" => {}
            "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII"
            | "IMAGE_SAFETY" => return Err(Problem::UNSAFE),
            _ => return Err(Problem::INCOMPLETE),
        }
        for part in candidate["content"]["parts"]
            .as_array()
            .into_iter()
            .flatten()
        {
            if part["thought"] == true {
                continue;
            }
            match part.get("text") {
                None | Some(Value::Null) => {}
                Some(Value::String(text)) if !self.stopped => say(text.clone()),
                Some(_) => return Err(Problem::INVALID),
            }
        }
        self.stopped |= reason == "STOP";
        Ok(())
    }

    fn end(self) -> Result<News, Problem> {
        if !self.stopped {
            return Err(Problem::INCOMPLETE);
        }
        Ok(News::Finished {
            model: self.model,
            usage: self.usage,
        })
    }
}
