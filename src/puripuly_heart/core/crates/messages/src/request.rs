use serde::Serialize;
use serde_json::{Value, json};

use crate::schema::check;
use crate::{Channel, Hello, Map, PROTOCOL_VERSION, ProtocolError};

pub const REQUEST_PROTOCOL_VERSION: i64 = 1;
pub const MAX_REQUEST_BYTES: usize = 64 * 1024;
pub const MAX_RESPONSE_BYTES: usize = 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub enum Opening {
    Client(Hello),
    Request(Request),
}

#[derive(Clone, Debug, PartialEq)]
pub enum OpeningError {
    Client(ProtocolError),
    Request {
        request_id: Option<String>,
        error: Box<RequestError>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub request_id: Option<String>,
    pub instance_id: Option<String>,
    pub method: Method,
}

#[derive(Clone, PartialEq)]
pub enum Method {
    Capabilities,
    Query {
        name: String,
        values: Map,
    },
    Submit {
        name: String,
        values: Map,
        request_id: String,
        expected_revision: Option<Value>,
    },
    Operation {
        operation_id: String,
    },
    Cancel {
        operation_id: String,
    },
    Wait {
        operation_id: String,
        timeout: Option<f64>,
    },
    Subscribe(Subscription),
}

impl std::fmt::Debug for Method {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Capabilities => formatter.write_str("capabilities"),
            Self::Query { name, .. } => write!(formatter, "query {name}"),
            Self::Submit { name, .. } => write!(formatter, "submit {name}"),
            Self::Operation { operation_id } => write!(formatter, "operation {operation_id}"),
            Self::Cancel { operation_id } => write!(formatter, "cancel {operation_id}"),
            Self::Wait { operation_id, .. } => write!(formatter, "wait {operation_id}"),
            Self::Subscribe(subscription) => write!(formatter, "subscribe {subscription:?}"),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Subscription {
    pub topics: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channel: Option<Channel>,
    pub include_transcripts: bool,
    pub include_translations: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub after: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cursor_instance_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Response {
    pub instance_id: String,
    pub request_id: Option<String>,
    pub outcome: Outcome,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Result(Map),
    Event(Map),
    Error(RequestError),
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RequestError {
    pub code: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<Map>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MalformedResponse;

impl RequestError {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            diagnostics: None,
        }
    }

    fn malformed(message: impl Into<String>) -> Self {
        Self::new("malformed_request", message)
    }
}

impl Method {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Capabilities => "capabilities",
            Self::Query { .. } => "query",
            Self::Submit { .. } => "submit",
            Self::Operation { .. } => "operation",
            Self::Cancel { .. } => "cancel",
            Self::Wait { .. } => "wait",
            Self::Subscribe(_) => "subscribe",
        }
    }

    fn arguments(&self) -> Value {
        match self {
            Self::Capabilities => json!({}),
            Self::Query { name, values } => json!({ "name": name, "values": values }),
            Self::Submit {
                name,
                values,
                request_id,
                expected_revision,
            } => json!({
                "name": name,
                "values": values,
                "request_id": request_id,
                "expected_revision": expected_revision,
            }),
            Self::Operation { operation_id } | Self::Cancel { operation_id } => {
                json!({ "operation_id": operation_id })
            }
            Self::Wait {
                operation_id,
                timeout,
            } => json!({ "operation_id": operation_id, "timeout": timeout }),
            Self::Subscribe(subscription) => json!(subscription),
        }
    }
}

impl Request {
    pub fn to_line(&self) -> String {
        let mut line = Map::new();
        line.insert("protocol".into(), REQUEST_PROTOCOL_VERSION.into());
        if let Some(instance_id) = &self.instance_id {
            line.insert("instance_id".into(), instance_id.as_str().into());
        }
        line.insert("request_id".into(), self.request_id.clone().into());
        line.insert("method".into(), self.method.name().into());
        line.insert("arguments".into(), self.method.arguments());
        crate::to_line(&line)
    }
}

impl Response {
    pub fn to_line(&self) -> String {
        #[derive(Serialize)]
        struct Line<'a> {
            protocol: i64,
            instance_id: &'a str,
            request_id: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            result: Option<&'a Map>,
            #[serde(skip_serializing_if = "Option::is_none")]
            event: Option<&'a Map>,
            #[serde(skip_serializing_if = "Option::is_none")]
            error: Option<&'a RequestError>,
        }
        let mut line = Line {
            protocol: REQUEST_PROTOCOL_VERSION,
            instance_id: &self.instance_id,
            request_id: self.request_id.as_deref(),
            result: None,
            event: None,
            error: None,
        };
        match &self.outcome {
            Outcome::Result(result) => line.result = Some(result),
            Outcome::Event(event) => line.event = Some(event),
            Outcome::Error(error) => line.error = Some(error),
        }
        crate::to_line(&line)
    }
}

pub fn decode_opening(line: impl AsRef<[u8]>) -> Result<Opening, OpeningError> {
    let refuse = |message| OpeningError::Request {
        request_id: None,
        error: RequestError::malformed(message).into(),
    };
    let value: Value = serde_json::from_slice(line.as_ref())
        .map_err(|_| refuse("Invalid JSON control request"))?;
    if value.get("type").and_then(Value::as_str) == Some("hello") {
        return decode_hello(value)
            .map(Opening::Client)
            .map_err(OpeningError::Client);
    }
    let Value::Object(line) = value else {
        return Err(refuse("Control request must be a JSON object"));
    };
    let request_id = line
        .get("request_id")
        .and_then(Value::as_str)
        .map(str::to_owned);
    match decode_request(line, request_id.clone()) {
        Ok(request) => Ok(Opening::Request(request)),
        Err(error) => Err(OpeningError::Request {
            request_id,
            error: error.into(),
        }),
    }
}

fn decode_hello(mut value: Value) -> Result<Hello, ProtocolError> {
    if value.get("protocol").and_then(Value::as_i64) != Some(PROTOCOL_VERSION) {
        return Err(ProtocolError::incompatible());
    }
    check("ClientMessage", &value)
        .map_err(|invalid| ProtocolError::invalid(invalid.to_string()))?;
    if let Some(hello) = value.as_object_mut() {
        hello.remove("type");
    }
    serde_json::from_value(value).map_err(|_| ProtocolError::invalid("$: unexpected value"))
}

fn decode_request(mut line: Map, request_id: Option<String>) -> Result<Request, RequestError> {
    if line.get("protocol").and_then(Value::as_i64) != Some(REQUEST_PROTOCOL_VERSION) {
        return Err(RequestError::new(
            "unsupported_protocol",
            "Unsupported control protocol version",
        ));
    }
    let instance_id = match line.remove("instance_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(instance_id)) => Some(instance_id),
        Some(_) => {
            return Err(RequestError::new(
                "stale_instance",
                "Control instance changed; rediscover it",
            ));
        }
    };
    let arguments = match line.remove("arguments") {
        None => Map::new(),
        Some(Value::Object(arguments)) => arguments,
        Some(_) => return Err(RequestError::malformed("Arguments must be an object")),
    };
    let method = line.get("method").and_then(Value::as_str);
    Ok(Request {
        request_id,
        instance_id,
        method: decode_method(method, arguments)?,
    })
}

fn decode_method(method: Option<&str>, mut arguments: Map) -> Result<Method, RequestError> {
    Ok(match method {
        Some("capabilities") => Method::Capabilities,
        Some("query") => Method::Query {
            name: required_string(&mut arguments, "name")?,
            values: object(&mut arguments, "values")?,
        },
        Some("submit") => Method::Submit {
            name: required_string(&mut arguments, "name")?,
            values: object(&mut arguments, "values")?,
            request_id: required_string(&mut arguments, "request_id")?,
            expected_revision: present(&mut arguments, "expected_revision"),
        },
        Some("operation") => Method::Operation {
            operation_id: required_string(&mut arguments, "operation_id")?,
        },
        Some("cancel") => Method::Cancel {
            operation_id: required_string(&mut arguments, "operation_id")?,
        },
        Some("wait") => Method::Wait {
            operation_id: required_string(&mut arguments, "operation_id")?,
            timeout: present(&mut arguments, "timeout")
                .map(|timeout| {
                    timeout
                        .as_f64()
                        .filter(|seconds| (0.0..=3600.0).contains(seconds))
                        .ok_or_else(|| {
                            RequestError::malformed("Timeout must be between 0 and 3600 seconds")
                        })
                })
                .transpose()?,
        },
        Some("subscribe") => Method::Subscribe(subscription(arguments)?),
        _ => {
            return Err(RequestError::new(
                "unknown_method",
                "Unknown control method",
            ));
        }
    })
}

fn subscription(mut arguments: Map) -> Result<Subscription, RequestError> {
    let topics = arguments
        .remove("topics")
        .and_then(|topics| serde_json::from_value::<Vec<String>>(topics).ok())
        .filter(|topics| (1..=16).contains(&topics.len()))
        .ok_or_else(|| RequestError::malformed("Specify up to 16 subscription topics"))?;
    let channel = present(&mut arguments, "channel")
        .map(|channel| {
            channel
                .as_str()
                .and_then(Channel::parse)
                .ok_or_else(|| RequestError::malformed("Channel must be self or peer"))
        })
        .transpose()?;
    let mut flag = |name: &str| match arguments.remove(name) {
        None => Ok(false),
        Some(Value::Bool(flag)) => Ok(flag),
        Some(_) => Err(RequestError::malformed(format!("{name} must be boolean"))),
    };
    let include_transcripts = flag("include_transcripts")?;
    let include_translations = flag("include_translations")?;
    let after = present(&mut arguments, "after")
        .map(|after| {
            after.as_u64().ok_or_else(|| {
                RequestError::malformed("Subscription cursor must be a nonnegative sequence number")
            })
        })
        .transpose()?;
    let cursor_instance_id = present(&mut arguments, "cursor_instance_id")
        .map(|identity| match identity {
            Value::String(identity) if identity.chars().count() <= 64 => Ok(identity),
            _ => Err(RequestError::malformed("Invalid cursor instance identity")),
        })
        .transpose()?;
    Ok(Subscription {
        topics,
        channel,
        include_transcripts,
        include_translations,
        after,
        cursor_instance_id,
    })
}

fn present(values: &mut Map, name: &str) -> Option<Value> {
    values.remove(name).filter(|value| !value.is_null())
}

fn required_string(values: &mut Map, name: &str) -> Result<String, RequestError> {
    match values.remove(name) {
        Some(Value::String(value)) if (1..=256).contains(&value.chars().count()) => Ok(value),
        _ => Err(RequestError::malformed(format!(
            "{name} must be a nonempty string"
        ))),
    }
}

fn object(values: &mut Map, name: &str) -> Result<Map, RequestError> {
    match values.remove(name) {
        None => Ok(Map::new()),
        Some(Value::Object(value)) => Ok(value),
        Some(_) => Err(RequestError::malformed(format!("{name} must be an object"))),
    }
}

pub fn decode_response(line: impl AsRef<[u8]>) -> Result<Response, MalformedResponse> {
    let Ok(Value::Object(mut line)) = serde_json::from_slice(line.as_ref()) else {
        return Err(MalformedResponse);
    };
    let text = |value: Option<Value>| match value {
        Some(Value::String(text)) => Ok(text),
        _ => Err(MalformedResponse),
    };
    if line.get("protocol").and_then(Value::as_i64) != Some(REQUEST_PROTOCOL_VERSION) {
        return Err(MalformedResponse);
    }
    let instance_id = text(line.remove("instance_id"))?;
    let request_id = present(&mut line, "request_id")
        .map(|id| text(Some(id)))
        .transpose()?;
    let outcome = match (
        line.remove("result"),
        line.remove("event"),
        line.remove("error"),
    ) {
        (Some(Value::Object(result)), None, None) => Outcome::Result(result),
        (None, Some(Value::Object(event)), None) => Outcome::Event(event),
        (None, None, Some(Value::Object(mut error))) => Outcome::Error(RequestError {
            code: text(error.remove("code"))?,
            message: text(error.remove("message"))?,
            diagnostics: match error.remove("diagnostics") {
                Some(Value::Object(diagnostics)) => Some(diagnostics),
                _ => None,
            },
        }),
        _ => return Err(MalformedResponse),
    };
    Ok(Response {
        instance_id,
        request_id,
        outcome,
    })
}
