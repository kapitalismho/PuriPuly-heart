use std::fmt;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

use crate::questions::{Answers, Service};

const DECIDERS: [&str; 3] = [
    "perplexity/pplx-decider-v1.3:free",
    "perplexity/pplx-decider-v1.3-20261112:free",
    "perplexity/pplx-decider-v1.3-20261112",
];
const LEAST_CONFIDENCE: f64 = 0.6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answered {
    Rejected(&'static str),
    Unverified(&'static str),
}

use Answered::{Rejected, Unverified};

struct Distinct(Value);

struct DistinctVisitor;

impl<'de> Deserialize<'de> for Distinct {
    fn deserialize<D: Deserializer<'de>>(source: D) -> Result<Self, D::Error> {
        source.deserialize_any(DistinctVisitor).map(Self)
    }
}

impl<'de> Visitor<'de> for DistinctVisitor {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("JSON without repeated names")
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_bool<E>(self, value: bool) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_i64<E>(self, value: i64) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_u64<E>(self, value: u64) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_f64<E>(self, value: f64) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_str<E>(self, value: &str) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<Value, A::Error> {
        let mut values = Vec::new();
        while let Some(Distinct(value)) = items.next_element()? {
            values.push(value);
        }
        Ok(values.into())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut items: A) -> Result<Value, A::Error> {
        let mut values = Map::new();
        while let Some((name, Distinct(value))) = items.next_entry::<String, _>()? {
            if values.insert(name, value).is_some() {
                return Err(de::Error::custom("repeated name"));
            }
        }
        Ok(values.into())
    }
}

pub fn read(
    service: Service,
    content: &[u8],
    questions: &Map<String, Value>,
) -> Result<Answers, Answered> {
    let Distinct(data) = serde_json::from_slice(content).map_err(|error| {
        Rejected(if error.is_data() {
            "duplicate_field"
        } else {
            "invalid_json"
        })
    })?;
    if !data.is_object() || data.get("error").is_some() {
        return Err(Rejected("invalid_shape"));
    }
    if service == Service::OpenRouter {
        verify_free(&data)?;
    }
    let answers = choices(&data, questions)?;
    if service == Service::Gemini {
        let confidence = data["answers"]["scope"]["confidence"]
            .as_f64()
            .ok_or(Rejected("no_confidence"))?;
        let applies = answers
            .iter()
            .any(|(name, answer)| name == "scope" && answer == "apply");
        if applies && confidence < LEAST_CONFIDENCE {
            return Err(Rejected("uncertain_scope"));
        }
    }
    Ok(answers)
}

fn verify_free(data: &Value) -> Result<(), Answered> {
    let model = data["model"].as_str();
    if !model.is_some_and(|model| DECIDERS.contains(&model)) {
        return Err(Unverified("classifier_model_unverified"));
    }
    if data["provider"] != "Perplexity" {
        return Err(Unverified("classifier_provider_unverified"));
    }
    let cost = data["usage"]["cost"]
        .as_number()
        .and_then(Number::as_f64)
        .ok_or(Unverified("classifier_cost_unverified"))?;
    if cost != 0.0 {
        return Err(Unverified("classifier_cost_nonzero"));
    }
    Ok(())
}

fn choices(data: &Value, questions: &Map<String, Value>) -> Result<Answers, Answered> {
    let answers = data["answers"]
        .as_object()
        .filter(|answers| {
            answers.len() == questions.len()
                && questions.keys().all(|name| answers.contains_key(name))
        })
        .ok_or(Rejected("answer_keys"))?;
    questions
        .iter()
        .map(|(name, question)| {
            let answer = &answers[name];
            if answer["type"] != "choice" {
                return Err(Rejected("no_choice"));
            }
            let choice = answer["choice"]
                .as_str()
                .filter(|choice| question["criteria"].get(choice).is_some())
                .ok_or(Rejected("unknown_choice"))?;
            Ok((name.clone(), choice.to_owned()))
        })
        .collect()
}
