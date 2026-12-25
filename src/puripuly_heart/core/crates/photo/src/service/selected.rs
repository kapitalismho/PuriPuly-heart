use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::problem::Problem;

const INVALID: Problem = Problem::INVALID;
const LARGEST_WHOLE: f64 = 9_007_199_254_740_991.0;

type Fields = Map<String, Value>;
type Place = (u64, String);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Commentary,
    Final,
}

#[derive(Debug)]
struct Item {
    id: String,
    kind: String,
    phase: Option<Phase>,
    done: bool,
    held: String,
}

#[derive(Debug, PartialEq)]
struct Piece {
    number: f64,
    place: Option<Place>,
    indexed: bool,
    text: String,
}

#[derive(Debug, Default)]
pub(crate) struct Selected {
    items: BTreeMap<u64, Item>,
    chosen: Option<u64>,
    loose: Option<Option<Place>>,
    held: String,
    last: Option<Piece>,
}

fn phase(item: &Fields) -> Result<Option<Phase>, Problem> {
    match item.get("phase") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) if name == "commentary" => Ok(Some(Phase::Commentary)),
        Some(Value::String(name)) if name == "final_answer" => Ok(Some(Phase::Final)),
        Some(_) => Err(INVALID),
    }
}

fn place(index: Option<&Value>, id: Option<&Value>) -> Result<Place, Problem> {
    let index = index.and_then(Value::as_u64).ok_or(INVALID)?;
    let id = id.and_then(Value::as_str).filter(|id| !id.is_empty());
    Ok((index, id.ok_or(INVALID)?.to_owned()))
}

fn agree(before: Option<Phase>, now: Option<Phase>) -> Result<Option<Phase>, Problem> {
    match (before, now) {
        (Some(before), Some(now)) if before != now => Err(INVALID),
        (before, now) => Ok(now.or(before)),
    }
}

impl Selected {
    pub(crate) fn hear(&mut self, event: &Fields) -> Result<String, Problem> {
        match event.get("type").and_then(Value::as_str) {
            Some("response.output_item.added") => self.item(event, true),
            Some("response.output_item.done") => self.item(event, false),
            Some("response.output_text.delta") => self.piece(event),
            _ => Ok(String::new()),
        }
    }

    fn item(&mut self, event: &Fields, added: bool) -> Result<String, Problem> {
        let item = event.get("item").and_then(Value::as_object);
        let item = item.ok_or(INVALID)?;
        let kind = item.get("type").and_then(Value::as_str).ok_or(INVALID)?;
        let (index, id) = place(event.get("output_index"), item.get("id"))?;
        let message = kind == "message";
        let mut phase = if message { phase(item)? } else { None };
        if message && item.get("role").is_none_or(|role| role != "assistant") {
            return Err(INVALID);
        }
        if added {
            let last = self.items.last_key_value().map(|(last, _)| *last);
            if self.loose.is_some()
                || last.is_some_and(|last| index <= last)
                || self.items.values().any(|other| other.id == id)
            {
                return Err(INVALID);
            }
            self.items.insert(
                index,
                Item {
                    id,
                    kind: kind.to_owned(),
                    phase,
                    done: false,
                    held: String::new(),
                },
            );
        } else {
            let known = self.items.get_mut(&index).ok_or(INVALID)?;
            if known.done || known.id != id || known.kind != kind {
                return Err(INVALID);
            }
            phase = agree(known.phase, phase)?;
            known.phase = phase;
            known.done = true;
        }
        if phase != Some(Phase::Final) {
            return Ok(String::new());
        }
        if self.chosen.is_some_and(|chosen| chosen != index) {
            return Err(INVALID);
        }
        self.chosen = Some(index);
        Ok(self.release(index))
    }

    fn release(&mut self, index: u64) -> String {
        let item = self.items.get_mut(&index);
        item.map(|item| std::mem::take(&mut item.held))
            .unwrap_or_default()
    }

    fn piece(&mut self, event: &Fields) -> Result<String, Problem> {
        let text = event.get("delta").and_then(Value::as_str).ok_or(INVALID)?;
        let indexed = match event.get("content_index") {
            None => false,
            Some(index) if index.as_u64() == Some(0) => true,
            Some(_) => return Err(INVALID),
        };
        let from = match (event.get("output_index"), event.get("item_id")) {
            (None, None) => None,
            (index, id) => Some(place(index, id)?),
        };
        if !self.items.is_empty() {
            let (index, id) = from.as_ref().ok_or(INVALID)?;
            let item = self.items.get(index).ok_or(INVALID)?;
            if item.id != *id || item.kind != "message" || item.done {
                return Err(INVALID);
            }
        } else if self.loose.as_ref().is_some_and(|loose| *loose != from) {
            return Err(INVALID);
        }
        if let Some(number) = event.get("sequence_number") {
            let number = number
                .as_f64()
                .filter(|number| (0.0..=LARGEST_WHOLE).contains(number) && number.fract() == 0.0);
            let piece = Piece {
                number: number.ok_or(INVALID)?,
                place: from.clone(),
                indexed,
                text: text.to_owned(),
            };
            match &self.last {
                Some(last) if *last == piece => return Ok(String::new()),
                Some(last) if piece.number <= last.number => return Err(INVALID),
                _ => self.last = Some(piece),
            }
        }
        let item = from
            .as_ref()
            .and_then(|(index, _)| self.items.get_mut(index));
        let Some(item) = item else {
            self.loose = Some(from);
            self.held.push_str(text);
            return Ok(String::new());
        };
        match item.phase {
            Some(Phase::Final) => return Ok(text.to_owned()),
            Some(Phase::Commentary) => {}
            None => item.held.push_str(text),
        }
        Ok(String::new())
    }

    pub(crate) fn finish(&mut self, response: &Fields) -> Result<String, Problem> {
        let output = match response.get("output") {
            None | Some(Value::Null) => &[],
            Some(Value::Array(output)) => output.as_slice(),
            Some(_) => return Err(INVALID),
        };
        let mut messages = Vec::new();
        for (index, item) in output.iter().enumerate() {
            let item = item.as_object().ok_or(INVALID)?;
            if item.get("type").is_some_and(|kind| kind == "message") {
                if item.get("role").is_none_or(|role| role != "assistant") {
                    return Err(INVALID);
                }
                messages.push((index as u64, item.get("id"), phase(item)?));
            }
        }
        if self.items.is_empty() {
            match messages.as_slice() {
                [] => {}
                [(index, id, phase)] if *phase != Some(Phase::Commentary) => {
                    if let Some(Some((known, name))) = &self.loose
                        && (known != index || id.is_none_or(|id| id != name))
                    {
                        return Err(INVALID);
                    }
                }
                _ => return Err(INVALID),
            }
            return Ok(std::mem::take(&mut self.held));
        }
        let is_message = |item: &&Item| item.kind == "message";
        let spoken = self.items.values().filter(is_message).count();
        if !output.is_empty() {
            if messages.len() != spoken {
                return Err(INVALID);
            }
            for (index, id, phase) in messages {
                let item = self.items.get_mut(&index).ok_or(INVALID)?;
                if item.kind != "message" || id.is_none_or(|id| *id != item.id) {
                    return Err(INVALID);
                }
                item.phase = agree(item.phase, phase)?;
            }
        }
        let having = |phase: Option<Phase>| {
            let spoken = self
                .items
                .iter()
                .filter(move |(_, item)| item.kind == "message" && item.phase == phase);
            spoken.map(|(index, _)| *index).collect::<Vec<_>>()
        };
        let mut chosen = having(Some(Phase::Final));
        if chosen.is_empty() && spoken == 1 {
            chosen = having(None);
        }
        match chosen.as_slice() {
            [index] if self.chosen.is_none_or(|chosen| chosen == *index) => {
                let index = *index;
                Ok(self.release(index))
            }
            _ => Err(INVALID),
        }
    }
}
