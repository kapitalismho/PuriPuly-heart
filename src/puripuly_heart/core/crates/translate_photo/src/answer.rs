use std::path::PathBuf;
use std::sync::Arc;

use jiff::civil::date;
use puripuly_base::Time;
use puripuly_photo::machine::{Capture, Event, Machine, Plan, Route};
use puripuly_photo::{Answer, Coordinates, FileId, Found, Naming, News, Picture};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

#[derive(Deserialize)]
pub struct Recorded {
    google: bool,
    #[serde(deserialize_with = "crate::ask::coordinates")]
    coordinates: Option<Coordinates>,
    size: [u32; 2],
    scale: f64,
    offset: [u32; 2],
    texts: Vec<String>,
}

pub fn read(recorded: &Recorded) -> Value {
    let (plan, naming) = match (recorded.coordinates, recorded.google) {
        (Some(_), _) => (Plan::Custom, Naming::Any),
        (None, true) => {
            let managed_fallback = false;
            (Plan::Gemini { managed_fallback }, Naming::Google)
        }
        (None, false) => (Plan::OpenAi, Naming::Pixels),
    };
    let photo = Uuid::nil();
    let path = PathBuf::from("photo.png");
    let picture = Arc::new(Picture {
        path: path.clone(),
        jpeg_base64: "".into(),
        size: recorded.size,
        scale: recorded.scale,
        offset: recorded.offset,
        preparation_ms: 0.0,
    });
    let capture = Capture {
        photo,
        path: path.into(),
        id: FileId { volume: 0, file: 0 },
        length: 0,
        shutter_unix_ms: 0,
        offered_until: Time(1),
    };
    let mut machine = Machine::new(date(2026, 1, 1), None, "en".into());
    for event in [
        Event::Route(Some(Route { number: 1, plan })),
        Event::Captured(capture),
        Event::Service(News::Opened { took_ms: 0.0 }),
        Event::Pulled(photo),
        Event::Prepared {
            photo,
            attempt: 1,
            picture: Ok(picture),
        },
        Event::Service(News::Sent(recorded.coordinates)),
    ] {
        machine.on_event(Time::ZERO, event);
    }
    let mut answer = Answer::new(naming);
    let mut events = Vec::new();
    let mut usable_from = None;
    for (delta, text) in recorded.texts.iter().enumerate() {
        let found = answer.read(text);
        let is_whole = found
            .iter()
            .any(|found| matches!(found, Found::Block { .. }));
        events.extend(found.into_iter().map(|found| told(delta, found)));
        machine.on_event(Time::ZERO, Event::Service(News::Text(text.clone())));
        if is_whole && usable_from.is_none() {
            let blocks = machine.shown().map_or(0, |photo| photo.blocks.len());
            usable_from = (blocks > 0).then_some(delta);
        }
    }
    let excluded = machine.excluded();
    let excluded = excluded.map(|(index, reason)| json!({ "index": index, "reason": reason }));
    json!({
        "event": "read",
        "valid": answer.finish().is_ok(),
        "events": events,
        "usable_from": usable_from,
        "excluded": excluded.collect::<Vec<_>>(),
        "blocks": machine.shown().map_or_else(Vec::new, |photo| photo.blocks),
    })
}

fn told(delta: usize, found: Found) -> Value {
    match found {
        Found::Box { index, bbox } => {
            json!({ "delta": delta, "kind": "bbox_ready", "index": index, "bbox": bbox })
        }
        Found::Source { index, source } => json!({
            "delta": delta,
            "kind": "source_ready",
            "index": index,
            "source": source,
        }),
        Found::Block { index, block } => json!({
            "delta": delta,
            "kind": "block_complete",
            "index": index,
            "bbox": block.bbox,
            "layout": block.layout,
            "font": block.font,
        }),
    }
}
