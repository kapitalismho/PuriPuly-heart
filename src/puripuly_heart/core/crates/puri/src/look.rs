use std::sync::Arc;

use puripuly_base::Clock;
use puripuly_messages::Map;
use puripuly_messages::request::Method;
use serde_json::{Value, json};
use tokio::task::JoinSet;

use crate::app::App;
use crate::context::{Look, QUERIES, Seen};

const RECORDS: u64 = 10;
fn values(given: Value) -> Map {
    match given {
        Value::Object(given) => given,
        _ => Map::new(),
    }
}

pub(crate) async fn ask(app: &impl App, name: &str, values: Map) -> Option<Map> {
    let name = name.to_owned();
    let answer = app.request(Method::Query { name, values }).await.ok()?;
    let failed = answer.get("status").and_then(Value::as_str) == Some("failed");
    (!failed).then_some(answer)
}

pub(crate) async fn recent(app: &impl App) -> Option<Map> {
    let history = |given| ask(app, "diagnostics.history", values(given));
    let first = history(json!({ "limit": RECORDS })).await?;
    let latest = first.get("latest_sequence").and_then(Value::as_u64);
    match latest.filter(|_| first.get("truncated") == Some(&true.into())) {
        Some(latest) => {
            let after = latest.saturating_sub(RECORDS);
            history(json!({ "limit": RECORDS, "after": after })).await
        }
        None => Some(first),
    }
}

fn seen_now(clock: &Clock) -> Seen {
    Seen {
        at: jiff::Timestamp::now().to_string(),
        monotonic: clock.now().0 as f64 / 1000.0,
        ..Seen::default()
    }
}

pub(crate) async fn look<A: App>(app: Arc<A>, clock: Clock, look: Look) -> Seen {
    let mut seen = seen_now(&clock);
    let mut asking = JoinSet::new();
    for name in QUERIES {
        if !look.wants(name) {
            continue;
        }
        let refresh = name == "photo.status" && look.topic == "general";
        let given = match refresh {
            true => json!({ "refresh": true }),
            false => json!({}),
        };
        let app = app.clone();
        asking.spawn(async move { (name, ask(&*app, name, values(given)).await) });
    }
    let health = app.clone();
    asking.spawn(async move {
        let name = "diagnostics.health";
        (name, ask(&*health, name, Map::new()).await)
    });
    let filters = look.filters();
    if let Some(id) = look.diagnostic_id.as_ref().filter(|_| filters.is_empty()) {
        let given = values(json!({ "limit": 1, "diagnostic_id": id }));
        let app = app.clone();
        asking.spawn(async move {
            let found = ask(&*app, "diagnostics.history", given).await;
            ("diagnostics.requested", found)
        });
    }
    let history = app.clone();
    asking.spawn(async move {
        let name = "diagnostics.history";
        if filters.is_empty() {
            return (name, recent(&*history).await);
        }
        let mut given = values(json!({ "limit": RECORDS }));
        given.extend(filters);
        (name, ask(&*history, name, given).await)
    });
    while let Some(answered) = asking.join_next().await {
        if let Ok((name, Some(answer))) = answered {
            seen.answers.insert(name, answer);
        }
    }
    seen
}

pub(crate) async fn survey<A: App>(app: Arc<A>, clock: Clock, names: Vec<&'static str>) -> Seen {
    let mut seen = seen_now(&clock);
    for name in names {
        if let Some(answer) = ask(&*app, name, Map::new()).await {
            seen.answers.insert(name, answer);
        }
    }
    seen
}
