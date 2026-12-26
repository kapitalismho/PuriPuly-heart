use std::io::Write;
use std::path::Path;
use std::sync::OnceLock;

use log::{LevelFilter, Log, Metadata, Record};
use puripuly_base::{Clock, Failure, Time};
use serde_json::{Value, json};

static CLOCK: OnceLock<Clock> = OnceLock::new();

struct Told;

impl Log for Told {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.target().starts_with("puripuly")
    }

    fn log(&self, record: &Record<'_>) {
        if self.enabled(record.metadata()) {
            say(json!({
                "event": "log",
                "level": record.level().as_str().to_lowercase(),
                "text": record.args().to_string(),
            }));
        }
    }

    fn flush(&self) {}
}

pub fn start(clock: Clock, with_log: bool) {
    CLOCK.get_or_init(|| clock);
    if with_log && log::set_logger(&Told).is_ok() {
        log::set_max_level(LevelFilter::Info);
    }
}

pub fn say(line: Value) {
    let now = CLOCK.get().map_or(Time::ZERO, Clock::now);
    say_at(now, line);
}

pub fn say_at(at: Time, mut line: Value) {
    line["at"] = json!(at.0 as f64 / 1_000.0);
    let _ = writeln!(std::io::stdout().lock(), "{line}");
}

pub fn failed(file: Option<&Path>, failure: &Failure) {
    say(json!({"event": "failed", "file": file, "failure": told(failure)}));
}

pub fn told(failure: &Failure) -> Value {
    json!({
        "code": failure.code,
        "category": failure.category,
        "fields": failure.fields,
        "causes": failure.causes.iter().map(told).collect::<Vec<_>>(),
    })
}
