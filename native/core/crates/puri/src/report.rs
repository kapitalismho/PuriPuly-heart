use std::io::{self, Write};

use bytes::Bytes;
use flate2::{Compression, GzBuilder};
use serde_json::{Value, json};

use crate::context::COVERAGE;
use crate::machine::Bundle;
use crate::project::{at, pick};

const MOST_RECORDS: usize = 10;

pub(crate) fn diagnostics(history: Option<&Value>) -> Value {
    let Some(history) = history else {
        return json!({ "availability": "query_failed", "records": [] });
    };
    let records = at(history, "records").as_array().into_iter().flatten();
    let records = records.rev().filter(|record| record.is_object());
    json!({
        "availability": at(history, "availability").as_str().unwrap_or("unknown"),
        "coverage": pick(history, &COVERAGE),
        "records": records.take(MOST_RECORDS).collect::<Vec<_>>(),
    })
}

pub(crate) fn codes(diagnostics: &Value) -> Vec<String> {
    let mut codes = Vec::new();
    for record in at(diagnostics, "records").as_array().into_iter().flatten() {
        if let Some(code) = at(record, "code").as_str()
            && !codes.iter().any(|known| known == code)
        {
            codes.push(code.to_owned());
        }
    }
    codes
}

pub(crate) fn make(bundle: &Bundle, diagnostics: &Value, log: Option<&[u8]>) -> io::Result<Bytes> {
    let mut missing = serde_json::Map::new();
    if log.is_none() {
        missing.insert("runtime.log".into(), "collection_failed".into());
    }
    let availability = at(diagnostics, "availability");
    if *availability != "retained_current_run" {
        missing.insert("diagnostics".into(), availability.clone());
    }
    let about = json!({
        "ticket": bundle.ticket,
        "app_version": env!("CARGO_PKG_VERSION"),
        "os": "Windows",
        "agent_protocol": 3,
        "summary": bundle.summary,
        "diagnostic_codes": codes(diagnostics),
        "diagnostics": diagnostics,
        "missing_material": missing,
    });
    let packed = GzBuilder::new()
        .mtime(0)
        .write(Vec::new(), Compression::best());
    let mut files = tar::Builder::new(packed);
    let mut add = |name: &str, content: &[u8]| {
        let mut header = tar::Header::new_ustar();
        header.set_size(content.len() as u64);
        header.set_mode(0o600);
        files.append_data(&mut header, name, content)
    };
    add("meta.json", &serde_json::to_vec(&about)?)?;
    add("puri_chat.json", &serde_json::to_vec(&*bundle.archive)?)?;
    if let Some(log) = log {
        add("runtime.log", log)?;
    }
    let mut packed = files.into_inner()?;
    packed.flush()?;
    Ok(packed.finish()?.into())
}
