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

#[cfg(test)]
mod tests {
    use std::io::Read;
    use std::sync::Arc;

    use super::*;

    fn files(packed: &[u8]) -> Vec<(String, Vec<u8>)> {
        let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(packed));
        let files = archive.entries().unwrap().map(|file| {
            let mut file = file.unwrap();
            let name = file.path().unwrap().to_str().unwrap().to_owned();
            let mut content = Vec::new();
            file.read_to_end(&mut content).unwrap();
            (name, content)
        });
        files.collect()
    }

    #[test]
    fn a_report_holds_what_support_reads() {
        let bundle = Bundle {
            ticket: "PP-0123456789ABCDEF".into(),
            summary: "It does not hear me.".into(),
            archive: Arc::new(vec![json!({ "role": "user", "content": "안녕" })]),
            made: None,
        };
        let records: Vec<_> = (0..12)
            .map(|which| json!({ "code": format!("code_{}", which.min(10)) }))
            .collect();
        let history = json!({ "availability": "retained_current_run", "records": records });
        let known = diagnostics(Some(&history));
        let latest: Vec<_> = (2..=10)
            .rev()
            .map(|which| format!("code_{which}"))
            .collect();
        assert_eq!(codes(&known), latest);

        let names = |files: &[(String, Vec<u8>)]| -> Vec<String> {
            files.iter().map(|(name, _)| name.clone()).collect()
        };
        let whole = files(&make(&bundle, &known, Some(b"a line")).unwrap());
        assert_eq!(
            names(&whole),
            ["meta.json", "puri_chat.json", "runtime.log"]
        );
        let about: Value = serde_json::from_slice(&whole[0].1).unwrap();
        assert_eq!(
            about,
            json!({
                "ticket": "PP-0123456789ABCDEF",
                "app_version": env!("CARGO_PKG_VERSION"),
                "os": "Windows",
                "agent_protocol": 3,
                "summary": "It does not hear me.",
                "diagnostic_codes": latest,
                "diagnostics": known,
                "missing_material": {},
            })
        );
        let said: Vec<Value> = serde_json::from_slice(&whole[1].1).unwrap();
        assert_eq!(said, *bundle.archive);
        assert_eq!(whole[2].1, b"a line");

        let poor = files(&make(&bundle, &diagnostics(None), None).unwrap());
        assert_eq!(names(&poor), ["meta.json", "puri_chat.json"]);
        let about: Value = serde_json::from_slice(&poor[0].1).unwrap();
        assert_eq!(
            about["missing_material"],
            json!({ "runtime.log": "collection_failed", "diagnostics": "query_failed" })
        );
        assert_eq!(about["diagnostic_codes"], json!([]));
    }
}
