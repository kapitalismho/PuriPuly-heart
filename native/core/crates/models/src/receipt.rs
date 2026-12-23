use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

use serde_json::{Value, json};

use crate::catalog::{Kind, Model, Source};

pub(crate) const FILE: &str = "installed-manifest.json";
const VERSION: u32 = 1;
const LICENSE: &str = "Apache-2.0";
const LICENSE_URL: &str = "https://www.apache.org/licenses/LICENSE-2.0";

pub(crate) fn text(model: &Model, source: Source) -> String {
    let receipt = match model.kind {
        Kind::Speech { engine } => json!({
            "manifest_version": VERSION,
            "model_id": model.id,
            "engine": engine,
            "install_dirname": model.id,
            "selected_source": source.as_str(),
            "selected_revision": model.revision,
        }),
        Kind::Translation { upstream } => json!({
            "manifest_version": VERSION,
            "model_id": model.id,
            "repo_id": model.repo,
            "revision": model.revision,
            "upstream_repo_id": upstream,
            "license": LICENSE,
            "license_url": LICENSE_URL,
            "files": paths(model),
        }),
    };
    format!("{receipt:#}")
}

pub(crate) fn write(folder: &Path, model: &Model, source: Source) -> io::Result<()> {
    let mut file = File::create(folder.join(FILE))?;
    file.write_all(text(model, source).as_bytes())?;
    file.sync_all()
}

pub(crate) fn read(folder: &Path) -> io::Result<Option<Value>> {
    let bytes = fs::read(folder.join(FILE))?;
    let text = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes);
    Ok(serde_json::from_slice(text).ok())
}

pub(crate) fn names(receipt: &Value, model: &Model) -> bool {
    receipt["manifest_version"] == VERSION
        && match model.kind {
            Kind::Speech { .. } => {
                let source = receipt["selected_source"]
                    .as_str()
                    .and_then(Source::from_id);
                identifies(receipt, model)
                    && source.is_some_and(|source| model.offers(source))
                    && receipt["selected_revision"] == model.revision
            }
            Kind::Translation { .. } => {
                receipt["model_id"] == model.id
                    && receipt["repo_id"] == model.repo
                    && receipt["revision"] == model.revision
                    && receipt["files"] == paths(model)
            }
        }
}

pub(crate) fn identifies(receipt: &Value, model: &Model) -> bool {
    identity(model).all(|(name, value)| receipt[name] == value)
}

pub(crate) fn names_another(receipt: &Value, model: &Model) -> bool {
    identity(model).any(|(name, value)| {
        receipt[name]
            .as_str()
            .is_some_and(|found| !found.is_empty() && found != value)
    })
}

fn identity(model: &Model) -> impl Iterator<Item = (&'static str, &'static str)> {
    let engine = match model.kind {
        Kind::Speech { engine } => Some(("engine", engine)),
        Kind::Translation { .. } => None,
    };
    [("model_id", model.id), ("install_dirname", model.id)]
        .into_iter()
        .chain(engine)
}

fn paths(model: &Model) -> Value {
    model.files.iter().map(|file| file.path).collect()
}
