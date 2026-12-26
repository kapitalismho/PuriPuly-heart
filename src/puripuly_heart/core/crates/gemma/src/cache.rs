use std::fs;
use std::path::{Path, PathBuf};

use puripuly_models::{Catalog, Item, Package};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::choice::{Model, Prefix, Route};
use crate::command::Launch;

const INDEX: &str = "index.json";
const KEPT: usize = 4;
const BUILD: &str = "b12774";
const COMMIT: &str = "171527522610996f5f0acf12334e185156ca8f44";
const PROFILE: &str = "managed-gemma-v3";
const TEMPLATE: &str = "translation-prefix-v1";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Entry {
    backend: String,
    filename: String,
    identity: String,
}

#[derive(Default, Serialize, Deserialize)]
struct Index {
    entries: Vec<serde_json::Value>,
}

#[derive(Clone, Debug)]
pub struct PrefixCache {
    folder: PathBuf,
    entries: Vec<Entry>,
}

impl Entry {
    fn new(identity: &str, route: Route) -> Self {
        Self {
            backend: route.as_str().to_owned(),
            filename: file_name(identity, route),
            identity: identity.to_owned(),
        }
    }

    fn is_ours(&self) -> bool {
        let hex = |byte: u8| matches!(byte, b'0'..=b'9' | b'a'..=b'f');
        self.identity.len() == 64
            && self.identity.bytes().all(hex)
            && [Route::Cpu, Route::Vulkan, Route::Cuda]
                .iter()
                .any(|route| route.as_str() == self.backend)
            && self.filename == format!("{}.{}.bin", self.identity, self.backend)
    }
}

impl PrefixCache {
    pub fn open(folder: PathBuf) -> Self {
        let index: Index = fs::read(folder.join(INDEX))
            .ok()
            .and_then(|text| serde_json::from_slice(&text).ok())
            .unwrap_or_default();
        let entries = index
            .entries
            .into_iter()
            .filter_map(|entry| serde_json::from_value::<Entry>(entry).ok())
            .filter(|entry| entry.is_ours() && folder.join(&entry.filename).is_file())
            .take(KEPT)
            .collect();
        Self { folder, entries }
    }

    pub fn folder(&self) -> &Path {
        &self.folder
    }

    pub fn has(&self, identity: &str, route: Route) -> bool {
        self.folder.join(file_name(identity, route)).is_file()
    }

    pub fn remember(&mut self, identity: &str, route: Route) {
        let entry = Entry::new(identity, route);
        self.entries.retain(|known| *known != entry);
        self.entries.insert(0, entry);
        while self.entries.len() > KEPT {
            if let Some(old) = self.entries.pop() {
                let _ = fs::remove_file(self.folder.join(old.filename));
            }
        }
        let index = serde_json::json!({"entries": self.entries});
        if let Err(error) = fs::write(self.folder.join(INDEX), format!("{index:#}\n")) {
            log::warn!("[ManagedGemma] prefix_cache index is not saved: {error}");
        }
    }
}

pub fn file_name(identity: &str, route: Route) -> String {
    format!("{identity}.{}.bin", route.as_str())
}

pub fn profile(launch: &Launch, gpu: Option<&str>) -> String {
    let mut parts = launch.arguments(None);
    parts.push(launch.server.to_string_lossy().into_owned());
    if launch.route != Route::Cpu {
        parts.extend(gpu.map(str::to_owned));
    }
    if launch.route == Route::Cuda
        && let Item::Runtime(package) = Catalog::default().items[&Package::LlamaCuda]
    {
        parts.push(package.tree_sha256.to_owned());
    }
    parts.join("\0")
}

pub fn identity(model: Model, route: Route, profile: &str, prefix: &Prefix) -> String {
    let model = model.pinned();
    let files: Vec<String> = model
        .files
        .iter()
        .map(|file| format!("{}:{}", file.path, file.sha256))
        .collect();
    let parts = [
        model.id,
        model.revision,
        BUILD,
        COMMIT,
        route.as_str(),
        profile,
        PROFILE,
    ];
    let end = [TEMPLATE, &*prefix.source, &*prefix.target, &*prefix.system];
    let all: Vec<&str> = parts
        .into_iter()
        .chain(files.iter().map(String::as_str))
        .chain(end)
        .collect();
    Sha256::digest(all.join("\0"))
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub fn is_pinned_build(version: &str) -> bool {
    static LINE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?m)^version: \S+ \(build ([0-9]{1,9}), commit ([0-9a-f]{9,40})\)\r?$")
            .expect("a constant pattern")
    });
    LINE.captures(version).is_some_and(|found| {
        BUILD.strip_prefix('b') == Some(&found[1]) && COMMIT.starts_with(&found[2])
    })
}

#[cfg(test)]
mod tests {
    use super::{BUILD, COMMIT};

    #[test]
    fn prepared_prompts_belong_to_the_llama_that_is_shipped() {
        let inputs = include_str!("../../../../../../native/windows_host/upstream-inputs.json");
        let inputs: serde_json::Value = serde_json::from_str(inputs).unwrap();
        let versions = &inputs["versions"];
        assert_eq!(versions["llama_cpp"], BUILD);
        assert_eq!(versions["llama_cpp_commit"], COMMIT);
    }
}
