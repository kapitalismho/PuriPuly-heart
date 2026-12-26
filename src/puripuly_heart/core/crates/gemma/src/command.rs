use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::choice::{Model, Route};

const THREADS_FILE: &str = "llama_cpp_threads.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Threads {
    draft_threads: u32,
    pub threads: u32,
    pub threads_batch: u32,
}

impl Threads {
    pub fn for_cores(physical: usize, logical: usize) -> Self {
        Self {
            draft_threads: 1,
            threads: physical.div_ceil(2).clamp(1, 6) as u32,
            threads_batch: (logical * 3).div_ceil(4).clamp(1, 12) as u32,
        }
    }

    pub fn saved_or_detected(folder: &Path) -> Self {
        let path = folder.join(THREADS_FILE);
        let saved = fs::read(&path)
            .ok()
            .and_then(|text| serde_json::from_slice(&text).ok());
        saved.unwrap_or_else(|| {
            let detected = Self::for_cores(num_cpus::get_physical(), num_cpus::get());
            if let Ok(text) = serde_json::to_string_pretty(&detected)
                && let Err(error) = fs::write(&path, text + "\n")
            {
                log::warn!("[ManagedGemma] thread counts are not saved: {error}");
            }
            detected
        })
    }
}

#[derive(Clone, Debug)]
pub struct Launch<'a> {
    pub server: &'a Path,
    pub model: Model,
    pub folder: &'a Path,
    pub route: Route,
    pub device: &'a str,
    pub threads: Threads,
    pub cache: &'a Path,
}

impl Launch<'_> {
    pub fn arguments(&self, port: Option<u16>) -> Vec<String> {
        let file = |index: usize| {
            let path: PathBuf = self.folder.join(self.model.pinned().files[index].path);
            path.to_string_lossy().into_owned()
        };
        let big = self.model == Model::Moe26b;
        let cache_type = if big { "q8_0" } else { "f16" };
        let mut all: Vec<String> = Vec::with_capacity(96);
        let mut add = |arguments: &[&str]| all.extend(arguments.iter().map(ToString::to_string));
        add(&[
            "--offline",
            "--model",
            &file(0),
            "--alias",
            self.model.alias(),
        ]);
        add(&["--load-mode", if big { "none" } else { "mmap" }]);
        add(&["--ctx-size", "4608", "--parallel", "3"]);
        add(&["--batch-size", "512", "--ubatch-size", "512"]);
        add(&["--cache-type-k", cache_type, "--cache-type-v", cache_type]);
        add(&[
            "--cache-prompt",
            "--reasoning",
            "off",
            "--reasoning-budget",
            "0",
        ]);
        add(&["--warmup", "--perf", "--metrics", "--no-webui"]);
        add(&["--threads-http", "1", "--host", "127.0.0.1"]);
        if let Some(port) = port {
            add(&["--port", &port.to_string()]);
        }
        add(&["--prio", "-1"]);
        add(&["--slot-save-path", &self.cache.to_string_lossy()]);
        if self.route != Route::Cpu {
            add(&[
                "--threads",
                "4",
                "--threads-batch",
                "4",
                "--device",
                self.device,
            ]);
            add(&[
                "--n-gpu-layers",
                "99",
                "--flash-attn",
                "on",
                "--cache-ram",
                "0",
            ]);
            if big {
                add(&["--n-cpu-moe", "21", "--moe-cache-mib", "2135"]);
                add(&["--swa-full", "--fit", "off"]);
            }
            return all;
        }
        let draft = self.threads.draft_threads.to_string();
        add(&["--threads", &self.threads.threads.to_string()]);
        add(&["--threads-batch", &self.threads.threads_batch.to_string()]);
        add(&[
            "--device",
            "none",
            "--n-gpu-layers",
            "0",
            "--flash-attn",
            "off",
        ]);
        add(&["--spec-draft-model", &file(1), "--spec-type", "draft-mtp"]);
        add(&["--spec-draft-n-max", "3", "--spec-draft-n-min", "2"]);
        add(&["--spec-draft-p-min", "0.0", "--spec-draft-device", "none"]);
        add(&["--spec-draft-ngl", "0", "--spec-draft-threads", &draft]);
        add(&["--spec-draft-threads-batch", &draft]);
        add(&["--spec-draft-type-k", "f16", "--spec-draft-type-v", "f16"]);
        all
    }
}
