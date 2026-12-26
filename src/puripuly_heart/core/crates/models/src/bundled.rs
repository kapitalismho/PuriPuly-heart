use std::path::{Path, PathBuf};

use puripuly_base::paths;

const SMART_TURN: &str = "smart-turn-v3.2-cpu.onnx";
const LLAMA: &str = "llama.cpp-b12774";
const LLAMA_ROOT: &str = "PURIPULY_HEART_LLAMA_CPP_ROOT";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LlamaBackend {
    Cpu,
    Vulkan,
}

pub fn smart_turn() -> PathBuf {
    paths::shared_data().join("models").join(SMART_TURN)
}

pub fn llama_server(backend: LlamaBackend) -> PathBuf {
    let folder = match backend {
        LlamaBackend::Cpu => "cpu",
        LlamaBackend::Vulkan => "vulkan",
    };
    llama_root().join(folder).join("llama-server.exe")
}

fn llama_root() -> PathBuf {
    if let Some(configured) = std::env::var_os(LLAMA_ROOT).filter(|value| !value.is_empty()) {
        return PathBuf::from(configured);
    }
    let executables = paths::executable_directory();
    let installed = executables.join("_runtime").join(LLAMA);
    if installed.is_dir() {
        return installed;
    }
    executables
        .ancestors()
        .map(|folder: &Path| folder.join("build").join("llama.cpp").join(LLAMA))
        .find(|built| built.is_dir())
        .unwrap_or(installed)
}

#[cfg(test)]
mod tests {
    use super::LLAMA;

    #[test]
    fn llama_is_looked_for_where_the_release_puts_it() {
        let layout = include_str!("../../../../../../native/windows_host/artifact-layout.json");
        let layout: serde_json::Value = serde_json::from_str(layout).unwrap();
        assert_eq!(layout["llama_runtime_root"], format!("_runtime/{LLAMA}"));
    }
}
