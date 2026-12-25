use std::path::{Path, PathBuf};

const APP_DIRECTORY: &str = "puripuly-heart";

pub fn user_data() -> PathBuf {
    ["LOCALAPPDATA", "APPDATA"]
        .iter()
        .filter_map(std::env::var_os)
        .find(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|home| home.join("AppData").join("Local")))
        .unwrap_or_default()
        .join(APP_DIRECTORY)
}

pub fn default_settings() -> PathBuf {
    user_data().join("settings.json")
}

pub fn executable_directory() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf))
        .unwrap_or_default()
}

fn checkout() -> Option<PathBuf> {
    executable_directory()
        .ancestors()
        .find(|path| {
            path.join("src")
                .join("puripuly_heart")
                .join("data")
                .is_dir()
        })
        .map(Path::to_path_buf)
}

pub fn shared_data() -> PathBuf {
    let installed = executable_directory()
        .join("app")
        .join("puripuly_heart")
        .join("data");
    if installed.is_dir() {
        return installed;
    }
    checkout()
        .map(|root| root.join("src").join("puripuly_heart").join("data"))
        .unwrap_or(installed)
}

pub fn onnx_runtime() -> PathBuf {
    const FILE: &str = "onnxruntime.dll";
    let installed = executable_directory().join(FILE);
    if installed.is_file() {
        return installed;
    }
    checkout()
        .map(|root| root.join("build").join("onnxruntime").join(FILE))
        .unwrap_or(installed)
}
