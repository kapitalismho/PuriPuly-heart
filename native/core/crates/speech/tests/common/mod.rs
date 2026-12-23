#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use puripuly_base::Channel;
use puripuly_speech::{Runtime, Silero, SmartTurnModel};
use serde::de::DeserializeOwned;

pub fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..")
}

pub fn library() -> PathBuf {
    std::env::var_os("PURIPULY_ONNXRUNTIME").map_or_else(
        || repository().join(".venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"),
        PathBuf::from,
    )
}

pub fn runtime() -> &'static Runtime {
    static RUNTIME: OnceLock<Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| Runtime::load(&library()).unwrap())
}

pub fn silero(channel: Channel) -> Silero {
    let model = repository().join("src/puripuly_heart/data/vad/silero_vad.onnx");
    Silero::load(runtime(), &model, channel).unwrap()
}

pub fn smart_turn_path() -> PathBuf {
    repository().join("src/puripuly_heart/data/models/smart-turn-v3.2-cpu.onnx")
}

pub fn smart_turn() -> SmartTurnModel {
    SmartTurnModel::load(runtime(), &smart_turn_path()).unwrap()
}

pub fn values<T: DeserializeOwned>(name: &str) -> T {
    let path = repository().join("protocol/values/speech").join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

pub fn sound(name: &str) -> Vec<f32> {
    let path = repository()
        .join("protocol/values/speech")
        .join(format!("{name}.wav"));
    hound::WavReader::open(path)
        .unwrap()
        .samples::<i16>()
        .map(|sample| f32::from(sample.unwrap()) / 32768.0)
        .collect()
}
