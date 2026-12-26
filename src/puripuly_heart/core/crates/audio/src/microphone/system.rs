use std::path::PathBuf;
use std::sync::Arc;

use super::choice::Way;
use super::listing::{Found, Listing};
use super::opener::Ending;
use super::stand_in::StandIn;
use super::windows_devices::Windows;
use crate::{Format, Loss};

pub const STAND_IN: &str = "PURIPULY_STAND_IN_MICROPHONE";
pub const STAND_IN_SCRIPT: &str = "PURIPULY_STAND_IN_MICROPHONE_SCRIPT";

pub trait Microphones: Send + Sync + 'static {
    fn list(&self) -> Result<Listing, u32>;

    fn open(&self, device: &Found, way: Way) -> Result<Box<dyn Stream>, Ending>;

    fn watch(&self, changed: Box<dyn Fn() + Send + Sync>) -> Result<Box<dyn Send>, u32>;
}

pub trait Stream {
    fn format(&self) -> Format;

    fn start(&mut self) -> Result<(), Ending>;

    fn read(&mut self, take: &mut dyn FnMut(Option<Loss>, &[f32])) -> Result<(), Ending>;
}

pub fn from_environment() -> Arc<dyn Microphones> {
    match std::env::var_os(STAND_IN) {
        Some(recording) => {
            let script = std::env::var(STAND_IN_SCRIPT).unwrap_or_default();
            Arc::new(StandIn::new(
                (!recording.is_empty()).then(|| PathBuf::from(recording)),
                &script,
            ))
        }
        None => Arc::new(Windows),
    }
}
