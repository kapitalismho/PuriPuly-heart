mod clipboard;
#[cfg(test)]
mod stand_in;
mod star;
mod telemetry;
mod update;

pub use clipboard::{ClipboardHandle, Report as ClipboardReport, line, start as start_clipboard};
pub use star::StarPrompt;
pub use telemetry::{SENDS_TELEMETRY, Telemetry};
pub use update::{Update, look_for_update};
