#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

fn main() {
    let args: Vec<String> = std::env::args().collect();
    std::process::exit(puripuly_heart_asr_worker::run_cli(&args));
}
