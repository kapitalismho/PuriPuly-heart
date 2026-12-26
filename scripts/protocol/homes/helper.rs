#![allow(dead_code)]

extern crate self as puripuly_base;

#[path = "../../../src/puripuly_heart/core/crates/link/src/helper.rs"]
mod helper;
#[path = "../../../src/puripuly_heart/core/crates/link/src/reach.rs"]
mod reach;
#[path = "../../../src/puripuly_heart/core/crates/link/src/silence.rs"]
mod silence;
#[path = "../../../src/puripuly_heart/core/crates/link/src/swarm.rs"]
mod swarm;
#[path = "../../../src/puripuly_heart/core/crates/base/src/time.rs"]
mod time;
#[path = "../../../src/puripuly_heart/core/crates/link/src/wire.rs"]
mod wire;

pub use time::{Clock, Time};

mod grants {
    use std::path::{Path, PathBuf};

    pub fn file(directory: &Path, grant: u64) -> PathBuf {
        directory.join(grant.to_string())
    }
}

fn main() {
    let words: Vec<String> = std::env::args().collect();
    let bootstrap = words
        .windows(2)
        .filter(|pair| pair[0] == "--bootstrap")
        .map(|pair| pair[1].clone())
        .collect();
    std::process::exit(swarm::run(bootstrap));
}
