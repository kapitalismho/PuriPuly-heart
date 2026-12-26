pub mod chatgpt;
#[cfg(test)]
mod exported;
pub mod loopback;
pub mod openrouter;
mod pkce;
mod web;

use puripuly_base::Failure;
pub use puripuly_translation::Disposition;

pub struct Report {
    pub failure: Failure,
    pub disposition: Disposition,
}
