pub mod alibaba;
mod answer;
mod body;
mod context;
pub mod extension;
mod failure;
mod http;
mod language;
mod network;
mod prompt;
pub mod race;
mod service;
#[cfg(test)]
mod tests;
mod text;
mod translator;
mod verify;

pub use failure::message;
pub use http::HttpClients;
pub use service::{
    CompatibleServer, InvalidServer, OpenRouterKey, OpenRouterModel, Secret, ServiceConfig,
};
pub use translator::{Answer, Disposition, Reporter, Request, Translator};
pub use verify::{KeyCheck, verification_message};
