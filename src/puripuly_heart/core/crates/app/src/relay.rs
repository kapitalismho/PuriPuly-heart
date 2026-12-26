use puripuly_network::first_party::first_party_origin;
use puripuly_photo::Line;
use puripuly_relay::{Access, Relay};
use puripuly_settings::Settings;

const RESPOND: &str = "https://puripuly-relay.salee.sarl/v1/respond";
const PHOTO: &str = "/v1/photo";
pub const LOOPBACK: bool = cfg!(debug_assertions);

fn given(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

pub fn broker(settings: &Settings) -> String {
    given("PURIPULY_AGENT_BROKER_URL").unwrap_or_else(|| {
        let translation = &settings.intent.translation;
        translation.openrouter_broker_base_url.clone()
    })
}

fn address() -> String {
    std::env::var("PURIPULY_AGENT_RELAY_URL").unwrap_or_else(|_| RESPOND.to_owned())
}

pub fn relay(access: &Access) -> Option<Relay> {
    Relay::new(access.clone(), &address(), LOOPBACK)
}

pub fn photo_line(access: &Access) -> Option<Line> {
    let address = address();
    let origin = address.trim().strip_suffix("/v1/respond")?;
    Some(Line {
        access: access.clone(),
        address: first_party_origin(origin, LOOPBACK)?.join(PHOTO).ok()?,
    })
}
