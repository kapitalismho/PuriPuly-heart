mod attempt;
mod binding;
mod broker;
mod hardware;
mod held;
mod installation;
#[cfg(test)]
mod limits;
mod machine;
mod owner;
mod refusal;
mod rejection;
#[cfg(test)]
mod replay;
mod saved;
#[cfg(test)]
mod stand_in;
mod ticket;
mod usage;
#[cfg(test)]
mod values;

pub use held::{HeldKey, held_key};
pub use installation::Installation;
pub use owner::{
    AccountsHandle, Configuration, Phase, Refusal, Refused, Report, Setup, SignIn, SigningIn,
    Status, Trial, start,
};

use puripuly_settings::ClaimSource;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Source {
    Discord,
    Qq,
}

impl Source {
    const ALL: [Self; 2] = [Self::Discord, Self::Qq];

    fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|source| source.as_str() == text)
    }

    pub fn other(self) -> Self {
        match self {
            Self::Discord => Self::Qq,
            Self::Qq => Self::Discord,
        }
    }

    pub fn claim(self) -> ClaimSource {
        match self {
            Self::Discord => ClaimSource::Discord,
            Self::Qq => ClaimSource::Qq,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Discord => "discord",
            Self::Qq => "qq",
        }
    }
}
