use std::sync::Arc;

pub const WASAPI: &str = "Windows WASAPI";
pub const WASAPI_COMPATIBILITY: &str = "Windows WASAPI (Compatibility Mode)";
pub const DIRECTSOUND: &str = "Windows DirectSound";
pub const MME: &str = "MME";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Way {
    Wasapi,
    Converted,
    Mme,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Choice {
    pub host_api: Arc<str>,
    pub device: Arc<str>,
    pub ways: Arc<[Way]>,
    pub fallback: bool,
}

impl Way {
    pub const ALL: [Self; 3] = [Self::Wasapi, Self::Converted, Self::Mme];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Wasapi => "wasapi",
            Self::Converted => "converted",
            Self::Mme => "mme",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|way| way.as_str() == name)
    }

    pub fn host_api(self) -> &'static str {
        match self {
            Self::Wasapi => WASAPI,
            Self::Converted => WASAPI_COMPATIBILITY,
            Self::Mme => MME,
        }
    }
}

impl Choice {
    pub fn saved(host_api: &str, device: &str) -> Self {
        let host_api = host_api.trim();
        let ways = match host_api {
            WASAPI | WASAPI_COMPATIBILITY => Way::ALL,
            DIRECTSOUND => [Way::Converted, Way::Wasapi, Way::Mme],
            _ => [Way::Mme, Way::Wasapi, Way::Converted],
        };
        Self {
            host_api: host_api.into(),
            device: device.trim().into(),
            ways: ways.into(),
            fallback: true,
        }
    }

    pub fn only(self, way: Way) -> Self {
        Self {
            ways: [way].into(),
            ..self
        }
    }

    pub fn without_fallback(self) -> Self {
        Self {
            fallback: false,
            ..self
        }
    }
}
