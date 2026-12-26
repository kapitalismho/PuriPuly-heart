use std::sync::Arc;

use super::choice::{DIRECTSOUND, MME, WASAPI};
use crate::{DeviceId, Format};

const MME_NAME: usize = 31;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Found {
    pub id: DeviceId,
    pub name: Arc<str>,
    pub own: Option<Format>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Endpoint {
    pub id: DeviceId,
    pub name: Arc<str>,
    pub label: Arc<str>,
    pub adapter: Arc<str>,
    pub own: Option<Format>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Legacy {
    pub name: Arc<str>,
    pub id: Option<DeviceId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Listing {
    pub endpoints: Vec<Endpoint>,
    pub default: Option<DeviceId>,
    pub mme: Vec<Legacy>,
    pub directsound: Vec<Legacy>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shown {
    pub host_api: &'static str,
    pub name: Arc<str>,
}

impl Listing {
    pub fn lists(&self, id: &DeviceId) -> bool {
        self.endpoints.iter().any(|endpoint| endpoint.id == *id)
    }

    pub fn default_device(&self) -> Option<Found> {
        self.default.as_ref().and_then(|id| self.found(id))
    }

    pub fn find(&self, saved: &str) -> Option<Found> {
        if saved.is_empty() {
            return self.default_device();
        }
        let saved = saved.to_lowercase();
        let is_saved = |name: &str| name.to_lowercase() == saved;
        if let Some(endpoint) = self
            .endpoints
            .iter()
            .find(|endpoint| is_saved(&endpoint.name))
        {
            return Some(endpoint.found());
        }
        if let Some(legacy) = self
            .mme
            .iter()
            .chain(&self.directsound)
            .find(|legacy| is_saved(&legacy.name))
        {
            return match &legacy.id {
                Some(id) => self.found(id),
                None => self.default_device(),
            };
        }
        self.endpoints
            .iter()
            .find(|endpoint| {
                is_saved(&cut(&endpoint.name))
                    || is_saved(&format!("{} ({})", endpoint.label, endpoint.adapter))
                    || is_saved(&format!(
                        "{} ({})",
                        endpoint.label,
                        without_number(&endpoint.adapter)
                    ))
            })
            .map(Endpoint::found)
    }

    pub fn host_apis(&self) -> [&'static str; 3] {
        [MME, DIRECTSOUND, WASAPI]
    }

    pub fn shown(&self) -> Vec<Shown> {
        let named = |host_api| {
            move |name: &Arc<str>| Shown {
                host_api,
                name: name.clone(),
            }
        };
        let mme = self.mme.iter().map(|legacy| &legacy.name).map(named(MME));
        let directsound = self
            .directsound
            .iter()
            .map(|legacy| &legacy.name)
            .map(named(DIRECTSOUND));
        let wasapi = self
            .endpoints
            .iter()
            .map(|endpoint| &endpoint.name)
            .map(named(WASAPI));
        mme.chain(directsound).chain(wasapi).collect()
    }

    fn found(&self, id: &DeviceId) -> Option<Found> {
        self.endpoints
            .iter()
            .find(|endpoint| endpoint.id == *id)
            .map(Endpoint::found)
    }
}

impl Endpoint {
    fn found(&self) -> Found {
        Found {
            id: self.id.clone(),
            name: self.name.clone(),
            own: self.own,
        }
    }
}

pub fn cut(name: &str) -> String {
    let units: Vec<u16> = name.encode_utf16().take(MME_NAME).collect();
    String::from_utf16_lossy(&units)
}

fn without_number(adapter: &str) -> &str {
    adapter
        .split_once("- ")
        .filter(|(number, _)| {
            !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit())
        })
        .map_or(adapter, |(_, name)| name)
}
