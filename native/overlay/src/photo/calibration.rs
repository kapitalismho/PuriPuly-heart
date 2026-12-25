use serde::{Deserialize, Serialize};

use super::interaction::{valid_transform, Transform};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WristReference {
    pub model: String,
    pub serial: String,
    pub handgrip_transform: Transform,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WristCalibration {
    pub transform: Transform,
    pub reference: WristReference,
}

impl WristCalibration {
    pub fn valid(&self) -> bool {
        valid_transform(self.transform)
            && valid_transform(self.reference.handgrip_transform)
            && [&self.reference.model, &self.reference.serial].into_iter().all(|value| {
                !value.is_empty() && value.len() <= 4096 && !value.chars().any(char::is_control)
            })
    }
}
