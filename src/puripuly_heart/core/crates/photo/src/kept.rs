use std::path::Path;

use jiff::civil::Date;
use puripuly_settings::{Keeper, PhotoState};
use serde_json::Value;
use tokio::sync::mpsc::{self, UnboundedSender};
use tokio::task::JoinHandle;

use crate::coordinates::Coordinates;
use crate::machine::Quota;

pub(crate) enum Keep {
    Quota(Quota),
    Coordinates {
        identity: String,
        coordinates: Coordinates,
    },
    Earlier(PhotoState),
}

pub(crate) fn keeping(keeper: Keeper) -> (UnboundedSender<Keep>, JoinHandle<()>) {
    let (keeps, mut inbox) = mpsc::unbounded_channel::<Keep>();
    let task = tokio::spawn(async move {
        while let Some(keep) = inbox.recv().await {
            let kept = keeper.keep(move |state| keep.into_state(&mut state.photo));
            if let Err(failure) = kept.await {
                log::warn!("photo_state_save_failed {failure}");
            }
        }
    });
    (keeps, task)
}

impl Keep {
    pub(crate) fn into_state(self, state: &mut PhotoState) {
        match self {
            Self::Quota(quota) => {
                state.helium_day = Some(quota.day.to_string());
                state.helium_used = quota.used.into();
            }
            Self::Coordinates {
                identity,
                coordinates,
            } => {
                state.coordinates = Some(coordinates.as_str().to_owned());
                state.coordinates_identity = Some(identity);
            }
            Self::Earlier(earlier) => *state = earlier,
        }
    }
}

pub(crate) fn quota(state: &PhotoState) -> Option<Quota> {
    Some(Quota {
        day: state.helium_day.as_ref()?.parse::<Date>().ok()?,
        used: state.helium_used.try_into().ok()?,
    })
}

pub(crate) fn coordinates(state: &PhotoState, identity: &str) -> Option<Coordinates> {
    let known = state.coordinates_identity.as_deref() == Some(identity);
    Coordinates::parse(state.coordinates.as_deref().filter(|_| known)?)
}

pub(crate) fn earlier(settings: &Path) -> Option<PhotoState> {
    let read = |suffix: &str| -> Option<Value> {
        let content = std::fs::read(settings.with_extension(suffix)).ok()?;
        serde_json::from_slice(&content).ok()
    };
    let text = |value: &Value| value.as_str().map(str::to_owned);
    let quota = read("photo-helium.json");
    let server = read("photo-coordinates.json");
    let mut state = PhotoState::default();
    if let Some(quota) = quota
        && let (Some(day), Some(used)) = (text(&quota["day"]), quota["used"].as_i64())
    {
        state.helium_day = Some(day);
        state.helium_used = used;
    }
    if let Some(server) = server
        && let (Some(identity), Some(coordinates)) =
            (text(&server["identity"]), text(&server["coordinates"]))
    {
        state.coordinates = Some(coordinates);
        state.coordinates_identity = Some(identity);
    }
    (state != PhotoState::default()).then_some(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_the_released_version_counted_is_taken_over() {
        let folder = tempfile::tempdir().unwrap();
        let settings = folder.path().join("settings.json");
        assert_eq!(earlier(&settings), None);
        let write = |name: &str, content: &str| {
            std::fs::write(folder.path().join(name), content).unwrap();
        };
        write("settings.photo-helium.json", "not JSON");
        assert_eq!(earlier(&settings), None);
        write(
            "settings.photo-helium.json",
            r#"{"day": "2026-11-05", "used": 19}"#,
        );
        write(
            "settings.photo-coordinates.json",
            r#"{"identity": "custom-ab", "coordinates": "normalized_xyxy"}"#,
        );
        let state = earlier(&settings).unwrap();
        let used = quota(&state).unwrap();
        assert_eq!(
            (used.day.to_string().as_str(), used.used),
            ("2026-11-05", 19)
        );
        assert!(coordinates(&state, "custom-ab").is_some());
        assert!(coordinates(&state, "custom-cd").is_none());
    }
}
