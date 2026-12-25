use puripuly_messages::{
    Calibration, CaptionsRecovery, CaptionsRecoveryKind, CaptionsState, Message, TileState,
};
use puripuly_settings::{OverlayTarget, Settings};

use crate::status::{CaptionsLifecycle, CaptionsStatus};
use crate::text::known;

const REOPENED: [&str; 2] = ["window_configuration_failed", "window_reveal_lost"];

pub fn captions_section(
    settings: &Settings,
    status: &CaptionsStatus,
    placement: Option<Calibration>,
) -> CaptionsState {
    let target = &settings.intent.overlay.target;
    let desktop = *target == OverlayTarget::Desktop;
    let failed = status.lifecycle == CaptionsLifecycle::Failed;
    let failure = status.failure.clone().filter(|_| failed);
    CaptionsState {
        target: Some(target.as_str().to_owned()),
        effective_target: status
            .target
            .as_ref()
            .filter(|_| status.presented)
            .map(|target| target.as_str().to_owned()),
        lifecycle: Some(status.lifecycle.as_str().to_owned()),
        running: status.running,
        visible: Some(status.presented),
        recovery: (failed && desktop).then(|| recovery(failure.as_deref())),
        failure_code: failure,
        locked: status.locked,
        can_lock: desktop && status.running,
        calibration: placement,
    }
}

fn recovery(failure: Option<&str>) -> CaptionsRecovery {
    let id = if failure.is_some_and(|reason| REOPENED.contains(&reason)) {
        CaptionsRecoveryKind::Reopen
    } else {
        CaptionsRecoveryKind::Retry
    };
    let text = |part: &str| {
        Message::new(format!(
            "settings.overlay.desktop.recovery.{part}.{}",
            id.as_str()
        ))
    };
    CaptionsRecovery {
        id,
        message: text("message"),
        label: text("action"),
    }
}

pub(crate) fn tile_state(status: &CaptionsStatus) -> TileState {
    if !status.wanted {
        return TileState::Off;
    }
    if status.activation_pending {
        return TileState::Starting;
    }
    match status.lifecycle {
        CaptionsLifecycle::Connected => TileState::On,
        CaptionsLifecycle::Starting | CaptionsLifecycle::Recovering => {
            if status.desktop_visible {
                TileState::On
            } else {
                TileState::Starting
            }
        }
        CaptionsLifecycle::Off | CaptionsLifecycle::Stopping | CaptionsLifecycle::Failed => {
            TileState::Warning
        }
    }
}

pub(crate) fn failure_message(status: &CaptionsStatus) -> Option<Message> {
    if tile_state(status) != TileState::Warning {
        return None;
    }
    let reason = status
        .failure
        .as_deref()
        .filter(|reason| !reason.is_empty())?;
    let key = format!("settings.overlay.failure.{reason}");
    if reason == "steamvr_not_running" {
        return Some(Message::new(key));
    }
    let message = Message::new("settings.overlay.status.failed_with_reason")
        .with("status", Message::new("settings.overlay.status.failed"));
    Some(if known(&key) {
        message.with("reason", Message::new(key))
    } else {
        message.with("reason", reason)
    })
}
