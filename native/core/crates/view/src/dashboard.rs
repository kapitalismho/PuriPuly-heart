use puripuly_base::Channel;
use puripuly_messages::{
    CaptureTile, DashboardState, Message, Need, NeedKind, ReceiveRoute, Tile, TileState,
    UnavailableReason,
};
use puripuly_settings::Settings;

use crate::availability::Availability;
use crate::captions;
use crate::project::recognition_choice;
use crate::recognition;
use crate::status::{
    CaptionsLifecycle, CaptionsStatus, DashboardStatus, LinkStatus, ListenStatus, TalkPhase,
};

const PROCESS_WARNINGS: [&str; 4] = [
    "process_unavailable_no_process",
    "process_unavailable_ambiguous",
    "process_unavailable_ineligible",
    "process_unavailable_unsupported_platform",
];

pub fn dashboard_section(
    settings: &Settings,
    status: &DashboardStatus,
    captions: &CaptionsStatus,
    link: Option<&LinkStatus>,
    blocked: &Availability,
) -> DashboardState {
    DashboardState {
        talk: talk(
            settings,
            status,
            blocked.recognition_blocks(settings, Channel::Own),
        ),
        listen: listen(
            settings,
            status,
            captions,
            blocked.recognition_blocks(settings, Channel::Peer),
        ),
        translation: translation(status, blocked.translation_blocks(settings)),
        captions: Tile {
            on: captions.wanted,
            state: captions::tile_state(captions),
            code: captions.failure.clone(),
            message: captions::failure_message(captions),
            needs: None,
        },
        direct_link_active: link.is_some_and(|link| link.receive_route == ReceiveRoute::Direct),
    }
}

fn first_message(reasons: &[UnavailableReason]) -> Option<Message> {
    reasons.first().map(|reason| reason.message.clone())
}

fn first_need(reasons: &[UnavailableReason]) -> Option<Need> {
    reasons.iter().find_map(|reason| reason.needs.clone())
}

fn local_alternative(settings: &Settings, channel: Channel, reasons: &[UnavailableReason]) -> bool {
    !reasons.is_empty() && !recognition::is_local(recognition_choice(settings, channel))
}

fn talk(
    settings: &Settings,
    status: &DashboardStatus,
    reasons: &[UnavailableReason],
) -> CaptureTile {
    let talk = &status.talk;
    let failure = talk.failure.clone().filter(|_| talk.tried || talk.wanted);
    let state = if talk.active {
        TileState::On
    } else if status.starting.talk {
        TileState::Starting
    } else if failure.is_some() {
        TileState::Warning
    } else if talk.wanted {
        TileState::Starting
    } else {
        TileState::Off
    };
    CaptureTile {
        on: talk.wanted || status.starting.talk,
        state,
        code: failure
            .or_else(|| (talk.phase == TalkPhase::Stopping).then(|| "stopping".to_owned())),
        message: first_message(reasons)
            .or_else(|| (talk.phase == TalkPhase::Failed).then(|| Message::new("display.failed"))),
        needs: first_need(reasons),
        local_alternative: local_alternative(settings, Channel::Own, reasons),
        retry: false,
        device: talk.device.clone().filter(|_| talk.active),
    }
}

fn listen(
    settings: &Settings,
    status: &DashboardStatus,
    captions: &CaptionsStatus,
    reasons: &[UnavailableReason],
) -> CaptureTile {
    let listen = &status.listen;
    let warning = listen_warning(listen, captions);
    let state = if !listen.wanted {
        if status.starting.listen {
            TileState::Starting
        } else {
            TileState::Off
        }
    } else if listen.starting || warning == Some("overlay_starting") {
        TileState::Starting
    } else if listen.active {
        TileState::On
    } else {
        TileState::Warning
    };
    let capture = warning
        .filter(|warning| state == TileState::Warning && PROCESS_WARNINGS.contains(warning))
        .map(|warning| Message::new(format!("settings.peer_translation.warning.{warning}")));
    let retry = capture.is_some();
    CaptureTile {
        on: listen.wanted || status.starting.listen,
        state,
        code: warning.map(str::to_owned),
        message: capture.or_else(|| first_message(reasons)),
        needs: if settings.state.peer_translation.eula_accepted {
            first_need(reasons)
        } else {
            Some(Need::new(NeedKind::Consent, "peer_translation"))
        },
        local_alternative: local_alternative(settings, Channel::Peer, reasons),
        retry,
        device: listen.device.clone().filter(|_| listen.active),
    }
}

fn listen_warning<'a>(listen: &'a ListenStatus, captions: &CaptionsStatus) -> Option<&'a str> {
    if !listen.wanted || listen.active {
        return None;
    }
    listen.warning.as_deref().or(Some(match captions.lifecycle {
        CaptionsLifecycle::Starting | CaptionsLifecycle::Recovering => "overlay_starting",
        CaptionsLifecycle::Stopping => "overlay_stopping",
        CaptionsLifecycle::Failed => "overlay_failed",
        CaptionsLifecycle::Off => "overlay_required",
        CaptionsLifecycle::Connected => "runtime_unavailable",
    }))
}

fn translation(status: &DashboardStatus, reasons: &[UnavailableReason]) -> Tile {
    let translation = status.translation;
    let state = if !translation.on {
        if status.starting.translation {
            TileState::Starting
        } else {
            TileState::Off
        }
    } else if translation.starting {
        TileState::Starting
    } else if translation.needs_key || !translation.ready {
        TileState::Warning
    } else {
        TileState::On
    };
    Tile {
        on: translation.on || status.starting.translation,
        state,
        code: None,
        message: first_message(reasons),
        needs: first_need(reasons),
    }
}
