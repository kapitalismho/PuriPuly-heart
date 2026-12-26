use puripuly_base::Channel;

use puripuly_settings::CaptureTarget;

use crate::plan::{Plan, Source};
use crate::state::{Phase, Reason, State, Trouble};

pub(crate) fn moved(channel: Channel, before: &State, after: &State) {
    let provider = after.provider.as_deref();
    match (channel, before.phase, after.phase) {
        (_, from, to) if from == to => {}
        (Channel::Own, _, Phase::On) => log::info!(
            "[STT] Recognition active provider={}",
            provider.unwrap_or("unknown")
        ),
        (Channel::Peer, _, Phase::On) => log::info!(
            "[PeerCapture] active provider={}",
            provider.unwrap_or("unknown")
        ),
        (Channel::Own, _, Phase::Off) => log::info!("[STT] Recognition stopped"),
        (Channel::Peer, _, Phase::Off) => log::info!("[PeerCapture] stopped"),
        _ => {}
    }
}

pub(crate) fn smart_turn(on: bool) {
    if on {
        log::info!("[STT][Runtime] peer smart-turn requested=on effective=on");
    }
}

pub(crate) fn failed(channel: Channel, trouble: &Trouble, plan: &Plan, goes_on: bool) {
    let provider = plan.hearer.provider();
    let cause = trouble.reason.as_str();
    let failure = &trouble.failure;
    if goes_on {
        log::warn!(
            "[STT] Provider replacement not applied: failure_reason={cause} \
             provider={provider} {failure}"
        );
        return;
    }
    match channel {
        Channel::Own => {
            log::warn!("[STT] Recognition unavailable provider={provider} cause={cause} {failure}")
        }
        Channel::Peer => {
            log::warn!(
                "[PeerCapture] unavailable state=faulted provider={provider} cause={cause} {failure}"
            );
            let kind = match &plan.source {
                Source::PcSound {
                    target: CaptureTarget::Process(_),
                    ..
                } => "process",
                Source::PcSound {
                    target: CaptureTarget::NamedOutput(_),
                    ..
                } => "output_device",
                _ => "default_output_device",
            };
            let missing = trouble
                .target_reason()
                .map(|reason| format!(" unavailable_reason={reason}"));
            log::warn!(
                "[PeerRuntime] outcome=failed reason={cause} capture_kind={kind}{}",
                missing.unwrap_or_default()
            );
        }
    }
    match failure.code.as_str() {
        "gemini_live_translate.credential_required" => {
            log::warn!("[PeerCapture] Gemini Live Translate requires a Gemini API key.");
        }
        "gemini_live_translate.credential_read_failed" => log::warn!(
            "[PeerCapture] Cannot read the Gemini API key. Check the credential store and retry."
        ),
        _ => {}
    }
    if trouble.reason == Reason::CleanupFailed {
        log::warn!(
            "[Capture] cleanup_timeout channel={}",
            channel_name(channel)
        );
    }
}

fn channel_name(channel: Channel) -> &'static str {
    match channel {
        Channel::Own => "self",
        Channel::Peer => "peer",
    }
}
