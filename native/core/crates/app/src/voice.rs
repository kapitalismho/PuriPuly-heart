use std::sync::Arc;

use puripuly_accounts::Source;
use puripuly_captions::{CaptionsHandle, Lifecycle, Target};
use puripuly_control::runtime::Notice;
use puripuly_control::trial_key;
use puripuly_listening::Tools;
use puripuly_messages::Message;
use puripuly_secrets::SecretStore;
use puripuly_settings::Settings;
use puripuly_view::{render, resolve_locale};
use puripuly_voice::{self as voice, Program, Report, Setup, TrialKeysRead, VoiceHandle};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio::sync::watch;

use crate::hearing::tell_changes;

const BETWEEN: &str = " · ";

struct Keys(SecretStore);

struct CaptionLine {
    captions: CaptionsHandle,
    settings: watch::Receiver<Arc<Settings>>,
}

impl voice::TrialKeys for Keys {
    fn read(&self, settings: &Settings, account: Source) -> TrialKeysRead {
        let (settings, secrets) = (settings.clone(), self.0.clone());
        Box::pin(async move { trial_key(&settings, &secrets, account).await })
    }
}

impl voice::Line for CaptionLine {
    fn ready(&self) -> bool {
        let status = self.captions.watch();
        let status = status.borrow();
        status.lifecycle == Lifecycle::Connected && status.effective == Some(Target::SteamVr)
    }

    fn show(&self, parts: &[Message], ttl_ms: u64) {
        let locale = resolve_locale(&self.settings.borrow().intent.ui.locale);
        let parts: Vec<String> = parts.iter().map(|part| render(locale, part)).collect();
        self.captions.notify(&parts.join(BETWEEN), ttl_ms);
    }

    fn clear(&self) {
        self.captions.clear_notice();
    }
}

pub fn start(
    settings: watch::Receiver<Arc<Settings>>,
    tools: &Tools,
    secrets: &SecretStore,
    captions: CaptionsHandle,
    notices: &UnboundedSender<Notice>,
) -> VoiceHandle {
    let (handle, reports) = voice::start(Setup {
        settings: settings.clone(),
        tools: tools.clone(),
        secrets: secrets.clone(),
        trial_keys: Arc::new(Keys(secrets.clone())),
        line: Arc::new(CaptionLine { captions, settings }),
        program: Program::from_environment(),
    });
    tell_changes(handle.watch(), notices.clone(), Notice::Voice);
    tokio::spawn(tell_reports(reports, notices.clone()));
    handle
}

async fn tell_reports(mut reports: UnboundedReceiver<Report>, notices: UnboundedSender<Notice>) {
    while let Some(report) = reports.recv().await {
        if notices.send(Notice::Command(report)).is_err() {
            return;
        }
    }
}
