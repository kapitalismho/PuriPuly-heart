use std::sync::Arc;

use puripuly_accounts::Source;
use puripuly_control::runtime::Notice;
use puripuly_control::trial_key;
use puripuly_host::Log;
use puripuly_listening::Tools;
use puripuly_secrets::SecretStore;
use puripuly_settings::Settings;
use puripuly_voice::{self as voice, Program, Report, Setup, TrialKeysRead, VoiceHandle};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio::sync::watch;

use crate::hearing::tell_changes;

struct Keys(SecretStore);

impl voice::TrialKeys for Keys {
    fn read(&self, settings: &Settings, account: Source) -> TrialKeysRead {
        let (settings, secrets) = (settings.clone(), self.0.clone());
        Box::pin(async move { trial_key(&settings, &secrets, account).await })
    }
}

pub fn start(
    settings: watch::Receiver<Arc<Settings>>,
    tools: &Tools,
    secrets: &SecretStore,
    log: Log,
    notices: &UnboundedSender<Notice>,
) -> VoiceHandle {
    let (handle, reports) = voice::start(Setup {
        settings,
        tools: tools.clone(),
        secrets: secrets.clone(),
        trial_keys: Arc::new(Keys(secrets.clone())),
        record: Box::new(move |heard, facts| log.voice_command(heard, facts)),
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
