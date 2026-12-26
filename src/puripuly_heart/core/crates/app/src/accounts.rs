use std::sync::Arc;

use puripuly_accounts::{
    self as accounts, AccountsHandle, Refusal, Report, SignIn, Source, Status,
};
use puripuly_base::Failure;
use puripuly_control::runtime::{MayStore, Notice, Show};
use puripuly_host::{self as host, Circumstances, Failures, Severity};
use puripuly_secrets::{Secret, SecretStore};
use puripuly_settings::{Connection, Keeper, Settings};
use puripuly_signin::chatgpt::{self, ChatGptHandle, SignInFailed, SignedIn, SignedOut};
use puripuly_signin::openrouter;
use puripuly_translation::{Disposition, HttpClients, Reporter, Translator};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio::sync::watch;
use windows::Win32::UI::Shell::ShellExecuteW;
use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
use windows::core::{HSTRING, w};

use crate::hearing::tell_changes;
use crate::relay::LOOPBACK;

const REFUSED: usize = 32;

pub struct Accounts {
    managed: AccountsHandle,
    chatgpt: ChatGptHandle,
    http: HttpClients,
    settings: watch::Receiver<Arc<Settings>>,
}

pub fn configuration(settings: &Settings) -> accounts::Configuration {
    let translation = &settings.intent.translation;
    accounts::Configuration {
        broker: translation.openrouter_broker_base_url.clone(),
        selected: match translation.connection {
            Connection::Managed => Some(Source::Discord),
            Connection::ManagedChina => Some(Source::Qq),
            _ => None,
        },
        model: translation.openrouter_model.clone(),
        locale: settings.intent.ui.locale.clone(),
    }
}

impl Accounts {
    pub fn start(
        settings: watch::Receiver<Arc<Settings>>,
        secrets: &SecretStore,
        keeper: &Keeper,
        http: &HttpClients,
        failures: &Failures,
        notices: &UnboundedSender<Notice>,
    ) -> Self {
        let now = settings.borrow().clone();
        let (managed, reports) = accounts::start(accounts::Setup {
            configuration: configuration(&now),
            connection: now.state.managed_connection.clone(),
            keeper: keeper.clone(),
            secrets: secrets.clone(),
            clients: http.clone(),
            loopback_broker: LOOPBACK,
            open_page,
        });
        let (chatgpt, troubles) = chatgpt::start(chatgpt::Setup {
            secrets: secrets.clone(),
            http: http.clone(),
        });
        tell_changes(managed.watch(), notices.clone(), Notice::Managed);
        tell_changes(chatgpt.watch(), notices.clone(), |_| Notice::ChatGptMoved);
        tokio::spawn(tell_managed(reports, failures.clone(), notices.clone()));
        tokio::spawn(tell_chatgpt(troubles, failures.clone()));
        Self {
            managed,
            chatgpt,
            http: http.clone(),
            settings,
        }
    }

    pub fn managed(&self) -> &AccountsHandle {
        &self.managed
    }

    pub fn chatgpt(&self) -> &ChatGptHandle {
        &self.chatgpt
    }

    pub fn configure(&self, settings: &Settings) {
        self.managed.configure(configuration(settings));
    }

    pub fn translator(&self, report: Reporter) -> Translator {
        Translator::on_chatgpt(self.http.clone(), Arc::new(self.chatgpt.clone()), report)
    }

    pub async fn sign_in(&self, request: SignIn) -> Result<(), Refusal> {
        self.managed.sign_in(request).await
    }

    pub fn cancel_sign_in(&self) -> bool {
        self.managed.cancel_sign_in()
    }

    pub async fn sign_out(&self, source: Source) -> Result<(), Refusal> {
        self.managed.sign_out(source).await
    }

    pub async fn prepare(&self) -> Result<(), Refusal> {
        self.managed.prepare().await
    }

    pub async fn refresh(&self) -> (Status, Result<(), Refusal>) {
        let refreshed = self.managed.refresh().await;
        (self.managed.watch().borrow().clone(), refreshed)
    }

    pub async fn sign_in_openrouter(&self, show: Show) -> Result<Secret, Failure> {
        openrouter::sign_in(&self.http, &self.locale(), show).await
    }

    pub async fn sign_in_chatgpt(
        &self,
        show: Show,
        may_store: MayStore,
    ) -> Result<SignedIn, SignInFailed> {
        self.chatgpt.sign_in(&self.locale(), show, may_store).await
    }

    pub async fn sign_out_chatgpt(&self) -> SignedOut {
        self.chatgpt.sign_out().await
    }

    pub async fn close(&self) {
        tokio::join!(self.managed.close(), self.chatgpt.close());
    }

    fn locale(&self) -> String {
        self.settings.borrow().intent.ui.locale.clone()
    }
}

pub fn open_page(url: &str) -> bool {
    let url = HSTRING::from(url);
    let opened = unsafe { ShellExecuteW(None, w!("open"), &url, None, None, SW_SHOWNORMAL) };
    opened.0 as usize > REFUSED
}

async fn tell_managed(
    mut reports: UnboundedReceiver<Report>,
    failures: Failures,
    notices: UnboundedSender<Notice>,
) {
    while let Some(report) = reports.recv().await {
        let notice = match report {
            Report::KeyChanged => Notice::ManagedKeyChanged,
            Report::TrialUsedUp => Notice::TrialUsedUp,
            Report::Failed(failure) => {
                warn(&failures, &failure, host::Disposition::Degraded);
                continue;
            }
        };
        if notices.send(notice).is_err() {
            return;
        }
    }
}

async fn tell_chatgpt(mut reports: UnboundedReceiver<puripuly_signin::Report>, failures: Failures) {
    while let Some(report) = reports.recv().await {
        let disposition = match report.disposition {
            Disposition::Recovered => host::Disposition::Recovered,
            Disposition::Degraded => host::Disposition::Degraded,
        };
        warn(&failures, &report.failure, disposition);
    }
}

fn warn(failures: &Failures, failure: &Failure, disposition: host::Disposition) {
    failures.report_as(
        failure,
        &Circumstances {
            severity: Severity::Warning,
            disposition,
            ..Circumstances::default()
        },
    );
}
