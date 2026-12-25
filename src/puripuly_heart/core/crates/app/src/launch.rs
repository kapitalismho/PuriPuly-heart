use puripuly_accounts::AccountsHandle;
use puripuly_base::Failure;
use puripuly_control::Control;
use puripuly_helpers::{StarPrompt, Telemetry, Update, look_for_update};
use puripuly_host::{Circumstances, Disposition, Failures, Severity};
use puripuly_messages::UpdateInfo;
use puripuly_settings::Keeper;
use puripuly_translation::HttpClients;
use tokio::sync::oneshot;
use tokio::task::JoinSet;

use crate::parts::Parts;

pub struct Launch {
    pub http: HttpClients,
    pub keeper: Keeper,
    pub accounts: AccountsHandle,
    pub failures: Failures,
    pub translated: oneshot::Receiver<()>,
}

impl Launch {
    pub fn begin(self, control: Control<Parts>, attended: bool) -> JoinSet<()> {
        let Self {
            http,
            keeper,
            accounts,
            failures,
            translated,
        } = self;
        let mut work = JoinSet::new();
        let star = || StarPrompt {
            keeper: keeper.clone(),
            settings: control.settings(),
        };
        let (seen, told) = (star(), failures.clone());
        work.spawn(async move {
            if translated.await.is_ok()
                && let Err(failure) = seen.translated().await
            {
                told.report(&failure);
            }
        });
        if attended {
            let telemetry = Telemetry {
                clients: http.clone(),
                keeper: keeper.clone(),
                settings: control.settings(),
            };
            let told = failures.clone();
            work.spawn(async move {
                telemetry.report_day(|failure| warn(&told, &failure)).await;
            });
            work.spawn(announce(control.clone(), http, accounts, star(), failures));
        }
        work
    }
}

async fn announce(
    control: Control<Parts>,
    http: HttpClients,
    accounts: AccountsHandle,
    star: StarPrompt,
    failures: Failures,
) {
    let update = async {
        match look_for_update(&http).await {
            Ok(Some(Update {
                version,
                url,
                notes,
            })) => control.offer_update(UpdateInfo {
                version,
                url,
                notes,
            }),
            Ok(None) => {}
            Err(failure) => warn(&failures, &failure),
        }
    };
    let (used_up, ()) = tokio::join!(accounts.first_check(), update);
    if used_up {
        return;
    }
    match star.offer(|| control.is_quiet()).await {
        Ok(true) => control.ask_for_star(),
        Ok(false) => {}
        Err(failure) => {
            failures.report(&failure);
        }
    }
}

fn warn(failures: &Failures, failure: &Failure) {
    failures.report_as(
        failure,
        &Circumstances {
            severity: Severity::Warning,
            disposition: Disposition::Degraded,
            ..Circumstances::default()
        },
    );
}
