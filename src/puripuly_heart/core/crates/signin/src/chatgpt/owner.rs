use puripuly_base::Failure;
use puripuly_network::HttpClients;
use puripuly_secrets::{Secret, SecretStore};
use puripuly_translation::Disposition;
use puripuly_translation::chatgpt::{AccessToken, NoToken};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinSet;

use super::failure::{self, Phase};
use super::session::{Account, Effect, Event, Grant, Renewal, Session};
use super::wall_clock;
use super::{ACCOUNT, CLIENT_ID, REFRESH_TOKEN, SignedOut, Status, closed, email, oauth};
use crate::Report;

pub(super) enum Command {
    Wanted(oneshot::Sender<Result<AccessToken, NoToken>>),
    Refused(u64),
    Store(Grant, oneshot::Sender<Result<(), Failure>>),
    SignOut(oneshot::Sender<SignedOut>),
    Look(oneshot::Sender<()>),
    Close(oneshot::Sender<()>),
}

#[derive(Default)]
struct Removal {
    account: Option<Account>,
    failure: Option<Failure>,
    removed: bool,
}

pub(super) struct Owner {
    session: Session,
    secrets: SecretStore,
    http: HttpClients,
    reports: mpsc::UnboundedSender<Report>,
    generation: watch::Sender<u64>,
    status: watch::Sender<Status>,
    waiting: Vec<oneshot::Sender<Result<AccessToken, NoToken>>>,
    renewing: JoinSet<Renewal>,
    removal: Removal,
    closing: bool,
}

impl Owner {
    pub(super) fn new(
        secrets: SecretStore,
        http: HttpClients,
        reports: mpsc::UnboundedSender<Report>,
        generation: watch::Sender<u64>,
        status: watch::Sender<Status>,
    ) -> Self {
        Self {
            session: Session::default(),
            secrets,
            http,
            reports,
            generation,
            status,
            waiting: Vec::new(),
            renewing: JoinSet::new(),
            removal: Removal::default(),
            closing: false,
        }
    }

    pub(super) async fn run(mut self, mut commands: mpsc::UnboundedReceiver<Command>) {
        self.look().await;
        loop {
            tokio::select! {
                command = commands.recv() => match command {
                    None => return,
                    Some(Command::Close(done)) => {
                        self.closing = true;
                        if let Some(Ok(renewal)) = self.renewing.join_next().await {
                            self.renewed(renewal).await;
                        }
                        let _ = done.send(());
                        return;
                    }
                    Some(command) => self.obey(command).await,
                },
                Some(Ok(renewal)) = self.renewing.join_next() => self.renewed(renewal).await,
            }
        }
    }

    async fn renewed(&mut self, renewal: Renewal) {
        self.step(Event::Renewed(renewal)).await;
        if let Some(failure) = self.removal.failure.take() {
            self.report(failure);
        }
    }

    async fn obey(&mut self, command: Command) {
        match command {
            Command::Wanted(answer) => {
                self.waiting.push(answer);
                self.step(Event::Wanted { now: wall_clock() }).await;
            }
            Command::Refused(generation) => self.step(Event::Refused { generation }).await,
            Command::Store(grant, done) => {
                let stored = self.store(&grant).await;
                if stored.is_ok() {
                    self.step(Event::SignedIn(grant.tokens)).await;
                }
                self.look().await;
                let _ = done.send(stored);
            }
            Command::SignOut(done) => {
                self.step(Event::SignOut).await;
                self.revoke(done);
            }
            Command::Look(done) => {
                self.look().await;
                let _ = done.send(());
            }
            Command::Close(_) => unreachable!("closing ends the loop"),
        }
    }

    async fn step(&mut self, event: Event) {
        let mut next = Some(event);
        while let Some(event) = next.take() {
            let effects = self.session.on_event(event);
            let generation = self.session.generation();
            self.generation
                .send_if_modified(|told| std::mem::replace(told, generation) != generation);
            for effect in effects {
                match effect {
                    Effect::Read => next = Some(self.read().await),
                    Effect::Renew(_) if self.closing => {
                        next = Some(Event::Renewed(Renewal::Failed(closed())));
                    }
                    Effect::Renew(account) => {
                        self.renewing
                            .spawn(oauth::renew(self.http.clone(), account));
                    }
                    Effect::StopRenewing => self.renewing = JoinSet::new(),
                    Effect::Keep(refresh) => {
                        next = Some(match self.secrets.set(REFRESH_TOKEN, refresh).await {
                            Ok(()) => Event::Kept,
                            Err(cause) => Event::NotKept(failure::storage(
                                Phase::RefreshStore,
                                "refresh_failed",
                                cause,
                            )),
                        });
                    }
                    Effect::Remove { unstored } => self.remove(unstored).await,
                    Effect::Report(failure) => self.report(failure),
                    Effect::Answer(answer) => {
                        for waiting in self.waiting.drain(..) {
                            let _ = waiting.send(answer.clone());
                        }
                    }
                }
            }
        }
    }

    async fn account(&self) -> Result<Option<Account>, Failure> {
        let refresh = self.secrets.get(REFRESH_TOKEN).await?;
        let client_id = self.secrets.get(CLIENT_ID).await?;
        Ok(refresh
            .zip(client_id)
            .map(|(refresh, client_id)| Account { client_id, refresh }))
    }

    async fn read(&self) -> Event {
        match self.account().await {
            Ok(account) => Event::Found(account),
            Err(cause) => Event::Unreadable(unreadable(cause)),
        }
    }

    async fn store(&self, grant: &Grant) -> Result<(), Failure> {
        let parts = grant.parts();
        let mut replaced = Vec::with_capacity(parts.len());
        for (name, value) in parts {
            let cause = match self.secrets.replace(name, value).await {
                Ok(previous) => {
                    replaced.push(previous);
                    continue;
                }
                Err(cause) => cause,
            };
            let mut failure =
                failure::storage(Phase::CredentialStore, "credential_store_failed", cause);
            for previous in replaced.into_iter().rev() {
                if let Err(cause) = self.secrets.restore(previous).await {
                    failure = failure.because(failure::storage(
                        Phase::CredentialStore,
                        "credential_restore_failed",
                        cause,
                    ));
                }
            }
            return Err(failure);
        }
        Ok(())
    }

    async fn remove(&mut self, unstored: Option<Secret>) {
        let (account, unread) = match self.account().await {
            Ok(account) => (account, None),
            Err(cause) => (None, Some(unreadable(cause))),
        };
        let account = account.map(|account| Account {
            refresh: unstored.unwrap_or(account.refresh),
            ..account
        });
        let deleted = self.secrets.delete(REFRESH_TOKEN).await;
        self.removal = Removal {
            account,
            removed: deleted.is_ok(),
            failure: deleted
                .err()
                .map(|cause| {
                    let phase = Phase::LocalCredentialDelete;
                    failure::storage(phase, "local_credential_delete_failed", cause)
                })
                .or(unread),
        };
        self.look().await;
    }

    fn revoke(&mut self, done: oneshot::Sender<SignedOut>) {
        let Removal {
            account,
            failure,
            removed,
        } = std::mem::take(&mut self.removal);
        let (http, reports) = (self.http.clone(), self.reports.clone());
        tokio::spawn(async move {
            let revoked = match &account {
                Some(account) => oauth::revoke(&http, account).await,
                None => Ok(()),
            };
            let remote_revoked = account.is_some() && revoked.is_ok();
            let failures = failure.into_iter().chain(revoked.err());
            let failures: Vec<Failure> = failures.collect();
            for failure in &failures {
                let _ = reports.send(Report {
                    failure: failure.clone(),
                    disposition: Disposition::Degraded,
                });
            }
            let _ = done.send(SignedOut {
                remote_revoked,
                local_credentials_removed: removed,
                failure: failures.into_iter().next(),
            });
        });
    }

    fn report(&self, failure: Failure) {
        let _ = self.reports.send(Report {
            failure,
            disposition: Disposition::Degraded,
        });
    }

    async fn look(&self) {
        let status = match (self.account().await, self.secrets.get(ACCOUNT).await) {
            (Ok(tokens), Ok(account)) => Status {
                signed_in: Some(tokens.is_some()),
                email: account.as_ref().and_then(email),
            },
            (Err(cause), _) | (_, Err(cause)) => {
                self.report(unreadable(cause));
                Status::default()
            }
        };
        self.status
            .send_if_modified(|told| std::mem::replace(told, status.clone()) != status);
    }
}

fn unreadable(cause: Failure) -> Failure {
    failure::storage(Phase::SecretRead, "secret_read_failed", cause)
}

#[cfg(test)]
mod tests;
