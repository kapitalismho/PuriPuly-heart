use puripuly_secrets::{Backend, Secret, SecretStore};
use puripuly_settings::{Keep, Keeper, ManagedConnection, Settings};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;
use std::sync::Arc;
use tempfile::TempDir;
use tokio::runtime::Runtime;
use tokio::sync::mpsc::UnboundedReceiver;

use crate::Source;
use crate::machine::{
    Acknowledged, Delivery, Edit, Effect, Event, Goal, Issued, Kept, Machine, Outside, Reading,
    Slot, Standing, Trouble, Write,
};
use crate::saved::Saved;
use crate::ticket::Ticket;

const INSTALLATION: &str = "installation";

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Account {
    binding: i64,
    ack_token: i64,
    key: i64,
    claimed: bool,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct World {
    source: String,
    other: Account,
    owner: String,
    op: i64,
    token: i64,
    binding: i64,
    ack_token: i64,
    key: i64,
    acking: i64,
    active: i64,
    claimed: bool,
    doing: String,
    result: String,
    write: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Held {
    Unknown,
    Fresh,
    Creating,
    Ready,
    Failed,
    Stopped,
    Late,
    Offered { expired: bool },
    Active,
}

enum Store {
    Files {
        runtime: Runtime,
        _folder: TempDir,
        saved: Saved,
    },
    Memory(Box<Kept>),
}

struct Room {
    store: Store,
    new_store: fn() -> Store,
    source: Source,
    running: Option<(Machine, Effect)>,
    last_write: String,
    held: Held,
    offered: u8,
    travels: bool,
    made: u8,
    ops: u8,
}

fn operation(number: u8) -> String {
    format!("ph-mop-v1_{number:032}")
}

fn token(number: u8) -> Secret {
    format!("{number:043}").into()
}

fn delivery(key: u8) -> Delivery {
    Delivery {
        key: format!("key {key}").into(),
        reference: format!("reference {key}"),
        expires_at: Some("later".to_owned()),
        user: None,
        id: format!("delivery {key}"),
        ack_token: format!("ack {key}").into(),
        ack_expires_at: None,
    }
}

fn number(text: Option<&str>) -> i64 {
    let digits = text.map(|text| text.trim_start_matches(|next: char| !next.is_ascii_digit()));
    digits.map_or(0, |digits| {
        digits.trim_start_matches("1_").parse().expect("a number")
    })
}

fn written(write: &Write, own: Source) -> &'static str {
    match write {
        Write::ResumeToken(Some(_)) => "token",
        Write::ResumeToken(None) => "forget token",
        Write::AckToken(_, Some(_)) => "ack token",
        Write::AckToken(_, None) => "forget ack token",
        Write::Binding(..) => "binding",
        Write::Key(..) => "key",
        Write::User { .. } => "user",
        Write::Settings(edit) => match edit {
            Edit::Claim(source) if *source == own => "claim",
            Edit::Claim(_) => "claim other",
            Edit::Begin(..) => "begin",
            Edit::Deliver { .. } => "deliver",
            Edit::Settle { .. } => "settle",
            Edit::Drop { .. } => "drop",
            Edit::ClearRelease => "release",
        },
    }
}

fn result(result: &std::result::Result<(), Trouble>) -> &'static str {
    match result {
        Ok(()) => "ok",
        Err(trouble) => match trouble {
            Trouble::Authorization => "authorization",
            Trouble::NotStarted
            | Trouble::ClaimUnsaved
            | Trouble::BindingUnstored
            | Trouble::AckTokenUnstored
            | Trouble::KeyUnstored
            | Trouble::DeliveryUnsaved => "not stored",
            Trouble::Request => "request",
            Trouble::Resume => "resume",
            Trouble::Stopped => "stopped",
            Trouble::Stalled => "stalled",
            Trouble::Expired => "expired",
            Trouble::Unbound => "unbound",
            Trouble::DeliveryLost => "delivery lost",
            Trouble::Recovering => "recovering",
            Trouble::AckLater => "acknowledge later",
            Trouble::KeyRequired => "key required",
            Trouble::OtherPending => "other pending",
            Trouble::Claimed => "claimed",
            Trouble::Cancelled => "cancelled",
            _ => "not in the spec",
        },
    }
}

impl State<Room> for World {
    fn from_driver(room: &Room) -> Result<Self> {
        let kept = room.store.read();
        let saved = &kept.saved;
        let secret = |secret: &Reading<Secret>| number(secret.found().map(Secret::expose));
        let account = |source: Source| {
            let slot = kept.slot(source);
            let binding = slot.binding.found().and_then(Option::as_ref);
            Account {
                binding: number(binding.map(|binding| binding.managed_credential_ref.as_str())),
                ack_token: secret(&slot.ack_token),
                key: secret(&slot.key),
                claimed: saved.local_managed_claim_sources.contains(&source.claim()),
            }
        };
        let own = account(room.source);
        let (doing, ended) = match room.running.as_ref().map(|(_, effect)| effect) {
            None => ("off", "none"),
            Some(Effect::Write(_)) => ("writing", "none"),
            Some(Effect::End(end)) => ("ended", result(end)),
            Some(Effect::Outside(outside)) => (
                match outside {
                    Outside::Authorize => "authorizing",
                    Outside::Issue(_) => "issuing",
                    Outside::Status(_) => "asking",
                    Outside::Resume(_) => "resuming",
                    Outside::Acknowledge(_) => "acking",
                    Outside::Pause { .. } => "pausing",
                },
                "none",
            ),
        };
        let owner = saved.pending_managed_operation_source.as_deref();
        Ok(Self {
            source: room.source.as_str().to_owned(),
            other: account(room.source.other()),
            owner: owner.unwrap_or("none").to_owned(),
            op: number(saved.pending_managed_operation_id.as_deref()),
            token: secret(&kept.resume_token),
            binding: own.binding,
            ack_token: own.ack_token,
            key: own.key,
            acking: number(saved.pending_delivery_ack_managed_credential_ref.as_deref()),
            active: number(saved.active_managed_credential_ref.as_deref()),
            claimed: own.claimed,
            doing: doing.to_owned(),
            result: ended.to_owned(),
            write: room.last_write.clone(),
        })
    }
}

async fn keep(mut inbox: UnboundedReceiver<Keep>) {
    let mut settings = Settings::default();
    while let Some(Keep { edit, kept }) = inbox.recv().await {
        edit(&mut settings.state);
        let _ = kept.send(Ok(Arc::new(settings.clone())));
    }
}

impl Store {
    fn files() -> Self {
        let runtime = Runtime::new().expect("a runtime");
        let folder = tempfile::tempdir().expect("a folder for the test");
        let secrets = SecretStore::with_backend(Backend::EncryptedFile {
            path: folder.path().join("secrets.json"),
            passphrase: "passphrase".to_owned().into(),
        });
        let (keeper, inbox) = Keeper::new();
        runtime.spawn(keep(inbox));
        Self::Files {
            saved: Saved::new(keeper, ManagedConnection::default(), secrets),
            runtime,
            _folder: folder,
        }
    }

    fn memory() -> Self {
        let empty = Slot {
            key: Reading::Missing,
            binding: Reading::Missing,
            ack_token: Reading::Missing,
        };
        Self::Memory(Box::new(Kept {
            saved: ManagedConnection::default(),
            resume_token: Reading::Missing,
            discord: empty.clone(),
            qq: empty,
        }))
    }

    fn read(&self) -> Kept {
        match self {
            Self::Files { runtime, saved, .. } => {
                let (kept, unreadable) = runtime.block_on(saved.read());
                assert!(unreadable.is_none());
                kept
            }
            Self::Memory(kept) => (**kept).clone(),
        }
    }

    fn write(&mut self, write: Write) {
        match self {
            Self::Files { runtime, saved, .. } => runtime
                .block_on(saved.write(write))
                .expect("the store takes the secret"),
            Self::Memory(kept) => kept.apply(write),
        }
    }
}

impl Room {
    fn new(store: fn() -> Store) -> Self {
        Self {
            store: store(),
            new_store: store,
            source: Source::Discord,
            running: None,
            last_write: "none".to_owned(),
            held: Held::Unknown,
            offered: 0,
            travels: false,
            made: 0,
            ops: 0,
        }
    }

    fn becomes(&mut self, machine: Machine, effect: Effect) {
        if let Effect::Write(write) = &effect {
            written(write, self.source).clone_into(&mut self.last_write);
        }
        self.running = Some((machine, effect));
    }

    fn begin(&mut self, goal: Goal) {
        let (machine, effect) = Machine::begin(goal, self.store.read());
        self.becomes(machine, effect);
    }

    fn send(&mut self, event: Event) -> Result {
        let (mut machine, _) = self.running.take().expect("the spec has a run");
        let effect = machine.on_event(event);
        self.becomes(machine, effect);
        Ok(())
    }

    fn offer(&mut self) -> Delivery {
        self.made += 1;
        self.offered = self.made;
        self.held = Held::Offered { expired: false };
        delivery(self.made)
    }

    fn standing(&self) -> Standing {
        let Delivery { id, reference, .. } = delivery(self.offered);
        match self.held {
            Held::Unknown => Standing::Unknown,
            Held::Creating => Standing::Waiting,
            Held::Ready => Standing::Ready { again: true },
            Held::Fresh => Standing::Ready { again: false },
            Held::Failed | Held::Late => Standing::Failed { expired: true },
            Held::Stopped => Standing::Failed { expired: false },
            Held::Active => Standing::Active { reference },
            Held::Offered { .. } => Standing::Deliverable {
                delivery_id: id,
                reference,
            },
        }
    }

    fn stores(&mut self) -> Result {
        let Some((_, Effect::Write(write))) = &self.running else {
            anyhow::bail!("the spec writes, the code does not");
        };
        if let Write::Settings(Edit::Drop { .. }) = write {
            self.held = Held::Unknown;
            self.travels = false;
        }
        self.store.write(write.clone());
        Ok(())
    }
}

impl Driver for Room {
    type State = World;

    fn config() -> Config {
        Config {
            state: &["c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init(account: String) => {
                *self = Room::new(self.new_store);
                self.source = Source::parse(&account).expect("a known account");
            },
            userSwitches => self.source = self.source.other(),
            userSignsIn => self.begin(Goal::SignIn(self.source)),
            appPrepares => self.begin(Goal::Prepare(self.source)),
            resultIsSeen => self.running = None,
            personConfirms => {
                self.ops += 1;
                self.held = Held::Unknown;
                self.travels = false;
                let ticket = Ticket {
                    operation_id: operation(self.ops),
                    installation_id: INSTALLATION.to_owned(),
                    token: token(self.ops),
                };
                self.send(Event::Authorized(Some(ticket)))?;
            },
            personGivesUp => self.send(Event::Authorized(None))?,
            userCancels => self.send(Event::Cancel)?,
            writeSucceeds => {
                self.stores()?;
                self.send(Event::Written(true))?;
            },
            writeFails => self.send(Event::Written(false))?,
            keyIsIssued(answered: bool) => {
                let delivery = self.offer();
                let issued = if answered { Issued::Key(delivery) } else { Issued::Lost };
                self.send(Event::Issued(issued))?;
            },
            issueIsSlow(arrives: bool) => {
                if arrives { self.held = Held::Creating } else { self.travels = true }
                self.send(Event::Issued(Issued::Lost))?;
            },
            issueIsTaken(how: String, held: String) => {
                self.held = if held == "fresh" { Held::Fresh } else { Held::Creating };
                let issued = if how == "lost" { Issued::Lost } else { Issued::Failed };
                self.send(Event::Issued(issued))?;
            },
            issueIsRefused(known: bool) => {
                let issued = if self.travels {
                    Issued::Refused { busy: true }
                } else if known {
                    Issued::Refused { busy: false }
                } else {
                    Issued::Failed
                };
                self.send(Event::Issued(issued))?;
            },
            issueIsNotSent => self.send(Event::Issued(Issued::Unsent))?,
            oldRequestArrives => {},
            oldKeyLapses => {},
            lateRequestArrives(accepted: bool) => {
                self.travels = false;
                if accepted {
                    self.offer();
                }
            },
            brokerFinishes(how: String) => match how.as_str() {
                "offered" => { self.offer(); },
                "ready" => self.held = Held::Ready,
                "stopped" => self.held = Held::Stopped,
                _ => self.held = Held::Failed,
            },
            offerExpires => self.held = match self.held {
                Held::Late => Held::Failed,
                _ => Held::Offered { expired: true },
            },
            brokerBegins => self.held = Held::Creating,
            hourPasses => self.held = match self.held {
                Held::Offered { expired: false } => Held::Late,
                _ => Held::Failed,
            },
            statusIsTold => self.send(Event::Status(self.standing()))?,
            statusIsLost => self.send(Event::Status(Standing::Unanswered))?,
            pauseEnds => self.send(Event::Paused)?,
            resumeIssues(answered: bool) => {
                let delivery = self.offer();
                let standing = if answered { Standing::Delivered(delivery) } else { Standing::Unanswered };
                self.send(Event::Resumed(Some(standing)))?;
            },
            resumeIsRefused => {
                self.held = Held::Ready;
                self.send(Event::Resumed(None))?;
            },
            resumeIsPutOff => self.send(Event::Resumed(Some(Standing::Later)))?,
            resumeIsLost => self.send(Event::Resumed(Some(Standing::Unanswered)))?,
            resumeWaits => self.send(Event::Resumed(Some(self.standing())))?,
            acknowledgementArrives(answered: bool) => {
                let Some((_, Effect::Outside(Outside::Acknowledge(receipt)))) = &self.running else {
                    anyhow::bail!("nothing is acknowledged");
                };
                let own = receipt.reference == delivery(self.offered).reference
                    && receipt.token == delivery(self.offered).ack_token;
                let good = own && matches!(self.held, Held::Active | Held::Late | Held::Offered { expired: false });
                if good {
                    self.held = Held::Active;
                }
                let answer = match (answered, good) {
                    (false, _) => Acknowledged::Later,
                    (true, true) => Acknowledged::Yes,
                    (true, false) => Acknowledged::Void,
                };
                self.send(Event::Acknowledged(answer))?;
            },
            acknowledgementIsLost => self.send(Event::Acknowledged(Acknowledged::Later))?,
            processDies(halfway: bool) => {
                match &self.running {
                    Some((_, Effect::Write(_))) if halfway => self.stores()?,
                    Some((_, Effect::Outside(Outside::Issue(_)))) if halfway && self.held == Held::Unknown => {
                        self.travels = true;
                    }
                    _ => {}
                }
                self.running = None;
            },
        })
    }
}

#[quint_run(
    spec = "spec/trial.qnt",
    main = "trial",
    max_samples = 1000,
    max_steps = 45
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn trials_follow_the_spec() -> impl Driver {
    Room::new(Store::memory)
}

#[quint_run(
    spec = "spec/trial.qnt",
    main = "trial",
    max_samples = 20,
    max_steps = 45
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn trials_in_files_follow_the_spec() -> impl Driver {
    Room::new(Store::files)
}

#[quint_run(
    spec = "spec/trial.qnt",
    main = "trial",
    step = "secondIssueStep",
    max_samples = 1000,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn second_issues_follow_the_spec() -> impl Driver {
    Room::new(Store::memory)
}
