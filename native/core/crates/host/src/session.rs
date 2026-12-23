use std::collections::{BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use puripuly_messages::{
    Channel, ClientMessage, Closing, ClosingReason, Feed, Hello, Level, LevelChannels, Levels,
    MAX_CLIENT_MESSAGE_BYTES, ProtocolError, ProtocolErrorCode, ServerMessage, Welcome,
    decode_client_message, to_line,
};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::Notify;
use tokio::time::Instant;
use uuid::Uuid;

use crate::attendance::{ClientId, Event, Parting, Via};
use crate::host::{HostEvent, Inner};
use crate::line::{Line, Lines, Wire};
use crate::state::{State, View};

const STATE_INTERVAL: Duration = Duration::from_millis(30);
const FIRST_STATE: Duration = Duration::from_secs(10);
const LAST_WORDS: Duration = Duration::from_secs(5);
const MOST_PENDING: usize = 512;

#[derive(Clone)]
pub struct Client {
    shared: Arc<Shared>,
}

struct Shared {
    number: ClientId,
    id: String,
    name: String,
    attends: bool,
    outbox: Mutex<Outbox>,
    wake: Notify,
    overflow: Notify,
}

struct Outbox {
    view: View,
    pending: VecDeque<ServerMessage>,
    own: Option<Level>,
    peer: Option<Level>,
    refresh: bool,
    closing: bool,
}

enum Heard {
    Parting(Parting),
    Nonsense,
}

impl PartialEq for Client {
    fn eq(&self, other: &Self) -> bool {
        self.shared.number == other.shared.number
    }
}

impl Eq for Client {}

impl std::fmt::Debug for Client {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "Client({})", self.shared.id)
    }
}

impl Client {
    pub(crate) fn new(number: u64, hello: Hello) -> Self {
        let feeds = hello.feeds.unwrap_or_default().into_iter().collect();
        Self {
            shared: Arc::new(Shared {
                number: ClientId(number),
                id: Uuid::new_v4().simple().to_string(),
                name: hello.client.name,
                attends: hello.attend.unwrap_or(false),
                outbox: Mutex::new(Outbox {
                    view: View::new(feeds),
                    pending: VecDeque::new(),
                    own: None,
                    peer: None,
                    refresh: false,
                    closing: false,
                }),
                wake: Notify::new(),
                overflow: Notify::new(),
            }),
        }
    }

    pub fn id(&self) -> &str {
        &self.shared.id
    }

    pub fn name(&self) -> &str {
        &self.shared.name
    }

    pub fn attends(&self) -> bool {
        self.shared.attends
    }

    pub fn watches(&self, feed: Feed) -> bool {
        self.outbox().view.feeds().contains(&feed)
    }

    pub fn post(&self, message: impl Into<ServerMessage>) {
        let mut outbox = self.outbox();
        if outbox.closing {
            return;
        }
        outbox.pending.push_back(message.into());
        if outbox.pending.len() > MOST_PENDING {
            self.shared.overflow.notify_one();
        }
        self.shared.wake.notify_one();
    }

    pub fn level(&self, channel: Channel, level: &Level) {
        let mut outbox = self.outbox();
        let feed = match channel {
            Channel::Own => Feed::LevelsSelf,
            Channel::Peer => Feed::LevelsPeer,
        };
        if !outbox.view.feeds().contains(&feed) {
            return;
        }
        match channel {
            Channel::Own => outbox.own = Some(level.clone()),
            Channel::Peer => outbox.peer = Some(level.clone()),
        }
        self.shared.wake.notify_one();
    }

    pub(crate) fn close(&self, reason: ClosingReason) {
        self.post(Closing { reason });
        self.outbox().closing = true;
    }

    fn outbox(&self) -> MutexGuard<'_, Outbox> {
        self.shared
            .outbox
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn look_again(&self, change: impl FnOnce(&mut View)) {
        let mut outbox = self.outbox();
        change(&mut outbox.view);
        outbox.refresh = true;
        self.shared.wake.notify_one();
    }

    fn take_state(&self, state: &State) -> Option<String> {
        let update = self.outbox().view.take(state)?;
        Some(to_line(&ServerMessage::State(update)))
    }

    fn take_levels(&self) -> Option<ServerMessage> {
        let mut outbox = self.outbox();
        let channels = LevelChannels {
            own: outbox.own.take(),
            peer: outbox.peer.take(),
        };
        (channels.own.is_some() || channels.peer.is_some()).then(|| Levels { channels }.into())
    }
}

pub(crate) async fn run<R, W>(
    host: &Arc<Inner>,
    client: Client,
    via: Via,
    lines: &mut Lines<R>,
    wire: &mut Wire<W>,
) where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let number = client.shared.number;
    host.attend(Event::Joined {
        client: number,
        via,
        attends: client.attends(),
    });
    host.clients().push(client.clone());
    host.notify(HostEvent::Joined(client.clone()));
    if *host.leaving.borrow() {
        client.close(ClosingReason::Stopping);
    }
    if tokio::time::timeout(FIRST_STATE, host.handler().prepare())
        .await
        .is_err()
    {
        log::warn!("[Lifecycle] client_state_late");
    }
    let parting = converse(host, &client, lines, wire).await;
    host.clients().retain(|other| *other != client);
    host.notify(HostEvent::Left(client));
    host.attend(Event::Left {
        client: number,
        parting,
    });
}

async fn converse<R, W>(
    host: &Inner,
    client: &Client,
    lines: &mut Lines<R>,
    wire: &mut Wire<W>,
) -> Parting
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let send = send(host, client, wire);
    tokio::pin!(send);
    let heard = tokio::select! {
        heard = receive(host, client, lines) => heard,
        _ = &mut send => Heard::Parting(Parting::Lost),
        () = client.shared.overflow.notified() => {
            log::warn!("[Lifecycle] client_slow");
            Heard::Parting(Parting::Lost)
        }
    };
    match heard {
        Heard::Parting(parting) => parting,
        Heard::Nonsense => {
            let _ = tokio::time::timeout(LAST_WORDS, send).await;
            let _ = tokio::time::timeout(LAST_WORDS, lines.finish_line()).await;
            Parting::Lost
        }
    }
}

async fn send<W: AsyncWrite + Unpin>(
    host: &Inner,
    client: &Client,
    wire: &mut Wire<W>,
) -> std::io::Result<()> {
    let welcome = Welcome::new(host.instance_id.as_str(), client.id());
    wire.send(to_line(&ServerMessage::from(welcome))).await?;
    let mut changes = host.state.changes();
    let mut stale = true;
    let mut next_state = Instant::now();
    loop {
        let pending = {
            let mut outbox = client.outbox();
            stale |= std::mem::take(&mut outbox.refresh);
            std::mem::take(&mut outbox.pending)
        };
        if !pending.is_empty() || (stale && Instant::now() >= next_state) {
            changes.mark_unchanged();
            stale = false;
            if let Some(state) = client.take_state(&host.state) {
                wire.send(state).await?;
                next_state = Instant::now() + STATE_INTERVAL;
            }
        }
        for message in pending {
            wire.send(to_line(&message)).await?;
            if matches!(message, ServerMessage::Closing(_)) {
                return Ok(());
            }
        }
        if let Some(levels) = client.take_levels() {
            wire.send(to_line(&levels)).await?;
        }
        tokio::select! {
            () = client.shared.wake.notified() => {}
            Ok(()) = changes.changed(), if !stale => stale = true,
            () = tokio::time::sleep_until(next_state), if stale => {}
        }
    }
}

async fn receive<R: AsyncRead + Unpin>(
    host: &Inner,
    client: &Client,
    lines: &mut Lines<R>,
) -> Heard {
    loop {
        let line = match lines.next(MAX_CLIENT_MESSAGE_BYTES).await {
            Line::Text(line) => line,
            Line::End => return Heard::Parting(Parting::Lost),
            Line::TooLong => {
                client.post(ProtocolError::new(ProtocolErrorCode::MessageTooLarge));
                client.close(ClosingReason::ProtocolError);
                return Heard::Nonsense;
            }
        };
        match decode_client_message(line) {
            Err(rejected) => client.post(rejected),
            Ok(ClientMessage::Bye(_)) => return Heard::Parting(Parting::Farewell),
            Ok(ClientMessage::Sync(_)) => {
                client.look_again(View::reset);
            }
            Ok(ClientMessage::Watch(watch)) => {
                let feeds: BTreeSet<_> = watch.feeds.into_iter().collect();
                client.look_again(|view| view.watch(feeds));
                host.notify(HostEvent::FeedsChanged(client.clone()));
            }
            Ok(ClientMessage::Command(command)) => {
                host.notify(HostEvent::Command {
                    client: client.clone(),
                    command,
                });
            }
            Ok(ClientMessage::Cancel(cancel)) => {
                host.notify(HostEvent::Cancel {
                    client: client.clone(),
                    id: cancel.id,
                });
            }
            Ok(ClientMessage::Hello(_)) => {}
        }
    }
}
