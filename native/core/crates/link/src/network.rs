use std::collections::BTreeSet;
use std::net::IpAddr;
use std::time::{Duration, Instant, SystemTime};

use tokio::sync::mpsc::UnboundedSender;
use tokio::task::spawn_blocking;
use tokio::time::sleep;

const SAMPLE_EVERY: Duration = Duration::from_secs(2);
const GAP: Duration = Duration::from_secs(3);

pub type Addresses = BTreeSet<(String, IpAddr)>;

pub fn addresses() -> Option<Addresses> {
    let interfaces = if_addrs::get_if_addrs().ok()?;
    let up = interfaces
        .into_iter()
        .filter(if_addrs::Interface::is_oper_up);
    Some(
        up.map(|interface| (interface.adapter_name.clone(), interface.ip()))
            .collect(),
    )
}

pub async fn tell_changes(addresses: fn() -> Option<Addresses>, changed: UnboundedSender<()>) {
    let mut known = None;
    while !changed.is_closed() {
        let now = spawn_blocking(addresses).await.ok().flatten();
        if known.is_some() && now != known && changed.send(()).is_err() {
            return;
        }
        known = now;
        sleep(SAMPLE_EVERY).await;
    }
}

pub struct Pulse {
    instant: Instant,
    wall: SystemTime,
}

impl Pulse {
    pub fn now() -> Self {
        Self {
            instant: Instant::now(),
            wall: SystemTime::now(),
        }
    }

    pub fn missed(&self) -> bool {
        let wall = self.wall.elapsed().unwrap_or_default();
        self.instant.elapsed().max(wall) >= GAP
    }
}
