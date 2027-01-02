use std::time::Duration;

use peeroxide::KeyPair;
use peeroxide_dht::crypto::hash;
use peeroxide_dht::hyperdht::HyperDhtHandle;
use peeroxide_dht::messages::Ipv4Peer;
use tokio::task::JoinSet;
use tokio::time::sleep;

const PING_EVERY: Duration = Duration::from_secs(3);
const ROUNDS: u32 = 100;
const ALL_EVERY: u32 = 8;

pub async fn stay_reachable(dht: HyperDhtHandle, keys: KeyPair, reachable: impl FnOnce()) {
    let own = hash(&keys.public_key);
    let mut reachable = Some(reachable);
    loop {
        let announced = dht.announce(own, &keys, &[]).await;
        if !dht.current_relays().is_empty()
            && let Some(reachable) = reachable.take()
        {
            reachable();
        }
        let holders = announced.map_or(Vec::new(), |announced| announced.closest_nodes);
        for round in 1..=ROUNDS {
            sleep(PING_EVERY).await;
            if round % ALL_EVERY == 0 {
                ping(&dht, holders.iter().map(|holder| (holder.clone(), None))).await;
            }
            let relays = dht.current_relays();
            let asked = relays.len();
            let relays = relays
                .into_iter()
                .map(|relay| (relay.relay_address, Some(relay.peer_address)));
            if asked == 0 || ping(&dht, relays).await < asked {
                break;
            }
        }
    }
}

async fn ping(
    dht: &HyperDhtHandle,
    nodes: impl Iterator<Item = (Ipv4Peer, Option<Ipv4Peer>)>,
) -> usize {
    let mut pings = JoinSet::new();
    for (node, seen) in nodes {
        let dht = dht.dht().clone();
        pings.spawn(async move {
            let answer = dht.ping(&node.host, node.port).await;
            answer.is_ok_and(|answer| seen.is_none() || answer.to.is_none() || answer.to == seen)
        });
    }
    let answers = pings.join_all().await;
    answers.into_iter().filter(|holds| *holds).count()
}
