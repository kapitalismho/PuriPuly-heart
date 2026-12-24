use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use tokio::net::UdpSocket;

pub const FORGETS: Duration = Duration::from_secs(5);
pub const NODES: IpAddr = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));
const OUTSIDE: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);

#[derive(Default)]
struct Known {
    outside: HashMap<SocketAddr, Arc<UdpSocket>>,
    wrote: HashMap<(SocketAddr, SocketAddr), Instant>,
    unplugged: bool,
}

#[derive(Clone, Default)]
pub struct Router(Arc<Mutex<Known>>);

impl Router {
    pub async fn add_node(&self) -> u16 {
        loop {
            let socket = UdpSocket::bind((OUTSIDE, 0)).await.expect("a free port");
            let port = socket.local_addr().expect("a bound port").port();
            if UdpSocket::bind((NODES, port)).await.is_ok() {
                self.carry(SocketAddr::new(NODES, port), socket);
                return port;
            }
        }
    }

    pub fn unplug(&self, unplugged: bool) {
        self.with(|known| known.unplugged = unplugged);
    }

    pub fn helpers(&self) -> HashSet<SocketAddr> {
        self.with(|known| {
            let inside = known.outside.keys().copied();
            inside.filter(|inside| inside.ip() != NODES).collect()
        })
    }

    fn with<T>(&self, change: impl FnOnce(&mut Known) -> T) -> T {
        change(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }

    fn carry(&self, inside: SocketAddr, socket: UdpSocket) -> Arc<UdpSocket> {
        let socket = Arc::new(socket);
        self.with(|known| known.outside.insert(inside, socket.clone()));
        tokio::spawn(self.clone().run(inside, socket.clone()));
        socket
    }

    async fn run(self, inside: SocketAddr, socket: Arc<UdpSocket>) {
        let own = socket.local_addr().expect("a bound port");
        let mut packet = vec![0; 65_536];
        loop {
            let Ok((length, source)) = socket.recv_from(&mut packet).await else {
                continue;
            };
            let known = self.with(|known| known.outside.get(&source).cloned());
            let sender = match known {
                Some(sender) => sender,
                None => {
                    let sender = UdpSocket::bind((OUTSIDE, 0)).await.expect("a free port");
                    self.carry(source, sender)
                }
            };
            let from = sender.local_addr().expect("a bound port");
            if self.lets_through(source, from, inside, own) {
                let _ = sender.send_to(&packet[..length], inside).await;
            }
        }
    }

    fn lets_through(
        &self,
        source: SocketAddr,
        from: SocketAddr,
        inside: SocketAddr,
        own: SocketAddr,
    ) -> bool {
        self.with(|known| match (source.ip() == NODES, inside.ip() == NODES) {
            (true, false) => {
                let wrote = known.wrote.get(&(inside, from));
                !known.unplugged && wrote.is_some_and(|wrote| wrote.elapsed() < FORGETS)
            }
            (false, true) => {
                known.wrote.insert((source, own), Instant::now());
                !known.unplugged
            }
            _ => true,
        })
    }
}
