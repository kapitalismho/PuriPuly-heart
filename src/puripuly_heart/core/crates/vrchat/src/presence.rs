use std::collections::BTreeSet;
use std::ffi::c_void;
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::time::Duration;

use tokio::sync::{mpsc, watch};
use tokio::time::timeout;
use windows::Win32::Foundation::{
    CloseHandle, ERROR_INSUFFICIENT_BUFFER, ERROR_NO_MORE_FILES, HANDLE, NO_ERROR,
};
use windows::Win32::NetworkManagement::IpHelper::{
    GetExtendedUdpTable, MIB_UDP6ROW_OWNER_PID, MIB_UDPROW_OWNER_PID, UDP_TABLE_OWNER_PID,
};
use windows::Win32::Networking::WinSock::{ADDRESS_FAMILY, AF_INET, AF_INET6};
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
};

use crate::owner::VrchatEvent;
use crate::status::ListenerStatus;

pub const VRCHAT_PROCESS: &str = "vrchat.exe";
const PROBE_INTERVAL: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Presence {
    pub vrchat_running: Option<bool>,
    pub listener: ListenerStatus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Binding {
    address: IpAddr,
    port: u16,
    process: u32,
}

struct Snapshot(HANDLE);

impl Drop for Snapshot {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

pub fn running(program: &str) -> windows::core::Result<BTreeSet<u32>> {
    let snapshot = Snapshot(unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)? });
    let mut entry = PROCESSENTRY32W {
        dwSize: size_of::<PROCESSENTRY32W>() as u32,
        ..PROCESSENTRY32W::default()
    };
    let mut found = BTreeSet::new();
    let mut step = unsafe { Process32FirstW(snapshot.0, &mut entry) };
    while step.is_ok() {
        let end = entry.szExeFile.iter().position(|unit| *unit == 0);
        let name = String::from_utf16_lossy(&entry.szExeFile[..end.unwrap_or_default()]);
        if name.eq_ignore_ascii_case(program) {
            found.insert(entry.th32ProcessID);
        }
        step = unsafe { Process32NextW(snapshot.0, &mut entry) };
    }
    match step {
        Err(error) if error.code() != ERROR_NO_MORE_FILES.to_hresult() => Err(error),
        _ => Ok(found),
    }
}

fn udp_table(family: ADDRESS_FAMILY) -> io::Result<Vec<u32>> {
    let mut buffer: Vec<u32> = Vec::new();
    let mut size = 0;
    loop {
        let table = (!buffer.is_empty()).then(|| buffer.as_mut_ptr().cast::<c_void>());
        let result = unsafe {
            GetExtendedUdpTable(
                table,
                &mut size,
                false,
                u32::from(family.0),
                UDP_TABLE_OWNER_PID,
                0,
            )
        };
        if result == NO_ERROR.0 {
            return Ok(buffer);
        }
        if result != ERROR_INSUFFICIENT_BUFFER.0 {
            return Err(io::Error::from_raw_os_error(result as i32));
        }
        buffer.resize((size as usize).div_ceil(size_of::<u32>()) + 64, 0);
        size = (buffer.len() * size_of::<u32>()) as u32;
    }
}

fn rows<const WORDS: usize>(table: &[u32]) -> impl Iterator<Item = &[u32; WORDS]> {
    let (count, rows) = table
        .split_first()
        .map_or((0, table), |(count, rows)| (*count, rows));
    rows.as_chunks().0.iter().take(count as usize)
}

fn udp_bindings() -> io::Result<Vec<Binding>> {
    const V4: usize = size_of::<MIB_UDPROW_OWNER_PID>() / size_of::<u32>();
    const V6: usize = size_of::<MIB_UDP6ROW_OWNER_PID>() / size_of::<u32>();
    let local_port = |word: u32| u16::from_be(word as u16);
    let v4 = udp_table(AF_INET)?;
    let v6 = udp_table(AF_INET6)?;
    Ok(rows::<V4>(&v4)
        .map(|[address, port, process]| Binding {
            address: Ipv4Addr::from(address.to_ne_bytes()).into(),
            port: local_port(*port),
            process: *process,
        })
        .chain(rows::<V6>(&v6).map(|[a, b, c, d, _, port, process]| {
            Binding {
                address: Ipv6Addr::from_bits(
                    [a, b, c, d]
                        .into_iter()
                        .fold(0, |bits, word| bits << 32 | u128::from(u32::from_be(*word))),
                )
                .into(),
                port: local_port(*port),
                process: *process,
            }
        }))
        .collect())
}

fn listener(
    bindings: &[Binding],
    vrchat: &BTreeSet<u32>,
    destination: Ipv4Addr,
    port: u16,
) -> ListenerStatus {
    let mut status = ListenerStatus::NotListening;
    for binding in bindings.iter().filter(|binding| binding.port == port) {
        let reachable = binding.address == IpAddr::from(destination)
            || binding.address == IpAddr::from(Ipv4Addr::UNSPECIFIED);
        if reachable && vrchat.contains(&binding.process) {
            return ListenerStatus::Matched;
        }
        if binding.address == IpAddr::from(Ipv6Addr::UNSPECIFIED)
            || reachable && binding.process == 0
        {
            status = ListenerStatus::Unknown;
        } else if reachable && status == ListenerStatus::NotListening {
            status = ListenerStatus::OtherProcess;
        }
    }
    status
}

pub fn probe(host: IpAddr, port: u16) -> Presence {
    let IpAddr::V4(host) = host else {
        return Presence {
            vrchat_running: None,
            listener: ListenerStatus::Unknown,
        };
    };
    if !host.is_loopback() {
        return Presence {
            vrchat_running: None,
            listener: ListenerStatus::NotApplicable,
        };
    }
    let Ok(vrchat) = running(VRCHAT_PROCESS) else {
        return Presence {
            vrchat_running: None,
            listener: ListenerStatus::Unknown,
        };
    };
    if vrchat.is_empty() {
        return Presence {
            vrchat_running: Some(false),
            listener: ListenerStatus::VrchatNotRunning,
        };
    }
    let listener = udp_bindings().map_or(ListenerStatus::Unknown, |bindings| {
        listener(&bindings, &vrchat, host, port)
    });
    Presence {
        vrchat_running: Some(true),
        listener,
    }
}

pub async fn observe(host: IpAddr, port: u16) -> Presence {
    tokio::task::spawn_blocking(move || probe(host, port))
        .await
        .unwrap_or(Presence {
            vrchat_running: None,
            listener: ListenerStatus::Unknown,
        })
}

pub async fn watch(
    target: watch::Receiver<Option<(IpAddr, u16)>>,
    events: mpsc::UnboundedSender<VrchatEvent>,
) {
    watch_with(target, events, observe).await;
}

async fn watch_with<F: Future<Output = Presence>>(
    mut target: watch::Receiver<Option<(IpAddr, u16)>>,
    events: mpsc::UnboundedSender<VrchatEvent>,
    observe: impl Fn(IpAddr, u16) -> F,
) {
    let mut shown = false;
    loop {
        let watched = *target.borrow_and_update();
        let deaf = match watched {
            Some((host, port)) => matches!(
                observe(host, port).await.listener,
                ListenerStatus::NotListening | ListenerStatus::OtherProcess
            ),
            None => false,
        };
        if !target.has_changed().unwrap_or(false) && deaf != shown {
            shown = deaf;
            let _ = events.send(VrchatEvent::OscDisabled(shown));
        }
        match timeout(PROBE_INTERVAL, target.changed()).await {
            Ok(Ok(())) if shown => {
                shown = false;
                let _ = events.send(VrchatEvent::OscDisabled(false));
            }
            Ok(Err(_)) => return,
            Ok(Ok(())) | Err(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_who_listens_on_a_port() -> io::Result<()> {
        let socket = std::net::UdpSocket::bind((Ipv4Addr::LOCALHOST, 0))?;
        let port = socket.local_addr()?.port();
        let bindings = udp_bindings()?;
        let us = BTreeSet::from([std::process::id()]);
        let status = |processes: &BTreeSet<u32>, port| {
            listener(&bindings, processes, Ipv4Addr::LOCALHOST, port)
        };
        assert_eq!(status(&us, port), ListenerStatus::Matched);
        assert_eq!(status(&BTreeSet::new(), port), ListenerStatus::OtherProcess);
        assert_eq!(status(&us, 0), ListenerStatus::NotListening);
        Ok(())
    }

    #[tokio::test]
    async fn a_result_counts_only_for_the_connection_it_was_asked_for() {
        const DEAF: u16 = 1;
        const SLOW_AND_DEAF: u16 = 2;
        const HEARING: u16 = 3;
        let connection = |port| Some((IpAddr::from(Ipv4Addr::LOCALHOST), port));
        let (target, targets) = watch::channel(connection(DEAF));
        let (sender, mut events) = mpsc::unbounded_channel();
        let (asked, mut asks) = mpsc::unbounded_channel();
        let late = std::sync::Arc::new(tokio::sync::Notify::new());
        let released = late.clone();
        let probe = move |_, port| {
            let (asked, late) = (asked.clone(), late.clone());
            async move {
                let _ = asked.send(port);
                if port == SLOW_AND_DEAF {
                    late.notified().await;
                }
                Presence {
                    vrchat_running: Some(true),
                    listener: if port == HEARING {
                        ListenerStatus::Matched
                    } else {
                        ListenerStatus::NotListening
                    },
                }
            }
        };
        let watching = tokio::spawn(watch_with(targets, sender, probe));
        assert_eq!(asks.recv().await, Some(DEAF));
        let shown = events.recv().await;
        assert!(matches!(shown, Some(VrchatEvent::OscDisabled(true))));

        target.send_replace(connection(SLOW_AND_DEAF));
        let cleared = events.recv().await;
        assert!(matches!(cleared, Some(VrchatEvent::OscDisabled(false))));
        assert_eq!(asks.recv().await, Some(SLOW_AND_DEAF));
        target.send_replace(connection(HEARING));
        released.notify_one();
        assert_eq!(asks.recv().await, Some(HEARING));
        drop(target);
        watching.await.unwrap();
        assert!(events.try_recv().is_err());
    }
}
