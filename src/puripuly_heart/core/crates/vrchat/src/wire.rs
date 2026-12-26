use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};

use rosc::{OscMessage, OscPacket, OscType, decoder, encoder};

use crate::chatbox::ChatboxSettings;
use crate::parameters::{AVATAR_CHANGE_ADDRESS, Control, MUTE_ADDRESS, Parameter, Value};

const TYPING_ADDRESS: &str = "/chatbox/typing";
pub const MAX_PACKET_BYTES: usize = 4_096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Incoming {
    Muted(bool),
    AvatarChanged,
    Control(Control),
    Unreadable(Parameter),
}

fn packet(address: String, arguments: Vec<OscType>) -> io::Result<Vec<u8>> {
    encoder::encode(&OscPacket::Message(OscMessage {
        addr: address,
        args: arguments,
    }))
    .map_err(|_| io::ErrorKind::InvalidData.into())
}

pub fn chatbox_packet(settings: &ChatboxSettings, text: &str) -> io::Result<Vec<u8>> {
    packet(
        settings.address.clone(),
        vec![text.into(), settings.send.into(), settings.clear.into()],
    )
}

pub fn typing_packet(typing: bool) -> io::Result<Vec<u8>> {
    packet(TYPING_ADDRESS.to_owned(), vec![typing.into()])
}

pub fn parameter_packet(parameter: Parameter, value: Value) -> io::Result<Vec<u8>> {
    let value = match value {
        Value::Bool(value) => value.into(),
        Value::Int(value) => value.into(),
    };
    packet(parameter.address(), vec![value])
}

pub fn incoming(bytes: &[u8]) -> Vec<Incoming> {
    let mut found = Vec::new();
    if let Ok((_, packet)) = decoder::decode_udp(bytes) {
        read(packet, &mut found);
    }
    found
}

fn read(packet: OscPacket, found: &mut Vec<Incoming>) {
    match packet {
        OscPacket::Message(message) => found.extend(read_message(&message)),
        OscPacket::Bundle(bundle) => {
            bundle
                .content
                .into_iter()
                .for_each(|packet| read(packet, found));
        }
    }
}

fn read_message(message: &OscMessage) -> Option<Incoming> {
    match message.addr.as_str() {
        MUTE_ADDRESS => match message.args.first()? {
            OscType::Bool(muted) => Some(Incoming::Muted(*muted)),
            OscType::Int(muted) => Some(Incoming::Muted(*muted != 0)),
            OscType::Float(muted) => Some(Incoming::Muted(*muted != 0.0)),
            _ => None,
        },
        AVATAR_CHANGE_ADDRESS => Some(Incoming::AvatarChanged),
        address => {
            let parameter = Parameter::from_address(address)?;
            let value = match message.args.as_slice() {
                [OscType::Bool(value)] => Some(Value::Bool(*value)),
                [OscType::Int(value)] => Some(Value::Int(*value)),
                _ => None,
            };
            Some(
                value
                    .and_then(|value| Control::new(parameter, value))
                    .map_or(Incoming::Unreadable(parameter), Incoming::Control),
            )
        }
    }
}

pub struct Sender {
    socket: UdpSocket,
    destination: Option<SocketAddr>,
}

impl Sender {
    pub fn new() -> io::Result<Self> {
        let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
        socket.set_nonblocking(true)?;
        Ok(Self {
            socket,
            destination: None,
        })
    }

    pub fn aim(&mut self, address: Option<IpAddr>, port: u16) {
        self.destination = address.map(|address| SocketAddr::new(address, port));
    }

    pub fn send(&self, packet: io::Result<Vec<u8>>) -> io::Result<()> {
        let destination = self.destination.ok_or(io::ErrorKind::AddrNotAvailable)?;
        self.socket.send_to(&packet?, destination).map(drop)
    }
}
