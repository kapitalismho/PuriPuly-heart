use puripuly_base::Time;

use crate::wire::Frame;

const SILENT_MS: u64 = 2_500;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Silence {
    beats_from: Option<u64>,
    ends: Option<Time>,
}

impl Silence {
    pub fn said(&mut self, body: &[u8]) {
        match Frame::read(body) {
            Some(Frame::Withdraw { .. } | Frame::Challenge(_)) => *self = Self::default(),
            Some(Frame::State { generation, .. }) => {
                self.beats_from.get_or_insert(generation);
            }
            _ => {}
        }
    }

    pub fn heard(&mut self, now: Time, body: &[u8]) {
        let beats = match Frame::read(body) {
            Some(Frame::Withdraw { .. } | Frame::Challenge(_)) => false,
            Some(Frame::Heartbeat { generation }) => {
                self.ends.is_some() || self.beats_from.is_some_and(|from| generation >= from)
            }
            _ => self.ends.is_some(),
        };
        self.ends = beats.then(|| now.after(SILENT_MS));
    }

    pub fn ends(&self) -> Option<Time> {
        self.ends
    }
}
