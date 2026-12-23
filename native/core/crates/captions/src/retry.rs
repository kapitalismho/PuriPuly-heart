use puripuly_base::{Channel, TurnId};

use crate::stage::Block;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Episode {
    Stream,
    Final,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Retry {
    pub own: u64,
    pub own_scene: Option<Episode>,
    pub peer: u64,
    pub peer_turn: Option<(TurnId, Episode)>,
}

impl Retry {
    pub fn follow(&mut self, before: &[Block], after: &[Block]) {
        let own = drawn(after, Channel::Own);
        if after.is_empty() {
            self.own_scene = None;
        } else if !same(&drawn(before, Channel::Own), &own) {
            self.own += 1;
            self.own_scene = Some(if own.iter().any(|block| block.live) {
                Episode::Stream
            } else {
                Episode::Final
            });
        }

        let earlier = drawn(before, Channel::Peer);
        let peer = drawn(after, Channel::Peer);
        let target = peer
            .iter()
            .rev()
            .find(|block| !earlier.iter().any(|earlier| earlier.looks_like(block)))
            .or_else(|| {
                let kept = self
                    .peer_turn
                    .is_some_and(|(turn, _)| peer.iter().any(|block| block.turn == turn));
                if kept { None } else { peer.last() }
            });
        if let Some(block) = target {
            self.peer += 1;
            self.peer_turn = Some((
                block.turn,
                if block.live {
                    Episode::Stream
                } else {
                    Episode::Final
                },
            ));
        } else if peer.is_empty() {
            self.peer_turn = None;
        }
    }
}

fn drawn(blocks: &[Block], channel: Channel) -> Vec<&Block> {
    blocks
        .iter()
        .filter(|block| block.channel == channel && !block.primary.text.is_empty())
        .collect()
}

fn same(before: &[&Block], after: &[&Block]) -> bool {
    before.len() == after.len()
        && before
            .iter()
            .zip(after)
            .all(|(before, after)| before.looks_like(after))
}
