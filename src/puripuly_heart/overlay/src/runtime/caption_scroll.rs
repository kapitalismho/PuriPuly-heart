use tokio::time::Instant;

use super::PresentationRuntime;
use crate::renderer::CaptionChannel;
use crate::state::OverlayState;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct LiveTurns {
    pub expired: [bool; 2],
    pub deadlines: [Option<Instant>; 2],
}

impl LiveTurns {
    pub fn from_state(state: &OverlayState, now: Instant) -> Self {
        let mut turns = Self::default();
        let mut live = turns.deadlines.iter_mut();
        for slot in state.scene().slots().iter().flatten() {
            let deadline = state.blocks().iter().find(|b| {
                b.appearance_seq == slot.appearance_seq
                    && b.channel == slot.channel
                    && b.occupant_key == slot.occupant_key
            }).and_then(|b| b.fade_deadline);
            if deadline.is_some_and(|end| end <= now) {
                turns.expired[slot.slot_index] = true;
            } else {
                *live.next().unwrap() = deadline;
            }
        }
        turns
    }

    pub fn next_expiry(self) -> Option<Instant> {
        self.deadlines.into_iter().flatten().min()
    }
}

impl PresentationRuntime {
    pub(super) fn reconcile_scroll(&mut self, mut visual_changed: bool, recalibrated: bool) -> bool {
        let Some(scene) = &mut self.scroll else {
            self.retained_frame = None;
            return visual_changed;
        };
        if !visual_changed {
            if let Some(prepared) = &mut self.prepared_scroll {
                let turns = LiveTurns::from_state(&self.state, Instant::now());
                visual_changed = prepared.turns.expired != turns.expired;
                prepared.turns = turns;
            }
        }
        if visual_changed {
            self.prepared_scroll = None;
        }
        let slots = self.state.scene().slots();
        if recalibrated || slots.iter().all(Option::is_none) {
            scene.cancel_motion();
        } else if let Some(prepared) = &self.prepared_scroll {
            scene.set_expirations(prepared.turns.deadlines);
        } else {
            scene.retire_missing(|channel, key, appearance| {
                slots.iter().flatten().any(|b| {
                    (channel == Some(CaptionChannel::PeerChannel)) == (b.channel == "peer")
                        && key == b.occupant_key
                        && appearance == b.appearance_seq
                })
            });
        }
        visual_changed
    }
}
