use crate::basic_scroll::{Geometry, SCALE};
use crate::readings::CaptionReadings;

pub(crate) const SLOT_COUNT: usize = 2;

#[derive(Debug, Clone, PartialEq)]
pub struct OverlayPresentationCalibration {
    pub anchor: String,
    pub offset_x: f32,
    pub offset_y: f32,
    pub distance: f32,
    pub text_scale: f32,
    pub background_alpha: f32,
}

impl Default for OverlayPresentationCalibration {
    fn default() -> Self {
        Self {
            anchor: "head_locked".to_string(),
            offset_x: 0.0,
            offset_y: 0.0,
            distance: 1.1,
            text_scale: 1.0,
            background_alpha: 0.24,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OverlayPresentationBlockVariant {
    ActiveSelf,
    // Reserved compatibility/fallback variant. Normal product peer rows become
    // primary-visible through translated finalized blocks, not source-only
    // active_peer rows.
    ActivePeer,
    #[default]
    Finalized,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OverlayPresentationBlock {
    pub id: String,
    pub occupant_key: String,
    pub appearance_seq: u64,
    pub channel: String,
    pub block_variant: OverlayPresentationBlockVariant,
    pub primary_text: String,
    pub secondary_text: String,
    pub secondary_enabled: bool,
    pub peer_primary_is_source: bool,
    pub primary_language: Option<String>,
    pub secondary_language: Option<String>,
    pub readings: CaptionReadings,
    pub publication_scope: Option<String>,
    pub publication_generation: Option<u64>,
    pub publication_order: Option<u64>,
    pub publication_index: Option<u64>,
    pub speaker_style: Option<String>,
    pub fade_deadline: Option<tokio::time::Instant>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct NativeFreshRenderGenerations {
    pub self_generation: Option<u64>,
    pub peer: Option<u64>,
    pub self_target: Option<String>,
    pub peer_target: Option<String>,
    pub quiet_tail_episodes: Option<NativeQuietTailEpisodes>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeQuietTailPhase {
    Stream,
    Final,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeQuietTailEpisode {
    pub phase: NativeQuietTailPhase,
    pub generation: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NativeQuietTailEpisodes {
    pub self_episode: Option<NativeQuietTailEpisode>,
    pub peer: Option<NativeQuietTailEpisode>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemanticRetirementFrontier {
    pub scope: String,
    pub generation: u64,
    pub order: u64,
    pub index: u64,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct OverlayPresentationSnapshot {
    pub revision: u64,
    pub calibration: OverlayPresentationCalibration,
    pub blocks: Vec<OverlayPresentationBlock>,
    pub native_fresh_render_generations: Option<NativeFreshRenderGenerations>,
    pub semantic_retirement_frontiers: Vec<SemanticRetirementFrontier>,
    pub speaker_divider: bool,
    pub lower_slot: bool,
}

pub type OverlayCalibration = OverlayPresentationCalibration;
pub type OverlayStateSnapshot = OverlayPresentationSnapshot;

#[derive(Debug, Clone, PartialEq)]
pub struct OverlaySlot {
    pub slot_index: usize,
    pub anchor_top_px: f32,
    pub id: String,
    pub occupant_key: String,
    pub appearance_seq: u64,
    pub channel: String,
    pub block_variant: OverlayPresentationBlockVariant,
    pub primary_text: String,
    pub secondary_text: String,
    pub secondary_enabled: bool,
    pub primary_language: Option<String>,
    pub secondary_language: Option<String>,
    pub readings: CaptionReadings,
    pub speaker_style: Option<String>,
    pub slot_entry_order: u64,
}

impl OverlaySlot {
    fn from_block(
        block: &OverlayPresentationBlock,
        slot_index: usize,
        slot_entry_order: u64,
    ) -> Self {
        Self {
            slot_index,
            anchor_top_px: 0.0,
            id: block.id.clone(),
            occupant_key: block.occupant_key.clone(),
            appearance_seq: block.appearance_seq,
            channel: block.channel.clone(),
            block_variant: block.block_variant,
            primary_text: block.primary_text.clone(),
            secondary_text: block.secondary_text.clone(),
            secondary_enabled: block.secondary_enabled,
            primary_language: block.primary_language.clone(),
            secondary_language: block.secondary_language.clone(),
            readings: block.readings.clone(),
            speaker_style: block.speaker_style.clone(),
            slot_entry_order,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct OverlayScene {
    slots: [Option<OverlaySlot>; SLOT_COUNT],
    next_slot_entry_order: u64,
}

impl OverlayScene {
    pub fn slots(&self) -> &[Option<OverlaySlot>; SLOT_COUNT] {
        &self.slots
    }

    pub fn slots_mut(&mut self) -> &mut [Option<OverlaySlot>; SLOT_COUNT] {
        &mut self.slots
    }

    fn apply_snapshot(&mut self, snapshot: &OverlayPresentationSnapshot) -> bool {
        let mut visible = snapshot.blocks.iter().filter(|b| {
            crate::renderer::has_drawable_caption_text(
                &b.primary_text,
                &b.secondary_text,
                b.secondary_enabled,
            )
        });
        let mut ordered = [visible.next(), visible.next()];
        debug_assert!(visible.next().is_none(), "presenter must cap visible blocks to two");
        let swap = match ordered {
            [Some(a), Some(b)] => {
                (a.appearance_seq, &a.occupant_key) > (b.appearance_seq, &b.occupant_key)
            }
            [Some(_), None] => snapshot.lower_slot,
            _ => false,
        };
        if swap {
            ordered.swap(0, 1);
        }
        let mut next = std::array::from_fn(|index| {
            let block = ordered[index]?;
            let existing = self.slots.iter().flatten().find(|slot| {
                slot.channel == block.channel
                    && slot.appearance_seq == block.appearance_seq
                    && slot.occupant_key == block.occupant_key
            });
            let entry_order = existing.map_or_else(
                || {
                    let order = self.next_slot_entry_order;
                    self.next_slot_entry_order += 1;
                    order
                },
                |slot| slot.slot_entry_order,
            );
            Some(OverlaySlot::from_block(block, index, entry_order))
        });
        let geometry = Geometry::new(snapshot.calibration.text_scale);
        for slot in next.iter_mut().flatten() {
            let eligible = slot.readings.eligible(&slot.primary_text, slot.secondary_enabled);
            slot.anchor_top_px = geometry.effective_anchor(slot.slot_index, eligible) as f32 / SCALE;
        }
        let changed = self.slots != next;
        self.slots = next;
        changed
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct OverlayState {
    snapshot: OverlayPresentationSnapshot,
    scene: OverlayScene,
}

impl OverlayState {
    pub fn seed_snapshot(&mut self, snapshot: &OverlayPresentationSnapshot) -> bool {
        let scene_changed = self.scene.apply_snapshot(snapshot);
        let visual_changed = self.snapshot.calibration != snapshot.calibration
            || self.snapshot.speaker_divider != snapshot.speaker_divider
            || scene_changed;
        self.snapshot = snapshot.clone();
        visual_changed
    }

    pub fn apply_snapshot(&mut self, snapshot: &OverlayPresentationSnapshot) -> bool {
        if snapshot.revision <= self.snapshot.revision {
            return false;
        }

        let scene_changed = self.scene.apply_snapshot(snapshot);
        let visual_changed = self.snapshot.calibration != snapshot.calibration
            || self.snapshot.speaker_divider != snapshot.speaker_divider
            || scene_changed;
        self.snapshot = snapshot.clone();
        visual_changed
    }

    pub fn snapshot(&self) -> &OverlayPresentationSnapshot {
        &self.snapshot
    }

    pub fn calibration(&self) -> &OverlayPresentationCalibration {
        &self.snapshot.calibration
    }

    pub fn blocks(&self) -> &[OverlayPresentationBlock] {
        &self.snapshot.blocks
    }

    pub fn native_fresh_render_generations(&self) -> Option<&NativeFreshRenderGenerations> {
        self.snapshot.native_fresh_render_generations.as_ref()
    }

    pub fn scene(&self) -> &OverlayScene {
        &self.scene
    }

    pub fn speaker_divider(&self) -> bool {
        self.snapshot.speaker_divider && self.scene.slots.iter().all(Option::is_some)
    }
}

#[cfg(test)]
mod tests {
    use super::{NativeFreshRenderGenerations, OverlayPresentationSnapshot, OverlayState};

    #[test]
    fn a_newer_refresh_request_alone_is_not_a_visual_change() {
        let asked = |revision, own, peer| OverlayPresentationSnapshot {
            revision,
            native_fresh_render_generations: Some(NativeFreshRenderGenerations {
                self_generation: Some(own),
                peer,
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut state = OverlayState::default();
        let second = asked(2, 2, Some(1));
        assert!(!state.apply_snapshot(&asked(1, 1, None)));
        assert!(!state.apply_snapshot(&second));
        assert_eq!(
            state.native_fresh_render_generations(),
            second.native_fresh_render_generations.as_ref()
        );
    }
}
