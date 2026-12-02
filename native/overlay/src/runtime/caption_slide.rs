use std::ffi::OsStr;
use std::time::Duration;

use tokio::time::Instant;

use crate::state::{OverlayPresentationBlockVariant, OverlaySlot, OverlayState, SLOT_COUNT};

const DURATION: Duration = Duration::from_millis(200);
const CADENCE: Duration = Duration::from_millis(20);

pub(super) fn enabled_from_env() -> bool {
    enabled(std::env::var_os("PURIPULY_CAPTION_MOTION").as_deref())
}

fn enabled(value: Option<&OsStr>) -> bool {
    value == Some(OsStr::new("slide"))
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct CaptionSlide {
    displayed: [Option<DisplayedMain>; SLOT_COUNT],
    next_sample: Option<Instant>,
}

#[derive(Debug, Clone, PartialEq)]
struct DisplayedMain {
    occupant: u64,
    source_text: Option<String>,
    shown_translation: bool,
    started_at: Option<Instant>,
}

#[derive(Clone, Copy)]
pub(super) struct SlideSample<'a> {
    occupant: u64,
    source_text: Option<&'a str>,
    shown_translation: bool,
    started_at: Option<Instant>,
}

impl SlideSample<'_> {
    pub(super) fn remaining(self, now: Instant) -> f32 {
        self.started_at.map_or(0.0, |start| {
            let progress = now.duration_since(start).as_secs_f32() / DURATION.as_secs_f32();
            (1.0 - progress).powi(3)
        })
    }
}

fn main_text(slot: &OverlaySlot) -> Option<&str> {
    let primary = slot.primary_text.trim();
    if !primary.is_empty() {
        Some(primary)
    } else {
        let secondary = slot.secondary_text.trim();
        (slot.secondary_enabled && !secondary.is_empty()).then_some(secondary)
    }
}

fn main_is_translation(state: &OverlayState, slot: &OverlaySlot) -> bool {
    slot.channel == "peer"
        && slot.block_variant == OverlayPresentationBlockVariant::Finalized
        && !slot.primary_text.trim().is_empty()
        && !state
            .blocks()
            .iter()
            .any(|block| block.occupant_key == slot.occupant_key && block.peer_primary_is_source)
}

impl CaptionSlide {
    pub(super) fn next_due(&self) -> Option<Instant> {
        self.next_sample
    }

    pub(super) fn prune(&mut self, state: &OverlayState) {
        for displayed in &mut self.displayed {
            let Some(old) = displayed else { continue };
            let current = state
                .scene()
                .slots()
                .iter()
                .flatten()
                .find(|slot| slot.slot_entry_order == old.occupant)
                .and_then(|slot| main_text(slot).map(|text| (slot, text)));
            match current {
                None => *displayed = None,
                Some((slot, text)) => {
                    if old.source_text.as_deref() == Some(text) && main_is_translation(state, slot)
                    {
                        old.shown_translation = true;
                        old.source_text = None;
                    }
                }
            }
        }
        if !self
            .displayed
            .iter()
            .flatten()
            .any(|main| main.started_at.is_some())
        {
            self.next_sample = None;
        }
    }

    pub(super) fn sample<'a>(
        &self,
        state: &'a OverlayState,
        now: Instant,
        allow_entrances: bool,
    ) -> [Option<SlideSample<'a>>; SLOT_COUNT] {
        state.scene().slots().each_ref().map(|slot| {
            let slot = slot.as_ref()?;
            let text = main_text(slot)?;
            let occupant = slot.slot_entry_order;
            let is_translation = main_is_translation(state, slot);
            let old = self
                .displayed
                .iter()
                .flatten()
                .find(|old| old.occupant == occupant);
            let triggered = old.is_none_or(|old| {
                is_translation && !old.shown_translation && old.source_text.as_deref() != Some(text)
            });
            let started_at = if allow_entrances && triggered {
                Some(now)
            } else {
                old.and_then(|old| old.started_at)
                    .filter(|start| now < *start + DURATION)
            };
            let shown_translation = is_translation || old.is_some_and(|old| old.shown_translation);
            Some(SlideSample {
                occupant,
                source_text: (slot.channel == "peer" && !shown_translation).then_some(text),
                shown_translation,
                started_at,
            })
        })
    }

    pub(super) fn submitted(
        &mut self,
        state: &OverlayState,
        sampled_at: Instant,
        allow_entrances: bool,
    ) {
        let samples = self.sample(state, sampled_at, allow_entrances);
        self.next_sample = samples
            .iter()
            .flatten()
            .filter_map(|sample| sample.started_at)
            .map(|start| (sampled_at + CADENCE).min(start + DURATION))
            .min();
        let mut previous = std::mem::take(&mut self.displayed);
        self.displayed = samples.map(|sample| {
            let sample = sample?;
            let mut displayed = previous
                .iter_mut()
                .find(|entry| {
                    entry
                        .as_ref()
                        .is_some_and(|old| old.occupant == sample.occupant)
                })
                .and_then(Option::take)
                .unwrap_or_else(|| DisplayedMain {
                    occupant: sample.occupant,
                    source_text: None,
                    shown_translation: false,
                    started_at: None,
                });
            if let Some(text) = sample.source_text {
                let source = displayed.source_text.get_or_insert_with(String::new);
                if source != text {
                    source.clear();
                    source.push_str(text);
                }
            } else {
                displayed.source_text = None;
            }
            displayed.shown_translation = sample.shown_translation;
            displayed.started_at = sample.started_at;
            Some(displayed)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{OverlayPresentationBlock, OverlayPresentationSnapshot};

    fn peer(
        variant: OverlayPresentationBlockVariant,
        primary: &str,
        secondary: &str,
    ) -> OverlayPresentationBlock {
        OverlayPresentationBlock {
            id: "peer:caption".into(),
            occupant_key: "peer:turn".into(),
            channel: "peer".into(),
            block_variant: variant,
            primary_text: primary.into(),
            secondary_text: secondary.into(),
            secondary_enabled: true,
            ..Default::default()
        }
    }

    fn scene(
        state: &mut OverlayState,
        slide: &mut CaptionSlide,
        blocks: Vec<OverlayPresentationBlock>,
    ) {
        state.apply_snapshot(&OverlayPresentationSnapshot {
            revision: state.snapshot().revision + 1,
            blocks,
            ..Default::default()
        });
        slide.prune(state);
    }

    fn progress(state: &OverlayState, slide: &CaptionSlide, at: Instant) -> f32 {
        slide.sample(state, at, true)[1].unwrap().remaining(at)
    }

    #[test]
    fn caption_motion_requires_exact_opt_in() {
        assert!(enabled(Some(OsStr::new("slide"))));
        for value in [
            None,
            Some(""),
            Some("Slide"),
            Some("slide "),
            Some("off"),
            Some("fade"),
        ] {
            assert!(!enabled(value.map(OsStr::new)));
        }
    }

    #[test]
    fn caption_motion_source_final_coalescing_preserves_one_translation_entrance() {
        use OverlayPresentationBlockVariant::{ActivePeer, Finalized};
        let mut state = OverlayState::default();
        let mut slide = CaptionSlide::default();
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut source_final = peer(Finalized, "日本語", "");
        source_final.peer_primary_is_source = true;
        scene(&mut state, &mut slide, vec![source_final.clone()]);
        assert_eq!(progress(&state, &slide, start), 1.0);
        slide.submitted(&state, start, true);
        assert_eq!(slide.next_due(), Some(at(20)));
        assert!((progress(&state, &slide, at(100)) - 0.125).abs() < 1e-6);

        let mut interim = peer(ActivePeer, "", "日本");
        interim.id = "peer:active".into();
        scene(&mut state, &mut slide, vec![interim.clone()]);
        assert!((progress(&state, &slide, at(100)) - 0.125).abs() < 1e-6);
        scene(&mut state, &mut slide, vec![source_final]);
        assert!((progress(&state, &slide, at(100)) - 0.125).abs() < 1e-6);

        scene(
            &mut state,
            &mut slide,
            vec![peer(Finalized, "translation", "日本語")],
        );
        assert_eq!(progress(&state, &slide, at(110)), 1.0);
        slide.submitted(&state, at(110), true);
        scene(
            &mut state,
            &mut slide,
            vec![peer(Finalized, "corrected translation", "日本語")],
        );
        assert!((progress(&state, &slide, at(210)) - 0.125).abs() < 1e-6);
        assert_eq!(progress(&state, &slide, at(500)), 0.0);
        slide.submitted(&state, at(500), true);
        assert_eq!(slide.next_due(), None);

        scene(&mut state, &mut slide, vec![interim]);
        slide.submitted(&state, at(501), true);
        scene(
            &mut state,
            &mut slide,
            vec![peer(Finalized, "translated again", "日本語")],
        );
        assert_eq!(progress(&state, &slide, at(510)), 0.0);
    }

    #[test]
    fn caption_motion_hydration_promotion_and_unchanged_semantics_do_not_replay() {
        use OverlayPresentationBlockVariant::{ActivePeer, Finalized};
        let mut state = OverlayState::default();
        let mut slide = CaptionSlide::default();
        let now = Instant::now();
        scene(&mut state, &mut slide, vec![peer(ActivePeer, "", "same")]);
        slide.submitted(&state, now, false);
        assert_eq!(slide.next_due(), None);

        let mut finalized = peer(Finalized, "same", "");
        finalized.peer_primary_is_source = true;
        scene(&mut state, &mut slide, vec![finalized.clone()]);
        assert_eq!(progress(&state, &slide, now), 0.0);
        slide.submitted(&state, now, true);

        finalized.peer_primary_is_source = false;
        scene(&mut state, &mut slide, vec![finalized]);
        assert_eq!(progress(&state, &slide, now), 0.0);
        let translation = peer(Finalized, "corrected", "same");
        let later = OverlayPresentationBlock {
            id: "self:later".into(),
            occupant_key: "self:later".into(),
            appearance_seq: 2,
            channel: "self".into(),
            primary_text: "new".into(),
            ..Default::default()
        };
        scene(&mut state, &mut slide, vec![translation.clone(), later]);
        let samples = slide.sample(&state, now, true);
        assert_eq!(samples[0].unwrap().remaining(now), 0.0);
        assert_eq!(samples[1].unwrap().remaining(now), 1.0);
        slide.submitted(&state, now, true);
        scene(&mut state, &mut slide, vec![]);
        assert_eq!(slide.next_due(), None);
        scene(&mut state, &mut slide, vec![translation]);
        assert_eq!(progress(&state, &slide, now), 1.0);
    }

    #[test]
    fn caption_motion_deserializes_source_final_marker_without_changing_legacy_wire() {
        let legacy = serde_json::json!({
            "id": "peer:caption", "occupant_key": "peer:turn", "appearance_seq": 1,
            "channel": "peer", "block_variant": "finalized", "primary_text": "source"
        });
        let mut flagged = legacy.clone();
        flagged["peer_primary_is_source"] = true.into();
        let source: OverlayPresentationBlock = serde_json::from_value(flagged).unwrap();
        assert!(source.peer_primary_is_source);
        assert_eq!(
            serde_json::to_value(source).unwrap()["peer_primary_is_source"],
            true
        );

        for input in [legacy.clone(), {
            let mut disabled = legacy;
            disabled["peer_primary_is_source"] = false.into();
            disabled
        }] {
            let block: OverlayPresentationBlock = serde_json::from_value(input).unwrap();
            assert!(!block.peer_primary_is_source);
            assert!(serde_json::to_value(block)
                .unwrap()
                .get("peer_primary_is_source")
                .is_none());
        }
    }
}
