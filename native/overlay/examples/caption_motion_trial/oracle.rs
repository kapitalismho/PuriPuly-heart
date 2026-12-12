use super::{
    content,
    difference::Difference,
    graphics::{Column, STRIDE},
    *,
};
use puripuly_heart_overlay::basic_scroll::Geometry;
use std::rc::Rc;

/// An observer of successful publications. It neither samples ScrollScene nor takes the
/// composed frame's displacement as the prediction. A revision keeps the original origin.
#[derive(Clone, Copy, Default)]
pub(super) enum Motion {
    #[default]
    Still,
    Start(f64),
    Running(f64, Instant),
}
impl Motion {
    pub fn sample(self, now: Instant) -> f64 {
        match self {
            Self::Still => 0.,
            Self::Start(d) => d,
            Self::Running(d, t) => {
                // Callable pure Basic curve; clocks, launch displacement, arrangement and terminal
                // target here are independent of the renderer. The operator also checks the curve numerically.
                d * (1.
                    - puripuly_heart_overlay::basic_scroll::progress(
                        now.saturating_duration_since(t).as_secs_f64() * 1000.,
                    ))
            }
        }
    }
    pub fn published(self, at: Instant) -> Self {
        match self {
            Self::Start(d) => Self::Running(d, at),
            m => m,
        }
    }
}
pub(super) fn ordinary_block_height(scale: f32) -> f32 {
    puripuly_heart_overlay::CaptionLayoutPolicy::default()
        .measured_block_height_px(true, scale, 1.) * 0.75
}
pub(super) fn protected_rows(g: Geometry, scale: f32) -> (i32, i32) {
    let center = (2. * g.top as f32 + g.pitch as f32 + ordinary_block_height(scale)) / 1.5;
    let top = (center - 6.).round();
    ((top * 0.75).floor() as i32, ((top + 12.) * 0.75).ceil() as i32)
}
pub(super) fn anchor(g: Geometry, scale: f32, turns: &[Turn], i: usize) -> i32 {
    let lower = i == 1 || (turns.len() == 1 && turns[i].lower_slot);
    if turns[i].readings.is_some() {
        let (end, start) = protected_rows(g, scale);
        let h = end.min(g.height as i32 - start);
        return if lower {
            start + (g.height as i32 - start - h) / 2
        } else {
            (end - h) / 2
        };
    }
    g.top + if lower { g.pitch } else { 0 }
}

pub(super) fn check_layout(
    g: Geometry,
    scale: f32,
    previous: &[Turn],
    turns: &[Turn],
    blocks: &[puripuly_heart_overlay::VisibleCaptionBlock],
) -> Result<()> {
    if blocks.len() != turns.len() {
        return Err("unexpected number of displayed turns".into());
    }
    for (i, (turn, block)) in turns.iter().zip(blocks).enumerate() {
        let retained_lower = turns.len() == 1
            && previous.last().is_some_and(|old| {
                old.id == turn.id
                    && old.peer == turn.peer
                    && (previous.len() == 2 || old.lower_slot)
            });
        let expected = anchor(g, scale, turns, i);
        if turn.lower_slot != retained_lower
            || block.id != turn.id
            || (block.bounds.top_px * 0.75 - expected as f32).abs() > 0.001
        {
            return Err(format!("{}: wrong slot history or rendered anchor", turn.id).into());
        }
    }
    Ok(())
}

pub(super) struct Observation {
    pub column: Rc<Column>,
    pub pixels: Vec<u8>,
    pub validation: Value,
}
pub(super) struct Witness<'a> {
    pub image: &'a Observation,
    pub shift: f64,
    pub ink: (i32, i32),
    pub other: Option<(i32, i32)>,
    pub direct: bool,
    pub frame_id: u64,
}
fn span(bounds: (i32, i32), shift: f64) -> std::ops::Range<i32> {
    (bounds.0 as f64 + shift).floor() as i32..(bounds.1 as f64 + shift).ceil() as i32
}

/// Compare a continuously present turn in its canonical local grid. Combined-source pixels
/// cannot be attributed to an individual turn where a companion also drew; don't claim those rows.
pub(super) fn handoff(
    old: Witness<'_>,
    new: Witness<'_>,
    delta: i32,
    divider: bool,
) -> Result<Value> {
    if old.ink.0 + delta != new.ink.0 || old.ink.1 + delta != new.ink.1 {
        return Err(format!(
            "unchanged survivor's guarded source extent moved: {:?} -> {:?}, delta {delta}",
            old.ink, new.ink
        )
        .into());
    }
    if delta != 0 && (old.shift - new.shift - delta as f64).abs() > 1e-7 {
        return Err("handoff is not at the independently expected physical anchor".into());
    }
    let h = old.image.pixels.len() / STRIDE;
    let eligible = |y: i32| {
        !old.other.is_some_and(|b| (b.0..b.1).contains(&y))
            && !new.other.is_some_and(|b| (b.0..b.1).contains(&(y + delta)))
    };
    let source = if !old.direct {
        let mut source_pair = [Vec::new(), Vec::new()];
        for y in old.ink.0..old.ink.1 {
            if eligible(y) {
                source_pair[0].extend_from_slice(old.image.column.row(y));
                source_pair[1].extend_from_slice(new.image.column.row(y + delta));
            }
        }
        let mut src = content::qualify(&source_pair[0], &source_pair[1])?;
        src["full_turn_rows"] = json!(old.ink.1 - old.ink.0);
        src
    } else {
        Value::Null
    };
    if delta == 0 && old.shift != new.shift {
        return Ok(json!({
            "continuing_source": source,
            "old_generation": old.image.column.generation,
            "new_generation": new.image.column.generation,
            "new_frame_id": new.frame_id,
            "published_shift_px": new.shift,
        }));
    }
    let rows = span(old.ink, old.shift);
    let skip_old = old.other.map(|r| span(r, old.shift));
    let skip_new = new.other.map(|r| span(r, new.shift));
    let include = |y: usize| {
        let y = y as i32;
        rows.contains(&y)
            && !skip_old.as_ref().is_some_and(|r| r.contains(&y))
            && !skip_new.as_ref().is_some_and(|r| r.contains(&y))
            && !(divider && y.abs_diff((h / 2) as i32) < 10)
    };
    let diff = Difference::between(&old.image.pixels, &new.image.pixels, include);
    let mut unequal = 0;
    let mut unexplained = 0;
    for y in (0..h).filter(|&y| include(y)) {
        let old_row = y as i32 - old.shift.floor() as i32;
        let new_row = y as i32 - new.shift.floor() as i32;
        let a = if old.direct {
            &old.image.pixels[y * STRIDE..(y + 1) * STRIDE]
        } else {
            old.image.column.row(old_row)
        };
        let b = old.image.column.row(old_row - 1);
        let c = new.image.column.row(new_row);
        let d = new.image.column.row(new_row - 1);
        let integer = old.shift.fract() == 0.;
        for j in 0..STRIDE {
            let equal = a[j] == c[j] && (integer || b[j] == d[j]);
            unequal += usize::from(!equal);
            unexplained += usize::from(
                equal && old.image.pixels[y * STRIDE + j] != new.image.pixels[y * STRIDE + j],
            );
        }
    }
    if unexplained != 0 {
        return Err(format!(
            "{unexplained} differing output channels with the same registered source neighbors"
        )
        .into());
    }
    let mut result = serde_json::to_value(&diff)?;
    result["visible_handoff"] = json!(if diff.ink == 0 {
        "no_unoccluded_visible_ink"
    } else {
        "verified_source_neighbors"
    });
    result["attribution"] = json!({"old_generation":old.image.column.generation,"new_generation":new.image.column.generation,"old_frame_id":old.frame_id,"new_frame_id":new.frame_id,"equal_neighbor_channels":diff.compared_bytes-unequal,"unequal_neighbor_channels":unequal,"unexplained_channels":unexplained,"source":source});
    Ok(result)
}
