use super::*;
use crate::renderer::{glyph_run::record_text_layout, layout::GuideUnitMap};
use std::ops::Range;

fn invalid(message: &'static str) -> CaptionRenderError {
    CaptionRenderError::Draw(message.into())
}

fn bound_unit<'a>(
    block: &'a ResolvedBlockLayout,
    role: LineRole,
    source_bytes: Range<usize>,
    maps: &[GuideUnitMap],
) -> Result<(&'a ResolvedLineLayout, Range<u32>), CaptionRenderError> {
    let key = &block.layout_cache_key;
    let (source, spans) = match role {
        LineRole::PrimaryReading => (
            key.readings.primary_source(&key.primary_text),
            key.readings.primary_readings.as_deref(),
        ),
        LineRole::SecondaryReading => (
            key.readings.secondary_source(&key.secondary_text),
            key.readings.secondary_readings.as_deref(),
        ),
        _ => return Err(invalid("expected a reading role")),
    };
    let text = source
        .get(source_bytes.clone())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid("invalid reading source byte range"))?;
    let prefix = &source[..source_bytes.start];
    let start = prefix.chars().count();
    let end = start + text.chars().count();
    let expected = spans
        .unwrap_or_default()
        .iter()
        .find(|s| s.start == start && s.end == end && s.text == text)
        .and_then(|s| s.reading.as_deref())
        .ok_or_else(|| invalid("source range is not a validated reading unit"))?;
    let u = prefix.encode_utf16().count() as u32;
    let source_range = u..u + text.encode_utf16().count() as u32;
    let mut found = None;
    for line in block.reading_lines.iter().filter(|l| l.role == role) {
        let retained = line
            .retained
            .as_ref()
            .ok_or_else(|| invalid("guide has no retained layout"))?;
        let map = maps
            .iter()
            .find(|m| m.layout == retained.layout)
            .ok_or_else(|| invalid("guide has no retained source provenance"))?;
        for (_, guide) in map.ranges.iter().filter(|(s, _)| s == &source_range) {
            let units = line
                .text
                .encode_utf16()
                .skip(guide.start as usize)
                .take((guide.end - guide.start) as usize);
            if found.is_some() || !units.eq(expected.encode_utf16()) {
                return Err(invalid("ambiguous or inconsistent guide source provenance"));
            }
            found = Some((line, guide.clone()));
        }
    }
    found.ok_or_else(|| invalid("source guide is not visible in retained layout"))
}

impl WindowsCaptionRenderer {
    pub(super) fn redraw_without_guide_unit(
        &mut self,
        policy: &CaptionLayoutPolicy,
        block_id: &str,
        role: LineRole,
        source_bytes: Range<usize>,
    ) -> Result<RenderedFrame, CaptionRenderError> {
        if self.diagnostic_stock.is_none() || self.previous_layout.is_none() {
            return Err(invalid("no complete diagnostic stock frame"));
        }
        let stock = self.diagnostic_stock.take().unwrap();
        let layout = self.previous_layout.take().unwrap();
        let result = (|| {
            let (prepared, presentation) = stock.as_ref();
            let mut matches = layout.visible_blocks.iter().filter(|b| b.id == block_id);
            let block = matches
                .next()
                .ok_or_else(|| invalid("unknown diagnostic block"))?;
            if matches.next().is_some() {
                return Err(invalid("ambiguous diagnostic block"));
            }
            let (target, omit) = bound_unit(
                block,
                role,
                source_bytes,
                &self
                    .layout_engine
                    .diagnostic_guide_units
                    .as_ref()
                    .unwrap()
                    .borrow(),
            )?;
            let fill = self.cache_brush_for_channel(
                block.channel.unwrap_or(CaptionChannel::SelfChannel),
                block.speaker_style,
            );
            let masked = record_text_layout(
                &self.d2d_context,
                &self.d2d_factory,
                &target.retained.as_ref().unwrap().layout,
                &fill,
                &self.cache_outline_brush,
                outline_stroke_width_px(),
                Some(omit),
            )?;
            let line_visual = |w: &Self, role: LineRole, line: &ResolvedLineLayout| {
                if std::ptr::eq(line, target) {
                    Ok(masked.clone())
                } else {
                    w.prepared_line_visual(prepared, block, line, role)
                }
            };
            let group = self
                .cacheable_block(block)
                .then(|| {
                    self.build_block_visual_with(policy, block, |role, line| {
                        line_visual(self, role, line)
                    })
                })
                .transpose()?;
            self.draw_direct(
                policy,
                presentation,
                &layout,
                true,
                RenderDiagnostics::default(),
                None,
                None,
                |w, b| {
                    if !std::ptr::eq(b, block) {
                        return w.draw_turn(policy, b, prepared, None);
                    }
                    if let Some(group) = &group {
                        w.draw_cached_command_list_with_state(
                            group,
                            b.bounds.left_px,
                            b.bounds.top_px,
                            b.opacity,
                            b.render_height_scale,
                        )
                    } else {
                        w.draw_turn_lines(policy, b, None, |role, line| line_visual(w, role, line))
                    }
                },
            )
        })();
        self.previous_layout = Some(layout);
        self.diagnostic_stock = Some(stock);
        result
    }
}
