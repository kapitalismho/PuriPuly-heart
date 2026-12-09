use super::*;
use windows::core::Result;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Source {
    Ordinary,
    Units,
    Annotated,
}

impl Source {
    pub(super) fn projected(self) -> bool {
        self != Self::Ordinary
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Script {
    Kana,
    Roman,
    Pinyin,
}

impl Script {
    fn repertoire(self) -> &'static str {
        const ROMAN: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ’'-";
        match self {
            Self::Kana => "ぁあぃいぅうぇえぉおかがきぎくぐけげこござさしじすずせぜそぞただちぢっつづてでとどなにぬねのはばぱひびぴふぶぷへべぺほぼぽまみむめもゃやゅゆょよらりるれろゎわゐゑをんゔゕゖゝゞー",
            Self::Roman => ROMAN,
            Self::Pinyin => "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ’'-ĀÁǍÀāáǎàĒÉĚÈēéěèĪÍǏÌīíǐìŌÓǑÒōóǒòŪÚǓÙūúǔùÜǕǗǙǛüǖǘǚǜŃŇǸńňǹḾḿÊê",
        }
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct Band {
    top: i32,
    end: i32,
}

impl Band {
    fn from_ink(ink: VisualBounds, raster: f32) -> Self {
        Self {
            top: (ink.top_px * raster).floor() as i32,
            end: (ink.bottom_px * raster).ceil() as i32,
        }
    }
    fn height(self) -> i32 {
        self.end - self.top
    }
    fn union(self, other: Self) -> Self {
        Self {
            top: self.top.min(other.top),
            end: self.end.max(other.end),
        }
    }
}

impl DirectWriteLayoutEngine {
    pub(crate) fn reading_region(&self, policy: &CaptionLayoutPolicy, scale: f32) -> ReadingRegion {
        if self.raster == crate::basic_scroll::SCALE {
            crate::basic_scroll::Geometry::new(scale).reading_region
        } else {
            policy.native_reading_region(scale)
        }
    }

    fn guide_band(
        &self,
        policy: &CaptionLayoutPolicy,
        size: f32,
        scope: FontLanguageBucket,
    ) -> Result<Band> {
        let scripts: &[Script] = match scope {
            FontLanguageBucket::CjkJa => &[Script::Kana],
            FontLanguageBucket::CjkKo => &[Script::Roman],
            FontLanguageBucket::CjkZhHans | FontLanguageBucket::CjkZhHant => &[Script::Pinyin],
            _ => &[Script::Kana, Script::Pinyin],
        };
        let mut result: Option<Band> = None;
        for &script in scripts {
            let style = self.resolve_text_style(
                policy,
                Some(if script == Script::Kana { "ja" } else { "en" }),
                "",
            );
            let stroke = super::super::types::outline_stroke_width_px().to_bits();
            let key = (style.style_key, size.to_bits(), stroke, script);
            let cached = self.guide_metrics.borrow_mut().get(&key).copied();
            let band = if let Some(band) = cached {
                band
            } else {
                let repertoire = script.repertoire();
                let (layout, resolved) = self.create_text_layout_for_resolved_style(
                    policy,
                    &style,
                    repertoire,
                    size,
                    repertoire.chars().count() as f32 * size * 2.,
                    size * 1.6,
                    DWRITE_WORD_WRAPPING_NO_WRAP,
                    None,
                )?;
                let ink = super::super::glyph_run::outlined_bounds(&self.outline_factory, &layout)?
                    .unwrap_or(VisualBounds::new(0., 0., 0., 0.));
                let band = Band::from_ink(ink, self.raster);
                self.guide_metrics
                    .borrow_mut()
                    .insert((resolved.style_key, size.to_bits(), stroke, script), band);
                band
            };
            result = Some(result.map_or(band, |b| b.union(band)));
        }
        Ok(result.unwrap_or_default())
    }

    fn measure(
        &self,
        policy: &CaptionLayoutPolicy,
        shaped: &mut CachedBlockLayoutTemplate,
        prepared: &PreparedWindowsBlockLayout,
    ) -> Result<()> {
        let width = shaped.content_width_px;
        for line in shaped
            .primary_lines
            .iter_mut()
            .chain(shaped.secondary_line.iter_mut())
            .chain(&mut shaped.reading_lines)
        {
            let ordinary;
            let (layout, draw_x) = if let Some(retained) = &line.retained {
                (&retained.layout, line.origin_x)
            } else {
                let style = if line.role == LineRole::Primary {
                    &prepared.primary_style
                } else {
                    &prepared.secondary_style
                };
                ordinary = self
                    .create_text_layout_for_resolved_style(
                        policy,
                        style,
                        &line.text,
                        line.font_size_px,
                        width,
                        line.font_size_px * 1.15,
                        DWRITE_WORD_WRAPPING_NO_WRAP,
                        None,
                    )?
                    .0;
                (&ordinary, policy.strip_horizontal_padding_px() as f32)
            };
            let ink = super::super::glyph_run::outlined_bounds(&self.outline_factory, layout)?
                .unwrap_or(VisualBounds::new(0., 0., 0., 0.));
            line.visual_bounds = ink.translate(draw_x, line.origin_y);
        }
        Ok(())
    }
}

#[derive(Default, Clone, Copy)]
struct Rail {
    base: Band,
    guide: Band,
    used: bool,
    eligible: bool,
    origin: i32,
    guide_top: i32,
}

fn band(line: &CachedLineLayoutTemplate, raster: f32) -> Band {
    Band::from_ink(line.visual_bounds.translate(0., -line.origin_y), raster)
}

fn pack(mut rails: [Rail; 3], mask: u8, height: i32) -> ([Rail; 3], bool) {
    let mut used = 1;
    for (i, r) in rails.iter().enumerate().filter(|(_, r)| r.used) {
        used += r.base.height() + 1;
        if r.eligible && mask & (if i == 2 { 2 } else { 1 }) != 0 {
            used += r.guide.height() + 1;
        }
    }
    let free = (height - used).max(0);
    let between_roles = if rails[2].used && rails[..2].iter().any(|r| r.used) {
        free / 2
    } else {
        0
    };
    let mut y = 1 + (free - between_roles) / 2;
    for (i, r) in rails.iter_mut().enumerate().filter(|(_, r)| r.used) {
        if i == 2 {
            y += between_roles;
        }
        r.origin = y - r.base.top;
        y += r.base.height() + 1;
        r.guide_top = y;
        if r.eligible && mask & (if i == 2 { 2 } else { 1 }) != 0 {
            y += r.guide.height() + 1;
        }
    }
    (rails, used <= height)
}

fn place(line: &mut CachedLineLayoutTemplate, origin: i32, raster: f32) {
    let y = origin as f32 / raster;
    line.visual_bounds = line.visual_bounds.translate(0., y - line.origin_y);
    line.origin_y = y;
}

fn fit_ready(
    plain: &CachedBlockLayoutTemplate,
    ready: &CachedBlockLayoutTemplate,
    rails: &[Rail; 3],
    raster: f32,
    height: i32,
    primary: bool,
    secondary: bool,
) -> Option<[i32; 3]> {
    let mut rows = [None; 3];
    let mut guides = [None; 3];
    for (main, annotated) in [(true, primary), (false, secondary)] {
        let source = if annotated { ready } else { plain };
        let lines = if main {
            source.primary_lines.as_slice()
        } else {
            source.secondary_line.as_slice()
        };
        let role = if main {
            LineRole::PrimaryReading
        } else {
            LineRole::SecondaryReading
        };
        for (i, line) in lines.iter().enumerate() {
            let index = if main { i } else { 2 };
            let rail = rails[index];
            if !rail.used {
                return None;
            }
            let bounds = band(line, raster);
            rows[index] = Some((rail.origin + bounds.top, rail.origin + bounds.end));
            if annotated {
                guides[index] = ready
                    .reading_lines
                    .iter()
                    .find(|g| g.role == role && g.origin_y == line.origin_y)
                    .map(|g| band(g, raster));
            }
        }
    }
    if rows[2].is_none() && plain.secondary_reserved {
        let rail = rails[2];
        rows[2] = Some((rail.origin + rail.base.top, rail.origin + rail.base.end));
    }
    let mut origins = [0; 3];
    let mut limit = height - 1;
    for i in (0..3).rev() {
        let Some((top, end)) = rows[i] else { continue };
        if top < 1 || end > limit {
            return None;
        }
        if let Some(guide) = guides[i] {
            let lo = end + 1 - guide.top;
            let hi = limit - guide.end;
            if lo > hi {
                return None;
            }
            origins[i] = (rails[i].guide_top - rails[i].guide.top).clamp(lo, hi);
        }
        limit = top - 1;
    }
    Some(origins)
}

pub(super) fn prepare(
    policy: &CaptionLayoutPolicy,
    engine: &DirectWriteLayoutEngine,
    block: &CaptionBlock,
    width: f32,
    scale: f32,
    prepared: &PreparedWindowsBlockLayout,
) -> Result<CachedBlockLayoutTemplate> {
    let raster = engine.raster;
    let height = engine.reading_region(policy, scale).rows;
    let mut plain =
        policy.shape_windows_block(engine, block, width, scale, prepared, Source::Ordinary)?;
    engine.measure(policy, &mut plain, prepared)?;
    let primary = block.readings.primary_visible(&block.primary_text);
    let secondary = block.readings.secondary_visible(block.secondary_enabled);
    let psize = DEFAULT_FONT_SIZE_PX * scale * prepared.fit_scales.primary * PRIMARY_READING_SCALE;
    let ssize = DEFAULT_FONT_SIZE_PX * scale * prepared.fit_scales.secondary * SECONDARY_FONT_SCALE;
    let pg = if primary {
        engine.guide_band(policy, psize, prepared.primary_style.bucket)?
    } else {
        Band::default()
    };
    let sg = if secondary {
        engine.guide_band(
            policy,
            ssize * SECONDARY_READING_SCALE,
            prepared.secondary_style.bucket,
        )?
    } else {
        Band::default()
    };
    let mut initial = [Rail::default(); 3];
    for (i, line) in plain.primary_lines.iter().enumerate() {
        initial[i] = Rail {
            base: band(line, raster),
            guide: pg,
            used: true,
            eligible: primary,
            ..Default::default()
        };
    }
    if primary && initial[1].used {
        let union = initial[0].base.union(initial[1].base);
        initial[0].base = union;
        initial[1].base = union;
    }
    if plain.secondary_reserved || plain.secondary_line.is_some() {
        let base = plain.secondary_line.as_ref().map_or(
            Band {
                top: 0,
                end: ((ssize + 2. * TEXT_OUTLINE_OVERHANG_PX) * raster).ceil() as i32,
            },
            |line| band(line, raster),
        );
        initial[2] = Rail {
            base,
            guide: sg,
            used: true,
            eligible: secondary,
            ..Default::default()
        };
    }
    let eligible = u8::from(primary) | (u8::from(secondary) << 1);
    let mut rails = None;
    for mask in [3, 2, 1].into_iter().filter(|m| *m & eligible == *m) {
        let (plan, fits) = pack(initial, mask, height);
        if fits {
            rails = Some(plan);
            if primary && initial[0].used && !initial[1].used {
                let mut expanded = initial;
                expanded[1] = expanded[0];
                let (plan, fits) = pack(expanded, mask, height);
                if fits {
                    rails = Some(plan);
                }
            }
            break;
        }
    }
    let rails = rails.unwrap_or_else(|| {
        let mask = if secondary { 2 } else { 1 };
        let mut best = initial;
        let base_needed = 1 + best
            .iter()
            .filter(|r| r.used)
            .map(|r| r.base.height() + 1)
            .sum::<i32>();
        let slots = best
            .iter()
            .enumerate()
            .filter(|(i, r)| r.used && r.eligible && mask & (if *i == 2 { 2 } else { 1 }) != 0)
            .count() as i32;
        let available = ((height - base_needed) / slots.max(1) - 1).max(0);
        for r in &mut best {
            r.guide.end = r.guide.top + r.guide.height().min(available);
        }
        pack(best, if available > 0 { mask } else { 0 }, height).0
    });
    if block.readings.primary_readings.is_some()
        || block.readings.secondary_readings.is_some()
        || block.readings.primary_reading_text.is_some()
        || block.readings.secondary_reading_text.is_some()
    {
        let mut ready =
            policy.shape_windows_block(engine, block, width, scale, prepared, Source::Annotated)?;
        engine.measure(policy, &mut ready, prepared)?;
        let mut accepted = fit_ready(&plain, &ready, &rails, raster, height, primary, secondary)
            .map(|origins| (primary, secondary, origins));
        if accepted.is_none() {
            let mut units =
                policy.shape_windows_block(engine, block, width, scale, prepared, Source::Units)?;
            engine.measure(policy, &mut units, prepared)?;
            for (p, s) in [(false, secondary), (primary, false), (false, false)] {
                if let Some(origins) = fit_ready(&units, &ready, &rails, raster, height, p, s) {
                    plain = units;
                    accepted = Some((p, s, origins));
                    break;
                }
                if let Some(origins) = fit_ready(&plain, &ready, &rails, raster, height, p, s) {
                    accepted = Some((p, s, origins));
                    break;
                }
            }
        }
        let (accepted_primary, accepted_secondary, guide_origins) =
            accepted.unwrap_or((false, false, [0; 3]));
        for (is_primary, accepted) in [(false, accepted_secondary), (true, accepted_primary)] {
            if !accepted {
                continue;
            }
            let role = if is_primary {
                LineRole::PrimaryReading
            } else {
                LineRole::SecondaryReading
            };
            let rows = if is_primary {
                &ready.primary_lines[..]
            } else {
                ready.secondary_line.as_slice()
            };
            for lane in ready.reading_lines.iter_mut().filter(|l| l.role == role) {
                let row = rows
                    .iter()
                    .position(|base| base.origin_y == lane.origin_y)
                    .unwrap();
                place(
                    lane,
                    guide_origins[if is_primary { row } else { 2 }],
                    raster,
                );
            }
            if is_primary {
                std::mem::swap(&mut plain.primary_lines, &mut ready.primary_lines);
                plain.truncated_primary = ready.truncated_primary;
            } else {
                std::mem::swap(&mut plain.secondary_line, &mut ready.secondary_line);
                plain.truncated_secondary = ready.truncated_secondary;
            }
        }
        plain.reading_lines = ready
            .reading_lines
            .into_iter()
            .filter(|line| {
                if line.role == LineRole::PrimaryReading {
                    accepted_primary
                } else {
                    accepted_secondary
                }
            })
            .collect();
    }
    for (i, line) in plain.primary_lines.iter_mut().enumerate() {
        place(line, rails[i].origin, raster);
    }
    if let Some(line) = &mut plain.secondary_line {
        place(line, rails[2].origin, raster);
    }
    plain.bounds.bottom_px = height as f32 / raster;
    plain.visual_bounds = block_visual_bounds_from_templates(
        plain.bounds,
        &plain.primary_lines,
        plain.secondary_line.as_ref(),
        &plain.reading_lines,
    );
    Ok(plain)
}
