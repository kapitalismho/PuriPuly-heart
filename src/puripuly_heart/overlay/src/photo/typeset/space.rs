use super::{
    fit::Frame, flow::Flow, rect, DirectWriteMetrics, Direction, LayoutHint, Placement,
    PreparedRegion, Rect, SourceMeasurement, WorkingPhoto,
};

impl Placement {
    pub(super) fn wider_title(
        &self,
        metrics: &mut DirectWriteMetrics,
        photo: &WorkingPhoto,
        region: &PreparedRegion,
        frame: Frame<'_>,
        flow: &Flow,
        upright: &SourceMeasurement,
    ) -> Result<Option<(SourceMeasurement, Placement)>, String> {
        let width = photo.pixels.width() as f32;
        let source = upright.extent;
        let h = source.height();
        if !matches!(flow.hint, LayoutHint::Heading | LayoutHint::Center)
            || flow.lines.len() != 1
            || region.source_lines != 1
            || upright.direction == Direction::Vertical
            || frame.info.angle_degrees != 0.0
            || flow.indent != 0.0
            || frame.info.slots.len() > 1
            || source.width() <= 3.2 * h
            || h <= frame.floor
            || source.width() <= 0.30 * width
            || (source.left + source.right - width).abs() >= 1.1 * source.width()
        {
            return Ok(None);
        }
        let reach = (2.8 * h).min(source.width() * 0.60);
        let wings = photo.quiet_wings(source, reach, h);
        if wings <= 0.30 * h {
            return Ok(None);
        }
        let advance = metrics.measure(&flow.text, 1.0)?.advance.max(0.01);
        if advance * frame.cap <= source.width() * 1.08 {
            return Ok(None);
        }
        let space = rect(
            source.left - wings,
            source.top,
            source.right + wings,
            source.bottom,
        );
        let cap = frame.cap.min(0.95 * space.width() / advance);
        if cap < self.best.size.max(frame.floor) {
            return Ok(None);
        }
        let mut wider = frame.info.clone();
        wider.extent = space;
        wider.slots.clear();
        let alternate = Frame {
            info: &wider,
            cap,
            model_box: space,
            ..frame
        };
        let single = Self::resolve(metrics, photo, region, alternate, flow)?;
        if single.collision
            || single.overlap_area > 0.0
            || single.best.runs.len() != 1
            || single.best.size < self.best.size
            || (self.best.runs.len() == 1 && single.best.size <= self.best.size * 1.07)
        {
            return Ok(None);
        }
        Ok(Some((wider, single)))
    }
}

impl SourceMeasurement {
    pub(super) fn continuous_panel(
        &self,
        photo: &WorkingPhoto,
        region: &PreparedRegion,
        hint: LayoutHint,
    ) -> bool {
        if !matches!(hint, LayoutHint::Left | LayoutHint::Right)
            || self.direction != Direction::Horizontal
            || self.slots.len() < 6
            || region.source_lines < 5
            || self.angle_degrees.abs() > 2.0
        {
            return false;
        }
        let b = self.extent;
        let canvas = photo.pixels.width() as f32 * photo.pixels.height() as f32;
        if region.bbox.width() * region.bbox.height() < canvas * 0.10
            || b.width() < self.glyph_size * 10.0
            || b.height() < self.glyph_size * 4.0
        {
            return false;
        }
        let flush = self
            .slots
            .iter()
            .filter(|s| match hint {
                LayoutHint::Left => (s.left - b.left).abs() < self.glyph_size * 0.8,
                _ => (s.right - b.right).abs() < self.glyph_size * 0.8,
            })
            .count();
        if flush * 4 < 3 * self.slots.len() {
            return false;
        }
        let nx = 52u32;
        let ny = 36u32;
        let mut above = [[0; 3]; 52];
        let mut changes = 0;
        let mut sharp = 0;
        let mut intensity = 0;
        for i in 0..ny {
            let y = b.top + b.height() * (i as f32 + 0.5) / ny as f32;
            let mut previous = [0; 3];
            for j in 0..nx {
                let x = b.left + b.width() * (j as f32 + 0.5) / nx as f32;
                let Some(p) = region.backdrop(photo, x as u32, y as u32) else {
                    return false;
                };
                let delta = |q: [u8; 3]| (0..3).map(|k| p[k].abs_diff(q[k])).max().unwrap_or(0);
                let dx = if j > 0 { delta(previous) } else { 0 };
                let dy = if i > 0 { delta(above[j as usize]) } else { 0 };
                if dx.max(dy) > 28 {
                    changes += 1;
                }
                if dx.max(dy) > 55 {
                    sharp += 1;
                }
                intensity += dx.max(dy) as u32;
                above[j as usize] = p;
                previous = p;
            }
        }
        changes * 100 < nx * ny * 2 && sharp * 100 < nx * ny && intensity < nx * ny * 10
    }
}
impl WorkingPhoto {
    pub(super) fn sample_rgb(&self, x: f32, y: f32) -> Option<[u8; 3]> {
        if x < 0.0 || y < 0.0 {
            return None;
        }
        self.pixels
            .get_pixel_checked(x as u32, y as u32)
            .map(|c| c.0)
    }

    pub(super) fn bordered_strip(&self, rect: Rect) -> bool {
        let unit = rect.width();
        if unit < 8.0 || rect.height() < unit * 1.5 {
            return false;
        }
        let probe = |edge: f32, side: f32| -> Option<f32> {
            let mut stop = Vec::new();
            for j in 0..13 {
                let y = rect.top + rect.height() * (0.14 + j as f32 * 0.06);
                let base = self.sample_rgb(edge + side * unit * 0.24, y)?;
                let mut distance = 0.4 * unit;
                while distance < 5.0 * unit {
                    let Some(c) = self.sample_rgb(edge + side * distance, y) else {
                        break;
                    };
                    if (0..3).any(|i| base[i].abs_diff(c[i]) > 32) {
                        stop.push(distance);
                        break;
                    }
                    distance += (unit / 25.0).clamp(1.0, 3.0);
                }
            }
            if stop.len() < 10 {
                return None;
            }
            stop.sort_unstable_by(|a, b| a.total_cmp(b));
            let median = stop[stop.len() / 2];
            (median > 0.85 * unit
                && stop
                    .iter()
                    .filter(|&&u| (u - median).abs() < unit * 0.24)
                    .count()
                    >= 9)
                .then_some(median)
        };
        let Some(left) = probe(rect.left, -1.0) else {
            return false;
        };
        let Some(right) = probe(rect.right, 1.0) else {
            return false;
        };
        (left - right).abs() < 0.40 * left.max(right)
    }

    pub(super) fn quiet_wings(&self, extent: Rect, maximum: f32, unit: f32) -> f32 {
        let gap = (0.08 * unit).max(2.0);
        let Some(ref_color) =
            self.sample_rgb(extent.left - gap, (extent.top + extent.bottom) * 0.5)
        else {
            return 0.0;
        };
        let guard = (unit * 0.38).max(5.0);
        let step = (unit / 18.0).clamp(1.0, 4.0);
        let top = (extent.top - gap).max(0.0);
        let bottom = (extent.bottom + gap).min(self.pixels.height() as f32 - 1.0);
        let mut d = gap;
        let mut clear = 0.0;
        'search: while d < maximum + guard {
            let mut y = top;
            while y <= bottom {
                for x in [extent.left - d, extent.right + d] {
                    if !self
                        .sample_rgb(x, y)
                        .is_some_and(|c| (0..3).all(|i| c[i].abs_diff(ref_color[i]) < 15))
                    {
                        break 'search;
                    }
                }
                y += step;
            }
            clear = d;
            d += step;
        }
        (clear - guard).max(0.0)
    }
}
