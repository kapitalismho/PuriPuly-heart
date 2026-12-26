use image::GrayImage;

use super::{rect, union, Direction, LayoutHint, PreparedRegion, Rect, WorkingPhoto};

#[derive(Clone, Debug)]
pub struct SourceMeasurement {
    pub angle_degrees: f32,
    pub direction: Direction,
    pub extent: Rect,
    pub slots: Vec<Rect>,
    pub glyph_size: f32,
    pub center: [f32; 2],
}

impl SourceMeasurement {
    pub(super) fn for_region(
        photo: &WorkingPhoto,
        region: &PreparedRegion,
        hint: LayoutHint,
    ) -> Self {
        let pair = if hint == LayoutHint::Bubble && (2..=3).contains(&region.source_lines) {
            crate::photo::processing::balloon_pair(photo, region.roi, region.bbox, &region.core)
        } else {
            crate::photo::processing::panels(photo, region.roi, region.bbox, &region.core)
        };
        if let Some([left, right]) = pair {
            let extent = union(left, right);
            return Self {
                direction: Direction::Horizontal,
                angle_degrees: 0.0,
                slots: vec![left, right],
                extent,
                glyph_size: region.glyph_size,
                center: [
                    (extent.left + extent.right) * 0.5,
                    (extent.top + extent.bottom) * 0.5,
                ],
            };
        }
        measure_aligned(
            &region.core,
            [region.roi.x as f32, region.roi.y as f32],
            photo.reference_scale,
            region.source_lines,
            matches!(
                hint,
                LayoutHint::Left | LayoutHint::Right | LayoutHint::Center | LayoutHint::Item
            ),
        )
        .filter(|m| {
            hint != LayoutHint::Strip
                || region.bbox.height() <= 3.0 * region.bbox.width()
                || m.extent.height() >= 0.5 * region.bbox.height()
        })
        .unwrap_or_else(|| Self {
            angle_degrees: 0.0,
            direction: if region.bbox.height() > 1.6 * region.bbox.width() {
                Direction::Vertical
            } else {
                Direction::Horizontal
            },
            extent: region.bbox,
            slots: Vec::new(),
            glyph_size: region.glyph_size,
            center: [
                region.roi.x as f32 + region.roi.width as f32 / 2.0,
                region.roi.y as f32 + region.roi.height as f32 / 2.0,
            ],
        })
    }

    pub(super) fn clear_space(&self, photo: &WorkingPhoto, hint: LayoutHint) -> Option<Rect> {
        let b = self.extent;
        let h = b.height();
        if self.direction != Direction::Horizontal
            || self.angle_degrees != 0.0
            || self.slots.len() != 1
            || b.width() < 2.0 * h
            || h < 16.0 * photo.reference_scale
        {
            return None;
        }
        let mid = (b.top + b.bottom) * 0.5;
        let left = b.left - h * 0.5;
        let right = b.right + h * 0.5;
        let base = photo.sample_rgb(left, mid)?;
        let flat = |x: f32, y: f32| {
            photo
                .sample_rgb(x, y)
                .is_some_and(|c| (0..3).all(|i| c[i].abs_diff(base[i]) <= 18))
        };
        if left < 0.0 || !flat(right, mid) {
            return None;
        }
        if hint == LayoutHint::Heading
            && b.width() > 0.5 * photo.pixels.width() as f32
            && b.width() > 7.0 * h
        {
            let clear = (0..=48).all(|i| {
                let x = b.left + b.width() * i as f32 / 48.0;
                [0.12, 0.26, 0.38]
                    .into_iter()
                    .all(|dy| flat(x, b.top - h * dy) && flat(x, b.bottom + h * dy))
            });
            return clear.then_some(Rect {
                top: b.top - 0.32 * h,
                bottom: b.bottom + 0.32 * h,
                ..b
            });
        }
        if !matches!(
            hint,
            LayoutHint::Item | LayoutHint::Center | LayoutHint::Auto
        ) {
            return None;
        }
        let wing = (h * 3.5).min(b.width() * 0.75);
        if b.left < wing || b.right + wing > photo.pixels.width() as f32 || b.top < h {
            return None;
        }
        let mut outside = None;
        for side in [-1.0, 1.0] {
            let edge = if side < 0.0 { b.left } else { b.right };
            for dy in [-1.0, 1.0] {
                let x = edge + side * h * 0.5;
                let distance =
                    (0..=(1.6 * h) as u32).find(|&d| !flat(x, mid + dy * d as f32))? as f32;
                if distance < 0.75 * h {
                    return None;
                }
                let border = photo.sample_rgb(x, mid + dy * (distance + 2.0))?;
                let reference = outside.get_or_insert(border);
                if (0..3).all(|i| border[i].abs_diff(base[i]) <= 26)
                    || (0..3).any(|i| border[i].abs_diff(reference[i]) > 22)
                {
                    return None;
                }
            }
            for i in 1..=24 {
                let x = edge + side * wing * i as f32 / 24.0;
                if ![-0.45, 0.0, 0.45]
                    .into_iter()
                    .all(|dy| flat(x, mid + dy * h))
                {
                    return None;
                }
            }
        }
        Some(Rect {
            left: b.left - wing,
            right: b.right + wing,
            ..b
        })
    }

    pub(super) fn paper_bounds(
        &self,
        photo: &WorkingPhoto,
        region: &PreparedRegion,
    ) -> Option<Rect> {
        if self.angle_degrees != 0.0
            || region.erase.is_none()
            || self.extent.height() < 64.0 * photo.reference_scale
        {
            return None;
        }
        let b = self.extent;
        let mut left = Vec::new();
        let mut right = Vec::new();
        for i in 0..33 {
            let y = (b.top + b.height() * (0.1 + 0.8 * i as f32 / 32.0)) as u32;
            let Some((x0, x1)) = paper_span(photo, region, b, y) else {
                continue;
            };
            if (x1 - x0) as f32 >= 0.75 * b.width() {
                left.push(x0);
                right.push(x1);
            }
        }
        if left.len() < 24 {
            return None;
        }
        left.sort_unstable();
        right.sort_unstable();
        let l = left[left.len() * 3 / 4] as f32;
        let r = right[right.len() / 4] as f32;
        if r - l < 0.75 * b.width() || r - l > 2.25 * b.width() {
            return None;
        }
        Some(Rect {
            left: l,
            right: r,
            ..b
        })
    }

    pub(super) fn bubble_bounds(&self) -> Option<Rect> {
        if self.angle_degrees != 0.0 || self.direction != Direction::Vertical {
            return None;
        }
        let main = self
            .slots
            .iter()
            .copied()
            .filter(|s| s.height() >= self.extent.height() * 0.26)
            .reduce(union)?;
        if main.width() < self.extent.width() * 0.45
            || main.height() < self.extent.height() * 0.65
            || self.extent.width() - main.width() < 0.2 * self.extent.width()
        {
            return None;
        }
        let mut main = main;
        let mut bottoms: Vec<_> = self
            .slots
            .iter()
            .filter(|s| s.height() >= self.extent.height() * 0.26)
            .map(|s| s.bottom)
            .collect();
        if bottoms.len() >= 4 {
            bottoms.sort_unstable_by(f32::total_cmp);
            let bottom = bottoms[bottoms.len() - 2];
            if bottom - main.top >= 0.75 * main.height()
                && main.bottom - bottom > 0.1 * main.height()
            {
                main.bottom = bottom;
            }
        }
        Some(main)
    }

    pub(super) fn shared_top(&self) -> Option<Rect> {
        let [a, b] = self.slots.as_slice() else {
            return None;
        };
        if self.direction != Direction::Vertical
            || self.angle_degrees != 0.0
            || (a.top - b.top).abs() > self.glyph_size * 0.3
            || a.height().min(b.height()) < self.extent.height() * 0.27
            || a.height().min(b.height()) > self.extent.height() * 0.72
        {
            return None;
        }
        Some(Rect {
            bottom: a.bottom.min(b.bottom),
            top: a.top.max(b.top),
            ..self.extent
        })
    }
}

pub(super) fn paper_span(
    photo: &WorkingPhoto,
    region: &PreparedRegion,
    b: Rect,
    y: u32,
) -> Option<(u32, u32)> {
    let center = ((b.left + b.right) * 0.5) as u32;
    let span = region.bbox.width() * 0.8;
    let start = (b.left - span).max(0.0) as u32;
    let end = ((b.right + span) as u32).min(photo.pixels.width());
    let light = |x| {
        region
            .backdrop(photo, x, y)
            .map(|rgb| rgb[0].min(rgb[1]).min(rgb[2]))
            .unwrap_or(0)
    };
    let level = light(center);
    if level < 112 {
        return None;
    }
    let edge = (level - 56).min(180);
    let left = (start..center).rev().find(|&x| light(x) < edge)? + 1;
    let right = (center..end).find(|&x| light(x) < edge)?;
    Some((left, right))
}

pub fn measure_source(
    core: &GrayImage,
    offset: [f32; 2],
    scale: f32,
    source_lines: u32,
) -> Option<SourceMeasurement> {
    measure_aligned(core, offset, scale, source_lines, false)
}

fn measure_aligned(
    core: &GrayImage,
    offset: [f32; 2],
    scale: f32,
    source_lines: u32,
    horizontal_text: bool,
) -> Option<SourceMeasurement> {
    let count = core.as_raw().iter().filter(|&&v| v != 0).count();
    if count < 20 {
        return None;
    }
    let projection = projection_angle(core, count);
    let measured = measure(
        core,
        offset,
        scale,
        projection.angle(projection.direction),
        projection.direction,
        source_lines.max(3),
        source_lines,
    )?;
    if measured.direction == Direction::Vertical
        && source_lines >= 2
        && measured.slots.len() != source_lines as usize
        && measured.shared_top().is_none()
    {
        if let Some(horizontal) = measure(
            core,
            offset,
            scale,
            projection.angle(Direction::Horizontal),
            Direction::Horizontal,
            source_lines,
            0,
        )
        .filter(|candidate| {
            let count = candidate.slots.len();
            let expected = source_lines as usize;
            count == expected
                || (horizontal_text
                    && expected >= 5
                    && count.abs_diff(expected) <= expected / 4
                    && candidate
                        .slots
                        .iter()
                        .all(|s| s.width() >= candidate.glyph_size))
        }) {
            return Some(horizontal);
        }
    }
    Some(measured)
}

fn measure(
    core: &GrayImage,
    offset: [f32; 2],
    scale: f32,
    angle_degrees: f32,
    direction: Direction,
    seed: u32,
    source_lines: u32,
) -> Option<SourceMeasurement> {
    let width = core.width();
    let height = core.height();
    let center = [width as f32 / 2.0, height as f32 / 2.0];
    let mut rotated = None;
    if angle_degrees != 0.0 {
        let mut work = GrayImage::new(width, height);
        let (s, c) = angle_degrees.to_radians().sin_cos();
        for y in 0..height {
            for x in 0..width {
                let dx = x as f32 - center[0];
                let dy = y as f32 - center[1];
                let sx = (c * dx - s * dy + center[0]).round() as i32;
                let sy = (s * dx + c * dy + center[1]).round() as i32;
                if sx >= 0 && sy >= 0 && sx < width as i32 && sy < height as i32 {
                    work.put_pixel(x, y, *core.get_pixel(sx as u32, sy as u32));
                }
            }
        }
        rotated = Some(work);
    }
    let deskewed = rotated.as_ref().unwrap_or(core);
    let mut bounds = [width, height, 0, 0];
    for (x, y, value) in deskewed.enumerate_pixels() {
        if value[0] != 0 {
            bounds[0] = bounds[0].min(x);
            bounds[1] = bounds[1].min(y);
            bounds[2] = bounds[2].max(x + 1);
            bounds[3] = bounds[3].max(y + 1);
        }
    }
    if bounds[2] <= bounds[0] || bounds[3] <= bounds[1] {
        return None;
    }
    let vertical = direction == Direction::Vertical;
    let mut glyph_size = if vertical {
        bounds[2] - bounds[0]
    } else {
        bounds[3] - bounds[1]
    } as f32
        / seed as f32;
    let mut slots = Vec::new();
    for _ in 0..2 {
        slots = measure_slots(deskewed, bounds, vertical, glyph_size, scale, None);
        if slots.is_empty() {
            break;
        }
        let mut thickness: Vec<f32> = slots
            .iter()
            .map(|slot| {
                if vertical {
                    slot.width()
                } else {
                    slot.height()
                }
            })
            .collect();
        thickness.sort_by(f32::total_cmp);
        let mid = thickness.len() / 2;
        glyph_size = if thickness.len().is_multiple_of(2) {
            (thickness[mid - 1] + thickness[mid]) / 2.0
        } else {
            thickness[mid]
        };
    }
    if !vertical && (2..=24).contains(&source_lines) && slots.len() < source_lines as usize {
        let pitch = (bounds[3] - bounds[1]) as f32 / source_lines as f32;
        for threshold in [0.0, 0.07, 0.15] {
            let alternate = measure_slots(deskewed, bounds, false, pitch, scale, Some(threshold));
            if alternate.len() == source_lines as usize
                && alternate
                    .iter()
                    .all(|slot| slot.height() > pitch * 0.4 && slot.height() < pitch * 1.4)
            {
                slots = alternate;
                glyph_size = slots.iter().map(|s| s.height()).sum::<f32>() / source_lines as f32;
                break;
            }
        }
    }
    if vertical && slots.len() == 1 && source_lines >= 2 && angle_degrees == 0.0 {
        if let Some(steps) = joined_columns(deskewed, bounds) {
            glyph_size = steps[0].width();
            slots = steps;
        }
    }
    for slot in &mut slots {
        slot.left += offset[0];
        slot.right += offset[0];
        slot.top += offset[1];
        slot.bottom += offset[1];
    }
    Some(SourceMeasurement {
        angle_degrees,
        direction,
        extent: rect(
            bounds[0] as f32 + offset[0],
            bounds[1] as f32 + offset[1],
            bounds[2] as f32 + offset[0],
            bounds[3] as f32 + offset[1],
        ),
        slots,
        glyph_size,
        center: [center[0] + offset[0], center[1] + offset[1]],
    })
}

fn joined_columns(core: &GrayImage, [x0, y0, x1, y1]: [u32; 4]) -> Option<Vec<Rect>> {
    let width = x1 - x0;
    let height = y1 - y0;
    if width < 48 || height < width || height > width * 3 {
        return None;
    }
    let mid = x0 + width / 2;
    let mut tops = [y1; 2];
    let mut bottoms = [0u32; 2];
    let mut counts = [0u32; 2];
    for y in y0..y1 {
        let mut row = [0u32; 2];
        for x in x0..x1 {
            if core.get_pixel(x, y)[0] != 0 {
                row[usize::from(x >= mid)] += 1;
            }
        }
        for i in 0..2 {
            if row[i] > width / 12 {
                tops[i] = tops[i].min(y);
                bottoms[i] = y + 1;
            }
            counts[i] += row[i];
        }
    }
    let short = bottoms[0].min(bottoms[1]).saturating_sub(y0);
    if tops.iter().any(|&t| t > y0 + height / 6)
        || short < height / 3
        || short > height * 2 / 3
        || counts.iter().any(|&n| n < width * short / 6)
    {
        return None;
    }
    let pad = width as f32 * 0.035;
    let line = |a: u32, b: u32, i: usize| {
        rect(
            a as f32,
            tops[i] as f32 + pad,
            b as f32,
            bottoms[i] as f32 - pad,
        )
    };
    Some(vec![line(mid, x1, 1), line(x0, mid, 0)])
}

struct Projection {
    direction: Direction,
    angles: [f32; 2],
}

impl Projection {
    fn angle(&self, direction: Direction) -> f32 {
        self.angles[usize::from(direction == Direction::Vertical)]
    }
}

fn projection_angle(core: &GrayImage, count: usize) -> Projection {
    let mut points = Vec::with_capacity(count);
    let mut row_starts = Vec::with_capacity((core.height() as usize).min(count) + 1);
    for (y, row) in core.rows().enumerate() {
        let start = points.len();
        for (x, pixel) in row.enumerate() {
            if pixel[0] != 0 {
                points.push([x as f64 + 0.5, y as f64 + 0.5]);
            }
        }
        if points.len() != start {
            row_starts.push(start);
        }
    }
    row_starts.push(points.len());
    let bins = ((core.width() as f32).hypot(core.height() as f32).ceil() as usize) + 3;
    let mut histogram = vec![0u32; bins];
    let mut best_h = (-1.0f64, 0.0f32);
    let mut best_v = best_h;
    let mut zero = [0.0; 2];
    for step in -90..=90 {
        let angle = step as f32 * 0.5;
        let (s, c) = (angle as f64).to_radians().sin_cos();
        let score = |vertical: bool, histogram: &mut [u32]| {
            let project = |point: [f64; 2]| {
                if vertical {
                    point[0] * c + point[1] * s
                } else {
                    point[1] * c - point[0] * s
                }
            };
            let rightmost = !vertical && s > 0.0;
            let min = row_starts
                .windows(2)
                .map(|row| project(points[if rightmost { row[1] - 1 } else { row[0] }]))
                .fold(f64::INFINITY, f64::min);
            histogram.fill(0);
            for &point in &points {
                histogram[(project(point) - min) as usize] += 1;
            }
            histogram
                .iter()
                .map(|&n| (n as f64) * (n as f64))
                .sum::<f64>()
        };
        let hs = score(false, &mut histogram);
        let vs = score(true, &mut histogram);
        if step == 0 {
            zero = [hs, vs];
        }
        if hs > best_h.0 {
            best_h = (hs, angle);
        }
        if vs > best_v.0 {
            best_v = (vs, angle);
        }
    }
    let vertical = if (best_h.0 - best_v.0).abs() <= best_h.0.max(best_v.0) * 0.02 {
        core.height() > core.width()
    } else {
        best_v.0 > best_h.0
    };
    let angle = |best: (f64, f32), zero: f64| {
        if best.1.abs() < 3.0 || best.0 < 1.1 * zero {
            0.0
        } else {
            best.1
        }
    };
    Projection {
        direction: if vertical {
            Direction::Vertical
        } else {
            Direction::Horizontal
        },
        angles: [angle(best_h, zero[0]), angle(best_v, zero[1])],
    }
}

fn measure_slots(
    core: &GrayImage,
    bounds: [u32; 4],
    vertical: bool,
    glyph: f32,
    scale: f32,
    threshold: Option<f32>,
) -> Vec<Rect> {
    let (start, end) = if vertical {
        (bounds[0], bounds[2])
    } else {
        (bounds[1], bounds[3])
    };
    let gap = if threshold.is_some() {
        scale.max(1.0)
    } else {
        (2.0 * scale).max(0.15 * glyph)
    };
    let mut bands: Vec<[u32; 2]> = Vec::new();
    let mut open = None;
    for i in start..=end {
        let on = i < end
            && if vertical {
                (bounds[1]..bounds[3]).any(|y| core.get_pixel(i, y)[0] != 0)
            } else if let Some(fraction) = threshold {
                (bounds[0]..bounds[2])
                    .filter(|&x| core.get_pixel(x, i)[0] != 0)
                    .nth(((bounds[2] - bounds[0]) as f32 * fraction) as usize)
                    .is_some()
            } else {
                (bounds[0]..bounds[2]).any(|x| core.get_pixel(x, i)[0] != 0)
            };
        if on && open.is_none() {
            open = Some(i);
        } else if !on {
            if let Some(a) = open.take() {
                if let Some(last) = bands.last_mut().filter(|last| ((a - last[1]) as f32) < gap) {
                    last[1] = i;
                } else {
                    bands.push([a, i]);
                }
            }
        }
    }
    let mut slots = Vec::new();
    for [a, b] in bands {
        if ((b - a) as f32) < (2.0 * scale).max(0.25 * glyph) {
            continue;
        }
        let mut lo = u32::MAX;
        let mut hi = 0;
        for i in a..b {
            let (cross_start, cross_end) = if vertical {
                (bounds[1], bounds[3])
            } else {
                (bounds[0], bounds[2])
            };
            for cross in cross_start..cross_end {
                let (x, y) = if vertical { (i, cross) } else { (cross, i) };
                if core.get_pixel(x, y)[0] != 0 {
                    lo = lo.min(cross);
                    hi = hi.max(cross + 1);
                }
            }
        }
        slots.push(if vertical {
            rect(a as f32, lo as f32, b as f32, hi as f32)
        } else {
            rect(lo as f32, a as f32, hi as f32, b as f32)
        });
    }
    if vertical {
        slots.reverse();
    }
    slots
}
