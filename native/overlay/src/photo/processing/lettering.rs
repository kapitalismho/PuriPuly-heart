use image::{GrayImage, Luma};

use super::{pixel_bounds, PixelRect, Rect, WorkingPhoto};

fn inside(area: PixelRect, x: u32, y: u32) -> bool {
    (area.x..area.x + area.width).contains(&x) && (area.y..area.y + area.height).contains(&y)
}

pub(super) fn ink(photo: &WorkingPhoto, x: u32, y: u32, fill: [u8; 3]) -> bool {
    let rgb = photo.pixels.get_pixel(x, y).0;
    (0..3).all(|i| rgb[i].abs_diff(fill[i]) <= 28)
}

pub(super) fn faint_display(
    photo: &WorkingPhoto,
    roi: PixelRect,
    bbox: Rect,
    mask: &GrayImage,
) -> Option<[u8; 256]> {
    let long = photo.pixels.width().max(photo.pixels.height()) as f32;
    if bbox.width() < 0.20 * long
        || bbox.height() < 0.055 * long
        || bbox.width() < 1.5 * bbox.height()
    {
        return None;
    }
    let area = pixel_bounds(photo.pixels.dimensions(), bbox, 0.0);
    let mut counts = [0; 6];
    let mut light = [0u32; 256];
    let mut n = 0;
    for y in (area.y..area.y + area.height).step_by(3) {
        for x in (area.x..area.x + area.width).step_by(3) {
            let [r, g, b] = photo.pixels.get_pixel(x, y).0.map(usize::from);
            light[(r + 2 * g + b) / 4] += 1;
            n += 1;
            if mask.get_pixel(x - roi.x, y - roi.y)[0] != 0 {
                counts[((x - area.x) * 6 / area.width) as usize] += 1;
            }
        }
    }
    if counts.iter().all(|&v| v * 30 > n) || counts.iter().sum::<u32>() * 10 < n {
        return None;
    }
    let percentile = |p| {
        let mut sum = 0;
        light
            .iter()
            .position(|&v| {
                sum += v;
                sum * 100 >= n * p
            })
            .unwrap_or(255)
    };
    let hi = percentile(97);
    if hi < 160 || !(24..=120).contains(&(hi - percentile(3))) || percentile(50) < 180 {
        return None;
    }
    let black = hi - 62;
    Some(std::array::from_fn(|v| {
        (v.saturating_sub(black) * 255 / 72).min(255) as u8
    }))
}

pub(super) fn missed_band(
    photo: &WorkingPhoto,
    roi: PixelRect,
    bbox: Rect,
    mask: &GrayImage,
    lines: u32,
) -> Option<Rect> {
    let long = photo.pixels.width().max(photo.pixels.height()) as f32;
    let display = lines == 1 && bbox.height() > 0.11 * long && bbox.width() > 1.9 * bbox.height();
    let copy = lines >= 6 && bbox.height() > 1.6 * bbox.width() && bbox.width() > 0.09 * long;
    if !display && !copy {
        return None;
    }
    let area = pixel_bounds(photo.pixels.dimensions(), bbox, 0.0);
    let mut rows = Vec::new();
    let mut count = 0;
    for y in area.y..area.y + area.height {
        let n = (area.x..area.x + area.width)
            .filter(|&x| mask.get_pixel(x - roi.x, y - roi.y)[0] != 0)
            .count();
        if n * 16 >= area.width as usize {
            rows.push(y);
        }
        count += n;
    }
    if count * 10 < (area.width * area.height) as usize {
        return None;
    }
    if display {
        if *rows.first()? as f32 > bbox.top + bbox.height() * 0.52 {
            return Some(Rect {
                bottom: bbox.top + 0.62 * bbox.height(),
                ..bbox
            });
        }
        if (*rows.last()? as f32) < bbox.bottom - bbox.height() * 0.52 {
            return Some(Rect {
                top: bbox.bottom - 0.62 * bbox.height(),
                ..bbox
            });
        }
        return None;
    }
    let pitch = bbox.height() / lines as f32;
    let gap = rows.windows(2).max_by_key(|p| p[1] - p[0])?;
    let span = (gap[1] - gap[0]) as f32;
    if span < 1.05 * pitch || span > 3.0 * pitch || pitch < 10.0 {
        return None;
    }
    Some(Rect {
        top: gap[0] as f32,
        bottom: gap[1] as f32,
        ..bbox
    })
}

pub(super) fn display_strip(
    photo: &WorkingPhoto,
    roi: PixelRect,
    bbox: Rect,
    core: &GrayImage,
    fill: [u8; 3],
) -> Option<Rect> {
    if bbox.width() < 64.0
        || bbox.height() < 0.25 * photo.pixels.width().max(photo.pixels.height()) as f32
        || !(1.0..2.6).contains(&(bbox.height() / bbox.width()))
    {
        return None;
    }
    let area = pixel_bounds(photo.pixels.dimensions(), bbox, 0.0);
    const BINS: usize = 32;
    let mut density = [[0.0; 4]; BINS];
    let increment = (4 * BINS) as f32 / (area.width * area.height) as f32;
    for (x, y, pixel) in core.enumerate_pixels() {
        if pixel[0] == 0
            || !inside(area, roi.x + x, roi.y + y)
            || !ink(photo, roi.x + x, roi.y + y, fill)
        {
            continue;
        }
        let col = ((roi.x + x - area.x) * BINS as u32 / area.width) as usize;
        let row = ((roi.y + y - area.y) * 4 / area.height) as usize;
        density[col][row] += increment;
    }
    let profile = density.map(|column| column.iter().sum::<f32>() / 4.0);
    if profile[12..20].iter().any(|&v| v > 0.23) {
        return None;
    }
    let peak = profile
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))?
        .0;
    if profile[peak] < 0.52 {
        return None;
    }
    let mut start = peak;
    let mut end = peak + 1;
    while start > 0 && profile[start - 1] > 0.28 {
        start -= 1;
    }
    while end < BINS && profile[end] > 0.28 {
        end += 1;
    }
    if !(4..=11).contains(&(end - start)) || (start > 2 && end < BINS - 2) {
        return None;
    }
    let opposite = if start <= 2 {
        &profile[21..]
    } else {
        &profile[..11]
    };
    if opposite.iter().any(|&v| v > 0.8 * profile[peak]) {
        return None;
    }
    for row in 0..4 {
        let coverage = density[start..end]
            .iter()
            .map(|band| band[row])
            .sum::<f32>()
            / (end - start) as f32;
        if coverage < 0.24 {
            return None;
        }
    }
    let bin = bbox.width() / BINS as f32;
    Some(Rect {
        left: bbox.left + start.saturating_sub(1) as f32 * bin,
        right: (bbox.left + (end + 1) as f32 * bin).min(bbox.right),
        ..bbox
    })
}

pub(super) fn recover_strokes(
    photo: &WorkingPhoto,
    roi: PixelRect,
    bbox: Rect,
    core: &GrayImage,
    fill: [u8; 3],
    recovered: &mut GrayImage,
) {
    if bbox.width().min(bbox.height()) < 100.0 * photo.reference_scale {
        return;
    }
    let mut count = 0;
    let mut seeds = Vec::new();
    for (x, y, pixel) in core.enumerate_pixels() {
        if pixel[0] != 0 {
            count += 1;
            if ink(photo, roi.x + x, roi.y + y, fill) {
                seeds.push((x, y));
            }
        }
    }
    let matched = seeds.len();
    if count == 0 || matched * 3 < count || (matched as f32) < 0.12 * bbox.width() * bbox.height() {
        return;
    }
    if bbox.width() >= 2.0 * bbox.height()
        && matched * 5 >= count * 3
        && fill.iter().max().unwrap() - fill.iter().min().unwrap() > 40
    {
        let crop = pixel_bounds(photo.pixels.dimensions(), bbox, 0.0);
        let mut inside_count = 0;
        let mut outside_count = 0;
        let mut strokes = Vec::new();
        for y in 0..roi.height {
            for x in 0..roi.width {
                let gx = roi.x + x;
                let gy = roi.y + y;
                if !ink(photo, gx, gy, fill) {
                    continue;
                }
                if inside(crop, gx, gy) {
                    inside_count += 1;
                } else {
                    outside_count += 1;
                }
                let pad = (bbox.height() * 0.08) as u32;
                if (crop.x..crop.x + crop.width).contains(&gx)
                    && gy + pad >= crop.y
                    && gy < crop.y + crop.height + pad
                {
                    strokes.push((x, y));
                }
            }
        }
        let area = crop.width * crop.height;
        let coverage = inside_count as f32 / area as f32;
        if (0.28..0.65).contains(&coverage)
            && inside_count * 5 > matched * 6
            && (outside_count as f32) < coverage * 0.52 * (roi.width * roi.height - area) as f32
        {
            recovered.fill(0);
            for (x, y) in strokes {
                recovered.put_pixel(x, y, Luma([255]));
            }
            return;
        }
    }
    let solid = bbox.height() >= 2.8 * bbox.width() && matched * 4 >= count * 3;
    let edge = if solid { bbox.width() * 0.08 } else { 0.0 };
    let mut strokes = GrayImage::new(roi.width, roi.height);
    for &(x, y) in &seeds {
        strokes.put_pixel(x, y, Luma([255]));
    }
    let mut added = 0;
    while let Some((x, y)) = seeds.pop() {
        for (xx, yy) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if xx >= roi.width || yy >= roi.height || strokes.get_pixel(xx, yy)[0] != 0 {
                continue;
            }
            let px = (roi.x + xx) as f32;
            let py = (roi.y + yy) as f32;
            if px >= bbox.left - edge
                && px < bbox.right + edge
                && py >= bbox.top - edge
                && py < bbox.bottom + edge
                && ink(photo, roi.x + xx, roi.y + yy, fill)
            {
                strokes.put_pixel(xx, yy, Luma([255]));
                seeds.push((xx, yy));
                added += 1;
                if added > matched / 3 {
                    return;
                }
            }
        }
    }
    if solid {
        *recovered = strokes;
    } else {
        for (pixel, stroke) in recovered.iter_mut().zip(strokes.iter()) {
            *pixel |= *stroke;
        }
    }
}

pub(in crate::photo) fn balloon_pair(
    photo: &WorkingPhoto,
    roi: PixelRect,
    bbox: Rect,
    mask: &GrayImage,
) -> Option<[Rect; 2]> {
    if !(1.6..5.0).contains(&(bbox.height() / bbox.width()))
        || bbox.width() < 30.0 * photo.reference_scale
    {
        return None;
    }
    let area = pixel_bounds(photo.pixels.dimensions(), bbox, 0.0);
    let cols: Vec<_> = (roi.x..roi.x + roi.width)
        .filter(|&x| {
            (area.y..area.y + area.height)
                .filter(|&y| mask.get_pixel(x - roi.x, y - roi.y)[0] != 0)
                .count()
                * 25
                >= area.height as usize
        })
        .collect();
    let gap = cols
        .windows(2)
        .filter(|p| p[0] >= area.x && p[1] < area.x + area.width)
        .max_by_key(|p| p[1] - p[0])?;
    let (a, b) = (gap[0] + 1, gap[1]);
    let width = b - a;
    if width * 8 < area.height || width * 2 > area.height {
        return None;
    }
    let divided = (area.y..area.y + area.height)
        .filter(|&y| {
            let mut paper = 0;
            let mut edge = false;
            for x in a..b {
                let [r, g, b] = photo.pixels.get_pixel(x, y).0.map(u32::from);
                paper += u32::from(r + g + b > 636);
                edge |= r + g + b < 450;
            }
            edge && paper * 3 > width * 2
        })
        .count();
    if divided * 2 < area.height as usize {
        return None;
    }
    let left = *cols.first()?;
    let right = cols.last()? + 1;
    let pane = |l, r| {
        if !(width / 4..=width).contains(&(r - l)) {
            return None;
        }
        let mut rows = (area.y..area.y + area.height)
            .filter(|&y| (l..r).any(|x| mask.get_pixel(x - roi.x, y - roi.y)[0] != 0));
        let top = rows.next()?;
        let bottom = rows.next_back()? + 1;
        if (bottom - top) * 2 < area.height {
            return None;
        }
        let pad = width as f32 * 0.30;
        Some(Rect {
            left: (l as f32 - pad).max(roi.x as f32),
            right: (r as f32 + pad).min((roi.x + roi.width) as f32),
            top: top as f32,
            bottom: bottom as f32,
        })
    };
    Some([pane(left, a)?, pane(b, right)?])
}

pub(in crate::photo) fn panels(
    photo: &WorkingPhoto,
    roi: PixelRect,
    bbox: Rect,
    core: &GrayImage,
) -> Option<[Rect; 2]> {
    let long = photo.pixels.width().max(photo.pixels.height()) as f32;
    if bbox.width() < 0.32 * long
        || bbox.height() < 0.045 * long
        || bbox.width() < 1.7 * bbox.height()
        || bbox.width() < 64.0
    {
        return None;
    }
    const N: usize = 32;
    let mut bands = [0u32; N];
    let area = pixel_bounds(photo.pixels.dimensions(), bbox, 0.0);
    for (x, y, p) in core.enumerate_pixels() {
        if p[0] != 0 && inside(area, x + roi.x, y + roi.y) {
            let index = (x + roi.x - area.x) * N as u32 / area.width;
            bands[index as usize] += 1;
        }
    }
    let density = bands.map(|v| v as f32 * N as f32 / (area.width * area.height) as f32);
    let start = density[..N / 2].iter().rposition(|&v| v > 0.07)? + 1;
    let end = N / 2 + density[N / 2..].iter().position(|&v| v > 0.07)?;
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    if end - start < 6
        || start < 6
        || N - end < 6
        || mean(&density[start..end]) > 0.035
        || mean(&density[..start]).min(mean(&density[end..])) < 0.13
    {
        return None;
    }
    let left = bbox.left + (start as f32 + 0.4) * bbox.width() / N as f32;
    let right = bbox.left + (end as f32 - 0.4) * bbox.width() / N as f32;
    let mut panels = [
        Rect {
            right: left,
            ..bbox
        },
        Rect {
            left: right,
            ..bbox
        },
    ];
    for panel in &mut panels {
        let mut top = bbox.bottom;
        let mut bottom = bbox.top;
        for (x, y, p) in core.enumerate_pixels() {
            let px = (x + roi.x) as f32 + 0.5;
            if p[0] != 0
                && px >= panel.left
                && px < panel.right
                && inside(area, x + roi.x, y + roi.y)
            {
                top = top.min((y + roi.y) as f32);
                bottom = bottom.max((y + roi.y + 1) as f32);
            }
        }
        if bottom - top < 0.35 * bbox.height() {
            return None;
        }
        panel.top = top;
        panel.bottom = bottom;
    }
    Some(panels)
}

pub(super) fn align_row(roi: PixelRect, bbox: Rect, mask: &GrayImage) -> Rect {
    if bbox.width() < 4.0 * bbox.height() || bbox.height() < 8.0 {
        return bbox;
    }
    let x0 = (bbox.left.ceil() as u32).saturating_sub(roi.x);
    let width = (bbox.right.floor() as u32).saturating_sub(roi.x + x0);
    let min_ink = (width / 24).max(2);
    let mut bands: Vec<(u32, u32, u32)> = vec![];
    for (y, row) in mask.rows().enumerate() {
        let ink = row
            .skip(x0 as usize)
            .take(width as usize)
            .filter(|p| p[0] != 0)
            .count() as u32;
        if ink < min_ink {
            continue;
        }
        let y = y as u32;
        if let Some(span) = bands
            .last_mut()
            .filter(|span| (y - span.1) as f32 <= 0.08 * bbox.height())
        {
            span.1 = y + 1;
            span.2 += ink;
        } else {
            bands.push((y, y + 1, ink));
        }
    }
    let center = (bbox.top + bbox.bottom) * 0.5 - roi.y as f32;
    let height = bbox.height();
    let nearest = bands
        .into_iter()
        .filter_map(|(a, b, n)| {
            let delta = (a + b) as f32 * 0.5 - center;
            if !(0.40..=1.15).contains(&((b - a) as f32 / height))
                || delta.abs() > 0.94 * height
                || (n as f32) < 0.09 * height * bbox.width()
            {
                return None;
            }
            Some(delta)
        })
        .min_by(|a, b| a.abs().total_cmp(&b.abs()));
    match nearest {
        Some(delta) if delta.abs() > 0.22 * height => Rect {
            top: (bbox.top + delta).max(roi.y as f32),
            bottom: (bbox.bottom + delta).min((roi.y + roi.height) as f32),
            ..bbox
        },
        _ => bbox,
    }
}

pub(super) fn recovery_geometry(
    core: &GrayImage,
    bbox: Rect,
    glyph_size: f32,
    source_line_count: u32,
) -> (bool, f32) {
    let vertical = bbox.height() > 1.6 * bbox.width();
    if vertical && source_line_count >= 6 {
        let pitch = bbox.height() / source_line_count as f32;
        let mut active = false;
        let mut rows = 0;
        for row in core.rows() {
            let on = row
                .filter(|v| v[0] != 0)
                .nth((bbox.width() * 0.08) as usize)
                .is_some();
            if on && !active {
                rows += 1;
            }
            active = on;
        }
        if (source_line_count.saturating_mul(2) / 3..=source_line_count.saturating_mul(2))
            .contains(&rows)
        {
            return (false, glyph_size.max(0.70 * pitch));
        }
    }

    (vertical, glyph_size)
}

pub(super) fn paired_columns(
    photo: &WorkingPhoto,
    roi: PixelRect,
    bbox: Rect,
    mask: &GrayImage,
    fill: [u8; 3],
) -> Option<Rect> {
    if bbox.height() <= 6.0 * bbox.width() {
        return None;
    }
    let area = pixel_bounds(photo.pixels.dimensions(), bbox, 0.0);
    #[derive(Default)]
    struct Column {
        coverage: f32,
        matching: f32,
        bands: usize,
    }
    let column = |x0: u32, x1: u32| {
        let w = x1 - x0;
        if w * 2 < area.width {
            return Column::default();
        }
        let mut bands = [0; 6];
        let mut covered = 0;
        for y in area.y..area.y + area.height {
            let i = ((y - area.y) * 6 / area.height) as usize;
            for x in x0..x1 {
                if mask.get_pixel(x - roi.x, y - roi.y)[0] == 0 {
                    continue;
                }
                covered += 1;
                if ink(photo, x, y, fill) {
                    bands[i] += 1;
                }
            }
        }
        let pixels = w * area.height;
        Column {
            coverage: covered as f32 / pixels as f32,
            matching: bands.iter().sum::<u32>() as f32 / pixels as f32,
            bands: bands.iter().filter(|&&n| n * 6 * 20 >= pixels).count(),
        }
    };
    let center = column(area.x, area.x + area.width);
    if center.matching < 0.02 || center.bands < 2 {
        return None;
    }
    let left = column(roi.x, area.x);
    let right = column(area.x + area.width, roi.x + roi.width);
    let x0 = roi.x as f32;
    let x1 = (roi.x + roi.width) as f32;
    if center.coverage < 0.12
        && bbox.height() > 10.0 * bbox.width()
        && left.matching.min(right.matching) > 0.008
    {
        return Some(Rect {
            left: x0,
            right: x1,
            ..bbox
        });
    }
    if center.coverage < 0.12 || center.bands < 3 {
        return None;
    }
    let full = |c: Column| c.coverage >= 0.08 && c.bands >= 3;
    match (full(left), full(right)) {
        (true, false) => Some(Rect { left: x0, ..bbox }),
        (false, true) => Some(Rect { right: x1, ..bbox }),
        _ => None,
    }
}
