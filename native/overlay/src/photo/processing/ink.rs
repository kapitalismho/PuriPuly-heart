use image::{GrayImage, Luma, RgbImage, Rgba};

use super::{pixel_bounds, ColorHistogram, ErasePatch, PreparedRegion, WorkingPhoto};

pub(super) fn border_samples(
    source: &RgbImage,
    region: &mut PreparedRegion,
    mask: &mut GrayImage,
) -> Vec<(u32, [u8; 3])> {
    let area = pixel_bounds(source.dimensions(), region.bbox, 0.0);
    let width = area.width;
    if width < 16 || area.height < 6 * width || area.height < source.height() / 4 {
        return Vec::new();
    }
    let pad = width / 8;
    if area.x < pad || area.x + width + pad >= source.width() {
        return Vec::new();
    }
    let sides = [area.x - pad, area.x + width + pad];
    let close = |a: [u8; 3], b: [u8; 3]| (0..3).all(|i| a[i].abs_diff(b[i]) <= 30);
    let samples = sides.map(|x| {
        let mut hist = ColorHistogram::new();
        for y in area.y..area.y + area.height {
            hist.push(source.get_pixel(x, y).0);
        }
        hist.median().map(|v| v as u8)
    });
    if (0..3).all(|i| samples[0][i].abs_diff(samples[1][i]) < 90)
        || !samples.iter().any(|&s| close(s, region.fill))
        || region.core.as_raw().iter().filter(|&&p| p != 0).count()
            < (area.width * area.height / 10) as usize
    {
        return Vec::new();
    }
    let far = [area.x.checked_sub(width / 2), Some(area.x + width * 3 / 2)];
    let broad = |i: usize| {
        let Some(x) = far[i].filter(|&x| x < source.width()) else {
            return false;
        };
        (area.y..area.y + area.height)
            .filter(|&y| close(source.get_pixel(x, y).0, samples[i]))
            .count()
            * 5
            >= 4 * area.height as usize
    };
    let edge = match (broad(0), broad(1)) {
        (true, false) => 1,
        (false, true) => 0,
        _ => return Vec::new(),
    };
    let paper = samples[1 - edge];
    let column = |i| {
        if edge == 0 {
            sides[0] + i
        } else {
            sides[1] - i
        }
    };
    let mut crossings = Vec::new();
    let mut stable = 0;
    for y in area.y..area.y + area.height {
        if !(0..2).all(|i| close(source.get_pixel(sides[i], y).0, samples[i])) {
            continue;
        }
        stable += 1;
        if let Some(i) = (0..pad * 3).find(|&i| close(source.get_pixel(column(i), y).0, paper)) {
            crossings.push(i);
        }
    }
    if stable * 4 < area.height * 3 || crossings.len() * 5 < stable as usize {
        return Vec::new();
    }
    crossings.sort_unstable();
    let onset = crossings[crossings.len() / 4];
    if crossings[crossings.len() * 3 / 4] - onset > width / 10 {
        return Vec::new();
    }
    if !close(region.fill, samples[edge]) {
        region.fill = samples[edge];
    }
    let mut rows = Vec::new();
    let roi = region.roi;
    for y in 0..roi.height {
        let gy = roi.y + y;
        if gy + pad < area.y || gy >= area.y + area.height + pad {
            continue;
        }
        let sample = source.get_pixel(sides[1 - edge], gy).0;
        if !close(sample, paper) || !close(source.get_pixel(sides[edge], gy).0, samples[edge]) {
            continue;
        }
        for x in 0..roi.width {
            let gx = roi.x + x;
            if (edge == 0 && gx < column(onset)) || (edge == 1 && gx > column(onset)) {
                mask.put_pixel(x, y, Luma([0]));
            } else if (sides[0]..sides[1]).contains(&gx) {
                let rgb = source.get_pixel(gx, gy).0;
                if !close(rgb, paper)
                    && (0..3).all(|i| {
                        let lo = paper[i].min(region.fill[i]).saturating_sub(20);
                        let hi = paper[i].max(region.fill[i]).saturating_add(20);
                        (lo..=hi).contains(&rgb[i])
                    })
                {
                    mask.put_pixel(x, y, Luma([255]));
                }
            }
        }
        rows.push((y, sample));
    }
    rows
}

pub(in crate::photo) fn inset_color(
    photo: &WorkingPhoto,
    region: &PreparedRegion,
) -> Option<[u8; 3]> {
    let core = &region.core;
    let radius = (region.glyph_size * 0.043).round().max(2.0) as u32;
    let mut count = 0;
    let mut rim = 0;
    let mut other = 0;
    let mut inside_rim = 0;
    let mut inner = 0;
    let mut sum = [0u32; 3];
    for (x, y, p) in core.enumerate_pixels() {
        if p[0] == 0 {
            continue;
        }
        count += 1;
        let rgb = photo.pixels.get_pixel(region.roi.x + x, region.roi.y + y).0;
        let distance = (0..3)
            .map(|i| rgb[i].abs_diff(region.fill[i]))
            .max()
            .unwrap();
        if distance <= 38 {
            rim += 1;
        }
        if distance > 80 {
            other += 1;
        }
        if x < radius || y < radius || x + radius >= core.width() || y + radius >= core.height() {
            continue;
        }
        if [
            (x - radius, y),
            (x + radius, y),
            (x, y - radius),
            (x, y + radius),
        ]
        .iter()
        .all(|&(x, y)| core.get_pixel(x, y)[0] != 0)
        {
            if distance <= 38 {
                inside_rim += 1;
            }
            if distance > 80 {
                inner += 1;
                for i in 0..3 {
                    sum[i] += rgb[i] as u32;
                }
            }
        }
    }
    if inner == 0
        || rim * 5 < count
        || other * 3 < count
        || inner * 5 < other * 4
        || inside_rim * 10 > rim * 6
    {
        return None;
    }
    let color = sum.map(|s| (s / inner) as u8);
    ((inner as f32 / other as f32 - inside_rim as f32 / rim as f32) > 0.36).then_some(color)
}

pub(super) fn suppress_bleed(
    photo: &WorkingPhoto,
    background: &RgbImage,
    region: &PreparedRegion,
    mask: &GrayImage,
    patch: &mut ErasePatch,
) {
    if region.glyph_size < 100.0 * photo.reference_scale
        || region.bbox.height() > region.bbox.width()
    {
        return;
    }
    let Some(inside) = inset_color(photo, region) else {
        return;
    };
    let rim = region.fill;
    if (0..3).all(|i| rim[i].abs_diff(inside[i]) < 115) {
        return;
    }
    let source = &photo.pixels;
    let similar = |p: [u8; 3], q: [u8; 3]| (0..3).all(|i| p[i].abs_diff(q[i]) <= 16);
    let mut covered = 0;
    let mut total = 0;
    let mut seeds = Vec::new();
    for (x, y, p) in region.core.enumerate_pixels() {
        if p[0] == 0 {
            continue;
        }
        let color = source.get_pixel(region.roi.x + x, region.roi.y + y).0;
        let inner = similar(color, inside);
        if inner {
            seeds.push((x, y));
        }
        total += 1;
        covered += i32::from(inner || similar(color, rim));
    }
    if covered * 6 < total * 5 {
        return;
    }
    let mut colors = ColorHistogram::new();
    let mut border = Vec::new();
    for (x, y, p) in mask.enumerate_pixels() {
        if p[0] != 0
            || ![
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ]
            .iter()
            .any(|&(x, y)| mask.get_pixel_checked(x, y).is_some_and(|p| p[0] != 0))
        {
            continue;
        }
        let color = background.get_pixel(region.roi.x + x, region.roi.y + y).0;
        colors.push(color);
        border.push(color);
    }
    if border.len() < 80 {
        return;
    }
    let paper = colors.median().map(|s| s as u8);
    let near = |p: [u8; 3]| (0..3).all(|i| p[i].abs_diff(paper[i]) < 17);
    if near(region.fill)
        || near(inside)
        || border.iter().filter(|&&p| near(p)).count() * 3 < border.len() * 2
    {
        return;
    }
    let spread = patch
        .pixels
        .pixels()
        .filter(|p| p[3] > 0 && !near([p[0], p[1], p[2]]))
        .count();
    if spread * 60 < total as usize {
        return;
    }
    let blend = |p: [u8; 3]| {
        let rgb = [0, 1, 2].map(|i| p[i] as f32 - rim[i] as f32);
        let d = [0, 1, 2].map(|i| inside[i] as f32 - rim[i] as f32);
        let t = ((rgb[0] * d[0] + rgb[1] * d[1] + rgb[2] * d[2])
            / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1.0))
        .clamp(0.0, 1.0);
        (0..3).all(|i| (rgb[i] - t * d[i]).abs() <= 9.0)
    };
    let mut keep = GrayImage::new(mask.width(), mask.height());
    while let Some((x, y)) = seeds.pop() {
        for (u, v) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if u >= mask.width()
                || v >= mask.height()
                || mask.get_pixel(u, v)[0] == 0
                || keep.get_pixel(u, v)[0] != 0
            {
                continue;
            }
            let c = source.get_pixel(region.roi.x + u, region.roi.y + v).0;
            if blend(c) {
                keep.put_pixel(u, v, Luma([255]));
                seeds.push((u, v));
            }
        }
    }
    let keep = super::dilate(
        &keep,
        (2.5 * photo.reference_scale).round().max(1.0) as u32,
        true,
    );
    for (x, y, p) in patch.pixels.enumerate_pixels_mut() {
        if p[3] == 0 {
            continue;
        }
        let original = background.get_pixel(region.roi.x + x, region.roi.y + y).0;
        if keep.get_pixel(x, y)[0] == 0 || near(original) {
            p[3] = 0;
        } else if !near([p[0], p[1], p[2]]) {
            *p = Rgba([paper[0], paper[1], paper[2], 255]);
        }
    }
}

pub(in crate::photo) fn accent(
    photo: &WorkingPhoto,
    region: &PreparedRegion,
    size: f32,
) -> Option<[u8; 3]> {
    if region.fill.iter().any(|&v| v < 190) {
        return None;
    }
    let radius = (size * 0.11).round().max(2.0) as u32;
    let core = &region.core;
    let color = |x, y| photo.pixels.get_pixel(region.roi.x + x, region.roi.y + y).0;
    let matches = |c: [u8; 3]| (0..3).all(|i| c[i].abs_diff(region.fill[i]) <= 28);
    let mut bright = 0;
    let mut count = 0;
    let mut hist = ColorHistogram::new();
    let mut vivid = Vec::new();
    for (x, y, p) in core.enumerate_pixels() {
        if p[0] == 0 {
            continue;
        }
        count += 1;
        let rgb = color(x, y);
        if matches(rgb) {
            bright += 1;
            continue;
        }
        if rgb.iter().max().unwrap() - rgb.iter().min().unwrap() < 96 {
            continue;
        }
        if [
            (x.wrapping_sub(radius), y),
            (x + radius, y),
            (x, y.wrapping_sub(radius)),
            (x, y + radius),
        ]
        .into_iter()
        .any(|(u, v)| {
            core.get_pixel_checked(u, v)
                .is_some_and(|p| p[0] != 0 && matches(color(u, v)))
        }) {
            hist.push(rgb);
            vivid.push(rgb);
        }
    }
    if count < 120 || bright * 4 < count || vivid.len() * 7 < count {
        return None;
    }
    let median = hist.median().map(|s| s as u8);
    let coherent = vivid
        .iter()
        .filter(|p| (0..3).all(|i| p[i].abs_diff(median[i]) < 40))
        .count();
    (coherent * 5 >= vivid.len() * 3).then_some(median)
}

pub(in crate::photo) fn muted_outline(
    photo: &WorkingPhoto,
    region: &PreparedRegion,
) -> Option<([u8; 3], [u8; 3])> {
    let b = region.bbox;
    let long = photo.pixels.width().max(photo.pixels.height()) as f32;
    if region.source_lines != 1
        || b.width() < 0.2 * long
        || b.height() < 0.055 * long
        || b.width() < 1.5 * b.height()
    {
        return None;
    }
    let mut colors = ColorHistogram::new();
    let samples = || {
        region
            .core
            .enumerate_pixels()
            .step_by(5)
            .filter(|(_, _, p)| p[0] != 0)
            .map(|(x, y, _)| photo.pixels.get_pixel(region.roi.x + x, region.roi.y + y).0)
    };
    for color in samples() {
        colors.push(color);
    }
    if (colors.count as f32) * 5.0 < 0.22 * b.width() * b.height() {
        return None;
    }
    let rim = colors.percentile(4);
    let fill = colors.percentile(80);
    if rim.iter().max().unwrap() - rim.iter().min().unwrap() > 60
        || (0..3).any(|i| fill[i] < 180 || !(55..=145).contains(&fill[i].saturating_sub(rim[i])))
    {
        return None;
    }
    let mut near_rim = 0;
    let mut near_fill = 0;
    for c in samples() {
        if (0..3).all(|i| c[i].abs_diff(rim[i]) <= 26) {
            near_rim += 1;
        }
        if (0..3).all(|i| c[i].abs_diff(fill[i]) <= 10) {
            near_fill += 1;
        }
    }
    (near_rim * 12 >= colors.count && near_rim * 4 <= colors.count && near_fill * 3 >= colors.count)
        .then_some((fill, rim))
}

pub(super) fn recover_outline(photo: &WorkingPhoto, region: &mut PreparedRegion) {
    let Some((_, rim)) = muted_outline(photo, region) else {
        return;
    };
    let radius = (region.glyph_size * 0.06)
        .round()
        .min(18.0 * photo.reference_scale)
        .max(1.0) as u32;
    let fringe = super::dilate(&region.core, radius, true);
    for (x, y, p) in region.recovered.enumerate_pixels_mut() {
        if p[0] == 0 && fringe.get_pixel(x, y)[0] != 0 {
            let c = photo.pixels.get_pixel(region.roi.x + x, region.roi.y + y).0;
            if (0..3).all(|i| c[i].abs_diff(rim[i]) <= 25) {
                p[0] = 255;
            }
        }
    }
}

pub(super) fn smooth_paper(photo: &WorkingPhoto, region: &PreparedRegion) -> bool {
    let b = region.bbox;
    if region.source_lines != 1
        || region.glyph_size < 120.0 * photo.reference_scale
        || b.width() < 2.0 * b.height()
    {
        return false;
    }
    let roi = region.roi;
    let outside = pixel_bounds(photo.pixels.dimensions(), b, 8.0 * photo.reference_scale);
    let mut colors = ColorHistogram::new();
    let rgb = |x, y| photo.pixels.get_pixel(roi.x + x, roi.y + y).0;
    for y in (0..roi.height).step_by(5) {
        for x in (0..roi.width).step_by(5) {
            if !(outside.x..outside.x + outside.width).contains(&(roi.x + x))
                || !(outside.y..outside.y + outside.height).contains(&(roi.y + y))
            {
                colors.push(rgb(x, y));
            }
        }
    }
    if colors.count < 100 {
        return false;
    }
    let low = colors.percentile(10);
    let high = colors.percentile(90);
    if (0..3).any(|i| high[i] - low[i] > 40) {
        return false;
    }
    let background = colors.percentile(50);
    (0..3).any(|i| region.fill[i].abs_diff(background[i]) >= 64)
}

pub(super) fn smooth_halo(glyph_size: f32, patch: &mut ErasePatch) {
    use image::imageops::{resize, Triangle};
    let (w, h) = patch.pixels.dimensions();
    let cell = (glyph_size * 0.25).max(3.0) as u32;
    let thumb = resize(&patch.pixels, w.div_ceil(cell), h.div_ceil(cell), Triangle);
    let filtered = resize(&thumb, w, h, Triangle);
    for (p, f) in patch.pixels.pixels_mut().zip(filtered.pixels()) {
        if p[3] == 0 {
            continue;
        }
        let weight = (u16::from(f[3].saturating_sub(72)) * 2).min(255);
        for i in 0..3 {
            p[i] =
                ((weight * u16::from(f[i]) + (255 - weight) * u16::from(p[i]) + 127) / 255) as u8;
        }
    }
}
