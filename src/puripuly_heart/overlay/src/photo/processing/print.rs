use super::{pixel_bounds, ColorHistogram, Rect, WorkingPhoto};

fn distance(a: [u8; 3], b: [u8; 3]) -> u8 {
    (0..3).map(|i| a[i].abs_diff(b[i])).max().unwrap()
}

pub(super) fn text_bounds(photo: &WorkingPhoto, bbox: Rect, lines: u32) -> Rect {
    let bbox = printed_rows(photo, bbox, lines).unwrap_or(bbox);
    if !(3..=16).contains(&lines) {
        return bbox;
    }
    let pitch = bbox.height() / lines as f32;
    let long = photo.pixels.width().max(photo.pixels.height()) as f32;
    if pitch < 11.0 * photo.reference_scale
        || bbox.width() < 1.1 * bbox.height()
        || !(0.12..0.55).contains(&(bbox.width() / long))
    {
        return bbox;
    }
    let area = pixel_bounds(photo.pixels.dimensions(), bbox, 0.0);
    let mut colors = ColorHistogram::new();
    let sample = || {
        (area.y..area.y + area.height).flat_map(|y| {
            (area.x..area.x + area.width).map(move |x| photo.pixels.get_pixel(x, y).0)
        })
    };
    for c in sample() {
        colors.push(c);
    }
    let paper = colors.median().map(|v| v as u8);
    let mut flat = 0;
    let mut strokes = ColorHistogram::new();
    for c in sample() {
        let delta = distance(c, paper);
        flat += usize::from(delta < 28);
        if delta > 96 {
            strokes.push(c);
        }
    }
    if flat * 100 < colors.count * 44 || strokes.count * 1000 < colors.count * 35 {
        return bbox;
    }
    let fill = strokes.median().map(|v| v as u8);
    let pad = (0.4 * pitch).round().max(1.0) as u32;
    let limit = (5.0 * pitch).min(0.43 * bbox.width()) as u32;
    let rows = area.y..area.y + area.height;
    let tail = |right| {
        let bound = area.x + area.width;
        let reach = limit.min(if right {
            photo.pixels.width() - bound
        } else {
            area.x
        });
        if reach <= pad * 2 || pad >= area.width {
            return None;
        }
        let first = if right { bound - pad } else { area.x + pad - 1 };
        let color = |i, y| {
            photo
                .pixels
                .get_pixel(if right { first + i } else { first - i }, y)
                .0
        };
        let same = |i, y| distance(color(i, y), fill) < 43;
        let mut crossed = rows.clone().filter(|&y| {
            [0, pad]
                .into_iter()
                .all(|i| (i..i + pad).filter(|&j| same(j, y)).count() * 10 > pad as usize)
        });
        let top = crossed.next()?;
        let bottom = crossed.next_back()?;
        if ((bottom - top) as f32) < 0.78 * pitch || ((2 + crossed.count()) as f32) < 0.20 * pitch {
            return None;
        }
        let mut end = pad;
        for i in pad..pad + reach {
            if i > end + pad {
                break;
            }
            if rows.clone().filter(|&y| same(i, y)).count() as f32 > pitch * 0.06 {
                end = i + 1;
            }
        }
        if end > reach || ((end - pad) as f32) < 0.35 * pitch {
            return None;
        }
        let mut clear = 0;
        let mut consistent = 0;
        for y in rows.clone() {
            for i in pad..end {
                consistent += u32::from(same(i, y) || distance(color(i, y), paper) < 38);
            }
            for i in end..end + pad {
                clear += u32::from(distance(color(i, y), paper) < 38);
            }
        }
        (clear * 100 >= 95 * pad * area.height && consistent * 10 >= 9 * (end - pad) * area.height)
            .then_some((end - pad) as f32)
    };
    Rect {
        left: (bbox.left - tail(false).unwrap_or(0.0)).max(0.0),
        right: (bbox.right + tail(true).unwrap_or(0.0)).min(photo.pixels.width() as f32),
        ..bbox
    }
}

pub(super) fn printed_rows(photo: &WorkingPhoto, bbox: Rect, lines: u32) -> Option<Rect> {
    if !(2..=6).contains(&lines) {
        return None;
    }
    let pitch = bbox.height() / lines as f32;
    let long = photo.pixels.width().max(photo.pixels.height()) as f32;
    if bbox.width() < 6.0 * pitch
        || bbox.width() > 0.22 * long
        || pitch > 0.016 * long
        || pitch < 6.0 * photo.reference_scale
    {
        return None;
    }
    let search = pixel_bounds(
        photo.pixels.dimensions(),
        bbox,
        80.0 * photo.reference_scale,
    );
    let col = pixel_bounds(photo.pixels.dimensions(), bbox, 0.0);
    let mut paper = ColorHistogram::new();
    for y in search.y..search.y + search.height {
        for x in col.x..col.x + col.width {
            paper.push(photo.pixels.get_pixel(x, y).0);
        }
    }
    let paper = paper.median().map(|v| v as u8);
    let mut flat = 0;
    let mut bands: Vec<(u32, u32)> = Vec::new();
    for y in search.y..search.y + search.height {
        let mut count = 0;
        for x in col.x..col.x + col.width {
            let rgb = photo.pixels.get_pixel(x, y).0;
            let distance = distance(rgb, paper);
            flat += u32::from(distance <= 32);
            count += u32::from(distance > 55);
        }
        if count * 100 < 18 * col.width {
            continue;
        }
        if let Some(b) = bands.last_mut().filter(|b| b.1 == y) {
            b.1 = y + 1;
        } else {
            bands.push((y, y + 1));
        }
    }
    if flat * 100 < 55 * col.width * search.height {
        return None;
    }
    bands.retain(|&(a, b)| (b - a) as f32 >= (pitch * 0.30).max(4.0 * photo.reference_scale));
    if bands
        .iter()
        .filter(|&&(a, b)| {
            a as f32 >= bbox.top - 0.4 * pitch && b as f32 <= bbox.bottom + 0.4 * pitch
        })
        .count()
        * 2
        > lines as usize
    {
        return None;
    }
    for band in bands.windows(lines as usize) {
        let top = band[0].0 as f32;
        let bottom = band.last()?.1 as f32;
        let measured = (bottom - top) / lines as f32;
        if top < bbox.top - 0.6 * pitch
            || top > bbox.bottom + 0.4 * pitch
            || bottom < bbox.bottom + 0.32 * bbox.height()
            || !(0.6 * pitch..=3.0 * pitch).contains(&measured)
            || (measured < 1.6 * pitch && top - bbox.top < 0.36 * bbox.height())
        {
            continue;
        }
        let span = |a, b| {
            (col.x..col.x + col.width)
                .filter(|&x| {
                    (a..b).any(|y| {
                        let rgb = photo.pixels.get_pixel(x, y).0;
                        distance(rgb, paper) > 55
                    })
                })
                .count() as f32
                / col.width as f32
        };
        if span(band[0].0, band[0].1) < 0.52
            || band.iter().any(|&(a, b)| {
                !(0.27 * measured..1.45 * measured).contains(&((b - a) as f32)) || span(a, b) < 0.32
            })
            || band
                .windows(2)
                .any(|v| (v[1].0 - v[0].1) as f32 > 0.88 * measured)
        {
            continue;
        }
        let pad = measured * 0.20;
        return Some(Rect {
            top: (top - pad).max(search.y as f32),
            bottom: (bottom + pad).min((search.y + search.height) as f32),
            ..bbox
        });
    }
    None
}
