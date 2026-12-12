use super::lettering::ink;
use super::{pixel_bounds, ColorHistogram, PreparedRegion, Rect, WorkingPhoto};

pub(in crate::photo) fn inset_caption(
    photo: &WorkingPhoto,
    region: &mut PreparedRegion,
    protected: &[Rect],
) -> Option<Vec<Rect>> {
    let b = region.bbox;
    if region.source_lines != 1
        || b.height() > photo.pixels.height().max(photo.pixels.width()) as f32 * 0.02
        || b.width() < 5.0 * b.height()
        || !protected.iter().any(|p| {
            p.height() > 2.0 * b.height()
                && p.left < b.right
                && p.right > b.left
                && p.top < b.bottom
                && p.bottom > b.top
        })
    {
        return None;
    }
    let (mut l, mut t, mut r, mut u) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, p) in region.core.enumerate_pixels() {
        if p[0] == 0 {
            continue;
        }
        l = l.min(region.roi.x + x);
        r = r.max(region.roi.x + x + 1);
        t = t.min(region.roi.y + y);
        u = u.max(region.roi.y + y + 1);
    }
    if u.saturating_sub(t) < 6 || t < 3 || u + 2 >= photo.pixels.height() || r - l < 6 * (u - t) {
        return None;
    }
    let mut colors = ColorHistogram::new();
    for x in l..r {
        for y in [t - 1, u] {
            colors.push(photo.pixels.get_pixel(x, y).0);
        }
    }
    let paper = colors.median().map(|v| v as u8);
    let clear = |x| ink(photo, x, t - 1, paper) && ink(photo, x, u, paper);
    if (l..r).filter(|&x| !clear(x)).count() * 20 > (r - l) as usize
        || (0..3).all(|i| paper[i].abs_diff(region.fill[i]) < 50)
    {
        return None;
    }
    let reach = (r - l) / 3;
    let left = (l.saturating_sub(reach)..l).rev().find(|&x| !clear(x))? + 1;
    let right = (r..(r + reach).min(photo.pixels.width())).find(|&x| !clear(x))?;
    let label = Rect {
        left: left as f32,
        top: (t - 2) as f32,
        right: right as f32,
        bottom: (u + 2) as f32,
    };
    let mut obstacles = Vec::new();
    for &p in protected {
        if p.height() <= 2.0 * b.height()
            || p.right <= label.left
            || p.left >= label.right
            || p.bottom <= label.top
            || p.top >= label.bottom
        {
            obstacles.push(p);
        } else {
            if p.top < label.top {
                obstacles.push(Rect {
                    bottom: label.top,
                    ..p
                });
            }
            if p.bottom > label.bottom {
                obstacles.push(Rect {
                    top: label.bottom,
                    ..p
                });
            }
            let band = Rect {
                top: p.top.max(label.top),
                bottom: p.bottom.min(label.bottom),
                ..p
            };
            if p.left < label.left {
                obstacles.push(Rect {
                    right: label.left,
                    ..band
                });
            }
            if p.right > label.right {
                obstacles.push(Rect {
                    left: label.right,
                    ..band
                });
            }
        }
    }
    region.bbox = label;
    Some(obstacles)
}

pub(in crate::photo) fn preserve_number<'a>(
    photo: &WorkingPhoto,
    region: &mut PreparedRegion,
    source: &str,
    translation: &'a str,
) -> Option<(Rect, &'a str)> {
    let (label, _) = source.trim().split_once(char::is_whitespace)?;
    let (translated, body) = translation.trim().split_once(char::is_whitespace)?;
    let digits = label.trim_end_matches(['.', ')']);
    if label != translated
        || body.trim().is_empty()
        || !(1..=2).contains(&digits.len())
        || !digits.bytes().all(|b| b.is_ascii_digit())
        || region.source_lines != 1
    {
        return None;
    }
    let area = pixel_bounds(photo.pixels.dimensions(), region.bbox, 0.0);
    let h = area.height;
    if h < 14 || area.width < h * 5 {
        return None;
    }
    let mut colors = ColorHistogram::new();
    for y in area.y..area.y + h {
        for x in area.x..area.x + h * 2 {
            colors.push(photo.pixels.get_pixel(x, y).0);
        }
    }
    let bg = colors.median().map(|v| v as u8);
    let mut last = None;
    let mut gap = None;
    for x in area.x..area.x + h * 2 {
        let ink = (area.y..area.y + h)
            .filter(|&y| {
                let rgb = photo.pixels.get_pixel(x, y).0;
                (0..3).any(|i| rgb[i].abs_diff(bg[i]) > 55)
            })
            .count() as u32;
        if ink * 16 < h {
            continue;
        }
        if let Some(end) = last {
            if x - end > h / 5 && end - area.x >= h / 5 && x - area.x >= h / 2 {
                gap = Some((end, x));
                break;
            }
        } else if x - area.x > h / 4 {
            return None;
        }
        last = Some(x + 1);
    }
    let (end, x) = gap?;
    let split = (end + x) as f32 * 0.5;
    let margin = region.glyph_size * 0.18;
    let keep = Rect {
        left: region.bbox.left - margin,
        top: region.bbox.top - margin,
        right: split,
        bottom: region.bbox.bottom + margin,
    };
    let crop = Rect {
        left: x as f32,
        ..region.bbox
    };
    let core = super::clipped_core(&region.core, region.roi, crop);
    if !core.as_raw().iter().any(|&v| v != 0) {
        return None;
    }
    region.core = core;
    region.bbox = crop;
    Some((keep, body.trim_start()))
}
