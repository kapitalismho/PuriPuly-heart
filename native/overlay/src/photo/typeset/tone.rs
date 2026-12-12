use super::{LayoutHint, OutlineStyle, PreparedRegion, Rect, TextStyle, WorkingPhoto};

fn luminance(rgb: [u8; 3]) -> f32 {
    rgb.into_iter()
        .zip([0.2126, 0.7152, 0.0722])
        .map(|(v, weight)| {
            let c = v as f32 / 255.0;
            weight
                * if c <= 0.04045 {
                    c / 12.92
                } else {
                    ((c + 0.055) / 1.055).powf(2.4)
                }
        })
        .sum()
}

fn contrast(a: f32, b: f32) -> f32 {
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

fn backdrop(photo: &WorkingPhoto, region: &PreparedRegion, boxes: &[Rect]) -> Option<(f32, f32)> {
    let mut values = Vec::new();
    for b in boxes.iter().step_by((boxes.len() / 32).max(1)) {
        let (rows, cols) = if b.width() > 240.0 * photo.reference_scale
            && b.height() > 64.0 * photo.reference_scale
        {
            (8, 24)
        } else {
            (4, 10)
        };
        for row in 0..rows {
            for col in 0..cols {
                let x = (b.left + (col as f32 + 0.5) * b.width() / cols as f32) as u32;
                let y = (b.top + (row as f32 + 0.5) * b.height() / rows as f32) as u32;
                if let Some(rgb) = region.backdrop(photo, x, y) {
                    values.push(luminance(rgb));
                }
            }
        }
    }
    if values.len() < 10 {
        return None;
    }
    values.sort_unstable_by(f32::total_cmp);
    Some((values[values.len() / 16], values[values.len() * 15 / 16]))
}

pub(super) fn style(
    photo: &WorkingPhoto,
    region: &PreparedRegion,
    boxes: &[Rect],
    size: f32,
    hint: LayoutHint,
) -> TextStyle {
    if size >= 52.0 * photo.reference_scale && region.erase.is_some() && !boxes.is_empty() {
        if let Some((fill, rim)) = crate::photo::processing::muted_outline(photo, region) {
            let color = rim.map(|v| (v as f32 * 0.74).round() as u8);
            return TextStyle {
                fill,
                outline: Some(OutlineStyle {
                    color,
                    width: 0.045 * size,
                }),
            };
        }
        if let Some(fill) = crate::photo::processing::inset_color(photo, region)
            .filter(|c| contrast(luminance(*c), luminance(region.fill)) > 2.5)
        {
            return TextStyle {
                fill,
                outline: Some(OutlineStyle {
                    color: region.fill,
                    width: 0.045 * size,
                }),
            };
        }
    }
    let mut fill = region.fill;
    let fg = luminance(fill);
    let color = if contrast(fg, 0.0) >= contrast(fg, 1.0) {
        [0, 0, 0]
    } else {
        [255, 255, 255]
    };
    if region.erase.is_none() {
        return TextStyle {
            fill,
            outline: Some(OutlineStyle {
                color,
                width: (0.08 * size).round().max(1.0),
            }),
        };
    }
    let mut outline = Some(OutlineStyle {
        color,
        width: (0.05 * size).clamp(1.0, (6.0 * photo.reference_scale).max(1.0)),
    });
    if let Some((lo, hi)) = backdrop(photo, region, boxes) {
        let target_contrast = if size >= 64.0 * photo.reference_scale {
            3.2
        } else {
            4.6
        };
        if (fg < lo && contrast(fg, lo) >= target_contrast)
            || (fg > hi && contrast(fg, hi) >= target_contrast)
        {
            if contrast(lo, hi) > 1.45 && hi - lo > 0.023 {
                outline = Some(OutlineStyle {
                    color,
                    width: (size * 0.025).clamp(0.85, 3.0),
                });
            } else {
                outline = None;
            }
        } else if contrast(lo, hi) < 1.8 && (lo > 0.27 || hi < 0.24) {
            let dark = fg < lo || (fg <= hi && lo + hi > 0.36);
            let bg = if dark { lo } else { hi };
            let target = if dark { 0.0 } else { 255.0 };
            let chroma = fill.iter().max().unwrap() - fill.iter().min().unwrap();
            let steps = if chroma > 150 { 2 } else { 12 };
            for step in 1..=steps {
                if contrast(luminance(fill), bg) >= target_contrast {
                    break;
                }
                fill = region
                    .fill
                    .map(|v| (v as f32 + (target - v as f32) * step as f32 / 12.0).round() as u8);
            }
            if contrast(luminance(fill), bg) >= target_contrast {
                outline = None;
            } else {
                fill = region.fill;
            }
        }
    }
    if let Some(stroke) = &mut outline {
        if stroke.color == [0; 3] {
            if let Some(accent) = crate::photo::processing::accent(photo, region, size) {
                let limit = if size >= 64.0 * photo.reference_scale {
                    4.0
                } else {
                    6.0
                };
                for step in (4..=12).rev() {
                    let tint = accent.map(|v| (v as u16 * step / 12) as u8);
                    if contrast(fg, luminance(tint)) >= limit {
                        stroke.color = tint;
                        stroke.width = stroke
                            .width
                            .max((size * 0.072).min(6.0 * photo.reference_scale));
                        break;
                    }
                }
            }
        }
    }
    if outline.is_none() && size >= 48.0 * photo.reference_scale {
        let coverage = region.core.as_raw().iter().filter(|&&p| p != 0).count() as f32
            / (region.bbox.width() * region.bbox.height()).max(1.0);
        if matches!(hint, LayoutHint::Heading | LayoutHint::Strip)
            || (hint == LayoutHint::Auto
                && coverage > 0.32
                && size.max(region.glyph_size) > 95.0 * photo.reference_scale)
        {
            outline = Some(OutlineStyle {
                color: fill,
                width: (size * (0.056 * coverage).clamp(0.008, 0.025)).min(4.0),
            });
        }
    }
    TextStyle { fill, outline }
}
