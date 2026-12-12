use super::{ErasePatch, PreparedRegion, RgbImage, WorkingPhoto};

pub(super) fn finish_paper(
    photo: &WorkingPhoto,
    region: &PreparedRegion,
    erase_source: &RgbImage,
    patch: &mut ErasePatch,
) {
    let b = region.bbox;
    let canvas = (photo.pixels.width() * photo.pixels.height()) as f32;
    if region.source_lines < 4
        || b.width() * b.height() < canvas * 0.10
        || b.height() > b.width()
        || b.height() < 0.18 * photo.pixels.height() as f32
    {
        return;
    }
    let roi = region.roi;
    let l = (b.left - roi.x as f32).floor().max(1.0) as u32;
    let t = (b.top - roi.y as f32).floor().max(1.0) as u32;
    let r = ((b.right - roi.x as f32).ceil() as u32).min(roi.width - 1);
    let d = ((b.bottom - roi.y as f32).ceil() as u32).min(roi.height - 1);
    if r <= l + 40 || d <= t + 40 {
        return;
    }
    let step = (52.0 * photo.reference_scale).clamp(25.0, 66.0) as u32;
    let nx = (r - l).div_ceil(step);
    let ny = (d - t).div_ceil(step);
    let at = |x: u32, y: u32| {
        let q = patch.pixels.get_pixel(x, y);
        if q[3] == 0 {
            erase_source.get_pixel(roi.x + x, roi.y + y).0
        } else {
            [q[0], q[1], q[2]]
        }
    };
    let fg = region.fill.map(f32::from);
    let mut grid = Vec::<[f32; 3]>::new();
    let index = |x: u32, y: u32| (y * nx + x) as usize;
    let mut noisy = 0;
    let mut total = 0;
    let mut ghosts = 0;
    let mut real_ink = 0;
    let mut distinct = 0;
    let mut values = [
        Vec::<u8>::with_capacity(256),
        Vec::<u8>::with_capacity(256),
        Vec::<u8>::with_capacity(256),
    ];
    let delta =
        |a: [f32; 3], b: [f32; 3]| (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0f32, f32::max);
    let factor = |p: [u8; 3], base: [f32; 3]| {
        let q = p.map(f32::from);
        let mut sum = 0.0;
        let mut energy = 1.0;
        for i in 0..3 {
            let u = fg[i] - base[i];
            sum += u * (q[i] - base[i]);
            energy += u * u;
        }
        let z = sum / energy;
        let err = delta(q, std::array::from_fn(|i| base[i] + z * (fg[i] - base[i])));
        (z, err)
    };
    for iy in 0..ny {
        for ix in 0..nx {
            let x0 = l + ix * (r - l) / nx;
            let x1 = l + (ix + 1) * (r - l) / nx;
            let y0 = t + iy * (d - t) / ny;
            let y1 = t + (iy + 1) * (d - t) / ny;
            for a in &mut values {
                a.clear();
            }
            for y in (y0..y1).step_by(3) {
                for x in (x0..x1).step_by(3) {
                    let p = at(x, y);
                    for k in 0..3 {
                        values[k].push(p[k]);
                    }
                }
            }
            let base = std::array::from_fn(|k| {
                let a = &mut values[k];
                let n = a.len() / 2;
                *a.select_nth_unstable(n).1 as f32
            });
            if delta(base, fg) > 68.0 {
                distinct += 1;
            }
            if ix > 0 && delta(base, grid[index(ix - 1, iy)]) > 42.0 {
                noisy += 6;
            }
            if iy > 0 && delta(base, grid[index(ix, iy - 1)]) > 42.0 {
                noisy += 6;
            }
            for y in (y0..y1).step_by(4) {
                for x in (x0..x1).step_by(4) {
                    total += 1;
                    let (s, e) = factor(at(x, y), base);
                    if e > 19.0 || !(-0.22..=1.26).contains(&s) {
                        noisy += 1;
                    }
                    if s > 0.27 && e < 16.0 {
                        ghosts += 1;
                    }
                    let (i, u) = factor(photo.pixels.get_pixel(roi.x + x, roi.y + y).0, base);
                    if i > 0.54 && u < 18.0 {
                        real_ink += 1;
                    }
                }
            }
            grid.push(base);
        }
    }
    if distinct * 100 < nx * ny * 94
        || noisy * 100 > total * 3
        || real_ink * 100 < total * 3
        || ghosts * 400 < total
        || ghosts * 10 > real_ink * 9
        || real_ink * 2 > total
    {
        return;
    }
    let sample = |x: u32, y: u32| {
        let u = (((x - l) as f32 + 0.5) * nx as f32 / (r - l) as f32 - 0.5).max(0.0);
        let v = (((y - t) as f32 + 0.5) * ny as f32 / (d - t) as f32 - 0.5).max(0.0);
        let a = u as u32;
        let c = v as u32;
        let b = (a + 1).min(nx - 1);
        let d = (c + 1).min(ny - 1);
        let u = u.fract();
        let v = v.fract();
        std::array::from_fn(|i| {
            let x0 = grid[index(a, c)][i] * (1.0 - u) + grid[index(b, c)][i] * u;
            let x1 = grid[index(a, d)][i] * (1.0 - u) + grid[index(b, d)][i] * u;
            x0 * (1.0 - v) + x1 * v
        })
    };
    for y in t..d {
        for x in l..r {
            let q = patch.pixels.get_pixel_mut(x, y);
            let before = if q[3] == 0 {
                erase_source.get_pixel(roi.x + x, roi.y + y).0
            } else {
                [q[0], q[1], q[2]]
            };
            let base = sample(x, y);
            let (a, error) = factor(before, base);
            if !(0.048..=1.26).contains(&a) || error > 20.0 {
                continue;
            }
            let mix = ((a - 0.048) * 12.0).min(1.0);
            for k in 0..3 {
                q[k] = (base[k] * mix + before[k] as f32 * (1.0 - mix)).round() as u8;
            }
            q[3] = 255;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::photo::processing::{PixelRect, Rect};
    use image::{GrayImage, Rgb, Rgba, RgbaImage};
    use std::sync::Arc;

    #[test]
    fn paper_cleanup_removes_ink_residue_but_leaves_colored_art_alone() {
        let roi = PixelRect {
            x: 0,
            y: 0,
            width: 300,
            height: 150,
        };
        let region = PreparedRegion {
            bbox: Rect {
                left: 5.0,
                top: 5.0,
                right: 295.0,
                bottom: 145.0,
            },
            roi,
            core: GrayImage::new(300, 150),
            recovered: GrayImage::new(300, 150),
            glyph_size: 15.0,
            source_lines: 6,
            fill: [25; 3],
            erase: None,
            mask_ms: 0.0,
            erase_ms: 0.0,
        };
        let mut source = RgbImage::from_pixel(300, 150, Rgb([220; 3]));
        let mut pixels = RgbaImage::new(300, 150);
        for y in 5..145 {
            if (y - 5) % 20 >= 4 {
                continue;
            }
            for x in 10..290 {
                source.put_pixel(x, y, Rgb([25; 3]));
                let gray = if x < 80 { 125 } else { 220 };
                pixels.put_pixel(x, y, Rgba([gray, gray, gray, 255]));
            }
        }
        source.put_pixel(160, 79, Rgb([250, 65, 10]));
        let work = WorkingPhoto::new(Arc::new(source), [300, 150]).unwrap();
        let mut artwork = ErasePatch {
            rect: roi,
            pixels: pixels.clone(),
        };
        for y in 5..145 {
            for x in 180..280 {
                artwork.pixels.put_pixel(x, y, Rgba([250, 65, 10, 255]));
            }
        }
        let original = artwork.pixels.clone();
        finish_paper(&work, &region, &work.pixels, &mut artwork);
        assert_eq!(artwork.pixels, original);

        let mut paper = ErasePatch { rect: roi, pixels };
        finish_paper(&work, &region, &work.pixels, &mut paper);
        assert_eq!(paper.pixels.get_pixel(40, 45).0, [220, 220, 220, 255]);
        assert_eq!(paper.pixels.get_pixel(160, 79)[3], 0);
    }
}
