use super::{Rect, WorkingPhoto};

pub(super) fn code_margin(photo: &WorkingPhoto, b: Rect) -> Rect {
    if b.height() < 40.0
        || b.width() < 40.0
        || b.width().max(b.height())
            < photo.pixels.width().min(photo.pixels.height()) as f32 * 0.075
    {
        return b;
    }
    let reach = 0.20 * b.width().min(b.height());
    let l = (b.left - reach).max(0.0) as i32;
    let t = (b.top - reach).max(0.0) as i32;
    let r = ((b.right + reach).ceil() as i32).min(photo.pixels.width() as i32);
    let d = ((b.bottom + reach).ceil() as i32).min(photo.pixels.height() as i32);
    if r <= l || d <= t {
        return b;
    }
    let dark = |x: i32, y: i32| {
        let p = photo.pixels.get_pixel(x as u32, y as u32);
        (p[0] as i32 + p[1] as i32 * 2 + p[2] as i32) < 516
    };
    let ring = |a: [i32; 5]| {
        let u = a.iter().sum::<i32>() as f32 / 7.0;
        u >= 1.0
            && (a[2] as f32 - 3.0 * u).abs() < 1.18 * u
            && [a[0], a[1], a[3], a[4]]
                .iter()
                .all(|&x| x > 0 && (x as f32 - u).abs() < 0.77 * u)
    };
    let mut marks: Vec<(f32, f32, f32, i32)> = Vec::new();
    for y in t..d {
        let mut a = [0; 5];
        let mut ink = false;
        for x in l..r {
            let on = dark(x, y);
            if on != ink {
                if ink && ring(a) {
                    let mid = x - a[4] - a[3] - a[2] / 2 - 1;
                    let w = a.iter().sum::<i32>();
                    if w < (r - l) / 2
                        && w < (d - t) / 2
                        && mid > l + 1
                        && mid < r - 1
                        && dark(mid, y)
                    {
                        let mut v = [0; 5];
                        for step in [-1, 1] {
                            let mut p = if step < 0 { y - 1 } else { y };
                            let mut k = 2;
                            let mut state = true;
                            while p >= t && p < d && (p - y).abs() < w {
                                if dark(mid, p) != state {
                                    k += step;
                                    state = !state;
                                }
                                if !(0..=4).contains(&k) {
                                    break;
                                }
                                v[k as usize] += 1;
                                p += step;
                            }
                        }
                        let h = v.iter().sum::<i32>();
                        if ring(v) && h * 3 >= w * 2 && w * 3 >= h * 2 {
                            if let Some(m) = marks.iter_mut().find(|m| {
                                (m.0 - mid as f32).abs() < 0.29 * m.2
                                    && (m.1 - y as f32).abs() < 0.42 * m.2
                                    && (m.2 - 0.5 * (w + h) as f32).abs() < 0.25 * m.2
                            }) {
                                let n = m.3 as f32;
                                m.0 = (m.0 * n + mid as f32) / (n + 1.0);
                                m.1 = (m.1 * n + y as f32) / (n + 1.0);
                                m.2 = (m.2 * n + 0.5 * (w + h) as f32) / (n + 1.0);
                                m.3 += 1;
                            } else if marks.len() < 128 {
                                marks.push((mid as f32, y as f32, 0.5 * (w + h) as f32, 1));
                            }
                        }
                    }
                }
                a.rotate_left(1);
                a[4] = 0;
                ink = on;
            }
            a[4] += 1;
        }
    }
    marks.retain(|m| m.3 >= 2 && m.3 as f32 >= 0.18 * m.2);
    marks.sort_by_key(|m| std::cmp::Reverse(m.3));
    for &(x, y, w, _) in &marks {
        for &(xx, yy, ww, _) in &marks {
            let u = (xx - x).abs();
            if u < 1.65 * w
                || u > 17.5 * w
                || (yy - y).abs() > 0.295 * u
                || (w - ww).abs() > 0.31 * w
            {
                continue;
            }
            for &(vx, vy, vw, _) in &marks {
                if (vx - x).abs() > 0.295 * u
                    || ((vy - y).abs() - u).abs() > 0.20 * u
                    || (w - vw).abs() > 0.31 * w
                {
                    continue;
                }
                if ((xx - x) * (vx - x) + (yy - y) * (vy - y)).abs() > 0.180 * u * u {
                    continue;
                }
                let fx = xx + vx - x;
                let fy = yy + vy - y;
                let top = y.min(yy).min(vy).min(fy);
                let bottom = y.max(yy).max(vy).max(fy);
                let left = x.min(xx).min(vx).min(fx);
                let right = x.max(xx).max(vx).max(fx);
                let cx = 0.5 * (right + left);
                let cy = 0.5 * (top + bottom);
                if cx < b.left || cx > b.right || cy < b.top || cy > b.bottom {
                    continue;
                }
                let close = 0.12 * b.width().max(b.height());
                let lo = left - w * 1.035 - u * 0.137;
                let hi = right + w * 1.035 + u * 0.137;
                let cut_y = if b.height() < 2.0 * b.width() {
                    w * 0.80 + u * 0.065
                } else {
                    w * 0.98 + u * 0.11
                };
                let above = top - cut_y;
                let below = bottom + cut_y;
                if b.height() > b.width() && u > b.width() * 0.342 {
                    let margin = b.height() * 0.138;
                    if above > b.top + margin && bottom + 1.24 * w + 0.285 * u + close > b.bottom {
                        return Rect { bottom: above, ..b };
                    }
                    if below < b.bottom - margin && top - 1.24 * w - 0.285 * u - close < b.top {
                        return Rect { top: below, ..b };
                    }
                }
                if u > b.height() * 0.22
                    && lo > b.left + 0.32 * b.width()
                    && right + w * 1.24 + 0.47 * u + close > b.right
                {
                    return Rect { right: lo, ..b };
                }
                if u > b.height() * 0.22
                    && hi < b.right - 0.32 * b.width()
                    && left - w * 1.24 - 0.47 * u - close < b.left
                {
                    return Rect { left: hi, ..b };
                }
            }
        }
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};
    use std::sync::Arc;

    fn finder(image: &mut RgbImage, left: u32, top: u32) {
        for y in 0..28 {
            for x in 0..28 {
                let edge = x.min(27 - x).min(y.min(27 - y));
                if !(4..8).contains(&edge) {
                    image.put_pixel(left + x, top + y, Rgb([0; 3]));
                }
            }
        }
    }

    #[test]
    fn clips_a_code_at_the_edge_only_for_three_corner_markers() {
        let b = Rect {
            left: 20.0,
            top: 40.0,
            right: 410.0,
            bottom: 230.0,
        };
        let mut page = RgbImage::from_pixel(480, 300, Rgb([255; 3]));
        finder(&mut page, 280, 80);
        finder(&mut page, 360, 80);
        let two = WorkingPhoto::new(Arc::new(page.clone()), [480, 300]).unwrap();
        assert_eq!(code_margin(&two, b), b);
        finder(&mut page, 280, 160);
        let three = WorkingPhoto::new(Arc::new(page), [480, 300]).unwrap();
        let clipped = code_margin(&three, b);
        assert!((225.0..280.0).contains(&clipped.right));
        assert_eq!(
            clipped,
            Rect {
                right: clipped.right,
                ..b
            }
        );
    }
}
