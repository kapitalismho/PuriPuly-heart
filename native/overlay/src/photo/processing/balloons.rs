use super::{Rect, WorkingPhoto};

pub(in crate::photo) struct PaperSpot {
    ink: Rect,
    face: Rect,
    ratio: f32,
    dark: f32,
    pieces: u32,
    owner: Option<u64>,
}

fn surface(b: Rect) -> f32 {
    b.width().max(0.0) * b.height().max(0.0)
}

fn common_area(a: Rect, b: Rect) -> f32 {
    (a.right.min(b.right) - a.left.max(b.left)).max(0.0)
        * (a.bottom.min(b.bottom) - a.top.max(b.top)).max(0.0)
}

fn component(start: usize, w: usize, mark: &mut [u8], pending: &mut Vec<usize>) {
    pending.clear();
    pending.push(start);
    mark[start] = 0;
    let mut k = 0;
    while k < pending.len() {
        let n = pending[k];
        for z in [n - 1, n + 1, n + w, n - w] {
            if mark[z] != 0 {
                mark[z] = 0;
                pending.push(z);
            }
        }
        k += 1;
    }
}

pub(in crate::photo) fn paper_spots(photo: &WorkingPhoto) -> Vec<PaperSpot> {
    let mut all = find_surfaces(photo, false);
    all.extend(find_surfaces(photo, true));
    all
}

fn find_surfaces(photo: &WorkingPhoto, night: bool) -> Vec<PaperSpot> {
    let w = photo.pixels.width() as usize;
    let h = photo.pixels.height() as usize;
    let stride = w + 2;
    let mut flat = vec![0u8; stride * (h + 2)];
    for (x, y, p) in photo.pixels.enumerate_pixels() {
        let lo = p[0].min(p[1]).min(p[2]);
        let hi = p[0].max(p[1]).max(p[2]);
        flat[(y as usize + 1) * stride + x as usize + 1] = u8::from(if night {
            hi <= 78 && hi - lo <= 48
        } else {
            lo >= 162 && (hi as u16 + lo as u16) >= 388
        });
    }
    let mut pending = Vec::new();
    let mut inner = Vec::new();
    let mut signs = Vec::new();
    let mut budget = 3 * w * h;
    for first in stride..stride * (h + 1) {
        if flat[first] == 0 {
            continue;
        }
        component(first, stride, &mut flat, &mut pending);
        let count = pending.len();
        if count * 10000 < w * h * 9 || count * 100 > w * h * 19 {
            continue;
        }
        let (mut l, mut t, mut r, mut b) = (w, h, 0, 0);
        for &v in &pending {
            let (x, y) = (v % stride - 1, v / stride - 1);
            l = l.min(x);
            t = t.min(y);
            r = r.max(x + 1);
            b = b.max(y + 1);
        }
        let (a, c) = (r - l, b - t);
        if a.min(c) * 1000 < w.max(h) * 18 || l == 0 || t == 0 || r == w || b == h || c <= a {
            continue;
        }
        if count * 100 < 53 * a * c || budget < a * c {
            continue;
        }
        budget -= a * c;
        let dx = a + 4;
        let mut holes = vec![0u8; dx * (c + 4)];
        for j in 1..c + 3 {
            holes[j * dx + 1..j * dx + a + 3].fill(1);
        }
        for &v in &pending {
            holes[(v / stride + 1 - t) * dx + v % stride + 1 - l] = 0;
        }
        component(dx + 1, dx, &mut holes, &mut inner);
        let mut total = 0;
        let mut inside = 0;
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
        for y in t..b {
            for x in l..r {
                let idx = (2 + y - t) * dx + 2 + x - l;
                if holes[idx] == 0 {
                    continue;
                }
                inside += 1;
                let p = photo.pixels.get_pixel(x as u32, y as u32);
                let text = if night {
                    p[0].min(p[1]).min(p[2]) >= 164
                } else {
                    p[0].max(p[1]).max(p[2]) < 150
                };
                if !text {
                    holes[idx] = 0;
                    continue;
                }
                x0 = x0.min(x);
                x1 = x1.max(x + 1);
                y0 = y0.min(y);
                y1 = y1.max(y + 1);
                total += 1usize;
            }
        }
        if total == 0 || total * 1000 < 11 * (count + inside) || total * 100 > 39 * (count + inside)
        {
            continue;
        }
        let square = (x1 - x0) * (y1 - y0);
        if square * 100 < 18 * a * c
            || square * 100000 < 45 * w * h
            || (y1 - y0) * 10 < 21 * (x1 - x0)
        {
            continue;
        }
        let dark = total as f32 / square as f32;
        if !(0.078..=0.365).contains(&dark) {
            continue;
        }
        let mut pieces = 0;
        for v in dx..holes.len() - dx {
            if holes[v] != 0 {
                component(v, dx, &mut holes, &mut inner);
                if inner.len() >= 6 {
                    pieces += 1;
                }
            }
        }
        if pieces < 6 {
            continue;
        }
        let rect = |l, t, r, b| Rect {
            left: l as f32,
            top: t as f32,
            right: r as f32,
            bottom: b as f32,
        };
        signs.push(PaperSpot {
            ink: rect(x0, y0, x1, y1),
            face: rect(l, t, r, b),
            ratio: count as f32 / (a * c) as f32,
            dark,
            pieces,
            owner: None,
        });
    }
    signs
}

pub(in crate::photo) fn printed_balloon(
    spots: &mut [PaperSpot],
    bounds: Rect,
    id: u64,
) -> Option<Rect> {
    let mut scored = Vec::new();
    let mut edges = Vec::new();
    let mut used = 0;
    for (i, s) in spots.iter().enumerate() {
        if s.owner.is_some_and(|x| x != id) {
            used += 1;
            continue;
        }
        let ink = s.ink;
        let shared = common_area(ink, bounds);
        let hit = shared / surface(ink).min(surface(bounds)).max(1.0);
        let cover = shared / surface(ink).max(1.0);
        let iou = shared / (surface(ink) + surface(bounds) - shared).max(1.0);
        if hit >= 0.42 && cover >= 0.38 && iou >= 0.085 {
            scored.push((0.33 * hit + 0.37 * cover + 0.30 * iou, i, cover));
            continue;
        }
        if s.ratio < 0.60
            || s.pieces < 10
            || s.dark < 0.09
            || s.dark >= 0.32
            || ink.height() < ink.width() * 2.3
        {
            continue;
        }
        let yrange = ink.bottom.min(bounds.bottom) - ink.top.max(bounds.top);
        let gap = (ink.left - bounds.right)
            .max(bounds.left - ink.right)
            .max(0.0);
        let relative = surface(ink) / surface(bounds).max(1.0);
        if common_area(s.face, bounds) < 0.055 * surface(s.face).min(surface(bounds))
            || yrange < 0.61 * ink.height()
            || yrange < 0.76 * bounds.height()
            || gap > 0.12 * yrange
            || !(0.29..1.4).contains(&relative)
        {
            continue;
        }
        edges.push(i);
    }
    scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let (i, coverage) = if let Some(&(score, i, cov)) = scored.first() {
        if scored.len() >= 2 && score - scored[1].0 < 0.115 {
            return None;
        }
        if score
            < if used >= 2 && scored.len() == 1 {
                0.36
            } else {
                0.56
            }
        {
            return None;
        }
        (i, cov)
    } else if used >= 3 && edges.len() == 1 {
        (edges[0], 0.0)
    } else {
        return None;
    };
    let site = &mut spots[i];
    site.owner = Some(id);
    let ink = site.ink;
    let pad = (ink.width().min(ink.height()) * 0.054).max(2.0);
    let limit = Rect {
        left: (ink.left - pad).max(site.face.left),
        right: (ink.right + pad).min(site.face.right),
        top: (ink.top - pad).max(site.face.top),
        bottom: (ink.bottom + pad).min(site.face.bottom),
    };
    let ratio = surface(limit) / surface(bounds).max(1.0);
    if ratio > 0.44 && ratio < 1.95 && coverage > 0.83 {
        return None;
    }
    Some(limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};
    use std::sync::Arc;

    fn page(invert: bool) -> WorkingPhoto {
        let paper = if invert { 30 } else { 240 };
        let mut image = RgbImage::from_pixel(480, 480, Rgb([70, 90, 120]));
        for y in 90..350 {
            for x in 160..240 {
                let ink = (184..216).contains(&x) && (115..331).contains(&y) && (y - 115) % 18 < 5;
                let value = if ink { 255 - paper } else { paper };
                image.put_pixel(x, y, Rgb([value; 3]));
            }
        }
        WorkingPhoto::new(Arc::new(image), [480, 480]).unwrap()
    }

    #[test]
    fn a_broad_bubble_can_snap_to_one_enclosed_column_but_cannot_steal_another_blocks_ink() {
        let bounds = Rect {
            left: 80.0,
            right: 275.0,
            top: 90.0,
            bottom: 345.0,
        };
        for invert in [false, true] {
            let photo = page(invert);
            let mut spots = paper_spots(&photo);
            let region = printed_balloon(&mut spots, bounds, 1).unwrap();
            assert!(region.left > 160.0 && region.left < 184.0);
            assert!(region.right > 216.0 && region.right < 240.0);
            assert!(printed_balloon(&mut spots, bounds, 2).is_none());
            assert_eq!(printed_balloon(&mut spots, bounds, 1), Some(region));
            spots.extend(paper_spots(&photo));
            assert!(printed_balloon(&mut spots, bounds, 1).is_none());
        }
    }
}
