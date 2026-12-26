//! Compare registered stock glyph content across semantic renders, not two presentations of the same raster.
use super::{difference::Difference, *};
use std::collections::BTreeSet;
#[cfg(test)]
use std::path::Path;

// Label 8-connected mask components only when the mask actually changes. Overlap must be
// one-to-one and each matched component must retain its extent in the canonical coordinate system.
fn components(bytes: &[u8], opaque: bool) -> (Vec<u32>, Vec<[usize; 4]>) {
    let w = WIDTH as usize;
    let h = bytes.len() / 4 / w;
    let mut ids = vec![0; w * h];
    let mut boxes = vec![[0; 4]];
    let mut stack = Vec::new();
    let inside = |i: usize| {
        if opaque {
            bytes[i * 4 + 3] == 255
        } else {
            bytes[i * 4 + 3] != 0
        }
    };
    for i in 0..w * h {
        if ids[i] != 0 || !inside(i) {
            continue;
        }
        let id = boxes.len() as u32;
        ids[i] = id;
        stack.push(i);
        let mut r = [i % w, i / w, i % w + 1, i / w + 1];
        while let Some(p) = stack.pop() {
            let (x, y) = (p % w, p / w);
            r = [r[0].min(x), r[1].min(y), r[2].max(x + 1), r[3].max(y + 1)];
            for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let j = yy * w + xx;
                    if ids[j] == 0 && inside(j) {
                        ids[j] = id;
                        stack.push(j);
                    }
                }
            }
        }
        boxes.push(r);
    }
    (ids, boxes)
}
fn component_changes(a: &[u8], b: &[u8], opaque: bool) -> (usize, usize) {
    let (a, ab) = components(a, opaque);
    let (b, bb) = components(b, opaque);
    let edges: BTreeSet<_> = a
        .iter()
        .zip(&b)
        .filter_map(|(&x, &y)| (x != 0 && y != 0).then_some((x as usize, y as usize)))
        .collect();
    let mut left = vec![0u32; ab.len()];
    let mut right = vec![0u32; bb.len()];
    let mut moved = 0;
    for (x, y) in edges {
        left[x] += 1;
        right[y] += 1;
        moved += usize::from(ab[x] != bb[y]);
    }
    (
        left[1..]
            .iter()
            .chain(&right[1..])
            .filter(|&&n| n != 1)
            .count(),
        moved,
    )
}
/// Both arrays are in the same physical grid and describe the same unoccluded glyphs.
/// No channel tolerance, IoU threshold, or known-fixture allowance is used here.
pub(super) fn qualify(a: &[u8], b: &[u8]) -> Result<Value> {
    let d = Difference::between(a, b, |_| true);
    let mut r = serde_json::to_value(&d)?;
    let mut flat = 0;
    let mut unmatched = 0;
    let mut displaced = 0;
    if d.changed_pixels != 0 {
        let w = WIDTH as usize;
        let h = a.len() / 4 / w;
        for (i, (&x, &y)) in a.iter().zip(b).enumerate().filter(|(_, (x, y))| x != y) {
            let px = i / 4 % w;
            let py = i / 4 / w;
            let c = i % 4;
            // A changed solid stroke, blank background or solid glyph interior isn't a raster edge.
            let mut ga = false;
            let mut gb = false;
            for yy in py.saturating_sub(1)..=(py + 1).min(h - 1) {
                for xx in px.saturating_sub(1)..=(px + 1).min(w - 1) {
                    let j = (yy * w + xx) * 4 + c;
                    ga |= a[j] != x;
                    gb |= b[j] != y;
                }
            }
            flat += usize::from(!ga || !gb);
        }
        for (opaque, lost, gained) in [
            (false, "lost_nonzero", "gained_nonzero"),
            (true, "lost_opaque", "gained_opaque"),
        ] {
            if r[lost] != 0 || r[gained] != 0 {
                let (u, m) = component_changes(a, b, opaque);
                unmatched += u;
                displaced += m;
            }
        }
    }
    r["flat_channel_changes"] = json!(flat);
    r["unmatched_components"] = json!(unmatched);
    r["displaced_components"] = json!(displaced);
    if flat + unmatched + displaced != 0 {
        return Err(format!(
            "changed flat content, missing/split/merged glyph component, or displaced extent: {r}"
        )
        .into());
    }
    Ok(r)
}
#[cfg(test)]
pub(super) fn compare_stock(reference: &[u8], captured: &[u8], exact: bool) -> Result<Value> {
    let comparison = qualify(reference, captured)?;
    if comparison["ink"] == 0 || comparison["lost_nonzero"] != 0 {
        return Err(format!("missing independent stock ink: {comparison}").into());
    }
    if exact && comparison["changed_pixels"] != 0 {
        return Err(format!("nonexact direct stock control: {comparison}").into());
    }
    Ok(comparison)
}
#[cfg(test)]
pub(super) fn receipt(
    kind: &str,
    fixture: &str,
    scale: f32,
    height: u32,
    mut observation: Value,
    raw: &[(&str, &[u8])],
) -> Result<()> {
    let Some(root) = std::env::var_os("PURIPULY_TRIAL_QUALITY_EVIDENCE") else {
        return Ok(());
    };
    let dir = Path::new(&root);
    std::fs::create_dir_all(dir)?;
    let name = format!("{kind}-{fixture}-{scale}");
    let mut files = observation
        .as_object_mut()
        .unwrap()
        .remove("raw")
        .unwrap_or_else(|| json!({}));
    for &(label, bytes) in raw {
        let file = format!("{name}-{label}.bgra");
        std::fs::write(dir.join(&file), bytes)?;
        files[label] = json!(file);
    }
    observation["case"] = json!(std::thread::current()
        .name()
        .ok_or("test case name unavailable")?);
    observation["kind"] = json!(kind);
    observation["fixture"] = json!(fixture);
    observation["scale"] = json!(scale);
    observation["width"] = json!(WIDTH);
    observation["height"] = json!(height);
    observation["raw"] = files;
    std::fs::write(
        dir.join(format!("{name}.json")),
        serde_json::to_vec_pretty(&observation)?,
    )?;
    Ok(())
}
#[cfg(test)]
pub(super) fn stock(fixture: &str, reference: &[u8], actual: &[u8], exact: bool) -> Result<()> {
    let comparison =
        compare_stock(reference, actual, exact).map_err(|e| format!("{fixture}: {e}"))?;
    receipt(
        "stock_content",
        fixture,
        1.,
        (reference.len() / 4 / WIDTH as usize) as u32,
        json!({"comparison":comparison,"exact_required":exact}),
        &[("reference", reference), ("candidate", actual)],
    )
}
#[cfg(test)]
#[test]
fn content_gate_rejects_deleted_faint_mark_changed_fill_and_displaced_stroke() {
    let w = WIDTH as usize;
    let mut a = vec![0; w * 7 * 4];
    for y in 2..5 {
        for x in 20..27 {
            a[(y * w + x) * 4..(y * w + x + 1) * 4].fill(200);
        }
    }
    a[(w + 3) * 4 + 3] = 1;
    let mut b = a.clone();
    b[(w + 3) * 4 + 3] = 0;
    assert!(qualify(&a, &b).is_err());
    b.clone_from(&a);
    b[(3 * w + 23) * 4] = 199;
    assert!(qualify(&a, &b).is_err());
    b.clone_from(&a);
    for y in 2..5 {
        b[y * w * 4..(y + 1) * w * 4].rotate_right(4);
    }
    assert!(qualify(&a, &b).is_err());
}

#[cfg(test)]
#[test]
fn both_stock_routes_reject_displaced_middle_bar_of_connected_glyph() {
    let w = WIDTH as usize;
    let mut reference = vec![0; w * 9 * 4];
    for y in 1..=7 {
        let end = if [1, 4, 7].contains(&y) { 17 } else { 11 };
        reference[(y * w + 10) * 4..(y * w + end) * 4].fill(255);
    }
    let mut displaced = reference.clone();
    displaced[(4 * w + 11) * 4..(4 * w + 17) * 4].fill(0);
    displaced[(5 * w + 11) * 4..(5 * w + 17) * 4].fill(255);
    let structural = qualify(&reference, &displaced).unwrap();
    assert_eq!(structural["changed_pixels"], 12);
    assert_eq!(structural["lost_nonzero"], 6);
    assert_eq!(structural["gained_nonzero"], 6);
    assert!(compare_stock(&reference, &displaced, false).is_err());
    assert!(stock("connected-stroke-negative", &reference, &displaced, false).is_err());

    let mut edge = reference.clone();
    edge[(w + 10) * 4..(w + 11) * 4].fill(254);
    edge[(2 * w + 11) * 4..(2 * w + 12) * 4].fill(1);
    let retained = compare_stock(&reference, &edge, false).unwrap();
    assert_eq!(retained["lost_nonzero"], 0);
    assert_eq!(retained["gained_nonzero"], 1);
    assert_eq!(retained["lost_opaque"], 1);
    assert!(compare_stock(&reference, &edge, true).is_err());
}
