use super::*;
use graphics::{Column, STRIDE};
use oracle::{Observation, Witness};
use puripuly_heart_overlay::{CaptionBlockVariant, CaptionChannel, RenderedFrame, ScrollSource};
use reference_tests::{canonical, compose, plain, raw};

pub(super) fn observe(
    g: &mut Gpu,
    s: &ScrollSource,
    f: &RenderedFrame,
    expected: f64,
) -> Result<Observation> {
    let column = g.capture_column(s)?;
    let pixels = g.pixels(f)?;
    let validation = g.validate(f, &column, expected, &pixels)?;
    assert!((expected - f.sampled_shift()).abs() < 1e-8);
    Ok(Observation {
        column: std::rc::Rc::new(column),
        pixels,
        validation,
    })
}
pub(super) fn transition(
    a: &ScrollSource,
    old: &RenderedFrame,
    before: &Observation,
    b: &ScrollSource,
    new: &RenderedFrame,
    after: &Observation,
    delta: i32,
) -> Result<Value> {
    let side = |source: &ScrollSource, frame: &RenderedFrame, image, i| Witness {
        image,
        shift: frame.sampled_shift(),
        ink: source.turn_ink(i).unwrap(),
        other: source.turn_ink(1 - i),
        direct: source.canonical_exception(),
        frame_id: frame.pose_serial().unwrap(),
    };
    oracle::handoff(
        side(a, old, before, 1),
        side(b, new, after, 0),
        delta,
        false,
    )
}
fn binding(f: &RenderedFrame, o: &Observation) -> Value {
    let mut v = o.validation["source_oracle"].clone();
    v["sampled_shift_px"] = json!(f.sampled_shift());
    v["visible_ink"] = o.validation["visible_ink"].clone();
    v
}
#[tokio::test]
async fn independently_requested_fractional_pose_is_exact_across_both_outputs_and_rejects_false_tags(
) -> Result<()> {
    let mut gpu = Gpu::new(None, 1., true, true)?;
    let g = gpu.geometry;
    let old = gpu.prepare(
        graphics::blocks(
            &[
                plain("Wrong previous text", false),
                plain("More previous text", true),
            ],
            g,
        ),
        true,
    )?;
    let erroneous = compose(&mut gpu, &old, 0.5).await?;
    let stale = gpu.pixels(&erroneous)?;
    let src = gpu.prepare(
        graphics::blocks(
            &[plain("Winding road", false), plain("Second caption", true)],
            g,
        ),
        true,
    )?;
    let rest = compose(&mut gpu, &src, 0.).await?;
    observe(&mut gpu, &src, &rest, 0.)?;
    let requested = 0.5;
    let a = compose(&mut gpu, &src, requested).await?;
    let before = observe(&mut gpu, &src, &a, requested)?;
    let b = compose(&mut gpu, &src, requested).await?;
    let after = observe(&mut gpu, &src, &b, requested)?;
    assert_ne!(a.output_index(), b.output_index());
    assert!(before.pixels == after.pixels);
    assert!(before.validation["visible_ink"].as_u64().unwrap() > 0);
    let wrong = gpu.renderer.compose_scroll_pose(&src, requested + 1.)?;
    gpu.ready(false, &ReadinessCancellation::default()).await?;
    let wrong_pixels = gpu.pixels(&wrong)?;
    assert!(gpu.pixels(&b)? == after.pixels);
    // Lie with a matching source, output and pose tag: only the actual image can reject it.
    let reject = |r: Result<Value>| -> Result<Value> {
        let err = r.err().ok_or("counterfeit pixels accepted")?;
        Ok(json!({"rejected":true,"error":err.to_string()}))
    };
    let row = reject(gpu.validate(&b, &after.column, requested, &wrong_pixels))?;
    let stale = reject(gpu.validate(&b, &after.column, requested, &stale))?;
    let mut altered = after.pixels.clone();
    let at = altered
        .chunks_exact(4)
        .enumerate()
        .find(|(i, p)| {
            p[3] == 255
                && after.column.row((*i / WIDTH as usize) as i32)[(*i % WIDTH as usize) * 4 + 3]
                    == 255
                && after.column.row((*i / WIDTH as usize) as i32 - 1)[(*i % WIDTH as usize) * 4 + 3]
                    == 255
        })
        .unwrap()
        .0
        * 4
        + 3;
    altered[at] -= 1;
    let equal = reject(gpu.validate(&b, &after.column, requested, &altered))?;
    content::receipt(
        "same_source_fronts",
        "divider-fractional",
        1.,
        g.height,
        json!({"generation":src.generation(),"frames":[binding(&a,&before),binding(&b,&after)],"changed_pixels":0,"negative_controls":{"wrong_row":row,"stale_source":stale,"equal_neighbor":equal}}),
        &[("a", &before.pixels), ("b", &after.pixels)],
    )
}
fn registered(c: &Column, (top, bottom): (i32, i32)) -> Vec<u8> {
    (top..bottom)
        .flat_map(|y| c.row(y).iter().copied())
        .collect()
}
fn count(bytes: &[u8]) -> usize {
    bytes.chunks_exact(4).filter(|p| p[3] != 0).count()
}
fn role_split(reference: &[u8], (top, bottom): (i32, i32), origin: f32) -> Result<i32> {
    let mut gaps = Vec::new();
    let mut end = None;
    for y in top..bottom {
        if count(&reference[y as usize * STRIDE..(y as usize + 1) * STRIDE]) > 0 {
            if let Some(e) = end {
                if y > e {
                    gaps.push((e + y) / 2);
                }
            }
            end = Some(y + 1);
        }
    }
    gaps.into_iter()
        .min_by(|a, b| ((*a as f32 - origin).abs()).total_cmp(&(*b as f32 - origin).abs()))
        .ok_or_else(|| "no separation between primary and secondary source ink".into())
}
#[tokio::test]
async fn moving_active_self_secondary_is_bound_to_both_sources_stock_roles_and_final_rest(
) -> Result<()> {
    for (scale, ns) in [(1., 96_000_000), (1.2, 99_999_999)] {
        let mut gpu = Gpu::new(None, scale, true, true)?;
        let mut stock = Gpu::new(None, scale, false, true)?;
        let mut off = Gpu::new(None, scale, false, true)?;
        let g = gpu.geometry;
        let scenes: Vec<_> = steps("reuse")
            .into_iter()
            .filter_map(|s| s.input)
            .map(|t| {
                let mut b = graphics::blocks(&t, g);
                for v in &mut b {
                    if v.id == "C:1" {
                        v.block_variant = CaptionBlockVariant::ActiveSelf;
                        v.channel = Some(CaptionChannel::SelfChannel);
                    }
                }
                g.place(&mut b);
                b
            })
            .collect();
        let old_block = &scenes[1][1];
        let new_block = &scenes[2][0];
        assert_eq!(
            (
                &old_block.id,
                &old_block.occupant_key,
                old_block.occupant_generation,
                &old_block.primary_text,
                &old_block.secondary_text
            ),
            (
                &new_block.id,
                &new_block.occupant_key,
                new_block.occupant_generation,
                &new_block.primary_text,
                &new_block.secondary_text
            )
        );
        let initial = ScrollScene::default().prepare(&scenes[0], g, true);
        canonical(&mut gpu, scenes[0].clone(), false).await?;
        canonical(&mut off, scenes[0].clone(), false).await?;
        let mut moving = initial.prepare(&scenes[1], g, true);
        let old = gpu.prepare(scenes[1].clone(), false)?;
        let preview = compose(&mut gpu, &old, 0.).await?;
        assert!(canonical(&mut off, scenes[1].clone(), false).await? == gpu.pixels(&preview)?);
        let period = Duration::from_secs_f64(1. / 90.);
        let origin = Instant::now();
        let at = origin + Duration::from_nanos(ns);
        compose(&mut gpu, &old, moving.shift).await?;
        moving.published(origin, period);
        let shift = moving.sample(at, period).unwrap();
        let before = compose(&mut gpu, &old, shift).await?;
        let expected =
            g.pitch as f64 * (1. - puripuly_heart_overlay::basic_scroll::progress(ns as f64 / 1e6));
        assert!(expected.fract() > 0.);
        let a = observe(&mut gpu, &old, &before, expected)?;
        let mut next = moving.prepare(&scenes[2], g, true);
        let new = gpu.prepare(scenes[2].clone(), false)?;
        let handoff = before.sampled_shift() + g.pitch as f64;
        let after = compose(&mut gpu, &new, next.shift).await?;
        next.published(at, period);
        let b = observe(&mut gpu, &new, &after, handoff)?;
        assert_ne!(old.generation(), new.generation());
        assert_ne!(before.output_index(), after.output_index());
        assert!(gpu.pixels(&before)? == a.pixels);
        let diff = transition(&old, &before, &a, &new, &after, &b, -g.pitch)?;
        let mut roles = Vec::new();
        let mut independent = Vec::new();
        let mut splits = Vec::new();
        for (s, i, o, f, block) in [
            (&old, 1, &a, &before, old_block),
            (&new, 0, &b, &after, new_block),
        ] {
            let ink = s.turn_ink(i).unwrap();
            let other = s.turn_ink(1 - i).unwrap();
            assert!(other.1 + 2 <= ink.0 || ink.1 + 2 <= other.0);
            assert!(ink.0 >= 0 && ink.1 <= g.height as i32);
            let reference = raw(&mut stock, vec![block.clone()], false).await?;
            assert_eq!(
                count(&reference),
                count(&reference[ink.0 as usize * STRIDE..ink.1 as usize * STRIDE])
            );
            let layout = &s.layout().visible_blocks[i];
            assert_eq!(
                (layout.block_variant, layout.channel),
                (
                    CaptionBlockVariant::ActiveSelf,
                    Some(CaptionChannel::SelfChannel)
                )
            );
            assert!(!layout.truncated_primary && !layout.truncated_secondary);
            assert!(layout.primary_lines.len() > 1);
            assert_eq!(
                layout.secondary_line.as_ref().unwrap().text,
                "请在下一站下车，然后一起看地图。"
            );
            let cut = role_split(
                &reference,
                ink,
                layout.secondary_line.as_ref().unwrap().origin_y * 0.75,
            )?;
            let mut checked = json!({});
            for (role, (top, bottom)) in [("primary", (ink.0, cut)), ("secondary", (cut, ink.1))] {
                let src = registered(&o.column, (top, bottom));
                let r = content::independent_stock_role(
                    &reference[top as usize * STRIDE..bottom as usize * STRIDE],
                    &src,
                )?;
                let y0 = (top as f64 + f.sampled_shift())
                    .round()
                    .clamp(0., g.height as f64) as usize;
                let y1 = (bottom as f64 + f.sampled_shift())
                    .round()
                    .clamp(0., g.height as f64) as usize;
                let visible = count(&o.pixels[y0 * STRIDE..y1 * STRIDE]);
                assert!(visible > 0 && r["ink"].as_u64().unwrap() > 0);
                checked[role] = r;
                checked[format!("moving_{role}_ink")] = json!(visible);
            }
            splits.push(cut);
            independent.push(reference);
            roles.push(checked);
        }
        let zero = next
            .sample(at + Duration::from_millis(220), period)
            .unwrap();
        assert_eq!((zero, next.next_due), (0., None));
        let final_frame = compose(&mut gpu, &new, zero).await?;
        let settled = gpu.pixels(&final_frame)?;
        assert!(canonical(&mut off, scenes[2].clone(), false).await? == settled);
        let layout = &new.layout().visible_blocks[0];
        let v = json!({"variant":"ActiveSelf","primary_lines":layout.primary_lines.iter().map(|l|&l.text).collect::<Vec<_>>(),"secondary_text":layout.secondary_line.as_ref().unwrap().text,"full_primary_ink":roles[1]["primary"]["ink"],"full_secondary_ink":roles[1]["secondary"]["ink"],"moving_primary_ink":roles[1]["moving_primary_ink"],"moving_secondary_ink":roles[1]["moving_secondary_ink"],"source":diff["attribution"]["source"],"stock":roles[1],"stock_before":roles[0],"frames":[binding(&before,&a),binding(&after,&b)],"attribution":diff["attribution"],"handoff":diff,"matched_rest_bytes":settled.len(),"column_tops":[a.column.top,b.column.top],"turn_ink":[old.turn_ink(1),new.turn_ink(0)],"role_splits":splits});
        content::receipt(
            "active_self",
            "wrapped-active-secondary",
            scale,
            g.height,
            v,
            &[
                ("source_before", &a.column.pixels),
                ("source_after", &b.column.pixels),
                ("output_before", &a.pixels),
                ("output_after", &b.pixels),
                ("stock_before", &independent[0]),
                ("stock", &independent[1]),
                ("settled", &settled),
            ],
        )?;
    }
    Ok(())
}
