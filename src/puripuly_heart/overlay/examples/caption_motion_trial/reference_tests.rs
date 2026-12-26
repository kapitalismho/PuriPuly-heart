use super::*;
use puripuly_heart_overlay::{CaptionBlock, CaptionPresentation, RenderedFrame, ScrollSource};

pub(super) fn plain(id: &'static str, peer: bool) -> Turn {
    Turn {
        id,
        main: id,
        secondary: "Companion",
        languages: ["en", "en"],
        peer,
        lower_slot: false,
        readings: None,
    }
}
pub(super) async fn compose(g: &mut Gpu, s: &ScrollSource, shift: f64) -> Result<RenderedFrame> {
    let f = g.renderer.compose_scroll_pose(s, shift)?;
    g.ready(false, &ReadinessCancellation::default()).await?;
    assert!(g.renderer.scroll_frame_is_pending(&f));
    g.renderer.commit_scroll_frame(&f);
    Ok(f)
}
pub(super) async fn canonical(g: &mut Gpu, b: Vec<CaptionBlock>, divider: bool) -> Result<Vec<u8>> {
    let s = g.prepare(b, divider)?;
    let f = compose(g, &s, 0.).await?;
    g.pixels(&f)
}
pub(super) async fn raw(g: &mut Gpu, b: Vec<CaptionBlock>, divider: bool) -> Result<Vec<u8>> {
    g.renderer.set_presentation(CaptionPresentation {
        text_scale: g.scale,
        speaker_divider: divider,
        ..Default::default()
    });
    let f = g.renderer.render_blocks(b)?;
    g.ready(true, &ReadinessCancellation::default()).await?;
    if f.width() != WIDTH || f.height() != g.geometry.height {
        return Err("raw viewport did not use matched physical dimensions".into());
    }
    g.pixels(&f)
}
#[tokio::test]
async fn large_and_normal_matched_canonical_rests_are_exact() -> Result<()> {
    for scale in [1., 1.2] {
        let mut a = Gpu::new(None, scale, false, true)?;
        let mut b = Gpu::new(None, scale, true, true)?;
        for step in steps("large") {
            if let Some(turns) = step.input {
                let data = graphics::blocks(&turns, a.geometry);
                let off = canonical(&mut a, data.clone(), false).await?;
                let src = b.prepare(data, false)?;
                let f = compose(&mut b, &src, 63.25).await?;
                assert_eq!(f.sampled_shift(), 63.25);
                let settled = compose(&mut b, &src, 0.).await?;
                difference::exact(&off, &b.pixels(&settled)?, "matched-canonical", |_| true)?;
            }
        }
    }
    Ok(())
}
#[tokio::test]
async fn direct_viewport_and_surviving_arabic_descenders_match_before_motion() -> Result<()> {
    let mut errors = Vec::new();
    for (i, secondary) in ["ٱلرَّحْمَٰنِ", "يۤ", "English", "日本語"].into_iter().enumerate()
    {
        if let Err(error) = descender_redraw(i, secondary).await {
            errors.push(format!("descender-{i}: {error}"));
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("\n").into())
    }
}

async fn descender_redraw(i: usize, secondary: &'static str) -> Result<()> {
    use graphics::STRIDE;
    use oracle::Witness;
    let mut gpu = Gpu::new(None, 1., true, true)?;
    let mut reference = Gpu::new(None, 1., false, true)?;
    let g = gpu.geometry;
    let b = Turn {
        secondary,
        languages: ["en", "ar"],
        ..plain("B", true)
    };
    let c = Turn {
        secondary: "",
        ..plain("C", false)
    };
    let pair = graphics::blocks(&[b, c], g);
    let expected = raw(&mut reference, vec![pair[0].clone()], false).await?;
    let scene = ScrollScene::default().prepare(&pair, g, true);
    let old_source = gpu.prepare(pair, false)?;
    let old_frame = compose(&mut gpu, &old_source, scene.shift).await?;
    let before = quality_tests::observe(&mut gpu, &old_source, &old_frame, 0.)?;
    let insertion = [Turn { id: "older", ..c }, b];
    let data = graphics::blocks(&insertion, g);
    let scene = scene.prepare(&data, g, true);
    let new_source = gpu.prepare(data, false)?;
    let new_frame = compose(&mut gpu, &new_source, scene.shift).await?;
    let upper = oracle::anchor(g, 1., &[b, c], 0);
    let lower = oracle::anchor(g, 1., &insertion, 1);
    let delta = lower - upper;
    assert_eq!(delta, g.pitch);
    let shift = -f64::from(delta);
    let after = quality_tests::observe(&mut gpu, &new_source, &new_frame, shift)?;
    assert_ne!(old_source.generation(), new_source.generation());
    assert_ne!(old_frame.output_index(), new_frame.output_index());
    for (s, index, root, o) in [(&old_source, 0, upper, &before), (&new_source, 1, lower, &after)] {
        let turn = &s.layout().visible_blocks[index];
        assert_eq!((turn.bounds.top_px * 0.75).round() as i32, root);
        assert_eq!(turn.id, b.id);
        assert_eq!(turn.secondary_line.as_ref().unwrap().text, secondary);
        assert!(!turn.truncated_primary && !turn.truncated_secondary && !s.canonical_exception());
        assert_eq!(o.validation["source_compared_bytes"], expected.len());
    }
    let repeat = compose(&mut gpu, &new_source, shift).await?;
    assert_eq!(repeat.source_generation(), new_frame.source_generation());
    assert_ne!(repeat.output_index(), new_frame.output_index());
    assert_ne!(repeat.pose_serial(), new_frame.pose_serial());
    let repeated_pixels = gpu.pixels(&repeat)?;
    let repeat_check = gpu.validate(&repeat, &after.column, shift, &repeated_pixels)?;
    difference::exact(
        &after.pixels,
        &repeated_pixels,
        &format!("descender-{i}-same-source"),
        |_| true,
    )?;
    let ink = old_source.turn_ink(0).unwrap();
    let other = old_source.turn_ink(1).unwrap();
    assert!(0 <= ink.0 && ink.1 <= other.0 && other.1 <= g.height as i32);
    assert!(new_source.turn_ink(0).unwrap().1 <= delta);
    let prefix = ink.1 as usize * STRIDE;
    assert!(expected[prefix..].iter().all(|&v| v == 0));
    let other_bytes = other.0 as usize * STRIDE..other.1 as usize * STRIDE;
    let removed = before.pixels[other_bytes]
        .chunks_exact(4)
        .filter(|p| p[3] != 0)
        .count();
    assert!(removed > 0 && after.pixels[prefix..].iter().all(|&v| v == 0));
    let before_stock =
        content::compare_stock(&expected[..prefix], &before.pixels[..prefix], false)?;
    let stock = content::compare_stock(&expected, &after.pixels, false)?;
    let sec = old_source.layout().visible_blocks[0]
        .secondary_line
        .as_ref()
        .unwrap();
    let secondary_row = (sec.origin_y * 0.75).floor() as usize;
    let secondary_ink = expected[secondary_row * STRIDE..prefix]
        .chunks_exact(4)
        .filter(|p| p[3] != 0)
        .count();
    assert!(secondary_ink > 0);
    let handoff = oracle::handoff(
        Witness {
            image: &before,
            shift: 0.,
            ink,
            other: Some(other),
            direct: false,
            frame_id: old_frame.pose_serial().unwrap(),
        },
        Witness {
            image: &after,
            shift,
            ink: new_source.turn_ink(1).unwrap(),
            other: new_source.turn_ink(0),
            direct: false,
            frame_id: new_frame.pose_serial().unwrap(),
        },
        delta,
        false,
    )?;
    assert_eq!(handoff["visible_handoff"], "verified_source_neighbors");
    assert_eq!(handoff["ink"], stock["ink"]);
    for diff in [&handoff, &handoff["attribution"]["source"]] {
        for key in [
            "lost_nonzero",
            "gained_nonzero",
            "lost_opaque",
            "gained_opaque",
        ] {
            if diff[key] != 0 {
                return Err(format!("semantic redraw changed {key}: {diff}").into());
            }
        }
    }
    let fixture = format!("descender-{i}");
    if let Some(dir) = std::env::var_os("PURIPULY_TRIAL_DIFF_EVIDENCE") {
        let diff =
            difference::Difference::between(&before.pixels, &after.pixels, |y| y < ink.1 as usize);
        diff.retain(
            &PathBuf::from(dir),
            &format!("surviving-{fixture}"),
            &before.pixels,
            &after.pixels,
        )?;
    }
    content::receipt(
        "stock_content",
        &fixture,
        1.,
        g.height,
        json!({"exact_required":false,"comparison":stock,"semantic_redraw":{"canonical_roots":[upper,lower],"expected_shifts":[0.,shift],"before":before.validation["source_oracle"],"after":after.validation["source_oracle"],"repeat":repeat_check["source_oracle"],"same_source_exact_bytes":repeated_pixels.len(),"before_stock":before_stock,"secondary_ink":secondary_ink,"removed_companion_ink":removed,"handoff":handoff}}),
        &[("reference", &expected), ("candidate", &after.pixels)],
    )
}
#[tokio::test]
async fn stock_stroked_combining_marks_match_full_viewport() -> Result<()> {
    let mut errors = Vec::new();
    let mut gpu = Gpu::new(None, 1., true, true)?;
    let mut reference = Gpu::new(None, 1., false, true)?;
    for (i, main) in [
        "A\u{301}\u{301}\u{301}\u{301}",
        "ffi",
        "Việt",
        "ไทย",
        "हिन्दी",
        "日本語",
    ]
    .into_iter()
    .enumerate()
    {
        let t = Turn {
            main,
            secondary: "",
            ..plain("A", false)
        };
        let b = graphics::blocks(&[t], gpu.geometry);
        let view = canonical(&mut gpu, b.clone(), false).await?;
        let expected = raw(&mut reference, b, false).await?;
        assert!(expected.chunks_exact(4).any(|p| p[3] == 255));
        if let Err(e) = content::stock(&format!("stock-{i}"), &expected, &view, false) {
            errors.push(e.to_string());
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("\n").into())
    }
}
#[tokio::test]
async fn above_viewport_signed_distance_keeps_visible_overhanging_ink() -> Result<()> {
    let mut gpu = Gpu::new(None, 1., true, true)?;
    let g = gpu.geometry;
    let top=Turn{main:"A\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}",secondary:"",..plain("D",false)};
    let src = gpu.prepare(graphics::blocks(&[top, plain("E", false)], g), false)?;
    let shift = f64::from(g.height) + 1.;
    assert!(
        !src.canonical_exception() && f64::from(src.column_ink().0) + shift < f64::from(g.height)
    );
    let frame = compose(&mut gpu, &src, shift).await?;
    assert!(gpu.pixels(&frame)?.chunks_exact(4).any(|p| p[3] > 0));
    Ok(())
}
