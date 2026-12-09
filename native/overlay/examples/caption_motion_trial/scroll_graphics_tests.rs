use super::*;
use puripuly_heart_overlay::basic_scroll::{progress, Geometry};
use reference_tests::{canonical, compose, plain};

#[tokio::test]
async fn signed_burst_clips_without_alias_and_all_new_replaces_fractional_front() -> Result<()> {
    assert!((progress(55.) - 0.60030).abs() < 0.00001);
    assert!((progress(110.) - 0.875094).abs() < 0.00001);
    for scale in [1., 1.2, 1.25] {
        for sign in [1., -1.] {
            let mut gpu = Gpu::new(None, scale, true, true)?;
            let mut off = Gpu::new(None, scale, false, true)?;
            let g = gpu.geometry;
            assert_eq!(g.capacity == Geometry::new(1.).capacity, scale <= 1.2);
            let ts = ["previous", "survivor", "nearby", "prepared", "current"]
                .map(|id| plain(id, false));
            let mut scene = ScrollScene::default();
            let period = Duration::from_secs_f64(1. / 90.);
            let mut now = Instant::now();
            for i in 0..4 {
                let pair = if sign > 0. {
                    [ts[i], ts[i + 1]]
                } else {
                    [ts[i + 1], ts[i]]
                };
                let data = graphics::blocks(&pair, g);
                let mut next = scene.prepare(&data, g, true);
                if i > 0 {
                    assert!((next.shift - (scene.shift + sign * f64::from(g.pitch))).abs() < 1e-8);
                }
                let src = gpu.prepare(data, false)?;
                let f = compose(&mut gpu, &src, next.shift).await?;
                next.published(now, period);
                if i == 0 {
                    assert!(gpu.pixels(&f)?.chunks_exact(4).any(|p| p[3] != 0));
                }
                if i == 3 {
                    assert!(sign * f.sampled_shift() > f64::from(g.height));
                    assert!(gpu.pixels(&f)?.iter().all(|v| *v == 0));
                    now += Duration::from_millis(80);
                    let shift = next.sample(now, period).unwrap();
                    let partial = compose(&mut gpu, &src, shift).await?;
                    let before = gpu.pixels(&partial)?;
                    assert!(before.chunks_exact(4).any(|p| p[3] != 0));
                    assert!(shift.fract().abs() > 1e-5);
                    let new = graphics::blocks(&[plain("all new replacement", true)], g);
                    let clean = next.prepare(&new, g, true);
                    assert_eq!((clean.shift, clean.started), (0., None));
                    let expected = canonical(&mut off, new.clone(), false).await?;
                    let replacement = gpu.prepare(new, false)?;
                    let pending = gpu.renderer.compose_scroll_pose(&replacement, 0.)?;
                    gpu.ready(true, &ReadinessCancellation::default()).await?;
                    difference::exact(
                        &before,
                        &gpu.pixels(&partial)?,
                        "fractional-front-preserved",
                        |_| true,
                    )?;
                    gpu.renderer.commit_scroll_frame(&pending);
                    difference::exact(
                        &expected,
                        &gpu.pixels(&pending)?,
                        "all-new-no-predecessor",
                        |_| true,
                    )?;
                    assert!(canonical(&mut gpu, vec![], false)
                        .await?
                        .iter()
                        .all(|v| *v == 0));
                    break;
                }
                now += Duration::from_millis(8);
                if let Some(shift) = next.sample(now, period) {
                    compose(&mut gpu, &src, shift).await?;
                }
                scene = next;
            }
        }
    }
    Ok(())
}
#[tokio::test]
async fn fitting_overlap_at_fractional_pose_filters_the_composite_not_individual_glyph_layers(
) -> Result<()> {
    let pair = steps("divider")
        .into_iter()
        .find(|s| s.name == "overlap-start")
        .unwrap()
        .input
        .unwrap();
    let mut group = Gpu::new(None, 1., true, true)?;
    let mut separate = Gpu::new(None, 1., false, true)?;
    let data = graphics::blocks(&pair, group.geometry);
    let a = canonical(&mut separate, vec![data[0].clone()], false).await?;
    let b = canonical(&mut separate, vec![data[1].clone()], false).await?;
    let src = group.prepare(data, false)?;
    assert!(!src.canonical_exception());
    assert!(src.turn_ink(0).unwrap().1 > src.turn_ink(1).unwrap().0);
    let rest = compose(&mut group, &src, 0.).await?;
    let canonical = group.pixels(&rest)?;
    let half = compose(&mut group, &src, 0.5).await?;
    let actual = group.pixels(&half)?;
    let stride = WIDTH as usize * 4;
    let mut overlap = 0usize;
    let mut discriminating = 0usize;
    for i in (stride + 3..actual.len()).step_by(4) {
        if a[i] != 0 && b[i] != 0 {
            overlap += 1;
        }
        let sum = u16::from(canonical[i]) + u16::from(canonical[i - stride]);
        let lo = (sum / 2) as u8;
        let hi = sum.div_ceil(2) as u8;
        assert!(
            (lo..=hi).contains(&actual[i]),
            "group half sample at {}: {} not in {lo}..={hi}",
            i / 4,
            actual[i]
        );
        let top = (f64::from(a[i]) + f64::from(a[i - stride])) / 2.;
        let lower = (f64::from(b[i]) + f64::from(b[i - stride])) / 2.;
        let independently_filtered = (lower + top * (1. - lower / 255.)).round() as u8;
        discriminating += usize::from(
            independently_filtered.abs_diff(actual[i]) >= 8
                && (a[i] > 0 || a[i - stride] > 0)
                && (b[i] > 0 || b[i - stride] > 0),
        );
    }
    eprintln!("fitting overlap: {} required / {} capacity, {overlap} intersecting ink pixels, {discriminating} group-filter witnesses",src.required_ink_rows(),group.geometry.ink_rows());
    assert!(overlap > 0 && discriminating > 0);
    Ok(())
}
#[tokio::test]
async fn short_and_wrapped_cjk_preparations_reuse_font_geometry() -> Result<()> {
    for scale in [1., 1.2] {
        for turn in [
            plain("Hi", false),
            steps("large")
                .into_iter()
                .find(|s| s.name == "full-up")
                .unwrap()
                .input
                .unwrap()[1],
        ] {
            let mut gpu = Gpu::new(None, scale, true, false)?;
            for i in 0..3 {
                let src = gpu.prepare(graphics::blocks(&[turn], gpu.geometry), false)?;
                assert_eq!(src.diagnostics().line_cache_misses > 0, i == 0);
                let start = std::time::Instant::now();
                let f = gpu.renderer.compose_scroll_pose(&src, 0.)?;
                let draw = start.elapsed();
                gpu.ready(true, &ReadinessCancellation::default()).await?;
                let through = start.elapsed();
                gpu.renderer.commit_scroll_frame(&f);
                eprintln!("sample={} scale={scale} iteration={i} wrapped_lines={} line_misses={} pose_draw_us={} through_ready_us={}",turn.id,src.layout().visible_blocks[0].primary_lines.len(),src.diagnostics().line_cache_misses,draw.as_micros(),through.as_micros());
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn fractional_survivor_is_bound_to_both_prepared_column_samples() -> Result<()> {
    survivor_samples(1., Duration::from_millis(96), "normal").await
}
#[tokio::test]
async fn large_fractional_survivor_is_bound_to_both_prepared_column_samples() -> Result<()> {
    // Ninth 90 Hz tick in the offline schedule, just before the 100 ms input.
    survivor_samples(1.2, Duration::from_nanos(99_999_999), "large").await
}
async fn survivor_samples(scale: f32, elapsed: Duration, label: &str) -> Result<()> {
    let mut gpu = Gpu::new(None, scale, true, true)?;
    let g = gpu.geometry;
    let mut inputs = steps("reuse").into_iter().filter_map(|s| s.input);
    let first = graphics::blocks(&inputs.next().unwrap(), g);
    let settled = ScrollScene::default().prepare(&first, g, true);
    canonical(&mut gpu, first, false).await?;
    let pair = graphics::blocks(&inputs.next().unwrap(), g);
    let mut moving = settled.prepare(&pair, g, true);
    let old = gpu.prepare(pair, false)?;
    compose(&mut gpu, &old, moving.shift).await?;
    let now = Instant::now();
    let period = Duration::from_secs_f64(1. / 90.);
    moving.published(now, period);
    let shift = moving.sample(now + elapsed, period).unwrap();
    let prior = compose(&mut gpu, &old, shift).await?;
    let before = gpu.pixels(&prior)?;
    let texture = gpu
        .renderer
        .viewport_images()
        .into_iter()
        .find(|(n, _)| *n == "column")
        .unwrap()
        .1;
    let old_column = gpu.read_rows(&texture, 0, old.required_ink_rows() as u32)?;
    let pair = graphics::blocks(&inputs.next().unwrap(), g);
    let retarget = moving.prepare(&pair, g, true);
    let new = gpu.prepare(pair, false)?;
    let current = compose(&mut gpu, &new, retarget.shift).await?;
    let after = gpu.pixels(&current)?;
    let new_column = gpu.read_rows(&texture, 0, new.required_ink_rows() as u32)?;
    let (a, b) = old.turn_ink(1).unwrap();
    let rows = (a as f64 + shift).floor() as usize
        ..((b as f64 + shift).ceil() as usize).min(g.height as usize);
    let diff = difference::Difference::between(&before, &after, |y| rows.contains(&y));
    let stride = WIDTH as usize * 4;
    let (mut changed_channels, mut changed_same_neighbors, mut normalized_samples_changed) =
        (0usize, 0usize, 0usize);
    let mut witnesses = Vec::new();
    for y in rows.clone() {
        let old_row = y as i32 - old.column_ink().0 - shift.floor() as i32;
        let new_row = y as i32 - new.column_ink().0 - retarget.shift.floor() as i32;
        for x in 0..stride {
            let neighbor = |c: &[u8], row: i32| {
                usize::try_from(row)
                    .ok()
                    .and_then(|r| c.get(r * stride + x))
                    .copied()
                    .unwrap_or(0)
            };
            let o = [
                neighbor(&old_column, old_row),
                neighbor(&old_column, old_row - 1),
            ];
            let n = [
                neighbor(&new_column, new_row),
                neighbor(&new_column, new_row - 1),
            ];
            let i = y * stride + x;
            normalized_samples_changed += usize::from(o[0] != n[0]);
            if before[i] != after[i] {
                changed_channels += 1;
                changed_same_neighbors += usize::from(o == n);
                if witnesses.len() < 8 {
                    witnesses.push(json!({"x":x/4,"y":y,"channel_bgra":x%4,"old_neighbors":o,"new_neighbors":n,"old_output":before[i],"new_output":after[i]}));
                }
            }
        }
    }
    let attribution = json!({"fixture":"reuse/C:1 old-lower to upper","scale":scale,"elapsed_ns":elapsed.as_nanos() as u64,"old_shift":shift,"new_shift":retarget.shift,"old_ink":old.column_ink(),"new_ink":new.column_ink(),"turn_ink":[old.turn_ink(1),new.turn_ink(0)],"rows":[rows.start,rows.end],"fraction_difference":shift.fract()-retarget.shift.fract(),"normalized_source_channels_changed":normalized_samples_changed,"changed_output_channels":changed_channels,"changed_output_with_equal_source_neighbors":changed_same_neighbors,"difference":diff,"witness":witnesses});
    eprintln!("{attribution}");
    if let Some(dir) = std::env::var_os("PURIPULY_TRIAL_DIFF_EVIDENCE").map(PathBuf::from) {
        let dir = dir.join(label);
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("fractional-source-before.bgra"), &old_column)?;
        std::fs::write(dir.join("fractional-source-after.bgra"), &new_column)?;
        std::fs::write(
            dir.join("fractional-attribution.json"),
            serde_json::to_vec_pretty(&attribution)?,
        )?;
    }
    difference::exact(
        &before,
        &after,
        &format!("fractional-handoff-{label}"),
        |y| rows.contains(&y),
    )
}

#[tokio::test]
async fn coalesced_reappearance_does_not_retarget_from_retired_or_unsubmitted_pixels() -> Result<()>
{
    let mut gpu = Gpu::new(None, 1., true, true)?;
    let g = gpu.geometry;
    let a = plain("A", false);
    let b = plain("B", true);
    let c = plain("C", true);
    let x = plain("X", false);
    let initial = graphics::blocks(&[a, b], g);
    let scene = ScrollScene::default().prepare(&initial, g, true);
    canonical(&mut gpu, initial, false).await?;
    let next = graphics::blocks(&[b, c], g);
    let mut submitted = scene.prepare(&next, g, true);
    let source = gpu.prepare(next, false)?;
    compose(&mut gpu, &source, submitted.shift).await?;
    let now = Instant::now();
    let period = Duration::from_secs_f64(1. / 90.);
    submitted.published(now, period);
    submitted.sample(now + Duration::from_millis(96), period);
    let old = compose(&mut gpu, &source, submitted.shift).await?;
    let before = gpu.pixels(&old)?;
    let newer = graphics::blocks(&[x, b], g);
    let newest = graphics::blocks(&[c, b], g);
    // C disappears in an accepted snapshot while B is continuously present. None of
    // these accepted identities advances the last successfully submitted sample.
    let mut retained = submitted.clone();
    for incoming in [&newer, &newest] {
        retained.retire_missing(|channel, key, generation| {
            incoming.iter().any(|t| {
                t.channel == channel && t.occupant_key == key && t.occupant_generation == generation
            })
        });
    }
    let provisional = submitted.prepare(&newer, g, true);
    let pending = gpu.prepare(newer, false)?;
    let discarded = gpu
        .renderer
        .compose_scroll_pose(&pending, provisional.shift)?;
    let mistaken = submitted.prepare(&newest, g, true);
    let mut correct = retained.prepare(&newest, g, true);
    assert!(mistaken.shift > 0.);
    assert_eq!(correct.shift, old.sampled_shift() - f64::from(g.pitch));
    let accepted = gpu.prepare(newest, false)?;
    let frame = gpu.renderer.compose_scroll_pose(&accepted, correct.shift)?;
    gpu.ready(true, &ReadinessCancellation::default()).await?;
    assert!(!gpu.renderer.scroll_frame_is_pending(&discarded));
    assert!(gpu.renderer.scroll_frame_is_pending(&frame));
    assert_eq!(frame.output_index(), discarded.output_index());
    assert_ne!(old.output_index(), frame.output_index());
    difference::exact(
        &before,
        &gpu.pixels(&old)?,
        "coalesced-fractional-front",
        |_| true,
    )?;
    gpu.renderer.commit_scroll_frame(&frame);
    correct.published(now + Duration::from_millis(105), period);
    assert_eq!(frame.source_generation(), Some(accepted.generation()));
    assert_eq!(correct.deadline(), Some(now + Duration::from_millis(325)));
    assert!(gpu.pixels(&frame)?.chunks_exact(4).any(|p| p[3] > 0));
    Ok(())
}
