use super::*;
use graphics::blocks;
use puripuly_heart_overlay::basic_scroll::{progress, Geometry};

fn turn(id: &'static str) -> Turn {
    Turn {
        id,
        main: id,
        secondary: "원문 案内",
        languages: ["en", "ja"],
        peer: false,
    }
}

#[tokio::test]
async fn signed_burst_reentry_and_wrapped_fractional_crops() -> Result<()> {
    assert!((progress(55.) - 0.60030).abs() < 0.00001);
    assert!((progress(110.) - 0.875094).abs() < 0.00001);
    for scale in [1., 1.2, 1.25] {
        let mut gpu = Gpu::new(None, scale, true, true)?;
        let g = gpu.geometry;
        assert_eq!(g.capacity == Geometry::new(1.).capacity, scale <= 1.2);
        let stop = ReadinessCancellation::default();
        let dt = Duration::from_secs_f64(1. / 90.);
        for sign in [1., -1.] {
            let mut now = Instant::now();
            let mut scene = ScrollScene::default();
            let cases = [
                "A previous",
                "B survivor",
                "C nearby",
                "D prepared",
                "E now",
            ];
            let t = cases.map(turn);
            let mut wrapped = false;
            for i in 0..4 {
                let order = if sign > 0. {
                    [t[i], t[i + 1]]
                } else {
                    [t[i + 1], t[i]]
                };
                let b = blocks(&order, g);
                let before = scene.clone();
                let mut plan = scene.prepare(&b, g, true);
                if i > 0 {
                    assert!((plan.shift - before.shift - sign * f64::from(g.pitch)).abs() < 1e-8);
                    assert!((plan.requested_row - before.requested_row).abs() < 1e-6);
                }
                gpu.prepare(b, &mut plan, false, &stop).await?;
                scene = plan;
                scene.published(now, dt);
                let pixels = gpu.crop(&scene)?;
                if i == 0 {
                    assert!(pixels.chunks_exact(4).any(|p| p[3] > 0));
                    continue;
                }
                if i == 3 {
                    assert!(sign * scene.shift > f64::from(g.height));
                    assert!(pixels.iter().all(|p| *p == 0));
                    break;
                }
                now += Duration::from_millis(8);
                let old = scene.requested_row;
                scene.sample(now, dt);
                wrapped |= (scene.requested_row - old).abs() > g.period() as f64 / 2.;
                assert!(scene.requested_row.fract() > 1e-5);
                gpu.crop(&scene)?;
            }
            let old_row = scene.requested_row;
            now += Duration::from_millis(80);
            scene.sample(now, dt);
            wrapped |= (old_row - scene.requested_row).abs() > g.period() as f64 / 2.;
            assert!(scene.shift.signum() == sign && scene.shift.abs() < f64::from(g.height));
            let entering = gpu.crop(&scene)?;
            assert!(entering.chunks_exact(4).any(|p| p[3] > 0));
            let revised = if sign > 0. {
                [
                    t[3],
                    Turn {
                        main: "E revised",
                        ..t[4]
                    },
                ]
            } else {
                [
                    Turn {
                        main: "E revised",
                        ..t[4]
                    },
                    t[3],
                ]
            };
            let b = blocks(&revised, g);
            let mut updated = scene.prepare(&b, g, true);
            assert_eq!(
                (updated.shift, updated.started),
                (scene.shift, scene.started)
            );
            gpu.prepare(b, &mut updated, false, &stop).await?;
            scene = updated;
            gpu.crop(&scene)?;
            let prior = gpu.frame.d3d11_texture().unwrap().clone();
            let row = scene.requested_row.floor() as u32 + 1;
            let prior_pixels = gpu.read(&prior, row)?;
            let canceled = ReadinessCancellation::default();
            canceled.cancel();
            let discarded = blocks(&[turn("never published")], g);
            let mut discarded_plan = scene.prepare(&discarded, g, true);
            assert!(gpu
                .prepare(discarded, &mut discarded_plan, false, &canceled)
                .await
                .is_err());
            assert_eq!(prior, *gpu.frame.d3d11_texture().unwrap());
            assert!(prior_pixels == gpu.read(&prior, row)?);
            let mut reset = scene.prepare(&[], g, true);
            assert_eq!(reset.shift, 0.);
            assert!(reset.started.is_none());
            gpu.prepare(vec![], &mut reset, false, &stop).await?;
            assert_ne!(prior, *gpu.frame.d3d11_texture().unwrap());
            assert!(prior_pixels == gpu.read(&prior, row)?);
            assert!(gpu.crop(&reset)?.iter().all(|b| *b == 0));
            let plain = blocks(&[turn("F fresh")], g);
            let mut fresh = reset.prepare(&plain, g, true);
            gpu.prepare(plain, &mut fresh, false, &stop).await?;
            assert!(gpu.crop(&fresh)?.chunks_exact(4).any(|p| p[3] > 0));
            let mut scene = fresh;
            let mut pair = [turn("F fresh"), t[0]];
            let mut distinct_guard = false;
            for i in 0..8 {
                if i > 0 {
                    pair = if sign > 0. {
                        [pair[1], t[i % 5]]
                    } else {
                        [t[i % 5], pair[0]]
                    };
                }
                let b = blocks(&pair, g);
                let mut plan = scene.prepare(&b, g, true);
                gpu.prepare(b, &mut plan, false, &stop).await?;
                if scale >= 1.2 {
                    let tex=gpu.frame.d3d11_texture().unwrap().clone();
                    for row in [0, g.height] {
                        let base = gpu.read_rows(&tex, row, 2)?;
                        let guard = gpu.read_rows(&tex, row + g.period() as u32, 2)?;
                        assert!(base == guard, "bilinear neighbors mismatched across wrap at {row}");
                        let (a,b) = guard.split_at(WIDTH as usize * 4);
                        distinct_guard |= a != b;
                    }
                }
                plan.published(now, dt);
                let prev = plan.requested_row;
                now += Duration::from_millis(110);
                plan.sample(now, dt);
                wrapped |= (prev - plan.requested_row).abs() > g.period() as f64 / 2.;
                gpu.crop(&plan)?;
                let prev = plan.requested_row;
                now += Duration::from_millis(110);
                plan.sample(now, dt);
                wrapped |= (prev - plan.requested_row).abs() > g.period() as f64 / 2.;
                gpu.crop(&plan)?;
                scene = plan;
            }
            if scale >= 1.2 {
                assert!(distinct_guard,"edge filtering must exercise distinct neighboring ink rows, scale={scale}, sign={sign}");
            }
            assert!(
                wrapped,
                "explicit crop crossed periodic seam, scale={scale}, direction={sign}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn calibration_reset_replaces_backing_only_above_supported_capacity() -> Result<()> {
    use puripuly_heart_overlay::{CaptionPresentation, ReadinessOutcome};
    use windows::Win32::Graphics::Direct3D11::D3D11_TEXTURE2D_DESC;
    let gpu = Gpu::new(None, 1., true, false)?;
    let stop = ReadinessCancellation::default();
    let t = [turn("held"), turn("return")];
    let mut scene = ScrollScene::default();
    let mut previous = None;
    for scale in [1., 1.2, 1.25, 1.2] {
        let g = Geometry::new(scale);
        gpu.renderer.set_presentation(CaptionPresentation {
            text_scale: scale,
            ..Default::default()
        });
        let b = blocks(&t, g);
        let mut candidate = scene.prepare(&b, g, true);
        assert_eq!(candidate.shift, 0.);
        let frame = gpu.renderer.render_scroll_frame(b, &mut candidate, g)?;
        assert_eq!(
            gpu.renderer.prepare_frame_for_submission(&stop).await,
            ReadinessOutcome::Ready
        );
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        let texture = frame.d3d11_texture().unwrap();
        unsafe {
            texture.GetDesc(&mut desc);
        }
        assert_eq!((desc.Width, desc.Height), (WIDTH, g.atlas_rows()));
        let mate = gpu.renderer.render_scroll_frame(
            blocks(&t, g),
            &mut candidate.prepare(&blocks(&t, g), g, true),
            g,
        )?;
        let other = mate.d3d11_texture().unwrap();
        if let Some((old_capacity, old_pair)) = previous.take() {
            assert_eq!(
                old_pair == [texture.clone(), other.clone()]
                    || old_pair == [other.clone(), texture.clone()],
                old_capacity == g.capacity
            );
        }
        eprintln!(
            "calibration scale={scale} viewport={} local_raster={} atlas={} bytes_per_atlas={}",
            g.height,
            g.ink_rows(),
            desc.Height,
            u64::from(desc.Width) * u64::from(desc.Height) * 4
        );
        previous = Some((g.capacity, [texture.clone(), other.clone()]));
        scene = candidate;
    }
    Ok(())
}

#[test]
fn semantic_revision_publication_samples_the_original_elapsed_clock() {
    let g = Geometry::new(1.);
    let ms = Duration::from_millis;
    let now = Instant::now();
    let a = turn("held");
    let b = turn("incoming");
    let scene = ScrollScene::default().prepare(&blocks(&[a], g), g, true);
    let mut moving = scene.prepare(&blocks(&[a, b], g), g, true);
    moving.published(now, ms(10));
    moving.sample(now + ms(100), ms(10));
    let mut revised = moving.prepare(
        &blocks(
            &[
                a,
                Turn {
                    main: "revised",
                    ..b
                },
            ],
            g,
        ),
        g,
        true,
    );
    let last_row = moving.requested_row;
    assert_eq!(revised.requested_row, last_row);
    let mut late = revised.clone();
    revised.published(now + ms(175), ms(10));
    moving.sample(now + ms(175), ms(10));
    assert_eq!(revised.started, Some(now));
    assert_eq!(
        (revised.shift, revised.requested_row),
        (moving.shift, moving.requested_row)
    );
    assert_ne!(revised.requested_row, last_row);
    revised.sample(now + ms(220), ms(10));
    late.published(now + ms(500), ms(10));
    assert_eq!((late.next_due, late.shift), (None, 0.));
    assert_eq!(late.requested_row, revised.requested_row);
}

#[tokio::test]
async fn short_and_wrapped_cjk_preparation_observation() -> Result<()> {
    use puripuly_heart_overlay::ReadinessOutcome;
    let stop = ReadinessCancellation::default();
    for scale in [1., 1.2] {
        for sample in [
            turn("Hi"),
            steps("large")
                .into_iter()
                .find(|s| s.name == "full-up")
                .unwrap()
                .input
                .unwrap()[1],
        ] {
            let gpu = Gpu::new(None, scale, true, false)?;
            let mut scene = ScrollScene::default();
            for i in 0..3 {
                let b = blocks(&[sample], gpu.geometry);
                scene = scene.prepare(&b, gpu.geometry, true);
                let start = std::time::Instant::now();
                let frame = gpu.renderer.render_scroll_frame(b, &mut scene, gpu.geometry)?;
                let cpu = start.elapsed();
                assert_eq!(
                    gpu.renderer.prepare_frame_for_submission(&stop).await,
                    ReadinessOutcome::Ready
                );
                let total = start.elapsed();
                let d = frame.diagnostics();
                if i == 0 {
                    assert!(d.line_cache_misses > 0);
                } else {
                    assert_eq!(d.line_cache_misses, 0);
                }
                eprintln!("sample={} scale={} iteration={} wrapped_lines={} line_misses={} cpu_render_us={} through_gpu_ready_us={}",sample.id,scale,i,frame.layout().visible_blocks[0].primary_lines.len(),d.line_cache_misses,cpu.as_micros(),total.as_micros());
            }
        }
    }
    Ok(())
}

#[test]
fn atlas_extent_reports_device_limit_before_allocating_oversize_geometry() -> Result<()> {
    let g = Geometry::new(1.);
    for (axis, last) in [(16384, 5460), (8192, 2729)] {
        let last_g = Geometry {
            height: last,
            capacity: last,
            ..g
        };
        last_g.check_atlas_extent(axis)?;
        let beyond = Geometry {
            height: last + 1,
            capacity: last + 1,
            ..g
        };
        let error = beyond.check_atlas_extent(axis).unwrap_err().to_string();
        assert!(error.contains(&format!("3072x{}", 3 * (last + 1) + 4)));
        assert!(error.contains(&format!("axis limit {axis}")));
    }
    let gpu = Gpu::new(None, 1., true, false)?;
    let huge = Geometry::new(f32::MAX);
    let err = gpu
        .renderer
        .render_scroll_frame(Vec::new(), &mut ScrollScene::default(), huge)
        .err()
        .expect("unrepresentable atlas was admitted");
    assert!(err.to_string().contains("atlas texture extent"));
    Ok(())
}
