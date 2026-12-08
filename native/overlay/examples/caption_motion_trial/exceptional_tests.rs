use super::*;
use graphics::blocks;

async fn render(
    gpu: &mut Gpu,
    prior: &ScrollScene,
    turns: &[Turn],
    animate: bool,
    divider: bool,
) -> Result<ScrollScene> {
    let data = blocks(turns, gpu.geometry);
    let mut s = prior.prepare(&data, gpu.geometry, animate);
    gpu.prepare(data, &mut s, divider, &ReadinessCancellation::default())
        .await?;
    Ok(s)
}

fn plain(id: &'static str, peer: bool) -> Turn {
    Turn {
        id,
        main: id,
        secondary: "Companion",
        languages: ["en", "en"],
        peer,
    }
}

fn equal_pixels(a: &[u8], b: &[u8], label: &str) {
    assert_eq!(a.len(), b.len());
    let changes = a
        .chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(x, y)| x != y)
        .count();
    assert_eq!(changes, 0, "{label}: full viewport differs");
}

#[tokio::test]
async fn exceptionally_tall_primary_and_secondary_match_canonical_stock_viewport() -> Result<()> {
    for secondary in [false, true] {
        for upper in [true, false] {
            let mut gpu = Gpu::new(None, 1., true, true)?;
            let mut reference = Gpu::new(None, 1., false, true)?;
            reference.renderer.use_direct_viewport_reference();
            let base = plain("Stack", !upper);
            let special = if secondary {
                Turn {
                    secondary: exceptional_turn().main,
                    ..base
                }
            } else {
                Turn {
                    main: exceptional_turn().main,
                    ..base
                }
            };
            let partner = plain("Companion", upper);
            let turns = if upper {
                [special, partner]
            } else {
                [partner, special]
            };
            let mut s = render(&mut gpu, &ScrollScene::default(), &turns, true, false).await?;
            let d = render(
                &mut reference,
                &ScrollScene::default(),
                &turns,
                false,
                false,
            )
            .await?;
            assert!(gpu.frame.canonical_exception());
            assert_eq!(gpu.frame.canonical_turns(), 1);
            assert_eq!(s.shift, 0.);
            assert_eq!(s.sample(Instant::now(), Duration::from_millis(11)), None);
            let actual = gpu.crop(&s)?;
            let expected = reference.crop(&d)?;
            equal_pixels(&actual, &expected, "independent raw vector scene");
            let clean = render(&mut gpu, &s, &[], true, false).await?;
            assert!(!gpu.frame.canonical_exception());
            assert!(gpu.crop(&clean)?.iter().all(|p| *p == 0));
            let fresh = render(&mut gpu, &clean, &[partner], true, false).await?;
            assert_eq!(fresh.shift, 0.);
            let direct = render(&mut reference, &d, &[partner], false, false).await?;
            equal_pixels(
                &gpu.crop(&fresh)?,
                &reference.crop(&direct)?,
                "fresh companion after clear",
            );
            eprintln!(
                "raw canonical reference, hydration and clear: upper={upper} secondary={secondary}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn exception_revisions_expiry_and_recovery_retain_ordinary_survivor() -> Result<()> {
    let mut gpu = Gpu::new(None, 1., true, true)?;
    let mut matched = Gpu::new(None, 1., false, true)?;
    let period = Duration::from_millis(11);
    let now = Instant::now();
    let p = plain("P", true);
    let huge = Turn {
        peer: false,
        ..exceptional_turn()
    };
    let mut s = ScrollScene::default();
    let mut d = ScrollScene::default();
    for name in ["initial", "revised", "fit", "again", "reorder"] {
        let turns = match name {
            "initial" | "again" => [p, huge],
            "revised" => [
                p,
                Turn {
                    secondary: "Revised translation",
                    ..huge
                },
            ],
            "fit" => [
                p,
                Turn {
                    main: "Fits now",
                    ..huge
                },
            ],
            _ => [huge, p],
        };
        s = render(&mut gpu, &s, &turns, true, true).await?;
        d = render(&mut matched, &d, &turns, false, true).await?;
        s.published(now, period);
        assert_eq!(s.next_due, None);
        assert_eq!(s.shift, 0.);
        assert_eq!(gpu.frame.canonical_exception(), name != "fit");
        let mut text = gpu.crop(&s)?;
        let divider = gpu.divider()?.unwrap();
        let expected = matched.crop(&d)?;
        for ((a, r), e) in text
            .chunks_exact_mut(4)
            .zip(divider.chunks_exact(4))
            .zip(expected.chunks_exact(4))
        {
            if r[3] == 0 {
                assert!(a == e, "current caption layer differed outside divider");
            }
        }
    }
    let before = gpu.integer_turn_view(1, 0)?;
    let top = plain("Top", false);
    s = render(&mut gpu, &s, &[p, top], true, false).await?;
    assert_eq!(s.shift, f64::from(gpu.geometry.pitch));
    s.published(now, period);
    equal_pixels(
        &before,
        &gpu.integer_turn_view(0, s.shift as i32)?,
        "first eligible recovery retained survivor",
    );
    assert!(gpu.divider()?.is_none());
    s.sample(now + Duration::from_millis(100), period);
    let previous = s.shift;
    let mut reverse = render(&mut gpu, &s, &[p], true, false).await?;
    assert!((reverse.shift - (previous - f64::from(gpu.geometry.pitch))).abs() < 1e-7);
    reverse.published(now + Duration::from_millis(100), period);
    assert!(reverse.shift < 0.);
    reverse.sample(now + Duration::from_millis(320), period);
    assert_eq!((reverse.shift, reverse.next_due), (0., None));
    s = render(&mut gpu, &reverse, &[huge, p], false, false).await?;
    assert_eq!((s.shift, s.next_due), (0., None));
    let expiry = render(&mut gpu, &s, &[p], true, false).await?;
    assert_eq!(expiry.shift, 0.);
    assert!(!gpu.frame.canonical_exception());
    Ok(())
}

#[tokio::test]
async fn canonical_exception_uses_actual_combined_ink_not_character_count() -> Result<()> {
    let mut gpu = Gpu::new(None, 1., true, true)?;
    let mut off = Gpu::new(None, 1., false, true)?;
    let stop = ReadinessCancellation::default();
    let g = gpu.geometry;
    let mut scene = ScrollScene::default();
    for (text, lang, expected) in [
        (format!("A{}", "\u{301}".repeat(32)), "en", true),
        (exceptional_turn().main.into(), "ja", false),
    ] {
        let mut data = blocks(&[plain("top", false), plain("bottom", true)], g);
        data[0].primary_text = text;
        data[0].primary_language = Some(lang.into());
        scene = scene.prepare(&data, g, true);
        let mut d = ScrollScene::default().prepare(&data, g, false);
        gpu.prepare(data.clone(), &mut scene, false, &stop).await?;
        off.prepare(data, &mut d, false, &stop).await?;
        assert_eq!(gpu.frame.canonical_exception(), expected);
        assert_eq!(
            gpu.frame.canonical_turns(),
            0,
            "both individual turns must still fit"
        );
        equal_pixels(
            &gpu.crop(&scene)?,
            &off.crop(&d)?,
            "union-only versus shaped fitting scene",
        );
        eprintln!(
            "actual union required={} capacity={} individually oversized={} language={lang}",
            gpu.frame.required_ink_rows(),
            g.ink_rows(),
            gpu.frame.canonical_turns()
        );
    }
    Ok(())
}

#[tokio::test]
async fn fractional_exception_and_first_recovery_at_both_circular_seams() -> Result<()> {
    let dt = Duration::from_secs_f64(1. / 90.);
    for (way, phase) in [("seam-forward", 0.25), ("seam-reverse", 0.25)] {
        let mut gpu = Gpu::new(None, 1., true, true)?;
        let mut matched = Gpu::new(None, 1., false, true)?;
        let g = gpu.geometry;
        let epoch = Instant::now();
        let mut s = ScrollScene::default();
        let mut d = ScrollScene::default();
        let mut observed = false;
        for step in steps("divider") {
            let Some(mut turns) = step.input else {
                continue;
            };
            let now = epoch + Duration::from_millis(step.ms);
            s.sample(now, dt);
            s = render(&mut gpu, &s, &turns, true, false).await?;
            d = render(&mut matched, &d, &turns, false, false).await?;
            s.published(now, dt);
            if step.name != way {
                continue;
            }
            let mut low = 0u64;
            let mut high = 220_000_000u64;
            let target = if way == "seam-forward" { -phase } else { phase };
            let period = g.period() as f64;
            let centred = |r: f64| (r + period / 2.).rem_euclid(period) - period / 2.;
            while high - low > 1 {
                let t = (high + low) / 2;
                let mut p = s.clone();
                p.sample(now + Duration::from_nanos(t), dt);
                if (centred(p.requested_row) < target) == (way == "seam-forward") {
                    low = t;
                } else {
                    high = t;
                }
            }
            s.sample(now + Duration::from_nanos(high), dt);
            let prior = s.requested_row;
            assert!((centred(prior) - target).abs() < 0.001);
            let prev = gpu.crop(&s)?;
            let old_tex = gpu.frame.d3d11_texture().unwrap().clone();
            let near = prior.round().rem_euclid(period);
            let nearest = gpu.read(&old_tex, 1 + near as u32)?;
            assert!(
                prev != nearest,
                "an actual visible fractional old exposure is required"
            );
            let changed = if way == "seam-forward" { 1 } else { 0 };
            turns[changed] = Turn {
                main: exceptional_turn().main,
                languages: ["en", "en"],
                ..turns[changed]
            };
            let mut cut = render(&mut gpu, &s, &turns, true, false).await?;
            d = render(&mut matched, &d, &turns, false, false).await?;
            assert!(gpu.frame.canonical_exception());
            assert_eq!(
                (cut.shift, cut.next_due, cut.requested_row),
                (0., None, near)
            );
            let old_shift = s.shift;
            assert!(cut
                .align_old_crop(&mut s, |_, _| Err::<(), _>("controlled bounds refusal"))
                .is_err());
            assert_eq!((s.requested_row, s.shift), (prior, old_shift));
            let a = cut
                .align_old_crop(&mut s, |actual, row| {
                    assert_eq!(actual, g);
                    assert_eq!(row, near);
                    Ok::<(), std::io::Error>(())
                })?
                .expect("fractional previous request");
            assert!(a.delta_rows.abs() <= 0.5);
            assert_eq!(a.before_row, prior);
            assert_eq!(a.aligned_row, near);
            assert_eq!(s.shift, old_shift - a.delta_rows);
            assert!(cut
                .align_old_crop(&mut s, |_, _| -> Result<()> {
                    panic!("duplicate prealignment")
                })?
                .is_none());
            cut.published(now + Duration::from_nanos(high), dt);
            assert_eq!(cut.next_due, None);
            equal_pixels(
                &nearest,
                &gpu.read(&old_tex, 1 + near as u32)?,
                "preparing new generation must not alter old viewport",
            );
            equal_pixels(
                &gpu.crop(&cut)?,
                &matched.crop(&d)?,
                "new scene at pixel-aligned canonical viewport",
            );
            let survivor = turns[1 - changed];
            let held = gpu.integer_turn_view(1 - changed, 0)?;
            let pair = if changed == 1 {
                [plain("fresh", false), survivor]
            } else {
                [survivor, plain("fresh", false)]
            };
            let mut next = render(&mut gpu, &cut, &pair, true, false).await?;
            assert_eq!(next.requested_row, near);
            assert_eq!(next.shift.abs(), f64::from(g.pitch));
            equal_pixels(
                &held,
                &gpu.integer_turn_view(changed, next.shift as i32)?,
                "recovery at the same seam without hidden predecessor",
            );
            next.published(now + Duration::from_millis(300), dt);
            next.sample(now + Duration::from_millis(410), dt);
            gpu.crop(&next)?;
            next.sample(now + Duration::from_millis(520), dt);
            assert_eq!((next.shift, next.next_due), (0., None));
            eprintln!("{way}: previous={prior} wrap_peer={near} accepted canonical={} recovery_shift={} period={}",cut.requested_row,if changed==1 {-g.pitch} else {g.pitch},g.period());
            observed = true;
            break;
        }
        assert!(observed);
    }
    Ok(())
}
