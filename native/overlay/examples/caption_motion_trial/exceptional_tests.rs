use super::*;
use reference_tests::{canonical, compose, plain, raw};

#[tokio::test]
async fn exceptionally_tall_primary_and_secondary_match_canonical_stock_viewport() -> Result<()> {
    let mut errors = Vec::new();
    for secondary in [false, true] {
        for upper in [true, false] {
            let mut gpu = Gpu::new(None, 1., true, true)?;
            let mut reference = Gpu::new(None, 1., false, true)?;
            let g = gpu.geometry;
            let base = plain("Stack", !upper);
            let partner = plain("Companion", upper);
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
            let turns = if upper {
                [special, partner]
            } else {
                [partner, special]
            };
            let data = graphics::blocks(&turns, g);
            let expected = raw(&mut reference, data.clone(), true).await?;
            let src = gpu.prepare(data, true)?;
            assert!(src.canonical_exception() && src.required_ink_rows() > g.ink_rows() as i32);
            let f = compose(&mut gpu, &src, 0.).await?;
            if let Err(e) = difference::exact(
                &expected,
                &gpu.pixels(&f)?,
                &format!("raw-exception-upper-{upper}-secondary-{secondary}"),
                |_| true,
            ) {
                errors.push(e.to_string());
            }
            let cleared = canonical(&mut gpu, vec![], false).await?;
            assert!(cleared.iter().all(|p| *p == 0));
            let ordinary = graphics::blocks(&[partner], g);
            let fresh = canonical(&mut gpu, ordinary.clone(), false).await?;
            if let Err(e) = difference::exact(
                &raw(&mut reference, ordinary, false).await?,
                &fresh,
                &format!("fresh-companion-after-clear-{upper}-{secondary}"),
                |_| true,
            ) {
                errors.push(e.to_string());
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("\n").into())
    }
}
#[tokio::test]
async fn union_only_over_capacity_and_fitting_shaped_stack_use_measured_ink() -> Result<()> {
    let mut gpu = Gpu::new(None, 1., true, true)?;
    let mut matched = Gpu::new(None, 1., false, true)?;
    let g = gpu.geometry;
    for (text, lang, expected) in [
        (format!("A{}", "\u{301}".repeat(32)), "en", true),
        (exceptional_turn().main.into(), "ja", false),
    ] {
        let mut data = graphics::blocks(&[plain("top", false), plain("bottom", true)], g);
        data[0].primary_text = text;
        data[0].primary_language = Some(lang.into());
        let off = canonical(&mut matched, data.clone(), false).await?;
        let src = gpu.prepare(data, false)?;
        assert_eq!(src.canonical_exception(), expected);
        for i in 0..2 {
            let (top, bottom) = src.turn_ink(i).unwrap();
            assert!(bottom - top <= g.ink_rows() as i32);
        }
        let f = compose(&mut gpu, &src, 0.).await?;
        difference::exact(&off, &gpu.pixels(&f)?, "union-matched-off", |_| true)?;
    }
    Ok(())
}
#[tokio::test]
async fn active_fractional_exception_revisions_and_immediate_signed_recovery() -> Result<()> {
    for sign in [1., -1.] {
        let mut gpu = Gpu::new(None, 1., true, true)?;
        let mut matched = Gpu::new(None, 1., false, true)?;
        let g = gpu.geometry;
        let period = Duration::from_secs_f64(1. / 90.);
        let epoch = Instant::now();
        let a = plain("A", false);
        let p = plain("P", true);
        let c = plain("C", false);
        let order = |upper, lower| {
            if sign > 0. {
                [upper, lower]
            } else {
                [lower, upper]
            }
        };
        let first = graphics::blocks(&order(a, p), g);
        let scene = ScrollScene::default().prepare(&first, g, true);
        canonical(&mut gpu, first, false).await?;
        let data = graphics::blocks(&order(p, c), g);
        let mut moving = scene.prepare(&data, g, true);
        let src = gpu.prepare(data, false)?;
        compose(&mut gpu, &src, moving.shift).await?;
        moving.published(epoch, period);
        let at = epoch + Duration::from_millis(97);
        let shift = moving.sample(at, period).unwrap();
        assert!(shift.fract().abs() > 0.0001);
        let old = compose(&mut gpu, &src, shift).await?;
        let saved = gpu.pixels(&old)?;
        let special = Turn {
            id: c.id,
            peer: c.peer,
            ..exceptional_turn()
        };
        let mut cut = moving;
        for t in [
            special,
            Turn {
                secondary: "revised translation",
                ..special
            },
        ] {
            let data = graphics::blocks(&order(p, t), g);
            cut = cut.prepare(&data, g, true);
            let expected = canonical(&mut matched, data.clone(), false).await?;
            let source = gpu.prepare(data, false)?;
            assert!(source.canonical_exception());
            cut.settle_canonical();
            // Preparing the exception may target only the unpublished back.
            if t == special {
                difference::exact(
                    &saved,
                    &gpu.pixels(&old)?,
                    "old-front-during-exception",
                    |_| true,
                )?;
            }
            let frame = compose(&mut gpu, &source, cut.shift).await?;
            cut.published(at, period);
            assert_eq!((cut.shift, cut.next_due), (0., None));
            difference::exact(
                &expected,
                &gpu.pixels(&frame)?,
                "direct-cut-is-matched-off",
                |_| true,
            )?;
        }
        // No reset or intervening history hydration: turn P changes slot on the very next input.
        let fitting = graphics::blocks(&order(a, p), g);
        let mut next = cut.prepare(&fitting, g, true);
        let off = canonical(&mut matched, fitting.clone(), false).await?;
        let src = gpu.prepare(fitting, false)?;
        assert!(!src.canonical_exception());
        assert_eq!(next.shift, -sign * f64::from(g.pitch));
        compose(&mut gpu, &src, next.shift).await?;
        next.published(at, period);
        assert_eq!(next.deadline(), Some(at + Duration::from_millis(220)));
        let mid = next
            .sample(at + Duration::from_millis(110), period)
            .unwrap();
        assert!(mid.abs() < f64::from(g.pitch) && mid.signum() == -sign);
        compose(&mut gpu, &src, mid).await?;
        let end = next
            .sample(at + Duration::from_millis(220), period)
            .unwrap();
        let frame = compose(&mut gpu, &src, end).await?;
        difference::exact(&off, &gpu.pixels(&frame)?, "canonical-recovery", |_| true)?;
        assert_eq!(next.next_due, None);
    }
    Ok(())
}

#[tokio::test]
async fn visible_survivor_from_exception_is_compared_outside_competing_glyph_ink() -> Result<()> {
    // Test-only independent isolation of the other layer. The ordinary producer and evidence
    // CLI never retain separate turn images. Whole-row exclusion is insufficient for this A.
    let mut gpu = Gpu::new(None, 1., true, true)?;
    let mut isolated = Gpu::new(None, 1., false, true)?;
    let g = gpu.geometry;
    let script = steps("ink-exception");
    let exceptional = graphics::blocks(
        script
            .iter()
            .find(|s| s.name == "exception")
            .unwrap()
            .input
            .as_ref()
            .unwrap(),
        g,
    );
    let recovery = graphics::blocks(
        script
            .iter()
            .find(|s| s.name == "recover-start")
            .unwrap()
            .input
            .as_ref()
            .unwrap(),
        g,
    );
    let scene = ScrollScene::default().prepare(&exceptional, g, true);
    let mut cut = scene.clone();
    cut.settle_canonical();
    let plan = cut.prepare(&recovery, g, true);
    assert_eq!(plan.shift, -f64::from(g.pitch));
    let occluder = raw(&mut isolated, vec![exceptional[1].clone()], false).await?;
    let other = isolated.prepare(vec![recovery[0].clone()], false)?;
    let moving = compose(&mut isolated, &other, plan.shift).await?;
    let other = isolated.pixels(&moving)?;
    let old = gpu.prepare(exceptional, false)?;
    assert!(old.canonical_exception());
    let held = compose(&mut gpu, &old, 0.).await?;
    let before = gpu.pixels(&held)?;
    let src = gpu.prepare(recovery, false)?;
    let f = compose(&mut gpu, &src, plan.shift).await?;
    let after = gpu.pixels(&f)?;
    let (top, bottom) = old.turn_ink(0).unwrap();
    let w = WIDTH as usize;
    let mut blocked = vec![false; w];
    for y in top.max(0) as usize..bottom.min(g.height as i32) as usize {
        for x in 0..w {
            let i = (y * w + x) * 4 + 3;
            if occluder[i] != 0 || other[i] != 0 {
                blocked[x.saturating_sub(1)..(x + 2).min(w)].fill(true);
            }
        }
    }
    let mut expected = before.clone();
    let mut actual = after.clone();
    let mut visible = 0;
    for (i, (a, b)) in expected
        .chunks_exact_mut(4)
        .zip(actual.chunks_exact_mut(4))
        .enumerate()
    {
        if blocked[i % w] {
            a.fill(0);
            b.fill(0);
        } else if (top..bottom).contains(&((i / w) as i32)) {
            visible += usize::from(a[3] != 0);
        }
    }
    assert!(visible > 0, "no independently unoccluded survivor ink");
    if let Some(dir) = std::env::var_os("PURIPULY_TRIAL_DIFF_EVIDENCE").map(PathBuf::from) {
        std::fs::write(dir.join("a-recovery-full-before.bgra"), &before)?;
        std::fs::write(dir.join("a-recovery-full-after.bgra"), &after)?;
    }
    eprintln!(
        "A recovery: {visible} unoccluded survivor pixels in {} unoccluded x-columns",
        blocked.iter().filter(|v| !**v).count()
    );
    difference::exact(&expected, &actual, "a-recovery-unoccluded", |y| {
        (top..bottom).contains(&(y as i32))
    })
}
