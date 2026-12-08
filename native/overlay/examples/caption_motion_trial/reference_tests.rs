use super::*;
use graphics::blocks;
#[tokio::test]
async fn large_direct_reference_matches_independent_scrolling_producer_at_rest() -> Result<()> {
    let scale = 1.2;
    let mut a = Gpu::new(None, scale, false, true)?;
    let mut b = Gpu::new(None, scale, true, true)?;
    let g = a.geometry;
    let stop = ReadinessCancellation::default();
    let mut scene = ScrollScene::default();
    let mut direct = ScrollScene::default();
    let epoch = Instant::now();
    let period = Duration::from_secs_f64(1. / 90.);
    for (name, turns, elapsed) in steps("large")
        .into_iter()
        .filter_map(|x| x.input.map(|t| (x.name, t, x.ms)))
    {
        let data = blocks(&turns, g);
        let other = data.clone();
        direct = direct.prepare(&data, g, false);
        a.prepare(data, &mut direct, false, &stop).await?;
        scene = scene.prepare(&other, g, true);
        b.prepare(other, &mut scene, false, &stop).await?;
        scene.published(epoch + Duration::from_millis(elapsed), period);
        {
            assert_eq!(
                format!("{:?}", a.frame.layout().visible_blocks),
                format!("{:?}", b.frame.layout().visible_blocks),
                "identical producer layout"
            );
            let mut at_rest = scene.clone();
            at_rest.sample(epoch + Duration::from_millis(elapsed + 220), period);
            let aa = a.crop(&direct)?;
            let bb = b.crop(&at_rest)?;
            let diff = aa.iter().zip(&bb).filter(|(x, y)| x != y).count();
            assert_eq!(diff, 0, "canonical reference {name}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn direct_viewport_and_surviving_arabic_descenders_match_before_motion() -> Result<()> {
    let stop = ReadinessCancellation::default();
    for secondary in ["ٱلرَّحْمَٰنِ", "يۤ", "English", "日本語"] {
        let mut gpu = Gpu::new(None, 1., true, true)?;
        let mut direct = Gpu::new(None, 1., false, true)?;
        direct.renderer.use_direct_viewport_reference();
        let g = gpu.geometry;
        let b = Turn {
            id: "B",
            main: "B",
            secondary,
            languages: ["en", "ar"],
            peer: true,
        };
        let c = Turn {
            id: "C",
            main: "C",
            secondary: "",
            languages: ["en", "en"],
            peer: false,
        };
        let pair = blocks(&[b, c], g);
        let alone_at_old_pose = vec![pair[0].clone()];
        let mut expected = ScrollScene::default().prepare(&alone_at_old_pose, g, false);
        direct
            .prepare(alone_at_old_pose, &mut expected, false, &stop)
            .await?;
        let expected = direct.crop(&expected)?;
        let mut scene = ScrollScene::default().prepare(&pair, g, true);
        gpu.prepare(pair, &mut scene, false, &stop).await?;
        let before = gpu.crop(&scene)?;
        let data = blocks(&[b], g);
        scene = scene.prepare(&data, g, true);
        gpu.prepare(data, &mut scene, false, &stop).await?;
        assert_eq!(scene.shift, -f64::from(g.pitch));
        let after = gpu.crop(&scene)?;
        let stride = WIDTH as usize * 4;
        let last_ink = expected
            .chunks_exact(stride)
            .rposition(|r| r.chunks_exact(4).any(|p| p[3] != 0))
            .unwrap();
        let lost = before[..(last_ink + 1) * stride]
            .chunks_exact(4)
            .zip(after.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        let diff = expected
            .chunks_exact(4)
            .zip(after.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        eprintln!("secondary={secondary} direct_last_row={last_ink} handoff_pixel_changes={lost} viewport_reference_pixel_changes={diff}");
        assert_eq!(
            lost, 0,
            "whole surviving upper turn before movement: {secondary}"
        );
        assert_eq!(
            diff, 0,
            "unclipped direct viewport with outgoing turn removed: {secondary}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn stock_stroked_combining_marks_match_full_viewport() -> Result<()> {
    let stop = ReadinessCancellation::default();
    for s in [
        "A\u{301}\u{301}\u{301}\u{301}",
        "ffi",
        "Việt",
        "ไทย",
        "हिन्दी",
        "日本語",
    ] {
        let mut gpu = Gpu::new(None, 1., true, true)?;
        let mut direct = Gpu::new(None, 1., false, true)?;
        direct.renderer.use_direct_viewport_reference();
        let t = Turn {
            id: "A",
            main: s,
            secondary: "",
            languages: ["en", "en"],
            peer: false,
        };
        let b = blocks(&[t], gpu.geometry);
        let mut g = ScrollScene::default().prepare(&b, gpu.geometry, false);
        let mut d = g.clone();
        gpu.prepare(b.clone(), &mut g, false, &stop).await?;
        direct.prepare(b, &mut d, false, &stop).await?;
        let a = gpu.crop(&g)?;
        let b = direct.crop(&d)?;
        let first = |px: &[u8]| {
            px.chunks_exact(WIDTH as usize * 4)
                .position(|r| r.chunks_exact(4).any(|p| p[3] != 0))
                .unwrap()
        };
        let diff = a
            .chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "main={s} scroll_first_row={} full_viewport_first_row={} different_pixels={diff}",
            first(&a),
            first(&b)
        );
        assert_eq!(
            diff, 0,
            "full physical viewport, independent uncropped reference: {s}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn above_viewport_signed_distance_keeps_visible_overhanging_ink() -> Result<()> {
    let mut gpu = Gpu::new(None, 1., true, true)?;
    let stop = ReadinessCancellation::default();
    let g = gpu.geometry;
    let epoch = Instant::now();
    let period = Duration::from_secs_f64(1. / 90.);
    let mut scene = ScrollScene::default();
    let mut reached = false;
    for (i, pair) in [["A", "B"], ["B", "C"], ["C", "D"], ["D", "E"]]
        .into_iter()
        .enumerate()
    {
        let turns=pair.map(|id|Turn{id, main:if id=="D" {"A\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}\u{301}"} else {id},secondary:"",languages:["en","en"],peer:false});
        let blocks = blocks(&turns, g);
        scene = scene.prepare(&blocks, g, true);
        gpu.prepare(blocks, &mut scene, false, &stop).await?;
        let now = epoch + Duration::from_millis(i as u64 * 12);
        scene.published(now, period);
        if i == 3 {
            for elapsed in 0..80 {
                scene.sample(now + Duration::from_millis(elapsed), period);
                if scene.shift <= f64::from(g.height) {
                    break;
                }
                if gpu.crop(&scene)?.chunks_exact(4).any(|c| c[3] != 0) {
                    assert!(!scene.empty_alias(scene.shift));
                    eprintln!(
                        "visible over-viewport shift={} measured_ink={:?} viewport={}",
                        scene.shift,
                        gpu.frame.column_ink(),
                        g.height
                    );
                    reached = true;
                    break;
                }
            }
        } else {
            scene.sample(now + Duration::from_millis(12), period);
        }
    }
    assert!(
        reached,
        "repeated upward retargets must not alias genuinely visible overhang to a blank viewport"
    );
    Ok(())
}
