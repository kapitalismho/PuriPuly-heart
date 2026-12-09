use super::*;
use puripuly_heart_overlay::{CaptionBlock, CaptionPresentation, RenderedFrame, ScrollSource};

pub(super) fn plain(id: &'static str, peer: bool) -> Turn {
    Turn {
        id,
        main: id,
        secondary: "Companion",
        languages: ["en", "en"],
        peer,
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
        let old = ScrollScene::default().prepare(&pair, g, true);
        let before = canonical(&mut gpu, pair, false).await?;
        let lone = graphics::blocks(&[b], g);
        let s = old.prepare(&lone, g, true);
        assert_eq!(s.shift, -f64::from(g.pitch));
        let src = gpu.prepare(lone, false)?;
        let frame = compose(&mut gpu, &src, s.shift).await?;
        let after = gpu.pixels(&frame)?;
        let last = expected
            .chunks_exact(WIDTH as usize * 4)
            .rposition(|r| r.chunks_exact(4).any(|p| p[3] > 0))
            .unwrap();
        for result in [
            difference::exact(&before, &after, &format!("surviving-descender-{i}"), |y| {
                y <= last
            }),
            content::stock(&format!("descender-{i}"), &expected, &after, false),
        ] {
            if let Err(e) = result {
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
