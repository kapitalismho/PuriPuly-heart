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
    for (name, turns, elapsed) in std::iter::once((
        "cue",
        vec![Turn {
            id: "cue",
            main: "large",
            secondary: "OFF | no motion",
            languages: ["en", "en"],
            peer: false,
        }],
        0,
    ))
    .chain(
        steps("large")
            .into_iter()
            .filter_map(|x| x.input.map(|t| (x.name, t, x.ms))),
    ) {
        let mut other = turns.clone();
        if name == "cue" {
            other[0].secondary = "SCROLL | Basic scroll 220 ms";
        }
        let data = blocks(&turns, g);
        let other = blocks(&other, g);
        direct = direct.prepare(&data, g, false);
        a.prepare(data, &direct, false, &stop).await?;
        scene = scene.prepare(&other, g, true);
        b.prepare(other, &scene, false, &stop).await?;
        scene.published(epoch + Duration::from_millis(elapsed), period);
        if name != "cue" {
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
