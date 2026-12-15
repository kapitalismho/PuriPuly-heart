use super::*;
use crate::photo::processing::{ErasePatch, PixelRect, Rect};
use crate::photo::typeset::PhotoTypesetter;

fn region(width: u32) -> PreparedRegion {
    let roi = PixelRect {
        x: 0,
        y: 0,
        width: 80,
        height: 40,
    };
    let core = GrayImage::from_fn(80, 40, |x, _| {
        image::Luma([if x % 20 < width { 255 } else { 0 }])
    });
    PreparedRegion {
        bbox: Rect {
            left: 0.0,
            top: 0.0,
            right: 80.0,
            bottom: 40.0,
        },
        roi,
        core,
        recovered: GrayImage::new(80, 40),
        glyph_size: 40.0,
        source_lines: 1,
        fill: [0; 3],
        erase: Some(ErasePatch {
            rect: roi,
            pixels: image::RgbaImage::new(80, 40),
        }),
        mask_ms: 0.0,
        erase_ms: 0.0,
    }
}

#[test]
fn source_stroke_and_evidence_bound_emphasis() {
    let mut heavy = region(8);
    let light = region(2);
    let mut info = SourceMeasurement {
        angle_degrees: 0.0,
        direction: Direction::Horizontal,
        extent: heavy.bbox,
        slots: vec![],
        glyph_size: 40.0,
        center: [40.0, 20.0],
    };
    let select = |r: &PreparedRegion, hint| choose(FontHint::Sans, hint, &info, r, None);
    assert_eq!(select(&heavy, LayoutHint::Heading), Face::Bold);
    assert_eq!(select(&light, LayoutHint::Heading), Face::Base);
    assert_eq!(select(&heavy, LayoutHint::Left), Face::Base);
    assert_eq!(select(&region(14), LayoutHint::Bubble), Face::Bold);
    assert_eq!(
        choose(FontHint::Legacy, LayoutHint::Heading, &info, &heavy, None),
        Face::Base
    );
    assert_eq!(
        choose(
            FontHint::Sans,
            LayoutHint::Item,
            &info,
            &light,
            Some(Face::Bold)
        ),
        Face::Bold
    );
    info.glyph_size = 19.0;
    assert_eq!(
        choose(FontHint::Sans, LayoutHint::Heading, &info, &heavy, None),
        Face::Base
    );
    assert_eq!(
        choose(FontHint::Round, LayoutHint::Left, &info, &heavy, None),
        Face::Round
    );
    heavy.erase = None;
    assert_eq!(
        choose(FontHint::Round, LayoutHint::Left, &info, &heavy, None),
        Face::Base
    );
}

#[test]
fn vertical_punctuation_never_uses_incomplete_rounded_faces() {
    let r = region(2);
    let info = SourceMeasurement {
        angle_degrees: 0.0,
        direction: Direction::Vertical,
        extent: r.bbox,
        slots: vec![],
        glyph_size: 40.0,
        center: [40.0, 20.0],
    };
    for hint in [FontHint::Round, FontHint::Hand] {
        assert_eq!(
            choose(hint, LayoutHint::Strip, &info, &r, Some(Face::Round)),
            Face::Base
        );
    }
}

#[test]
fn switching_fonts_restores_measured_ink_and_missing_faces_fall_back() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../src/puripuly_heart/data/fonts");
    let mut setter = PhotoTypesetter::with_font_dir(&dir).unwrap();
    let m = &mut setter.metrics;
    m.font_dir = None;
    let mut resolve = |face| {
        m.select(Some("ko"), "한글", face, Direction::Horizontal)
            .unwrap();
        let actual = m.measure(sample(Bucket::CjkKo), 1.0).unwrap().ink.height();
        assert!((actual - m.font_metrics.ink_ratio).abs() < 0.0001);
        (m.font_metrics.family.clone(), m.font_metrics.weight, actual)
    };
    let base = resolve(Face::Base);
    let round = resolve(Face::Round);
    assert_eq!(round.0, "NanumSquareRound");
    assert_eq!(round.1, 800);
    assert_ne!(base.2, round.2);
    assert_eq!(resolve(Face::Bold), base);
    assert_eq!(resolve(Face::Round), round);
    for (code, text, family) in [
        ("ja", "あいう", "Rounded Mplus 1c"),
        ("en", "Letters", "Rounded Mplus 1c"),
        ("zh-CN", "中文", "Resource Han Rounded CN"),
    ] {
        m.select(Some(code), text, Face::Round, Direction::Horizontal)
            .unwrap();
        assert_eq!(m.font_metrics.family, family);
        assert_eq!(m.font_metrics.weight, 700);
    }
}
