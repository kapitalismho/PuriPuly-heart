use super::*;
use graphics::STRIDE;
use puripuly_heart_overlay::{
    renderer::LineRole, CaptionBlock, CaptionLineLayout, CaptionPresentation, RenderedFrame,
    VisibleCaptionBlock,
};
use reading_cases::{
    both, chinese,
    controls::{consecutive_breaks, hard_secondary, pressure},
    korean, school,
};
use reference_tests::compose;

async fn independent(g: &mut Gpu, block: CaptionBlock) -> Result<(RenderedFrame, Vec<u8>)> {
    g.renderer.set_presentation(CaptionPresentation {
        text_scale: g.scale,
        speaker_divider: false,
        ..Default::default()
    });
    let f = g.renderer.render_blocks(vec![block])?;
    g.ready(true, &ReadinessCancellation::default()).await?;
    if (f.width(), f.height()) != (WIDTH, g.geometry.height) {
        return Err("stock reference is not the fixed ordinary viewport".into());
    }
    let bytes = g.pixels(&f)?;
    Ok((f, bytes))
}
fn bbox(l: &CaptionLineLayout) -> [i32; 4] {
    let b = l.visual_bounds;
    [
        (b.left_px * 0.75).floor() as i32,
        (b.top_px * 0.75).floor() as i32,
        (b.right_px * 0.75).ceil() as i32,
        (b.bottom_px * 0.75).ceil() as i32,
    ]
}
fn checked_geometry(l: &CaptionLineLayout, anchor: i32, h: i32) -> Result<[i32; 4]> {
    let r = bbox(l);
    if r[0] < 0
        || r[2] > WIDTH as i32
        || r[1] < anchor
        || r[3] > anchor + h
        || r[0] > r[2]
        || r[1] > r[3]
    {
        return Err(format!(
            "stock shaped {} outside its full region: {r:?}, {anchor}+{h}",
            l.text
        )
        .into());
    }
    Ok(r)
}
fn guide_witness(
    line: &CaptionLineLayout,
    block: &VisibleCaptionBlock,
    stock: &[u8],
    candidate: &[u8],
    without: &[u8],
) -> Result<Value> {
    let [x0, y0, x1, y1] = bbox(line);
    let region = [x0, y0, x1, y1];
    if x0 < 0
        || x1 > WIDTH as i32
        || y0 < 0
        || y1 as usize > stock.len() / STRIDE
        || y0 >= y1
        || x0 >= x1
    {
        return Err("guide outside unclipped reference".into());
    }
    for other in block
        .primary_lines
        .iter()
        .chain(block.secondary_line.iter())
        .chain(&block.reading_lines)
    {
        if std::ptr::eq(line, other) {
            continue;
        }
        let r = bbox(other);
        if y0 < r[3] && r[1] < y1 {
            return Err(format!(
                "guide and other reading/base ink bands overlap: {region:?} vs {r:?}"
            )
            .into());
        }
    }
    let (mut ink, mut without_ink, mut guide_only) = (0usize, 0usize, 0usize);
    for y in y0 as usize..y1 as usize {
        for x in x0 as usize..x1 as usize {
            let a = y * STRIDE + x * 4 + 3;
            ink += usize::from(stock[a] != 0);
            without_ink += usize::from(without[a] != 0);
            guide_only += usize::from(stock[a] != 0 && without[a] == 0);
        }
    }
    if guide_only == 0 {
        return Err(format!("no independently visible guide-only ink for {}", line.text).into());
    }
    let rows = y0 as usize * STRIDE..y1 as usize * STRIDE;
    let comparison = content::compare_stock(&stock[rows.clone()], &candidate[rows], false)?;
    Ok(
        json!({"role":if line.role==LineRole::PrimaryReading{"primary"}else{"secondary"},"text":line.text,"bbox":region,"ink":ink,"without_guides_ink":without_ink,"guide_only_ink":guide_only,"comparison":comparison}),
    )
}
fn near(a: f32, b: f32) -> Result<()> {
    if (a - b).abs() > 0.001 {
        Err(format!("font or slot differs: {a} vs {b}").into())
    } else {
        Ok(())
    }
}
async fn secondary_unit_removals(
    control: &mut Gpu,
    turn: Turn,
    registered_top: i32,
    block: &VisibleCaptionBlock,
    stock: &[u8],
) -> Result<Vec<Value>> {
    let mut registered = graphics::blocks(&[turn], control.geometry).remove(0);
    registered.slot_top_px = registered_top as f32 / 0.75;
    let units = registered
        .readings
        .secondary_readings
        .clone()
        .ok_or("missing converted secondary units")?;
    let line = block
        .reading_lines
        .iter()
        .find(|l| l.role == LineRole::SecondaryReading)
        .ok_or("missing declared multiword guide")?;
    let [x0, y0, x1, y1] = bbox(line);
    let mut evidence = Vec::new();
    for (i, unit) in units.iter().enumerate() {
        let Some(word) = &unit.reading else { continue };
        let mut others = units.to_vec();
        others[i].reading = None;
        others[i].language = None;
        others[i].scheme = None;
        let expected = others.iter().filter_map(|u| u.reading.as_deref());
        if !line
            .text
            .split_whitespace()
            .filter(|w| *w != word.as_str())
            .eq(expected)
        {
            return Err(
                "unit removal control must remove exactly one expected visible word".into(),
            );
        }
        let mut one_missing = registered.clone();
        one_missing.readings.secondary_readings = Some(others.into());
        let (frame, without) = independent(control, one_missing).await?;
        let altered = &frame.layout().visible_blocks[0];
        if !altered
            .reading_lines
            .iter()
            .filter(|l| l.role == LineRole::SecondaryReading)
            .flat_map(|l| l.text.split_whitespace())
            .eq(line.text.split_whitespace().filter(|w| *w != word.as_str()))
        {
            return Err("single-unit removal changed other visible guide words".into());
        }
        let mut count = 0;
        let mut witness = None;
        for y in y0..y1 {
            for x in x0..x1 {
                let p = y as usize * STRIDE + x as usize * 4;
                if stock[p + 3] != 0 && without[p + 3] == 0 {
                    count += 1;
                    witness.get_or_insert((x, y, p));
                }
            }
        }
        let (x, y, p) = witness
            .ok_or("removing a declared guide word removed no visible ink from its isolated row")?;
        evidence.push(json!({"role":"secondary","base":unit.text,"reading":word,"start":unit.start,"end":unit.end,"changed_ink":count,"witness":[x,y],"with":&stock[p..p+4],"without":&without[p..p+4]}));
    }
    Ok(evidence)
}
async fn prove(
    fixture: &str,
    t: Turn,
    scale: f32,
    companions: Option<(Turn, bool)>,
    g: &mut Gpu,
    control: &mut Gpu,
) -> Result<()> {
    let (turns, i) = match companions {
        Some((partner, true)) => (vec![partner, t], 1),
        Some((partner, false)) => (vec![t, partner], 0),
        None => (vec![t], 0),
    };
    let block = graphics::blocks(&turns, g.geometry).remove(i);
    let expected_anchor = oracle::anchor(g.geometry, scale, &turns, i);
    let (upper, lower) = oracle::protected_rows(g.geometry, scale);
    let h = upper.min(g.geometry.height as i32 - lower);
    let mut registered = block.clone();
    registered.slot_top_px = expected_anchor as f32 / 0.75;
    let mut ordinary = registered.clone();
    ordinary.readings = Default::default();
    let (ordinary_frame, _) = independent(control, ordinary).await?;
    let plain = &ordinary_frame.layout().visible_blocks[0];
    let ordinary_primary = plain.primary_lines[0].font_size_px;
    let ordinary_secondary = plain.secondary_line.as_ref().unwrap().font_size_px;
    let mut pending = registered.clone();
    pending.readings.primary_readings = None;
    pending.readings.secondary_readings = None;
    let (pending_frame, without) = independent(control, pending).await?;
    assert!(pending_frame.layout().visible_blocks[0]
        .reading_lines
        .is_empty());
    let (stock_frame, stock) = independent(control, registered).await?;
    let reference = &stock_frame.layout().visible_blocks[0];
    let expected = reading_expect::check(fixture, t, reference)?;
    let source = g.prepare(vec![block], false)?;
    assert!(!source.canonical_exception());
    let f = compose(g, &source, 0.).await?;
    let actual = &f.layout().visible_blocks[0];
    assert_eq!(reading_expect::check(fixture, t, actual)?, expected);
    near(actual.bounds.top_px * 0.75, expected_anchor as f32)?;
    near(actual.bounds.bottom_px * 0.75, (expected_anchor + h) as f32)?;
    near(reference.bounds.top_px, actual.bounds.top_px)?;
    near(reference.bounds.bottom_px, actual.bounds.bottom_px)?;
    for (l, r) in actual
        .primary_lines
        .iter()
        .chain(actual.secondary_line.iter())
        .chain(&actual.reading_lines)
        .zip(
            reference
                .primary_lines
                .iter()
                .chain(reference.secondary_line.iter())
                .chain(&reference.reading_lines),
        )
    {
        assert_eq!((&l.text, l.role), (&r.text, r.role));
        near(l.origin_x, r.origin_x)?;
        near(l.origin_y, r.origin_y)?;
        near(l.font_size_px, r.font_size_px)?;
        checked_geometry(r, expected_anchor, h)?;
        let wanted = match l.role {
            LineRole::Primary => ordinary_primary.min(132. * scale * 0.9),
            LineRole::Secondary => ordinary_secondary,
            LineRole::PrimaryReading => ordinary_primary * 22. / 41.,
            LineRole::SecondaryReading => ordinary_secondary * 18. / 25.,
        };
        near(l.font_size_px, wanted)?;
    }
    assert!(stock[..expected_anchor as usize * STRIDE]
        .iter()
        .all(|&x| x == 0));
    assert!(stock[(expected_anchor + h) as usize * STRIDE..]
        .iter()
        .all(|&x| x == 0));
    let column = g.capture_column(&source)?;
    let bytes = g.pixels(&f)?;
    assert!(bytes[..expected_anchor as usize * STRIDE]
        .iter()
        .all(|&b| b == 0));
    assert!(bytes[(expected_anchor + h) as usize * STRIDE..]
        .iter()
        .all(|&b| b == 0));
    let validation = g.validate(&f, &column, 0., &bytes)?;
    assert_eq!(validation["source_compared_bytes"], bytes.len());
    let support = content::compare_stock(&stock, &bytes, false)?;
    let witnesses = reference
        .reading_lines
        .iter()
        .map(|line| guide_witness(line, reference, &stock, &bytes, &without))
        .collect::<Result<Vec<_>>>()?;
    let mut measurement = json!({"input":t,"expected":expected,"layout":graphics::block_layout(actual),"fonts":{"ordinary_primary":ordinary_primary,"ordinary_secondary":ordinary_secondary,"preset_main":132.*scale},"guide_witnesses":witnesses,"stock":support,"expected_anchor":expected_anchor,"region_height_px":h,"source_generation":source.generation(),"source_oracle":validation["source_oracle"]});
    measurement["unit_removals"] = json!(if scale == 1.
        && matches!(fixture, "both-fit" | "secondary-school")
    {
        secondary_unit_removals(control, t, expected_anchor, reference, &stock).await?
    } else {
        Vec::new()
    });
    let mut raw = vec![
        ("stock", stock.as_slice()),
        ("source", bytes.as_slice()),
        ("without_guides", without.as_slice()),
    ];
    let (pair_pixels, partner_stock);
    if let Some(landmark) = match fixture {
        "both-fit" => Some("reference-pair"),
        "pressure-priority" => Some("overflow"),
        _ => None,
    } {
        let shown = steps("readings")
            .into_iter()
            .find(|s| s.name == landmark)
            .unwrap()
            .input
            .unwrap();
        assert_eq!(shown[0], t);
        let mut blocks = graphics::blocks(&shown, g.geometry);
        let partner = &mut blocks[1];
        partner.slot_top_px = oracle::anchor(g.geometry, scale, &shown, 1) as f32 / 0.75;
        let (isolated_partner, partner_pixels) = independent(control, partner.clone()).await?;
        partner_stock = partner_pixels;
        reading_expect::check(
            if landmark == "overflow" {
                "primary-zh"
            } else {
                "secondary-zh"
            },
            shown[1],
            &isolated_partner.layout().visible_blocks[0],
        )?;
        assert!(partner_stock[..lower as usize * STRIDE]
            .iter()
            .all(|&b| b == 0));
        assert!(stock[upper as usize * STRIDE..].iter().all(|&b| b == 0));
        let paired = g.prepare(graphics::blocks(&shown, g.geometry), true)?;
        let together = compose(g, &paired, 0.).await?;
        pair_pixels = g.pixels(&together)?;
        reading_expect::milestone(landmark, &shown, &together.layout().visible_blocks)?;
        let actual_column = g.capture_column(&paired)?;
        let validated = g.validate(&together, &actual_column, 0., &pair_pixels)?;
        let hi = upper as usize * STRIDE;
        let lo = lower as usize * STRIDE;
        measurement["display_pair"] = json!({"case_landmark":landmark,"turn_ids":[shown[0].id,shown[1].id],"source_generation":paired.generation(),"divider_safe_rows":[upper,lower],"upper":content::compare_stock(&stock[..hi],&pair_pixels[..hi],false)?,"lower":content::compare_stock(&partner_stock[lo..],&pair_pixels[lo..],false)?,"fixed_divider_bbox":validated["fixed_divider_bbox"],"source_oracle":validated["source_oracle"],"layout":graphics::layout(&together)});
        raw.push(("pair", pair_pixels.as_slice()));
        raw.push(("partner_stock", partner_stock.as_slice()));
    }
    content::receipt(
        "reading_content",
        fixture,
        scale,
        g.geometry.height,
        measurement,
        &raw,
    )
}

#[tokio::test]
async fn converted_roles_fit_fixed_panel_and_retain_independent_stock_ink() -> Result<()> {
    let mut g = Gpu::new(None, 1., true, true)?;
    let mut raw = Gpu::new(None, 1., false, true)?;
    let upper = Some((chinese(), false));
    let lower = Some((korean(true, false), true));
    for (name, t, slot) in [
        ("both-fit", both(), upper),
        ("primary-pending", korean(false, false), None),
        ("primary-ready", korean(true, false), upper),
        ("secondary-school", school(false), lower),
        ("primary-school-promoted", school(true), None),
        ("secondary-zh", chinese(), lower),
        ("crlf-secondary", hard_secondary(), None),
        ("double-cr", consecutive_breaks(), None),
        ("pressure-primary-only", pressure(true, false), upper),
        ("pressure-secondary-only", pressure(false, true), upper),
        ("pressure-priority", pressure(true, true), upper),
    ] {
        prove(name, t, 1., slot, &mut g, &mut raw)
            .await
            .map_err(|e| format!("{name}: {e}"))?;
    }
    prove(
        "primary-zh",
        reading_cases::chinese_cue(),
        1.,
        Some((pressure(true, true), true)),
        &mut g,
        &mut raw,
    )
    .await?;
    drop((g, raw));
    let mut large = Gpu::new(None, 1.2, true, true)?;
    let mut independent = Gpu::new(None, 1.2, false, true)?;
    prove(
        "secondary-school",
        school(false),
        1.2,
        lower,
        &mut large,
        &mut independent,
    )
    .await?;
    Ok(())
}
#[tokio::test]
async fn independent_reading_witness_rejects_missing_guide() -> Result<()> {
    let mut raw = Gpu::new(None, 1., false, true)?;
    let t = korean(true, false);
    let data = graphics::blocks(&[t], raw.geometry);
    let mut pending = data[0].clone();
    pending.readings.primary_readings = None;
    let (no_guides, without) = independent(&mut raw, pending).await?;
    assert!(
        reading_expect::check("primary-ready", t, &no_guides.layout().visible_blocks[0]).is_err()
    );
    let (frame, stock) = independent(&mut raw, data[0].clone()).await?;
    let b = &frame.layout().visible_blocks[0];
    reading_expect::check("primary-ready", t, b)?;
    let line = b
        .reading_lines
        .iter()
        .find(|l| l.text == "hakgyo")
        .ok_or("missing positive Korean guide")?;
    guide_witness(line, b, &stock, &stock, &without)?;
    let mut missing = stock.clone();
    let [x0, y0, x1, y1] = bbox(line);
    for y in y0..y1 {
        missing[y as usize * STRIDE + x0 as usize * 4..y as usize * STRIDE + x1 as usize * 4]
            .fill(0);
    }
    assert!(guide_witness(line, b, &stock, &missing, &without).is_err());
    assert!(guide_witness(line, b, &missing, &missing, &without).is_err());
    assert!(content::compare_stock(&stock, &missing, false).is_err());
    Ok(())
}
