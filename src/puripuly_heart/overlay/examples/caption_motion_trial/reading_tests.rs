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
    fixture: &str,
    turn: Turn,
    registered_top: i32,
    block: &VisibleCaptionBlock,
    stock: &[u8],
    actual: &[u8],
    files: &mut Value,
) -> Result<Vec<Value>> {
    let mut control = Gpu::for_guide_diagnostics(1.)?;
    let mut registered = graphics::blocks(&[turn], control.geometry).remove(0);
    registered.slot_top_px = registered_top as f32 / 0.75;
    let units = registered
        .readings
        .secondary_readings
        .clone()
        .ok_or("missing converted secondary units")?;
    let source = turn
        .readings
        .unwrap()
        .secondary_reading_text
        .as_deref()
        .unwrap_or(turn.secondary);
    let (original, normal) = independent(&mut control, registered).await?;
    if &original.layout().visible_blocks[0] != block || normal != stock {
        return Err(
            "unsuppressed diagnostic stock differs from independent registered stock".into(),
        );
    }
    drop(normal);
    let line = block
        .reading_lines
        .iter()
        .find(|l| l.role == LineRole::SecondaryReading)
        .ok_or("missing multiword guide")?;
    let [x0, y0, x1, y1] = bbox(line);
    let width = (x1 - x0) as usize;
    let guide_index = |x: i32, y: i32| (y - y0) as usize * width + (x - x0) as usize;
    let mut controls = Vec::new();
    let mut byte = 0;
    for unit in units.iter() {
        let text_range = byte..byte + unit.text.len();
        assert_eq!(source.get(text_range.clone()), Some(unit.text.as_str()));
        byte = text_range.end;
        let Some(word) = &unit.reading else { continue };
        let frame = control.renderer.redraw_without_guide_unit(
            turn.id,
            LineRole::SecondaryReading,
            text_range.clone(),
        )?;
        control
            .ready(true, &ReadinessCancellation::default())
            .await?;
        assert_eq!(
            &frame.layout().visible_blocks,
            &original.layout().visible_blocks
        );
        let without = control.pixels(&frame)?;
        let mut delta = [x1, y1, x0, y0];
        let mut exclusive = Vec::new();
        let mut alpha = vec![0; width * (y1 - y0) as usize];
        for (y, (before, after)) in stock
            .chunks_exact(STRIDE)
            .zip(without.chunks_exact(STRIDE))
            .enumerate()
        {
            let y = y as i32;
            if !(y0..y1).contains(&y) {
                if before != after {
                    return Err(format!("suppressing {word} changed another row at {y}").into());
                }
                continue;
            }
            let a = x0 as usize * 4;
            let b = x1 as usize * 4;
            if before[..a] != after[..a] || before[b..] != after[b..] {
                return Err(format!("suppressing {word} changed paint outside the guide").into());
            }
            for (x, (p, q)) in (x0..x1).zip(
                before[a..b]
                    .chunks_exact(4)
                    .zip(after[a..b].chunks_exact(4)),
            ) {
                let i = guide_index(x, y);
                alpha[i] = q[3];
                if p == q {
                    continue;
                }
                delta = [
                    delta[0].min(x),
                    delta[1].min(y),
                    delta[2].max(x + 1),
                    delta[3].max(y + 1),
                ];
                if p[3] == 0 && q[3] != 0 {
                    return Err(format!("suppressing {word} added ink at {x},{y}").into());
                }
                if p[3] != 0 && q[3] == 0 {
                    if actual[y as usize * STRIDE + x as usize * 4 + 3] == 0 {
                        return Err(format!("submitted {word} missing stock ink at {x},{y}").into());
                    }
                    exclusive.push(i);
                }
            }
        }
        let &i = exclusive
            .first()
            .ok_or("guide word has no independently attributable paint")?;
        let x = x0 as usize + i % width;
        let y = y0 as usize + i / width;
        let p = y * STRIDE + x * 4;
        let key = format!("omit_secondary_{}_{}", unit.start, unit.end);
        if let Some(dir) = std::env::var_os("PURIPULY_TRIAL_QUALITY_EVIDENCE") {
            let name = format!("reading_content-{fixture}-1-{key}.bgra");
            std::fs::create_dir_all(&dir)?;
            std::fs::write(PathBuf::from(dir).join(&name), &without)?;
            files[&key] = json!(name);
        }
        let proof = json!({"role":"secondary","base":unit.text,"reading":word,"start":unit.start,"end":unit.end,"source_bytes":[text_range.start,text_range.end],"changed_ink":exclusive.len(),"changed_bbox":delta,"guide_bbox":[x0,y0,x1,y1],"raw_key":key,"witness":[x,y],"with":&stock[p..p+4],"without":&without[p..p+4]});
        controls.push((word, exclusive, alpha, proof));
    }
    assert_eq!(source.len(), byte);
    assert!(controls.windows(2).all(|w| {
        let center = |p: &Value| {
            p["changed_bbox"][0].as_i64().unwrap() + p["changed_bbox"][2].as_i64().unwrap()
        };
        center(&w[0].3) < center(&w[1].3)
    }));
    let mut evidence = Vec::new();
    for (target, _, suppressed, proof) in &controls {
        let rejected: Vec<_> = controls
            .iter()
            .filter(|(_, support, _, _)| support.iter().any(|&i| suppressed[i] == 0))
            .map(|v| v.0.as_str())
            .collect();
        if rejected != [target.as_str()] {
            return Err(format!("suppressing {target} rejected {rejected:?}").into());
        }
        let mut proof = proof.clone();
        proof["mutation_rejected"] = json!(rejected);
        evidence.push(proof);
    }
    Ok(evidence)
}
fn lower_stock_diagnostic(
    stock: &[u8],
    actual: &[u8],
    first_row: i32,
    partner: &VisibleCaptionBlock,
    source: &Value,
) -> Result<()> {
    let Some(dir) = std::env::var_os("PURIPULY_TRIAL_DIFF_EVIDENCE") else {
        return Ok(());
    };
    let dir = PathBuf::from(dir).join("pressure-priority-lower");
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join("stock.bgra"), stock)?;
    std::fs::write(dir.join("submitted.bgra"), actual)?;
    let mut missing = Vec::new();
    for (i, (p, q)) in stock
        .chunks_exact(4)
        .zip(actual.chunks_exact(4))
        .enumerate()
    {
        if p[3] == 0 || q[3] != 0 {
            continue;
        }
        let x = (i % WIDTH as usize) as i32;
        let y = first_row + (i / WIDTH as usize) as i32;
        let owners: Vec<_> = partner
            .primary_lines
            .iter()
            .chain(partner.secondary_line.iter())
            .chain(&partner.reading_lines)
            .filter(|l| {
                let [a, b, c, d] = bbox(l);
                (a..c).contains(&x) && (b..d).contains(&y)
            })
            .map(|l| json!({"role":format!("{:?}",l.role),"text":l.text}))
            .collect();
        missing.push(json!({"x":x,"y":y,"rows":owners,"stock":p,"actual":q}));
    }
    if !missing.is_empty() {
        eprintln!(
            "R:cue independently observed stock support missing: {}",
            json!(missing)
        );
    }
    std::fs::write(
        dir.join("registration.json"),
        serde_json::to_vec_pretty(
            &json!({"width":WIDTH,"first_row":first_row,"height":stock.len()/STRIDE,"format":"PBGRA8","source_oracle":source,"layout":graphics::block_layout(partner),"missing":missing}),
        )?,
    )?;
    Ok(())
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
    let mut files = json!({});
    measurement["unit_removals"] = json!(if scale == 1.
        && matches!(fixture, "both-fit" | "secondary-school")
    {
        secondary_unit_removals(
            fixture,
            t,
            expected_anchor,
            reference,
            &stock,
            &bytes,
            &mut files,
        )
        .await?
    } else {
        Vec::new()
    });
    measurement["raw"] = files;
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
        if fixture == "pressure-priority" {
            lower_stock_diagnostic(
                &partner_stock[lo..],
                &pair_pixels[lo..],
                lower,
                &isolated_partner.layout().visible_blocks[0],
                &validated["source_oracle"],
            )?;
        }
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
#[ignore = "isolated pre-assertion capture for the pressure-pair stock diagnostic"]
async fn capture_pressure_pair_independent_lower_stock() -> Result<()> {
    let mut scroll = Gpu::new(None, 1., true, true)?;
    let mut control = Gpu::new(None, 1., false, true)?;
    prove(
        "pressure-priority",
        pressure(true, true),
        1.,
        Some((chinese(), false)),
        &mut scroll,
        &mut control,
    )
    .await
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
