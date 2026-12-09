use super::*;
use puripuly_heart_overlay::{CaptionLineLayout, VisibleCaptionBlock};

fn spans(parts: &[(&str, &str, &str, &str)]) -> Value {
    let mut start = 0;
    Value::Array(
        parts
            .iter()
            .map(|&(text, reading, language, scheme)| {
                let end = start + text.chars().count();
                let mut span = json!({"start":start,"end":end,"text":text});
                if !reading.is_empty() {
                    span["reading"] = reading.into();
                    span["language"] = language.into();
                    span["scheme"] = scheme.into();
                }
                start = end;
                span
            })
            .collect(),
    )
}

fn snapshot(revision: u64, enabled: bool, ready: bool) -> OverlayPresentationSnapshot {
    let mut scene = json!({"revision":revision,"speaker_divider":true,"blocks":[
        {"id":"upper","occupant_key":"upper","appearance_seq":1,"channel":"peer","block_variant":"finalized",
         "speaker_style":"cyan","primary_language":"ko","primary_text":"도쿄에서 만나요.","secondary_language":"ja","secondary_text":"東京　　　　駅","secondary_enabled":true},
        {"id":"lower","occupant_key":"lower","appearance_seq":2,"channel":"self","block_variant":"finalized",
         "primary_language":"ko","primary_text":"같이 👩‍💻 한 ㅋㅋ 北京","secondary_enabled":false}
    ]});
    if enabled {
        scene["blocks"][0]["secondary_reading_eligible"] = true.into();
        scene["blocks"][1]["primary_reading_eligible"] = true.into();
    }
    if ready {
        scene["blocks"][0]["secondary_readings"] = spans(&[
            ("東京", "とうきょう", "ja", "furigana"),
            ("　　　　", "", "", ""),
            ("駅", "えき", "ja", "furigana"),
        ]);
        scene["blocks"][1]["primary_readings"] = spans(&[
            ("같이", "gachi", "ko", "rr"),
            (" 👩‍💻 한 ㅋㅋ ", "", "", ""),
            ("北", "běi", "zh", "pinyin"),
            ("京", "jīng", "zh", "pinyin"),
        ]);
    }
    serde_json::from_value(scene).unwrap()
}

fn color_extent(
    pixels: &[u8],
    width: usize,
    line: &CaptionLineLayout,
    x: std::ops::Range<usize>,
    end_y: usize,
) -> Option<(usize, usize)> {
    let mut extent = None;
    for row in pixels
        .chunks_exact(width * 4)
        .take(end_y.min(line.visual_bounds.bottom_px.max(0.).ceil() as usize))
        .skip(line.visual_bounds.top_px.max(0.).floor() as usize)
    {
        for index in x.clone() {
            let px = &row[index * 4..][..4];
            if px[3] > 192 && px[..3].iter().any(|&v| v > 150) {
                let (lo, hi) = extent.get_or_insert((index, index));
                *lo = (*lo).min(index);
                *hi = (*hi).max(index);
            }
        }
    }
    extent
}

async fn observe(
    renderer: &CaptionRenderer,
    runtime: &OverlayRuntime,
) -> (RenderedFrame, Duration) {
    let start = Instant::now();
    let frame = renderer.render_blocks(runtime.caption_blocks()).unwrap();
    assert_eq!(
        renderer
            .prepare_frame_for_submission(&Default::default())
            .await,
        ReadinessOutcome::Ready
    );
    let elapsed = start.elapsed();
    assert_eq!(frame.diagnostics().directwrite_layout_success_count, 1);
    (frame, elapsed)
}

async fn warm_median(renderer: &CaptionRenderer, runtime: &OverlayRuntime) -> Duration {
    let mut times = [Duration::ZERO; 7];
    for time in &mut times {
        *time = observe(renderer, runtime).await.1;
    }
    times.sort_unstable();
    times[3]
}

fn visible_ends(upper: &VisibleCaptionBlock, lower: &VisibleCaptionBlock) -> (f32, f32, f32) {
    (
        upper.bounds.bottom_px,
        lower.bounds.top_px,
        lower.bounds.bottom_px,
    )
}

fn assert_fitted_guide(
    base: &CaptionLineLayout,
    guide: &CaptionLineLayout,
    base_size: f32,
    guide_size: f32,
) {
    assert!(
        (base.font_size_px - base_size).abs() < 0.01,
        "base={} expected={base_size}",
        base.font_size_px
    );
    assert!(
        (guide.font_size_px - guide_size).abs() < 0.01,
        "guide={} expected={guide_size}",
        guide.font_size_px
    );
}

#[tokio::test]
async fn windows_graphics_word_readings_late_pixels_stay_inside_reserved_roles() {
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::IDXGIDevice;
    let renderer = CaptionRenderer::new().unwrap();
    assert!(renderer.font_initialization_warning().is_none());
    renderer.set_presentation(CaptionPresentation {
        speaker_divider: true,
        ..Default::default()
    });
    let mut runtime = OverlayRuntime::new(snapshot(1, false, false));
    let (off, cold_off) = observe(&renderer, &runtime).await;
    let (off_replay, warm_off) = observe(&renderer, &runtime).await;
    assert_eq!(off_replay.diagnostics().layout_cache_hits, 2);
    let off_pixels = read_pixels(&off);
    runtime.apply_snapshot(snapshot(2, true, false));
    let (pending, pending_time) = observe(&renderer, &runtime).await;
    let pending_pixels = read_pixels(&pending);
    assert_eq!(pending.height(), off.height());
    let pending_blocks = &pending.layout().visible_blocks;
    assert!(pending_blocks.iter().all(|b| b.reading_lines.is_empty()));
    assert!(pending_blocks[0].secondary_reserved);
    assert!(!pending_blocks[1].secondary_reserved);
    let slot_order = runtime.state().scene().slots()[1]
        .as_ref()
        .unwrap()
        .slot_entry_order;
    assert!(matches!(
        runtime.apply_snapshot(snapshot(3, true, true)),
        SnapshotApplyOutcome::Applied {
            visual_changed: true,
            redraw_requested: true,
            ..
        }
    ));
    assert_eq!(
        runtime.state().scene().slots()[1]
            .as_ref()
            .unwrap()
            .slot_entry_order,
        slot_order
    );
    let (ready, cold_on) = observe(&renderer, &runtime).await;
    let blocks = &ready.layout().visible_blocks;
    assert_eq!(ready.height(), pending.height());
    assert_eq!(
        ready.layout().speaker_divider,
        pending.layout().speaker_divider
    );
    assert_eq!(
        visible_ends(&blocks[0], &blocks[1]),
        visible_ends(&pending_blocks[0], &pending_blocks[1])
    );
    assert_eq!(blocks[0].primary_lines, pending_blocks[0].primary_lines);
    assert_eq!(blocks[1].primary_lines[0].text, "같이 👩‍💻 한 ㅋㅋ 北京");
    let upper = &blocks[0];
    let reading = &upper.reading_lines[0];
    let base = upper.secondary_line.as_ref().unwrap();
    assert_eq!(reading.text, "とうきょう えき");
    assert_eq!(blocks[1].reading_lines[0].text, "gachi běi jīng");
    assert_fitted_guide(base, reading, 81.84, 81.84 * 18.0 / 25.0);
    assert_fitted_guide(
        &blocks[1].primary_lines[0],
        &blocks[1].reading_lines[0],
        132.0 * 0.9,
        132.0 * 22.0 / 41.0,
    );
    let pixels = read_pixels(&ready);
    if let Some(path) = std::env::var_os("PURIPULY_TEST_READING_FRAME") {
        let mut rgba = pixels.clone();
        for pixel in rgba.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
        image::save_buffer(
            path,
            &rgba,
            ready.width(),
            ready.height(),
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
    let width = ready.width() as usize;
    for half in [0..width / 2, width / 2..width] {
        let base_extent = color_extent(
            &pixels,
            width,
            base,
            half.clone(),
            base.visual_bounds.bottom_px.ceil() as usize,
        )
        .unwrap();
        let ruby_extent = color_extent(
            &pixels,
            width,
            reading,
            half.clone(),
            upper.bounds.bottom_px as usize,
        )
        .unwrap();
        assert!(color_extent(
            &pending_pixels,
            width,
            reading,
            half,
            upper.bounds.bottom_px as usize
        )
        .is_none());
        let center = |(lo, hi): (usize, usize)| (lo + hi) as f32 / 2.0;
        assert!(
            (center(base_extent) - center(ruby_extent)).abs() < reading.font_size_px * 0.25,
            "base={base_extent:?} reading={ruby_extent:?}"
        );
    }
    let lower_read = &blocks[1].reading_lines[0];
    assert!(color_extent(
        &pixels,
        width,
        lower_read,
        0..width,
        blocks[1].bounds.bottom_px as usize
    )
    .is_some());
    assert!(color_extent(
        &pending_pixels,
        width,
        lower_read,
        0..width,
        blocks[1].bounds.bottom_px as usize
    )
    .is_none());
    let (replay, warm_on) = observe(&renderer, &runtime).await;
    assert_eq!(replay.diagnostics().layout_cache_hits, 2);
    assert_eq!(replay.diagnostics().block_cache_hits, 2);
    assert_eq!(replay.diagnostics().line_cache_misses, 0);
    assert!(read_pixels(&replay) == pixels);
    let adapter = unsafe {
        let device: IDXGIDevice = ready
            .d3d11_texture()
            .unwrap()
            .GetDevice()
            .unwrap()
            .cast()
            .unwrap();
        device.GetAdapter().unwrap().GetDesc().unwrap()
    };
    let name = String::from_utf16_lossy(&adapter.Description);
    let warm_on_median = warm_median(&renderer, &runtime).await;
    runtime.apply_snapshot(snapshot(4, false, false));
    let (disabled, _) = observe(&renderer, &runtime).await;
    assert!(read_pixels(&disabled) == off_pixels);
    let warm_off_median = warm_median(&renderer, &runtime).await;
    println!("adapter={} target={}x{} -> {}x{} render+GPU-ready cold_off={cold_off:?} warm_off={warm_off:?} pending={pending_time:?} cold_on={cold_on:?} warm_on={warm_on:?} median7_off={warm_off_median:?} median7_on={warm_on_median:?} cached_layouts={} cached_lines={} cached_blocks={}", name.trim_end_matches('\0'),off.width(),off.height(),ready.width(),ready.height(),replay.diagnostics().layout_cache_size,replay.diagnostics().line_cache_size,replay.diagnostics().block_cache_size);
    let mut awaiting_translation = snapshot(5, true, false);
    awaiting_translation.blocks[1].secondary_enabled = true;
    runtime.apply_snapshot(awaiting_translation.clone());
    let (awaiting, _) = observe(&renderer, &runtime).await;
    assert!(awaiting.layout().visible_blocks[1].secondary_reserved);
    assert_eq!(awaiting.height(), pending.height());
    awaiting_translation.revision += 1;
    awaiting_translation.blocks[1].secondary_text = "Translation arrived".into();
    runtime.apply_snapshot(awaiting_translation);
    let (translated, _) = observe(&renderer, &runtime).await;
    assert_eq!(translated.height(), awaiting.height());
}

#[tokio::test]
async fn windows_graphics_long_ruby_clips_complete_pairs_and_drops_an_oversize_reading() {
    use puripuly_heart_overlay::renderer::LineRole;

    let renderer = CaptionRenderer::new().unwrap();
    let primary = format!("福{}", "寿".repeat(95));
    let secondary = "北京".repeat(40);
    let oversized = "あ".repeat(128);
    let mut primary_words = [("寿", "ことぶき", "ja", "furigana"); 96];
    primary_words[0] = ("福", &oversized, "ja", "furigana");
    primary_words[95].1 = "じゅ";
    let mut secondary_words = [("北京", "běi jīng", "zh", "pinyin"); 40];
    secondary_words[39].1 = "Běijīng";

    for guide_primary in [true, false] {
        let mut payload = json!({"revision":1,"blocks":[{
            "id":"ruby","occupant_key":"ruby","channel":"peer","appearance_seq":1,"block_variant":"finalized",
            "primary_text":primary,"primary_language":"ja","secondary_text":secondary,"secondary_language":"zh",
            "secondary_enabled":true,"primary_reading_eligible":guide_primary,"secondary_reading_eligible":!guide_primary
        }]});
        let mut runtime = OverlayRuntime::new(serde_json::from_value(payload.clone()).unwrap());
        let (pending, _) = observe(&renderer, &runtime).await;
        let waiting = &pending.layout().visible_blocks[0];
        assert!(waiting.reading_lines.is_empty());

        payload["revision"] = 2.into();
        if guide_primary {
            payload["blocks"][0]["primary_readings"] = spans(&primary_words);
        } else {
            payload["blocks"][0]["secondary_readings"] = spans(&secondary_words);
        }
        runtime.apply_snapshot(serde_json::from_value(payload).unwrap());
        let (ready, _) = observe(&renderer, &runtime).await;
        let block = &ready.layout().visible_blocks[0];
        assert_eq!(ready.height(), pending.height());
        assert_eq!(block.bounds, waiting.bounds);
        assert!(block.bounds.top_px >= 0.0 && block.bounds.bottom_px <= ready.height() as f32);
        assert!(block.truncated_primary && block.truncated_secondary);
        assert_eq!(block.primary_lines.len(), 2);
        let secondary_line = block.secondary_line.as_ref().unwrap();

        if guide_primary {
            assert_eq!(block.reading_lines.len(), block.primary_lines.len());
            let mut visible = 0;
            for (i, (base, guide)) in block
                .primary_lines
                .iter()
                .zip(&block.reading_lines)
                .enumerate()
            {
                let text = if i == 0 {
                    base.text.strip_prefix('福').unwrap()
                } else {
                    base.text.strip_suffix('…').unwrap()
                };
                let count = text.chars().count();
                assert!(count > 0 && text.chars().all(|c| c == '寿'));
                visible += count;
                assert_eq!(guide.role, LineRole::PrimaryReading);
                assert_eq!(guide.text, vec!["ことぶき"; count].join(" "));
                assert_fitted_guide(base, guide, 132.0 * 0.8, 132.0 * 0.8 * 22.0 / 41.0);
            }
            assert!(visible < primary_words.len() - 1);
        } else {
            let [guide] = block.reading_lines.as_slice() else {
                panic!("expected one guide for the visible secondary row");
            };
            let text = secondary_line.text.strip_suffix('…').unwrap();
            let count = text.matches("北京").count();
            assert!(count > 0 && count < secondary_words.len());
            assert_eq!(text, "北京".repeat(count));
            assert_eq!(guide.role, LineRole::SecondaryReading);
            assert_eq!(guide.text, vec!["běi jīng"; count].join(" "));
            assert_fitted_guide(
                secondary_line,
                guide,
                81.84 * 0.8,
                81.84 * 0.8 * 18.0 / 25.0,
            );
        }

        let pixels = read_pixels(&ready);
        let width = ready.width() as usize;
        for guide in &block.reading_lines {
            let extent = color_extent(
                &pixels,
                width,
                guide,
                0..width,
                block.bounds.bottom_px.ceil() as usize,
            )
            .unwrap();
            assert!(extent.0 > 0 && extent.1 + 1 < width);
        }
    }
}

#[tokio::test]
async fn windows_graphics_same_ruby_text_moves_to_correct_occurrence_without_stale_ink() {
    let renderer = CaptionRenderer::new().unwrap();
    let source = "今日　　　　今日";
    let scene = |revision, left| {
        let guide = ("今日", "きょう", "ja", "furigana");
        let plain = ("今日", "", "", "");
        serde_json::from_value(json!({"revision":revision,"blocks":[{
            "id":"repeat","occupant_key":"repeat","appearance_seq":1,"channel":"self","block_variant":"finalized","primary_text":source,"primary_language":"ja",
            "primary_readings":spans(&[if left { guide } else { plain },("　　　　","","",""),if left { plain } else { guide }])
        }]})).unwrap()
    };
    let mut runtime = OverlayRuntime::new(scene(1, true));
    for (revision, left) in [(1, true), (2, false), (3, true)] {
        if revision > 1 {
            runtime.apply_snapshot(scene(revision, left));
        }
        let (frame, _) = observe(&renderer, &runtime).await;
        let block = &frame.layout().visible_blocks[0];
        assert_eq!(block.primary_lines[0].text, source);
        let lane = &block.reading_lines[0];
        assert_eq!(lane.text, "きょう");
        let pixels = read_pixels(&frame);
        let width = frame.width() as usize;
        for (half, expected) in [(0..width / 2, left), (width / 2..width, !left)] {
            assert_eq!(
                color_extent(&pixels, width, lane, half, block.bounds.bottom_px as usize).is_some(),
                expected
            );
        }
    }
}

#[tokio::test]
async fn windows_graphics_reading_update_submits_new_pixels_without_another_caption_admission() {
    let renderer = CaptionRenderer::new().unwrap();
    let logger = test_logger("reading-presentation-only").await;
    let (mut bridge, server) = connect_test_bridge().await;
    let mut runtime = OverlayRuntime::new(snapshot(1, true, false));
    let mut submitter = RecordingSubmitter::default();
    for revision in 1..=3 {
        if revision > 1 {
            let mut next = snapshot(revision, true, true);
            if revision == 3 {
                next.blocks[0].primary_text = "A new translation".into();
            }
            runtime.apply_snapshot(next);
        }
        runtime
            .submit_frame_if_needed(&renderer, &mut submitter, &mut bridge, &logger)
            .await
            .unwrap();
    }
    let submitted: Vec<_> = runtime
        .presentation_diagnostics()
        .records()
        .iter()
        .filter(|record| record.stage == PresentationStage::SubmissionReturned)
        .map(|record| (record.logical_revision, record.render_generation))
        .collect();
    assert_eq!(submitted, [(1, Some(1)), (1, Some(2)), (2, Some(3))]);
    drop(bridge);
    server.await.unwrap();
}

#[tokio::test]
async fn windows_graphics_mandatory_cluster_breaks_bound_base_and_guide_pixels() {
    let renderer = CaptionRenderer::new().unwrap();
    for (sep, mandatory) in [
        ("\n", true),
        ("\r", true),
        ("\r\n", true),
        ("\u{0085}", true),
        ("\u{2028}", true),
        ("\u{2029}", true),
        (" ", false),
        ("\u{3000}", false),
    ] {
        let mut school_pixels = None;
        for (suffix, reading) in [("学校", "がっこう"), ("先生", "せんせい")] {
            let annotated = |word, pronunciation| {
                spans(&[
                    ("東京", "とうきょう", "ja", "furigana"),
                    (sep, "", "", ""),
                    (word, pronunciation, "ja", "furigana"),
                ])
            };
            let primary = format!("東京{sep}学校");
            let secondary = format!("東京{sep}{suffix}");
            let runtime = OverlayRuntime::new(serde_json::from_value(json!({"revision":1,"blocks":[{
                "id":"breaks","occupant_key":"breaks","appearance_seq":1,"channel":"peer","block_variant":"finalized",
                "primary_language":"ja","primary_text":format!("東\n京{sep}学校"),"primary_reading_text":primary,
                "primary_readings":annotated("学校", "がっこう"),
                "secondary_language":"ja","secondary_text":secondary,"secondary_enabled":true,
                "secondary_readings":annotated(suffix, reading)
            }]})).unwrap());
            let (frame, _) = observe(&renderer, &runtime).await;
            let block = &frame.layout().visible_blocks[0];
            assert!(!block.truncated_primary);
            assert_eq!(block.truncated_secondary, mandatory, "{sep:?}");
            let lines: Vec<_> = block
                .primary_lines
                .iter()
                .map(|s| s.text.as_str())
                .collect();
            let readings: Vec<_> = block
                .reading_lines
                .iter()
                .map(|s| s.text.as_str())
                .collect();
            if mandatory {
                assert_eq!(lines, ["東京", "学校"]);
                assert_eq!(block.secondary_line.as_ref().unwrap().text, "東京…");
                assert_eq!(readings, ["とうきょう", "がっこう", "とうきょう"]);
            } else {
                assert_eq!(lines, [primary.as_str()]);
                assert_eq!(block.secondary_line.as_ref().unwrap().text, secondary);
                assert_eq!(
                    readings,
                    ["とうきょう がっこう", &format!("とうきょう {reading}")]
                );
            }
            let pixels = read_pixels(&frame);
            if let Some(previous) = school_pixels.take() {
                assert_eq!(
                    pixels == previous,
                    mandatory,
                    "hidden vs visible suffix at {sep:?}"
                );
            } else {
                school_pixels = Some(pixels);
            }
        }
    }
}

#[tokio::test]
async fn windows_graphics_plain_coverage_without_eligibility_preserves_unannotated_scene() {
    let renderer = CaptionRenderer::new().unwrap();
    let mut runtime = OverlayRuntime::new(snapshot(1, false, false));
    let (plain, _) = observe(&renderer, &runtime).await;
    let expected_pixels = read_pixels(&plain);
    for eligible in [false, true] {
        let mut scene =
            serde_json::to_value(snapshot(if eligible { 3 } else { 2 }, eligible, false)).unwrap();
        for (i, role) in [(0, "secondary"), (1, "primary")] {
            let block = &mut scene["blocks"][i];
            block[format!("{role}_readings")] =
                spans(&[(block[format!("{role}_text")].as_str().unwrap(), "", "", "")]);
        }
        runtime.apply_snapshot(serde_json::from_value(scene).unwrap());
        let (frame, _) = observe(&renderer, &runtime).await;
        assert!(frame
            .layout()
            .visible_blocks
            .iter()
            .all(|b| b.reading_lines.is_empty()));
        if eligible {
            assert_eq!(frame.height(), plain.height());
            assert!(
                frame.layout().visible_blocks[0].primary_lines[0].font_size_px
                    < plain.layout().visible_blocks[0].primary_lines[0].font_size_px
            );
        } else {
            assert_eq!(frame.height(), plain.height());
            assert_eq!(frame.layout().visible_blocks, plain.layout().visible_blocks);
            assert!(read_pixels(&frame) == expected_pixels);
        }
    }
}

#[tokio::test]
async fn windows_graphics_peer_reflows_soft_split_without_refitting_or_readmitting_caption() {
    let renderer = CaptionRenderer::new().unwrap();
    let logger = test_logger("reading-peer-soft-break").await;
    let (mut bridge, server) = connect_test_bridge().await;
    let mut submitter = RecordingSubmitter::default();
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
    let prefix = "あ".repeat(40);
    let ordinary = format!("{prefix}東\n京駅で会う。");
    let source = format!("{prefix}東京駅で会う。");
    let mut off_pixels = Vec::new();
    for revision in 1..=5 {
        let mut payload = json!({"revision":revision,"blocks":[{
            "id":"wrap","occupant_key":"wrap","appearance_seq":1,"channel":"peer","block_variant":"finalized",
            "primary_text":ordinary,"primary_language":"ja"
        }]});
        let block = &mut payload["blocks"][0];
        match revision {
            2 | 3 => {
                block["primary_reading_eligible"] = true.into();
                block["primary_reading_text"] = source.as_str().into();
                if revision == 3 {
                    block["primary_readings"] = spans(&[
                        (&prefix, "", "", ""),
                        ("東京", "とうきょう", "ja", "furigana"),
                        ("駅", "えき", "ja", "furigana"),
                        ("で会う。", "", "", ""),
                    ]);
                }
            }
            5 => block["primary_text"] = "新しい翻訳".into(),
            _ => {}
        }
        runtime.apply_snapshot(serde_json::from_value(payload).unwrap());
        let (frame, _) = observe(&renderer, &runtime).await;
        let block = &frame.layout().visible_blocks[0];
        let pixels = read_pixels(&frame);
        if revision < 5 {
            assert!((block.primary_lines[0].font_size_px - 105.6).abs() < 0.01);
        }
        match revision {
            1 => off_pixels = pixels,
            2 => assert!(block.reading_lines.is_empty()),
            3 => {
                assert!(block.primary_lines.iter().any(|l| l.text.contains("東京")));
                let guide = block
                    .reading_lines
                    .iter()
                    .find(|l| l.text.contains("とうきょう"))
                    .unwrap();
                assert!(color_extent(
                    &pixels,
                    frame.width() as usize,
                    guide,
                    0..frame.width() as usize,
                    (guide.origin_y + guide.font_size_px * 1.5).ceil() as usize
                )
                .is_some());
                assert!(pixels != off_pixels);
            }
            4 => assert!(pixels == off_pixels),
            _ => {}
        }
        runtime
            .submit_frame_if_needed(&renderer, &mut submitter, &mut bridge, &logger)
            .await
            .unwrap();
    }
    let revisions: Vec<_> = runtime
        .presentation_diagnostics()
        .records()
        .iter()
        .filter(|r| r.stage == PresentationStage::SubmissionReturned)
        .map(|r| r.logical_revision)
        .collect();
    assert_eq!(revisions, [1, 1, 1, 1, 2]);
    drop(bridge);
    server.await.unwrap();
}

#[tokio::test]
async fn windows_graphics_peer_secondary_source_keeps_guide_fit_and_logical_admission() {
    let renderer = CaptionRenderer::new().unwrap();
    let logger = test_logger("reading-secondary-projection").await;
    let (mut bridge, server) = connect_test_bridge().await;
    let mut submitter = RecordingSubmitter::default();
    let mut runtime = OverlayRuntime::new(OverlayPresentationSnapshot::default());
    let tokyo = spans(&[("東京", "とうきょう", "ja", "furigana"), ("へ", "", "", "")]);
    let mut off_pixels = Vec::new();
    let mut pending_height = None;
    for revision in 1..=7 {
        let mut block = json!({"id":"peer","occupant_key":"peer","appearance_seq":1,"channel":"peer",
            "block_variant":"finalized","primary_text":"駅","primary_language":"ja",
            "primary_readings":spans(&[("駅","えき","ja","furigana")]),
            "secondary_enabled":true,"secondary_text":"東\n京へ","secondary_language":"ja"});
        match revision {
            1 => {
                block["primary_text"] = "東\n京へ".into();
                block["primary_reading_text"] = "東京へ".into();
                block["primary_readings"] = tokyo.clone();
                block["secondary_enabled"] = false.into();
                block["secondary_text"] = "".into();
            }
            3..=6 => {
                block["secondary_reading_eligible"] = true.into();
                if revision >= 4 {
                    block["secondary_reading_text"] = "東京へ".into();
                }
                if revision == 5 {
                    block["secondary_readings"] = tokyo.clone();
                }
                if revision == 6 {
                    block["secondary_reading_text"] = "東\r\r\n京へ".into();
                    block["secondary_readings"] =
                        spans(&[("東", "とう", "ja", "furigana"), ("\r\r\n京へ", "", "", "")]);
                }
            }
            7 => {
                block["secondary_language"] = "ko".into();
                block["secondary_text"] = "같이\n학교".into();
                block["secondary_reading_text"] = "같이\r\n학교".into();
                block["secondary_readings"] = spans(&[
                    ("같이", "gachi", "ko", "rr"),
                    ("\r\n", "", "", ""),
                    ("학교", "hakgyo", "ko", "rr"),
                ]);
            }
            _ => {}
        }
        let scene = serde_json::from_value(json!({"revision":revision,"blocks":[block]})).unwrap();
        runtime.apply_snapshot(scene);
        let (frame, _) = observe(&renderer, &runtime).await;
        let block = &frame.layout().visible_blocks[0];
        let guides: Vec<_> = block
            .reading_lines
            .iter()
            .map(|l| l.text.as_str())
            .collect();
        let pixels = read_pixels(&frame);
        if revision == 1 {
            assert_eq!(guides, ["とうきょう"]);
            assert!(block.primary_lines.iter().any(|l| l.text.contains("東京")));
        } else {
            let secondary = block.secondary_line.as_ref().unwrap();
            assert!((secondary.font_size_px - 65.472).abs() < 0.01);
            match revision {
                2 => {
                    assert_eq!(guides, ["えき"]);
                    off_pixels = pixels;
                }
                3 => {
                    assert_eq!(secondary.text, "東…");
                    assert_eq!(guides, ["えき"]);
                    pending_height = Some(frame.height());
                }
                4 | 5 => {
                    assert_eq!(Some(frame.height()), pending_height);
                    assert_eq!(secondary.text, "東京へ");
                    if revision == 4 {
                        assert_eq!(guides, ["えき"]);
                    } else {
                        assert_eq!(guides, ["えき", "とうきょう"]);
                        let guide = &block.reading_lines[1];
                        assert_fitted_guide(secondary, guide, 65.472, 65.472 * 18.0 / 25.0);
                        assert!(color_extent(
                            &pixels,
                            frame.width() as usize,
                            guide,
                            0..frame.width() as usize,
                            block.bounds.bottom_px as usize
                        )
                        .is_some());
                    }
                }
                6 => {
                    assert_eq!(guides, ["えき"]);
                    assert!(pixels == off_pixels);
                }
                7 => {
                    assert_eq!(secondary.text, "같이…");
                    assert_eq!(guides, ["えき", "gachi"]);
                    assert!(block.truncated_secondary);
                }
                _ => unreachable!(),
            }
        }
        runtime
            .submit_frame_if_needed(&renderer, &mut submitter, &mut bridge, &logger)
            .await
            .unwrap();
    }
    let logical: Vec<_> = runtime
        .presentation_diagnostics()
        .records()
        .iter()
        .filter(|r| r.stage == PresentationStage::SubmissionReturned)
        .map(|r| r.logical_revision)
        .collect();
    assert_eq!(logical, [1, 2, 2, 2, 2, 2, 3]);
    drop(bridge);
    server.await.unwrap();
}

async fn fixed_frame(
    renderer: &CaptionRenderer,
    runtime: &OverlayRuntime,
    scale: f32,
) -> RenderedFrame {
    let geometry = puripuly_heart_overlay::basic_scroll::Geometry::new(scale);
    let mut blocks = runtime.caption_blocks();
    geometry.place(&mut blocks);
    let frame = renderer.render_blocks(blocks).unwrap();
    assert_eq!(
        renderer
            .prepare_frame_for_submission(&Default::default())
            .await,
        ReadinessOutcome::Ready
    );
    assert_eq!((frame.width(), frame.height()), (3072, geometry.height));
    assert_eq!(frame.diagnostics().directwrite_layout_success_count, 1);
    frame
}

#[tokio::test]
async fn windows_graphics_fixed_readings_keep_both_one_sided_arrangements() {
    use puripuly_heart_overlay::basic_scroll::{Geometry, SCALE};
    for scale in [1., 0.8] {
        let renderer = CaptionRenderer::new_for_scroll_view(None, Geometry::new(scale)).unwrap();
        renderer.set_presentation(CaptionPresentation {
            text_scale: scale,
            speaker_divider: true,
            ..Default::default()
        });
        let mut scene = json!({"revision":1,"blocks":[
            {"id":"one","occupant_key":"one","appearance_seq":1,"channel":"self","block_variant":"finalized","primary_language":"ko","primary_text":"다음 역에서\n다시 만나요.","secondary_enabled":true,"secondary_language":"zh","secondary_text":"北京","secondary_reading_eligible":true},
            {"id":"two","occupant_key":"two","appearance_seq":2,"channel":"peer","block_variant":"active_peer","primary_language":"ja","primary_text":"東京\n学校","primary_reading_eligible":true,"secondary_enabled":true,"secondary_language":"en","secondary_text":"Meet me here."}
        ]});
        let mut runtime = OverlayRuntime::new(serde_json::from_value(scene.clone()).unwrap());
        let pending = fixed_frame(&renderer, &runtime, scale).await;
        let blank = read_pixels(&pending);
        scene["revision"] = 2.into();
        scene["blocks"][0]["secondary_readings"] = spans(&[("北京", "běi jīng", "zh", "pinyin")]);
        scene["blocks"][1]["primary_readings"] = spans(&[
            ("東京", "とうきょう", "ja", "furigana"),
            ("\n", "", "", ""),
            ("学校", "がっこう", "ja", "furigana"),
        ]);
        runtime.apply_snapshot(serde_json::from_value(scene).unwrap());
        let ready = fixed_frame(&renderer, &runtime, scale).await;
        let ink = read_pixels(&ready);
        assert_eq!(
            ready.layout().speaker_divider,
            pending.layout().speaker_divider
        );
        for (i, (shown, waiting)) in ready
            .layout()
            .visible_blocks
            .iter()
            .zip(&pending.layout().visible_blocks)
            .enumerate()
        {
            assert_eq!(shown.bounds, waiting.bounds);
            let bases = |b: &VisibleCaptionBlock| {
                b.primary_lines
                    .iter()
                    .chain(b.secondary_line.iter())
                    .map(|l| (l.text.clone(), l.origin_y, l.font_size_px))
                    .collect::<Vec<_>>()
            };
            assert_eq!(bases(shown), bases(waiting));
            assert_eq!(shown.primary_lines.len(), 2);
            assert!(shown.secondary_line.is_some());
            assert_eq!(shown.primary_lines[0].font_size_px, 132. * scale * 0.9);
            assert_eq!(
                shown
                    .reading_lines
                    .iter()
                    .map(|l| l.text.as_str())
                    .collect::<Vec<_>>(),
                if i == 0 {
                    vec!["běi jīng"]
                } else {
                    vec!["とうきょう", "がっこう"]
                }
            );
            for l in &shown.reading_lines {
                let first = (l.visual_bounds.top_px * SCALE).floor() as usize;
                let end = (l.visual_bounds.bottom_px * SCALE).ceil() as usize;
                assert!(
                    first as f32 >= shown.bounds.top_px * SCALE - 1.
                        && end as f32 <= shown.bounds.bottom_px * SCALE + 1.
                );
                let bytes = first * 3072 * 4..end * 3072 * 4;
                assert!(ink[bytes.clone()].chunks_exact(4).any(|p| p[3] > 127));
                assert!(blank[bytes].chunks_exact(4).all(|p| p[3] <= 1));
            }
        }
    }
}

#[tokio::test]
async fn windows_graphics_overflow_omits_whole_roles_without_moving_bases() {
    let renderer = CaptionRenderer::new().unwrap();
    let mut scene = json!({"revision":1,"blocks":[{
        "id":"reading","occupant_key":"reading","appearance_seq":1,"channel":"peer","block_variant":"finalized",
        "primary_language":"zh","primary_text":"北京","primary_reading_eligible":true,
        "secondary_language":"zh","secondary_text":"女儿","secondary_enabled":true,"secondary_reading_eligible":true
    }]});
    let mut runtime = OverlayRuntime::new(serde_json::from_value(scene.clone()).unwrap());
    let (pending, _) = observe(&renderer, &runtime).await;
    let baseline = &pending.layout().visible_blocks[0];
    let excess = format!("a{}", "\u{0301}".repeat(48));
    for (index, (p, s, expected)) in [
        ("běi jīng", "nǚ ér", vec!["běi jīng", "nǚ ér"]),
        (excess.as_str(), "nǚ ér", vec!["nǚ ér"]),
        ("běi jīng", excess.as_str(), vec!["běi jīng"]),
        (excess.as_str(), excess.as_str(), vec![]),
    ]
    .into_iter()
    .enumerate()
    {
        scene["revision"] = (index + 2).into();
        scene["blocks"][0]["primary_readings"] = spans(&[("北京", p, "zh", "pinyin")]);
        scene["blocks"][0]["secondary_readings"] = spans(&[("女儿", s, "zh", "pinyin")]);
        runtime.apply_snapshot(serde_json::from_value(scene.clone()).unwrap());
        let (frame, _) = observe(&renderer, &runtime).await;
        let block = &frame.layout().visible_blocks[0];
        assert_eq!(frame.height(), pending.height());
        assert_eq!(block.bounds, baseline.bounds);
        assert_eq!(
            block
                .reading_lines
                .iter()
                .map(|l| l.text.as_str())
                .collect::<Vec<_>>(),
            expected
        );
        for (base, waiting) in block.primary_lines.iter().chain(&block.secondary_line).zip(
            baseline
                .primary_lines
                .iter()
                .chain(&baseline.secondary_line),
        ) {
            assert_eq!(
                (&base.text, base.font_size_px, base.origin_y),
                (&waiting.text, waiting.font_size_px, waiting.origin_y)
            );
        }
        assert_eq!(block.primary_lines[0].text, "北京");
        assert_eq!(block.secondary_line.as_ref().unwrap().text, "女儿");
        assert!(!block.truncated_primary && !block.truncated_secondary);
    }
}
