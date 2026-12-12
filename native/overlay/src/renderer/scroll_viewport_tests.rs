use super::*;
use crate::{CaptionBlock, CaptionChannel, SpeakerStyle};
use std::collections::BTreeMap;

#[path = "../../examples/caption_motion_trial/compact_oracle.rs"]
mod compact_oracle;

type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

fn text(id: &str, value: &str) -> CaptionBlock {
    CaptionBlock::new(id, value)
        .with_channel(CaptionChannel::SelfChannel)
        .with_primary_language("en")
}
fn scene(g: Geometry, turns: Vec<CaptionBlock>) -> Vec<CaptionBlock> {
    let mut turns = turns;
    g.place(&mut turns);
    turns
}
async fn ready(renderer: &CaptionRenderer) {
    assert_eq!(
        renderer
            .prepare_frame_for_submission(&ReadinessCancellation::default())
            .await,
        ReadinessOutcome::Ready
    );
}
fn pixels(r: &CaptionRenderer, f: &RenderedFrame) -> Vec<u8> {
    r.viewport_pixels_for_test(f)
}
fn submitted_pixels(r: &CaptionRenderer, frame: &RenderedFrame) -> Vec<u8> {
    let backend = r.backend.borrow();
    let RenderBackend::Windows(w) = &*backend else {
        unreachable!()
    };
    tests::read_texture(w, frame.d3d11_texture().unwrap())
}

fn texture_size(texture: &ID3D11Texture2D) -> [u32; 2] {
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    unsafe { texture.GetDesc(&mut desc) };
    [desc.Width, desc.Height]
}

fn record(r: &CaptionRenderer, extra: &[(&str, &RenderedFrame)], stage: &str, scale: f32) -> u64 {
    let mut textures = BTreeMap::new();
    let mut aliases = Vec::new();
    let mut add = |name: &str, t: &ID3D11Texture2D| {
        let id = t.cast::<windows::core::IUnknown>().unwrap().as_raw() as usize;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { t.GetDesc(&mut desc) };
        let compact = name.starts_with("compact_") || extra.iter().any(|(n, _)| *n == name);
        assert_eq!(desc.Width, if compact { WIDTH / 2 } else { WIDTH });
        textures.insert(id, u64::from(desc.Width) * u64::from(desc.Height) * 4);
        aliases.push((name.to_owned(), id, desc.Width, desc.Height));
    };
    for (name, t) in r.viewport_images() {
        add(name, &t);
    }
    for (name, f) in extra {
        add(name, f.d3d11_texture().unwrap());
    }
    let backend = r.backend.borrow();
    let RenderBackend::Windows(w) = &*backend else {
        unreachable!()
    };
    for (name, t) in w.bound_images().unwrap() {
        add(name, &t);
    }
    let total = textures.values().sum();
    let usage = unsafe {
        use windows::Win32::Graphics::Dxgi::{
            IDXGIAdapter3, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
            DXGI_QUERY_VIDEO_MEMORY_INFO,
        };
        let adapter: IDXGIAdapter3 = w
            ._d3d_device
            .cast::<IDXGIDevice>()
            .unwrap()
            .GetAdapter()
            .unwrap()
            .cast()
            .unwrap();
        [
            DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
            DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
        ]
        .map(|segment| {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            adapter.QueryVideoMemoryInfo(0, segment, &mut info).unwrap();
            info.CurrentUsage
        })
    };
    println!(
        "{}",
        serde_json::json!({"stage":stage,"scale":scale,"image_bytes":total,"aliases":aliases,"process_dxgi_local_nonlocal":usage})
    );
    total
}

#[tokio::test]
async fn windows_graphics_caption_outputs_preserve_front_and_filter_through_resize_clear_and_fallback() {
    let stride = WIDTH as usize * 4;
    for (output, width) in [
        (CaptionOutput::WideMax, WIDTH),
        (CaptionOutput::Half, WIDTH / 2),
    ] {
        let initial = Geometry::new(1.2);
        let r = CaptionRenderer::new_for_caption_output(None, Geometry::new(1.), output).unwrap();
        r.set_presentation(CaptionPresentation { text_scale: 1.2, ..Default::default() });
        r.warm_up_caption_motion(initial).unwrap();
        let empty = r.prepare_scroll_source(Vec::new(), initial).unwrap();
        let first = r.compose_scroll_pose(&empty, 0.).unwrap();
        ready(&r).await;
        assert_eq!(texture_size(first.d3d11_texture().unwrap()), [width, 465]);
        assert!(submitted_pixels(&r, &first).iter().all(|&v| v == 0));
        assert!(r.scroll_frame_is_pending(&first));
        let mut front: Option<(RenderedFrame, Vec<u8>)> = None;
        for (scale, rows, compact_rows) in [
            (1., 792, 396),
            (1.2, 930, 465),
            (1.199, 929, 465),
            (1., 792, 396),
        ] {
            let g = Geometry::new(scale);
            r.set_presentation(CaptionPresentation {
                text_scale: scale,
                ..Default::default()
            });
            let size = [width, compact_rows];
            if let Some((old, held)) = &front {
                let empty = r.prepare_scroll_source(vec![], g).unwrap();
                let abandoned = r.compose_scroll_pose(&empty, 0.).unwrap();
                let stop = ReadinessCancellation::default();
                stop.cancel();
                assert_eq!(
                    r.prepare_frame_for_submission(&stop).await,
                    ReadinessOutcome::Cancelled
                );
                assert_eq!(texture_size(abandoned.d3d11_texture().unwrap()), size);
                assert!(submitted_pixels(&r, &abandoned).iter().all(|&v| v == 0));
                assert!(*held == submitted_pixels(&r, old));
            }
            let source = r
                .prepare_scroll_source(scene(g, vec![text("edge", "Bottom edge")]), g)
                .unwrap();
            let rest = r.compose_scroll_pose(&source, 0.).unwrap();
            ready(&r).await;
            assert_eq!(texture_size(rest.composed_texture().unwrap()), [WIDTH, rows]);
            let last = pixels(&r, &rest)
                .chunks_exact(stride)
                .rposition(|row| row.chunks_exact(4).any(|p| p[3] == 255))
                .unwrap();
            let edge = r
                .compose_scroll_pose(&source, f64::from(rows - 1 - last as u32))
                .unwrap();
            ready(&r).await;
            assert_eq!(rest.texture_ptr(), edge.texture_ptr());
            assert_eq!(texture_size(edge.d3d11_texture().unwrap()), size);
            let full = pixels(&r, &edge);
            assert!(full[full.len() - stride..]
                .chunks_exact(4)
                .any(|p| p[3] == 255));
            let ink = submitted_pixels(&r, &edge);
            compact_oracle::compare(output, &full, rows, &ink, width as usize * 4)
                .unwrap()
                .exact()
                .unwrap();
            if let Some((old, held)) = front.take() {
                assert!(held == submitted_pixels(&r, &old));
                assert_ne!(old.texture_ptr(), edge.texture_ptr());
            }
            r.commit_scroll_frame(&edge);

            let empty = r.prepare_scroll_source(vec![], g).unwrap();
            let clear = r.compose_scroll_pose(&empty, 0.).unwrap();
            ready(&r).await;
            assert_eq!(edge.composed_texture(), clear.composed_texture());
            assert_ne!(edge.texture_ptr(), clear.texture_ptr());
            assert_eq!(texture_size(clear.d3d11_texture().unwrap()), size);
            assert!(submitted_pixels(&r, &clear).iter().all(|&v| v == 0));
            assert!(ink == submitted_pixels(&r, &edge));
            r.commit_scroll_frame(&clear);

            let far = text("far", "Outside").with_slot(0, -(g.ink_rows() as f32) / SCALE);
            let near = text("near", "Visible fallback").with_slot(1, 128. / SCALE);
            let direct = r.prepare_scroll_source(vec![far, near], g).unwrap();
            assert!(direct.canonical_exception());
            assert!(r.compose_scroll_pose(&direct, 1.).is_err());
            let fallback = r.compose_scroll_pose(&direct, 0.).unwrap();
            ready(&r).await;
            assert_eq!(fallback.composed_texture(), edge.composed_texture());
            assert_eq!(fallback.texture_ptr(), edge.texture_ptr());
            assert!(submitted_pixels(&r, &clear).iter().all(|&v| v == 0));
            let held = submitted_pixels(&r, &fallback);
            assert!(held.chunks_exact(4).any(|p| p[3] == 255));
            assert!(held != ink);
            r.commit_scroll_frame(&fallback);
            front = Some((fallback, held));
        }
    }
}

#[tokio::test]
async fn windows_graphics_viewport_resize_and_abandoned_candidate_keep_only_the_actual_front() {
    let mut front = None;
    let r = CaptionRenderer::new_for_scroll_view(None, Geometry::new(1.)).unwrap();
    for scale in [1., 1.2, 1., 1.25, 1.2] {
        let g = Geometry::new(scale);
        r.set_presentation(CaptionPresentation {
            text_scale: scale,
            speaker_divider: true,
            ..Default::default()
        });
        let output_bytes = |h: u32| 12_288 * u64::from(h) + 6144 * u64::from(h.div_ceil(2));
        let old = front.as_ref().map(|f| pixels(&r, f));
        let b = scene(
            g,
            vec![
                text("one", "Read the next two lines"),
                text("two", "日本語 한국어").with_secondary_text("请在下一站下车。", true),
            ],
        );
        let cold = Instant::now();
        let source = r.prepare_scroll_source(b.clone(), g).unwrap();
        let cold_source = cold.elapsed();
        let stale = r.compose_scroll_pose(&source, 19.375).unwrap();
        ready(&r).await;
        println!(
            "{}",
            serde_json::json!({"stage":"semantic_prepare","kind":"first_after_geometry","scale":scale,"cpu_us":cold_source.as_micros(),"through_ready_us":cold.elapsed().as_micros()})
        );
        if let Some(f) = &front {
            assert_eq!(pixels(&r, f), *old.as_ref().unwrap());
            let total = record(
                &r,
                &[("old_front", f), ("abandoned", &stale)],
                "prepared_with_old_front",
                scale,
            );
            assert_eq!(
                total,
                output_bytes(f.height()) + output_bytes(g.height) + 12_288 * u64::from(g.ink_rows())
            );
        }
        let warm = Instant::now();
        let latest = r.prepare_scroll_source(b, g).unwrap();
        println!(
            "{}",
            serde_json::json!({"stage":"semantic_prepare","kind":"warm","scale":scale,"cpu_us":warm.elapsed().as_micros()})
        );
        assert!(r.compose_scroll_pose(&source, 0.).is_err());
        let superseded_pose = r.compose_scroll_pose(&latest, 0.375).unwrap();
        let published = r.compose_scroll_pose(&latest, 0.).unwrap();
        assert_eq!(superseded_pose.texture_ptr(), published.texture_ptr());
        assert_ne!(superseded_pose.pose_serial(), published.pose_serial());
        assert!(!r.scroll_frame_is_pending(&superseded_pose));
        drop(superseded_pose);
        assert!(!r.scroll_frame_is_pending(&stale));
        assert!(r.scroll_frame_is_pending(&published));
        assert_eq!(stale.texture_ptr(), published.texture_ptr());
        ready(&r).await;
        r.commit_scroll_frame(&published);
        drop(stale);
        front.replace(published);
        let mut samples = Vec::new();
        for i in 1..=20 {
            let pose = f64::from(g.pitch) * (1. - crate::basic_scroll::progress(f64::from(i * 11)));
            let start = Instant::now();
            let frame = r.compose_scroll_pose(&latest, pose).unwrap();
            let draw = start.elapsed();
            ready(&r).await;
            samples.push((i * 11, draw.as_micros(), start.elapsed().as_micros()));
            assert_ne!(front.as_ref().unwrap().texture_ptr(), frame.texture_ptr());
            r.commit_scroll_frame(&frame);
            front.replace(frame);
        }
        assert_eq!(
            record(
                &r,
                &[("submitted", front.as_ref().unwrap())],
                "steady",
                scale
            ),
            2 * output_bytes(g.height) + 12_288 * u64::from(g.ink_rows())
        );
        println!(
            "{}",
            serde_json::json!({"stage":"pose_draw_ready","scale":scale,"microseconds":samples,"source_generation":latest.generation()})
        );
    }
}

#[tokio::test]
async fn windows_graphics_viewport_half_sample_composites_overlapping_stock_ink_as_one_column() {
    let g = Geometry::new(1.);
    let r = CaptionRenderer::new_for_scroll_view(None, g).unwrap();
    let ja = "日本語の長い字幕が二行に折り返されても、次の駅に着く前に一緒に地図を確認しましょう。";
    let marks = format!(
        "A{} B{} C{}",
        "\u{301}".repeat(30),
        "\u{301}".repeat(30),
        "\u{301}".repeat(30)
    );
    let a = CaptionBlock::new("upper", ja)
        .with_primary_language("ja")
        .with_secondary_text("请在下一站下车。", true)
        .with_secondary_language("zh-CN")
        .with_channel(CaptionChannel::PeerChannel)
        .with_speaker_style(SpeakerStyle::Cyan);
    let b = CaptionBlock::new("lower", &marks)
        .with_primary_language("en")
        .with_secondary_text("다음 역에서 만나요.", true)
        .with_secondary_language("ko")
        .with_channel(CaptionChannel::PeerChannel)
        .with_speaker_style(SpeakerStyle::Gold);
    let forward = scene(g, vec![a, b]);
    let reverse = forward.iter().cloned().rev().collect();
    let mut first: Option<Vec<u8>> = None;
    for (order, turns) in [("forward", forward), ("reverse", reverse)] {
        let src = r.prepare_scroll_source(turns, g).unwrap();
        assert!(!src.canonical_exception());
        let rest = r.compose_scroll_pose(&src, 0.).unwrap();
        ready(&r).await;
        r.commit_scroll_frame(&rest);
        let before = pixels(&r, &rest);
        let half = r.compose_scroll_pose(&src, 0.5).unwrap();
        ready(&r).await;
        r.commit_scroll_frame(&half);
        let actual = pixels(&r, &half);
        let stride = WIDTH as usize * 4;
        let mut nontrivial = 0;
        for ((a, b), v) in before[..before.len() - stride]
            .iter()
            .zip(&before[stride..])
            .zip(&actual[stride..])
        {
            let sum = *a as u16 + *b as u16;
            let low = (sum / 2) as u8;
            let high = sum.div_ceil(2) as u8;
            assert!(
                (low..=high).contains(v),
                "{order}: filtered output is not a single sample of its own column: {a} {b} {v}"
            );
            nontrivial += usize::from(a.abs_diff(*b) > 40);
        }
        assert!(nontrivial > 1000);
        if let Some(previous) = first.take() {
            let reordered = previous
                .chunks_exact(4)
                .zip(before.chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count();
            assert!(
                reordered > 0,
                "overlapping caption content did not respect presenter order"
            );
            println!(
                "{}",
                serde_json::json!({"reordered_overlap_pixels":reordered})
            );
        } else {
            first = Some(before);
        }
        println!(
            "{}",
            serde_json::json!({"order":order,"nontrivial":nontrivial,"overlap_witness_alpha":actual[(101*WIDTH as usize+1617)*4+3]})
        );
    }
}

#[tokio::test]
async fn windows_graphics_same_source_signed_poses_and_fixed_divider_match_across_real_outputs() {
    let g = Geometry::new(1.);
    let r = CaptionRenderer::new_for_scroll_view(None, g).unwrap();
    r.set_presentation(CaptionPresentation {
        speaker_divider: true,
        ..Default::default()
    });
    let source = r
        .prepare_scroll_source(
            scene(
                g,
                vec![text("upper", "Same source"), text("lower", "일본어 日本語")],
            ),
            g,
        )
        .unwrap();
    let band = source.layout().speaker_divider.unwrap();
    let x = ((band.left_px + band.right_px) * SCALE * 0.5) as usize;
    let y = ((band.top_px + band.bottom_px) * SCALE * 0.5) as usize;
    let center = 4 * (y * WIDTH as usize + x);
    let mut stable_outputs = None;
    let mut previous_pixels = None;
    for requested in [31., -47.625, 18.25] {
        let a = r.compose_scroll_pose(&source, requested).unwrap();
        ready(&r).await;
        r.commit_scroll_frame(&a);
        let before = pixels(&r, &a);
        let b = r.compose_scroll_pose(&source, requested).unwrap();
        ready(&r).await;
        assert!(!r.scroll_frame_is_pending(&a) && r.scroll_frame_is_pending(&b));
        r.commit_scroll_frame(&b);
        let id = |f: &RenderedFrame| {
            f.d3d11_texture()
                .unwrap()
                .cast::<windows::core::IUnknown>()
                .unwrap()
                .as_raw() as usize
        };
        let ids = [id(&a), id(&b)];
        assert_ne!(ids[0], ids[1]);
        assert_eq!(ids, *stable_outputs.get_or_insert(ids));
        assert!(
            before == pixels(&r, &b),
            "different outputs for unchanged source and pose {requested}"
        );
        assert_eq!(&before[center..center + 4], &[230, 230, 230, 255]);
        assert!(before[..(y - 12) * WIDTH as usize * 4]
            .chunks_exact(4)
            .any(|v| v[3] != 0));
        assert!(
            previous_pixels.as_ref() != Some(&before),
            "different poses must move visible ink"
        );
        previous_pixels = Some(before);
    }
}

#[tokio::test]
async fn windows_graphics_unpublished_and_superseded_sources_preserve_actual_front_pixels() {
    let g = Geometry::new(1.);
    let r = CaptionRenderer::new_for_scroll_view(None, g).unwrap();
    let prepare = |id, value| {
        r.prepare_scroll_source(scene(g, vec![text(id, value)]), g)
            .unwrap()
    };
    let first = prepare("front", "Keep these actual pixels");
    let front = r.compose_scroll_pose(&first, 0.).unwrap();
    ready(&r).await;
    r.commit_scroll_frame(&front);
    let before = pixels(&r, &front);
    assert!(before.chunks_exact(4).any(|v| v[3] != 0));
    let submitted = |f: &RenderedFrame| submitted_pixels(&r, f);
    let held = submitted(&front);
    assert_eq!(held.len(), before.len() / 4);
    assert!(held.chunks_exact(4).any(|p| p[3] != 0));
    let cancelled = prepare("abandoned", "This must never replace the front");
    let abandoned = r.compose_scroll_pose(&cancelled, -29.5).unwrap();
    let stop = ReadinessCancellation::default();
    stop.cancel();
    assert_eq!(
        r.prepare_frame_for_submission(&stop).await,
        ReadinessOutcome::Cancelled
    );
    let unpublished = pixels(&r, &front);
    assert!(before == unpublished);
    assert!(held == submitted(&front));
    let latest = prepare("latest", "New admissible image");
    let old_pose = r.compose_scroll_pose(&latest, 37.25).unwrap();
    let frame = r.compose_scroll_pose(&latest, 0.).unwrap();
    ready(&r).await;
    let rejected_source_pending = r.scroll_frame_is_pending(&abandoned);
    let rejected_pose_pending = r.scroll_frame_is_pending(&old_pose);
    let latest_pending = r.scroll_frame_is_pending(&frame);
    assert!(!rejected_source_pending && !rejected_pose_pending && latest_pending);
    assert!(r.compose_scroll_pose(&cancelled, 0.).is_err());
    assert_ne!(front.texture_ptr(), frame.texture_ptr());
    assert_eq!(abandoned.texture_ptr(), frame.texture_ptr());
    assert_ne!(old_pose.pose_serial(), frame.pose_serial());
    let superseded = pixels(&r, &front);
    assert!(before == superseded);
    assert!(held == submitted(&front));
    assert!(held != submitted(&frame));
    assert!(
        before != pixels(&r, &frame),
        "rejected comparisons need a genuinely different pending image"
    );
    r.commit_scroll_frame(&frame);
    assert!(!r.scroll_frame_is_pending(&frame));
    if let Some(root) = std::env::var_os("PURIPULY_TRIAL_QUALITY_EVIDENCE") {
        let dir = std::path::PathBuf::from(root).join("stale_front");
        std::fs::create_dir_all(&dir).unwrap();
        for (name, bytes) in [
            ("front_before.bgra", &before),
            ("front_unpublished.bgra", &unpublished),
            ("front_superseded.bgra", &superseded),
        ] {
            std::fs::write(dir.join(name), bytes).unwrap();
        }
        let observed = serde_json::json!({
            "kind":"stale_front", "case":"renderer::backend::viewport_tests::windows_graphics_unpublished_and_superseded_sources_preserve_actual_front_pixels",
            "fixture":"same-geometry-cancel-and-replace","scale":1.0,"width":WIDTH,"height":g.height,
            "source_before":first.generation(),"source_rejected":cancelled.generation(),"source_after":latest.generation(),
            "front_index":front.output_index(),"pending_index":frame.output_index(),"front_bytes":before.len(),
            "cancelled":stop.is_cancelled(),"rejected_source_pending":rejected_source_pending,"rejected_pose_pending":rejected_pose_pending,"latest_pending":latest_pending,
            "raw":{"front_before":"front_before.bgra","front_unpublished":"front_unpublished.bgra","front_superseded":"front_superseded.bgra"}
        });
        std::fs::write(
            dir.join("stale_front.json"),
            serde_json::to_vec_pretty(&observed).unwrap(),
        )
        .unwrap();
    }
}

#[test]
fn viewport_extent_admits_previous_full_column_and_limits_only_device_axis() {
    for limit in [8192, 16384] {
        let g = Geometry {
            height: limit,
            capacity: limit,
            pitch: 0,
            top: 0,
            ..Geometry::new(1.)
        };
        assert!(g.check_viewport_extent(limit).is_ok());
        assert_eq!(
            Geometry {
                height: limit + 1,
                capacity: limit + 1,
                ..g
            }
            .check_viewport_extent(limit)
            .unwrap_err()
            .native_failure()
            .native_stage,
            "scroll_viewport_extent"
        );
    }
}

#[tokio::test]
async fn windows_graphics_viewport_semantic_preparation_short_and_wrapped_observations() {
    for scale in [1., 1.2] {
        let g = Geometry::new(scale);
        for (name, turns) in [
            ("short", vec![text("a","Hi")]),
            ("wrapped", vec![
                text("a","日本語の長い字幕が二行に折り返されても、次の駅に着く前に一緒に地図を確認しましょう。").with_primary_language("ja").with_secondary_text("请在下一站下车。",true),
                text("b","这段较长的字幕应当换行，我们会在下一站下车，然后一起看一下附近的路线图。").with_primary_language("zh-CN").with_secondary_text("다음 역에서 만나요.",true),
            ]),
        ] {
            let r=CaptionRenderer::new_for_scroll_view(None,g).unwrap();
            r.set_presentation(CaptionPresentation{text_scale:scale,..Default::default()});
            let blocks=scene(g,turns);
            for warm in [false,true] {
                let input=blocks.clone();
                let start=Instant::now();
                let source=r.prepare_scroll_source(input,g).unwrap();
                let prepare=start.elapsed();
                let frame=r.compose_scroll_pose(&source,0.).unwrap();
                ready(&r).await;
                let elapsed=start.elapsed();
                assert!(!source.canonical_exception());
                let lines=source.layout().visible_blocks.iter().map(|b|b.primary_lines.len()).collect::<Vec<_>>();
                if name=="wrapped" { assert!(lines.iter().any(|n|*n>1)); }
                println!("{}",serde_json::json!({"stage":"semantic_sample","input":name,"warm":warm,"scale":scale,"source_cpu_us":prepare.as_micros(),"through_ready_us":elapsed.as_micros(),"primary_lines":lines,"line_cache_misses":source.diagnostics().line_cache_misses}));
                r.commit_scroll_frame(&frame);
                if warm && name == "wrapped" { record(&r, &[("submitted", &frame)], "steady_wrapped_warm", scale); }
            }
        }
    }
}

#[tokio::test]
async fn windows_graphics_viewport_column_registers_canonical_and_required_rebased_ink_rows() {
    let g = Geometry::new(1.);
    let r = CaptionRenderer::new_for_scroll_view(None, g).unwrap();
    let cap = g.ink_rows() as i32;
    let block =
        |id, slot, row: i32| text(id, "Visible source ink").with_slot(slot, row as f32 / SCALE);

    let exceptional = r
        .prepare_scroll_source(vec![block("far", 0, -cap), block("near", 1, 128)], g)
        .unwrap();
    assert!(exceptional.canonical_exception());
    assert_eq!(exceptional.column_source_top(), None);
    let fallback = r.compose_scroll_pose(&exceptional, 0.).unwrap();
    ready(&r).await;
    assert!(pixels(&r, &fallback).chunks_exact(4).any(|p| p[3] == 255));
    r.commit_scroll_frame(&fallback);
    drop(fallback);

    for root in [128, -480, cap + 64] {
        let source = r
            .prepare_scroll_source(vec![block("normal", 0, root)], g)
            .unwrap();
        let (top, bottom) = source.column_ink();
        let height = bottom - top;
        assert!(!source.canonical_exception() && height > 0);
        let expected_source_top = if root < 0 {
            assert!(bottom < 0);
            0
        } else if root > cap {
            assert!(top > cap);
            cap - height
        } else {
            assert!(0 < top && bottom < cap);
            top
        };
        assert_eq!(source.column_source_top(), Some(expected_source_top as u32));
        let dst = 128;
        let frame = r
            .compose_scroll_pose(&source, f64::from(dst - top))
            .unwrap();
        ready(&r).await;
        let actual = pixels(&r, &frame);
        let column = {
            let backend = r.backend.borrow();
            let RenderBackend::Windows(w) = &*backend else {
                unreachable!()
            };
            let (_, texture) = w
                .viewport_images()
                .into_iter()
                .find(|(name, _)| *name == "column")
                .unwrap();
            super::tests::read_texture(w, &texture)
        };
        let stride = WIDTH as usize * 4;
        let crop = |y: i32| y as usize * stride..(y + height) as usize * stride;
        let ink = &column[crop(expected_source_top)];
        assert!(ink.chunks_exact(4).any(|p| p[3] == 255));
        let at = crop(dst);
        assert!(
            &actual[at.clone()] == ink,
            "integer pose lost source pixels at root {root}"
        );
        assert!(actual[..at.start]
            .iter()
            .chain(&actual[at.end..])
            .all(|&v| v == 0));
        r.commit_scroll_frame(&frame);
    }
    let empty = r.prepare_scroll_source(vec![], g).unwrap();
    assert!(empty.is_fully_transparent());
    assert_eq!(empty.column_source_top(), None);
}
