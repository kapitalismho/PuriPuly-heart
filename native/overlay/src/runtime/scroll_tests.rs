use crate::basic_scroll::Geometry;

impl MotionHarness {
    fn scroll_admit(&mut self, blocks: Vec<OverlayPresentationBlock>) {
        self.owner.runtime.apply_snapshot(OverlayPresentationSnapshot {
            revision: self.owner.runtime.state.snapshot().revision + 1,
            blocks,
            ..Default::default()
        });
    }

    async fn scroll_submit(&mut self, preemptible: bool) -> Result<FrameCycleOutcome, RuntimeFailure> {
        self.owner.runtime.submit_frame_if_needed_with_timing(
            self.owner.renderer.as_ref().unwrap(), self.owner.openvr.as_mut().unwrap(),
            &mut self.bridge, &self.logger, preemptible,
        ).await
    }

    fn submitted_scroll(&self) -> SubmittedScroll {
        let receipt = *self.owner.openvr.as_ref().unwrap().scroll_frames.last().unwrap();
        let front = &self.owner.runtime.retained_frame.as_ref().unwrap().frame;
        assert_eq!(front.texture_ptr().unwrap() as usize, receipt.texture);
        assert_eq!(front.output_index(), Some(receipt.index));
        assert_eq!(front.source_generation(), Some(receipt.source));
        assert_eq!(front.sampled_shift(), receipt.shift);
        assert_eq!(self.owner.runtime.scroll.as_ref().unwrap().shift, receipt.shift);
        receipt
    }

    #[cfg(windows)]
    async fn delayed_scroll_submit(&mut self, delay_ms: u64, preemptible: bool) -> Result<FrameCycleOutcome, RuntimeFailure> {
        let enqueued = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        self.owner.renderer.as_ref().unwrap().set_windows_readiness_enqueue_barrier_for_test(enqueued.clone(), release.clone());
        let delay = async {
            enqueued.notified().await;
            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
            release.notify_one();
        };
        tokio::time::timeout(Duration::from_secs(2), async { tokio::join!(self.scroll_submit(preemptible), delay).0 }).await.unwrap()
    }
}

#[cfg(windows)]
fn graphics_scroll_renderer() -> CaptionRenderer {
    CaptionRenderer::new_for_scroll_view(None, Geometry::new(1.)).unwrap()
}

fn station_guide() -> Arc<[crate::readings::ReadingSpan]> {
    Arc::from([crate::readings::ReadingSpan {
        start: 0,
        end: 1,
        text: "駅".into(),
        reading: Some("えき".into()),
        language: Some("ja".into()),
        scheme: Some("furigana".into()),
    }])
}

#[cfg(windows)]
#[tokio::test]
async fn basic_scroll_owner_guided_peer_keeps_submitted_ink_at_its_reflow_origin() {
    let mut peer = slot_block("peer:p", "p", 1, "peer", "Station");
    peer.secondary_text = "駅".into();
    peer.secondary_language = Some("ja".into());
    peer.readings.secondary_reading_eligible = true;
    let mut h = MotionHarness::configured(
        graphics_scroll_renderer(), QuietTailProfile::default(), false, peer.clone(), true,
    ).await;
    let pixels = |h: &MotionHarness| {
        let front = &h.owner.runtime.retained_frame.as_ref().unwrap().frame;
        assert_eq!((front.width(), front.height()), (3072, 792));
        h.owner.renderer.as_ref().unwrap().viewport_pixels_for_test(front)
    };
    let before = pixels(&h);
    let initial = h.submitted_scroll();
    peer.readings.secondary_readings = Some(station_guide());
    h.scroll_admit(vec![peer.clone()]);
    h.scroll_submit(true).await.unwrap();
    let guided = pixels(&h);
    assert_ne!(h.submitted_scroll().source, initial.source);
    assert_eq!(h.submitted_scroll().shift, 0.);
    assert!(h.owner.next_scroll_due().is_none());
    let frame = &h.owner.runtime.retained_frame.as_ref().unwrap().frame;
    assert!(frame.layout().visible_blocks[0].reading_lines.iter().any(|l| l.text.contains("えき")));
    assert!(before != guided, "guide completion did not repaint the submitted texture");
    let submissions: Vec<_> = h.owner.runtime.presentation_diagnostics().records().iter()
        .filter(|r| r.stage == crate::presentation::PresentationStage::SubmissionReturned)
        .map(|r| r.logical_revision)
        .collect();
    assert!(matches!(submissions.as_slice(), [base, ready] if base == ready));

    async fn publish_pair(h: &mut MotionHarness, upper: &OverlayPresentationBlock, lower: serde_json::Value) {
        let revision = h.owner.runtime.state().snapshot().revision + 1;
        send_motion_socket(&mut h.ws, json!({"type":"snapshot","payload":{
            "revision":revision, "blocks":[upper, lower]
        }})).await;
        let message = h.bridge.next_message().await;
        assert!(h.owner.runtime.admit_bridge_message(message, &mut h.bridge, &h.logger).await.unwrap());
        assert!(matches!(h.owner.present_due_frame(&mut h.bridge, &h.logger).await.unwrap(),
            Some(FrameCycleOutcome::Submitted)));
    }
    tokio::time::pause();
    let active = json!({
        "id":"peer:preview", "occupant_key":"peer:school", "appearance_seq":2, "channel":"peer",
        "block_variant":"active_peer", "primary_text":"", "secondary_text":"学校", "secondary_language":"ja"
    });
    publish_pair(&mut h, &peer, active).await;
    assert_eq!(h.submitted_scroll().shift, 401.);
    let ink_rows = |p: &[u8]| -> Vec<usize> {
        p.chunks_exact(3072 * 4).enumerate().skip(402)
            .filter_map(|(y, row)| row.chunks_exact(4).any(|px| px[3] >= 128).then_some(y))
            .collect()
    };
    let old_rows = ink_rows(&guided);
    assert!(!old_rows.is_empty());
    assert_eq!(ink_rows(&pixels(&h)), old_rows, "the surviving base or its guide jumped");
    let deadline = h.owner.runtime.scroll.as_ref().unwrap().deadline().unwrap();
    let entry = h.owner.runtime.state().scene().slots()[1].as_ref().unwrap().slot_entry_order;
    let ink_center = |p: &[u8], line: &crate::CaptionLineLayout, shift: f64| {
        let bounds = line.visual_bounds;
        let y0 = (f64::from(bounds.top_px) * 0.75 + shift).floor() as usize;
        let y1 = (f64::from(bounds.bottom_px) * 0.75 + shift).ceil() as usize;
        let mut extent = None;
        for row in p.chunks_exact(3072 * 4).take(y1).skip(y0) {
            for (x, px) in row.chunks_exact(4).enumerate() {
                if px[3] > 192 && px[..3].iter().any(|&v| v > 150) {
                    let (left, right) = extent.get_or_insert((x, x));
                    *left = (*left).min(x);
                    *right = (*right).max(x);
                }
            }
        }
        let (lo, hi) = extent.expect("missing submitted glyph ink");
        (lo + hi) as f32 / 2.
    };
    tokio::time::advance(Duration::from_millis(140)).await;
    h.owner.runtime.redraw_requested = true;
    h.scroll_submit(true).await.unwrap();
    let preview = h.submitted_scroll();
    let lower = &h.owner.runtime.retained_frame.as_ref().unwrap().frame.layout().visible_blocks[1];
    assert!(lower.primary_lines.iter().all(|l| l.text.is_empty()) && lower.reading_lines.is_empty());
    let source = lower.secondary_line.as_ref().unwrap();
    assert_eq!(source.text, "学校");
    ink_center(&pixels(&h), source, preview.shift);

    tokio::time::advance(Duration::from_millis(15)).await;
    publish_pair(&mut h, &peer, json!({
        "id":"peer:final", "occupant_key":"peer:school", "appearance_seq":2, "channel":"peer",
        "block_variant":"finalized", "peer_primary_is_source":true, "primary_language":"ja",
        "primary_text":"学\n校", "primary_reading_text":"学校", "primary_reading_eligible":true,
        "primary_readings":[{"start":0,"end":2,"text":"学校","reading":"がっこう","language":"ja","scheme":"furigana"}],
        "secondary_enabled":false
    })).await;
    let promoted = h.submitted_scroll();
    assert_ne!(promoted.source, preview.source);
    assert!(promoted.shift > 0. && promoted.shift < preview.shift);
    assert_eq!(h.owner.runtime.scroll.as_ref().unwrap().deadline(), Some(deadline));
    assert_eq!(h.owner.runtime.state().scene().slots()[1].as_ref().unwrap().slot_entry_order, entry);
    let lower = &h.owner.runtime.retained_frame.as_ref().unwrap().frame.layout().visible_blocks[1];
    assert!(lower.secondary_line.is_none());
    let [base] = lower.primary_lines.as_slice() else { panic!("promoted base was split") };
    let [guide] = lower.reading_lines.as_slice() else { panic!("missing source-aligned guide") };
    assert_eq!((base.text.as_str(), guide.text.as_str()), ("学校", "がっこう"));
    assert!(base.visual_bounds.bottom_px <= guide.visual_bounds.top_px
        || guide.visual_bounds.bottom_px <= base.visual_bounds.top_px);
    let output = pixels(&h);
    assert!((ink_center(&output, base, promoted.shift) - ink_center(&output, guide, promoted.shift)).abs()
        < guide.font_size_px * 0.75 * 0.25);
    tokio::time::advance(deadline - Instant::now()).await;
    h.owner.runtime.redraw_requested = true;
    h.scroll_submit(true).await.unwrap();
    assert_eq!(h.submitted_scroll().shift, 0.);
    assert!(h.owner.next_scroll_due().is_none());
    tokio::time::resume();
    h.shutdown().await;
}

#[tokio::test]
async fn basic_scroll_owner_same_turn_eligibility_and_late_guide_keep_the_original_deadline() {
    let mut a = slot_block("self:a", "a", 1, "self", "Station");
    let b = slot_block("peer:b", "b", 2, "peer", "Next");
    let mut h = MotionHarness::configured(
        CaptionRenderer::new_for_test().unwrap(), QuietTailProfile::default(), false, a.clone(), true,
    ).await;
    tokio::time::pause();
    h.scroll_admit(vec![a.clone(), b.clone()]);
    h.scroll_submit(true).await.unwrap();
    let opening = h.submitted_scroll();
    assert_eq!(opening.shift, 189.);
    let deadline = h.owner.runtime.scroll.as_ref().unwrap().deadline().unwrap();
    a.secondary_text = "駅".into();
    a.secondary_language = Some("ja".into());
    a.readings.secondary_reading_eligible = true;
    let mut previous = opening;
    for (ms, ready) in [(40, false), (80, true)] {
        tokio::time::advance(Duration::from_millis(40)).await;
        if ready { a.readings.secondary_readings = Some(station_guide()); }
        h.scroll_admit(vec![a.clone(), b.clone()]);
        h.scroll_submit(true).await.unwrap();
        let submitted = h.submitted_scroll();
        assert_ne!(submitted.source, previous.source);
        let expected = opening.shift * (1. - crate::basic_scroll::progress(f64::from(ms)));
        assert!((submitted.shift - expected).abs() < 1e-6);
        assert_eq!(h.owner.runtime.scroll.as_ref().unwrap().deadline(), Some(deadline));
        previous = submitted;
    }
    tokio::time::advance(deadline - Instant::now()).await;
    h.owner.runtime.redraw_requested = true;
    h.scroll_submit(true).await.unwrap();
    assert_eq!(h.submitted_scroll().shift, 0.);
    assert!(h.owner.next_scroll_due().is_none());
    a.readings = Default::default();
    h.scroll_admit(vec![a, b]);
    h.scroll_submit(true).await.unwrap();
    assert_eq!(h.submitted_scroll().shift, 0.);
    assert!(h.owner.next_scroll_due().is_none());
    tokio::time::resume();
    h.shutdown().await;
}

#[cfg(windows)]
#[tokio::test]
async fn basic_scroll_owner_waits_for_actual_pixels_and_gates_terminal_redraw() {
    let a = slot_block("self:a", "a", 1, "self", "resident");
    let mut b = slot_block("peer:b", "b", 2, "peer", "incoming");
    let mut h = MotionHarness::configured(graphics_scroll_renderer(), QuietTailProfile::default(), false, a.clone(), true).await;
    h.scroll_admit(vec![a.clone(), b.clone()]);
    let before = Instant::now();
    h.delayed_scroll_submit(5, true).await.unwrap();
    let moving = h.owner.runtime.scroll.as_ref().unwrap();
    assert!(moving.started.unwrap() >= before + Duration::from_millis(5));
    let deadline = moving.deadline().unwrap();
    let opening = h.submitted_scroll();
    let g = Geometry::new(1.);
    assert_eq!(opening.shift, f64::from(g.anchor(1, 0, false).1 - g.anchor(2, 0, false).1));
    b.primary_text = "revised during motion".into();
    b.secondary_text = "secondary now filled".into();
    b.speaker_style = Some("gold".into());
    h.scroll_admit(vec![a.clone(), b.clone()]);
    h.delayed_scroll_submit(17, true).await.unwrap();
    let revised = h.submitted_scroll();
    assert!(revised.shift > 0. && revised.shift < opening.shift);
    assert_ne!(revised.source, opening.source);
    assert_ne!(revised.texture, opening.texture);
    assert_eq!(h.owner.runtime.scroll.as_ref().unwrap().deadline(), Some(deadline));
    tokio::time::sleep_until(deadline - Duration::from_millis(95)).await;
    b.primary_text = "final text must be in the submitted image".into();
    h.scroll_admit(vec![a.clone(), b.clone()]);
    let prior_count = h.owner.runtime.presentation_diagnostics.render_count_for_test();
    let submits = h.owner.openvr.as_ref().unwrap().scroll_frames.len();
    h.delayed_scroll_submit(145, false).await.unwrap();
    assert_eq!(h.owner.runtime.presentation_diagnostics.render_count_for_test(), prior_count + 2);
    assert_eq!(h.owner.openvr.as_ref().unwrap().scroll_frames.len(), submits + 1);
    let rest = h.submitted_scroll();
    assert_ne!(rest.source, revised.source);
    assert_eq!(rest.shift, 0.);
    assert!(h.owner.next_scroll_due().is_none());
    assert_eq!(h.owner.runtime.prepared_scroll.as_ref().unwrap().source.generation(), rest.source);
    let r = h.owner.renderer.as_ref().unwrap();
    let pixels = r.viewport_pixels_for_test(&h.owner.runtime.retained_frame.as_ref().unwrap().frame);
    let mut canonical = h.owner.runtime.caption_blocks();
    g.place(&mut canonical);
    let reference = r.prepare_scroll_source(canonical, g).unwrap();
    let frame = r.compose_scroll_pose(&reference, 0.).unwrap();
    assert_eq!(r.prepare_frame_for_submission(&crate::ReadinessCancellation::default()).await, crate::ReadinessOutcome::Ready);
    assert!(pixels.iter().any(|&v| v != 0));
    assert!(pixels == r.viewport_pixels_for_test(&frame), "submitted full-UV pixels differ from current canonical scene");
    h.collect("through rest", 3, Duration::ZERO);
    let idle = h.window("idle", &[], 50).await;
    assert_eq!((idle["render_returns"].as_u64(), idle["submissions"].as_u64()), (Some(0), Some(0)));
    h.shutdown().await;
}

#[cfg(windows)]
#[tokio::test]
async fn basic_scroll_owner_message_aware_timeout_keeps_front_then_recovers_static() {
    let a = slot_block("self:a", "a", 1, "self", "retain");
    let b = slot_block("peer:b", "b", 2, "peer", "new");
    let mut h = MotionHarness::configured(graphics_scroll_renderer(), QuietTailProfile::P05, false, a.clone(), true).await;
    h.scroll_admit(vec![a, b]);
    h.scroll_submit(true).await.unwrap();
    let front = h.submitted_scroll();
    assert_ne!(front.shift, 0.);
    h.owner.runtime.redraw_requested = true;
    let result = h.delayed_scroll_submit(145, true).await;
    assert!(matches!(result, Err(RuntimeFailure::ReadinessTimedOut)));
    h.owner.note_readiness_timeout().unwrap();
    assert_eq!(h.submitted_scroll(), front);
    h.owner.runtime.configure_handoff_experiment(HandoffExperiment::CachedFrameRehandoff);
    h.owner.runtime.request_fresh_presentation_retry(FreshRetryChannel::Peer, 1);
    assert!(matches!(h.scroll_submit(true).await.unwrap(), FrameCycleOutcome::Submitted));
    let recovered = h.submitted_scroll();
    assert_eq!(recovered.shift, 0.);
    assert_ne!(recovered.texture, front.texture);
    assert!(h.owner.runtime.scroll.as_ref().unwrap().deadline().is_none());
    h.shutdown().await;
}

#[cfg(windows)]
#[tokio::test]
async fn basic_scroll_owner_rejects_exception_without_touching_front_and_resumes_fitting_reflow() {
    let a = slot_block("self:a", "a", 1, "self", "ordinary");
    let mut b = slot_block("peer:b", "b", 2, "peer", "fitting");
    let mut h = MotionHarness::configured(graphics_scroll_renderer(), QuietTailProfile::P05, false, a.clone(), true).await;
    h.scroll_admit(vec![a.clone(), b.clone()]);
    h.scroll_submit(true).await.unwrap();
    tokio::time::sleep(Duration::from_millis(8)).await;
    h.owner.runtime.redraw_requested = true;
    h.scroll_submit(true).await.unwrap();
    let front = h.submitted_scroll();
    assert_ne!(front.shift.fract(), 0.);
    let pixels = h.owner.renderer.as_ref().unwrap().viewport_pixels_for_test(&h.owner.runtime.retained_frame.as_ref().unwrap().frame);
    b.primary_text = format!("A{}", "\u{301}".repeat(128));
    b.primary_language = Some("en".into());
    h.scroll_admit(vec![a.clone(), b.clone()]);
    h.owner.openvr.as_mut().unwrap().reject_next = true;
    assert!(matches!(h.scroll_submit(true).await, Err(RuntimeFailure::OpenVr(_))));
    assert_eq!(h.submitted_scroll(), front);
    assert!(pixels == h.owner.renderer.as_ref().unwrap().viewport_pixels_for_test(&h.owner.runtime.retained_frame.as_ref().unwrap().frame));
    h.owner.runtime.request_fresh_presentation_retry(FreshRetryChannel::Peer, 1);
    h.scroll_submit(true).await.unwrap();
    assert_eq!(h.owner.openvr.as_ref().unwrap().exceptional_submissions, 1);
    assert_eq!(h.submitted_scroll().shift, 0.);
    assert_eq!(h.owner.runtime.caption_blocks()[1].primary_text, b.primary_text);
    assert!(h.owner.next_scroll_due().is_none());
    h.scroll_admit(vec![a]);
    h.scroll_submit(true).await.unwrap();
    assert!(h.submitted_scroll().shift < 0.);
    assert!(h.owner.next_scroll_due().is_some());
    h.shutdown().await;
}

#[cfg(windows)]
#[tokio::test]
async fn basic_scroll_owner_clear_preempts_exception_and_hides_before_draining() {
    let a = slot_block("self:a", "a", 1, "self", "visible");
    let mut b = slot_block("peer:b", "b", 2, "peer", &format!("A{}", "\u{301}".repeat(128)));
    b.primary_language = Some("en".into());
    let mut h = MotionHarness::configured(graphics_scroll_renderer(), QuietTailProfile::default(), false, a.clone(), true).await;
    h.scroll_admit(vec![a.clone(), b]);
    let enqueued = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let r = h.owner.renderer.as_ref().unwrap();
    r.set_windows_readiness_enqueue_barrier_for_test(enqueued.clone(), release);
    let submitter = h.owner.openvr.as_mut().unwrap();
    let rt = &mut h.owner.runtime;
    let attempt = rt.submit_frame_if_needed_with_timing(r, submitter, &mut h.bridge, &h.logger, true);
    let clear = async {
        enqueued.notified().await;
        send_motion_socket(&mut h.ws, json!({"type":"snapshot","payload":{"revision":3,"blocks":[]}})).await;
    };
    let outcome = tokio::time::timeout(Duration::from_secs(1), async { tokio::join!(attempt, clear).0 }).await.unwrap().unwrap();
    let Some(Ok(BridgeIncoming::Snapshot(empty))) = outcome.pending_message() else { panic!("clear must preempt") };
    assert!(r.has_incomplete_producer());
    rt.apply_snapshot(empty);
    r.set_test_readiness_terminal_outcome(crate::ReadinessOutcome::TimedOut);
    let result = rt.submit_frame_if_needed(r, submitter, &mut h.bridge, &h.logger).await;
    assert!(matches!(result, Err(RuntimeFailure::ReadinessTimedOut)));
    assert_eq!(submitter.observed_overlay_visible(), Some(false));
    assert_eq!(submitter.scroll_frames.len(), 1);
    assert_eq!(submitter.exceptional_submissions, 0);
    h.scroll_submit(true).await.unwrap();
    assert!(h.submitted_scroll().blank);
    assert!(h.owner.next_scroll_due().is_none());
    h.scroll_admit(vec![a]);
    h.scroll_submit(true).await.unwrap();
    assert!(!h.submitted_scroll().blank);
    assert_eq!(h.submitted_scroll().shift, 0.);
    h.shutdown().await;
}

#[tokio::test]
async fn basic_scroll_owner_retargets_from_actual_front_across_failed_and_coalesced_sources() {
    let a = slot_block("self:a", "a", 1, "self", "old");
    let mut b = slot_block("peer:b", "b", 2, "peer", "駅");
    b.readings.primary_reading_eligible = true;
    b.secondary_text = "Station".into();
    let c = slot_block("self:c", "c", 3, "self", "newest");
    let mut h = MotionHarness::configured(CaptionRenderer::new_for_test().unwrap(), QuietTailProfile::P05, false, a.clone(), true).await;
    h.scroll_admit(vec![a, b.clone()]);
    h.scroll_submit(true).await.unwrap();
    tokio::time::sleep(Duration::from_millis(12)).await;
    h.owner.runtime.redraw_requested = true;
    h.scroll_submit(true).await.unwrap();
    let front = h.submitted_scroll();
    assert_ne!(front.shift.fract(), 0.);
    tokio::time::sleep(Duration::from_millis(8)).await;
    h.owner.runtime.redraw_requested = true;
    h.owner.openvr.as_mut().unwrap().reject_next = true;
    assert!(matches!(h.scroll_submit(true).await, Err(RuntimeFailure::OpenVr(_))));
    assert_eq!(h.submitted_scroll(), front);
    b.readings.primary_readings = Some(station_guide());
    h.scroll_admit(vec![b.clone(), c.clone()]);
    h.scroll_submit(true).await.unwrap();
    assert_eq!(h.submitted_scroll().shift, front.shift + 401.);
    h.scroll_admit(vec![c]);
    h.scroll_admit(vec![b]);
    h.scroll_submit(true).await.unwrap();
    assert_eq!(h.submitted_scroll().shift, 0.);
    assert!(h.owner.next_scroll_due().is_none());
    h.shutdown().await;
}

#[tokio::test]
async fn basic_scroll_owner_cached_rehandoff_uses_only_the_current_successful_front() {
    let a = slot_block("self:a", "a", 1, "self", "first");
    let mut h = MotionHarness::configured(CaptionRenderer::new_for_test().unwrap(), QuietTailProfile::P05, false, a.clone(), true).await;
    h.owner.runtime.configure_handoff_experiment(HandoffExperiment::CachedFrameRehandoff);
    let initial = h.submitted_scroll();
    h.owner.runtime.request_fresh_presentation_retry(FreshRetryChannel::SelfChannel, 1);
    assert!(matches!(h.scroll_submit(true).await.unwrap(), FrameCycleOutcome::CachedFrameRehandoff));
    assert_eq!(h.submitted_scroll(), initial);
    h.scroll_admit(vec![a.clone()]);
    h.owner.runtime.request_fresh_presentation_retry(FreshRetryChannel::SelfChannel, 1);
    assert!(matches!(h.scroll_submit(true).await.unwrap(), FrameCycleOutcome::Submitted));
    assert_ne!(h.submitted_scroll().texture, initial.texture);
    h.scroll_admit(vec![]);
    h.scroll_submit(true).await.unwrap();
    h.scroll_admit(vec![a]);
    h.owner.openvr.as_mut().unwrap().reject_show = true;
    assert!(matches!(h.scroll_submit(true).await, Err(RuntimeFailure::OpenVr(_))));
    let visible_front = h.submitted_scroll();
    assert!(!visible_front.blank);
    h.owner.runtime.request_fresh_presentation_retry(FreshRetryChannel::SelfChannel, 1);
    assert!(matches!(h.scroll_submit(true).await.unwrap(), FrameCycleOutcome::CachedFrameRehandoff));
    assert_eq!(h.submitted_scroll(), visible_front);
    assert_eq!(h.owner.openvr.as_ref().unwrap().observed_overlay_visible(), Some(true));
    h.shutdown().await;
}

#[tokio::test]
async fn basic_scroll_owner_schedules_only_active_images_without_renewing_retry_episodes() {
    for profile in [QuietTailProfile::default(), QuietTailProfile::P05] {
        let a = slot_block("self:a", "a", 1, "self", "steady survivor");
        let b = slot_block("peer:b", "b", 2, "peer", "arrival");
        let mut h = MotionHarness::configured(CaptionRenderer::new_for_test().unwrap(), profile, false, a.clone(), true).await;
        assert_eq!(h.collect("hydration", 1, Duration::ZERO)["submissions"], 1);
        let changed = h.window("motion", &[(0, json!({"revision":2,"blocks":[a,b],"native_fresh_render_generations":{"peer":1},"native_fresh_render_targets":{"peer":"peer:b"}}))], 660).await;
        let frames = &h.owner.openvr.as_ref().unwrap().scroll_frames[1..];
        assert_eq!(frames[0].shift, f64::from(Geometry::new(1.).anchor(1, 0, false).1 - Geometry::new(1.).top));
        assert_eq!(frames.last().unwrap().shift, 0.);
        assert!(frames.windows(2).all(|w| w[0].source == w[1].source && w[0].texture != w[1].texture && w[0].shift >= w[1].shift));
        assert!(changed["motion_submissions"].as_u64().unwrap() > 2);
        let audit = h.owner.fresh_retry_audit_for_test();
        let completed = audit.iter().filter(|(_,_,o,_,_)| *o == "completed").count();
        if profile == QuietTailProfile::P05 {
            assert!((1..=NATIVE_FRESH_RETRY_MAX_COMPLETED as usize).contains(&completed));
        } else {
            assert_eq!(completed, 0);
        }
        let quiet = h.window("idle", &[], 85).await;
        assert_eq!((quiet["submissions"].as_u64(), quiet["render_returns"].as_u64()), (Some(0), Some(0)));
        assert_eq!(h.owner.fresh_retry_audit_for_test(), audit);
        h.shutdown().await;
    }
}

#[cfg(windows)]
#[tokio::test]
async fn basic_scroll_owner_recalibrates_at_rest_then_shutdown_preempts_active_pixels() {
    let a = slot_block("self:a", "a", 1, "self", "resident");
    let b = slot_block("peer:b", "b", 2, "peer", "incoming");
    let mut h = MotionHarness::configured(graphics_scroll_renderer(), QuietTailProfile::default(), false, a.clone(), true).await;
    h.scroll_admit(vec![a.clone(), b.clone()]);
    h.scroll_submit(true).await.unwrap();
    assert_ne!(h.submitted_scroll().shift, 0.);
    let large = OverlayPresentationCalibration { text_scale: 1.2, ..Default::default() };
    h.owner.runtime.apply_snapshot(OverlayPresentationSnapshot {
        revision: 3, blocks: vec![a.clone(), b], calibration: large.clone(), ..Default::default()
    });
    h.scroll_submit(true).await.unwrap();
    assert_eq!(h.submitted_scroll().shift, 0.);
    assert_eq!(h.owner.runtime.retained_frame.as_ref().unwrap().frame.height(), Geometry::new(1.2).height);
    assert!(h.owner.next_scroll_due().is_none());
    h.owner.runtime.apply_snapshot(OverlayPresentationSnapshot {
        revision: 4, blocks: vec![a], calibration: large, ..Default::default()
    });
    h.scroll_submit(true).await.unwrap();
    let front = h.submitted_scroll();
    assert!(front.shift < 0.);
    let r = h.owner.renderer.as_ref().unwrap();
    let enqueued = Arc::new(tokio::sync::Notify::new());
    r.set_windows_readiness_enqueue_barrier_for_test(enqueued.clone(), Arc::new(tokio::sync::Notify::new()));
    let rt = &mut h.owner.runtime;
    rt.redraw_requested = true;
    let attempt = rt.submit_frame_if_needed_with_timing(r, h.owner.openvr.as_mut().unwrap(), &mut h.bridge, &h.logger, true);
    let disable = async {
        enqueued.notified().await;
        send_motion_socket(&mut h.ws, json!({"type":"shutdown"})).await;
    };
    let outcome = tokio::time::timeout(Duration::from_secs(1), async { tokio::join!(attempt, disable).0 }).await.unwrap().unwrap();
    assert_eq!(front, h.submitted_scroll());
    let Some(Ok(BridgeIncoming::Event(event))) = outcome.pending_message() else { panic!("shutdown must preempt") };
    h.owner.runtime.handle_event(event).await.unwrap();
    assert!(h.owner.next_scroll_due().is_none());
    assert!(h.owner.runtime.retained_frame.is_none());
    h.owner.finish_run(&mut h.bridge, &h.logger, Ok(())).await.unwrap();
    assert!(h.owner.resources_released());
    h.bridge.close().await.unwrap();
    h.logger.shutdown().unwrap();
}

#[tokio::test]
async fn basic_scroll_owner_clear_preempts_the_terminal_recomposition_gate() {
    let a = slot_block("self:a", "a", 1, "self", "resident");
    let mut b = slot_block("peer:b", "b", 2, "peer", "moving");
    let mut h = MotionHarness::configured(CaptionRenderer::new_for_test().unwrap(), QuietTailProfile::default(), false, a.clone(), true).await;
    h.scroll_admit(vec![a.clone(), b.clone()]);
    h.scroll_submit(true).await.unwrap();
    let front = h.submitted_scroll();
    let deadline = h.owner.runtime.scroll.as_ref().unwrap().deadline().unwrap();
    tokio::time::pause();
    tokio::time::advance((deadline - Duration::from_millis(10)) - Instant::now()).await;
    b.primary_text = "never submit this superseded revision".into();
    h.scroll_admit(vec![a, b]);
    let r = h.owner.renderer.as_ref().unwrap();
    let initial_gate = Arc::new(tokio::sync::Notify::new());
    let rest_gate = Arc::new(tokio::sync::Notify::new());
    r.set_test_readiness_started_notify_on_call(3, initial_gate.clone());
    r.set_test_readiness_pending_yields_on_call(3, usize::MAX);
    let cycle = h.owner.runtime.submit_frame_if_needed_with_timing(
        r, h.owner.openvr.as_mut().unwrap(), &mut h.bridge, &h.logger, true,
    );
    let retire = async {
        initial_gate.notified().await;
        tokio::time::advance(Duration::from_millis(17)).await;
        r.set_test_readiness_started_notify_on_call(4, rest_gate.clone());
        r.set_test_readiness_pending_yields_on_call(4, usize::MAX);
        r.set_test_readiness_pending_yields(0);
        rest_gate.notified().await;
        send_motion_socket(&mut h.ws, json!({"type":"snapshot","payload":{"revision":4,"blocks":[]}})).await;
    };
    let outcome = tokio::time::timeout(Duration::from_secs(1), async { tokio::join!(cycle, retire).0 }).await.unwrap().unwrap();
    tokio::time::resume();
    assert_eq!(h.submitted_scroll(), front);
    assert_eq!(h.owner.openvr.as_ref().unwrap().scroll_frames.len(), 2);
    let Some(Ok(BridgeIncoming::Snapshot(clear))) = outcome.pending_message() else { panic!("terminal gate did not preempt") };
    h.owner.runtime.apply_snapshot(clear);
    h.scroll_submit(true).await.unwrap();
    assert!(h.submitted_scroll().blank);
    assert_eq!(h.submitted_scroll().shift, 0.);
    assert!(h.owner.next_scroll_due().is_none());
    h.shutdown().await;
}

#[tokio::test]
async fn basic_scroll_owner_zero_pixels_serviced_across_deadline_do_not_submit_twice() {
    let a = slot_block("self:a", "a", 1, "self", "resident");
    let b = slot_block("peer:b", "b", 2, "peer", "moving");
    let mut h = MotionHarness::configured(CaptionRenderer::new_for_test().unwrap(), QuietTailProfile::default(), false, a.clone(), true).await;
    h.scroll_admit(vec![a, b]);
    h.scroll_submit(true).await.unwrap();
    assert_ne!(h.submitted_scroll().shift, 0.);
    let deadline = h.owner.runtime.scroll.as_ref().unwrap().deadline().unwrap();
    tokio::time::pause();
    tokio::time::advance((deadline - Duration::from_nanos(1)) - Instant::now()).await;
    h.owner.runtime.redraw_requested = true;
    let count = h.owner.runtime.presentation_diagnostics.render_count_for_test();
    let started = Arc::new(tokio::sync::Notify::new());
    let r = h.owner.renderer.as_ref().unwrap();
    r.set_test_readiness_started_notify_on_call(3, started.clone());
    r.set_test_readiness_pending_yields_on_call(3, usize::MAX);
    let cycle = h.owner.runtime.submit_frame_if_needed_with_timing(
        r, h.owner.openvr.as_mut().unwrap(), &mut h.bridge, &h.logger, true,
    );
    let delay = async {
        started.notified().await;
        tokio::time::advance(Duration::from_millis(5)).await;
        r.set_test_readiness_pending_yields(0);
    };
    assert!(matches!(tokio::join!(cycle, delay).0.unwrap(), FrameCycleOutcome::Submitted));
    tokio::time::resume();
    assert_eq!(h.submitted_scroll().shift, 0.);
    assert_eq!(h.owner.runtime.presentation_diagnostics.render_count_for_test(), count + 1);
    assert!(h.owner.next_scroll_due().is_none());
    h.shutdown().await;
}
