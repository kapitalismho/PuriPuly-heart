use crate::basic_scroll::{CaptionOutput, Geometry, MAX_MOTION_HZ};

#[test]
fn caption_motion_only_h2_overrides_wide_output_and_respects_the_headset_cap() {
    use std::ffi::OsStr;

    for refresh in [None, Some(f32::NAN), Some(0.), Some(45.), Some(90.), Some(144.)] {
        let wide = super::CaptionMotion::select(None, refresh);
        let expected_hz = if refresh == Some(45.) { 45. } else { MAX_MOTION_HZ };
        assert_eq!(wide.output, CaptionOutput::WideMax);
        assert_eq!(wide.period, Duration::from_secs_f64(1. / f64::from(expected_hz)));
        for value in ["off", "slide", "scroll", "basic", "H2", "unknown", ""] {
            assert_eq!(super::CaptionMotion::select(Some(OsStr::new(value)), refresh), wide);
        }
        let half = super::CaptionMotion::select(Some(OsStr::new("h2")), refresh);
        assert_eq!(half.output, CaptionOutput::Half);
        assert_eq!(half.period, wide.period);
    }
}

impl MotionHarness {
    async fn from_lower(
        renderer: CaptionRenderer,
        profile: QuietTailProfile,
        initial: OverlayPresentationBlock,
    ) -> Self {
        let motion = super::CaptionMotion::select(None, Some(90.));
        Self::with_seed(renderer, profile, initial, motion, true).await
    }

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

    async fn settle_motion(&mut self) {
        for _ in 0..16 {
            let Some(due) = self.owner.next_scroll_due() else { return };
            tokio::time::advance(due.saturating_duration_since(Instant::now())).await;
            self.owner.runtime.redraw_requested = true;
            self.scroll_submit(false).await.unwrap();
        }
        assert!(self.owner.next_scroll_due().is_none());
    }

    fn submitted_scroll(&self) -> SubmittedScroll {
        let receipt = *self.owner.openvr.as_ref().unwrap().scroll_frames.last().unwrap();
        let front = &self.owner.runtime.retained_frame.as_ref().unwrap().frame;
        assert_eq!(front.texture_ptr().unwrap() as usize, receipt.texture);
        assert_eq!(front.output_index(), Some(receipt.index));
        assert_eq!(front.source_generation(), Some(receipt.source));
        assert_eq!(front.sampled_shift(), receipt.shift);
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
async fn windows_graphics_smooth_owner_guided_peer_keeps_submitted_ink_at_its_reflow_origin() {
    let mut peer = slot_block("peer:p", "p", 1, "peer", "Station");
    peer.secondary_text = "駅".into();
    peer.secondary_language = Some("ja".into());
    peer.readings.secondary_reading_eligible = true;
    let mut h = MotionHarness::from_lower(
        graphics_scroll_renderer(), QuietTailProfile::default(), peer.clone(),
    ).await;
    let pixels = |h: &MotionHarness| {
        let front = &h.owner.runtime.retained_frame.as_ref().unwrap().frame;
        assert_eq!((front.width(), front.height()), (3072, 792));
        h.owner.renderer.as_ref().unwrap().viewport_pixels_for_test(front)
    };
    let before = pixels(&h);
    let initial = h.submitted_scroll();
    peer.readings.secondary_readings = Some(station_guide());
    h.owner.runtime.apply_snapshot(OverlayPresentationSnapshot {
        revision: 2, blocks: vec![peer.clone()], lower_slot: true, ..Default::default()
    });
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
    let entry = h.owner.runtime.state().scene().slots()[1].as_ref().unwrap().slot_entry_order;
    let ink_center = |p: &[u8], line: &crate::CaptionLineLayout, shift: f64| {
        let bounds = line.visual_bounds;
        let y0 = (f64::from(bounds.top_px) * 0.75 + shift).floor() as usize;
        let y1 = (f64::from(bounds.bottom_px) * 0.75 + shift).ceil() as usize;
        let rows = p.chunks_exact(3072 * 4).take(y1).skip(y0);
        let peak = rows.clone().flat_map(|row| row.chunks_exact(4)).map(|px| px[3]).max().unwrap();
        assert!(peak >= 50);
        let mut extent = None;
        for row in rows {
            for (x, px) in row.chunks_exact(4).enumerate() {
                if u16::from(px[3]) * 4 > u16::from(peak) * 3
                    && px[..3].iter().any(|&v| u16::from(v) * 255 > u16::from(peak) * 150)
                {
                    let (left, right) = extent.get_or_insert((x, x));
                    *left = (*left).min(x);
                    *right = (*right).max(x);
                }
            }
        }
        let (lo, hi) = extent.expect("missing submitted glyph ink");
        (lo + hi) as f32 / 2.
    };
    tokio::time::advance(Duration::from_millis(105)).await;
    h.owner.runtime.redraw_requested = true;
    h.scroll_submit(true).await.unwrap();
    let preview = h.submitted_scroll();
    let deadline = h.owner.runtime.scroll.as_ref().unwrap().deadline().unwrap();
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
async fn smooth_owner_same_turn_eligibility_and_late_guide_keep_the_original_deadline() {
    let mut a = slot_block("self:a", "a", 1, "self", "Station");
    let b = slot_block("peer:b", "b", 2, "peer", "Next");
    let mut h = MotionHarness::from_lower(
        CaptionRenderer::new_for_test().unwrap(), QuietTailProfile::default(), a.clone(),
    ).await;
    tokio::time::pause();
    h.scroll_admit(vec![a.clone(), b.clone()]);
    h.scroll_submit(true).await.unwrap();
    let opening = h.submitted_scroll();
    assert_eq!(opening.shift, f64::from(Geometry::new(1.).pitch));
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
        let x = f64::from(ms) / 130.;
        let expected = opening.shift * (1. - x).powi(2) * (1. + 2. * x);
        assert!((submitted.shift - expected).abs() < 1e-6);
        assert_eq!(h.owner.runtime.scroll.as_ref().unwrap().deadline(), Some(deadline));
        previous = submitted;
    }
    tokio::time::advance(deadline - Instant::now()).await;
    h.owner.runtime.redraw_requested = true;
    h.scroll_submit(true).await.unwrap();
    assert_eq!(h.submitted_scroll().shift, 0.);
    h.settle_motion().await;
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
async fn windows_graphics_smooth_owner_waits_for_actual_pixels_and_gates_terminal_redraw() {
    let a = slot_block("self:a", "a", 1, "self", "resident");
    let mut b = slot_block("peer:b", "b", 2, "peer", "incoming");
    let mut h = MotionHarness::from_lower(graphics_scroll_renderer(), QuietTailProfile::default(), a.clone()).await;
    h.scroll_admit(vec![a.clone(), b.clone()]);
    let before = Instant::now();
    h.delayed_scroll_submit(5, true).await.unwrap();
    let moving = h.owner.runtime.scroll.as_ref().unwrap();
    assert!(moving.last_publication().unwrap() >= before + Duration::from_millis(5));
    let deadline = moving.deadline().unwrap();
    let opening = h.submitted_scroll();
    let g = Geometry::new(1.);
    assert_eq!(opening.shift, f64::from(g.pitch));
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
    tokio::time::sleep_until(deadline - Duration::from_millis(35)).await;
    h.owner.runtime.redraw_requested = true;
    h.scroll_submit(true).await.unwrap();
    assert!(h.submitted_scroll().shift < revised.shift);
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
    h.collect("through rest");
    let idle = h.window("idle", &[], 50).await;
    assert_eq!((idle["render_returns"].as_u64(), idle["submissions"].as_u64()), (Some(0), Some(0)));
    h.shutdown().await;
}

#[cfg(windows)]
#[tokio::test]
async fn windows_graphics_smooth_owner_message_aware_timeout_keeps_front_then_recovers_static() {
    let a = slot_block("self:a", "a", 1, "self", "retain");
    let b = slot_block("peer:b", "b", 2, "peer", "new");
    let mut h = MotionHarness::from_lower(graphics_scroll_renderer(), QuietTailProfile::P05, a.clone()).await;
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
async fn windows_graphics_smooth_owner_rejects_exception_without_touching_front_and_resumes_fitting_reflow() {
    let a = slot_block("self:a", "a", 1, "self", "ordinary");
    let mut b = slot_block("peer:b", "b", 2, "peer", "fitting");
    let mut h = MotionHarness::from_lower(graphics_scroll_renderer(), QuietTailProfile::P05, a.clone()).await;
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
    b.primary_text = "fitting again".into();
    h.scroll_admit(vec![b, slot_block("self:c", "c", 3, "self", "next")]);
    h.scroll_submit(true).await.unwrap();
    assert!(h.submitted_scroll().shift > 0.);
    assert!(h.owner.next_scroll_due().is_some());
    h.shutdown().await;
}

#[cfg(windows)]
#[tokio::test]
async fn windows_graphics_smooth_owner_clear_preempts_exception_and_hides_before_draining() {
    let a = slot_block("self:a", "a", 1, "self", "visible");
    let mut b = slot_block("peer:b", "b", 2, "peer", &format!("A{}", "\u{301}".repeat(128)));
    b.primary_language = Some("en".into());
    let mut h = MotionHarness::from_lower(graphics_scroll_renderer(), QuietTailProfile::default(), a.clone()).await;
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
async fn smooth_owner_retargets_from_actual_front_across_failed_and_coalesced_sources() {
    let a = slot_block("self:a", "a", 1, "self", "old");
    let mut b = slot_block("peer:b", "b", 2, "peer", "駅");
    b.readings.primary_reading_eligible = true;
    b.secondary_text = "Station".into();
    let c = slot_block("self:c", "c", 3, "self", "newest");
    let mut h = MotionHarness::from_lower(CaptionRenderer::new_for_test().unwrap(), QuietTailProfile::P05, a.clone()).await;
    tokio::time::pause();
    h.scroll_admit(vec![a, b.clone()]);
    h.scroll_submit(true).await.unwrap();
    tokio::time::advance(Duration::from_millis(12)).await;
    h.owner.runtime.redraw_requested = true;
    h.scroll_submit(true).await.unwrap();
    let front = h.submitted_scroll();
    assert_ne!(front.shift.fract(), 0.);
    tokio::time::advance(Duration::from_millis(8)).await;
    h.owner.runtime.redraw_requested = true;
    h.owner.openvr.as_mut().unwrap().reject_next = true;
    assert!(matches!(h.scroll_submit(true).await, Err(RuntimeFailure::OpenVr(_))));
    assert_eq!(h.submitted_scroll(), front);
    b.readings.primary_readings = Some(station_guide());
    h.scroll_admit(vec![b.clone(), c.clone()]);
    h.scroll_submit(true).await.unwrap();
    let origin = front.shift + 401.;
    let speed = -6. * f64::from(Geometry::new(1.).pitch) * (12. / 130.) * (1. - 12. / 130.) / 130.;
    let remaining: f64 = 1. - 8. / 210.;
    let expected = remaining.powi(2) * (origin * (1. + 16. / 210.) + speed * 8.);
    assert!((h.submitted_scroll().shift - expected).abs() < 1e-6);
    h.scroll_admit(vec![c]);
    h.scroll_admit(vec![b]);
    h.scroll_submit(true).await.unwrap();
    assert_eq!(h.submitted_scroll().shift, 0.);
    h.settle_motion().await;
    assert_eq!(h.submitted_scroll().shift, 0.);
    tokio::time::resume();
    h.shutdown().await;
}

#[tokio::test]
async fn smooth_owner_cached_rehandoff_uses_only_the_current_successful_front() {
    let a = slot_block("self:a", "a", 1, "self", "first");
    let mut h = MotionHarness::with_initial(CaptionRenderer::new_for_test().unwrap(), QuietTailProfile::P05, a.clone()).await;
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

#[cfg(windows)]
#[tokio::test]
async fn windows_graphics_caption_motion_default_publishes_wide_tracks_expiry_and_clears_without_replay() {
    use windows::Win32::Graphics::Direct3D11::D3D11_TEXTURE2D_DESC;

    let motion = super::CaptionMotion::select(None, Some(90.));
    let renderer = CaptionRenderer::new_for_caption_output(None, Geometry::new(1.), motion.output).unwrap();
    renderer.enable_event_readiness().unwrap();
    let a = slot_block("self:a", "a", 1, "self", "Survivor");
    let b = slot_block("peer:b", "b", 2, "peer", "New arrival");
    let mut h = MotionHarness::with_seed(renderer, QuietTailProfile::default(), a.clone(), motion, true).await;
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    let front = &h.owner.runtime.retained_frame.as_ref().unwrap().frame;
    unsafe { front.d3d11_texture().unwrap().GetDesc(&mut desc) };
    assert_eq!([desc.Width, desc.Height], CaptionOutput::WideMax.size(Geometry::new(1.).height));
    assert_eq!(h.submitted_scroll().shift, 0.);
    assert!(h.owner.next_scroll_due().is_none());

    tokio::time::pause();
    h.scroll_admit(vec![b.clone(), a.clone()]);
    h.scroll_submit(false).await.unwrap();
    let start = h.submitted_scroll();
    assert!(start.shift > 0.);
    tokio::time::advance(Duration::from_millis(40)).await;
    h.owner.runtime.redraw_requested = true;
    h.scroll_submit(false).await.unwrap();
    let progress = h.submitted_scroll();
    assert_eq!(progress.source, start.source);
    assert!(progress.shift > 0. && progress.shift < start.shift);
    h.scroll_admit(vec![]);
    h.scroll_submit(false).await.unwrap();
    assert!(h.submitted_scroll().blank);
    assert!(h.owner.next_scroll_due().is_none());
    h.scroll_admit(vec![b.clone()]);
    h.scroll_submit(false).await.unwrap();
    let fresh = h.submitted_scroll();
    assert_eq!(fresh.shift, 0.);
    assert!(!fresh.blank);
    assert!(h.owner.next_scroll_due().is_none());
    tokio::time::resume();

    let expires_at_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() + 800;
    send_motion_socket(&mut h.ws, json!({
        "type":"snapshot", "payload":{"revision":5,"blocks":[b]}, "caption_expires_at_ms":[expires_at_ms]
    })).await;
    let BridgeIncoming::Snapshot(snapshot) = h.bridge.next_message().await.unwrap() else {
        panic!("missing expiry update");
    };
    tokio::time::pause();
    let expiry = snapshot.blocks[0].fade_deadline.unwrap();
    h.owner.runtime.apply_snapshot(snapshot);
    assert!(!h.owner.runtime.redraw_requested);
    let due = h.owner.next_scroll_due().unwrap();
    assert!(due > Instant::now() && due < expiry);
    tokio::time::advance(expiry - Instant::now()).await;
    h.owner.runtime.redraw_requested = true;
    h.scroll_submit(false).await.unwrap();
    assert!(h.submitted_scroll().blank);
    assert_eq!(h.owner.openvr.as_ref().unwrap().observed_overlay_visible(), Some(false));
    assert!(h.owner.next_scroll_due().is_none());
    h.scroll_admit(vec![b]);
    h.scroll_submit(false).await.unwrap();
    assert!(!h.submitted_scroll().blank);
    assert!(h.owner.next_scroll_due().is_none());
    tokio::time::resume();
    h.shutdown().await;
}

#[tokio::test]
async fn smooth_expiry_during_terminal_readiness_only_publishes_the_live_lower_turn() {
    let mut a = slot_block("self:a", "a", 1, "self", "expires first");
    let mut b = slot_block("peer:b", "b", 2, "peer", "survives");
    let mut h = MotionHarness::with_motion(
        CaptionRenderer::new_for_test().unwrap(), QuietTailProfile::default(),
        a.clone(), super::CaptionMotion::select(None, Some(90.)),
    ).await;
    tokio::time::pause();
    let ms = Duration::from_millis;
    let now = Instant::now();
    a.fade_deadline = Some(now + ms(115));
    b.fade_deadline = Some(now + ms(1000));
    h.scroll_admit(vec![b.clone(), a.clone()]);
    h.scroll_submit(false).await.unwrap();
    let lower = h.owner.runtime.caption_blocks()[1].slot_top_px;
    tokio::time::advance(ms(100)).await;
    h.owner.runtime.redraw_requested = true;
    let r = h.owner.renderer.as_ref().unwrap();
    let first = Arc::new(tokio::sync::Notify::new());
    let terminal = Arc::new(tokio::sync::Notify::new());
    r.set_test_readiness_started_notify_on_call(3, first.clone());
    r.set_test_readiness_pending_yields_on_call(3, usize::MAX);
    let cycle = h.owner.runtime.submit_frame_if_needed_with_timing(
        r, h.owner.openvr.as_mut().unwrap(), &mut h.bridge, &h.logger, true,
    );
    let delay = async {
        first.notified().await;
        tokio::time::advance(ms(8)).await;
        r.set_test_readiness_started_notify_on_call(4, terminal.clone());
        r.set_test_readiness_pending_yields_on_call(4, usize::MAX);
        r.set_test_readiness_pending_yields(0);
        terminal.notified().await;
        tokio::time::advance(ms(8)).await;
        r.set_test_readiness_pending_yields(0);
    };
    let outcome = tokio::time::timeout(ms(500), async { tokio::join!(cycle, delay).0 }).await.unwrap().unwrap();
    assert!(matches!(outcome, FrameCycleOutcome::Submitted));
    assert_eq!(h.owner.openvr.as_ref().unwrap().scroll_frames.len(), 3);
    let front = h.owner.runtime.retained_frame.as_ref().unwrap();
    assert_eq!(front.frame.layout().visible_blocks.len(), 1);
    assert_eq!(front.frame.layout().visible_blocks[0].id, b.id);
    assert_eq!(front.blocks[0].slot_top_px, lower);
    assert_eq!(h.submitted_scroll().shift, 0.);
    assert!(h.owner.next_scroll_due().unwrap() > now + ms(800));
    b.fade_deadline = Some(now + ms(600));
    h.scroll_admit(vec![a.clone(), b.clone()]);
    assert!(h.owner.next_scroll_due().unwrap() < now + ms(600));
    tokio::time::advance(ms(500)).await;
    b.primary_text = "already expired revision".into();
    h.scroll_admit(vec![a, b]);
    h.scroll_submit(false).await.unwrap();
    assert!(h.submitted_scroll().blank);
    assert!(h.owner.next_scroll_due().is_none());
    tokio::time::resume();
    h.shutdown().await;
}

#[cfg(windows)]
#[tokio::test]
async fn windows_graphics_smooth_cached_exception_crossing_expiry_rebuilds_before_submission() {
    let a = slot_block("self:a", "a", 1, "self", "resident");
    let mut b = slot_block("peer:b", "b", 2, "peer", &format!("A{}", "\u{301}".repeat(128)));
    b.primary_language = Some("en".into());
    let mut h = MotionHarness::with_motion(
        graphics_scroll_renderer(), QuietTailProfile::P05, a.clone(),
        super::CaptionMotion::select(None, Some(90.)),
    ).await;
    h.owner.runtime.configure_handoff_experiment(HandoffExperiment::CachedFrameRehandoff);
    tokio::time::pause();
    let expiry = Instant::now() + Duration::from_millis(12);
    b.fade_deadline = Some(expiry);
    h.scroll_admit(vec![a.clone(), b]);
    h.scroll_submit(false).await.unwrap();
    assert_eq!(h.owner.openvr.as_ref().unwrap().exceptional_submissions, 1);
    assert_eq!(h.owner.next_scroll_due(), Some(expiry));
    let renders = h.owner.runtime.presentation_diagnostics.render_count_for_test();
    h.owner.runtime.request_fresh_presentation_retry(FreshRetryChannel::Peer, 1);
    let r = h.owner.renderer.as_ref().unwrap();
    let started = Arc::new(tokio::sync::Notify::new());
    r.set_test_readiness_started_notify_on_call(3, started.clone());
    r.set_test_readiness_pending_yields_on_call(3, usize::MAX);
    let cycle = h.owner.runtime.submit_frame_if_needed_with_timing(
        r, h.owner.openvr.as_mut().unwrap(), &mut h.bridge, &h.logger, false,
    );
    let delay = async {
        started.notified().await;
        tokio::time::advance(expiry - Instant::now()).await;
        r.set_test_readiness_pending_yields(0);
    };
    assert!(matches!(tokio::join!(cycle, delay).0.unwrap(), FrameCycleOutcome::Submitted));
    assert_eq!(h.owner.runtime.presentation_diagnostics.render_count_for_test(), renders + 1);
    assert_eq!(h.owner.openvr.as_ref().unwrap().exceptional_submissions, 1);
    let front = h.owner.runtime.retained_frame.as_ref().unwrap();
    assert_eq!(front.frame.layout().visible_blocks.len(), 1);
    assert_eq!(front.frame.layout().visible_blocks[0].id, a.id);
    assert!(h.owner.next_scroll_due().is_none());
    tokio::time::resume();
    h.shutdown().await;
}

#[cfg(windows)]
#[tokio::test]
async fn windows_graphics_smooth_fitting_overlap_retires_upper_ink_without_dimming_or_moving_the_lower_turn() {
    fn pixels(h: &MotionHarness) -> Vec<u8> {
        let front = &h.owner.runtime.retained_frame.as_ref().unwrap().frame;
        h.owner.renderer.as_ref().unwrap().viewport_pixels_for_test(front)
    }
    let mut a = slot_block("peer:a", "a", 1, "peer",
        "C  日本語の長い字幕が二行に折り返されても、次の駅に着く前に一緒に地図を確認しましょう。");
    a.secondary_text = "请在下一站下车，然后一起看地图。".into();
    a.primary_language = Some("ja".into());
    a.secondary_language = Some("zh".into());
    let accent = "\u{301}".repeat(30);
    let mut b = slot_block("peer:b", "b", 2, "peer", &format!("A{accent} B{accent} C{accent}"));
    b.secondary_text = "새로운 문장이에요.".into();
    b.primary_language = Some("en".into());
    b.secondary_language = Some("ko".into());
    let mut h = MotionHarness::with_seed(
        graphics_scroll_renderer(), QuietTailProfile::default(), b.clone(),
        super::CaptionMotion::select(None, Some(90.)), true,
    ).await;
    let lower = pixels(&h);
    assert!(lower.iter().any(|&v| v != 0));
    h.scroll_admit(vec![]);
    h.scroll_submit(false).await.unwrap();
    h.scroll_admit(vec![a.clone()]);
    h.scroll_submit(false).await.unwrap();
    tokio::time::pause();
    let expiry = Instant::now() + Duration::from_millis(40);
    a.fade_deadline = Some(expiry);
    h.owner.runtime.apply_snapshot(OverlayPresentationSnapshot {
        revision: 4, blocks: vec![a, b], speaker_divider: true, ..Default::default()
    });
    h.scroll_submit(false).await.unwrap();
    let front = &h.owner.runtime.retained_frame.as_ref().unwrap().frame;
    assert!(!front.canonical_exception());
    assert!(front.turn_ink(0).unwrap().1 > front.turn_ink(1).unwrap().0);
    assert_eq!(h.owner.next_scroll_due(), Some(expiry));
    tokio::time::advance(expiry - Instant::now()).await;
    h.owner.runtime.redraw_requested = true;
    h.scroll_submit(false).await.unwrap();
    assert!(pixels(&h) == lower);
    assert!(h.owner.next_scroll_due().is_none());
    tokio::time::resume();
    h.shutdown().await;
}

#[tokio::test]
async fn smooth_first_join_and_departure_hold_the_surviving_slot_even_mid_push() {
    for (first, second) in [("self", "peer"), ("peer", "self")] {
        let a = slot_block("a", "a", 1, first, "First");
        let b = slot_block("b", "b", 2, second, "Second");
        let c = slot_block("c", "c", 3, first, "Third");
        let mut h = MotionHarness::with_motion(
            CaptionRenderer::new_for_test().unwrap(), QuietTailProfile::default(),
            a.clone(), super::CaptionMotion::select(None, Some(90.)),
        ).await;
        tokio::time::pause();
        let upper = h.owner.runtime.caption_blocks()[0].slot_top_px;
        assert_eq!(upper, Geometry::new(1.).top as f32 / crate::basic_scroll::SCALE);
        h.scroll_admit(vec![a.clone(), b.clone()]);
        h.scroll_submit(false).await.unwrap();
        assert_eq!(h.submitted_scroll().shift, 0.);
        assert_eq!(h.owner.runtime.caption_blocks()[0].slot_top_px, upper);
        let lower = h.owner.runtime.caption_blocks()[1].slot_top_px;
        assert!(lower > upper);
        tokio::time::advance(Duration::from_millis(150)).await;
        h.owner.runtime.apply_snapshot(OverlayPresentationSnapshot {
            revision: 3, blocks: vec![b.clone()], lower_slot: true, ..Default::default()
        });
        h.scroll_submit(false).await.unwrap();
        assert_eq!(h.owner.runtime.caption_blocks()[0].slot_top_px, lower);
        assert_eq!(h.submitted_scroll().shift, 0.);
        assert!(h.owner.next_scroll_due().is_none());
        h.scroll_admit(vec![b.clone(), c]);
        h.scroll_submit(false).await.unwrap();
        let start = h.submitted_scroll().shift;
        assert_eq!(start, f64::from(Geometry::new(1.).pitch));
        tokio::time::advance(Duration::from_millis(55)).await;
        h.scroll_admit(vec![b]);
        h.scroll_submit(false).await.unwrap();
        let middle = h.submitted_scroll().shift;
        assert!(middle > 0. && middle < start);
        tokio::time::advance(Duration::from_millis(90)).await;
        h.owner.runtime.redraw_requested = true;
        h.scroll_submit(false).await.unwrap();
        assert_eq!(h.submitted_scroll().shift, 0.);
        assert_eq!(h.owner.runtime.caption_blocks()[0].slot_top_px, upper);
        assert!(h.owner.next_scroll_due().is_none());
        tokio::time::resume();
        h.shutdown().await;
    }
}

#[cfg(windows)]
#[tokio::test]
async fn windows_graphics_smooth_pushes_bound_work_on_fast_headsets_without_outrunning_slow_ones() {
    for (hz, setting) in [(45., None), (72., Some("h2")), (90., None), (144., None)] {
        let motion = super::CaptionMotion::select(setting.map(std::ffi::OsStr::new), Some(hz));
        let renderer = CaptionRenderer::new_for_caption_output(None, Geometry::new(1.), motion.output).unwrap();
        let a = slot_block("self:a", "a", 1, "self", "First");
        let b = slot_block("peer:b", "b", 2, "peer", "Second");
        let mut h = MotionHarness::with_seed(
            renderer, QuietTailProfile::default(), a.clone(), motion, true,
        ).await;
        tokio::time::pause();
        h.scroll_admit(vec![a, b]);
        h.scroll_submit(false).await.unwrap();
        let start = Instant::now();
        let first = h.owner.next_scroll_due().unwrap();
        assert!(first - start >= Duration::from_secs_f64(1. / f64::from(hz)));
        let mut previous = h.submitted_scroll().shift;
        let mut frames = 1;
        while let Some(due) = h.owner.next_scroll_due() {
            tokio::time::advance(due - Instant::now()).await;
            h.owner.runtime.redraw_requested = true;
            h.scroll_submit(false).await.unwrap();
            let shift = h.submitted_scroll().shift;
            assert!(shift >= 0. && shift <= previous);
            previous = shift;
            frames += 1;
            assert!(frames <= 11, "{hz} Hz: excess work for one push");
        }
        assert_eq!(previous, 0.);
        assert!(Instant::now() - start <= Duration::from_millis(180));
        tokio::time::resume();
        h.shutdown().await;
    }
}

#[tokio::test]
async fn smooth_compatibility_confirms_both_channels_once_after_the_last_motion_frame() {
    let a = slot_block("self:a", "a", 1, "self", "First");
    let b = slot_block("peer:b", "b", 2, "peer", "Second");
    let mut h = MotionHarness::with_motion(
        CaptionRenderer::new_for_test().unwrap(),
        QuietTailProfile::P05,
        a.clone(),
        super::CaptionMotion::select(None, Some(90.)),
    ).await;
    h.collect("hydration");
    let changed = h.window("join", &[(0, json!({
        "revision": 2, "blocks": [a, b],
        "native_fresh_render_generations": {"self": 2, "peer": 1},
        "native_fresh_render_targets": {"self": "self:a", "peer": "peer:b"}
    }))], 600).await;
    let submissions: Vec<_> = changed["stages"].as_array().unwrap().iter()
        .filter(|stage| stage["stage"] == "submission_returned")
        .collect();
    let (confirmation, animation) = submissions.split_last().unwrap();
    let causes = |stage: &serde_json::Value, kind: &str| {
        stage["logical_causes"].as_array().unwrap().iter()
            .filter(|cause| cause["kind"] == kind).count()
    };
    assert!(animation.iter().any(|s| causes(s, "caption_motion") > 0));
    assert!(animation.iter().all(|s| causes(s, "native_fresh_retry") == 0));
    assert_eq!(causes(confirmation, "native_fresh_retry"), 2);
    assert_eq!(causes(confirmation, "caption_motion"), 0);
    let frames = &h.owner.openvr.as_ref().unwrap().scroll_frames;
    let [rest, repeat] = &frames[frames.len() - 2..] else { unreachable!() };
    assert_eq!((rest.shift, repeat.shift), (0., 0.));
    assert_eq!(rest.source, repeat.source);
    assert_ne!(rest.texture, repeat.texture);
    h.shutdown().await;
}

#[tokio::test]
async fn smooth_compatibility_waits_for_quiet_but_does_not_extend_the_deadline() {
    let a = slot_block("self:a", "a", 1, "self", "First");
    let b = slot_block("peer:b", "b", 2, "peer", "Second");
    let mut h = MotionHarness::with_motion(
        CaptionRenderer::new_for_test().unwrap(),
        QuietTailProfile::P05,
        a.clone(),
        super::CaptionMotion::select(Some(std::ffi::OsStr::new("h2")), Some(72.)),
    ).await;
    tokio::time::pause();
    let started = Instant::now();
    let update = |revision, blocks: Vec<OverlayPresentationBlock>| {
        serde_json::from_value::<OverlayPresentationSnapshot>(json!({
            "revision": revision, "blocks": blocks,
            "native_fresh_render_generations": {"self": 1},
            "native_fresh_render_targets": {"self": "self:a"}
        })).unwrap()
    };
    h.owner.runtime.apply_snapshot(update(2, vec![a.clone(), b]));
    h.owner.reconcile_fresh_schedules(&h.logger).await.unwrap();
    h.scroll_submit(false).await.unwrap();
    for _ in 0..16 {
        let Some(tick) = h.owner.next_scroll_due() else { break };
        tokio::time::advance(tick - Instant::now()).await;
        assert!(h.owner.due_fresh_channels(Instant::now()).is_empty());
        h.owner.runtime.redraw_requested = true;
        h.scroll_submit(false).await.unwrap();
    }
    let settled = Instant::now();
    assert_eq!(h.owner.next_fresh_due(), Some(settled + Duration::from_millis(100)));
    tokio::time::advance(Duration::from_millis(80)).await;
    h.owner.runtime.apply_snapshot(update(3, vec![a, slot_block("peer:c", "c", 3, "peer", "New")]));
    h.owner.reconcile_fresh_schedules(&h.logger).await.unwrap();
    h.scroll_submit(false).await.unwrap();
    tokio::time::advance(Duration::from_millis(120)).await;
    assert!(h.owner.due_fresh_channels(Instant::now()).is_empty());
    tokio::time::advance((started + super::NATIVE_FRESH_RETRY_DEADLINE
        + Duration::from_millis(1)) - Instant::now()).await;
    let channels = h.owner.due_fresh_channels(Instant::now());
    assert_eq!(channels, [FreshRetryChannel::SelfChannel]);
    let prior = h.submitted_scroll();
    assert!(matches!(
        h.owner.run_due_fresh_attempt(channels, &mut h.bridge, &h.logger).await.unwrap(),
        FrameCycleOutcome::NoWork
    ));
    assert_eq!(h.submitted_scroll(), prior);
    assert!(h.owner.next_fresh_due().is_none());
    assert!(h.owner.readiness_no_progress_deadline.is_none());
    tokio::time::resume();
    h.shutdown().await;
}

#[tokio::test]
async fn smooth_compatibility_single_caption_and_clear_do_not_start_a_retry_loop() {
    let a = slot_block("self:a", "a", 1, "self", "First");
    let mut h = MotionHarness::with_motion(
        CaptionRenderer::new_for_test().unwrap(),
        QuietTailProfile::P05,
        a.clone(),
        super::CaptionMotion::select(None, Some(90.)),
    ).await;
    h.collect("hydration");
    let update = |revision, text: &str| json!({
        "revision": revision, "blocks": [slot_block("self:a", "a", 1, "self", text)],
        "native_fresh_render_generations": {"self": revision},
        "native_fresh_render_targets": {"self": "self:a"}
    });
    let settled = h.window("single", &[(0, update(2, "Translation"))], 600).await;
    assert_eq!(settled["submissions"], 2);
    assert_eq!(settled["motion_submissions"], 0);
    let cleared = h.window("clear", &[
        (0, update(3, "Remove this")),
        (30, json!({"revision": 4, "blocks": []})),
    ], 300).await;
    assert_eq!(cleared["submissions"], 2);
    assert!(h.submitted_scroll().blank);
    h.shutdown().await;
}

#[tokio::test]
async fn scroll_owner_schedules_only_active_images_without_renewing_retry_episodes() {
    for profile in [QuietTailProfile::default(), QuietTailProfile::P05] {
        let a = slot_block("self:a", "a", 1, "self", "steady survivor");
        let b = slot_block("peer:b", "b", 2, "peer", "arrival");
        let mut h = MotionHarness::from_lower(CaptionRenderer::new_for_test().unwrap(), profile, a.clone()).await;
        let hydration = h.collect("hydration");
        assert_eq!(hydration["submissions"], 1);
        assert_eq!(hydration["motion_submissions"], 0);
        let changed = h.window("motion", &[(0, json!({"revision":2,"blocks":[a,b],"native_fresh_render_generations":{"peer":1},"native_fresh_render_targets":{"peer":"peer:b"}}))], 660).await;
        let frames = &h.owner.openvr.as_ref().unwrap().scroll_frames[1..];
        assert_eq!(frames[0].shift, f64::from(Geometry::new(1.).pitch));
        assert_eq!(frames.last().unwrap().shift, 0.);
        assert!(frames.windows(2).all(|w| w[0].source == w[1].source && w[0].texture != w[1].texture && w[0].shift >= w[1].shift));
        let motion = changed["motion_submissions"].as_u64().unwrap();
        assert!((3..=16).contains(&motion));
        assert_eq!(changed["render_returns"], changed["submissions"]);
        assert_eq!(changed["readiness_observations"], changed["submissions"]);
        let audit = h.owner.fresh_retry_audit_for_test();
        let confirmations = changed["stages"].as_array().unwrap().iter()
            .filter(|s| s["stage"] == "submission_returned")
            .filter(|s| s["logical_causes"].as_array().unwrap().iter()
                .any(|cause| cause["kind"] == "native_fresh_retry"))
            .count();
        assert_eq!(confirmations, usize::from(profile == QuietTailProfile::P05));
        assert_eq!(changed["submissions"], 1 + motion + confirmations as u64);
        let quiet = h.window("idle", &[], 85).await;
        assert_eq!((quiet["submissions"].as_u64(), quiet["render_returns"].as_u64()), (Some(0), Some(0)));
        assert_eq!(h.owner.fresh_retry_audit_for_test(), audit);
        h.shutdown().await;
    }
}

#[cfg(windows)]
#[tokio::test]
async fn windows_graphics_smooth_owner_recalibrates_at_rest_then_shutdown_preempts_active_pixels() {
    let a = slot_block("self:a", "a", 1, "self", "resident");
    let b = slot_block("peer:b", "b", 2, "peer", "incoming");
    let mut h = MotionHarness::from_lower(graphics_scroll_renderer(), QuietTailProfile::default(), a.clone()).await;
    h.scroll_admit(vec![a.clone(), b.clone()]);
    h.scroll_submit(true).await.unwrap();
    assert_ne!(h.submitted_scroll().shift, 0.);
    let large = OverlayPresentationCalibration { text_scale: 1.2, ..Default::default() };
    h.owner.runtime.apply_snapshot(OverlayPresentationSnapshot {
        revision: 3, blocks: vec![a, b.clone()], calibration: large.clone(), ..Default::default()
    });
    h.scroll_submit(true).await.unwrap();
    assert_eq!(h.submitted_scroll().shift, 0.);
    assert_eq!(h.owner.runtime.retained_frame.as_ref().unwrap().frame.height(), Geometry::new(1.2).height);
    assert!(h.owner.next_scroll_due().is_none());
    h.owner.runtime.apply_snapshot(OverlayPresentationSnapshot {
        revision: 4, blocks: vec![b, slot_block("self:c", "c", 3, "self", "next")],
        calibration: large, ..Default::default()
    });
    h.scroll_submit(true).await.unwrap();
    let front = h.submitted_scroll();
    assert!(front.shift > 0.);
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
async fn smooth_owner_clear_preempts_the_terminal_recomposition_gate() {
    let a = slot_block("self:a", "a", 1, "self", "resident");
    let mut b = slot_block("peer:b", "b", 2, "peer", "moving");
    let mut h = MotionHarness::from_lower(CaptionRenderer::new_for_test().unwrap(), QuietTailProfile::default(), a.clone()).await;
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
async fn smooth_owner_rest_pixels_serviced_at_deadline_do_not_submit_twice() {
    let a = slot_block("self:a", "a", 1, "self", "resident");
    let mut h = MotionHarness::from_lower(CaptionRenderer::new_for_test().unwrap(), QuietTailProfile::default(), a.clone()).await;
    h.scroll_admit(vec![a]);
    h.scroll_submit(true).await.unwrap();
    assert_ne!(h.submitted_scroll().shift, 0.);
    let deadline = h.owner.runtime.scroll.as_ref().unwrap().deadline().unwrap();
    tokio::time::pause();
    tokio::time::advance(deadline - Instant::now()).await;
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
