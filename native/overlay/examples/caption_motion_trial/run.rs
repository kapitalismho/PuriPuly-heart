use super::*;
use oracle::{Motion, Observation, Witness};
use puripuly_heart_overlay::{RenderedFrame, ScrollSource};
use std::rc::Rc;

pub(super) struct Front {
    pub frame: RenderedFrame,
    pub sample: Instant,
    source: ScrollSource,
    motion: Motion,
    observed: Option<Rc<Observation>>,
}
impl Front {
    fn labels(&self, turn: Turn, include_primary: bool) -> Result<Value> {
        let blocks = &self.frame.layout().visible_blocks;
        let block = blocks
            .iter()
            .find(|b| b.id == turn.id)
            .ok_or("missing caption card")?;
        if self.frame.sampled_shift() != 0. || (include_primary && blocks.len() != 1) {
            return Err("instruction was not displayed in its settled caption slot".into());
        }
        let mut rows = Vec::with_capacity(2);
        if include_primary {
            let [primary] = &block.primary_lines[..] else {
                return Err("case title is not a single visible line".into());
            };
            rows.push(("primary", turn.main, primary));
        }
        rows.push((
            "secondary",
            turn.secondary,
            block
                .secondary_line
                .as_ref()
                .ok_or("missing caption instruction")?,
        ));
        let bounds = |line: &puripuly_heart_overlay::CaptionLineLayout| {
            let b = line.visual_bounds;
            [
                (b.left_px * 0.75).floor() as i32,
                (b.top_px * 0.75).floor() as i32,
                (b.right_px * 0.75).ceil() as i32,
                (b.bottom_px * 0.75).ceil() as i32,
            ]
        };
        let mut labels = Vec::with_capacity(rows.len());
        for (role, text, line) in rows {
            let [l, t, r, b] = bounds(line);
            if line.text != text
                || text.is_empty()
                || l < 0
                || t < 0
                || l >= r
                || t >= b
                || r > WIDTH as i32
                || b > self.frame.height() as i32
            {
                return Err(format!("unreadable or truncated {role} instruction: {text}").into());
            }
            for other in blocks.iter().flat_map(|v| {
                v.primary_lines
                    .iter()
                    .chain(v.secondary_line.iter())
                    .chain(&v.reading_lines)
            }) {
                let [ll, tt, rr, bb] = bounds(other);
                if !std::ptr::eq(line, other) && l < rr && ll < r && t < bb && tt < b {
                    return Err(
                        format!("instruction evidence overlaps another line: {text}").into(),
                    );
                }
            }
            let ink = self.observed.as_ref().map(|o| {
                (t..b)
                    .map(|y| {
                        let row = y as usize * graphics::STRIDE;
                        o.pixels[row + l as usize * 4..row + r as usize * 4]
                            .chunks_exact(4)
                            .filter(|p| p[3] != 0)
                            .count()
                    })
                    .sum::<usize>()
            });
            if ink == Some(0) {
                return Err(format!("no submitted pixels for {role} instruction: {text}").into());
            }
            labels.push(
                json!({"block_id":turn.id,"role":role,"text":text,"bbox":[l,t,r,b],"ink":ink}),
            );
        }
        Ok(json!(labels))
    }
}
#[derive(Clone, Copy)]
pub(super) struct Publication {
    name: &'static str,
    generation: u64,
    nominal_ms: u64,
    at: Instant,
}
pub(super) struct Run<'a> {
    opt: &'a Options,
    pub gpu: Gpu,
    live: &'a mut Option<Live>,
    pub scene: ScrollScene,
    turns: Vec<Turn>,
    period: Duration,
    pub stop: ReadinessCancellation,
    pub front: Option<Front>,
    pub trace: Vec<Value>,
    pub milestones: Vec<Value>,
    pub cue: Value,
    pub publications: Vec<Publication>,
    pub epoch: Instant,
    #[cfg(test)]
    pub semantic_delay: Option<u64>,
    #[cfg(test)]
    pub last_pose_submit_delay: Option<Duration>,
}
impl<'a> Run<'a> {
    pub fn new(
        opt: &'a Options,
        gpu: Gpu,
        live: &'a mut Option<Live>,
        period: Duration,
        stop: ReadinessCancellation,
    ) -> Self {
        #[cfg(test)]
        let semantic_delay = None;
        Self {
            opt,
            gpu,
            live,
            scene: Default::default(),
            turns: vec![],
            period,
            stop,
            front: None,
            trace: vec![],
            milestones: vec![],
            cue: Value::Null,
            publications: vec![],
            epoch: Instant::now(),
            #[cfg(test)]
            semantic_delay,
            #[cfg(test)]
            last_pose_submit_delay: None,
        }
    }
    fn clock(&self, logical: Instant) -> Instant {
        if self.opt.live {
            Instant::now()
        } else {
            logical
        }
    }
    fn ms(&self, at: Instant) -> f64 {
        (at - self.epoch).as_secs_f64() * 1000.
    }
    fn record(&self, kind: &str, f: &RenderedFrame, sample: Instant, now: Instant) -> Value {
        json!({"event_kind":kind,"source_generation":f.source_generation().unwrap(),"frame_id":f.pose_serial().unwrap(),"output_index":f.output_index().unwrap(),"sampled_shift_px":f.sampled_shift(),"pose_sample_ms":self.ms(sample),"ms":self.ms(now)})
    }
    async fn publish(
        &mut self,
        source: &ScrollSource,
        mut candidate: ScrollScene,
        motion: Motion,
        input: Option<Instant>,
        logical: Instant,
    ) -> Result<Instant> {
        let deadline = candidate.deadline();
        let mut semantic = input.is_some();
        loop {
            if self.stop.is_cancelled() {
                return Err("stop requested".into());
            }
            let sample = self.clock(logical);
            candidate.sample(sample, self.period);
            let f = self
                .gpu
                .renderer
                .compose_scroll_pose(source, candidate.shift)?;
            #[cfg(test)]
            if semantic {
                if let Some(delay) = self.semantic_delay.take() {
                    scheduler_tests::barrier(&self.gpu, delay, None);
                }
            }
            if !semantic {
                self.gpu.counts.pose_draws += 1;
            }
            self.trace
                .push(self.record("composition", &f, sample, self.clock(logical)));
            self.gpu.ready(semantic, &self.stop).await?;
            let ready = self.clock(logical);
            self.trace.push(self.record("ready", &f, sample, ready));
            if !self.gpu.renderer.scroll_frame_is_pending(&f) {
                return Err("retired draw at readiness".into());
            }
            if f.sampled_shift() != 0. && deadline.is_some_and(|end| ready >= end) {
                self.trace
                    .push(self.record("discarded_overdue", &f, sample, ready));
                semantic = false;
                continue;
            }
            if let Some(l) = self.live.as_mut() {
                l.text.submit_frame(&f)?;
                self.gpu.counts.openvr_submits += 1;
            } else {
                #[cfg(test)]
                if let Some(delay) = self.last_pose_submit_delay {
                    if input.is_none()
                        && f.sampled_shift() != 0.
                        && deadline.is_some_and(|end| ready < end && ready + delay > end)
                    {
                        self.last_pose_submit_delay = None;
                        tokio::time::advance(delay).await;
                    }
                }
                self.gpu.counts.controlled_publications += 1;
            }
            let at = self.clock(logical);
            self.gpu.renderer.commit_scroll_frame(&f);
            let follows_title = self.turns.first().is_some_and(|t| t.id == "cue");
            if follows_title {
                let previous = self.gpu.pool_binding(&self.front.as_ref().unwrap().frame)?;
                let current = self.gpu.pool_binding(&f)?;
                if previous["texture_id"] == current["texture_id"] {
                    return Err("first case publication reused the displayed title output as its back buffer".into());
                }
            }
            candidate.published(at, self.period);
            if input.is_none() {
                self.gpu.counts.pose_publications += 1;
            }
            let mut event = self.record(
                if input.is_some() {
                    "publication"
                } else {
                    "pose_publication"
                },
                &f,
                sample,
                at,
            );
            event["phase_shift"] = json!(f.sampled_shift());
            event["publication_succeeded"] = json!(f.source_generation());
            event["input_ms"] = json!(input.map(|i| self.ms(i)));
            event["phase_origin_ms"] = json!(candidate.started.map(|t| self.ms(t)));
            event["terminal_deadline_ms"] = json!(deadline
                .filter(|d| sample >= *d && candidate.started.is_none())
                .map(|d| self.ms(d)));
            let observed = if self.gpu.capturing() {
                let column = if input.is_some() {
                    Rc::new(self.gpu.capture_column(source)?)
                } else {
                    self.front
                        .as_ref()
                        .unwrap()
                        .observed
                        .as_ref()
                        .unwrap()
                        .column
                        .clone()
                };
                let pixels = self.gpu.pixels(&f)?;
                let expected = motion.sample(sample);
                let mut validation = self.gpu.validate(&f, &column, expected, &pixels)?;
                if (f.sampled_shift() - expected).abs() > 1e-7 {
                    return Err("returned frame tag disagrees with independent pose".into());
                }
                validation["source_oracle"]["pose_sample_ms"] = json!(self.ms(sample));
                event["source_oracle"] = validation["source_oracle"].clone();
                Some(Rc::new(Observation {
                    column,
                    pixels,
                    validation,
                }))
            } else {
                None
            };
            self.trace.push(event);
            self.front = Some(Front {
                frame: f,
                sample,
                source: source.clone(),
                motion: motion.published(at),
                observed,
            });
            self.scene = candidate;
            if self.live.is_some() {
                self.gpu.renderer.flush_submitted_frame();
            }
            if input.is_some() || self.gpu.counts.pose_draws == 1 {
                let stage = if follows_title {
                    "first_case_submit"
                } else {
                    "after_submit"
                };
                self.gpu
                    .ledger(self.front.as_ref().map(|f| &f.frame), stage)?;
            }
            return Ok(at);
        }
    }
    pub async fn input(&mut self, turns: &[Turn], now: Instant) -> Result<(Instant, Value)> {
        let g = self.gpu.geometry;
        let blocks = graphics::blocks(turns, g);
        let mut candidate = self.scene.prepare(&blocks, g, self.gpu.scroll);
        let source = self.gpu.prepare(
            blocks,
            matches!(self.opt.id.as_str(), "divider" | "readings") && turns.len() == 2,
        )?;
        if source.canonical_exception() {
            candidate.settle_canonical();
        }
        let mut handoff = Value::Null;
        let mut comparison = None;
        let mut motion = Motion::Still;
        if let Some(old) = &self.front {
            if let Some((new_i, old_i, t)) = turns.iter().enumerate().find_map(|(i, t)| {
                self.turns
                    .iter()
                    .position(|old| old.id == t.id && old.peer == t.peer)
                    .map(|j| (i, j, t))
            }) {
                let old_anchor = oracle::anchor(g, self.gpu.scale, &self.turns, old_i);
                let new_anchor = oracle::anchor(g, self.gpu.scale, turns, new_i);
                let from = old_anchor as f64 + old.frame.sampled_shift();
                let to = new_anchor as f64 + candidate.shift;
                handoff = json!({"id":t.id,"old_anchor":old_anchor,"new_anchor":new_anchor,"prior_frame_id":old.frame.pose_serial(),"prior_shift_px":old.frame.sampled_shift(),"prior_pose_rows":from,"prepared_pose_rows":to,"canonical_cut":source.canonical_exception()});
                if self.gpu.scroll && !source.canonical_exception() {
                    motion = if old_anchor == new_anchor {
                        old.motion
                    } else {
                        Motion::Start(from - new_anchor as f64)
                    };
                }
                let expiry = self.turns.len() == 2 && turns.len() == 1;
                if self.gpu.scroll
                    && !source.canonical_exception()
                    && (old_anchor != new_anchor || expiry)
                {
                    if (from - to).abs() > 1e-7 {
                        return Err(format!("survivor discontinuity: {from} vs {to}").into());
                    }
                    let previous = Turn {
                        lower_slot: t.lower_slot,
                        ..self.turns[old_i]
                    };
                    if let Some(observed) = old.observed.as_ref().filter(|_| previous == *t) {
                        // These source and submitted bytes were captured before prepare could
                        // overwrite the single mutable column; no extra producer images.
                        comparison = Some((
                            observed.clone(),
                            old.source.clone(),
                            old.frame.pose_serial().unwrap(),
                            old.frame.sampled_shift(),
                            old_i,
                            new_i,
                            new_anchor - old_anchor,
                        ));
                    }
                }
            }
        }
        self.trace.push(json!({"event_kind":"semantic_prepare","prepared_generation":source.generation(),"ms":self.ms(self.clock(now)),"prior_frame_id":self.front.as_ref().and_then(|f|f.frame.pose_serial()),"canonical_exception":source.canonical_exception()}));
        let at = self
            .publish(&source, candidate, motion, Some(now), now)
            .await?;
        oracle::check_layout(
            g,
            self.gpu.scale,
            &self.turns,
            turns,
            &self.front.as_ref().unwrap().frame.layout().visible_blocks,
        )?;
        self.turns.clear();
        self.turns.extend_from_slice(turns);
        if let Some(l) = self.live.as_mut() {
            l.text.set_overlay_visible(!turns.is_empty())?;
        }
        if let Some((before, prior, frame_id, shift, i, j, delta)) = comparison {
            let front = self.front.as_ref().unwrap();
            let current = front.observed.as_ref().unwrap();
            let witness = oracle::handoff(
                Witness {
                    image: &before,
                    shift,
                    ink: prior.turn_ink(i).unwrap(),
                    other: prior.turn_ink(1 - i),
                    direct: prior.canonical_exception(),
                    frame_id,
                },
                Witness {
                    image: current,
                    shift: motion.sample(front.sample),
                    ink: source.turn_ink(j).unwrap(),
                    other: source.turn_ink(1 - j),
                    direct: false,
                    frame_id: front.frame.pose_serial().unwrap(),
                },
                delta,
                prior.layout().speaker_divider.is_some()
                    || source.layout().speaker_divider.is_some(),
            )?;
            handoff
                .as_object_mut()
                .unwrap()
                .extend(witness.as_object().unwrap().clone());
            if witness["changed_pixels"].as_u64().is_some_and(|n| n > 0)
                && !self.opt.out.as_os_str().is_empty()
            {
                for (label, o) in [("before", before.as_ref()), ("after", current.as_ref())] {
                    let path = self
                        .opt
                        .out
                        .join(format!("handoff-{}-{label}", source.generation()));
                    std::fs::write(path.with_extension("bgra"), &o.pixels)?;
                    std::fs::write(path.with_extension("source.bgra"), &o.column.pixels)?;
                }
            }
            if witness.get("visible_handoff").is_some() {
                handoff["same_pose_rows"] = handoff["prior_pose_rows"].clone();
            }
        }
        Ok((at, handoff))
    }
    pub async fn tick(&mut self, now: Instant) -> Result<()> {
        if self.scene.next_due.is_some_and(|t| t <= now) {
            let src = self.front.as_ref().unwrap().source.clone();
            let motion = self.front.as_ref().unwrap().motion;
            self.publish(&src, self.scene.clone(), motion, None, now)
                .await?;
        }
        Ok(())
    }
    fn observe(&mut self, name: &str) -> Result<Value> {
        if let Some(l) = self.live.as_mut() {
            // Runtime geometry is measured only at settled landmarks, never on motion frames.
            if self.scene.started.is_none() && !self.turns.is_empty() {
                l.check_geometry(&self.gpu)?;
            }
            return Ok(
                json!({"boundary":"returned OpenVR submission; no GPU readback or headset observation"}),
            );
        }
        let front = self.front.as_ref().unwrap();
        if let Some(obs) = &front.observed {
            let file = format!("{name}.png");
            let compact = format!("{name}.compact.png");
            graphics::save_pixels(
                &self.opt.out.join(&file),
                &obs.pixels,
                WIDTH,
                self.gpu.geometry.height,
                graphics::STRIDE,
            )?;
            self.gpu.verify_output(
                &front.frame,
                &obs.pixels,
                Some(&self.opt.out.join(&compact)),
            )?;
            let mut v = obs.validation.clone();
            v["png"] = json!(file);
            v["submitted_png"] = json!(compact);
            Ok(v)
        } else {
            Ok(Value::Null)
        }
    }
    fn title(&self) -> Turn {
        let id = CASES.iter().find(|c| c.0 == self.opt.id).unwrap().0;
        let label = if self.opt.variant == "scroll" {
            "SCROLL | Basic scroll 220 ms"
        } else {
            "OFF | no motion"
        };
        Turn {
            id: "cue",
            main: id,
            secondary: label,
            languages: ["en", "en"],
            peer: false,
            lower_slot: false,
            readings: None,
        }
    }
    pub async fn play_cue(&mut self) -> Result<()> {
        let turn = self.title();
        self.input(&[turn], self.epoch).await?;
        let obs = self.observe("cue")?;
        let front = self.front.as_ref().unwrap();
        self.gpu.ledger(Some(&front.frame), "cue_front")?;
        let pool = self.gpu.pool_binding(&front.frame)?;
        let labels = front.labels(turn, true)?;
        self.cue = json!({"producer":"shared case renderer and viewport output pool","case_label":turn.main,"variant_label":turn.secondary,"live_hold_ms":2000,"labels":labels,"pool":pool,"validation":obs,"layout":graphics::layout(&front.frame),"publication_trace":std::mem::take(&mut self.trace),"counters":std::mem::take(&mut self.gpu.counts),"allocations":self.gpu.allocations});
        if self.opt.live {
            let end = Instant::now() + Duration::from_secs(2);
            while Instant::now() < end {
                if self.stop.is_cancelled() {
                    return Err("stop requested".into());
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
        self.opt.event(
            "milestone",
            json!({"name":"cue_complete","outside_case_timing":true}),
        )
    }
    pub async fn step(&mut self, step: &Step, logical: &mut Instant) -> Result<()> {
        let anchor = match step.after_publication {
            Some(name) => *self
                .publications
                .iter()
                .rev()
                .find(|p| p.name == name)
                .ok_or("missing successful schedule anchor")?,
            None => Publication {
                name: "",
                generation: 0,
                nominal_ms: 0,
                at: self.epoch,
            },
        };
        let offset = step
            .ms
            .checked_sub(anchor.nominal_ms)
            .ok_or("invalid schedule offset")?;
        let due = anchor.at + Duration::from_millis(offset);
        let terminal_observation = step.input.is_none() && offset >= DURATION;
        let arrival = loop {
            if self.stop.is_cancelled() {
                return Err("stop requested".into());
            }
            let now = self.clock(*logical);
            // A new composition preempts unsubmitted old pixels. Observations instead service a due terminal draw first.
            if now >= due && step.input.is_some() {
                break now;
            }
            self.tick(now).await?;
            let now = self.clock(now);
            if now >= due {
                if terminal_observation && self.scene.deadline().is_some_and(|end| end <= now) {
                    self.tick(now).await?;
                    break self.clock(now);
                }
                break now;
            }
            let next = self.scene.next_due.map_or(due, |t| t.min(due));
            if self.opt.live {
                tokio::time::sleep_until(next.min(now + Duration::from_millis(25))).await;
            } else {
                *logical = next;
            }
        };
        let handoff = if let Some(turns) = &step.input {
            let (at, pose) = self.input(turns, arrival).await?;
            self.publications.push(Publication {
                name: step.name,
                generation: self
                    .front
                    .as_ref()
                    .unwrap()
                    .frame
                    .source_generation()
                    .unwrap(),
                nominal_ms: step.ms,
                at,
            });
            pose
        } else {
            if terminal_observation
                && (self.scene.next_due.is_some()
                    || self.front.as_ref().unwrap().frame.sampled_shift() != 0.)
            {
                return Err(
                    format!("{} observed before terminal viewport submission", step.name).into(),
                );
            }
            Value::Null
        };
        if self.opt.id == "readings" {
            let front = self.front.as_ref().unwrap();
            let layout = front.frame.layout();
            if self.turns.is_empty()
                && front
                    .observed
                    .as_ref()
                    .is_some_and(|o| o.pixels.iter().any(|&b| b != 0))
            {
                return Err("reading clear retained caption or cue pixels".into());
            }
            if step.input.is_none() {
                oracle::check_layout(
                    self.gpu.geometry,
                    self.gpu.scale,
                    &self.turns,
                    &self.turns,
                    &layout.visible_blocks,
                )?;
            }
            reading_expect::milestone(step.name, &self.turns, &layout.visible_blocks)?;
        }
        let validation = self.observe(step.name)?;
        let elapsed = self.ms(self.clock(arrival));
        let front = self.front.as_ref().unwrap();
        let f = &front.frame;
        let ink_policy = json!({"required_rows":f.required_ink_rows(),"capacity_rows":self.gpu.geometry.ink_rows(),"canonical_exception":f.canonical_exception(),"turn_ink":[f.turn_ink(0),f.turn_ink(1)],"column_ink":f.column_ink()});
        self.milestones.push(json!({"name":step.name,"ms":elapsed,"scheduled_ms":step.ms,"due_ms":self.ms(due),"anchor_generation":anchor.generation,"next_due_ms":self.scene.next_due.map(|t|self.ms(t)),"shift_px":self.scene.shift,"phase_origin_ms":self.scene.started.map(|t|self.ms(t)),"slots":self.turns,"layout":graphics::layout(f),"published_generation":f.source_generation(),"published_frame_id":f.pose_serial(),"published_pose_sample_ms":self.ms(front.sample),"published_shift_px":f.sampled_shift(),"output_index":f.output_index(),"survivor":handoff,"ink_policy":ink_policy,"validation":validation,"counts":self.gpu.counts}));
        if matches!(
            step.name,
            "cue-direction" | "cue-late" | "cue-priority" | "cue-removal"
        ) {
            let removal = step.name == "cue-removal";
            let turn = self.turns[usize::from(removal)];
            self.milestones.last_mut().unwrap()["labels"] = front.labels(turn, !removal)?;
        }
        self.opt.event("milestone",json!({"name":step.name,"ms":elapsed,"shift_px":f.sampled_shift(),"source_generation":f.source_generation()}))
    }
    pub async fn play(&mut self, steps: &[Step]) -> Result<()> {
        self.epoch = Instant::now();
        let mut clock = self.epoch;
        for step in steps {
            self.step(step, &mut clock).await?;
        }
        if self.scene.next_due.is_some() || self.front.as_ref().unwrap().frame.sampled_shift() != 0.
        {
            return Err("case ended without successful terminal image".into());
        }
        Ok(())
    }
}

#[cfg(test)]
#[tokio::test]
async fn shared_title_pool_rejects_missing_variant_and_instruction_pixels() -> Result<()> {
    let opt = Options {
        id: "readings".into(),
        variant: "scroll".into(),
        out: PathBuf::new(),
        live: false,
    };
    let mut sink = None;
    let mut run = Run::new(
        &opt,
        Gpu::new(None, 1., true, true)?,
        &mut sink,
        Duration::from_secs_f64(1. / 90.),
        ReadinessCancellation::default(),
    );
    let direction = steps("readings").remove(0).input.unwrap()[0];
    for t in [run.title(), direction] {
        run.input(&[t], run.epoch).await?;
        let front = run.front.as_mut().unwrap();
        let labels = front.labels(t, true)?;
        let b = &labels[1]["bbox"];
        let [x0, y0, x1, y1] = [0, 1, 2, 3].map(|i: usize| b[i].as_u64().unwrap() as usize);
        let before = &mut Rc::get_mut(front.observed.as_mut().unwrap())
            .unwrap()
            .pixels;
        for row in before.chunks_exact_mut(graphics::STRIDE).take(y1).skip(y0) {
            row[4 * x0..4 * x1].fill(0);
        }
        assert!(before.chunks_exact(4).any(|p| p[3] != 0));
        let reason = front.labels(t, true).unwrap_err().to_string();
        assert!(reason.contains(t.secondary), "{reason}");
    }
    let stages = run.gpu.allocations["snapshots"].as_array().unwrap();
    let first = stages
        .iter()
        .find(|s| s["stage"] == "first_case_submit")
        .unwrap();
    let prev = stages
        .iter()
        .find(|s| s["stage"] == "after_submit")
        .unwrap();
    let id = prev["images"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["name"] == "submitted_front")
        .unwrap()["id"]
        .as_str()
        .unwrap();
    assert!(first["images"]
        .as_array()
        .unwrap()
        .iter()
        .any(|i| i["name"] == "compact_alternate" && i["id"] == id));
    Ok(())
}

#[cfg(test)]
#[tokio::test]
async fn odd_height_output_preserves_partial_rows_in_motion_and_clear() -> Result<()> {
    let scale = (1001..1200)
        .map(|n| n as f32 / 1000.)
        .find(|&s| puripuly_heart_overlay::basic_scroll::Geometry::new(s).height % 2 == 1)
        .ok_or("expected custom odd viewport height")?;
    let mut gpu = Gpu::new(None, scale, true, true)?;
    let g = gpu.geometry;
    let turns = steps("large").remove(0).input.unwrap();
    let stop = ReadinessCancellation::default();
    for clear in [false, true] {
        let blocks = if clear {
            vec![]
        } else {
            graphics::blocks(&turns, g)
        };
        let source = gpu.prepare(blocks, false)?;
        let (top, bottom) = source.column_ink();
        let shifts: &[f64] = if clear {
            &[0.]
        } else {
            &[
                -f64::from(top) - 40.25,
                0.,
                f64::from(g.height) - f64::from(bottom) + 40.25,
            ]
        };
        for &shift in shifts {
            let f = gpu.renderer.compose_scroll_pose(&source, shift)?;
            gpu.ready(false, &stop).await?;
            gpu.renderer.commit_scroll_frame(&f);
            let pixels = gpu.pixels(&f)?;
            assert_eq!(pixels.iter().all(|&v| v == 0), clear);
            assert_eq!(
                gpu.verify_output(&f, &pixels, None)?,
                (graphics::STRIDE / 2) * g.height.div_ceil(2) as usize
            );
        }
    }
    Ok(())
}
