use super::*;
use oracle::{Motion, Observation, Witness};
use puripuly_heart_overlay::{RenderedFrame, ScrollSource};
use std::rc::Rc;
use windows::Win32::Graphics::Direct3D11::ID3D11Texture2D;

pub(super) struct Front {
    pub frame: RenderedFrame,
    pub sample: Instant,
    source: ScrollSource,
    motion: Motion,
    observed: Option<Rc<Observation>>,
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
    pub held_cue: Option<ID3D11Texture2D>,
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
            held_cue: None,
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
            let cue = self.held_cue.take();
            if self.live.is_some() {
                self.gpu.renderer.flush_submitted_frame();
            }
            // Retain only the cue's last submitted image, not its renderer, until replaced.
            if cue.is_some() {
                self.gpu.ledger(
                    self.front.as_ref().map(|f| &f.frame),
                    cue.as_ref(),
                    "first_case_submit_with_cue",
                )?;
            }
            drop(cue);
            if input.is_some() || self.gpu.counts.pose_draws == 1 {
                self.gpu
                    .ledger(self.front.as_ref().map(|f| &f.frame), None, "after_submit")?;
            }
            return Ok(at);
        }
    }
    pub async fn input(&mut self, turns: &[Turn], now: Instant) -> Result<(Instant, Value)> {
        let g = self.gpu.geometry;
        let blocks = graphics::blocks(turns, g);
        let mut candidate = self.scene.prepare(&blocks, g, self.gpu.scroll);
        let source = self
            .gpu
            .prepare(blocks, matches!(self.opt.id.as_str(), "divider" | "readings") && turns.len() == 2)?;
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
                if self.gpu.scroll && !source.canonical_exception() && old_anchor != new_anchor {
                    if (from - to).abs() > 1e-7 {
                        return Err(format!("survivor discontinuity: {from} vs {to}").into());
                    }
                    if let Some(observed) =
                        old.observed.as_ref().filter(|_| self.turns[old_i] == *t)
                    {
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
        self.turns = turns.to_vec();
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
            handoff["same_pose_rows"] = handoff["prior_pose_rows"].clone();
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
        if let Some(obs) = &self.front.as_ref().unwrap().observed {
            let file = format!("{name}.png");
            graphics::save_pixels(
                &self.opt.out.join(&file),
                &obs.pixels,
                self.gpu.geometry.height,
            )?;
            let mut v = obs.validation.clone();
            v["png"] = json!(file);
            Ok(v)
        } else {
            Ok(Value::Null)
        }
    }
    pub async fn play_cue(&mut self) -> Result<()> {
        let id = CASES.iter().find(|c| c.0 == self.opt.id).unwrap().0;
        let label = if self.opt.variant == "scroll" {
            "SCROLL | Basic scroll 220 ms"
        } else {
            "OFF | no motion"
        };
        let turn = Turn {
            id: "cue",
            main: id,
            secondary: label,
            languages: ["en", "en"],
            peer: false,
            readings: None,
        };
        self.input(&[turn], self.epoch).await?;
        let obs = self.observe("cue")?;
        let cue = &self.front.as_ref().unwrap().frame.layout().visible_blocks;
        if cue.len() != 1 || cue[0].id != "cue" || cue[0].primary_lines.is_empty() || cue[0].secondary_line.is_none() {
            return Err("case cue must occupy a separate single-caption frame".into());
        }
        if self.gpu.capturing() && obs["visible_ink"] == 0 {
            return Err("case cue has no visible pixels".into());
        }
        self.cue = json!({"producer":"isolated canonical cue renderer; only submitted texture survives until first case publication","case_label":id,"variant_label":label,"live_hold_ms":2000,"validation":obs,"layout":graphics::layout(&self.front.as_ref().unwrap().frame),"publication_trace":std::mem::take(&mut self.trace),"counters":self.gpu.counts,"allocations":self.gpu.allocations});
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
            if layout.visible_blocks.len() != self.turns.len() {
                return Err("unexpected caption or cue in displayed reading scene".into());
            }
            if self.turns.is_empty() && front.observed.as_ref().is_some_and(|o| o.pixels.iter().any(|&b| b != 0)) {
                return Err("reading clear retained caption or cue pixels".into());
            }
            reading_expect::milestone(step.name, &self.turns, &layout.visible_blocks)?;
            for (i, (t, b)) in self.turns.iter().zip(&layout.visible_blocks).enumerate() {
                let expected = oracle::anchor(self.gpu.geometry, self.gpu.scale, &self.turns, i);
                if b.id != t.id || (b.bounds.top_px * 0.75 - expected as f32).abs() > 0.001 {
                    return Err(format!("{}: returned canonical root differs from independent slot {expected}", t.id).into());
                }
            }
        }
        let validation = self.observe(step.name)?;
        let elapsed = self.ms(self.clock(arrival));
        let front = self.front.as_ref().unwrap();
        let f = &front.frame;
        let ink_policy = json!({"required_rows":f.required_ink_rows(),"capacity_rows":self.gpu.geometry.ink_rows(),"canonical_exception":f.canonical_exception(),"turn_ink":[f.turn_ink(0),f.turn_ink(1)],"column_ink":f.column_ink()});
        self.milestones.push(json!({"name":step.name,"ms":elapsed,"scheduled_ms":step.ms,"due_ms":self.ms(due),"anchor_generation":anchor.generation,"next_due_ms":self.scene.next_due.map(|t|self.ms(t)),"shift_px":self.scene.shift,"phase_origin_ms":self.scene.started.map(|t|self.ms(t)),"slots":self.turns,"layout":graphics::layout(f),"published_generation":f.source_generation(),"published_frame_id":f.pose_serial(),"published_pose_sample_ms":self.ms(front.sample),"published_shift_px":f.sampled_shift(),"output_index":f.output_index(),"survivor":handoff,"ink_policy":ink_policy,"validation":validation,"counts":self.gpu.counts}));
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
