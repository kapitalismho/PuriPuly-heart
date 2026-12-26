use super::*;

impl Machine {
    pub(super) fn heard(&mut self, now: Time, heard: Heard) {
        match heard {
            Heard::Began {
                segment,
                onset,
                ends_after_ms,
                from,
                lead,
            } => {
                let Some(choice) = self.chosen.clone() else {
                    return;
                };
                let at = lead.last().map_or(now, |block| block.heard);
                self.renew(now, &choice, at);
                self.say(Recognized::Began {
                    segment,
                    heard_from: lead
                        .first()
                        .map_or(Time(now.0.saturating_sub(2 * BLOCK_MS)), began),
                    at,
                    onset,
                    recognizer: choice.recognizer.clone(),
                });
                self.open = Some(segment);
                self.active = now;
                let content = lead
                    .iter()
                    .filter(|block| block.at >= from)
                    .map(|block| block.samples.len() as u64)
                    .sum();
                if self.is_continuous(&choice) != Some(false) {
                    self.stream_begin(&choice, segment, from, ends_after_ms, &lead);
                }
                self.lines.push_back(Line::new(
                    SpeechId::Segment(segment),
                    choice,
                    Work::Segment(Box::new(Segment {
                        id: segment,
                        from,
                        ends_after_ms,
                        waiting: lead.into(),
                        ordered: 0,
                        session: None,
                        sent_to: None,
                        blocks: 0,
                        content,
                        end: None,
                        end_ordered: None,
                        due: None,
                        joins: None,
                        tally: Tally::default(),
                    })),
                ));
            }
            Heard::Sound { segment, block } => {
                debug_assert!(
                    block.at >= self.reached,
                    "positions only rise for the life of a channel"
                );
                self.reached = end_of(&block);
                self.voiced = block.voiced;
                if block.voiced {
                    self.active = now;
                    self.voiced_to = Some(block.heard);
                }
                self.muted &= block.samples.iter().all(|sample| *sample == 0.0);
                if !self.muted
                    && let Some(stream) = self.streams.back_mut()
                    && self.chosen.as_ref() == Some(&stream.choice)
                {
                    stream.sound(segment, block.clone());
                }
                if let Some(id) = segment
                    && let Some(line) = self.line_of(id)
                    && let Work::Segment(segment) = &mut line.work
                {
                    segment.blocks += 1;
                    if block.at >= segment.from {
                        segment.content += block.samples.len() as u64;
                    }
                    if line.outcome.is_none() {
                        segment.waiting.push_back(block);
                    }
                }
            }
            Heard::Ended {
                segment,
                boundary,
                silence_ms,
                unfinished,
                at,
            } => self.ended(segment, boundary, silence_ms, unfinished, at),
            Heard::Interrupted(interruption) => {
                self.voiced = false;
                self.voiced_to = None;
                self.muted = interruption == Interruption::Muted;
                self.stream += 1;
                let stream = self.stream;
                let cut = std::mem::take(&mut self.cut);
                let gap = cut || interruption != Interruption::HandedOver;
                if let Some(session) = self.current_mut() {
                    session.stream = stream;
                    if gap {
                        session.whole_from = stream;
                        session.heard = match session.heard {
                            Sound::Nothing => Sound::Nothing,
                            Sound::From(_) | Sound::Broken => Sound::Broken,
                        };
                    }
                }
                self.say(Recognized::Interrupted {
                    channel: self.channel,
                    at: now,
                });
                if let Some(stream) = self.streams.back_mut()
                    && self.chosen.as_ref() == Some(&stream.choice)
                {
                    stream.push(Order::Interrupted(interruption));
                }
            }
        }
    }

    fn renew(&mut self, now: Time, choice: &Arc<Choice>, spoken: Time) {
        let Some(since) = self.fresh_since.filter(|since| *since <= spoken) else {
            return;
        };
        let stale = self.sessions.iter().position(|session| {
            session.current()
                && session.choice == *choice
                && session.manners().is_some_and(|manners| manners.continuous)
                && match session.heard {
                    Sound::Nothing => false,
                    Sound::From(first) => first < since,
                    Sound::Broken => true,
                }
        });
        if let Some(stale) = stale
            && self.sessions[stale].stage != Stage::Stuck
            && !self.awaits(choice)
        {
            self.finish(now, stale, "sharing_scope_changed");
        }
    }

    pub(super) fn ended(
        &mut self,
        id: SegmentId,
        boundary: Boundary,
        silence_ms: u64,
        unfinished: bool,
        at: Time,
    ) {
        let holding = self.holding.clone();
        let Some(line) = self.line_of(id) else {
            return;
        };
        let choice = line.choice.clone();
        let Work::Segment(segment) = &mut line.work else {
            return;
        };
        let length_ms = segment.content * 1_000 / RATE as u64;
        segment.end = Some(End {
            at,
            boundary,
            silence_ms,
            length_ms,
        });
        if segment.blocks >= JOINABLE_BLOCKS && !holding.is_empty() {
            segment.joins = Some(holding);
        }
        self.open = None;
        self.voiced = false;
        self.cut = boundary == Boundary::Interrupted;
        self.say(Recognized::Ended {
            segment: id,
            at,
            boundary,
            silence_ms,
            unfinished,
            length_ms,
        });
        if boundary == Boundary::Interrupted {
            self.break_off(id, &choice);
        } else if let Some(stream) = self
            .streams
            .iter_mut()
            .find(|stream| stream.choice == choice)
        {
            stream.push(end_order(id, boundary, silence_ms, length_ms, at));
        }
        if let Some(choice) = self.next.take() {
            self.choose(choice);
        }
    }

    pub(super) fn break_off(&mut self, id: SegmentId, choice: &Arc<Choice>) {
        if let Some(stream) = self
            .streams
            .iter_mut()
            .find(|stream| stream.choice == *choice)
        {
            stream.cut(id);
        }
        let continuous = self.is_continuous(choice) == Some(true);
        let broken = self.sessions.iter_mut().find(|session| {
            session.current()
                && (session.busy.contains(&id) || continuous && session.choice == *choice)
        });
        let session = broken.map(|session| {
            session.stage = Stage::Stuck;
            session.id
        });
        for line in &mut self.lines {
            let discontinued = line.speech == SpeechId::Segment(id)
                || session.is_some_and(|session| unit_of(line, session));
            if discontinued && line.outcome.is_none() {
                line.close(Outcome::Cancelled);
            }
        }
    }

    pub(super) fn stream_begin(
        &mut self,
        choice: &Arc<Choice>,
        segment: SegmentId,
        from: Position,
        ends_after_ms: u64,
        lead: &[Block],
    ) {
        if self
            .streams
            .back()
            .is_none_or(|stream| stream.choice != *choice)
        {
            let mut stream = Stream::new(choice.clone());
            let spoken = lead.last().map(|block| block.heard);
            let fresh = self.fresh_since.filter(|since| spoken >= Some(*since));
            for block in lead {
                if block.at >= self.streamed_to && fresh.is_none_or(|since| began(block) >= since) {
                    stream.sound(None, block.clone());
                }
            }
            self.streams.push_back(stream);
        }
        if let Some(stream) = self.streams.back_mut() {
            stream.push(Order::Begin {
                segment,
                from,
                ends_after_ms,
            });
        }
    }

    pub(super) fn stream_from_lines(&mut self, choice: &Arc<Choice>) {
        if self.streams.iter().any(|stream| stream.choice == *choice) {
            return;
        }
        let mut stream = Stream::new(choice.clone());
        let mut pushed_to = self.streamed_to;
        for line in &mut self.lines {
            if line.choice != *choice {
                continue;
            }
            let Some(segment) = line.open_segment() else {
                continue;
            };
            stream.push(Order::Begin {
                segment: segment.id,
                from: segment.from,
                ends_after_ms: segment.ends_after_ms,
            });
            segment.waiting.retain(|block| block.at >= pushed_to);
            for block in &segment.waiting {
                stream.sound(Some(segment.id), block.clone());
                pushed_to = end_of(block);
            }
            if let Some(end) = segment.end {
                stream.push(end_order(
                    segment.id,
                    end.boundary,
                    end.silence_ms,
                    end.length_ms,
                    end.at,
                ));
            }
        }
        if stream.unordered() || self.open.is_some() {
            self.streams.push_back(stream);
        }
    }

    pub(super) fn take_back_joins(&mut self) {
        let mut taken = Vec::new();
        for line in &mut self.lines {
            let Some(segment) = line.open_segment() else {
                continue;
            };
            if let Some(joins) = &segment.joins
                && !self.holding.starts_with(joins)
            {
                segment.joins = None;
                if let (Some(session), Some(_)) = (segment.session, segment.end_ordered) {
                    taken.push((session, segment.id));
                }
            }
        }
        for (session, segment) in taken {
            let earlier = Vec::new();
            self.order(session, Order::Join { segment, earlier });
        }
    }
}

pub(super) fn began(block: &Block) -> Time {
    let length = (block.samples.len() * 1_000 / RATE) as u64;
    Time(block.heard.0.saturating_sub(length))
}
