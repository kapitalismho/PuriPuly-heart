use super::hearing::began;
use super::*;

impl Machine {
    pub(super) fn drop_idle_streams(&mut self) {
        let mut streams = std::mem::take(&mut self.streams);
        streams.retain(|stream| match self.is_continuous(&stream.choice) {
            Some(true) => {
                self.chosen.as_ref() == Some(&stream.choice)
                    || stream.unsent()
                    || stream.unordered()
            }
            _ => self.awaits(&stream.choice),
        });
        self.streams = streams;
    }

    pub(super) fn waiting<'a>(&self, line: &'a Line) -> Option<&'a Segment> {
        line.unresolved().filter(|segment| {
            segment.session.is_none()
                && segment.end.is_some()
                && !self.streams.iter().any(|stream| {
                    stream.choice == line.choice && stream.ordered_within(&segment.unsent_span())
                })
        })
    }

    pub(super) fn make_room(&mut self) {
        loop {
            let mut waiting =
                (0..self.lines.len()).filter(|index| self.waiting(&self.lines[*index]).is_some());
            let Some(oldest) = waiting.next() else {
                break;
            };
            if waiting.count() < WAITING_SEGMENTS {
                break;
            }
            self.overload(oldest);
        }
        let mut held: usize = self
            .lines
            .iter()
            .filter(|line| self.is_continuous(&line.choice) != Some(true))
            .filter_map(Line::unresolved)
            .map(Segment::waiting_samples)
            .sum();
        while held > HELD_SAMPLES {
            let oldest = self
                .lines
                .iter()
                .position(|line| self.waiting(line).is_some());
            if let Some(oldest) = oldest {
                held -= self.lines[oldest]
                    .unresolved()
                    .map_or(0, Segment::waiting_samples);
                self.overload(oldest);
                continue;
            }
            let Some(largest) = (0..self.lines.len()).max_by_key(|index| {
                self.lines[*index]
                    .unresolved()
                    .map_or(0, Segment::waiting_samples)
            }) else {
                break;
            };
            let line = &mut self.lines[largest];
            held -= line.unresolved().map_or(0, Segment::waiting_samples);
            let session = line.unresolved().and_then(|segment| segment.session);
            let failure = failure(
                &line.choice,
                "transcribe",
                "buffer_exhausted",
                FailureCategory::Unavailable,
            );
            line.fail(failure, true);
            if let Some(index) = self
                .sessions
                .iter()
                .position(|known| Some(known.id) == session)
            {
                self.sessions[index].stage = Stage::Stuck;
            }
        }
        for stream in &mut self.streams {
            stream.drop_oldest(HELD_SAMPLES);
        }
    }

    pub(super) fn overload(&mut self, index: usize) {
        let outcome = match self.channel {
            Channel::Own => Outcome::Failed(failure(
                &self.lines[index].choice,
                "transcribe",
                "recognition_admission_overload",
                FailureCategory::Unavailable,
            )),
            Channel::Peer => Outcome::Expired,
        };
        self.give_up_on(index, outcome);
    }

    pub(super) fn expire(&mut self, now: Time) {
        for index in 0..self.lines.len() {
            let expired = self
                .waiting(&self.lines[index])
                .and_then(|segment| segment.end)
                .is_some_and(|end| end.at.after(WAITING_MS) <= now);
            if expired {
                self.give_up_on(index, Outcome::Expired);
            }
        }
    }

    pub(super) fn give_up_on(&mut self, index: usize, outcome: Outcome) {
        let line = &mut self.lines[index];
        if let Some(segment) = line.unresolved()
            && let Some(stream) = self
                .streams
                .iter_mut()
                .find(|stream| stream.choice == line.choice)
        {
            stream.drop_segment(segment.id, &segment.unsent_span());
        }
        line.close(outcome);
    }

    pub(super) fn end_unreleased(&mut self, now: Time) {
        for index in 0..self.sessions.len() {
            let session = &mut self.sessions[index];
            if session.gone_by.is_none_or(|gone_by| gone_by > now) {
                continue;
            }
            let (id, choice) = (session.id, session.choice.clone());
            if session.stage == Stage::Finishing {
                self.end_units(
                    id,
                    &failure(
                        &choice,
                        "finalize",
                        "provider_final_timeout",
                        FailureCategory::Timeout,
                    ),
                );
                self.close(now, index, "unanswered");
                continue;
            }
            session.gone_by = None;
            session.overdue = true;
            self.abandon(id, &choice);
            self.note(Note::Unreleased {
                session: id,
                choice,
            });
        }
    }

    pub(super) fn abandon(&mut self, id: SessionId, choice: &Arc<Choice>) {
        let failure = unreleased(choice);
        self.end_units(id, &failure);
        let Some(stream) = self
            .streams
            .iter_mut()
            .find(|stream| stream.session() == Some(id))
        else {
            return;
        };
        for line in &mut self.lines {
            if line.choice == *choice
                && line
                    .unresolved()
                    .is_some_and(|segment| stream.ordered_within(&segment.unsent_span()))
            {
                line.fail(failure.clone(), false);
            }
        }
        stream.drop_ordered();
    }

    pub(super) fn end_units(&mut self, id: SessionId, failure: &Failure) {
        for line in &mut self.lines {
            if unit_of(line, id) {
                line.fail(failure.clone(), false);
            }
        }
    }

    pub(super) fn end_overdue(&mut self, now: Time) {
        let Some(index) = self.sessions.iter().position(Session::current) else {
            return;
        };
        let session = &self.sessions[index];
        let choice = session.choice.clone();
        if session.ready.is_none() {
            let late = choice
                .terms
                .ready_within
                .is_some_and(|within| session.opened.after(milliseconds(within)) <= now);
            if late {
                self.close(now, index, "readiness_timeout");
                let failure = failure(
                    &choice,
                    "connect",
                    "provider_readiness_timeout",
                    FailureCategory::Timeout,
                );
                self.refused(
                    now,
                    choice,
                    Refusal {
                        failure,
                        again: true,
                        rest: None,
                    },
                );
            }
            return;
        }
        let id = session.id;
        let over = session.ends_at().is_some_and(|end| end <= now);
        for line in &mut self.lines {
            let Some(segment) = line.unresolved() else {
                continue;
            };
            if segment.session != Some(id) {
                continue;
            }
            let cause = if segment.due.is_some_and(|due| due <= now) {
                "provider_final_timeout"
            } else if over {
                "provider_session_lifetime_exceeded"
            } else {
                continue;
            };
            line.fail(
                failure(&choice, "finalize", cause, FailureCategory::Timeout),
                !over,
            );
            self.sessions[index].stage = Stage::Stuck;
        }
        if over && self.sessions[index].stage != Stage::Stuck {
            self.finish(now, index, "session_age_limit");
        }
    }

    pub(super) fn relieve(&mut self, now: Time) {
        let Some(trouble) = &mut self.trouble else {
            return;
        };
        match trouble.relief {
            Relief::Pause(until) | Relief::Rest(until) if until <= now => {
                trouble.relief = Relief::None;
            }
            Relief::Rest(_) | Relief::GivenUp => {
                if let Some(cause) = trouble.failure.clone() {
                    let choice = trouble.choice.clone();
                    self.fail_waiting(&choice, &cause);
                }
            }
            _ => {}
        }
    }

    pub(super) fn fail_waiting(&mut self, choice: &Arc<Choice>, cause: &Failure) {
        for line in &mut self.lines {
            if line.choice == *choice
                && line
                    .unresolved()
                    .is_some_and(|segment| segment.session.is_none())
            {
                line.close(Outcome::Failed(
                    failure(
                        choice,
                        "connect",
                        "provider_recovery_exhausted",
                        FailureCategory::Unavailable,
                    )
                    .because(cause.clone()),
                ));
            }
        }
        self.streams.retain(|stream| stream.choice != *choice);
    }

    pub(super) fn give(&mut self, now: Time) {
        let Some(index) = self.sessions.iter().position(Session::current) else {
            return;
        };
        let session = &self.sessions[index];
        let Some(manners) = session.manners().cloned() else {
            return;
        };
        if manners.continuous {
            if session.stage != Stage::Stuck {
                self.give_stream(index);
            }
        } else {
            self.give_segments(now, index, &manners);
        }
    }

    pub(super) fn give_stream(&mut self, index: usize) {
        let (id, choice) = (self.sessions[index].id, self.sessions[index].choice.clone());
        let Some(stream) = self
            .streams
            .front_mut()
            .filter(|stream| stream.choice == choice)
        else {
            return;
        };
        if stream.session() != Some(id) && stream.session().is_some() && stream.unsent() {
            return;
        }
        let session = &mut self.sessions[index];
        for order in stream.order_to(id) {
            if let Order::Sound { block, .. } = order
                && session.heard == Sound::Nothing
            {
                session.heard = Sound::From(began(block));
            }
            self.effects.push(Effect::Order(id, order.clone()));
        }
    }

    pub(super) fn end_streamed(&mut self) {
        for index in 0..self.lines.len() {
            let line = &self.lines[index];
            if self.is_continuous(&line.choice) != Some(true) {
                continue;
            }
            let unsent = self
                .streams
                .iter()
                .find(|stream| stream.choice == line.choice)
                .and_then(Stream::first_unsent);
            let sent = line.unresolved().is_some_and(|segment| {
                segment.end.is_some()
                    && segment
                        .waiting
                        .back()
                        .is_none_or(|last| unsent.is_none_or(|unsent| last.at < unsent))
            });
            if sent {
                self.lines[index].close(Outcome::Streamed);
            }
        }
    }

    pub(super) fn give_segments(&mut self, now: Time, index: usize, manners: &Manners) {
        let session = &mut self.sessions[index];
        if session.stage == Stage::Open && session.last_work_at().is_some_and(|last| last <= now) {
            session.stage = Stage::Last;
        }
        for line in &mut self.lines {
            if line.choice != session.choice {
                if line
                    .unresolved()
                    .is_some_and(|segment| segment.session.is_none())
                {
                    break;
                }
                continue;
            }
            let Some(segment) = line.open_segment() else {
                continue;
            };
            let (id, segment_id) = (session.id, segment.id);
            let mut order = |order| self.effects.push(Effect::Order(id, order));
            if segment.session.is_none() {
                if session.stage != Stage::Open || session.busy.len() >= manners.at_once {
                    break;
                }
                session.busy.push(segment_id);
                segment.session = Some(id);
                let broken = self
                    .broken
                    .as_ref()
                    .filter(|sent| sent.member != manners.member)
                    .map_or(self.streamed_to, |sent| sent.up_to.max(self.streamed_to));
                segment.waiting.retain(|block| block.at >= broken);
                order(Order::Begin {
                    segment: segment_id,
                    from: segment.from,
                    ends_after_ms: segment.ends_after_ms,
                });
            } else if segment.session != Some(id) {
                continue;
            }
            for block in segment.waiting.range(segment.ordered..) {
                order(Order::Sound {
                    segment: Some(segment_id),
                    block: block.clone(),
                });
            }
            segment.ordered = segment.waiting.len();
            if let Some(end) = segment.end
                && segment.end_ordered.is_none()
            {
                if let Some(earlier) = segment.joins.clone() {
                    order(Order::Join {
                        segment: segment_id,
                        earlier,
                    });
                }
                order(end_order(
                    segment_id,
                    end.boundary,
                    end.silence_ms,
                    end.length_ms,
                    end.at,
                ));
                segment.end_ordered = Some(now);
                segment.due = Some(now.after(milliseconds(manners.final_within)));
            }
        }
    }

    pub(super) fn retire(&mut self, now: Time) {
        let Some(index) = self.sessions.iter().position(Session::current) else {
            return;
        };
        let session = &self.sessions[index];
        let wanted = self.wanted();
        let unwanted = match &wanted {
            Some(choice) => *choice != session.choice,
            None => self.power != Power::On || self.chosen.as_ref() != Some(&session.choice),
        };
        let Some(manners) = session.manners() else {
            if unwanted {
                self.close(now, index, "unwanted");
            }
            return;
        };
        let owed = self.owes(session.id);
        let ending =
            session.stage != Stage::Open || session.last_work_at().is_some_and(|last| last <= now);
        let quiet = if manners.continuous {
            unwanted || self.open.is_none() && !self.voiced
        } else {
            !owed
        };
        let cause = if unwanted && !owed {
            Some("unwanted")
        } else if ending && quiet {
            Some("session_age_limit")
        } else if self.idle_at(session).is_some_and(|idle| idle <= now) {
            Some("idle")
        } else {
            None
        };
        let Some(cause) = cause else {
            return;
        };
        if session.stage == Stage::Stuck {
            if !owed {
                self.close(now, index, "unanswered");
            }
        } else {
            self.finish(now, index, cause);
        }
    }

    pub(super) fn connect(&mut self, now: Time) {
        let Some(choice) = self.wanted() else {
            return;
        };
        let mut blocking = self.sessions.iter().filter(|session| {
            session.current() || !choice.terms.overlapping || !session.choice.terms.overlapping
        });
        let blocked = blocking.clone().next().is_some();
        if let Some(session) = blocking.find(|session| session.overdue) {
            let failure = unreleased(&session.choice);
            self.refuse_blocked(choice, failure);
            return;
        }
        let troubled = self
            .trouble
            .as_ref()
            .is_some_and(|trouble| trouble.choice == choice && trouble.relief != Relief::None);
        if blocked || troubled {
            return;
        }
        self.opened += 1;
        self.stream += 1;
        let id = SessionId(self.opened);
        self.sessions.push(Session {
            id,
            choice: choice.clone(),
            opened: now,
            ready: None,
            stream: self.stream,
            whole_from: self.stream,
            heard: Sound::Nothing,
            busy: Vec::new(),
            useful: false,
            stage: Stage::Open,
            gone_by: None,
            overdue: false,
        });
        if !self.used.iter().any(|used| used.choice == choice) {
            self.used.push(Used {
                choice: choice.clone(),
                continuous: None,
            });
        }
        self.effects.push(Effect::Open(id, choice));
        self.order(id, Order::Wanted { early: self.early });
    }

    pub(super) fn refuse_blocked(&mut self, choice: Arc<Choice>, failure: Failure) {
        self.fail_waiting(&choice, &failure);
        self.trouble_of(choice).failure.get_or_insert(failure);
    }

    pub(super) fn trouble_of(&mut self, choice: Arc<Choice>) -> &mut Trouble {
        self.trouble.take_if(|trouble| trouble.choice != choice);
        self.trouble.get_or_insert(Trouble {
            choice,
            attempts: 0,
            relief: Relief::None,
            exhausted: false,
            failure: None,
        })
    }

    pub(super) fn tell(&mut self, now: Time) {
        let (mut segment_ahead, mut words_ahead) = (false, false);
        let mut index = 0;
        while let Some(line) = self.lines.get_mut(index) {
            let (is_segment, has_words) = match &line.work {
                Work::Segment(segment) => (true, segment.session.is_some()),
                Work::Unit { .. } => (false, true),
            };
            let blocked = is_segment && segment_ahead || has_words && words_ahead;
            if !blocked && line.outcome.is_some() && line.may_close() {
                if let Some(line) = self.lines.remove(index) {
                    self.tell_closed(now, line);
                }
                continue;
            }
            if !blocked && line.outcome.is_none() {
                let (speech, recognizer) = (line.speech, line.choice.recognizer.clone());
                if let Some(guess) = line.unsaid.take() {
                    self.effects.push(Effect::Say(Recognized::Guess {
                        speech,
                        recognizer,
                        transcript: guess.transcript,
                        settled: guess.settled,
                        early: guess.early,
                        at: now,
                    }));
                }
                if std::mem::take(&mut line.freezes) {
                    self.effects
                        .push(Effect::Say(Recognized::Frozen { speech, at: now }));
                }
            }
            segment_ahead |= is_segment;
            words_ahead |= has_words;
            index += 1;
        }
    }

    pub(super) fn tell_closed(&mut self, now: Time, line: Line) {
        let Some((outcome, joined)) = line.outcome else {
            return;
        };
        let speech = line.speech;
        let recognizer = line.choice.recognizer.clone();
        let (session, segment, open_ms) = match line.work {
            Work::Segment(segment) => (segment.session, Some(segment), None),
            Work::Unit { session, since, .. } => (Some(session), None, Some(now.since(since))),
        };
        let tally = segment
            .as_ref()
            .map_or(Tally::default(), |segment| segment.tally);
        let end = segment.as_ref().and_then(|segment| segment.end);
        let end_ordered = segment.and_then(|segment| segment.end_ordered);
        self.note(Note::Closed(Closing {
            speech,
            recovering: self
                .trouble
                .as_ref()
                .is_some_and(|trouble| trouble.choice == line.choice),
            choice: line.choice,
            session,
            outcome: outcome.clone(),
            payloads: tally.payloads,
            samples: tally.samples,
            content: tally.content,
            joined: joined.len(),
            waited_ms: end.map(|end| end_ordered.unwrap_or(now).since(end.at)),
            result_ms: end_ordered.map(|ordered| now.since(ordered)),
            open_ms,
        }));
        self.say(Recognized::Closed {
            speech,
            recognizer,
            outcome,
            joined,
            voiced_to: self.voiced_to,
            at: now,
        });
    }

    pub(super) fn leave(&mut self) {
        if self.used.is_empty() {
            return;
        }
        let wanted = self.wanted();
        let mut used = std::mem::take(&mut self.used);
        used.retain(|used| {
            let choice = &used.choice;
            let chosen = self.chosen.as_ref() == Some(choice);
            let needed = self.power == Power::On && chosen
                || wanted.as_ref() == Some(choice)
                || self
                    .sessions
                    .iter()
                    .any(|session| session.choice == *choice)
                || self
                    .lines
                    .iter()
                    .any(|line| line.choice == *choice && line.outcome.is_none());
            if !needed {
                self.effects.push(Effect::Left {
                    choice: choice.clone(),
                    returning: chosen && self.returning,
                });
            }
            needed
        });
        self.used = used;
        if self.is_off() {
            self.trouble = None;
        }
    }

    pub(super) fn finish(&mut self, now: Time, index: usize, cause: &'static str) {
        let session = &mut self.sessions[index];
        session.stage = Stage::Finishing;
        let final_within = session
            .manners()
            .map_or(0, |manners| milliseconds(manners.final_within));
        session.gone_by = Some(now.after(final_within + RELEASED_WITHIN_MS));
        let (id, choice) = (session.id, session.choice.clone());
        if cause == "idle" {
            self.streams.retain(|stream| stream.choice != choice);
        } else if let Some(stream) = self
            .streams
            .iter_mut()
            .find(|stream| stream.session() == Some(id))
        {
            stream.settle_ordered();
        }
        self.order(id, Order::Finish);
        self.note(Note::Retired {
            session: id,
            choice,
            cause,
            resumes: self.wanted().is_some(),
        });
    }

    pub(super) fn close(&mut self, now: Time, index: usize, cause: &'static str) {
        let session = &mut self.sessions[index];
        session.stage = Stage::Closing;
        session.gone_by = Some(now.after(RELEASED_WITHIN_MS));
        let (id, choice) = (session.id, session.choice.clone());
        self.order(id, Order::Close);
        self.note(Note::Retired {
            session: id,
            choice,
            cause,
            resumes: self.wanted().is_some(),
        });
    }
}
