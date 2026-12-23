use super::*;

impl Machine {
    pub(super) fn news(&mut self, now: Time, id: SessionId, news: News) {
        let Some(index) = self.sessions.iter().position(|session| session.id == id) else {
            return;
        };
        if news == News::Released {
            self.released(now, index);
            return;
        }
        match (self.sessions[index].stage, &news) {
            (Stage::Closing, News::Sent { .. }) => {}
            (Stage::Closing | Stage::Lost, _) => return,
            _ => {}
        }
        let choice = self.sessions[index].choice.clone();
        match news {
            News::Ready(manners) => self.ready(now, index, manners),
            News::Sent { segment, up_to } => self.sent(now, index, segment, up_to),
            News::Guess {
                speech,
                transcript,
                settled,
                early,
            } => {
                self.active = now;
                let Some(line) = self.line_for(now, index, speech) else {
                    return;
                };
                let guess = Guess {
                    transcript,
                    settled,
                    early,
                };
                if !early {
                    line.guess = Some(guess.clone());
                }
                line.unsaid = Some(guess);
            }
            News::Frozen { unit } => {
                if let Some(line) = self.line_for(now, index, Speech::Unit(unit)) {
                    line.freezes = true;
                }
            }
            News::Closed {
                speech,
                outcome,
                joined,
            } => {
                if let Speech::Segment(segment) = speech {
                    self.sessions[index].busy.retain(|busy| *busy != segment);
                }
                self.sessions[index].useful = true;
                let outcome = match outcome {
                    Outcome::Final(transcript) if transcript.text.trim().is_empty() => {
                        Outcome::Empty
                    }
                    outcome => outcome,
                };
                let recovers = matches!(outcome, Outcome::Final(_) | Outcome::Empty);
                let Some(line) = self.line_for(now, index, speech) else {
                    return;
                };
                line.outcome = Some((outcome, joined));
                self.active = now;
                if recovers
                    && self
                        .trouble
                        .take_if(|trouble| trouble.choice == choice)
                        .is_some()
                {
                    self.note(Note::Recovered { choice });
                }
            }
            News::SpeakersRevised { segment, speakers } => {
                self.say(Recognized::Speakers(SpeakerChange::Revised {
                    speech: SpeechId::Segment(segment),
                    speakers,
                }));
            }
            News::SpeakersMerged { from, into } => {
                self.say(Recognized::Speakers(SpeakerChange::Merged { from, into }));
            }
            News::Retiring => {
                let session = &mut self.sessions[index];
                if session.stage == Stage::Open {
                    session.stage = Stage::Last;
                }
            }
            News::Lost(refusal) => {
                let finishing = self.sessions[index].stage == Stage::Finishing;
                let gave_back = self.end_work_of(index, &refusal.failure);
                self.sessions[index].stage = Stage::Lost;
                if !finishing || gave_back {
                    self.refused(now, choice, refusal);
                }
            }
            News::Released => {}
        }
    }

    pub(super) fn ready(&mut self, now: Time, index: usize, manners: Manners) {
        let session = &self.sessions[index];
        let (id, choice, after_ms) = (
            session.id,
            session.choice.clone(),
            now.since(session.opened),
        );
        if let Some(used) = self.used.iter_mut().find(|used| used.choice == choice) {
            used.continuous = Some(manners.continuous);
        }
        if manners.continuous {
            self.stream_from_lines(&choice);
        } else {
            self.streams.retain(|stream| stream.choice != choice);
        }
        self.note(Note::Ready {
            session: id,
            choice,
            member: manners.member.clone(),
            after_ms,
            resumes: self.sessions.len() > 1 || self.trouble.is_some(),
        });
        self.sessions[index].ready = Some((manners, now));
        self.active = self.active.max(now);
    }

    pub(super) fn sent(
        &mut self,
        now: Time,
        index: usize,
        segment: Option<SegmentId>,
        up_to: Position,
    ) {
        let session = &mut self.sessions[index];
        session.useful = true;
        let (id, choice) = (session.id, session.choice.clone());
        let member = session.manners().and_then(|manners| manners.member.clone());
        if let Some(segment) = segment {
            let Some(line) = self.line_for(now, index, Speech::Segment(segment)) else {
                return;
            };
            let Some(work) = line.open_segment() else {
                return;
            };
            let first = work.sent_to.is_none();
            let since_end_ms = work.end.map(|end| now.since(end.at));
            work.sent(up_to);
            self.broken = Some(Sent { member, up_to });
            if first {
                self.note(Note::FirstSound {
                    segment,
                    session: id,
                    choice,
                    since_end_ms,
                });
            }
            return;
        }
        self.streamed_to = self.streamed_to.max(up_to);
        if let Some(stream) = self
            .streams
            .iter_mut()
            .find(|stream| stream.session() == Some(id))
        {
            stream.sent(up_to);
        }
        for line in &mut self.lines {
            if line.choice == choice
                && let Some(segment) = line.open_segment()
            {
                segment.ordered = segment.waiting.len();
                segment.sent(up_to);
                segment.ordered = 0;
            }
        }
    }

    pub(super) fn released(&mut self, now: Time, index: usize) {
        let session = &self.sessions[index];
        let choice = session.choice.clone();
        let (stage, ready, useful) = (session.stage, session.ready.is_some(), session.useful);
        if stage != Stage::Lost {
            let failure = failure(
                &choice,
                "transcribe",
                if ready {
                    "provider_epoch_ended"
                } else {
                    "provider_not_ready"
                },
                FailureCategory::Unavailable,
            );
            let gave_back = self.end_work_of(index, &failure);
            if stage != Stage::Closing && (!ready || gave_back && !useful) {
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
        }
        self.sessions.remove(index);
    }

    pub(super) fn end_work_of(&mut self, index: usize, failure: &Failure) -> bool {
        let id = self.sessions[index].id;
        let mut gave_back = false;
        for line in &mut self.lines {
            if line.outcome.is_some() {
                continue;
            }
            match &mut line.work {
                Work::Segment(segment) if segment.session == Some(id) => {
                    if segment.sent_to.is_some() {
                        line.fail(failure.clone(), false);
                    } else {
                        segment.give_back();
                        gave_back = true;
                    }
                }
                Work::Unit { session, .. } if *session == id => {
                    line.fail(failure.clone(), false);
                }
                _ => {}
            }
        }
        if let Some(stream) = self
            .streams
            .iter_mut()
            .find(|stream| stream.session() == Some(id))
        {
            gave_back |= stream.unsent();
            stream.give_back();
        }
        gave_back
    }

    pub(super) fn refused(&mut self, now: Time, choice: Arc<Choice>, refusal: Refusal) {
        let mut trouble = self
            .trouble
            .take()
            .filter(|trouble| trouble.choice == choice)
            .unwrap_or(Trouble {
                choice: choice.clone(),
                attempts: 0,
                relief: Relief::None,
                failure: None,
            });
        trouble.attempts += 1;
        let next_in_ms = if !refusal.again {
            None
        } else if trouble.attempts < ATTEMPTS {
            Some((FIRST_PAUSE_MS << (trouble.attempts - 1)).min(LONGEST_PAUSE_MS))
        } else {
            refusal.rest.map(milliseconds)
        };
        trouble.relief = match next_in_ms {
            None => Relief::GivenUp,
            Some(pause) if trouble.attempts < ATTEMPTS => Relief::Pause(now.after(pause)),
            Some(rest) => Relief::Rest(now.after(rest)),
        };
        trouble.failure = Some(refusal.failure.clone());
        self.note(Note::Refused {
            choice,
            failure: refusal.failure,
            attempts: trouble.attempts,
            next_in_ms,
        });
        self.trouble = Some(trouble);
    }

    pub(super) fn line_for(
        &mut self,
        now: Time,
        index: usize,
        speech: Speech,
    ) -> Option<&mut Line> {
        let session = &self.sessions[index];
        let id = session.id;
        let known = self
            .lines
            .iter()
            .position(|line| match (&line.work, speech) {
                (Work::Segment(segment), Speech::Segment(asked)) => {
                    segment.id == asked && segment.session == Some(id)
                }
                (
                    Work::Unit {
                        session, number, ..
                    },
                    Speech::Unit(asked),
                ) => *session == id && *number == asked,
                _ => false,
            });
        let position = match (known, speech) {
            (Some(position), _) => position,
            (None, Speech::Segment(_)) => return None,
            (None, Speech::Unit(number)) => {
                let speech = SpeechId::Unit {
                    channel: self.channel,
                    stream: session.stream,
                    number,
                };
                let work = Work::Unit {
                    session: id,
                    number,
                    since: now,
                };
                self.lines
                    .push_back(Line::new(speech, session.choice.clone(), work));
                self.lines.len() - 1
            }
        };
        self.lines
            .get_mut(position)
            .filter(|line| line.outcome.is_none())
    }
}
