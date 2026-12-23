use puripuly_base::Time;
use puripuly_base::speech::{Boundary, RATE};

pub const FIRST_STEP_MS: u64 = 4_000;
pub const FIRST_STEP_PAUSE_MS: u64 = 192;
pub const SECOND_STEP_MS: u64 = 5_000;
pub const SECOND_STEP_PAUSE_MS: u64 = 128;
pub const SECOND_STEP_PAUSE_CLOUD_MS: u64 = 192;
pub const LIMIT_MS: u64 = 6_000;
pub const LIMIT_CLOUD_MS: u64 = 10_000;
pub const ASK_MS: u64 = 224;
pub const DECIDE_MS: u64 = 512;
pub const UNFINISHED_MS: u64 = 800;
pub const COMPLETE_FROM: f64 = 0.75;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PauseId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Unanswered {
    Busy,
    Unavailable,
    Pending,
    Late,
    Failed,
    NotFinite,
}

impl Unanswered {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Busy => "busy",
            Self::Unavailable => "unavailable",
            Self::Pending => "pending",
            Self::Late => "late",
            Self::Failed => "error",
            Self::NotFinite => "nonfinite",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Verdict {
    Complete,
    Continues,
    Unavailable(Unanswered),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Step {
    Ask(PauseId),
    Decided(Verdict),
    Cut(Boundary),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rule {
    pub cloud: bool,
    pub smart_turn: bool,
    pub hangover_ms: u64,
}

impl Rule {
    fn second_pause_ms(&self) -> u64 {
        if self.cloud {
            SECOND_STEP_PAUSE_CLOUD_MS
        } else {
            SECOND_STEP_PAUSE_MS
        }
    }

    fn limit_ms(&self) -> u64 {
        if self.cloud { LIMIT_CLOUD_MS } else { LIMIT_MS }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Pause {
    id: PauseId,
    began: Time,
    samples: u64,
    answer: Option<Result<bool, Unanswered>>,
    verdict: Option<Verdict>,
}

impl Pause {
    fn milliseconds(&self) -> u64 {
        self.samples * 1000 / RATE as u64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Open {
    rule: Rule,
    since: Time,
    alarms: u8,
    pause: Option<Pause>,
}

impl Open {
    fn alarm(&self) -> Option<(Time, Option<u64>)> {
        let (after, pause) = match self.alarms {
            0 => (FIRST_STEP_MS, Some(FIRST_STEP_PAUSE_MS)),
            1 => (SECOND_STEP_MS, Some(self.rule.second_pause_ms())),
            2 => (self.rule.limit_ms(), None),
            _ => return None,
        };
        Some((self.since.after(after), pause))
    }

    fn pause_ms(&self) -> u64 {
        self.pause.map_or(0, |pause| pause.milliseconds())
    }

    fn boundary(&self, now: Time) -> Boundary {
        if now.since(self.since) >= self.rule.limit_ms() {
            Boundary::Deadline
        } else {
            Boundary::Pause
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Cut {
    open: Option<Open>,
    pauses: u64,
}

impl Cut {
    pub fn begin(&mut self, rule: Rule, since: Time) {
        self.open = Some(Open {
            rule,
            since,
            alarms: 0,
            pause: None,
        });
    }

    pub fn end(&mut self) -> bool {
        self.open
            .take()
            .and_then(|open| open.pause)
            .is_some_and(|pause| pause.answer == Some(Ok(false)))
    }

    pub fn next_wake(&self) -> Option<Time> {
        self.open?.alarm().map(|(at, _)| at)
    }

    pub fn on_time(&mut self, now: Time) -> Option<Boundary> {
        let open = self.open.as_mut()?;
        while let Some((at, pause)) = open.alarm()
            && at <= now
        {
            open.alarms += 1;
            if pause.is_none_or(|pause| open.pause_ms() >= pause) {
                return Some(open.boundary(now));
            }
        }
        None
    }

    pub fn on_answer(&mut self, id: PauseId, at: Time, answer: Result<f32, Unanswered>) {
        if let Some(open) = &mut self.open
            && let Some(pause) = &mut open.pause
            && pause.id == id
        {
            pause.answer = Some(match answer {
                Ok(_) if at >= pause.began.after(DECIDE_MS) => Err(Unanswered::Late),
                Ok(score) => Ok(f64::from(score) >= COMPLETE_FROM),
                Err(unanswered) => Err(unanswered),
            });
        }
    }

    pub fn on_block(&mut self, now: Time, heard: Time, samples: usize, voiced: bool) -> Vec<Step> {
        let Some(open) = &mut self.open else {
            return Vec::new();
        };
        if voiced {
            open.pause = None;
        } else {
            let pause = open.pause.get_or_insert_with(|| {
                self.pauses += 1;
                Pause {
                    id: PauseId(self.pauses),
                    began: Time(heard.0.saturating_sub((samples * 1000 / RATE) as u64)),
                    samples: 0,
                    answer: None,
                    verdict: None,
                }
            });
            pause.samples += samples as u64;
        }
        let boundary = open.boundary(now);
        let age = heard.since(open.since);
        if age >= open.rule.limit_ms() {
            return vec![Step::Cut(Boundary::Deadline)];
        }
        let Some(pause) = &mut open.pause else {
            return Vec::new();
        };
        let silent = pause.milliseconds();
        let enough = if age >= SECOND_STEP_MS {
            Some(open.rule.second_pause_ms())
        } else if age >= FIRST_STEP_MS {
            Some(FIRST_STEP_PAUSE_MS)
        } else if !open.rule.smart_turn {
            Some(open.rule.hangover_ms)
        } else {
            None
        };
        if let Some(enough) = enough {
            return if silent >= enough {
                vec![Step::Cut(boundary)]
            } else {
                Vec::new()
            };
        }
        let mut steps = Vec::new();
        if silent >= ASK_MS && pause.answer.is_none() {
            pause.answer = Some(Err(Unanswered::Pending));
            steps.push(Step::Ask(pause.id));
        }
        if silent < DECIDE_MS {
            return steps;
        }
        let verdict = match pause.verdict {
            Some(verdict) => verdict,
            None => {
                let verdict = match pause.answer {
                    Some(Ok(true)) => Verdict::Complete,
                    Some(Ok(false)) => Verdict::Continues,
                    Some(Err(unanswered)) => Verdict::Unavailable(unanswered),
                    None => Verdict::Unavailable(Unanswered::Pending),
                };
                pause.verdict = Some(verdict);
                steps.push(Step::Decided(verdict));
                verdict
            }
        };
        if verdict != Verdict::Continues || silent >= UNFINISHED_MS {
            steps.push(Step::Cut(boundary));
        }
        steps
    }
}
