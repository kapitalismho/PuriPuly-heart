use std::fmt::Write;

use puripuly_base::Time;
use puripuly_base::speech::RATE;

use crate::plan::{GoalReceipt, Omission, Reason, Receipt, Said, Turn};
use crate::status::{LastCommand, LastDecision};

const QUIETEST: f64 = 1e-5;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trial {
    pub route: &'static str,
    pub outcome: &'static str,
    pub took_ms: u64,
    pub answers: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub heard: Option<Said>,
    pub facts: String,
}

#[derive(Debug, Default)]
pub struct Journal {
    turns: Vec<(Turn, Facts)>,
}

#[derive(Debug, Default)]
struct Facts {
    ready: Option<Time>,
    ended: Option<Time>,
    transcribed: Option<Time>,
    decided: Option<Time>,
    heard: Option<Said>,
    recognizer: String,
    sound: Loudness,
    trials: Vec<Trial>,
    decision: Option<LastDecision>,
    omissions: Vec<Omission>,
}

#[derive(Debug, Default)]
struct Loudness {
    samples: usize,
    energy: f64,
    peak: f32,
}

impl Journal {
    pub fn recognizer(&mut self, turn: Turn, name: &str) {
        name.clone_into(&mut self.facts(turn).recognizer);
    }

    pub fn sound(&mut self, turn: Turn, samples: &[f32]) {
        let sound = &mut self.facts(turn).sound;
        sound.samples += samples.len();
        for sample in samples {
            sound.energy += f64::from(*sample) * f64::from(*sample);
            sound.peak = sound.peak.max(sample.abs());
        }
    }

    pub fn command(&mut self, now: Time, last: &LastCommand) -> Option<Entry> {
        let turn = last.turn;
        match last.kind {
            "capture_ready" => self.facts(turn).ready = Some(now),
            "capture_ended" => self.facts(turn).ended = Some(now),
            "transcript_ready" => self.facts(turn).transcribed = Some(now),
            _ if last.reason.as_deref() == Some("brush") => {
                self.taken(turn);
            }
            result => {
                return Some(
                    self.taken(turn)
                        .entry(now, turn, result, &last.reason, None),
                );
            }
        }
        None
    }

    pub fn heard(&mut self, turn: Turn, said: &Said) {
        self.facts(turn).heard = Some(said.clone());
    }

    pub fn tried(&mut self, turn: Turn, trial: Trial) {
        let mut turns = self.turns.iter_mut();
        if let Some((_, facts)) = turns.find(|(known, _)| *known == turn) {
            facts.trials.push(trial);
        }
    }

    pub fn decision(&mut self, now: Time, last: &LastDecision) -> Option<Entry> {
        let facts = self.facts(last.turn);
        facts.decided = Some(now);
        facts.decision = Some(last.clone());
        if last.status == "accepted" {
            return None;
        }
        let facts = self.taken(last.turn);
        Some(facts.entry(now, last.turn, last.status, &last.reason, None))
    }

    pub fn runs(&mut self, turn: Turn, omissions: &[Omission]) {
        self.facts(turn).omissions = omissions.to_vec();
    }

    pub fn carried_out(&mut self, now: Time, turn: Turn, receipt: &Receipt) -> Entry {
        let result = receipt.status.as_str();
        self.taken(turn)
            .entry(now, turn, result, &receipt.reason, Some(&receipt.goals))
    }

    fn facts(&mut self, turn: Turn) -> &mut Facts {
        let known = self.turns.iter().position(|(known, _)| *known == turn);
        let index = known.unwrap_or_else(|| {
            self.turns.push((turn, Facts::default()));
            self.turns.len() - 1
        });
        &mut self.turns[index].1
    }

    fn taken(&mut self, turn: Turn) -> Facts {
        let known = self.turns.iter().position(|(known, _)| *known == turn);
        known.map_or_else(Facts::default, |index| self.turns.swap_remove(index).1)
    }
}

impl Facts {
    fn entry(
        self,
        now: Time,
        turn: Turn,
        result: &str,
        reason: &Option<Reason>,
        goals: Option<&[GoalReceipt]>,
    ) -> Entry {
        let mut line = format!("turn={}.{} result={result}", turn.epoch, turn.number);
        let mut fact = |name: &str, value: &str| {
            let _ = write!(line, " {name}={value}");
        };
        if let Some(reason) = reason {
            fact("reason", reason);
        }
        if let Some(decision) = &self.decision {
            if let Some(route) = decision.route {
                fact("decided_by", route);
            }
            if !self.trials.is_empty() {
                fact("models", &listed(self.trials.iter().map(trial)));
                let mut trials = self.trials.iter().rev();
                if let Some(last) = trials.find(|trial| !trial.answers.is_empty()) {
                    fact("answers", &last.answers);
                }
            }
        }
        if let Some(goals) = goals {
            fact("goals", &listed(goals.iter().map(goal)));
            if !self.omissions.is_empty() {
                let omitted = self.omissions.iter();
                fact(
                    "omitted",
                    &listed(omitted.map(|omission| omission.as_str().to_owned())),
                );
            }
        }
        for (name, from, to) in [
            ("speak_ms", self.ready, self.ended),
            ("recognize_ms", self.ended, self.transcribed),
            ("decide_ms", self.transcribed, self.decided),
            ("execute_ms", self.decided, goals.map(|_| now)),
        ] {
            if let (Some(from), Some(to)) = (from, to) {
                fact(name, &to.since(from).to_string());
            }
        }
        if self.ended.is_some() {
            let Loudness {
                samples,
                energy,
                peak,
            } = self.sound;
            fact("recognizer", &self.recognizer);
            fact("audio_ms", &(samples * 1000 / RATE).to_string());
            let level = (energy / samples.max(1) as f64).sqrt();
            fact("level_db", &decibels(level));
            fact("peak_db", &decibels(peak.into()));
        }
        Entry {
            heard: self.heard,
            facts: line,
        }
    }
}

fn listed(items: impl Iterator<Item = String>) -> String {
    items.collect::<Vec<_>>().join(",")
}

fn trial(trial: &Trial) -> String {
    format!("{}:{}:{}ms", trial.route, trial.outcome, trial.took_ms)
}

fn goal(row: &GoalReceipt) -> String {
    let (intent, argument) = (row.goal.intent(), row.goal.argument());
    let reason = row.reason.as_ref();
    let reason = reason.map_or_else(String::new, |reason| format!(":{reason}"));
    format!("{intent}({argument}):{}{reason}", row.status.as_str())
}

fn decibels(amplitude: f64) -> String {
    format!("{:.1}", 20.0 * amplitude.max(QUIETEST).log10())
}
