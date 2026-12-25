use std::borrow::Cow;

use puripuly_catalog::{Status, explain};
use puripuly_messages::UnavailableReason;
use puripuly_settings::{PeerSourceMode, Settings};
use puripuly_voice::{
    Control, Done, Goal, GoalReceipt, Observed, Omission, Reason, Receipt, SwitchReceipt,
};
use serde_json::{Map, Value, json};

use crate::answer::Answer;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Switched {
    pub desired: bool,
    pub effective: bool,
    pub converged: bool,
    pub reason: Option<Reason>,
}

#[derive(Clone, Debug)]
pub(crate) struct Denied {
    pub code: Reason,
    pub reasons: Vec<UnavailableReason>,
}

pub(crate) struct Candidate {
    pub settings: Settings,
    pub preset: Option<u8>,
}

pub(crate) struct Fact {
    pub control: Control,
    pub on: bool,
    pub status: Done,
    pub reason: Option<Reason>,
    pub details: Map<String, Value>,
}

pub(crate) struct Row {
    pub goal: Goal,
    pub status: Done,
    pub reason: Option<Reason>,
    pub details: Map<String, Value>,
    pub switches: Vec<Fact>,
    pub observed: Option<Observed>,
}

#[derive(Clone)]
pub(crate) struct Outcome {
    pub status: Done,
    pub reason: Option<Reason>,
    pub saved: bool,
    pub details: Map<String, Value>,
}

impl Switched {
    pub fn new(
        (desired, effective): (bool, bool),
        converged: bool,
        reason: impl FnOnce() -> Reason,
    ) -> Self {
        Self {
            desired,
            effective,
            converged,
            reason: (!converged).then(reason),
        }
    }

    pub fn matches(&self, on: bool) -> bool {
        self.converged && self.desired == on && self.effective == on
    }

    pub fn to_json(&self) -> Value {
        json!({
            "desired": self.desired,
            "effective": self.effective,
            "converged": self.converged,
            "reason": self.reason,
        })
    }
}

impl Denied {
    pub fn new(code: impl Into<Reason>) -> Self {
        Self {
            code: code.into(),
            reasons: Vec::new(),
        }
    }

    pub fn unless_ready(reasons: Vec<UnavailableReason>) -> Result<(), Self> {
        if reasons.is_empty() {
            return Ok(());
        }
        Err(Self {
            code: Cow::Borrowed("configuration_unavailable"),
            reasons,
        })
    }
}

impl From<Denied> for Outcome {
    fn from(denied: Denied) -> Self {
        Self {
            status: Done::Rejected,
            reason: Some(denied.code),
            saved: false,
            details: explain(&denied.reasons),
        }
    }
}

impl From<Denied> for Answer {
    fn from(denied: Denied) -> Self {
        let mut outcome = puripuly_catalog::Outcome::new(Status::Rejected);
        outcome.details = explain(&denied.reasons);
        outcome.with("reason", denied.code.as_ref()).into()
    }
}

pub(crate) fn in_order(mut goals: Vec<Goal>) -> Vec<Goal> {
    goals.sort_by_key(|goal| (*goal == Goal::Status, !matches!(goal, Goal::Preset { .. })));
    goals
}

pub(crate) fn candidate(settings: &Settings, goals: &[Goal]) -> Result<Candidate, Denied> {
    let (base, preset, languages) = match goals {
        [Goal::Preset { slot, .. }, languages @ ..] => {
            let slot = settings.intent.presets.slot(*slot);
            let slot = slot.ok_or_else(|| Denied::new("empty_preset"))?;
            if slot.invalid_configuration {
                return Err(Denied::new("invalid_snapshot_resave"));
            }
            let Some(configuration) = &slot.configuration else {
                return Err(Denied::new("empty_preset"));
            };
            (
                settings.materialize(configuration),
                Some(slot.slot),
                languages,
            )
        }
        languages => (settings.clone(), None, languages),
    };
    let mut settings = speaking(base, languages)?;
    if preset.is_some() {
        settings.intent.presets.active_slot = preset;
    }
    Ok(Candidate { settings, preset })
}

fn speaking(base: Settings, goals: &[Goal]) -> Result<Settings, Denied> {
    if goals.is_empty() {
        return Ok(base);
    }
    let mut settings = base;
    let languages = &mut settings.intent.languages;
    for goal in goals {
        if let Goal::OwnTarget(code) | Goal::BothLanguages(code) = goal {
            if languages.peer_target_language.is_empty() && *code != languages.target_language {
                return Err(Denied::new("preset_managed_peer_target_would_change"));
            }
            languages.target_language = (*code).to_owned();
        }
        match goal {
            Goal::PeerSource(code) | Goal::BothLanguages(code) => {
                languages.peer_source_language = (*code).to_owned();
                languages.peer_source_mode = PeerSourceMode::Manual;
            }
            Goal::PeerAuto => languages.peer_source_mode = PeerSourceMode::Auto,
            Goal::SecondTarget(code) => {
                languages.secondary_target_language = code.unwrap_or_default().to_owned();
            }
            _ => {}
        }
    }
    if languages.target_language == languages.secondary_target_language {
        return Err(Denied::new("duplicate_target_language"));
    }
    Ok(settings)
}

pub(crate) fn already(settings: &Settings, goal: Goal) -> bool {
    let languages = &settings.intent.languages;
    let peer_source = |code: &str| {
        languages.peer_source_mode == PeerSourceMode::Manual
            && languages.peer_source_language == code
    };
    match goal {
        Goal::Preset { slot, .. } => settings
            .intent
            .presets
            .slot(slot)
            .and_then(|slot| slot.configuration.as_ref())
            .is_some_and(|configuration| settings.matches(configuration)),
        Goal::PeerAuto => languages.peer_source_mode == PeerSourceMode::Auto,
        Goal::SecondTarget(code) => languages.secondary_target_language == code.unwrap_or_default(),
        Goal::OwnTarget(code) => languages.target_language == code,
        Goal::PeerSource(code) => peer_source(code),
        Goal::BothLanguages(code) => languages.target_language == code && peer_source(code),
        Goal::Switch(..) | Goal::All(_) | Goal::Status => false,
    }
}

pub(crate) fn choices(preset: Option<Goal>, languages: &[Goal]) -> Vec<Vec<Vec<Goal>>> {
    let sized = |fewest: usize, first: Option<Goal>| {
        (fewest..=languages.len()).rev().map(move |count| {
            combinations(languages, count)
                .into_iter()
                .map(|chosen| first.into_iter().chain(chosen).collect())
                .collect()
        })
    };
    let with_preset = preset.into_iter().flat_map(|preset| sized(0, Some(preset)));
    with_preset.chain(sized(1, None)).collect()
}

fn combinations(goals: &[Goal], count: usize) -> Vec<Vec<Goal>> {
    if count == 0 {
        return vec![Vec::new()];
    }
    let mut found = Vec::new();
    for (place, first) in goals.iter().enumerate() {
        for mut rest in combinations(&goals[place + 1..], count - 1) {
            rest.insert(0, *first);
            found.push(rest);
        }
    }
    found
}

fn done(status: Status) -> Done {
    match status {
        Status::Applied => Done::Applied,
        Status::Noop => Done::Noop,
        Status::Partial => Done::Partial,
        Status::Degraded => Done::Degraded,
        Status::Rejected | Status::ActionRequired => Done::Rejected,
        Status::Cancelled | Status::Interrupted => Done::Cancelled,
        Status::Failed
        | Status::PersistenceFailed
        | Status::Accepted
        | Status::Pending
        | Status::Running => Done::Failed,
    }
}

pub(crate) fn status(done: Done) -> Status {
    match done {
        Done::Applied => Status::Applied,
        Done::Noop => Status::Noop,
        Done::Partial => Status::Partial,
        Done::Degraded => Status::Degraded,
        Done::Rejected | Done::Skipped => Status::Rejected,
        Done::Cancelled => Status::Cancelled,
        Done::Failed | Done::Unattempted => Status::Failed,
    }
}

impl Outcome {
    pub fn ended(status: Done, reason: Reason) -> Self {
        Self {
            status,
            reason: Some(reason),
            saved: false,
            details: Map::new(),
        }
    }

    pub fn kept() -> Self {
        let mut details = Map::new();
        details.insert("saved".into(), true.into());
        details.insert("runtime_converged".into(), true.into());
        Self {
            status: Done::Noop,
            reason: None,
            saved: true,
            details,
        }
    }

    pub fn configured(answer: Answer, revision: Option<u64>) -> Self {
        let mut details = answer.outcome.details;
        if let Some(revision) = revision {
            details.insert("saved".into(), true.into());
            details.insert("committed_revision".into(), revision.into());
        }
        let saved = details.get("saved") == Some(&true.into());
        let status = done(answer.outcome.status);
        let text = |value: Option<&Value>| value.and_then(Value::as_str).map(str::to_owned);
        let reason = (!status.succeeded()).then(|| {
            text(details.get("reason"))
                .or_else(|| text(details.get("error").and_then(|error| error.get("code"))))
                .map_or_else(
                    || {
                        Cow::Borrowed(if saved {
                            "runtime_not_converged"
                        } else {
                            answer.outcome.status.as_str()
                        })
                    },
                    Cow::Owned,
                )
        });
        Self {
            status,
            reason,
            saved,
            details,
        }
    }
}

impl Fact {
    pub fn switched(&mut self, answer: &Answer, moved: bool, after: Option<Reason>) {
        let details = &answer.outcome.details;
        let text = |name: &str| {
            let text = details.get(name).and_then(Value::as_str);
            text.map(|text| Cow::Owned(text.to_owned()))
        };
        self.status = match answer.outcome.status {
            Status::Applied => Done::Degraded,
            Status::ActionRequired if moved => Done::Degraded,
            status => done(status),
        };
        self.reason = text("reason")
            .or_else(|| text("action"))
            .or(after)
            .or_else(|| Some(Cow::Borrowed(answer.outcome.status.as_str())));
    }

    pub fn deny(&mut self, denied: Denied) {
        self.status = Done::Rejected;
        self.reason = Some(denied.code);
        self.details.extend(explain(&denied.reasons));
    }

    fn to_json(&self) -> Value {
        let mut fact = Map::new();
        fact.insert("requested".into(), self.on.into());
        fact.insert("status".into(), self.status.as_str().into());
        fact.extend(self.details.clone());
        if let Some(reason) = &self.reason {
            fact.insert("reason".into(), reason.as_ref().into());
        }
        fact.into()
    }
}

impl Row {
    pub fn new(goal: Goal) -> Self {
        let fact = |(control, on)| Fact {
            control,
            on,
            status: Done::Unattempted,
            reason: None,
            details: Map::new(),
        };
        Self {
            goal,
            status: Done::Unattempted,
            reason: None,
            details: Map::new(),
            switches: goal.switches().into_iter().map(fact).collect(),
            observed: None,
        }
    }

    pub fn end(&mut self, outcome: Outcome) {
        self.status = outcome.status;
        self.reason = outcome.reason;
        self.details = outcome.details;
    }

    pub fn conclude(&mut self, ended: Option<(Done, &Reason)>) {
        let attempted = |fact: &Fact| fact.status != Done::Unattempted;
        if !self.switches.iter().any(attempted) {
            return;
        }
        if self.switches.iter().all(attempted) {
            (self.status, self.reason) =
                summary(self.switches.iter().map(|fact| (fact.status, &fact.reason)));
        } else if let Some((status, reason)) = ended {
            (self.status, self.reason) = (status, Some(reason.clone()));
        }
    }

    pub fn to_json(&self) -> Value {
        let mut row = Map::new();
        row.insert("intent".into(), self.goal.intent().into());
        row.insert("argument".into(), self.goal.argument());
        row.insert("status".into(), self.status.as_str().into());
        row.extend(self.details.clone());
        if let Some(reason) = &self.reason {
            row.insert("reason".into(), reason.as_ref().into());
        }
        if !self.switches.is_empty() {
            let controls = self
                .switches
                .iter()
                .map(|fact| (fact.control.as_str().to_owned(), fact.to_json()));
            row.insert("controls".into(), Value::Object(controls.collect()));
        }
        row.into()
    }

    fn receipt(&self) -> GoalReceipt {
        GoalReceipt {
            goal: self.goal,
            status: self.status,
            reason: self.reason.clone(),
            switches: self
                .switches
                .iter()
                .map(|fact| SwitchReceipt {
                    control: fact.control,
                    on: fact.on,
                    status: fact.status,
                    reason: fact.reason.clone(),
                })
                .collect(),
            observed: self.observed.clone(),
        }
    }
}

pub(crate) fn summary<'a>(
    ended: impl Iterator<Item = (Done, &'a Option<Reason>)> + Clone,
) -> (Done, Option<Reason>) {
    let severity = |status| match status {
        Done::Cancelled => 0,
        Done::Degraded => 1,
        Done::Failed => 2,
        Done::Partial => 3,
        Done::Rejected => 4,
        _ => 5,
    };
    let problems = ended.clone().filter(|(status, _)| !status.succeeded());
    let Some((worst, reason)) = problems.clone().min_by_key(|(status, _)| severity(*status)) else {
        let nothing = ended.clone().all(|(status, _)| status == Done::Noop);
        return (if nothing { Done::Noop } else { Done::Applied }, None);
    };
    let partly = problems.clone().count() < ended.count()
        || problems.clone().any(|(status, _)| status == Done::Partial);
    let status = match worst {
        Done::Cancelled => Done::Cancelled,
        _ if partly => Done::Partial,
        Done::Skipped => Done::Rejected,
        worst => worst,
    };
    (status, reason.clone())
}

pub(crate) fn concluded(rows: &[Row], omissions: &[Omission]) -> (Done, Option<Reason>) {
    let (status, reason) = summary(rows.iter().map(|row| (row.status, &row.reason)));
    if status.succeeded() && !omissions.is_empty() {
        let omitted = Cow::Borrowed("interpretation_omissions");
        return (Done::Partial, Some(omitted));
    }
    (status, reason)
}

pub(crate) fn receipt(status: Done, reason: Option<Reason>, rows: &[Row]) -> Receipt {
    Receipt {
        status,
        reason,
        goals: rows.iter().map(Row::receipt).collect(),
    }
}

pub(crate) fn languages(settings: &Settings) -> Value {
    let languages = &settings.intent.languages;
    let second = &languages.secondary_target_language;
    json!({
        "self_source": languages.source_language,
        "self_target": languages.target_language,
        "self_secondary_target": (!second.is_empty()).then_some(second),
        "peer_source": languages.effective_peer_source(),
        "peer_source_mode": languages.peer_source_mode.as_str(),
        "peer_target": languages.effective_peer_target(),
    })
}

pub(crate) fn presets(settings: &Settings) -> Value {
    let presets = &settings.intent.presets;
    let shown = presets.slots.iter().map(|slot| {
        let state = match &slot.configuration {
            _ if slot.invalid_configuration => "unavailable",
            None => "empty",
            Some(configuration) if settings.matches(configuration) => "matching",
            Some(_) => "modified",
        };
        json!({
            "slot": slot.slot,
            "revision": slot.revision,
            "active": presets.active_slot == Some(slot.slot),
            "state": state,
        })
    });
    shown.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRENCH: Goal = Goal::OwnTarget("fr");
    const SECOND: Goal = Goal::SecondTarget(Some("en"));
    const PRESET: Goal = Goal::Preset {
        slot: 1,
        revision: 1,
    };

    fn ended(status: Done, reason: Option<&'static str>) -> (Done, Option<Reason>) {
        (status, reason.map(Cow::Borrowed))
    }

    fn sum(rows: &[(Done, Option<Reason>)]) -> (Done, Option<Reason>) {
        summary(rows.iter().map(|(status, reason)| (*status, reason)))
    }

    #[test]
    fn the_worst_problem_names_the_whole() {
        let applied = ended(Done::Applied, None);
        let noop = ended(Done::Noop, None);
        let empty = ended(Done::Rejected, Some("empty_preset"));
        let slow = ended(Done::Degraded, Some("runtime_not_converged"));
        let consent = ended(Done::Skipped, Some("desktop_peer_consent_required"));
        assert_eq!(sum(&[noop.clone(), noop.clone()]), noop);
        assert_eq!(sum(&[noop, applied.clone()]), applied);
        assert_eq!(sum(std::slice::from_ref(&empty)), empty);
        assert_eq!(
            sum(&[empty.clone(), slow]),
            ended(Done::Degraded, Some("runtime_not_converged"))
        );
        assert_eq!(
            sum(&[applied, empty]),
            ended(Done::Partial, Some("empty_preset"))
        );
        assert_eq!(
            sum(&[consent]),
            ended(Done::Rejected, Some("desktop_peer_consent_required"))
        );
    }

    #[test]
    fn as_much_as_possible_is_tried_first_and_the_preset_stays_longest() {
        assert_eq!(
            choices(Some(PRESET), &[FRENCH, SECOND]),
            [
                vec![vec![PRESET, FRENCH, SECOND]],
                vec![vec![PRESET, FRENCH], vec![PRESET, SECOND]],
                vec![vec![PRESET]],
                vec![vec![FRENCH, SECOND]],
                vec![vec![FRENCH], vec![SECOND]],
            ]
        );
        assert_eq!(choices(None, &[FRENCH]), [vec![vec![FRENCH]]]);
    }

    #[test]
    fn languages_change_together_or_not_at_all() {
        let mut settings = Settings::default();
        let languages = &mut settings.intent.languages;
        languages.source_language = "ko".to_owned();
        languages.target_language = "en".to_owned();
        languages.peer_target_language = "ko".to_owned();
        let swapped = candidate(&settings, &[FRENCH, SECOND]).ok().unwrap();
        let languages = &swapped.settings.intent.languages;
        assert_eq!(languages.target_language, "fr");
        assert_eq!(languages.secondary_target_language, "en");
        let refused =
            |settings: &Settings, goals: &[Goal]| candidate(settings, goals).err().unwrap().code;
        assert_eq!(refused(&settings, &[SECOND]), "duplicate_target_language");
        assert_eq!(refused(&settings, &[PRESET, FRENCH]), "empty_preset");
        settings.intent.languages.peer_target_language.clear();
        assert_eq!(
            refused(&settings, &[FRENCH]),
            "preset_managed_peer_target_would_change"
        );
    }
}
