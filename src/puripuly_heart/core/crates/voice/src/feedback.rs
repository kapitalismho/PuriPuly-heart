use puripuly_messages::{Message, Phrase, Value, VoiceLine, VoiceOutcome};
use puripuly_settings::LANGUAGES;
use puripuly_view::render;

use crate::plan::{Control, Done, Goal, GoalReceipt, Observed, Reason, Receipt, Turn, Verdict};

const BETWEEN: &str = " · ";
const FAILED: &str = "failed";
const LOST: &str = "input_lost";
const SILENT: [&str; 7] = [
    "outside",
    "brush",
    "superseded",
    "disabled",
    "hand_changed",
    "input_retired",
    "host_stopping",
];
pub(crate) const KNOWN_REASONS: [&str; 23] = [
    "desktop_peer_consent_required",
    "configuration_unavailable",
    "empty_preset",
    "invalid_snapshot_resave",
    "audio_test_active",
    "overlay_unavailable",
    "peer_capture_unavailable",
    "duplicate_target_language",
    "execution_timeout",
    "state_changed",
    "interpretation_omissions",
    "runtime_not_converged",
    "tracking",
    "input",
    "input_lost",
    "limit",
    "microphone_not_ready",
    "microphone_failed",
    "microphone_interrupted",
    "recognition_failed",
    "classifier_failed",
    "classification_refused",
    "connect_voice_classifier",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cue {
    Ready,
    Applied,
    TurnedOff,
    Check,
}

impl Cue {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Applied => "applied",
            Self::TurnedOff => "turned_off",
            Self::Check => "check",
        }
    }

    pub fn pulse(self) -> &'static str {
        match self {
            Self::TurnedOff => Self::Applied.as_str(),
            cue => cue.as_str(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Text(Vec<Words>);

#[derive(Clone, Debug, PartialEq, Eq)]
enum Words {
    Joined(Vec<Message>),
    SwitchedOn(Vec<Message>),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct End {
    pub cue: Option<Cue>,
    pub status: Option<Text>,
    pub failure: Option<Text>,
    pub result: Option<VoiceOutcome>,
}

impl Text {
    pub fn lines(&self, locale: &str) -> Vec<String> {
        let joined = |parts: &[Message]| {
            let parts: Vec<_> = parts.iter().map(|part| render(locale, part)).collect();
            parts.join(BETWEEN)
        };
        let lines = self.0.iter().map(|words| match words {
            Words::Joined(parts) => joined(parts),
            Words::SwitchedOn(items) => {
                render(locale, &text("status_on").with("items", joined(items)))
            }
        });
        lines.collect()
    }
}

struct Line {
    text: Message,
    subject: Message,
    status: Done,
    reason: Option<Reason>,
    saved: bool,
}

fn text(id: &str) -> Message {
    Message::new(format!("voice.feedback.{id}"))
}

fn known_reason(reason: &str) -> Option<Message> {
    KNOWN_REASONS
        .contains(&reason)
        .then(|| text(&format!("reason.{reason}")))
}

fn language(code: &str) -> Value {
    if LANGUAGES.iter().any(|language| language.code == code) {
        Message::new(format!("language.{code}")).into()
    } else {
        code.into()
    }
}

fn switched(control: Control, on: bool) -> Message {
    let on = if on { "on" } else { "off" };
    text(&format!("control.{}.{on}", control.as_str()))
}

fn item(control: Control) -> Message {
    text(&format!("item.{}", control.as_str()))
}

fn preset(slot: u8) -> Message {
    text("preset").with("slot", i64::from(slot))
}

fn effect(goal: Goal) -> Option<Message> {
    Some(match goal {
        Goal::Preset { slot, .. } => preset(slot),
        Goal::BothLanguages(code) | Goal::OwnTarget(code) => {
            text("self_target").with("language", language(code))
        }
        Goal::PeerSource(code) => text("peer_source").with("language", language(code)),
        Goal::PeerAuto => text("peer_auto"),
        Goal::SecondTarget(None) => text("second_target_off"),
        Goal::SecondTarget(Some(code)) => text("second_target").with("language", language(code)),
        Goal::Switch(..) | Goal::All(_) | Goal::Status => return None,
    })
}

fn subject(goal: Goal) -> Message {
    match goal {
        Goal::Preset { slot, .. } => preset(slot),
        Goal::BothLanguages(_)
        | Goal::OwnTarget(_)
        | Goal::PeerSource(_)
        | Goal::PeerAuto
        | Goal::SecondTarget(_) => text("item.languages"),
        Goal::Switch(..) | Goal::All(_) | Goal::Status => text("item.request"),
    }
}

fn failure_reason(status: Done, reason: Option<&Reason>) -> Option<Reason> {
    reason.filter(|_| !status.succeeded()).cloned()
}

fn lines(receipt: &Receipt) -> Vec<Line> {
    let mut lines = Vec::new();
    for row in receipt.goals.iter().filter(|row| row.goal != Goal::Status) {
        if !row.switches.is_empty() {
            let tried = row.switches.iter();
            lines.extend(
                tried
                    .filter(|switch| switch.status != Done::Unattempted)
                    .map(|switch| Line {
                        text: switched(switch.control, switch.on),
                        subject: item(switch.control),
                        status: switch.status,
                        reason: failure_reason(switch.status, switch.reason.as_ref()),
                        saved: switch.status == Done::Degraded && switch.on,
                    }),
            );
            continue;
        }
        if row.status == Done::Unattempted {
            continue;
        }
        let subject = subject(row.goal);
        let effect = effect(row.goal).unwrap_or_else(|| subject.clone());
        let text = if row.status.succeeded() {
            effect.clone()
        } else {
            subject
        };
        lines.push(Line {
            text,
            subject: effect,
            status: row.status,
            reason: failure_reason(row.status, row.reason.as_ref()),
            saved: row.status == Done::Degraded,
        });
    }
    lines
}

fn used_current_settings(receipt: &Receipt, lines: &[Line]) -> bool {
    let unapplied =
        |row: &GoalReceipt| matches!(row.goal, Goal::Preset { .. }) && !row.status.succeeded();
    lines.iter().any(|line| line.status.succeeded()) && receipt.goals.iter().any(unapplied)
}

fn status_parts(observed: &Observed) -> Vec<Message> {
    let controls = observed.controls.iter();
    observed
        .preset
        .map(preset)
        .into_iter()
        .chain([spoken_languages(observed)])
        .chain(controls.map(|(control, on)| switched(*control, *on)))
        .collect()
}

fn spoken_languages(observed: &Observed) -> Message {
    text("status_languages")
        .with("source", language(&observed.source))
        .with("target", language(&observed.target))
}

fn observation(receipt: &Receipt) -> Option<&Observed> {
    let mut asked = receipt.goals.iter().filter(|row| row.goal == Goal::Status);
    asked.find_map(|row| row.observed.as_ref())
}

fn status_text(observed: &Observed) -> Text {
    let on: Vec<_> = observed
        .controls
        .iter()
        .filter(|(_, on)| *on)
        .map(|(control, _)| item(*control))
        .collect();
    let switches = if on.is_empty() {
        Words::Joined(vec![text("status_all_off")])
    } else {
        Words::SwitchedOn(on)
    };
    Text(vec![
        Words::Joined(vec![spoken_languages(observed)]),
        switches,
    ])
}

fn failure_text(result: &VoiceOutcome, goals: &[Line]) -> Option<Text> {
    let message = |phrase: &Phrase| match phrase {
        Phrase::Message(message) => Some(message.clone()),
        Phrase::Text(_) => None,
    };
    let note = result.note.as_ref().and_then(message);
    let Some(failed) = result.lines.iter().find(|line| line.kind == FAILED) else {
        return note.map(|note| Text(vec![Words::Joined(vec![note])]));
    };
    let what = message(&failed.text)?;
    let unexplained = goals.iter().any(|goal| goal.subject == what);
    let why = failed.reason.as_ref().and_then(message);
    let why = why.or_else(|| unexplained.then(|| text("not_applied")));
    let said = [what].into_iter().chain(why);
    Some(Text(match note {
        Some(note) => vec![Words::Joined(said.collect()), Words::Joined(vec![note])],
        None => said.map(|part| Words::Joined(vec![part])).collect(),
    }))
}

fn is_silent(reason: Option<&Reason>) -> bool {
    reason.is_some_and(|reason| SILENT.contains(&&**reason))
}

fn done_cue(receipt: &Receipt) -> Cue {
    let mut asked = false;
    for row in &receipt.goals {
        let on = match row.goal {
            Goal::Status => continue,
            Goal::Switch(..) | Goal::All(_) => row.switches.iter().any(|switch| switch.on),
            goal => goal != Goal::SecondTarget(None),
        };
        if on {
            return Cue::Applied;
        }
        asked = true;
    }
    if asked { Cue::TurnedOff } else { Cue::Applied }
}

pub fn executed(turn: Turn, receipt: &Receipt) -> End {
    if receipt.status == Done::Cancelled && is_silent(receipt.reason.as_ref()) {
        return End::default();
    }
    let goals = lines(receipt);
    let result = execution_result(turn, receipt, &goals);
    let cue = if receipt.status.succeeded() {
        done_cue(receipt)
    } else {
        Cue::Check
    };
    End {
        cue: Some(cue),
        status: observation(receipt).map(status_text),
        failure: (cue == Cue::Check)
            .then(|| failure_text(&result, &goals))
            .flatten(),
        result: Some(result),
    }
}

pub fn undecided(turn: Turn, verdict: &Verdict) -> End {
    let explained = |reason: &Reason| {
        let known = matches!(
            &**reason,
            "classification_refused" | "connect_voice_classifier"
        );
        known.then(|| known_reason(reason)).flatten()
    };
    match verdict {
        Verdict::Rejected(reason) => {
            let what = text("not_understood");
            failed(turn, line(what, Done::Failed, explained(reason)))
        }
        Verdict::Unavailable(reason) => {
            let what = text("reason.classifier_failed");
            failed(turn, line(what, Done::Failed, explained(reason)))
        }
        Verdict::Cancelled(reason) if reason == LOST => ended(turn, reason),
        Verdict::Cancelled(_) | Verdict::Accepted(_) => End::default(),
    }
}

pub fn ended(turn: Turn, reason: &Reason) -> End {
    if is_silent(Some(reason)) {
        return End::default();
    }
    failed(turn, failure(Some(reason)))
}

fn failed(turn: Turn, line: VoiceLine) -> End {
    let result = outcome(turn, vec![line], None);
    End {
        cue: Some(Cue::Check),
        status: None,
        failure: failure_text(&result, &[]),
        result: Some(result),
    }
}

fn line(text: Message, kind: Done, reason: Option<Message>) -> VoiceLine {
    let kind = match kind {
        Done::Applied => "applied",
        Done::Noop => "noop",
        _ => FAILED,
    };
    VoiceLine {
        text: Phrase::Message(text),
        kind: kind.to_owned(),
        reason: reason.map(Phrase::Message),
    }
}

fn failure(reason: Option<&Reason>) -> VoiceLine {
    let known = reason.and_then(|reason| known_reason(reason));
    line(
        known.unwrap_or_else(|| text("not_applied")),
        Done::Failed,
        None,
    )
}

fn outcome(turn: Turn, lines: Vec<VoiceLine>, note: Option<Message>) -> VoiceOutcome {
    VoiceOutcome {
        id: turn.to_string(),
        lines,
        note: note.map(Phrase::Message),
    }
}

fn goal_result(goal: &Line) -> VoiceLine {
    if goal.status.succeeded() {
        return line(goal.text.clone(), goal.status, None);
    }
    let known = goal.reason.as_ref().and_then(|reason| known_reason(reason));
    let why = known.or_else(|| goal.saved.then(|| text("reason.runtime_not_converged")));
    line(goal.subject.clone(), Done::Failed, why)
}

fn execution_result(turn: Turn, receipt: &Receipt, goals: &[Line]) -> VoiceOutcome {
    if goals.is_empty() {
        if let Some(observed) = observation(receipt).filter(|_| receipt.status == Done::Applied) {
            let facts = status_parts(observed).into_iter().map(|part| VoiceLine {
                text: Phrase::Message(part),
                kind: "fact".to_owned(),
                reason: None,
            });
            return outcome(turn, facts.collect(), None);
        }
        let only = match receipt.status {
            Done::Applied => line(text("done"), Done::Applied, None),
            Done::Noop => line(text("noop"), Done::Noop, None),
            _ => failure(receipt.reason.as_ref()),
        };
        return outcome(turn, vec![only], None);
    }
    let note = if used_current_settings(receipt, goals) {
        Some(text("using_current"))
    } else if receipt.reason.as_deref() == Some("interpretation_omissions") {
        known_reason("interpretation_omissions")
    } else {
        None
    };
    let mut lines: Vec<_> = goals.iter().map(goal_result).collect();
    let explained = note.is_some() || lines.iter().any(|line| line.kind == FAILED);
    if !receipt.status.succeeded() && !explained {
        lines.push(failure(receipt.reason.as_ref()));
    }
    outcome(turn, lines, note)
}
