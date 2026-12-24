use puripuly_messages::{Message, Phrase, Value, VoiceLine, VoiceOutcome};
use puripuly_settings::LANGUAGES;

use crate::plan::{
    Control, Decision, Done, Goal, GoalReceipt, Observed, Reason, Receipt, Turn, Verdict,
};

pub const READY_MS: u64 = 8_000;
pub const PENDING_MS: u64 = 20_000;
const CANCELLED_MS: u64 = 1_500;
const OUTCOME_MS: u64 = 4_000;
const STATUS_MS: u64 = 3_000;
const SHOWN_EFFECTS: usize = 2;

const SILENT: [&str; 6] = [
    "outside",
    "brush",
    "superseded",
    "disabled",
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
    Check,
}

impl Cue {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Applied => "applied",
            Self::Check => "check",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Feedback {
    pub cue: Option<Cue>,
    pub notice: Option<Notice>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Notice {
    pub parts: Vec<Message>,
    pub ttl_ms: u64,
}

impl Notice {
    pub fn new(id: &str, ttl_ms: u64) -> Self {
        Self {
            parts: vec![text(id)],
            ttl_ms,
        }
    }
}

struct Line {
    text: Message,
    subject: Message,
    status: Done,
    reason: Option<Reason>,
}

fn text(id: &str) -> Message {
    Message::new(format!("voice.feedback.{id}"))
}

fn known_reason(reason: &str) -> Option<Message> {
    KNOWN_REASONS
        .contains(&reason)
        .then(|| text(&format!("reason.{reason}")))
}

fn why(reason: Option<&Reason>) -> Message {
    reason
        .and_then(|reason| known_reason(reason))
        .unwrap_or_else(|| text("reason.default"))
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
                        subject: text(&format!("item.{}", switch.control.as_str())),
                        status: switch.status,
                        reason: failure_reason(switch.status, switch.reason.as_ref()),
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
        });
    }
    lines
}

fn used_current_settings(receipt: &Receipt, lines: &[Line]) -> bool {
    let unapplied =
        |row: &GoalReceipt| matches!(row.goal, Goal::Preset { .. }) && !row.status.succeeded();
    lines.iter().any(|line| line.status.succeeded()) && receipt.goals.iter().any(unapplied)
}

fn summary(receipt: &Receipt) -> Vec<Message> {
    let lines = lines(receipt);
    let mut parts: Vec<_> = lines
        .iter()
        .filter(|line| line.status == Done::Applied)
        .take(SHOWN_EFFECTS)
        .map(|line| line.text.clone())
        .collect();
    if let Some(problem) = lines.iter().find(|line| !line.status.succeeded()) {
        parts.push(
            text("blocked")
                .with("item", problem.text.clone())
                .with("reason", why(problem.reason.as_ref())),
        );
    }
    if used_current_settings(receipt, &lines) {
        parts.push(text("using_current"));
    }
    if parts.is_empty() {
        parts.push(match receipt.status {
            Done::Applied => text("done"),
            Done::Noop => text("noop"),
            _ => why(receipt.reason.as_ref()),
        });
    }
    parts
}

fn status_parts(observed: &Observed) -> Vec<Message> {
    let languages = text("status_languages")
        .with("source", language(&observed.source))
        .with("target", language(&observed.target));
    let controls = observed.controls.iter();
    observed
        .preset
        .map(preset)
        .into_iter()
        .chain([languages])
        .chain(controls.map(|(control, on)| switched(*control, *on)))
        .collect()
}

fn only_status(receipt: &Receipt) -> Option<&Observed> {
    let asked = receipt.goals.iter().all(|row| row.goal == Goal::Status);
    receipt
        .goals
        .first()
        .filter(|_| asked && receipt.status == Done::Applied)
        .and_then(|row| row.observed.as_ref())
}

fn is_silent(status: Done, reason: Option<&Reason>) -> bool {
    status == Done::Cancelled && reason.is_some_and(|reason| SILENT.contains(&&**reason))
}

pub fn executed(receipt: &Receipt, line_visible: bool) -> Feedback {
    if is_silent(receipt.status, receipt.reason.as_ref()) {
        return Feedback::default();
    }
    let notice = |parts, ttl_ms| line_visible.then_some(Notice { parts, ttl_ms });
    if let Some(observed) = only_status(receipt) {
        return Feedback {
            cue: (!line_visible).then_some(Cue::Check),
            notice: notice(status_parts(observed), STATUS_MS),
        };
    }
    Feedback {
        cue: match receipt.status {
            Done::Applied => Some(Cue::Applied),
            Done::Noop => (!line_visible).then_some(Cue::Applied),
            _ => Some(Cue::Check),
        },
        notice: notice(summary(receipt), OUTCOME_MS),
    }
}

pub fn listening(line_visible: bool) -> Feedback {
    Feedback {
        cue: Some(Cue::Ready),
        notice: line_visible.then(|| Notice::new("listening", READY_MS)),
    }
}

pub fn ended(reason: &Reason, cancelled: bool, line_visible: bool) -> Feedback {
    if cancelled && SILENT.contains(&&**reason) {
        let told = line_visible && reason == "outside";
        return Feedback {
            cue: None,
            notice: told.then(|| Notice::new("canceled", CANCELLED_MS)),
        };
    }
    Feedback {
        cue: Some(Cue::Check),
        notice: line_visible.then(|| Notice {
            parts: vec![why(Some(reason))],
            ttl_ms: OUTCOME_MS,
        }),
    }
}

fn line(text: Message, kind: Done, reason: Option<Message>) -> VoiceLine {
    let kind = match kind {
        Done::Applied => "applied",
        Done::Noop => "noop",
        _ => "failed",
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

pub fn execution_result(turn: Turn, receipt: &Receipt) -> Option<VoiceOutcome> {
    if is_silent(receipt.status, receipt.reason.as_ref()) {
        return None;
    }
    if let Some(observed) = only_status(receipt) {
        let facts = status_parts(observed).into_iter().map(|part| VoiceLine {
            text: Phrase::Message(part),
            kind: "fact".to_owned(),
            reason: None,
        });
        return Some(outcome(turn, facts.collect(), None));
    }
    let goals = lines(receipt);
    if goals.is_empty() {
        let only = match receipt.status {
            Done::Applied => line(text("done"), Done::Applied, None),
            Done::Noop => line(text("noop"), Done::Noop, None),
            _ => failure(receipt.reason.as_ref()),
        };
        return Some(outcome(turn, vec![only], None));
    }
    let note = if used_current_settings(receipt, &goals) {
        Some(text("using_current"))
    } else if receipt.reason.as_deref() == Some("interpretation_omissions") {
        known_reason("interpretation_omissions")
    } else {
        None
    };
    let lines = goals.into_iter().map(|goal| {
        if goal.status.succeeded() {
            line(goal.text, goal.status, None)
        } else {
            let reason = goal.reason.as_ref().and_then(|reason| known_reason(reason));
            line(goal.subject, goal.status, reason)
        }
    });
    Some(outcome(turn, lines.collect(), note))
}

pub fn decision_result(turn: Turn, decision: &Decision) -> Option<VoiceOutcome> {
    let (Verdict::Rejected(reason) | Verdict::Unavailable(reason)) = &decision.verdict else {
        return None;
    };
    let explained = matches!(
        &**reason,
        "classification_refused" | "connect_voice_classifier"
    );
    let why = known_reason(reason).filter(|_| explained);
    let lines = vec![line(text("not_understood"), Done::Failed, why)];
    Some(outcome(turn, lines, None))
}

pub fn ended_result(turn: Turn, reason: &Reason) -> Option<VoiceOutcome> {
    if SILENT.contains(&&**reason) {
        return None;
    }
    Some(outcome(turn, vec![failure(Some(reason))], None))
}
