use std::fmt::{Display, Formatter};

use puripuly_base::speech::{Outcome, SpeechId};
use puripuly_base::{Channel, Failure};

use crate::machine::{Closing, Note, RELEASED_WITHIN_MS, WAITING_MS};

pub(crate) fn write(channel: Channel, note: &Note) {
    let name = match channel {
        Channel::Own => "self",
        Channel::Peer => "peer",
    };
    match note {
        Note::Ready {
            session,
            choice,
            member,
            after_ms,
            resumes,
        } => log::info!(
            "[Recognition] {} channel={name} provider={} member={} epoch={} ready_ms={after_ms}",
            if *resumes {
                "stream_resumed"
            } else {
                "session_ready"
            },
            choice.recognizer.provider,
            member.as_deref().unwrap_or("none"),
            session.0,
        ),
        Note::FirstSound {
            segment,
            session,
            choice,
            since_end_ms,
        } => log::info!(
            "[Recognition] payload_received channel={name} utterance_id={} provider={} epoch={} \
             since_end_ms={}",
            segment.number,
            choice.recognizer.provider,
            session.0,
            OrNone(*since_end_ms),
        ),
        Note::Closed(closing) => closed(channel, name, closing),
        Note::Retired {
            session,
            choice,
            cause,
            resumes,
        } => log::info!(
            "[Recognition] session_retired channel={name} provider={} epoch={} cause={cause} \
             recovery={}",
            choice.recognizer.provider,
            session.0,
            if *resumes { "next_frame" } else { "none" },
        ),
        Note::Refused {
            choice,
            failure,
            attempts,
            next_in_ms,
        } => log::warn!(
            "[Recognition] attempt_failed channel={name} provider={} cause={} category={:?} \
             failure_id={} attempts={attempts} next_in_ms={}",
            choice.recognizer.provider,
            cause_of(failure),
            failure.category,
            failure.id,
            OrNone(*next_in_ms),
        ),
        Note::Unreleased { session, choice } => log::error!(
            "[Recognition] session_not_released channel={name} provider={} epoch={} \
             cause=provider_resource_quarantined waited_ms={RELEASED_WITHIN_MS}",
            choice.recognizer.provider,
            session.0,
        ),
        Note::Recovered { choice } => log::info!(
            "[Recognition] recovered channel={name} provider={}",
            choice.recognizer.provider,
        ),
    }
}

fn closed(channel: Channel, name: &str, closing: &Closing) {
    let provider = &closing.choice.recognizer.provider;
    let (outcome, authority, failure) = match &closing.outcome {
        Outcome::Final(_) => ("final", "final", None),
        Outcome::Partial(_, failure) => ("degraded", "degraded", Some(failure)),
        Outcome::Empty => ("empty", "none", None),
        Outcome::Suppressed => ("suppressed", "none", None),
        Outcome::Failed(failure) => ("failed", "none", Some(failure)),
        Outcome::Expired => ("expired", "none", None),
        Outcome::Cancelled => ("cancelled", "none", None),
        Outcome::Streamed => ("streamed", "none", None),
    };
    let epoch = OrNone(closing.session.map(|session| session.0));
    let cause = match (&closing.outcome, channel) {
        (Outcome::Expired, Channel::Own) => "recognition_admission_timeout",
        (Outcome::Expired, Channel::Peer) => "expired_before_recognition",
        _ => failure.map_or("none", cause_of),
    };
    let segment = match closing.speech {
        SpeechId::Segment(segment) => segment,
        SpeechId::Unit { stream, number, .. } => {
            log::info!(
                "[Recognition] unit_final channel={name} provider={provider} epoch={epoch} \
                 stream={stream} unit={number} outcome={outcome} cause={cause} unit_ms={}",
                OrNone(closing.open_ms),
            );
            return;
        }
    };
    log::info!(
        "[Recognition] terminal channel={name} utterance_id={} provider={provider} epoch={epoch} \
         outcome={outcome} cause={cause} text_authority={authority} successful_payloads={} \
         successful_samples={} successful_bytes={} content_bytes={} context_bytes={} \
         sealed_wait_ms={} ttl_ms={WAITING_MS} final_wait_ms={} recovery_pending={} \
         continued_segments={}",
        segment.number,
        closing.payloads,
        closing.samples,
        closing.samples * 2,
        closing.content * 2,
        (closing.samples - closing.content) * 2,
        OrNone(closing.waited_ms),
        OrNone(closing.result_ms),
        u8::from(closing.recovering),
        closing.joined,
    );
}

fn cause_of(failure: &Failure) -> &str {
    failure.code.strip_prefix("stt.").unwrap_or(&failure.code)
}

struct OrNone(Option<u64>);

impl Display for OrNone {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(value) => value.fmt(formatter),
            None => formatter.write_str("none"),
        }
    }
}
