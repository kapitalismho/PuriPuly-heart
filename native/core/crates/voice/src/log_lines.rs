use crate::machine::Note;

pub fn write(note: &Note) {
    let because = |reason: &Option<crate::plan::Reason>| {
        reason
            .as_ref()
            .map_or_else(String::new, |reason| format!(" reason={reason}"))
    };
    match note {
        Note::ProgramStarted => log::info!("[VoiceInput] Controller input started"),
        Note::ProgramFailed(reason) => {
            log::info!("[VoiceInput] Controller input ended reason={reason}");
        }
        Note::Lost(reason) => log::info!("[VoiceInput] Controller lost reason={reason}"),
        Note::Ended(turn, kind, reason) => {
            log::info!("[VoiceInput] Command {turn} {kind} reason={reason}");
        }
        Note::Decided(turn, decision) => log::info!(
            "[VoiceInput] Command {turn} {} route={}{}",
            decision.status,
            decision.route.unwrap_or("none"),
            because(&decision.reason)
        ),
        Note::CarriedOut(turn, status, reason) => {
            log::info!("[VoiceInput] Command {turn} {status}{}", because(reason));
        }
    }
}
