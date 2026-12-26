use crate::machine::Note;

pub fn write(note: &Note) {
    match note {
        Note::ProgramStarted => log::info!("[VoiceInput] Controller input started"),
        Note::ProgramFailed(reason) => {
            log::info!("[VoiceInput] Controller input ended reason={reason}");
        }
        Note::Lost(reason) => log::info!("[VoiceInput] Controller lost reason={reason}"),
    }
}
