use std::path::PathBuf;

use clap::{Args, ValueEnum};
use puripuly_base::Channel;

#[derive(Clone, Debug, Args)]
#[command(
    long_about = "Turn WAV files into segments and text, with the rules and services of Talk (self) and Listen (peer), and print one JSON object per line.\n\nNo running application is needed and no saved key is read: keys of cloud services come from SONIOX_API_KEY, DEEPGRAM_API_KEY, GEMINI_API_KEY, ELEVENLABS_API_KEY, ALIBABA_API_KEY_BEIJING, ALIBABA_API_KEY_SINGAPORE and CUSTOM_STT_API_KEY. Every \"at\" counts seconds since the program started, \"start\" and \"end\" count seconds of sound. In real time, \"turn\" lines tell what the conversation would show; a later line with the same number replaces it."
)]
pub struct Arguments {
    #[arg(
        help = "WAV files; without any, one path per line is read from standard input, or {\"file\": PATH, \"whole\": true, \"real_time\": true}"
    )]
    pub files: Vec<PathBuf>,
    #[arg(
        long = "channel",
        value_enum,
        value_name = "CHANNEL",
        default_value = "self",
        help = "Whose rules cut the sound; given twice, both hear each file at the same time"
    )]
    pub channels: Vec<Side>,
    #[arg(long, help = "Spoken language, e.g. ko (default: from the settings)")]
    pub language: Option<String>,
    #[arg(
        long,
        help = "Recognition provider ID, e.g. local_gigaam or soniox (default: from the settings)"
    )]
    pub provider: Option<String>,
    #[arg(long, help = "GPU for local GPU models, e.g. vulkan:0")]
    pub device: Option<String>,
    #[arg(
        long = "word",
        value_name = "WORD",
        help = "Recognition hint; may be repeated"
    )]
    pub words: Vec<String>,
    #[arg(
        long,
        help = "Settings file to start from; it is only read (default: the default settings)"
    )]
    pub settings: Option<PathBuf>,
    #[arg(
        long,
        help = "Folder with the installed local models (default: the user's)"
    )]
    pub models: Option<PathBuf>,
    #[arg(
        long,
        value_name = "FILE",
        help = "GGUF model to use in place of the provider's installed one"
    )]
    pub model_file: Option<PathBuf>,
    #[arg(long, help = "Speech worker for models of transcribe.cpp")]
    pub worker: Option<PathBuf>,
    #[arg(long, help = "Speech worker for Kanaria and TinyASR")]
    pub transducer_worker: Option<PathBuf>,
    #[arg(
        long,
        conflicts_with = "whole",
        help = "Only cut the sound, recognize nothing"
    )]
    pub segments: bool,
    #[arg(long, help = "Recognize each file as one segment")]
    pub whole: bool,
    #[arg(
        long,
        help = "Let the sound arrive at the speed it was spoken; always so for cloud services"
    )]
    pub real_time: bool,
    #[arg(long, help = "Print the log lines too")]
    pub log: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Side {
    #[value(name = "self")]
    Own,
    Peer,
}

impl From<Side> for Channel {
    fn from(side: Side) -> Self {
        match side {
            Side::Own => Self::Own,
            Side::Peer => Self::Peer,
        }
    }
}
