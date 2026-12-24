mod accounts;
mod command_line;
mod contract;
mod convert;
mod core;
mod demand;
mod greetings;
mod hearing;
mod journal;
mod launch;
mod link;
mod mute;
mod parts;
mod photos;
mod puri;
mod relay;
mod surroundings;
mod turns;
mod voice;

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{CommandFactory, Parser, Subcommand};
use puripuly_host::HostConfig;
use puripuly_messages::CORE_VERSION;

const USAGE: u8 = 2;

#[derive(Parser)]
#[command(name = "puripuly-heart", disable_help_subcommand = true)]
struct Arguments {
    #[arg(long, help = "Print version and exit")]
    version: bool,
    #[arg(long, help = "Path to settings JSON (default: user config dir)")]
    config: Option<PathBuf>,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    #[command(about = "Control the running application", disable_help_flag = true)]
    Cli {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        arguments: Vec<OsString>,
    },
    #[command(about = "Run the application core")]
    RunHeadless {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long, hide = true)]
        ready_file: Option<PathBuf>,
        #[arg(long, hide = true)]
        attended: bool,
    },
    #[command(about = "Turn WAV files into segments and text")]
    Recognize(Box<puripuly_recognize::Arguments>),
    #[command(hide = true)]
    Rehearse(puripuly_rehearse::Arguments),
    #[command(hide = true)]
    TranslatePhoto(puripuly_translate_photo::Arguments),
    #[command(name = puripuly_link::SUBCOMMAND, hide = true)]
    CarryDirectLink {
        #[arg(long)]
        bootstrap: Vec<String>,
    },
    #[command(about = "Write the files Relay shares with the app", hide = true)]
    WriteRelayContract { directory: PathBuf },
}

fn main() -> ExitCode {
    let arguments = Arguments::parse();
    if arguments.version {
        println!("{CORE_VERSION}");
        return ExitCode::SUCCESS;
    }
    let code = match arguments.command {
        Some(Command::Cli { arguments: words }) if arguments.config.is_none() => {
            puripuly_cli::run(words, command_line::ThisUser)
        }
        Some(Command::RunHeadless {
            config,
            ready_file,
            attended,
        }) => core::run(HostConfig {
            settings: config.or(arguments.config),
            attended,
            ready_file,
            ..HostConfig::default()
        }),
        Some(Command::Recognize(arguments)) => puripuly_recognize::run(*arguments),
        Some(Command::Rehearse(arguments)) => puripuly_rehearse::run(arguments),
        Some(Command::TranslatePhoto(arguments)) => {
            puripuly_translate_photo::run(arguments, photos::sign_in)
        }
        Some(Command::CarryDirectLink { bootstrap }) => puripuly_link::run_helper(bootstrap),
        Some(Command::WriteRelayContract { directory }) => contract::write(&directory),
        Some(Command::Cli { .. }) | None => {
            let _ = Arguments::command().print_help();
            return USAGE.into();
        }
    };
    u8::try_from(code).unwrap_or(u8::MAX).into()
}
