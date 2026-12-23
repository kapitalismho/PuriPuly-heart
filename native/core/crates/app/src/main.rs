mod command_line;
mod convert;
mod core;
mod demand;
mod greetings;
mod hearing;
mod journal;
mod mute;
mod parts;
mod turns;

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
}

fn main() -> ExitCode {
    let arguments = Arguments::parse();
    if arguments.version {
        println!("{CORE_VERSION}");
        return ExitCode::SUCCESS;
    }
    let code = match arguments.command {
        Some(Command::Cli { arguments }) => puripuly_cli::run(arguments, command_line::ThisUser),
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
        None => {
            let _ = Arguments::command().print_help();
            return USAGE.into();
        }
    };
    u8::try_from(code).unwrap_or(u8::MAX).into()
}
