mod accounts;
mod command_line;
mod contract;
mod convert;
mod core;
mod demand;
mod greetings;
mod hearing;
mod installer;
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
use puripuly_base::paths;
use puripuly_host::{CloseWindow, HostConfig};
use puripuly_messages::CORE_VERSION;
use windows::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};

use command_line::ThisUser;

const USAGE: u8 = 2;
const INTERRUPTED: i32 = 130;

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
        #[arg(long, hide = true, requires = "attended")]
        attach_only: bool,
        #[arg(
            long,
            hide = true,
            requires = "attended",
            conflicts_with = "attach_only"
        )]
        reset_damaged_settings: bool,
        #[arg(long, hide = true, conflicts_with = "attended")]
        attach_console: bool,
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
    #[command(about = "Store the choice made in Setup", hide = true)]
    InstallerTelemetryPreference { preference: installer::Preference },
    #[command(about = "Write what Setup is built from", hide = true)]
    WriteInstallerData { file: PathBuf },
}

fn end_when_asked() -> Option<CloseWindow> {
    CloseWindow::open(Some(Box::new(|| std::process::exit(INTERRUPTED)))).ok()
}

fn exit(code: i32) -> ExitCode {
    u8::try_from(code).unwrap_or(u8::MAX).into()
}

pub fn cli() -> i32 {
    let words = std::env::args_os().skip(1);
    puripuly_cli::run(words, ThisUser::default())
}

pub fn core() -> ExitCode {
    let arguments = Arguments::parse();
    if arguments.version {
        println!("{CORE_VERSION}");
        return ExitCode::SUCCESS;
    }
    let code = match arguments.command {
        Some(Command::Cli { arguments: words }) if arguments.config.is_none() => {
            let window = end_when_asked();
            puripuly_cli::run(words, ThisUser { window })
        }
        Some(Command::RunHeadless {
            config,
            ready_file,
            attended,
            attach_only,
            reset_damaged_settings,
            attach_console,
        }) => {
            if attach_console {
                let _ = unsafe { AttachConsole(ATTACH_PARENT_PROCESS) };
            }
            let config = HostConfig {
                attach_only,
                settings: config.or(arguments.config),
                attended,
                ready_file,
                ..HostConfig::default()
            };
            core::run(config, reset_damaged_settings)
        }
        Some(Command::Recognize(arguments)) => {
            let _window = end_when_asked();
            puripuly_recognize::run(*arguments)
        }
        Some(Command::Rehearse(arguments)) => {
            let _window = end_when_asked();
            puripuly_rehearse::run(arguments)
        }
        Some(Command::TranslatePhoto(arguments)) => {
            let _window = end_when_asked();
            puripuly_translate_photo::run(arguments, photos::sign_in)
        }
        Some(Command::CarryDirectLink { bootstrap }) => puripuly_link::run_helper(bootstrap),
        Some(Command::WriteRelayContract { directory }) => contract::write(&directory),
        Some(Command::InstallerTelemetryPreference { preference }) => {
            let settings = arguments.config.unwrap_or_else(paths::default_settings);
            installer::telemetry(&settings, preference)
        }
        Some(Command::WriteInstallerData { file }) => installer::write_data(&file),
        Some(Command::Cli { .. }) | None => {
            let _ = Arguments::command().print_help();
            return USAGE.into();
        }
    };
    exit(code)
}
