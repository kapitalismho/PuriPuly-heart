use std::ffi::OsString;
use std::path::PathBuf;

use clap::builder::{OsStringValueParser, PossibleValuesParser, TypedValueParser};
use clap::error::ErrorKind;
use clap::{ArgAction, Args, Command, CommandFactory, FromArgMatches, Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "puripuly",
    about = "Local application control (JSON output protocol v1)",
    disable_help_subcommand = true,
    infer_long_args = true,
    args_override_self = true
)]
pub struct Arguments {
    #[arg(long, value_parser = path(), help = "Settings file identity (default: user settings)")]
    pub config: Option<PathBuf>,
    #[arg(long, default_value = "30", value_parser = number, help = "Client wait timeout in seconds; timeout never retries mutations")]
    pub timeout: f64,
    #[command(subcommand)]
    pub domain: Domain,
}

#[derive(Debug, Subcommand)]
pub enum Domain {
    #[command(subcommand, about = "List, start, discover, stop, and restart hosts")]
    App(App),
    #[command(flatten)]
    Remote(Remote),
}

#[derive(Debug, Subcommand)]
pub enum Remote {
    #[command(about = "Discover available queries, commands, arguments, and choices")]
    Capabilities,
    #[command(about = "Run a named, side-effect-free application query")]
    Query {
        #[arg(help = "Name from capabilities, e.g. settings.current")]
        name: String,
        #[command(flatten)]
        input: Input,
    },
    #[command(about = "Submit a named application command")]
    Command {
        #[arg(help = "Name from capabilities, e.g. provider.apply")]
        name: String,
        #[command(flatten)]
        input: Input,
        #[arg(long, value_parser = integer)]
        expected_revision: Option<i64>,
        #[arg(long, help = "Return accepted operation ID immediately")]
        no_wait: bool,
        #[arg(
            long,
            help = "Stable caller id for deduplication after uncertain delivery"
        )]
        request_id: Option<String>,
    },
    #[command(subcommand, about = "Inspect, wait for, or cancel an operation")]
    Operation(Operation),
    #[command(subcommand, about = "Follow independent bounded application events")]
    Events(Events),
    #[command(
        subcommand,
        about = "Follow bounded, content-redacted application logs"
    )]
    Logs(Logs),
    #[command(
        subcommand,
        about = "Set a secret without exposing it in process arguments"
    )]
    Secrets(Secrets),
    #[command(subcommand, about = "Control self or peer capture")]
    Capture(Capture),
    #[command(subcommand, about = "Control runtime-only SteamVR gesture input")]
    VoiceInput(VoiceInput),
    #[command(subcommand, about = "Control translation")]
    Translation(Translation),
    #[command(subcommand, about = "Inspect and change selected ASR providers")]
    Asr(Asr),
    #[command(
        subcommand,
        about = "Discover audio devices, set the loopback target, and test audio"
    )]
    Audio(Audio),
    #[command(subcommand, about = "Inspect choices and apply typed settings changes")]
    Settings(Settings),
    #[command(subcommand, about = "Inspect, save, rename, and apply full presets")]
    Presets(Presets),
    #[command(subcommand, about = "Submit manual text through the normal pipeline")]
    Text(Text),
    #[command(
        subcommand,
        about = "Inspect, download, import, delete, install, retry or cancel local models"
    )]
    Models(Models),
    #[command(subcommand, about = "Prepare or cancel managed Gemma assets")]
    Gemma(Gemma),
    #[command(subcommand, about = "Inspect and discover GPU devices")]
    Gpu(Gpu),
    #[command(subcommand, about = "Inspect and control overlay output")]
    Overlay(Overlay),
    #[command(
        subcommand,
        about = "Inspect OSC output or run bounded automatic discovery recovery"
    )]
    Osc(Osc),
    #[command(subcommand, about = "Inspect, authorize and remove account login")]
    Auth(Auth),
}

#[derive(Debug, Args)]
pub struct Input {
    #[arg(
        long,
        conflicts_with = "file",
        help = "Typed JSON object (never use for secrets or conversation content)"
    )]
    pub arguments: Option<String>,
    #[arg(long, value_parser = path(), help = "UTF-8 file containing typed JSON object")]
    pub file: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct Waiting {
    #[arg(long)]
    pub no_wait: bool,
}

#[derive(Debug, Args)]
pub struct Launch {
    #[arg(
        long,
        conflicts_with = "foreground",
        help = "Run independently of the launching terminal"
    )]
    pub background: bool,
    #[arg(long, help = "Run until stopped or Ctrl+C")]
    pub foreground: bool,
}

#[derive(Debug, Subcommand)]
pub enum App {
    Start(Launch),
    Restart(Launch),
    List,
    Status,
    Discover,
    Stop {
        #[arg(
            long,
            help = "Return accepted shutdown receipt without observing host termination"
        )]
        no_wait: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum Operation {
    Status { operation_id: String },
    Wait { operation_id: String },
    Cancel { operation_id: String },
}

#[derive(Debug, Subcommand)]
pub enum Events {
    Follow {
        #[arg(long, help = "Subscribed topic, repeatable")]
        topic: Vec<String>,
        #[arg(long, value_parser = ["self", "peer"])]
        channel: Option<String>,
        #[arg(long, help = "Explicitly request recognition content")]
        include_transcripts: bool,
        #[arg(long, help = "Explicitly request translated content")]
        include_translations: bool,
        #[arg(long, value_parser = integer, help = "Resume after a received nonnegative sequence number")]
        after: Option<i64>,
        #[arg(long, help = "Originating host identity for replay cursor")]
        instance_id: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
pub enum Logs {
    Follow {
        #[arg(long, default_value = "warning", value_parser = ["debug", "info", "warning", "error"])]
        level: String,
        #[arg(long, value_parser = integer, help = "Replay after an event sequence")]
        after: Option<i64>,
        #[arg(long, help = "Originating host identity for replay cursor")]
        instance_id: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
pub enum Secrets {
    Set {
        #[arg(help = "Secret identifier from capabilities")]
        name: String,
        #[arg(
            long,
            help = "Read secret from standard input instead of a hidden prompt"
        )]
        stdin: bool,
        #[command(flatten)]
        waiting: Waiting,
    },
    Delete {
        name: String,
    },
    Presence,
    Verify {
        name: String,
        #[arg(
            long,
            help = "Read credential to verify from standard input instead of a hidden prompt"
        )]
        stdin: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum Capture {
    Set {
        #[arg(value_parser = ["self", "peer"])]
        channel: String,
        #[arg(action = ArgAction::Set, value_parser = switch())]
        state: bool,
        #[command(flatten)]
        waiting: Waiting,
        #[arg(
            long,
            help = "Explicitly accept the terms shown by capture terms and enable peer capture"
        )]
        accept_peer_terms: bool,
    },
    #[command(about = "Read peer-translation terms and current consent")]
    Terms,
    Status,
}

#[derive(Debug, Subcommand)]
pub enum VoiceInput {
    Status,
    #[command(about = "Classify a finalized command without applying it")]
    Interpret {
        #[arg(long, required = true, help = "Read private transcript from stdin")]
        stdin: bool,
    },
    Set {
        #[arg(action = ArgAction::Set, value_parser = switch())]
        state: bool,
        #[arg(long, value_parser = ["left", "right"], help = "Selected hand (default left)")]
        hand: Option<String>,
        #[command(flatten)]
        waiting: Waiting,
    },
}

#[derive(Debug, Subcommand)]
pub enum Translation {
    Set {
        #[arg(action = ArgAction::Set, value_parser = switch())]
        state: bool,
        #[command(flatten)]
        waiting: Waiting,
    },
}

#[derive(Debug, Subcommand)]
pub enum Asr {
    Status,
    Set {
        #[arg(long, value_parser = ["self", "peer", "both"])]
        channel: String,
        #[arg(long)]
        provider: String,
        #[command(flatten)]
        waiting: Waiting,
    },
}

#[derive(Debug, Subcommand)]
pub enum Audio {
    #[command(subcommand)]
    Devices(Listing),
    #[command(subcommand)]
    Processes(Listing),
    #[command(subcommand)]
    Target(AudioTarget),
    Retry(Waiting),
    Test {
        #[arg(action = ArgAction::Set, value_parser = switch())]
        state: bool,
        #[command(flatten)]
        waiting: Waiting,
    },
    Diagnose(Waiting),
}

#[derive(Debug, Subcommand)]
pub enum Listing {
    List,
}

#[derive(Debug, Subcommand)]
pub enum AudioTarget {
    Status,
    Set {
        value: String,
        #[command(flatten)]
        waiting: Waiting,
    },
}

#[derive(Debug, Subcommand)]
pub enum Settings {
    Current,
    Choices,
    Apply {
        #[command(flatten)]
        input: Input,
        #[command(flatten)]
        change: Change,
    },
}

#[derive(Debug, Args)]
pub struct Change {
    #[arg(long, value_parser = integer)]
    pub expected_revision: Option<i64>,
    #[arg(long)]
    pub no_wait: bool,
}

#[derive(Debug, Subcommand)]
pub enum Presets {
    Inspect {
        #[arg(long, help = "Include local provider options")]
        include_configuration: bool,
    },
    Save {
        #[command(flatten)]
        change: Change,
        #[arg(value_parser = slot())]
        slot: u8,
    },
    Rename {
        #[command(flatten)]
        change: Change,
        #[arg(value_parser = slot())]
        slot: u8,
        alias: String,
    },
    Apply {
        #[command(flatten)]
        change: Change,
        #[arg(value_name = "SLOT_OR_ALIAS")]
        selector: String,
        #[arg(long, value_parser = integer)]
        slot_revision: Option<i64>,
    },
}

#[derive(Debug, Subcommand)]
pub enum Text {
    Submit {
        #[arg(long, help = "Read content from standard input")]
        stdin: bool,
        #[arg(long, value_parser = path(), help = "Read UTF-8 content from a file")]
        file: Option<PathBuf>,
        #[command(flatten)]
        waiting: Waiting,
    },
}

#[derive(Debug, Subcommand)]
pub enum Models {
    Status,
    Install {
        #[arg(long, default_value = "gpu", value_parser = ["cpu", "gpu"])]
        backend: String,
        #[command(flatten)]
        waiting: Waiting,
        #[arg(long)]
        model_id: Vec<String>,
    },
    Prepare {
        #[arg(long, default_value = "cpu", value_parser = ["cpu", "gpu"])]
        backend: String,
        #[command(flatten)]
        waiting: Waiting,
        #[arg(long)]
        verify_checksums: bool,
    },
    Cancel {
        #[arg(long, default_value = "gpu", value_parser = ["cpu", "gpu"])]
        backend: String,
        #[command(flatten)]
        waiting: Waiting,
        #[arg(long)]
        model_id: Option<String>,
    },
    Retry {
        #[arg(long, default_value = "gpu", value_parser = ["gpu"])]
        backend: String,
        #[command(flatten)]
        waiting: Waiting,
    },
    Download {
        #[arg(long)]
        model_id: String,
        #[command(flatten)]
        waiting: Waiting,
        #[arg(
            long,
            default_value = "auto",
            value_parser = ["auto", "huggingface", "modelscope", "hf-mirror"]
        )]
        source: String,
    },
    Import {
        #[arg(long)]
        model_id: String,
        #[command(flatten)]
        waiting: Waiting,
        #[arg(long, value_parser = path())]
        dir: PathBuf,
    },
    Delete {
        #[arg(long)]
        model_id: String,
        #[command(flatten)]
        waiting: Waiting,
    },
}

#[derive(Debug, Subcommand)]
pub enum Gemma {
    Prepare(Waiting),
    Cancel(Waiting),
}

#[derive(Debug, Subcommand)]
pub enum Gpu {
    Status,
    Discover(Waiting),
}

#[derive(Debug, Subcommand)]
pub enum Overlay {
    Status,
    Set {
        #[arg(action = ArgAction::Set, value_parser = switch())]
        state: bool,
        #[command(flatten)]
        waiting: Waiting,
    },
    Lock {
        #[arg(action = ArgAction::Set, value_parser = switch())]
        state: bool,
        #[command(flatten)]
        waiting: Waiting,
    },
    Size {
        preset: String,
        #[command(flatten)]
        waiting: Waiting,
    },
    ResetPosition(Waiting),
    Calibrate {
        #[arg(value_parser = ["begin", "change", "apply", "cancel"])]
        step: String,
        #[arg(
            long,
            value_parser = [
                "anchor", "offset_x", "offset_y", "distance", "text_scale", "background_alpha",
            ]
        )]
        field: Option<String>,
        #[arg(long, help = "Anchor name or finite numeric calibration value")]
        value: Option<String>,
        #[command(flatten)]
        waiting: Waiting,
    },
}

#[derive(Debug, Subcommand)]
pub enum Osc {
    Status,
    #[command(subcommand)]
    Discovery(Discovery),
}

#[derive(Debug, Subcommand)]
pub enum Discovery {
    Retry(Waiting),
}

#[derive(Debug, Subcommand)]
pub enum Auth {
    Status,
    Login {
        #[arg(value_parser = ["qq", "discord", "openrouter", "chatgpt"])]
        provider: String,
        #[arg(long, help = "Read protected JSON fields from stdin")]
        stdin: bool,
        #[arg(long, help = "Explicitly open the authorization URL")]
        open_browser: bool,
        #[command(flatten)]
        waiting: Waiting,
    },
    Logout {
        #[arg(value_parser = ["qq", "discord", "openrouter", "chatgpt"])]
        provider: String,
        #[command(flatten)]
        waiting: Waiting,
    },
}

pub fn parse(arguments: impl IntoIterator<Item = OsString>) -> Result<Arguments, clap::Error> {
    let mut command = accept_negative_numbers(Arguments::command());
    let matches = command.try_get_matches_from_mut(globals_first(arguments))?;
    let parsed = Arguments::from_arg_matches(&matches)?;
    if parsed.timeout > 0.0 && parsed.timeout <= 3600.0 {
        Ok(parsed)
    } else {
        Err(command.error(
            ErrorKind::ValueValidation,
            "--timeout must be between 0 and 3600 seconds",
        ))
    }
}

pub fn number(text: &str) -> Result<f64, String> {
    ungrouped(text)
        .and_then(|digits| digits.parse().ok())
        .ok_or_else(|| "not a number".to_owned())
}

fn integer(text: &str) -> Result<i64, String> {
    ungrouped(text)
        .and_then(|digits| digits.parse().ok())
        .ok_or_else(|| "not an integer".to_owned())
}

fn ungrouped(text: &str) -> Option<String> {
    let text = text.trim();
    let bytes = text.as_bytes();
    let digit = |index: Option<usize>| {
        index
            .and_then(|index| bytes.get(index))
            .is_some_and(u8::is_ascii_digit)
    };
    let grouped = bytes.iter().enumerate().all(|(index, byte)| {
        *byte != b'_' || (digit(index.checked_sub(1)) && digit(Some(index + 1)))
    });
    grouped.then(|| text.replace('_', ""))
}

fn switch() -> impl TypedValueParser<Value = bool> {
    PossibleValuesParser::new(["on", "off"]).map(|state| state == "on")
}

fn slot() -> impl TypedValueParser<Value = u8> {
    PossibleValuesParser::new(["1", "2", "3"]).try_map(|slot| slot.parse::<u8>())
}

fn path() -> impl TypedValueParser<Value = PathBuf> {
    OsStringValueParser::new().map(|path| {
        if path.is_empty() {
            PathBuf::from(".")
        } else {
            PathBuf::from(path)
        }
    })
}

fn accept_negative_numbers(command: Command) -> Command {
    command
        .mut_args(|argument| {
            let takes_value = argument.get_action().takes_values();
            argument.allow_negative_numbers(takes_value)
        })
        .mut_subcommands(accept_negative_numbers)
}

fn globals_first(arguments: impl IntoIterator<Item = OsString>) -> Vec<OsString> {
    let mut globals = vec![OsString::from("puripuly")];
    let mut rest = Vec::new();
    let mut arguments = arguments.into_iter();
    while let Some(argument) = arguments.next() {
        if argument == "--json" || argument == "--wait" {
            continue;
        }
        if argument != "--config" && argument != "--timeout" {
            rest.push(argument);
            continue;
        }
        match arguments.next() {
            Some(value) => globals.extend([argument, value]),
            None => rest.push(argument),
        }
    }
    globals.append(&mut rest);
    globals
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use clap::{ArgAction, Command, CommandFactory};
    use serde_json::{Value, json};

    use super::Arguments;

    #[test]
    fn syntax_and_help_match_the_python_parser() {
        let python: BTreeMap<String, Value> = serde_json::from_str(include_str!(
            "../../../../../../protocol/values/cli/syntax.json"
        ))
        .unwrap();
        let mut command = Arguments::command();
        command.build();
        let mut rust = BTreeMap::new();
        describe(&command, "puripuly", &mut rust);
        assert_eq!(
            rust.keys().collect::<Vec<_>>(),
            python.keys().collect::<Vec<_>>()
        );
        for (path, expected) in &python {
            assert_eq!(&rust[path], expected, "{path}");
        }
    }

    fn describe(command: &Command, path: &str, target: &mut BTreeMap<String, Value>) {
        let mut arguments: Vec<Value> = Vec::new();
        for argument in command.get_arguments() {
            if matches!(argument.get_action(), ArgAction::Help) {
                continue;
            }
            let value = argument.get_action().takes_values();
            let name = match argument.get_long() {
                Some(long) => format!("--{long}"),
                None => argument.get_id().to_string(),
            };
            let choices: Vec<String> = argument
                .get_possible_values()
                .iter()
                .filter(|_| value)
                .map(|choice| choice.get_name().to_owned())
                .collect();
            let default = argument.get_default_values().first().filter(|_| value);
            arguments.push(json!({
                "name": name,
                "value": value,
                "required": argument.is_required_set(),
                "repeats": matches!(argument.get_action(), ArgAction::Append),
                "exclusive": command
                    .get_arguments()
                    .any(|other| {
                        command.get_arg_conflicts_with(argument).contains(&other)
                            || command.get_arg_conflicts_with(other).contains(&argument)
                    }),
                "choices": choices,
                "default": default.map(|value| value.to_string_lossy()),
                "help": argument.get_help().map(ToString::to_string),
            }));
        }
        let positionals: Vec<Value> = arguments
            .iter()
            .map(|argument| argument["name"].clone())
            .filter(|name| !name.as_str().unwrap().starts_with("--"))
            .collect();
        arguments.sort_by_key(|argument| argument["name"].to_string());
        target.insert(
            path.to_owned(),
            json!({
                "about": command.get_about().map(ToString::to_string),
                "arguments": arguments,
                "positionals": positionals,
            }),
        );
        for child in command.get_subcommands() {
            describe(child, &format!("{path} {}", child.get_name()), target);
        }
    }
}
