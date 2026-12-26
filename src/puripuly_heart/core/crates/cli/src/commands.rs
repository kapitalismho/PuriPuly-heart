use std::path::{Path, PathBuf};
use std::time::Duration;

use puripuly_base::paths;
use puripuly_messages::request::{Method, Subscription};
use puripuly_messages::{Channel, Map};
use serde_json::{Value, json};
use tokio::time::Instant;
use uuid::Uuid;

use crate::arguments::{
    App, Arguments, Asr, Audio, AudioTarget, Auth, Capture, Discovery, Domain, Events, Gemma, Gpu,
    Input, Logs, Models, Operation, Osc, Overlay, Presets, Remote, Secrets, Settings, Text,
    Translation, VoiceInput, number,
};
use crate::connection::{Connection, Pipe};
use crate::host::{Stop, start_in_background, stop};
use crate::output::{Error, emit};
use crate::{Environment, Instance, input};

const DEFAULT_TOPICS: [&str; 5] = [
    "operation",
    "settings",
    "session_state_changed",
    "error",
    "gap",
];
const LEVELS: [&str; 4] = ["debug", "info", "warning", "error"];
const NO_TERMINAL_STATE: &str = "Operation result omitted terminal state";
const WAIT_MARGIN: Duration = Duration::from_secs(2);
const CHALLENGE_POLL: Duration = Duration::from_millis(250);
const SHORTEST_LIMIT: Duration = Duration::from_millis(100);

pub enum Done {
    Exit(i32),
    RunCore(PathBuf),
}

enum Action {
    Capabilities,
    Query {
        name: String,
        input: Input,
    },
    Interpret,
    Look {
        name: &'static str,
        values: Map,
    },
    Command {
        name: String,
        input: Input,
        change: Submission,
    },
    Submit {
        name: String,
        values: Values,
        change: Submission,
    },
    Operation(Operation),
    Follow {
        subscription: Follow,
        level: Option<usize>,
    },
}

enum Values {
    Ready(Map),
    Object(Input),
    Credential {
        name: String,
        stdin: bool,
    },
    Text {
        stdin: bool,
        file: Option<PathBuf>,
    },
    Account {
        provider: String,
        stdin: bool,
        open_browser: bool,
    },
}

#[derive(Default)]
struct Submission {
    request_id: Option<String>,
    expected_revision: Option<i64>,
    no_wait: bool,
}

struct Follow {
    topics: Vec<String>,
    channel: Option<Channel>,
    include_transcripts: bool,
    include_translations: bool,
    after: Option<i64>,
    instance_id: Option<String>,
}

pub fn object<const N: usize>(entries: [(&str, Value); N]) -> Map {
    entries
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value))
        .collect()
}

pub async fn execute(arguments: Arguments, environment: &impl Environment) -> Result<Done, Error> {
    let settings = arguments.config.unwrap_or_else(paths::default_settings);
    let limit = Duration::from_secs_f64(arguments.timeout);
    match arguments.domain {
        Domain::App(app) => control_host(app, environment, settings, limit).await,
        Domain::Remote(remote) => {
            let action = action(remote)?;
            let instance = find(environment, &settings).await?;
            let pipe = Pipe {
                environment,
                instance: &instance,
                connect_limit: limit,
            };
            let session = Session {
                environment,
                connection: &pipe,
                settings: &settings,
                instance: &instance,
                limit,
            };
            session.perform(action).await.map(Done::Exit)
        }
    }
}

async fn find(environment: &impl Environment, settings: &Path) -> Result<Instance, Error> {
    environment.discover(settings).await?.ok_or_else(|| {
        Error::new(
            "instance_not_found",
            "No application host for these settings; start one explicitly",
        )
    })
}

async fn control_host(
    app: App,
    environment: &impl Environment,
    settings: PathBuf,
    limit: Duration,
) -> Result<Done, Error> {
    let stop_host = async |no_wait| {
        let instance = find(environment, &settings).await?;
        let pipe = Pipe {
            environment,
            instance: &instance,
            connect_limit: limit,
        };
        let options = Stop {
            request_id: None,
            no_wait,
        };
        stop(environment, &pipe, &settings, &instance, limit, options).await
    };
    let launch = match app {
        App::List => {
            let instances: Vec<Value> = environment
                .list()
                .await?
                .into_iter()
                .map(|running| {
                    json!({
                        "settings_path": running.settings_path,
                        "instance_id": running.instance_id,
                    })
                })
                .collect();
            emit(object([("instances", instances.into())]))?;
            return Ok(Done::Exit(0));
        }
        App::Status | App::Discover => {
            let instance = find(environment, &settings).await?;
            let pipe = Pipe {
                environment,
                instance: &instance,
                connect_limit: limit,
            };
            let status = pipe.request(query("app.status", Map::new()), limit).await?;
            let mut shown = object([("instance_id", instance.instance_id.as_str().into())]);
            shown.extend(status);
            emit(shown)?;
            return Ok(Done::Exit(0));
        }
        App::Stop { no_wait } => return stop_host(no_wait).await.map(Done::Exit),
        App::Start(launch) => launch,
        App::Restart(launch) => {
            let stopped = stop_host(false).await?;
            if stopped != 0 {
                return Ok(Done::Exit(stopped));
            }
            launch
        }
    };
    if launch.background {
        start_in_background(environment, &settings, limit)
            .await
            .map(Done::Exit)
    } else {
        Ok(Done::RunCore(settings))
    }
}

fn query(name: impl Into<String>, values: Map) -> Method {
    Method::Query {
        name: name.into(),
        values,
    }
}

struct Session<'a, E, C> {
    environment: &'a E,
    connection: &'a C,
    settings: &'a Path,
    instance: &'a Instance,
    limit: Duration,
}

impl<E: Environment, C: Connection> Session<'_, E, C> {
    async fn perform(&self, action: Action) -> Result<i32, Error> {
        match action {
            Action::Capabilities => self.show(Method::Capabilities).await,
            Action::Look { name, values } => self.show(query(name, values)).await,
            Action::Query { name, input } => {
                if name == "voice_input.interpret" {
                    return Err(Error::invalid_input());
                }
                let values = input::object(input)?;
                self.show(query(name, values)).await
            }
            Action::Interpret => {
                let values = object([("transcript", input::transcript()?.into())]);
                let result = self
                    .connection
                    .request(query("voice_input.interpret", values), self.limit)
                    .await?;
                let code = match result.get("status").and_then(Value::as_str) {
                    Some("accepted") => 0,
                    status => status.and_then(terminal_code).unwrap_or(4),
                };
                emit(result)?;
                Ok(code)
            }
            Action::Command {
                name,
                input,
                change,
            } => {
                let values = input::object(input)?;
                if name != "app.stop" {
                    return self.submit(name, values, change).await;
                }
                if !values.is_empty() || change.expected_revision.is_some() {
                    return Err(Error::invalid_input());
                }
                let options = Stop {
                    request_id: change.request_id,
                    no_wait: change.no_wait,
                };
                stop(
                    self.environment,
                    self.connection,
                    self.settings,
                    self.instance,
                    self.limit,
                    options,
                )
                .await
            }
            Action::Submit {
                name,
                values,
                change,
            } => self.submit(name, values.read()?, change).await,
            Action::Operation(operation) => self.inspect(operation).await,
            Action::Follow {
                subscription,
                level,
            } => {
                let subscription = subscription.checked()?;
                self.connection
                    .follow(subscription, |event| {
                        if level.is_some_and(|least| is_below(&event, least)) {
                            Ok(())
                        } else {
                            emit(event)
                        }
                    })
                    .await
                    .map(|never| match never {})
            }
        }
    }

    async fn show(&self, method: Method) -> Result<i32, Error> {
        emit(self.connection.request(method, self.limit).await?)?;
        Ok(0)
    }

    async fn inspect(&self, operation: Operation) -> Result<i32, Error> {
        let (method, waiting, cancelling) = match operation {
            Operation::Status { operation_id } => {
                (Method::Operation { operation_id }, false, false)
            }
            Operation::Wait { operation_id } => {
                let timeout = Some(self.limit.as_secs_f64());
                (
                    Method::Wait {
                        operation_id,
                        timeout,
                    },
                    true,
                    false,
                )
            }
            Operation::Cancel { operation_id } => (Method::Cancel { operation_id }, false, true),
        };
        let result = self
            .connection
            .request(method, self.limit + WAIT_MARGIN)
            .await?;
        let unsupported =
            cancelling && result.get("cancellation").and_then(Value::as_str) == Some("unsupported");
        let code = if unsupported {
            Ok(4)
        } else {
            status_code(&result, waiting)
        };
        emit(result)?;
        code
    }

    async fn submit(&self, name: String, values: Map, change: Submission) -> Result<i32, Error> {
        let request_id = change
            .request_id
            .unwrap_or_else(|| Uuid::new_v4().simple().to_string());
        let needs_browser = name == "auth.login"
            && matches!(
                values.get("provider").and_then(Value::as_str),
                Some("discord" | "openrouter" | "chatgpt")
            );
        let submitted = Method::Submit {
            name,
            values,
            request_id: request_id.clone(),
            expected_revision: change.expected_revision.map(Value::from),
        };
        let receipt = match self.connection.request(submitted, self.limit).await {
            Ok(receipt) => receipt,
            Err(error) if error.leaves_execution_unknown() => {
                return self.unknown([
                    ("request_id", request_id.into()),
                    (
                        "message",
                        "Submission may have been accepted; do not replay without checking host state"
                            .into(),
                    ),
                ]);
            }
            Err(error) => return Err(error),
        };
        if terminal(&receipt, "Operation receipt omitted terminal state")? || change.no_wait {
            let code = status_code(&receipt, !change.no_wait);
            emit(receipt)?;
            return code;
        }
        let operation_id = receipt
            .get("operation_id")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::malformed("Accepted operation omitted its operation ID"))?;
        let settled = if needs_browser {
            self.wait_for_authorization(operation_id).await
        } else {
            self.wait(operation_id, self.limit, self.limit + WAIT_MARGIN)
                .await
                .map(Settled::Result)
        };
        let result = match settled {
            Ok(Settled::Result(result)) => result,
            Ok(Settled::Challenge(challenge)) => {
                emit(challenge)?;
                return Ok(5);
            }
            Err(error) if error.leaves_execution_unknown() => {
                return self.unknown([
                    ("operation_id", operation_id.into()),
                    (
                        "message",
                        "Operation may still be running; inspect its ID before deciding what to do"
                            .into(),
                    ),
                ]);
            }
            Err(error) => return Err(error),
        };
        if !terminal(&result, NO_TERMINAL_STATE)? {
            return self.unknown([
                ("operation_id", operation_id.into()),
                ("receipt", result.into()),
                (
                    "message",
                    "Operation remains in progress; inspect its ID".into(),
                ),
            ]);
        }
        let code = status_code(&result, true);
        emit(result)?;
        code
    }

    async fn wait(
        &self,
        operation_id: &str,
        patience: Duration,
        limit: Duration,
    ) -> Result<Map, Error> {
        let method = Method::Wait {
            operation_id: operation_id.to_owned(),
            timeout: Some(patience.as_secs_f64()),
        };
        self.connection.request(method, limit).await
    }

    async fn wait_for_authorization(&self, operation_id: &str) -> Result<Settled, Error> {
        let deadline = Instant::now() + self.limit;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let patience = remaining.min(CHALLENGE_POLL);
            let result = self
                .wait(operation_id, patience, patience + WAIT_MARGIN)
                .await?;
            if result.get("terminal") == Some(&Value::Bool(true)) || remaining.is_zero() {
                return Ok(Settled::Result(result));
            }
            let left = deadline
                .saturating_duration_since(Instant::now())
                .max(SHORTEST_LIMIT);
            let mut account = self
                .connection
                .request(query("auth.status", Map::new()), left)
                .await?;
            let Some(Value::Object(challenge)) = account.get_mut("challenge") else {
                continue;
            };
            if challenge.get("operation_id").and_then(Value::as_str) != Some(operation_id) {
                continue;
            }
            let (Some(status), Some(url)) = (
                result.get("status").cloned(),
                challenge.remove("authorization_url"),
            ) else {
                return Err(Error::malformed("Authorization challenge is incomplete"));
            };
            return Ok(Settled::Challenge(object([
                ("status", "action_required".into()),
                ("operation_status", status),
                ("terminal", false.into()),
                ("instance_id", self.instance.instance_id.as_str().into()),
                ("operation_id", operation_id.into()),
                ("authorization_url", url),
                (
                    "message",
                    "Authorize externally, then inspect or wait for operation completion".into(),
                ),
            ])));
        }
    }

    fn unknown<const N: usize>(&self, details: [(&str, Value); N]) -> Result<i32, Error> {
        let mut value = object([
            ("status", "unknown_execution".into()),
            ("instance_id", self.instance.instance_id.as_str().into()),
        ]);
        value.extend(object(details));
        emit(value)?;
        Ok(7)
    }
}

enum Settled {
    Result(Map),
    Challenge(Map),
}

pub fn terminal(result: &Map, omitted: &'static str) -> Result<bool, Error> {
    result
        .get("terminal")
        .and_then(Value::as_bool)
        .ok_or_else(|| Error::malformed(omitted))
}

pub fn status_code(result: &Map, waiting: bool) -> Result<i32, Error> {
    let status = result.get("status").and_then(Value::as_str);
    if terminal(result, NO_TERMINAL_STATE)? {
        return status
            .and_then(terminal_code)
            .ok_or_else(|| Error::malformed("Terminal operation has invalid status"));
    }
    Ok(match status {
        Some("action_required") => 5,
        Some("accepted" | "running" | "pending") if !waiting => 0,
        _ => 7,
    })
}

fn terminal_code(status: &str) -> Option<i32> {
    Some(match status {
        "applied" | "noop" => 0,
        "partial" | "degraded" | "rejected" | "persistence_failed" | "failed" => 4,
        "action_required" => 5,
        "cancelled" | "interrupted" => 6,
        _ => return None,
    })
}

fn is_below(event: &Map, least: usize) -> bool {
    let text = |name| event.get(name).and_then(Value::as_str);
    text("topic") == Some("logs")
        && text("level")
            .and_then(|level| {
                LEVELS
                    .iter()
                    .position(|known| known.eq_ignore_ascii_case(level))
            })
            .is_none_or(|level| level < least)
}

impl Values {
    fn read(self) -> Result<Map, Error> {
        match self {
            Self::Ready(values) => Ok(values),
            Self::Object(input) => input::object(input),
            Self::Credential { name, stdin } => {
                let value = input::credential(stdin)?;
                Ok(object([("name", name.into()), ("value", value.into())]))
            }
            Self::Text { stdin, file } => Ok(object([("text", input::text(stdin, file)?.into())])),
            Self::Account {
                provider,
                stdin,
                open_browser,
            } => {
                let fields = input::account(&provider, stdin)?;
                let mut values = object([("provider", provider.into())]);
                values.extend(fields);
                values.insert("open_browser".into(), open_browser.into());
                Ok(values)
            }
        }
    }
}

impl Follow {
    fn checked(self) -> Result<Subscription, Error> {
        let after = self.after.map(u64::try_from).transpose().map_err(|_| {
            Error::new(
                "malformed_request",
                "Subscription cursor must be a nonnegative sequence number",
            )
        })?;
        Ok(Subscription {
            topics: self.topics,
            channel: self.channel,
            include_transcripts: self.include_transcripts,
            include_translations: self.include_translations,
            after,
            cursor_instance_id: self.instance_id,
        })
    }
}

fn look(name: &'static str) -> Action {
    Action::Look {
        name,
        values: Map::new(),
    }
}

fn submit(name: &str, values: Values, no_wait: bool) -> Action {
    Action::Submit {
        name: name.to_owned(),
        values,
        change: Submission {
            no_wait,
            ..Submission::default()
        },
    }
}

fn set<const N: usize>(name: &str, values: [(&str, Value); N], no_wait: bool) -> Action {
    submit(name, Values::Ready(object(values)), no_wait)
}

fn action(remote: Remote) -> Result<Action, Error> {
    Ok(match remote {
        Remote::Capabilities => Action::Capabilities,
        Remote::Query { name, input } => Action::Query { name, input },
        Remote::Command {
            name,
            input,
            expected_revision,
            no_wait,
            request_id,
        } => {
            if matches!(
                name.as_str(),
                "secrets.set" | "secrets.verify" | "auth.login" | "text.submit"
            ) {
                return Err(Error::invalid_input());
            }
            let request_id = request_id.filter(|id| !id.is_empty());
            let change = Submission {
                request_id,
                expected_revision,
                no_wait,
            };
            Action::Command {
                name,
                input,
                change,
            }
        }
        Remote::Operation(operation) => Action::Operation(operation),
        Remote::Events(Events::Follow {
            topic,
            channel,
            include_transcripts,
            include_translations,
            after,
            instance_id,
        }) => {
            let topics = if topic.is_empty() {
                DEFAULT_TOPICS.map(str::to_owned).to_vec()
            } else {
                topic
            };
            let channel = channel.map(|name| match name.as_str() {
                "self" => Channel::Own,
                _ => Channel::Peer,
            });
            let subscription = Follow {
                topics,
                channel,
                include_transcripts,
                include_translations,
                after,
                instance_id,
            };
            Action::Follow {
                subscription,
                level: None,
            }
        }
        Remote::Logs(Logs::Follow {
            level,
            after,
            instance_id,
        }) => {
            let subscription = Follow {
                topics: vec!["logs".to_owned()],
                channel: None,
                include_transcripts: false,
                include_translations: false,
                after,
                instance_id,
            };
            let level = LEVELS.iter().position(|known| *known == level);
            Action::Follow {
                subscription,
                level,
            }
        }
        Remote::Secrets(secrets) => match secrets {
            Secrets::Set {
                name,
                stdin,
                waiting,
            } => submit(
                "secrets.set",
                Values::Credential { name, stdin },
                waiting.no_wait,
            ),
            Secrets::Verify { name, stdin } => {
                submit("secrets.verify", Values::Credential { name, stdin }, false)
            }
            Secrets::Delete { name } => set("secrets.delete", [("name", name.into())], false),
            Secrets::Presence => look("secrets.presence"),
        },
        Remote::Capture(capture) => match capture {
            Capture::Status => look("capture.channels"),
            Capture::Terms => look("consent.peer_translation"),
            Capture::Set {
                channel,
                state,
                waiting,
                accept_peer_terms,
            } => {
                if accept_peer_terms && !(channel == "peer" && state) {
                    return Err(Error::invalid_input());
                }
                let mut values = object([("channel", channel.into()), ("enabled", state.into())]);
                if accept_peer_terms {
                    values.insert("accept_terms".into(), true.into());
                }
                submit("capture.set", Values::Ready(values), waiting.no_wait)
            }
        },
        Remote::VoiceInput(voice) => match voice {
            VoiceInput::Status => look("voice_input.status"),
            VoiceInput::Interpret { stdin: _ } => Action::Interpret,
            VoiceInput::Set {
                state,
                hand,
                waiting,
            } => {
                let mut values = object([("enabled", state.into())]);
                if let Some(hand) = hand {
                    values.insert("hand".into(), hand.into());
                }
                submit("voice_input.set", Values::Ready(values), waiting.no_wait)
            }
        },
        Remote::Translation(Translation::Set { state, waiting }) => set(
            "translation.set",
            [("enabled", state.into())],
            waiting.no_wait,
        ),
        Remote::Asr(asr) => match asr {
            Asr::Status => look("providers.status"),
            Asr::Set {
                channel,
                provider,
                waiting,
            } => set(
                "provider.apply",
                [("channel", channel.into()), ("provider", provider.into())],
                waiting.no_wait,
            ),
        },
        Remote::Audio(audio) => match audio {
            Audio::Devices(_) => look("audio.devices"),
            Audio::Processes(_) => look("audio.processes"),
            Audio::Target(AudioTarget::Status) => look("audio.target"),
            Audio::Target(AudioTarget::Set { value, waiting }) => set(
                "audio.target.set",
                [("value", value.into())],
                waiting.no_wait,
            ),
            Audio::Retry(waiting) => set("audio.retry", [], waiting.no_wait),
            Audio::Test { state, waiting } => {
                set("audio.test", [("enabled", state.into())], waiting.no_wait)
            }
            Audio::Diagnose(waiting) => set("audio.diagnose", [], waiting.no_wait),
        },
        Remote::Settings(settings) => match settings {
            Settings::Current => look("settings.current"),
            Settings::Choices => look("settings.choices"),
            Settings::Apply { input, change } => Action::Submit {
                name: "settings.apply".to_owned(),
                values: Values::Object(input),
                change: change.into(),
            },
        },
        Remote::Presets(presets) => preset(presets),
        Remote::Text(Text::Submit {
            stdin,
            file,
            waiting,
        }) => submit("text.submit", Values::Text { stdin, file }, waiting.no_wait),
        Remote::Models(models) => model(models)?,
        Remote::Gemma(Gemma::Prepare(waiting)) => set("gemma.prepare", [], waiting.no_wait),
        Remote::Gemma(Gemma::Cancel(waiting)) => set("gemma.cancel", [], waiting.no_wait),
        Remote::Gpu(Gpu::Status) => look("gpu.status"),
        Remote::Gpu(Gpu::Discover(waiting)) => set("gpu.discover", [], waiting.no_wait),
        Remote::Overlay(overlay) => captions(overlay)?,
        Remote::Osc(Osc::Status) => look("osc.status"),
        Remote::Osc(Osc::Discovery(Discovery::Retry(waiting))) => {
            set("osc.discovery.retry", [], waiting.no_wait)
        }
        Remote::Auth(auth) => match auth {
            Auth::Status => look("auth.status"),
            Auth::Login {
                provider,
                stdin,
                open_browser,
                waiting,
            } => submit(
                "auth.login",
                Values::Account {
                    provider,
                    stdin,
                    open_browser,
                },
                waiting.no_wait,
            ),
            Auth::Logout { provider, waiting } => set(
                "auth.logout",
                [("provider", provider.into())],
                waiting.no_wait,
            ),
        },
    })
}

impl From<crate::arguments::Change> for Submission {
    fn from(change: crate::arguments::Change) -> Self {
        Self {
            request_id: None,
            expected_revision: change.expected_revision,
            no_wait: change.no_wait,
        }
    }
}

fn preset(presets: Presets) -> Action {
    let (name, values, change) = match presets {
        Presets::Inspect {
            include_configuration,
        } => {
            return Action::Look {
                name: "presets.inspect",
                values: object([("include_configuration", include_configuration.into())]),
            };
        }
        Presets::Save { change, slot } => ("presets.save", object([("slot", slot.into())]), change),
        Presets::Rename {
            change,
            slot,
            alias,
        } => {
            let values = object([("slot", slot.into()), ("alias", alias.into())]);
            ("presets.rename", values, change)
        }
        Presets::Apply {
            change,
            selector,
            slot_revision,
        } => {
            let mut values = object([("selector", selector.into())]);
            if let Some(revision) = slot_revision {
                values.insert("slot_revision".into(), revision.into());
            }
            ("presets.apply", values, change)
        }
    };
    Action::Submit {
        name: name.to_owned(),
        values: Values::Ready(values),
        change: change.into(),
    }
}

fn model(models: Models) -> Result<Action, Error> {
    Ok(match models {
        Models::Status => look("models.status"),
        Models::Install {
            backend,
            waiting,
            model_id,
        } => {
            let mut values = object([("backend", backend.into())]);
            if !model_id.is_empty() {
                values.insert("model_ids".into(), model_id.into());
            }
            submit("models.install", Values::Ready(values), waiting.no_wait)
        }
        Models::Prepare {
            backend,
            waiting,
            verify_checksums,
        } => set(
            "models.prepare",
            [
                ("backend", backend.into()),
                ("verify_checksums", verify_checksums.into()),
            ],
            waiting.no_wait,
        ),
        Models::Cancel {
            backend,
            waiting,
            model_id,
        } => {
            let mut values = object([("backend", backend.into())]);
            if let Some(id) = model_id.filter(|id| !id.is_empty()) {
                values.insert("model_id".into(), id.into());
            }
            submit("models.cancel", Values::Ready(values), waiting.no_wait)
        }
        Models::Retry { backend, waiting } => set(
            "models.retry",
            [("backend", backend.into())],
            waiting.no_wait,
        ),
        Models::Download {
            model_id,
            waiting,
            source,
        } => set(
            "models.download",
            [("model_id", model_id.into()), ("source", source.into())],
            waiting.no_wait,
        ),
        Models::Import {
            model_id,
            waiting,
            dir,
        } => set(
            "models.import",
            [
                ("model_id", model_id.into()),
                ("directory", resolved(&dir)?.into()),
            ],
            waiting.no_wait,
        ),
        Models::Delete { model_id, waiting } => set(
            "models.delete",
            [("model_id", model_id.into())],
            waiting.no_wait,
        ),
    })
}

fn resolved(directory: &Path) -> Result<String, Error> {
    let path = match directory.canonicalize() {
        Ok(path) => path,
        Err(_) => std::path::absolute(directory)?,
    };
    let text = path
        .into_os_string()
        .into_string()
        .map_err(|_| Error::invalid_input())?;
    Ok(match text.strip_prefix(r"\\?\UNC\") {
        Some(share) => format!(r"\\{share}"),
        None => text
            .strip_prefix(r"\\?\")
            .map(str::to_owned)
            .unwrap_or(text),
    })
}

fn captions(overlay: Overlay) -> Result<Action, Error> {
    Ok(match overlay {
        Overlay::Status => look("overlay.status"),
        Overlay::Set { state, waiting } => {
            set("overlay.set", [("enabled", state.into())], waiting.no_wait)
        }
        Overlay::Lock { state, waiting } => {
            set("overlay.lock", [("locked", state.into())], waiting.no_wait)
        }
        Overlay::Size { preset, waiting } => {
            set("overlay.size", [("preset", preset.into())], waiting.no_wait)
        }
        Overlay::ResetPosition(waiting) => set("overlay.position.reset", [], waiting.no_wait),
        Overlay::Calibrate {
            step,
            field,
            value,
            waiting,
        } => {
            let changing = step == "change";
            let mut values = object([("action", step.into())]);
            match (changing, field, value) {
                (true, Some(field), Some(value)) => {
                    let value = if field == "anchor" {
                        Value::from(value)
                    } else {
                        number(&value)
                            .ok()
                            .filter(|value| value.is_finite())
                            .map(Value::from)
                            .ok_or_else(Error::invalid_input)?
                    };
                    values.insert("field".into(), field.into());
                    values.insert("value".into(), value);
                }
                (false, None, None) => {}
                _ => return Err(Error::invalid_input()),
            }
            submit("overlay.calibrate", Values::Ready(values), waiting.no_wait)
        }
    })
}
