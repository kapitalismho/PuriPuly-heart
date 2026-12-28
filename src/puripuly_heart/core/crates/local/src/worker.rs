use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::paths;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader};
use tokio::process::{ChildStdin, Command};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::task::JoinHandle;
use tokio::time::timeout;

use crate::catalog::{self, Model};
use crate::desk::{Heard, NOT_LAUNCHED, Route, Trouble};
use crate::gpu::FoundGpu;
use crate::packages::Packages;
use crate::seat::Sound;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const SPEECH: &str = "PuriPulyHeartASRWorker.exe";
const KANARIA: &str = "PuriPulyHeartKanariaASRWorker.exe";
const TINYASR: &str = "PuriPulyHeartTinyASRWorker.exe";
const ONNX_RUNTIME: &str = "onnxruntime.dll";
const CUDA_FOLDER: &str = "PURIPULY_ASR_CUDA_DIR";
const THREADS: u32 = 2;
const KANARIA_BEAMS: u32 = 4;
const LAST_WORDS: Duration = Duration::from_millis(500);
const HIDDEN: [&str; 6] = [
    "HF_TOKEN",
    "GGML_BACKEND_PATH",
    "TRANSCRIBE_BACKENDS",
    CUDA_FOLDER,
    "APPDATA",
    "PROGRAMDATA",
];
const HIDDEN_KINDS: [&str; 4] = ["LLAMA_ARG_", "CUDA_", "GGML_CUDA_", "GGML_VK_"];

#[derive(Clone, Debug)]
pub struct Programs {
    pub speech: PathBuf,
    pub kanaria: PathBuf,
    pub tinyasr: PathBuf,
}

impl Programs {
    pub fn from_environment() -> Self {
        let directory = paths::executable_directory();
        let checkout = directory
            .ancestors()
            .find(|path| path.join("src/puripuly_heart/asr_worker/src").is_dir())
            .map(Path::to_path_buf);
        let built = checkout.as_ref().map(|root| root.join("build"));
        let program = |installed: PathBuf, folder: &str, name: &str| {
            let staged = built.as_ref().map(|build| build.join(folder).join(name));
            match staged {
                Some(staged) if !installed.is_file() => staged,
                _ => installed,
            }
        };
        let tinyasr_installed = directory.join(TINYASR);
        let tinyasr = if tinyasr_installed.is_file() {
            tinyasr_installed
        } else {
            let staged = built
                .as_ref()
                .map(|build| build.join("tinyasr_worker").join(TINYASR));
            let target = checkout.as_ref().map(|root| {
                root.join("src/puripuly_heart/tinyasr_worker/target/release")
                    .join(TINYASR)
            });
            staged
                .filter(|path| path.is_file())
                .or_else(|| target.filter(|path| path.is_file()))
                .unwrap_or(tinyasr_installed)
        };
        Self {
            speech: program(directory.join(SPEECH), "asr_worker", SPEECH),
            kanaria: program(
                directory.join("kanaria_asr_worker").join(KANARIA),
                "kanaria_asr_worker",
                KANARIA,
            ),
            tinyasr,
        }
    }
}

pub(crate) struct Plan {
    pub programs: Programs,
    pub packages: Arc<dyn Packages>,
    pub tiny: Option<&'static str>,
    pub kanaria: Option<Arc<[Arc<str>]>>,
    pub cuda: Option<PathBuf>,
}

pub(crate) enum Order {
    Look,
    Load {
        model: Model,
        route: Route,
        device: Arc<str>,
        channel: Option<&'static str>,
    },
    Decode {
        id: u64,
        channel: &'static str,
        language: Option<Arc<str>>,
        words: Arc<[String]>,
        sound: Sound,
    },
    Cancel(u64),
    Close,
    Kill,
}

#[derive(Clone, Debug)]
pub(crate) struct Loaded {
    pub backend: Arc<str>,
    pub device: Arc<str>,
    pub rejected_words: usize,
}

pub(crate) enum News {
    Found(Vec<FoundGpu>),
    Loaded(Loaded),
    Refused(Trouble),
    Answered(Result<Heard, Trouble>),
    Exited(Trouble),
}

pub(crate) struct Worker {
    orders: UnboundedSender<Order>,
    news: UnboundedReceiver<News>,
}

impl Worker {
    pub fn start(plan: Plan) -> Self {
        let (orders, inbox) = mpsc::unbounded_channel();
        let (outbox, news) = mpsc::unbounded_channel();
        tokio::spawn(run(plan, inbox, outbox));
        Self { orders, news }
    }

    pub fn order(&self, order: Order) {
        let _ = self.orders.send(order);
    }

    pub async fn news(&mut self) -> News {
        self.news
            .recv()
            .await
            .unwrap_or_else(|| News::Exited(Trouble::new("worker_closed")))
    }
}

enum Packet {
    Line(String),
    Sound(String, Sound),
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum ToSpeech<'a> {
    Look {},
    Load {
        model: &'a Path,
        backend: &'a str,
        device: &'a str,
        threads: u32,
        channel: Option<&'a str>,
    },
    Recognize {
        id: u64,
        channel: &'a str,
        language: Option<&'a str>,
        samples: usize,
    },
    Cancel {
        id: u64,
    },
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum FromSpeech {
    Gpus(Vec<FoundGpu>),
    Loading(serde::de::IgnoredAny),
    Loaded {
        device: Bound,
        #[serde(default)]
        backend: String,
    },
    Recognized {
        text: String,
        language: Option<String>,
        decode_seconds: f64,
    },
    Failed {
        id: Option<u64>,
        code: String,
        native_reason: Option<String>,
        native_status: Option<i32>,
    },
}

#[derive(Deserialize)]
struct Bound {
    device_id: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum FromKanaria {
    Event {
        event: String,
        hotwords: Option<Hotwords>,
        error: Option<String>,
    },
    Answer {
        status: String,
        text: Option<String>,
        #[serde(default)]
        recognize_ms: f64,
    },
}

#[derive(Deserialize)]
struct Hotwords {
    rejected: usize,
}

fn from_speech(line: &str) -> Option<News> {
    Some(match serde_json::from_str(line).ok()? {
        FromSpeech::Gpus(gpus) => News::Found(gpus),
        FromSpeech::Loading(_) => return None,
        FromSpeech::Loaded { device, backend } => News::Loaded(Loaded {
            backend: backend.into(),
            device: device.device_id.into(),
            rejected_words: 0,
        }),
        FromSpeech::Recognized {
            text,
            language,
            decode_seconds,
        } => News::Answered(Ok(Heard {
            text: text.into(),
            language: language.map(Arc::from),
            took: Duration::from_secs_f64(decode_seconds),
        })),
        FromSpeech::Failed {
            id,
            code,
            native_reason,
            native_status,
        } => {
            let trouble = Trouble {
                native: native_reason.map(Arc::from).zip(native_status),
                ..Trouble::new(&code)
            };
            match id {
                Some(_) => News::Answered(Err(trouble)),
                None => News::Refused(trouble),
            }
        }
    })
}

fn from_kanaria(line: &str) -> Option<News> {
    Some(match serde_json::from_str(line).ok()? {
        FromKanaria::Event {
            event, hotwords, ..
        } if event == "ready" => News::Loaded(Loaded {
            backend: Route::Cpu.as_str().into(),
            device: Route::Cpu.as_str().into(),
            rejected_words: hotwords.map_or(0, |hotwords| hotwords.rejected),
        }),
        FromKanaria::Event { error, .. } => {
            let code = match error.as_deref() {
                Some("model_invalid") => "model_invalid",
                _ => "worker_activation_failed",
            };
            News::Refused(Trouble::new(code))
        }
        FromKanaria::Answer {
            status,
            text,
            recognize_ms,
        } => News::Answered(match text.filter(|_| status == "ok") {
            Some(text) => Ok(Heard {
                text: text.into(),
                language: None,
                took: Duration::from_secs_f64(recognize_ms / 1000.0),
            }),
            None => Err(Trouble::new("decode_failure")),
        }),
    })
}

async fn run(plan: Plan, mut orders: UnboundedReceiver<Order>, news: UnboundedSender<News>) {
    let (program, arguments, words) = match &plan.kanaria {
        None if plan.tiny.is_some() => {
            let code = plan.tiny.unwrap();
            let Some(files) = plan.packages.installed(Model::Tiny(code)).await else {
                let _ = news.send(News::Exited(Trouble::new("model_missing")));
                return;
            };
            (
                &plan.programs.tinyasr,
                vec![
                    OsString::from(code),
                    files.model.into_os_string(),
                    paths::shared_data()
                        .join("vad/silero_vad.onnx")
                        .into_os_string(),
                ],
                None,
            )
        }
        None => (&plan.programs.speech, vec![OsString::from("--pipe")], None),
        Some(words) => {
            let Some(files) = plan.packages.installed(Model::Kanaria).await else {
                let _ = news.send(News::Exited(Trouble::new("model_missing")));
                return;
            };
            let program = &plan.programs.kanaria;
            (
                program,
                kanaria_arguments(&files.folder, program, !words.is_empty()),
                Some(words).filter(|words| !words.is_empty()),
            )
        }
    };
    if let Some(code) = plan.tiny {
        log::info!("[TinyASR] starting CPU worker language={code}");
    }
    let kanaria_protocol = plan.kanaria.is_some() || plan.tiny.is_some();
    if !program.is_file() {
        let _ = news.send(News::Exited(Trouble::new("worker_executable_missing")));
        return;
    }
    let mut child = match command(program, arguments, plan.cuda.as_deref()).spawn() {
        Ok(child) => child,
        Err(error) => {
            log::error!("speech worker could not be started: {error}");
            let _ = news.send(News::Exited(Trouble::new(NOT_LAUNCHED)));
            return;
        }
    };
    let mut packets = child.stdin.take().map(|stdin| {
        let (packets, inbox) = mpsc::unbounded_channel();
        tokio::spawn(write_packets(stdin, inbox));
        packets
    });
    let send = |packets: &Option<UnboundedSender<Packet>>, packet| {
        if let Some(packets) = packets {
            let _ = packets.send(packet);
        }
    };
    if let Some(words) = words {
        send(&packets, Packet::Line(hotwords(words)));
    }
    let listening = child.stdout.take().map(|stdout| {
        let news = news.clone();
        let read = if kanaria_protocol {
            from_kanaria
        } else {
            from_speech
        };
        read_lines(stdout, move |line| {
            if let Some(heard) = read(line) {
                let _ = news.send(heard);
            }
        })
    });
    if let Some(stderr) = child.stderr.take() {
        read_lines(stderr, |line| {
            log::debug!("speech worker: {}", line.trim_end())
        });
    }

    let status = loop {
        tokio::select! {
            order = orders.recv() => match order {
                Some(Order::Look) => send(&packets, line(&ToSpeech::Look {})),
                Some(Order::Load { .. }) if kanaria_protocol => {}
                Some(Order::Load { model, route, device, channel }) => {
                    match plan.packages.installed(model).await {
                        Some(files) => send(&packets, line(&ToSpeech::Load {
                            model: &files.model,
                            backend: route.as_str(),
                            device: &device,
                            threads: THREADS,
                            channel,
                        })),
                        None => {
                            let _ = news.send(News::Refused(Trouble::new("model_missing")));
                        }
                    }
                }
                Some(Order::Decode { id, channel, language, words, sound }) => {
                    let samples = sound.len();
                    let head = if kanaria_protocol {
                        kanaria_task(id, samples, &words)
                    } else {
                        text(&ToSpeech::Recognize {
                            id,
                            channel,
                            language: language.as_deref(),
                            samples,
                        })
                    };
                    send(&packets, Packet::Sound(head, sound));
                }
                Some(Order::Cancel(_)) if kanaria_protocol => {}
                Some(Order::Cancel(id)) => send(&packets, line(&ToSpeech::Cancel { id })),
                Some(Order::Close) => packets = None,
                Some(Order::Kill) => {
                    if let Err(error) = child.start_kill() {
                        log::warn!("speech worker could not be ended: {error}");
                    }
                }
                None => return,
            },
            status = child.wait() => break status,
        }
    };
    if let Some(listening) = listening {
        let _ = timeout(LAST_WORDS, listening).await;
    }
    let _ = news.send(News::Exited(Trouble {
        exit: status.ok().and_then(|status| status.code()),
        ..Trouble::new("worker_process_exited")
    }));
}

fn command(program: &Path, arguments: Vec<OsString>, cuda: Option<&Path>) -> Command {
    let mut command = Command::new(program);
    command
        .args(arguments)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW)
        .kill_on_drop(true);
    for (name, _) in std::env::vars_os() {
        let known = name.to_string_lossy().to_uppercase();
        if HIDDEN.contains(&known.as_str())
            || HIDDEN_KINDS.iter().any(|kind| known.starts_with(kind))
        {
            command.env_remove(name);
        }
    }
    let system = PathBuf::from(std::env::var_os("SystemRoot").unwrap_or_default());
    let folders = cuda
        .into_iter()
        .chain(program.parent())
        .map(Path::to_path_buf)
        .chain([system.join("System32"), system]);
    if let Ok(path) = std::env::join_paths(folders) {
        command.env("PATH", path);
    }
    if let Some(cuda) = cuda {
        command.env(CUDA_FOLDER, cuda);
    }
    if let Some(folder) = program.parent() {
        command.current_dir(folder);
    }
    command
}

fn kanaria_arguments(model: &Path, program: &Path, with_words: bool) -> Vec<OsString> {
    let mut arguments: Vec<OsString> = vec![
        "--model-dir".into(),
        model.into(),
        "--ort-dylib".into(),
        program.with_file_name(ONNX_RUNTIME).into(),
        "--threads".into(),
        THREADS.to_string().into(),
        "--beam-size".into(),
        KANARIA_BEAMS.to_string().into(),
    ];
    if with_words {
        arguments.push("--await-hotwords".into());
    }
    arguments
}

fn hotwords(words: &[Arc<str>]) -> String {
    let entries: Value = words.iter().map(|word| hotword(word)).collect();
    json!({"type": "hotwords", "entries": entries}).to_string()
}

fn hotword(word: &str) -> Value {
    json!({"surface": word, "readings": catalog::readings(word)})
}

fn kanaria_task(id: u64, samples: usize, words: &[String]) -> String {
    let mut task = json!({"type": "recognize", "id": id, "samples": samples});
    if !words.is_empty() {
        task["hotwords"] = words.iter().map(|word| hotword(word)).collect();
    }
    task.to_string()
}

fn text(message: &ToSpeech) -> String {
    serde_json::to_string(message).unwrap_or_default()
}

fn line(message: &ToSpeech) -> Packet {
    Packet::Line(text(message))
}

async fn write_packets(mut stdin: ChildStdin, mut packets: UnboundedReceiver<Packet>) {
    while let Some(packet) = packets.recv().await {
        let (mut head, sound) = match packet {
            Packet::Line(line) => (line, None),
            Packet::Sound(line, sound) => (line, Some(sound)),
        };
        head.push('\n');
        let mut written = stdin.write_all(head.as_bytes()).await;
        if let (Ok(()), Some(sound)) = (&written, sound) {
            written = stdin.write_all(bytemuck::cast_slice(&sound)).await;
        }
        if written.is_err() || stdin.flush().await.is_err() {
            return;
        }
    }
}

fn read_lines(
    source: impl AsyncRead + Send + Unpin + 'static,
    mut each: impl FnMut(&str) + Send + 'static,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut source = BufReader::new(source);
        let mut line = Vec::new();
        while source
            .read_until(b'\n', &mut line)
            .await
            .is_ok_and(|length| length > 0)
        {
            each(&String::from_utf8_lossy(&line));
            line.clear();
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_speech_worker_is_understood() {
        let read = |line: &str| from_speech(line);
        assert!(matches!(
            read(r#"{"gpus":[{"device_id":"vulkan-index-0","registry_index":0,"name":"Vulkan0","description":"GPU","device_type":"gpu","memory_total_bytes":1,"memory_free_bytes":1}]}"#),
            Some(News::Found(gpus)) if gpus.len() == 1
        ));
        assert!(read(r#"{"loading":"warming"}"#).is_none());
        assert!(matches!(
            read(r#"{"loaded":{"device":{"device_id":"cpu","name":"CPU"},"backend":"CPU","model_load_seconds":0.1}}"#),
            Some(News::Loaded(loaded)) if &*loaded.backend == "CPU" && &*loaded.device == "cpu"
        ));
        assert!(matches!(
            read(r#"{"recognized":{"id":3,"text":"hi","language":"en","audio_seconds":1.0,"decode_seconds":0.1}}"#),
            Some(News::Answered(Ok(heard))) if &*heard.text == "hi" && heard.language.as_deref() == Some("en") && heard.took == Duration::from_millis(100)
        ));
        let refused = r#"{"failed":{"id":null,"code":"model_invalid","native_reason":null,"native_status":null}}"#;
        assert!(matches!(
            read(refused),
            Some(News::Refused(trouble)) if trouble == Trouble::new("model_invalid")
        ));
        let failed = r#"{"failed":{"id":3,"code":"decode_failure","native_reason":"output_repetition","native_status":15}}"#;
        assert!(matches!(
            read(failed),
            Some(News::Answered(Err(trouble))) if trouble.native == Some(("output_repetition".into(), 15))
        ));
    }

    #[test]
    fn a_worker_does_not_see_other_settings_of_the_user() {
        let hostile = [
            "LLAMA_ARG_CTX_SIZE",
            "CUDA_VISIBLE_DEVICES",
            "GGML_CUDA_NO_PINNED",
            "GGML_VK_VISIBLE_DEVICES",
            "HF_TOKEN",
            "GGML_BACKEND_PATH",
            "TRANSCRIBE_BACKENDS",
            CUDA_FOLDER,
            "APPDATA",
            "PROGRAMDATA",
        ];
        for name in hostile.into_iter().chain(["PURIPULY_KEPT"]) {
            unsafe { std::env::set_var(name, "1") };
        }
        let system = std::env::var("SystemRoot").unwrap();
        let program = Path::new(r"C:\app\worker.exe");
        for cuda in [None, Some(Path::new(r"C:\cuda"))] {
            let command = command(program, Vec::new(), cuda);
            let changed: std::collections::BTreeMap<_, _> = command
                .as_std()
                .get_envs()
                .map(|(name, value)| {
                    let value = value.map(|value| value.to_string_lossy().into_owned());
                    (name.to_string_lossy().to_uppercase(), value)
                })
                .collect();
            for name in hostile {
                let folder = cuda.filter(|_| name == CUDA_FOLDER);
                let folder = folder.map(|folder| folder.display().to_string());
                assert_eq!(changed[name], folder, "{name}");
            }
            assert!(!changed.contains_key("PURIPULY_KEPT"));
            let first = if cuda.is_some() { r"C:\cuda;" } else { "" };
            let path = format!(r"{first}C:\app;{system}\System32;{system}");
            assert_eq!(changed["PATH"], Some(path));
        }
    }

    #[test]
    fn kanaria_is_started_with_these_arguments() {
        for with_words in [false, true] {
            let program = Path::new(r"C:\app\worker.exe");
            let arguments = kanaria_arguments(Path::new(r"C:\model"), program, with_words);
            let mut expected = vec![
                "--model-dir",
                r"C:\model",
                "--ort-dylib",
                r"C:\app\onnxruntime.dll",
                "--threads",
                "2",
                "--beam-size",
                "4",
            ];
            expected.extend(with_words.then_some("--await-hotwords"));
            assert_eq!(arguments, expected);
        }
    }

    #[test]
    fn kanaria_is_understood() {
        assert!(matches!(
            from_kanaria(r#"{"event":"ready","protocol":1,"pid":4,"hotwords":{"accepted":2,"rejected":1}}"#),
            Some(News::Loaded(loaded)) if loaded.rejected_words == 1
        ));
        assert!(matches!(
            from_kanaria(r#"{"event":"fatal","error":"no model"}"#),
            Some(News::Refused(_))
        ));
        assert!(matches!(
            from_kanaria(r#"{"id":1,"status":"ok","text":"はい","recognize_ms":4.5}"#),
            Some(News::Answered(Ok(heard))) if &*heard.text == "はい" && heard.took == Duration::from_micros(4_500)
        ));
        assert!(matches!(
            from_kanaria(r#"{"id":1,"status":"error","error":"x"}"#),
            Some(News::Answered(Err(_)))
        ));
    }

    #[test]
    fn orders_are_written_as_the_workers_read_them() {
        let load = ToSpeech::Load {
            model: Path::new("m.gguf"),
            backend: "cpu",
            device: "cpu",
            threads: 2,
            channel: Some("self"),
        };
        assert_eq!(
            text(&load),
            r#"{"load":{"model":"m.gguf","backend":"cpu","device":"cpu","threads":2,"channel":"self"}}"#
        );
        for (language, said) in [(Some("ja"), r#""ja""#), (None, "null")] {
            let recognize = ToSpeech::Recognize {
                id: 3,
                channel: "peer",
                language,
                samples: 16,
            };
            assert_eq!(
                text(&recognize),
                format!(
                    r#"{{"recognize":{{"id":3,"channel":"peer","language":{said},"samples":16}}}}"#
                )
            );
        }
        assert_eq!(text(&ToSpeech::Look {}), r#"{"look":{}}"#);
        assert_eq!(text(&ToSpeech::Cancel { id: 7 }), r#"{"cancel":{"id":7}}"#);
        assert_eq!(
            hotwords(&["カナリア".into(), "漢字".into()]),
            r#"{"type":"hotwords","entries":[{"surface":"カナリア","readings":["かなりあ"]},{"surface":"漢字","readings":[]}]}"#
        );
        assert_eq!(
            kanaria_task(3, 16, &[]),
            r#"{"type":"recognize","id":3,"samples":16}"#
        );
        assert_eq!(
            kanaria_task(3, 16, &["マイク".into()]),
            r#"{"type":"recognize","id":3,"samples":16,"hotwords":[{"surface":"マイク","readings":["まいく"]}]}"#
        );
    }
}
