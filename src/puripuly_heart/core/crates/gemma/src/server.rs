use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::paths;
use puripuly_models::llama_folder;
use reqwest::Client;
use tokio::net::TcpListener;
use tokio::process::{Child, Command};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::oneshot;
use tokio::time::{sleep, timeout};

use crate::cache;
use crate::choice::{Model, Route};
use crate::command::{Launch, Threads};
use crate::gpu::{self, Device};
use crate::llama::Llama;
use crate::trouble::Trouble;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const PROGRAM: &str = "llama-server.exe";
const VULKAN: &str = "vulkan";
const QUESTION_LIMIT: Duration = Duration::from_secs(10);
const HEALTH_EVERY: Duration = Duration::from_millis(150);
const HIDDEN: [&str; 6] = [
    "HF_TOKEN",
    "GGML_BACKEND_PATH",
    "TRANSCRIBE_BACKENDS",
    "PURIPULY_ASR_CUDA_DIR",
    "APPDATA",
    "PROGRAMDATA",
];
const HIDDEN_KINDS: [&str; 4] = ["LLAMA_ARG_", "CUDA_", "GGML_CUDA_", "GGML_VK_"];

#[derive(Clone, Debug)]
pub struct Program {
    pub server: PathBuf,
    pub backends: PathBuf,
}

impl Program {
    pub fn with_backends_beside(server: PathBuf) -> Self {
        let backends = server.parent().map(Path::to_path_buf).unwrap_or_default();
        Self { server, backends }
    }

    fn is_installed(&self) -> bool {
        self.server.is_file() && self.backends.is_dir()
    }
}

#[derive(Clone, Debug)]
pub struct Programs {
    pub cpu: Program,
    pub vulkan: Program,
}

impl Programs {
    pub fn from_environment() -> Self {
        let folder = llama_folder();
        let cpu = Program::with_backends_beside(folder.join(PROGRAM));
        let vulkan = Program {
            server: cpu.server.clone(),
            backends: folder.join(VULKAN),
        };
        Self { cpu, vulkan }
    }
}

pub(crate) struct Plan {
    pub programs: Programs,
    pub cuda: Option<PathBuf>,
    pub model: Model,
    pub folder: PathBuf,
    pub route: Route,
    pub gpu: Option<Device>,
    pub data: PathBuf,
    pub cache: PathBuf,
    pub client: Client,
}

#[derive(Clone)]
pub(crate) struct Running {
    pub llama: Llama,
    pub model: Model,
    pub route: Route,
    pub device: Option<Arc<str>>,
    pub profile: Arc<str>,
}

pub(crate) enum News {
    Started(Running),
    Gone(Trouble),
}

pub(crate) struct Server {
    kill: Option<oneshot::Sender<()>>,
    news: UnboundedReceiver<News>,
}

impl Server {
    pub fn start(plan: Plan) -> Self {
        let (kill, killed) = oneshot::channel();
        let (outbox, news) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            let trouble = run(plan, killed, &outbox).await;
            let _ = outbox.send(News::Gone(trouble));
        });
        Self {
            kill: Some(kill),
            news,
        }
    }

    pub fn kill(&mut self) {
        if let Some(kill) = self.kill.take() {
            let _ = kill.send(());
        }
    }

    pub async fn news(&mut self) -> News {
        self.news
            .recv()
            .await
            .unwrap_or(News::Gone(Trouble::Exited(None)))
    }
}

async fn run(
    plan: Plan,
    mut killed: oneshot::Receiver<()>,
    news: &UnboundedSender<News>,
) -> Trouble {
    let launched = tokio::select! {
        launched = launch(plan) => launched,
        _ = &mut killed => return Trouble::Released,
    };
    let (mut child, running) = match launched {
        Ok(launched) => launched,
        Err(trouble) => return trouble,
    };
    let llama = running.llama.clone();
    let ready = async {
        while !llama.is_ready().await {
            sleep(HEALTH_EVERY).await;
        }
    };
    tokio::pin!(ready);
    let mut started = Some(running);
    loop {
        tokio::select! {
            status = child.wait() => {
                return Trouble::Exited(status.ok().and_then(|status| status.code()));
            }
            _ = &mut killed => {
                if let Err(error) = child.start_kill() {
                    log::warn!("[ManagedGemma] llama-server could not be ended: {error}");
                }
                let status = child.wait().await;
                return Trouble::Exited(status.ok().and_then(|status| status.code()));
            }
            () = &mut ready, if started.is_some() => {
                if let Some(running) = started.take() {
                    let _ = news.send(News::Started(running));
                }
            }
        }
    }
}

async fn launch(plan: Plan) -> Result<(Child, Running), Trouble> {
    let program = match plan.route {
        Route::Cpu => plan.programs.cpu,
        Route::Vulkan => plan.programs.vulkan,
        Route::Cuda => Program::with_backends_beside(plan.cuda.unwrap_or_default().join(PROGRAM)),
    };
    let device = match (plan.route, &plan.gpu) {
        (Route::Cpu, _) | (_, None) => None,
        (Route::Vulkan, Some(gpu)) => Some(gpu.id.clone()),
        (Route::Cuda, Some(gpu)) => {
            let found = gpu::same_in_cuda(&devices(&program).await, &gpu.name);
            Some(found.ok_or(Trouble::UnknownGpu)?.id)
        }
    };
    check_version(&program).await.map_err(|error| match error {
        Trouble::Exited(_) => Trouble::WrongVersion,
        other => other,
    })?;
    if let Err(error) = tokio::fs::create_dir_all(&plan.cache).await {
        return Err(Trouble::NotLaunched(error.raw_os_error()));
    }
    let threads = match plan.route {
        Route::Cpu => Threads::saved_or_detected(&plan.data),
        _ => Threads::for_cores(1, 1),
    };
    let launch = Launch {
        server: &program.server,
        model: plan.model,
        folder: &plan.folder,
        route: plan.route,
        device: device.as_deref().unwrap_or("none"),
        threads,
        cache: &plan.cache,
    };
    let profile = cache::profile(&launch, plan.gpu.as_ref().map(|gpu| &*gpu.name));
    let not_launched = |error: std::io::Error| Trouble::NotLaunched(error.raw_os_error());
    let port = free_port().await.map_err(not_launched)?;
    let child = command(&program)
        .args(launch.arguments(Some(port)))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(not_launched)?;
    let running = Running {
        llama: Llama::new(plan.client, port),
        model: plan.model,
        route: plan.route,
        device,
        profile: profile.into(),
    };
    Ok((child, running))
}

async fn free_port() -> std::io::Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
    Ok(listener.local_addr()?.port())
}

async fn check_version(program: &Program) -> Result<(), Trouble> {
    if !program.is_installed() {
        return Err(Trouble::ServerMissing);
    }
    if !cache::is_pinned_build(&ask(program, "--version").await?) {
        return Err(Trouble::WrongVersion);
    }
    Ok(())
}

#[derive(Debug, PartialEq)]
pub struct CudaProbe {
    pub cuda_devices: usize,
    pub matched: Option<Arc<str>>,
}

pub async fn probe_cuda(folder: &Path, name: &str) -> Result<CudaProbe, Trouble> {
    let program = Program::with_backends_beside(folder.join(PROGRAM));
    check_version(&program).await?;
    let devices = gpu::listed(&ask(&program, "--list-devices").await?);
    Ok(CudaProbe {
        cuda_devices: devices.iter().filter(|d| d.id.starts_with("CUDA")).count(),
        matched: gpu::same_in_cuda(&devices, name).map(|device| device.id),
    })
}

pub(crate) async fn devices(program: &Program) -> Vec<Device> {
    if !program.is_installed() {
        return Vec::new();
    }
    match ask(program, "--list-devices").await {
        Ok(output) => gpu::listed(&output),
        Err(_) => Vec::new(),
    }
}

async fn ask(program: &Program, question: &str) -> Result<String, Trouble> {
    let asked = command(program)
        .arg(question)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();
    let output = timeout(QUESTION_LIMIT, asked)
        .await
        .map_err(|_| Trouble::NotReady)?
        .map_err(|error| Trouble::NotLaunched(error.raw_os_error()))?;
    if !output.status.success() {
        return Err(Trouble::Exited(output.status.code()));
    }
    Ok(format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    ))
}

fn command(program: &Program) -> Command {
    let mut command = Command::new(&program.server);
    command
        .current_dir(&program.backends)
        .stdin(Stdio::null())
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
    let beside = program.server.parent().map(Path::to_path_buf);
    let folders = beside.into_iter().chain([
        paths::executable_directory(),
        system.join("System32"),
        system,
    ]);
    if let Ok(path) = std::env::join_paths(folders) {
        command.env("PATH", path);
    }
    command
}
