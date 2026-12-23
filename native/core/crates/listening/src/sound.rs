use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use puripuly_audio::loopback::{self, Captured};
use puripuly_audio::microphone::{Microphone, Purpose};
use puripuly_base::speech::SoundSource;
use puripuly_base::{Channel, Clock, Failure, FailureCategory, paths};
use puripuly_models as models;
use puripuly_speech::{Numbers, Runtime, Silero, SmartTurn};
use tokio::sync::watch;
use tokio::task::spawn_blocking;

use crate::plan::Source;

#[derive(Clone, Debug)]
pub struct EarFiles {
    pub library: PathBuf,
    pub silero: PathBuf,
    pub smart_turn: PathBuf,
}

impl EarFiles {
    pub fn from_environment() -> Self {
        let within = |root: PathBuf| {
            ["site-packages", "onnxruntime", "capi", "onnxruntime.dll"]
                .iter()
                .fold(root, |path, part| path.join(part))
        };
        let directory = paths::executable_directory();
        let installed = within(directory.clone());
        let library = if installed.is_file() {
            installed
        } else {
            directory
                .ancestors()
                .map(|root| within(root.join(".venv").join("Lib")))
                .find(|path| path.is_file())
                .unwrap_or(installed)
        };
        Self {
            library,
            silero: paths::shared_data().join("vad").join("silero_vad.onnx"),
            smart_turn: models::smart_turn(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct Judges {
    pub runtime: Runtime,
    pub smart_turn: SmartTurn,
}

#[derive(Clone)]
pub struct Ears {
    files: Arc<EarFiles>,
    judges: Arc<Mutex<Option<Judges>>>,
    pub(crate) numbers: Numbers,
    clock: Clock,
}

pub(crate) struct Opened {
    pub source: Box<dyn SoundSource>,
    pub silero: Silero,
    pub judges: Judges,
    pub captured: Option<watch::Receiver<Captured>>,
}

impl Ears {
    pub fn new(files: EarFiles, clock: Clock) -> Self {
        Self {
            files: Arc::new(files),
            judges: Arc::default(),
            numbers: Numbers::default(),
            clock,
        }
    }

    fn judges(&self) -> Result<Judges, Failure> {
        let mut judges = self.judges.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(judges) = &*judges {
            return Ok(judges.clone());
        }
        let runtime = Runtime::load(&self.files.library)?;
        let smart_turn = SmartTurn::new(runtime.clone(), self.files.smart_turn.clone(), self.clock);
        Ok(judges
            .insert(Judges {
                runtime,
                smart_turn,
            })
            .clone())
    }

    async fn silero(&self, channel: Channel) -> Result<(Silero, Judges), Arc<Failure>> {
        let ears = self.clone();
        let loading = spawn_blocking(move || {
            let judges = ears.judges()?;
            let silero = Silero::load(&judges.runtime, &ears.files.silero, channel)?;
            Ok((silero, judges))
        });
        loading
            .await
            .unwrap_or_else(|_| Err(not_opened(channel)))
            .map_err(Arc::new)
    }

    pub(crate) async fn open(
        self,
        channel: Channel,
        source: Source,
        microphone: Microphone,
        purpose: Purpose,
    ) -> Result<Opened, Arc<Failure>> {
        let sound = async {
            match source {
                Source::Microphone => {
                    let listener = microphone.open(purpose).await?;
                    Ok((Box::new(listener) as Box<dyn SoundSource>, None))
                }
                Source::PcSound {
                    target,
                    output_device,
                } => {
                    let clock = self.clock;
                    let sound =
                        spawn_blocking(move || loopback::open(&target, &output_device, clock))
                            .await
                            .unwrap_or_else(|_| Err(not_opened(channel)))?;
                    let captured = sound.state();
                    Ok((Box::new(sound) as Box<dyn SoundSource>, Some(captured)))
                }
            }
        };
        let ((silero, judges), (source, captured)) = tokio::try_join!(self.silero(channel), sound)?;
        Ok(Opened {
            source,
            silero,
            judges,
            captured,
        })
    }
}

pub(crate) fn not_opened(channel: Channel) -> Failure {
    let channel = match channel {
        Channel::Own => "self",
        Channel::Peer => "peer",
    };
    let code = format!("capture.{channel}.source_open_failed");
    Failure::new("capture", "source_open", &code, FailureCategory::Internal)
}
