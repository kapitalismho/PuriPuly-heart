use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use puripuly_messages::renderer::{
    Block, BlockVariant, Calibration, CleanupFailure, FailureReason, FromRenderer, NativeCause,
    NativeFailure as NativeReport, Publication, ReadingSpan as SharedSpan, Refresh, RefreshPhase,
    Refreshes, RendererFailure, Scene, Start, StopReason, ToRenderer, RENDERER_CONTRACT,
};
use puripuly_messages::to_line;
use serde_json::json;
use thiserror::Error;
use tokio::sync::mpsc;
use tokio::time::Instant;
use crate::openvr::RuntimeStopReason;
use crate::readings::{CaptionReadings, ReadingSpan};
use crate::runtime::{RuntimeFailure, StartupError};
use crate::runtime_diagnostics::NativeFailure;
use crate::state::{
    NativeFreshRenderGenerations, NativeQuietTailEpisode, NativeQuietTailEpisodes,
    NativeQuietTailPhase, OverlayPresentationBlock, OverlayPresentationBlockVariant,
    OverlayPresentationCalibration, OverlayPresentationSnapshot,
    SemanticRetirementFrontier,
};

#[derive(Debug, Error)]
pub enum PipeError {
    #[error("pipe write failed: {0}")]
    Write(String),
    #[error("pipe protocol error: {0}")]
    Protocol(String),
}

pub enum Line {
    Start(Start),
    Scene(OverlayPresentationSnapshot),
}

#[derive(Debug)]
pub enum Incoming {
    Scene(OverlayPresentationSnapshot),
    Closed,
}

pub(crate) struct OwnerStatus<'a> {
    pub(crate) classification: &'static str,
    pub(crate) desired_visible: bool,
    pub(crate) observed_runtime_visible: Option<bool>,
    pub(crate) steamvr_scene_app: Option<&'static str>,
    pub(crate) steamvr_version: Option<&'a str>,
}

pub struct Pipe {
    messages: mpsc::Receiver<Result<Line, PipeError>>,
    output: Box<dyn Write + Send>,
    logged_status: String,
}

impl Pipe {
    pub(crate) fn over_stdio() -> io::Result<Self> {
        let (input, output) = claim_stdio()?;
        Ok(Self::new(input, output))
    }

    pub(crate) fn new(
        input: impl Read + Send + 'static,
        output: impl Write + Send + 'static,
    ) -> Self {
        let (sender, messages) = mpsc::channel(8);
        thread::spawn(move || {
            for line in BufReader::new(input).lines() {
                let message = line
                    .map_err(|error| PipeError::Protocol(error.to_string()))
                    .and_then(|line| read(&line));
                let broken = message.is_err();
                if sender.blocking_send(message).is_err() || broken {
                    return;
                }
            }
        });
        Self::over(messages, output)
    }

    pub fn over(
        messages: mpsc::Receiver<Result<Line, PipeError>>,
        output: impl Write + Send + 'static,
    ) -> Self {
        Self {
            messages,
            output: Box::new(output),
            logged_status: String::new(),
        }
    }

    pub(crate) async fn start(&mut self) -> Result<Option<Start>, StartupError> {
        match self.messages.recv().await {
            None => Ok(None),
            Some(Ok(Line::Start(start))) if start.contract == RENDERER_CONTRACT => Ok(Some(start)),
            Some(Ok(Line::Start(start))) => Err(StartupError::ContractMismatch(format!(
                "expected contract={RENDERER_CONTRACT} but received {}",
                start.contract
            ))),
            Some(Ok(Line::Scene(_))) => Err(StartupError::Start("expected the start line".into())),
            Some(Err(error)) => Err(StartupError::Start(error.to_string())),
        }
    }

    pub async fn first_scene(&mut self) -> Result<Option<OverlayPresentationSnapshot>, PipeError> {
        match self.next().await? {
            Incoming::Scene(scene) => Ok(Some(scene)),
            Incoming::Closed => Ok(None),
        }
    }

    pub(crate) async fn next(&mut self) -> Result<Incoming, PipeError> {
        match self.messages.recv().await {
            None => Ok(Incoming::Closed),
            Some(Ok(Line::Scene(scene))) => Ok(Incoming::Scene(scene)),
            Some(Ok(Line::Start(_))) => Err(misplaced()),
            Some(Err(error)) => Err(error),
        }
    }

    pub(crate) fn ready(&mut self) -> Result<(), PipeError> {
        self.tell(&FromRenderer::Ready)
    }

    pub(crate) fn applied(&mut self, scene: u64) -> Result<(), PipeError> {
        self.tell(&FromRenderer::Applied { scene })
    }

    pub(crate) fn stopping(&mut self, reason: RuntimeStopReason) -> Result<(), PipeError> {
        self.tell(&FromRenderer::Stopped {
            reason: match reason {
                RuntimeStopReason::RuntimeQuit => StopReason::RuntimeQuit,
                RuntimeStopReason::DriverRequestedQuit => StopReason::DriverRequestedQuit,
            },
        })
    }

    pub(crate) fn failed_to_start(&mut self, error: &StartupError) -> Result<(), PipeError> {
        self.tell(&FromRenderer::Failed(RendererFailure {
            reason: reason(error.failure_reason()),
            phase: None,
            native: error.native_failure().map(native),
            cleanup: None,
        }))
    }

    pub(crate) fn failed(
        &mut self,
        primary: &RuntimeFailure,
        cleanup: Option<&RuntimeFailure>,
    ) -> Result<(), PipeError> {
        self.tell(&FromRenderer::Failed(RendererFailure {
            reason: reason(primary.failure_reason()),
            phase: None,
            native: primary.native_failure().map(native),
            cleanup: cleanup.map(|failure| CleanupFailure {
                reason: reason(failure.failure_reason()),
                native: failure.native_failure().map(native),
            }),
        }))
    }

    pub(crate) fn log_status(&mut self, status: OwnerStatus<'_>) {
        let line = format!(
            "runtime_state presentation_classification={} desired_visible={} observed_runtime_visible={} steamvr_scene_app={} steamvr_version={}",
            json!(status.classification),
            status.desired_visible,
            json!(status.observed_runtime_visible),
            json!(status.steamvr_scene_app),
            json!(status.steamvr_version),
        );
        if line != self.logged_status {
            eprintln!("[overlay][INFO] {line}");
            self.logged_status = line;
        }
    }

    fn tell(&mut self, message: &FromRenderer) -> Result<(), PipeError> {
        let mut line = to_line(message);
        line.push('\n');
        self.output
            .write_all(line.as_bytes())
            .and_then(|()| self.output.flush())
            .map_err(|error| PipeError::Write(error.to_string()))
    }
}

fn read(line: &str) -> Result<Line, PipeError> {
    match serde_json::from_str(line).map_err(|error| PipeError::Protocol(error.to_string()))? {
        ToRenderer::Start(start) => Ok(Line::Start(start)),
        ToRenderer::Scene(scene) => Ok(Line::Scene(Arc::unwrap_or_clone(scene).into())),
        ToRenderer::Bounds(_) | ToRenderer::Look(_) | ToRenderer::Interaction(_) => {
            Err(misplaced())
        }
    }
}

fn misplaced() -> PipeError {
    PipeError::Protocol("message does not apply to SteamVR captions".into())
}

fn fade_deadline(expires_at_ms: u64) -> Option<Instant> {
    let epoch = SystemTime::now().duration_since(UNIX_EPOCH).ok()?;
    let remaining = Duration::from_millis(expires_at_ms).saturating_sub(epoch);
    (remaining <= Duration::from_millis(i32::MAX as u64))
        .then(|| Instant::now().checked_add(remaining))
        .flatten()
}

fn reason(name: &str) -> FailureReason {
    FailureReason::parse(name).unwrap_or(FailureReason::Unknown)
}

fn native(failure: NativeFailure) -> NativeReport {
    NativeReport {
        stage: failure.native_stage.to_owned(),
        code: failure.native_code,
        secondary: failure.secondary.map(|cause| NativeCause {
            stage: cause.native_stage.to_owned(),
            code: cause.native_code,
        }),
    }
}

#[cfg(windows)]
pub(crate) fn claim_stdio() -> io::Result<(File, File)> {
    use std::os::windows::io::AsHandle;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::Console::{
        GetStdHandle, SetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
    };

    unsafe extern "C" {
        fn _dup2(from: i32, to: i32) -> i32;
    }

    let input = File::from(io::stdin().as_handle().try_clone_to_owned()?);
    let output = File::from(io::stdout().as_handle().try_clone_to_owned()?);
    unsafe {
        _dup2(2, 1);
        SetStdHandle(STD_OUTPUT_HANDLE, GetStdHandle(STD_ERROR_HANDLE)?)?;
        SetStdHandle(STD_INPUT_HANDLE, HANDLE::default())?;
    }
    Ok((input, output))
}

#[cfg(not(windows))]
pub(crate) fn claim_stdio() -> io::Result<(io::Stdin, io::Stdout)> {
    Ok((io::stdin(), io::stdout()))
}

impl From<Scene> for OverlayPresentationSnapshot {
    fn from(scene: Scene) -> Self {
        Self {
            revision: scene.number,
            calibration: scene.calibration.into(),
            blocks: scene.blocks.into_iter().map(Into::into).collect(),
            native_fresh_render_generations: generations(scene.refresh),
            semantic_retirement_frontiers: scene
                .retirement_frontiers
                .into_iter()
                .map(Into::into)
                .collect(),
            speaker_divider: scene.speaker_divider,
            lower_slot: scene.lower_slot,
        }
    }
}

impl From<Calibration> for OverlayPresentationCalibration {
    fn from(shared: Calibration) -> Self {
        Self {
            anchor: shared.anchor,
            offset_x: shared.offset_x as f32,
            offset_y: shared.offset_y as f32,
            distance: shared.distance as f32,
            text_scale: shared.text_scale as f32,
            background_alpha: shared.background_alpha as f32,
        }
    }
}

impl From<Publication> for SemanticRetirementFrontier {
    fn from(shared: Publication) -> Self {
        Self {
            scope: shared.scope.to_string(),
            generation: shared.generation,
            order: shared.order,
            index: shared.index,
        }
    }
}

impl From<Block> for OverlayPresentationBlock {
    fn from(shared: Block) -> Self {
        let mut readings = CaptionReadings {
            primary_reading_text: shared.primary_reading_text,
            secondary_reading_text: shared.secondary_reading_text,
            primary_readings: shared.primary_readings.map(spans),
            secondary_readings: shared.secondary_readings.map(spans),
            primary_reading_eligible: shared.primary_reading_eligible,
            secondary_reading_eligible: shared.secondary_reading_eligible,
        };
        let peer = shared.channel == puripuly_messages::Channel::Peer;
        readings.validate(
            &shared.primary_text,
            &shared.secondary_text,
            peer && shared.block_variant == BlockVariant::Finalized,
        );
        let (scope, generation, order, index) = match shared.publication {
            Some(place) => (
                Some(place.scope.to_string()),
                Some(place.generation),
                Some(place.order),
                Some(place.index),
            ),
            None => (None, None, None, None),
        };
        Self {
            id: shared.id,
            occupant_key: shared.occupant_key,
            appearance_seq: shared.appearance_seq,
            channel: shared.channel.as_str().to_owned(),
            block_variant: match shared.block_variant {
                BlockVariant::ActiveSelf => OverlayPresentationBlockVariant::ActiveSelf,
                BlockVariant::ActivePeer => OverlayPresentationBlockVariant::ActivePeer,
                BlockVariant::Finalized => OverlayPresentationBlockVariant::Finalized,
            },
            primary_text: shared.primary_text.to_string(),
            secondary_text: shared.secondary_text.to_string(),
            secondary_enabled: shared.secondary_enabled,
            peer_primary_is_source: shared.peer_primary_is_source,
            primary_language: shared.primary_language.map(|name| name.to_string()),
            secondary_language: shared.secondary_language.map(|name| name.to_string()),
            readings,
            publication_scope: scope,
            publication_generation: generation,
            publication_order: order,
            publication_index: index,
            speaker_style: shared.speaker_style.map(|style| style.as_str().to_owned()),
            fade_deadline: shared.expires_at_ms.and_then(fade_deadline),
        }
    }
}

fn spans(shared: Arc<[SharedSpan]>) -> Arc<[ReadingSpan]> {
    shared
        .iter()
        .map(|span| ReadingSpan {
            start: span.start,
            end: span.end,
            text: span.text.clone(),
            reading: span.reading.clone(),
            language: span.language.clone(),
            scheme: span.scheme.map(|scheme| scheme.as_str().to_owned()),
        })
        .collect()
}

fn generations(shared: Refreshes) -> Option<NativeFreshRenderGenerations> {
    if shared.is_empty() {
        return None;
    }
    let split = |refresh: Option<Refresh>| match refresh {
        Some(Refresh { generation, target }) => {
            let (id, episode) = target
                .map(|target| {
                    let episode = NativeQuietTailEpisode {
                        phase: match target.phase {
                            RefreshPhase::Stream => NativeQuietTailPhase::Stream,
                            RefreshPhase::Final => NativeQuietTailPhase::Final,
                        },
                        generation: target.episode,
                    };
                    (target.id, episode)
                })
                .unzip();
            (Some(generation), id, episode)
        }
        None => (None, None, None),
    };
    let (self_generation, self_target, self_episode) = split(shared.own);
    let (peer, peer_target, peer_episode) = split(shared.peer);
    Some(NativeFreshRenderGenerations {
        self_generation,
        peer,
        self_target,
        peer_target,
        quiet_tail_episodes: (self_episode.is_some() || peer_episode.is_some()).then_some(
            NativeQuietTailEpisodes {
                self_episode,
                peer: peer_episode,
            },
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logging::OverlayLogger;
    use crate::openvr::{FakeOpenVr, OpenVrRuntimeEvent};
    use crate::renderer::CaptionRenderer;
    use crate::runtime::NativePresentationOwner;
    use crate::state::SemanticRetirementFrontier;
    use serde_json::Value;

    fn scene(number: u64, text: &str) -> Value {
        json!({
            "type": "scene",
            "number": number,
            "calibration": Calibration::default(),
            "blocks": [{
                "id": "self:1", "occupant_key": "self:1", "appearance_seq": 1,
                "channel": "self", "block_variant": "finalized",
                "primary_text": text, "secondary_text": "", "secondary_enabled": true
            }]
        })
    }

    async fn session(quit: bool) -> (bool, Vec<Value>) {
        let (input, mut to_child) = io::pipe().unwrap();
        let (from_child, output) = io::pipe().unwrap();
        let parent = thread::spawn(move || {
            let start = json!({"type": "start", "contract": RENDERER_CONTRACT, "surface": {
                "kind": "steamvr", "compatibility": false, "log_directory": "logs"
            }});
            writeln!(to_child, "{start}\n{}", scene(4, "one")).unwrap();
            let mut heard = Vec::new();
            let mut to_child = Some(to_child);
            for line in BufReader::new(from_child).lines() {
                let message: Value = serde_json::from_str(&line.unwrap()).unwrap();
                if message == json!({"type": "applied", "scene": 4}) {
                    let next = scene(5, "two");
                    writeln!(to_child.as_mut().unwrap(), "{next}").unwrap();
                } else if message == json!({"type": "applied", "scene": 5}) && !quit {
                    to_child = None;
                }
                heard.push(message);
            }
            heard
        });

        let mut pipe = Pipe::new(input, output);
        assert!(pipe.start().await.unwrap().is_some());
        let first = pipe.first_scene().await.unwrap().unwrap();
        let openvr = FakeOpenVr::default();
        if quit {
            openvr.push_runtime_event(OpenVrRuntimeEvent::Quit);
        }
        let renderer = CaptionRenderer::new_for_test().unwrap();
        let mut owner = NativePresentationOwner::new(first, renderer, openvr);
        let logger = OverlayLogger::from_streams(Box::new(io::sink()), Box::new(io::sink()));
        let run = owner.run(&mut pipe, &logger);
        let result = tokio::time::timeout(Duration::from_secs(5), run).await;
        drop(pipe);
        (matches!(result, Ok(Ok(()))), parent.join().unwrap())
    }

    #[tokio::test]
    async fn each_scene_is_answered_once_and_closed_input_ends_the_session() {
        assert_eq!(
            session(false).await,
            (
                true,
                vec![
                    json!({"type": "ready"}),
                    json!({"type": "applied", "scene": 4}),
                    json!({"type": "applied", "scene": 5}),
                ]
            )
        );
    }

    #[tokio::test]
    async fn steamvr_quitting_is_told_as_a_stop() {
        assert_eq!(
            session(true).await,
            (
                true,
                vec![json!({"type": "stopped", "reason": "runtime_quit"})]
            )
        );
    }

    #[test]
    fn a_scene_keeps_everything_the_core_said() {
        let expires_at_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64
            + 60_000;
        let line = json!({
            "type": "scene",
            "number": 9,
            "calibration": {
                "anchor": "spatial_locked", "offset_x": 0.1, "offset_y": 0.2, "distance": 1.3,
                "text_scale": 1.4, "background_alpha": 0.5
            },
            "speaker_divider": true,
            "lower_slot": true,
            "blocks": [{
                "id": "peer:7", "occupant_key": "peer:7", "appearance_seq": 3, "channel": "peer",
                "block_variant": "finalized", "primary_text": "語", "secondary_text": "word",
                "secondary_enabled": false, "peer_primary_is_source": true,
                "primary_language": "ja", "secondary_language": "en", "speaker_style": "cyan",
                "primary_reading_eligible": true,
                "primary_readings": [{
                    "start": 0, "end": 1, "text": "語", "reading": "ご",
                    "language": "ja", "scheme": "furigana"
                }],
                "publication": {"scope": "s", "generation": 2, "order": 5, "index": 6},
                "expires_at_ms": expires_at_ms
            }],
            "refresh": {
                "self": {"generation": 11},
                "peer": {
                    "generation": 12,
                    "target": {"id": "peer:7", "phase": "stream", "episode": 13}
                }
            },
            "retirement_frontiers": [{"scope": "s", "generation": 2, "order": 5, "index": 4}]
        });
        let Ok(Line::Scene(mut scene)) = read(&line.to_string()) else {
            panic!("a scene was expected");
        };
        let fades_in = scene.blocks[0].fade_deadline.take().unwrap() - Instant::now();
        assert!((Duration::from_secs(55)..=Duration::from_secs(60)).contains(&fades_in));
        assert_eq!(
            scene,
            OverlayPresentationSnapshot {
                revision: 9,
                calibration: OverlayPresentationCalibration {
                    anchor: "spatial_locked".into(),
                    offset_x: 0.1,
                    offset_y: 0.2,
                    distance: 1.3,
                    text_scale: 1.4,
                    background_alpha: 0.5,
                },
                blocks: vec![OverlayPresentationBlock {
                    id: "peer:7".into(),
                    occupant_key: "peer:7".into(),
                    appearance_seq: 3,
                    channel: "peer".into(),
                    block_variant: OverlayPresentationBlockVariant::Finalized,
                    primary_text: "語".into(),
                    secondary_text: "word".into(),
                    secondary_enabled: false,
                    peer_primary_is_source: true,
                    primary_language: Some("ja".into()),
                    secondary_language: Some("en".into()),
                    readings: CaptionReadings {
                        primary_readings: Some(Arc::new([ReadingSpan {
                            start: 0,
                            end: 1,
                            text: "語".into(),
                            reading: Some("ご".into()),
                            language: Some("ja".into()),
                            scheme: Some("furigana".into()),
                        }])),
                        primary_reading_eligible: true,
                        ..Default::default()
                    },
                    publication_scope: Some("s".into()),
                    publication_generation: Some(2),
                    publication_order: Some(5),
                    publication_index: Some(6),
                    speaker_style: Some("cyan".into()),
                    fade_deadline: None,
                }],
                native_fresh_render_generations: Some(NativeFreshRenderGenerations {
                    self_generation: Some(11),
                    peer: Some(12),
                    self_target: None,
                    peer_target: Some("peer:7".into()),
                    quiet_tail_episodes: Some(NativeQuietTailEpisodes {
                        self_episode: None,
                        peer: Some(NativeQuietTailEpisode {
                            phase: NativeQuietTailPhase::Stream,
                            generation: 13,
                        }),
                    }),
                }),
                semantic_retirement_frontiers: vec![SemanticRetirementFrontier {
                    scope: "s".into(),
                    generation: 2,
                    order: 5,
                    index: 4,
                }],
                speaker_divider: true,
                lower_slot: true,
            }
        );
    }
}
