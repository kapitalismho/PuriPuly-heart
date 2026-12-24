use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::sync::Arc;
use std::thread;

use puripuly_messages::renderer::{
    Block, BlockVariant, Calibration, CleanupFailure, FailureReason, FromRenderer, NativeCause,
    NativeFailure as NativeReport, Publication, ReadingSpan as SharedSpan, Refresh, RefreshPhase,
    Refreshes, RendererFailure, Scene, Start, StopReason, ToRenderer, RENDERER_CONTRACT,
};
use puripuly_messages::to_line;
use serde_json::Value;
use tokio::sync::mpsc;

use crate::bridge::{fade_deadline, BridgeError, BridgeIncoming, OverlayBridgeEvent};
use crate::openvr::RuntimeStopReason;
use crate::readings::{CaptionReadings, ReadingSpan};
use crate::runtime::{RuntimeFailure, StartupError};
use crate::runtime_diagnostics::NativeFailure;
use crate::state::{
    NativeFreshRenderGenerations, NativeQuietTailEpisode, NativeQuietTailEpisodes,
    NativeQuietTailPhase, OverlayPresentationBlock, OverlayPresentationBlockVariant,
    OverlayPresentationCalibration, OverlayPresentationSnapshot, OverlayPrivateNotice,
    SemanticRetirementFrontier,
};

pub(crate) struct Pipe {
    messages: mpsc::Receiver<Result<ToRenderer, BridgeError>>,
    output: Box<dyn Write + Send>,
    notices: u64,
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
                    .map_err(|error| BridgeError::Protocol(error.to_string()))
                    .and_then(|line| {
                        serde_json::from_str(&line)
                            .map_err(|error| BridgeError::Protocol(error.to_string()))
                    });
                let broken = message.is_err();
                if sender.blocking_send(message).is_err() || broken {
                    return;
                }
            }
        });
        Self {
            messages,
            output: Box::new(output),
            notices: 0,
            logged_status: String::new(),
        }
    }

    pub(crate) async fn start(&mut self) -> Result<Option<Start>, StartupError> {
        match self.messages.recv().await {
            None => Ok(None),
            Some(Ok(ToRenderer::Start(start))) if start.contract == RENDERER_CONTRACT => {
                Ok(Some(start))
            }
            Some(Ok(ToRenderer::Start(start))) => Err(StartupError::ContractMismatch(format!(
                "expected contract={RENDERER_CONTRACT} but received {}",
                start.contract
            ))),
            Some(Ok(_)) => Err(StartupError::Manifest("expected the start line".into())),
            Some(Err(error)) => Err(StartupError::Manifest(error.to_string())),
        }
    }

    pub(crate) async fn first_scene(
        &mut self,
    ) -> Result<Option<OverlayPresentationSnapshot>, BridgeError> {
        match self.next().await? {
            BridgeIncoming::Snapshot(scene) => Ok(Some(scene)),
            BridgeIncoming::Event(OverlayBridgeEvent::Shutdown) => Ok(None),
            _ => Err(BridgeError::Protocol(
                "expected a scene after the start line".into(),
            )),
        }
    }

    pub(crate) async fn next(&mut self) -> Result<BridgeIncoming, BridgeError> {
        let Some(message) = self.messages.recv().await else {
            return Ok(BridgeIncoming::Event(OverlayBridgeEvent::Shutdown));
        };
        match message? {
            ToRenderer::Scene(scene) => {
                Ok(BridgeIncoming::Snapshot(Arc::unwrap_or_clone(scene).into()))
            }
            ToRenderer::Notice(notice) => Ok(self.notice(Some(notice.text), notice.ttl_ms)),
            ToRenderer::ClearNotice => Ok(self.notice(None, 0)),
            ToRenderer::Start(_)
            | ToRenderer::Bounds(_)
            | ToRenderer::Look(_)
            | ToRenderer::Interaction(_) => Err(BridgeError::Protocol(
                "message does not apply to SteamVR captions".into(),
            )),
        }
    }

    fn notice(&mut self, text: Option<String>, ttl_ms: u64) -> BridgeIncoming {
        self.notices += 1;
        BridgeIncoming::PrivateNotice(OverlayPrivateNotice {
            revision: self.notices,
            text,
            ttl_ms,
        })
    }

    pub(crate) fn ready(&mut self) -> Result<(), BridgeError> {
        self.tell(&FromRenderer::Ready)
    }

    pub(crate) fn applied(&mut self, scene: u64) -> Result<(), BridgeError> {
        self.tell(&FromRenderer::Applied { scene })
    }

    pub(crate) fn stopping(&mut self, reason: RuntimeStopReason) -> Result<(), BridgeError> {
        self.tell(&FromRenderer::Stopped {
            reason: match reason {
                RuntimeStopReason::RuntimeQuit => StopReason::RuntimeQuit,
                RuntimeStopReason::DriverRequestedQuit => StopReason::DriverRequestedQuit,
            },
        })
    }

    pub(crate) fn failed_to_start(&mut self, error: &StartupError) -> Result<(), BridgeError> {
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
    ) -> Result<(), BridgeError> {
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

    pub(crate) fn log_status(&mut self, status: &Value) {
        let line = format!(
            "runtime_state presentation_classification={} desired_visible={} observed_runtime_visible={} steamvr_scene_app={} steamvr_version={}",
            status["classification"],
            status["desired_visible"],
            status["observed_runtime_visible"],
            status["steamvr_scene_app"],
            status["steamvr_version"],
        );
        if line != self.logged_status {
            eprintln!("[overlay][INFO] {line}");
            self.logged_status = line;
        }
    }

    fn tell(&mut self, message: &FromRenderer) -> Result<(), BridgeError> {
        let mut line = to_line(message);
        line.push('\n');
        self.output
            .write_all(line.as_bytes())
            .and_then(|()| self.output.flush())
            .map_err(|error| BridgeError::Connect(error.to_string()))
    }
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
    use crate::bridge::BridgeClient;
    use crate::logging::OverlayLogger;
    use crate::openvr::{FakeOpenVr, OpenVrRuntimeEvent};
    use crate::renderer::CaptionRenderer;
    use crate::runtime::NativePresentationOwner;
    use serde_json::json;
    use std::time::Duration;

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
                    let notice = json!({"type": "notice", "text": "hello", "ttl_ms": 500});
                    let next = scene(5, "two");
                    writeln!(to_child.as_mut().unwrap(), "{notice}\n{next}").unwrap();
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
        let mut bridge = BridgeClient::over_pipe(pipe, "test".into());
        let logger = OverlayLogger::from_streams(Box::new(io::sink()), Box::new(io::sink()));
        let run = owner.run(&mut bridge, &logger);
        let result = tokio::time::timeout(Duration::from_secs(5), run).await;
        drop(bridge);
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
    fn a_scene_reads_the_same_from_either_transport() {
        let common = json!({
            "id": "peer:7", "occupant_key": "peer:7", "appearance_seq": 3, "channel": "peer",
            "block_variant": "finalized", "primary_text": "語", "secondary_text": "word",
            "secondary_enabled": false, "peer_primary_is_source": true,
            "primary_language": "ja", "secondary_language": "en", "speaker_style": "cyan",
            "primary_reading_eligible": true,
            "primary_readings": [{
                "start": 0, "end": 1, "text": "語", "reading": "ご",
                "language": "ja", "scheme": "furigana"
            }]
        });
        let with = |extra: Value| {
            let mut block = common.clone();
            block
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            block
        };
        let calibration = json!({
            "anchor": "spatial_locked", "offset_x": 0.1, "offset_y": 0.2, "distance": 1.3,
            "text_scale": 1.4, "background_alpha": 0.5
        });
        let place = json!({"scope": "s", "generation": 2, "order": 5, "index": 6});
        let snapshot: OverlayPresentationSnapshot = serde_json::from_value(json!({
            "revision": 9, "calibration": calibration, "speaker_divider": true, "lower_slot": true,
            "blocks": [with(json!({
                "publication_scope": "s", "publication_generation": 2,
                "publication_order": 5, "publication_index": 6
            }))],
            "native_fresh_render_generations": {"self": 11, "peer": 12},
            "native_fresh_render_targets": {"peer": "peer:7"},
            "native_quiet_tail_episodes": {"peer": {"phase": "stream", "generation": 13}},
            "semantic_retirement_frontiers": [place]
        }))
        .unwrap();
        let scene: Scene = serde_json::from_value(json!({
            "number": 9, "calibration": calibration, "speaker_divider": true, "lower_slot": true,
            "blocks": [with(json!({"publication": place}))],
            "refresh": {
                "self": {"generation": 11},
                "peer": {
                    "generation": 12,
                    "target": {"id": "peer:7", "phase": "stream", "episode": 13}
                }
            },
            "retirement_frontiers": [place]
        }))
        .unwrap();
        assert_eq!(OverlayPresentationSnapshot::from(scene), snapshot);
    }
}
