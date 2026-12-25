#![allow(dead_code)]

use std::io::{self, Write};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::sync::mpsc;

use super::{
    Line, NativeFreshRenderGenerations, NativeQuietTailEpisode, NativeQuietTailEpisodes,
    NativeQuietTailPhase, OverlayPresentationBlock, OverlayPresentationSnapshot, Pipe, PipeError,
};

pub struct Said(pub mpsc::UnboundedSender<Value>);

impl Write for Said {
    fn write(&mut self, line: &[u8]) -> io::Result<usize> {
        let _ = self.0.send(serde_json::from_slice(line)?);
        Ok(line.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub struct Parent {
    scenes: Option<mpsc::Sender<Result<Line, PipeError>>>,
    said: mpsc::UnboundedReceiver<Value>,
}

pub fn connection() -> (Pipe, Parent) {
    let (scenes, messages) = mpsc::channel(8);
    let (output, said) = mpsc::unbounded_channel();
    let parent = Parent {
        scenes: Some(scenes),
        said,
    };
    (Pipe::over(messages, Said(output)), parent)
}

impl Parent {
    pub async fn show(&self, scene: OverlayPresentationSnapshot) -> bool {
        let scenes = self.scenes.as_ref().unwrap();
        scenes.send(Ok(Line::Scene(scene))).await.is_ok()
    }

    pub fn leave(&mut self) {
        self.scenes = None;
    }

    pub async fn next(&mut self) -> Value {
        tokio::time::timeout(Duration::from_secs(5), self.said.recv())
            .await
            .expect("the program said nothing")
            .expect("the program closed its output")
    }

    pub async fn ready(&mut self) {
        while self.next().await != json!({"type": "ready"}) {}
    }

    pub fn said(&mut self) -> Vec<Value> {
        std::iter::from_fn(|| self.said.try_recv().ok()).collect()
    }
}

pub struct Refresh {
    pub generation: u64,
    pub target: Option<&'static str>,
    pub episode: Option<NativeQuietTailEpisode>,
}

pub fn refresh(generation: u64) -> Refresh {
    Refresh {
        generation,
        target: None,
        episode: None,
    }
}

pub fn episode(
    generation: u64,
    target: &'static str,
    phase: NativeQuietTailPhase,
    episode: u64,
) -> Refresh {
    Refresh {
        generation,
        target: Some(target),
        episode: Some(NativeQuietTailEpisode {
            phase,
            generation: episode,
        }),
    }
}

pub fn refreshed(
    snapshot: OverlayPresentationSnapshot,
    own: Option<Refresh>,
    peer: Option<Refresh>,
) -> OverlayPresentationSnapshot {
    let target = |refresh: &Option<Refresh>| refresh.as_ref()?.target.map(str::to_owned);
    let episodes = NativeQuietTailEpisodes {
        self_episode: own.as_ref().and_then(|refresh| refresh.episode.clone()),
        peer: peer.as_ref().and_then(|refresh| refresh.episode.clone()),
    };
    let has_episode = episodes.self_episode.is_some() || episodes.peer.is_some();
    OverlayPresentationSnapshot {
        native_fresh_render_generations: Some(NativeFreshRenderGenerations {
            self_target: target(&own),
            peer_target: target(&peer),
            self_generation: own.map(|refresh| refresh.generation),
            peer: peer.map(|refresh| refresh.generation),
            quiet_tail_episodes: has_episode.then_some(episodes),
        }),
        ..snapshot
    }
}

pub fn scene(revision: u64, blocks: Vec<OverlayPresentationBlock>) -> OverlayPresentationSnapshot {
    OverlayPresentationSnapshot {
        revision,
        blocks,
        ..Default::default()
    }
}
