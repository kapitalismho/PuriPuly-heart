use std::path::Path;

use ort::session::Session;
use ort::value::TensorRef;
use puripuly_base::speech::{BLOCK, RATE};
use puripuly_base::{Channel, Failure, FailureCategory};

use crate::runtime::Runtime;

const CONTEXT: usize = 64;
const STATE: usize = 2 * 128;

pub struct Silero {
    channel: Channel,
    session: Session,
    input: [f32; CONTEXT + BLOCK],
    state: [f32; STATE],
}

impl Silero {
    pub fn load(runtime: &Runtime, model: &Path, channel: Channel) -> Result<Self, Failure> {
        let session = runtime
            .session(model, |builder| builder.with_intra_threads(1))
            .map_err(|error| failed(channel, &error))?;
        Ok(Self {
            channel,
            session,
            input: [0.0; CONTEXT + BLOCK],
            state: [0.0; STATE],
        })
    }

    pub fn forget(&mut self) {
        self.input.fill(0.0);
        self.state.fill(0.0);
    }

    pub fn score(&mut self, block: &[f32; BLOCK]) -> Result<f32, Failure> {
        self.input[CONTEXT..].copy_from_slice(block);
        let likeness = self.run().map_err(|error| failed(self.channel, &error))?;
        self.input.copy_within(BLOCK.., 0);
        Ok(likeness)
    }

    fn run(&mut self) -> ort::Result<f32> {
        let outputs = self.session.run(ort::inputs![
            "input" => TensorRef::from_array_view(([1, CONTEXT + BLOCK], &self.input[..]))?,
            "state" => TensorRef::from_array_view(([2_usize, 1, 128], &self.state[..]))?,
            "sr" => TensorRef::from_array_view(([0_usize; 0], &[RATE as i64][..]))?,
        ])?;
        let (_, likeness) = outputs["output"].try_extract_tensor::<f32>()?;
        let (_, state) = outputs["stateN"].try_extract_tensor::<f32>()?;
        self.state.copy_from_slice(state);
        Ok(likeness[0])
    }
}

fn failed(channel: Channel, error: &ort::Error) -> Failure {
    let component = match channel {
        Channel::Own => "capture.self",
        Channel::Peer => "capture.peer",
    };
    Failure::new(
        component,
        "vad",
        &format!("{component}.vad_failed"),
        FailureCategory::Internal,
    )
    .with("detail", error.to_string())
}
