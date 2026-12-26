use std::path::Path;

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::{BuilderResult, GraphOptimizationLevel, SessionBuilder};
use puripuly_base::{Failure, FailureCategory};

#[derive(Clone)]
pub struct Runtime(Environment);

impl Runtime {
    pub fn load(library: &Path) -> Result<Self, Failure> {
        let failed = |error: &dyn std::fmt::Display| {
            Failure::new(
                "capture",
                "onnxruntime",
                "capture.onnxruntime_failed",
                FailureCategory::Internal,
            )
            .with("detail", error.to_string())
        };
        ort::init_from(library)
            .map_err(|error| failed(&error))?
            .with_name("puripuly-speech")
            .with_telemetry(false)
            .build()
            .map(Self)
            .map_err(|error| failed(&error))
    }

    pub(crate) fn session(
        &self,
        model: &Path,
        configure: impl FnOnce(SessionBuilder) -> BuilderResult,
    ) -> ort::Result<Session> {
        let builder = Session::builder(&self.0)?
            .with_optimization_level(GraphOptimizationLevel::All)?
            .with_inter_threads(1)?;
        configure(builder)?.commit_from_file(model)
    }
}
