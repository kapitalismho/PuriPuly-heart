use crate::pipe::{Incoming, PipeError};
use crate::presentation::PresentationCorrelation;

#[derive(Debug)]
pub(crate) enum FrameCycleResult {
    Submitted,
    CachedFrameRehandoff,
    Preempted(Result<Incoming, PipeError>),
    NoWork,
}

impl FrameCycleResult {
    pub(crate) fn pending_message(self) -> Option<Result<Incoming, PipeError>> {
        match self {
            Self::Preempted(message) => Some(message),
            Self::Submitted | Self::CachedFrameRehandoff | Self::NoWork => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct FrameProgress {
    pub(crate) correlation: Option<PresentationCorrelation>,
}
