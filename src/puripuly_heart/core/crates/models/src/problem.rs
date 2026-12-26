use std::io;
use std::sync::Arc;

use puripuly_base::{Failure, FailureCategory};
use puripuly_network::TransportError;

use crate::catalog::{Package, Source};

#[derive(Debug, thiserror::Error)]
pub(crate) enum Problem {
    #[error("stopped")]
    Stopped,
    #[error("another program is changing this folder")]
    Busy,
    #[error("in use")]
    InUse,
    #[error("not ours to change: {0}")]
    Protected(&'static str),
    #[error("the folder has no {0}")]
    MissingFile(&'static str),
    #[error("the model is not offered there")]
    NoSource,
    #[error("wrong size")]
    Size,
    #[error("wrong checksum")]
    Checksum,
    #[error("the answer does not fit the requested range")]
    Range,
    #[error("redirected to an unprotected address")]
    Unprotected,
    #[error("redirected too often")]
    Redirects,
    #[error("no network client: {0:?}")]
    Client(TransportError),
    #[error("no connection: {0:?}")]
    Connect(TransportError),
    #[error("no data arrived in time")]
    Silent,
    #[error("the connection broke")]
    Broken,
    #[error("status {0}")]
    Status(u16),
    #[error("not enough space")]
    Full,
    #[error(transparent)]
    File(io::Error),
    #[error("archive: {0}")]
    Archive(String),
    #[error("{last}")]
    Everywhere {
        last: Box<Problem>,
        from: Option<Source>,
        causes: Vec<Failure>,
    },
}

impl From<io::Error> for Problem {
    fn from(error: io::Error) -> Self {
        if error.kind() == io::ErrorKind::StorageFull {
            Self::Full
        } else {
            Self::File(error)
        }
    }
}

impl From<TransportError> for Problem {
    fn from(error: TransportError) -> Self {
        Self::Client(error)
    }
}

impl From<zip::result::ZipError> for Problem {
    fn from(error: zip::result::ZipError) -> Self {
        match error {
            zip::result::ZipError::Io(error) => error.into(),
            error => Self::Archive(error.to_string()),
        }
    }
}

impl Problem {
    pub fn transport(error: &reqwest::Error, through_proxy: bool) -> Self {
        match TransportError::of(error, through_proxy) {
            TransportError::Timeout => Self::Silent,
            reason if error.is_connect() || reason != TransportError::Network => {
                Self::Connect(reason)
            }
            _ => Self::Broken,
        }
    }

    pub fn blames_source(&self) -> bool {
        matches!(
            self,
            Self::Size
                | Self::Checksum
                | Self::Range
                | Self::Unprotected
                | Self::Redirects
                | Self::Connect(_)
                | Self::Silent
                | Self::Broken
                | Self::Status(_)
        )
    }

    fn code(&self, source: Option<Source>) -> (&'static str, FailureCategory) {
        use FailureCategory::{
            Configuration, Connectivity, InvalidInput, Persistence, Timeout, Unavailable,
        };
        let mirror = source == Some(Source::HfMirror);
        match self {
            Self::Stopped => ("cancelled", Unavailable),
            Self::Busy => ("task_busy", Unavailable),
            Self::InUse => ("model_in_use", InvalidInput),
            Self::Protected(_) | Self::Archive(_) => ("install_failed", Persistence),
            Self::NoSource => ("unsupported_source", InvalidInput),
            Self::MissingFile(_) => ("missing_file", InvalidInput),
            Self::Size => ("file_size_mismatch", Persistence),
            Self::Checksum => ("checksum_failed", Persistence),
            Self::Range => ("range_invalid", Unavailable),
            Self::Unprotected => ("mirror_redirect_external", Unavailable),
            Self::Client(_) => ("network_configuration_failed", Configuration),
            Self::Silent => ("download_timeout", Timeout),
            Self::Connect(_) | Self::Broken if mirror => ("mirror_unavailable", Connectivity),
            Self::Status(_) if mirror => ("mirror_unavailable", Unavailable),
            Self::Redirects => ("mirror_unavailable", Unavailable),
            Self::Connect(TransportError::Proxy) => ("proxy_failed", Connectivity),
            Self::Connect(_) => ("connection_failed", Connectivity),
            Self::Broken => ("download_failed", Connectivity),
            Self::Status(_) => ("source_unavailable", Unavailable),
            Self::Full => ("disk_full", Persistence),
            Self::File(_) => ("unknown", Persistence),
            Self::Everywhere { last, from, .. } => last.code(*from),
        }
    }

    pub fn failure(&self, operation: &str, package: Package, source: Option<Source>) -> Failure {
        let (code, category) = self.code(source);
        let mut failure =
            Failure::new("model_assets", operation, code, category).with("model_id", package.id());
        match self {
            Self::Everywhere { last, causes, .. } => {
                failure.status = last.status();
                failure.causes.clone_from(causes);
            }
            Self::Client(reason) => failure = failure.with("reason", reason.reason()),
            Self::File(error) => {
                if let Some(code) = error.raw_os_error() {
                    failure = failure.with("errno", code);
                }
            }
            problem => failure.status = problem.status(),
        }
        failure
    }

    pub fn shared(&self, operation: &str, package: Package) -> Arc<Failure> {
        let failure = self.failure(operation, package, None);
        log::error!("[ModelDownload] {failure} model={}: {self}", package.id());
        Arc::new(failure)
    }

    fn status(&self) -> Option<u16> {
        match self {
            Self::Status(status) => Some(*status),
            _ => None,
        }
    }
}
