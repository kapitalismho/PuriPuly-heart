use std::fs::{File, Metadata};
use std::io::{self, BufReader, BufWriter, Seek, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use log::warn;
use puripuly_base::{Failure, FailureCategory};
use puripuly_network::{TransportError, proxy_for};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncSeekExt, AsyncWriteExt};
use tokio_util::sync::CancellationToken;

use crate::convert::convert;
use crate::japanese::Japanese;

pub const DICTIONARY_ID: &str = "unidic-lite-1.0.8";
pub const DICTIONARY_NAME: &str = "UniDic-lite 1.0.8";
pub const DICTIONARY_BYTES: u64 = UNIDIC_LITE.bytes;

pub(crate) struct Package {
    pub origin: &'static str,
    pub china_mirrors: [&'static str; 2],
    pub path: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
    pub converted_bytes: u64,
    pub converted_sha256: &'static str,
}

pub(crate) const UNIDIC_LITE: Package = Package {
    origin: "https://files.pythonhosted.org",
    china_mirrors: [
        "https://pypi.tuna.tsinghua.edu.cn",
        "https://mirrors.aliyun.com/pypi",
    ],
    path: "packages/55/2b/8cf7514cb57d028abcef625afa847d60ff1ffbf0049c36b78faa7c35046f/unidic-lite-1.0.8.tar.gz",
    bytes: 47_356_746,
    sha256: "db9d4572d9fdd4d00a97949d4b0741ec480ee05a7e7e2e32f547500dae27b245",
    converted_bytes: 103_642_552,
    converted_sha256: "b82db8c7ed67cffd5313d3254b2099e7649e30e9a4aced98f3299f9d563752a4",
};

const STALLED: Duration = Duration::from_secs(30);
const READ: usize = 1 << 20;

const FOLDER: &str = "unidic-lite-1.0.8-vibrato";
const INSTALLED: &str = "system.dic";
const ARCHIVE_PART: &str = "archive.part";
const CONVERTED_PART: &str = "system.part";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DictionaryStatus {
    #[default]
    Missing,
    Invalid,
    Installed,
    Downloading {
        percent: u8,
    },
    Deleting,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DictionaryState {
    pub status: DictionaryStatus,
    pub failure: Option<Failure>,
}

impl DictionaryStatus {
    pub fn percent(self) -> Option<u8> {
        match self {
            Self::Downloading { percent } => Some(percent),
            _ => None,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum Problem {
    #[error("cancelled")]
    Cancelled,
    #[error("no HTTP client: {0}")]
    Client(Failure),
    #[error("another operation is active")]
    Busy,
    #[error("in use")]
    InUse,
    #[error("checksum mismatch")]
    Checksum,
    #[error("size mismatch")]
    Size,
    #[error(transparent)]
    Network(#[from] reqwest::Error),
    #[error("no data arrived for {} s", STALLED.as_secs())]
    Stalled,
    #[error(transparent)]
    File(#[from] io::Error),
    #[error("conversion failed: {0}")]
    Conversion(io::Error),
}

impl Problem {
    pub fn status(&self) -> DictionaryStatus {
        match self {
            Self::File(error) if error.kind() == io::ErrorKind::NotFound => {
                DictionaryStatus::Missing
            }
            problem => {
                warn!("[ModelDownload] {DICTIONARY_ID} cannot be used: {problem}");
                DictionaryStatus::Invalid
            }
        }
    }

    pub fn failure(&self, operation: &str) -> Failure {
        use FailureCategory::{
            Connectivity, Internal, InvalidInput, Persistence, Timeout, Unavailable,
        };
        let (code, category) = match self {
            Self::Client(failure) => return failure.clone(),
            Self::Cancelled => ("cancelled", Unavailable),
            Self::Busy => ("task_busy", Unavailable),
            Self::InUse => ("model_in_use", InvalidInput),
            Self::Checksum => ("checksum_failed", Persistence),
            Self::Size => ("file_size_mismatch", Persistence),
            Self::Stalled => ("download_timeout", Timeout),
            Self::Network(error) if error.is_timeout() => ("download_timeout", Timeout),
            Self::Network(error) if error.is_status() => ("source_unavailable", Unavailable),
            Self::Network(error) if is_refused_by_proxy(error) => ("proxy_failed", Connectivity),
            Self::Network(error) if error.is_connect() => ("connection_failed", Connectivity),
            Self::Network(_) => ("unknown", Connectivity),
            Self::File(error) if error.kind() == io::ErrorKind::StorageFull => {
                ("disk_full", Persistence)
            }
            Self::File(_) => ("unknown", Persistence),
            Self::Conversion(_) => ("unknown", Internal),
        };
        let mut failure =
            Failure::new("model_assets", operation, code, category).with("model_id", DICTIONARY_ID);
        if let Self::Network(error) = self {
            failure.status = error.status().map(|status| status.as_u16());
        }
        failure
    }
}

fn is_refused_by_proxy(error: &reqwest::Error) -> bool {
    let proxy = error.url().map(proxy_for);
    let proxied = matches!(proxy, Some(Ok(Some(_))));
    TransportError::of(error, proxied) == TransportError::Proxy
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stamp {
    bytes: u64,
    modified: SystemTime,
}

impl Stamp {
    fn of(file: &Metadata) -> io::Result<Self> {
        Ok(Self {
            bytes: file.len(),
            modified: file.modified()?,
        })
    }
}

pub(crate) struct Store {
    folder: PathBuf,
    package: Package,
}

impl Store {
    pub fn new(models: &Path, package: Package) -> Self {
        Self {
            folder: models.join(FOLDER),
            package,
        }
    }

    fn installed(&self) -> PathBuf {
        self.folder.join(INSTALLED)
    }

    pub fn inspect(&self) -> DictionaryStatus {
        self.verified()
            .map_or_else(|problem| problem.status(), |_| DictionaryStatus::Installed)
    }

    pub fn stamp(&self) -> io::Result<Stamp> {
        Stamp::of(&std::fs::metadata(self.installed())?)
    }

    pub fn open(&self) -> Result<(Japanese, Stamp), Problem> {
        let file = self.verified()?;
        let stamp = Stamp::of(&file.metadata()?)?;
        let japanese = Japanese::open(BufReader::with_capacity(READ, file))
            .map_err(|error| Problem::Conversion(io::Error::other(error)))?;
        Ok((japanese, stamp))
    }

    fn verified(&self) -> Result<File, Problem> {
        let mut file = File::open(self.installed())?;
        if file.metadata()?.len() != self.package.converted_bytes {
            return Err(Problem::Size);
        }
        let mut digest = Digesting::new(io::sink());
        io::copy(&mut BufReader::with_capacity(READ, &file), &mut digest)?;
        if digest.finish() != self.package.converted_sha256 {
            return Err(Problem::Checksum);
        }
        file.rewind()?;
        Ok(file)
    }

    fn part(&self, name: &str) -> io::Result<File> {
        std::fs::create_dir_all(&self.folder)?;
        let mut options = File::options();
        options.read(true).write(true).create(true).truncate(true);
        #[cfg(windows)]
        std::os::windows::fs::OpenOptionsExt::share_mode(&mut options, 0);
        options.open(self.folder.join(name))
    }

    pub async fn download(
        &self,
        client: &reqwest::Client,
        china: bool,
        cancel: &CancellationToken,
        mut progress: impl FnMut(u8),
    ) -> Result<File, Problem> {
        let mut file = tokio::fs::File::from_std(self.part(ARCHIVE_PART).map_err(busy_or_file)?);
        let mut sources = Vec::from(self.package.china_mirrors);
        sources.insert(if china { sources.len() } else { 0 }, self.package.origin);
        let mut last = Problem::Cancelled;
        for source in sources {
            let url = format!("{source}/{}", self.package.path);
            let attempt = async {
                file.set_len(0).await?;
                file.rewind().await?;
                self.receive(client, &url, &mut file, &mut progress).await
            };
            match cancel.run_until_cancelled(attempt).await {
                None => {
                    last = Problem::Cancelled;
                    break;
                }
                Some(Ok(())) => {
                    file.rewind().await?;
                    return Ok(file.into_std().await);
                }
                Some(Err(problem)) => {
                    warn!("[ModelDownload] {DICTIONARY_ID} from {source}: {problem}");
                    last = problem;
                }
            }
        }
        drop(file.into_std().await);
        Err(last)
    }

    async fn receive(
        &self,
        client: &reqwest::Client,
        url: &str,
        file: &mut tokio::fs::File,
        progress: &mut impl FnMut(u8),
    ) -> Result<(), Problem> {
        let stalled = |_| Problem::Stalled;
        let request = client.get(url).send();
        let mut response = tokio::time::timeout(STALLED, request)
            .await
            .map_err(stalled)??
            .error_for_status()?;
        let mut digest = Sha256::new();
        let mut size = 0;
        progress(0);
        while let Some(chunk) = tokio::time::timeout(STALLED, response.chunk())
            .await
            .map_err(stalled)??
        {
            size += chunk.len() as u64;
            if size > self.package.bytes {
                return Err(Problem::Size);
            }
            digest.update(&chunk);
            file.write_all(&chunk).await?;
            progress((size * 100 / self.package.bytes) as u8);
        }
        file.flush().await?;
        if size != self.package.bytes {
            return Err(Problem::Size);
        }
        if hex(digest) == self.package.sha256 {
            Ok(())
        } else {
            Err(Problem::Checksum)
        }
    }

    pub fn convert(
        &self,
        archive: File,
        cancel: &CancellationToken,
        progress: impl FnMut(u8),
    ) -> Result<(), Problem> {
        let mut output = Digesting::new(BufWriter::new(
            self.part(CONVERTED_PART).map_err(busy_or_file)?,
        ));
        convert(BufReader::new(archive), &mut output, cancel, progress).map_err(
            |error| match error.kind() {
                _ if cancel.is_cancelled() => Problem::Cancelled,
                io::ErrorKind::StorageFull => Problem::File(error),
                _ => Problem::Conversion(error),
            },
        )?;
        if output.finish() == self.package.converted_sha256 {
            Ok(())
        } else {
            Err(Problem::Checksum)
        }
    }

    pub fn promote(&self) -> Result<(), Problem> {
        Ok(std::fs::rename(
            self.folder.join(CONVERTED_PART),
            self.installed(),
        )?)
    }

    pub fn clean(&self) {
        for name in [ARCHIVE_PART, CONVERTED_PART] {
            if let Err(error) = remove(&self.folder.join(name)) {
                warn!("[ModelDownload] {name} was left behind: {error}");
            }
        }
        let _ = std::fs::remove_dir(&self.folder);
    }

    pub fn delete(&self) -> Result<(), Problem> {
        remove(&self.installed())?;
        self.clean();
        Ok(())
    }
}

fn remove(path: &Path) -> io::Result<()> {
    match std::fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

fn busy_or_file(error: io::Error) -> Problem {
    const SHARING_VIOLATION: i32 = 32;
    if error.raw_os_error() == Some(SHARING_VIOLATION) {
        Problem::Busy
    } else {
        Problem::File(error)
    }
}

struct Digesting<W> {
    inner: W,
    digest: Sha256,
}

impl<W: Write> Digesting<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            digest: Sha256::new(),
        }
    }

    fn finish(self) -> String {
        hex(self.digest)
    }
}

impl<W: Write> Write for Digesting<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let count = self.inner.write(bytes)?;
        self.digest.update(&bytes[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn hex(digest: Sha256) -> String {
    digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
