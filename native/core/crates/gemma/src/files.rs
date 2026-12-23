use std::path::PathBuf;
use std::pin::{Pin, pin};
use std::task::{Context, Waker};

use puripuly_base::{Failure, FailureCategory};
use puripuly_models::{ModelsHandle, Package, Status};

use crate::choice::Model;
use crate::trouble::Trouble;

pub type Waiting<T> = Pin<Box<dyn Future<Output = T> + Send>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found {
    Downloading { percent: u8 },
    Working,
}

pub trait Files: Send + Sync + 'static {
    fn model(&self, model: Model, download: bool) -> Waiting<Result<PathBuf, Trouble>>;

    fn cuda(&self, download: bool) -> Waiting<Result<Option<PathBuf>, Trouble>>;

    fn stop(&self, package: Package, for_good: bool);

    fn progress(&self, package: Package) -> Option<Found>;

    fn changed(&self) -> Waiting<()>;
}

impl Files for ModelsHandle {
    fn model(&self, model: Model, download: bool) -> Waiting<Result<PathBuf, Trouble>> {
        let (models, package) = (self.clone(), model.package());
        Box::pin(async move {
            if let Some(found) = models.installed(package).await {
                return Ok(found.folder);
            }
            if !download {
                return Err(missing(&models, package));
            }
            obtain(&models, package).await
        })
    }

    fn cuda(&self, download: bool) -> Waiting<Result<Option<PathBuf>, Trouble>> {
        let models = self.clone();
        Box::pin(async move {
            let package = Package::LlamaCuda;
            if !download {
                let found = models.installed(package).await;
                return Ok(found.map(|found| found.folder));
            }
            obtain(&models, package).await.map(Some)
        })
    }

    fn stop(&self, package: Package, for_good: bool) {
        if for_good {
            let mut asked = pin!(self.cancel(package));
            let _ = asked.as_mut().poll(&mut Context::from_waker(Waker::noop()));
        } else {
            self.pause(package);
        }
    }

    fn progress(&self, package: Package) -> Option<Found> {
        match self.snapshot().of(package).status {
            Status::Downloading { percent } => Some(Found::Downloading { percent }),
            Status::Preparing => Some(Found::Working),
            _ => None,
        }
    }

    fn changed(&self) -> Waiting<()> {
        let mut snapshot = self.watch();
        snapshot.mark_unchanged();
        Box::pin(async move {
            if snapshot.changed().await.is_err() {
                std::future::pending().await
            }
        })
    }
}

async fn obtain(models: &ModelsHandle, package: Package) -> Result<PathBuf, Trouble> {
    match models.obtain(package).await {
        Ok(found) => Ok(found.folder),
        Err(failure) if failure.code == "cancelled" => Err(Trouble::Cancelled),
        Err(failure) => Err(Trouble::Files(failure.into())),
    }
}

fn missing(models: &ModelsHandle, package: Package) -> Trouble {
    let code = match models.snapshot().of(package).status {
        Status::Invalid => "invalid_install",
        _ => "missing_file",
    };
    let failure = Failure::new(
        "model_assets",
        "download",
        code,
        FailureCategory::InvalidInput,
    );
    Trouble::Files(failure.with("model_id", package.id()).into())
}
