use std::path::PathBuf;
use std::pin::Pin;

use puripuly_models::{ModelsHandle, Package};

use crate::catalog::Model;

pub type Waiting<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Clone, Debug)]
pub struct Files {
    pub folder: PathBuf,
    pub model: PathBuf,
}

pub trait Packages: Send + Sync + 'static {
    fn installed(&self, model: Model) -> Waiting<'_, Option<Files>>;

    fn damaged(&self, model: Model);

    fn fetch_cuda(&self) -> Waiting<'static, Option<PathBuf>>;

    fn stop_fetching(&self);
}

impl Packages for ModelsHandle {
    fn installed(&self, model: Model) -> Waiting<'_, Option<Files>> {
        Box::pin(async move {
            let found = ModelsHandle::installed(self, package(model)?).await?;
            Some(Files {
                model: found.files.first()?.clone(),
                folder: found.folder,
            })
        })
    }

    fn damaged(&self, model: Model) {
        if let Some(package) = package(model) {
            ModelsHandle::damaged(self, package);
        }
    }

    fn fetch_cuda(&self) -> Waiting<'static, Option<PathBuf>> {
        let models = self.clone();
        Box::pin(async move {
            match models.obtain(Package::SpeechCuda).await {
                Ok(package) => Some(package.folder),
                Err(failure) => {
                    log::warn!("CUDA files for speech recognition are not ready: {failure}");
                    None
                }
            }
        })
    }

    fn stop_fetching(&self) {
        self.pause(Package::SpeechCuda);
    }
}

fn package(model: Model) -> Option<Package> {
    Package::from_id(model.id())
}
