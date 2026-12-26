use std::path::{Path, PathBuf};

use puripuly_base::paths;
use puripuly_local::{Files, Model, Packages, Waiting};
use puripuly_models::{Catalog, Item, Package};

pub struct Folder {
    models: PathBuf,
    file: Option<PathBuf>,
    catalog: Catalog,
}

impl Folder {
    pub fn new(models: Option<PathBuf>, file: Option<PathBuf>) -> Self {
        Self {
            file,
            models: models.unwrap_or_else(|| paths::user_data().join("models")),
            catalog: Catalog::default(),
        }
    }

    fn find(&self, model: Model) -> Option<Files> {
        if let Some(file) = &self.file {
            return file.is_file().then(|| Files {
                folder: file.parent().map_or_else(PathBuf::new, Path::to_path_buf),
                model: file.clone(),
            });
        }
        let package = Package::from_id(model.id())?;
        let Item::Model(known) = self.catalog.items.get(&package)? else {
            return None;
        };
        let folder = self.models.join(known.id);
        let whole = |path: &Path, bytes| {
            path.metadata()
                .is_ok_and(|found| found.is_file() && found.len() == bytes)
        };
        known
            .files
            .iter()
            .all(|file| whole(&folder.join(file.path), file.bytes))
            .then(|| Files {
                model: folder.join(known.files[0].path),
                folder,
            })
    }

    fn cuda(&self) -> Option<PathBuf> {
        let Item::Runtime(runtime) = self.catalog.items.get(&Package::SpeechCuda)? else {
            return None;
        };
        let folder = paths::user_data()
            .join(runtime.folder)
            .join("cuda")
            .join(runtime.version);
        folder.join(runtime.entrypoint).is_file().then_some(folder)
    }
}

impl Packages for Folder {
    fn installed(&self, model: Model) -> Waiting<'_, Option<Files>> {
        let found = self.find(model);
        Box::pin(async { found })
    }

    fn damaged(&self, _: Model) {}

    fn fetch_cuda(&self) -> Waiting<'static, Option<PathBuf>> {
        let found = self.cuda();
        Box::pin(async { found })
    }

    fn stop_fetching(&self) {}
}
