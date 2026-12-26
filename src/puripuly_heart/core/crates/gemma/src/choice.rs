use std::sync::Arc;

use puripuly_models::{Asset, Catalog, Item, Package};

const AUTOMATIC: &str = "auto";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Model {
    E4b,
    Moe26b,
}

pub(crate) struct Pinned {
    pub id: &'static str,
    pub revision: &'static str,
    pub files: &'static [Asset],
}

impl Model {
    pub fn package(self) -> Package {
        match self {
            Self::E4b => Package::GemmaE4b,
            Self::Moe26b => Package::Gemma26b,
        }
    }

    pub fn alias(self) -> &'static str {
        match self {
            Self::E4b => "puripuly-gemma-4-e4b-q4",
            Self::Moe26b => "puripuly-gemma-4-26b-a4b-q4",
        }
    }

    pub(crate) fn pinned(self) -> Pinned {
        match Catalog::default().items[&self.package()] {
            Item::Model(model) => Pinned {
                id: model.id,
                revision: model.revision,
                files: model.files,
            },
            Item::Runtime(_) => unreachable!("Gemma is a model"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Selection {
    model: Model,
    gpu: Option<Arc<str>>,
}

impl Selection {
    pub fn cpu() -> Self {
        Self {
            model: Model::E4b,
            gpu: None,
        }
    }

    pub fn gpu(model: Model, device: &str) -> Self {
        let device = if device.is_empty() { AUTOMATIC } else { device };
        Self {
            model,
            gpu: Some(device.into()),
        }
    }

    pub fn model(&self) -> Model {
        self.model
    }

    pub fn device(&self) -> Option<&Arc<str>> {
        self.gpu.as_ref()
    }

    pub fn backend(&self) -> &'static str {
        if self.gpu.is_some() { "gpu" } else { "cpu" }
    }

    pub fn slots(&self) -> usize {
        if self.gpu.is_some() { 2 } else { 1 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Route {
    Cpu,
    Vulkan,
    Cuda,
}

impl Route {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Vulkan => "vulkan",
            Self::Cuda => "cuda",
        }
    }

    pub(crate) fn at_once(self) -> usize {
        if self == Self::Cpu { 1 } else { 2 }
    }

    pub(crate) fn after_failure(self, model: Model) -> Option<Self> {
        match (self, model) {
            (Self::Cuda, _) => Some(Self::Vulkan),
            (Self::Vulkan, Model::E4b) => Some(Self::Cpu),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reason {
    DeviceNotIdentified,
    CudaNotInstalled,
    CudaBroke,
    StartFailed(Route),
    WarmUpFailed(Route),
}

impl Reason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DeviceNotIdentified => "device_not_identified",
            Self::CudaNotInstalled => "cuda_download_deferred",
            Self::CudaBroke => "optimized_process_failed",
            Self::StartFailed(Route::Cuda) => "cuda_start_failed",
            Self::StartFailed(Route::Vulkan) => "vulkan_start_failed",
            Self::StartFailed(Route::Cpu) => "cpu_start_failed",
            Self::WarmUpFailed(Route::Cuda) => "cuda_prefill_failed",
            Self::WarmUpFailed(Route::Vulkan) => "vulkan_prefill_failed",
            Self::WarmUpFailed(Route::Cpu) => "cpu_prefill_failed",
        }
    }

    pub fn is_fallback(self) -> bool {
        matches!(
            self,
            Self::CudaBroke | Self::StartFailed(_) | Self::WarmUpFailed(_)
        )
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Prefix {
    pub source: Arc<str>,
    pub target: Arc<str>,
    pub system: Arc<str>,
}
