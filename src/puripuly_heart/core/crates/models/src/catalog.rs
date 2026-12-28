use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Package {
    CohereNano,
    GigaAm,
    FunAsrNano,
    Kanaria,
    QwenGpu,
    CohereGpu,
    GemmaE4b,
    Gemma26b,
    TinyAsrZh,
    TinyAsrEnEsItPt,
    TinyAsrJa,
    TinyAsrKo,
    TinyAsrFrDe,
    TinyAsrEnRuUk,
    TinyAsrNlSvNoDaIsAf,
    TinyAsrPlCsSk,
    TinyAsrHuFiEt,
    TinyAsrIdMs,
    TinyAsrLtLv,
    TinyAsrAr,
    TinyAsrBgSrHrBsSlMk,
    TinyAsrEl,
    TinyAsrHiMrUr,
    TinyAsrRoSq,
    TinyAsrThLo,
    TinyAsrTrAz,
    TinyAsrVi,
    SpeechCuda,
    LlamaCuda,
}

pub const CPU_AUTO: [Package; 4] = [
    Package::CohereNano,
    Package::GigaAm,
    Package::FunAsrNano,
    Package::Kanaria,
];

impl Package {
    pub const TINYASR: [Self; 19] = [
        Self::TinyAsrZh,
        Self::TinyAsrEnEsItPt,
        Self::TinyAsrJa,
        Self::TinyAsrKo,
        Self::TinyAsrFrDe,
        Self::TinyAsrEnRuUk,
        Self::TinyAsrNlSvNoDaIsAf,
        Self::TinyAsrPlCsSk,
        Self::TinyAsrHuFiEt,
        Self::TinyAsrIdMs,
        Self::TinyAsrLtLv,
        Self::TinyAsrAr,
        Self::TinyAsrBgSrHrBsSlMk,
        Self::TinyAsrEl,
        Self::TinyAsrHiMrUr,
        Self::TinyAsrRoSq,
        Self::TinyAsrThLo,
        Self::TinyAsrTrAz,
        Self::TinyAsrVi,
    ];

    pub const MODELS: [Self; 27] = [
        Self::CohereNano,
        Self::GigaAm,
        Self::FunAsrNano,
        Self::Kanaria,
        Self::QwenGpu,
        Self::CohereGpu,
        Self::GemmaE4b,
        Self::Gemma26b,
        Self::TinyAsrZh,
        Self::TinyAsrEnEsItPt,
        Self::TinyAsrJa,
        Self::TinyAsrKo,
        Self::TinyAsrFrDe,
        Self::TinyAsrEnRuUk,
        Self::TinyAsrNlSvNoDaIsAf,
        Self::TinyAsrPlCsSk,
        Self::TinyAsrHuFiEt,
        Self::TinyAsrIdMs,
        Self::TinyAsrLtLv,
        Self::TinyAsrAr,
        Self::TinyAsrBgSrHrBsSlMk,
        Self::TinyAsrEl,
        Self::TinyAsrHiMrUr,
        Self::TinyAsrRoSq,
        Self::TinyAsrThLo,
        Self::TinyAsrTrAz,
        Self::TinyAsrVi,
    ];

    pub const RUNTIMES: [Self; 2] = [Self::SpeechCuda, Self::LlamaCuda];

    pub fn all() -> impl Iterator<Item = Self> {
        Self::MODELS.into_iter().chain(Self::RUNTIMES)
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::MODELS.into_iter().find(|package| package.id() == id)
    }

    pub fn is_tinyasr(self) -> bool {
        Self::TINYASR.contains(&self)
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::CohereNano => COHERE_NANO.id,
            Self::GigaAm => GIGAAM.id,
            Self::FunAsrNano => FUN_ASR_NANO.id,
            Self::Kanaria => KANARIA.id,
            Self::QwenGpu => QWEN_GPU.id,
            Self::CohereGpu => COHERE_GPU.id,
            Self::GemmaE4b => GEMMA_E4B.id,
            Self::Gemma26b => GEMMA_26B.id,
            Self::TinyAsrZh => TINYASR_ZH.id,
            Self::TinyAsrEnEsItPt => TINYASR_EN_ES_IT_PT.id,
            Self::TinyAsrJa => TINYASR_JA.id,
            Self::TinyAsrKo => TINYASR_KO.id,
            Self::TinyAsrFrDe => TINYASR_FR_DE.id,
            Self::TinyAsrEnRuUk => TINYASR_EN_RU_UK.id,
            Self::TinyAsrNlSvNoDaIsAf => TINYASR_NL_SV_NO_DA_IS_AF.id,
            Self::TinyAsrPlCsSk => TINYASR_PL_CS_SK.id,
            Self::TinyAsrHuFiEt => TINYASR_HU_FI_ET.id,
            Self::TinyAsrIdMs => TINYASR_ID_MS.id,
            Self::TinyAsrLtLv => TINYASR_LT_LV.id,
            Self::TinyAsrAr => TINYASR_AR.id,
            Self::TinyAsrBgSrHrBsSlMk => TINYASR_BG_SR_HR_BS_SL_MK.id,
            Self::TinyAsrEl => TINYASR_EL.id,
            Self::TinyAsrHiMrUr => TINYASR_HI_MR_UR.id,
            Self::TinyAsrRoSq => TINYASR_RO_SQ.id,
            Self::TinyAsrThLo => TINYASR_TH_LO.id,
            Self::TinyAsrTrAz => TINYASR_TR_AZ.id,
            Self::TinyAsrVi => TINYASR_VI.id,
            Self::SpeechCuda => SPEECH_CUDA.folder,
            Self::LlamaCuda => LLAMA_CUDA.folder,
        }
    }

    pub fn importable(self) -> bool {
        matches!(self, Self::GemmaE4b | Self::Gemma26b) || self.is_tinyasr()
    }

    pub(crate) fn shares_folder_with(self, other: Self) -> bool {
        self == other || !Self::RUNTIMES.contains(&self) && !Self::RUNTIMES.contains(&other)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Source {
    HuggingFace,
    ModelScope,
    HfMirror,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HuggingFace => "huggingface",
            Self::ModelScope => "modelscope",
            Self::HfMirror => "hf_mirror",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        [Self::HuggingFace, Self::ModelScope, Self::HfMirror]
            .into_iter()
            .find(|source| source.as_str() == id)
    }

    pub(crate) fn kind(self) -> &'static str {
        match self {
            Self::HfMirror => "huggingface_mirror",
            source => source.as_str(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Asset {
    pub path: &'static str,
    pub remote: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

#[derive(Clone, Copy, Debug)]
pub enum Kind {
    Speech { engine: &'static str },
    Translation { upstream: &'static str },
}

#[derive(Clone, Copy, Debug)]
pub struct Model {
    pub id: &'static str,
    pub kind: Kind,
    pub repo: &'static str,
    pub revision: &'static str,
    pub modelscope: Option<&'static str>,
    pub files: &'static [Asset],
}

#[derive(Clone, Copy, Debug)]
pub enum Unpack {
    Named(&'static [(&'static str, &'static str)]),
    Llama { backend: &'static str },
}

#[derive(Clone, Copy, Debug)]
pub struct Archive {
    pub url: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
    pub unpack: Unpack,
}

#[derive(Clone, Copy, Debug)]
pub struct Runtime {
    pub folder: &'static str,
    pub version: &'static str,
    pub entrypoint: &'static str,
    pub archives: &'static [Archive],
    pub tree_sha256: &'static str,
}

#[derive(Clone, Copy, Debug)]
pub enum Item {
    Model(Model),
    Runtime(Runtime),
}

#[derive(Clone, Debug)]
pub struct Hubs {
    pub hugging_face: String,
    pub mirror: String,
    pub modelscope: String,
}

#[derive(Clone, Debug)]
pub struct Catalog {
    pub hubs: Hubs,
    pub items: BTreeMap<Package, Item>,
}

impl Default for Catalog {
    fn default() -> Self {
        let items = Package::all().map(|package| {
            let item = match package {
                Package::CohereNano => Item::Model(COHERE_NANO),
                Package::GigaAm => Item::Model(GIGAAM),
                Package::FunAsrNano => Item::Model(FUN_ASR_NANO),
                Package::Kanaria => Item::Model(KANARIA),
                Package::QwenGpu => Item::Model(QWEN_GPU),
                Package::CohereGpu => Item::Model(COHERE_GPU),
                Package::GemmaE4b => Item::Model(GEMMA_E4B),
                Package::Gemma26b => Item::Model(GEMMA_26B),
                Package::TinyAsrZh => Item::Model(TINYASR_ZH),
                Package::TinyAsrEnEsItPt => Item::Model(TINYASR_EN_ES_IT_PT),
                Package::TinyAsrJa => Item::Model(TINYASR_JA),
                Package::TinyAsrKo => Item::Model(TINYASR_KO),
                Package::TinyAsrFrDe => Item::Model(TINYASR_FR_DE),
                Package::TinyAsrEnRuUk => Item::Model(TINYASR_EN_RU_UK),
                Package::TinyAsrNlSvNoDaIsAf => Item::Model(TINYASR_NL_SV_NO_DA_IS_AF),
                Package::TinyAsrPlCsSk => Item::Model(TINYASR_PL_CS_SK),
                Package::TinyAsrHuFiEt => Item::Model(TINYASR_HU_FI_ET),
                Package::TinyAsrIdMs => Item::Model(TINYASR_ID_MS),
                Package::TinyAsrLtLv => Item::Model(TINYASR_LT_LV),
                Package::TinyAsrAr => Item::Model(TINYASR_AR),
                Package::TinyAsrBgSrHrBsSlMk => Item::Model(TINYASR_BG_SR_HR_BS_SL_MK),
                Package::TinyAsrEl => Item::Model(TINYASR_EL),
                Package::TinyAsrHiMrUr => Item::Model(TINYASR_HI_MR_UR),
                Package::TinyAsrRoSq => Item::Model(TINYASR_RO_SQ),
                Package::TinyAsrThLo => Item::Model(TINYASR_TH_LO),
                Package::TinyAsrTrAz => Item::Model(TINYASR_TR_AZ),
                Package::TinyAsrVi => Item::Model(TINYASR_VI),
                Package::SpeechCuda => Item::Runtime(SPEECH_CUDA),
                Package::LlamaCuda => Item::Runtime(LLAMA_CUDA),
            };
            (package, item)
        });
        Self {
            hubs: Hubs {
                hugging_face: "https://huggingface.co".to_owned(),
                mirror: "https://hf-mirror.com".to_owned(),
                modelscope: "https://www.modelscope.cn".to_owned(),
            },
            items: items.collect(),
        }
    }
}

pub(crate) fn prefers_china(locale: &str) -> bool {
    let locale = locale.trim().replace('_', "-").to_ascii_lowercase();
    matches!(locale.as_str(), "zh-cn" | "zh-hk" | "zh-hant-hk")
}

impl Model {
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|file| file.bytes).sum()
    }

    pub fn offers(&self, source: Source) -> bool {
        source != Source::ModelScope || self.modelscope.is_some()
    }

    pub fn sources(&self, chosen: Option<Source>, locale: &str) -> Vec<Source> {
        let order = if prefers_china(locale) {
            [Source::ModelScope, Source::HfMirror, Source::HuggingFace]
        } else {
            [Source::HuggingFace, Source::ModelScope, Source::HfMirror]
        };
        order
            .into_iter()
            .filter(|source| self.offers(*source) && chosen.is_none_or(|chosen| chosen == *source))
            .collect()
    }
}

impl Hubs {
    pub fn url(&self, model: &Model, asset: &Asset, source: Source) -> String {
        let (repo, revision, path) = (model.repo, model.revision, asset.remote);
        match source {
            Source::HuggingFace => {
                format!("{}/{repo}/resolve/{revision}/{path}", self.hugging_face)
            }
            Source::HfMirror => format!("{}/{repo}/resolve/{revision}/{path}", self.mirror),
            Source::ModelScope => format!(
                "{}/api/v1/models/{repo}/repo?Revision={}&FilePath={path}",
                self.modelscope,
                model.modelscope.unwrap_or(revision),
            ),
        }
    }
}

const fn asset(path: &'static str, bytes: u64, sha256: &'static str) -> Asset {
    Asset {
        path,
        remote: path,
        bytes,
        sha256,
    }
}

const CPU: Kind = Kind::Speech {
    engine: "transcribe.cpp-cpu",
};
const VULKAN: Kind = Kind::Speech {
    engine: "transcribe.cpp-vulkan",
};

const COHERE_NANO: Model = Model {
    id: "cohere-transcribe-2.0-nano-q8-0-transcribe-cpu",
    kind: CPU,
    repo: "handy-computer/cohere-transcribe-2.0-nano-gguf",
    revision: "e964315c3683c5c767418452ccce0819f455ac11",
    modelscope: None,
    files: &[asset(
        "cohere-transcribe-2.0-nano-Q8_0.gguf",
        527_797_280,
        "2afb16bce03e75f2c25aefc3dbc0eaba8734a98a6ddb3bba50147d6b6fcbcd89",
    )],
};

const GIGAAM: Model = Model {
    id: "gigaam-v4-e2e-rnnt-q8-0-transcribe-cpu",
    kind: CPU,
    repo: "handy-computer/gigaam-v4-e2e-rnnt-gguf",
    revision: "442d9ac7b0e71f6db48ad8021600a51bf48509c8",
    modelscope: None,
    files: &[asset(
        "gigaam-v4-e2e-rnnt-Q8_0.gguf",
        255_076_352,
        "debd6179b9948beba5c60c0944285e577f732610dd50dee1233884e4b46e3e29",
    )],
};

const FUN_ASR_NANO: Model = Model {
    id: "fun-asr-nano-2512-q8-0-transcribe-cpu",
    kind: CPU,
    repo: "handy-computer/fun-asr-nano-2512-gguf",
    revision: "3f66330195d91d51e9a70703bd21e570bdb19d75",
    modelscope: None,
    files: &[asset(
        "Fun-ASR-Nano-2512-Q8_0.gguf",
        891_271_072,
        "ae53d84740fafc1ed5ab1703a3dde994926a2be3ea8bf0ec40588dfea44a245f",
    )],
};

const KANARIA: Model = Model {
    id: "kanaria-v1.0-ja-q8",
    kind: Kind::Speech {
        engine: "kanaria-parapper-ort",
    },
    repo: "Parakeet-Inc/kanaria",
    revision: "ead5e7489283b69b7d3ee5657c41695cadeacaa4",
    modelscope: None,
    files: &[
        Asset {
            path: "onnx/encoder.q8.onnx",
            remote: "onnx/v1_0/encoder.q8.onnx",
            bytes: 264_416_316,
            sha256: "462b7554baad4a64ec9272cfe5126904c296c5be7e6ca6ada9aa4709d33af115",
        },
        Asset {
            path: "onnx/decoder.onnx",
            remote: "onnx/v1_0/decoder.onnx",
            bytes: 11_796_276,
            sha256: "c707b1ec5a984187731492ffe7fdcf71d07c3100d00994df95407dd0814b456b",
        },
        Asset {
            path: "onnx/joiner.onnx",
            remote: "onnx/v1_0/joiner.onnx",
            bytes: 10_748_942,
            sha256: "d5adbd7cc44de800307c89b55dfc3f6aa7888b071c553e367618c563d5f9071e",
        },
        Asset {
            path: "tokens.txt",
            remote: "onnx/v1_0/tokens.txt",
            bytes: 45_861,
            sha256: "591d1ef10411dda0bda1d01c3d7f17d3e6b9bdf4127b617186fae724fd1ba254",
        },
    ],
};

const QWEN_GPU: Model = Model {
    id: "qwen3-asr-1.7b-q6-k-transcribe-vulkan",
    kind: VULKAN,
    repo: "handy-computer/Qwen3-ASR-1.7B-gguf",
    revision: "92282af1610a2db19d66f2bef1e260f5deca782d",
    modelscope: None,
    files: &[asset(
        "Qwen3-ASR-1.7B-Q6_K.gguf",
        1_692_554_208,
        "c75a961b7134a6c952d89797865cb0d0376876185aee04ef6d12c31c2952e4e1",
    )],
};

const COHERE_GPU: Model = Model {
    id: "cohere-transcribe-2.0-q6-k-transcribe-vulkan",
    kind: VULKAN,
    repo: "handy-computer/cohere-transcribe-2.0-gguf",
    revision: "c5ee570b152bafdede71a08da15a10526d889209",
    modelscope: None,
    files: &[asset(
        "cohere-transcribe-2.0-Q6_K.gguf",
        1_838_045_568,
        "917dce43b6fa76512bb33d1beb80b67e626e578b0fb7791639bf3de2ffb08f09",
    )],
};

const GEMMA_E4B: Model = Model {
    id: "gemma-4-e4b-it-qat-ud-q4-k-xl",
    kind: Kind::Translation {
        upstream: "google/gemma-4-E4B-it",
    },
    repo: "unsloth/gemma-4-E4B-it-qat-GGUF",
    revision: "8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265",
    modelscope: Some("b6fb3d3c190d41c1b92d6e9f1e03f34c5b49a134"),
    files: &[
        asset(
            "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf",
            4_215_695_776,
            "df0fd4ee07072c607c29a0a1cb4f98918426cca12f45a2776bdd6ee6d09a4de3",
        ),
        asset(
            "mtp-gemma-4-E4B-it.gguf",
            59_678_016,
            "423074e537504b4f9ec5eafed5c639fac82c96631626efccacdd3c4039b20605",
        ),
    ],
};

const GEMMA_26B: Model = Model {
    id: "gemma-4-26b-a4b-it-qat-ud-q4-k-xl",
    kind: Kind::Translation {
        upstream: "google/gemma-4-26B-A4B-it",
    },
    repo: "unsloth/gemma-4-26B-A4B-it-qat-GGUF",
    revision: "7b92b5b28818151e8669af2e45e88d6086f490dd",
    modelscope: Some("f5f82bed79bc0bc49b01e0e577bb3dc949ebc564"),
    files: &[asset(
        "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
        14_249_047_104,
        "a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891",
    )],
};

const TINYASR: Kind = Kind::Speech {
    engine: "tinyasr-cpu",
};
const TINYASR_REPO: &str = "TelegramMessenger/TinyASR";
const TINYASR_REV: &str = "7a22af6ecb5b28aab96afb92be6b528b079a4d7d";

const fn tinyasr_model(id: &'static str, files: &'static [Asset]) -> Model {
    Model {
        id,
        kind: TINYASR,
        repo: TINYASR_REPO,
        revision: TINYASR_REV,
        modelscope: None,
        files,
    }
}

const TINYASR_ZH: Model = tinyasr_model(
    "tinyasr-zh",
    &[Asset {
        path: "zh.tzf.gz",
        remote: "models/zh.tzf.gz",
        bytes: 37_248_428,
        sha256: "533cd1ccf30fc6f4e0308dfa81f80f0323bacc51a927c1850a24e7a8e176bb59",
    }],
);

const TINYASR_EN_ES_IT_PT: Model = tinyasr_model(
    "tinyasr-en-es-it-pt",
    &[Asset {
        path: "en-es-it-pt.tzf.gz",
        remote: "models/en-es-it-pt.tzf.gz",
        bytes: 32_201_841,
        sha256: "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20",
    }],
);

const TINYASR_JA: Model = tinyasr_model(
    "tinyasr-ja",
    &[Asset {
        path: "ja.tzf.gz",
        remote: "models/ja.tzf.gz",
        bytes: 38_764_152,
        sha256: "a45ae9ceefd835f445129186d305162ee40a2c7603b2c8bd762e4a51cbb303d7",
    }],
);

const TINYASR_KO: Model = tinyasr_model(
    "tinyasr-ko",
    &[Asset {
        path: "ko.tzf.gz",
        remote: "models/ko.tzf.gz",
        bytes: 37_771_646,
        sha256: "90628502ceb88b0d06f7d47a0d01f2a2c5be7ff5df940050c8a58837396a24f0",
    }],
);

const TINYASR_FR_DE: Model = tinyasr_model(
    "tinyasr-fr-de",
    &[Asset {
        path: "fr-de.tzf.gz",
        remote: "models/fr-de.tzf.gz",
        bytes: 32_274_593,
        sha256: "bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226",
    }],
);

const TINYASR_EN_RU_UK: Model = tinyasr_model(
    "tinyasr-en-ru-uk",
    &[Asset {
        path: "en-ru-uk.tzf.gz",
        remote: "models/en-ru-uk.tzf.gz",
        bytes: 33_400_935,
        sha256: "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53",
    }],
);

const TINYASR_NL_SV_NO_DA_IS_AF: Model = tinyasr_model(
    "tinyasr-nl-sv-no-da-is-af",
    &[Asset {
        path: "nl-sv-no-da-is-af.tzf.gz",
        remote: "models/nl-sv-no-da-is-af.tzf.gz",
        bytes: 38_278_216,
        sha256: "f3953e13b986071c11fc333ae6d9ca973fc0a67e9364fb5203e4ac7082e8d234",
    }],
);

const TINYASR_PL_CS_SK: Model = tinyasr_model(
    "tinyasr-pl-cs-sk",
    &[Asset {
        path: "pl-cs-sk.tzf.gz",
        remote: "models/pl-cs-sk.tzf.gz",
        bytes: 31_813_763,
        sha256: "66ecf9a7b787e9dc77e8b1eb56357e38f309101ea8c531825b34961f8da891fd",
    }],
);

const TINYASR_HU_FI_ET: Model = tinyasr_model(
    "tinyasr-hu-fi-et",
    &[Asset {
        path: "hu-fi-et.tzf.gz",
        remote: "models/hu-fi-et.tzf.gz",
        bytes: 37_774_766,
        sha256: "1a9748a89206e1dd0d34111d36e9c26e6ce81118da9258287601adcaaebca353",
    }],
);

const TINYASR_ID_MS: Model = tinyasr_model(
    "tinyasr-id-ms",
    &[Asset {
        path: "id-ms.tzf.gz",
        remote: "models/id-ms.tzf.gz",
        bytes: 31_307_736,
        sha256: "5f4dc3a9a59b4ffbac3dfcef3cbd487c1859cb3967f38c1400e7a85230ae7eac",
    }],
);

const TINYASR_LT_LV: Model = tinyasr_model(
    "tinyasr-lt-lv",
    &[Asset {
        path: "lt-lv.tzf.gz",
        remote: "models/lt-lv.tzf.gz",
        bytes: 36_807_639,
        sha256: "908d833e27a77289c20ff114b9567e45836d33eb7b79af037df649906b7d6991",
    }],
);

const TINYASR_AR: Model = tinyasr_model(
    "tinyasr-ar",
    &[Asset {
        path: "ar.tzf.gz",
        remote: "models/ar.tzf.gz",
        bytes: 31_288_180,
        sha256: "ab77dcb6a17fd2b4b0d0ecf1534f6b1147ab28dbabcd6e5a4c4340bdd5eeb4e3",
    }],
);

const TINYASR_BG_SR_HR_BS_SL_MK: Model = tinyasr_model(
    "tinyasr-bg-sr-hr-bs-sl-mk",
    &[Asset {
        path: "bg-sr-hr-bs-sl-mk.tzf.gz",
        remote: "models/bg-sr-hr-bs-sl-mk.tzf.gz",
        bytes: 36_792_910,
        sha256: "5a0818f88129b4ca15a6e5684901329a056661d9b8b8025d69ac8bb242d9d189",
    }],
);

const TINYASR_EL: Model = tinyasr_model(
    "tinyasr-el",
    &[Asset {
        path: "el.tzf.gz",
        remote: "models/el.tzf.gz",
        bytes: 35_845_004,
        sha256: "d3f8672c1908d2bcc34c92ee33b32ea89deea0c0e94559b923d5b4a7f3cc2361",
    }],
);

const TINYASR_HI_MR_UR: Model = tinyasr_model(
    "tinyasr-hi-mr-ur",
    &[Asset {
        path: "hi-mr-ur.tzf.gz",
        remote: "models/hi-mr-ur.tzf.gz",
        bytes: 31_845_582,
        sha256: "e3e961db0dfb0fc7508b70015280a1e7aae97d5a458840ca08b7d475e59a94ed",
    }],
);

const TINYASR_RO_SQ: Model = tinyasr_model(
    "tinyasr-ro-sq",
    &[Asset {
        path: "ro-sq.tzf.gz",
        remote: "models/ro-sq.tzf.gz",
        bytes: 36_809_390,
        sha256: "3ded1e7a2330cf38ebabbf1521d90f91ab6f3c32fbf01be009910fc190546d91",
    }],
);

const TINYASR_TH_LO: Model = tinyasr_model(
    "tinyasr-th-lo",
    &[Asset {
        path: "th-lo.tzf.gz",
        remote: "models/th-lo.tzf.gz",
        bytes: 36_804_870,
        sha256: "0293cfe94a3a344c308365e348570427d6436f7bcc737da961d69eedc4c2b7d8",
    }],
);

const TINYASR_TR_AZ: Model = tinyasr_model(
    "tinyasr-tr-az",
    &[Asset {
        path: "tr-az.tzf.gz",
        remote: "models/tr-az.tzf.gz",
        bytes: 31_313_496,
        sha256: "8c24de3262e4615cb0734a32be7ebf9e48eaddf60d9a9bfd4f95d16bb0691a78",
    }],
);

const TINYASR_VI: Model = tinyasr_model(
    "tinyasr-vi",
    &[Asset {
        path: "vi.tzf.gz",
        remote: "models/vi.tzf.gz",
        bytes: 36_794_068,
        sha256: "57435cb0ccc03aabd571b15fe550dcb5474f7abc75d4e7f541aaa7d5cf6d25fe",
    }],
);

const SPEECH_CUDA: Runtime = Runtime {
    folder: "transcribe.cpp-0.6.0",
    version: "12.9.79-cublas-12.9.2.10",
    entrypoint: "ggml-cuda.dll",
    archives: &[
        Archive {
            url: "https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe_cpp_native_cu12-0.6.0-py3-none-win_amd64.whl",
            bytes: 260_936_395,
            sha256: "7dc835d3bc2225746e726c6b5b9e71158e86276e80ee2fee93019363e07b7bbc",
            unpack: Unpack::Named(&[
                (
                    "transcribe_cpp_native_cu12/_native/ggml-cuda.dll",
                    "ggml-cuda.dll",
                ),
                (
                    "transcribe_cpp_native_cu12-0.6.0.dist-info/licenses/LICENSE",
                    "LICENSE-transcribe.cpp",
                ),
                (
                    "transcribe_cpp_native_cu12-0.6.0.dist-info/licenses/LICENSE-ggml",
                    "LICENSE-ggml",
                ),
                (
                    "transcribe_cpp_native_cu12-0.6.0.dist-info/licenses/LICENSE-miniz",
                    "LICENSE-miniz",
                ),
                (
                    "transcribe_cpp_native_cu12-0.6.0.dist-info/licenses/LICENSE-silero_vad",
                    "LICENSE-silero_vad",
                ),
            ]),
        },
        Archive {
            url: "https://files.pythonhosted.org/packages/59/df/e7c3a360be4f7b93cee39271b792669baeb3846c58a4df6dfcf187a7ffab/nvidia_cuda_runtime_cu12-12.9.79-py3-none-win_amd64.whl",
            bytes: 3_591_604,
            sha256: "8e018af8fa02363876860388bd10ccb89eb9ab8fb0aa749aaf58430a9f7c4891",
            unpack: Unpack::Named(&[
                ("nvidia/cuda_runtime/bin/cudart64_12.dll", "cudart64_12.dll"),
                (
                    "nvidia_cuda_runtime_cu12-12.9.79.dist-info/licenses/License.txt",
                    "LICENSE-NVIDIA-CUDART",
                ),
            ]),
        },
        Archive {
            url: "https://files.pythonhosted.org/packages/20/e2/fc9a0e985249d873150276d5afb02e39a66817fedbf1a385724393e505ed/nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
            bytes: 553_162_896,
            sha256: "623f43027d40d44ceadf0043f002bd25cf353e8f13ce90b9a87057019f560661",
            unpack: Unpack::Named(&[
                ("nvidia/cublas/bin/cublas64_12.dll", "cublas64_12.dll"),
                ("nvidia/cublas/bin/cublasLt64_12.dll", "cublasLt64_12.dll"),
                (
                    "nvidia_cublas_cu12-12.9.2.10.dist-info/licenses/License.txt",
                    "LICENSE-NVIDIA-CUBLAS",
                ),
            ]),
        },
    ],
    tree_sha256: "a483fcd08fba42b44f9043ddbf92348963e17a0b960590c04a5c26fc7bc85a63",
};

const LLAMA_CUDA: Runtime = Runtime {
    folder: "llama.cpp-b12774",
    version: "13.5.0-win-x64",
    entrypoint: "llama-server.exe",
    archives: &[
        Archive {
            url: "https://github.com/ggml-org/llama.cpp/releases/download/b12774/llama-b12774-bin-win-cuda-13.5-x64.zip",
            bytes: 226_955_179,
            sha256: "28ebbb62c43039b54e3e0b6da9c2cf869c5747ddb5731070684a2c5ec106638f",
            unpack: Unpack::Llama {
                backend: "ggml-cuda.dll",
            },
        },
        Archive {
            url: "https://github.com/ggml-org/llama.cpp/releases/download/b12774/cudart-llama-bin-win-cuda-13.5-x64.zip",
            bytes: 426_314_199,
            sha256: "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
            unpack: Unpack::Named(&[
                ("cudart64_13.dll", "cudart64_13.dll"),
                ("cublas64_13.dll", "cublas64_13.dll"),
                ("cublasLt64_13.dll", "cublasLt64_13.dll"),
            ]),
        },
        Archive {
            url: "https://files.pythonhosted.org/packages/9f/6c/241c5155199a6de55bad8862213ed64b487dc9526aae817e4af31afea1a4/nvidia_cuda_nvrtc-13.5.37-py3-none-win_amd64.whl",
            bytes: 49_248_991,
            sha256: "e8e6c10b251385707ae3abd7b4ee118de6736fd7678d0f0f4eab4d759f679c21",
            unpack: Unpack::Named(&[
                (
                    "nvidia/cu13/bin/x86_64/nvrtc64_130_0.dll",
                    "nvrtc64_130_0.dll",
                ),
                (
                    "nvidia/cu13/bin/x86_64/nvrtc-builtins64_135.dll",
                    "nvrtc-builtins64_135.dll",
                ),
                (
                    "nvidia_cuda_nvrtc-13.5.37.dist-info/licenses/License.txt",
                    "LICENSE-NVIDIA-CUDA",
                ),
            ]),
        },
    ],
    tree_sha256: "9b0d6fb55eaa540a23e8a8761b736b37ccc02ff9137acd050e79b6e86e5d28b2",
};

pub(crate) struct Retired {
    pub id: &'static str,
    pub engine: &'static str,
    pub files: &'static [Asset],
}

pub(crate) const RETIRED: [Retired; 8] = [
    Retired {
        id: "gigaam-v3-e2e-ctc-q8-0-transcribe-cpu",
        engine: "transcribe.cpp-cpu",
        files: &[asset(
            "gigaam-v3-e2e-ctc-Q8_0.gguf",
            272_151_136,
            "9ccce4750dc813a493d96ca15ee251712bedec15ac9a02fa3d2bd732f08ae5eb",
        )],
    },
    Retired {
        id: "granite-speech-5.0-470m-turboctc-multilingual-q8-0-transcribe-cpu",
        engine: "transcribe.cpp-cpu",
        files: &[asset(
            "granite-speech-5.0-470m-turboctc-multilingual-Q8_0.gguf",
            505_663_136,
            "f3efdc05b85b3a764bb5bb7022e69f61cafcecc11605c881c6396a6ed07ec91b",
        )],
    },
    Retired {
        id: "fun-asr-mlt-nano-2512-q8-0-transcribe-cpu",
        engine: "transcribe.cpp-cpu",
        files: &[asset(
            "Fun-ASR-MLT-Nano-2512-Q8_0.gguf",
            891_271_392,
            "419d350b220d5a1d398740ec1511c8ea751517f2157043a73a399b76b60f21e4",
        )],
    },
    Retired {
        id: "orukeet-q8-0-transcribe-cpu",
        engine: "transcribe.cpp-cpu",
        files: &[asset(
            "transcribe-cpp/orukeet-Q8_0.gguf",
            739_508_608,
            "cad2f52ac91cad829279422301989687c2cf02e19157352ed25ea501b90dbb7e",
        )],
    },
    Retired {
        id: "qwen3-asr-0.6b-int8-sherpa",
        engine: "sherpa-onnx",
        files: &[
            asset(
                "conv_frontend.onnx",
                44_148_281,
                "d22dc4423e0940e49884e903d2ea2f7e5567c14fc1aed97e4e26d6b8f208ef9e",
            ),
            asset(
                "decoder.int8.onnx",
                755_914_231,
                "4f6885be5959ae26af3089d38ee7972c5fafbeeb1cf8d5e76eab6d8b61ca5771",
            ),
            asset(
                "encoder.int8.onnx",
                182_491_662,
                "60748d3e6744a57c9c91e1b17424a6c2990567e8adceb0783940c03ed98fa9d9",
            ),
            asset(
                "tokenizer/merges.txt",
                1_671_853,
                "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
            ),
            asset(
                "tokenizer/tokenizer_config.json",
                12_487,
                "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c",
            ),
            asset(
                "tokenizer/vocab.json",
                2_776_833,
                "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
            ),
        ],
    },
    Retired {
        id: "parakeet-tdt-0.6b-v3-int8-sherpa",
        engine: "sherpa-onnx",
        files: &[
            asset(
                "decoder.int8.onnx",
                11_845_275,
                "179e50c43d1a9de79c8a24149a2f9bac6eb5981823f2a2ed88d655b24248db4e",
            ),
            asset(
                "encoder.int8.onnx",
                652_184_281,
                "acfc2b4456377e15d04f0243af540b7fe7c992f8d898d751cf134c3a55fd2247",
            ),
            asset(
                "joiner.int8.onnx",
                6_355_277,
                "3164c13fc2821009440d20fcb5fdc78bff28b4db2f8d0f0b329101719c0948b3",
            ),
            asset(
                "tokens.txt",
                93_939,
                "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
            ),
        ],
    },
    Retired {
        id: "parakeet-tdt-ctc-0.6b-ja-int8-sherpa",
        engine: "sherpa-onnx",
        files: &[
            asset(
                "model.int8.onnx",
                655_542_604,
                "3addd00ef5bd1742078389e540b77394e4a508bdf2f4c9ad1b4a76d93e76598e",
            ),
            asset(
                "tokens.txt",
                28_557,
                "732f64c53909f2620c713f4106b487d92e6f54a6915b3cd3d1dbd32f9f4f392a",
            ),
        ],
    },
    Retired {
        id: "gemma-4-12b-it-qat-ud-q4-k-xl",
        engine: "",
        files: &[asset("gemma-4-12B-it-qat-UD-Q4_K_XL.gguf", 0, "")],
    },
];
